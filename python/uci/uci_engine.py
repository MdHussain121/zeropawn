"""Universal Chess Interface (UCI) Protocol Engine Implementation.

Provides standard UCI protocol compliance for ZeroPawn to play against chess GUIs
such as Arena, Lucas Chess, cutechess-cli, and standard chess tools.

Protocol notes (audits S8-01 / S8-02 / S5-09.4):
- Readiness contract (pre-push audit 2026-11-05, Low): ``isready`` emits
  ``readyok`` only after the initialization required by the configured mode
  has completed. A designated-but-unavailable model is an initialization
  failure surfaced as ``info string engine initialization failed: ...`` with
  NO readyok (a later isready retries the load); a ``go`` on such an engine
  fails closed with ``info string engine not initialized: ...`` and
  ``bestmove 0000``. Model-less configurations (no checkpoint designated) are
  ready immediately — readiness for them is book-only readiness. Any search
  reply move is always legal; a 0-simulation or failed search announces its
  legal fallback move via ``info string`` before ``bestmove``.
- OwnBook short-circuit: when ``OwnBook`` is on and the current position is in
  book, ``go`` budgets (``nodes``/``movetime``/clock) are NOT honored — the
  reply is the book move, emitted instantly as ``info string book move <uci>``
  followed by ``info depth 1 nodes 1 ...`` and ``bestmove``. No search runs.
  Benches/harnesses that measure search throughput must set ``OwnBook=false``.
- Throughput EWMA vs NN cache: the C++ MCTS NN-cache serves repeat evals
  without re-running the network, so cache-hit-heavy searches can inflate the
  sims/s estimate that sizes later ``go movetime``/clock soft caps. The
  wall-clock deadline remains the real budget (see ``_update_rate_estimate``).
- ``info depth 1``: the MCTS SearchResult does not expose a search depth, so
  the engine reports the honest constant ``depth 1`` plus the completed
  simulation count as ``nodes`` (no transposition table exists, hence no
  ``Hash`` option is advertised either).
"""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import torch

from python.cli.common import (
    get_default_checkpoint_path,
    load_engine_model,
    resolve_device,
    setup_environment,
)
from python.model.checkpoint_registry import DefaultCheckpointError
from python.model.chess_net import ChessNet
from python.uci.time_management import (
    DEFAULT_MOVE_OVERHEAD_MS,
    SearchTimeManager,
    ThroughputKey,
    allocate_clock_ms,
)

logger = logging.getLogger(__name__)


class UCIEngine:
    """Implements Universal Chess Interface (UCI) protocol for ZeroPawn."""

    # Class-level defaults for the report-time knobs. The search path reads them
    # on partially constructed instances too (tests build engines without the
    # full __init__), so they must never be an AttributeError mid-search.
    multi_pv: int = 1
    show_wdl: bool = False

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        default_sims: int = 400,
        c_puct: float = 2.0,
        search_mode: str = "serial",
        batch_size: Union[int, str] = 1,
        use_book: bool = True,
        book_path: Optional[Union[str, Path]] = None,
        book_policy: str = "weighted_blend",
        book_max_ply: int = 30,
        fpu_reduction: float = 0.2,
        reuse_tree: bool = False,
    ) -> None:
        setup_environment()
        import zeropawn_cpp
        from python.eval.match_runner import check_search_mode, require_serial_search
        from python.hardware.profile import resolve_batch_size

        self.zeropawn_cpp = zeropawn_cpp
        self.device = resolve_device(device)
        if checkpoint_path is not None:
            # "" is the explicit "no model" signal; any non-empty path is the
            # operator's explicit choice (provenance warnings are emitted by
            # load_engine_model).  None means "use the designated default".
            self.checkpoint_path = checkpoint_path if checkpoint_path != "" else None
        else:
            try:
                self.checkpoint_path = get_default_checkpoint_path()
            except DefaultCheckpointError as e:
                # UCI stays usable in protocol/introspection mode without a
                # model (uniform-policy evaluator), but the reason must be
                # visible in the log — never a silent weak-checkpoint swap.
                logger.warning(
                    "No default checkpoint available; UCI engine starts WITHOUT a "
                    "model (uniform-policy evaluator). Pass an explicit checkpoint "
                    "path or restore/designate the registry default. Detail: %s",
                    e,
                )
                self.checkpoint_path = None
        self.default_sims = default_sims
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.reuse_tree = reuse_tree
        # ── Adoption knobs (adoption.md ADP-04..ADP-11) ──────────────────
        # MultiPV: how many root moves are reported on `info` (analysis GUIs).
        self.multi_pv = 1
        # UCI_ShowWDL: add `score wdl` from the model's WDL head.
        self.show_wdl = False
        # Search knobs that used to be hardcoded at call sites.
        self.dirichlet_alpha = 0.3
        self.dirichlet_weight = 0.25
        self.virtual_loss = 1
        # Adaptive PUCT / FPU strategy (lc0-shaped). Defaults preserve the
        # historical flat c_puct + reduction FPU EXACTLY (flags off).
        self.adaptive_cpuct = False
        self.cpuct_base = 38739.0
        # Adoption ADP-12: MLH selection term weight (0 = off, the default).
        self.mlh_weight = 0.0
        self.cpuct_factor = 3.894
        self.root_own_cpuct = False
        self.cpuct_root = 1.745
        self.fpu_strategy = 0  # 0 = reduction, 1 = absolute, 2 = relative
        self.fpu_value = 0.330
        self.search_mode = check_search_mode(search_mode)
        if isinstance(batch_size, str) and batch_size.lower() == "auto":
            self.batch_size = resolve_batch_size("auto", workload="uci", device=self.device)
        else:
            self.batch_size = max(1, int(batch_size))
        self._require_serial_search = require_serial_search
        self.use_book = use_book
        self.book_path = str(book_path) if book_path else "data/openings/curated_book.json"
        self.book_policy = book_policy
        self.book_max_ply = book_max_ply
        self.opening_book: Optional[Any] = None
        self._init_opening_book()
        logger.info(
            "UCIEngine search_mode=%s (batch_size=%d), use_book=%s, reuse_tree=%s",
            self.search_mode,
            self.batch_size,
            self.use_book,
            self.reuse_tree,
        )
        self.model: Optional[ChessNet] = None
        self.model_info: dict[str, Any] = {}
        # Readiness contract (pre-push audit 2026-11-05, Low): ``isready``
        # answers ``readyok`` only after the initialization required by the
        # configured mode has completed. ``_model_required`` is True exactly
        # when a checkpoint was designated (explicit path or a resolvable
        # registry default); model-less configurations (``checkpoint_path``
        # None, including the explicit "" signal) are ready by construction —
        # for them readiness means book-only readiness.
        self._model_required: bool = self.checkpoint_path is not None
        self._init_done: bool = False
        self._init_error: Optional[str] = None

        # MCTS Config
        self.mcts_config = self.zeropawn_cpp.MCTSConfig()
        self.mcts_config.c_puct = self.c_puct
        self.mcts_config.fpu_reduction = self.fpu_reduction
        self.mcts_config.reuse_tree = self.reuse_tree
        self.mcts_config.batch_size = self.batch_size
        self.mcts_config.virtual_loss = self.virtual_loss
        self.mcts_config.dirichlet_alpha = self.dirichlet_alpha
        self.mcts_config.dirichlet_weight = self.dirichlet_weight
        self.mcts_config.adaptive_cpuct = self.adaptive_cpuct
        self.mcts_config.cpuct_base = self.cpuct_base
        self.mcts_config.mlh_weight = self.mlh_weight
        self.mcts_config.cpuct_factor = self.cpuct_factor
        self.mcts_config.root_own_cpuct = self.root_own_cpuct
        self.mcts_config.cpuct_root = self.cpuct_root
        self.mcts_config.fpu_strategy = self.fpu_strategy
        self.mcts_config.fpu_value = self.fpu_value
        self.mcts_config.add_noise = False  # Deterministic / no root noise for play mode per PRD
        # Long interactive sessions accumulate positions; LRU-bound the cache
        # (~16k entries ~= 300 MB) instead of the 100k default (~1.9 GB).
        self.mcts_config.nn_cache_cap = 16384
        self.mcts = self.zeropawn_cpp.MCTS(self.mcts_config)

        # Game state and subtree reuse tracking
        self.game = self.zeropawn_cpp.ChessGame()
        self._lock = threading.Lock()
        # Mode-aware time management (audit H-3): throughput observations are
        # EWMA'd per (device, search_mode, batch_size); cold start uses a
        # conservative per-configuration default instead of a hardcoded rate.
        self.move_overhead: float = DEFAULT_MOVE_OVERHEAD_MS
        self.time_manager = SearchTimeManager(move_overhead=self.move_overhead)
        self._last_search_ran = False
        self.last_engine_action: Optional[int] = None
        self.last_engine_move: Optional[str] = None
        self.prev_moves_at_search: Optional[List[str]] = None
        self.prev_moves: List[str] = []
        # Ply of the position BEFORE any replayed "moves" suffix, derived from
        # the validated FEN metadata (remediation CR-07): startpos is ply 0,
        # a FEN at fullmove N with black to move sits at (N-1)*2 + 1 plies.
        # history_len() alone under-counts for FEN-loaded games (it only
        # counts moves replayed inside this UCI session), which let book
        # moves be offered beyond max_depth_plies.
        self.prev_base_ply: int = 0
        self.prev_fen: str = "startpos"

        # Real-time search control (F-3): stop event + abort deadline shared
        # with the in-search abort predicate, a rolling simulation-rate
        # estimate used for clock allocation, and the running search thread.
        self._stop_event = threading.Event()
        self._broken_pipe: bool = False
        self._is_pondering: bool = False
        self._ponder_event = threading.Event()
        self._search_eval_count: int = 0
        self._last_eval_count: Optional[int] = None
        self._search_thread: Optional[threading.Thread] = None
        # Conservative initial sims/s estimate; measured serial rate on this
        # hardware is 167-250 sims/s (docs/perf/BATCH_SWEEP_EXTENDED.json).
        self._sims_per_sec: float = 200.0
        # Search-stall safety (remediation F-03): while a search thread is
        # alive, the native MCTS/Game objects must not be touched from this
        # thread — the search walks them with the GIL released. If a stop
        # request does not end the search within ``_stall_timeout`` seconds
        # (e.g. an evaluator stuck inside a GIL-releasing native call, where
        # the in-search abort predicate cannot fire until it returns), the
        # engine enters a stalled state and every state-mutating command is
        # refused until the search thread actually finishes.
        self._stall_timeout: float = 10.0
        self._search_stalled: bool = False

        # Required initialization (readiness contract): a designated model is
        # loaded here; the OUTCOME — not the attempt — decides readiness. A
        # missing or failing checkpoint keeps the engine NOT ready: isready
        # retries the load (recovery path) and must not emit readyok until it
        # succeeds. Model-less configurations are ready immediately.
        if self._model_required:
            if Path(self.checkpoint_path).is_file():
                self._load_model(self.checkpoint_path)
            else:
                self._init_error = f"checkpoint file not found: {self.checkpoint_path}"
        else:
            self._init_done = True

    def _write_stdout(self, text: str, flush: bool = True) -> bool:
        """Write to stdout and optionally flush, catching BrokenPipeError cleanly (ZC-221)."""
        try:
            sys.stdout.write(text)
            if flush:
                sys.stdout.flush()
            return True
        except BrokenPipeError:
            self._broken_pipe = True
            self._stop_event.set()
            return False

    def _wait_for_ponder(self) -> None:
        """Wait for ponderhit or stop before emitting bestmove during go ponder (ZC-222)."""
        if getattr(self, "_is_pondering", False):
            while getattr(self, "_is_pondering", False) and not self._stop_event.is_set():
                self._ponder_event.wait(timeout=0.02)

    # ------------------------------------------------------------------
    # Time management (F-3)
    # ------------------------------------------------------------------

    def allocate_time(
        self, arg_dict: dict, side_is_white: bool
    ) -> Tuple[int, Optional[float], bool]:
        """Convert ``go`` arguments into a (simulation cap, deadline, infinite).

        The simulation cap is a soft budget derived from the rolling measured
        simulation rate; the deadline is an absolute monotonic-clock timestamp
        in **seconds** (``time.perf_counter()`` domain) enforced inside the
        search every ~32 simulations. For ``go nodes`` the simulation cap is
        exact and no deadline is set (stop is still honored). ``go infinite``
        returns a huge cap and no deadline.
        """
        if arg_dict.get("infinite"):
            return (2_000_000_000, None, True)

        if "nodes" in arg_dict:
            try:
                # ZC-224: Allow simulation cap to scale down to 1 on slow hardware.
                return (max(1, int(arg_dict["nodes"])), None, False)
            except (TypeError, ValueError):
                return (max(1, self.default_sims), None, False)

        # Mode-aware rate (audit H-3): prefer the per-configuration EWMA from
        # SearchTimeManager; engines and tests without one fall back to the
        # rolling _sims_per_sec estimate.
        tm = getattr(self, "time_manager", None)
        tp_key = None
        rate = None
        if tm is not None:
            try:
                tp_key = ThroughputKey.from_engine(
                    self.device, self.search_mode, getattr(self, "batch_size", 1)
                )
                rate = max(1.0, float(tm.estimate_rate(tp_key)))
            except Exception:
                tp_key, rate = None, None
        if rate is None:
            rate = max(1.0, float(self._sims_per_sec))
        now = time.perf_counter()

        if "movetime" in arg_dict:
            try:
                movetime_ms = max(1.0, float(arg_dict["movetime"]))
            except (TypeError, ValueError):
                movetime_ms = 1000.0
            # Reserve a small margin for move selection, info/bestmove output,
            # and UCI write latency.
            margin_ms = min(50.0, movetime_ms * 0.05)
            budget_ms = max(1.0, movetime_ms - margin_ms)
            if tm is not None and tp_key is not None:
                # SearchTimeManager applies its own movetime margin (0.9).
                # ZC-224: Allow simulation cap to scale down to 1.
                # S13-F03: the hardcoded 10,000 ceiling truncated go movetime
                # on fast hardware (rate > ~1250 sims/s aborted at 3-7 s
                # instead of honoring the requested budget). The returned
                # wall-clock deadline is the real bound; the sim ceiling now
                # scales with the measured rate, floored at 10,000, so the
                # deadline binds first.
                sims_cap = max(10000, int(rate * (movetime_ms / 1000.0)))
                sims = max(1, min(sims_cap, tm.sims_for_budget(tp_key, movetime_ms, "movetime")))
            else:
                sims = max(1, int((budget_ms / 1000.0) * rate))
            return (sims, now + budget_ms / 1000.0, False)

        # Clock play: wtime/btime with optional increment. Keep the historical
        # allocation policy (wtime/30 + inc, clamped) as the per-move budget —
        # what changed is that it is now enforced against the real clock.
        time_key = "wtime" if side_is_white else "btime"
        inc_key = "winc" if side_is_white else "binc"
        if time_key in arg_dict:
            try:
                total_time_ms = max(0.0, float(arg_dict[time_key]))
                inc_ms = max(0.0, float(arg_dict.get(inc_key, 0.0)))
            except (TypeError, ValueError):
                return (max(1, self.default_sims), None, False)
            mtg = None
            if "movestogo" in arg_dict:
                try:
                    mtg = max(1, int(float(arg_dict["movestogo"])))
                except (TypeError, ValueError):
                    mtg = None
            overhead = getattr(self, "move_overhead", DEFAULT_MOVE_OVERHEAD_MS)
            allocated_ms = allocate_clock_ms(
                total_time_ms, inc_ms, mtg, move_overhead_ms=overhead
            )
            if tm is not None and tp_key is not None:
                # allocate_clock_ms preserves the established /30 + inc policy
                # with the /40 movestogo clamp; SearchTimeManager applies the
                # soft 0.8 clock margin.
                # ZC-224: Allow simulation cap to scale down to 1.
                # S13-F03: scale the ceiling with the measured rate (floored
                # at 10,000) so clocked budgets are not truncated on fast
                # hardware; the deadline remains the real bound.
                sims_cap = max(10000, int(rate * (allocated_ms / 1000.0)))
                sims = max(1, min(sims_cap, tm.sims_for_budget(tp_key, allocated_ms, "clock")))
            else:
                sims = max(1, int((allocated_ms / 1000.0) * rate))
            return (sims, now + allocated_ms / 1000.0, False)

        # No clock information: fixed simulation budget (legacy behavior).
        return (max(1, self.default_sims), None, False)

    def _make_abort_fn(self, deadline_ms: Optional[float]):
        """Build the in-search abort predicate.

        Called by the C++ search approximately every 32 simulations. Returns
        True when a stop was requested or the wall-clock deadline passed.
        """
        stop_event = self._stop_event

        def abort() -> bool:
            return stop_event.is_set() or (
                deadline_ms is not None and time.perf_counter() >= deadline_ms
            )

        return abort

    def _update_rate_estimate(self, count: int, elapsed_sec: float) -> None:
        """EWMA-update the rolling sims/s estimate used for clock allocation.

        ZC-225: Count only genuine neural network evaluations (or non-cached expansions)
        in throughput EWMA, preventing transposition/NN cache hits from inflating
        throughput to 20,000 sims/s.
        """
        if elapsed_sec <= 0.0 or count <= 0:
            return
        measured = count / elapsed_sec
        # Guard against absurd one-off spikes (e.g., an aborted 1-sim search).
        if measured <= 0 or measured > 100_000:
            return
        self._sims_per_sec = 0.7 * self._sims_per_sec + 0.3 * measured

    def eval_callbacks(self) -> tuple:
        """Public accessor for the (serial, batched) leaf-evaluation callbacks.

        S17-F07: the bench scripts reached into the private
        ``_eval_callback`` / ``_eval_batch_callback`` attributes, so any
        refactor of the UCI evaluator internals silently broke (or skewed)
        the benchmarks. Returns the bound methods in the argument order
        ``MCTS.search`` expects: ``(serial_callback, batched_callback)``.
        """
        return self._eval_callback, self._eval_batch_callback

    def _wait_for_running_search(self, timeout: Optional[float] = None) -> bool:
        """Block until any in-flight search finishes (state-mutation safety).

        Returns **True** when it is safe to mutate ``self.mcts``/``self.game``.
        If the search thread is still alive after ``timeout`` seconds (default
        ``self._stall_timeout``) despite a stop request, the engine is marked
        **stalled** and False is returned. Remediation F-03: the previous
        implementation logged "proceeding unsafely" and returned anyway, which
        let the main thread mutate the native MCTS/Game objects while the
        search thread was still walking them with the GIL released
        (use-after-free window). While stalled, every state-mutating command is
        refused; the stalled state clears automatically once the search thread
        finishes, because a finished thread short-circuits the wait below.
        """
        if timeout is None:
            timeout = self._stall_timeout
        thread = self._search_thread
        if thread is None or not thread.is_alive():
            self._search_stalled = False
            return True
        logger.warning(
            "Command arrived during active search; requesting stop and waiting up to %.1fs",
            timeout,
        )
        self._is_pondering = False
        self._stop_event.set()
        self._ponder_event.set()
        thread.join(timeout=timeout)
        if thread.is_alive():
            self._search_stalled = True
            logger.error(
                "Search thread did not finish after %.1fs stop request; the engine will "
                "REFUSE state-mutating commands (ucinewgame/position/setoption/go/model "
                "load) until the search completes. Never mutating mcts/game while a "
                "GIL-released search may reference them (remediation F-03).",
                timeout,
            )
            self._write_stdout(
                "info string engine busy: previous search has not finished; "
                "state-mutating commands are refused until it completes\n"
            )
            return False
        self._search_stalled = False
        return True

    def _reset_search_state(self) -> None:
        if hasattr(self, "mcts") and self.mcts is not None:
            self.mcts.clear()
        self.last_engine_action = None
        self.last_engine_move = None
        self.prev_moves_at_search = None
        if hasattr(self, "time_manager") and self.time_manager is not None:
            self.time_manager.reset_throughput()

    def _load_model(self, path: Union[str, Path]) -> bool:
        try:
            new_model, new_info = load_engine_model(path, device=self.device)
            new_model.eval()
            self.model = new_model
            self.model_info = new_info
            self.checkpoint_path = path
            self._init_done = True
            self._init_error = None
            logger.info("Loaded checkpoint %s on %s", path, self.device)
            return True
        except Exception as e:
            # Single-line reason for the stdout info string (readiness
            # contract); full detail stays on the stderr log.
            self._init_error = " ".join(f"{type(e).__name__}: {e}".split())
            self._init_done = False
            self._model_required = True
            self.checkpoint_path = path
            self.model = None
            self.model_info = {}
            logger.error("Failed to load model from %s: %s", path, e)
            return False
        finally:
            self._reset_search_state()

    def _ensure_initialized(self, context: str) -> bool:
        """Guarantee required initialization completed before readiness.

        Readiness contract (pre-push audit 2026-11-05, Low): ``isready`` must
        only announce ``readyok`` once the initialization required by the
        configured mode has completed, and a failed initialization must NOT
        announce readiness at all.

        - Model-less configuration (no checkpoint designated): ready by
          construction — book-only readiness.
        - Designated model already loaded: ready.
        - Designated model not loaded yet: attempt the (re)load now, guarded
          by :meth:`_wait_for_running_search` (the load clears the MCTS tree,
          F-03). On success the engine becomes ready; on failure the reason
          is surfaced on stdout as an ``info string`` (logs go to stderr) and
          False is returned so the caller withholds ``readyok`` / fails the
          ``go`` request closed.

        The caller (the single-threaded stdio read loop) blocks for the
        duration of the load attempt, which is bounded by the load itself —
        the loop never deadlocks: it keeps reading afterwards, and a later
        ``isready`` retries the load (recovery path once the artifact is
        fixed). Never raises.
        """
        if self._init_done:
            return True
        if not self._model_required:
            self._init_done = True
            return True
        if not self._wait_for_running_search():
            self._init_error = "previous search has not finished; model load refused"
            return False
        if self._load_model(self.checkpoint_path):
            logger.info("Required model initialization completed (%s)", context)
            return True
        reason = self._init_error or "unknown initialization error"
        self._write_stdout(f"info string engine initialization failed: {reason}\n")
        return False

    def _eval_callback(self, game: Any) -> Tuple[Any, float]:
        self._search_eval_count += 1
        if self.model is None:
            num_actions = game.num_actions()
            return (np.full(num_actions, 1.0 / num_actions, dtype=np.float32), 0.0)

        # Encode the passed C++ game directly: it is a ChessGame carrying the
        # real move history, so the repetition plane matches training semantics.
        # The former FEN round-trip (ChessGame(game.get_fen())) erased history
        # and pinned plane 30 to zero at play time (audit H-2).
        planes = self.zeropawn_cpp.encode_state(game)
        t = torch.from_numpy(planes).unsqueeze(0).to(self.device)
        if self.device == "cuda":
            t = t.to(memory_format=torch.channels_last)

        # Adoption ADP-12 (audit S13-F12): when the MLH term is enabled the
        # evaluator pays for the aux head and hands the native search a third
        # element. ``forward_with_aux`` already returns policy and value, so it
        # is the ONLY forward pass in MLH mode — the previous code ran the full
        # model twice per leaf. At MLHWeight=0 (the default) this is the
        # historical single-pass 2-tuple.
        _mlh_mode = float(getattr(self, "mlh_weight", 0.0)) > 0.0 and hasattr(
            self.model, "forward_with_aux"
        )
        with torch.no_grad():
            with self._lock:
                if self.device == "cuda":
                    with torch.amp.autocast(self.device, dtype=torch.bfloat16):
                        if _mlh_mode:
                            p_logits, v_wdl, moves_left_pred = self.model.forward_with_aux(t)
                        else:
                            p_logits, v_wdl = self.model(t)
                else:
                    if _mlh_mode:
                        p_logits, v_wdl, moves_left_pred = self.model.forward_with_aux(t)
                    else:
                        p_logits, v_wdl = self.model(t)
            p_probs = torch.softmax(p_logits.float(), dim=-1).squeeze(0).cpu().numpy()
            v_probs = torch.softmax(v_wdl.float(), dim=-1).squeeze(0).cpu().numpy()
            scalar_val = float(v_probs[0] - v_probs[2])

        if _mlh_mode:
            moves_left = float(moves_left_pred.reshape(-1)[0].float().item())
            return (p_probs.astype(np.float32), scalar_val, moves_left)

        # Return a float32 ndarray (not a Python list): the native binding has
        # a memcpy fast path for arrays; .tolist() serialization cost the
        # batched play-time path a measured ~2.4x in throughput (audit H-4).
        return (p_probs.astype(np.float32), scalar_val)

    def _eval_batch_callback(self, games: List[Any]) -> List[Tuple[Any, float]]:
        if not games:
            return []
        self._search_eval_count += len(games)
        if self.model is None:
            num_actions = games[0].num_actions()
            uniform_policy = np.full(num_actions, 1.0 / num_actions, dtype=np.float32)
            return [(uniform_policy, 0.0) for _ in games]

        # Encode the passed games directly (audit H-2): they are ChessGame
        # objects carrying real move history — a FEN round-trip would erase it.
        batch_planes = [self.zeropawn_cpp.encode_state(g) for g in games]

        batch_arr = np.stack(batch_planes)
        t = torch.from_numpy(batch_arr).to(self.device)
        if self.device == "cuda":
            t = t.to(memory_format=torch.channels_last)

        # Audit S13-F12 corollary: in MLH mode the batched callback must return
        # the moves-left third element too. The native batch evaluator accepts
        # (policy, value, moves_left) per element (bindings.cpp), so at
        # BatchSize>1 the MLH selection term is no longer inert; forward_with_aux
        # stays the single forward pass.
        _mlh_mode = float(getattr(self, "mlh_weight", 0.0)) > 0.0 and hasattr(
            self.model, "forward_with_aux"
        )
        with torch.no_grad():
            with self._lock:
                if self.device == "cuda":
                    with torch.amp.autocast(self.device, dtype=torch.bfloat16):
                        if _mlh_mode:
                            p_logits, v_wdl, mlh_preds = self.model.forward_with_aux(t)
                        else:
                            p_logits, v_wdl = self.model(t)
                else:
                    if _mlh_mode:
                        p_logits, v_wdl, mlh_preds = self.model.forward_with_aux(t)
                    else:
                        p_logits, v_wdl = self.model(t)
            p_probs = torch.softmax(p_logits.float(), dim=-1).cpu().numpy()
            v_probs = torch.softmax(v_wdl.float(), dim=-1).cpu().numpy()
            scalar_vals = (v_probs[:, 0] - v_probs[:, 2]).astype(float)

        if _mlh_mode:
            mlh_vals = mlh_preds.reshape(-1).float().cpu().numpy()
            return [
                (p_probs[i], float(scalar_vals[i]), float(mlh_vals[i]))
                for i in range(len(games))
            ]

        # Array returns (not .tolist() lists): the binding fast-paths numpy
        # arrays; list serialization cost ~2.4x throughput at B=16 (audit H-4).
        return [(p_probs[i], float(scalar_vals[i])) for i in range(len(games))]

    def _init_opening_book(self) -> None:
        try:
            from python.data.opening_book import OpeningBook

            self.opening_book = OpeningBook(
                book_path=self.book_path,
                policy=self.book_policy,
                max_depth_plies=self.book_max_ply,
                enabled=self.use_book,
            )
        except Exception as e:
            logger.debug("Opening book initialization skipped: %s", e)
            self.opening_book = None

    def search_and_respond(
        self,
        sims: int,
        deadline_ms: Optional[float] = None,
        root_moves: Optional[List[int]] = None,
        max_depth: int = 0,
    ) -> str:
        """Run MCTS search on current game state and output bestmove.

        ``deadline_ms`` is a monotonic-clock timestamp; when set, the search
        aborts at the next ~32-simulation poll after the deadline passes (or
        immediately once :attr:`_stop_event` is set). The best move is chosen
        from whatever tree was built, so a partial search still answers.
        """
        self._require_serial_search(self.search_mode, "UCIEngine.search_and_respond")
        start = time.perf_counter()
        abort_fn = self._make_abort_fn(deadline_ms)

        legal_moves = [] if self.game.is_game_over() else self.game.legal_moves_uci()
        if not legal_moves:
            self._last_search_ran = False
            self.mcts.reset_root()
            self.last_engine_action = None
            self.last_engine_move = None
            self.prev_moves_at_search = None
            self._wait_for_ponder()
            self._write_stdout("bestmove 0000\n")
            self._bestmove_emitted = True
            return "0000"

        # Check opening book first if enabled. A book hit answers immediately, so
        # it must not short-circuit `go infinite`, which is explicitly waiting
        # for `stop` (ZC-174).
        infinite_search = deadline_ms is None and sims >= 2_000_000_000
        if self.use_book and self.opening_book is not None and not infinite_search:
            # True game ply (remediation CR-07): the bare position's own ply
            # (startpos -> 0; a FEN at fullmove N -> (N-1)*2 [+1 for black])
            # plus the moves replayed after it. history_len() alone reports 0
            # for FEN-loaded games and under-counts book depth. Book moves
            # remain legality-gated below either way.
            current_ply = self.prev_base_ply + len(self.prev_moves)
            book_res = self.opening_book.lookup(self.game, current_ply=current_ply)
            if book_res is not None:
                book_move, _ = book_res
                if book_move in legal_moves:
                    self._last_search_ran = False
                    self.mcts.reset_root()
                    self.last_engine_action = None
                    self.last_engine_move = None
                    self.prev_moves_at_search = None
                    # Audit S8-01: announce the book short-circuit so GUIs and
                    # measurement harnesses can distinguish a book reply from
                    # a searched one. No search runs here and the go budgets
                    # (nodes/movetime) are intentionally not honored.
                    self._write_stdout(f"info string book move {book_move}\n")
                    self._write_stdout(f"info depth 1 nodes 1 score cp 0 pv {book_move}\n")
                    self._wait_for_ponder()
                    self._write_stdout(f"bestmove {book_move}\n")
                    self._bestmove_emitted = True
                    return book_move

        # Search with MCTS. The abort predicate enforces the wall-clock
        # deadline and stop requests from inside the C++ search loop.
        self._last_search_ran = True
        self.prev_moves_at_search = list(self.prev_moves)
        self._search_eval_count = 0
        res = self.mcts.search(
            self.game,
            sims,
            self._eval_callback,
            self._eval_batch_callback,
            abort_fn,
            list(root_moves) if root_moves else [],
            int(max_depth),
        )
        best_action = res.best_action
        best_move = self.game.action_to_string(best_action)
        actual_sims = int(getattr(res, "new_simulations", sims))
        self._last_actual_sims = actual_sims
        eval_count = self._search_eval_count
        self._last_eval_count = eval_count
        # Honest fallback (pre-push audit 2026-11-05, Low): an abort at the
        # wall-clock deadline can complete ZERO simulations (the native
        # SearchResult then carries best_action = -1), and a non-empty tree
        # can still fail to yield a legal root move. The reply move must be
        # LEGAL no matter what, and the substitution must be announced —
        # never a silent downgrade to the first legal move.
        fallback_reason: Optional[str] = None
        if not best_move or best_move not in legal_moves:
            fallback_move = legal_moves[0] if legal_moves else "0000"
            if actual_sims == 0:
                fallback_reason = (
                    f"search aborted with 0 completed simulations; "
                    f"legal fallback move {fallback_move}"
                )
            else:
                fallback_reason = (
                    f"search produced no legal root move; legal fallback move {fallback_move}"
                )
            best_move = fallback_move
            try:
                best_action = self.game.string_to_action(best_move)
            except Exception:
                best_action = -1
        root_val = res.root_value
        self.last_engine_action = best_action
        self.last_engine_move = best_move

        elapsed = time.perf_counter() - start
        if eval_count > 0:
            self._update_rate_estimate(eval_count, elapsed)

        # Score in centipawns (AlphaZero approx: score_cp = int(root_val * 400))
        # ZC-223: Clamp non-finite scores (NaN, +-inf) to +-10000 cp instead of crashing.
        if math.isnan(root_val):
            score_cp = 0
        elif root_val >= float("inf"):
            score_cp = 10000
        elif root_val <= float("-inf"):
            score_cp = -10000
        else:
            score_cp = max(-10000, min(10000, int(root_val * 400)))

        # Audit S5-09.4 (UCI-11): the MCTS SearchResult does not expose a
        # search depth, so the previous hardcoded "depth 10" was false.
        # Report the honest constant depth 1 (consistent with the book-move
        # info line above); the completed simulation count travels as nodes.
        # Honest search accounting (adoption ADP-05): the tree depth the
        # selection phase actually reached, real node/NPS/time figures, and the
        # model's own WDL head when the GUI asked for it. No synthetic
        # `depth 1`, and no `cp = root_val * 400` when per-move Q exists.
        depth = int(getattr(res, "max_depth_reached", 0) or 0)
        time_ms = int(elapsed * 1000.0)
        nps = int(actual_sims / elapsed) if elapsed > 0 else 0
        if fallback_reason:
            self._write_stdout(f"info string {fallback_reason}\n")
        action_values = getattr(res, "action_values", None)
        if action_values is None or len(action_values) == 0:
            self._write_stdout(
                f"info depth {depth} nodes {actual_sims} score cp {score_cp} "
                f"nps {nps} time {time_ms} pv {best_move}\n"
            )
        else:
            self._emit_info_lines(res, best_move, depth, actual_sims, nps, time_ms, score_cp)
        ponder_move = self._ponder_move(res, best_move)
        self._wait_for_ponder()
        if ponder_move:
            self._write_stdout(f"bestmove {best_move} ponder {ponder_move}\n")
        else:
            self._write_stdout(f"bestmove {best_move}\n")
        self._bestmove_emitted = True
        return best_move

    def _cp_from_q(self, q: float) -> int:
        """Centipawn readout for a root action value in [-1, 1].

        Kept as the linear 400x mapping the engine already used, so GUI arrow
        ordering does not change; only the SOURCE of the number changed (the
        action's own Q instead of the root average).
        """
        if not math.isfinite(q):
            return 0
        return max(-10000, min(10000, int(q * 400)))

    def _root_wdl_per_mille(self) -> Optional[Tuple[int, int, int]]:
        """Root WDL from the model's value head, in UCI permille order.

        Returns None when WDL output was not requested or no model is loaded,
        so `score wdl` is never invented from a formula. One extra forward pass
        per move is negligible next to a normal simulation budget.
        """
        if not self.show_wdl or self.model is None:
            return None
        try:
            with torch.no_grad():
                planes = self.zeropawn_cpp.encode_state(self.game)
                t = torch.from_numpy(planes).unsqueeze(0).to(self.device)
                with self._lock:
                    if self.device == "cuda":
                        t = t.to(memory_format=torch.channels_last)
                        with torch.amp.autocast(self.device, dtype=torch.bfloat16):
                            _, v_wdl = self.model(t)
                    else:
                        _, v_wdl = self.model(t)
                probs = torch.softmax(v_wdl.float(), dim=-1).squeeze(0).cpu().numpy()
            return tuple(int(round(1000.0 * float(p))) for p in probs[:3])
        except Exception:
            logger.debug("WDL readout failed", exc_info=True)
            return None

    def _ponder_move(self, res: Any, best_move: str) -> Optional[str]:
        """Second-most-visited root move that is legal (the UCI ponder move).

        A GUI needs this token to ponder at all; the engine answers with it only
        when the search actually produced a runner-up.
        """
        second = int(getattr(res, "second_best_action", -1) or -1)
        if second < 0:
            return None
        try:
            candidate = self.game.action_to_string(second)
        except Exception:
            return None
        if not candidate or candidate == best_move:
            return None
        try:
            legal = self.game.legal_moves_uci()
        except Exception:
            return None
        return candidate if candidate in legal else None

    def _emit_info_lines(
        self,
        res: Any,
        best_move: str,
        depth: int,
        nodes: int,
        nps: int,
        time_ms: int,
        fallback_cp: int,
    ) -> None:
        """Emit one `info` line per PV slot, ranked by root visits.

        MultiPV here is a REPORTING choice, not a re-search: MCTS already has a
        visit distribution over every root move, so the top-K children are the
        top-K lines. Each line carries that child's own Q, which is a real
        score for that move (unlike the previous root-average readout).
        """
        try:
            legal = [] if self.game.is_game_over() else self.game.legal_moves_uci()
        except Exception:
            legal = []
        visits = np.asarray(getattr(res, "action_visits", []), dtype=np.float64)
        values = np.asarray(getattr(res, "action_values", []), dtype=np.float64)
        ranked: List[Tuple[float, float, str]] = []
        for uci in legal:
            try:
                action = int(self.game.string_to_action(uci))
            except Exception:
                continue
            n = float(visits[action]) if 0 <= action < visits.size else 0.0
            q = float(values[action]) if 0 <= action < values.size else 0.0
            ranked.append((n, q, uci))
        ranked.sort(key=lambda item: (-item[0], -item[1]))
        if not ranked:
            ranked = [(0.0, 0.0, best_move)]
        n_pv = max(1, min(int(self.multi_pv), len(ranked)))
        wdl = self._root_wdl_per_mille()
        for index in range(n_pv):
            _visits, q, uci = ranked[index]
            cp = self._cp_from_q(q) if index < len(ranked) else fallback_cp
            fields = [
                f"depth {depth}",
                f"seldepth {depth}",
                f"multipv {index + 1}",
                f"nodes {nodes}",
                f"nps {nps}",
                f"time {time_ms}",
                f"score cp {cp}",
            ]
            if wdl is not None and index == 0:
                fields.append(f"score wdl {wdl[0]} {wdl[1]} {wdl[2]}")
            fields.append(f"pv {uci}")
            self._write_stdout("info " + " ".join(fields) + "\n")

    def _go_search_limits(self, arg_dict: dict) -> Tuple[List[int], int, List[str]]:
        """Translate `go searchmoves` / `go depth` / `go mate` into real limits.

        MCTS has no depth iteration, so `depth` is applied as a cap on tree
        depth (how deep selection may descend) — a real, testable semantic.
        `mate N` has no faithful MCTS equivalent (proving a forced mate is
        proof-number search), so it is reported instead of silently ignored the
        way the command used to be.

        Returns (root_move_actions, max_tree_depth, notes_for_gui).
        """
        root_moves: List[int] = []
        notes: List[str] = []
        raw = arg_dict.get("searchmoves")
        if raw:
            if isinstance(raw, str):
                raw = [raw]
            try:
                legal = set(self.game.legal_moves_uci())
            except Exception:
                legal = set()
            for uci in raw:
                if uci not in legal:
                    notes.append(f"searchmoves: ignoring illegal move {uci}")
                    continue
                try:
                    root_moves.append(int(self.game.string_to_action(uci)))
                except Exception:
                    notes.append(f"searchmoves: cannot encode {uci}")
            if not root_moves:
                notes.append("searchmoves: no legal move survived; searching all legal moves")
        max_depth = 0
        if "depth" in arg_dict:
            try:
                max_depth = max(0, int(float(arg_dict["depth"])))
            except (TypeError, ValueError):
                notes.append("depth: unparsable value ignored")
        if "mate" in arg_dict:
            notes.append("mate: unsupported by MCTS (no forced-mate proof); searching normally")
        return root_moves, max_depth, notes

    def _search_worker(
        self,
        sims: int,
        deadline_ms: Optional[float],
        root_moves: Optional[List[int]] = None,
        max_depth: int = 0,
    ) -> None:
        """Thread body for ``go``: run the search and emit bestmove.

        Stdin stays responsive while this runs, so ``stop`` and ``quit`` are
        processed immediately. Any failure must still emit a bestmove so the
        GUI never waits forever.
        """
        self._bestmove_emitted = False
        self._last_search_ran = False
        self._last_actual_sims = None
        self._last_eval_count = None
        t_start = time.perf_counter()
        try:
            # The current signature accepts both (sims) and (sims, deadline_ms),
            # so a TypeError raised here is a genuine internal error. Audit
            # S1-04: the legacy single-argument retry was removed — it re-ran
            # the whole search on a deterministic failure (doubling the latency)
            # and masked the original traceback. Real errors propagate once.
            self.search_and_respond(sims, deadline_ms, root_moves, max_depth)
        except BrokenPipeError:
            self._broken_pipe = True
            self._stop_event.set()
            return
        except Exception as e:
            self._last_search_ran = False
            self._last_actual_sims = 0
            self._last_eval_count = 0
            logger.exception("Search failed during go: %s", e)
            if not getattr(self, "_bestmove_emitted", False):
                fallback = "0000"
                try:
                    legal = self.game.legal_moves_uci()
                    if legal:
                        fallback = legal[0]
                except Exception:
                    pass
                # Honest fallback (pre-push audit 2026-11-05, Low): a failed
                # search must still answer (a GUI never waits forever), the
                # move must be legal, and the degradation must be announced.
                reason = " ".join(str(e).split()) or "unknown error"
                self._write_stdout(
                    f"info string search failed: {reason}; legal fallback move {fallback}\n"
                )
                self._wait_for_ponder()
                self._write_stdout(f"bestmove {fallback}\n")
                self._bestmove_emitted = True
        finally:
            t_elapsed = time.perf_counter() - t_start
            if getattr(self, "_last_search_ran", False):
                tm = getattr(self, "time_manager", None)
                if tm is not None:
                    try:
                        tp_key = ThroughputKey.from_engine(
                            self.device, self.search_mode, getattr(self, "batch_size", 1)
                        )
                        actual_sims = getattr(self, "_last_actual_sims", None)
                        if actual_sims is None:
                            actual_sims = sims
                        eval_count = getattr(self, "_last_eval_count", None)
                        tm.record(tp_key, actual_sims, t_elapsed, evals=eval_count)
                    except Exception:
                        logger.debug("throughput record failed", exc_info=True)

    def _start_search(
        self,
        sims: int,
        deadline_ms: Optional[float],
        root_moves: Optional[List[int]] = None,
        max_depth: int = 0,
    ) -> None:
        # Never overlap two searches: the previous one must have emitted its
        # bestmove before a new tree/state is used. If the previous search is
        # stalled (F-03), refuse to start another one instead of touching the
        # state it still references.
        if not self._wait_for_running_search():
            logger.error("Refusing 'go': previous search has not finished")
            return
        # Fresh stop event per search: a "stop" that arrived before this "go"
        # belonged to the previous search and must not abort this one, while a
        # "stop" arriving after this point is guaranteed to be seen by the
        # in-search abort predicate (the event object is already installed).
        self._stop_event = threading.Event()
        self._bestmove_emitted = False
        thread = threading.Thread(
            target=self._search_worker,
            args=(sims, deadline_ms, root_moves, max_depth),
            daemon=True,
        )
        self._search_thread = thread
        thread.start()

    def handle_line(self, line: str) -> bool:
        """Handle a single UCI protocol command line. Returns False if 'quit'."""
        if getattr(self, "_broken_pipe", False):
            return False
        try:
            res = self._handle_line_impl(line)
            if getattr(self, "_broken_pipe", False):
                return False
            return res
        except BrokenPipeError:
            self._broken_pipe = True
            self._stop_event.set()
            return False

    def _stop_search_thread(self, timeout: float = 2.0) -> None:
        self._is_pondering = False
        self._stop_event.set()
        self._ponder_event.set()
        thread = self._search_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _rebuild_mcts(self) -> None:
        self.mcts = self.zeropawn_cpp.MCTS(self.mcts_config)

    def _handle_line_impl(self, line: str) -> bool:
        line = line.strip()
        if not line:
            return True

        tokens = line.split()
        cmd = tokens[0].lower()

        if cmd == "uci":
            self._write_stdout("id name ZeroPawn\n")
            self._write_stdout("id author ZeroPawn Team\n")
            # Audit S5-09.4 (UCI-08): the C++ engine has no transposition
            # table, so the previously advertised (and inert) "Hash" spin
            # option was removed from the protocol surface — GUIs no longer
            # offer a hash-size control that would silently do nothing.
            ckpt_str = str(self.checkpoint_path) if self.checkpoint_path else "none"
            self._write_stdout(f"option name WeightsFile type string default {ckpt_str}\n")
            max_sims = (
                getattr(self.mcts_config, "max_nodes", 25000)
                if self.mcts_config is not None
                else 25000
            )
            self._write_stdout(
                f"option name Simulations type spin default {self.default_sims} min 1 max {max_sims}\n"
            )
            # Numeric types matter: a `string` option renders as a free-text box
            # in every GUI, so the old CP_UCT/FPU declarations were effectively
            # unusable even though setoption honoured them.
            self._write_stdout(f"option name CP_UCT type double default {self.c_puct}\n")
            self._write_stdout(f"option name FPU type double default {self.fpu_reduction}\n")
            self._write_stdout(
                f"option name Move Overhead type spin default {int(self.move_overhead)} "
                "min 0 max 5000\n"
            )
            self._write_stdout("option name MultiPV type spin default 1 min 1 max 10\n")
            self._write_stdout(
                "option name UCI_ShowWDL type check default "
                f"{'true' if self.show_wdl else 'false'}\n"
            )
            self._write_stdout(
                f"option name DirichletAlpha type double default {self.dirichlet_alpha} "
                "min 0.0 max 1.0\n"
            )
            self._write_stdout(
                f"option name DirichletWeight type double default {self.dirichlet_weight} "
                "min 0.0 max 1.0\n"
            )
            self._write_stdout("option name VirtualLoss type spin default 1 min 0 max 10\n")
            self._write_stdout(
                "option name AdaptiveCPuct type check default "
                f"{'true' if self.adaptive_cpuct else 'false'}\n"
            )
            self._write_stdout(
                f"option name MLHWeight type double default {self.mlh_weight} "
                "min 0.0 max 100.0\n"
            )
            self._write_stdout(
                f"option name CPuctBase type double default {self.cpuct_base} "
                "min 1.0 max 1000000000.0\n"
            )
            self._write_stdout(
                f"option name CPuctFactor type double default {self.cpuct_factor} "
                "min 0.0 max 1000.0\n"
            )
            self._write_stdout(
                "option name RootOwnCPuct type check default "
                f"{'true' if self.root_own_cpuct else 'false'}\n"
            )
            self._write_stdout(
                f"option name CPuctAtRoot type double default {self.cpuct_root} "
                "min 0.0 max 100.0\n"
            )
            self._write_stdout(
                "option name FPUStrategy type combo default reduction "
                "var reduction var absolute var relative\n"
            )
            self._write_stdout(
                f"option name FPUValue type double default {self.fpu_value} "
                "min -100.0 max 100.0\n"
            )
            self._write_stdout(
                f"option name ReuseTree type check default {'true' if self.reuse_tree else 'false'}\n"
            )
            self._write_stdout(f"option name Device type string default {self.device}\n")
            self._write_stdout(
                f"option name SearchMode type combo default {self.search_mode} var serial var batched\n"
            )
            self._write_stdout(
                f"option name BatchSize type spin default {self.batch_size} min 1 max 64\n"
            )
            self._write_stdout(
                f"option name OwnBook type check default {'true' if self.use_book else 'false'}\n"
            )
            self._write_stdout(f"option name BookFile type string default {self.book_path}\n")
            self._write_stdout(
                f"option name BookPolicy type combo default {self.book_policy} var frequency var score var weighted_blend var uniform var best\n"
            )
            self._write_stdout(
                f"option name BookMaxPly type spin default {self.book_max_ply} min 2 max 100\n"
            )
            self._write_stdout("uciok\n")

        elif cmd == "isready":
            # Readiness contract (pre-push audit 2026-11-05, Low): readyok is
            # emitted only after the initialization required by the configured
            # mode has completed. A designated model that fails to load keeps
            # the engine NOT ready: the failure is surfaced as an info string
            # (detail on the stderr log), NO readyok is emitted, and the read
            # loop stays responsive — a later isready retries the load, so
            # recovery works once the checkpoint artifact is fixed.
            # Model-less configurations (no checkpoint designated) are ready
            # here by construction: readiness for them is book-only readiness.
            if not self._ensure_initialized("isready"):
                logger.error("isready: initialization incomplete; readyok withheld")
                return True
            self._write_stdout("readyok\n")

        elif cmd == "setoption":
            # Several options rebuild the MCTS object or reload weights; those
            # must not race an in-flight search. If the search is stalled
            # (F-03), the whole command is refused.
            if not self._wait_for_running_search():
                logger.error("Refusing 'setoption' while a search has not finished")
                return True
            try:
                name_idx = tokens.index("name") + 1
                val_idx = tokens.index("value") + 1 if "value" in tokens else None
                if val_idx is not None:
                    opt_name = " ".join(tokens[name_idx : val_idx - 1]).lower()
                    opt_val = " ".join(tokens[val_idx:])
                else:
                    opt_name = " ".join(tokens[name_idx:]).lower()
                    opt_val = ""

                if opt_name == "weightsfile":
                    if not self._load_model(opt_val):
                        reason = self._init_error or "failed to load weights file"
                        self._write_stdout(f"info string error loading weights: {reason}\n")
                elif opt_name in ("move overhead", "move_overhead", "moveoverhead"):
                    self.move_overhead = max(0.0, float(opt_val))
                    if self.time_manager is not None:
                        self.time_manager.move_overhead = self.move_overhead
                        self.time_manager.move_overhead_ms = self.move_overhead
                elif opt_name == "simulations":
                    try:
                        max_sims = (
                            getattr(self.mcts_config, "max_nodes", 25000)
                            if self.mcts_config is not None
                            else 25000
                        )
                        self.default_sims = max(1, min(max_sims, int(opt_val)))
                    except ValueError:
                        logger.debug("Invalid Simulations value: %s", opt_val)
                elif opt_name in ("cp_uct", "cpuct", "c_puct"):
                    self.c_puct = float(opt_val)
                    self.mcts_config.c_puct = self.c_puct
                    self._rebuild_mcts()
                elif opt_name == "multipv":
                    try:
                        self.multi_pv = max(1, min(10, int(opt_val)))
                    except ValueError:
                        logger.debug("Invalid MultiPV value: %s", opt_val)
                elif opt_name in ("uci_showwdl", "uci_show_wdl"):
                    self.show_wdl = opt_val.strip().lower() in ("true", "1", "yes", "on")
                elif opt_name in ("dirichletalpha", "dirichlet_alpha"):
                    self.dirichlet_alpha = max(0.0, min(1.0, float(opt_val)))
                    self.mcts_config.dirichlet_alpha = self.dirichlet_alpha
                    self._rebuild_mcts()
                elif opt_name in ("dirichletweight", "dirichlet_weight"):
                    self.dirichlet_weight = max(0.0, min(1.0, float(opt_val)))
                    self.mcts_config.dirichlet_weight = self.dirichlet_weight
                    self._rebuild_mcts()
                elif opt_name in ("virtualloss", "virtual_loss"):
                    self.virtual_loss = max(0, min(10, int(opt_val)))
                    self.mcts_config.virtual_loss = self.virtual_loss
                    self._rebuild_mcts()
                elif opt_name in ("adaptivecpuct", "adaptive_cpuct"):
                    self.adaptive_cpuct = opt_val.strip().lower() in ("true", "1", "yes", "on")
                    self.mcts_config.adaptive_cpuct = self.adaptive_cpuct
                    self._rebuild_mcts()
                elif opt_name in ("mlhweight", "mlh_weight"):
                    self.mlh_weight = max(0.0, float(opt_val))
                    self.mcts_config.mlh_weight = self.mlh_weight
                    self._rebuild_mcts()
                elif opt_name in ("cpuctbase", "cpuct_base"):
                    self.cpuct_base = max(1.0, float(opt_val))
                    self.mcts_config.cpuct_base = self.cpuct_base
                    self._rebuild_mcts()
                elif opt_name in ("cpuctfactor", "cpuct_factor"):
                    self.cpuct_factor = max(0.0, float(opt_val))
                    self.mcts_config.cpuct_factor = self.cpuct_factor
                    self._rebuild_mcts()
                elif opt_name in ("rootowncpuct", "root_own_cpuct"):
                    self.root_own_cpuct = opt_val.strip().lower() in ("true", "1", "yes", "on")
                    self.mcts_config.root_own_cpuct = self.root_own_cpuct
                    self._rebuild_mcts()
                elif opt_name in ("cpuctatroot", "cpuct_root"):
                    self.cpuct_root = float(opt_val)
                    self.mcts_config.cpuct_root = self.cpuct_root
                    self._rebuild_mcts()
                elif opt_name in ("fpustrategy", "fpu_strategy"):
                    strategies = {"reduction": 0, "absolute": 1, "relative": 2}
                    key = opt_val.strip().lower()
                    if key in strategies:
                        self.fpu_strategy = strategies[key]
                        self.mcts_config.fpu_strategy = self.fpu_strategy
                        self._rebuild_mcts()
                    else:
                        logger.debug("Invalid FPUStrategy value: %s", opt_val)
                elif opt_name in ("fpuvalue", "fpu_value"):
                    self.fpu_value = float(opt_val)
                    self.mcts_config.fpu_value = self.fpu_value
                    self._rebuild_mcts()
                elif opt_name in ("fpu", "fpu_reduction", "fpureduction"):
                    self.fpu_reduction = float(opt_val)
                    self.mcts_config.fpu_reduction = self.fpu_reduction
                    self._rebuild_mcts()
                elif opt_name in ("reusetree", "reuse_tree"):
                    self.reuse_tree = opt_val.lower() in ("true", "1", "yes", "on")
                    self.mcts_config.reuse_tree = self.reuse_tree
                    self._rebuild_mcts()
                    self.last_engine_action = None
                    self.last_engine_move = None
                    self.prev_moves_at_search = None
                elif opt_name in (
                    "batchsize",
                    "batch_size",
                    "inferencebatchsize",
                    "inference_batch_size",
                ):
                    if opt_val.strip().lower() == "auto":
                        from python.hardware.profile import resolve_batch_size

                        self.batch_size = resolve_batch_size(
                            "auto", workload="uci", device=self.device
                        )
                    else:
                        self.batch_size = max(1, min(64, int(opt_val)))
                    self.search_mode = "serial" if self.batch_size == 1 else "batched"
                    self.mcts_config.batch_size = self.batch_size
                    self._rebuild_mcts()
                elif opt_name == "device":
                    self.device = resolve_device(opt_val)
                    if self.checkpoint_path:
                        self._load_model(self.checkpoint_path)
                elif opt_name == "searchmode":
                    from python.eval.match_runner import check_search_mode

                    mode = check_search_mode(opt_val.lower())
                    self.search_mode = mode
                    if mode == "serial":
                        self.batch_size = 1
                    elif mode == "batched" and self.batch_size <= 1:
                        from python.hardware.profile import resolve_batch_size

                        self.batch_size = resolve_batch_size(
                            "auto", workload="uci", device=self.device
                        )
                        if self.batch_size <= 1:
                            self.batch_size = 8
                    self.mcts_config.batch_size = self.batch_size
                    self._rebuild_mcts()
                elif opt_name == "ownbook":
                    self.use_book = opt_val.lower() in ("true", "1", "yes", "on")
                    if self.opening_book:
                        self.opening_book.enabled = self.use_book
                    else:
                        self._init_opening_book()
                elif opt_name == "bookfile":
                    self.book_path = opt_val
                    self._init_opening_book()
                elif opt_name == "bookpolicy":
                    self.book_policy = opt_val.lower()
                    if self.opening_book:
                        self.opening_book.policy = self.book_policy
                elif opt_name == "bookmaxply":
                    try:
                        self.book_max_ply = max(2, min(100, int(opt_val)))
                        if self.opening_book:
                            self.opening_book.max_depth_plies = self.book_max_ply
                        else:
                            self._init_opening_book()
                    except ValueError:
                        logger.debug("Invalid BookMaxPly value: %s", opt_val)
            except Exception as e:
                logger.debug("Failed parsing setoption: %s", e)

        elif cmd == "ucinewgame":
            if not self._wait_for_running_search():
                logger.error("Refusing 'ucinewgame' while a search has not finished")
                return True
            self.mcts.clear()
            self.mcts.reset_root()
            self.game = self.zeropawn_cpp.ChessGame()
            self.last_engine_action = None
            self.last_engine_move = None
            self.prev_moves_at_search = None
            self.prev_moves = []
            self.prev_base_ply = 0
            self.prev_fen = "startpos"

        elif cmd == "position":
            if not self._wait_for_running_search():
                logger.error("Refusing 'position' while a search has not finished")
                return True
            idx = 1
            moves_idx = None
            if "moves" in tokens:
                moves_idx = tokens.index("moves")

            current_fen = "startpos"
            if idx < len(tokens) and tokens[idx] == "startpos":
                new_game = self.zeropawn_cpp.ChessGame()
                current_fen = "startpos"
            elif idx < len(tokens) and tokens[idx] == "fen":
                end_fen = moves_idx if moves_idx is not None else len(tokens)
                fen_str = " ".join(tokens[idx + 1 : end_fen])
                try:
                    new_game = self.zeropawn_cpp.ChessGame(fen_str)
                except ValueError as e:
                    # Malformed or rule-illegal FEN (e.g. side not to move in
                    # check): the native layer rejects it with ValueError
                    # instead of crashing on king-capture move generation.
                    # Keep the previous game state and stay alive.
                    logger.error("Rejected invalid position FEN (%s): %s", e, fen_str)
                    return True
                current_fen = fen_str
            else:
                new_game = self.zeropawn_cpp.ChessGame()

            # Base ply from the bare position's own metadata, BEFORE any
            # moves suffix is replayed (remediation CR-07): fullmove N with
            # white to move is (N-1)*2 plies deep, black to move (N-1)*2 + 1.
            # This reflects the FEN's move number without inventing history;
            # replayed moves are added on top at book-lookup time.
            base_ply = (new_game.full_move_number() - 1) * 2 + (0 if new_game.side_to_move() else 1)

            new_moves: List[str] = []
            if moves_idx is not None:
                for move_uci in tokens[moves_idx + 1 :]:
                    try:
                        legal = new_game.is_legal(move_uci)
                    except Exception:
                        legal = False
                    if legal:
                        try:
                            new_game.make_move_uci(move_uci)
                            new_moves.append(move_uci)
                        except Exception as e:
                            logger.error(
                                "Failed to make move '%s' in position command: %s, rejecting position command",
                                move_uci,
                                e,
                            )
                            self._write_stdout(
                                f"info string rejected invalid move in position command: {move_uci}\n"
                            )
                            return True
                    else:
                        logger.error(
                            "Illegal move in position command: '%s', rejecting position command and keeping existing position",
                            move_uci,
                        )
                        self._write_stdout(
                            f"info string rejected illegal move in position command: {move_uci}\n"
                        )
                        return True

            # Check if subtree reuse can advance root to resulting position
            reused = False
            if (
                self.reuse_tree
                and self.last_engine_action is not None
                and self.last_engine_move is not None
                and self.prev_moves_at_search is not None
                and current_fen == self.prev_fen
                and len(new_moves) == len(self.prev_moves_at_search) + 2
                and new_moves[: len(self.prev_moves_at_search)] == self.prev_moves_at_search
                and new_moves[-2] == self.last_engine_move
            ):
                opp_move_str = new_moves[-1]
                temp_g = (
                    self.zeropawn_cpp.ChessGame()
                    if current_fen == "startpos"
                    else self.zeropawn_cpp.ChessGame(current_fen)
                )
                for m in self.prev_moves_at_search:
                    temp_g.make_move_uci(m)
                temp_g.make_move_uci(self.last_engine_move)
                opp_action = temp_g.string_to_action(opp_move_str)
                if opp_action >= 0:
                    reused = self.mcts.advance_root(self.last_engine_action, opp_action, new_game)

            if not reused:
                self.mcts.reset_root()

            self.game = new_game
            self.prev_fen = current_fen
            self.prev_moves = new_moves
            self.prev_base_ply = base_ply
            self.last_engine_action = None
            self.last_engine_move = None
            self.prev_moves_at_search = None

        elif cmd == "go":
            # S13-F05: the search-finish guard must precede ANY native game
            # access — this handler reads self.game below (side_to_move(), and
            # via _go_search_limits legal_moves_uci()/string_to_action())
            # while a live search walks those objects with the GIL released
            # (the module's own F-03 invariant). Waiting first also means a
            # `go` arriving during a stalled search is refused before any of
            # that happens.
            #
            # Wait for any in-flight search BEFORE mutating the ponder flags:
            # clearing _is_pondering first made a still-running ponder search
            # believe a ponderhit arrived (ZC-215); the ponder-flag mutation
            # further down still runs after this wait.
            if not self._wait_for_running_search():
                logger.error(
                    "Refusing 'go': previous search has not finished; its bestmove "
                    "will be emitted when it completes"
                )
                return True

            side = self.game.side_to_move()

            args = tokens[1:]
            arg_dict = {}
            # Parse by explicit UCI `go` keywords, not by "does the value start
            # with '-'": a negative clock (or a searchmoves list) desynchronized
            # the old heuristic and silently dropped wtime/btime (ZC-083).
            value_keywords = {
                "searchmoves",
                "wtime",
                "btime",
                "winc",
                "binc",
                "movestogo",
                "depth",
                "nodes",
                "mate",
                "movetime",
            }
            i = 0
            while i < len(args):
                k = args[i].lower()
                if k in ("infinite", "ponder"):
                    arg_dict[k] = True
                    i += 1
                elif k == "searchmoves":
                    moves: list[str] = []
                    i += 1
                    while i < len(args) and args[i].lower() not in value_keywords | {
                        "infinite",
                        "ponder",
                    }:
                        moves.append(args[i])
                        i += 1
                    arg_dict["searchmoves"] = moves
                elif k in value_keywords and i + 1 < len(args):
                    arg_dict[k] = args[i + 1]
                    i += 2
                else:
                    arg_dict[k] = True
                    i += 1

            sims, deadline_ms, infinite = self.allocate_time(arg_dict, side)
            # `go searchmoves` / `go depth` used to be parsed and then ignored
            # (`go depth 8` silently fell through to default_sims). They now
            # become real search limits, and anything MCTS cannot honour is
            # announced instead of silently dropped.
            root_moves, max_depth, limit_notes = self._go_search_limits(arg_dict)
            if infinite and max_depth > 0:
                limit_notes.append("depth: ignored for `go infinite`")
                max_depth = 0
            for note in limit_notes:
                self._write_stdout(f"info string {note}\n")

            if arg_dict.get("ponder"):
                self._is_pondering = True
                self._ponder_event.clear()
            else:
                self._is_pondering = False
                self._ponder_event.set()
            # Readiness contract: a designated model must be initialized before
            # a search runs (this also gives a GUI that skips isready one
            # bounded recovery attempt). A failed initialization must never
            # degrade into a silent uniform-policy search: fail closed with a
            # clear info string and the UCI null move (0000 — the standard
            # "no move" reply; no illegal move is ever produced). Model-less
            # configurations search as documented (uniform-policy evaluator).
            if not self._ensure_initialized("go"):
                reason = self._init_error or "initialization incomplete"
                logger.error("Refusing 'go': engine not initialized (%s)", reason)
                self._write_stdout(f"info string engine not initialized: {reason}\n")
                # Fail closed immediately. Waiting for a ponderhit here blocked
                # the single-threaded stdio loop forever because no search was
                # running to ever produce one (ZC-007).
                self._is_pondering = False
                self._ponder_event.set()
                self._write_stdout("bestmove 0000\n")
                return True
            self._start_search(sims, deadline_ms, root_moves, max_depth)

        elif cmd == "ponderhit":
            self._is_pondering = False
            self._ponder_event.set()

        elif cmd == "stop":
            # Honor stop promptly: the in-search abort predicate polls this
            # event every ~32 simulations; the search thread then emits
            # bestmove for the tree built so far.
            self._is_pondering = False
            self._stop_event.set()
            self._ponder_event.set()

        elif cmd == "quit":
            self._stop_search_thread()
            return False

        return True

    def run_stdio_loop(self) -> None:
        """Main stdio loop reading UCI protocol commands."""
        while not getattr(self, "_broken_pipe", False):
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                if not self.handle_line(line):
                    break
            except (EOFError, KeyboardInterrupt, BrokenPipeError):
                break
        self._stop_search_thread()


def main() -> int:
    """Entry point for standalone UCI engine executable."""
    try:
        engine = UCIEngine()
        engine.run_stdio_loop()
    except BrokenPipeError:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
