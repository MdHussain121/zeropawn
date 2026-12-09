"""Self-Play Worker for Concurrent AlphaZero-style Game Generation.

Contract Specifications:
- Each worker runs many concurrent games using C++ search (virtual loss, FPU, NN cache).
- Playout cap randomization (full-search e.g. 800 with p=0.25 vs fast-search e.g. 150 with p=0.75).
- Temperature: sample by visit count for the first 15-30 plies, then greedy (argmax).
- Root Dirichlet noise (alpha=0.3, weight=0.25 for chess; alpha=0.8 for connect4).
- Resignation: root value < -0.95 (RESIGN_THRESHOLD) for consecutive moves; disabled in 10% of games to measure false-resigns.
- Correct draw rules (50-move rule, 3-fold repetition, stalemate, insufficient material).
- Saved position schema:
  planes (32,8,8), visits (4672,), WDL outcome from THAT position's side to move,
  is_full_search (bool), model_version (int), game_id (uint64).
"""

from __future__ import annotations

import logging
import queue
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

import zeropawn_cpp
from python.constants import BOARD_SIZE, NUM_ACTIONS, NUM_PLANES, STATE_SIZE
from python.constants import FAST_SIMS, FULL_SEARCH_PROB, FULL_SIMS, RESIGN_THRESHOLD
from python.selfplay.client import ShmInferenceClient
from python.selfplay.ipc import SharedMemoryPool
from python.selfplay.tb_adjudicate import TablebaseAdjudicator

logger = logging.getLogger(__name__)

# Track books that have already logged warnings to prevent spamming across concurrent workers
_WARNED_BOOK_PATHS: set[str] = set()

# Per-leaf plane layouts by state size. The batch pipeline stores rank-3 planes
# (the ``encode_state`` output shape) so ``np.stack`` yields the (N, C, H, W)
# rank-4 tensor the inference server requires; flat rows would crash the CUDA
# channels_last conversion (rank-2 tensor) in ``InferenceServer.predict_batch``.
_PLANE_LAYOUTS: Dict[int, Tuple[int, int, int]] = {
    STATE_SIZE: (NUM_PLANES, BOARD_SIZE, BOARD_SIZE),  # chess
    126: (3, 6, 7),  # connect4
}


class InferenceError(RuntimeError):
    """Raised when an NN inference request cannot be served.

    A failed inference is NOT a neutral evaluation: handing back a uniform
    policy and value 0.0 silently poisons the search statistics of that game
    and the resulting training samples. Games that hit this error must be
    flagged invalid and excluded from the training data.
    """


class PendingEvaluation:
    """Public handle for one in-flight batched evaluation (audit S17-F07).

    Returned by :meth:`WorkerBatchAggregator.submit_synthetic` so measurement
    tools can issue bursts of requests without touching the aggregator's
    private ``pending`` list — the pending tuple arity changed under the old
    pending-poking bench stub (S17-F01) and every leftover-pending flush then
    died on IndexError. This handle is the supported contract.
    """

    __slots__ = ("res_box", "event")

    def __init__(self) -> None:
        # Contract mirror of evaluate_game_state's pending result box:
        # [policy, scalar_val, error, moves_left].
        self.res_box: List[Any] = [None, None, None, None]
        self.event = threading.Event()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until the evaluation is delivered; False on timeout."""
        return self.event.wait(timeout)

    def result(self) -> Tuple[np.ndarray, float]:
        """(policy, scalar value) once delivered.

        Raises TimeoutError when called before delivery and InferenceError
        when the flush failed (fail closed — a failed evaluation is never
        reported as a neutral one).
        """
        if not self.event.is_set():
            raise TimeoutError("Synthetic evaluation has not completed")
        res0, err = self.res_box[0], self.res_box[2]
        if isinstance(res0, BaseException):
            raise res0
        if err is not None:
            raise InferenceError(f"Leaf evaluation failed: {err}") from err
        return res0, self.res_box[1]


def resolve_opening_book_path(book_path: Optional[Union[str, Path]] = None) -> str:
    """Find the best available opening book file across CWD and REPO_ROOT."""
    if book_path:
        p = Path(book_path)
        if p.is_file():
            return str(p)
        try:
            from python.cli.common import REPO_ROOT

            if (REPO_ROOT / p).is_file():
                return str(REPO_ROOT / p)
        except Exception:
            pass
        return str(book_path)

    candidates = [
        "data/openings/curated_book.json",
        "data/openings/opening_book.bin.json",
    ]
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    try:
        from python.cli.common import REPO_ROOT

        for cand in candidates:
            if (REPO_ROOT / cand).is_file():
                return str(REPO_ROOT / cand)
    except Exception:
        pass
    return "data/openings/curated_book.json"


@dataclass
class SavedPosition:
    """Record of a single position visited during self-play.

    Field naming contract (audit SR-15): ``visits`` holds the **normalized root
    visit distribution** of the MCTS search at this position (a probability
    vector summing to ~1.0), *not* raw visit counts. The shard that stores it is
    historically also named ``visits`` (``visits.bin``); renaming either would
    break buffer compatibility, so the semantic contract is documented here and
    enforced by insertion-time validation (finite, non-negative, sum ~= 1.0).
    """

    planes: np.ndarray  # shape: (C, H, W) float32
    visits: np.ndarray  # shape: (num_actions,) float32, normalized visit distribution
    outcome: int  # 0=Win, 1=Draw, 2=Loss (from side-to-move's perspective)
    is_full_search: bool  # bool
    model_version: int  # int
    game_id: int  # uint64
    # Adoption ADP-10/ADP-14 record-v3 fields. All optional so existing
    # producers (tools, fixtures) keep working unchanged; a missing
    # ``legal_mask`` is recorded as "unknown", never as "everything legal".
    legal_mask: Optional[np.ndarray] = None  # bool (num_actions,) before packing
    root_q: float = float("nan")
    best_q: float = float("nan")
    played_q: float = float("nan")
    plies_left: float = -1.0
    orig_q: float = float("nan")


# Explicit termination taxonomy (audit SR-16). "draw_other" is reserved for a
# position that is genuinely terminal but matches no enumerated draw rule; it
# must never be used for a game that was cut short (see "aborted").
TERMINATION_ABORTED = "aborted"


@dataclass
class GameSummary:
    """Telemetry summary of a completed self-play game."""

    game_id: int
    length_plies: int
    result: str  # "1-0", "0-1", "1/2-1/2", or "*" for aborted (no result)
    resigned: bool
    resigned_side_white: Optional[bool]
    would_have_resigned: (
        bool  # True if resign condition was met in a game where resign was disabled
    )
    is_false_resign: bool  # True if side met resign condition but ended up drawing or winning
    duration_sec: float
    total_simulations: int
    model_version: int
    moves: Optional[List[str]] = None
    termination_reason: str = "unknown"
    adjudicated: bool = False
    cut_ply: Optional[int] = None
    cut_piece_count: Optional[int] = None
    raw_wdl: Optional[int] = None
    would_have_resigned_side_white: Optional[bool] = None  # side that would have resigned
    # Explicit completion state (audit SR-01): True only when the game was cut
    # short by worker/aggregator shutdown before reaching a genuine end. An
    # aborted game has NO result, produces NO saved positions, and must never be
    # sunk into the replay buffer or counted as a draw.
    aborted: bool = False

    @property
    def completed(self) -> bool:
        """True when the game reached a genuine termination (not aborted)."""
        return not self.aborted


class WorkerBatchAggregator:
    """Thread-safe batch aggregator within a single worker process.

    Collects leaf evaluation requests from multiple concurrent game threads,
    batches them, and sends them to the InferenceClient.
    """

    def __init__(
        self,
        client: Any,
        max_batch_size: int = 64,
        max_wait_ms: float = 2.0,
        pipelined: bool = False,
        deterministic: bool = False,
    ) -> None:
        self.client = client
        self.deterministic = deterministic
        if self.deterministic:
            self.max_batch_size = 1
            self.max_wait_sec = 0.0
            self.pipelined = False
        else:
            self.max_batch_size = max_batch_size
            self.max_wait_sec = max_wait_ms / 1000.0
            self.pipelined = pipelined
        self.lock = threading.Lock()
        self.pending: List[Tuple[np.ndarray, List[Any], threading.Event, float]] = []
        self.cond = threading.Condition(self.lock)
        self.first_arrival_time: Optional[float] = None
        self.running = True
        self.last_model_version = 0
        self._window_lock = threading.Lock()
        self._window_wait_time_sec = 0.0
        self._window_wait_count = 0
        self.flush_timeout_count = 0
        self.flush_capacity_count = 0
        self.inference_failure_count = 0
        self.failed_flushes = 0
        self.failed_eval_requests = 0
        self.total_gil_eval_sec = 0.0
        self.total_gil_wait_sec = 0.0
        self.total_gil_dispatch_sec = 0.0
        self.total_eval_calls = 0
        # Adoption ADP-12: when the search has a nonzero MLH weight, ask the
        # inference protocol for a moves-left value and return it to C++ as the
        # third element of the evaluator tuple.
        self.mlh_enabled = False

        # Pipelined dispatcher queues and threads
        if self.pipelined:
            self.gpu_queue: queue.Queue[Any] = queue.Queue(maxsize=2)
            self.delivery_queue: queue.Queue[Any] = queue.Queue(maxsize=2)
            self._gpu_thread: Optional[threading.Thread] = None
            self._delivery_thread: Optional[threading.Thread] = None

    def evaluate_game_state(
        self, game: Any
    ) -> Union[Tuple[np.ndarray, float], Tuple[np.ndarray, float, Optional[float]]]:
        """Evaluator callback conforming to zeropawn::Evaluator."""
        t0 = time.perf_counter()
        # 1. Encode state
        if hasattr(game, "num_planes") and game.num_planes() == 3:
            # Connect4
            state = game.encode_state()
        else:
            # ChessGame
            state = zeropawn_cpp.encode_state(game)

        if self.deterministic:
            states = np.expand_dims(state, axis=0)
            with self.lock:
                p_probs, scalar_vals, version, mlh_vals = self._evaluate_batch_probs(
                    states, return_moves_left=self.mlh_enabled
                )
                self.last_model_version = version
                scalar_val = float(scalar_vals[0])
                policy = np.ascontiguousarray(p_probs[0], dtype=np.float32)
                if mlh_vals is None:
                    return policy, scalar_val
                return policy, scalar_val, float(mlh_vals[0])

        res_box: List[Any] = [None, None, None, None]  # [policy, scalar_val, error, moves_left]
        evt = threading.Event()

        self._enqueue_eval(state, res_box, evt)

        t_before_wait = time.perf_counter()
        if not evt.wait(timeout=60):
            raise InferenceError("Timed out waiting for batched inference result")
        t_after_wait = time.perf_counter()
        res0, res1, err = res_box[0], res_box[1], res_box[2]
        t_end = time.perf_counter()
        if isinstance(res0, BaseException):
            # Fail closed: the flush already logged the underlying error. This
            # game's search statistics are unusable; the caller must discard it.
            with self._window_lock:
                self.failed_eval_requests += 1
            raise res0

        if err is not None:
            raise InferenceError(f"Leaf evaluation failed: {err}") from err

        wait_elapsed = t_after_wait - t0
        gil_eval = (t_before_wait - t0) + (t_end - t_after_wait)
        with self._window_lock:
            self._window_wait_time_sec += wait_elapsed
            self._window_wait_count += 1
            self.total_gil_eval_sec += gil_eval
            self.total_gil_wait_sec += t_after_wait - t_before_wait
            self.total_eval_calls += 1
        if self.mlh_enabled:
            return res0, res1, float(res_box[3])
        return res0, res1

    def _enqueue_eval(
        self, state: np.ndarray, res_box: List[Any], evt: threading.Event
    ) -> None:
        """Enqueue one already-encoded state under the pending contract.

        Shared core of :meth:`evaluate_game_state` and :meth:`submit_synthetic`:
        pending tuples are ``(state, res_box[4 slots], event, arrival_time)``
        and a batch that reaches ``max_batch_size`` is flushed inline by the
        enqueuing thread (capacity flush).
        """
        need_flush = False
        batch_to_dispatch = None
        arr_time = time.perf_counter()
        with self.lock:
            if not self.pending:
                self.first_arrival_time = arr_time
            self.pending.append((state, res_box, evt, arr_time))
            need_flush = len(self.pending) >= self.max_batch_size
            if need_flush:
                if self.pipelined:
                    batch_to_dispatch = self.pending[: self.max_batch_size]
                    self.pending = self.pending[self.max_batch_size :]
                if not self.pending:
                    self.first_arrival_time = None
                else:
                    self.first_arrival_time = self.pending[0][3]
            elif len(self.pending) == 1:
                # Notify dispatcher so it can compute remaining wait time
                self.cond.notify()
        if need_flush:
            with self._window_lock:
                self.flush_capacity_count += 1
            if self.pipelined and batch_to_dispatch is not None:
                self.gpu_queue.put(batch_to_dispatch)
            else:
                self._flush_locked()

    def submit_synthetic(self, state: np.ndarray) -> PendingEvaluation:
        """Public synthetic-submit path for measurement/bench tools (S17-F01/F07).

        Enqueues one ALREADY-ENCODED state with the production pending
        contract and returns a :class:`PendingEvaluation` handle. Bench
        scripts must use this instead of appending to ``pending`` directly:
        the private tuple arity changed under the old stub (3-tuple ->
        ``(state, box[4], evt, arrival_time)``) and every flush that left
        items pending then died on ``IndexError``.
        """
        state = np.ascontiguousarray(state, dtype=np.float32)
        handle = PendingEvaluation()
        self._enqueue_eval(state, handle.res_box, handle.event)
        return handle

    def reset_window_counters(self) -> None:
        """Zero every telemetry counter (public S17-F07 accessor).

        Replaces the bench layer's inline eight-attribute resets (and the
        ``get_window_queue_wait_ms()`` call that was used purely for its
        resetting side effect): warm-up phases must not skew counted metrics.
        """
        with self._window_lock:
            self._window_wait_time_sec = 0.0
            self._window_wait_count = 0
            self.flush_timeout_count = 0
            self.flush_capacity_count = 0
            self.inference_failure_count = 0
            self.failed_flushes = 0
            self.failed_eval_requests = 0
            self.total_gil_eval_sec = 0.0
            self.total_gil_wait_sec = 0.0
            self.total_gil_dispatch_sec = 0.0
            self.total_eval_calls = 0

    def snapshot_counters(self) -> Dict[str, float]:
        """Atomic copy of every telemetry counter (public S17-F07 accessor)."""
        with self._window_lock:
            return {
                "window_wait_time_sec": self._window_wait_time_sec,
                "window_wait_count": self._window_wait_count,
                "flush_timeout_count": self.flush_timeout_count,
                "flush_capacity_count": self.flush_capacity_count,
                "inference_failure_count": self.inference_failure_count,
                "failed_flushes": self.failed_flushes,
                "failed_eval_requests": self.failed_eval_requests,
                "total_gil_eval_sec": self.total_gil_eval_sec,
                "total_gil_wait_sec": self.total_gil_wait_sec,
                "total_gil_dispatch_sec": self.total_gil_dispatch_sec,
                "total_eval_calls": self.total_eval_calls,
                "last_model_version": self.last_model_version,
            }

    def set_batching_limits(
        self,
        max_batch_size: Optional[int] = None,
        max_wait_ms: Optional[float] = None,
    ) -> None:
        """Public batching knobs (S17-F07): the bench layer mutated
        ``max_batch_size``/``max_wait_sec`` directly. Deterministic mode pins
        both (batch of one, no wait) and refuses changes.
        """
        if self.deterministic:
            raise ValueError("batching limits are pinned in deterministic mode")
        with self.lock:
            if max_batch_size is not None:
                if int(max_batch_size) < 1:
                    raise ValueError("max_batch_size must be >= 1")
                self.max_batch_size = int(max_batch_size)
            if max_wait_ms is not None:
                if float(max_wait_ms) < 0.0:
                    raise ValueError("max_wait_ms must be >= 0")
                self.max_wait_sec = float(max_wait_ms) / 1000.0
            self.cond.notify()

    def get_window_queue_wait_ms(self) -> float:
        """Returns and resets average queue wait time in ms since last call."""
        with self._window_lock:
            count = self._window_wait_count
            time_sec = self._window_wait_time_sec
            self._window_wait_count = 0
            self._window_wait_time_sec = 0.0
        if count == 0:
            return 0.0
        return (time_sec / count) * 1000.0

    def _fail_batch(self, batch: List[Any], exc: Exception) -> None:
        """Deliver an inference failure to every waiter in ``batch``.

        Genuine failures abort the affected searches with ``InferenceError``
        (audit M-3) instead of fabricating uniform policies and 0.0 values
        inside a running search: a failed inference must be distinguishable
        from a valid neutral evaluation so the affected games can be excluded
        from training data.
        """
        self.inference_failure_count += 1
        with self._window_lock:
            self.failed_flushes += 1
        for item in batch:
            item[1][0] = None
            item[1][1] = None
            item[1][2] = exc
            item[2].set()

    def _flush_locked(self) -> None:
        """Flush all pending requests to inference client synchronously.

        Takes a copy of the batch under lock, then releases the lock
        before performing the blocking ``evaluate_leaves`` RPC so game
        threads can keep enqueueing. Kept name for API compatibility;
        callers must NOT hold ``self.lock`` when calling.
        """
        with self.lock:
            if not self.pending:
                return
            batch = self.pending[: self.max_batch_size]
            self.pending = self.pending[self.max_batch_size :]
            if not self.pending:
                self.first_arrival_time = None
            else:
                self.first_arrival_time = self.pending[0][3]
        self._flush_batch(batch)

    @staticmethod
    def _logits_to_probs_and_values(
        p_logits: np.ndarray,
        w_logits: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute softmax policy probabilities and scalar WDL values on CPU."""
        p_logits = np.asarray(p_logits, dtype=np.float32)
        w_logits = np.asarray(w_logits, dtype=np.float32)

        w_max = np.max(w_logits, axis=-1, keepdims=True)
        w_exp = np.exp(w_logits - w_max)
        w_probs = w_exp / np.sum(w_exp, axis=-1, keepdims=True)

        # Stage-1B prior fix (Python only, C++ untouched): softmax over the
        # full 4672 policy logits. After the C++ mask+renormalize over legal
        # moves this is EXACTLY softmax-over-legal (common denominator
        # cancels), matching training and the UCI/match/puzzle paths. The C++
        # uniform fallback (p_sum <= 1e-8) can no longer fire on real
        # outputs (softmax entries are all positive).
        p_max = np.max(p_logits, axis=-1, keepdims=True)
        p_exp = np.exp(p_logits - p_max)
        p_probs = p_exp / np.sum(p_exp, axis=-1, keepdims=True)

        scalar_vals = w_probs[:, 0] - w_probs[:, 2]
        return p_probs, scalar_vals

    def _evaluate_batch_probs(
        self, states: np.ndarray, return_moves_left: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, int, Optional[np.ndarray]]:
        """Evaluate states, preferring on-device softmax when DirectInferenceClient is used.

        ``moves_left`` is the fourth element: ``None`` when it was not asked for,
        or when the peer did not send the channel (older inference protocol).
        """
        kwargs: Dict[str, Any] = {}
        if return_moves_left and self._supports_moves_left(self.client.evaluate_leaves):
            kwargs["return_moves_left"] = True

        server = getattr(self.client, "server", None)
        predict = getattr(server, "predict_probs_batch", None)
        if server is not None and callable(predict):
            if kwargs and self._supports_moves_left(predict):
                server_kwargs: Dict[str, Any] = {"return_moves_left": True}
            else:
                server_kwargs = {}
            out = predict(states, **server_kwargs)
            if len(out) == 4:
                p_probs, scalar_vals, version, mlh_vals = out
            else:
                p_probs, scalar_vals, version = out
                mlh_vals = None
            if version < 0:
                raise RuntimeError(
                    f"Inference server encountered an error (model_version={version})"
                )
            return p_probs, scalar_vals, version, mlh_vals

        out = self.client.evaluate_leaves(states, **kwargs)
        if len(out) == 4:
            p_logits, w_logits, version, mlh_vals = out
        else:
            p_logits, w_logits, version = out
            mlh_vals = None
        p_probs, scalar_vals = self._logits_to_probs_and_values(p_logits, w_logits)
        return p_probs, scalar_vals, version, mlh_vals

    @staticmethod
    def _supports_moves_left(callable_obj: Any) -> bool:
        """Whether an evaluator/client callable accepts ``return_moves_left``."""
        from python.selfplay.ipc import accepts_return_moves_left

        return accepts_return_moves_left(callable_obj)

    @staticmethod
    def _deliver_batch_results(
        batch: List[Any],
        p_probs: np.ndarray,
        scalar_vals: np.ndarray,
        mlh_vals: Optional[np.ndarray],
    ) -> None:
        """Write evaluated policy/value/moves-left outputs into each waiter's result box."""
        for i, item in enumerate(batch):
            policy = np.ascontiguousarray(p_probs[i], dtype=np.float32)
            item[1][0] = policy
            item[1][1] = float(scalar_vals[i])
            item[1][3] = None if mlh_vals is None else float(mlh_vals[i])
            item[2].set()

    def _flush_batch(self, batch: List[Any]) -> None:
        """Evaluate one snapshot batch and deliver results to its waiters."""
        t_flush0 = time.perf_counter()
        try:
            states = np.stack([item[0] for item in batch], axis=0)
            t_flush_pack = time.perf_counter() - t_flush0
            p_probs, scalar_vals, version, mlh_vals = self._evaluate_batch_probs(
                states, return_moves_left=self.mlh_enabled
            )
            t_unpack0 = time.perf_counter()
        except Exception as exc:
            logger.exception("Batched inference RPC failed; failing %d waiters", len(batch))
            self._fail_batch(batch, exc)
            return
        self.last_model_version = version

        self._deliver_batch_results(batch, p_probs, scalar_vals, mlh_vals)
        t_flush_unpack = time.perf_counter() - t_unpack0
        with self._window_lock:
            self.total_gil_dispatch_sec += t_flush_pack + t_flush_unpack

    def _gpu_worker_loop(self) -> None:
        """Stage 2: Batched GPU inference worker loop."""
        while self.running:
            try:
                batch = self.gpu_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if batch is None:
                self.gpu_queue.task_done()
                break

            t0 = time.perf_counter()
            try:
                states = np.stack([item[0] for item in batch], axis=0)
                t_pack = time.perf_counter() - t0
                p_probs, scalar_vals, version, mlh_vals = self._evaluate_batch_probs(
                    states, return_moves_left=self.mlh_enabled
                )
                self.last_model_version = version
                self.delivery_queue.put((batch, p_probs, scalar_vals, mlh_vals, t_pack))
            except Exception as exc:
                logger.exception("Batched inference failed in GPU worker loop; failing waiters")
                self._fail_batch(batch, exc)
            finally:
                self.gpu_queue.task_done()

    def _delivery_worker_loop(self) -> None:
        """Stage 3: CPU unboxing and result delivery worker loop."""
        while self.running:
            try:
                item_pkg = self.delivery_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item_pkg is None:
                self.delivery_queue.task_done()
                break

            batch, p_probs, scalar_vals, mlh_vals, t_pack = item_pkg
            t_unpack0 = time.perf_counter()
            try:
                self._deliver_batch_results(batch, p_probs, scalar_vals, mlh_vals)
            except Exception as exc:
                logger.exception("Unboxing failed in delivery worker loop; failing waiters")
                self._fail_batch(batch, exc)
            finally:
                t_unpack = time.perf_counter() - t_unpack0
                with self._window_lock:
                    self.total_gil_dispatch_sec += t_pack + t_unpack
                self.delivery_queue.task_done()

    def start_pipelined_workers(self) -> List[threading.Thread]:
        """Start Stage 2 (GPU) and Stage 3 (Delivery) background threads."""
        threads: List[threading.Thread] = []
        if self.pipelined:
            self._gpu_thread = threading.Thread(
                target=self._gpu_worker_loop, daemon=True, name="aggregator_gpu"
            )
            self._delivery_thread = threading.Thread(
                target=self._delivery_worker_loop, daemon=True, name="aggregator_delivery"
            )
            self._gpu_thread.start()
            self._delivery_thread.start()
            threads.extend([self._gpu_thread, self._delivery_thread])
        return threads

    def dispatcher_loop(self) -> None:
        """Background thread loop flushing batches on timeout."""
        while self.running:
            batch_to_dispatch = None
            needs_flush = False
            with self.lock:
                while self.running and not self.pending:
                    # Clamp wait to >= 0.5 ms so max_wait_ms=0 never busy-spins at 100% CPU.
                    self.cond.wait(timeout=max(self.max_wait_sec, 0.0005))

                if not self.running:
                    break

                if self.pending:
                    elapsed = (
                        time.perf_counter() - self.first_arrival_time
                        if self.first_arrival_time is not None
                        else self.max_wait_sec
                    )
                    remaining = self.max_wait_sec - elapsed
                    if remaining > 0 and len(self.pending) < self.max_batch_size:
                        self.cond.wait(timeout=remaining)
                        if not self.running:
                            break

                    if self.pending:
                        needs_flush = True
                        if self.pipelined:
                            batch_to_dispatch = self.pending[: self.max_batch_size]
                            self.pending = self.pending[self.max_batch_size :]
                        if not self.pending:
                            self.first_arrival_time = None
                        else:
                            self.first_arrival_time = self.pending[0][3]

            if needs_flush:
                with self._window_lock:
                    self.flush_timeout_count += 1
                try:
                    if self.pipelined and batch_to_dispatch is not None:
                        self.gpu_queue.put(batch_to_dispatch)
                    else:
                        self._flush_locked()
                except Exception:
                    logger.exception("Dispatcher flush failed")

    def stop(self) -> None:
        self.running = False
        if self.pipelined:
            # Drain and fail any pending batches in gpu_queue so waiters don't hang (audit ZC-078)
            while True:
                try:
                    batch = self.gpu_queue.get_nowait()
                except (queue.Empty, AttributeError):
                    break
                if batch is not None:
                    self._fail_batch(
                        batch,
                        InferenceError("WorkerBatchAggregator stopped before evaluation completed"),
                    )
                self.gpu_queue.task_done()

            # Drain and fail any pending packages in delivery_queue
            while True:
                try:
                    pkg = self.delivery_queue.get_nowait()
                except (queue.Empty, AttributeError):
                    break
                if pkg is not None:
                    batch = pkg[0]
                    self._fail_batch(
                        batch,
                        InferenceError("WorkerBatchAggregator stopped before evaluation completed"),
                    )
                self.delivery_queue.task_done()

            try:
                self.gpu_queue.put_nowait(None)
            except Exception:
                pass
            try:
                self.delivery_queue.put_nowait(None)
            except Exception:
                pass
        with self.lock:
            self.first_arrival_time = None
            for item in self.pending:
                # Wake waiters with an explicit failure (not fabricated
                # evaluations): half-played games are discarded by the game
                # runner instead of recorded with uniform-policy garbage.
                item[1][0] = None
                item[1][1] = None
                item[1][2] = InferenceError(
                    "WorkerBatchAggregator stopped before evaluation completed"
                )
                item[2].set()
            self.pending.clear()
            self.cond.notify_all()

    def evaluate_planes_batch(self, planes: Any) -> Tuple[Any, Any]:
        """Raw batch evaluator callback conforming to ``MCTS.search_batched``.

        Receives an ``(n, state_size)`` float32 array of encoded leaf planes
        and returns ``(policy (n, 4672) float32, values (n,) float32)``
        (audit H-1). Rows are reshaped to their rank-3 plane layout so the
        shared batch pipeline produces the rank-4 tensor the inference server
        requires (same convention as ``evaluate_game_state``); flat rows would
        crash the CUDA channels_last conversion on a rank-2 tensor. Legacy-batched
        searches share the aggregator's single inference stream with serial searches.
        """
        planes = np.ascontiguousarray(planes, dtype=np.float32)
        if planes.ndim != 2:
            raise ValueError(
                f"evaluate_planes_batch expects (n, state_size) planes, got shape {planes.shape}"
            )
        n = planes.shape[0]
        layout = _PLANE_LAYOUTS.get(int(planes.shape[1]))
        if layout is None:
            raise ValueError(
                f"evaluate_planes_batch: unknown state_size {planes.shape[1]}; "
                f"known layouts: {sorted(_PLANE_LAYOUTS.items())}"
            )
        rows = planes.reshape(n, *layout)

        arr_time = time.perf_counter()
        res_boxes: List[Tuple[List[Any], threading.Event]] = [
            ([None, None, None, None], threading.Event()) for _ in range(n)
        ]
        items: List[Tuple[Any, List[Any], threading.Event, float]] = [
            (rows[i], res_boxes[i][0], res_boxes[i][1], arr_time) for i in range(n)
        ]
        full_batches: List[List[Any]] = []
        with self.lock:
            if items:
                if not self.pending:
                    self.first_arrival_time = arr_time
                self.pending.extend(items)
                if len(self.pending) >= self.max_batch_size:
                    n_full = len(self.pending) // self.max_batch_size
                    take = n_full * self.max_batch_size
                    full_batches = [
                        self.pending[k : k + self.max_batch_size]
                        for k in range(0, take, self.max_batch_size)
                    ]
                    self.pending = self.pending[take:]
                    if not self.pending:
                        self.first_arrival_time = None
                    else:
                        self.first_arrival_time = self.pending[0][3]
            if self.pending:
                self.cond.notify()

        if full_batches:
            with self._window_lock:
                self.flush_capacity_count += len(full_batches)
            for batch in full_batches:
                if self.pipelined:
                    self.gpu_queue.put(batch)
                else:
                    self._flush_batch(batch)

        for res_box, evt in res_boxes:
            if not evt.wait(timeout=60):
                raise TimeoutError("Timed out waiting for batched inference result")
            err = res_box[2]
            if err is not None:
                raise InferenceError(f"Leaf evaluation failed: {err}") from err

        policies = np.stack([np.asarray(rb[0], dtype=np.float32) for rb, _ in res_boxes], axis=0)
        values = np.array([float(rb[1]) for rb, _ in res_boxes], dtype=np.float32)
        # Audit S08-F02: always return exactly (policy_array, value_array).
        # The ``search_batched`` binding hard-requires a 2-tuple ("batch_evaluator
        # must return (policy_array, value_array)"), and the legacy batched path
        # has no moves-left consumer — with ``mlh_enabled`` this used to return a
        # 3-tuple that made EVERY batched search raise RuntimeError (a permanent
        # invalid-game loop). The serial evaluator (evaluate_game_state) keeps
        # its (policy, value, moves_left) contract, which the C++ search accepts.
        return policies, values


def outcomes_from_result(
    raw_positions: List[Dict[str, Any]],
    white_won: Optional[bool],
    game_id: int,
) -> List[SavedPosition]:
    """Propagate one game result to its positions, mover-relative (audit SR-16).

    Exact contract (verified end-to-end by the 2026-10-31 self-play audit and
    pinned here as a pure, independently testable function):

    - ``white_won is None``  -> outcome 1 (Draw) for every position;
    - ``white_won == pos_is_white`` -> outcome 0 (Win for the side to move at
      that position);
    - otherwise -> outcome 2 (Loss for the side to move at that position).

    ``raw_positions`` entries must carry ``planes``, ``visits``, ``is_white``,
    ``is_full_search`` and ``model_version`` captured in the same iteration as
    the search at that position. The terminal position is never present (no
    move was made from it).
    """
    saved: List[SavedPosition] = []
    total_plies = len(raw_positions)
    for idx, raw in enumerate(raw_positions):
        pos_is_white = raw["is_white"]
        if white_won is None:
            outcome = 1  # Draw
        elif white_won == pos_is_white:
            outcome = 0  # Win for side to move
        else:
            outcome = 2  # Loss for side to move

        _lm = raw.get("legal_mask")
        packed_mask = (
            np.packbits(np.asarray(_lm, dtype=np.bool_), bitorder="little")
            if _lm is not None
            else None
        )
        saved.append(
            SavedPosition(
                planes=raw["planes"],
                visits=raw["visits"],
                outcome=outcome,
                is_full_search=raw["is_full_search"],
                model_version=raw["model_version"],
                game_id=game_id,
                legal_mask=packed_mask,
                root_q=float(raw.get("root_q", float("nan"))),
                orig_q=float(raw.get("orig_q", float("nan"))),
                # Moves left for the side to move at this position (ADP-13/14).
                plies_left=float(total_plies - 1 - idx),
            )
        )
    return saved


def _advance_trees(runner, action: int) -> None:
    """Adoption ADP-15: keep the searched subtree across plies (lc0-style).

    The search validates a retained root against the new position and rebuilds
    when it does not match, so a book move or a weight refresh degrades to a
    full rebuild instead of reusing a wrong tree.
    """
    if not bool(getattr(runner, "reuse_tree", True)):
        return
    new_state = getattr(runner, "game", None)
    if new_state is None:
        return
    for tree in (getattr(runner, "mcts", None), getattr(runner, "_mcts_no_noise", None)):
        advance = getattr(tree, "advance_root", None)
        if callable(advance):
            try:
                advance(int(action), new_state)
            except Exception:
                logger.debug("advance_root failed; tree will be rebuilt", exc_info=True)


class SelfPlayGame:
    """Simulates a single full self-play game with MCTS, temperature, and resignation."""

    def __init__(
        self,
        game_id: int,
        aggregator: WorkerBatchAggregator,
        game_type: str = "chess",
        full_search_sims: int = 400,
        fast_search_sims: int = 80,
        full_search_prob: float = FULL_SEARCH_PROB,
        temp_cutoff_range: Tuple[int, int] = (15, 30),
        resign_threshold: float = RESIGN_THRESHOLD,
        consecutive_resign_moves: int = 4,
        # Default 0.10 is the tool-path calibration (benchmarks/profiles); the
        # production RL launcher deliberately pins 0.15 (B2-era, as used for
        # the Oct-26 buffer). Audit S2-05: both values are intentional.
        disable_resign_prob: float = 0.10,
        dirichlet_alpha: float = 0.3,
        dirichlet_weight: float = 0.25,
        c_puct: float = 2.0,
        fpu_reduction: float = 0.2,
        virtual_loss: int = 1,
        max_plies: int = 400,
        ply_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
        tablebase_path: Optional[str] = None,
        tablebase_max_pieces: int = 5,
        allow_resignation: Optional[bool] = None,
        min_resign_ply: int = 30,
        on_sims: Optional[Callable[[int], None]] = None,
        seed: Optional[int] = None,
        search_mode: str = "serial",
        use_book: bool = True,
        book_path: Optional[str] = None,
        book_policy: str = "weighted_blend",
        book_max_ply: int = 30,
        mlh_weight: float = 0.0,
        reuse_tree: bool = True,
    ) -> None:
        self.game_id = game_id
        self.aggregator = aggregator
        self.game_type = game_type
        self.reuse_tree = bool(reuse_tree)
        from python.eval.match_runner import check_search_mode

        self.search_mode = check_search_mode(search_mode)
        self.full_search_sims = full_search_sims
        self.fast_search_sims = fast_search_sims
        self.full_search_prob = full_search_prob
        self.seed = seed
        if seed is not None:
            # Seeded run: the audited game-seed contract is
            # ``master_seed + game_id`` (worker._game_seed) — preserved exactly.
            self._rng = random.Random(seed)
            self._np_rng = np.random.default_rng(seed)
            mcts_seed = seed
        else:
            # Unseeded run (audit SR-12): per-game entropy-seeded streams.
            # Previously this aliased the global ``random``/``np.random``
            # module state, which every one of the 24 concurrent game threads
            # shared and mutated — games were not independent and one game's
            # draws shifted another's. Dedicated instances give each game its
            # own stream without affecting the seeded path.
            self._rng = random.Random()
            self._np_rng = np.random.default_rng()
            mcts_seed = self._rng.randint(1, 2**31 - 1)

        self.temp_cutoff = self._rng.randint(temp_cutoff_range[0], temp_cutoff_range[1])
        self.resign_threshold = resign_threshold
        self.consecutive_resign_moves = consecutive_resign_moves
        self.min_resign_ply = min_resign_ply
        # Resignation semantics (RL-02): `allow_resignation` is the FEATURE
        # switch; `disable_resign_prob` is the per-game calibration fraction
        # that must keep working when the feature is ON — otherwise the
        # false-resign instrumentation is dead code (the Oct 26 audit
        # finding). Per game:
        #   feature off  -> resignation never fires; every game logs
        #                   would-have-resigned (diagnostic mode),
        #   feature on   -> this game resigns unless sampled into the
        #                   calibration fraction (disable_resign_prob).
        self.resign_feature_enabled = bool(allow_resignation)
        if self.resign_feature_enabled:
            self.allow_resignation = self._rng.random() >= disable_resign_prob
        else:
            self.allow_resignation = False
        self.max_plies = max_plies
        self.ply_hook = ply_hook
        self.tablebase_path = tablebase_path
        self.tablebase_max_pieces = tablebase_max_pieces
        self.on_sims = on_sims
        self.adjudicator = (
            TablebaseAdjudicator.get_instance(tablebase_path, max_pieces=tablebase_max_pieces)
            if tablebase_path
            else None
        )

        # Opening book initialization (similar to uci_engine.py)
        self.use_book = use_book
        self.book_path = resolve_opening_book_path(book_path)
        self.book_policy = book_policy
        self.book_max_ply = book_max_ply
        self.book_plies = 0
        self.opening_book: Optional[Any] = None
        if self.use_book:
            try:
                from python.data.opening_book import OpeningBook

                # Book RNG comes from the game's own stream (SR-12): the
                # global module RNG is never consumed by game threads.
                book_seed = self.seed if self.seed is not None else self._rng.randint(1, 2**31 - 1)
                self.opening_book = OpeningBook(
                    book_path=self.book_path,
                    policy=self.book_policy,
                    max_depth_plies=self.book_max_ply,
                    seed=book_seed,
                    enabled=self.use_book,
                )
                if len(getattr(self.opening_book, "positions", {})) == 0:
                    if self.book_path not in _WARNED_BOOK_PATHS:
                        _WARNED_BOOK_PATHS.add(self.book_path)
                        logger.warning(
                            "Opening book at %s contains 0 positions; self-play starting from startpos",
                            self.book_path,
                        )
            except Exception as e:
                if str(self.book_path) not in _WARNED_BOOK_PATHS:
                    _WARNED_BOOK_PATHS.add(str(self.book_path))
                    logger.warning(
                        "Opening book initialization failed (%s); self-play starting from startpos",
                        e,
                    )
                self.opening_book = None

        # MCTS Config
        # Audit S08-F01: the ADP-12 moves-left selection weight must be set on
        # the config BEFORE the C++ MCTS objects are constructed — the C++
        # stores MCTSConfig by copy, so a post-construction mutation never
        # reaches the search (the MLH term silently stayed 0.0).
        self.mlh_weight = float(mlh_weight)
        self.mcts_config = zeropawn_cpp.MCTSConfig()
        self.mcts_config.c_puct = c_puct
        self.mcts_config.fpu_reduction = fpu_reduction
        self.mcts_config.virtual_loss = virtual_loss
        self.mcts_config.add_noise = True
        self.mcts_config.dirichlet_alpha = dirichlet_alpha
        self.mcts_config.dirichlet_weight = dirichlet_weight
        self.mcts_config.seed = mcts_seed
        self.mcts_config.mlh_weight = self.mlh_weight
        # LRU-bounded per-game cache (SR-03): replaces the old wholesale
        # clear() at 2048 entries — same memory envelope (~2048 x 18.7 KB per
        # game), but eviction is least-recently-used instead of forgetting
        # everything, so priors survive within a game.
        self.mcts_config.nn_cache_cap = 2048
        # Adoption ADP-15: tree reuse is ON for self-play; pass reuse_tree=False
        # to opt out cleanly on both C++ MCTS instances and _advance_trees.
        # The legacy ``search_batched`` entry point builds a fresh root per call
        # and refuses reuse_tree=true outright, so batched mode keeps it off.
        _reuse_tree = self.reuse_tree and self.search_mode != "batched"
        self.mcts_config.reuse_tree = _reuse_tree
        self.mcts = zeropawn_cpp.MCTS(self.mcts_config)
        self._mcts_with_noise = self.mcts
        no_noise_cfg = zeropawn_cpp.MCTSConfig()
        no_noise_cfg.c_puct = c_puct
        no_noise_cfg.fpu_reduction = fpu_reduction
        no_noise_cfg.virtual_loss = virtual_loss
        no_noise_cfg.add_noise = False
        no_noise_cfg.dirichlet_alpha = dirichlet_alpha
        no_noise_cfg.dirichlet_weight = dirichlet_weight
        no_noise_cfg.seed = mcts_seed
        no_noise_cfg.nn_cache_cap = 2048
        no_noise_cfg.reuse_tree = _reuse_tree
        # S08-F01: the no-noise tree must carry the same moves-left weight —
        # it serves the fast-search plies where the MLH term also applies.
        no_noise_cfg.mlh_weight = self.mlh_weight
        self._mcts_no_noise = zeropawn_cpp.MCTS(no_noise_cfg)

        # Game state
        if game_type == "chess":
            self.game = zeropawn_cpp.ChessGame()
        elif game_type == "connect4":
            self.game = zeropawn_cpp.Connect4()
        else:
            raise ValueError(f"Unknown game type: {game_type}")

        # Trajectory buffer
        self.raw_positions: List[Dict[str, Any]] = []
        self.ply = 0
        self.total_simulations = 0
        # Cache-occupancy snapshot published by the owning thread between
        # searches (remediation F-14); consumed by get_live_cache_stats().
        self._last_cache_entries = 0
        self.consecutive_low_root_white = 0
        self.consecutive_low_root_black = 0
        self.would_have_resigned = False
        self.would_have_resigned_side_white: Optional[bool] = None
        self.moves_uci: List[str] = []
        self._last_model_version = getattr(self.aggregator, "last_model_version", 0)

    def _try_adjudicate_tablebase(
        self,
    ) -> Optional[tuple[str, Optional[bool], Optional[int], Optional[int]]]:
        """Probe tablebase for the current position; return result tuple if adjudicated."""
        if (
            self.adjudicator is None
            or self.game_type != "chess"
            or self.game.is_terminal()
        ):
            return None
        probe_res, probe_meta = self.adjudicator.probe(self.game.get_fen())
        if probe_res is None:
            return None
        stm_white = self.game.side_to_move()
        if probe_res == 1:
            white_won: Optional[bool] = stm_white
            game_result = "1-0" if stm_white else "0-1"
        elif probe_res == -1:
            white_won = not stm_white
            game_result = "0-1" if stm_white else "1-0"
        else:
            white_won = None
            game_result = "1/2-1/2"
        return game_result, white_won, probe_meta.get("piece_count"), probe_meta.get("raw_wdl")

    def play_game(self) -> Tuple[List[SavedPosition], GameSummary]:
        """Play the full game to completion, resignation, or shutdown abort."""
        from python.eval.match_runner import assert_search_mode_supported

        assert_search_mode_supported(self.search_mode, "SelfPlayGame.play_game")
        start_time = time.perf_counter()
        resigned = False
        resigned_side_white = None
        adjudicated = False
        cut_ply: Optional[int] = None
        cut_piece_count: Optional[int] = None
        raw_wdl: Optional[int] = None
        game_result = "1/2-1/2"
        white_won: Optional[bool] = None

        while not self.game.is_terminal() and self.ply < self.max_plies and self.aggregator.running:
            is_white = (
                self.game.side_to_move()
                if self.game_type == "chess"
                else (self.game.current_player() == 1)
            )

            # Opening book lookup (before MCTS search; similar to uci_engine.py)
            # When ply < max_depth_plies and the book has a legal move, select it directly.
            # lookup() returns (uci_str, meta_dict) — NOT (chess.Move, meta).
            # We do NOT use get_move() (which returns chess.Move); instead we extract
            # the UCI string directly from the tuple and apply it.
            # ZC-169: Guard opening book lookups by game type (chess only; Connect4 has no opening book)
            if (
                self.game_type == "chess"
                and self.opening_book is not None
                and self.opening_book.enabled
                and self.ply < self.opening_book.max_depth_plies
            ):
                # Pass the exact ply: the C++ ChessGame FEN cannot reproduce the
                # move history, so deriving the ply from the position alone would
                # misreport depth for mid-game starts.
                book_res = self.opening_book.lookup(self.game, current_ply=self.ply)
                if book_res is not None:
                    book_uci_str, book_meta = book_res  # (uci_str, meta_dict)
                    # Verify the book move is still legal in the C++ game state
                    if self.game.is_legal(book_uci_str):
                        book_action = self.game.string_to_action(book_uci_str)
                        self.moves_uci.append(book_uci_str)
                        self.game.apply_action(book_action)
                        _advance_trees(self, book_action)
                        self.ply += 1
                        self.book_plies += 1

                        tb_outcome = self._try_adjudicate_tablebase()
                        if tb_outcome is not None:
                            adjudicated = True
                            cut_ply = self.ply
                            game_result, white_won, cut_piece_count, raw_wdl = tb_outcome
                            termination_reason = "tablebase_adjudication"
                            break
                        continue

            # 1. State encoding
            if self.game_type == "connect4":
                planes = self.game.encode_state()
            else:
                planes = zeropawn_cpp.encode_state(self.game)

            # 2. Playout cap randomization
            is_full_search = self._rng.random() < self.full_search_prob
            num_sims = self.full_search_sims if is_full_search else self.fast_search_sims
            # Noise governance (audit S08-F06): the dual-tree selection below is
            # the SINGLE noise mechanism. Writing ``self.mcts_config.add_noise``
            # here was dead code — the C++ trees read the config copy they were
            # constructed with — and it corrupted the Python-side observable.
            active_mcts = (
                self._mcts_no_noise
                if (not is_full_search and self.mcts is self._mcts_with_noise)
                else self.mcts
            )
            self.total_simulations += num_sims
            if self.on_sims is not None:
                self.on_sims(num_sims)

            # 3. MCTS Search (respect configured search_mode)
            # Purge MCTS neural evaluation cache if model weights updated (ZC-138)
            current_model_version = getattr(self.aggregator, "last_model_version", 0)
            if current_model_version > self._last_model_version:
                if hasattr(self.mcts, "clear"):
                    self.mcts.clear()
                if hasattr(self._mcts_no_noise, "clear"):
                    self._mcts_no_noise.clear()
                self._last_model_version = current_model_version

            if self.search_mode == "batched" and hasattr(active_mcts, "search_batched"):
                # Legacy batched entry point (audit H-1): the binding requires
                # four arguments — (game, sims, batch_size, batch_evaluator) —
                # where the evaluator receives an (n, state_size) plane array
                # and returns (policy (n, 4672), values (n,)).
                search_result = active_mcts.search_batched(
                    self.game,
                    num_sims,
                    max(1, int(self.aggregator.max_batch_size)),
                    self.aggregator.evaluate_planes_batch,
                )
            else:
                search_result = active_mcts.search(
                    self.game, num_sims, self.aggregator.evaluate_game_state
                )
            visit_distribution = np.array(search_result.action_visits, dtype=np.float32)
            root_value = search_result.root_value  # [-1, 1] from side-to-move's perspective
            # Publish cache telemetry from the owning thread (remediation F-14):
            # get_live_cache_stats() used to call mcts.cache_size() on *other*
            # threads' MCTS instances, reading a live unordered_map while its
            # owner mutates it GIL-free (formal data race). Sampling here —
            # between searches, on the thread that owns this MCTS — is safe and
            # costs one call per move.
            self._last_cache_entries = active_mcts.cache_size()
            # 4. Check resignation
            if root_value < self.resign_threshold:
                if is_white:
                    self.consecutive_low_root_white += 1
                else:
                    self.consecutive_low_root_black += 1
            else:
                if is_white:
                    self.consecutive_low_root_white = 0
                else:
                    self.consecutive_low_root_black = 0

            consecutive_low = (
                self.consecutive_low_root_white if is_white else self.consecutive_low_root_black
            )

            if consecutive_low >= self.consecutive_resign_moves and self.ply >= self.min_resign_ply:
                if self.allow_resignation:
                    resigned = True
                    resigned_side_white = is_white
                    white_won = not is_white
                    game_result = "0-1" if is_white else "1-0"
                    break
                else:
                    # Resignation disabled; record that resign threshold was reached
                    if not self.would_have_resigned:
                        self.would_have_resigned = True
                        self.would_have_resigned_side_white = is_white

            # 5. Move selection via Temperature
            legal_actions = self.game.legal_actions()
            if not legal_actions:
                break

            # Temperature exploration plies apply to searched moves (not burned by book moves)
            if (self.ply - self.book_plies) < self.temp_cutoff:
                # Sample proportionally to visits
                legal_probs = visit_distribution[legal_actions]
                sum_p = legal_probs.sum()
                if sum_p > 1e-6:
                    legal_probs = legal_probs / sum_p
                    chosen_action = int(self._np_rng.choice(legal_actions, p=legal_probs))
                else:
                    chosen_action = search_result.best_action
            else:
                # Greedy: argmax visits
                chosen_action = search_result.best_action

            # 6. Apply action and record position
            # Normalize MCTS visit counts into a probability distribution
            # before storing (SavedPosition.visits contract: finite, >=0, sum ~= 1.0).
            visit_sum = float(visit_distribution.sum(dtype=np.float64))
            if visit_sum > 0.0 and np.isfinite(visit_sum):
                normalized_visits = (visit_distribution / visit_sum).astype(np.float32, copy=False)
            else:
                normalized_visits = np.zeros_like(visit_distribution, dtype=np.float32)
                if legal_actions:
                    normalized_visits[legal_actions] = np.float32(1.0 / len(legal_actions))
                elif normalized_visits.size > 0:
                    normalized_visits.fill(np.float32(1.0 / normalized_visits.size))

            # Exact legal set; the buffer packs it to 584 bytes. Never derived
            # from visits (a visited-move mask is not the legal set).
            legal_mask_bits = None
            if legal_actions is not None:
                legal_mask_bits = np.zeros(NUM_ACTIONS, dtype=np.bool_)
                legal_mask_bits[np.asarray(legal_actions, dtype=np.int64)] = True

            current_version = self.aggregator.last_model_version
            self.raw_positions.append(
                {
                    "planes": planes,
                    "visits": normalized_visits,
                    "is_white": is_white,
                    "is_full_search": is_full_search,
                    "model_version": current_version,
                    "legal_mask": legal_mask_bits,
                    "root_q": float(root_value),
                    "orig_q": float(root_value),
                }
            )
            uci_str = self.game.action_to_string(chosen_action)
            self.moves_uci.append(uci_str)

            if self.ply_hook is not None:
                self.ply_hook(
                    {
                        "game_id": self.game_id,
                        "ply": self.ply,
                        "side_to_move": "white" if is_white else "black",
                        "root_value": float(root_value),
                        "search_type": "full" if is_full_search else "fast",
                        "num_sims": int(num_sims),
                        "uci_move": uci_str,
                    }
                )

            self.game.apply_action(chosen_action)
            _advance_trees(self, chosen_action)
            self.ply += 1

            tb_outcome = self._try_adjudicate_tablebase()
            if tb_outcome is not None:
                adjudicated = True
                cut_ply = self.ply
                game_result, white_won, cut_piece_count, raw_wdl = tb_outcome
                termination_reason = "tablebase_adjudication"
                break

        # ── Shutdown/abort detection (audit SR-01) ─────────────────────────
        # The play loop also exits when the aggregator stops serving
        # evaluations (aggregator.running == False) — the normal shutdown
        # path, most reliably triggered during the book phase where no
        # evaluation is awaited. Such a game has played < max_plies plies and
        # is not terminal: it has NO result. Before this guard it fell through
        # to the `draw_other` branch and its partial positions were sunk as
        # draw-labeled experience. A game that is already terminal or has
        # reached the ply cap when the stop arrives genuinely finished and
        # keeps its real result.
        aborted = bool(
            not resigned
            and not adjudicated
            and not self.aggregator.running
            and not self.game.is_terminal()
            and self.ply < self.max_plies
        )

        # Determine terminal result if not resigned and not adjudicated
        if aborted:
            # Explicit abort state: no result string exists for an unfinished
            # game ("*" is the standard PGN marker for "no result").
            termination_reason = TERMINATION_ABORTED
            game_result = "*"
        elif resigned:
            termination_reason = "resignation"
        elif adjudicated:
            termination_reason = "tablebase_adjudication"
        else:
            termination_reason = "unknown"
            if self.game_type == "chess":
                if self.game.is_checkmate():
                    # Checkmate: side that just moved delivered checkmate
                    # If current side to move is White, Black just checkmated White (Black won)
                    side_to_move = self.game.side_to_move()
                    white_won = not side_to_move
                    game_result = "0-1" if side_to_move else "1-0"
                    termination_reason = "checkmate"
                elif self.ply >= self.max_plies:
                    white_won = None
                    game_result = "1/2-1/2"
                    termination_reason = "max_plies_cap"
                elif self.game.is_stalemate():
                    white_won = None
                    game_result = "1/2-1/2"
                    termination_reason = "stalemate"
                elif self.game.is_50_move_rule():
                    white_won = None
                    game_result = "1/2-1/2"
                    termination_reason = "50_move_rule"
                elif self.game.is_repetition(2):
                    white_won = None
                    game_result = "1/2-1/2"
                    termination_reason = "repetition"
                elif self.game.is_insufficient_material():
                    white_won = None
                    game_result = "1/2-1/2"
                    termination_reason = "insufficient_material"
                else:
                    white_won = None
                    game_result = "1/2-1/2"
                    termination_reason = "draw_other"
            else:
                # Connect 4
                w = self.game.winner()
                if w == 1:
                    white_won = True
                    game_result = "1-0"
                    termination_reason = "connect4_win_1"
                elif w == 2:
                    white_won = False
                    game_result = "0-1"
                    termination_reason = "connect4_win_2"
                else:
                    white_won = None
                    game_result = "1/2-1/2"
                    termination_reason = "connect4_draw"

        # Check false-resignation rate (only meaningful for games that reached
        # a genuine end; an aborted game has no outcome to be false about).
        is_false_resign = False
        if self.would_have_resigned and not aborted:
            # If the side that would have resigned ended up drawing or winning
            if self.would_have_resigned_side_white:
                # White would have resigned
                if white_won is True or white_won is None:
                    is_false_resign = True
            else:
                # Black would have resigned
                if white_won is False or white_won is None:
                    is_false_resign = True

        # Assign outcome to each position from THAT position's side-to-move
        # perspective (0 = Win, 1 = Draw, 2 = Loss). An aborted game yields NO
        # saved positions: partial-game experience must never enter the buffer.
        saved_positions: List[SavedPosition] = (
            [] if aborted else outcomes_from_result(self.raw_positions, white_won, self.game_id)
        )

        duration = time.perf_counter() - start_time
        summary = GameSummary(
            game_id=self.game_id,
            length_plies=self.ply,
            result=game_result,
            resigned=resigned,
            resigned_side_white=resigned_side_white,
            would_have_resigned=self.would_have_resigned,
            would_have_resigned_side_white=self.would_have_resigned_side_white,
            is_false_resign=is_false_resign,
            duration_sec=duration,
            total_simulations=self.total_simulations,
            model_version=self.aggregator.last_model_version,
            moves=self.moves_uci,
            termination_reason=termination_reason,
            adjudicated=adjudicated,
            cut_ply=cut_ply,
            cut_piece_count=cut_piece_count,
            raw_wdl=raw_wdl,
            aborted=aborted,
        )

        return saved_positions, summary

    def close(self) -> None:
        """Release every C++ MCTS tree and NN evaluation cache this game owns."""
        # The game holds a second (noise-free) MCTS for deterministic play; it
        # kept its own tree and cache alive after close() (ZC-220).
        for attr in ("mcts", "_mcts_no_noise"):
            tree = getattr(self, attr, None)
            if tree is not None and hasattr(tree, "clear"):
                try:
                    tree.clear()
                except Exception:
                    pass


class SelfPlayWorker:
    """Manages many concurrent games within a worker process."""

    def __init__(
        self,
        worker_id: int,
        client: Any,
        num_concurrent_games: int = 24,
        game_type: str = "chess",
        full_search_sims: int = 400,
        fast_search_sims: int = 80,
        full_search_prob: float = FULL_SEARCH_PROB,
        temp_cutoff_range: Tuple[int, int] = (15, 30),
        resign_threshold: float = RESIGN_THRESHOLD,
        consecutive_resign_moves: int = 4,
        disable_resign_prob: float = 0.10,
        dirichlet_alpha: float = 0.3,
        dirichlet_weight: float = 0.25,
        c_puct: float = 2.0,
        fpu_reduction: float = 0.2,
        virtual_loss: int = 1,
        max_plies: int = 400,
        position_sink: Optional[Callable[[List[SavedPosition], GameSummary], None]] = None,
        ply_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
        tablebase_path: Optional[str] = None,
        tablebase_max_pieces: int = 5,
        allow_resignation: bool = False,
        min_resign_ply: int = 30,
        max_wait_ms: float = 1.5,
        pipelined: bool = False,
        search_mode: str = "serial",
        seed: Optional[int] = None,
        use_book: bool = True,
        book_path: Optional[str] = None,
        book_policy: str = "weighted_blend",
        book_max_ply: int = 30,
        mlh_weight: float = 0.0,
        deterministic: Optional[bool] = None,
    ) -> None:
        # Seeded runs are meant to be reproducible, but the default path kept
        # thread races, dynamic batching and bf16, so repeated seeded runs
        # diverged (ZC-037). None = auto: deterministic whenever a seed is given;
        # an explicit False still opts out.
        if deterministic is None:
            deterministic = seed is not None
        self.deterministic = deterministic
        self.search_mode = search_mode
        self.seed = seed
        self.worker_id = worker_id
        self.client = client
        if self.deterministic:
            num_concurrent_games = 1
            if hasattr(client, "server") and hasattr(client.server, "use_bfloat16"):
                client.server.use_bfloat16 = False
            # A seed alone was not enough: cuDNN autotuning, TF32 and a variable
            # CPU thread pool still perturbed float reductions, so two seeded
            # games diverged (ZC-037). Pin all three for deterministic runs.
            try:
                import torch as _torch

                if _torch.cuda.is_available():
                    _torch.backends.cudnn.deterministic = True
                    _torch.backends.cudnn.benchmark = False
                    _torch.backends.cuda.matmul.allow_tf32 = False
                    _torch.backends.cudnn.allow_tf32 = False
                    _torch.use_deterministic_algorithms(True, warn_only=True)
                _torch.set_num_threads(1)
            except Exception as _exc:  # pragma: no cover - environment dependent
                logger.warning("Could not fully pin deterministic execution: %s", _exc)
        self.max_wait_ms = max_wait_ms
        self.pipelined = pipelined
        from python.eval.match_runner import check_search_mode

        self.search_mode = check_search_mode(search_mode)
        # Task 3(a): Enforce concurrency cap at 24 unless free RAM stays above 3.0 GB
        if num_concurrent_games > 24:
            try:
                import psutil

                free_ram_gb = psutil.virtual_memory().available / (1024.0**3)
                if free_ram_gb < 3.0:
                    logger.warning(
                        "Concurrency cap of 24 enforced (requested %d, free RAM %.2f GB < 3.0 GB)",
                        num_concurrent_games,
                        free_ram_gb,
                    )
                    num_concurrent_games = 24
            except Exception:
                num_concurrent_games = 24
        self.num_concurrent_games = num_concurrent_games
        self.game_type = game_type
        self.full_search_sims = full_search_sims
        self.fast_search_sims = fast_search_sims
        self.full_search_prob = full_search_prob
        self.temp_cutoff_range = temp_cutoff_range
        self.resign_threshold = resign_threshold
        self.consecutive_resign_moves = consecutive_resign_moves
        self.disable_resign_prob = disable_resign_prob
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_weight = dirichlet_weight
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.virtual_loss = virtual_loss
        self.max_plies = max_plies
        self.position_sink = position_sink
        self.ply_hook = ply_hook
        self.tablebase_path = tablebase_path
        self.tablebase_max_pieces = tablebase_max_pieces
        self.allow_resignation = allow_resignation
        self.min_resign_ply = min_resign_ply
        self.use_book = use_book
        self.book_path = book_path
        self.book_policy = book_policy
        self.book_max_ply = book_max_ply

        self.aggregator = WorkerBatchAggregator(
            client=client,
            max_batch_size=1 if self.deterministic else num_concurrent_games,
            max_wait_ms=0.0 if self.deterministic else self.max_wait_ms,
            pipelined=False if self.deterministic else self.pipelined,
            deterministic=self.deterministic,
        )
        # Adoption ADP-12: the MLH selection term is opt-in, and it is what makes
        # this worker ask the inference protocol for a moves-left value. At 0 the
        # protocol response stays the historical 3-tuple.
        self.mlh_weight = float(mlh_weight)
        self.aggregator.mlh_enabled = self.mlh_weight > 0.0

        self.running = False
        self.game_counter = self.worker_id * 1_000_000
        self.threads: List[threading.Thread] = []
        self.total_games_played = 0
        self.invalid_games = 0
        # Shutdown-aborted games (audit SR-01): counted separately so an
        # operator can see how much of a stop's in-flight work was discarded.
        self.aborted_games = 0
        self.total_positions_generated = 0
        self.total_simulations = 0
        self.live_simulations = 0
        self.counter_lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._stopped = False
        self.active_games: Dict[int, SelfPlayGame] = {}

    def _sink_and_account(self, positions: list, summary: GameSummary, game_id: int) -> None:
        """Deliver a game's positions, then count it only if delivery succeeded.

        ZC-160: the counters used to be bumped before ``position_sink`` ran, so
        positions dropped by a raising sink were still reported as generated
        experience.
        """
        if self.position_sink is not None:
            try:
                self.position_sink(positions, summary)
            except Exception:
                logger.exception(
                    "Worker %d game %d position_sink callback raised exception; keeping game runner alive",
                    self.worker_id,
                    game_id,
                )
                return
        with self.counter_lock:
            self.total_games_played += 1
            self.total_positions_generated += len(positions)
            self.total_simulations += summary.total_simulations

    @staticmethod
    def accepts_for_sink(summary: GameSummary) -> bool:
        """Sink admission guard (audit SR-01, defense in depth).

        Only genuinely completed games may be sunk into the experience sink /
        replay buffer. An aborted game (shutdown mid-game) carries no result
        and no valid experience, so it is refused here even if a caller
        bypasses the runner-level counter check.
        """
        if getattr(summary, "aborted", False):
            return False
        if getattr(summary, "termination_reason", "") == TERMINATION_ABORTED:
            return False
        if getattr(summary, "length_plies", 0) <= 0:
            return False
        return True

    def get_live_cache_stats(self) -> Dict[str, Any]:
        """Report per-game NN-cache entries across all active games.

        Remediation F-14: this used to call ``g.mcts.cache_size()`` from the
        caller's thread while each game's owner thread could be mutating that
        cache GIL-free inside a search (formal data race on the underlying
        unordered_map). Game threads now publish their cache occupancy at a
        safe point between searches (``_last_cache_entries``), and this method
        only reads those plain Python attributes.
        """
        with self.counter_lock:
            games = list(self.active_games.values())
        cache_sizes = [int(getattr(g, "_last_cache_entries", 0)) for g in games]
        total_entries = sum(cache_sizes)
        est_bytes = total_entries * 18744
        return {
            "live_games": len(games),
            "total_cache_entries": total_entries,
            "max_game_cache_entries": max(cache_sizes) if cache_sizes else 0,
            "mean_game_cache_entries": float(np.mean(cache_sizes)) if cache_sizes else 0.0,
            "est_cache_mb": est_bytes / (1024.0 * 1024.0),
        }

    def _game_seed(self, game_id: int) -> Optional[int]:
        """Seed for one game.

        Every concurrent game gets its own seed (base seed + game id) so that a seeded
        run produces independent games instead of N copies of the same Dirichlet noise
        and temperature draws, while staying reproducible run-to-run.
        """
        if self.seed is None:
            return None
        return self.seed + game_id

    def _add_sims(self, n: int) -> None:
        with self.counter_lock:
            self.live_simulations += n

    def _game_runner_loop(self) -> None:
        """Loop run by each concurrent game thread."""
        thread_id = threading.get_ident()
        consecutive_inference_failures = 0
        while self.running:
            with self.counter_lock:
                if not self.running:
                    break
                self.game_counter += 1
                game_id = self.game_counter
            game = SelfPlayGame(
                game_id=game_id,
                aggregator=self.aggregator,
                game_type=self.game_type,
                full_search_sims=self.full_search_sims,
                fast_search_sims=self.fast_search_sims,
                full_search_prob=self.full_search_prob,
                temp_cutoff_range=self.temp_cutoff_range,
                resign_threshold=self.resign_threshold,
                consecutive_resign_moves=self.consecutive_resign_moves,
                disable_resign_prob=self.disable_resign_prob,
                dirichlet_alpha=self.dirichlet_alpha,
                dirichlet_weight=self.dirichlet_weight,
                c_puct=self.c_puct,
                fpu_reduction=self.fpu_reduction,
                virtual_loss=self.virtual_loss,
                max_plies=self.max_plies,
                ply_hook=self.ply_hook,
                tablebase_path=self.tablebase_path,
                tablebase_max_pieces=self.tablebase_max_pieces,
                allow_resignation=self.allow_resignation,
                min_resign_ply=self.min_resign_ply,
                on_sims=self._add_sims,
                search_mode=self.search_mode,
                seed=self._game_seed(game_id),
                use_book=self.use_book,
                book_path=self.book_path,
                book_policy=self.book_policy,
                book_max_ply=self.book_max_ply,
                # Adoption ADP-12 (audit S08-F01): the opt-in MLH term is set
                # on the game's MCTS configs BEFORE the C++ trees are
                # constructed (SelfPlayGame.__init__), because the C++ MCTS
                # stores its config by copy — a post-construction mutation
                # never reaches the search.
                mlh_weight=self.mlh_weight,
            )

            with self.counter_lock:
                self.active_games[thread_id] = game

            try:
                positions, summary = game.play_game()
                consecutive_inference_failures = 0
            except (TimeoutError, InferenceError) as e:
                # Fail closed (audit M-3): the game's samples are contaminated
                # by a failed or never-completed inference, so discard it and
                # keep the worker alive. On shutdown this is the normal
                # wake-up path. Persistent failures stay visible through the
                # aggregator's inference_failure_count/failed_flushes and the
                # invalid_games counter.
                if not self.running:
                    # A shutdown wake-up is not an invalid game: the search was
                    # cancelled, the game never produced a bad result (ZC-219).
                    with self.counter_lock:
                        self.aborted_games += 1
                    break
                consecutive_inference_failures += 1
                with self.counter_lock:
                    self.invalid_games += 1
                logger.warning(
                    "Game %d marked invalid after %s: %s (consecutive=%d)",
                    game_id,
                    type(e).__name__,
                    e,
                    consecutive_inference_failures,
                )
                backoff_sec = min(1.0, 0.01 * (2 ** min(consecutive_inference_failures - 1, 7)))
                time.sleep(backoff_sec)
                continue
            except Exception:
                # Unexpected errors must not silently emit partial samples either.
                with self.counter_lock:
                    self.invalid_games += 1
                if not self.running:
                    break
                logger.exception("Game %d raised unexpected error; marked invalid", game_id)
                continue
            finally:
                with self.counter_lock:
                    self.active_games.pop(thread_id, None)
                try:
                    game.close()
                except Exception:
                    pass

            # Shutdown-aborted game (audit SR-01 / S-2 remediation): the positions list is empty
            # by contract and the summary carries no result — it is NOT sunk,
            # NOT counted as a played game, and NEVER recorded as a draw.
            # Completed games immediately before shutdown are preserved if accepted for sink.
            if not self.accepts_for_sink(summary):
                with self.counter_lock:
                    self.aborted_games += 1
                logger.info(
                    "Game %d aborted by shutdown (%d plies, %d recorded positions discarded); "
                    "experience discarded",
                    game_id,
                    summary.length_plies,
                    len(getattr(game, "raw_positions", [])),
                )
                continue

            self._sink_and_account(positions, summary, game_id)

    def start(self) -> None:
        """Start batch aggregator and all concurrent game threads."""
        from python.eval.match_runner import assert_search_mode_supported

        assert_search_mode_supported(self.search_mode, "SelfPlayWorker.start")
        logger.info(
            "SelfPlayWorker %d starting: %d games [search_mode=%s]",
            self.worker_id,
            self.num_concurrent_games,
            self.search_mode,
        )
        self.running = True
        if self.deterministic:
            t = threading.Thread(target=self._game_runner_loop, daemon=True)
            t.start()
            self.threads.append(t)
        else:
            if self.aggregator.pipelined:
                self.threads.extend(self.aggregator.start_pipelined_workers())

            disp_thread = threading.Thread(target=self.aggregator.dispatcher_loop, daemon=True)
            disp_thread.start()
            self.threads.append(disp_thread)

            for _ in range(self.num_concurrent_games):
                t = threading.Thread(target=self._game_runner_loop, daemon=True)
                t.start()
                self.threads.append(t)

    def stop(self) -> None:
        """Signal all threads to stop.

        Idempotent and thread-safe (audit SR-01): repeated or concurrent
        shutdown requests (e.g. safety-stop + finally, or Ctrl+C racing the
        watchdog) must not double-join threads, re-wake the aggregator, or
        corrupt counters. The first caller performs the shutdown.
        """
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        self.running = False
        self.aggregator.stop()
        # A 1 s join was routinely too short for 24 in-flight games; clearing the
        # list then hid live threads while callers closed the replay buffer and
        # the MCTS memory they were still using (ZC-076).
        stragglers = []
        for t in self.threads:
            t.join(timeout=10.0)
            if t.is_alive():
                stragglers.append(t)
        if stragglers:
            logger.error(
                "Worker %s: %d/%d game threads still alive after the 10s shutdown grace; "
                "keeping their references (buffer close is unsafe)",
                self.worker_id,
                len(stragglers),
                len(self.threads),
            )
            self._straggler_threads = stragglers
            return
        self.threads.clear()


def run_worker_process(
    worker_id: int,
    shm_prefix: str,
    capacity: int,
    request_queue: Any,
    completion_event: Any,
    slot_range: range,
    position_queue: Any,
    stop_event: Any,
    num_concurrent_games: int = 24,
    game_type: str = "chess",
    full_search_sims: int = FULL_SIMS,
    fast_search_sims: int = FAST_SIMS,
    full_search_prob: float = FULL_SEARCH_PROB,
) -> None:
    """LEGACY multiprocessing entry point for a self-play worker process.

    Status (audit SR-17, retained intentionally): production runs a
    single-process, thread-based worker pool; nothing in ``scripts/`` or
    ``python/cli/`` constructs this entry point or the shared-memory client it
    depends on (``python.selfplay.ipc.SharedMemoryPool`` /
    ``python.selfplay.client.ShmInferenceClient``). It is kept — with its
    fail-closed semantics (games are discarded on inference failure, and the
    SR-01 abort guard applies here too) — because deleting live-looking
    infrastructure without proof of obsolescence is riskier than documenting
    it. If it is ever wired up again it must first be exercised by the
    concurrency tests in ``tests/test_selfplay_replay_remediation.py``.
    """
    logger.warning(
        "run_worker_process is a legacy, unexercised multiprocessing path "
        "(audit SR-17); production uses the in-process SelfPlayWorker"
    )
    shm_pool = SharedMemoryPool(name_prefix=shm_prefix, capacity=capacity, create=False)
    client = ShmInferenceClient(
        worker_id=worker_id,
        shm_pool=shm_pool,
        request_queue=request_queue,
        completion_event=completion_event,
        slot_range=slot_range,
    )

    def sink(positions: List[SavedPosition], summary: GameSummary):
        position_queue.put((positions, summary))

    worker = SelfPlayWorker(
        worker_id=worker_id,
        client=client,
        num_concurrent_games=num_concurrent_games,
        game_type=game_type,
        full_search_sims=full_search_sims,
        fast_search_sims=fast_search_sims,
        full_search_prob=full_search_prob,
        position_sink=sink,
    )

    worker.start()
    while not stop_event.is_set():
        time.sleep(0.1)

    worker.stop()
    shm_pool.close()
