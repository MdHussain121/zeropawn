"""Stockfish value target generation and blending.

Calculates Stockfish evaluations at a fixed node limit, uses native
``UCI_ShowWDL`` probabilities when available (or converts centipawns to a
win/draw/loss distribution via :func:`centipawns_to_wdl`), and blends with the
recorded game outcome (:func:`blend_targets`, default 50/50):

  y_blended = 0.5 * [W, D, L]_sf + 0.5 * [W, D, L]_game
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional
import numpy as np

from python.data.dataset_contract import OUTCOME_UNAVAILABLE

logger = logging.getLogger(__name__)

_repo_root = Path(__file__).resolve().parent.parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))


def get_default_stockfish_path() -> Path:
    """Find Stockfish executable checking STOCKFISH_PATH, candidate binaries in tools/, or system PATH (ZC-053)."""
    env_sf = os.environ.get("STOCKFISH_PATH")
    if env_sf:
        p = Path(env_sf)
        if p.is_file():
            return p.resolve()

    tools_dir = _repo_root / "tools" / "stockfish"
    candidates = [
        tools_dir / "stockfish-windows-x86-64-modern.exe",
        tools_dir / "stockfish-windows-x86-64-avx2.exe",
        _repo_root / "tools" / "stockfish.exe",
        tools_dir / "stockfish.exe",
        tools_dir / "stockfish-windows-x86-64.exe",
        tools_dir / "stockfish",
        _repo_root / "tools" / "stockfish",
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()

    which_sf = shutil.which("stockfish")
    if which_sf:
        return Path(which_sf).resolve()

    # Nothing found: return the preferred candidate without an existence check;
    # callers (e.g. StockfishEvaluator) verify and raise FileNotFoundError.
    return tools_dir / "stockfish-windows-x86-64-avx2.exe"


DEFAULT_STOCKFISH_PATH = get_default_stockfish_path()


def centipawns_to_wdl(cp: float) -> tuple[float, float, float]:
    """Convert centipawn evaluation (from side to move) to calibrated WDL probabilities (ZC-068).

    Uses the calibrated Stockfish / Lichess sigmoid WDL model where
    draw probability approaches 1.0 in equal/drawn positions (cp -> 0)
    rather than being capped at 33.3%.
    """
    cp_clamped = max(-2000.0, min(2000.0, float(cp)))

    # Fallback logistic slope (S12-F02 calibration note): only the RATIO
    # a/b ~ 4.9265 of the Stockfish/Lichess WDL parameters (a = 371.66 cp,
    # b = 75.44 cp) is used, as a slope around cp = +100. So P(win) = 50%
    # at +1.00 pawn — NOT at a = 371.66 cp as the native Stockfish WDL
    # model `z = (a - cp) / b` would have it. This fallback therefore
    # carries a much heavier draw mass near equality than the native
    # UCI_ShowWDL path it substitutes for when native WDL is unavailable;
    # keep the two paths in mind when comparing blended value targets.
    a = 371.66
    b = 75.44
    ratio = a / b

    # Win and loss exponents:
    # At cp = 0: exp(ratio) ~ 137.9, P(win) = P(loss) ~ 0.0072, P(draw) ~ 0.9856
    z_w = max(-50.0, min(50.0, ratio * (1.0 - cp_clamped / 100.0)))
    z_l = max(-50.0, min(50.0, ratio * (1.0 + cp_clamped / 100.0)))

    p_win = 1.0 / (1.0 + math.exp(z_w))
    p_loss = 1.0 / (1.0 + math.exp(z_l))
    p_draw = max(0.0, 1.0 - p_win - p_loss)

    total = p_win + p_draw + p_loss
    w = p_win / total
    d = p_draw / total
    l = p_loss / total
    return (w, d, l)


def outcome_to_one_hot(outcome: int) -> np.ndarray:
    """Convert integer outcome (0=Win, 1=Draw, 2=Loss) to 3-class probability array."""
    arr = np.zeros(3, dtype=np.float32)
    if 0 <= outcome <= 2:
        arr[outcome] = 1.0
    return arr


def blend_targets(
    sf_wdl: tuple[float, float, float] | np.ndarray,
    outcome: int,
    is_syzygy: bool = False,
    blend_weight: float = 0.5,
) -> np.ndarray:
    """Blend Stockfish WDL target with game outcome using ``blend_weight``.

    When an exact Syzygy tablebase result is available (is_syzygy=True),
    tablebase targets must NOT be diluted by shallow heuristic search (SF-07, ZC-012).
    Unavailable outcomes (OUTCOME_UNAVAILABLE == 255) remain masked as [0, 0, 0]
    so unsupervised rows are never given a synthetic target.
    """
    if not (0.0 <= blend_weight <= 1.0):
        raise ValueError(f"blend_weight must be between 0.0 and 1.0, got {blend_weight}")
    if is_syzygy:
        if outcome == 0:  # Win
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        elif outcome in (1, 2, 3):  # Cursed win / Draw / Blessed loss -> Draw
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        elif outcome == 4:  # Loss
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        # An unmapped Syzygy outcome (e.g. the 255 unavailable sentinel) has no
        # tablebase label. Falling through used to label it with the shallow
        # Stockfish WDL and teach the net that a proven win is a draw (ZC-071).
        # Keep the row masked instead: never invent a label from a shallow
        # search for a tablebase-backed dataset.
        return np.zeros(3, dtype=np.float32)
    if outcome == OUTCOME_UNAVAILABLE:
        return np.zeros(3, dtype=np.float32)
    sf_arr = np.array(sf_wdl, dtype=np.float32)
    game_arr = outcome_to_one_hot(outcome)
    target = blend_weight * sf_arr + (1.0 - blend_weight) * game_arr
    target_sum = float(target.sum())
    if target_sum > 0:
        target = target / target_sum
    return target.astype(np.float32)


class StockfishEvaluator:
    """Persistent Stockfish UCI process evaluator with non-blocking readline timeouts."""

    def __init__(
        self,
        stockfish_path: Optional[Path | str] = None,
        threads: int = 1,
        hash_mb: int = 64,
        show_wdl: bool = True,
        multipv: int = 1,
    ) -> None:
        if stockfish_path is None:
            stockfish_path = get_default_stockfish_path()
        self.path = Path(stockfish_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Stockfish binary not found at {self.path}")

        self.show_wdl = bool(show_wdl)
        self.multipv = max(1, int(multipv))

        self._line_queue: queue.Queue[Optional[str]] = queue.Queue()
        self.proc = subprocess.Popen(
            [str(self.path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._reader_thread = threading.Thread(target=self._reader_worker, daemon=True)
        self._reader_thread.start()

        # S12-F01: a failed UCI handshake (broken/feature-poor binary, hung
        # engine) must not leak the spawned child process plus its pipes —
        # every failed construction used to leak one Stockfish process.
        try:
            self._send_cmd("uci")
            self._wait_for("uciok")
            self._send_cmd(f"setoption name Threads value {threads}")
            self._send_cmd(f"setoption name Hash value {hash_mb}")
            if self.show_wdl:
                self._send_cmd("setoption name UCI_ShowWDL value true")
            if self.multipv > 1:
                self._send_cmd(f"setoption name MultiPV value {self.multipv}")
            self._send_cmd("isready")
            self._wait_for("readyok")
        except BaseException:
            try:
                self.close()
            except Exception:
                logger.debug("cleanup after failed Stockfish handshake failed", exc_info=True)
            raise

    def is_alive(self) -> bool:
        """Return True if the underlying Stockfish process is running."""
        return bool(self.proc and self.proc.poll() is None)

    def _reader_worker(self) -> None:
        if not self.proc or not self.proc.stdout:
            return
        try:
            for line in iter(self.proc.stdout.readline, ""):
                self._line_queue.put(line.strip())
        except (OSError, ValueError):
            pass
        self._line_queue.put(None)

    def _readline(self, timeout: float = 10.0) -> Optional[str]:
        if not self.proc:
            return None
        # Fast exit if process died and no lines remain (ZC-067)
        if self.proc.poll() is not None and self._line_queue.empty():
            reader = getattr(self, "_reader_thread", None)
            if reader is not None and reader.is_alive():
                reader.join(timeout=0.2)
            if self._line_queue.empty():
                return None
        try:
            return self._line_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush_queue(self, max_drain: int = 10000) -> None:
        """Drain leftover lines from the reader queue to prevent stale output poisoning."""
        drained = 0
        while drained < max_drain:
            try:
                item = self._line_queue.get_nowait()
                if item is None:
                    # Put back sentinel EOF so subsequent calls recognize termination
                    self._line_queue.put(None)
                    break
                drained += 1
            except queue.Empty:
                break

    def recover_from_timeout(self) -> None:
        """Send stop and isready, draining all stdout until readyok is received (ZC-064)."""
        if self.is_alive():
            self._send_cmd("stop")
            self._send_cmd("isready")
            self._wait_for("readyok", timeout=5.0)
            self.flush_queue()

    def _send_cmd(self, cmd: str) -> None:
        if self.proc and self.proc.stdin:
            try:
                self.proc.stdin.write(cmd + "\n")
                self.proc.stdin.flush()
            except (OSError, BrokenPipeError):
                pass

    def _wait_for(self, target: str, timeout: float = 10.0) -> list[str]:
        lines = []
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if not self.is_alive() and self._line_queue.empty():
                break
            line = self._readline(timeout=max(0.1, timeout - (time.monotonic() - start)))
            if line is None:
                break
            lines.append(line)
            if target in line:
                return lines
        # Silence from the engine must be a hard error: the old fall-through
        # let a failed uciok/readyok handshake look successful (ZC-153).
        raise TimeoutError(
            f"Stockfish did not report {target!r} within {timeout:.1f}s (alive={self.is_alive()})"
        )

    def clear_hash(self) -> None:
        """Clear Stockfish transposition table for deterministic evaluations (ZC-187, SF-06)."""
        if self.is_alive():
            self._send_cmd("setoption name Clear Hash")
            self._send_cmd("isready")
            self._wait_for("readyok", timeout=5.0)
            self.flush_queue()

    @staticmethod
    def _parse_info_line(line_str: str) -> Optional[dict[str, Any]]:
        """Parse a UCI info line for multipv, score (cp/mate), native wdl, and pv move."""
        if not line_str.startswith("info ") or "score " not in line_str:
            return None
        parts = line_str.split()
        if "upperbound" in parts or "lowerbound" in parts:
            return None

        pv_idx = 1
        if "multipv" in parts:
            try:
                pv_idx = int(parts[parts.index("multipv") + 1])
            except (ValueError, IndexError):
                pv_idx = 1

        cp_val: Optional[float] = None
        try:
            score_pos = parts.index("score")
            score_type = parts[score_pos + 1]
            if score_type == "cp":
                cp_val = float(parts[score_pos + 2])
            elif score_type == "mate":
                mate_dist = int(parts[score_pos + 2])
                cp_val = 10000.0 if mate_dist > 0 else -10000.0
        except (ValueError, IndexError):
            pass

        if cp_val is None:
            return None

        wdl_val: Optional[tuple[float, float, float]] = None
        if "wdl" in parts:
            try:
                wdl_pos = parts.index("wdl")
                w_raw = float(parts[wdl_pos + 1])
                d_raw = float(parts[wdl_pos + 2])
                l_raw = float(parts[wdl_pos + 3])
                total = w_raw + d_raw + l_raw
                if total > 0:
                    wdl_val = (w_raw / total, d_raw / total, l_raw / total)
            except (ValueError, IndexError):
                pass

        move_uci: Optional[str] = None
        if "pv" in parts:
            try:
                pv_pos = parts.index("pv")
                if pv_pos + 1 < len(parts):
                    move_uci = parts[pv_pos + 1]
            except ValueError:
                pass

        return {
            "multipv": pv_idx,
            "cp": cp_val,
            "wdl": wdl_val,
            "move": move_uci,
            "depth": int(parts[parts.index("depth") + 1])
            if "depth" in parts and parts.index("depth") + 1 < len(parts) and parts[parts.index("depth") + 1].isdigit()
            else None,
        }

    def evaluate_fen_rich(
        self,
        fen: str,
        nodes: int = 50000,
        timeout: float = 30.0,
        clear_hash: bool = True,
    ) -> dict[str, Any]:
        """Evaluate a FEN position at fixed node count; returns cp, native wdl (if any), and MultiPV list."""
        if not self.is_alive():
            raise RuntimeError(
                f"Stockfish process is not running (exit code {self.proc.poll() if self.proc else 'unknown'})"
            )

        if clear_hash:
            self.clear_hash()

        self.flush_queue()
        self._send_cmd(f"position fen {fen}")
        self._send_cmd(f"go nodes {nodes}")

        pv_map: dict[int, dict[str, Any]] = {}
        bestmove_received = False
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if not self.is_alive() and self._line_queue.empty():
                raise RuntimeError("Stockfish process terminated unexpectedly during evaluation")
            remaining = max(0.05, timeout - (time.monotonic() - start))
            line_str = self._readline(timeout=min(0.2, remaining))
            if line_str is None:
                if not self.is_alive() and self._line_queue.empty():
                    raise RuntimeError("Stockfish process terminated unexpectedly during evaluation")
                continue

            parsed = self._parse_info_line(line_str)
            if parsed is not None:
                pv_idx = parsed["multipv"]
                prev = pv_map.get(pv_idx, {})
                same_depth = parsed.get("depth") is None or parsed.get("depth") == prev.get("depth")
                pv_map[pv_idx] = {
                    "multipv": pv_idx,
                    "cp": parsed["cp"],
                    "wdl": parsed["wdl"]
                    if parsed["wdl"] is not None
                    else (prev.get("wdl") if same_depth else None),
                    "move": parsed["move"]
                    if parsed["move"] is not None
                    else (prev.get("move") if same_depth else None),
                    "depth": parsed.get("depth"),
                }

            if line_str.startswith("bestmove"):
                bestmove_received = True
                break

        if not bestmove_received:
            self.recover_from_timeout()
            raise TimeoutError(f"Stockfish evaluation timed out after {timeout}s for FEN: {fen}")

        pvs = [pv_map[k] for k in sorted(pv_map)]
        best_pv = pv_map.get(1) or (pvs[0] if pvs else None)
        return {
            "cp": float(best_pv["cp"]) if best_pv is not None else 0.0,
            "wdl": best_pv["wdl"] if best_pv is not None else None,
            "pvs": pvs,
        }

    def evaluate_fen(
        self,
        fen: str,
        nodes: int = 50000,
        timeout: float = 30.0,
        clear_hash: bool = True,
    ) -> float:
        """Evaluate a FEN position at fixed node count; returns centipawns."""
        return float(
            self.evaluate_fen_rich(fen, nodes=nodes, timeout=timeout, clear_hash=clear_hash)["cp"]
        )

    def close(self) -> None:
        try:
            self._send_cmd("quit")
            self.proc.terminate()
            self.proc.wait(timeout=2.0)
        except (subprocess.TimeoutExpired, OSError, BrokenPipeError):
            try:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
            except (subprocess.SubprocessError, OSError):
                pass
        except Exception:
            pass
        finally:
            # Close the pipes we own; leaked handles accumulated one pair per
            # evaluator instance (ZC-154).
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except (OSError, ValueError):
                    pass

    def __enter__(self) -> StockfishEvaluator:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def make_stockfish_cache_key(
    fen_or_board: Any,
    move: Any = None,
    nodes: int = 10000,
) -> str:
    """Generate Stockfish cache key including halfmove clock for 50-move rule consistency (ZC-186, SF-05)."""
    import chess

    if isinstance(fen_or_board, str):
        board = chess.Board(fen_or_board)
    else:
        board = fen_or_board

    epd = board.epd(en_passant="pawns")
    hm = board.halfmove_clock
    if move is not None:
        move_str = move.uci() if hasattr(move, "uci") else str(move)
        return f"{epd}_{hm}_{move_str}_{nodes}"
    return f"{epd}_{hm}_pos_{nodes}"


def build_sparse_policy_target(
    fen: str,
    pvs: list[dict[str, Any]],
    temperature: float = 100.0,
) -> Optional[np.ndarray]:
    """Build a sparse soft policy target vector over MultiPV moves using softmax(cp / temperature)."""
    from python.constants import NUM_ACTIONS
    import zeropawn_cpp

    valid_pvs = [pv for pv in pvs if pv.get("move")]
    if not valid_pvs:
        return None

    max_cp = max(float(pv["cp"]) for pv in valid_pvs)
    temp = max(1e-6, float(temperature))

    cpp_game = zeropawn_cpp.ChessGame(fen)
    target = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for pv in valid_pvs:
        try:
            idx = zeropawn_cpp.move_to_index(cpp_game, pv["move"])
        except Exception:
            continue
        if 0 <= idx < NUM_ACTIONS:
            logit = max(-50.0, min(50.0, (float(pv["cp"]) - max_cp) / temp))
            target[idx] += math.exp(logit)

    total = float(target.sum())
    if total <= 0.0:
        return None
    target /= total
    return target


_WORKER_STATE: dict[str, Any] = {}


def _init_sf_worker(
    planes_path: str,
    num_samples: int,
    planes_shape: tuple[int, int, int],
    stockfish_path: str,
    threads: int,
    show_wdl: bool,
    multipv: int,
    hash_mb: int,
    node_limit: int,
    is_syzygy: bool,
    blend_weight: float,
    generate_policy_targets: bool,
    policy_temperature: float,
) -> None:
    """Initialize per-process StockfishEvaluator and read-only planes memmap."""
    import atexit

    planes_mm = np.memmap(
        planes_path,
        dtype=np.float32,
        mode="r",
        shape=(num_samples, *planes_shape),
    )
    sf = StockfishEvaluator(
        stockfish_path,
        threads=threads,
        show_wdl=show_wdl,
        multipv=multipv,
        hash_mb=hash_mb,
    )
    sf.__enter__()

    def _cleanup() -> None:
        try:
            sf.__exit__(None, None, None)
        except Exception:
            pass
        mm = getattr(planes_mm, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass

    atexit.register(_cleanup)
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "planes_mm": planes_mm,
            "sf": sf,
            "node_limit": node_limit,
            "is_syzygy": is_syzygy,
            "blend_weight": blend_weight,
            "generate_policy_targets": generate_policy_targets,
            "policy_temperature": policy_temperature,
        }
    )


def _eval_sf_chunk(
    items: list[tuple[int, int, int, bool]],
) -> list[tuple[int, tuple[float, float, float] | None, np.ndarray | None]]:
    """Evaluate a chunk of (idx, ply, outcome, is_white) in a worker process."""
    from python.data.fen_utils import decode_planes_to_fen

    st = _WORKER_STATE
    planes_mm = st["planes_mm"]
    sf: StockfishEvaluator = st["sf"]
    node_limit: int = st["node_limit"]
    is_syzygy: bool = st["is_syzygy"]
    blend_weight: float = st["blend_weight"]
    gen_pol: bool = st["generate_policy_targets"]
    pol_temp: float = st["policy_temperature"]

    results: list[tuple[int, tuple[float, float, float] | None, np.ndarray | None]] = []
    for idx, ply, outcome, is_white in items:
        planes = np.array(planes_mm[idx], dtype=np.float32)
        fen = decode_planes_to_fen(planes, is_white_to_move=is_white, ply=ply)
        try:
            res = sf.evaluate_fen_rich(fen, nodes=node_limit)
            sf_wdl = res["wdl"] if res["wdl"] is not None else centipawns_to_wdl(res["cp"])
            blended = blend_targets(
                sf_wdl, outcome, is_syzygy=is_syzygy, blend_weight=blend_weight
            )
            soft_pol = None
            if gen_pol and res["pvs"]:
                soft_pol = build_sparse_policy_target(fen, res["pvs"], temperature=pol_temp)
            results.append((idx, (float(blended[0]), float(blended[1]), float(blended[2])), soft_pol))
        except (TimeoutError, RuntimeError, ValueError):
            results.append((idx, None, None))
    return results


def generate_value_targets_for_dataset(
    data_dir: Path | str,
    stockfish_path: Path | str = DEFAULT_STOCKFISH_PATH,
    subset_size: int = 50000,
    node_limit: int = 50000,
    threads: int = 1,
    multipv: int = 1,
    show_wdl: bool = True,
    generate_policy_targets: bool = False,
    policy_temperature: float = 100.0,
    hash_mb: int = 64,
    blend_weight: float = 0.5,
    workers: int = 1,
    skip_opening_plies: int = 0,
    resume: bool = False,
    chunk_size: int = 256,
) -> None:
    """Generate Stockfish WDL targets (and optional MultiPV sparse soft policy targets) for a dataset.

    ``hash_mb`` is forwarded to the Stockfish engine's Hash option (audit
    2026-11-28 w4b NEW-BUG: the flag used to be accepted at the CLI surface
    but never reached the engine).
    """
    if not (0.0 <= blend_weight <= 1.0):
        raise ValueError(f"blend_weight must be between 0.0 and 1.0, got {blend_weight}")

    from concurrent.futures import ProcessPoolExecutor, as_completed
    from python.cli.common import print_warning
    from python.constants import BOARD_SIZE, NUM_ACTIONS, NUM_PLANES
    from python.data.dataset import BinaryChessDataset
    from python.data.dataset_validation import verify_receipt
    from python.data.fen_utils import decode_planes_to_fen

    dir_path = Path(data_dir)
    ds = BinaryChessDataset(dir_path)
    try:
        # S2-12 (2026-11-03): diagnostic script — consumption stays gate-free, but
        # a dataset without a valid validation receipt must be loudly flagged.
        _ok, _reasons, _rcpt = verify_receipt(dir_path, deep=False)
        if not _ok:
            print_warning(
                f"UNCERTIFIED DATA: stockfish_eval is consuming {dir_path} without a valid "
                f"validation receipt ({'; '.join(_reasons[:4])}). This consumption is not "
                "covered by any validation contract."
            )
        num_samples = len(ds)
        if num_samples == 0:
            print(f"Dataset {dir_path} has 0 samples; skipping target generation.")
            return

        is_syzygy = getattr(ds, "is_syzygy", False)
        outcomes_arr = np.array(ds.outcomes, dtype=np.uint8)
        moves_arr = np.array(ds.moves, dtype=np.int16)
        plies_arr = np.array(ds.plies, dtype=np.int16)
        planes_shape = tuple(int(x) for x in ds.planes.shape[1:])

        # Candidate indices (optionally skipping early opening plies masked by value loss)
        if skip_opening_plies > 0:
            eligible = np.flatnonzero(plies_arr >= skip_opening_plies)
        else:
            eligible = np.arange(num_samples, dtype=np.int64)

        target_subset = min(subset_size, len(eligible))

        print("=" * 60)
        print("STOCKFISH VALUE TARGET GENERATION")
        print(f"Dataset directory: {dir_path} ({num_samples} total samples)")
        print(f"Subset size:       {target_subset} positions")
        print(f"Node limit:        {node_limit} nodes/position")
        print(f"Threads:           {threads}")
        print(f"Workers:           {workers}")
        print(f"Hash (MB):         {hash_mb}")
        print(f"UCI_ShowWDL:       {show_wdl}")
        print(f"MultiPV:           {multipv}")
        print(f"Policy targets:    {generate_policy_targets}")
        print(f"Blend weight:      {blend_weight}")
        if skip_opening_plies > 0:
            print(f"Skip opening plies:< {skip_opening_plies}")
        print("=" * 60)

        # Pick deterministic random subset of indices without loading planes into RAM
        if target_subset == len(eligible):
            subset_indices = eligible
        else:
            rng = np.random.RandomState(42)
            subset_indices = rng.choice(eligible, size=target_subset, replace=False)
    finally:
        # Close all read-only memmap handles on dir_path before writing or replacing
        # target files (required on Windows to avoid PermissionError).
        ds.close()

    val_targets_path = dir_path / "value_targets.bin"
    val_targets_part = dir_path / "value_targets.bin.part"
    done_mask_part = dir_path / "value_targets.done.bin"
    policy_targets_path = dir_path / "policy_targets.bin"
    policy_targets_part = dir_path / "policy_targets.bin.part"

    val_targets: Optional[np.memmap] = None
    done_mask: Optional[np.memmap] = None
    policy_targets: Optional[np.memmap] = None
    planes_mm: Optional[np.memmap] = None
    succeeded = False

    try:
        resuming = (
            resume
            and val_targets_part.is_file()
            and done_mask_part.is_file()
            and val_targets_part.stat().st_size == num_samples * 3 * 4
            and done_mask_part.stat().st_size == num_samples
        )
        if resuming:
            val_targets = np.memmap(
                val_targets_part, dtype=np.float32, mode="r+", shape=(num_samples, 3)
            )
            done_mask = np.memmap(
                done_mask_part, dtype=np.uint8, mode="r+", shape=(num_samples,)
            )
            already_done = int(np.count_nonzero(done_mask[subset_indices]))
            print(f"Resuming from checkpoint: {already_done} / {target_subset} already evaluated.")
        else:
            # Vectorized initialization of all targets with pure game outcome
            val_targets = np.memmap(
                val_targets_part, dtype=np.float32, mode="w+", shape=(num_samples, 3)
            )
            done_mask = np.memmap(
                done_mask_part, dtype=np.uint8, mode="w+", shape=(num_samples,)
            )
            done_mask[:] = 0
            if is_syzygy:
                for i in range(num_samples):
                    outcome = int(outcomes_arr[i])
                    if 0 <= outcome <= 4:
                        val_targets[i] = blend_targets(
                            (0.0, 0.0, 0.0), outcome, is_syzygy=True, blend_weight=blend_weight
                        )
                    else:
                        val_targets[i] = (0.0, 0.0, 0.0)
            else:
                val_targets[:] = 0.0
                valid_mask = outcomes_arr <= 2
                valid_idx = np.flatnonzero(valid_mask)
                val_targets[valid_idx, outcomes_arr[valid_idx]] = 1.0
            val_targets.flush()
            done_mask.flush()

        if generate_policy_targets:
            pol_mode = "r+" if (resuming and policy_targets_part.is_file()) else "w+"
            policy_targets = np.memmap(
                policy_targets_part,
                dtype=np.float32,
                mode=pol_mode,
                shape=(num_samples, NUM_ACTIONS),
            )
            if pol_mode == "w+":
                policy_targets[:] = 0.0
                for i in range(num_samples):
                    mv = int(moves_arr[i])
                    if 0 <= mv < NUM_ACTIONS:
                        policy_targets[i, mv] = 1.0

        # Side-to-move resolution (audit SLQ-13): prefer the per-row stm sidecar;
        # ply parity is only valid for PGN-rooted game rows.
        stm_path = dir_path / "stm.bin"
        stms = np.fromfile(stm_path, dtype=np.uint8) if stm_path.is_file() else None
        if stms is not None and len(stms) < num_samples:
            raise RuntimeError(f"stm.bin has {len(stms)} entries, expected {num_samples}")

        if resuming:
            pending_mask = done_mask[subset_indices] == 0
            pending_indices = subset_indices[pending_mask]
        else:
            pending_indices = subset_indices

        total_pending = len(pending_indices)
        t_eval0 = time.monotonic()

        if total_pending == 0:
            print("All target positions already evaluated.")
        elif workers <= 1:
            planes_mm = np.memmap(
                dir_path / "planes.bin",
                dtype=np.float32,
                mode="r",
                shape=(num_samples, *planes_shape),
            )
            with StockfishEvaluator(
                stockfish_path, threads=threads, show_wdl=show_wdl, multipv=multipv, hash_mb=hash_mb
            ) as sf:
                for count, idx in enumerate(pending_indices):
                    idx = int(idx)
                    ply = int(plies_arr[idx])
                    outcome = int(outcomes_arr[idx])
                    is_white = bool(stms[idx]) if stms is not None else ply % 2 == 0
                    planes = np.array(planes_mm[idx], dtype=np.float32)
                    fen = decode_planes_to_fen(planes, is_white_to_move=is_white, ply=ply)

                    try:
                        res = sf.evaluate_fen_rich(fen, nodes=node_limit)
                        sf_wdl = (
                            res["wdl"] if res["wdl"] is not None else centipawns_to_wdl(res["cp"])
                        )
                        blended = blend_targets(
                            sf_wdl, outcome, is_syzygy=is_syzygy, blend_weight=blend_weight
                        )
                        val_targets[idx] = blended
                        if policy_targets is not None and res["pvs"]:
                            soft_pol = build_sparse_policy_target(
                                fen, res["pvs"], temperature=policy_temperature
                            )
                            if soft_pol is not None:
                                policy_targets[idx] = soft_pol
                    except (TimeoutError, RuntimeError, ValueError):
                        pass

                    done_mask[idx] = 1
                    if (count + 1) % 500 == 0 or (count + 1) == total_pending:
                        dt = max(1e-6, time.monotonic() - t_eval0)
                        rate = (count + 1) / dt
                        eta_s = (total_pending - (count + 1)) / max(1e-6, rate)
                        print(
                            f"Evaluated {count + 1} / {total_pending} positions "
                            f"({rate:.1f} pos/s, ETA {eta_s / 60:.1f}m)..."
                        )
                        if (count + 1) % 10000 == 0:
                            val_targets.flush()
                            done_mask.flush()
        else:
            planes_path_str = str(dir_path / "planes.bin")
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_sf_worker,
                initargs=(
                    planes_path_str,
                    num_samples,
                    planes_shape,
                    str(stockfish_path),
                    threads,
                    show_wdl,
                    multipv,
                    hash_mb,
                    node_limit,
                    is_syzygy,
                    blend_weight,
                    generate_policy_targets,
                    policy_temperature,
                ),
            ) as pool:
                # Stream chunks in bounded windows so we never queue millions of futures in RAM
                window = max(workers * 4, 32)
                done_count = 0
                next_log = 5000
                next_flush = 25000
                chunk_starts = range(0, total_pending, chunk_size)
                it_starts = iter(chunk_starts)

                def _submit_chunk(start: int):
                    sl = pending_indices[start : start + chunk_size]
                    payload = [
                        (
                            int(i),
                            int(plies_arr[int(i)]),
                            int(outcomes_arr[int(i)]),
                            bool(stms[int(i)]) if stms is not None else (int(plies_arr[int(i)]) % 2 == 0),
                        )
                        for i in sl
                    ]
                    return pool.submit(_eval_sf_chunk, payload)

                in_flight = set()
                for _ in range(window):
                    s = next(it_starts, None)
                    if s is None:
                        break
                    in_flight.add(_submit_chunk(s))

                while in_flight:
                    for fut in as_completed(in_flight):
                        in_flight.remove(fut)
                        chunk_res = fut.result()
                        for idx, blended_wdl, soft_pol in chunk_res:
                            if blended_wdl is not None:
                                val_targets[idx] = blended_wdl
                            if policy_targets is not None and soft_pol is not None:
                                policy_targets[idx] = soft_pol
                            done_mask[idx] = 1
                        done_count += len(chunk_res)

                        s = next(it_starts, None)
                        if s is not None:
                            in_flight.add(_submit_chunk(s))

                        if done_count >= next_log or done_count == total_pending:
                            dt = max(1e-6, time.monotonic() - t_eval0)
                            rate = done_count / dt
                            eta_s = (total_pending - done_count) / max(1e-6, rate)
                            print(
                                f"Evaluated {done_count} / {total_pending} positions "
                                f"({rate:.1f} pos/s, ETA {eta_s / 60:.1f}m)..."
                            )
                            while next_log <= done_count:
                                next_log += 5000
                        if done_count >= next_flush:
                            val_targets.flush()
                            done_mask.flush()
                            while next_flush <= done_count:
                                next_flush += 25000
                        break

        val_targets.flush()
        done_mask.flush()
        if policy_targets is not None:
            policy_targets.flush()
        succeeded = True
    finally:
        for mm in (val_targets, done_mask, policy_targets, planes_mm):
            if mm is not None:
                try:
                    mm.flush()
                except (ValueError, OSError):
                    pass
                if hasattr(mm, "_mmap") and mm._mmap is not None:
                    try:
                        mm._mmap.close()
                    except (AttributeError, ValueError, OSError):
                        pass
        del val_targets, done_mask, policy_targets, planes_mm

    if succeeded:
        val_targets_part.replace(val_targets_path)
        if done_mask_part.exists():
            try:
                done_mask_part.unlink()
            except OSError:
                pass
        print(f"\nSaved Stockfish blended value targets to {val_targets_path}")
        if generate_policy_targets and policy_targets_part.exists():
            policy_targets_part.replace(policy_targets_path)
            print(f"Saved Stockfish sparse soft policy targets to {policy_targets_path}")
    else:
        if not resume:
            for part_p in (val_targets_part, done_mask_part, policy_targets_part):
                if part_p.exists():
                    try:
                        part_p.unlink()
                    except OSError:
                        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stockfish value targets for a dataset.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing dataset.")
    parser.add_argument(
        "--stockfish",
        type=str,
        default=str(DEFAULT_STOCKFISH_PATH),
        help="Path to Stockfish binary.",
    )
    parser.add_argument(
        "--subset", type=int, default=50000, help="Number of positions to evaluate."
    )
    parser.add_argument(
        "--nodes",
        type=int,
        default=10000,
        help="Nodes per position (CLI default: 10000; library default: 50000).",
    )
    parser.add_argument("--threads", type=int, default=1, help="Stockfish threads.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel Stockfish worker processes.")
    parser.add_argument("--multipv", type=int, default=1, help="Stockfish MultiPV count.")
    parser.add_argument(
        "--no-wdl",
        action="store_false",
        dest="show_wdl",
        help="Disable native UCI_ShowWDL and use centipawns_to_wdl logistic fallback.",
    )
    parser.add_argument(
        "--policy-targets",
        action="store_true",
        default=False,
        help="Also generate sparse soft policy_targets.bin from MultiPV moves.",
    )
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=100.0,
        help="Softmax temperature (in centipawns) for MultiPV soft policy targets.",
    )
    parser.add_argument(
        "--hash-mb",
        type=int,
        default=64,
        help="Stockfish Hash table size in MB (forwarded to the engine's Hash option).",
    )
    parser.add_argument(
        "--skip-opening-plies",
        type=int,
        default=0,
        help="Skip positions with ply < N (already masked by value loss during training).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from existing value_targets.bin.part + value_targets.done.bin checkpoint.",
    )

    args = parser.parse_args()
    generate_value_targets_for_dataset(
        data_dir=args.data_dir,
        stockfish_path=args.stockfish,
        subset_size=args.subset,
        node_limit=args.nodes,
        threads=args.threads,
        multipv=args.multipv,
        show_wdl=args.show_wdl,
        generate_policy_targets=args.policy_targets,
        policy_temperature=args.policy_temperature,
        hash_mb=args.hash_mb,
        workers=args.workers,
        skip_opening_plies=args.skip_opening_plies,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
