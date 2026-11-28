"""Stockfish value target generation and blending.

Calculates Stockfish evaluations at a fixed node limit, converts centipawns
to a win/draw/loss distribution using a smooth logistic model, and blends 50/50
with the recorded game outcome.

Logistic Formula:
  P_win_raw  = 1.0 / (1.0 + exp(-cp / 200.0))
  P_loss_raw = 1.0 / (1.0 + exp(+cp / 200.0))
  P_draw_raw = 0.5 * exp(- (cp / 150.0)^2)
  S = P_win_raw + P_draw_raw + P_loss_raw
  W = P_win_raw / S,  D = P_draw_raw / S,  L = P_loss_raw / S

Blended Target:
  y_blended = 0.5 * [W, D, L]_sf + 0.5 * [W, D, L]_game
"""

from __future__ import annotations

import argparse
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

    # Stockfish / Lichess WDL model anchors
    # a: eval where win rate is 50%, b: scaling parameter
    # For standard material: a = 371.66, b = 75.44 => a/b ~ 4.9265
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
) -> np.ndarray:
    """Blend 50/50 Stockfish WDL target with game outcome.

    When an exact Syzygy tablebase result is available (is_syzygy=True),
    tablebase targets must NOT be diluted by shallow heuristic search (SF-07, ZC-012).
    For unknown/unlabelled outcomes (e.g. sentinel 255), normalizes so target sums to 1.0 (ZC-069).
    """
    if is_syzygy:
        if outcome == 0:  # Win
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        elif outcome in (1, 2, 3):  # Cursed win / Draw / Blessed loss -> Draw
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        elif outcome == 4:  # Loss
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        elif outcome <= 2:
            return outcome_to_one_hot(outcome)
    sf_arr = np.array(sf_wdl, dtype=np.float32)
    game_arr = outcome_to_one_hot(outcome)
    target = 0.5 * sf_arr + 0.5 * game_arr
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
                break
        return lines

    def clear_hash(self) -> None:
        """Clear Stockfish transposition table for deterministic evaluations (ZC-187, SF-06)."""
        if self.is_alive():
            self._send_cmd("setoption name Clear Hash")
            self._send_cmd("isready")
            if hasattr(self, "_wait_for"):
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
        }

    def evaluate_fen_rich(
        self,
        fen: str,
        nodes: int = 10000,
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
                pv_map[pv_idx] = {
                    "multipv": pv_idx,
                    "cp": parsed["cp"],
                    "wdl": parsed["wdl"] if parsed["wdl"] is not None else prev.get("wdl"),
                    "move": parsed["move"] if parsed["move"] is not None else prev.get("move"),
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
        nodes: int = 10000,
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
            except (subprocess.SubprocessError, OSError):
                pass
        except Exception:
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


def generate_value_targets_for_dataset(
    data_dir: Path | str,
    stockfish_path: Path | str = DEFAULT_STOCKFISH_PATH,
    subset_size: int = 50000,
    node_limit: int = 10000,
    threads: int = 1,
    multipv: int = 1,
    show_wdl: bool = True,
    generate_policy_targets: bool = False,
    policy_temperature: float = 100.0,
    hash_mb: int = 64,
) -> None:
    """Generate Stockfish WDL targets (and optional MultiPV sparse soft policy targets) for a dataset.

    ``hash_mb`` is forwarded to the Stockfish engine's Hash option (audit
    2026-11-28 w4b NEW-BUG: the flag used to be accepted at the CLI surface
    but never reached the engine).
    """
    from python.cli.common import print_warning
    from python.constants import NUM_ACTIONS
    from python.data.dataset import BinaryChessDataset
    from python.data.dataset_validation import verify_receipt
    from python.data.fen_utils import decode_planes_to_fen

    dir_path = Path(data_dir)
    ds = BinaryChessDataset(dir_path)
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
    target_subset = min(subset_size, num_samples)

    print("=" * 60)
    print("STOCKFISH VALUE TARGET GENERATION")
    print(f"Dataset directory: {dir_path} ({num_samples} total samples)")
    print(f"Subset size:       {target_subset} positions")
    print(f"Node limit:        {node_limit} nodes/position")
    print(f"Threads:           {threads}")
    print(f"Hash (MB):         {hash_mb}")
    print(f"UCI_ShowWDL:       {show_wdl}")
    print(f"MultiPV:           {multipv}")
    print(f"Policy targets:    {generate_policy_targets}")
    print("=" * 60)

    is_syzygy = getattr(ds, "is_syzygy", False)
    val_targets_path = dir_path / "value_targets.bin"
    # Initialize all targets with pure game outcome
    val_targets = np.memmap(val_targets_path, dtype=np.float32, mode="w+", shape=(num_samples, 3))
    for i in range(num_samples):
        outcome = int(ds.outcomes[i])
        val_targets[i] = blend_targets((0.0, 0.0, 0.0), outcome, is_syzygy=is_syzygy) if is_syzygy else outcome_to_one_hot(outcome)

    policy_targets = None
    policy_targets_path = dir_path / "policy_targets.bin"
    if generate_policy_targets:
        policy_targets = np.memmap(
            policy_targets_path, dtype=np.float32, mode="w+", shape=(num_samples, NUM_ACTIONS)
        )
        policy_targets[:] = 0.0
        for i in range(num_samples):
            mv = int(ds.moves[i])
            if 0 <= mv < NUM_ACTIONS:
                policy_targets[i, mv] = 1.0

    # Side-to-move resolution (audit SLQ-13): prefer the per-row stm sidecar;
    # ply parity is only valid for PGN-rooted game rows.
    stm_path = dir_path / "stm.bin"
    stms = np.fromfile(stm_path, dtype=np.uint8) if stm_path.is_file() else None

    # Pick deterministic random subset of indices
    rng = np.random.RandomState(42)
    subset_indices = rng.choice(num_samples, size=target_subset, replace=False)

    with StockfishEvaluator(
        stockfish_path, threads=threads, show_wdl=show_wdl, multipv=multipv, hash_mb=hash_mb
    ) as sf:
        for count, idx in enumerate(subset_indices):
            idx = int(idx)
            ply = int(ds.plies[idx])
            outcome = int(ds.outcomes[idx])

            # Positions in first 10 plies get no value loss, but can still be evaluated
            is_white = bool(stms[idx]) if stms is not None else ply % 2 == 0
            planes = np.array(ds.planes[idx], dtype=np.float32)
            fen = decode_planes_to_fen(planes, is_white_to_move=is_white, ply=ply)

            try:
                res = sf.evaluate_fen_rich(fen, nodes=node_limit)
                sf_wdl = res["wdl"] if res["wdl"] is not None else centipawns_to_wdl(res["cp"])
                blended = blend_targets(sf_wdl, outcome, is_syzygy=is_syzygy)
                val_targets[idx] = blended
                if policy_targets is not None and res["pvs"]:
                    soft_pol = build_sparse_policy_target(
                        fen, res["pvs"], temperature=policy_temperature
                    )
                    if soft_pol is not None:
                        policy_targets[idx] = soft_pol
            except (TimeoutError, RuntimeError, ValueError):
                pass

            if (count + 1) % 500 == 0 or (count + 1) == target_subset:
                print(f"Evaluated {count + 1} / {target_subset} positions...")

    val_targets.flush()
    print(f"\nSaved Stockfish blended value targets to {val_targets_path}")
    if policy_targets is not None:
        policy_targets.flush()
        print(f"Saved Stockfish sparse soft policy targets to {policy_targets_path}")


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
    parser.add_argument("--nodes", type=int, default=10000, help="Nodes per position.")
    parser.add_argument("--threads", type=int, default=1, help="Stockfish threads.")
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
    )


if __name__ == "__main__":
    main()
