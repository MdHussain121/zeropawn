"""Puzzle evaluation benchmark on a certified set of 1,000 Lichess puzzles (1200-1800).

Contract:
- Certified set of 1,000 Lichess puzzles (data/puzzles/eval_certified_1200_1800.csv).
- Verified disjoint from training datasets using post-move FENs (ZC-032).
- Multi-ply puzzle solving: requires correct moves across all player plies (ZC-033).
- Computes solve rate (fraction of puzzles where engine finds full solution).
"""

from __future__ import annotations

import copy
import csv
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union
import numpy as np
import torch
from python.model.chess_net import ChessNet
from python.constants import NUM_ACTIONS, NUM_PLANES, BOARD_SIZE

try:
    import zeropawn_cpp
except ImportError:
    zeropawn_cpp = None


from python.eval.match_runner import check_search_mode, require_serial_search


def _autocast_ctx(device: Any):
    """Device-agnostic autocast context.

    ``torch.amp.autocast`` rejects a device string with an index such as
    ``cuda:0``, which is exactly what a caller passing ``--device cuda:0``
    supplied (ZC-149).
    """
    if str(device).startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _plays_immediate_checkmate(game: Any, move_uci: str) -> bool:
    """True when *move_uci* delivers checkmate (an alternative forced mate).

    Puzzles list one canonical mating move, but any forced mate solves the
    position; exact UCI matching rejected equally valid mates such as Qa8# vs
    Qh8# (ZC-150).
    """
    try:
        probe = game.clone()
        probe.make_move_uci(move_uci)
        return bool(probe.is_checkmate())
    except Exception:
        return False


@dataclass
class Puzzle:
    puzzle_id: str
    fen: str
    opponent_move: str
    solution_move: str
    rating: int
    moves: list[str] = field(default_factory=list)


def load_puzzles(
    csv_path: Union[str, Path] = "data/puzzles/eval_certified_1200_1800.csv",
) -> list[Puzzle]:
    """Load puzzles from the CSV file, or all CSV files if a directory is given."""
    csv_path = Path(csv_path)
    if csv_path.is_dir():
        all_puzzles: list[Puzzle] = []
        for f in sorted(csv_path.glob("*.csv")):
            all_puzzles.extend(load_puzzles(f))
        return all_puzzles
    if not csv_path.exists():
        raise FileNotFoundError(f"Puzzle file not found at {csv_path}")

    puzzles: list[Puzzle] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if not row or len(row) < 4:
                continue
            puzzle_id = row[0]
            fen = row[1]
            moves = row[2].split()
            if len(moves) < 2:
                continue
            opp_move = moves[0]
            sol_move = moves[1]
            rating = int(row[3])
            puzzles.append(
                Puzzle(
                    puzzle_id=puzzle_id,
                    fen=fen,
                    opponent_move=opp_move,
                    solution_move=sol_move,
                    rating=rating,
                    moves=moves,
                )
            )
    return puzzles


def select_puzzle_subset(
    puzzles: list[Puzzle], max_puzzles: Optional[int] = None
) -> list[Puzzle]:
    """Sample puzzles uniformly across the rating distribution when max_puzzles is specified.

    ZC-110 / PUZZLE-06: Naive sequential slicing [:max_puzzles] selects only the lowest
    rating tier (e.g. 1200-1221) from sorted benchmark sets, producing unrepresentative
    inflated solve rates and leaving higher tiers untested.
    """
    if max_puzzles is None or max_puzzles <= 0 or len(puzzles) <= max_puzzles:
        return puzzles
    sorted_puzzles = sorted(puzzles, key=lambda p: (p.rating, p.puzzle_id))
    step = len(sorted_puzzles) / float(max_puzzles)
    return [sorted_puzzles[int(i * step)] for i in range(max_puzzles)]


def _select_best_legal_move(game: Any, probs: np.ndarray) -> Optional[str]:
    legal_moves = game.legal_moves_uci()
    best_move = None
    best_prob = -1.0
    for m in legal_moves:
        idx = zeropawn_cpp.move_to_index(game, m)
        if 0 <= idx < NUM_ACTIONS:
            prob = probs[idx]
            if prob > best_prob:
                best_prob = prob
                best_move = m
    return best_move


class PuzzleEvaluator:
    """Evaluates a neural network model on the fixed puzzle benchmark."""

    def __init__(
        self,
        model: ChessNet,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        puzzles: Optional[list[Puzzle]] = None,
        puzzle_csv_path: Union[str, Path] = "data/puzzles/eval_certified_1200_1800.csv",
        search_mode: str = "serial",
        batch_size: Union[int, str] = 16,
    ) -> None:
        if zeropawn_cpp is None:
            raise RuntimeError(
                "zeropawn_cpp extension module is not installed or compiled. "
                "Compile it first using 'python cli.py build compile' or 'cmake --build build'."
            )
        self.device = device
        try:
            first_param = next(model.parameters())
            model_device = str(first_param.device)
        except (StopIteration, AttributeError, TypeError):
            model_device = None
        if model_device is not None and not model_device.startswith(str(self.device)):
            self.model = copy.deepcopy(model).to(self.device)
        else:
            self.model = model
            self.model.to(self.device)
        self.model.eval()
        self.puzzles = puzzles if puzzles is not None else load_puzzles(puzzle_csv_path)
        self.search_mode = check_search_mode(search_mode)
        from python.hardware.profile import resolve_batch_size

        self.batch_size = resolve_batch_size(batch_size, workload="puzzles", default=16)

    @torch.no_grad()
    def evaluate_policy(
        self, batch_size: int = 128, max_puzzles: Optional[int] = None
    ) -> dict[str, float]:
        """Evaluate top-1 move match from the policy head (masked with legal moves)."""
        solved = 0
        skipped = 0
        puzzles_to_eval = select_puzzle_subset(self.puzzles, max_puzzles)
        total = len(puzzles_to_eval)
        if total == 0:
            return {"solve_rate": 0.0, "total": 0, "solved": 0, "skipped": 0}

        # Process in batches
        for i in range(0, total, batch_size):
            batch_puzzles = puzzles_to_eval[i : i + batch_size]
            games: list[zeropawn_cpp.ChessGame] = []
            valid_puzzles: list[Puzzle] = []

            for p in batch_puzzles:
                # Strict FEN gate (chess remediation 2026-11-01): a malformed
                # dataset row must skip the puzzle, not abort the batch —
                # same contract as commands_puzzles.py.
                try:
                    g = zeropawn_cpp.ChessGame(p.fen)
                except ValueError:
                    skipped += 1  # malformed row: not part of the denominator (ZC-205)
                    continue
                # Apply opponent move to reach puzzle position
                if g.is_legal(p.opponent_move):
                    g.make_move_uci(p.opponent_move)
                    games.append(g)
                    valid_puzzles.append(p)
                else:
                    skipped += 1

            if not games:
                continue

            # Encode states
            planes_list = [zeropawn_cpp.encode_state(g) for g in games]
            planes_tensor = torch.from_numpy(np.stack(planes_list)).to(self.device)
            if str(self.device).startswith("cuda"):
                planes_tensor = planes_tensor.to(memory_format=torch.channels_last)

            with _autocast_ctx(self.device):
                policy_logits, _ = self.model(planes_tensor)

            policy_probs = torch.softmax(policy_logits.float(), dim=-1).cpu().numpy()

            for j, (g, p) in enumerate(zip(games, valid_puzzles)):
                best_move = _select_best_legal_move(g, policy_probs[j])
                if best_move is None:
                    skipped += 1
                    continue

                puzzle_moves = (
                    p.moves if getattr(p, "moves", None) else [p.opponent_move, p.solution_move]
                )
                if best_move != puzzle_moves[1]:
                    if not _plays_immediate_checkmate(g, best_move):
                        continue
                    solved += 1  # alternative forced mate is still a solve (ZC-150)
                    continue

                if len(puzzle_moves) <= 2:
                    solved += 1
                    continue

                # ZC-033: Multi-ply puzzle solving across all player plies
                multi_solved = True
                curr_g = g.clone()
                curr_g.make_move_uci(best_move)

                for ply_idx in range(2, len(puzzle_moves), 2):
                    opp_m = puzzle_moves[ply_idx]
                    if not curr_g.is_legal(opp_m):
                        multi_solved = False
                        break
                    curr_g.make_move_uci(opp_m)

                    if ply_idx + 1 >= len(puzzle_moves):
                        break
                    expected_m = puzzle_moves[ply_idx + 1]

                    if not curr_g.legal_moves_uci():
                        multi_solved = False
                        break

                    pl = zeropawn_cpp.encode_state(curr_g)
                    t = torch.from_numpy(pl).unsqueeze(0).to(self.device)
                    if str(self.device).startswith("cuda"):
                        t = t.to(memory_format=torch.channels_last)
                    with _autocast_ctx(self.device):
                        lgt, _ = self.model(t)
                    probs = torch.softmax(lgt.float(), dim=-1).squeeze(0).cpu().numpy()

                    cand_best = _select_best_legal_move(curr_g, probs)
                    if cand_best is None:
                        multi_solved = False
                        break

                    if cand_best != expected_m:
                        multi_solved = False
                        break
                    curr_g.make_move_uci(cand_best)

                if multi_solved:
                    solved += 1

        effective_total = max(0, total - skipped)
        solve_rate = solved / effective_total if effective_total > 0 else 0.0
        return {
            "solve_rate": solve_rate,
            "solved": solved,
            "total": effective_total,
            "skipped": skipped,
        }

    def evaluate_mcts(
        self,
        num_simulations: int = 50,
        c_puct: float = 2.0,
        max_puzzles: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> dict[str, float]:
        """Evaluate puzzles using C++ MCTS search (deterministic, no noise)."""
        require_serial_search(self.search_mode, "PuzzleEvaluator.evaluate_mcts")
        solved = 0
        puzzles_to_eval = select_puzzle_subset(self.puzzles, max_puzzles)
        total = len(puzzles_to_eval)
        effective_batch_size = max(
            1, int(batch_size if batch_size is not None else self.batch_size)
        )

        mcts_config = zeropawn_cpp.MCTSConfig()
        mcts_config.c_puct = c_puct
        mcts_config.add_noise = False
        mcts_config.virtual_loss = 1
        mcts_config.fpu_reduction = 0.2
        mcts = zeropawn_cpp.MCTS(mcts_config)

        def eval_fn(game: zeropawn_cpp.Game):
            # Encode the passed C++ game directly (audit H-2): the former FEN
            # round-trip erased move history and zeroed the repetition plane.
            planes = zeropawn_cpp.encode_state(game)
            t = torch.from_numpy(planes).unsqueeze(0).to(self.device)
            if str(self.device).startswith("cuda"):
                t = t.to(memory_format=torch.channels_last)
            autocast_ctx = _autocast_ctx(self.device)
            with torch.no_grad():
                with autocast_ctx:
                    p_logits, v_wdl = self.model(t)
                p_probs = torch.softmax(p_logits.float(), dim=-1).squeeze(0).cpu().numpy()
                v_probs = torch.softmax(v_wdl.float(), dim=-1).squeeze(0).cpu().numpy()
                scalar_val = float(v_probs[0] - v_probs[2])
            # Array return (audit H-4): binding fast-paths numpy arrays.
            return (p_probs.astype(np.float32), scalar_val)

        def batched_eval_fn(batch_planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            n = int(batch_planes.shape[0])
            if n == 0:
                return (
                    np.zeros((0, NUM_ACTIONS), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                )
            t = torch.from_numpy(np.ascontiguousarray(batch_planes, dtype=np.float32))
            t = t.view(n, NUM_PLANES, BOARD_SIZE, BOARD_SIZE).to(self.device, non_blocking=True)
            if str(self.device).startswith("cuda"):
                t = t.to(memory_format=torch.channels_last)
            autocast_ctx = _autocast_ctx(self.device)
            with torch.no_grad():
                with autocast_ctx:
                    p_logits, v_wdl = self.model(t)
                policy = torch.softmax(p_logits.float(), dim=-1).cpu().numpy()
                wdl = torch.softmax(v_wdl.float(), dim=-1).cpu().numpy()
                values = (wdl[:, 0] - wdl[:, 2]).astype(np.float32)
            return policy.astype(np.float32), values

        for p in puzzles_to_eval:
            try:
                g = zeropawn_cpp.ChessGame(p.fen)
            except ValueError:
                continue  # malformed dataset row (strict FEN gate)
            puzzle_moves = (
                p.moves if getattr(p, "moves", None) else [p.opponent_move, p.solution_move]
            )
            if len(puzzle_moves) < 2:
                continue

            # ZC-033: Loop through all player plies; award credit only if correct at every turn
            solved_puzzle = True
            for ply_idx in range(0, len(puzzle_moves), 2):
                opp_m = puzzle_moves[ply_idx]
                if not g.is_legal(opp_m):
                    solved_puzzle = False
                    break
                g.make_move_uci(opp_m)

                if ply_idx + 1 >= len(puzzle_moves):
                    break
                expected_player_m = puzzle_moves[ply_idx + 1]

                mcts.clear()
                if self.search_mode == "batched":
                    res = mcts.search_batched(
                        g, num_simulations, effective_batch_size, batched_eval_fn
                    )
                else:
                    res = mcts.search(g, num_simulations, eval_fn)
                best_uci = g.action_to_string(res.best_action)

                if best_uci != expected_player_m:
                    if _plays_immediate_checkmate(g, best_uci):
                        break  # alternative forced mate counts as solved (ZC-150)
                    solved_puzzle = False
                    break
                if not g.is_legal(best_uci):
                    solved_puzzle = False
                    break
                g.make_move_uci(best_uci)

            if solved_puzzle:
                solved += 1

        solve_rate = solved / total if total > 0 else 0.0
        return {
            "solve_rate": solve_rate,
            "solved": solved,
            "total": total,
            "search_mode": self.search_mode,
            "batch_size": effective_batch_size if self.search_mode == "batched" else 1,
        }
