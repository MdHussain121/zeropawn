"""Online error-driven learning: mines tactical mistakes from offline puzzles and trains live.

Features:
- Automatically downloads/streams Lichess puzzles if local CSV is missing or empty.
- Preserves eval benchmark hygiene (excludes benchmark IDs).
- Hard Example Mining: only trains on positions where the model made a mistake.
- Mini-batch gradient updates with policy cross-entropy + winning WDL value target.
- Immediate re-test verification (checks how many mistakes are resolved right after learning).
- Evaluates on the held-out benchmark before and after training to prove improvement.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
import zstandard
import chess

from python.model.chess_net import ChessNet
from python.constants import NUM_ACTIONS
import zeropawn_cpp

logger = logging.getLogger(__name__)

from python.cli.common import REPO_ROOT

LICHESS_PUZZLE_STREAM_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
# Absolute benchmark path derived from repo root (fixes cwd fragility, audit §1.5, §6.4).
DEFAULT_BENCHMARK_PATH = (
    REPO_ROOT / "data" / "puzzles" / "lichess_puzzles_1000_1200_1600.csv"
).resolve()
# Fallback: derive from module file if REPO_ROOT not set correctly
try:
    _mod_dir = Path(__file__).resolve().parent.parent.parent
    if not DEFAULT_BENCHMARK_PATH.is_absolute() or not DEFAULT_BENCHMARK_PATH.exists():
        DEFAULT_BENCHMARK_PATH = (
            _mod_dir / "data" / "puzzles" / "lichess_puzzles_1000_1200_1600.csv"
        ).resolve()
except Exception:
    pass


def _strip_ply_suffix(puzzle_id: str) -> str:
    """Drop a trailing ``_plyN`` shard suffix so expanded IDs stay quarantined (ZC-002)."""
    idx = puzzle_id.rfind("_ply")
    if idx != -1 and puzzle_id[idx + 4 :].isdigit():
        return puzzle_id[:idx]
    return puzzle_id


_QUARANTINE_CACHE: dict[tuple[tuple[str, int], ...], set[str]] = {}


def load_benchmark_quarantine_ids(
    benchmark_path: Optional[Union[str, Path]] = None,
) -> set[str]:
    """Load puzzle IDs to quarantine from all known benchmark files (ZC-026 / AUX-01).

    Explicitly quarantines any puzzle present in eval_puzzles.csv,
    certified_benchmark.csv, lichess_puzzles_1000_1200_1600.csv, or the specified
    benchmark_path, ensuring benchmark evaluation suites are never contaminated.
    """
    candidate_paths: list[Path] = []
    if benchmark_path:
        candidate_paths.append(Path(benchmark_path))
    if DEFAULT_BENCHMARK_PATH:
        candidate_paths.append(Path(DEFAULT_BENCHMARK_PATH))

    benchmark_names = [
        "eval_puzzles.csv",
        "eval_certified_1200_1800.csv",
        "certified_benchmark.csv",
        "lichess_puzzles_1000_1200_1600.csv",
    ]
    search_dirs = [
        REPO_ROOT / "data" / "puzzles",
        REPO_ROOT / "data",
    ]
    for d in search_dirs:
        for name in benchmark_names:
            p = (d / name).resolve()
            if p not in candidate_paths:
                candidate_paths.append(p)

    cache_key = tuple(
        (str(p), p.stat().st_mtime_ns if p.is_file() else -1) for p in candidate_paths
    )
    cached = _QUARANTINE_CACHE.get(cache_key)
    if cached is not None:
        return set(cached)

    exclude_ids: set[str] = set()
    for p in candidate_paths:
        if p.exists() and p.is_file():
            try:
                file_count = 0
                with open(p, "r", encoding="utf-8") as f:
                    for row in csv.reader(f):
                        if row and len(row) > 0 and row[0].strip() and row[0].strip() != "PuzzleId":
                            pid = row[0].strip()
                            if pid:
                                exclude_ids.add(pid)
                                file_count += 1
                logger.info("Quarantined %d puzzle IDs from benchmark file %s", file_count, p)
            except Exception as exc:
                logger.warning("Failed to load benchmark exclusions from %s: %s", p, exc)

    _QUARANTINE_CACHE[cache_key] = set(exclude_ids)
    return exclude_ids


@dataclass
class PuzzleItem:
    puzzle_id: str
    fen: str
    opponent_move: str
    solution_move: str
    rating: int
    theme: str = ""


def ensure_puzzle_dataset(
    csv_path: Union[str, Path],
    target_count: int = 5000,
    min_rating: int = 1200,
    max_rating: int = 2000,
    min_popularity: int = 50,
    min_plays: int = 30,
    max_rd: int = 100,
    benchmark_path: Optional[Path] = DEFAULT_BENCHMARK_PATH,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    upper_exclusive: bool = False,
) -> Path:
    """Ensure the puzzle dataset exists locally. If missing or incomplete, stream from Lichess."""
    path = Path(csv_path)

    # Load benchmark exclusions FIRST (before any early-return path) — fixes
    # the bypass at audit §1.5, §6.4 where pre-existing CSVs skipped exclusion (ZC-026).
    exclude_ids: set[str] = load_benchmark_quarantine_ids(benchmark_path)

    # Check existing file with exclusions applied
    if path.exists() and path.stat().st_size > 1000:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            existing_rows = [
                r for r in reader if r and len(r) > 0 and r[0].strip() not in exclude_ids
            ]
        existing_count = len(existing_rows)
        if existing_count >= target_count:
            logger.info(
                "Using existing puzzle dataset at %s (%d puzzles after exclusions, needed %d)",
                path,
                existing_count,
                target_count,
            )
            return path
        logger.info(
            "Found %d puzzles at %s after exclusions, need %d. Streaming more from Lichess...",
            existing_count,
            path,
            target_count,
        )
    else:
        logger.info("Puzzle dataset not found at %s. Streaming from Lichess...", path)

    path.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(
        LICHESS_PUZZLE_STREAM_URL,
        headers={"User-Agent": "ZeroPawn-MistakeLearner/1.0"},
    )

    collected_rows = []
    # If file exists, read existing rows first to append/resume.
    # Filter out benchmark IDs so they are never preserved (fixes leakage).
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            for r in reader:
                if r and len(r) > 0 and r[0].strip() not in exclude_ids:
                    exclude_ids.add(r[0].strip())  # prevent re-download
                    collected_rows.append(r)
    else:
        header = [
            "PuzzleId",
            "FEN",
            "Moves",
            "Rating",
            "RatingDeviation",
            "Popularity",
            "NbPlays",
            "Themes",
            "GameUrl",
            "OpeningTags",
        ]

    logger.info("Connecting to %s ...", LICHESS_PUZZLE_STREAM_URL)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            dctx = zstandard.ZstdDecompressor()
            text_stream = io.TextIOWrapper(dctx.stream_reader(resp), encoding="utf-8")
            reader = csv.reader(text_stream)
            next(reader, None)

            for row in reader:
                if not row or len(row) < 7:
                    continue
                pid = row[0]
                if pid in exclude_ids:
                    continue

                try:
                    rating = int(row[3])
                    rd = int(row[4]) if len(row) > 4 and row[4] else 0
                    pop = int(row[5]) if len(row) > 5 and row[5] else 0
                    plays = int(row[6]) if len(row) > 6 and row[6] else 0
                except ValueError:
                    continue

                rating_ok = (
                    (min_rating <= rating < max_rating)
                    if upper_exclusive
                    else (min_rating <= rating <= max_rating)
                )
                if (
                    rating_ok
                    and rd <= max_rd
                    and pop >= min_popularity
                    and plays >= min_plays
                ):
                    moves = row[2].split()
                    if len(moves) >= 2:
                        collected_rows.append(row)
                        exclude_ids.add(pid)
                        if progress_callback and len(collected_rows) % 100 == 0:
                            progress_callback(len(collected_rows), target_count)
                        if len(collected_rows) >= target_count:
                            break
    except (urllib.error.URLError, OSError, TimeoutError, zstandard.ZstdError) as exc:
        logger.warning("Puzzle stream download failed (%s); keeping %d existing rows.", exc, len(collected_rows))
        if path.exists():
            return path
        if not collected_rows:
            raise RuntimeError(f"Puzzle download failed and no local cache exists at {path}: {exc}") from exc

    tmp_path = path.with_suffix(".csv.tmp")
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(collected_rows)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)

    logger.info("Saved %d filtered puzzles to %s", len(collected_rows), path)
    return path


def load_puzzle_items(
    csv_path: Union[str, Path],
    limit: Optional[int] = None,
    expand_solver_plies: int = 0,
    quarantine_benchmark: bool = True,
    offset: int = 0,
) -> list[PuzzleItem]:
    """Parse CSV puzzles into PuzzleItem dataclasses.

    If expand_solver_plies > 0, recovers the extra solver positions
    that build_tactics_dataset already extracts (2.13-2.72 positions/puzzle,
    audit §9.1, P2). Each expanded sample uses moves[2*i+1] as the
    solution at ply 2*i+1 in the move sequence, replaying opponent
    responses in between.

    Quarantines benchmark puzzles when quarantine_benchmark is True (ZC-026).
    """
    puzzles: list[PuzzleItem] = []
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Puzzle CSV not found at {csv_path}")

    quarantine_ids = load_benchmark_quarantine_ids() if quarantine_benchmark else set()

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        skipped_base = 0
        for row in reader:
            if not row or len(row) < 3:
                continue
            pid = row[0].strip()
            if pid in quarantine_ids:
                continue
            if skipped_base < offset:
                skipped_base += 1
                continue
            fen = row[1]
            moves = row[2].split()
            if len(moves) < 2:
                continue
            opp_move = moves[0]
            sol_move = moves[1]
            rating = int(row[3]) if len(row) > 3 and row[3].isdigit() else 1500
            theme = row[7] if len(row) > 7 else ""

            # Validate move legality for base sample (ZC-213)
            try:
                board = chess.Board(fen)
                if chess.Move.from_uci(opp_move) not in board.legal_moves:
                    continue
                board.push_uci(opp_move)
                if chess.Move.from_uci(sol_move) not in board.legal_moves:
                    continue
            except Exception:
                continue

            # Base sample (first solver ply — audit §1.1, §9.1)
            puzzles.append(
                PuzzleItem(
                    puzzle_id=pid,
                    fen=fen,
                    opponent_move=opp_move,
                    solution_move=sol_move,
                    rating=rating,
                    theme=theme,
                )
            )
            # Expanded multi-ply samples (audit §9.1, P2): recover 2.13-2.72 positions/puzzle.
            # Sequentially advance board state through moves to extract deeper solver positions (ZC-098).
            if expand_solver_plies > 0 and len(moves) >= 4:
                try:
                    board = chess.Board(fen)
                    board.push_uci(opp_move)
                    board.push_uci(sol_move)
                    for extra_ply in range(1, min(expand_solver_plies + 1, (len(moves) // 2))):
                        opp_idx = 2 * extra_ply
                        sol_idx = 2 * extra_ply + 1
                        if sol_idx >= len(moves):
                            break
                        next_opp = moves[opp_idx]
                        next_sol = moves[sol_idx]
                        if chess.Move.from_uci(next_opp) not in board.legal_moves:
                            break
                        curr_fen = board.fen()
                        board.push_uci(next_opp)
                        if chess.Move.from_uci(next_sol) not in board.legal_moves:
                            break
                        puzzles.append(
                            PuzzleItem(
                                puzzle_id=f"{pid}_ply{extra_ply}",
                                fen=curr_fen,
                                opponent_move=next_opp,
                                solution_move=next_sol,
                                rating=rating,
                                theme=theme,
                            )
                        )
                        board.push_uci(next_sol)
                except Exception:
                    pass
            if limit and len(puzzles) >= limit:
                break
    return puzzles


class MistakeLearner:
    """Mines mistakes from puzzle positions and executes live backprop fine-tuning."""

    def __init__(
        self,
        model: ChessNet,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr: float = 2e-5,
        weight_decay: float = 1e-4,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        batch_size: int = 64,
        value_loss_weight: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.value_loss_weight = value_loss_weight
        self.seed = seed
        self.model.to(self.device)
        # ZC-298 (DET-08): Seed python, numpy, and torch RNGs when seed is provided.
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        # SA5-03: replay/anchor sampling and sample shuffling draw from this
        # dedicated generator. A caller-provided seed (CLI --seed) makes the
        # sampled training composition reproducible; without one the
        # generator is entropy-seeded, matching the legacy unseeded behavior.
        self._sample_rng: np.random.Generator = np.random.default_rng(seed)

        if optimizer is None:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )
        else:
            self.optimizer = optimizer

        # Reference parameter anchor (audit §12, §1.2): preserves pre-training
        # value-head, BN statistics, and representation weights. Used as a
        # parameter-space proximal anchor (not just output-space anchor).
        self.reference_state: dict[str, torch.Tensor] = {
            k: v.clone().detach() for k, v in self.model.state_dict().items()
        }
        self.reference_anchor_weight: float = 0.01  # small L2 pull; tunable

        # Mistake Replay Buffer: stores tuples of (planes, target_action_idx, puzzle_item)
        # Note: self.mistake_buffer removed — dead state, never read/appended (audit D14).
        # Cumulative Replay Memory to prevent catastrophic forgetting
        self.cumulative_replay_buffer: list[tuple[np.ndarray, int, PuzzleItem]] = []
        self.replay_capacity = 5000
        # Anchor Regularization Buffer: stores solved puzzle states to anchor network representations
        self.anchor_buffer: list[tuple[np.ndarray, int, PuzzleItem]] = []
        self.anchor_capacity = 5000

    def add_anchor(self, planes: np.ndarray, target_idx: int, puzzle: PuzzleItem) -> None:
        """Store a correctly solved puzzle state into anchor buffer for regularizing training."""
        self.anchor_buffer.append((planes, target_idx, puzzle))
        if len(self.anchor_buffer) > self.anchor_capacity:
            self.anchor_buffer = self.anchor_buffer[-self.anchor_capacity :]

    def evaluate_puzzle(self, puzzle: PuzzleItem) -> tuple[bool, str, float]:
        """Test the model on a single puzzle.

        Returns:
            (is_solved, model_chosen_move, confidence_probability)
        """
        g = zeropawn_cpp.ChessGame(puzzle.fen)
        if not g.is_legal(puzzle.opponent_move):
            return False, "invalid_opponent_move", 0.0

        g.make_move_uci(puzzle.opponent_move)
        if not g.is_legal(puzzle.solution_move):
            return False, "invalid_solution_move", 0.0
        planes = zeropawn_cpp.encode_state(g)
        t = torch.from_numpy(planes).unsqueeze(0).to(self.device)
        if self.device == "cuda":
            t = t.to(memory_format=torch.channels_last)

        self.model.eval()
        with torch.no_grad():
            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    policy_logits, _ = self.model(t)
            else:
                policy_logits, _ = self.model(t)

            probs = torch.softmax(policy_logits.float(), dim=-1).squeeze(0).cpu().numpy()

        legal_moves = g.legal_moves_uci()
        if not legal_moves:
            return False, "no_legal_moves", 0.0

        best_move = None
        best_prob = -1.0
        for m in legal_moves:
            idx = zeropawn_cpp.move_to_index(g, m)
            if 0 <= idx < NUM_ACTIONS and probs[idx] > best_prob:
                best_prob = float(probs[idx])
                best_move = m

        is_correct = best_move == puzzle.solution_move
        return is_correct, (best_move or ""), best_prob

    def train_on_mistakes(
        self,
        mistakes: list[tuple[np.ndarray, int, PuzzleItem]],
        epochs: int = 3,
        replay_ratio: float = 0.25,
        anchor_ratio: float = 0.50,
    ) -> dict[str, float]:
        """Execute multi-pass gradient descent with cumulative replay buffer & anchor regularization."""
        if not mistakes:
            return {"policy_loss": 0.0, "value_loss": 0.0, "total_loss": 0.0}

        # 1. Experience Replay mixing: prevent catastrophic forgetting
        training_mistakes = list(mistakes)
        if self.cumulative_replay_buffer and replay_ratio > 0.0:
            num_replay = min(
                len(self.cumulative_replay_buffer), max(1, int(len(mistakes) * replay_ratio))
            )
            replay_indices = self._sample_rng.choice(
                len(self.cumulative_replay_buffer), size=num_replay, replace=False
            )
            training_mistakes.extend([self.cumulative_replay_buffer[i] for i in replay_indices])

        # Add new mistakes to cumulative memory
        for m in mistakes:
            self.cumulative_replay_buffer.append(m)
        if len(self.cumulative_replay_buffer) > self.replay_capacity:
            self.cumulative_replay_buffer = self.cumulative_replay_buffer[-self.replay_capacity :]

        # 2. 50/50 Anchor Regularization: mix in correctly solved positions to anchor representations
        training_samples = list(training_mistakes)
        num_mistakes = len(training_mistakes)
        if self.anchor_buffer and 0.0 < anchor_ratio < 1.0:
            num_anchors = int(round(num_mistakes * anchor_ratio / (1.0 - anchor_ratio)))
            if num_anchors > 0:
                replace = num_anchors > len(self.anchor_buffer)
                anchor_indices = self._sample_rng.choice(
                    len(self.anchor_buffer), size=num_anchors, replace=replace
                )
                for idx in anchor_indices:
                    training_samples.append(self.anchor_buffer[idx])

        # Interleave mistakes and anchors
        self._sample_rng.shuffle(training_samples)

        # Validate move legality and build legal_mask in one pass (reuse precomputed mask when present)
        valid_training_samples = []
        legal_masks = []
        for m in training_samples:
            if len(m) >= 4 and m[3] is not None:
                valid_training_samples.append(m)
                legal_masks.append(m[3])
                continue
            puzzle_item = m[2]
            g = zeropawn_cpp.ChessGame(puzzle_item.fen)
            if not g.is_legal(puzzle_item.opponent_move):
                continue
            g.make_move_uci(puzzle_item.opponent_move)
            if not g.is_legal(puzzle_item.solution_move):
                continue
            mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
            for mv in g.legal_moves_uci():
                try:
                    idx = zeropawn_cpp.move_to_index(g, mv)
                    if 0 <= idx < NUM_ACTIONS:
                        mask[idx] = True
                except Exception:
                    pass
            valid_training_samples.append(m)
            legal_masks.append(mask)

        training_samples = valid_training_samples
        if not training_samples:
            return {"policy_loss": 0.0, "value_loss": 0.0, "total_loss": 0.0}

        planes_np = np.stack([m[0] for m in training_samples])
        targets_np = np.array([m[1] for m in training_samples], dtype=np.int64)

        planes_t = torch.from_numpy(planes_np).to(self.device)
        targets_t = torch.from_numpy(targets_np).to(self.device)

        if self.device == "cuda":
            planes_t = planes_t.to(memory_format=torch.channels_last)

        # Value targets: masked (unknown real outcome) — no synthetic Win label.
        # Real WDL supervision requires a separate supervised dataset path; until
        # that path exists every sample would carry the ignore_index (-100), so
        # the WDL/value-loss branch is dead and is not built here (audit
        # 2026-11-28 §8 item 33). ``value_loss_weight`` is retained as a knob but
        # is currently inert via this always-ignored-index path.
        legal_mask_t = torch.stack(legal_masks).to(self.device)

        self.model.train()
        losses = []

        # 3. Multi-Pass Spaced Repetition (epochs: 3-5 passes) with gentle gradient clipping
        for ep in range(max(1, epochs)):
            self.optimizer.zero_grad()
            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    policy_logits, _wdl_logits = self.model(planes_t, legal_mask=legal_mask_t)
                    # Guard cross_entropy against all-masked (-100) targets returning tensor(nan) (ZC-027)
                    valid_targets = (targets_t != -100).sum() > 0
                    if valid_targets:
                        policy_loss = F.cross_entropy(
                            policy_logits.float(), targets_t, ignore_index=-100
                        )
                    else:
                        policy_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

                    # WDL/value loss is not wired (see note above); knob inert.
                    value_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

                    total_loss = policy_loss + value_loss
                    # Parameter-space anchor: small L2 pull toward pre-training weights
                    # (audit §12 — value head / BN stats are not protected by data anchors alone)
                    if self.reference_anchor_weight > 0.0:
                        anchor_penalty = 0.0
                        for name, param in self.model.named_parameters():
                            if param.requires_grad and name in self.reference_state:
                                ref_param = self.reference_state[name].to(param.device)
                                anchor_penalty += (param - ref_param).pow(2).sum()
                        total_loss += self.reference_anchor_weight * anchor_penalty
            else:
                policy_logits, _wdl_logits = self.model(planes_t, legal_mask=legal_mask_t)
                valid_targets = (targets_t != -100).sum() > 0
                if valid_targets:
                    policy_loss = F.cross_entropy(policy_logits, targets_t, ignore_index=-100)
                else:
                    policy_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

                # WDL/value loss is not wired (see note above); knob inert.
                value_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

                total_loss = policy_loss + value_loss
                if self.reference_anchor_weight > 0.0:
                    anchor_penalty = 0.0
                    for name, param in self.model.named_parameters():
                        if param.requires_grad and name in self.reference_state:
                            ref_param = self.reference_state[name].to(param.device)
                            anchor_penalty += (param - ref_param).pow(2).sum()
                    total_loss += self.reference_anchor_weight * anchor_penalty

            if not torch.isfinite(total_loss.detach()):
                logger.warning("Non-finite loss; skipping optimizer step (ZC-012)")
                self.optimizer.zero_grad(set_to_none=True)
                continue
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            if not torch.isfinite(grad_norm):
                logger.warning("Non-finite gradient norm; skipping optimizer step (ZC-012)")
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.optimizer.step()
            losses.append(float(total_loss.item()))

        self.model.eval()
        return {
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "total_loss": float(np.mean(losses)),
        }

    def learn_from_puzzle_stream(
        self,
        puzzles: list[PuzzleItem],
        epochs: int = 3,
        replay_ratio: float = 0.25,
        anchor_ratio: float = 0.50,
        on_puzzle_result: Optional[Callable[[int, PuzzleItem, bool, str, float], None]] = None,
        on_batch_train: Optional[Callable[[int, dict[str, float], int], None]] = None,
    ) -> dict[str, Any]:
        """Iterate through puzzles, identify mistakes live, train on them, and measure mastery."""
        # Quarantine benchmark puzzles to prevent evaluation contamination (ZC-026)
        quarantine_ids = load_benchmark_quarantine_ids()
        clean_puzzles = [
            p
            for p in puzzles
            if p.puzzle_id not in quarantine_ids
            and _strip_ply_suffix(p.puzzle_id) not in quarantine_ids
        ]
        if len(clean_puzzles) < len(puzzles):
            logger.warning(
                "Quarantine filtered out %d benchmark puzzles from training pool",
                len(puzzles) - len(clean_puzzles),
            )
        puzzles = clean_puzzles
        total_puzzles = len(puzzles)
        initial_solved = 0
        total_mistakes_mined = 0
        mistakes_resolved_on_retest = 0
        loss_history = []

        batch_mistakes: list[tuple[np.ndarray, int, PuzzleItem]] = []

        for idx, puzzle in enumerate(puzzles):
            g = zeropawn_cpp.ChessGame(puzzle.fen)
            if not g.is_legal(puzzle.opponent_move):
                continue
            g.make_move_uci(puzzle.opponent_move)
            if not g.is_legal(puzzle.solution_move):
                continue
            target_idx = zeropawn_cpp.move_to_index(g, puzzle.solution_move)
            if not (0 <= target_idx < NUM_ACTIONS):
                continue

            planes = zeropawn_cpp.encode_state(g)
            precomputed_mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
            for mv in g.legal_moves_uci():
                try:
                    mv_idx = zeropawn_cpp.move_to_index(g, mv)
                    if 0 <= mv_idx < NUM_ACTIONS:
                        precomputed_mask[mv_idx] = True
                except Exception:
                    pass

            # 1. Test current model
            is_solved, chosen_move, prob = self.evaluate_puzzle(puzzle)
            if is_solved:
                initial_solved += 1
                self.add_anchor(planes, target_idx, puzzle)
            else:
                total_mistakes_mined += 1
                batch_mistakes.append((planes, target_idx, puzzle, precomputed_mask))

            if on_puzzle_result:
                on_puzzle_result(idx + 1, puzzle, is_solved, chosen_move, prob)

            # 2. When batch is full, execute learning step!
            if len(batch_mistakes) >= self.batch_size:
                train_metrics = self.train_on_mistakes(
                    batch_mistakes,
                    epochs=epochs,
                    replay_ratio=replay_ratio,
                    anchor_ratio=anchor_ratio,
                )
                loss_history.append(train_metrics["total_loss"])

                # 3. Retest these exact mistakes to verify live improvement
                retested_solved = 0
                for item_tuple in batch_mistakes:
                    mist_p = item_tuple[2]
                    ret_solved, _, _ = self.evaluate_puzzle(mist_p)
                    if ret_solved:
                        retested_solved += 1
                mistakes_resolved_on_retest += retested_solved

                if on_batch_train:
                    on_batch_train(len(batch_mistakes), train_metrics, retested_solved)

                batch_mistakes.clear()

        # Flush remaining mistakes
        if batch_mistakes:
            train_metrics = self.train_on_mistakes(
                batch_mistakes,
                epochs=epochs,
                replay_ratio=replay_ratio,
                anchor_ratio=anchor_ratio,
            )
            loss_history.append(train_metrics["total_loss"])
            retested_solved = 0
            for item_tuple in batch_mistakes:
                mist_p = item_tuple[2]
                ret_solved, _, _ = self.evaluate_puzzle(mist_p)
                if ret_solved:
                    retested_solved += 1
            mistakes_resolved_on_retest += retested_solved
            if on_batch_train:
                on_batch_train(len(batch_mistakes), train_metrics, retested_solved)
            batch_mistakes.clear()

        retest_resolution_rate = (
            mistakes_resolved_on_retest / total_mistakes_mined if total_mistakes_mined > 0 else 1.0
        )
        avg_loss = float(np.mean(loss_history)) if loss_history else 0.0

        return {
            "total_puzzles": total_puzzles,
            "initial_solved": initial_solved,
            "initial_solve_rate": initial_solved / total_puzzles if total_puzzles else 0.0,
            "total_mistakes_mined": total_mistakes_mined,
            "mistakes_resolved_on_retest": mistakes_resolved_on_retest,
            "retest_resolution_rate": retest_resolution_rate,
            "avg_loss": avg_loss,
        }


@dataclass
class CurriculumTier:
    tier_number: int
    min_rating: int
    max_rating: int
    name: str
    mastery_threshold: float = 0.75


SWEET_SPOT_TIERS: list[CurriculumTier] = [
    CurriculumTier(1, 1100, 1300, "Novice Motifs", 0.80),
    CurriculumTier(2, 1300, 1500, "Core Combinations", 0.75),
    CurriculumTier(3, 1500, 1700, "Intermediate Attacks", 0.70),
    CurriculumTier(4, 1700, 1900, "Advanced Tactics", 0.65),
    CurriculumTier(5, 1900, 2100, "Master Calculation", 0.60),
]

DEFAULT_CURRICULUM_TIERS: list[CurriculumTier] = [
    CurriculumTier(1, 1000, 1200, "Novice Motifs", 0.75),
    CurriculumTier(2, 1200, 1400, "Intermediate Tactics", 0.75),
    CurriculumTier(3, 1400, 1600, "Club Combinations", 0.70),
    CurriculumTier(4, 1600, 1800, "Advanced Tactics", 0.70),
    CurriculumTier(5, 1800, 2000, "Expert Calculation", 0.65),
    CurriculumTier(6, 2000, 2200, "Master Tactical Complexity", 0.60),
    CurriculumTier(7, 2200, 2500, "Grandmaster Sharpness", 0.55),
    CurriculumTier(8, 2500, 3000, "Super-GM / Engine Edge", 0.50),
]


def run_curriculum(
    learner: MistakeLearner,
    tiers: Optional[list[CurriculumTier]] = None,
    start_rating: int = 1000,
    end_rating: int = 3000,
    base_tier_puzzles: int = 250,
    max_tier_puzzles: int = 600,
    epochs: int = 3,
    replay_ratio: float = 0.25,
    anchor_ratio: float = 0.50,
    puzzles_dir: Union[str, Path] = "data/puzzles/curriculum",
    checkpoint_dir: Union[str, Path] = "models/checkpoints_finetune",
    benchmark_callback: Optional[Callable[[torch.nn.Module], dict[str, float]]] = None,
    on_tier_start: Optional[Callable[[CurriculumTier], None]] = None,
    on_tier_complete: Optional[
        Callable[[CurriculumTier, dict[str, Any], Optional[dict[str, float]]], None]
    ] = None,
    on_puzzle_result: Optional[Callable[[int, PuzzleItem, bool, str, float], None]] = None,
    on_batch_train: Optional[Callable[[int, dict[str, float], int], None]] = None,
) -> list[dict[str, Any]]:
    """Runs autonomous curriculum learning across rating tiers from start_rating to end_rating."""
    curriculum_tiers = tiers or DEFAULT_CURRICULUM_TIERS
    active_tiers = [
        t for t in curriculum_tiers if t.max_rating > start_rating and t.min_rating < end_rating
    ]

    puzzles_base = Path(puzzles_dir)
    puzzles_base.mkdir(parents=True, exist_ok=True)
    ckpt_base = Path(checkpoint_dir)
    ckpt_base.mkdir(parents=True, exist_ok=True)

    tier_summaries: list[dict[str, Any]] = []

    for tier in active_tiers:
        if on_tier_start:
            on_tier_start(tier)

        tier_csv = puzzles_base / f"tier_{tier.tier_number}_{tier.min_rating}_{tier.max_rating}.csv"

        # 1. Autonomously ensure initial chunk of puzzles exists for this tier
        current_target = base_tier_puzzles
        is_last_tier = tier is active_tiers[-1]
        try:
            ensure_puzzle_dataset(
                csv_path=tier_csv,
                target_count=current_target,
                min_rating=tier.min_rating,
                max_rating=tier.max_rating,
                upper_exclusive=not is_last_tier,
            )
        except RuntimeError as exc:
            logger.warning("Skipping curriculum tier %s: %s", tier.tier_number, exc)
            continue

        puzzles = load_puzzle_items(tier_csv, limit=current_target)
        tier_results = learner.learn_from_puzzle_stream(
            puzzles=puzzles,
            epochs=epochs,
            replay_ratio=replay_ratio,
            anchor_ratio=anchor_ratio,
            on_puzzle_result=on_puzzle_result,
            on_batch_train=on_batch_train,
        )

        # 2. Adaptive reinforcement: if below threshold and under max cap, fetch extra practice chunk
        reinforcement_rounds = 0
        while (
            tier_results["initial_solve_rate"] < tier.mastery_threshold
            and current_target < max_tier_puzzles
        ):
            reinforcement_rounds += 1
            extra_needed = min(150, max_tier_puzzles - current_target)
            current_target += extra_needed

            try:
                ensure_puzzle_dataset(
                    csv_path=tier_csv,
                    target_count=current_target,
                    min_rating=tier.min_rating,
                    max_rating=tier.max_rating,
                    upper_exclusive=not is_last_tier,
                )
            except RuntimeError as exc:
                logger.warning("Reinforcement fetch failed for tier %s: %s", tier.tier_number, exc)
                break

            extra_puzzles = load_puzzle_items(
                tier_csv, offset=len(puzzles), limit=extra_needed
            )
            if not extra_puzzles:
                break

            puzzles.extend(extra_puzzles)
            extra_res = learner.learn_from_puzzle_stream(
                puzzles=extra_puzzles,
                epochs=epochs,
                replay_ratio=replay_ratio,
                anchor_ratio=anchor_ratio,
                on_puzzle_result=on_puzzle_result,
                on_batch_train=on_batch_train,
            )
            # Accumulate metrics
            tier_results["total_puzzles"] += extra_res["total_puzzles"]
            tier_results["initial_solved"] += extra_res["initial_solved"]
            tier_results["total_mistakes_mined"] += extra_res["total_mistakes_mined"]
            tier_results["mistakes_resolved_on_retest"] += extra_res["mistakes_resolved_on_retest"]
            tier_results["initial_solve_rate"] = (
                tier_results["initial_solved"] / tier_results["total_puzzles"]
            )

        # 3. Optional Benchmark Evaluation (run first to inform regression gate & checkpoint)
        bench_res = None
        if benchmark_callback:
            bench_res = benchmark_callback(learner.model)

        # Regression gate (audit §11, P1): compare MCTS solve rate across tiers.
        # If MCTS collapses (regression > 5pp from previous tier's MCTS rate),
        # the checkpoint is flagged so downstream selection does not auto-promote it.
        mcts_regression_flag = False
        prev_mcts = None
        if tier_summaries and tier_summaries[-1].get("benchmark"):
            prev_mcts = tier_summaries[-1]["benchmark"].get("mcts_rate")
        if bench_res and prev_mcts is not None and bench_res.get("mcts_rate") is not None:
            delta_mcts = (bench_res.get("mcts_rate", 0) - prev_mcts) * 100
            if delta_mcts < -5.0:
                mcts_regression_flag = True
                logger.warning(
                    "MCTS regression detected at tier %d: %.1f%% -> %.1f%% (delta %.1fpp). "
                    "Checkpoint flagged; do not promote without verification.",
                    tier.tier_number,
                    prev_mcts * 100,
                    bench_res.get("mcts_rate", 0) * 100,
                    delta_mcts,
                )

        # 4. Save Tier Milestone Checkpoint (with regression flag and benchmark results embedded)
        lr_str = f"{learner.optimizer.param_groups[0].get('lr', 2e-5):.1e}".replace(
            ".", ""
        ).replace("-0", "n")
        tier_ckpt_path = (
            ckpt_base
            / f"curriculum_tier_{tier.tier_number}_{tier.min_rating}_{tier.max_rating}_p{base_tier_puzzles}_lr{lr_str}.pt"
        )
        from python.train.train_supervised import _atomic_torch_save

        _atomic_torch_save(
            {
                "checkpoint_type": "curriculum",
                "model": learner.model.state_dict(),
                "optimizer": learner.optimizer.state_dict(),
                "tier": tier.tier_number,
                "rating_min": tier.min_rating,
                "rating_max": tier.max_rating,
                "solve_rate": tier_results["initial_solve_rate"],
                "total_puzzles": tier_results["total_puzzles"],
                "mcts_regression_flag": mcts_regression_flag,
                "mcts_rate": bench_res.get("mcts_rate") if bench_res else None,
                "num_blocks": getattr(learner.model, "num_blocks", 12),
                "num_filters": getattr(learner.model, "num_filters", 128),
                "timestamp": time.time(),
            },
            tier_ckpt_path,
        )

        tier_summary = {
            "tier": tier,
            "results": tier_results,
            "benchmark": bench_res,
            "checkpoint": str(tier_ckpt_path),
            "graduated": tier_results["initial_solve_rate"] >= tier.mastery_threshold,
            "reinforcement_rounds": reinforcement_rounds,
            "mcts_regression_flag": mcts_regression_flag,
        }
        tier_summaries.append(tier_summary)

        if on_tier_complete:
            on_tier_complete(tier, tier_results, bench_res)

    return tier_summaries
