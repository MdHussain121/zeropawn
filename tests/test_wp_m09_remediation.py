"""Comprehensive remediation test suite for WP-M09-AUX-MATCH.

Tests cover:
- ZC-213: Illegal puzzle solution move validated before masking (no -1e9 mask or exploding loss).
- ZC-214: Non-replacement sampling enforced in validation and evaluation.
- ZC-215: MatchRunner applies identical opening book lookup rules to opponent engine.
- ZC-216: run_head_to_head.py infers architecture from checkpoint metadata and raw state dicts.
- ZC-217: delta_method_elo_ci includes draw rate in trinomial score variance.
- ZC-218: run_sprt.py resolves openings path relative to REPO_ROOT.
- ZC-219: run_sprt.py state save is atomic and corrupt state does not silently reset match.
- ZC-220: eval_puzzles_now.py infers architecture from raw state dicts.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from unittest.mock import MagicMock

import chess
import numpy as np
import pytest
import torch

from python.cli.common import REPO_ROOT
from python.eval.stats import delta_method_elo_ci
from tests._env_requirements import require_opening_suite
from python.model.chess_net import ChessNet
from python.train.learn_from_mistakes import (
    MistakeLearner,
    PuzzleItem,
    load_puzzle_items,
)


# ===========================================================================
# ZC-213: Illegal puzzle solution move penalized by -1e9 mask
# ===========================================================================


def test_zc213_illegal_solution_move_validated_in_evaluate():
    """ZC-213: evaluate_puzzle returns invalid_solution_move if solution is illegal."""
    model = ChessNet(num_blocks=2, num_filters=32)
    learner = MistakeLearner(model=model, device="cpu")

    # Starting position: 1. e4 is legal opponent move, but 9999 / 'a1a8' is illegal for black
    puzzle = PuzzleItem(
        puzzle_id="test_illegal_sol",
        fen=chess.STARTING_FEN,
        opponent_move="e2e4",
        solution_move="a1a8",  # White rook on a1 cannot jump to a8 through pawns, plus black to move
        rating=1500,
    )
    is_solved, chosen_move, prob = learner.evaluate_puzzle(puzzle)
    assert not is_solved
    assert chosen_move == "invalid_solution_move"
    assert prob == 0.0


def test_zc213_illegal_solution_move_skipped_in_train_on_mistakes():
    """ZC-213: train_on_mistakes filters out samples with illegal solution move before masking."""
    model = ChessNet(num_blocks=2, num_filters=32)
    learner = MistakeLearner(model=model, device="cpu")

    # Construct dummy planes and an illegal puzzle item
    planes = np.zeros((22, 8, 8), dtype=np.float32)
    puzzle = PuzzleItem(
        puzzle_id="test_illegal_sol_train",
        fen=chess.STARTING_FEN,
        opponent_move="e2e4",
        solution_move="h1h8",  # Illegal move
        rating=1500,
    )

    # Even if target_action_idx is passed, train_on_mistakes must validate and skip it cleanly
    metrics = learner.train_on_mistakes([(planes, 100, puzzle)], epochs=1)
    # Should skip training and return zero loss instead of computing cross_entropy on -1e9 mask
    assert metrics["policy_loss"] == 0.0
    assert metrics["total_loss"] == 0.0
    assert not math.isnan(metrics["total_loss"])


def test_zc213_load_puzzle_items_skips_illegal_moves(tmp_path: Path):
    """ZC-213: load_puzzle_items validates move legality for both base and expanded plies."""
    csv_file = tmp_path / "puzzles_with_illegal.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["PuzzleId", "FEN", "Moves", "Rating"])
        # Row 1: Valid puzzle
        writer.writerow(["valid_1", chess.STARTING_FEN, "e2e4 e7e5", "1500"])
        # Row 2: Illegal opponent move
        writer.writerow(["bad_opp", chess.STARTING_FEN, "e2e5 e7e5", "1500"])
        # Row 3: Illegal solution move
        writer.writerow(["bad_sol", chess.STARTING_FEN, "e2e4 a1a8", "1500"])

    items = load_puzzle_items(csv_file, quarantine_benchmark=False)
    assert len(items) == 1
    assert items[0].puzzle_id == "valid_1"


# ===========================================================================
# ZC-214: WeightedRandomSampler with replacement in validation
# ===========================================================================
# Retired (audit 2026-11-28 §8 item 36): get_validation_sampler and
# MistakeLearner.evaluate_validation were test-only dead code and were removed;
# their ZC-214 guard tests exercised only those dead symbols.


# ===========================================================================
# ZC-215: MatchRunner stochastic book lookup for opponent engine
# ===========================================================================


def test_zc215_match_runner_opponent_book_lookup_configuration():
    """ZC-215: MatchRunner configures opponent book lookup and applies rules fairly."""
    require_opening_suite()
    from python.eval.match_runner import MatchRunner

    model = ChessNet(num_blocks=2, num_filters=32)

    # Defaults opponent_use_book to use_book
    runner_true = MatchRunner(
        model=model,
        stockfish_path="tools/stockfish.exe",
        use_book=True,
        book_path=None,
    )
    assert runner_true.use_book is False or runner_true.opponent_use_book is True

    runner_custom = MatchRunner(
        model=model,
        stockfish_path="tools/stockfish.exe",
        use_book=True,
        opponent_use_book=False,
        book_path=None,
    )
    assert runner_custom.opponent_use_book is False


def test_zc215_match_runner_plays_opponent_book_move(tmp_path: Path):
    """ZC-215: in a REAL _play_game_impl the opponent's turn consults the opening
    book BEFORE Stockfish: the scripted book reply is played and the Stockfish
    worker is never asked for that ply. Only the two true boundaries are stubbed:
    the opening book (external data artifact) and the Stockfish worker
    (external subprocess); the game-play plumbing runs for real."""
    import random as _random

    import zeropawn_cpp

    from python.eval.match_runner import MatchRunner

    openings_file = tmp_path / "openings.txt"
    openings_file.write_text(chess.STARTING_FEN + "\n", encoding="utf-8")

    model = ChessNet(num_blocks=1, num_filters=16)
    runner = MatchRunner(
        model=model,
        stockfish_path="tools/stockfish.exe",
        openings_path=openings_file,
        mcts_sims=1,
        use_book=True,
        opponent_use_book=True,
        book_path=None,
    )
    assert runner.opponent_use_book is True

    class _ScriptedBook:
        """External-data boundary: fullmove 1 White -> e2e4 (engine), fullmove 1
        Black -> e7e5 (opponent reply); anything else is out of book. Note the
        production lookup hands the book a board parsed from a FEN, which
        carries no move history — key on turn + fullmove number."""

        def __init__(self) -> None:
            self.calls: list[str] = []

        def get_move(self, board, rng=None):
            self.calls.append(board.fen())
            if board.turn == chess.WHITE and board.fullmove_number == 1:
                return chess.Move.from_uci("e2e4")
            if board.turn == chess.BLACK and board.fullmove_number == 1:
                return chess.Move.from_uci("e7e5")
            return None

    book = _ScriptedBook()
    runner.opening_book = book

    class _WorkerCtx:
        """Thread-context boundary: real native MCTS; Stockfish replaced by a spy."""

        def __init__(self) -> None:
            cfg = zeropawn_cpp.MCTSConfig()
            cfg.add_noise = False
            cfg.virtual_loss = 1
            cfg.fpu_reduction = 0.2
            cfg.seed = 42
            cfg.batch_size = 1
            self.mcts = zeropawn_cpp.MCTS(cfg)
            self.stockfish = MagicMock()
            self.stockfish.get_move.return_value = "g8f6"
            self.rng = _random.Random(42)

    ctx = _WorkerCtx()
    moves_log: list[str] = []
    info_log: dict = {}

    runner._play_game_worker(
        chess.STARTING_FEN,
        engine_is_white=True,
        ctx=ctx,
        max_plies=4,
        game_seed=42,
        move_log=moves_log,
        info_log=info_log,
    )

    # Plies 1-2 came from the book (engine AND opponent turn); only ply 4,
    # where the book had nothing, fell through to Stockfish.
    assert moves_log[:2] == ["e2e4", "e7e5"]
    assert info_log["book_moves_count"] == 2
    assert len(book.calls) >= 2
    assert ctx.stockfish.get_move.call_count == 1


# ===========================================================================
# ZC-216: run_head_to_head.py architecture inference
# ===========================================================================


def test_zc216_head_to_head_architecture_inference(tmp_path: Path):
    """ZC-216: run_head_to_head.load_model infers non-default architecture from raw state dict and metadata."""
    from python.model.checkpoint_loader import infer_chessnet_arch, unwrap_checkpoint_state
    from scripts.run_head_to_head import load_model

    # 1. Scaled model (6 blocks, 64 filters)
    model_custom = ChessNet(num_blocks=6, num_filters=64)

    # Test raw state dict (no metadata dictionary)
    raw_sd = model_custom.state_dict()
    sd, md = unwrap_checkpoint_state(raw_sd)
    blocks, filters, _ = infer_chessnet_arch(sd, md)
    assert blocks == 6
    assert filters == 64

    # Test wrapped checkpoint with explicit metadata
    wrapped_ckpt = {
        "model": raw_sd,
        "num_blocks": 6,
        "num_filters": 64,
    }
    sd_w, md_w = unwrap_checkpoint_state(wrapped_ckpt)
    blocks, filters, _ = infer_chessnet_arch(sd_w, md_w)
    assert blocks == 6
    assert filters == 64

    # Save to disk and test load_model
    ckpt_path = tmp_path / "custom_6x64.pt"
    torch.save(raw_sd, ckpt_path)
    loaded = load_model(str(ckpt_path), device="cpu")
    assert loaded.num_blocks == 6
    assert loaded.num_filters == 64


# ===========================================================================
# ZC-217: Score variance ignores draw rate in Delta method CI
# ===========================================================================


def test_zc217_delta_method_ci_accounts_for_draw_rate():
    """ZC-217: delta_method_elo_ci variance accounts for draws; draw-heavy outcomes have narrower CI."""
    # Scenario A: 50 wins, 0 draws, 50 losses -> score = 0.50, draw rate = 0%
    lo_a, hi_a = delta_method_elo_ci(wins=50, draws=0, losses=50, confidence=0.95)
    assert lo_a is not None and hi_a is not None
    width_a = hi_a - lo_a

    # Scenario B: 10 wins, 80 draws, 10 losses -> score = 0.50, draw rate = 80%
    lo_b, hi_b = delta_method_elo_ci(wins=10, draws=80, losses=10, confidence=0.95)
    assert lo_b is not None and hi_b is not None
    width_b = hi_b - lo_b

    # With trinomial variance, var_s = (w + 0.25*d - s^2) / n
    # For A: var_s = (0.50 + 0 - 0.25) / 100 = 0.25 / 100
    # For B: var_s = (0.10 + 0.25*0.80 - 0.25) / 100 = (0.10 + 0.20 - 0.25) / 100 = 0.05 / 100
    # Therefore SE(B) = SE(A) * sqrt(0.05 / 0.25) = SE(A) * sqrt(0.20) ≈ 0.447 * SE(A)
    assert width_b < width_a
    ratio = width_b / width_a
    expected_ratio = math.sqrt(0.05 / 0.25)
    assert abs(ratio - expected_ratio) < 1e-4


def test_zc217_delta_method_ci_zero_draws_matches_binomial():
    """ZC-217: When draws=0, trinomial variance matches binomial formula exactly."""
    wins, draws, losses = 60, 0, 40
    n = wins + draws + losses
    s = wins / n
    z = 1.959963984540054
    expected_var_s = s * (1.0 - s) / n
    expected_se_elo = (400.0 / (math.log(10.0) * s * (1.0 - s))) * math.sqrt(expected_var_s)

    lo, hi = delta_method_elo_ci(wins, draws, losses, confidence=0.95)
    elo = 400.0 * math.log10(s / (1.0 - s))
    assert abs(lo - (elo - z * expected_se_elo)) < 1e-4
    assert abs(hi - (elo + z * expected_se_elo)) < 1e-4


# ===========================================================================
# ZC-218: run_sprt.py uses relative path for eval_openings_50.epd
# ===========================================================================


def test_zc218_run_sprt_openings_path_resolved(tmp_path: Path):
    """ZC-218: SprtMatchRunner resolves openings path relative to REPO_ROOT."""
    from scripts.run_sprt import DEFAULT_OPENINGS_PATH, SprtMatchRunner

    # Ensure DEFAULT_OPENINGS_PATH is an absolute path anchored to REPO_ROOT
    assert DEFAULT_OPENINGS_PATH.is_absolute()
    assert str(REPO_ROOT) in str(DEFAULT_OPENINGS_PATH)

    # Create dummy checkpoint and opening file
    model = ChessNet(num_blocks=2, num_filters=32)
    ckpt_path = tmp_path / "model.pt"
    torch.save(model.state_dict(), ckpt_path)

    openings_file = tmp_path / "openings.epd"
    openings_file.write_text(f"{chess.STARTING_FEN} ; test opening\n", encoding="utf-8")

    runner = SprtMatchRunner(
        candidate_checkpoint=str(ckpt_path),
        base_checkpoint=str(ckpt_path),
        device="cpu",
        openings_path=openings_file,
    )
    assert runner.openings_path.is_absolute()
    assert runner.openings_path == openings_file.resolve()
    assert len(runner.openings) == 1


# ===========================================================================
# ZC-219: State save in run_sprt.py not atomic; parse error resets match
# ===========================================================================


def test_zc219_atomic_state_save_and_corrupt_state_handling(tmp_path: Path):
    """ZC-219: run_sprt saves state atomically and does not silently reset on parse error."""
    from scripts.run_sprt import SprtMatchRunner

    model = ChessNet(num_blocks=2, num_filters=32)
    ckpt_path = tmp_path / "model.pt"
    torch.save(model.state_dict(), ckpt_path)

    openings_file = tmp_path / "openings.epd"
    openings_file.write_text(f"{chess.STARTING_FEN} ; test\n", encoding="utf-8")

    runner = SprtMatchRunner(
        candidate_checkpoint=str(ckpt_path),
        base_checkpoint=str(ckpt_path),
        device="cpu",
        openings_path=openings_file,
    )

    outdir = tmp_path / "sprt_out"
    outdir.mkdir()
    state_file = outdir / "test_match_state.json"

    # Simulate corrupted state file (e.g. truncated JSON from power cut)
    state_file.write_text('{"name": "test_match", "games": [', encoding="utf-8")

    # When run_sprt loads corrupted state, it must raise RuntimeError and preserve corrupt state
    with pytest.raises(RuntimeError, match="Corrupted SPRT state file"):
        runner.run_sprt(
            name="test_match",
            cand_cfg={"c_puct": 2.0, "fpu_reduction": 0.2},
            base_cfg={"c_puct": 2.0, "fpu_reduction": 0.2},
            outdir=outdir,
            max_games=2,
        )

    # Verify corrupt backup was preserved
    corrupt_backups = list(outdir.glob("test_match_state.json.corrupt.*"))
    assert len(corrupt_backups) >= 1

    # Now verify temporary state file recovery
    tmp_state_file = outdir / "test_match_state.json.tmp.9999"
    valid_data = {
        "name": "test_match",
        "games": [{"cand_result": "win", "board_result": "1-0", "cand_is_white": True}],
    }
    tmp_state_file.write_text(json.dumps(valid_data), encoding="utf-8")

    # If state_file is removed or replaced, temp recovery works
    os.remove(state_file)
    state_file.write_text('{"invalid": json...', encoding="utf-8")
    # run_sprt should recover the game from tmp_state_file without crashing
    runner_recover = SprtMatchRunner(
        candidate_checkpoint=str(ckpt_path),
        base_checkpoint=str(ckpt_path),
        device="cpu",
        openings_path=openings_file,
    )

    def mock_play(fen, cand_white, cand_cfg, base_cfg, seed, plies, game_info):
        game_info.update({"outcome_class": "decisive", "termination_reason": "checkmate"})
        return ("1-0", ["e2e4", "e7e5"])

    runner_recover.play_single_game = mock_play
    res = runner_recover.run_sprt(
        name="test_match",
        cand_cfg={"c_puct": 2.0, "fpu_reduction": 0.2},
        base_cfg={"c_puct": 2.0, "fpu_reduction": 0.2},
        outdir=outdir,
        max_games=2,
    )
    assert res["games_count"] >= 2


# ===========================================================================
# ZC-220: eval_puzzles_now.py defaults to 12x128 on raw state dict
# ===========================================================================


def test_zc220_eval_puzzles_now_architecture_inference(tmp_path: Path):
    """ZC-220: the checkpoint loader eval_puzzles_now actually calls
    (python.model.checkpoint_loader.load_chessnet_checkpoint, the shared
    S18-F14 loader) infers the 4x48 architecture from a raw state dict and
    loads it strictly. A regression to hardcoded 12x128 would build the wrong
    net and fail the strict load with a shape mismatch."""
    from python.model.checkpoint_loader import load_chessnet_checkpoint

    model_scaled = ChessNet(num_blocks=4, num_filters=48)
    raw_sd = model_scaled.state_dict()

    # Raw state-dict checkpoint (no metadata): arch must come from the tensors.
    ckpt_path = tmp_path / "raw_state.pt"
    torch.save(raw_sd, ckpt_path)

    net, info = load_chessnet_checkpoint(ckpt_path, "cpu")
    assert info["num_blocks"] == 4
    assert info["num_filters"] == 48
    assert net.num_blocks == 4
    assert net.num_filters == 48
    # Strict reload: the inferred architecture matches the stored tensors.
    net.load_state_dict(raw_sd, strict=True)

    # Canonical unwrap: a {"model": sd, "step": N} payload resolves the same
    # architecture and carries the step scalar for reporting.
    wrapped_path = tmp_path / "wrapped.pt"
    torch.save({"model": raw_sd, "step": 7}, wrapped_path)
    wrapped_net, wrapped_info = load_chessnet_checkpoint(wrapped_path, "cpu")
    assert (wrapped_info["num_blocks"], wrapped_info["num_filters"]) == (4, 48)
    assert wrapped_info["step"] == 7
    assert wrapped_net.num_blocks == 4
    assert wrapped_net.num_filters == 48
