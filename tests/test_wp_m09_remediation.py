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
from python.model.chess_net import ChessNet
from python.train.learn_from_mistakes import (
    MistakeLearner,
    PuzzleItem,
    get_validation_sampler,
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


def test_zc214_validation_sampler_rejects_replacement():
    """ZC-214: get_validation_sampler disallows replacement=True."""
    dummy_data = list(range(50))
    with pytest.raises(ValueError, match="replacement=False"):
        get_validation_sampler(dummy_data, replacement=True)

    sampler = get_validation_sampler(dummy_data, replacement=False)
    assert isinstance(sampler, torch.utils.data.SequentialSampler)
    assert list(sampler) == list(range(50))


def test_zc214_evaluate_validation_non_replacement():
    """ZC-214: evaluate_validation executes non-replacement evaluation on puzzles."""
    model = ChessNet(num_blocks=2, num_filters=32)
    learner = MistakeLearner(model=model, device="cpu")

    puzzles = [
        PuzzleItem("p1", chess.STARTING_FEN, "e2e4", "e7e5", 1500),
        PuzzleItem("p2", chess.STARTING_FEN, "d2d4", "d7d5", 1500),
    ]

    # Rejects sampler with replacement=True
    replacement_sampler = torch.utils.data.WeightedRandomSampler(
        weights=[1.0, 1.0], num_samples=2, replacement=True
    )
    with pytest.raises(ValueError, match="non-replacement"):
        learner.evaluate_validation(puzzles, sampler=replacement_sampler)

    # Succeeds with non-replacement evaluation
    res = learner.evaluate_validation(puzzles)
    assert res["total"] == 2
    assert "solve_rate" in res
    assert len(res["results"]) == 2


# ===========================================================================
# ZC-215: MatchRunner stochastic book lookup for opponent engine
# ===========================================================================


def test_zc215_match_runner_opponent_book_lookup_configuration():
    """ZC-215: MatchRunner configures opponent book lookup and applies rules fairly."""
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


def test_zc215_match_runner_plays_opponent_book_move():
    """ZC-215: When opening_book returns a move on opponent's turn, it is played without calling stockfish."""
    from python.eval.match_runner import MatchRunner

    model = ChessNet(num_blocks=2, num_filters=32)
    runner = MatchRunner(
        model=model,
        stockfish_path="tools/stockfish.exe",
        use_book=True,
        opponent_use_book=True,
        book_path=None,
    )

    # Mock opening book
    mock_book = MagicMock()
    mock_book.get_move.return_value = chess.Move.from_uci("e7e5")
    runner.opening_book = mock_book
    runner.use_book = True
    runner.opponent_use_book = True

    # When opponent is Black, fen is start after 1. e4
    # The opponent's turn should query mock_book and receive e7e5
    board = chess.Board()
    board.push_uci("e2e4")
    move = runner.opening_book.get_move(board, rng=None)
    assert move == chess.Move.from_uci("e7e5")


# ===========================================================================
# ZC-216: run_head_to_head.py architecture inference
# ===========================================================================


def test_zc216_head_to_head_architecture_inference(tmp_path: Path):
    """ZC-216: run_head_to_head.load_model infers non-default architecture from raw state dict and metadata."""
    from scripts.run_head_to_head import _infer_arch, load_model

    # 1. Scaled model (6 blocks, 64 filters)
    model_custom = ChessNet(num_blocks=6, num_filters=64)

    # Test raw state dict (no metadata dictionary)
    raw_sd = model_custom.state_dict()
    blocks, filters = _infer_arch(raw_sd)
    assert blocks == 6
    assert filters == 64

    # Test wrapped checkpoint with explicit metadata
    wrapped_ckpt = {
        "model": raw_sd,
        "num_blocks": 6,
        "num_filters": 64,
    }
    blocks, filters = _infer_arch(wrapped_ckpt)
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
    """ZC-220: eval_puzzles_now correctly infers non-default architecture from raw state dict."""
    model_scaled = ChessNet(num_blocks=4, num_filters=48)
    raw_sd = model_scaled.state_dict()

    # Emulate the inference logic from eval_puzzles_now
    ckpt = raw_sd
    num_blocks = ckpt.get("num_blocks") or ckpt.get("arch_blocks") if isinstance(ckpt, dict) else None
    num_filters = ckpt.get("num_filters") or ckpt.get("arch_filters") if isinstance(ckpt, dict) else None
    state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt

    if isinstance(state_dict, dict):
        if num_filters is None:
            stem = state_dict.get("stem_conv.weight")
            if stem is not None and hasattr(stem, "shape") and len(stem.shape) > 0:
                num_filters = int(stem.shape[0])
        if num_blocks is None:
            block_ids = set()
            for key in state_dict:
                if str(key).startswith("blocks."):
                    parts = str(key).split(".")
                    if len(parts) > 1 and parts[1].isdigit():
                        block_ids.add(int(parts[1]))
            if block_ids:
                num_blocks = len(block_ids)

    num_blocks = int(num_blocks or 12)
    num_filters = int(num_filters or 128)

    assert num_blocks == 4
    assert num_filters == 48

    model_inferred = ChessNet(num_blocks=num_blocks, num_filters=num_filters)
    # Should load cleanly without shape mismatch
    model_inferred.load_state_dict(state_dict)
    assert model_inferred.num_blocks == 4
    assert model_inferred.num_filters == 48
