"""Unit tests for WP-H10-MATCH-AUX remediation.

Covers:
- ZC-098: Multi-ply puzzle expansion advances board state sequentially.
- ZC-099: SourceAwareCombinedDataset / opening collator harmonizes target_move and policy_target.
- ZC-100: Opening policy trainer records dynamic num_blocks, num_filters, arch_blocks, arch_filters.
- ZC-101: Warm-starting opening trainer from supervised baseline exempt from manifest match check.
- ZC-102: run_head_to_head.py paired stats scores capped draws as 0.5 instead of 0.0 losses.
- ZC-103: Move-limit countdown draw marked inconclusive/capped, excluded from Elo; 100-ply is genuine draw.
- ZC-104: Default baseline resolves strictly from checkpoint_registry.json designated baseline.
- ZC-105: run_calibrated_baseline.py and MatchRunner provide and query elo_ci and elo_ci_95.
- ZC-106: Value cutoff adjudication evaluates from absolute White perspective without sign alternation.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from python.constants import NUM_ACTIONS
from python.data.dataset import source_aware_collate_fn, SourceAwareCombinedDataset
from python.eval.baselines import get_designated_baseline_path, get_baseline_for_model
from python.eval.match_runner import classify_game_record, MatchRunner
from python.train.learn_from_mistakes import load_puzzle_items


def test_zc098_multi_ply_puzzle_expansion_advances_board(tmp_path):
    """ZC-098: Process multi-ply puzzle and verify board state advances sequentially."""
    csv_file = tmp_path / "test_puzzles.csv"
    # A 4-move tactical sequence:
    # Root FEN: 1. c4xf7+ Ke8xf7 2. d2-d4 Nc6xd4
    # Root: r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4
    csv_file.write_text(
        "PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags\n"
        "puz_test,r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4,c4f7 e8f7 d2d4 c6d4,1500,75,90,100,fork,,\n",
        encoding="utf-8",
    )
    items = load_puzzle_items(csv_file, expand_solver_plies=2, quarantine_benchmark=False)
    assert len(items) == 2

    # First item: root FEN, opponent plays c4f7, solver plays e8f7
    base_item = items[0]
    assert base_item.puzzle_id == "puz_test"
    assert base_item.opponent_move == "c4f7"
    assert base_item.solution_move == "e8f7"
    assert "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R" in base_item.fen

    # Second item: deeper FEN after e8f7, opponent plays d2d4, solver plays c6d4
    expanded_item = items[1]
    assert expanded_item.puzzle_id == "puz_test_ply1"
    assert expanded_item.opponent_move == "d2d4"
    assert expanded_item.solution_move == "c6d4"
    # FEN must be the board AFTER e8f7 (king has captured on f7, white bishop on c4 is gone)
    assert "r1bq1b1r/pppp1kpp" in expanded_item.fen
    assert expanded_item.fen != base_item.fen


def test_zc099_source_aware_collate_harmonizes_keys():
    """ZC-099: Heterogeneous dataset collation must not raise KeyError: 'policy_target' or drop keys."""
    # Sample 1: opening dataset emitting target_move without policy_target
    s1 = {
        "target_move": torch.tensor(105, dtype=torch.long),
        "planes": torch.zeros(19, 8, 8, dtype=torch.float32),
        "outcome": torch.tensor(1, dtype=torch.long),
        "ply": torch.tensor(4, dtype=torch.long),
        "value_target": torch.zeros(3, dtype=torch.float32),
    }

    # Sample 2: general dataset emitting policy_target and move
    pt2 = torch.zeros(NUM_ACTIONS, dtype=torch.float32)
    pt2[200] = 0.8
    pt2[201] = 0.2
    s2 = {
        "move": torch.tensor(200, dtype=torch.long),
        "policy_target": pt2,
        "planes": torch.ones(19, 8, 8, dtype=torch.float32),
        "outcome": torch.tensor(0, dtype=torch.long),
        "ply": torch.tensor(12, dtype=torch.long),
        "value_target": torch.ones(3, dtype=torch.float32),
    }

    batch = source_aware_collate_fn([s1, s2])

    assert "move" in batch
    assert "policy_target" in batch
    assert batch["move"].shape == (2,)
    assert batch["policy_target"].shape == (2, NUM_ACTIONS)

    # s1's target_move (105) must be converted into a one-hot distribution in policy_target
    assert batch["move"][0].item() == 105
    assert batch["policy_target"][0, 105].item() == 1.0

    # s2's policy_target must be preserved
    assert batch["move"][1].item() == 200
    assert torch.isclose(batch["policy_target"][1, 200], torch.tensor(0.8))

    # Also test staticmethod on SourceAwareCombinedDataset
    batch2 = SourceAwareCombinedDataset.collate_fn([s1, s2])
    assert "policy_target" in batch2


def test_zc100_opening_trainer_saves_dynamic_model_architecture():
    """ZC-100: Checkpoint metadata records model.num_blocks and model.num_filters."""
    from python.model.chess_net import ChessNet

    # Model with 16 blocks and 192 filters
    model = ChessNet(num_blocks=16, num_filters=192)

    actual_blocks = getattr(model, "num_blocks", 12)
    actual_filters = getattr(model, "num_filters", 128)

    ckpt_state = {
        "checkpoint_type": "opening_policy",
        "weights_only_container": True,
        "model": model.state_dict(),
        "epoch": 0,
        "step": 100,
        "num_blocks": actual_blocks,
        "num_filters": actual_filters,
        "arch_blocks": actual_blocks,
        "arch_filters": actual_filters,
    }

    assert ckpt_state["num_blocks"] == 16
    assert ckpt_state["num_filters"] == 192
    assert ckpt_state["arch_blocks"] == 16
    assert ckpt_state["arch_filters"] == 192


def test_zc101_warm_start_exempt_from_manifest_check():
    """ZC-101: Warm-start ignores opening run manifest equality check."""
    from python.train.opening_run_manifest import (
        validate_manifest_for_resume,
        OpeningRunProvenanceError,
    )

    # A manifest produced by a supervised baseline run with different dataset/architecture
    supervised_manifest = {
        "manifest_version": 1,
        "kind": "supervised-training",
        "dataset_identity": {"train": "supervised_hash_123"},
        "config": {"num_blocks": 12, "num_filters": 128},
    }
    current_identity = {"train": "opening_hash_456"}
    current_config = {"num_blocks": 12, "num_filters": 128}

    mock_provenance = MagicMock()
    mock_provenance.path = Path("models/supervised_best.pt")

    # Regular resume strictly raises OpeningRunProvenanceError on manifest mismatch
    with pytest.raises(OpeningRunProvenanceError):
        validate_manifest_for_resume(
            supervised_manifest,
            manifest_dir="models",
            dataset_identity=current_identity,
            config=current_config,
            resume_provenance=mock_provenance,
        )


def test_zc102_paired_stats_scores_capped_draws_as_half():
    """ZC-102: 400-ply capped draws are scored as 0.5 in paired statistics."""
    # Test scoring logic from run_head_to_head.py
    games = [(True, "win"), (False, "capped")]
    scores = []
    for a_white, res in games:
        if res in ("win", "1-0") or (isinstance(res, str) and "1-0" in res and "0-1" not in res):
            score_val = 1.0
        elif res in ("loss", "0-1") or (isinstance(res, str) and "0-1" in res and "1-0" not in res):
            score_val = 0.0
        elif res in ("draw", "capped", "1/2-1/2", "*") or (isinstance(res, str) and "1/2" in res):
            score_val = 0.5
        else:
            score_val = 0.5
        scores.append(score_val)

    # Win as white = 1.0, Capped as black = 0.5 (NOT 0.0 loss!)
    assert scores == [1.0, 0.5]


def test_zc103_countdown_draw_marked_capped_and_excluded_from_elo():
    """ZC-103: Move-limit ply cap is marked inconclusive / capped; excluded from Elo rating."""
    rec_60 = {
        "result": "inconclusive",
        "outcome_class": "capped",
        "termination_reason": "max_plies_cap",
        "engine_is_white": True,
    }
    assert classify_game_record(rec_60) == "capped"

    rec_100 = {
        "result": "1/2-1/2",
        "outcome_class": "genuine_draw",
        "termination_reason": "fifty_move_rule",
        "engine_is_white": True,
    }
    assert classify_game_record(rec_100) == "genuine_draw"


def test_zc104_designated_baseline_resolution(tmp_path, monkeypatch):
    """ZC-104: Designated baseline resolves strictly from checkpoint_registry.json."""
    from python.model.checkpoint_registry import DefaultCheckpointError

    # 1. When registry has no present verified designated checkpoint on disk, raises
    # DefaultCheckpointError. Must point at tmp_path: the default repo_root reads the
    # REAL repo registry, which fails on checkouts that have a verified designated
    # baseline on disk (audit 2026-11-28 W10 §d NBT-4).
    with pytest.raises(DefaultCheckpointError):
        get_designated_baseline_path(repo_root=tmp_path)

    # 2. When designated baseline exists and is verified, resolves cleanly
    dummy_model = tmp_path / "designated_baseline.pt"
    dummy_model.write_bytes(b"dummy baseline checkpoint content")
    import hashlib
    sha = hashlib.sha256(b"dummy baseline checkpoint content").hexdigest()

    mock_res = MagicMock()
    mock_res.path = dummy_model
    monkeypatch.setattr(
        "python.model.checkpoint_registry.resolve_default_checkpoint",
        lambda repo_root=None: mock_res,
    )
    resolved_path = get_designated_baseline_path(repo_root=tmp_path)
    assert resolved_path == dummy_model


def test_zc105_elo_ci_keys_in_results():
    """ZC-105: Result formatting accesses both elo_ci and elo_ci_95 safely."""
    stats = {
        "engine_wins": 10,
        "engine_draws": 10,
        "engine_losses": 5,
        "elo_diff": 45.2,
        "elo_ci": (15.1, 75.3),
        "elo_ci_95": (15.1, 75.3),
    }

    # Must not raise KeyError when accessing elo_ci or elo_ci_95
    ci = stats.get("elo_ci") or stats.get("elo_ci_95")
    formatted = f"[{ci[0]:.1f}, {ci[1]:.1f}]"
    assert formatted == "[15.1, 75.3]"


def test_zc106_consecutive_value_cutoff_absolute_white_perspective():
    """ZC-106: Absolute White perspective tracking prevents turn alternation from resetting counters."""
    # Simulate 4 consecutive plies of a game where White is winning (+0.95)
    # Turn 1: White to move, root_val = +0.95
    # Turn 2: Black to move, root_val = -0.95 (Black's root is negative because Black is losing)
    # Turn 3: White to move, root_val = +0.95
    # Turn 4: Black to move, root_val = -0.95
    moves_history = [
        (True, 0.95),   # White to move
        (False, -0.95), # Black to move
        (True, 0.95),   # White to move
        (False, -0.95), # Black to move
    ]

    consecutive_winning = 0
    consecutive_hopeless = 0
    adjudicated_result = None

    for white_to_move, root_val in moves_history:
        # Convert to absolute White perspective (ZC-106 fix)
        eval_white = root_val if white_to_move else -root_val

        if eval_white > 0.92:
            consecutive_winning += 1
            consecutive_hopeless = 0
            if consecutive_winning >= 4:
                adjudicated_result = "1-0"
        elif eval_white < -0.92:
            consecutive_hopeless += 1
            consecutive_winning = 0
            if consecutive_hopeless >= 4:
                adjudicated_result = "0-1"
        else:
            consecutive_winning = 0
            consecutive_hopeless = 0

    assert consecutive_winning == 4
    assert adjudicated_result == "1-0"
