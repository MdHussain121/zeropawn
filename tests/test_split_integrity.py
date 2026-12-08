"""Regression tests for dataset split integrity (F-06) via the production splitter.

Verifies REAL production code (the previous inline-md5 arithmetic verified only
itself — audit S21-F02):
1. Game-level split integrity through ``python.data.build_dataset.process_pgn_game``
   (URL-based game identity + ``hash_game_id`` + the documented
   ``hash % 100: <2 -> val, 2..<3 -> test, else train`` thresholds): every game
   lands in exactly one split, assignment is deterministic, all three buckets
   are reachable, and the threshold boundaries are pinned at real hash buckets.
2. Value-calibration target semantics through the production loader helper
   ``python.data.dataset._outcome_to_value_target`` (single source of truth for
   the outcome -> WDL one-hot mapping that the reliability evaluator scores
   against: expected score = P(W)*1.0 + P(D)*0.5 + P(L)*0.0).
"""

from __future__ import annotations

import io

import chess.pgn
import numpy as np
import pytest

from python.data.build_dataset import hash_game_id, process_pgn_game
from python.data.dataset import OUTCOME_UNAVAILABLE, _outcome_to_value_target


def _game_with_site_identity(site_id: str, result: str = "1-0") -> chess.pgn.Game:
    """Build a minimal legal game whose identity comes from the Site URL.

    extract_game_id() uses the last path segment of http(s) Site headers as the
    game identity, so this pins exactly the id string fed to hash_game_id().
    """
    pgn = f"""
[Event "Split integrity fixture"]
[Site "https://src.test/{site_id}"]
[Date "2026.09.01"]
[White "White"]
[Black "Black"]
[Result "{result}"]

1. e4 e5 {result}
"""
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None
    return game


# Deterministic (sha256-fixed) site ids whose production game-id hashes land in
# the documented threshold buckets: bucket = hash_game_id(id) % 100.
#   game20 -> bucket 1 (val), game32 -> bucket 0 (val),
#   game150 -> bucket 2 (test), game225 -> bucket 3 (train)
BUCKET_VAL_IDS = ("game20", "game32")
BUCKET_TEST_IDS = ("game150",)
BUCKET_TRAIN_IDS = ("game225",)
SWEEP_IDS = [f"game{i}" for i in range(60)]


def test_game_level_split_no_leakage():
    """Production splitter: one deterministic split per game, all three reachable,
    threshold boundaries pinned at the documented 2/3 % buckets."""
    split_of: dict[int, str] = {}

    for site_id in SWEEP_IDS + list(BUCKET_VAL_IDS + BUCKET_TEST_IDS + BUCKET_TRAIN_IDS):
        game = _game_with_site_identity(site_id)
        game_id, split, _positions = process_pgn_game(game)
        assert split in ("train", "val", "test"), f"unknown split name {split!r}"
        assert game_id == hash_game_id(site_id), (
            "URL-based identity must be the hash_game_id() input"
        )
        # Determinism: a second pass through the real splitter must agree.
        _gid2, split2, _ = process_pgn_game(_game_with_site_identity(site_id))
        assert split2 == split, f"split assignment for {site_id} is not deterministic"
        # Exactly one split per game id (no double assignment / leakage).
        assert game_id not in split_of or split_of[game_id] == split
        split_of[game_id] = split

    train_ids = {gid for gid, s in split_of.items() if s == "train"}
    val_ids = {gid for gid, s in split_of.items() if s == "val"}
    test_ids = {gid for gid, s in split_of.items() if s == "test"}
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(split_of)
    assert not (train_ids & val_ids), "Leakage detected between Train and Val!"
    assert not (train_ids & test_ids), "Leakage detected between Train and Test!"
    assert not (val_ids & test_ids), "Leakage detected between Val and Test!"

    # All three splits must actually be reachable by the production thresholds.
    assert train_ids and val_ids and test_ids, (
        "process_pgn_game must realize all three buckets over the sweep"
    )

    # Pin the documented thresholds at real bucket boundaries:
    # hash % 100 < 2 -> val, 2 <= hash % 100 < 3 -> test, otherwise train.
    for site_id in BUCKET_VAL_IDS:
        assert hash_game_id(site_id) % 100 < 2
        _, split, _ = process_pgn_game(_game_with_site_identity(site_id))
        assert split == "val", f"bucket<{2} site {site_id} must land in val, got {split}"
    for site_id in BUCKET_TEST_IDS:
        assert hash_game_id(site_id) % 100 == 2
        _, split, _ = process_pgn_game(_game_with_site_identity(site_id))
        assert split == "test", f"bucket-2 site {site_id} must land in test, got {split}"
    for site_id in BUCKET_TRAIN_IDS:
        assert hash_game_id(site_id) % 100 == 3
        _, split, _ = process_pgn_game(_game_with_site_identity(site_id))
        assert split == "train", f"bucket-3 site {site_id} must land in train, got {split}"


def test_value_calibration_target_semantics():
    """Production value-target mapping: one-hot WDL for 0/1/2, all-zero (masked)
    for the 255 sentinel, corrupt bytes raise — and the derived expected score
    matches the reliability evaluator's actual-score contract (W=1.0, D=0.5, L=0.0)."""
    expected_score = np.array([1.0, 0.5, 0.0])  # P(W) + 0.5 P(D) + 0.0 P(L)

    # Perfect one-hot cases.
    targets = _outcome_to_value_target(np.array([0, 1, 2], dtype=np.uint8), is_syzygy=False)
    assert targets.shape == (3, 3)
    np.testing.assert_allclose(targets, np.eye(3))
    for row, score in zip(targets, expected_score):
        assert row @ expected_score == score

    # The 255 sentinel stays all-zero so the WDL loss masks it (ZC-167).
    masked = _outcome_to_value_target(
        np.array([OUTCOME_UNAVAILABLE], dtype=np.uint8), is_syzygy=False
    )
    assert float(masked.sum()) == 0.0
    assert float(masked[0] @ expected_score) == 0.0

    # Mixed batch keeps sentinel rows zero while real rows carry their targets.
    mixed = _outcome_to_value_target(
        np.array([0, OUTCOME_UNAVAILABLE, 2], dtype=np.uint8), is_syzygy=False
    )
    np.testing.assert_allclose(mixed[0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(mixed[1], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(mixed[2], [0.0, 0.0, 1.0])

    # Corrupt outcome bytes fail closed (ZC-006) instead of silently calibrating.
    with pytest.raises(ValueError, match="Corrupt outcome byte"):
        _outcome_to_value_target(np.array([3], dtype=np.uint8), is_syzygy=False)
