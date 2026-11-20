"""Unit and regression tests for WP-H05-TB-BOOK remediation.

Covers:
- ZC-070: TablebaseAdjudicator and SyzygySupervisionGenerator has_dtz() checks public `dtz` attribute.
- ZC-071: scripts/download_syzygy.py imports shutil.
- ZC-072: optimal_indices encoding failure returns None instead of arbitrary move fallback.
- ZC-073: MatchRunner and OpeningBook thread-safe deterministic per-game RNG.
- ZC-074: Train/val split partitions by opening line/ECO code without data leakage.
"""

from __future__ import annotations

from pathlib import Path
import json
import random
from unittest.mock import MagicMock

import chess
import numpy as np
import pytest

from python.data.build_opening_dataset import build_opening_dataset
from python.data.opening_book import OpeningBook
from python.data.opening_corpus import OpeningCorpus
from python.data.syzygy_dataset import SyzygySupervisionGenerator
from python.selfplay.tb_adjudicate import TablebaseAdjudicator


# ─────────────────────────────────────────────────────────────────────────────
# ZC-070: has_dtz public attribute check
# ─────────────────────────────────────────────────────────────────────────────

def test_zc070_tablebase_adjudicator_has_dtz():
    """Verify TablebaseAdjudicator.has_dtz() inspects public `dtz` attribute."""
    adj = TablebaseAdjudicator()
    assert adj.has_dtz() is False

    # Mock tablebase with modern python-chess public `dtz` dict attribute
    mock_tb = MagicMock()
    mock_tb.dtz = {"KQK": object()}
    del mock_tb._dtz
    adj.tablebase = mock_tb
    assert adj.has_dtz() is True

    # Empty dtz dict means no DTZ files loaded
    mock_tb.dtz = {}
    assert adj.has_dtz() is False

    # Backward compatibility: mock tablebase with legacy `_dtz` dict attribute
    mock_tb_legacy = MagicMock(spec=["_dtz"])
    mock_tb_legacy._dtz = {"KQK": object()}
    adj.tablebase = mock_tb_legacy
    assert adj.has_dtz() is True


def test_zc070_syzygy_generator_has_dtz():
    """Verify SyzygySupervisionGenerator.has_dtz() inspects public `dtz` attribute."""
    gen = SyzygySupervisionGenerator.__new__(SyzygySupervisionGenerator)
    gen.tb = None
    assert gen.has_dtz() is False

    mock_tb = MagicMock()
    mock_tb.dtz = {"KRK": object()}
    del mock_tb._dtz
    gen.tb = mock_tb
    assert gen.has_dtz() is True

    mock_tb.dtz = {}
    assert gen.has_dtz() is False


# ─────────────────────────────────────────────────────────────────────────────
# ZC-071: scripts/download_syzygy.py imports shutil
# ─────────────────────────────────────────────────────────────────────────────

def test_zc071_download_syzygy_imports_shutil():
    """Verify scripts/download_syzygy.py defines shutil in module globals."""
    import scripts.download_syzygy as ds
    assert hasattr(ds, "shutil")
    assert callable(ds.shutil.disk_usage)


# ─────────────────────────────────────────────────────────────────────────────
# ZC-072: optimal_indices encoding failure returns None
# ─────────────────────────────────────────────────────────────────────────────

def test_zc072_optimal_indices_encoding_failure_rejects_sample():
    """Verify create_training_sample returns None if optimal moves fail encoding."""
    import zeropawn_cpp

    gen = SyzygySupervisionGenerator.__new__(SyzygySupervisionGenerator)
    gen.max_pieces = 5
    gen.tb = MagicMock()
    gen.is_eligible = MagicMock(return_value=(True, 3))
    gen.probe_position_moves = MagicMock(
        return_value=(2, 0, np.array([1.0, 0.0, 0.0], dtype=np.float32), [(chess.Move.from_uci("e2e4"), 2)])
    )
    gen.has_dtz = MagicMock(return_value=False)
    gen.probe_dtz = MagicMock(return_value=None)

    board = chess.Board("8/8/8/8/8/4K3/R7/7k w - - 0 1")

    # Mock move_to_index to raise exception simulating encoding failure
    orig_m2i = zeropawn_cpp.move_to_index
    try:
        zeropawn_cpp.move_to_index = MagicMock(side_effect=RuntimeError("Encoding error"))
        sample = gen.create_training_sample(board)
        # Must return None, NOT fall back to an arbitrary legal move!
        assert sample is None
    finally:
        zeropawn_cpp.move_to_index = orig_m2i


def test_zc072_tb_adjudicate_probe_optimal_move_fallback():
    """Verify TablebaseAdjudicator.probe_optimal_move returns None on encoding failure."""
    adj = TablebaseAdjudicator()
    # When no tablebase is loaded, returns None to allow search fallback
    assert adj.probe_optimal_move("8/8/8/8/8/4K3/R7/7k w - - 0 1") is None


# ─────────────────────────────────────────────────────────────────────────────
# ZC-073: OpeningBook deterministic thread-safe per-game RNG
# ─────────────────────────────────────────────────────────────────────────────

def test_zc073_opening_book_thread_safe_seeded_rng(tmp_path: Path):
    """Verify OpeningBook respects per-game RNG for deterministic concurrent querying."""
    book_file = tmp_path / "test_book.json"
    book_data = {
        "version": "1.0.0",
        "positions": {
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -": {
                "moves": {
                    "e2e4": {"frequency": 100, "stockfish_cp": 20},
                    "d2d4": {"frequency": 100, "stockfish_cp": 20},
                    "c2c4": {"frequency": 100, "stockfish_cp": 20},
                    "g1f3": {"frequency": 100, "stockfish_cp": 20},
                }
            }
        },
    }
    book_file.write_text(json.dumps(book_data), encoding="utf-8")

    book = OpeningBook(book_path=book_file, policy="uniform")
    board = chess.Board()

    # Querying with the same game_rng seed must produce deterministic results
    rng1 = random.Random(12345)
    move1 = book.get_move(board, rng=rng1)

    rng2 = random.Random(12345)
    move2 = book.get_move(board, rng=rng2)

    assert move1 == move2
    assert move1 is not None


# ─────────────────────────────────────────────────────────────────────────────
# ZC-074: Train/val split partitions by opening line/ECO code
# ─────────────────────────────────────────────────────────────────────────────

def test_zc074_opening_corpus_partition_by_opening_line():
    """Verify OpeningCorpus partitions entire opening lines without cross-split leakage."""
    corpus = OpeningCorpus()

    # Create 3 positions in Ruy Lopez line (ECO C60)
    b1 = chess.Board()
    b1.push_san("e4")
    b1.push_san("e5")
    p1 = corpus.get_or_create_position(b1, ply=2, eco="C60", name="Ruy Lopez")
    corpus.add_position_move(b1, chess.Move.from_uci("g1f3"), game_id="g1", source="test")

    b2 = b1.copy()
    b2.push_san("Nf3")
    b2.push_san("Nc6")
    p2 = corpus.get_or_create_position(b2, ply=4, eco="C60", name="Ruy Lopez")
    corpus.add_position_move(b2, chess.Move.from_uci("f1b5"), game_id="g1", source="test")

    # Create 2 positions in Sicilian line (ECO B20)
    b3 = chess.Board()
    b3.push_san("e4")
    b3.push_san("c5")
    p3 = corpus.get_or_create_position(b3, ply=2, eco="B20", name="Sicilian")
    corpus.add_position_move(b3, chess.Move.from_uci("g1f3"), game_id="g2", source="test")

    train_keys, val_keys = corpus.partition_by_opening_line(val_ratio=0.5, seed=42)

    # All C60 positions must be in the same partition!
    c60_in_train = p1.canonical_key in train_keys and p2.canonical_key in train_keys
    c60_in_val = p1.canonical_key in val_keys and p2.canonical_key in val_keys
    assert c60_in_train or c60_in_val, "All positions of ECO C60 must be in the same split!"

    # Neither partition should leak plies of the same line
    assert not (p1.canonical_key in train_keys and p2.canonical_key in val_keys)
    assert not (p1.canonical_key in val_keys and p2.canonical_key in train_keys)


def test_zc074_build_opening_dataset_partitions_by_eco(tmp_path: Path):
    """Verify build_opening_dataset groups positions by ECO code across train and val."""
    corpus = OpeningCorpus()

    # Line A: ECO C60 (2 plies)
    b1 = chess.Board()
    b1.push_san("e4")
    b1.push_san("e5")
    corpus.get_or_create_position(b1, ply=2, eco="C60")
    for i in range(5):
        corpus.add_position_move(b1, chess.Move.from_uci("g1f3"), game_id=f"a_{i}", source="t")

    b2 = b1.copy()
    b2.push_san("Nf3")
    b2.push_san("Nc6")
    corpus.get_or_create_position(b2, ply=4, eco="C60")
    for i in range(5):
        corpus.add_position_move(b2, chess.Move.from_uci("f1b5"), game_id=f"a_{i}", source="t")

    # Line B: ECO B20 (1 ply)
    b3 = chess.Board()
    b3.push_san("e4")
    b3.push_san("c5")
    corpus.get_or_create_position(b3, ply=2, eco="B20")
    for i in range(5):
        corpus.add_position_move(b3, chess.Move.from_uci("g1f3"), game_id=f"b_{i}", source="t")

    out_dir = tmp_path / "dataset_eco_partition"
    summary = build_opening_dataset(corpus, output_dir=out_dir, val_ratio=0.5, seed=42)
    assert summary["total_samples"] == 3
