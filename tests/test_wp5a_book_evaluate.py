"""Regression tests for WP5a / S05-F20: `book evaluate` must not silently
discard previously Stockfish-qualified moves when rewriting its input book.

Before the fix, run_book_evaluate reconstructed the OpeningCorpus from the book
JSON restoring only `frequency` and synthetic `distinct_game_ids`; the stored
stockfish_cp / stockfish_mate / stockfish_sound / stockfish_evaluated evidence
was dropped, so any move that was stockfish-qualified but had frequency below
min_game_frequency was re-qualified as "pending" and deleted from the canonical
book by the include_all=False re-export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import pytest

from python.cli import commands_book
from python.data.opening_corpus import canonical_position_key


class _StubSoundnessEvaluator:
    """Stands in for StockfishSoundnessEvaluator (no engine subprocess)."""

    def __init__(self, *args, **kwargs):
        self.closed = False

    def evaluate_corpus_positions(self, corpus, max_positions=None, nodes=None, **kwargs):
        return {
            "positions_processed": 0,
            "moves_evaluated": 0,
            "sound_moves_found": 0,
            "cache_size": 0,
        }

    def close(self):
        self.closed = True


def _make_book(path: Path) -> Path:
    """Build a minimal curated-book JSON with one frequency-qualified move and
    one stockfish-qualified move whose frequency is below min_game_frequency."""
    board_start = chess.Board()
    board_after_e4 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    data = {
        "version": "1.0.0",
        "min_game_frequency": 5,
        "sf_soundness_threshold_cp": -30.0,
        "summary": {},
        "positions": {
            canonical_position_key(board_start): {
                "canonical_key": canonical_position_key(board_start),
                "fen": board_start.fen(),
                "side_to_move": True,
                "ply": 0,
                "moves": {
                    "e2e4": {
                        "uci": "e2e4",
                        "san": "e4",
                        "frequency": 10,
                        "distinct_games_count": 10,
                        "sources": ["elite_2500_pgn"],
                        "stockfish_cp": None,
                        "stockfish_mate": None,
                        "stockfish_sound": None,
                        "stockfish_evaluated": False,
                        "qualification": "frequency",
                    }
                },
            },
            canonical_position_key(board_after_e4): {
                "canonical_key": canonical_position_key(board_after_e4),
                "fen": board_after_e4.fen(),
                "side_to_move": False,
                "ply": 1,
                "moves": {
                    "e7e5": {
                        "uci": "e7e5",
                        "san": "e5",
                        "frequency": 1,
                        "distinct_games_count": 1,
                        "sources": ["catalog_json"],
                        "stockfish_cp": 25.0,
                        "stockfish_mate": None,
                        "stockfish_sound": True,
                        "stockfish_evaluated": True,
                        "qualification": "stockfish",
                    }
                },
            },
        },
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_book_evaluate_preserves_stockfish_qualified_moves(tmp_path, monkeypatch):
    book_path = _make_book(tmp_path / "curated_book.json")
    monkeypatch.setattr(commands_book, "StockfishSoundnessEvaluator", _StubSoundnessEvaluator)

    args = argparse.Namespace(book=str(book_path), max_positions=20, nodes=1000)
    rc = commands_book.run_book_evaluate(args)
    assert rc == 0

    out = json.loads(book_path.read_text(encoding="utf-8"))
    board_after_e4 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    key = canonical_position_key(board_after_e4)
    assert key in out["positions"], (
        "stockfish-qualified position dropped entirely from the canonical book"
    )
    moves = out["positions"][key]["moves"]
    assert "e7e5" in moves, (
        "previously stockfish-qualified move (freq < min_game_frequency) was "
        "deleted from the canonical book by the re-export"
    )
    ev = moves["e7e5"]
    assert ev.get("stockfish_evaluated") is True
    assert ev.get("stockfish_sound") is True
    assert ev.get("stockfish_cp") == pytest.approx(25.0)
    assert ev.get("qualification") in ("stockfish", "both")

    # Control: the frequency-qualified startpos move must also survive.
    board_start = chess.Board()
    start_moves = out["positions"][canonical_position_key(board_start)]["moves"]
    assert "e2e4" in start_moves


def test_book_evaluate_keeps_fresh_evaluations_over_stored(tmp_path, monkeypatch):
    """A fresh Stockfish evaluation of a move must take precedence over the
    stored evidence instead of being blocked by it."""

    class _FreshEvaluator(_StubSoundnessEvaluator):
        def evaluate_corpus_positions(self, corpus, max_positions=None, nodes=None, **kwargs):
            board_start = chess.Board()
            pos = corpus.positions[canonical_position_key(board_start)]
            ev = pos.moves["e2e4"]
            ev.stockfish_cp = -150.0
            ev.stockfish_mate = None
            ev.stockfish_sound = False
            ev.stockfish_evaluated = True
            return {
                "positions_processed": 1,
                "moves_evaluated": 1,
                "sound_moves_found": 0,
                "cache_size": 0,
            }

    book_path = _make_book(tmp_path / "curated_book.json")
    monkeypatch.setattr(commands_book, "StockfishSoundnessEvaluator", _FreshEvaluator)

    args = argparse.Namespace(book=str(book_path), max_positions=20, nodes=1000)
    assert commands_book.run_book_evaluate(args) == 0

    out = json.loads(book_path.read_text(encoding="utf-8"))
    board_start = chess.Board()
    ev = out["positions"][canonical_position_key(board_start)]["moves"]["e2e4"]
    assert ev.get("stockfish_evaluated") is True
    assert ev.get("stockfish_sound") is False
    assert ev.get("stockfish_cp") == pytest.approx(-150.0)
    # freq=10 still qualifies by frequency even though the fresh eval is unsound.
    assert ev.get("qualification") in ("frequency", "both")
