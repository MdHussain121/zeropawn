"""Polyglot (.bin) opening-book adapter tests (adoption ADP-08).

The fixtures write REAL Polyglot entries (16 bytes each: 8-byte big-endian
Zobrist key, then little-endian move / weight / learn), so the adapter is
exercised against the actual on-disk format rather than a mock.
"""

from __future__ import annotations

import struct

import chess
import chess.polyglot
import pytest

from python.data.opening_book import OpeningBook

_PROMO = {
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
}


def _polyglot_move(move: chess.Move) -> int:
    """Encode a python-chess move in Polyglot's 16-bit layout."""
    promo = _PROMO.get(move.promotion, 0) if move.promotion else 0
    return (
        (move.to_square & 7)
        | (((move.to_square >> 3) & 7) << 3)
        | ((move.from_square & 7) << 6)
        | (((move.from_square >> 3) & 7) << 9)
        | (promo << 12)
    )


# Polyglot entries are 16 bytes and python-chess reads them with
# struct.Struct(">QHHI") — every field big-endian, which is what a real book
# on disk must look like for this reader.
_ENTRY = struct.Struct(">QHHI")


def _append_entry(path, board: chess.Board, move: chess.Move, weight: int = 100) -> None:
    with open(path, "ab") as handle:
        handle.write(
            _ENTRY.pack(
                chess.polyglot.zobrist_hash(board),
                _polyglot_move(move),
                weight,
                0,
            )
        )


def test_polyglot_book_returns_a_legal_weighted_move(tmp_path):
    board = chess.Board()
    book = tmp_path / "book.bin"
    _append_entry(book, board, chess.Move.from_uci("e2e4"), weight=250)

    opening = OpeningBook(book_path=book, policy="frequency", enabled=True)
    try:
        assert opening.available
        result = opening.lookup(board)
        assert result is not None
        uci, meta = result
        assert uci == "e2e4"
        assert meta["source"] == "polyglot"
        assert meta["weight"] == 250
    finally:
        opening.close()


def test_polyglot_best_policy_picks_the_heaviest_entry(tmp_path):
    board = chess.Board()
    book = tmp_path / "book.bin"
    _append_entry(book, board, chess.Move.from_uci("e2e4"), weight=10)
    _append_entry(book, board, chess.Move.from_uci("d2d4"), weight=900)

    opening = OpeningBook(book_path=book, policy="best", enabled=True)
    try:
        result = opening.lookup(board)
        assert result is not None
        assert result[0] == "d2d4"
    finally:
        opening.close()


def test_polyglot_respects_max_depth_plies(tmp_path):
    board = chess.Board()
    book = tmp_path / "book.bin"
    _append_entry(book, board, chess.Move.from_uci("e2e4"))

    opening = OpeningBook(book_path=book, max_depth_plies=0, enabled=True)
    try:
        assert opening.lookup(board, current_ply=0) is None
    finally:
        opening.close()


def test_missing_book_file_is_reported_unavailable(tmp_path):
    opening = OpeningBook(book_path=tmp_path / "absent.json", enabled=True)
    assert opening.available is False
    assert opening.lookup(chess.Board()) is None


def test_json_catalog_still_works(tmp_path):
    import json

    board = chess.Board()
    key = board.epd(en_passant="pawns")
    catalog = {
        "positions": {
            key: {
                "canonical_key": key,
                "fen": board.fen(),
                "side_to_move": True,
                "ply": 0,
                "moves": {"e2e4": {"uci": "e2e4", "frequency": 5}},
            }
        }
    }
    path = tmp_path / "book.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")

    opening = OpeningBook(book_path=path, policy="frequency", enabled=True)
    assert opening.available
    result = opening.lookup(board)
    assert result is not None
    assert result[0] == "e2e4"
