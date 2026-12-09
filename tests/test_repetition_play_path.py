"""Repetition-plane fidelity across the play paths (SR-01 regression tests).

Plane 30 of the 32-plane encoding is the 2-fold repetition flag
(``is_repetition(1)`` — the position was seen once before). The 2026-10-26
audit found match/UCI/puzzle play rebuilt a ChessGame from FEN for encoding,
which has no move history, so the repetition plane was always 0 — a systematic
train/play input mismatch. These tests pin the corrected behavior:

1. The live-game C++ encoding sets plane 30 on a second occurrence.
2. The UCI ``position startpos moves ...`` path preserves the same semantics.
3. The match-runner eval callback sees the same planes as the self-play path.
4. A FEN-rebuilt game genuinely lacks history — the uncertainty must be
   visible (plane 30 reads 0), never fabricated.
5. Threefold adjudication still works through the same history.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import python  # noqa: F401
import zeropawn_cpp

REPETITION_PLANE = 30


def _play(game: zeropawn_cpp.ChessGame, uci_moves: list[str]) -> None:
    for uci in uci_moves:
        assert game.is_legal(uci), f"illegal move in test sequence: {uci}"
        game.make_move_uci(uci)


def _repetition_plane(planes: np.ndarray) -> float:
    # The flag is broadcast across the whole 8x8 plane (encoder.cpp fills all
    # 64 cells with 1.0); read it back as a 0/1 scalar via max().
    return float(planes[REPETITION_PLANE].max())


def test_repetition_plane_zero_on_first_occurrence():
    game = zeropawn_cpp.ChessGame()
    planes = zeropawn_cpp.encode_state(game)
    assert _repetition_plane(planes) == 0.0


def test_repetition_plane_set_on_second_occurrence():
    # Nf3 Nf6 Ng1 Ng8 returns the game to the initial position (seen once
    # before) with the same side to move: the 2-fold repetition flag must set.
    game = zeropawn_cpp.ChessGame()
    _play(game, ["g1f3", "g8f6", "f3g1", "f6g8"])
    # Knight round-trip returns the game to the initial position.
    assert game.get_fen().split()[0] == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    planes = zeropawn_cpp.encode_state(game)
    assert _repetition_plane(planes) == 1.0

    # A fresh FEN-rebuilt game at the same position has NO history: the
    # uncertainty is real and must stay visible, not be fabricated away.
    rebuilt = zeropawn_cpp.ChessGame(game.get_fen())
    assert _repetition_plane(zeropawn_cpp.encode_state(rebuilt)) == 0.0


def test_repetition_mid_game_not_only_startpos():
    # Repeat a mid-game position: e2e4 e7e5 g1f3 b8c6 f1c4 ... then shuffle a
    # knight back and forth twice to revisit a position.
    game = zeropawn_cpp.ChessGame()
    seq = ["e2e4", "e7e5", "g1f3", "g8f6", "f3g1", "f6g8"]
    _play(game, seq[:4])
    planes_before = zeropawn_cpp.encode_state(game)
    _play(game, seq[4:])
    planes_after = zeropawn_cpp.encode_state(game)
    # Position after 6 plies == position after 2 plies (seen once before).
    assert _repetition_plane(planes_after) == 1.0
    # The pre-repeat position itself was unique so far.
    assert _repetition_plane(planes_before) == 0.0


def test_uci_position_moves_path_preserves_repetition():
    from python.uci.uci_engine import UCIEngine

    engine = UCIEngine(checkpoint_path=None)
    try:
        engine.handle_line("ucinewgame")
        engine.handle_line("position startpos moves g1f3 g8f6 f3g1 f6g8")
        planes = zeropawn_cpp.encode_state(engine.game)
        assert _repetition_plane(planes) == 1.0
    finally:
        pass


# NOTE (audit 2026-11-28 W9 §d B1.5): the former
# test_match_runner_eval_callback_uses_live_history asserted
# np.array_equal(encode_state(game), encode_state(game)) — the same
# deterministic call twice. Deleted: the MatchRunner eval-callback history
# property (serial AND batched paths) is genuinely proven by the EncodeSpy at
# tests/test_repetition_plane_parity.py::test_match_runner_callbacks_encode_history_game.


def test_threefold_repetition_adjudicated_in_cpp_game():
    game = zeropawn_cpp.ChessGame()
    # Visit the start position three times total.
    for _ in range(2):
        _play(game, ["g1f3", "g8f6", "f3g1", "f6g8"])
    assert game.is_repetition(2), "start position should now have occurred 3 times"
    assert game.is_game_over(), "threefold repetition must adjudicate as game over"


def test_repetition_flag_agrees_with_is_repetition_across_paths():
    """Encoder plane 30 and ChessGame.is_repetition(1) must agree at every ply
    of a knight-shuffle game (single shared C++ implementation)."""
    game = zeropawn_cpp.ChessGame()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"]:
        _play(game, [uci])
        planes = zeropawn_cpp.encode_state(game)
        expected = 1.0 if game.is_repetition(1) else 0.0
        assert _repetition_plane(planes) == expected, f"plane 30 mismatch after {uci}"


def test_nn_cache_does_not_share_draw_different_transpositions():
    """SR-02: the NN-cache key must include draw-relevant history. The start
    position reached with halfmove clock 4 (after a knight round-trip) must
    NOT reuse the evaluation cached for the fresh start position (clock 0)."""
    calls = []
    knight_move = zeropawn_cpp.ChessGame().string_to_action("g1f3")

    def counting_eval(game):
        calls.append(game.half_move_clock())
        # Bias the prior hard toward the knight move: pawn pushes reset the
        # halfmove clock to 0 and legitimately share entries across the two
        # games, so the discriminating node must be a knight move (clock 1
        # vs clock 5, identical placement).
        policy = np.full(game.num_actions(), 1.0 / game.num_actions(), dtype=np.float32)
        policy[knight_move] = 100.0
        return (policy, 0.0)

    cfg = zeropawn_cpp.MCTSConfig()
    cfg.add_noise = False
    mcts = zeropawn_cpp.MCTS(cfg)

    fresh = zeropawn_cpp.ChessGame()
    mcts.search(fresh, 8, counting_eval)
    calls_after_fresh = len(calls)
    assert calls_after_fresh >= 1

    round_trip = zeropawn_cpp.ChessGame()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        round_trip.make_move_uci(uci)
    assert round_trip.get_fen().split()[0] == fresh.get_fen().split()[0]
    assert round_trip.half_move_clock() == 4

    mcts.search(round_trip, 8, counting_eval)
    # The clock-4 root and the clock-5 knight child are transpositions of
    # clock-0/1 entries: with the fixed key they MUST be fresh evaluations
    # (the pre-fix key hit the clock-0 entries and added zero calls). Deeper
    # siblings may legitimately share (pawn children reset the clock to 0 in
    # both games — same placement AND same draw state).
    new_calls = calls[calls_after_fresh:]
    assert len(new_calls) >= 2, (
        f"second search made {len(new_calls)} fresh evaluations; "
        "draw-different transpositions shared cache entries"
    )
    assert 4 in [c for c in new_calls], f"clock-4 root not re-evaluated: {new_calls}"
