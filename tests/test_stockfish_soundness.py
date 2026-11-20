"""Tests for Stockfish Soundness Evaluation, Perspective Normalization, and Union Qualification."""

from __future__ import annotations

from unittest.mock import MagicMock

import chess
import pytest

from python.data.opening_corpus import OpeningCorpus
from python.data.stockfish_soundness import StockfishSoundnessEvaluator


class _MockStockfishProcess:
    """Mock Stockfish process returning scripted UCI output lines."""

    def __init__(self, responses: list[list[str]] | None = None):
        self.responses = list(responses or [])
        self.current_response: list[str] = []
        self._line_queue = MagicMock()
        self._line_queue.empty.return_value = True

    def flush_queue(self):
        self.current_response = []

    def _send_cmd(self, cmd: str):
        if cmd.startswith("go ") and self.responses:
            self.current_response = list(self.responses.pop(0))

    def _readline(self, timeout: float = 0.2) -> str | None:
        if self.current_response:
            return self.current_response.pop(0)
        return None

    def is_alive(self) -> bool:
        return True

    def recover_from_timeout(self):
        pass


def test_perspective_normalization_mock():
    """Verify that child evaluation is correctly inverted to the moving player's perspective.

    Tests Stockfish stdout line parsing and perspective arithmetic through
    evaluate_candidate_move, rather than injecting pre-inverted scores into cache (ZC-139).
    """
    evaluator = StockfishSoundnessEvaluator(cache_path=None, allowable_drop_cp=30.0)
    parent = chess.Board()
    move_e4 = chess.Move.from_uci("e2e4")

    # When mover plays e4, child is opponent's turn.
    # Case 1: Child evaluated at -40 cp (unfavorable to opponent).
    # Mover evaluation must be negated to +40 cp (sound >= -30 cp drop from 0.0).
    mock_proc = _MockStockfishProcess([
        ["info depth 10 score cp -40 nodes 1000 pv e7e5", "bestmove e7e5"],
        ["info depth 10 score cp 200 nodes 1000 pv h7h5", "bestmove h7h5"],
    ])
    evaluator._evaluator = mock_proc

    cp, mate, sound = evaluator.evaluate_candidate_move(parent, move_e4, parent_eval_cp=0.0)
    assert cp == 40.0
    assert mate is None
    assert sound is True

    # Case 2: Child evaluated at +200 cp (favorable to opponent).
    # Mover evaluation must be negated to -200 cp (unsound: drop = 200 cp > 30 cp).
    move_h4 = chess.Move.from_uci("h2h4")
    cp_h4, mate_h4, sound_h4 = evaluator.evaluate_candidate_move(parent, move_h4, parent_eval_cp=0.0)
    assert cp_h4 == -200.0
    assert mate_h4 is None
    assert sound_h4 is False


def test_mate_score_handling():
    """Verify mate score normalization for decisive wins and losses through evaluate_candidate_move."""
    evaluator = StockfishSoundnessEvaluator(cache_path=None, allowable_drop_cp=30.0)
    parent = chess.Board()
    move = chess.Move.from_uci("e2e4")

    # Mover mates opponent in 2 moves: child has score mate -2 (opponent gets mated).
    # Mover mate must be -(-2) = +2, score +10000 cp, sound=True.
    mock_proc = _MockStockfishProcess([
        ["info depth 5 score mate -2 nodes 500 pv e7e5", "bestmove e7e5"],
        ["info depth 5 score mate 3 nodes 500 pv e7e5", "bestmove e7e5"],
    ])
    evaluator._evaluator = mock_proc

    cp_win, mate_win, sound_win = evaluator.evaluate_candidate_move(parent, move, parent_eval_cp=0.0)
    assert cp_win == 10000.0
    assert mate_win == 2
    assert sound_win is True

    # Opponent mates mover in 3 moves: child has score mate 3 (opponent delivers mate).
    # Mover mate must be -(3) = -3, score -10000 cp, sound=False.
    move_h4 = chess.Move.from_uci("h2h4")
    cp_loss, mate_loss, sound_loss = evaluator.evaluate_candidate_move(parent, move_h4, parent_eval_cp=0.0)
    assert cp_loss == -10000.0
    assert mate_loss == -3
    assert sound_loss is False


def test_union_qualification_rule():
    """Verify the OR qualification rule:

    Qualifies if:
      frequency >= 5 OR stockfish_cp >= -30 cp
    """
    corpus = OpeningCorpus(min_game_frequency=5, sf_soundness_threshold_cp=-30.0)
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")

    # Case 1: freq < 5, unevaluated -> pending
    corpus.add_position_move(board, move, game_id="g1", source="test")
    corpus.update_qualification_status()
    pos = corpus.get_or_create_position(board)
    assert pos.moves["e2e4"].qualification == "pending"

    # Case 2: freq < 5, but stockfish eval >= -30 cp -> stockfish qualified!
    pos.moves["e2e4"].stockfish_evaluated = True
    pos.moves["e2e4"].stockfish_cp = -15.0  # -15 cp >= -30 cp
    corpus.update_qualification_status()
    assert pos.moves["e2e4"].qualification == "stockfish"

    # Case 3: freq >= 5 and stockfish eval >= -30 cp -> both qualified!
    for i in range(2, 6):
        corpus.add_position_move(board, move, game_id=f"g{i}", source="test")
    corpus.update_qualification_status()
    assert pos.moves["e2e4"].qualification == "both"

    # Case 4: freq >= 5 but stockfish eval < -30 cp -> frequency qualified! (Union rule)
    pos.moves["e2e4"].stockfish_cp = -120.0
    corpus.update_qualification_status()
    assert pos.moves["e2e4"].qualification == "frequency"

    # Case 5: freq < 5 and stockfish eval < -30 cp -> rejected
    move_bad = chess.Move.from_uci("a2a3")
    corpus.add_position_move(board, move_bad, game_id="g1", source="test")
    pos.moves["a2a3"].stockfish_evaluated = True
    pos.moves["a2a3"].stockfish_cp = -150.0
    corpus.update_qualification_status()
    assert pos.moves["a2a3"].qualification == "rejected"


def test_zc065_score_drop_soundness():
    """ZC-065: Soundness must be measured by parent position score drop rather than static zero."""
    evaluator = StockfishSoundnessEvaluator(cache_path=None, allowable_drop_cp=50.0)
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")

    # In a winning position (+800 cp), a move dropping to +300 cp is a 500 cp blunder -> UNSOUND
    with pytest.MonkeyPatch.context() as mp:
        # Mock child evaluation to return -300 cp (opponent perspective => mover has +300 cp)
        mp.setattr(evaluator, "_evaluate_fen", lambda fen, nodes, timeout=15.0: (-300.0, None))
        cp, mate, is_sound = evaluator.evaluate_candidate_move(board, move, parent_eval_cp=800.0)
        assert cp == 300.0
        assert is_sound is False

    # In a disadvantageous position (-150 cp), best move maintaining -150 cp (drop = 0 cp) -> SOUND
    evaluator.cache.clear()
    with pytest.MonkeyPatch.context() as mp:
        # Mock child evaluation to return +150 cp (opponent perspective => mover has -150 cp)
        mp.setattr(evaluator, "_evaluate_fen", lambda fen, nodes, timeout=15.0: (150.0, None))
        cp, mate, is_sound = evaluator.evaluate_candidate_move(board, move, parent_eval_cp=-150.0)
        assert cp == -150.0
        assert is_sound is True


def test_zc066_failed_evaluation_leaves_move_pending():
    """ZC-066: Failed or timed-out evaluation returns None and leaves move pending, not rejected."""
    evaluator = StockfishSoundnessEvaluator(cache_path=None)
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")

    # 1. evaluate_candidate_move returns (None, None, None) on failure
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluator, "_evaluate_fen", lambda fen, nodes, timeout=15.0: (None, None))
        cp, mate, is_sound = evaluator.evaluate_candidate_move(board, move, parent_eval_cp=0.0)
        assert cp is None
        assert mate is None
        assert is_sound is None

    # 2. evaluate_corpus_positions leaves failed moves as pending
    corpus = OpeningCorpus(min_game_frequency=5)
    corpus.add_position_move(board, move, game_id="g1", source="test")
    pos = corpus.get_or_create_position(board)
    assert not pos.moves["e2e4"].stockfish_evaluated

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluator, "_evaluate_fen", lambda fen, nodes, timeout=15.0: (None, None))
        evaluator.evaluate_corpus_positions(corpus, max_positions=1)

    # Move must NOT be marked evaluated, and qualification must remain pending
    assert not pos.moves["e2e4"].stockfish_evaluated
    assert pos.moves["e2e4"].qualification == "pending"
