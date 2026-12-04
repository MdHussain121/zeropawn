"""Unit tests for Phase 4 RL safety triggers, pacing, and tablebase CLI options.

Tests covered:
- (g) Log-only false-resign check does not halt (warning logged, no exception when false resign > 5%).
- Draw rate > 70% continues to halt (proves other safety triggers stay locked).
- (h) Entropy trigger: baseline computed as mean over first 50 steps compared against 20-step rolling average.
- (f) Parity test: resignation off and tablebase path None produces deterministic identical moves.
- Passive would-resign telemetry under t=-0.95, k=4, ply>=30 without game termination (real play_game path).
"""

from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import numpy as np
import pytest

from python.selfplay.metrics import MetricsTracker
from python.selfplay.worker import GameSummary, SelfPlayGame, WorkerBatchAggregator
from scripts.run_phase4_rl import Phase4Orchestrator, SafetyTriggerException


class MockInferenceClient:
    """Mock client returning deterministic uniform policy and neutral value for testing."""

    def __init__(self, action_size: int = 4672) -> None:
        self.action_size = action_size

    def evaluate_leaves(self, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        batch_size = states.shape[0]
        p_logits = np.zeros((batch_size, self.action_size), dtype=np.float32)
        w_logits = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (batch_size, 1))
        return p_logits, w_logits, 0


def create_mock_orchestrator(tmp_path) -> Phase4Orchestrator:
    """Create a minimal Phase4Orchestrator with mocked sub-components for testing triggers."""
    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.metrics_tracker = MetricsTracker(
        log_dir=tmp_path, csv_path=tmp_path / "metrics.csv"
    )
    orchestrator.low_gpu_util_counter = 0
    orchestrator.initial_policy_entropy = None
    orchestrator.entropy_history = []
    orchestrator.min_buffer_fill = 0
    orchestrator.max_reuse_ratio = 16
    return orchestrator


def test_promotion_gate_requires_sample_and_score(tmp_path):
    """R-07: best_eval.pt promotion needs a real match sample and a real score."""
    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.promotion_min_games = 100
    orchestrator.promotion_min_score = 0.55
    orchestrator.promotion_min_margin = 0.005
    orchestrator.puzzle_noise_band = 0.015
    orchestrator._baseline_puzzle_rate = None

    ok, reason = orchestrator._promotion_gate({"total_games": 10, "engine_score": 0.95})
    assert not ok
    assert "insufficient sample" in reason

    ok, reason = orchestrator._promotion_gate({"total_games": 100, "engine_score": 0.54})
    assert not ok
    assert "engine score" in reason

    ok, reason = orchestrator._promotion_gate(
        {"total_games": 100, "engine_score": 0.56, "elo_lo": 42.0}
    )
    assert ok
    assert "100 games" in reason

    # ZC-145: threshold + margin, never a bare threshold pass.
    ok, reason = orchestrator._promotion_gate(
        {"total_games": 100, "engine_score": 0.552, "elo_lo": 42.0}
    )
    assert not ok
    assert "margin" in reason

    # ZC-145: a sub-perfect score without an Elo CI lower bound cannot promote.
    ok, reason = orchestrator._promotion_gate({"total_games": 100, "engine_score": 0.60})
    assert not ok
    assert "CI lower bound missing" in reason

    # ZC-145: a non-positive lower bound is not statistically significant.
    ok, reason = orchestrator._promotion_gate(
        {"total_games": 100, "engine_score": 0.60, "elo_lo": -1.0}
    )
    assert not ok
    assert "not statistically significant" in reason


def test_promotion_gate_rejects_incomplete_and_regressed_candidates():
    """EV-01/B4 hardening: an interrupted/short eval record is never a
    promotion signal, and a candidate that lost baseline puzzle strength is
    blocked even with a lucky match score."""
    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.promotion_min_games = 100
    orchestrator.promotion_min_score = 0.55
    orchestrator.promotion_min_margin = 0.005
    orchestrator.puzzle_noise_band = 0.015
    orchestrator._baseline_puzzle_rate = 0.60

    full = {
        "total_games": 100,
        "completed_games": 100,
        "engine_score": 0.56,
        "elo_lo": 42.0,
        "interrupted": False,
    }
    interrupted = dict(full, interrupted=True)
    ok, reason = orchestrator._promotion_gate(interrupted, puzzle_rate=0.60)
    assert not ok
    assert "interrupted" in reason

    partial = dict(full, completed_games=62)
    ok, reason = orchestrator._promotion_gate(partial, puzzle_rate=0.60)
    assert not ok
    assert "incomplete" in reason

    regressed = dict(full)
    ok, reason = orchestrator._promotion_gate(regressed, puzzle_rate=0.55)
    assert not ok
    assert "baseline retention" in reason

    # Retained baseline + complete record: eligible.
    ok, reason = orchestrator._promotion_gate(dict(full), puzzle_rate=0.60)
    assert ok


def test_false_resign_log_only_warning(tmp_path, caplog):
    """Test (g): False-resign rate > 5% logs a warning and does NOT raise SafetyTriggerException."""
    orchestrator = create_mock_orchestrator(tmp_path)

    # Record 20 games: 10 would-have-resigned, 7 of which are false resigrations (70.0% false resign)
    for i in range(10):
        # 10 decisive games with normal outcome
        orchestrator.metrics_tracker.record_game(
            GameSummary(
                game_id=i,
                length_plies=40,
                result="1-0",
                resigned=False,
                resigned_side_white=None,
                would_have_resigned=False,
                is_false_resign=False,
                duration_sec=1.0,
                total_simulations=100,
                model_version=0,
                moves=[],
            )
        )

    for i in range(10, 20):
        # 10 would-have-resigned games: 7 false resigns (e.g. White thought lost but drew or won)
        is_false = i < 17
        orchestrator.metrics_tracker.record_game(
            GameSummary(
                game_id=i,
                length_plies=50,
                result="1/2-1/2" if is_false else "0-1",
                resigned=False,
                resigned_side_white=None,
                would_have_resigned=True,
                is_false_resign=is_false,
                duration_sec=1.0,
                total_simulations=100,
                model_version=0,
                moves=[],
            )
        )

    telemetry = orchestrator.metrics_tracker.compute_metrics()
    assert telemetry["false_resign_rate"] == 0.70
    assert orchestrator.metrics_tracker.total_games == 20
    assert orchestrator.metrics_tracker.total_would_have_resigned == 10

    # Call check_safety_triggers with WARNING log level captured
    with caplog.at_level(logging.WARNING):
        # Must NOT raise SafetyTriggerException
        orchestrator.check_safety_triggers({"policy_entropy": 1.0})

    # Assert warning message was logged
    assert any("SAFETY TRIGGER (LOG-ONLY)" in record.message for record in caplog.records)
    assert any("False-resign rate exceeded 5%" in record.message for record in caplog.records)


def test_draw_rate_safety_trigger_remains_active(tmp_path):
    """Verify other safety triggers stay locked: Draw rate > 70% raises SafetyTriggerException."""
    orchestrator = create_mock_orchestrator(tmp_path)

    # Record 20 games with 15 draws (75% draw rate)
    for i in range(20):
        is_draw = i < 15
        orchestrator.metrics_tracker.record_game(
            GameSummary(
                game_id=i,
                length_plies=40,
                result="1/2-1/2" if is_draw else "1-0",
                resigned=False,
                resigned_side_white=None,
                would_have_resigned=False,
                is_false_resign=False,
                duration_sec=1.0,
                total_simulations=100,
                model_version=0,
                moves=[],
            )
        )

    assert orchestrator.metrics_tracker.compute_metrics()["draw_rate"] == 0.75

    with pytest.raises(SafetyTriggerException, match="Self-play draw rate exceeded 70%"):
        orchestrator.check_safety_triggers({"policy_entropy": 1.0})


def test_entropy_trigger_50step_baseline(tmp_path):
    """Test (h): Policy entropy collapse trigger using 50-step baseline vs 20-step rolling average."""
    orchestrator = create_mock_orchestrator(tmp_path)

    # 1. Less than 50 steps: even a low value does not trigger
    for _ in range(40):
        orchestrator.record_entropy(1.0)
    for _ in range(9):
        orchestrator.record_entropy(0.2)
    assert len(orchestrator.entropy_history) == 49
    # Should not raise because baseline is not yet established (< 50 steps)
    orchestrator.check_safety_triggers({"policy_entropy": 0.2})

    # Reset
    orchestrator.entropy_history.clear()

    # 2. Establish 50-step baseline of 1.0
    for _ in range(50):
        orchestrator.record_entropy(1.0)

    # 3. Add 20 steps at 0.70 (30% drop, <= 35% threshold) -> should NOT trigger
    for _ in range(20):
        orchestrator.record_entropy(0.70)

    assert len(orchestrator.entropy_history) == 70
    orchestrator.check_safety_triggers({"policy_entropy": 0.70})

    # 4. Add 20 steps at 0.60 (40% drop, > 35% threshold: 0.60 < 0.65 * 1.0) -> MUST trigger
    for _ in range(20):
        orchestrator.record_entropy(0.60)

    assert len(orchestrator.entropy_history) == 90
    with pytest.raises(
        SafetyTriggerException,
        match="Policy entropy rolling 20-step average.*fell >35% below 50-step baseline",
    ):
        orchestrator.check_safety_triggers({"policy_entropy": 0.60})


# NOTE (audit 2026-11-28 W9 §d): the former test_min_buffer_fill_and_pacing_logic
# re-implemented the pacing formula in-test and asserted its own arithmetic.
# Deleted: the production `pacing_target_step` is pinned behaviorally in
# tests/test_rl_resume_and_pacing.py::test_pacing_target_step_floor_and_scaling
# (which also pins the ratio-8 scaling this duplicate claimed to cover).


def test_resignation_disabled_parity_deterministic():
    """Test (f): With tablebase_path=None and allow_resignation=False, seeded runs produce identical moves."""
    seed = 42

    def run_game():
        client = MockInferenceClient()
        aggregator = WorkerBatchAggregator(client=client, max_batch_size=1, max_wait_ms=1.0)
        game = SelfPlayGame(
            game_id=1,
            aggregator=aggregator,
            game_type="chess",
            full_search_sims=10,
            fast_search_sims=5,
            full_search_prob=0.35,
            allow_resignation=False,
            min_resign_ply=30,
            tablebase_path=None,
            max_plies=20,
            # Reproducibility comes from the per-game seed contract (SR-12);
            # global RNG seeding no longer drives unseeded games.
            seed=seed,
        )
        _, summary = game.play_game()
        return summary

    s1 = run_game()
    s2 = run_game()

    assert s1.moves == s2.moves
    assert len(s1.moves) == 20
    assert s1.resigned is False
    assert s2.resigned is False
    assert s1.adjudicated is False
    assert s2.adjudicated is False


class _LowRootClient:
    """Uniform policy; every leaf evaluates to +1 for the leaf's mover.

    The MCTS backup negates values per ply, so every parent (including the
    root) reads ≈ -1 from its own perspective — forcing the resign condition
    (root_value < -0.95) for the side to move at every search. Same pattern as
    WinningLeafClient in tests/test_resignation_semantics.py.
    """

    def __init__(self, action_size: int = 4672) -> None:
        self.action_size = action_size

    def evaluate_leaves(self, states: np.ndarray):
        n = states.shape[0]
        policy = np.full((n, self.action_size), 1.0 / self.action_size, dtype=np.float32)
        wdl = np.tile(np.array([40.0, 0.0, 0.0], dtype=np.float32), (n, 1))
        return policy, wdl, 0


def _run_passive_resign_game(game_id: int, max_plies: int):
    """Play a real game with resignation disabled and the root value stuck below
    the resign threshold, returning the game summary."""
    aggregator = WorkerBatchAggregator(client=_LowRootClient(), max_batch_size=1, max_wait_ms=1.0)
    game = SelfPlayGame(
        game_id=game_id,
        aggregator=aggregator,
        game_type="chess",
        full_search_sims=6,
        fast_search_sims=3,
        full_search_prob=1.0,
        # Sample by visit distribution for the whole game: greedy play from a
        # uniform 6-sim search would repeat positions and end games by threefold
        # before the ply-30 resign gate can be observed.
        temp_cutoff_range=(40, 41),
        allow_resignation=False,
        resign_threshold=-0.95,
        consecutive_resign_moves=4,
        min_resign_ply=30,
        max_plies=max_plies,
        use_book=False,
        seed=game_id,
    )
    _, summary = game.play_game()
    return summary


def test_passive_would_resign_logging_at_ply_ge_30():
    """Passive would-resign telemetry: with resignation disabled, a root value
    below the resign threshold for k=4 consecutive searches at ply >= 30 must
    mark the game would-have-resigned WITHOUT terminating it.

    Drives the real resign-decision path via play_game() — the summary flag is
    produced by production, not assigned by the test.
    """
    # Ply gate closed: the game ends at ply 25 < min_resign_ply=30, so the
    # resign condition must never fire.
    early = _run_passive_resign_game(11, max_plies=25)
    assert early.resigned is False
    assert early.would_have_resigned is False

    # Ply gate open: the game runs to ply 40; from ply 30 the condition (4
    # consecutive low roots at ply >= 30) holds for the side to move.
    late = _run_passive_resign_game(12, max_plies=40)
    assert late.resigned is False  # passive mode never terminates the game
    assert len(late.moves) == 40
    assert late.would_have_resigned is True
    # White is to move at ply 30 and reads ~-1, so White is the flagged side.
    assert late.would_have_resigned_side_white is True


def test_unexpected_error_handler_logs_traceback(tmp_path, caplog):
    """Unhandled exceptions must always record the traceback in the log.

    Regression for the 2026-10-26 Phase 4 KeyError: 'momentum' incident, where the
    except-handler printed only str(e) to stdout and the log file carried no traceback.
    """
    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.stop = MagicMock()
    orchestrator._print_summary = MagicMock()
    orchestrator._exit_reason = None
    orchestrator.log_dir = tmp_path

    with caplog.at_level(logging.ERROR, logger="phase4_rl"):
        try:
            raise KeyError("momentum")
        except KeyError as exc:
            exit_code = orchestrator._handle_unexpected_error(exc)

    assert exit_code == 1
    assert orchestrator._exit_reason == "error"
    orchestrator.stop.assert_called_once()
    orchestrator._print_summary.assert_called_once_with("FAILED")
    traceback_records = [r for r in caplog.records if r.exc_info is not None]
    assert traceback_records, "Handler must log the exception traceback"
    assert isinstance(traceback_records[0].exc_info[1], KeyError)
    assert "momentum" in str(traceback_records[0].exc_info[1])
