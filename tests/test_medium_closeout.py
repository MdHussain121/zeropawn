"""Medium closeout regressions: ZC-128, ZC-143, ZC-152."""

from __future__ import annotations

import chess

from python.data.stockfish_soundness import StockfishSoundnessEvaluator
from python.hardware.calibration import CalibrationReport


def test_zc128_cpu_latency_is_labelled_with_measured_batch():
    report = CalibrationReport(duration_sec=1.0, cpu_infer_latency_ms=12.5)
    # The probe runs at batch 4; labelling it batch 1 understated per-sample work.
    assert report.cpu_infer_latencies_ms == {4: 12.5}


def test_zc143_failed_final_checkpoint_blocks_success_exit_code():
    from scripts.run_phase4_rl import Phase4Orchestrator

    orch = Phase4Orchestrator.__new__(Phase4Orchestrator)
    orch._final_checkpoint_failed = False
    assert orch._final_exit_code_after_success() == 0
    orch._final_checkpoint_failed = True
    assert orch._final_exit_code_after_success() == 1
    del orch._final_checkpoint_failed
    assert orch._final_exit_code_after_success() == 0


def test_zc152_absolute_soundness_threshold_is_enforced(monkeypatch):
    ev = StockfishSoundnessEvaluator(
        soundness_threshold_cp=-30.0,
        allowable_drop_cp=50.0,
        cache_path=None,
    )
    # Mover score -520 cp is only a 20 cp drop from the -500 parent, but it is
    # below the absolute soundness bar, so the move is unsound.
    monkeypatch.setattr(ev, "_evaluate_fen", lambda fen, nodes, timeout=15.0: (520.0, None))
    move = chess.Move.from_uci("e2e4")
    cp, mate, sound = ev.evaluate_candidate_move(
        chess.Board(), move, parent_eval_cp=-500.0, retries=0
    )
    assert cp == -520.0
    assert mate is None
    assert sound is False


def test_zc152_sound_move_above_threshold_stays_sound(monkeypatch):
    ev = StockfishSoundnessEvaluator(
        soundness_threshold_cp=-30.0,
        allowable_drop_cp=50.0,
        cache_path=None,
    )
    monkeypatch.setattr(ev, "_evaluate_fen", lambda fen, nodes, timeout=15.0: (-40.0, None))
    cp, mate, sound = ev.evaluate_candidate_move(
        chess.Board(), chess.Move.from_uci("e2e4"), parent_eval_cp=20.0, retries=0
    )
    assert cp == 40.0
    assert sound is True


def test_zc105_curriculum_overrides_and_sweet_spot_are_forwarded():
    import argparse

    from python.cli.commands_puzzles import curriculum_rating_bounds, curriculum_run_overrides

    args = argparse.Namespace(epochs=7, replay_ratio=0.4)
    assert curriculum_run_overrides(args) == {"epochs": 7, "replay_ratio": 0.4}
    assert curriculum_rating_bounds(800, 3000, sweet_spot=True) == (1100, 2100)
    assert curriculum_rating_bounds(1500, 2000, sweet_spot=True) == (1500, 2000)
    assert curriculum_rating_bounds(800, 3000, sweet_spot=False) == (800, 3000)


def test_zc160_counters_only_advance_after_successful_sink():
    import threading
    from types import SimpleNamespace

    from python.selfplay.worker import SelfPlayWorker

    worker = SelfPlayWorker.__new__(SelfPlayWorker)
    worker.worker_id = 0
    worker.counter_lock = threading.Lock()
    worker.total_games_played = 0
    worker.total_positions_generated = 0
    worker.total_simulations = 0
    worker.position_sink = lambda positions, summary: (_ for _ in ()).throw(RuntimeError("sink down"))

    positions = [1, 2, 3]
    summary = SimpleNamespace(total_simulations=42, aborted=False, termination_reason="", length_plies=1)
    worker._sink_and_account(positions, summary, game_id=7)
    # Dropped positions must not be reported as generated experience.
    assert worker.total_games_played == 0
    assert worker.total_positions_generated == 0
    assert worker.total_simulations == 0

    worker.position_sink = lambda positions, summary: None
    worker._sink_and_account(positions, summary, game_id=8)
    assert worker.total_games_played == 1
    assert worker.total_positions_generated == 3
    assert worker.total_simulations == 42


def test_zc156_lr_scales_with_derived_batch():
    from python.train.train_supervised import scaled_initial_lr

    assert scaled_initial_lr(2e-4, 128, 128) == 2e-4
    assert scaled_initial_lr(2e-4, 8, 4) == 1e-4
    assert scaled_initial_lr(1e-4, 1, 1) == 1e-4


def test_zc147_import_does_not_install_file_log_handler():
    import importlib
    import logging

    import python.cli.common as common

    root = logging.getLogger()
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler):
            root.removeHandler(h)
    importlib.reload(common)
    assert not any(isinstance(h, logging.FileHandler) for h in root.handlers)
