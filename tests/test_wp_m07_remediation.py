"""Tests for WP-M07-RL-PACE remediation.

Validates:
- ZC-201: Policy loss normalized by batch size B instead of N_full to avoid stochastic gradient scaling.
- ZC-202: Non-finite loss skip preserves and increments consecutive failure counter across skips.
- ZC-204: Baseline eval detection in CSV checks dynamically parsed game count from match summary JSON or configuration.
- ZC-205: 0.0% GPU utilization advances stall counter (does not reset).
- ZC-208: RLTrainer.save_checkpoint records parent_checkpoint identity and SHA-256 in metadata on warm start.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests._env_requirements import require_puzzle_csv

import numpy as np
import pytest
import torch

from python.constants import NUM_PLANES, PLANES_SHAPE
from python.model.checkpoint_schema import checkpoint_identity, compute_file_sha256
from python.model.chess_net import ChessNet
from python.selfplay.pacing_regulator import PacingRegulator, pacing_target_step
from python.selfplay.replay_buffer import ReplayBuffer
from python.selfplay.worker import SavedPosition
from python.train.train_rl import RLTrainer
from scripts.run_phase4_rl import Phase4Orchestrator, SafetyTriggerException


def _create_dummy_positions(n: int, full_prob: float = 0.5) -> list[SavedPosition]:
    positions = []
    for i in range(n):
        # Valid records under insertion-time contract: binary planes in [0, 1], game_id > 0
        planes = (np.random.rand(*PLANES_SHAPE) < 0.5).astype(np.float32)
        visits = np.zeros(4672, dtype=np.float32)
        visits[i % 4672] = 1.0
        positions.append(
            SavedPosition(
                planes=planes,
                visits=visits,
                outcome=i % 3,
                is_full_search=(np.random.rand() < full_prob),
                model_version=1,
                game_id=i + 1,
            )
        )
    return positions


# ==============================================================================
# ZC-201: Policy Loss Normalization by Batch Size B
# ==============================================================================


def test_zc201_custom_temp_normalize_by_batch(tmp_path):
    """ZC-201: Setting normalize_policy_by_batch=True normalizes by batch size even with temp=1.0."""
    model_ref = ChessNet(NUM_PLANES, 32, 2)
    model = ChessNet(NUM_PLANES, 32, 2)
    model.load_state_dict(model_ref.state_dict())

    buf = ReplayBuffer(buffer_dir=tmp_path / "buf_zc201_custom", capacity=500, create_new=True)
    buf.add_positions(_create_dummy_positions(20, full_prob=1.0))

    trainer = RLTrainer(
        model=model,
        replay_buffer=buf,
        batch_size=4,
        device="cpu",
        policy_target_temp=1.0,
        normalize_policy_by_batch=True,
        checkpoint_dir=tmp_path / "ckpt_zc201_custom",
    )

    planes = torch.randn(4, NUM_PLANES, 8, 8, dtype=torch.float32)
    visits = torch.zeros(4, 4672, dtype=torch.float32)
    for i in range(4):
        visits[i, i] = 10.0
    outcomes = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    is_full = torch.tensor([True, False, False, False], dtype=torch.bool)

    model_ref.train()
    with torch.no_grad():
        logits, _ = model_ref(planes)
        log_probs = torch.nn.functional.log_softmax(logits[:1].float(), dim=-1)
        expected_pol_loss = -(visits[:1] * log_probs).sum().item() / 4.0

    metrics = trainer.train_step(batch_dict={
        "planes": planes,
        "visits": visits,
        "outcomes": outcomes,
        "is_full_search": is_full,
    })

    assert abs(metrics["policy_loss"] - expected_pol_loss) < 1e-4


# ==============================================================================
# ZC-202: Non-finite Loss Skip Consecutive Failure Counter
# ==============================================================================


def test_zc202_trainer_consecutive_failures_tracked(tmp_path):
    """ZC-202: RLTrainer tracks and increments consecutive_failures across non-finite loss skips."""
    model = ChessNet(num_blocks=2, num_filters=32)
    buf = ReplayBuffer(buffer_dir=tmp_path / "buf_zc202", capacity=500, create_new=True)
    buf.add_positions(_create_dummy_positions(50, full_prob=1.0))

    trainer = RLTrainer(
        model=model,
        replay_buffer=buf,
        batch_size=4,
        device="cpu",
        checkpoint_dir=tmp_path / "ckpt_zc202",
    )
    assert trainer.consecutive_failures == 0

    # Inject NaN into batch to force non-finite loss
    bad_batch = {
        "planes": torch.full((4, NUM_PLANES, 8, 8), float("nan"), dtype=torch.float32),
        "visits": torch.zeros(4, 4672, dtype=torch.float32),
        "outcomes": torch.tensor([0, 1, 2, 0], dtype=torch.long),
        "is_full_search": torch.tensor([True, True, False, False], dtype=torch.bool),
    }

    # Step 1: non-finite skip -> consecutive_failures = 1
    m1 = trainer.train_step(batch_dict=bad_batch)
    assert m1["skipped_batch"] is True
    assert trainer.consecutive_failures == 1
    assert m1["consecutive_failures"] == 1
    assert trainer.step_num == 0

    # Step 2: non-finite skip -> consecutive_failures = 2
    m2 = trainer.train_step(batch_dict=bad_batch)
    assert m2["skipped_batch"] is True
    assert trainer.consecutive_failures == 2
    assert m2["consecutive_failures"] == 2
    assert trainer.step_num == 0

    # Step 3: successful step -> consecutive_failures resets to 0
    good_batch = {
        "planes": torch.randn(4, NUM_PLANES, 8, 8, dtype=torch.float32),
        "visits": torch.zeros(4, 4672, dtype=torch.float32),
        "outcomes": torch.tensor([0, 1, 2, 0], dtype=torch.long),
        "is_full_search": torch.tensor([True, True, False, False], dtype=torch.bool),
    }
    good_batch["visits"][0, 10] = 5.0
    good_batch["visits"][1, 20] = 5.0

    m3 = trainer.train_step(batch_dict=good_batch)
    assert m3["skipped_batch"] is False
    assert trainer.consecutive_failures == 0
    assert m3["consecutive_failures"] == 0
    assert trainer.step_num == 1


class _NoopWorkerStub:
    """Boundary stand-in for SelfPlayWorker: run() must not launch game threads here.

    Carries only the counters/telemetry attributes the orchestrator reads for
    banner/status lines; no game-playing behavior."""

    aborted_games = 0
    invalid_games = 0
    resign_threshold = 0.0
    consecutive_resign_moves = 0
    min_resign_ply = 0

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


def _orch_run_harness(orch, monkeypatch) -> None:
    """Stub the true process boundaries (self-play worker threads, memory watchdog)
    so ``orch.run()`` executes its real loop hermetically. Trainer and replay
    buffer stay real; only threads that would play games are stubbed."""
    monkeypatch.setattr(orch, "worker", _NoopWorkerStub(), raising=False)
    monkeypatch.setattr(orch, "_run_watchdog", lambda: None, raising=False)


def _stub_puzzle_load(monkeypatch) -> None:
    """The ctor eagerly loads the (gitignored, external) certified puzzle CSV for
    the 6-hour eval cycles. These tests never evaluate, so hand back an empty
    set instead of requiring the external artifact."""
    monkeypatch.setattr(
        "scripts.run_phase4_rl.load_puzzles", lambda path: [], raising=False
    )


def test_zc202_orchestrator_preserves_failures_on_non_finite_skip(tmp_path, monkeypatch):
    """ZC-202: the REAL run() loop preserves and increments the consecutive-failure
    streak across skipped_batch steps and aborts the run once the streak reaches
    the configured max. Only the trainer boundary is stubbed (train_step returns
    non-finite-skip metrics); the skip accounting in scripts/run_phase4_rl.py
    executes for real."""
    # All inputs are fabricated here (synthetic eval-history rows, dummy buffer
    # positions) and every eval cycle is skipped, so no certified puzzle set
    # is required — this test runs everywhere.
    _stub_puzzle_load(monkeypatch)
    log_dir = tmp_path / "runs"
    ckpt_dir = tmp_path / "ckpts"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    orch = Phase4Orchestrator(
        max_hours=0.01,
        num_concurrent_games=1,
        buffer_capacity=1000,
        log_dir=str(log_dir),
        checkpoint_dir=str(ckpt_dir),
        base_checkpoint="none",
        device="cpu",
        train_device="cpu",
        infer_device="cpu",
        allow_uncertified_data=True,
        allow_uncertified_eval=True,
        skip_baseline_eval=True,
        min_buffer_fill=4,
    )
    orch._max_consecutive_train_failures = 3
    orch.max_duration_sec = 60.0  # safety net only; the streak abort must fire first
    orch.buffer.add_positions(_create_dummy_positions(4, full_prob=1.0))
    _orch_run_harness(orch, monkeypatch)

    skip_metrics = {
        "step": 0,
        "skipped_batch": True,
        "skip_reason": "non-finite loss",
        "consecutive_failures": 1,
    }
    orch.trainer.train_step = MagicMock(return_value=skip_metrics)

    rc = orch.run()

    # The streak abort raises RuntimeError out of the training loop, so run()
    # records the unexpected-error terminal state and exits 1 — never a clean exit.
    assert rc == 1
    assert orch._status_for_checkpoint == "FAILED"
    assert orch._exit_reason == "error"
    # Three skipped calls: streak 1 -> 2 -> 3; the third reaches the max and
    # raises, and the step guard counts the abort itself (4) before re-raising.
    assert orch.trainer.train_step.call_count == 3
    assert orch._consecutive_train_failures == 4


# ==============================================================================
# ZC-204: Baseline Eval Detection Dynamically Parses Game Count
# ==============================================================================


def test_zc204_baseline_eval_detection_from_config(tmp_path, monkeypatch):
    """ZC-204: the REAL run() resolves the expected baseline game count from the
    eval_openings config (20 -> 40, NOT a hardcoded 100) and donates the recorded
    Cycle-0 solve rate from eval_history.csv, provenance-checked against the
    resumed weights (ZC-142). Only process boundaries (worker/watchdog) and the
    trainer step are stubbed; the detection code in run() executes for real."""
    # Fabricated inputs + skipped eval cycles: no certified puzzle set needed.
    _stub_puzzle_load(monkeypatch)
    log_dir = tmp_path / "runs_zc204"
    ckpt_dir = tmp_path / "ckpts_zc204"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    orch = Phase4Orchestrator(
        max_hours=0.01,
        num_concurrent_games=1,
        buffer_capacity=1000,
        log_dir=str(log_dir),
        checkpoint_dir=str(ckpt_dir),
        base_checkpoint="none",
        eval_openings=20,
        device="cpu",
        train_device="cpu",
        infer_device="cpu",
        allow_uncertified_data=True,
        allow_uncertified_eval=True,
        skip_baseline_eval=True,
        min_buffer_fill=4,
    )
    # Arrange a resumed run whose weights hash matches the recorded baseline row
    # (ZC-142: a baseline row is only reusable by the exact model that made it).
    resume_src = tmp_path / "resume_src.pt"
    resume_src.write_bytes(b"resumed-weights")
    orch._resumed_from = str(resume_src)
    row_sha = compute_file_sha256(str(resume_src))[:16]

    # Real eval_history.csv column layout (scripts/run_phase4_rl.py::_init_eval_csv):
    # index 5 puzzle_solve_rate, 13 match_total_games, 17 invalid, 21 model_sha256, 24 partial.
    header = [
        "timestamp", "elapsed_hours", "step", "model_version", "checkpoint_file",
        "puzzle_solve_rate", "puzzle_solved_count", "puzzle_total_count",
        "match_score", "match_engine_wins", "match_engine_draws", "match_engine_losses",
        "match_draw_rate", "match_total_games", "seed", "config_hash", "search_mode",
        "invalid", "elo_diff", "elo_lo", "elo_hi", "model_sha256",
        "stockfish_sha256_16", "commit", "partial",
    ]
    row = [
        1000.0, 0.05, 0, 0, "phase4_ckpt_v0_step0.pt",
        0.725, 725, 1000,
        0.55, 10, 24, 6, 0.60, 40,  # 40 games == eval_openings(20) * 2
        0, "cfg", "search", "0", 0.0, 0.0, 0.0, row_sha, "sf", "commit", "0",
    ]
    with open(orch.eval_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(row)

    orch.buffer.add_positions(_create_dummy_positions(4, full_prob=1.0))
    _orch_run_harness(orch, monkeypatch)

    def _stop_after_first_skip():
        orch.stop_event.set()
        return {
            "step": 0,
            "skipped_batch": True,
            "skip_reason": "test-stop",
            "consecutive_failures": 1,
        }

    orch.trainer.train_step = MagicMock(side_effect=_stop_after_first_skip)

    rc = orch.run()

    assert rc == 0
    assert orch._exit_reason == "ok"
    # The production scan matched the 40-game row and donated its solve rate,
    # so Cycle 0 was skipped entirely (never re-evaluated the baseline).
    assert orch.puzzle_solve_history == [0.725]
    # ZC-142 companion gate: the same row must NOT be donated to a fresh run.
    assert orch._find_recorded_baseline(40, is_resuming=False) is None


def test_zc204_baseline_eval_detection_from_match_summary_json(tmp_path, monkeypatch):
    """ZC-204: the REAL run() prefers the game count recorded in
    match_summary.json (24) over the eval_openings-derived count (50 -> 100)
    when detecting the recorded Cycle-0 baseline. Only process boundaries
    (worker/watchdog) and the trainer step are stubbed."""
    # Fabricated inputs + skipped eval cycles: no certified puzzle set needed.
    _stub_puzzle_load(monkeypatch)
    log_dir = tmp_path / "runs_zc204_json"
    ckpt_dir = tmp_path / "ckpts_zc204_json"
    matches_dir = log_dir / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    summary_file = matches_dir / "match_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump({"total_games": 24, "engine_score": 0.5}, f)

    orch = Phase4Orchestrator(
        max_hours=0.01,
        num_concurrent_games=1,
        buffer_capacity=1000,
        log_dir=str(log_dir),
        checkpoint_dir=str(ckpt_dir),
        base_checkpoint="none",
        eval_openings=50,  # Config would say 100 games, but the JSON says 24
        device="cpu",
        train_device="cpu",
        infer_device="cpu",
        allow_uncertified_data=True,
        allow_uncertified_eval=True,
        skip_baseline_eval=True,
        min_buffer_fill=4,
    )
    resume_src = tmp_path / "resume_src_json.pt"
    resume_src.write_bytes(b"resumed-weights")
    orch._resumed_from = str(resume_src)
    row_sha = compute_file_sha256(str(resume_src))[:16]

    header = [
        "timestamp", "elapsed_hours", "step", "model_version", "checkpoint_file",
        "puzzle_solve_rate", "puzzle_solved_count", "puzzle_total_count",
        "match_score", "match_engine_wins", "match_engine_draws", "match_engine_losses",
        "match_draw_rate", "match_total_games", "seed", "config_hash", "search_mode",
        "invalid", "elo_diff", "elo_lo", "elo_hi", "model_sha256",
        "stockfish_sha256_16", "commit", "partial",
    ]
    row = [
        1000.0, 0.05, 0, 0, "phase4_ckpt_v0_step0.pt",
        0.800, 800, 1000,
        0.50, 6, 12, 6, 0.50, 24,  # 24 games, matching match_summary.json
        0, "cfg", "search", "0", 0.0, 0.0, 0.0, row_sha, "sf", "commit", "0",
    ]
    with open(orch.eval_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerow(row)

    orch.buffer.add_positions(_create_dummy_positions(4, full_prob=1.0))
    _orch_run_harness(orch, monkeypatch)

    def _stop_after_first_skip():
        orch.stop_event.set()
        return {
            "step": 0,
            "skipped_batch": True,
            "skip_reason": "test-stop",
            "consecutive_failures": 1,
        }

    orch.trainer.train_step = MagicMock(side_effect=_stop_after_first_skip)

    rc = orch.run()

    assert rc == 0
    assert orch._exit_reason == "ok"
    # The production JSON scan resolved target_games=24, matched the row and
    # donated its solve rate (Cycle 0 skipped); the config-derived 100 would
    # have missed this row entirely.
    assert orch.puzzle_solve_history == [0.800]


# ==============================================================================
# ZC-205: 0.0% GPU Utilization Advances Stall Counter
# ==============================================================================


def test_zc205_zero_gpu_utilization_advances_stall_counter(tmp_path, caplog):
    """ZC-205: 0.0% GPU utilization advances low_gpu_util_counter instead of resetting it."""
    require_puzzle_csv()
    log_dir = tmp_path / "runs_zc205"
    ckpt_dir = tmp_path / "ckpts_zc205"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    orch = Phase4Orchestrator(
        max_hours=0.01,
        num_concurrent_games=1,
        buffer_capacity=1000,
        log_dir=str(log_dir),
        checkpoint_dir=str(ckpt_dir),
        base_checkpoint="none",
        device="cpu",
        train_device="cpu",
        infer_device="cpu",
        allow_uncertified_data=True,
        allow_uncertified_eval=True,
    )
    orch.low_gpu_util_counter = 0

    # Simulate metrics tracker computing telemetry with 0.0% GPU utilization
    with patch.object(orch.metrics_tracker, "compute_metrics", return_value={"gpu_utilization": 0.0}):
        # Check 1: 0.0% GPU utilization must increment the counter to 1
        orch.check_safety_triggers({"policy_entropy": 1.0})
        assert orch.low_gpu_util_counter == 1

        # Check 2: Another check at 0.0% increments to 2
        orch.check_safety_triggers({"policy_entropy": 1.0})
        assert orch.low_gpu_util_counter == 2

        # Fast-forward to 119 -> 120th check triggers SafetyTriggerException
        orch.low_gpu_util_counter = 119
        with caplog.at_level(logging.WARNING):
            with pytest.raises(SafetyTriggerException, match="GPU utilization remained below 60%"):
                orch.check_safety_triggers({"policy_entropy": 1.0})

        assert orch.low_gpu_util_counter == 120
        assert any("ALERT: GPU utilization has remained below 60%" in record.message for record in caplog.records)

    # When GPU utilization rises above 60%, counter resets to 0
    with patch.object(orch.metrics_tracker, "compute_metrics", return_value={"gpu_utilization": 75.0}):
        orch.check_safety_triggers({"policy_entropy": 1.0})
        assert orch.low_gpu_util_counter == 0


# ==============================================================================
# ZC-208: RLTrainer.save_checkpoint Records Parent Checkpoint Identity on Warm Start
# ==============================================================================


def test_zc208_rl_trainer_records_parent_checkpoint_sha(tmp_path):
    """ZC-208: RLTrainer.save_checkpoint records parent_checkpoint identity and SHA on warm start."""
    # 1. Create a synthetic predecessor checkpoint
    source_model = ChessNet(num_blocks=2, num_filters=32)
    source_ckpt_path = tmp_path / "supervised_predecessor.pt"
    torch.save(
        {
            "model": source_model.state_dict(),
            "step": 500,
            "epoch": 2,
        },
        source_ckpt_path,
    )
    expected_sha = compute_file_sha256(source_ckpt_path)

    # 2. Initialize warm start in RLTrainer
    target_model = ChessNet(num_blocks=2, num_filters=32)
    buf = ReplayBuffer(buffer_dir=tmp_path / "buf_zc208", capacity=500, create_new=True)
    buf.add_positions(_create_dummy_positions(20, full_prob=1.0))

    trainer = RLTrainer(
        model=target_model,
        replay_buffer=buf,
        batch_size=4,
        device="cpu",
        checkpoint_dir=tmp_path / "ckpt_zc208",
    )

    # Load warm-start source
    step_returned = trainer.load_checkpoint(source_ckpt_path, warm_start=True)
    assert step_returned == 0
    assert trainer.warm_start_path == str(source_ckpt_path)

    # Train 1 step and save checkpoint
    trainer.train_step()
    saved_path_str = trainer.save_checkpoint(keep_last_n=-1)
    saved_path = Path(saved_path_str)

    # 3. Inspect saved checkpoint payload
    saved_payload = torch.load(saved_path, weights_only=False)

    # Top-level parent_checkpoint
    assert "parent_checkpoint" in saved_payload
    parent_ckpt = saved_payload["parent_checkpoint"]
    assert parent_ckpt is not None
    assert parent_ckpt["sha256"] == expected_sha
    assert Path(parent_ckpt["path"]).name == "supervised_predecessor.pt"

    # In metadata
    assert "metadata" in saved_payload
    meta = saved_payload["metadata"]
    assert meta["parent_checkpoint"]["sha256"] == expected_sha
    assert meta["parent_checkpoint_sha"] == expected_sha
    assert meta["warm_start_sha256"] == expected_sha

    # In run_metadata
    run_meta = saved_payload["run_metadata"]
    assert run_meta["parent_checkpoint"]["sha256"] == expected_sha
    assert run_meta["parent_checkpoint_sha256"] == expected_sha

    # In provenance
    prov = saved_payload["provenance"]
    assert prov["parent_checkpoint"]["sha256"] == expected_sha


def test_zc208_warm_start_path_only_resolves_sha(tmp_path):
    """ZC-208: Setting trainer.warm_start_path directly resolves and embeds parent_checkpoint SHA."""
    source_model = ChessNet(num_blocks=2, num_filters=32)
    source_path = tmp_path / "weights_source.pt"
    torch.save({"model": source_model.state_dict(), "step": 100}, source_path)
    expected_sha = compute_file_sha256(source_path)

    trainer_model = ChessNet(num_blocks=2, num_filters=32)
    buf = ReplayBuffer(buffer_dir=tmp_path / "buf_zc208_ws", capacity=500, create_new=True)
    buf.add_positions(_create_dummy_positions(20, full_prob=1.0))

    trainer = RLTrainer(
        model=trainer_model,
        replay_buffer=buf,
        batch_size=4,
        device="cpu",
        checkpoint_dir=tmp_path / "ckpt_zc208_ws",
    )
    # Simulate orchestrator setting warm_start_path
    trainer.warm_start_path = str(source_path)

    trainer.train_step()
    saved_path = Path(trainer.save_checkpoint(keep_last_n=-1))
    saved_payload = torch.load(saved_path, weights_only=False)

    assert saved_payload["parent_checkpoint"]["sha256"] == expected_sha
    assert saved_payload["metadata"]["parent_checkpoint_sha"] == expected_sha
    assert saved_payload["run_metadata"]["warm_start_sha256"] == expected_sha


# ==============================================================================
# Pacing Regulator Utility Tests
# ==============================================================================


def test_pacing_regulator_utility():
    """Verify pacing_target_step and PacingRegulator class."""
    # Floor behavior
    assert pacing_target_step(total_added=0, batch_size=256, max_reuse_ratio=16) == 500
    assert pacing_target_step(total_added=100, batch_size=256, max_reuse_ratio=16) == 500

    # Scaled calculation: 50,000 * 8 / 256 = 1562
    assert pacing_target_step(total_added=50_000, batch_size=256, max_reuse_ratio=8) == 1562
    # 50,000 * 16 / 256 = 3125
    assert pacing_target_step(total_added=50_000, batch_size=256, max_reuse_ratio=16) == 3125

    # PacingRegulator class
    regulator = PacingRegulator(batch_size=256, max_reuse_ratio=16, initial_floor=500)
    assert regulator.should_step(current_step=400, total_added=1000) is True
    assert regulator.should_step(current_step=600, total_added=1000) is False
    assert regulator.throttled_count == 1
    assert regulator.stepped_count == 1

    regulator.reset_stats()
    assert regulator.throttled_count == 0
    assert regulator.stepped_count == 0
