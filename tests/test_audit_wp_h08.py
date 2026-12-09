"""Regression tests for Work Package WP-H08-RL-PACE.

Issues covered:
- ZC-084: Weight push retry on failure (pending flag retry on subsequent steps).
- ZC-085: Buffer rollback on earlier checkpoint resume.
- ZC-086: Transactional load_checkpoint (rollback/no mutation on component failure).
- ZC-087: _select_resume_checkpoint rejects failed/cancelled/safety_stop checkpoints.
- ZC-088: _resume_run_state restores _baseline_puzzle_rate.
- ZC-089: Fresh run bootstraps best_eval.pt under SPRT.
- ZC-090: Orchestrator shutdown and try...finally worker protection.
- ZC-091: Promotion gate enforces positive Elo CI lower bound.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from python.constants import PLANES_SHAPE
from python.model.checkpoint_schema import (
    CURRENT_RL_FORMAT,
    RUN_STATE_CANCELLED,
    RUN_STATE_COMPLETED,
    RUN_STATE_FAILED,
)
from python.model.chess_net import ChessNet
from python.selfplay.replay_buffer import UNKNOWN_MODEL_VERSION, ReplayBuffer
from python.selfplay.worker import SavedPosition
from python.train.train_rl import RLTrainer, WeightPushError
from scripts.run_phase4_rl import Phase4Orchestrator


def _make_dummy_positions(n: int, version: int = 1) -> list[SavedPosition]:
    positions = []
    for i in range(n):
        planes = (np.random.rand(*PLANES_SHAPE) < 0.5).astype(np.float32)
        visits = np.zeros(4672, dtype=np.float32)
        visits[i % 4672] = 1.0
        positions.append(
            SavedPosition(
                planes=planes,
                visits=visits,
                outcome=i % 3,
                is_full_search=True,
                model_version=version,
                game_id=i + 1,
            )
        )
    return positions


# ── ZC-084: Weight Push Retry ────────────────────────────────────────────────


def test_zc_084_weight_push_retry(tmp_path):
    """Failed weight push must set _weight_push_pending and retry next step (ZC-084)."""
    buf = ReplayBuffer(buffer_dir=str(tmp_path / "buf"), capacity=500, in_memory=True)
    buf.add_positions(_make_dummy_positions(300))

    model = ChessNet(num_blocks=2, num_filters=32)
    trainer = RLTrainer(
        model=model,
        replay_buffer=buf,
        device="cpu",
        batch_size=32,
        push_freq=200,
        checkpoint_interval_sec=3600.0,
    )

    # Simulate reaching step 200
    trainer.step_num = 199
    assert not trainer._weight_push_pending

    # Attach direct_server to test real push_weights failure and pending retry
    mock_server = MagicMock()
    mock_server.model_version = 1
    mock_server.load_state_dict_weights.side_effect = WeightPushError("transient IPC busy timeout")
    trainer.direct_server = mock_server

    # Step 200: train_step encounters push_weights failure
    with pytest.raises(WeightPushError):
        trainer.train_step()
    assert trainer.step_num == 200
    assert trainer._weight_push_pending is True
    assert mock_server.load_state_dict_weights.call_count == 1

    # Step 201: step_num % push_freq (201 % 200 != 0) is false, but pending flag is True!
    mock_server.load_state_dict_weights.side_effect = None
    mock_server.load_state_dict_weights.return_value = 2
    mock_server.load_state_dict_weights.reset_mock()

    metrics = trainer.train_step()
    assert trainer.step_num == 201
    # Weight push was triggered on step 201 because pending was True
    assert mock_server.load_state_dict_weights.call_count == 1
    # Pending flag cleared on success
    assert trainer._weight_push_pending is False


# ── ZC-085: Buffer Rollback on Earlier Checkpoint ────────────────────────────


def test_zc_085_buffer_rollback(tmp_path):
    """Resuming earlier checkpoint rolls back future buffer versions (ZC-085)."""
    buf = ReplayBuffer(buffer_dir=str(tmp_path / "buf"), capacity=100, in_memory=True)

    # Add 10 items of version 10, then 10 of version 20, ..., 10 of version 50
    for v in [10, 20, 30, 40, 50]:
        buf.add_positions(_make_dummy_positions(10, version=v))

    assert len(buf) == 50
    assert np.max(buf.versions[:50]) == 50

    # Roll back to version 30
    snapshot = {"write_head": 30, "size": 30, "total_added": 30}
    buf.rollback_to_model_version(30, snapshot=snapshot)

    assert buf.write_head == 30
    assert buf.size == 30
    # Any future versions (40, 50) must be purged/marked unknown
    future_items = buf.versions[30:50]
    assert np.all(future_items == UNKNOWN_MODEL_VERSION)
    valid_versions = buf.versions[:30]
    assert np.all(valid_versions <= 30)


def test_zc_085_load_checkpoint_triggers_buffer_rollback(tmp_path):
    """RLTrainer.load_checkpoint triggers buffer rollback on earlier checkpoint (ZC-085)."""
    buf = ReplayBuffer(buffer_dir=str(tmp_path / "buf"), capacity=100, in_memory=True)
    for v in [10, 20, 30]:
        buf.add_positions(_make_dummy_positions(10, version=v))

    model = ChessNet(num_blocks=2, num_filters=32)
    trainer = RLTrainer(
        model=model,
        replay_buffer=buf,
        device="cpu",
        batch_size=8,
    )

    ckpt_path = tmp_path / "ckpt_v30.pt"
    trainer.save_checkpoint(ckpt_path)
    # Manually modify checkpoint model_version to 30
    ckpt = torch.load(ckpt_path, weights_only=False)
    ckpt["model_version"] = 30
    ckpt["step"] = 300
    torch.save(ckpt, ckpt_path)

    # Buffer advances further to version 40 and 50
    for v in [40, 50]:
        buf.add_positions(_make_dummy_positions(10, version=v))
    assert len(buf) == 50
    assert np.max(buf.versions[:50]) == 50

    trainer.load_checkpoint(ckpt_path)
    assert trainer.run_metadata["buffer_resume_decision"]["decision"] == "rolled_back_to_checkpoint_version"
    valid_slice = buf.versions[:buf.size]
    valid_slice = valid_slice[valid_slice >= 0]
    assert np.max(valid_slice) <= 30
    assert buf.write_head == 30


# ── ZC-086: Transactional Checkpoint Loading ────────────────────────────────


def test_zc_086_load_checkpoint_transactional(tmp_path):
    """load_checkpoint must not mutate model if a component fails validation (ZC-086)."""
    buf = ReplayBuffer(buffer_dir=str(tmp_path / "buf"), capacity=500, in_memory=True)
    buf.add_positions(_make_dummy_positions(300))

    model = ChessNet(num_blocks=2, num_filters=32)
    trainer = RLTrainer(
        model=model,
        replay_buffer=buf,
        device="cpu",
        batch_size=32,
        push_freq=200,
    )

    # Save clean initial weights
    orig_weights = {k: v.clone() for k, v in model.state_dict().items()}
    orig_step = trainer.step_num

    # Create a checkpoint with mutated model weights, but corrupt scheduler / optimizer
    new_model = ChessNet(num_blocks=2, num_filters=32)
    with torch.no_grad():
        for p in new_model.parameters():
            p.add_(10.0)

    corrupt_ckpt_path = tmp_path / "corrupt_ckpt.pt"
    torch.save(
        {
            "format": CURRENT_RL_FORMAT,
            "step": 500,
            "model_version": 5,
            "model": new_model.state_dict(),
            "model_architecture": {"num_blocks": 2, "num_filters": 32},
            # Corrupted optimizer state that causes fail-closed validation error
            "optimizer_state_dict": "corrupted_non_dict_object",
            "scheduler_config": {
                "base_lr": trainer.base_lr,
                "min_lr": trainer.min_lr,
                "warmup_steps": trainer.scheduler.warmup_steps,
                "total_steps": trainer.scheduler.total_steps,
            },
        },
        corrupt_ckpt_path,
    )

    with pytest.raises(Exception):
        trainer.load_checkpoint(corrupt_ckpt_path)

    # Verify trainer model was NOT mutated
    for k, v in trainer.model.state_dict().items():
        assert torch.equal(v, orig_weights[k]), f"Weight {k} was corrupted despite load failure!"
    assert trainer.step_num == orig_step


# ── ZC-087: Rejection of Failed Checkpoints in Auto-Resume ───────────────────


def test_zc_087_select_resume_checkpoint_rejects_failed(tmp_path):
    """_select_resume_checkpoint must reject checkpoints marked failed or cancelled (ZC-087)."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    model = ChessNet(num_blocks=2, num_filters=32)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)

    def save_test_ckpt(step: int, run_state: str, name: str, run_id: str = "test_run") -> Path:
        p = ckpt_dir / name
        torch.save(
            {
                "format": CURRENT_RL_FORMAT,
                "step": step,
                "model_version": step // 100,
                "model": model.state_dict(),
                "num_blocks": 2,
                "num_filters": 32,
                "model_architecture": {"num_blocks": 2, "num_filters": 32},
                "checkpoint_type": "rl",
                "_optimizer_type": "SGD",
                "optimizer": opt.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "run_metadata": {
                    "run_state": run_state,
                    "run_id": run_id,
                    "step": step,
                },
            },
            p,
        )
        return p

    ckpt_100 = save_test_ckpt(100, RUN_STATE_COMPLETED, "phase4_ckpt_v1_step100.pt")
    ckpt_200 = save_test_ckpt(200, RUN_STATE_COMPLETED, "phase4_ckpt_v2_step200.pt")
    ckpt_300_failed = save_test_ckpt(
        300, RUN_STATE_FAILED, "phase4_ckpt_v3_step300.pt", run_id="failed_run"
    )

    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.checkpoint_dir = ckpt_dir
    orchestrator.allow_scheduler_geometry_mismatch = True
    orchestrator.allow_buffer_mismatch = True
    orchestrator.buffer = None
    orchestrator.trainer = None
    orchestrator.server = MagicMock()
    orchestrator.server.model = model

    selected = orchestrator._select_resume_checkpoint()
    # Must select step 200, rejecting step 300 which failed
    assert selected is not None
    assert Path(selected).name == "phase4_ckpt_v2_step200.pt"


def test_zc_087_select_resume_checkpoint_rejects_manifest_failed(tmp_path):
    """_select_resume_checkpoint must reject checkpoints when run_manifest.json marks run failed (ZC-087)."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    model = ChessNet(num_blocks=2, num_filters=32)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)

    def save_test_ckpt(step: int, run_state: str, name: str, run_id: str) -> Path:
        p = ckpt_dir / name
        torch.save(
            {
                "format": CURRENT_RL_FORMAT,
                "step": step,
                "model_version": step // 100,
                "model": model.state_dict(),
                "num_blocks": 2,
                "num_filters": 32,
                "model_architecture": {"num_blocks": 2, "num_filters": 32},
                "checkpoint_type": "rl",
                "_optimizer_type": "SGD",
                "optimizer": opt.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "run_metadata": {
                    "run_state": run_state,
                    "run_id": run_id,
                    "step": step,
                },
            },
            p,
        )
        return p

    ckpt_100 = save_test_ckpt(100, RUN_STATE_COMPLETED, "phase4_ckpt_v1_step100.pt", "run_a")
    ckpt_200 = save_test_ckpt(200, RUN_STATE_COMPLETED, "phase4_ckpt_v2_step200.pt", "run_b")

    # Write run_manifest.json indicating run_b failed
    manifest_path = ckpt_dir / "run_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"run_id": "run_b", "status": "failed"}, f)

    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.checkpoint_dir = ckpt_dir
    orchestrator.allow_scheduler_geometry_mismatch = True
    orchestrator.allow_buffer_mismatch = True
    orchestrator.buffer = None
    orchestrator.trainer = None
    orchestrator.server = MagicMock()
    orchestrator.server.model = model

    selected = orchestrator._select_resume_checkpoint()
    # Must select step 100, rejecting step 200 because run_manifest.json marked run_b failed
    assert selected is not None
    assert Path(selected).name == "phase4_ckpt_v1_step100.pt"


# ── ZC-088: Resume Restores Baseline Puzzle Rate ────────────────────────────


def test_zc_088_resume_restores_baseline_puzzle_rate(tmp_path):
    """_resume_run_state must restore _baseline_puzzle_rate from checkpoint (ZC-088)."""
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "format": CURRENT_RL_FORMAT,
            "step": 1000,
            "model_version": 10,
            "baseline_puzzle_rate": 0.68,
            "run_metadata": {
                "baseline_puzzle_rate": 0.68,
            },
        },
        ckpt_path,
    )

    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.trainer = MagicMock()
    orchestrator.trainer.run_metadata = {"baseline_puzzle_rate": 0.68}
    orchestrator.eval_csv_path = tmp_path / "eval_history.csv"
    orchestrator._baseline_puzzle_rate = None

    orchestrator._resume_run_state(ckpt_path)
    assert orchestrator._baseline_puzzle_rate == pytest.approx(0.68)


# ── ZC-089: Fresh Run Bootstrap Baseline under SPRT ──────────────────────────


def test_zc_089_bootstrap_best_eval_under_sprt(tmp_path):
    """Fresh run without warm start bootstraps step 0 baseline for SPRT (ZC-089)."""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.checkpoint_dir = ckpt_dir
    orchestrator.device = "cpu"
    orchestrator.eval_sims = 10
    orchestrator.promotion_sprt_max_games = 10
    orchestrator._active_checkpoint_path = "random_init"
    orchestrator._emit = MagicMock()

    # Mock trainer with step 0 checkpoint save capability
    trainer = MagicMock()
    trainer.step_num = 0

    def mock_save_checkpoint(path):
        model = ChessNet(num_blocks=2, num_filters=32)
        torch.save({"format": CURRENT_RL_FORMAT, "step": 0, "model": model.state_dict()}, path)
        return path

    trainer.save_checkpoint = mock_save_checkpoint
    orchestrator.trainer = trainer

    cand_ckpt = ckpt_dir / "candidate.pt"
    mock_save_checkpoint(cand_ckpt)

    # When best_eval.pt is missing, _run_promotion_sprt should bootstrap it from step 0
    with patch("scripts.run_sprt.SprtMatchRunner") as mock_sprt:
        runner_instance = MagicMock()
        runner_instance.run_sprt.return_value = {
            "sprt": {
                "decision": "ACCEPT_H1",
                "llr": 3.0,
                "n": 10,
                "wins": 6,
                "draws": 4,
                "losses": 0,
                "lower_bound": -2.94,
                "upper_bound": 2.94,
            },
            "final_status": "ACCEPT_H1",
        }
        mock_sprt.return_value = runner_instance

        decision, detail = orchestrator._run_promotion_sprt(cand_ckpt, openings=1)
        assert (ckpt_dir / "best_eval.pt").is_file()
        assert decision == "ACCEPT_H1"


# ── ZC-090: Orchestrator Shutdown & Cleanup on Startup Failure ──────────────


def test_zc_090_shutdown_and_worker_cleanup(tmp_path):
    """Orchestrator has shutdown() alias and cleans up workers if startup fails (ZC-090)."""
    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.stop = MagicMock()

    # Verify shutdown alias exists
    assert hasattr(orchestrator, "shutdown")
    orchestrator.shutdown()
    assert orchestrator.stop.call_count == 1

    # Verify run() executes shutdown in finally block on unexpected error
    orch = object.__new__(Phase4Orchestrator)
    orch.checkpoint_dir = tmp_path
    orch.server = MagicMock()
    orch.server.model_version = 0
    orch._write_run_manifest = MagicMock()
    orch._print_startup_banner = MagicMock()
    orch._event = MagicMock()
    orch.run_id = "test_run"
    orch.buffer = MagicMock()
    orch.buffer.capacity = 1000
    orch.num_concurrent_games = 1
    orch.base_lr = 0.01
    orch.min_lr = 0.001
    orch.tactical_mix = 0.1
    orch.policy_target_temp = 1.0
    orch.entropy_bonus = 0.01
    orch.worker = MagicMock()
    orch._run_watchdog = MagicMock()
    orch.eval_csv_path = tmp_path / "eval.csv"
    orch.skip_baseline_eval = False
    orch.is_verify_mode = True
    orch.log_dir = tmp_path
    orch.start_time = 0

    # Simulate failure in baseline eval Cycle 0
    orch.run_eval_cycle = MagicMock(side_effect=RuntimeError("Cycle 0 failure"))
    orch.stop = MagicMock()
    orch._handle_unexpected_error = MagicMock(return_value=1)

    res = orch.run()
    assert res == 1
    # Worker.start() was called, and shutdown() / stop() was executed in finally!
    assert orch.worker.start.call_count == 1
    assert orch.stop.call_count >= 1


# ── ZC-091: Promotion Gate Enforces Positive Elo CI Lower Bound ──────────────


def test_zc_091_promotion_gate_elo_ci():
    """_promotion_gate must reject candidates whose Elo 95% CI lower bound <= 0 (ZC-091)."""
    orchestrator = object.__new__(Phase4Orchestrator)
    orchestrator.promotion_min_games = 50
    orchestrator.promotion_min_score = 0.50
    orchestrator.puzzle_noise_band = 0.015
    orchestrator._baseline_puzzle_rate = 0.60

    # Candidate scored +10 Elo, but 95% CI is [-35, +55] (elo_ci_lower <= 0)
    insignificant_candidate = {
        "total_games": 50,
        "completed_games": 50,
        "engine_score": 0.52,
        "elo_diff": 10.0,
        "elo_ci_lower": -35.0,
        "elo_ci_upper": 55.0,
        "interrupted": False,
    }
    ok, reason = orchestrator._promotion_gate(insignificant_candidate, puzzle_rate=0.60)
    assert not ok
    assert "Elo 95% CI lower bound" in reason or "not statistically significant" in reason

    # Strong candidate with strictly positive CI lower bound (+15.0)
    significant_candidate = {
        "total_games": 50,
        "completed_games": 50,
        "engine_score": 0.62,
        "elo_diff": 85.0,
        "elo_ci_lower": 15.0,
        "elo_ci_upper": 155.0,
        "interrupted": False,
    }
    ok, reason = orchestrator._promotion_gate(significant_candidate, puzzle_rate=0.60)
    assert ok
    assert "games" in reason

    # Candidate with elo_ci_95 tuple lower bound <= 0
    ci95_candidate_fail = {
        "total_games": 50,
        "completed_games": 50,
        "engine_score": 0.52,
        "elo_diff": 12.0,
        "elo_ci_95": (-15.0, 39.0),
        "interrupted": False,
    }
    ok, reason = orchestrator._promotion_gate(ci95_candidate_fail, puzzle_rate=0.60)
    assert not ok
    assert "Elo 95% CI lower bound" in reason or "not statistically significant" in reason

    # Candidate with elo_diff and elo_margin where elo_diff - elo_margin <= 0
    margin_candidate_fail = {
        "total_games": 50,
        "completed_games": 50,
        "engine_score": 0.52,
        "elo_diff": 10.0,
        "elo_margin": 15.0,  # 10.0 - 15.0 = -5.0 <= 0
        "interrupted": False,
    }
    ok, reason = orchestrator._promotion_gate(margin_candidate_fail, puzzle_rate=0.60)
    assert not ok
    assert "Elo 95% CI lower bound" in reason or "not statistically significant" in reason
