"""Regression tests for the phase-4 audit findings ZC-055/056/057/142/143/144.

These exercise the orchestration helpers directly; none of them starts a
self-play worker, loads a real model, or touches the network.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts.run_phase4_rl import Phase4Orchestrator, pacing_target_step


def _bare_orchestrator() -> Phase4Orchestrator:
    return object.__new__(Phase4Orchestrator)


# ---------------------------------------------------------------------------
# ZC-057 — the low-GPU-utilization trigger must not fire on CPU-only runs
# ---------------------------------------------------------------------------


def test_zc057_low_gpu_trigger_never_fires_on_cpu(tmp_path):
    from tests.test_phase4_triggers import create_mock_orchestrator

    orch = create_mock_orchestrator(tmp_path)
    orch.train_device = "cpu"
    orch.infer_device = "cpu"
    orch.low_gpu_util_counter = 0

    for _ in range(200):  # far beyond the 120-check trigger threshold
        orch.check_safety_triggers({"policy_entropy": 1.0, "gpu_utilization": 0.0})

    assert orch.low_gpu_util_counter == 0


# ---------------------------------------------------------------------------
# ZC-056 — pacing anchors on this run's deltas with --reset-buffer
# ---------------------------------------------------------------------------


def test_zc056_pacing_anchors_on_deltas_with_reset_buffer():
    orch = _bare_orchestrator()
    orch.reset_buffer = True
    orch.max_reuse_ratio = 16
    orch.trainer = SimpleNamespace(step_num=10_000, batch_size=256)
    orch.buffer = SimpleNamespace(total_added=0)

    steps, target = orch._pacing_targets()
    assert steps == 0, "a reset buffer starts this run at 0 paced steps"
    assert target == pacing_target_step(0, 256, 16)
    assert steps <= target, "the gate must be open at resume, not deadlocked"

    # The historical total belongs to the previous run; production is zero now.
    orch.buffer.total_added = 5_000
    orch.trainer.step_num = 10_001
    steps, target = orch._pacing_targets()
    assert steps == 1
    assert target == pacing_target_step(5_000, 256, 16)

    # Without --reset-buffer the absolute semantics are unchanged.
    plain = _bare_orchestrator()
    plain.reset_buffer = False
    plain.max_reuse_ratio = 16
    plain.trainer = SimpleNamespace(step_num=10_000, batch_size=256)
    plain.buffer = SimpleNamespace(total_added=160_000)
    steps, target = plain._pacing_targets()
    assert steps == 10_000
    assert target == pacing_target_step(160_000, 256, 16)
    assert steps <= target


# ---------------------------------------------------------------------------
# ZC-055 — a failed run's earlier checkpoints are never resume candidates
# ---------------------------------------------------------------------------


def test_zc055_resume_rejects_earlier_checkpoints_of_failed_run(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    for name in ("final.pt", "v10.pt", "other_run.pt"):
        (ckpt_dir / name).write_bytes(b"x")

    infos = {
        "final.pt": {"run_id": "run-A", "run_state": "failed", "step": 12_000, "mtime": 1.0},
        "v10.pt": {"run_id": "run-A", "run_state": "running", "step": 10_000, "mtime": 1.0},
        "other_run.pt": {"run_id": "run-B", "run_state": "running", "step": 500, "mtime": 1.0},
    }

    def fake_inspect(path, expected_arch=None):
        info = dict(infos.get(Path(path).name, {}))
        if info:
            info["path"] = str(path)
            info["optimizer_class"] = "SGD"
        return info

    monkeypatch.setattr("python.train.train_rl.inspect_rl_checkpoint", fake_inspect)
    monkeypatch.setattr(
        "python.train.train_rl.is_resumable_candidate", lambda info: (True, "")
    )
    monkeypatch.setattr("scripts.run_phase4_rl.quarantine_verdict", lambda f, q: None)

    orch = _bare_orchestrator()
    orch.checkpoint_dir = ckpt_dir
    orch.run_summary_path = tmp_path / "run_summary.json"
    orch.buffer = None
    orch.allow_buffer_mismatch = False

    chosen = orch._select_resume_checkpoint()
    assert chosen is not None
    assert Path(chosen).name == "other_run.pt", (
        "checkpoints of the failed run must not be resumable"
    )


# ---------------------------------------------------------------------------
# ZC-142 — a populated log_dir does not donate another run's baseline
# ---------------------------------------------------------------------------


def _write_eval_row(path: Path, *, total_games: int, sha: str, partial: str, invalid: str):
    headers = [f"col{i}" for i in range(35)]
    headers[5] = "puzzle_solve_rate"
    headers[13] = "match_total_games"
    headers[17] = "invalid"
    headers[21] = "model_sha256"
    headers[24] = "partial"
    row = ["0"] * 35
    row[5] = "0.61"
    row[13] = str(total_games)
    row[17] = invalid
    row[21] = sha
    row[24] = partial
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerow(row)


def test_zc142_baseline_reused_only_by_same_resumed_model(tmp_path):
    orch = _bare_orchestrator()
    orch.eval_csv_path = tmp_path / "eval_history.csv"
    _write_eval_row(
        orch.eval_csv_path, total_games=100, sha="abc123", partial="0", invalid="0"
    )
    orch._current_model_sha = lambda: "abc123"

    assert orch._find_recorded_baseline(100, is_resuming=True) == pytest.approx(0.61)
    # A fresh run in the same log dir always re-runs Cycle 0.
    assert orch._find_recorded_baseline(100, is_resuming=False) is None
    # A different model's row is not this run's baseline.
    orch._current_model_sha = lambda: "def456"
    assert orch._find_recorded_baseline(100, is_resuming=True) is None

    orch._current_model_sha = lambda: "abc123"
    _write_eval_row(
        orch.eval_csv_path, total_games=100, sha="abc123", partial="1", invalid="0"
    )
    assert orch._find_recorded_baseline(100, is_resuming=True) is None
    _write_eval_row(
        orch.eval_csv_path, total_games=100, sha="abc123", partial="0", invalid="1"
    )
    assert orch._find_recorded_baseline(100, is_resuming=True) is None


# ---------------------------------------------------------------------------
# ZC-143 — a failed final checkpoint save is FAILED, not SUCCESS
# ---------------------------------------------------------------------------


def test_zc143_final_checkpoint_failure_downgrades_status(tmp_path):
    orch = _bare_orchestrator()
    orch._stopped = False
    orch._status_for_checkpoint = "SUCCESS"
    orch._exit_reason = "ok"
    orch.stop_event = MagicMock()
    orch.checkpoint_dir = tmp_path
    orch.keep_checkpoints = 3
    orch._known_ckpt_names = set()
    orch.trainer = MagicMock()
    orch.trainer.run_metadata = {"run_id": "run-A"}
    orch.trainer.step_num = 10
    orch.trainer.save_checkpoint.side_effect = OSError("read-only checkpoint dir")
    orch.worker = MagicMock()
    orch.metrics_tracker = None
    orch.buffer = None
    orch._event = MagicMock()
    orch._print_summary = MagicMock()
    orch._write_run_summary = MagicMock()
    orch.run_id = "run-A"
    orch._aborted_games_seen = 0
    orch._invalid_games_seen = 0
    orch._records_rejected = 0
    orch._steps_this_run = 0
    orch._last_saved_ckpt_name = None
    orch._last_final_ckpt = None

    orch.stop()

    assert orch._status_for_checkpoint == "FAILED"
    assert orch._exit_reason == "final_checkpoint_save_failed"
    assert getattr(orch, "_final_checkpoint_failed", False) is True


# ---------------------------------------------------------------------------
# ZC-144 — best_eval bootstrapping is atomic
# ---------------------------------------------------------------------------


def test_zc144_atomic_copy_replaces_destination_only_when_complete(tmp_path):
    orch = _bare_orchestrator()
    src = tmp_path / "src.pt"
    src.write_bytes(b"weights-v2")
    dst = tmp_path / "best_eval.pt"
    dst.write_bytes(b"weights-v1")

    orch._atomic_copy_artifact(src, dst, owner="test")
    assert dst.read_bytes() == b"weights-v2"
    assert not (tmp_path / "best_eval.pt.tmp").exists()

    # A missing source must not damage the existing baseline.
    with pytest.raises(OSError):
        orch._atomic_copy_artifact(tmp_path / "missing.pt", dst, owner="test")
    assert dst.read_bytes() == b"weights-v2"


def test_zc144_run_manifest_is_written_atomically(tmp_path):
    orch = _bare_orchestrator()
    orch.log_dir = tmp_path
    orch.run_manifest_path = tmp_path / "run_manifest.json"
    orch.run_id = "run-A"
    orch.run_summary_path = tmp_path / "run_summary.json"
    orch.worker = MagicMock(aborted_games=0, invalid_games=0)
    orch.buffer = SimpleNamespace(
        total_added=0, capacity=8, size=0, write_head=0, buffer_id="b", generation=1
    )
    orch.metrics_tracker = SimpleNamespace(total_games=0)
    orch.trainer = SimpleNamespace(step_num=0, push_success_count=0, push_failure_count=0)
    orch._aborted_games_seen = 0
    orch._invalid_games_seen = 0
    orch._records_rejected = 0
    orch._steps_this_run = 0
    orch._exit_reason = "ok"
    orch._last_saved_ckpt_name = None
    orch.checkpoint_dir = tmp_path

    orch._write_run_summary("SUCCESS")
    data = json.loads(orch.run_summary_path.read_text(encoding="utf-8"))
    assert data["status"] == "SUCCESS"
    assert not (tmp_path / "run_summary.json.tmp").exists()


# ---------------------------------------------------------------------------
# S16-F13 — the resume scan torch.loads each *.pt exactly once
# ---------------------------------------------------------------------------


def test_s16_f13_resume_scan_inspects_each_checkpoint_once(tmp_path, monkeypatch):
    """S16-F13: one inspection pass, expected-arch throughout.

    The old _select_resume_checkpoint ran inspect_rl_checkpoint twice per
    file — a hardcoded (12, 128) pass collecting terminal run_ids and an
    exp_arch pass for eligibility — doubling the deserialization work per
    resume scan and letting the hardcoded pass miss run_ids recorded under a
    non-reference architecture. The scan must inspect each file once, store
    the info, derive the terminal run_ids from it, and consult the
    orchestrator's expected architecture throughout.
    """
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    for name in ("final.pt", "v10.pt", "other_run.pt"):
        (ckpt_dir / name).write_bytes(b"x")

    infos = {
        "final.pt": {"run_id": "run-A", "run_state": "failed", "step": 12_000, "mtime": 1.0},
        "v10.pt": {"run_id": "run-A", "run_state": "running", "step": 10_000, "mtime": 1.0},
        "other_run.pt": {"run_id": "run-B", "run_state": "running", "step": 500, "mtime": 1.0},
    }
    calls = []

    def fake_inspect(path, expected_arch=None):
        calls.append((Path(path).name, expected_arch))
        info = dict(infos.get(Path(path).name, {}))
        if info:
            info["path"] = str(path)
            info["optimizer_class"] = "SGD"
        return info

    monkeypatch.setattr("python.train.train_rl.inspect_rl_checkpoint", fake_inspect)
    monkeypatch.setattr("python.train.train_rl.is_resumable_candidate", lambda info: (True, ""))
    monkeypatch.setattr("scripts.run_phase4_rl.quarantine_verdict", lambda f, q: None)

    orch = _bare_orchestrator()
    orch.checkpoint_dir = ckpt_dir
    orch.run_summary_path = tmp_path / "run_summary.json"
    orch.buffer = None
    orch.allow_buffer_mismatch = False
    # Non-reference architecture: run-id collection must consult exp_arch,
    # not the hardcoded 12x128 the first pass used to use.
    orch.server = SimpleNamespace(model=SimpleNamespace(num_blocks=4, num_filters=64))

    chosen = orch._select_resume_checkpoint()
    assert chosen is not None
    assert Path(chosen).name == "other_run.pt", (
        "checkpoints of the failed run must not be resumable"
    )

    per_file = {}
    for name, arch in calls:
        per_file.setdefault(name, []).append(arch)
    assert all(len(archs) == 1 for archs in per_file.values()), (
        f"each checkpoint must be inspected exactly once, got {per_file}"
    )
    assert all(arch == (4, 64) for archs in per_file.values() for arch in archs), (
        f"every inspection must use the orchestrator's expected arch, got {per_file}"
    )
