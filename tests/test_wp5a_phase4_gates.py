"""Regression tests for WP5a / S16-F03, F05, F07, F08 in scripts/run_phase4_rl.py.

- S16-F03: the ZC-087 resume gate must read the run manifest from the LOG dir
  (where _write_run_manifest writes it), not the checkpoint dir.
- S16-F05: the low-GPU safety trigger measures a wall-clock window, not a
  number of telemetry-flush checks.
- S16-F07: terminal status writes are guarded (first writer wins, monotonic
  severity upgrade) and _status_for_checkpoint is initialized.
- S16-F08: run_eval_cycle honors stop_event before starting and between the
  puzzle phase and the match phase.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from scripts.run_phase4_rl import Phase4Orchestrator, SafetyTriggerException


def _bare() -> Phase4Orchestrator:
    return object.__new__(Phase4Orchestrator)


# ── S16-F03 ────────────────────────────────────────────────────────────────


def test_resume_gate_rejects_failed_run_manifest_from_log_dir(tmp_path, monkeypatch):
    orch = _bare()
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    ckpt = ckpt_dir / "phase4_ckpt_v3_step100.pt"
    ckpt.write_bytes(b"ckpt")
    log_dir = tmp_path / "runs" / "phase4_rl"
    log_dir.mkdir(parents=True)

    monkeypatch.setattr(
        "python.train.train_rl.inspect_rl_checkpoint",
        lambda f, **kw: {"optimizer_class": "SGD", "run_id": "deadbeef"},
    )
    monkeypatch.setattr(
        "python.train.train_rl.is_resumable_candidate", lambda info: (True, "")
    )
    monkeypatch.setattr("scripts.run_phase4_rl.quarantine_verdict", lambda f, q: None)

    # The REAL manifest location: the log dir, written by _write_run_manifest.
    (log_dir / "run_manifest.json").write_text(
        json.dumps({"run_id": "deadbeef", "status": "failed"}), encoding="utf-8"
    )
    orch.run_manifest_path = log_dir / "run_manifest.json"
    orch.checkpoint_dir = ckpt_dir
    orch.run_summary_path = tmp_path / "run_summary.json"
    orch.buffer = None
    orch.allow_buffer_mismatch = False

    chosen = orch._select_resume_checkpoint()
    assert chosen is None, (
        "a checkpoint whose run_manifest.json (log dir) marks the run failed "
        "must be rejected by the ZC-087 resume gate"
    )


# ── S16-F05 ────────────────────────────────────────────────────────────────


def _gpu_orch(tmp_path, monkeypatch, telemetry):
    """Mock orchestrator with CUDA configured and a controllable telemetry feed
    (check_safety_triggers reads gpu_utilization from metrics_tracker, not its
    argument)."""
    from tests.test_phase4_triggers import create_mock_orchestrator

    orch = create_mock_orchestrator(tmp_path)
    orch.low_gpu_util_counter = 0
    orch._low_gpu_since = None
    orch.train_device = "cuda"
    orch.infer_device = "cpu"
    monkeypatch.setattr(
        "scripts.run_phase4_rl.shutil.which", lambda name: "C:/tools/nvidia-smi.exe"
    )
    monkeypatch.setattr(orch.metrics_tracker, "compute_metrics", lambda: telemetry)
    return orch


_LOW = {
    "policy_entropy": 1.0,
    "gpu_utilization": 10.0,
    "draw_rate": 0.0,
    "false_resign_rate": 0.0,
}


def test_low_gpu_trigger_is_wall_clock_based(tmp_path, monkeypatch):
    telemetry = dict(_LOW)
    orch = _gpu_orch(tmp_path, monkeypatch, telemetry)

    # A fast-stepping run: 200 flush checks 1s apart = 200s wall clock, far
    # below the 600s sustained window -> must NOT trigger.
    clock = {"t": 0.0}
    monkeypatch.setattr("scripts.run_phase4_rl.time.monotonic", lambda: clock["t"])
    for _ in range(200):
        clock["t"] += 1.0
        try:
            orch.check_safety_triggers(dict(_LOW))
        except SafetyTriggerException:
            pytest.fail("200s of low GPU must not trigger the 600s wall-clock window")

    # A step-slow run: the first low check opens the window, and a check
    # after > 600s wall clock MUST trigger even though only 2 checks ran.
    telemetry2 = dict(_LOW)
    orch2 = _gpu_orch(tmp_path, monkeypatch, telemetry2)
    clock2 = {"t": 0.0}
    monkeypatch.setattr("scripts.run_phase4_rl.time.monotonic", lambda: clock2["t"])
    try:
        orch2.check_safety_triggers(dict(_LOW))
    except SafetyTriggerException:
        pytest.fail("the first low-GPU check only opens the sustained window")
    clock2["t"] += 601.0
    with pytest.raises(SafetyTriggerException, match="GPU utilization"):
        orch2.check_safety_triggers(dict(_LOW))


def test_low_gpu_trigger_resets_window_when_healthy(tmp_path, monkeypatch):
    telemetry = dict(_LOW)
    orch = _gpu_orch(tmp_path, monkeypatch, telemetry)
    clock = {"t": 0.0}
    monkeypatch.setattr("scripts.run_phase4_rl.time.monotonic", lambda: clock["t"])
    clock["t"] += 500.0
    try:
        orch.check_safety_triggers(dict(_LOW))
    except SafetyTriggerException:
        pass
    clock["t"] += 200.0
    # A healthy reading resets the sustained window: the next low reading
    # starts a fresh 600s window instead of firing immediately.
    telemetry["gpu_utilization"] = 95.0
    orch.check_safety_triggers(dict(_LOW))
    assert orch._low_gpu_since is None
    clock["t"] += 1.0
    try:
        orch.check_safety_triggers(dict(_LOW))
    except SafetyTriggerException:
        pytest.fail("a fresh low-GPU window (1s) must not trigger")


# ── S16-F07 ────────────────────────────────────────────────────────────────


def test_terminal_status_first_writer_wins_with_upgrade():
    orch = _bare()
    orch._terminal_status_lock = threading.Lock()
    orch._status_for_checkpoint = None
    orch._exit_reason = "ok"

    orch._set_terminal_status("SUCCESS", "ok")
    assert orch._status_for_checkpoint == "SUCCESS"

    # Severity order: safety > error > interrupted > success. A stamp at the
    # same-or-lower severity cannot rewrite the outcome...
    orch._set_terminal_status("SUCCESS", "ok")
    assert orch._status_for_checkpoint == "SUCCESS" and orch._exit_reason == "ok"
    # ...but any strictly higher severity (e.g. a late watchdog trip) upgrades.
    orch._set_terminal_status("INTERRUPTED", "interrupted")
    assert orch._status_for_checkpoint == "INTERRUPTED"
    assert orch._exit_reason == "interrupted"
    orch._set_terminal_status("SAFETY_STOP", "safety")
    assert orch._status_for_checkpoint == "SAFETY_STOP"
    assert orch._exit_reason == "safety"


def test_terminal_status_initialized_in_ctor():
    # __init__ must define the attribute so first touch is never a
    # cross-thread setattr on a missing attribute.
    import inspect

    src = inspect.getsource(Phase4Orchestrator.__init__)
    assert "_status_for_checkpoint" in src


# ── S16-F08 ────────────────────────────────────────────────────────────────


def test_eval_cycle_skips_when_stop_event_already_set():
    orch = _bare()
    orch.stop_event = threading.Event()
    orch.stop_event.set()
    with pytest.raises(SafetyTriggerException, match="stop_event"):
        orch.run_eval_cycle()
