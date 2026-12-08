"""Regression test suite for WP-L06 remediation:
- ZC-291: Exception in calibration skips restoring torch.set_num_threads
- ZC-292: 16GB RAM threshold 16.0 degrades concurrency on BIOS-reserved systems
- ZC-293: Profile fingerprint ignores GPU driver version
- ZC-294: resolve_batch_size does not log rationale
- ZC-295: diagnose_memory.py watchdog threshold 6000MB hardcoded and hook empty
- ZC-299: Orchestrator teardown fails to close memory-mapped buffer files
- ZC-300: Tests assert implementation source code string via inspect.getsource
- ZC-301: Native extension binary packaged twice in wheel, consuming double space
"""

from __future__ import annotations

import argparse
import inspect
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from python.hardware.calibration import CalibrationReport, run_calibration
from python.hardware.detector import HardwareInfo, _query_nvidia_smi
from python.hardware.profile import (
    calibrate_and_create_profile,
    compute_hardware_fingerprint,
    resolve_batch_size,
)
from python.hardware.recommender import resolve_batch_size as recommender_resolve_batch_size
from scripts.diagnose_memory import run_memory_diagnostic
from scripts.soak_test_runner import SoakTestOrchestrator


def _make_dummy_hardware(
    ram_gb: float = 16.0,
    cuda: bool = False,
    driver_version: str | None = None,
    vram_mb: float = 8000.0,
) -> HardwareInfo:
    return HardwareInfo(
        os_name="Windows",
        os_release="11",
        os_arch="AMD64",
        python_version="3.12.10",
        pytorch_version="2.6.0",
        cuda_available=cuda,
        cuda_runtime_version="12.6" if cuda else None,
        cuda_driver_version=driver_version,
        gpu_count=1 if cuda else 0,
        gpu_name="NVIDIA GeForce RTX 4070" if cuda else "None",
        gpu_compute_capability=(8, 9) if cuda else None,
        gpu_total_vram_mb=vram_mb if cuda else 0.0,
        gpu_free_vram_mb=vram_mb if cuda else 0.0,
        cpu_physical_cores=8,
        cpu_logical_threads=16,
        system_total_ram_gb=ram_gb,
        system_available_ram_gb=ram_gb * 0.7,
        native_cpp_available=True,
        native_cpp_version="0.1.0-phase1",
    )


# ─────────────────────────────────────────────────────────────────────────────
# ZC-291: Thread-scaling calibration try...finally restores torch threads
# ─────────────────────────────────────────────────────────────────────────────


def test_zc291_calibration_restores_threads_on_exception():
    """Verify torch.set_num_threads is restored via finally even when calibration raises."""
    orig_threads = torch.get_num_threads()
    test_orig = 3
    torch.set_num_threads(test_orig)

    def failing_mm(a, b):
        raise RuntimeError("simulated error during CPU thread scaling calibration")

    try:
        with patch("torch.mm", side_effect=failing_mm):
            report = run_calibration(budget_sec=5.0)

        assert torch.get_num_threads() == test_orig, (
            f"Expected torch.get_num_threads() to be restored to {test_orig}, "
            f"but got {torch.get_num_threads()}"
        )
        assert any("CPU thread scaling check error" in w for w in report.warnings), (
            "Expected warning logged for CPU thread scaling error"
        )
    finally:
        torch.set_num_threads(orig_threads)


# ─────────────────────────────────────────────────────────────────────────────
# ZC-292: 16GB RAM threshold supports BIOS-reserved memory (>= 14.5 GB)
# ─────────────────────────────────────────────────────────────────────────────


def test_zc292_16gb_ram_threshold_bios_reserved():
    """Verify systems with 16GB physical RAM (reporting e.g. 15.7 GB) qualify for 16GB tier."""
    hw_16gb_bios = _make_dummy_hardware(ram_gb=15.7, cuda=True)
    assert hw_16gb_bios.is_16gb_ram_tier is True, (
        "15.7 GB system should qualify for 16GB RAM tier"
    )

    with patch("python.hardware.profile.run_calibration", return_value=CalibrationReport(duration_sec=0.1)):
        prof_16gb_bios = calibrate_and_create_profile(hw_16gb_bios, force=True)
        assert prof_16gb_bios.workloads["selfplay"]["concurrency"] == 24, (
            f"Expected concurrency 24 on 15.7GB RAM machine, got {prof_16gb_bios.workloads['selfplay']['concurrency']}"
        )

        hw_8gb = _make_dummy_hardware(ram_gb=8.0, cuda=True)
        assert hw_8gb.is_16gb_ram_tier is False
        prof_8gb = calibrate_and_create_profile(hw_8gb, force=True)
        assert prof_8gb.workloads["selfplay"]["concurrency"] == 16, (
            f"Expected concurrency 16 on 8.0GB RAM machine, got {prof_8gb.workloads['selfplay']['concurrency']}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# ZC-293: Hardware profile fingerprint includes GPU driver version
# ─────────────────────────────────────────────────────────────────────────────


def test_zc293_profile_fingerprint_includes_cuda_driver():
    """Verify hardware profile fingerprint differentiates between GPU driver versions when CUDA is enabled."""
    hw_gpu_v1 = _make_dummy_hardware(cuda=True, driver_version="550.54")
    hw_gpu_v2 = _make_dummy_hardware(cuda=True, driver_version="560.35")
    hw_gpu_none = _make_dummy_hardware(cuda=True, driver_version=None)

    fp_v1 = compute_hardware_fingerprint(hw_gpu_v1)
    fp_v2 = compute_hardware_fingerprint(hw_gpu_v2)
    fp_none = compute_hardware_fingerprint(hw_gpu_none)

    assert fp_v1 != fp_v2, "Profile fingerprint must differ when GPU driver version changes"
    assert fp_v1 != fp_none

    # On CPU-only, driver version should not diverge the fingerprint
    hw_cpu_v1 = _make_dummy_hardware(cuda=False, driver_version="550.54")
    hw_cpu_v2 = _make_dummy_hardware(cuda=False, driver_version="560.35")
    assert compute_hardware_fingerprint(hw_cpu_v1) == compute_hardware_fingerprint(hw_cpu_v2)


def test_zc293_query_nvidia_smi_parses_driver_version():
    """Verify _query_nvidia_smi queries and parses driver_version column."""
    with patch("subprocess.check_output") as mock_sub:
        mock_sub.side_effect = [
            "15.5, 52, 560.35\n",  # query-gpu
            "Clocks Event Reasons\n  Active : Idle\n",  # performance
        ]
        res = _query_nvidia_smi()
        assert res["driver_version"] == "560.35"
        assert res["power_w"] == 15.5
        assert res["temp_c"] == 52.0


# ─────────────────────────────────────────────────────────────────────────────
# ZC-294: resolve_batch_size logs rationale explaining selected size
# ─────────────────────────────────────────────────────────────────────────────


def test_zc294_resolve_batch_size_logs_rationale(caplog):
    """Verify resolve_batch_size logs rationale for selected batch size and device."""
    assert recommender_resolve_batch_size is resolve_batch_size

    with caplog.at_level(logging.INFO, logger="python.hardware.profile"):
        # 1. CPU auto resolution
        caplog.clear()
        bs_cpu = resolve_batch_size("auto", workload="uci", device="cpu")
        assert bs_cpu == 4
        assert any("rationale" in record.message.lower() and "cpu" in record.message.lower() for record in caplog.records)

        # 2. Explicit integer
        caplog.clear()
        bs_explicit = resolve_batch_size(32, workload="selfplay", device="cuda")
        assert bs_explicit == 32
        assert any("32" in record.message and "user-specified" in record.message for record in caplog.records)

        # 3. Autotuned from profile
        caplog.clear()
        with patch("python.hardware.profile.detect_hardware", return_value=_make_dummy_hardware(cuda=True)):
            bs_auto = resolve_batch_size("auto", workload="uci")
            assert bs_auto in (4, 16, 24, 32, 64, 128, 256)
            assert any("rationale" in record.message.lower() for record in caplog.records)


# ─────────────────────────────────────────────────────────────────────────────
# ZC-295: diagnose_memory watchdog threshold configurable and hook invoked
# ─────────────────────────────────────────────────────────────────────────────


def test_zc295_diagnose_memory_watchdog_and_hook(tmp_path):
    """Verify diagnose_memory watchdog threshold is configurable and callback hook executes on trigger."""
    watchdog_callback = MagicMock()
    mock_proc = MagicMock()
    mock_proc.memory_info.return_value.rss = 4500.0 * 1024 * 1024  # 4500 MB
    mock_proc.memory_full_info.return_value.uss = 4000.0 * 1024 * 1024
    mock_proc.memory_full_info.return_value.private = 4000.0 * 1024 * 1024

    mock_vm = MagicMock()
    mock_vm.available = 8000.0 * 1024 * 1024

    with (
        patch("scripts.diagnose_memory.psutil.Process", return_value=mock_proc),
        patch("scripts.diagnose_memory.psutil.virtual_memory", return_value=mock_vm),
        patch("scripts.diagnose_memory.ReplayBuffer") as mock_buf_cls,
        patch("scripts.diagnose_memory.InferenceServer"),
        patch("scripts.diagnose_memory.DirectInferenceClient"),
        patch("scripts.diagnose_memory.SelfPlayWorker"),
    ):
        mock_buf = MagicMock()
        mock_buf_cls.return_value = mock_buf

        res = run_memory_diagnostic(
            concurrency=2,
            duration_sec=2.0,
            sample_interval_sec=1.0,
            output_dir=tmp_path / "diag",
            watchdog_threshold_mb=4000.0,  # 4500 MB exceeds 4000 MB ceiling
            watchdog_hook=watchdog_callback,
        )

        assert res["watchdog_fired"] is not None
        assert "4500.0 MB" in res["watchdog_fired"]
        assert watchdog_callback.called
        assert "4000.0" in watchdog_callback.call_args[0][0]
        assert mock_buf.close.called, "Buffer should be closed cleanly in finally block"


# ─────────────────────────────────────────────────────────────────────────────
# ZC-299: SoakTestOrchestrator teardown closes replay buffer
# ─────────────────────────────────────────────────────────────────────────────


def test_zc299_soak_test_runner_teardown_closes_buffer(tmp_path):
    """Verify SoakTestOrchestrator.stop and teardown explicitly close replay buffer mmap files."""
    with (
        patch("scripts.soak_test_runner.ReplayBuffer") as mock_buf_cls,
        patch("scripts.soak_test_runner.InferenceServer"),
        patch("scripts.soak_test_runner.DirectInferenceClient"),
        patch("scripts.soak_test_runner.SelfPlayWorker"),
        patch("scripts.soak_test_runner.ChessNet"),
        patch("scripts.soak_test_runner.RLTrainer") as mock_trainer_cls,
        patch("scripts.soak_test_runner.MetricsTracker"),
    ):
        mock_buf = MagicMock()
        mock_buf_cls.return_value = mock_buf
        mock_trainer = MagicMock()
        mock_trainer.step_num = 0
        mock_trainer_cls.return_value = mock_trainer

        orch = SoakTestOrchestrator(
            max_hours=0.01,
            log_interval_sec=1.0,
            num_concurrent_games=2,
            log_dir=tmp_path / "logs",
            checkpoint_dir=tmp_path / "ckpts",
        )

        # Call teardown
        orch.teardown(cleanup_buffer_dir=False)
        assert mock_buf.close.called, "ReplayBuffer.close() must be called during orchestrator teardown"


# ─────────────────────────────────────────────────────────────────────────────
# ZC-300: Tests assert behavior rather than implementation inspect.getsource
# ─────────────────────────────────────────────────────────────────────────────


def test_zc300_performance_hardware_remediation_no_inspect_getsource():
    """Verify tests/test_performance_hardware_remediation.py does not use inspect.getsource."""
    path = Path("tests/test_performance_hardware_remediation.py")
    assert path.is_file()
    content = path.read_text(encoding="utf-8")
    assert "inspect.getsource" not in content, (
        "inspect.getsource assertions should be replaced with functional behavioral tests"
    )


# ─────────────────────────────────────────────────────────────────────────────
# ZC-301: Native extension packaged solely in canonical location without duplication
# ─────────────────────────────────────────────────────────────────────────────


def test_zc301_build_wheel_no_duplicate_native_extension(tmp_path, monkeypatch):
    """ZC-301: the REAL build_wheel.main() packages the native extension in the
    canonical location only — inject_root_extension is NOT called by default and
    IS called exactly when --inject-root is passed. Only the packaging side
    effects (native/data staging, wheel assembly, injection) are spied; the real
    argparse parser and the wiring decision in scripts/build_wheel.py run."""
    import scripts.build_wheel as bw

    built: list[Path] = []
    injected: list[Path] = []
    staged: list[str] = []
    wheel_path = tmp_path / "fake_wheel.whl"
    wheel_path.write_bytes(b"wheel-bytes")  # main() prints sha256(wheel) afterwards

    real_inject = bw.inject_root_extension  # read docstring before spying
    monkeypatch.setattr(bw, "stage_native", lambda: staged.append("native"))
    monkeypatch.setattr(bw, "stage_data", lambda: staged.append("data"))
    monkeypatch.setattr(bw, "build_wheel", lambda out_dir: built.append(Path(out_dir)) or wheel_path)
    monkeypatch.setattr(bw, "inject_root_extension", lambda wheel: injected.append(Path(wheel)))

    # Default invocation: no duplicate injection of the native extension.
    assert bw.main([]) == 0
    assert staged == ["native", "data"]
    assert len(built) == 1
    assert injected == []

    # Explicit opt-in still wires the (deprecated) injection.
    assert bw.main(["--inject-root"]) == 0
    assert injected == [wheel_path]

    # Secondary docs pin: the injection helper documents the deprecation.
    doc = inspect.getdoc(real_inject)
    assert doc is not None
    assert "ZC-301" in doc


# ─────────────────────────────────────────────────────────────────────────────
# NEW-BUG (audit 2026-11-28 w7): soak sink admission guard + honest summary
# ─────────────────────────────────────────────────────────────────────────────


def _build_soak_orchestrator(tmp_path, mock_buf, mock_trainer):
    """Construct a SoakTestOrchestrator with all heavy deps patched (ZC-299
    pattern) and return it together with the worker-class mock."""
    from python.selfplay.worker import SelfPlayWorker as RealSelfPlayWorker

    with (
        patch("scripts.soak_test_runner.ReplayBuffer", return_value=mock_buf),
        patch("scripts.soak_test_runner.InferenceServer"),
        patch("scripts.soak_test_runner.DirectInferenceClient"),
        patch("scripts.soak_test_runner.SelfPlayWorker") as mock_worker_cls,
        patch("scripts.soak_test_runner.ChessNet"),
        patch("scripts.soak_test_runner.RLTrainer", return_value=mock_trainer),
        patch("scripts.soak_test_runner.MetricsTracker"),
    ):
        # The sink closure must use the REAL admission guard even though the
        # worker class itself is patched out of the test.
        mock_worker_cls.accepts_for_sink = staticmethod(RealSelfPlayWorker.accepts_for_sink)
        orch = SoakTestOrchestrator(
            max_hours=0.01,
            log_interval_sec=1.0,
            num_concurrent_games=2,
            log_dir=tmp_path / "logs",
            checkpoint_dir=tmp_path / "ckpts",
        )
    return orch, mock_worker_cls


def _make_game_summary(**overrides):
    from python.selfplay.worker import GameSummary

    payload = dict(
        game_id=1,
        length_plies=42,
        result="1/2-1/2",
        resigned=False,
        resigned_side_white=None,
        would_have_resigned=False,
        is_false_resign=False,
        duration_sec=1.0,
        total_simulations=100,
        model_version=0,
        aborted=False,
    )
    payload.update(overrides)
    return GameSummary(**payload)


def test_soak_sink_refuses_aborted_game(tmp_path):
    """NEW-BUG (audit 2026-11-28 w7-4): the soak sink must apply the SR-01
    admission guard — an aborted game (shutdown mid-game) must never be
    inserted as experience."""
    mock_buf = MagicMock()
    mock_buf.__len__.return_value = 300
    mock_buf.total_added = 100_000
    mock_trainer = MagicMock()
    mock_trainer.batch_size = 256
    mock_trainer.step_num = 0
    orch, mock_worker_cls = _build_soak_orchestrator(tmp_path, mock_buf, mock_trainer)

    sink = mock_worker_cls.call_args.kwargs["position_sink"]
    positions = [MagicMock()]

    # Aborted game: refused, nothing inserted.
    sink(positions, _make_game_summary(aborted=True))
    mock_buf.add_positions.assert_not_called()
    assert orch.aborted_games_seen == 1

    # Completed game: accepted exactly once.
    sink(positions, _make_game_summary(aborted=False))
    assert mock_buf.add_positions.call_count == 1


def test_soak_run_reports_interrupted_and_failed_honestly(tmp_path, monkeypatch):
    """NEW-BUG (audit 2026-11-28 w7-5): run() must not print SUCCESS from the
    finally block unconditionally — Ctrl+C reports INTERRUPTED and an error
    reports FAILED before propagating."""
    emitted: list[str] = []
    monkeypatch.setattr("scripts.soak_test_runner.emit_report", lambda text: emitted.append(text))

    # 1. Keyboard interrupt during the soak loop -> INTERRUPTED, no raise.
    mock_buf = MagicMock()
    mock_buf.__len__.return_value = 300
    mock_buf.total_added = 100_000
    mock_trainer = MagicMock()
    mock_trainer.batch_size = 256
    mock_trainer.step_num = 0
    mock_trainer.train_step.side_effect = KeyboardInterrupt
    orch, _ = _build_soak_orchestrator(tmp_path, mock_buf, mock_trainer)
    orch.run()
    assert any("STATUS: INTERRUPTED" in e for e in emitted), emitted[-5:]
    assert not any("STATUS: SUCCESS" in e for e in emitted)

    # 2. Unexpected failure during the soak loop -> FAILED, then re-raise.
    emitted.clear()
    mock_buf2 = MagicMock()
    mock_buf2.__len__.return_value = 300
    mock_buf2.total_added = 100_000
    mock_trainer2 = MagicMock()
    mock_trainer2.batch_size = 256
    mock_trainer2.step_num = 0
    mock_trainer2.train_step.side_effect = RuntimeError("boom")
    orch2, _ = _build_soak_orchestrator(tmp_path, mock_buf2, mock_trainer2)
    with pytest.raises(RuntimeError, match="boom"):
        orch2.run()
    assert any("STATUS: FAILED" in e for e in emitted), emitted[-5:]
    assert not any("STATUS: SUCCESS" in e for e in emitted)
