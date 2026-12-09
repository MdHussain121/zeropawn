"""Regression tests for WP-M13 remediation:
- ZC-238: Arrow Lake and asymmetric VM cores misclassified by hybrid CPU check
- ZC-239: Race condition in AdaptiveBatchScheduler causes ZeroDivisionError
- ZC-240: Recommender bases batch size on available free VRAM rather than only total VRAM
- ZC-241: OOM in calibration discards all measurements and leaks model
- ZC-245: buffer.close() not called before shutil.rmtree in scripts/profile_real_pacing.py
- ZC-246: MetricsTracker initialized without server, logging fill rate 0.0 permanently
- ZC-247: Soak test runner ignores saved checkpoints without --resume support
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from unittest import mock

import pytest
import torch

from python.hardware.calibration import (
    AdaptiveBatchScheduler,
    CalibrationReport,
    run_calibration,
)
from python.hardware.detector import (
    HardwareInfo,
    _detect_cpu_topology,
    _detect_linux_core_efficiency,
    _parse_cpulist_count,
)
from python.hardware.recommender import (
    RecommendedConfig,
    recommend_configuration,
)


# ─────────────────────────────────────────────────────────────────────────────
# ZC-238: Arrow Lake and Asymmetric VM Cores CPU Topology Detection
# ─────────────────────────────────────────────────────────────────────────────


def test_zc238_parse_cpulist_count():
    """Verify Linux cpulist parser correctly counts individual and ranged CPU indices."""
    assert _parse_cpulist_count("0-7") == 8
    assert _parse_cpulist_count("0-3,8-11") == 8
    assert _parse_cpulist_count("0,2,4,6") == 4
    assert _parse_cpulist_count("0-7,16-23") == 16
    assert _parse_cpulist_count("") == 0


def test_zc238_arrow_lake_hybrid_detection_windows():
    """Verify Intel Arrow Lake (no Hyper-Threading on P-cores, physical == logical)

    is correctly recognized as hybrid on Windows via Win32 core efficiency.
    """
    # Arrow Lake: 8 P-cores (no SMT) + 16 E-cores (no SMT) = 24 physical, 24 logical
    with (
        mock.patch("python.hardware.detector.psutil.cpu_count") as mock_cpu_count,
        mock.patch(
            "python.hardware.detector._detect_windows_core_efficiency",
            return_value=(8, 16),
        ),
    ):
        mock_cpu_count.side_effect = lambda logical: 24 if logical else 24
        phys, logi, is_hybrid, p_cores, e_cores = _detect_cpu_topology()

        assert phys == 24
        assert logi == 24
        assert is_hybrid is True
        assert p_cores == 8
        assert e_cores == 16


def test_zc238_arrow_lake_hybrid_detection_linux():
    """Verify Intel Arrow Lake is correctly recognized as hybrid on Linux sysfs topology."""
    with (
        mock.patch("python.hardware.detector.psutil.cpu_count") as mock_cpu_count,
        mock.patch(
            "python.hardware.detector._detect_windows_core_efficiency",
            return_value=None,
        ),
        mock.patch(
            "python.hardware.detector._detect_linux_core_efficiency",
            return_value=(8, 16),
        ),
    ):
        mock_cpu_count.side_effect = lambda logical: 24 if logical else 24
        phys, logi, is_hybrid, p_cores, e_cores = _detect_cpu_topology()

        assert is_hybrid is True
        assert p_cores == 8
        assert e_cores == 16


def test_zc238_asymmetric_vm_cores_rejected():
    """Verify asymmetric VM cores (e.g. 3 physical, 5 logical in a KVM/QEMU VM)

    are NOT falsely classified as Intel hybrid architecture.
    """
    with (
        mock.patch("python.hardware.detector.psutil.cpu_count") as mock_cpu_count,
        mock.patch(
            "python.hardware.detector._detect_windows_core_efficiency",
            return_value=None,
        ),
        mock.patch(
            "python.hardware.detector._detect_linux_core_efficiency",
            return_value=None,
        ),
        mock.patch(
            "python.hardware.detector.platform.processor",
            return_value="QEMU Virtual CPU version 2.5+",
        ),
    ):
        mock_cpu_count.side_effect = lambda logical: 5 if logical else 3
        phys, logi, is_hybrid, p_cores, e_cores = _detect_cpu_topology()

        assert phys == 3
        assert logi == 5
        assert is_hybrid is False
        assert p_cores is None
        assert e_cores is None


def test_zc238_linux_hypervisor_flag_rejects_asymmetric_cores(tmp_path):
    """Verify Linux /proc/cpuinfo with hypervisor flag returns None (not hybrid)."""
    fake_cpuinfo = tmp_path / "cpuinfo"
    fake_cpuinfo.write_text(
        "processor\t: 0\n"
        "vendor_id\t: GenuineIntel\n"
        "model name\t: Common KVM processor\n"
        "flags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss syscall nx lm hypervisor\n",
        encoding="utf-8",
    )
    with (
        mock.patch("python.hardware.detector.platform.system", return_value="Linux"),
        mock.patch("python.hardware.detector.Path") as mock_path_cls,
    ):
        def path_side_effect(p):
            if str(p) == "/proc/cpuinfo":
                return fake_cpuinfo
            return Path(p)

        mock_path_cls.side_effect = path_side_effect
        result = _detect_linux_core_efficiency()
        assert result is None


# ─────────────────────────────────────────────────────────────────────────────
# ZC-239: AdaptiveBatchScheduler Thread Safety & ZeroDivisionError Prevention
# ─────────────────────────────────────────────────────────────────────────────


def test_zc239_adaptive_batch_scheduler_zero_batches_clamp():
    """Verify _adapt handles window_batches == 0 without ZeroDivisionError."""
    sched = AdaptiveBatchScheduler(
        min_batch_size=4,
        max_batch_size=64,
        adjustment_interval_sec=0.01,
    )
    sched.window_batches = 0
    sched.window_requests = 0
    # Direct adaptation call should return safely
    sched._adapt(time.perf_counter())
    assert sched.current_batch_size >= 4


def test_zc239_adaptive_batch_scheduler_concurrent_threads():
    """Verify concurrent record_batch and get_state calls from multiple threads

    never trigger ZeroDivisionError or state corruptions under race conditions.
    """
    sched = AdaptiveBatchScheduler(
        min_batch_size=4,
        max_batch_size=64,
        adjustment_interval_sec=0.001,  # Force rapid adjustments
    )

    errors = []

    def worker(tid: int):
        try:
            for i in range(100):
                bs = 4 + (i % 32)
                lat = 0.005 + (0.001 * (tid % 5))
                sched.record_batch(batch_size=bs, latency_sec=lat)
                if i % 10 == 0:
                    state = sched.get_state()
                    assert "current_batch_size" in state
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent execution produced errors: {errors}"
    final_state = sched.get_state()
    assert final_state["current_batch_size"] >= 4
    assert final_state["current_batch_size"] <= 64


# ─────────────────────────────────────────────────────────────────────────────
# ZC-240: Recommender Sizing Batch Based on Free VRAM Rather than Total VRAM
# ─────────────────────────────────────────────────────────────────────────────


def test_zc240_recommender_bases_batch_on_free_vram():
    """Verify recommender constrains batch size on high-total-VRAM card with low free VRAM."""
    # 16 GB total GPU, but only 2 GB free (e.g. desktop/LLM running concurrently)
    hw = HardwareInfo(
        os_name="Windows",
        os_release="11",
        os_arch="AMD64",
        python_version="3.12.0",
        pytorch_version="2.6.0+cu126",
        cuda_available=True,
        cuda_runtime_version="12.6",
        gpu_count=1,
        gpu_name="NVIDIA RTX 4080",
        gpu_compute_capability=(8, 9),
        gpu_total_vram_mb=16384.0,
        gpu_free_vram_mb=2048.0,
        cpu_physical_cores=12,
        cpu_logical_threads=24,
        cpu_is_hybrid=False,
        system_total_ram_gb=32.0,
        system_available_ram_gb=16.0,
    )

    with mock.patch("torch.cuda.is_available", return_value=False):
        # Falls back to hw.gpu_free_vram_mb
        rec = recommend_configuration(hw)
        assert rec.inference_max_batch_size == 64
        assert "Constrained available VRAM" in rec.rationale["inference_max_batch_size"]


def test_zc240_recommender_live_mem_get_info_query():
    """Verify live torch.cuda.mem_get_info() query correctly informs recommendation."""
    hw = HardwareInfo(
        os_name="Linux",
        os_release="6.8.0",
        os_arch="x86_64",
        python_version="3.12.0",
        pytorch_version="2.6.0+cu126",
        cuda_available=True,
        cuda_runtime_version="12.6",
        gpu_count=1,
        gpu_name="NVIDIA RTX 4090",
        gpu_compute_capability=(8, 9),
        gpu_total_vram_mb=24576.0,
        gpu_free_vram_mb=20000.0,
        cpu_physical_cores=16,
        cpu_logical_threads=32,
        cpu_is_hybrid=False,
        system_total_ram_gb=64.0,
        system_available_ram_gb=32.0,
    )

    # When live free VRAM reports 3 GB free out of 24 GB:
    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.device_count", return_value=1),
        mock.patch(
            "torch.cuda.mem_get_info",
            return_value=(int(3000 * 1024 * 1024), int(24576 * 1024 * 1024)),
        ),
    ):
        rec = recommend_configuration(hw)
        assert rec.inference_max_batch_size == 64
        assert "3000 MB free" in rec.rationale["inference_max_batch_size"]

    # When live free VRAM reports 16 GB free:
    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.device_count", return_value=1),
        mock.patch(
            "torch.cuda.mem_get_info",
            return_value=(int(16000 * 1024 * 1024), int(24576 * 1024 * 1024)),
        ),
    ):
        rec = recommend_configuration(hw)
        assert rec.inference_max_batch_size == 256
        assert "16000 MB free" in rec.rationale["inference_max_batch_size"]


# ─────────────────────────────────────────────────────────────────────────────
# ZC-241: OOM in Calibration Retains Valid Prior Measurements & Releases Model
# ─────────────────────────────────────────────────────────────────────────────


def test_zc241_calibration_oom_preserves_prior_measurements():
    """Verify OOM during batch calibration preserves valid measurements from smaller batches

    and reliably cleans up GPU resources via try...finally with empty_cache().
    """
    empty_cache_called = []

    def mock_empty_cache():
        empty_cache_called.append(True)

    # We mock a dummy model whose forward pass works on batch 32, but OOMs on batch 64
    class MockChessNet:
        def __init__(self, *args, **kwargs):
            pass

        def cpu(self):
            return self

        def cuda(self):
            return self

        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

        def __call__(self, x):
            if x.shape[0] >= 64:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory in calibration test")
            return torch.zeros((x.shape[0], 1))

    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.empty_cache", side_effect=mock_empty_cache),
        mock.patch("torch.cuda.synchronize", return_value=None),
        mock.patch("torch.cuda.max_memory_allocated", return_value=512 * 1024 * 1024),
        mock.patch("python.hardware.calibration.ChessNet", MockChessNet),
    ):
        report = run_calibration(
            budget_sec=5.0,
            test_batch_sizes=(32, 64, 128),
        )

        assert isinstance(report, CalibrationReport)
        # Batch 32 succeeded and its latency was retained
        assert 32 in report.gpu_infer_latency_ms
        assert report.gpu_infer_latency_ms[32] > 0.0
        # Batches 64 and 128 were interrupted by OOM
        assert 64 not in report.gpu_infer_latency_ms
        assert 128 not in report.gpu_infer_latency_ms

        # Warnings recorded the OOM gracefully
        assert any("CUDA OOM on batch size 64" in w for w in report.warnings)

        # torch.cuda.empty_cache() was called in finally
        assert len(empty_cache_called) >= 1


# ─────────────────────────────────────────────────────────────────────────────
# ZC-245: buffer.close() Called Before shutil.rmtree
# ─────────────────────────────────────────────────────────────────────────────


def test_zc245_buffer_close_called_before_rmtree(tmp_path, monkeypatch):
    """Verify run_paced_combined calls buffer.close() strictly before shutil.rmtree."""
    import shutil
    from scripts import profile_real_pacing

    monkeypatch.chdir(tmp_path)
    events: list[str] = []
    real_rmtree = shutil.rmtree

    class _FakeBuffer:
        total_added = 0
        size = 0

        def close(self):
            assert (tmp_path / "data" / "tmp_paced_buf").exists()
            events.append("close")

    fake_buffer = _FakeBuffer()

    def spy_rmtree(path, *args, **kwargs):
        events.append("rmtree")
        return real_rmtree(path, *args, **kwargs)

    fake_server = mock.MagicMock()
    fake_server.get_window_stats.return_value = (1.0, 1.0, 0.5)
    fake_worker = mock.MagicMock()
    fake_worker.live_simulations = 0

    with (
        mock.patch.object(profile_real_pacing, "InferenceServer", return_value=fake_server),
        mock.patch.object(profile_real_pacing, "DirectInferenceClient"),
        mock.patch.object(profile_real_pacing, "ReplayBuffer", return_value=fake_buffer),
        mock.patch.object(profile_real_pacing, "SelfPlayWorker", return_value=fake_worker),
        mock.patch.object(profile_real_pacing, "ChessNet"),
        mock.patch.object(profile_real_pacing, "RLTrainer"),
        mock.patch.object(profile_real_pacing, "seed_replay_buffer"),
        mock.patch.object(shutil, "rmtree", side_effect=spy_rmtree),
    ):
        profile_real_pacing.run_paced_combined(concurrency=1, duration_sec=0.0)

    assert events == ["close", "rmtree"]


# ─────────────────────────────────────────────────────────────────────────────
# ZC-246: MetricsTracker Passed inference_server in SoakTestOrchestrator
# ─────────────────────────────────────────────────────────────────────────────


def test_zc246_metrics_tracker_passed_inference_server(tmp_path):
    """Verify SoakTestOrchestrator wires self.server into the real MetricsTracker."""
    from scripts.soak_test_runner import SoakTestOrchestrator

    ckpt_dir = tmp_path / "checkpoints_soak"
    ckpt_dir.mkdir(parents=True)
    log_dir = tmp_path / "runs_soak"
    log_dir.mkdir(parents=True)

    with (
        mock.patch("scripts.soak_test_runner.ReplayBuffer"),
        mock.patch("scripts.soak_test_runner.InferenceServer") as mock_server_cls,
        mock.patch("scripts.soak_test_runner.DirectInferenceClient"),
        mock.patch("scripts.soak_test_runner.SelfPlayWorker"),
        mock.patch("scripts.soak_test_runner.ChessNet"),
        mock.patch("scripts.soak_test_runner.RLTrainer"),
    ):
        orch = SoakTestOrchestrator(
            checkpoint_dir=str(ckpt_dir),
            log_dir=str(log_dir),
            resume=False,
        )
        assert orch.metrics_tracker.inference_server is mock_server_cls.return_value
        assert orch.metrics_tracker.inference_server is orch.server


# ─────────────────────────────────────────────────────────────────────────────
# ZC-247: Soak Test Runner Checkpoint Resume Auto-Discovery & Explicit Flag
# ─────────────────────────────────────────────────────────────────────────────


def test_zc247_soak_orchestrator_auto_discovers_checkpoint(tmp_path):
    """Verify SoakTestOrchestrator auto-discovers newest checkpoint when resume=True."""
    from scripts.soak_test_runner import SoakTestOrchestrator

    ckpt_dir = tmp_path / "checkpoints_soak"
    ckpt_dir.mkdir(parents=True)
    log_dir = tmp_path / "runs_soak"
    log_dir.mkdir(parents=True)

    # Create dummy checkpoints with staggered timestamps
    now = time.time()
    ckpt1 = ckpt_dir / "soak_checkpoint_step_100.pt"
    ckpt1.write_bytes(b"ckpt1")
    os.utime(ckpt1, (now - 100, now - 100))

    ckpt2 = ckpt_dir / "soak_checkpoint_step_500.pt"
    ckpt2.write_bytes(b"ckpt2")
    os.utime(ckpt2, (now, now))

    # Test auto-discovery helper
    with (
        mock.patch("scripts.soak_test_runner.ReplayBuffer"),
        mock.patch("scripts.soak_test_runner.InferenceServer"),
        mock.patch("scripts.soak_test_runner.DirectInferenceClient"),
        mock.patch("scripts.soak_test_runner.MetricsTracker"),
        mock.patch("scripts.soak_test_runner.SelfPlayWorker"),
        mock.patch("scripts.soak_test_runner.ChessNet"),
        mock.patch("scripts.soak_test_runner.RLTrainer"),
    ):
        orch = SoakTestOrchestrator(
            checkpoint_dir=str(ckpt_dir),
            log_dir=str(log_dir),
            resume=True,
        )
        assert orch.resumed_checkpoint == ckpt2


def test_zc247_soak_orchestrator_explicit_checkpoint(tmp_path):
    """Verify SoakTestOrchestrator adopts explicit path when resume=<path>."""
    from scripts.soak_test_runner import SoakTestOrchestrator

    ckpt_dir = tmp_path / "checkpoints_soak"
    ckpt_dir.mkdir(parents=True)
    log_dir = tmp_path / "runs_soak"
    log_dir.mkdir(parents=True)

    explicit_ckpt = tmp_path / "custom_model.pt"
    explicit_ckpt.write_bytes(b"custom_model")

    with (
        mock.patch("scripts.soak_test_runner.ReplayBuffer"),
        mock.patch("scripts.soak_test_runner.InferenceServer"),
        mock.patch("scripts.soak_test_runner.DirectInferenceClient"),
        mock.patch("scripts.soak_test_runner.MetricsTracker"),
        mock.patch("scripts.soak_test_runner.SelfPlayWorker"),
        mock.patch("scripts.soak_test_runner.ChessNet"),
        mock.patch("scripts.soak_test_runner.RLTrainer"),
    ):
        orch = SoakTestOrchestrator(
            checkpoint_dir=str(ckpt_dir),
            log_dir=str(log_dir),
            resume=str(explicit_ckpt),
        )
        assert orch.resumed_checkpoint == explicit_ckpt


def test_zc247_soak_orchestrator_no_resume_default(tmp_path):
    """Verify SoakTestOrchestrator uses default checkpoint when resume is not requested."""
    from scripts.soak_test_runner import SoakTestOrchestrator

    ckpt_dir = tmp_path / "checkpoints_soak"
    ckpt_dir.mkdir(parents=True)
    log_dir = tmp_path / "runs_soak"
    log_dir.mkdir(parents=True)

    with (
        mock.patch("scripts.soak_test_runner.ReplayBuffer"),
        mock.patch("scripts.soak_test_runner.InferenceServer"),
        mock.patch("scripts.soak_test_runner.DirectInferenceClient"),
        mock.patch("scripts.soak_test_runner.MetricsTracker"),
        mock.patch("scripts.soak_test_runner.SelfPlayWorker"),
        mock.patch("scripts.soak_test_runner.ChessNet"),
        mock.patch("scripts.soak_test_runner.RLTrainer"),
    ):
        orch = SoakTestOrchestrator(
            checkpoint_dir=str(ckpt_dir),
            log_dir=str(log_dir),
            checkpoint_path="models/checkpoints_scaled/best_model.pt",
            resume=None,
        )
        assert orch.resumed_checkpoint is None
