"""Tests for WP-H16-HARNESS remediation (ZC-146 through ZC-154)."""

import inspect
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.verify_parity as vp
import scripts.ab_bench as ab
import scripts.bench_dispatcher_ceiling as bdc
import scripts.bench_selfplay as bsp
import scripts.benchmark_batch_sweep as bbs
import scripts.benchmark_concurrency_sweep as bcs
import scripts.benchmark_verification as bv
import scripts.profile_real_pacing as prp
import scripts.profile_trace as pt
from python.model.chess_net import ChessNet


def test_zc146_verify_perft_canonical_fallback(tmp_path, monkeypatch):
    """ZC-146: verify_perft validates against canonical tables without requiring ephemeral snapshot."""
    empty_dir = tmp_path / "nonexistent_before"
    monkeypatch.setattr(vp, "BEFORE_DIR", empty_dir)
    monkeypatch.setattr(vp, "AFTER_DIR", tmp_path / "after")

    ok, msg = vp.verify_perft()
    assert ok is True
    assert "identical" in msg.lower() or "reference" in msg.lower()


def test_zc147_serial_eval_no_fen_serialization():
    """ZC-147: serial_eval in batch sweep and verification scripts must not call get_fen()."""
    # Check source code of serial_eval in benchmark_batch_sweep
    bbs_src = inspect.getsource(bbs.benchmark_mcts_search_sweep)
    assert "game.get_fen()" not in bbs_src, "benchmark_batch_sweep.py must not serialize FEN in serial_eval"

    # Check source code in benchmark_verification
    bv_src = inspect.getsource(bv.benchmark_equal_simulations)
    assert "game.get_fen()" not in bv_src, "benchmark_verification.py must not serialize FEN in serial_eval"


def test_zc148_warmup_phase_counters_reset():
    """ZC-148: bench_selfplay resets telemetry counters at warmup->counted transition."""
    src = inspect.getsource(bsp.BenchmarkRunner.run_trial)
    assert "agg.flush_timeout_count = 0" in src
    assert "agg.flush_capacity_count = 0" in src
    assert "agg.total_gil_eval_sec = 0.0" in src
    assert "meas_start = counted_start" in src or "time.time() - counted_start" in src


def test_zc149_dispatcher_ceiling_individual_turnaround():
    """ZC-149: bench_dispatcher_ceiling measures individual request turnaround latency."""
    src = inspect.getsource(bdc.StubGameWorker.run)
    assert "burst_latency_ms / k" not in src, "Must not divide burst latency by k"
    assert "self.latencies_ms.append((t_done - t0) * 1000.0)" in src


def test_zc150_profile_real_pacing_cuda_synchronize():
    """ZC-150: profile_real_pacing synchronizes CUDA streams before and after train_step."""
    src = inspect.getsource(prp.run_paced_combined)
    assert "torch.cuda.synchronize()" in src


def test_zc151_profile_trace_thread_aware():
    """ZC-151: ThreadAwareProfiler in profile_trace instruments worker threads."""
    prof = pt.ThreadAwareProfiler()
    prof.start()

    executed = []

    def background_worker():
        for i in range(100):
            executed.append(i * 2)

    t = threading.Thread(target=background_worker)
    t.start()
    t.join()
    prof.stop()

    report = prof.format_report(20)
    assert "background_worker" in report or len(prof.stats) > 0


def test_zc152_search_scaling_actual_searches():
    """ZC-152: benchmark_equal_time executes actual searches bounded by deadlines."""
    src = inspect.getsource(bv.benchmark_equal_time)
    assert "abort_ser" in src or "abort_bat" in src or "time.perf_counter() >= deadline" in src
    assert "int(ser_rate * budget)" not in src, "Must not linearly extrapolate from 100-sim probe"


def test_zc153_ab_bench_no_unsupported_flush_slack():
    """ZC-153: ab_bench CHANGES list must not contain unsupported --flush-slack."""
    for name, a_args, b_args in ab.CHANGES:
        assert "flush-slack" not in a_args
        assert "flush-slack" not in b_args


def test_zc154_cpu_fallback_loads_model_weights():
    """ZC-154: benchmark_cpu_fallback loads state dict from evaluated model."""
    src = inspect.getsource(bcs.benchmark_cpu_fallback)
    assert "cpu_model.load_state_dict(model.state_dict())" in src
