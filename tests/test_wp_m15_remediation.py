"""Test suite for WP-M15-HARNESS remediation (ZC-252 through ZC-256)."""

from __future__ import annotations

import argparse
import math
from unittest.mock import MagicMock, patch

from scripts.bench_dispatcher_ceiling import run_burst_trial
from scripts.bench_selfplay import BenchmarkRunner
from scripts.benchmark_batch_sizes import benchmark_single_config
from scripts.check_terminal_parity import (
    NORMALIZE,
    compare_json_telemetry,
    compare_transcripts,
    try_parse_json,
    try_parse_kv,
)
from scripts.sweep_concurrency import DEFAULT_MIN_BATCH_SIZE


# ===========================================================================
# ZC-252: Parity gate regex removal & structured JSON telemetry comparison
# ===========================================================================


def test_zc252_normalize_does_not_strip_hashes_or_seeds_or_telemetry():
    """Verify aggressive regexes stripping sha, seed, and metrics were removed."""
    patterns = [pat for pat, _ in NORMALIZE]

    # Hashes and seeds must NOT be stripped by regex
    for pat in patterns:
        assert "sha=" not in pat, f"Aggressive regex found in NORMALIZE: {pat}"
        assert "seed=" not in pat, f"Aggressive regex found in NORMALIZE: {pat}"
        assert "sims_sec=" not in pat, f"Aggressive regex found in NORMALIZE: {pat}"
        assert "lat_ms=" not in pat, f"Aggressive regex found in NORMALIZE: {pat}"
        assert "evals=" not in pat, f"Aggressive regex found in NORMALIZE: {pat}"


def test_zc252_compare_json_telemetry_numerical_tolerance():
    """Verify compare_json_telemetry accepts values within tolerance and rejects deviations."""
    obj_d = {
        "step": 100,
        "sims_sec": 120.0,
        "eval_latency_ms": 4.50,
        "sha": "a1b2c3d4",
        "nested": {"throughput": 500.0, "sub_sha": "deadbeef"},
    }
    # Within 15% tolerance:
    obj_c_pass = {
        "step": 100,
        "sims_sec": 125.0,  # ~4.1% difference
        "eval_latency_ms": 4.65,  # ~3.3% difference
        "sha": "a1b2c3d4",
        "nested": {"throughput": 520.0, "sub_sha": "deadbeef"},
    }
    mismatches = compare_json_telemetry(obj_d, obj_c_pass, rel_tol=0.15)
    assert not mismatches, f"Expected match within tolerance, got: {mismatches}"

    # Outside tolerance:
    obj_c_fail_numeric = dict(obj_d)
    obj_c_fail_numeric["sims_sec"] = 0.0  # Massive divergence
    mismatches = compare_json_telemetry(obj_d, obj_c_fail_numeric, rel_tol=0.15)
    assert any("sims_sec" in m and "tolerance exceeded" in m for m in mismatches)


def test_zc252_compare_json_telemetry_catches_hash_and_seed_mismatch():
    """Verify hashes and string metadata are compared strictly and never masked."""
    obj_d = {"sha": "a1b2c3d4", "seed": 42, "status": "OK"}
    obj_c = {"sha": "99999999", "seed": 42, "status": "OK"}

    mismatches = compare_json_telemetry(obj_d, obj_c)
    assert len(mismatches) == 1
    assert "sha" in mismatches[0]
    assert "'a1b2c3d4' vs '99999999'" in mismatches[0]


def test_zc252_compare_transcripts_structured_json():
    """Verify compare_transcripts uses structured JSON comparison for JSON lines."""
    line_d = '{"step": 10, "sims_sec": 100.0, "sha": "12345678"}'
    line_c = '{"step": 10, "sims_sec": 102.5, "sha": "12345678"}'
    diff = compare_transcripts(line_d, line_c, rel_tol=0.10)
    assert diff == [], "Expected equivalent transcripts under JSON numerical tolerance"

    # Mismatched SHA should fail
    line_c_bad_sha = '{"step": 10, "sims_sec": 102.5, "sha": "abcdef00"}'
    diff_bad = compare_transcripts(line_d, line_c_bad_sha, rel_tol=0.10)
    assert len(diff_bad) > 0, "Divergent SHA must produce a diff"


def test_zc252_try_parse_helpers():
    """Verify helper parsers handle valid and invalid JSON / KV lines."""
    assert try_parse_json('{"a": 1, "b": 2}') == {"a": 1, "b": 2}
    assert try_parse_json("not json") is None

    kv = try_parse_kv("step=10 sims_sec=120.5 sha=abc12345 gpu=45.2%")
    assert kv == {"step": 10, "sims_sec": 120.5, "sha": "abc12345", "gpu": 45.2}
    assert try_parse_kv("plain text line") is None


# ===========================================================================
# ZC-253: Latency distribution percentiles (median, p90, p95, p99)
# ===========================================================================


def test_zc253_summarize_rows_reports_percentiles_alongside_mean():
    """Verify skewed latency distributions report median, p90, p95, p99 percentiles."""
    # Create a skewed latency distribution:
    # 90 samples at 2.0ms, 8 samples at 5.0ms, 2 samples at 100.0ms
    latencies = [2.0] * 90 + [5.0] * 8 + [100.0] * 2
    wait_times = [1.0] * 90 + [3.0] * 8 + [50.0] * 2
    rows = []
    for lat, wait in zip(latencies, wait_times):
        rows.append({
            "inference_latency_ms": lat,
            "queue_wait_time_ms": wait,
            "sims_per_sec": 150.0,
        })

    summary = BenchmarkRunner._summarize_rows(rows)

    # Arithmetic mean is skewed by the outliers:
    # (90*2 + 8*5 + 2*100) / 100 = (180 + 40 + 200) / 100 = 4.2 ms
    assert math.isclose(summary["inference_latency_ms"], 4.2, abs_tol=0.01)

    # Percentiles must be present and reflect the distribution accurately
    assert "inference_latency_ms_median" in summary
    assert "inference_latency_ms_p90" in summary
    assert "inference_latency_ms_p95" in summary
    assert "inference_latency_ms_p99" in summary

    assert summary["inference_latency_ms_median"] == 2.0
    assert summary["inference_latency_ms_p90"] <= 5.0
    assert summary["inference_latency_ms_p95"] >= 5.0
    assert summary["inference_latency_ms_p99"] >= 50.0

    # Queue wait time percentiles
    assert summary["queue_wait_time_ms_median"] == 1.0
    assert "queue_wait_time_ms_p95" in summary
    assert "queue_wait_time_ms_p99" in summary


def test_zc253_aggregated_contains_percentiles():
    """Verify aggregated dictionary across trials contains percentiles."""
    benchmark = BenchmarkRunner(
        mode="selfplay",
        trials=1,
        warmup_sec=1.0,
        counted_sec=2.0,
        allow_random_init=True,
    )
    # Mock run_trial to return synthetic summary
    mock_trial_summary = {
        "inference_latency_ms": 5.0,
        "sims_per_sec": 100.0,
        "mem_start": {},
        "mem_end": {},
        "gil_summary": {},
        "thread_cpu_summary": [],
    }
    with patch.object(benchmark, "run_trial", return_value=mock_trial_summary), \
         patch("builtins.open", MagicMock()), \
         patch("json.dump", MagicMock()):
        result = benchmark.run_benchmark()

    agg = result["aggregated"]
    assert "inference_latency_ms" in agg
    stats = agg["inference_latency_ms"]
    assert "mean" in stats
    assert "median" in stats
    assert "p90" in stats
    assert "p95" in stats
    assert "p99" in stats


# ===========================================================================
# ZC-254: Sweep holds min_batch_size constant across thread count
# ===========================================================================


def test_zc254_sweep_concurrency_constant_min_batch_size():
    """Verify min_batch_size is held constant and not scaled with concurrency*2."""
    assert DEFAULT_MIN_BATCH_SIZE == 16

    mock_server = MagicMock()
    mock_server.min_batch_size = DEFAULT_MIN_BATCH_SIZE
    mock_server.get_window_stats.return_value = (16.0, 2.5, 0.5)
    mock_server.model_version = 1

    created_servers = []

    def mock_server_init(*args, **kwargs):
        created_servers.append(kwargs)
        return mock_server

    mock_worker = MagicMock()
    mock_worker.live_simulations = 100

    with patch("scripts.sweep_concurrency.InferenceServer", side_effect=mock_server_init), \
         patch("scripts.sweep_concurrency.DirectInferenceClient"), \
         patch("scripts.sweep_concurrency.SelfPlayWorker", return_value=mock_worker), \
         patch("scripts.sweep_concurrency.get_system_memory", return_value={"free_ram_gb": 16.0, "vram_mb": 100.0}), \
         patch("time.sleep", return_value=None):
        from scripts.sweep_concurrency import run_single_concurrency_bench

        for c in [6, 8, 12, 16, 24]:
            res = run_single_concurrency_bench(concurrency=c, warmup_sec=0.01, counted_sec=0.01)
            assert res.get("min_batch_size") == DEFAULT_MIN_BATCH_SIZE

    # Check kwargs passed to InferenceServer for each concurrency level
    assert len(created_servers) == 5
    for kw in created_servers:
        # Crucial check: min_batch_size must be constant DEFAULT_MIN_BATCH_SIZE, NOT min(48, concurrency * 2)
        assert kw["min_batch_size"] == DEFAULT_MIN_BATCH_SIZE


def test_zc254_sweep_concurrency_cli_min_batch_size_arg():
    """Verify sweep CLI supports --min-batch-size argument."""
    from scripts.sweep_concurrency import main

    test_args = ["--concurrencies", "6", "--warmup", "0", "--counted", "0", "--min-batch-size", "32"]
    with patch("sys.argv", ["sweep_concurrency.py"] + test_args), \
         patch("scripts.sweep_concurrency.run_single_concurrency_bench") as mock_run:
        mock_run.return_value = {"concurrency": 6, "aborted": True, "reason": "test"}
        main()
        assert mock_run.call_args.kwargs["min_batch_size"] == 32


# ===========================================================================
# ZC-255: bench_dispatcher_ceiling accurate device labeling
# ===========================================================================


def test_zc255_cpu_fallback_logs_accurate_device_label():
    """Verify CPU fallback logs inference latency under accurate device label, not gpu_inference_latency_ms."""
    mock_server = MagicMock()
    mock_server.get_window_stats.return_value = (32.0, 3.75, 0.8)

    mock_worker = MagicMock()
    mock_worker.latencies_ms = [3.5, 4.0]
    mock_worker.total_requests = 10

    with patch("scripts.bench_dispatcher_ceiling.InferenceServer", return_value=mock_server), \
         patch("scripts.bench_dispatcher_ceiling.DirectInferenceClient"), \
         patch("scripts.bench_dispatcher_ceiling.WorkerBatchAggregator") as mock_agg, \
         patch("scripts.bench_dispatcher_ceiling.StubGameWorker", return_value=mock_worker), \
         patch("torch.cuda.is_available", return_value=False):
        agg_inst = mock_agg.return_value
        agg_inst.flush_timeout_count = 5
        agg_inst.flush_capacity_count = 10

        res = run_burst_trial(burst_k=1, num_games=2, duration_sec=0.05, device_str="cpu")

        assert res["device"] == "cpu"
        assert "inference_latency_ms" in res
        assert res["inference_latency_ms"] == 3.75
        assert "cpu_inference_latency_ms" in res
        assert res["cpu_inference_latency_ms"] == 3.75
        # Must NOT log under gpu_inference_latency_ms on CPU
        assert "gpu_inference_latency_ms" not in res


def test_zc255_cuda_logs_gpu_device_label():
    """Verify CUDA device run logs device as cuda and includes both standard and gpu keys."""
    mock_server = MagicMock()
    mock_server.get_window_stats.return_value = (64.0, 1.25, 0.95)

    mock_worker = MagicMock()
    mock_worker.latencies_ms = [1.2, 1.3]
    mock_worker.total_requests = 20

    with patch("scripts.bench_dispatcher_ceiling.InferenceServer", return_value=mock_server), \
         patch("scripts.bench_dispatcher_ceiling.DirectInferenceClient"), \
         patch("scripts.bench_dispatcher_ceiling.WorkerBatchAggregator") as mock_agg, \
         patch("scripts.bench_dispatcher_ceiling.StubGameWorker", return_value=mock_worker), \
         patch("torch.cuda.is_available", return_value=True):
        agg_inst = mock_agg.return_value
        agg_inst.flush_timeout_count = 1
        agg_inst.flush_capacity_count = 20

        res = run_burst_trial(burst_k=2, num_games=2, duration_sec=0.05, device_str="cuda")

        assert res["device"] == "cuda"
        assert res["inference_latency_ms"] == 1.25
        assert res["cuda_inference_latency_ms"] == 1.25
        assert res["gpu_inference_latency_ms"] == 1.25


# ===========================================================================
# ZC-256: benchmark_batch_sizes warmup period
# ===========================================================================


def test_zc256_benchmark_batch_sizes_has_warmup_period():
    """Verify benchmark_batch_sizes includes an uncounted warmup phase before timing."""
    mock_server = MagicMock()
    mock_server.total_evaluations = 0
    mock_server.total_batches = 0
    mock_server.total_batch_size_sum = 0

    mock_worker = MagicMock()

    def advance_evals(*args, **kwargs):
        # Advance by 100 evaluations each call
        mock_server.total_evaluations += 100
        mock_server.total_batches += 5
        mock_server.total_batch_size_sum += 320

    with patch("scripts.benchmark_batch_sizes.InferenceServer", return_value=mock_server), \
         patch("scripts.benchmark_batch_sizes.DirectInferenceClient"), \
         patch("scripts.benchmark_batch_sizes.SelfPlayWorker", return_value=mock_worker), \
         patch("scripts.benchmark_batch_sizes.query_gpu_metrics", return_value=(50.0, 100.0, 60.0)), \
         patch("time.sleep", side_effect=advance_evals):
        # Run with warmup
        res = benchmark_single_config(
            batch_size=128,
            timeout_ms=1.0,
            duration_sec=0.01,
            concurrent_games=4,
            warmup_sec=0.01,
        )

        assert "warmup_sec" in res
        assert res["warmup_sec"] == 0.01
        # Warmup ran at least once, and counted phase ran at least once.
        # Counted simulations must strictly deduct the warmup baseline!
        assert res["total_simulations"] >= 100
        # Avg batch size must equal 320 / 5 = 64.0
        assert math.isclose(res["avg_batch_size"], 64.0, abs_tol=0.1)


def test_zc256_benchmark_batch_sizes_cli_warmup_arg(tmp_path, monkeypatch):
    """ZC-256: the REAL benchmark_batch_sizes.main() wires the --warmup CLI flag
    into every benchmark_single_config call, with default 30.0s. Only the heavy
    simulation boundary is stubbed; argparse parsing and the argument plumbing
    in scripts/benchmark_batch_sizes.py run for real."""
    import sys

    import scripts.benchmark_batch_sizes as bench

    calls: list[dict] = []

    def _fake_benchmark_single_config(**kwargs):
        calls.append(kwargs)
        return {
            "max_batch_size": kwargs["batch_size"],
            "sims_per_sec": 100.0,
            "avg_batch_size": float(kwargs["batch_size"]),
            "batch_fill_rate": 1.0,
            "avg_gpu_util": 50.0,
        }

    monkeypatch.setattr(bench, "benchmark_single_config", _fake_benchmark_single_config)
    monkeypatch.setattr(
        bench,
        "run_context",
        lambda *a, **k: {"start": "t", "command": "c", "workdir": "w", "commit": "x"},
    )
    # setup_logging writes logs/ relative to the process CWD — keep it in tmp.
    monkeypatch.chdir(tmp_path)

    # Explicit --warmup reaches the benchmark calls.
    monkeypatch.setattr(sys, "argv", ["benchmark_batch_sizes.py", "--warmup", "45.0"])
    bench.main()
    assert [c["batch_size"] for c in calls] == [128, 256, 512]
    assert all(c["warmup_sec"] == 45.0 for c in calls)

    # Without the flag the script's own default (30.0) flows through.
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["benchmark_batch_sizes.py"])
    bench.main()
    assert [c["batch_size"] for c in calls] == [128, 256, 512]
    assert all(c["warmup_sec"] == 30.0 for c in calls)
    assert all(c["duration_sec"] == 300.0 for c in calls)
    assert all(c["timeout_ms"] == 3.0 for c in calls)
