"""WP3 regression tests (S17-F04): the bench_selfplay safety watchdog must
be recorded in the trial summary and the aggregated result.

The watchdog (RSS > 6 GB or free RAM < 2 GB) used to ``break`` the sampling
loop silently: a watchdog-truncated trial was serialized as a normal short
trial, so downstream consumers (ab_bench, bench_pipelined,
sweep_dispatcher_timeout) averaged partial counted rows together with healthy
trials with no trace of the abort.

Test 1 runs the REAL ``run_trial`` loop with the heavy collaborators mocked;
the fake process RSS exceeds the 6 GB limit on the first sample, so the
watchdog path (capture + break + summary marker) executes for real.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import scripts.bench_selfplay as bs


def _make_harness(tmp_path) -> bs.BenchmarkRunner:
    harness = bs.BenchmarkRunner.__new__(bs.BenchmarkRunner)
    harness.mode = "selfplay"
    harness.trials = 1
    harness.output_dir = tmp_path
    harness.base_seed = 42
    harness.warmup_sec = 0.0
    harness.counted_sec = 0.05
    harness.sample_interval = 0.01
    harness.concurrency = 2
    harness.device = "cpu"
    harness.batch_size = 8
    harness.human_data_dir = "data/dataset_training/train"
    harness.checkpoint_path = None
    harness.max_wait_ms = 5.0
    harness.full_sims = 8
    harness.fast_sims = 2
    harness.full_search_prob = 0.5
    harness.allow_resignation = False
    harness.tablebase_path = None
    harness.tablebase_max_pieces = 0
    harness.pipelined = False
    harness.watchdog_free_ram_mb = 2000.0
    return harness


@pytest.fixture()
def stubbed_collaborators(monkeypatch):
    """Replace every heavy collaborator run_trial touches; keep the real loop."""
    server = MagicMock()
    server.get_window_stats.return_value = (8.0, 1.5, 0.9)
    worker = MagicMock()
    worker.live_simulations = 100
    worker.aggregator = SimpleNamespace(
        get_window_queue_wait_ms=lambda: 0.5,
        flush_timeout_count=0,
        flush_capacity_count=0,
        total_gil_eval_sec=0.0,
        total_gil_dispatch_sec=0.0,
        total_gil_wait_sec=0.0,
        total_eval_calls=0,
    )

    monkeypatch.setattr(bs, "ReplayBuffer", MagicMock())
    monkeypatch.setattr(bs, "InferenceServer", MagicMock(return_value=server))
    monkeypatch.setattr(bs, "DirectInferenceClient", MagicMock())
    monkeypatch.setattr(bs, "SelfPlayWorker", MagicMock(return_value=worker))
    monkeypatch.setattr(
        bs,
        "query_gpu_telemetry",
        lambda: {
            "gpu_util_pct": 0.0,
            "gpu_clock_mhz": 0.0,
            "mem_clock_mhz": 0.0,
            "power_w": 0.0,
            "temp_c": 0.0,
            "vram_used_mb": 0.0,
        },
    )
    monkeypatch.setattr(bs, "query_throttle_reasons", lambda: "")
    monkeypatch.setattr(
        bs,
        "query_system_telemetry",
        lambda: {"free_ram_mb": 16000.0, "avg_cpu_util_pct": 5.0, "per_core_cpu_util": []},
    )
    monkeypatch.setattr(
        bs,
        "get_system_memory_snapshot",
        lambda: {
            "proc_rss_mb": 1000.0,
            "free_ram_mb": 16000.0,
            "commit_used_mb": 1.0,
            "commit_total_mb": 10.0,
            "top5": "",
        },
    )
    return monkeypatch


def test_watchdog_halt_recorded_in_trial_summary(tmp_path, stubbed_collaborators):
    """S17-F04: a watchdog-truncated trial must carry watchdog_triggered."""
    fake_psutil = SimpleNamespace(
        Process=lambda: SimpleNamespace(
            memory_info=lambda: SimpleNamespace(rss=7 * 1024 * 1024 * 1024),  # > 6 GB
            threads=lambda: [],
        )
    )
    stubbed_collaborators.setattr(bs, "psutil", fake_psutil)

    harness = _make_harness(tmp_path)
    summary = harness.run_trial(1)

    event = summary["watchdog_triggered"]
    assert event["reason"] == "proc_rss_mb"
    assert event["rss_mb"] > 6000.0
    assert "at_sec" in event


def test_watchdog_free_ram_halt_recorded(tmp_path, stubbed_collaborators):
    """The free-RAM floor must be recorded the same way."""
    fake_psutil = SimpleNamespace(
        Process=lambda: SimpleNamespace(
            memory_info=lambda: SimpleNamespace(rss=1000 * 1024 * 1024),
            threads=lambda: [],
        )
    )
    stubbed_collaborators.setattr(bs, "psutil", fake_psutil)
    # First telemetry sample reports the RAM floor breach.
    stubbed_collaborators.setattr(
        bs,
        "query_system_telemetry",
        lambda: {"free_ram_mb": 500.0, "avg_cpu_util_pct": 5.0, "per_core_cpu_util": []},
    )

    harness = _make_harness(tmp_path)
    summary = harness.run_trial(1)

    event = summary["watchdog_triggered"]
    assert event["reason"] == "free_ram_mb"
    assert event["free_ram_mb"] < 2000.0


def test_run_benchmark_counts_watchdog_trials(tmp_path, monkeypatch):
    """S17-F04: the aggregated result must expose a top-level watchdog count
    so A/B tooling can exclude halted trials without inspecting summaries."""
    harness = _make_harness(tmp_path)
    harness.output_dir = tmp_path
    harness.trials = 2
    summaries = [
        {"sims_per_sec": 100.0, "watchdog_triggered": {"reason": "proc_rss_mb"}},
        {"sims_per_sec": 200.0},
    ]
    monkeypatch.setattr(harness, "run_trial", lambda idx: summaries[idx - 1])

    result = harness.run_benchmark()

    assert result["watchdog_triggered_trials"] == 1
    assert result["trial_summaries"][0]["watchdog_triggered"]["reason"] == "proc_rss_mb"
    # The dict-valued watchdog key must not corrupt the numeric aggregation.
    assert "watchdog_triggered" not in result["aggregated"]
    assert result["aggregated"]["sims_per_sec"]["mean"] == pytest.approx(150.0)
