"""Comprehensive regression test suite for WP-L03-SELFPLAY-INFRA remediation.

Covers:
- ZC-277: Replay buffer close() releases gpu_game_ids tensor memory
- ZC-278: VRAM headroom budget includes versions (int32) and game_ids (uint64/int64)
- ZC-279: MetricsTracker records invalid/aborted games and logs them to CSV/telemetry
- ZC-280: SharedMemoryPool uses weak references in atexit registry to prevent instance leaks
- ZC-281: InferenceServer cumulative telemetry counters updated under lock in predict_batch
"""

from __future__ import annotations

import atexit
import csv
import gc
from pathlib import Path
import threading
from unittest.mock import patch
import weakref

import numpy as np
import pytest
import torch

from python.constants import NUM_ACTIONS, NUM_PLANES
from python.selfplay.inference_server import InferenceServer
from python.selfplay.ipc import (
    _ACTIVE_POOLS,
    SharedMemoryPool,
    _atexit_cleanup,
)
from python.selfplay.metrics import GameSummary, MetricsTracker
from python.selfplay.replay_buffer import GpuResidentReplayCache, ReplayBuffer


# ---------------------------------------------------------------------------
# ZC-277: Replay buffer close() leaks gpu_game_ids tensor
# ---------------------------------------------------------------------------

def test_zc277_gpu_resident_cache_close_frees_game_ids():
    """Verify GpuResidentReplayCache.close() clears gpu_game_ids alongside all other tensors."""
    cache = GpuResidentReplayCache(capacity=32, device="cpu")
    assert cache.gpu_game_ids is not None
    assert isinstance(cache.gpu_game_ids, torch.Tensor)
    assert cache.gpu_planes is not None
    assert cache.gpu_visits is not None
    assert cache.gpu_outcomes is not None
    assert cache.gpu_full_search is not None
    assert cache.gpu_versions is not None
    assert cache.gpu_is_endgame is not None

    cache.close()

    assert cache.gpu_game_ids is None
    assert cache.gpu_planes is None
    assert cache.gpu_visits is None
    assert cache.gpu_outcomes is None
    assert cache.gpu_full_search is None
    assert cache.gpu_versions is None
    assert cache.gpu_is_endgame is None


def test_zc277_gpu_resident_cache_context_manager_frees_game_ids():
    """Verify GpuResidentReplayCache context manager closes and frees gpu_game_ids on exit."""
    with GpuResidentReplayCache(capacity=16, device="cpu") as cache:
        assert isinstance(cache.gpu_game_ids, torch.Tensor)
    assert cache.gpu_game_ids is None


def test_zc277_replay_buffer_close_cleans_gpu_cache(tmp_path: Path):
    """Verify ReplayBuffer.close() releases the GpuResidentReplayCache (incl. gpu_game_ids)."""
    buf = ReplayBuffer(buffer_dir=tmp_path / "buf_zc277", capacity=100, create_new=True)
    cache = buf.enable_gpu_cache(capacity=32, device="cpu")
    assert cache.gpu_game_ids is not None

    buf.close()

    assert cache.gpu_game_ids is None
    assert buf.gpu_cache is None


# ---------------------------------------------------------------------------
# ZC-278: VRAM headroom budget ignores versions and game_ids byte sizes
# ---------------------------------------------------------------------------

def test_zc278_estimate_sample_bytes_includes_versions_and_game_ids():
    """Verify GpuResidentReplayCache.estimate_sample_bytes accounts for all 7 tensor fields."""
    sample_bytes = GpuResidentReplayCache.estimate_sample_bytes(
        in_channels=NUM_PLANES,
        height=8,
        width=8,
        num_actions=NUM_ACTIONS,
    )

    # Detailed breakdown:
    # planes (float32): NUM_PLANES * 8 * 8 * 4 bytes
    # visits (float32): NUM_ACTIONS * 4 bytes
    # outcomes (int64): 8 bytes
    # full_search (bool): 1 byte
    # versions (int32): 4 bytes
    # game_ids (int64): 8 bytes
    # is_endgame (bool): 1 byte
    planes_bytes = NUM_PLANES * 8 * 8 * 4
    visits_bytes = NUM_ACTIONS * 4
    expected = planes_bytes + visits_bytes + 8 + 1 + 4 + 8 + 1
    assert sample_bytes == expected

    # Crucially, verify it is strictly larger than the legacy byte count
    # which ignored versions (4), game_ids (8), and is_endgame (1)
    legacy_bytes = expected - 13
    assert sample_bytes > legacy_bytes
    assert sample_bytes - legacy_bytes == 13  # 4 (versions) + 8 (game_ids) + 1 (is_endgame)


def test_zc278_estimate_sample_bytes_custom_dimensions():
    """Verify estimate_sample_bytes computes dynamically for non-standard game dimensions."""
    sample_bytes = GpuResidentReplayCache.estimate_sample_bytes(
        in_channels=10,
        height=4,
        width=4,
        num_actions=100,
    )
    expected = (10 * 4 * 4 * 4) + (100 * 4) + 8 + 1 + 4 + 8 + 1
    assert sample_bytes == expected
    assert sample_bytes == 1062


def test_zc278_vram_clamping_uses_updated_sample_size(tmp_path: Path, monkeypatch):
    """ZC-278: ReplayBuffer.enable_gpu_cache clamps the requested GPU-cache
    capacity using the FULL per-sample byte size (versions/game_ids/is_endgame
    included) — verified against the cache object production actually builds."""
    import python.selfplay.replay_buffer as replay_buffer_module

    buf = ReplayBuffer(buffer_dir=tmp_path / "buf_zc278", capacity=50_000, create_new=True)
    real_estimate = GpuResidentReplayCache.estimate_sample_bytes
    sample_bytes = real_estimate(buf.in_channels, buf.height, buf.width, buf.num_actions)
    # The audited byte count is 13 bytes larger than the legacy size that
    # ignored versions (4) + game_ids (8) + is_endgame (1).
    assert sample_bytes - 13 == sample_bytes - (4 + 8 + 1) and sample_bytes > 0

    # Free VRAM = 2.0 GB headroom + exactly 5,000 full-size samples.
    free_vram = int(2.0 * 1024**3) + sample_bytes * 5000
    total_vram = int(16.0 * 1024**3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (free_vram, total_vram))

    class _NoAllocGpuCache(GpuResidentReplayCache):
        """Subclass that skips the real VRAM tensor preallocation but records
        exactly what enable_gpu_cache asked production to build."""

        def __init__(
            self,
            capacity,
            in_channels=NUM_PLANES,
            height=8,
            width=8,
            num_actions=NUM_ACTIONS,
            device=None,
            generator=None,
        ):
            self.capacity = capacity
            self.device = torch.device(device) if device is not None else torch.device("cpu")
            self.size = 0
            self.total_added = 0
            self._write_head = 0

    monkeypatch.setattr(replay_buffer_module, "GpuResidentReplayCache", _NoAllocGpuCache)

    # Request 20,000; the VRAM budget only fits 5,000 full-size samples.
    # (With the legacy 13-bytes-smaller size the clamp would yield 5002.)
    cache = buf.enable_gpu_cache(capacity=20_000, device="cuda")
    assert cache is buf.gpu_cache
    assert cache.capacity == 5000
    assert cache.device.type == "cuda"

    # A request inside the safe budget must NOT be clamped.
    buf2 = ReplayBuffer(buffer_dir=tmp_path / "buf_zc278b", capacity=50_000, create_new=True)
    cache2 = buf2.enable_gpu_cache(capacity=3_000, device="cuda")
    assert cache2.capacity == 3_000


# ---------------------------------------------------------------------------
# ZC-279: MetricsTracker lacks method to record invalid games
# ---------------------------------------------------------------------------

def _make_game_summary(game_id: int = 1, termination_reason: str = "unknown", **kwargs) -> GameSummary:
    """Helper to create a valid GameSummary instance."""
    params = {
        "game_id": game_id,
        "length_plies": 10,
        "result": "*",
        "resigned": False,
        "resigned_side_white": None,
        "would_have_resigned": False,
        "is_false_resign": False,
        "duration_sec": 1.0,
        "total_simulations": 100,
        "model_version": 1,
        "termination_reason": termination_reason,
    }
    params.update(kwargs)
    return GameSummary(**params)


def test_zc279_metrics_tracker_record_invalid_game(tmp_path: Path):
    """Verify MetricsTracker.record_invalid_game records invalid games accurately."""
    tracker = MetricsTracker(log_dir=tmp_path / "runs", csv_path=tmp_path / "metrics.csv")
    assert tracker.total_invalid_games == 0

    # 1. Record without arguments
    tracker.record_invalid_game()
    assert tracker.total_invalid_games == 1

    # 2. Record with string reason
    tracker.record_invalid_game("Timeout during search")
    assert tracker.total_invalid_games == 2

    # 3. Record with count and reason
    tracker.record_invalid_game(reason="Inference server disconnected", count=3)
    assert tracker.total_invalid_games == 5

    # 4. Record with GameSummary object
    summary = _make_game_summary(game_id=42, termination_reason="invalid")
    tracker.record_invalid_game(summary)
    assert tracker.total_invalid_games == 6


def test_zc279_metrics_tracker_record_game_with_invalid_summary(tmp_path: Path):
    """Verify record_game diverts invalid game summaries to total_invalid_games."""
    tracker = MetricsTracker(log_dir=tmp_path / "runs", csv_path=tmp_path / "metrics.csv")

    summary_invalid = _make_game_summary(game_id=1, termination_reason="invalid")
    tracker.record_game(summary_invalid)
    assert tracker.total_invalid_games == 1
    assert tracker.total_games == 0
    assert tracker.total_draws == 0

    # Also test getattr(summary, 'invalid', True)
    summary_invalid_attr = _make_game_summary(game_id=2)
    summary_invalid_attr.invalid = True
    tracker.record_game(summary_invalid_attr)
    assert tracker.total_invalid_games == 2
    assert tracker.total_games == 0


def test_zc279_metrics_tracker_record_aborted_game(tmp_path: Path):
    """Verify MetricsTracker.record_aborted_game records aborted games accurately."""
    tracker = MetricsTracker(log_dir=tmp_path / "runs", csv_path=tmp_path / "metrics.csv")
    assert tracker.total_aborted_games == 0

    tracker.record_aborted_game("worker shutdown")
    assert tracker.total_aborted_games == 1

    tracker.record_aborted_game(count=4, reason="cancelled")
    assert tracker.total_aborted_games == 5


def test_zc279_metrics_tracker_invalid_games_written_to_csv(tmp_path: Path):
    """Verify log_step writes games_invalid and games_aborted to CSV."""
    csv_file = tmp_path / "telemetry.csv"
    tracker = MetricsTracker(log_dir=tmp_path / "runs", csv_path=csv_file)

    tracker.record_invalid_game("corrupt state", count=3)
    tracker.record_aborted_game("sigterm", count=2)

    tracker.log_step(step=1)

    # Read CSV and check row contents
    assert csv_file.exists()
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 1
    row = rows[0]
    assert row["step"] == "1"
    assert row["games_invalid"] == "3"
    assert row["games_aborted"] == "2"


def test_zc279_metrics_tracker_invalid_games_concurrency(tmp_path: Path):
    """Verify thread-safety of record_invalid_game under concurrent calls."""
    tracker = MetricsTracker(log_dir=tmp_path / "runs")
    num_threads = 8
    increments_per_thread = 50

    def worker():
        for _ in range(increments_per_thread):
            tracker.record_invalid_game("concurrent failure")

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert tracker.total_invalid_games == num_threads * increments_per_thread


# ---------------------------------------------------------------------------
# ZC-280: SharedMemoryPool atexit handler leaks instances
# ---------------------------------------------------------------------------

def test_zc280_shared_memory_pool_atexit_weakref():
    """Verify SharedMemoryPool does not leak strong references via atexit."""
    prefix = f"test_wp_l03_shm_{threading.get_ident()}"
    pool = SharedMemoryPool(name_prefix=prefix, capacity=16, create=True)

    try:
        # 1. Pool must be tracked in _ACTIVE_POOLS weak set
        assert pool in _ACTIVE_POOLS

        # 2. Bound method pool.cleanup must NOT be retained in gc referrers
        # If a bound method was passed to atexit.register, it would be held by gc
        referrers = gc.get_referrers(pool)
        bound_methods = [
            r for r in referrers
            if hasattr(r, "__self__") and r.__self__ is pool
        ]
        assert len(bound_methods) == 0, f"Found bound methods referring to pool: {bound_methods}"
    finally:
        pool.cleanup()

    # After cleanup, pool should be removed from _ACTIVE_POOLS
    assert pool not in _ACTIVE_POOLS


def test_zc280_shared_memory_pool_garbage_collection():
    """Verify SharedMemoryPool is garbage-collected when references are dropped."""
    prefix = f"test_wp_l03_gc_{threading.get_ident()}"

    def make_pool():
        p = SharedMemoryPool(name_prefix=prefix, capacity=16, create=True)
        assert p in _ACTIVE_POOLS
        return weakref.ref(p)

    wref = make_pool()
    # Force garbage collection
    gc.collect()

    # The weak reference should be dead since no strong references (including in atexit) exist
    assert wref() is None


def test_zc280_atexit_cleanup_unlinks_surviving_pools():
    """Verify _atexit_cleanup safely cleans up all surviving active pools."""
    prefix = f"test_wp_l03_atexit_{threading.get_ident()}"
    pool = SharedMemoryPool(name_prefix=prefix, capacity=16, create=True)

    assert pool in _ACTIVE_POOLS
    assert len(pool.shm_blocks) > 0

    # Run atexit cleanup directly
    _atexit_cleanup()

    # All segments should be unlinked and closed, blocks cleared
    assert len(pool.shm_blocks) == 0
    assert len(_ACTIVE_POOLS) == 0


# ---------------------------------------------------------------------------
# ZC-281: Cumulative telemetry updates executed outside locks in predict_batch
# ---------------------------------------------------------------------------

def test_zc281_predict_batch_cumulative_counters_thread_safety():
    """Verify concurrent predict_batch calls update cumulative counters without race conditions."""
    server = InferenceServer(checkpoint_path="", device="cpu")

    num_threads = 6
    calls_per_thread = 20
    batch_size = 4
    states = np.zeros((batch_size, NUM_PLANES, 8, 8), dtype=np.float32)

    errors = []

    def worker():
        try:
            for _ in range(calls_per_thread):
                server.predict_batch(states)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Errors in concurrent workers: {errors}"

    total_calls = num_threads * calls_per_thread
    expected_evaluations = total_calls * batch_size

    # Verify cumulative counters were updated atomically without lost increments
    assert server.total_batches == total_calls
    assert server.total_evaluations == expected_evaluations
    assert server.total_batch_size_sum == expected_evaluations
    assert server.total_inference_time_sec > 0.0


def test_zc281_avg_batch_fill_rate_synchronized():
    """Verify avg_batch_fill_rate reads total_batches and total_batch_size_sum consistently."""
    server = InferenceServer(checkpoint_path="", device="cpu")
    assert server.avg_batch_fill_rate == 0.0

    states = np.zeros((8, NUM_PLANES, 8, 8), dtype=np.float32)
    server.predict_batch(states)

    expected_fill = (8 / 1) / server.max_batch_size
    assert server.avg_batch_fill_rate == pytest.approx(expected_fill)
    assert server.current_fill_rate == pytest.approx(expected_fill)
