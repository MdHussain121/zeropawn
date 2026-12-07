"""Comprehensive test suite for WP-M06-BUF-WORKER remediation.

Issues covered:
- ZC-195: checkpoint_consistency mismatches on oversized flush truncation
- ZC-196: Rigid 20-version staleness filter starves rare endgame positions
- ZC-197: Sampling sequence non-reproducible across CPU/GPU or resume
- ZC-198: Pipelined evaluate_planes_batch leaves stale first_arrival_time
- ZC-199: MetricsTracker CSV initialization lacks file lock
- ZC-200: Deferred requests reset first_arrival_time causing starvation
- ZC-243: Inconsistent RNG backends across GPU cache and ring buffer tiers
"""

from __future__ import annotations

import csv
import threading
import time
from pathlib import Path
from typing import Any, List, Tuple
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from python.constants import NUM_ACTIONS, NUM_PLANES, PLANES_SHAPE
from python.selfplay.metrics import MetricsTracker
from python.selfplay.replay_buffer import (
    GpuResidentReplayCache,
    ReplayBuffer,
    is_endgame_planes,
)
from python.selfplay.worker import (
    SavedPosition,
    WorkerBatchAggregator,
)


def _one_hot(slot: int, num_actions: int = NUM_ACTIONS) -> np.ndarray:
    v = np.zeros(num_actions, dtype=np.float32)
    v[slot % num_actions] = 1.0
    return v


def _make_pos(
    game_id: int,
    *,
    version: int = 1,
    outcome: int = 1,
    planes: np.ndarray | None = None,
    visits: np.ndarray | None = None,
    full_search: bool = True,
) -> SavedPosition:
    if planes is None:
        planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    if visits is None:
        visits = _one_hot(game_id)
    return SavedPosition(
        planes=planes,
        visits=visits,
        outcome=outcome,
        is_full_search=full_search,
        model_version=version,
        game_id=game_id,
    )


class MockInferenceClient:
    """Mock inference client for testing WorkerBatchAggregator."""

    def __init__(self, model_version: int = 1) -> None:
        self.model_version = model_version
        self.eval_call_count = 0

    def evaluate_leaves(
        self, states: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        self.eval_call_count += 1
        n = states.shape[0]
        # Return policy logits of shape (n, NUM_ACTIONS) and value logits (n, 3)
        policy_logits = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
        policy_logits[:, 0] = 1.0
        value_logits = np.zeros((n, 3), dtype=np.float32)
        value_logits[:, 0] = 2.0  # Win bias
        return policy_logits, value_logits, self.model_version


# ===========================================================================
# ZC-195: checkpoint_consistency on oversized flush truncation
# ===========================================================================


def test_zc195_oversized_flush_checkpoint_consistency(tmp_path: Path) -> None:
    """ZC-195: Verify checkpoint_consistency classifies as 'ahead' after an oversized flush."""
    capacity = 20
    buf = ReplayBuffer(buffer_dir=tmp_path / "buf", capacity=capacity, in_memory=True)

    # Initial state snapshot
    snap0 = buf.snapshot()
    assert snap0["size"] == 0
    assert snap0["write_head"] == 0
    assert snap0["total_added"] == 0

    # Offer 35 positions (exceeds capacity of 20)
    n_offered = 35
    positions = [_make_pos(game_id=i + 1, version=1) for i in range(n_offered)]
    buf.add_positions(positions)

    # Buffer should hold exactly capacity=20 newest records
    assert buf.size == capacity
    assert buf.total_added == n_offered
    assert buf.write_head == 0  # 20 written from slot 0 -> full wrap to 0

    # Checkpoint consistency check from snap0 must be "ahead", NOT "mismatch"
    verdict, detail = buf.checkpoint_consistency(snap0)
    assert verdict == "ahead", f"Expected 'ahead', got '{verdict}': {detail}"

    # Verify that the physical ring buffer contains the newest 20 records
    # (game_ids 16 through 35), positioned in slots 0..19
    for i in range(capacity):
        expected_game_id = (n_offered - capacity) + 1 + i  # 16 + i
        assert buf.game_ids[i] == expected_game_id

    # Take snap1 and add another oversized flush (30 records)
    snap1 = buf.snapshot()
    more_positions = [_make_pos(game_id=100 + i, version=2) for i in range(30)]
    buf.add_positions(more_positions)

    assert buf.size == capacity
    assert buf.total_added == 35 + 30
    assert buf.write_head == 0

    verdict1, detail1 = buf.checkpoint_consistency(snap1)
    assert verdict1 == "ahead", f"Expected 'ahead', got '{verdict1}': {detail1}"

    # Also test append of 5 normal records after the oversized flush
    normal_positions = [_make_pos(game_id=200 + i, version=3) for i in range(5)]
    buf.add_positions(normal_positions)
    assert buf.write_head == 5
    assert buf.total_added == 35 + 30 + 5
    verdict2, detail2 = buf.checkpoint_consistency(snap1)
    assert verdict2 == "ahead", f"Expected 'ahead', got '{verdict2}': {detail2}"


# ===========================================================================
# ZC-196: Rare endgame positions exempt from 20-version staleness filter
# ===========================================================================


def test_zc196_endgame_positions_exempt_from_staleness(tmp_path: Path) -> None:
    """ZC-196: Exclude low-frequency endgame positions from aggressive version eviction."""
    buf = ReplayBuffer(buffer_dir=tmp_path / "buf_eg", capacity=50, in_memory=True)

    # Endgame planes: <= 6 pieces total across the 12 piece channels
    endgame_planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    # Put 3 pieces (e.g. White King, Black King, White Pawn)
    endgame_planes[0, 4, 4] = 1.0  # white pawn
    endgame_planes[5, 0, 4] = 1.0  # white king
    endgame_planes[11, 7, 4] = 1.0  # black king
    assert is_endgame_planes(endgame_planes) is True or is_endgame_planes(endgame_planes) == 1

    # Middlegame planes: 28 pieces (not endgame)
    middlegame_planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    for p in range(7):
        for sq in range(4):
            middlegame_planes[p, sq, 0] = 1.0  # 28 pieces
    assert is_endgame_planes(middlegame_planes) is False

    # Insert endgame position with model_version = 1 (game_id = 1)
    buf.add_position(_make_pos(game_id=1, version=1, planes=endgame_planes))

    # Insert middlegame position with model_version = 1 (game_id = 2)
    buf.add_position(_make_pos(game_id=2, version=1, planes=middlegame_planes))

    # Now insert 30 fresh positions with model_version = 35
    fresh_positions = [
        _make_pos(game_id=10 + i, version=35, planes=middlegame_planes)
        for i in range(30)
    ]
    buf.add_positions(fresh_positions)

    # Ring has 32 positions (31 eligible: 30 fresh + 1 endgame; 1 stale middlegame).
    # Staleness window is 20 (cutoff = 15).
    # Request n=15 <= 31 so staleness filter remains armed without fallback.
    sampled_game_ids: set[int] = set()
    for _ in range(10):
        with buf._lock:
            eligible_indices = buf._sample_ring_indices_locked(15)
        sampled_game_ids.update(int(gid) for gid in buf.game_ids[eligible_indices])

    # Middlegame position (game_id=2, ver=1) must NOT be sampled (staleness filtered)
    assert 2 not in sampled_game_ids, "Middlegame position at ver=1 should have been filtered by staleness"

    # Endgame position (game_id=1, ver=1) MUST be eligible and sampled
    assert 1 in sampled_game_ids, "Rare endgame position at ver=1 was starved despite exemption"


def test_zc196_gpu_cache_endgame_exemption() -> None:
    """ZC-196: Verify GpuResidentReplayCache also excludes endgame positions from eviction."""
    cache = GpuResidentReplayCache(capacity=50, in_channels=NUM_PLANES, device="cpu")

    # 1 endgame position at ver=1
    eg_planes = torch.zeros((1, NUM_PLANES, 8, 8), dtype=torch.float32)
    eg_planes[0, 5, 0, 4] = 1.0  # 2 pieces
    eg_planes[0, 11, 7, 4] = 1.0

    # 1 normal position at ver=1
    norm_planes = torch.zeros((1, NUM_PLANES, 8, 8), dtype=torch.float32)
    norm_planes[0, :12, :2, :2] = 1.0  # 48 pieces

    # Fresh positions at ver=35
    fresh_planes = torch.zeros((30, NUM_PLANES, 8, 8), dtype=torch.float32)
    fresh_planes[:, :12, :2, :2] = 1.0

    # Add endgame pos
    cache.add_positions(
        planes=eg_planes,
        visits=torch.zeros((1, NUM_ACTIONS)),
        outcomes=torch.zeros((1,), dtype=torch.long),
        full_search=torch.ones((1,), dtype=torch.bool),
        versions=torch.tensor([1], dtype=torch.int32),
        game_ids=torch.tensor([101], dtype=torch.int64),
    )
    # Add normal stale pos
    cache.add_positions(
        planes=norm_planes,
        visits=torch.zeros((1, NUM_ACTIONS)),
        outcomes=torch.zeros((1,), dtype=torch.long),
        full_search=torch.ones((1,), dtype=torch.bool),
        versions=torch.tensor([1], dtype=torch.int32),
        game_ids=torch.tensor([102], dtype=torch.int64),
    )
    # Add 30 fresh pos
    cache.add_positions(
        planes=fresh_planes,
        visits=torch.zeros((30, NUM_ACTIONS)),
        outcomes=torch.zeros((30,), dtype=torch.long),
        full_search=torch.ones((30,), dtype=torch.bool),
        versions=torch.full((30,), 35, dtype=torch.int32),
        game_ids=torch.arange(200, 230, dtype=torch.int64),
    )

    # Request batch_size=15 <= 31 eligible rows so staleness filter is active
    sampled_gids: set[int] = set()
    for _ in range(10):
        batch = cache.sample_batch(15)
        sampled_gids.update(batch["game_ids"].tolist())

    assert 102 not in sampled_gids
    assert 101 in sampled_gids


# ===========================================================================
# ZC-197: Sampling sequence reproducibility & standardized RNG restoration
# ===========================================================================


def test_zc197_sampling_reproducibility_with_rng_state(tmp_path: Path) -> None:
    """ZC-197: Standardize RNG state restoration and ensure sampling reproducibility."""
    buf = ReplayBuffer(
        buffer_dir=tmp_path / "buf_rng",
        capacity=100,
        in_memory=True,
        seed=42,
    )

    # Populate buffer with 50 positions
    positions = [_make_pos(game_id=i + 1, version=1) for i in range(50)]
    buf.add_positions(positions)

    # Initial sampling
    batch0, _ = buf.sample_batch(batch_size=10)

    # Save RNG state
    saved_state = buf.get_rng_state()
    assert "generator_state" in saved_state

    # Sample subsequent batches
    batch1, _ = buf.sample_batch(batch_size=10)
    batch2, _ = buf.sample_batch(batch_size=10)

    # Restore RNG state
    buf.set_rng_state(saved_state)

    # Resample
    batch1_reproduced, _ = buf.sample_batch(batch_size=10)
    batch2_reproduced, _ = buf.sample_batch(batch_size=10)

    # Verify exact match
    np.testing.assert_array_equal(batch1["game_ids"], batch1_reproduced["game_ids"])
    np.testing.assert_array_equal(batch1["planes"], batch1_reproduced["planes"])
    np.testing.assert_array_equal(batch2["game_ids"], batch2_reproduced["game_ids"])
    np.testing.assert_array_equal(batch2["planes"], batch2_reproduced["planes"])

    # Verify snapshot includes rng_state
    snap = buf.snapshot()
    assert "rng_state" in snap
    assert "generator_state" in snap["rng_state"]

    # Verify restoring via snapshot dict
    buf.set_rng_state(snap)


# ===========================================================================
# ZC-198: Pipelined evaluate_planes_batch leaves stale first_arrival_time
# ===========================================================================


def test_zc198_pipelined_evaluate_planes_batch_resets_stale_arrival_time() -> None:
    """ZC-198: Reset arrival timestamp when batch flushes."""
    client = MockInferenceClient()
    aggregator = WorkerBatchAggregator(client=client, max_batch_size=4, pipelined=True)
    aggregator.start_pipelined_workers()

    try:
        # Submit exactly 4 planes (1 complete batch)
        dummy_planes = np.zeros((4, NUM_PLANES * 64), dtype=np.float32)
        policies, values = aggregator.evaluate_planes_batch(dummy_planes)
        assert policies.shape == (4, NUM_ACTIONS)
        assert values.shape == (4,)

        # After flushing, with no remaining items, first_arrival_time MUST be None
        with aggregator.lock:
            assert aggregator.first_arrival_time is None
            assert len(aggregator.pending) == 0

        # Partial flush through the real path: a follow-up submission that
        # does NOT fill a batch must leave the remaining items pending with
        # first_arrival_time set to THEIR arrival timestamp (not None, not a
        # stale timestamp from the flushed batch). The call blocks until the
        # items are delivered, so drive it from a background thread.
        followup_before = time.perf_counter()
        followup = np.zeros((2, NUM_PLANES * 64), dtype=np.float32)
        followup_thread = threading.Thread(
            target=aggregator.evaluate_planes_batch, args=(followup,), daemon=True
        )
        followup_thread.start()

        deadline = time.time() + 5.0
        while time.time() < deadline:
            with aggregator.lock:
                if len(aggregator.pending) == 2:
                    break
            time.sleep(0.02)

        with aggregator.lock:
            assert len(aggregator.pending) == 2
            deferred_arrival = aggregator.pending[0][3]
            assert followup_before <= deferred_arrival
            assert aggregator.first_arrival_time == deferred_arrival, (
                "first_arrival_time must be the remaining items' own arrival "
                "time after the partial submission"
            )

        # Drain: completing the batch resets the tracker to None again.
        remainder = np.zeros((2, NUM_PLANES * 64), dtype=np.float32)
        aggregator.evaluate_planes_batch(remainder)
        followup_thread.join(timeout=10.0)
        assert not followup_thread.is_alive()
        with aggregator.lock:
            assert aggregator.first_arrival_time is None
            assert len(aggregator.pending) == 0

    finally:
        aggregator.stop()


# ===========================================================================
# ZC-199: MetricsTracker CSV initialization acquires file lock
# ===========================================================================


def test_zc199_metrics_tracker_csv_lock(tmp_path: Path, monkeypatch) -> None:
    """ZC-199: telemetry CSV header creation runs under the cross-process
    artifact lock (creation AND reopen/upgrade paths)."""
    import contextlib

    import python.common.artifacts as artifacts_mod

    csv_file = tmp_path / "telemetry.csv"

    acquired: list = []
    real_lock = artifacts_mod.artifact_lock

    @contextlib.contextmanager
    def _spy_lock(target, *, timeout=0.0, owner="", poll_interval=0.05):
        acquired.append((str(target), owner))
        with real_lock(target, timeout=timeout, owner=owner, poll_interval=poll_interval):
            yield

    monkeypatch.setattr(artifacts_mod, "artifact_lock", _spy_lock)

    # Initialize tracker: header creation must hold the artifact lock.
    tracker = MetricsTracker(csv_path=csv_file)
    assert acquired, "_init_csv must acquire the artifact file lock (ZC-199)"
    assert acquired[0][1] == "telemetry-csv-init"
    assert acquired[0][0] == str(csv_file)

    # Verify CSV file was created with header
    assert csv_file.exists()
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert "timestamp" in header
        assert "step" in header
        assert "games_per_hour" in header

    # Reopen / upgrade path must re-acquire the lock.
    tracker._init_csv()
    assert len(acquired) == 2, "the upgrade path must also run under the file lock"

    # Rows still write correctly.
    tracker.log_step(step=10, buffer_size=100)
    assert tracker.rows_written == 1

    with open(csv_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
        assert len(lines) == 2  # header + 1 data row


# ===========================================================================
# ZC-200: Deferred requests preserve original arrival timestamp
# ===========================================================================


class _GatedInferenceClient:
    """Inference client whose evaluate_leaves blocks on a gate event, so a
    dispatched batch can be held in-flight while the test observes the
    deferred item's bookkeeping."""

    def __init__(self) -> None:
        self.gate = threading.Event()
        self.model_version = 1
        self.in_flight = 0

    def evaluate_leaves(self, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        self.in_flight += 1
        try:
            self.gate.wait(timeout=10.0)
        finally:
            self.in_flight -= 1
        n = states.shape[0]
        policy_logits = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
        policy_logits[:, 0] = 1.0
        value_logits = np.zeros((n, 3), dtype=np.float32)
        value_logits[:, 0] = 2.0
        return policy_logits, value_logits, self.model_version


def test_zc200_deferred_requests_preserve_arrival_time() -> None:
    """ZC-200: through the real pipelined evaluate_planes_batch path, when a
    submission dispatches a full batch while a later row waits in pending,
    the aggregator's first_arrival_time is the REMAINING row's own arrival
    timestamp — not a fresh perf_counter() and not the flushed batch's."""
    client = _GatedInferenceClient()
    aggregator = WorkerBatchAggregator(
        client=client, max_batch_size=4, max_wait_ms=5_000.0, pipelined=True
    )
    aggregator.start_pipelined_workers()

    try:
        # 5 rows in ONE real call: the first 4 form a dispatched batch, the
        # 5th stays pending with its own arrival time. The call blocks until
        # all 5 results arrive, so drive it from a background thread.
        batch = np.zeros((5, NUM_PLANES * 64), dtype=np.float32)
        worker_thread = threading.Thread(
            target=aggregator.evaluate_planes_batch, args=(batch,), daemon=True
        )
        worker_thread.start()

        # Wait until the full batch left pending and reached the gated client.
        deadline = time.time() + 5.0
        while time.time() < deadline:
            with aggregator.lock:
                pending_empty = len(aggregator.pending) == 1
            if pending_empty and client.in_flight >= 1:
                break
            time.sleep(0.02)

        with aggregator.lock:
            assert len(aggregator.pending) == 1
            deferred_arrival = aggregator.pending[0][3]
            # ZC-200 contract: the tracker holds the DEFERRED row's own
            # arrival time (the capacity flush reassigned it there), never a
            # fresh perf_counter() taken at dispatch.
            assert aggregator.first_arrival_time == deferred_arrival, (
                "first_arrival_time must equal the remaining item's own "
                "arrival time; resetting it at dispatch is the ZC-200 "
                "starvation bug"
            )

        # Complete the deferred row by filling its batch from the main
        # thread: the capacity flush dispatches all 4 and the background
        # caller finishes.
        client.gate.set()
        remainder = np.zeros((3, NUM_PLANES * 64), dtype=np.float32)
        aggregator.evaluate_planes_batch(remainder)
        worker_thread.join(timeout=10.0)
        assert not worker_thread.is_alive()

        with aggregator.lock:
            assert len(aggregator.pending) == 0
            assert aggregator.first_arrival_time is None

    finally:
        client.gate.set()
        aggregator.stop()


# ===========================================================================
# ZC-243: Inconsistent RNG backends across GPU cache and ring buffer tiers
# ===========================================================================


def test_zc243_consistent_rng_backend_across_tiers(tmp_path: Path) -> None:
    """ZC-243: Standardize on a dedicated torch.Generator across GPU cache and ring buffer."""
    buf = ReplayBuffer(
        buffer_dir=tmp_path / "buf_det",
        capacity=100,
        in_memory=True,
        seed=999,
        gpu_cache_capacity=50,
    )

    # 1. Generator is dedicated torch.Generator
    assert isinstance(buf.generator, torch.Generator)
    assert buf.gpu_cache is not None
    assert isinstance(buf.gpu_cache.generator, torch.Generator)

    # 2. Both tiers share or standardize on the same dedicated torch.Generator
    assert buf.gpu_cache.generator is buf.generator

    # 3. Add positions to both ring and cache
    positions = [_make_pos(game_id=i + 1, version=1) for i in range(50)]
    buf.add_positions(positions)

    # Save generator state
    init_state = buf.get_rng_state()

    # Sample batch from ring and cache
    sample_ring = buf.sample_batch(10)
    sample_gpu = buf.gpu_cache.sample_batch(10)

    # Reset generator state
    buf.set_rng_state(init_state)

    # Resample and verify identical sequence
    sample_ring_2 = buf.sample_batch(10)
    sample_gpu_2 = buf.gpu_cache.sample_batch(10)

    np.testing.assert_array_equal(sample_ring[0]["game_ids"], sample_ring_2[0]["game_ids"])
    torch.testing.assert_close(sample_gpu["game_ids"], sample_gpu_2["game_ids"])
