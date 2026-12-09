"""Unit tests verifying fixes for Work Package WP-H06-BUF-WORKER.

Owned issues:
- ZC-075: TOCTOU race on write_head in GpuResidentReplayCache.add_positions
- ZC-076: ring_uniform policy oversamples GPU cache rows by 2.26x
- ZC-077: in_memory=True buffer close() fails to flush to disk
- ZC-078: WorkerBatchAggregator.stop() abandons requests in queues, hanging for 60s
- ZC-079: Uncaught exception in position_sink kills game runner thread permanently
"""

import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from python.constants import NUM_ACTIONS, NUM_PLANES
from python.selfplay.replay_buffer import (
    GpuResidentReplayCache,
    ReplayBuffer,
)
from python.selfplay.worker import (
    InferenceError,
    SavedPosition,
    WorkerBatchAggregator,
)


def test_zc075_concurrent_write_head_race():
    """ZC-075: Verify that multi-threaded concurrent add_positions on GpuResidentReplayCache

    is thread-safe, does not corrupt write_head, and correctly updates total_added and size.
    """
    cache = GpuResidentReplayCache(capacity=1000, in_channels=NUM_PLANES, device="cpu")
    num_threads = 10
    calls_per_thread = 50
    batch_size = 5

    def worker():
        for _ in range(calls_per_thread):
            planes = torch.zeros((batch_size, NUM_PLANES, 8, 8))
            visits = torch.zeros((batch_size, NUM_ACTIONS))
            outcomes = torch.zeros((batch_size,), dtype=torch.long)
            full = torch.zeros((batch_size,), dtype=torch.bool)
            cache.add_positions(planes, visits, outcomes, full)

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    expected_total = num_threads * calls_per_thread * batch_size  # 2500
    assert cache.total_added == expected_total
    assert cache.size == 1000
    assert cache.write_head == expected_total % 1000  # 500


def test_zc076_ring_uniform_sampling_distribution():
    """ZC-076: Verify that ring_uniform sampling draws uniformly from both GPU cache rows

    and ring-only rows with ~1.0x ratio, eliminating the 2.26x oversampling bias.
    """
    with tempfile.TemporaryDirectory() as td:
        buf = ReplayBuffer(buffer_dir=td, capacity=100, in_memory=True)
        buf.enable_gpu_cache(capacity=20, device="cpu")

        # Add 100 distinct positions, each with unique game_id (1..100)
        for i in range(100):
            p = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
            v = np.zeros(NUM_ACTIONS, dtype=np.float32)
            v[0] = 1.0
            rec = SavedPosition(p, v, 0, True, 100, i + 1)
            buf.add_positions([rec])

        np_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        try:
            np.random.seed(0)
            torch.manual_seed(0)
            # Newest 20: game_ids 81..100 (resident in GPU cache)
            # Older 80: game_ids 1..80 (resident in ring buffer)
            counts = np.zeros(101, dtype=int)
            num_samples = 2000
            batch_size = 10
            for _ in range(num_samples):
                batch, _ = buf.sample_batch_tensors(batch_size=batch_size, device="cpu")
                gids = batch["game_ids"].cpu().numpy()
                for gid in gids:
                    counts[gid] += 1
        finally:
            np.random.set_state(np_state)
            torch.random.set_rng_state(torch_state)

        cache_avg = float(counts[81:101].mean())
        ring_avg = float(counts[1:81].mean())

        # Expected ratio is 1.00x; allow a statistical bound [0.80, 1.20]
        # (Historical flawed behavior was 2.26x)
        ratio = cache_avg / ring_avg
        assert 0.80 <= ratio <= 1.20, (
            f"Expected ~1.00x uniform ratio, got {ratio:.2f}x (cache_avg={cache_avg}, ring_avg={ring_avg})"
        )


def test_zc077_in_memory_close_flushes_to_disk():
    """ZC-077: Verify that in_memory=True buffer flushes all resident arrays to disk on close()."""
    with tempfile.TemporaryDirectory() as td:
        buf = ReplayBuffer(buffer_dir=td, capacity=100, in_memory=True)
        planes = [np.ones((NUM_PLANES, 8, 8), dtype=np.float32) * ((i + 1) / 10.0) for i in range(5)]
        visits = [np.zeros(NUM_ACTIONS, dtype=np.float32) for _ in range(5)]
        for v in visits:
            v[0] = 1.0
        records = [
            SavedPosition(p, v, 0, True, 1, 100 + i)
            for i, (p, v) in enumerate(zip(planes, visits))
        ]
        buf.add_positions(records)
        expected_sum = float(buf.planes[:5].sum())
        assert buf.size == 5

        # Close must flush in-memory data to disk
        buf.close()

        # Reopen with in_memory=False to read directly from disk memmaps
        buf2 = ReplayBuffer(buffer_dir=td, capacity=100, in_memory=False)
        assert buf2.size == 5
        assert np.isclose(float(buf2.planes[:5].sum()), expected_sum)
        assert list(buf2.game_ids[:5]) == [100, 101, 102, 103, 104]
        buf2.close()


def test_zc078_aggregator_stop_drains_queues():
    """ZC-078: Verify that WorkerBatchAggregator.stop() immediately fails all pending

    requests stranded in gpu_queue and delivery_queue instead of letting waiters hang.
    """
    class MockClient:
        def evaluate_leaves(self, states):
            time.sleep(10)
            return np.zeros((len(states), 4672)), np.zeros((len(states), 3)), 1

    agg = WorkerBatchAggregator(
        client=MockClient(), max_batch_size=8, max_wait_ms=2000.0, pipelined=True
    )

    # Stranded request in gpu_queue
    res_box_gpu = [None, None, None]
    evt_gpu = threading.Event()
    batch_gpu = [(np.zeros((NUM_PLANES, 8, 8), dtype=np.float32), res_box_gpu, evt_gpu)]
    agg.gpu_queue.put(batch_gpu)

    # Stranded request in delivery_queue
    res_box_del = [None, None, None]
    evt_del = threading.Event()
    batch_del = [(np.zeros((NUM_PLANES, 8, 8), dtype=np.float32), res_box_del, evt_del)]
    agg.delivery_queue.put((batch_del, np.zeros((1, 4672)), np.zeros((1, 3)), 0.0))

    agg.stop()

    # Both events must be set immediately
    assert evt_gpu.is_set(), "Event for request in gpu_queue was not set by stop()"
    assert evt_del.is_set(), "Event for request in delivery_queue was not set by stop()"
    assert isinstance(res_box_gpu[2], InferenceError)
    assert isinstance(res_box_del[2], InferenceError)


def test_zc079_position_sink_exception_survived(tmp_path):
    """ZC-079: Verify that an exception in position_sink does not crash the worker thread."""
    from python.model.chess_net import ChessNet
    from python.selfplay.inference_server import InferenceServer
    from python.selfplay.client import DirectInferenceClient
    from python.selfplay.worker import SelfPlayWorker

    dummy_p = tmp_path / "dummy_model.pt"
    model = ChessNet(num_blocks=2, num_filters=32)
    torch.save(
        {"model": model.state_dict(), "num_blocks": 2, "num_filters": 32, "step": 1},
        dummy_p,
    )
    server = InferenceServer(checkpoint_path=str(dummy_p))
    client = DirectInferenceClient(server)

    sink_calls = []

    def failing_sink(positions, summary):
        sink_calls.append(summary.game_id)
        if len(sink_calls) == 1:
            raise OSError("Simulated disk full in position_sink")

    worker = SelfPlayWorker(
        worker_id=99,
        client=client,
        num_concurrent_games=1,
        game_type="chess",
        full_search_sims=5,
        fast_search_sims=2,
        full_search_prob=0.0,
        max_plies=6,
        position_sink=failing_sink,
    )

    worker.start()

    # The game runner thread should survive the exception on game 1 and proceed to game 2
    timeout = 20.0
    start = time.time()
    while len(sink_calls) < 2 and (time.time() - start) < timeout:
        time.sleep(0.2)

    worker.stop()

    assert len(sink_calls) >= 2, (
        f"Worker thread died after sink exception! Only completed {len(sink_calls)} call(s)."
    )

