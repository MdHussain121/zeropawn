"""Tests for WP-H07-INFRA remediation: ZC-080, ZC-081, ZC-082, ZC-083.

Covers:
- ZC-080: IPC transaction alignment via monotonic request_id tagging.
- ZC-081: CUDA OOM drains pending queue and notifies all queued workers.
- ZC-082: ShmInferenceClient & DirectInferenceClient check negative model_version sentinel.
- ZC-083: Worker requests larger than max_batch_size are chunked without spinning.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from typing import Dict, List
import numpy as np
import pytest
import torch

from python.constants import NUM_PLANES
from python.model.chess_net import ChessNet
from python.selfplay.client import DirectInferenceClient, ShmInferenceClient
from python.selfplay.inference_server import InferenceServer, run_inference_server_process
from python.selfplay.ipc import SharedMemoryPool, WorkerSlotAllocator


def _get_unique_shm_prefix(tag: str) -> str:
    return f"zp_test_{tag}_{os.getpid()}_{time.time_ns()}"


def test_zc082_shm_client_raises_on_negative_version():
    """ZC-082: ShmInferenceClient raises RuntimeError when model_version < 0."""
    shm_prefix = _get_unique_shm_prefix("zc082")
    shm_pool = SharedMemoryPool(name_prefix=shm_prefix, capacity=64, create=True)
    req_q = queue.Queue()
    comp_event = threading.Event()
    client = ShmInferenceClient(
        worker_id=0,
        shm_pool=shm_pool,
        request_queue=req_q,
        completion_event=comp_event,
        slot_range=range(0, 32),
    )

    def responder():
        msg = req_q.get(timeout=5)
        worker_id, slot_indices, req_id = msg
        shm_pool.versions[slot_indices] = -1
        shm_pool.req_ids[slot_indices] = req_id
        comp_event.set()

    t = threading.Thread(target=responder)
    t.start()

    dummy_states = np.zeros((10, NUM_PLANES, 8, 8), dtype=np.float32)
    try:
        with pytest.raises(RuntimeError, match="Inference server encountered an error"):
            client.evaluate_leaves(dummy_states, timeout=5.0)
    finally:
        t.join(timeout=2)
        shm_pool.cleanup()


def test_zc082_direct_client_raises_on_negative_version():
    """ZC-082: DirectInferenceClient raises RuntimeError when server returns version < 0."""
    class FakeServer:
        def predict_batch(self, states):
            n = states.shape[0]
            return np.zeros((n, 4672), dtype=np.float32), np.zeros((n, 3), dtype=np.float32), -1

    client = DirectInferenceClient(FakeServer())
    dummy_states = np.zeros((4, NUM_PLANES, 8, 8), dtype=np.float32)
    with pytest.raises(RuntimeError, match="Inference server encountered an error"):
        client.evaluate_leaves(dummy_states)


def test_zc080_timeout_transaction_alignment():
    """ZC-080: Client timeout does not desynchronize IPC sequence; mismatched responses are discarded."""
    shm_prefix = _get_unique_shm_prefix("zc080")
    shm_pool = SharedMemoryPool(name_prefix=shm_prefix, capacity=64, create=True)
    req_q = queue.Queue()
    comp_event = threading.Event()
    client = ShmInferenceClient(
        worker_id=0,
        shm_pool=shm_pool,
        request_queue=req_q,
        completion_event=comp_event,
        slot_range=range(0, 32),
    )

    states_req1 = np.ones((8, NUM_PLANES, 8, 8), dtype=np.float32) * 1.0
    states_req2 = np.ones((8, NUM_PLANES, 8, 8), dtype=np.float32) * 2.0

    # 1. Send Request 1 with very short timeout so it times out
    with pytest.raises(TimeoutError):
        client.evaluate_leaves(states_req1, timeout=0.02)

    # Verify request 1 was placed in queue
    msg1 = req_q.get(timeout=2)
    w_id1, slots1, req_id1 = msg1
    assert req_id1 == 1

    # Server finishes request 1 later: sets req_ids = 1, policy = 1.0, versions = 1
    shm_pool.policy[slots1] = 1.0
    shm_pool.versions[slots1] = 1
    shm_pool.req_ids[slots1] = req_id1
    comp_event.set()  # Signal stale completion

    # 2. Worker sends Request 2 in background while fake server processes it
    def delayed_responder():
        # Get request 2
        msg2 = req_q.get(timeout=5)
        w_id2, slots2, req_id2 = msg2
        assert req_id2 == 2
        time.sleep(0.05)  # small delay so client first wakes up on stale comp_event
        # Server writes results for request 2
        shm_pool.policy[slots2] = 2.0
        shm_pool.versions[slots2] = 2
        shm_pool.req_ids[slots2] = req_id2
        comp_event.set()

    t = threading.Thread(target=delayed_responder)
    t.start()

    try:
        p2, w2, v2 = client.evaluate_leaves(states_req2, timeout=5.0)
        # Should have discarded request 1's response (1.0) and returned request 2's response (2.0)
        assert v2 == 2
        assert np.allclose(p2, 2.0)
    finally:
        t.join(timeout=2)
        shm_pool.cleanup()


def test_zc081_cuda_oom_notifies_queued_workers():
    """ZC-081: CUDA OOM failure drains pending queue and notifies all queued workers."""
    shm_prefix = _get_unique_shm_prefix("zc081")
    capacity = 128
    shm_pool = SharedMemoryPool(name_prefix=shm_prefix, capacity=capacity, create=True)

    req_q = queue.Queue()
    worker_events = {
        0: threading.Event(),
        1: threading.Event(),
        2: threading.Event(),
    }
    stop_event = threading.Event()

    # Create dummy model for inference server
    model = ChessNet(num_blocks=2, num_filters=32)

    # Mock server that raises CUDA OOM on predict_batch
    oom_raised = threading.Event()

    def mock_predict_batch(self, states):
        oom_raised.set()
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    # Queue request for worker 0 (executing batch)
    slots_w0 = list(range(0, 16))
    req_q.put((0, slots_w0, 1))

    # Queue request for worker 1 and worker 2 (sitting in queue while OOM occurs)
    slots_w1 = list(range(16, 32))
    slots_w2 = list(range(32, 48))
    req_q.put((1, slots_w1, 1))
    req_q.put((2, slots_w2, 1))

    # Run server process loop in a background thread
    server_thread = threading.Thread(
        target=run_inference_server_process,
        kwargs=dict(
            shm_pool_prefix=shm_prefix,
            capacity=capacity,
            in_channels=NUM_PLANES,
            height=8,
            width=8,
            num_actions=4672,
            request_queue=req_q,
            worker_events=worker_events,
            stop_event=stop_event,
            min_batch_size=16,
            max_batch_size=64,
            max_wait_ms=10.0,
        ),
    )
    # Monkey-patch InferenceServer creation inside the process/thread:
    # Since run_inference_server_process creates its own InferenceServer,
    # let's monkeypatch InferenceServer.predict_batch globally during this test
    orig_predict = InferenceServer.predict_batch
    InferenceServer.predict_batch = mock_predict_batch

    try:
        server_thread.start()

        # All three workers should receive notification without hanging
        assert worker_events[0].wait(timeout=5.0), "Worker 0 hung after CUDA OOM!"
        assert worker_events[1].wait(timeout=5.0), "Worker 1 hung after CUDA OOM!"
        assert worker_events[2].wait(timeout=5.0), "Worker 2 hung after CUDA OOM!"

        # All slots should have version -1
        assert (shm_pool.versions[slots_w0] == -1).all()
        assert (shm_pool.versions[slots_w1] == -1).all()
        assert (shm_pool.versions[slots_w2] == -1).all()

        # Stop server before probing client-side ZC-082 check so no fresh OOM
        # request can confound the stale-slot version == -1 sentinel read.
        InferenceServer.predict_batch = orig_predict
        stop_event.set()
        req_q.put("STOP")
        server_thread.join(timeout=5)
        assert not server_thread.is_alive()
        oom_raised.clear()

        # Clients reading the server-written -1 sentinel raise RuntimeError (ZC-082).
        # Responder only echoes req_id and signals completion without touching
        # shm_pool.versions, proving the -1 came from the earlier OOM drain.
        c0 = ShmInferenceClient(0, shm_pool, req_q, worker_events[0], range(0, 16))

        def _ack_without_overwriting_version():
            _, slot_indices, req_id = req_q.get(timeout=2.0)
            shm_pool.req_ids[slot_indices] = req_id
            worker_events[0].set()

        ack_thread = threading.Thread(target=_ack_without_overwriting_version)
        ack_thread.start()
        try:
            with pytest.raises(RuntimeError, match="model_version=-1"):
                c0.evaluate_leaves(np.zeros((16, NUM_PLANES, 8, 8), dtype=np.float32), timeout=2.0)
        finally:
            ack_thread.join(timeout=2)
        assert not oom_raised.is_set()

    finally:
        InferenceServer.predict_batch = orig_predict
        stop_event.set()
        if server_thread.is_alive():
            req_q.put("STOP")
            server_thread.join(timeout=5)
        shm_pool.cleanup()


def test_zc083_request_larger_than_max_batch_size_chunked():
    """ZC-083: Worker request with 128 positions is chunked when max_batch_size = 64."""
    shm_prefix = _get_unique_shm_prefix("zc083")
    capacity = 256
    shm_pool = SharedMemoryPool(name_prefix=shm_prefix, capacity=capacity, create=True)

    req_q = queue.Queue()
    comp_event = threading.Event()
    worker_events = {0: comp_event}
    stop_event = threading.Event()

    batch_sizes_executed: List[int] = []

    def tracking_predict_batch(self, states):
        b = states.shape[0]
        batch_sizes_executed.append(b)
        # Return valid dummy predictions
        p = np.zeros((b, 4672), dtype=np.float32)
        w = np.zeros((b, 3), dtype=np.float32)
        return p, w, 1

    orig_predict = InferenceServer.predict_batch
    InferenceServer.predict_batch = tracking_predict_batch

    server_thread = threading.Thread(
        target=run_inference_server_process,
        kwargs=dict(
            shm_pool_prefix=shm_prefix,
            capacity=capacity,
            in_channels=NUM_PLANES,
            height=8,
            width=8,
            num_actions=4672,
            request_queue=req_q,
            worker_events=worker_events,
            stop_event=stop_event,
            min_batch_size=64,
            max_batch_size=64,
            max_wait_ms=5.0,
        ),
    )

    try:
        server_thread.start()

        client = ShmInferenceClient(
            worker_id=0,
            shm_pool=shm_pool,
            request_queue=req_q,
            completion_event=comp_event,
            slot_range=range(0, 128),
        )

        dummy_128 = np.zeros((128, NUM_PLANES, 8, 8), dtype=np.float32)
        p, w, v = client.evaluate_leaves(dummy_128, timeout=10.0)

        assert p.shape == (128, 4672)
        assert w.shape == (128, 3)
        assert v == 1
        # The 128 request should have been chunked into 2 batches of 64
        assert batch_sizes_executed == [64, 64], f"Expected batches [64, 64], got {batch_sizes_executed}"

    finally:
        InferenceServer.predict_batch = orig_predict
        stop_event.set()
        req_q.put("STOP")
        server_thread.join(timeout=5)
        shm_pool.cleanup()
