"""WP5b regression tests (S17-F07 remainder): WorkerBatchAggregator must
expose a public telemetry API so the measurement layer stops relying on
private internals.

WP3 landed the UCIEngine half (eval_callbacks accessor, commit facee20) and
deferred the WorkerBatchAggregator piece: the bench scripts reset eight
private counter attributes inline (bench_selfplay), mutate batching config
attributes directly (benchmark_batch_sizes) and poke the private ``pending``
list with a stale tuple contract (bench_dispatcher_ceiling — the S17-F01
IndexError). The aggregator now provides ``reset_window_counters()``,
``snapshot_counters()``, ``set_batching_limits()`` and the
``submit_synthetic()`` path, and the bench scripts use them.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from python.selfplay.worker import InferenceError, PendingEvaluation, WorkerBatchAggregator


PLANES = (np.zeros((32, 8, 8))).astype(np.float32)


class _StubClient:
    """Records evaluate_leaves calls; returns fixed logits (no MLH channel)."""

    def __init__(self, fail: bool = False):
        self.calls: list = []
        self.fail = fail

    def evaluate_leaves(self, states):
        self.calls.append(np.asarray(states))
        if self.fail:
            raise RuntimeError("stub inference failure")
        n = states.shape[0]
        p_logits = np.zeros((n, 4672), dtype=np.float32)
        w_logits = np.tile(np.array([[1.0, 0.0, -1.0]], dtype=np.float32), (n, 1))
        return p_logits, w_logits, 1


def test_submit_synthetic_delivers_result_via_public_contract():
    agg = WorkerBatchAggregator(client=_StubClient(), max_batch_size=4)
    handles = [agg.submit_synthetic(PLANES) for _ in range(3)]
    # Below max_batch_size nothing flushes yet: the requests sit pending and
    # the handles are undelivered (no dispatcher thread in this test).
    assert all(not h.event.is_set() for h in handles)

    # Crossing the capacity threshold flushes inline on the submitting thread.
    handles.append(agg.submit_synthetic(PLANES))
    assert all(h.event.is_set() for h in handles)

    for h in handles:
        policy, value = h.result()
        assert isinstance(policy, np.ndarray)
        assert policy.dtype == np.float32 and policy.shape == (4672,)
        # value = P(win) - P(loss) for the fixed WDL logits
        e = np.exp(np.array([1.0, 0.0, -1.0]))
        probs = e / e.sum()
        assert value == pytest.approx(float(probs[0] - probs[2]), abs=1e-6)
    snap = agg.snapshot_counters()
    assert snap["flush_capacity_count"] == 1


def test_submit_synthetic_batched_through_dispatcher_loop():
    """The public path works with the real timeout-flush dispatcher thread
    (partial batches below max_batch_size are flushed by the dispatcher)."""
    agg = WorkerBatchAggregator(client=_StubClient(), max_batch_size=16, max_wait_ms=1.5)
    disp = threading.Thread(target=agg.dispatcher_loop, daemon=True)
    disp.start()
    try:
        handles = [agg.submit_synthetic(PLANES) for _ in range(5)]
        assert all(h.wait(timeout=10.0) for h in handles)
        for h in handles:
            policy, value = h.result()
            assert policy.shape == (4672,)
    finally:
        agg.stop()
        disp.join(timeout=5.0)
    assert not disp.is_alive()
    assert agg.snapshot_counters()["flush_timeout_count"] >= 1


def test_submit_synthetic_fails_closed_on_inference_error():
    agg = WorkerBatchAggregator(client=_StubClient(fail=True), max_batch_size=1)
    handle = agg.submit_synthetic(PLANES)
    assert handle.wait(timeout=10.0)
    with pytest.raises(RuntimeError, match="stub inference failure"):
        handle.result()
    # A failed inference must NOT be reported as a neutral evaluation.
    assert handle.res_box[0] is None or isinstance(handle.res_box[0], BaseException)


def test_submit_synthetic_raises_timeout_before_delivery():
    agg = WorkerBatchAggregator(client=_StubClient(), max_batch_size=64)
    handle = agg.submit_synthetic(PLANES)
    with pytest.raises(TimeoutError):
        handle.result()
    agg.stop()


def test_reset_window_counters_zeroes_all_telemetry():
    agg = WorkerBatchAggregator(client=_StubClient(fail=True), max_batch_size=1)
    handle = agg.submit_synthetic(PLANES)
    assert handle.wait(timeout=10.0)
    snap = agg.snapshot_counters()
    # The failed flush must be visible in the public snapshot...
    assert snap["failed_flushes"] == 1
    assert snap["inference_failure_count"] == 1
    # ...and the public reset must zero every counter again.
    agg.reset_window_counters()
    zeroed = agg.snapshot_counters()
    for key, val in zeroed.items():
        if key == "last_model_version":
            continue
        assert val == 0, f"counter {key} not reset: {val}"


def test_snapshot_counters_returns_a_copy():
    agg = WorkerBatchAggregator(client=_StubClient(), max_batch_size=1)
    agg.flush_timeout_count = 3
    snap = agg.snapshot_counters()
    assert snap["flush_timeout_count"] == 3
    snap["flush_timeout_count"] = 99
    assert agg.snapshot_counters()["flush_timeout_count"] == 3


def test_set_batching_limits_updates_public_knobs():
    agg = WorkerBatchAggregator(client=_StubClient(), max_batch_size=8, max_wait_ms=2.0)
    agg.set_batching_limits(max_batch_size=7, max_wait_ms=5.0)
    assert agg.max_batch_size == 7
    assert agg.max_wait_sec == pytest.approx(0.005)
    with pytest.raises(ValueError):
        agg.set_batching_limits(max_batch_size=0)
    with pytest.raises(ValueError):
        agg.set_batching_limits(max_wait_ms=-1.0)


def test_set_batching_limits_refused_in_deterministic_mode():
    agg = WorkerBatchAggregator(client=_StubClient(), deterministic=True)
    assert agg.max_batch_size == 1
    with pytest.raises(ValueError, match="deterministic"):
        agg.set_batching_limits(max_batch_size=16)


def test_pending_evaluation_result_contract():
    handle = PendingEvaluation()
    with pytest.raises(TimeoutError):
        handle.result()
    handle.res_box[0] = np.zeros(4, dtype=np.float32)
    handle.res_box[1] = 0.25
    handle.event.set()
    policy, value = handle.result()
    assert policy.shape == (4,) and value == pytest.approx(0.25)
    # Error delivery path
    handle2 = PendingEvaluation()
    handle2.res_box[2] = InferenceError("boom")
    handle2.event.set()
    with pytest.raises(InferenceError, match="boom"):
        handle2.result()
