"""WP5b regression test (S17-F01): the dispatcher-ceiling bench stub must use
the production aggregator contract.

``scripts/bench_dispatcher_ceiling.py``'s StubGameWorker appended 3-tuples
``(state, box[2 slots], event)`` directly into ``WorkerBatchAggregator.pending``,
but the aggregator contract (since ZC-149 added queue-wait telemetry) is
4-tuples ``(state, res_box[4 slots], evt, arrival_time)``. Any flush that left
items pending executed ``self.first_arrival_time = self.pending[0][3]`` ->
IndexError, and ``_flush_batch`` also writes ``item[1][3]`` (moves_left),
out of range on the 2-slot boxes. With 24 games x K=8 (192 pending vs
max_batch 128) leftover-pending flushes are guaranteed: the script could not
run at all. The stub now issues its bursts through the public
``submit_synthetic`` path (S17-F07), so it tracks the production contract by
construction.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import scripts.bench_dispatcher_ceiling as bdc  # noqa: E402
from python.selfplay.worker import WorkerBatchAggregator  # noqa: E402


class _InstantClient:
    def evaluate_leaves(self, states):
        n = states.shape[0]
        return (
            np.zeros((n, 4672), dtype=np.float32),
            np.zeros((n, 3), dtype=np.float32),
            1,
        )


def test_stub_worker_runs_bursts_against_production_aggregator_contract():
    """The REAL StubGameWorker.run must complete bursts of K requests through
    the dispatcher without the pending-contract IndexError. Pre-fix the
    dispatcher thread died on the first 4-tuple read and the stub recorded
    zero completed latencies (only 10 s timeouts)."""
    agg = WorkerBatchAggregator(client=_InstantClient(), max_batch_size=16, max_wait_ms=1.5)
    disp = threading.Thread(target=agg.dispatcher_loop, daemon=True)
    disp.start()
    worker = bdc.StubGameWorker(
        thread_id=0,
        aggregator=agg,
        burst_k=8,
        dummy_state=np.zeros((32, 8, 8), dtype=np.float32),
        duration_sec=0.3,
        measure_from=0.0,
    )
    try:
        worker.run()  # inline (no extra thread) so failures are observable
        # The dispatcher must have survived the run (pre-fix it died with
        # IndexError: tuple index out of range on pending[0][3]).
        assert disp.is_alive(), "dispatcher thread died while flushing stub bursts"
    finally:
        agg.stop()
        disp.join(timeout=5.0)

    assert worker.total_requests > 0, "stub issued no requests"
    assert worker.latencies_ms, "stub recorded no completed request latencies"
    assert worker.timed_out_requests == 0, (
        f"{worker.timed_out_requests} requests never completed (dropped by a "
        "broken dispatcher/contract)"
    )
