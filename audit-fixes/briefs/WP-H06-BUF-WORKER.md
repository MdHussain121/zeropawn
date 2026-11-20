# Brief for WP-H06-BUF-WORKER

### ZC-075 — TOCTOU race on `write_head` in `GpuResidentReplayCache.add_positions`
- **Severity** High | **Confidence** CONFIRMED | **Section** BUF
- **Locus** `python/selfplay/replay_buffer.py:2240-2252`
- **Invariant** Replay buffer write index updates and buffer writes must be atomic under multi-threaded worker insertions.
- **Reproduction** With 24 self-play threads calling `buffer.add_positions()` concurrently, thread A reads `write_head = 100`, is preempted, and thread B reads `write_head = 100`. Both threads write to the same buffer slot, overwriting records, and increment `write_head` incorrectly, leaving uninitialized gaps in the ring buffer.
- **Why tests miss it** Buffer unit tests call `add_positions` sequentially.
- **Fix** Enclose the entire write index calculation and slice copy inside a threading lock `with self._lock:`.
- **Merged from** BUF-01

---

### ZC-076 — `ring_uniform` policy oversamples GPU cache rows by 2.26x
- **Severity** High | **Confidence** CONFIRMED | **Section** BUF
- **Locus** `python/selfplay/replay_buffer.py:2280-2295`
- **Invariant** Uniform replay buffer sampling must sample all positions in the buffer with equal probability.
- **Reproduction** Configure `GpuResidentReplayCache` with a 100,000 capacity ring buffer and a 20,000 row GPU cache. `ring_uniform` sampling samples 50% of batches from the GPU cache and 50% from the main ring buffer. A position in the GPU cache has a probability `0.5 / 20000 = 2.5e-5` of being sampled, while a position in the ring buffer has `0.5 / 80000 = 6.25e-6` ($4\times$ lower probability).
- **Why tests miss it** Tests verify that sampled values are within bounds, not statistical uniformity across storage tiers.
- **Fix** Sample uniformly across the total buffer capacity $N$ and map indices to storage tiers based on physical location.
- **Merged from** BUF-02

---

### ZC-077 — `in_memory=True` buffer `close()` fails to flush to disk
- **Severity** High | **Confidence** CONFIRMED | **Section** BUF
- **Locus** `python/selfplay/replay_buffer.py:2360-2372`
- **Invariant** Closing an in-memory replay buffer must persist all resident samples to backing disk arrays.
- **Reproduction** Create a replay buffer with `in_memory=True`, add 10,000 self-play positions, and call `buffer.close()`. The `close()` method terminates background workers and unlinks temporary structures without copying the modified in-memory NumPy arrays back to `planes.bin`, `visits.bin`, etc. All self-play games generated during the run are lost.
- **Why tests miss it** Test scripts keep the buffer object alive in memory until the end of the test process.
- **Fix** Call `self.flush_to_disk()` inside `close()` before releasing in-memory array handles.
- **Merged from** BUF-03

---

### ZC-078 — `WorkerBatchAggregator.stop()` abandons requests in queues, hanging for 60s
- **Severity** High | **Confidence** CONFIRMED | **Section** WORKER
- **Locus** `python/selfplay/worker.py:530-545`
- **Invariant** Aggregator shutdown must notify and release all pending worker requests immediately.
- **Reproduction** Call `aggregator.stop()` while worker threads have unfulfilled inference requests pending in `gpu_queue`. Line 535 sets `self._running = False` and joins the dispatcher thread. The dispatcher exits without setting the completion events for queued worker requests. Worker threads hang waiting on `event.wait()` until the 60-second client timeout expires.
- **Why tests miss it** Tests call `stop()` only after all worker games have finished.
- **Fix** In `stop()`, iterate through all pending request items in `gpu_queue` and set their `Event` with an exception sentinel.
- **Merged from** WORKER-01

---

### ZC-079 — Uncaught exception in `position_sink` kills game runner thread permanently
- **Severity** High | **Confidence** CONFIRMED | **Section** WORKER / SOAK
- **Locus** `python/selfplay/worker.py:1434-1436`
- **Invariant** External callback failures must not terminate worker game runner threads.
- **Reproduction** Pass a `position_sink` callback to `SelfPlayWorker` that raises an exception (e.g. disk full `OSError` or validation error). The call at line 1434 is outside the inner `try...except` block in `_game_runner_loop()`. The exception unwinds and terminates the thread. As threads encounter sink errors, worker capacity silently drops to 0.
- **Why tests miss it** Test fixtures use trivial in-memory sink callbacks that never raise.
- **Fix** Wrap `self.position_sink` in a `try...except Exception` block, log the error, and continue the game loop.
- **Merged from** WORKER-02, SOAK-02

---
