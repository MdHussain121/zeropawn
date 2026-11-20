# Audit Fix Report: WP-H06-BUF-WORKER

## ID: ZC-075
- **Locus**: `python/selfplay/replay_buffer.py:450-482`
- **Severity**: High | **Section**: BUF
- **Changes**:
  - Moved write index calculations `start = self.write_head` and `end = start + n` inside the `with self._lock:` critical section in `GpuResidentReplayCache.add_positions()`.
- **Why it resolves the finding**:
  - Previously, `start = self.write_head` and `end = start + n` were evaluated outside `self._lock`. When multiple self-play threads added positions concurrently, they could evaluate `start` and `end` on the same stale `write_head` before locking, causing concurrent overwrites and index corruption (e.g. `RuntimeError: The size of tensor a must match the size of tensor b`).
  - With calculation, tensor slicing, and pointer advancement enclosed in `with self._lock:`, insertions are strictly atomic and serialized.
- **Verification evidence**:
  - Multi-threaded concurrent insertion test (10 threads, 50 flushes of 5 positions each = 2500 positions) in `tests/test_wp_h06_buf_worker.py::test_zc075_concurrent_write_head_race` passed with zero errors, exactly updating `total_added=2500`, `size=1000`, `write_head=500`.
- **Risks**: None. Lock contention is negligible as operations are in-memory tensor copy slices.

---

## ID: ZC-076
- **Locus**: `python/selfplay/replay_buffer.py:521-539`, `2678-2766`
- **Severity**: High | **Section**: BUF
- **Changes**:
  - Added `GpuResidentReplayCache.get_by_indices(indices)` method to retrieve tensor slices by arbitrary indices under cache lock.
  - In `ReplayBuffer.sample_batch_tensors()`, updated the default `selfplay_sampling_policy="ring_uniform"` to draw `sp_indices = self._sample_ring_indices_locked(num_selfplay)` uniformly over all eligible ring buffer positions.
  - For each sampled index, computed its relative insertion age `steps_ago = (self.write_head - 1 - sp_indices) % self.capacity`. If `steps_ago < len(self.gpu_cache)` and the cache is resident on the target device, the row is mapped to `cache_indices = (self.gpu_cache.write_head - 1 - steps_ago) % self.gpu_cache.capacity` and fetched directly from Tier 1 GPU cache with zero PCIe overhead. Otherwise, it is fetched from Tier 2 disk/RAM ring memmap.
- **Why it resolves the finding**:
  - Previously, `_selfplay_source_split` divided `num_selfplay` into `cache_rows` and `ring_rows` based on coverage. `gpu_cache.sample_batch` drew from the newest $K$ rows, while `_sample_ring_indices_locked` drew from all $N$ rows. This resulted in the newest $K$ rows receiving samples from both sources, oversampling GPU cache rows by 2.26x.
  - The new implementation samples uniformly across the entire eligible ring buffer ($1/N$ probability per row) and maps each index to its physical storage tier, achieving statistical uniformity (1.00x ratio) while preserving the zero-PCIe speedup for resident rows.
- **Verification evidence**:
  - Empirical distribution test sampling 2,000 batches of size 10 across 100 positions (20 GPU-cached, 80 ring-only) in `tests/test_wp_h06_buf_worker.py::test_zc076_ring_uniform_sampling_distribution` confirmed an average sampling ratio of 1.00x (99.8 vs 100.0 samples per position), completely eliminating the 2.26x oversampling bias.
- **Risks**: None. Vectorized index calculation and physical mapping is fast and preserves identical tensor shapes and contracts.

---

## ID: ZC-077
- **Locus**: `python/selfplay/replay_buffer.py:3001-3010`
- **Severity**: High | **Section**: BUF
- **Changes**:
  - Added an idempotent `self.flush_to_disk()` call guarded by `self._closed` inside `ReplayBuffer.close()`.
- **Why it resolves the finding**:
  - Previously, `ReplayBuffer.close()` only flushed objects satisfying `isinstance(arr, np.memmap)`. When `in_memory=True`, the arrays are in-memory numpy arrays, so `close()` saved `meta.json` but dropped all in-memory array data without writing to backing `.bin` files. On reopening, the buffer failed validation (`BufferIntegrityError`) because `meta.json` reported non-zero size while binary files were zero-filled.
  - Invoking `self.flush_to_disk()` inside `close()` ensures in-memory arrays are atomically dumped to disk files before freeing handles.
- **Verification evidence**:
  - Reproduction test in `tests/test_wp_h06_buf_worker.py::test_zc077_in_memory_close_flushes_to_disk` created an `in_memory=True` buffer, inserted positions, called `close()`, reopened with `in_memory=False`, and verified exact data parity and successful scalar integrity validation.
- **Risks**: None.

---

## ID: ZC-078
- **Locus**: `python/selfplay/worker.py:514-545`
- **Severity**: High | **Section**: WORKER
- **Changes**:
  - In `WorkerBatchAggregator.stop()`, added draining loops for `self.gpu_queue` and `self.delivery_queue` before enqueueing termination sentinels (`None`).
  - For each stranded request batch, invoked `self._fail_batch(batch, InferenceError("WorkerBatchAggregator stopped before evaluation completed"))`.
- **Why it resolves the finding**:
  - Previously, `stop()` set `self.running = False` and notified `self.pending`. If the pipelined aggregator had already dispatched batches into `gpu_queue` or `delivery_queue`, the background threads terminated immediately without fulfilling or failing those requests. Game worker threads waiting on `evt.wait(timeout=60)` would hang for the full 60-second client timeout before raising.
  - Draining and failing queued requests in `stop()` immediately sets every waiter's event with an `InferenceError`, allowing all client threads to terminate without latency.
- **Verification evidence**:
  - Test in `tests/test_wp_h06_buf_worker.py::test_zc078_aggregator_stop_drains_queues` queued requests in both `gpu_queue` and `delivery_queue`, called `stop()`, and verified that all request events were immediately set with `InferenceError`.
- **Risks**: None.

---

## ID: ZC-079
- **Locus**: `python/selfplay/worker.py:1460-1470`
- **Severity**: High | **Section**: WORKER / SOAK
- **Changes**:
  - Wrapped `self.position_sink(positions, summary)` in a `try...except Exception` block in `SelfPlayWorker._game_runner_loop()` with error logging.
- **Why it resolves the finding**:
  - Previously, `self.position_sink` was called outside any `try...except` block in `_game_runner_loop()`. If an external sink callback raised an error (e.g. disk full `OSError`, database failure, or schema validation error), the uncaught exception unwound the thread and killed the game runner. Over time, worker game threads died silently until concurrency dropped to zero.
  - Wrapping the callback in `try...except Exception` logs the error, records the failure, and allows the game runner loop to remain alive for subsequent games.
- **Verification evidence**:
  - End-to-end worker test in `tests/test_wp_h06_buf_worker.py::test_zc079_position_sink_exception_survived` passed a sink callback that raised `OSError` on the first game; verified that the worker thread logged the error, remained alive, and successfully ran subsequent games.
- **Risks**: None.

---

## Test Verification Summary
- `tests/test_wp_h06_buf_worker.py`: 5 passed in 8.39s (all 5 owned issues).
- Full regression suite across buffer and worker modules:
  - `tests/test_replay_buffer.py`: 9 passed
  - `tests/test_replay_buffer_remediation.py`: 36 passed
  - `tests/test_selfplay_replay_remediation.py`: 13 passed
  - `tests/test_worker.py`: 5 passed
  - `tests/test_worker_adjudication.py`: 1 passed, 2 skipped
  - `tests/test_worker_hooks.py`: 2 passed
  - Combined: 71 passed, 2 skipped in 52.38s.
