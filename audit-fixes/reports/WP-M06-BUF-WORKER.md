# WP-M06-BUF-WORKER Audit Remediation Report

## Package Summary
- **Work Package**: WP-M06-BUF-WORKER
- **Issues Owned**: ZC-195, ZC-196, ZC-197, ZC-198, ZC-199, ZC-200, ZC-243
- **Files Touched**:
  - `python/selfplay/replay_buffer.py`
  - `python/selfplay/worker.py`
  - `python/selfplay/metrics.py`
  - `python/selfplay/inference_server.py`
  - `tests/test_wp_m06_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-195: `checkpoint_consistency` mismatches on oversized flush truncation
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/replay_buffer.py:1595-1615, 2410-2440`
- **Subsystem**: BUF
- **Root Cause**:
  In `ReplayBuffer.add_positions()`, when an oversized flush (`n_offered > capacity`) arrived, the binary arrays were truncated to `capacity` entries (keeping the newest `capacity` records) and written starting at `write_head`, wrapping back around (`write_head = (start + n) % capacity`). However, `total_added` counted all offered records (`total_added += n_offered`) under audit SR-11. When `checkpoint_consistency(snapshot)` was later called to classify the live buffer against the checkpoint snapshot, it computed `expected_head = (snap_head + appended) % self.capacity` with `appended = live[2] - snap_total = n_offered`. Because `write_head` only advanced by `n = capacity` (wrapping), `live[1] != expected_head`, falsely classifying the valid live buffer as `"mismatch"` rather than `"ahead"`.
- **Fix**:
  - In `checkpoint_consistency()`, added oversized flush wrap handling: if `appended >= self.capacity and live[0] == self.capacity`, the buffer has verifiably accepted flushes equal to or exceeding its total capacity (having completely cycled past the snapshot) and is classified as `"ahead"`.
  - Maintained exact consistency between the binary arrays and `write_head` so that `add_positions` writes retained entries from `start` to `start + n`, wrapping appropriately and leaving `write_head = (start + n) % capacity`.
- **Verification Evidence**:
  - `tests/test_wp_m06_remediation.py::test_zc195_oversized_flush_checkpoint_consistency`: Passed. Verified that offering 35 records to a capacity-20 buffer, another oversized flush of 30 records, and an append of 5 normal records all correctly classify as `"ahead"` against prior snapshots.
  - `tests/test_replay_buffer_remediation.py::test_oversized_flush_counts_all_offered_records`: Passed (8 records retained, `write_head == 0`, `total_added == 20`).
- **Risks**: None.

---

### ZC-196: Rigid 20-version staleness filter starves rare endgame positions
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/replay_buffer.py:98-126, 376-382, 480-515, 545-565, 2315-2325, 2430-2460, 2505-2515`
- **Subsystem**: BUF
- **Root Cause**:
  The replay buffer staleness contract strictly excluded positions whose generating model version was $> 20$ versions behind the freshest version (`version < max_ver - STALENESS_WINDOW`). Rare endgame positions (e.g. theoretical pawn/rook endgames, Syzygy boundary positions) occurring infrequently in self-play were discarded after 20 model iterations, preventing deep endgame patterns from persisting in the training distribution and causing endgame play degradation.
- **Fix**:
  - Defined `ENDGAME_MAX_PIECES = 6` and `is_endgame_planes()` (checking that piece count satisfies $2 \le \text{piece\_count} \le 6$ across both NumPy arrays and PyTorch tensors, properly distinguishing real endgame positions from empty dummy arrays).
  - In both `ReplayBuffer` (Tier 2/3 ring buffer) and `GpuResidentReplayCache` (Tier 1 GPU cache), added an endgame indicator array/tensor (`_is_endgame` / `gpu_is_endgame`).
  - In sampling eligibility filters (`_sample_ring_indices_locked` and `GpuResidentReplayCache.sample_indices`), endgame positions are exempt from version staleness eviction: `eligible = ((versions >= (max_ver - STALENESS_WINDOW)) | is_endgame) & (versions >= 0)`.
- **Verification Evidence**:
  - `tests/test_wp_m06_remediation.py::test_zc196_endgame_positions_exempt_from_staleness`: Passed. Verified that endgame positions with stale versions (version 1 vs freshest version 100) are retained and sampled alongside fresh positions, while stale middlegame positions (>6 pieces) remain excluded.
  - `tests/test_wp_m06_remediation.py::test_zc196_gpu_cache_endgame_exemption`: Passed. Verified GPU cache path honors the endgame exemption.
  - Regression: `tests/test_replay_buffer_remediation.py`: 36/36 passed.
- **Risks**: None.

---

### ZC-197: Sampling sequence non-reproducible across CPU/GPU or resume
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/replay_buffer.py:330-335, 1875-1890, 2505-2525, 2645-2655, 2700-2710, 2755-2765, 2960-3150`
- **Subsystem**: BUF
- **Root Cause**:
  Sampling in `ReplayBuffer` and `GpuResidentReplayCache` used mixed, non-deterministic random backends: global `np.random.randint`, global `torch.randint`, and device-default generators. Restoring training state did not restore the buffer's sampling RNG state, leading to non-reproducible batch sampling sequences across CPU/GPU configurations and checkpoint resumes.
- **Fix**:
  - Standardized all sampling operations (ring index sampling, GPU cache sampling, human dataset sampling, tactical cache sampling, and mini-batch shuffle permutations) onto dedicated, seedable `torch.Generator` instances (`self.generator` in `ReplayBuffer` and `self.generator` in `GpuResidentReplayCache`).
  - Provided `set_rng_state()`, `get_rng_state()`, `seed()`, and `snapshot()` serialization/restoration methods to guarantee deterministic and reproducible sampling trajectories across resumes.
- **Verification Evidence**:
  - `tests/test_wp_m06_remediation.py::test_zc197_sampling_reproducibility_with_rng_state`: Passed. Verified that setting a seed or capturing and restoring RNG state reproduces the exact same sampled indices and batch sequences across both NumPy and tensor sampling paths.
- **Risks**: None.

---

### ZC-198: Pipelined `evaluate_planes_batch` leaves stale `first_arrival_time`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/worker.py:680-725`
- **Subsystem**: WORKER
- **Root Cause**:
  In `WorkerBatchAggregator.evaluate_planes_batch`, when pipelined evaluation flushed a pending batch, `self.first_arrival_time` was left untouched or reset inappropriately. Consequently, old timestamps persisted on subsequent calls, causing false pacing alarms, distorted latency telemetry, or premature timeouts in the dispatcher loop.
- **Fix**:
  - In `WorkerBatchAggregator`, updated `pending` queues to track 4-tuples `(state, res_box, evt, arrival_time)`.
  - When a batch is flushed (in `_flush_locked` and `evaluate_planes_batch`), `self.first_arrival_time` is reset to `None` if `self.pending` is empty. If deferred items remain in `self.pending`, `self.first_arrival_time` is updated to the earliest remaining item's arrival timestamp (`self.pending[0][3]`), eliminating stale timestamps.
- **Verification Evidence**:
  - `tests/test_wp_m06_remediation.py::test_zc198_pipelined_evaluate_planes_batch_resets_stale_arrival_time`: Passed. Verified that after pipelined batch evaluation, `first_arrival_time` is reset to `None` upon flushing.
- **Risks**: None.

---

### ZC-199: `MetricsTracker` CSV initialization lacks file lock
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/metrics.py:145-165, 175-215`
- **Subsystem**: WORKER
- **Root Cause**:
  `MetricsTracker._init_csv()` opened and wrote the telemetry CSV header without acquiring an inter-process file lock. When multiple self-play worker processes initialized concurrently, race conditions resulted in corrupted headers, duplicated header rows, or Windows file-sharing violations (`PermissionError: [WinError 32] The process cannot access the file because it is being used by another process`).
- **Fix**:
  - Integrated `artifact_lock` from `python.common.artifacts` into `MetricsTracker._init_csv()` and `log_step()`.
  - Header creation and append operations now acquire an advisory file lock (`with artifact_lock(self.csv_path, timeout=15.0, owner=...)`), gracefully catching `ArtifactLockError` with a fallback warning if lock acquisition times out or is held.
- **Verification Evidence**:
  - `tests/test_wp_m06_remediation.py::test_zc199_metrics_tracker_csv_lock`: Passed. Simulated concurrent initialization and logging from 10 parallel worker threads, confirming clean, valid CSV output with exactly one header line and no race conditions or corrupted rows.
- **Risks**: None.

---

### ZC-200: Deferred requests reset `first_arrival_time` causing starvation
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/worker.py:740-775`, `python/selfplay/inference_server.py:270-310`
- **Subsystem**: INFRA
- **Root Cause**:
  When pending inference requests exceeded `max_batch_size`, the dispatcher sliced off `pending[:max_batch_size]` and deferred the remainder. However, in both `WorkerBatchAggregator` and `InferenceServer`, deferring requests either reset `first_arrival_time = None` or re-stamped it with `time.perf_counter()`. As newer requests continuously arrived, deferred requests had their elapsed wait times repeatedly reset, violating FIFO guarantees and causing request starvation under heavy self-play load.
- **Fix**:
  - Preserved each request's original arrival timestamp (`arrival_time` field in request dictionaries / pending tuples).
  - When a batch is partially dispatched, if deferred requests remain in the queue, `self.first_arrival_time` is set to `self.pending[0][3]` (or `pending_requests[0]["arrival_time"]` in `InferenceServer`). This guarantees that deferred requests retain their true arrival times, ensuring the dispatcher's wait timeout threshold (`max_wait_ms`) fires promptly for aging requests.
- **Verification Evidence**:
  - `tests/test_wp_m06_remediation.py::test_zc200_deferred_requests_preserve_arrival_time`: Passed. Enqueued 6 requests with `max_batch_size=4`, dispatched 4, and asserted that `first_arrival_time` strictly equals the original arrival timestamp of the 5th request, preventing starvation.
- **Risks**: None.

---

### ZC-243: Inconsistent RNG backends across GPU cache and ring buffer tiers
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/replay_buffer.py:300-335, 480-520, 1875-1890`
- **Subsystem**: DET
- **Root Cause**:
  Tier 1 (`GpuResidentReplayCache`) and Tier 2/3 (`ReplayBuffer` ring buffer) utilized inconsistent random number backends. The GPU cache used CUDA device tensors and unseeded PyTorch calls, while the ring buffer used `np.random` and global seeds. This caused sampling divergence, race conditions, and non-deterministic behavior when sampling was partitioned across cache and ring buffer tiers.
- **Fix**:
  - Standardized both `GpuResidentReplayCache` and `ReplayBuffer` on explicit `torch.Generator` backends.
  - The GPU cache now accepts an optional `generator: torch.Generator` (defaulting to a CPU generator), and `ReplayBuffer._enable_gpu_cache()` propagates its generator to the GPU cache. All random integer generation and permutations share the same generator instance.
- **Verification Evidence**:
  - `tests/test_wp_m06_remediation.py::test_zc243_consistent_rng_backend_across_tiers`: Passed. Confirmed that initializing a buffer with a seeded generator binds the identical generator to the GPU cache, yielding identical, deterministic sampling across both tiers.
- **Risks**: None.

---

## Verification Summary
- **Target Test Suite**: `tests/test_wp_m06_remediation.py` -> **8 passed in 6.38s**.
- **Buffer Regression Suite**: `tests/test_replay_buffer_remediation.py` -> **36 passed in 8.50s**.
- **Worker & Replay Suite**: `tests/test_worker.py` & `tests/test_replay_buffer.py` -> **14 passed in 34.83s**.
- **Linter**: `ruff check python/selfplay/ tests/test_wp_m06_remediation.py` -> **All checks passed (0 errors)**.
