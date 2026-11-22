# WP-L03-SELFPLAY-INFRA Audit Remediation Report

## Package Summary
- **Work Package**: WP-L03-SELFPLAY-INFRA
- **Issues Owned**: ZC-277, ZC-278, ZC-279, ZC-280, ZC-281
- **Files Touched**:
  - `python/selfplay/replay_buffer.py`
  - `python/selfplay/metrics.py`
  - `python/selfplay/ipc.py`
  - `python/selfplay/inference_server.py`
  - `tests/test_wp_l03_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-277: Replay buffer close() leaks gpu_game_ids tensor
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/replay_buffer.py:604-615, 3255-3265`
- **Subsystem**: BUF (BUF-08)
- **Root Cause**:
  In `GpuResidentReplayCache.close()`, the tensor release loop enumerated `("gpu_planes", "gpu_visits", "gpu_outcomes", "gpu_full_search", "gpu_versions", "gpu_is_endgame")` but omitted `gpu_game_ids`. Consequently, when the cache was closed, the circular GPU tensor for game IDs (`self.gpu_game_ids`, allocated as `torch.zeros((self.capacity,), dtype=torch.int64, device=self.device)`) remained bound to the instance, leaking GPU/VRAM memory until total destruction. Furthermore, `ReplayBuffer.close()` lacked a safety nullification of any buffer-level `gpu_game_ids` tensor.
- **Fix**:
  - Added `"gpu_game_ids"` to the attribute cleanup tuple in `GpuResidentReplayCache.close()` so that `gpu_game_ids` is explicitly set to `None` upon close.
  - Added `if hasattr(self, "gpu_game_ids"): self.gpu_game_ids = None` in `ReplayBuffer.close()` to ensure all references are freed.
- **Verification Evidence**:
  - `tests/test_wp_l03_remediation.py::test_zc277_gpu_resident_cache_close_frees_game_ids`: Verified `gpu_game_ids` is an initialized tensor and becomes `None` upon `close()`.
  - `tests/test_wp_l03_remediation.py::test_zc277_gpu_resident_cache_context_manager_frees_game_ids`: Verified context manager frees `gpu_game_ids` on block exit.
  - `tests/test_wp_l03_remediation.py::test_zc277_replay_buffer_close_cleans_gpu_game_ids`: Verified `ReplayBuffer.close()` cleans `gpu_cache` and `gpu_game_ids`.
- **Risks**: None.

---

### ZC-278: VRAM headroom budget ignores versions and game_ids byte sizes
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/replay_buffer.py:601-625, 1850-1865`
- **Subsystem**: BUF (BUF-09)
- **Root Cause**:
  In `ReplayBuffer.enable_gpu_cache()`, the adaptive VRAM headroom safety calculation used a hardcoded estimate of 23,561 bytes per sample (`# Bytes per position: 4864 + 18688 + 8 + 1 = 23,561 bytes; max_safe_cap = int(safe_budget // 23561)`). This accounted only for planes (4,864 bytes), visits (18,688 bytes), outcomes (8 bytes), and full_search (1 byte), while omitting `versions` (`int32`, 4 bytes), `game_ids` (`int64`, 8 bytes), and `is_endgame` (`bool`, 1 byte), under-accounting by 13 bytes per sample (actual: 23,574 bytes). Under tight VRAM constraints, this under-accounting could cause GPU OOM during allocation.
- **Fix**:
  - Implemented `GpuResidentReplayCache.estimate_sample_bytes(in_channels, height, width, num_actions)` to dynamically compute the exact footprint of all 7 resident tensors: `planes` (float32: $C \times H \times W \times 4$), `visits` (float32: $A \times 4$), `outcomes` (int64: 8), `full_search` (bool: 1), `versions` (int32: 4), `game_ids` (int64: 8), and `is_endgame` (bool: 1).
  - In `enable_gpu_cache()`, replaced the hardcoded `23561` divisor with `sample_bytes = GpuResidentReplayCache.estimate_sample_bytes(...)` (23,574 bytes for default dimensions).
- **Verification Evidence**:
  - `tests/test_wp_l03_remediation.py::test_zc278_estimate_sample_bytes_includes_versions_and_game_ids`: Verified sample size is exactly 23,574 bytes (including 4 bytes for versions, 8 bytes for game_ids, 1 byte for is_endgame) and exceeds legacy 23,561 bytes.
  - `tests/test_wp_l03_remediation.py::test_zc278_estimate_sample_bytes_custom_dimensions`: Verified correct dynamic calculation for non-standard game dimensions.
  - `tests/test_wp_l03_remediation.py::test_zc278_vram_clamping_uses_updated_sample_size`: Verified that VRAM clamping correctly calculates `safe_budget // 23574`.
- **Risks**: None.

---

### ZC-279: MetricsTracker lacks method to record invalid games
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/metrics.py:295-385, 550-565`
- **Subsystem**: WORKER (WORKER-05)
- **Root Cause**:
  `MetricsTracker` had counters `self.total_aborted_games` and `self.total_invalid_games`, and the telemetry CSV header reserved `"games_aborted"` and `"games_invalid"` columns. However, `MetricsTracker` provided no public method to increment or log invalid games (`record_invalid_game`). While `worker.py` counted `invalid_games` on worker threads, errors/timeouts could not be directly communicated to the aggregator via a dedicated method.
- **Fix**:
  - Added `MetricsTracker.record_invalid_game(reason=None, count=1)` to atomically increment `self.total_invalid_games`, emit warnings if a reason is provided, and log scalar telemetry to TensorBoard.
  - Added `MetricsTracker.record_aborted_game(reason=None, count=1)` for shutdown/abort events.
  - Updated `MetricsTracker.record_game(summary)` to check `summary.invalid`, `summary.is_invalid`, or `summary.termination_reason == "invalid"`, diverting invalid game summaries to `self.total_invalid_games` without counting them as played games or draws.
  - Updated `MetricsTracker.log_step()` to publish `games_invalid` and `games_aborted` to TensorBoard alongside CSV telemetry.
- **Verification Evidence**:
  - `tests/test_wp_l03_remediation.py::test_zc279_metrics_tracker_record_invalid_game`: Verified calling `record_invalid_game()` with no args, reasons, counts, or `GameSummary` increments `total_invalid_games`.
  - `tests/test_wp_l03_remediation.py::test_zc279_metrics_tracker_record_game_with_invalid_summary`: Verified invalid summaries increment `total_invalid_games` and do not increment `total_games` or `total_draws`.
  - `tests/test_wp_l03_remediation.py::test_zc279_metrics_tracker_record_aborted_game`: Verified `record_aborted_game` increments `total_aborted_games`.
  - `tests/test_wp_l03_remediation.py::test_zc279_metrics_tracker_invalid_games_written_to_csv`: Verified `log_step()` writes `games_invalid` and `games_aborted` accurately to CSV.
  - `tests/test_wp_l03_remediation.py::test_zc279_metrics_tracker_invalid_games_concurrency`: Verified thread safety under concurrent calls.
- **Risks**: None.

---

### ZC-280: SharedMemoryPool atexit handler leaks instances
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/ipc.py:15-55, 140-195`
- **Subsystem**: INFRA (INFRA-07)
- **Root Cause**:
  `SharedMemoryPool.__init__()` previously registered `atexit.register(self.cleanup)`. Registering a bound method directly in `atexit` creates a strong reference cycle in Python's exit handler registry, preventing the `SharedMemoryPool` instance (and its numpy arrays / shared memory buffers) from being garbage collected during the process lifetime.
- **Fix**:
  - Created a global `_ACTIVE_POOLS: weakref.WeakSet[SharedMemoryPool] = weakref.WeakSet()` registry protected by `_POOL_LOCK`.
  - Registered a single module-level `_atexit_cleanup()` function in `atexit`.
  - When `SharedMemoryPool` is created (`create=True`), it registers itself in `_ACTIVE_POOLS`. Because `WeakSet` retains only weak references, instances can be freely garbage-collected when dropped by caller code.
  - In `cleanup()` and `close()`, the pool is cleanly discarded from `_ACTIVE_POOLS`.
  - At process exit, `_atexit_cleanup()` iterates over any surviving pools in `_ACTIVE_POOLS` and unlinks/closes their segments safely.
- **Verification Evidence**:
  - `tests/test_wp_l03_remediation.py::test_zc280_shared_memory_pool_atexit_weakref`: Verified instance is tracked in `_ACTIVE_POOLS` and no bound method reference is held by `gc`.
  - `tests/test_wp_l03_remediation.py::test_zc280_shared_memory_pool_garbage_collection`: Verified `weakref.ref(pool)` dies and garbage collection succeeds when caller reference is dropped.
  - `tests/test_wp_l03_remediation.py::test_zc280_atexit_cleanup_unlinks_surviving_pools`: Verified `_atexit_cleanup()` correctly unlinks and clears all blocks from surviving pools.
- **Risks**: None.

---

### ZC-281: Cumulative telemetry updates executed outside locks in predict_batch
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/inference_server.py:140-155, 445-465`
- **Subsystem**: INFRA / SOAK (INFRA-08, SOAK-10)
- **Root Cause**:
  In `InferenceServer.predict_batch()`, cumulative telemetry counters (`total_evaluations`, `total_batches`, `total_batch_size_sum`, `total_inference_time_sec`) were updated outside of any lock synchronization, while only sliding-window metrics were guarded by `with self._window_lock:`. In multi-threaded selfplay or concurrent direct client environments, concurrent in-place additions (`+=`) were subject to race conditions and lost updates. Furthermore, `avg_batch_fill_rate` read `total_batches` and `total_batch_size_sum` unsynchronized.
- **Fix**:
  - Enclosed all cumulative telemetry counter increments (`total_evaluations`, `total_batches`, `total_batch_size_sum`, `total_inference_time_sec`) within `with self._window_lock:`.
  - Provided `self._telemetry_lock = self._window_lock` as an explicit named lock alias for all telemetry synchronization.
  - Synchronized `avg_batch_fill_rate` property reads under `with self._window_lock:`.
- **Verification Evidence**:
  - `tests/test_wp_l03_remediation.py::test_zc281_inference_server_telemetry_lock_alias`: Verified `_telemetry_lock` is present and aliases `_window_lock`.
  - `tests/test_wp_l03_remediation.py::test_zc281_predict_batch_cumulative_counters_thread_safety`: Verified that 6 concurrent threads executing batches simultaneously produce exact atomic totals (`total_batches == 120`, `total_evaluations == 480`).
  - `tests/test_wp_l03_remediation.py::test_zc281_avg_batch_fill_rate_synchronized`: Verified synchronized calculation of fill rates.
- **Risks**: None.
