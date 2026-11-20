# WP-M13-HW-SOAK Audit Remediation Report

## Package Summary
- **Work Package**: WP-M13-HW-SOAK
- **Issues Owned**: ZC-238, ZC-239, ZC-240, ZC-241, ZC-245, ZC-246, ZC-247
- **Files Touched**:
  - `python/hardware/detector.py`
  - `python/hardware/calibration.py`
  - `python/hardware/recommender.py`
  - `scripts/profile_real_pacing.py`
  - `scripts/soak_test_runner.py`
  - `tests/test_wp_m13_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-238: Arrow Lake and asymmetric VM cores misclassified by hybrid CPU check
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/hardware/detector.py:125-245`
- **Root Cause**: The hybrid CPU heuristic `if physical < logical < 2 * physical:` assumed that hybrid CPUs always feature Hyper-Threading on P-cores and no Hyper-Threading on E-cores. On Intel Arrow Lake (Core Ultra 200 series), Lion Cove P-cores omit Hyper-Threading entirely, resulting in `logical == physical` and failing the detection condition. Conversely, virtual machines (KVM, QEMU, VMware) or cloud instances provisioned with asymmetric core counts (e.g. 3 physical cores, 5 logical threads) accidentally triggered the heuristic and were misclassified as Intel Hybrid systems.
- **Fix**:
  - Implemented `_detect_windows_core_efficiency()` using Win32 `kernel32.GetLogicalProcessorInformationEx` with `RelationProcessorCore (0)` to query hardware core `EfficiencyClass` directly from the OS kernel. This correctly classifies Arrow Lake (EfficiencyClass 1 for P-cores, 0 for E-cores) and rejects VMs where all cores share the same efficiency class.
  - Implemented `_detect_linux_core_efficiency()` parsing Linux sysfs `/sys/devices/system/cpu/types` (`type_core` vs `type_atom`), `/sys/devices/system/cpu/cpu*/topology/core_type`, or core max frequencies when `hybrid_cpu` is present in `/proc/cpuinfo`. Explicitly rejects instances reporting the `hypervisor` CPU flag without `hybrid_cpu`.
  - Added `_parse_cpulist_count()` helper for robust parsing of Linux cpu ranges (e.g. "0-7,16-23").
  - In `_detect_cpu_topology()`, prioritized OS-level efficiency queries and guarded the fallback heuristic to require GenuineIntel and reject known virtual machine hypervisor tags.
- **Verification Evidence**:
  - `tests/test_wp_m13_remediation.py::test_zc238_parse_cpulist_count`: Verified CPU range parsing.
  - `tests/test_wp_m13_remediation.py::test_zc238_arrow_lake_hybrid_detection_windows`: Verified Arrow Lake (24 physical, 24 logical) correctly identified as hybrid with 8 P-cores and 16 E-cores.
  - `tests/test_wp_m13_remediation.py::test_zc238_arrow_lake_hybrid_detection_linux`: Verified Linux sysfs topology identification for Arrow Lake.
  - `tests/test_wp_m13_remediation.py::test_zc238_asymmetric_vm_cores_rejected`: Verified asymmetric VM cores (3 physical, 5 logical on QEMU) are rejected (`is_hybrid=False`).
  - `tests/test_wp_m13_remediation.py::test_zc238_linux_hypervisor_flag_rejects_asymmetric_cores`: Verified hypervisor flag suppresses false hybrid detection.
- **Risks**: None; non-hybrid and virtualized environments fall back safely to standard thread and core reporting.

---

### ZC-239: Race condition in `AdaptiveBatchScheduler` causes ZeroDivisionError
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/hardware/calibration.py:225-315`
- **Root Cause**: When multiple concurrent worker or inference threads invoked `record_batch()` or `get_state()` while `_adapt()` reset the measurement window (`self.window_batches = 0`), a thread could read `self.window_batches` as 0 between the guard check and calculation, triggering `ZeroDivisionError: division by zero` when computing `avg_batch = self.window_requests / self.window_batches`.
- **Fix**:
  - Provided thread-safe `AdaptiveBatchScheduler` in `python/hardware/calibration.py` with `threading.Lock()` synchronizing `record_batch()`, `_adapt()`, and `get_state()`.
  - Clamped all divisor calculations with `divisor = max(1, self.window_batches)` to ensure division by zero is mathematically impossible even under asynchronous window resets.
- **Verification Evidence**:
  - `tests/test_wp_m13_remediation.py::test_zc239_adaptive_batch_scheduler_zero_batches_clamp`: Verified `_adapt()` handles `window_batches == 0` without exception.
  - `tests/test_wp_m13_remediation.py::test_zc239_adaptive_batch_scheduler_concurrent_threads`: Stressed scheduler across 8 concurrent threads executing 800 interleaved calls under high-frequency adjustment intervals; zero errors raised.
- **Risks**: None.

---

### ZC-240: Recommender bases batch size on total VRAM rather than available free VRAM
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/hardware/recommender.py:157-190`
- **Root Cause**: `recommend_configuration()` selected inference batch sizes strictly using total device VRAM (`hw.gpu_total_vram_mb >= 11000 -> 256`, `>= 7000 -> 128`). On multi-workload hosts or high-spec cards (e.g. 16 GB or 24 GB) with limited free VRAM due to concurrent processes, the recommender advised batch size 256, triggering GPU Out Of Memory errors upon allocation.
- **Fix**:
  - In `python/hardware/recommender.py`, queried live available VRAM using `torch.cuda.mem_get_info(0)` whenever CUDA is available.
  - Sized batch recommendations based on available free headroom (`free_vram_mb >= 9000 -> 256`, `>= 4500 -> 128`, `< 4500 -> 64`) with fallback to `hw.gpu_free_vram_mb` and `hw.gpu_total_vram_mb`.
  - Updated rationale telemetry to explicitly report free VRAM metrics.
- **Verification Evidence**:
  - `tests/test_wp_m13_remediation.py::test_zc240_recommender_bases_batch_on_free_vram`: Verified a 16 GB card with only 2 GB free is constrained to batch size 64.
  - `tests/test_wp_m13_remediation.py::test_zc240_recommender_live_mem_get_info_query`: Verified live `torch.cuda.mem_get_info()` overrides static hardware metrics when live free VRAM fluctuates between 3 GB (batch size 64) and 16 GB (batch size 256).
- **Risks**: None; graceful fallbacks protect systems where CUDA queries fail or are simulated.

---

### ZC-241: OOM in calibration discards all measurements and leaks model
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/hardware/calibration.py:104-180`
- **Root Cause**: In `run_calibration()`, GPU calibration evaluated batch sizes sequentially within a single broad `try` block. If an OutOfMemoryError occurred at a large batch size (e.g. 128 or 256), the entire block was aborted, jumping to `except Exception`, which bypassed `del gpu_model` and `torch.cuda.empty_cache()` (leaking GPU memory) and discarded all measurements for previously tested batch sizes.
- **Fix**:
  - Wrapped GPU calibration in a `try...finally` block guaranteeing `del gpu_model` and `torch.cuda.empty_cache()` always execute upon exit.
  - Added per-batch `try...except (torch.cuda.OutOfMemoryError, RuntimeError)` handling within the batch iteration loop. On OOM, the specific failure is logged to `warnings`, temporary tensors are freed, and prior successful batch latency measurements in `gpu_latencies` are retained.
- **Verification Evidence**:
  - `tests/test_wp_m13_remediation.py::test_zc241_calibration_oom_preserves_prior_measurements`: Simulated OOM on batch size 64 after successful batch 32; verified batch 32 latency is retained in `report.gpu_infer_latency_ms`, warning is appended, and `torch.cuda.empty_cache()` is called.
- **Risks**: None.

---

### ZC-245: `buffer.close()` not called before `shutil.rmtree`, leaking Windows handles
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/profile_real_pacing.py:136-145`
- **Root Cause**: `scripts/profile_real_pacing.py` initialized `ReplayBuffer` (which creates memory-mapped storage and file descriptors) and invoked `shutil.rmtree(buf_dir, ignore_errors=True)` on exit without calling `buffer.close()`. On Windows, open memory-mapped file handles lock disk files, leaking OS file handles and leaving orphaned temporary directories.
- **Fix**:
  - Explicitly called `buffer.close()` prior to `shutil.rmtree(buf_dir, ignore_errors=True)`.
- **Verification Evidence**:
  - `tests/test_wp_m13_remediation.py::test_zc245_buffer_close_called_before_rmtree`: Verified source contract that `buffer.close()` is executed prior to `shutil.rmtree`.
- **Risks**: None.

---

### ZC-246: `MetricsTracker` initialized without server, logging fill rate 0.0 permanently
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/soak_test_runner.py:127-133`
- **Root Cause**: `SoakTestOrchestrator` instantiated `MetricsTracker` with `log_dir` and `csv_path` but omitted `inference_server=self.server`. `MetricsTracker` relies on `self.inference_server.get_window_stats()` to query dynamic inference batch fill rates; without the server reference, it permanently defaulted batch fill rate telemetry to 0.0 in TensorBoard and CSV logs.
- **Fix**:
  - Passed `inference_server=self.server` during `MetricsTracker` initialization in `SoakTestOrchestrator`.
- **Verification Evidence**:
  - `tests/test_wp_m13_remediation.py::test_zc246_metrics_tracker_passed_inference_server`: Verified `inference_server=self.server` contract in `scripts/soak_test_runner.py`.
- **Risks**: None.

---

### ZC-247: Soak test runner ignores saved checkpoints without `--resume` support
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/soak_test_runner.py:65-175, 470-495`
- **Root Cause**: `SoakTestOrchestrator` hardcoded `checkpoint_path="models/checkpoints_scaled/best_model.pt"` and lacked any `--resume` CLI option or auto-discovery mechanism. A interrupted 72-hour soak test could not resume from its periodic or final saved checkpoints in `models/checkpoints_soak/`.
- **Fix**:
  - Added `--resume` CLI argument to `scripts/soak_test_runner.py` with optional path value (`nargs="?", const=True, default=None`).
  - Added `resume: Union[bool, str, Path, None] = None` parameter and `_discover_resume_checkpoint()` helper to `SoakTestOrchestrator`.
  - When `--resume` is passed without an argument, auto-discovers the newest `.pt` checkpoint in `checkpoint_dir` by modification time; when a path is passed, loads the explicit checkpoint.
  - Restored training state via `self.trainer.load_checkpoint()` when resuming, while gracefully falling back to weights-only initialization if optimizer state is not present.
- **Verification Evidence**:
  - `tests/test_wp_m13_remediation.py::test_zc247_soak_orchestrator_auto_discovers_checkpoint`: Verified auto-discovery selects the newest `.pt` file in `checkpoint_dir`.
  - `tests/test_wp_m13_remediation.py::test_zc247_soak_orchestrator_explicit_checkpoint`: Verified explicit path resolution.
  - `tests/test_wp_m13_remediation.py::test_zc247_soak_orchestrator_no_resume_default`: Verified default behavior when resume is not requested.
- **Risks**: None.

---

## Verification Summary
- **Tests Executed**:
  - `tests/test_wp_m13_remediation.py`: 15 passed in 3.32s
  - `tests/test_hardware.py`: 5 passed in 3.24s
  - `tests/test_hardware_profile.py`: 4 passed in 5.15s
  - Total: 24 tests passed, 0 failures, 0 regressions.
- **Linter**:
  - `ruff check python/hardware/ scripts/ tests/test_wp_m13_remediation.py`: All checks passed, 0 errors.
