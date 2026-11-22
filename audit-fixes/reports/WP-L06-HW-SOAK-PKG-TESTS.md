# WP-L06-HW-SOAK-PKG-TESTS Remediation Report

## IDs Remediated
- **ZC-291**: Exception in calibration skips restoring `torch.set_num_threads` (`python/hardware/calibration.py`)
- **ZC-292**: 16GB RAM threshold `16.0` degrades concurrency on BIOS-reserved systems (`python/hardware/detector.py`, `python/hardware/profile.py`)
- **ZC-293**: Profile fingerprint ignores GPU driver version (`python/hardware/profile.py`, `python/hardware/detector.py`)
- **ZC-294**: `resolve_batch_size` does not log rationale (`python/hardware/profile.py`, `python/hardware/recommender.py`)
- **ZC-295**: `diagnose_memory.py` watchdog threshold 6000MB hardcoded and hook empty (`scripts/diagnose_memory.py`)
- **ZC-299**: Orchestrator teardown fails to close memory-mapped buffer files (`scripts/soak_test_runner.py`)
- **ZC-300**: Tests assert implementation source code string via `inspect.getsource` (`tests/test_performance_hardware_remediation.py`)
- **ZC-301**: Native extension binary packaged twice in wheel, consuming double space (`scripts/build_wheel.py`)

---

## Changes

### ZC-291
- **Locus**: `python/hardware/calibration.py:195-210`
- **Subsystem**: HW (HW-10)
- **Problem**: During CPU calibration, thread-scaling measurement loops change `torch.set_num_threads(th)`. If an exception occurred during tensor operations (e.g. `torch.mm`), execution jumped directly to the exception handler, skipping `torch.set_num_threads(orig_threads)` and leaving the global PyTorch thread count modified.
- **Fix**: Wrapped the inner loop in a `try...finally` block that unconditionally invokes `torch.set_num_threads(orig_threads)`, guaranteeing thread count restoration even on exceptions or timeouts.

### ZC-292
- **Locus**: `python/hardware/detector.py:57-64`, `python/hardware/profile.py:230-235`
- **Subsystem**: HW (HW-11)
- **Problem**: Self-play concurrency classification checked `hw.system_total_ram_gb >= 16.0`. On physical systems with 16 GB of installed RAM, motherboard BIOS and hardware devices reserve a fraction of memory, reporting ~15.5–15.8 GB total system RAM. This caused 16GB machines to be misclassified into the 16-worker tier instead of the target 24-worker concurrency tier.
- **Fix**:
  - In `python/hardware/profile.py`, adjusted the 16GB RAM tier concurrency threshold from `16.0` to `14.5` (`sp_c = 24 if hw.system_total_ram_gb >= 14.5 else 16`), aligning with `python/hardware/recommender.py` which already uses `>= 14.0`.
  - In `python/hardware/detector.py`, added property `HardwareInfo.is_16gb_ram_tier` returning `self.system_total_ram_gb >= 14.5`.

### ZC-293
- **Locus**: `python/hardware/detector.py:320-355, 442`, `python/hardware/profile.py:118-125`
- **Subsystem**: HW (HW-12)
- **Problem**: Hardware profile fingerprint computed in `compute_hardware_fingerprint` omitted GPU driver version. A system driver update (which can alter CUDA kernel compilation, memory behavior, or latency) retained stale cached autotuning profiles.
- **Fix**:
  - In `python/hardware/detector.py`, updated `_query_nvidia_smi()` to query `driver_version` along with power and temperature, parsing the output and setting `cuda_driver_version` on `HardwareInfo` when CUDA is available.
  - In `python/hardware/profile.py`, included `str(hw.cuda_driver_version) if hw.cuda_available else "N/A"` into the elements hashed by `compute_hardware_fingerprint`.

### ZC-294
- **Locus**: `python/hardware/profile.py:306-355`, `python/hardware/recommender.py:11, 200-215`
- **Subsystem**: HW (HW-13)
- **Problem**: `resolve_batch_size` selected batch sizes for workloads without logging the rationale or hardware context of the selection.
- **Fix**:
  - In `python/hardware/profile.py`, added `logger.info` in `resolve_batch_size` logging the selected batch size, target workload, device, and rationale for profile autotuning, CPU fallback, and explicit user-specified values.
  - In `python/hardware/recommender.py`, re-exported `resolve_batch_size` and added `logger.info` in `recommend_configuration` logging the selected batch size and VRAM headroom rationale.

### ZC-295
- **Locus**: `scripts/diagnose_memory.py:29, 94-185, 200-225, 317-325, 345-425`
- **Subsystem**: HW (HW-14)
- **Problem**: Memory diagnostic script hardcoded a 6000 MB RSS watchdog threshold and defined an empty `ply_hook` that was not hooked to the worker, leaving watchdog triggers unconfigurable and telemetry unhooked.
- **Fix**:
  - Made the watchdog thresholds configurable via CLI options `--watchdog-threshold-mb` (default 6000.0) and `--min-free-ram-mb` (default 2000.0).
  - Added parameters `watchdog_threshold_mb`, `min_free_ram_mb`, and `watchdog_hook: Optional[Callable[[str], None]] = None` to `run_memory_diagnostic`.
  - Implemented the notification callback execution when either RSS ceiling or free RAM floor is breached.
  - Implemented `ply_hook` to record live MCTS cache telemetry per ply, and passed `ply_hook=ply_hook` to `SelfPlayWorker`.
  - Added explicit `buffer.close()` in `finally:` before directory cleanup.

### ZC-299
- **Locus**: `scripts/soak_test_runner.py:17, 420-445`
- **Subsystem**: SOAK (SOAK-09)
- **Problem**: In `SoakTestOrchestrator`, teardown and shutdown stopped worker threads and saved checkpoints, but failed to call `buffer.close()` on the replay buffer memory-mapped files. On Windows, unclosed memory-mapped files prevent directory cleanup and leak handles.
- **Fix**:
  - In `SoakTestOrchestrator.stop()`, added explicit check to call `self.buffer.close()` on shutdown.
  - Added `teardown(cleanup_buffer_dir: bool = False)` method ensuring buffer files are closed before optional directory removal.

### ZC-300
- **Locus**: `tests/test_performance_hardware_remediation.py:218-245`
- **Subsystem**: TESTS (TESTS-12)
- **Problem**: `test_replay_buffer_add_position_force_false` used `inspect.getsource(ReplayBuffer.add_position)` to search for source string fragments (`"self._save_meta(force=False)"`) instead of verifying functional behavior.
- **Fix**: Replaced source inspection with a functional unit test that instantiates a `ReplayBuffer`, patches `_save_meta`, adds a valid `SavedPosition`, and behaviorally verifies that `_save_meta` is called with `force=False`.

### ZC-301
- **Locus**: `scripts/build_wheel.py:207-215, 323-335`
- **Subsystem**: PKG (PKG-10)
- **Problem**: `build_wheel.py` staged the native extension into `python/_native/` (which setuptools packages into the wheel via package-data), and then additionally executed `inject_root_extension(wheel)` to inject a duplicate copy of the multi-megabyte binary at `.data/platlib/`, doubling the wheel binary size.
- **Fix**:
  - Kept the canonical package location as `python/_native/` (the location loaded by `python/__init__.py`).
  - Added `--inject-root` (default False) CLI flag, removing the duplicate injection from the default wheel build pipeline and documenting the deprecation in `inject_root_extension`.

---

## Verification Evidence
- **Linter**: `ruff check python/hardware/ scripts/ tests/test_performance_hardware_remediation.py tests/test_wp_l06_remediation.py` passed with 0 errors (`All checks passed!`).
- **Dedicated Test Suite**: `python -m pytest tests/test_wp_l06_remediation.py` passed with 9/9 tests passing:
  - `test_zc291_calibration_restores_threads_on_exception`: Verifies `torch.set_num_threads` restoration on simulated error.
  - `test_zc292_16gb_ram_threshold_bios_reserved`: Verifies 15.7 GB machine achieves concurrency 24.
  - `test_zc293_profile_fingerprint_includes_cuda_driver`: Verifies fingerprint reflects driver version updates when CUDA is available.
  - `test_zc293_query_nvidia_smi_parses_driver_version`: Verifies driver version parsed from nvidia-smi.
  - `test_zc294_resolve_batch_size_logs_rationale`: Verifies logger emits rationale for auto, explicit, and CPU batch sizes.
  - `test_zc295_diagnose_memory_watchdog_and_hook`: Verifies custom watchdog threshold and callback execution.
  - `test_zc299_soak_test_runner_teardown_closes_buffer`: Verifies orchestrator closes buffer files on stop/teardown.
  - `test_zc300_performance_hardware_remediation_no_inspect_getsource`: Verifies `inspect.getsource` is removed from tests.
  - `test_zc301_build_wheel_no_duplicate_native_extension`: Verifies default wheel build packages solely in canonical `python/_native/`.
- **Combined Test Suite**: `python -m pytest tests/test_performance_hardware_remediation.py tests/test_wp_l06_remediation.py` passed (`18 passed in 15.92s`).

---

## Risks
None. All changes preserve backward compatibility, improve robustness across edge hardware, eliminate redundant binary bloat, and replace brittle test inspection with functional behavioral checks.
