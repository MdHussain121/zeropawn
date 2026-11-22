# Brief for WP-L06-HW-SOAK-PKG-TESTS

## ZC-291
- **Title**: Exception in calibration skips restoring torch.set_num_threads
- **Location**: `python/hardware/calibration.py:490-502`
- **Subsystem**: HW (HW-10)
- **Issue Description**: CPU calibration temporarily changes torch.set_num_threads, but if an exception occurs, the original thread count is not restored.
- **Actionable Fix**: Wrap thread-scaling calibration in try...finally restoring original torch.get_num_threads().

## ZC-292
- **Title**: 16GB RAM threshold 16.0 degrades concurrency on BIOS-reserved systems
- **Location**: `python/hardware/detector.py:240-252`
- **Subsystem**: HW (HW-11)
- **Issue Description**: Checking system RAM >= 16.0 fails on systems with 16GB physical RAM where BIOS reserves hardware memory (leaving e.g. 15.7 GB).
- **Actionable Fix**: Use a realistic threshold such as >= 15.0 GB or >= 14.5 GB when classifying 16GB RAM tier.

## ZC-293
- **Title**: Profile fingerprint ignores GPU driver version
- **Location**: `python/hardware/profile.py:85-95`
- **Subsystem**: HW (HW-12)
- **Issue Description**: Hardware profile fingerprint includes GPU device name and compute capability, but omits GPU driver version.
- **Actionable Fix**: Include GPU driver version in the profile fingerprint when CUDA is available.

## ZC-294
- **Title**: resolve_batch_size does not log rationale
- **Location**: `python/hardware/recommender.py:145-155`
- **Subsystem**: HW (HW-13)
- **Issue Description**: resolve_batch_size selects batch size but does not log or provide explanation of the selected size.
- **Actionable Fix**: Add logging explaining the rationale for the selected batch size based on available VRAM and device.

## ZC-295
- **Title**: diagnose_memory.py watchdog threshold 6000MB hardcoded and hook empty
- **Location**: `scripts/diagnose_memory.py:65-78`
- **Subsystem**: HW (HW-14)
- **Issue Description**: diagnose_memory.py has a hardcoded 6000MB threshold and an empty callback hook.
- **Actionable Fix**: Make watchdog threshold configurable via CLI argument and implement the notification/callback hook.

## ZC-299
- **Title**: Orchestrator teardown fails to close memory-mapped buffer files
- **Location**: `scripts/soak_test_runner.py:353-369`
- **Subsystem**: SOAK (SOAK-09)
- **Issue Description**: In soak_test_runner.py teardown, buffer memory-mapped files are not explicitly closed before cleanup.
- **Actionable Fix**: Call buffer.close() explicitly in soak_test_runner teardown before directory removal.

## ZC-300
- **Title**: Tests assert implementation source code string via inspect.getsource
- **Location**: `tests/test_performance_hardware_remediation.py:194-208`
- **Subsystem**: TESTS (TESTS-12)
- **Issue Description**: Tests use inspect.getsource to assert presence of specific code strings rather than asserting behavior.
- **Actionable Fix**: Replace brittle inspect.getsource assertions with behavioral and functional unit tests.

## ZC-301
- **Title**: Native extension binary packaged twice in wheel, consuming double space
- **Location**: `scripts/build_wheel.py:126-187`
- **Subsystem**: PKG (PKG-10)
- **Issue Description**: build_wheel.py packages the native extension binary in both root and python/_native, doubling wheel size.
- **Actionable Fix**: Package the native extension in the canonical package location only, avoiding duplicate packaging in the wheel.
