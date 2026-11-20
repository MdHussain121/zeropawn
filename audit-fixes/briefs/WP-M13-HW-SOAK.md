# Brief for WP-M13-HW-SOAK

## ZC-238
- **Title**: Arrow Lake and asymmetric VM cores misclassified by hybrid CPU check
- **Location**: ``python/hardware/detector.py:180-195``
- **Subsystem**: HW
- **Details & Fix**: Arrow Lake and asymmetric VM cores misclassified by hybrid CPU check. *Fix*: Use CPUID/lscpu topology parsing.

## ZC-239
- **Title**: Race condition in `AdaptiveBatchScheduler` causes ZeroDivisionError
- **Location**: ``python/hardware/calibration.py:370-382``
- **Subsystem**: HW
- **Details & Fix**: Race condition in `AdaptiveBatchScheduler` causes ZeroDivisionError. *Fix*: Guard queue size calculation with lock.

## ZC-240
- **Title**: Recommender bases batch size on total VRAM rather than available free VRAM
- **Location**: ``python/hardware/recommender.py:85-98``
- **Subsystem**: HW
- **Details & Fix**: Recommender bases batch size on total VRAM rather than available free VRAM. *Fix*: Query free VRAM via `torch.cuda.mem_get_info()`.

## ZC-241
- **Title**: OOM in calibration discards all measurements and leaks model
- **Location**: ``python/hardware/calibration.py:430-442``
- **Subsystem**: HW
- **Details & Fix**: OOM in calibration discards all measurements and leaks model. *Fix*: Wrap calibration in `try...finally` with `torch.cuda.empty_cache()`.

## ZC-245
- **Title**: `buffer.close()` not called before `shutil.rmtree`, leaking Windows handles
- **Location**: ``scripts/profile_real_pacing.py:132-134``
- **Subsystem**: SOAK
- **Details & Fix**: `buffer.close()` not called before `shutil.rmtree`, leaking Windows handles. *Fix*: Call `buffer.close()` explicitly before cleanup.

## ZC-246
- **Title**: `MetricsTracker` initialized without server, logging fill rate 0.0 permanently
- **Location**: ``scripts/soak_test_runner.py:125-128``
- **Subsystem**: SOAK
- **Details & Fix**: `MetricsTracker` initialized without server, logging fill rate 0.0 permanently. *Fix*: Pass `inference_server=self.server`.

## ZC-247
- **Title**: Soak test runner ignores saved checkpoints without `--resume` support
- **Location**: ``scripts/soak_test_runner.py:71-72``
- **Subsystem**: SOAK
- **Details & Fix**: Soak test runner ignores saved checkpoints without `--resume` support. *Fix*: Implement `--resume` auto-discovery in soak runner.
