# WP-M15-HARNESS Audit Remediation Report

## Package Summary
- **Work Package**: WP-M15-HARNESS
- **Issues Owned**: ZC-252, ZC-253, ZC-254, ZC-255, ZC-256
- **Files Touched**:
  - `scripts/check_terminal_parity.py`
  - `scripts/bench_selfplay.py`
  - `scripts/sweep_concurrency.py`
  - `scripts/bench_dispatcher_ceiling.py`
  - `scripts/benchmark_batch_sizes.py`
  - `tests/test_wp_m15_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-252: Aggressive regex substitutions replace numbers/hashes, masking errors
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/check_terminal_parity.py:27-72`
- **Root Cause**: `scripts/check_terminal_parity.py` maintained a long list of aggressive regex substitutions in `NORMALIZE` that replaced git commit hashes (`sha=[0-9a-f]{8} -> sha=HASH`), random seeds (`seed=\d+ -> seed=N`), and various live telemetry metrics (`sims_sec=[\d.]+ -> sims_sec=N`, `lat_ms=[\d.]+ -> lat_ms=N`, `evals=\d+ -> evals=N`, `games=\d+ -> games=N`, etc.) with dummy tokens. This masked critical runtime bugs such as commit mismatches, seed propagation failures, or telemetry divergence (e.g. 0 evaluations or stalled throughput).
- **Fix**:
  - Removed aggressive number-stripping and hash-stripping regex substitutions from `NORMALIZE`, retaining only volatile environmental tokens (local timestamps `[HH:MM:SS]`, wallclock durations, compiler signatures, absolute and temporary paths).
  - Implemented `compare_json_telemetry` to recursively compare structured telemetry objects with numerical tolerances (`rel_tol` and `abs_tol` for numeric quantities) while requiring exact matches for strings, commit hashes, random seeds, booleans, and nulls.
  - Implemented `try_parse_json` and `try_parse_kv` to extract structured JSON and key-value telemetry lines from output transcripts.
  - Implemented `compare_transcripts` to compare command execution transcripts using structured telemetry parsing and numerical tolerances, failing fast and producing descriptive diffs if metadata or non-volatile metrics diverge.
- **Verification Evidence**:
  - `tests/test_wp_m15_remediation.py::test_zc252_normalize_does_not_strip_hashes_or_seeds_or_telemetry`: Verified `NORMALIZE` retains hashes, seeds, and metrics without regex stripping.
  - `tests/test_wp_m15_remediation.py::test_zc252_compare_json_telemetry_numerical_tolerance`: Verified numeric values within tolerance pass, while values exceeding tolerance fail.
  - `tests/test_wp_m15_remediation.py::test_zc252_compare_json_telemetry_catches_hash_and_seed_mismatch`: Verified commit hash and seed divergences are strictly flagged and never masked.
  - `tests/test_wp_m15_remediation.py::test_zc252_compare_transcripts_structured_json`: Verified structured transcript comparison for JSON output lines.
  - `tests/test_wp_m15_remediation.py::test_zc252_try_parse_helpers`: Verified JSON and key-value line parsers.
- **Risks**: None. Parity verification is significantly more rigorous and reliably catches corrupted telemetry.

---

### ZC-253: Skewed latency distributions summarized only by arithmetic mean
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/bench_selfplay.py:805-855`
- **Root Cause**: `BenchmarkRunner._summarize_rows` computed only an unweighted arithmetic mean (`np.mean`) over counted rows for all numeric metrics. Because inference and queue wait times in multi-threaded self-play exhibit heavy tails and positive skew due to batch contention or GC pauses, the arithmetic mean masked tail latency regressions and did not report median or high-percentile values.
- **Fix**:
  - Updated `BenchmarkRunner._summarize_rows` to compute and report distribution percentiles alongside the arithmetic mean for all latency and wait time metrics (`median`, `p90`, `p95`, `p99`).
  - Updated multi-trial aggregation in `BenchmarkRunner.run_benchmark` to compute `median`, `p90`, `p95`, and `p99` percentiles across trials alongside `mean`, `std`, `variance`, `cv_pct`, `min`, and `max`.
  - Added a dedicated "LATENCY PERCENTILES" summary table to `_print_summary_table` to present median, p90, p95, and p99 metrics on stdout.
- **Verification Evidence**:
  - `tests/test_wp_m15_remediation.py::test_zc253_summarize_rows_reports_percentiles_alongside_mean`: Tested with a synthetic skewed latency distribution (90 samples at 2ms, 8 samples at 5ms, 2 outliers at 100ms). Verified arithmetic mean is 4.2ms, median is 2.0ms, and p90/p95/p99 correctly capture the distribution tail.
  - `tests/test_wp_m15_remediation.py::test_zc253_aggregated_contains_percentiles`: Verified that cross-trial aggregated output dictionaries include median, p90, p95, and p99 fields.
- **Risks**: None. Output schema is backward-compatible with existing consumers while providing full percentile visibility.

---

### ZC-254: Sweep dynamically varies `min_batch_size` simultaneously with thread count
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/sweep_concurrency.py:74-76`
- **Root Cause**: `run_single_concurrency_bench` initialized `InferenceServer` with `min_batch_size=min(48, concurrency * 2)`. As the concurrency sweep progressed over worker counts {6, 8, 12, 16, 24}, `min_batch_size` was simultaneously and dynamically varied (12, 16, 24, 32, 48), confounding thread scalability with batch aggregation thresholds.
- **Fix**:
  - Defined `DEFAULT_MIN_BATCH_SIZE = 16` constant in `scripts/sweep_concurrency.py`.
  - Updated `run_single_concurrency_bench` to accept `min_batch_size: int = DEFAULT_MIN_BATCH_SIZE` and hold it fixed across all concurrency levels.
  - Added `--min-batch-size` command-line argument to `main()` with default `DEFAULT_MIN_BATCH_SIZE`, allowing independent batch size configuration while ensuring all sweep levels share the same constant value.
  - Recorded `min_batch_size` in the output dictionary and CSV fields.
- **Verification Evidence**:
  - `tests/test_wp_m15_remediation.py::test_zc254_sweep_concurrency_constant_min_batch_size`: Verified that across concurrency levels [6, 8, 12, 16, 24], `InferenceServer` receives the constant `DEFAULT_MIN_BATCH_SIZE = 16` rather than `concurrency * 2`.
  - `tests/test_wp_m15_remediation.py::test_zc254_sweep_concurrency_cli_min_batch_size_arg`: Verified `--min-batch-size` CLI flag is parsed and passed to the benchmark runner.
- **Risks**: None. Eliminates confounding variables in concurrency profiling.

---

### ZC-255: CPU fallback benchmark logs latency under `"gpu_inference_latency_ms"`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/bench_dispatcher_ceiling.py:113`
- **Root Cause**: `run_burst_trial` fell back to `torch.device("cpu")` when CUDA was unavailable or when `device_str="cpu"`, but the output dictionary unconditionally logged the measured inference latency under the key `"gpu_inference_latency_ms"`. This produced misleading benchmark JSON files claiming GPU performance on CPU runs.
- **Fix**:
  - Identified `device_type = device.type` ("cuda" or "cpu").
  - Included `"device": device_type` in the result dictionary.
  - Labeled inference latency generically under `"inference_latency_ms"` and device-specifically under `f"{device_type}_inference_latency_ms"`.
  - Only populated `"gpu_inference_latency_ms"` when running on CUDA (`device_type == "cuda"`).
  - Updated logger output to accurately display `dev_name = "GPU" if device_type == "cuda" else "CPU"`.
  - Added `--device` flag to `main()` with choices `cuda` / `cpu`.
- **Verification Evidence**:
  - `tests/test_wp_m15_remediation.py::test_zc255_cpu_fallback_logs_accurate_device_label`: Verified that running on CPU logs `"device": "cpu"`, `"inference_latency_ms"`, and `"cpu_inference_latency_ms"`, and omits `"gpu_inference_latency_ms"`.
  - `tests/test_wp_m15_remediation.py::test_zc255_cuda_logs_gpu_device_label`: Verified that running on CUDA logs `"device": "cuda"`, `"inference_latency_ms"`, `"cuda_inference_latency_ms"`, and `"gpu_inference_latency_ms"`.
- **Risks**: None. Preserves GPU key when CUDA is active while correcting the misleading label on CPU.

---

### ZC-256: Throughput benchmarks lack warmup period, capturing cold transients
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/benchmark_batch_sizes.py:121-140`
- **Root Cause**: `benchmark_single_config` started the worker threads and immediately began recording `total_evaluations` and elapsed time. Cold transients—such as thread pool startup latency, model forward-pass initialization, JIT warm-up, and queue fill ramp-up—were included in the overall simulation throughput and batch fill rate calculations.
- **Fix**:
  - Added an uncounted warmup phase of duration `warmup_sec: float = 30.0` to `benchmark_single_config`.
  - During the warmup phase, worker threads run and warm up the inference server, and progress is logged with `[WARMUP ...]`.
  - After warmup concludes, the server's evaluation and batch counters are snapshotted (`warmup_evals`, `warmup_batches`, `warmup_batch_sum`), and the counted timing window begins.
  - Throughput (`sims_per_sec`), average batch size, and total simulations are computed strictly over the counted window by subtracting the warmup baseline.
  - Added `--warmup` CLI argument to `main()` with default `30.0s`.
  - Included `warmup_sec` in the returned configuration results and `parameters_table`.
- **Verification Evidence**:
  - `tests/test_wp_m15_remediation.py::test_zc256_benchmark_batch_sizes_has_warmup_period`: Simulated evaluations during warmup vs counted phase, verifying that `total_simulations` strictly reflects counted phase evaluations minus warmup baseline.
  - `tests/test_wp_m15_remediation.py::test_zc256_benchmark_batch_sizes_cli_warmup_arg`: Verified `--warmup` CLI argument is correctly parsed.
- **Risks**: None. Ensures throughput and fill rate numbers reflect steady-state operational performance.

---

## Verification Summary
- **Pytest Suite**: `python -m pytest tests/test_wp_m15_remediation.py -v`
  - Result: 13 passed in 2.69s (100% pass rate)
- **Ruff Lint Check**: `ruff check scripts/ tests/test_wp_m15_remediation.py`
  - Result: All checks passed (0 errors, 0 warnings)
