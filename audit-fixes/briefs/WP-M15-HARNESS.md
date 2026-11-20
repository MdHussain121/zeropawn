# Brief for WP-M15-HARNESS

## ZC-252
- **Title**: Aggressive regex substitutions replace numbers/hashes, masking errors
- **Location**: ``scripts/check_terminal_parity.py:27-72``
- **Subsystem**: HARNESS
- **Details & Fix**: Aggressive regex substitutions replace numbers/hashes, masking errors. *Fix*: Compare structured JSON telemetry with numerical tolerances.

## ZC-253
- **Title**: Skewed latency distributions summarized only by arithmetic mean
- **Location**: ``scripts/bench_selfplay.py:805-815``
- **Subsystem**: HARNESS
- **Details & Fix**: Skewed latency distributions summarized only by arithmetic mean. *Fix*: Report median, p90, p95, and p99 percentiles.

## ZC-254
- **Title**: Sweep dynamically varies `min_batch_size` simultaneously with thread count
- **Location**: ``scripts/sweep_concurrency.py:74-76``
- **Subsystem**: HARNESS
- **Details & Fix**: Sweep dynamically varies `min_batch_size` simultaneously with thread count. *Fix*: Fix `min_batch_size` to constant across sweep.

## ZC-255
- **Title**: CPU fallback benchmark logs latency under `"gpu_inference_latency_ms"`
- **Location**: ``scripts/bench_dispatcher_ceiling.py:113``
- **Subsystem**: HARNESS
- **Details & Fix**: CPU fallback benchmark logs latency under `"gpu_inference_latency_ms"`. *Fix*: Label device accurately in output JSON.

## ZC-256
- **Title**: Throughput benchmarks lack warmup period, capturing cold transients
- **Location**: ``scripts/benchmark_batch_sizes.py:121-140``
- **Subsystem**: HARNESS
- **Details & Fix**: Throughput benchmarks lack warmup period, capturing cold transients. *Fix*: Add an uncounted warmup duration before measurement.
