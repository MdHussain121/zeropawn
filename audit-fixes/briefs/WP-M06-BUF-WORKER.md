# Brief for WP-M06-BUF-WORKER

## ZC-195
- **Title**: `checkpoint_consistency` mismatches on oversized flush truncation
- **Location**: ``python/selfplay/replay_buffer.py:2410-2422``
- **Subsystem**: BUF
- **Details & Fix**: `checkpoint_consistency` mismatches on oversized flush truncation. *Fix*: Pad or truncate consistently across metadata and binary arrays.

## ZC-196
- **Title**: Rigid 20-version staleness filter starves rare endgame positions
- **Location**: ``python/selfplay/replay_buffer.py:2510-2525``
- **Subsystem**: BUF
- **Details & Fix**: Rigid 20-version staleness filter starves rare endgame positions. *Fix*: Exclude low-frequency endgame positions from aggressive version eviction.

## ZC-197
- **Title**: Sampling sequence non-reproducible across CPU/GPU or resume
- **Location**: ``python/selfplay/replay_buffer.py:2560-2572``
- **Subsystem**: BUF
- **Details & Fix**: Sampling sequence non-reproducible across CPU/GPU or resume. *Fix*: Standardize RNG state restoration.

## ZC-198
- **Title**: Pipelined `evaluate_planes_batch` leaves stale `first_arrival_time`
- **Location**: ``python/selfplay/worker.py:680-692``
- **Subsystem**: WORKER
- **Details & Fix**: Pipelined `evaluate_planes_batch` leaves stale `first_arrival_time`. *Fix*: Reset arrival timestamp when batch flushes.

## ZC-199
- **Title**: `MetricsTracker` CSV initialization lacks file lock
- **Location**: ``python/selfplay/metrics.py:145-155``
- **Subsystem**: WORKER
- **Details & Fix**: `MetricsTracker` CSV initialization lacks file lock. *Fix*: Acquire file lock during telemetry CSV header creation.

## ZC-200
- **Title**: Deferred requests reset `first_arrival_time` causing starvation
- **Location**: ``python/selfplay/worker.py:740-752``
- **Subsystem**: INFRA
- **Details & Fix**: Deferred requests reset `first_arrival_time` causing worker starvation. *Fix*: Preserve original arrival timestamp for deferred requests.

## ZC-243
- **Title**: Inconsistent RNG backends across GPU cache and ring buffer tiers
- **Location**: ``python/selfplay/replay_buffer.py:2321-2334``
- **Subsystem**: DET
- **Details & Fix**: Inconsistent RNG backends across GPU cache and ring buffer tiers. *Fix*: Standardize on a dedicated `torch.Generator`.
