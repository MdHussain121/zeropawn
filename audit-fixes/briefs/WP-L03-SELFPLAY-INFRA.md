# Brief for WP-L03-SELFPLAY-INFRA

## ZC-277
- **Title**: Replay buffer close() leaks gpu_game_ids tensor
- **Location**: `python/selfplay/replay_buffer.py:2610-2618`
- **Subsystem**: BUF (BUF-08)
- **Issue Description**: ReplayBuffer.close() deletes or frees some GPU tensors but misses gpu_game_ids.
- **Actionable Fix**: In close() / cleanup, set self.gpu_game_ids = None (and del if applicable) to release GPU memory.

## ZC-278
- **Title**: VRAM headroom budget ignores versions and game_ids byte sizes
- **Location**: `python/selfplay/replay_buffer.py:2645-2655`
- **Subsystem**: BUF (BUF-09)
- **Issue Description**: VRAM headroom calculation for GPU resident cache accounts for planes, visits, and values, but ignores versions (int32) and game_ids (uint64).
- **Actionable Fix**: Include versions (4 bytes) and game_ids (8 bytes) in the per-sample byte calculation for VRAM headroom budgeting.

## ZC-279
- **Title**: MetricsTracker lacks method to record invalid games
- **Location**: `python/selfplay/metrics.py:210-218`
- **Subsystem**: WORKER (WORKER-05)
- **Issue Description**: MetricsTracker tracks completed and drawn games, but lacks an explicit method to record invalid or aborted games.
- **Actionable Fix**: Add record_invalid_game() or similar method to MetricsTracker and log invalid game events.

## ZC-280
- **Title**: SharedMemoryPool atexit handler leaks instances
- **Location**: `python/selfplay/ipc.py:210-220`
- **Subsystem**: INFRA (INFRA-07)
- **Issue Description**: SharedMemoryPool registers an atexit handler that may retain strong references or fail to clean up all allocated shared memory segments.
- **Actionable Fix**: Ensure atexit cleanup iterates and unlinks/closes all registered shared memory instances cleanly using weak references or explicit registry.

## ZC-281
- **Title**: Cumulative telemetry updates executed outside locks in predict_batch
- **Location**: `python/selfplay/inference_server.py:425-430`
- **Subsystem**: INFRA / SOAK (INFRA-08, SOAK-10)
- **Issue Description**: In InferenceServer.predict_batch, cumulative counters (e.g. total_batches, total_samples) are updated without lock synchronization.
- **Actionable Fix**: Protect cumulative counter updates with the server lock or atomic increments.
