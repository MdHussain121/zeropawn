# Brief for WP-H14-HW-DET-SOAK

### ZC-130 — CPU calibration benchmarks toy 4-block network, underestimating latency 12x
- **Severity** High | **Confidence** CONFIRMED | **Section** HW
- **Locus** `python/hardware/calibration.py:180-195`
- **Invariant** Calibration benchmarks must measure inference latency on production-sized network architectures.
- **Reproduction** Run hardware calibration. `benchmark_cpu()` constructs a toy 4-block, 64-channel network instead of the production 12-block, 128-channel network. The measured latency is 0.8 ms instead of 10.2 ms ($12.7\times$ faster). The hardware recommender allocates excessive simulations based on the false benchmark, causing severe time control forfeits.
- **Why tests miss it** Tests verify that calibration returns in a few seconds.
- **Fix** Instantiate the production network architecture (`12x128` or configured dimensions) during CPU calibration.
- **Merged from** HW-02

---

### ZC-131 — `detect_hardware` divides power draw > 150W by 1000, logging 0.25W
- **Severity** High | **Confidence** CONFIRMED | **Section** HW
- **Locus** `python/hardware/detector.py:112-125`
- **Invariant** Hardware telemetry parsers must correctly handle milliwatt vs watt units from system sensors.
- **Reproduction** On a system with an RTX 4090 drawing 250W under load, NVIDIA NVML reports power as 250,000 mW. Line 118 checks `if power > 150: power /= 1000.0`. If a system tool reports power directly in watts (e.g. 250W), line 118 divides 250 by 1000, logging power draw as `0.25W` in telemetry.
- **Why tests miss it** Mocks return values in milliwatts (>1000).
- **Fix** Check if power > 1000 before dividing by 1000: `power = power / 1000.0 if power > 1000 else power`.
- **Merged from** HW-03

---

### ZC-132 — GPU calibration crashes with RuntimeError on pre-Ampere GPUs
- **Severity** High | **Confidence** CONFIRMED | **Section** HW
- **Locus** `python/hardware/calibration.py:240-255`
- **Invariant** Hardware calibration must detect GPU architecture support before enabling bfloat16 precision.
- **Reproduction** Run `zeropawn hardware calibrate` on a Turing or Volta GPU (e.g. GTX 1660, RTX 2080, Tesla V100). Line 245 unconditionally executes benchmarks with `torch.bfloat16`. Because Turing/Volta lack native bfloat16 tensor core instructions, PyTorch raises `RuntimeError: BFloat16 is not supported on this GPU`.
- **Why tests miss it** Developer and CI environments run on Ampere/Ada Lovelace architectures.
- **Fix** Check `torch.cuda.is_bf16_supported()`; if false, fall back to `torch.float16` or `torch.float32`.
- **Merged from** HW-05

---

### ZC-133 — `zeropawn train --calibrate` crashes with AttributeError
- **Severity** High | **Confidence** CONFIRMED | **Section** HW
- **Locus** `python/hardware/calibration.py:310-322`
- **Invariant** Calibration result dictionaries must supply all attributes expected by the hardware recommender.
- **Reproduction** Run `zeropawn train --calibrate`. The recommender calls `profile.cpu_infer_latencies_ms`. In `calibration.py:315`, the field was renamed to `profile.cpu_latencies_ms`. Python crashes with `AttributeError: 'HardwareProfile' object has no attribute 'cpu_infer_latencies_ms'`.
- **Why tests miss it** Calibration and training CLI flags are tested separately.
- **Fix** Harmonize attribute names across `profile.py`, `calibration.py`, and `recommender.py`.
- **Merged from** HW-06

---

### ZC-134 — Two self-play runs with identical seed are not bit-identical
- **Severity** High | **Confidence** CONFIRMED | **Section** DET
- **Locus** `python/selfplay/worker.py:214-234`
- **Invariant** Running self-play with an identical random seed and git commit must produce bit-identical game trajectories.
- **Reproduction** Run `SelfPlayWorker` twice with `num_concurrent_games=24` and `seed=42`. The runs diverge at ply 1: threads race for inference batch slots, batch sizes vary dynamically between 1 and 24, bfloat16 GEMM tiling reductions shift logits by low-order bits, flipping PUCT action selection in near-tied root positions.
- **Why tests miss it** Tests check only that seeds generate distinct sequences per worker thread.
- **Fix** Implement a deterministic single-worker/round-robin self-play evaluation mode with static batch slots and float32 inference.
- **Merged from** DET-01

---

### ZC-135 — Mid-epoch resume restarts train_loader from batch 0, re-training batches
- **Severity** High | **Confidence** CONFIRMED | **Section** DET
- **Locus** `python/train/train_supervised.py:1424-1435`
- **Invariant** Resumed training runs must resume at the exact batch index where the checkpoint was saved.
- **Reproduction** Save a periodic checkpoint at step 5 mid-epoch 0. Resume training from `checkpoint_step_5.pt`. Line 1425 executes `for epoch in range(start_epoch, total_epochs): for batch in train_loader:`. The DataLoader restarts from batch 0 of epoch 0. Batches 0-4 are fed to the optimizer a second time with advanced learning rates, diverging from an uninterrupted run.
- **Why tests miss it** Tests test checkpoint restoration only at completed epoch boundaries.
- **Fix** Store `batch_idx` in checkpoint metadata and fast-forward the DataLoader to `batch_idx` upon resume.
- **Merged from** DET-02

---

### ZC-136 — Non-thread-safe deque iteration in `MetricsTracker` crashes with RuntimeError
- **Severity** High | **Confidence** CONFIRMED | **Section** SOAK
- **Locus** `python/selfplay/metrics.py:274-304`
- **Invariant** MetricsTracker structures shared across concurrent game threads must be synchronized.
- **Reproduction** Run self-play with 24 workers while `MetricsTracker.compute_metrics()` is called periodically by the logger. Iterating over `self.recent_game_plies` raises `RuntimeError: deque mutated during iteration`. Concurrently, non-atomic counter increments drop updates, causing cumulative counters to desynchronize from worker totals.
- **Why tests miss it** Tests call `record_game` and `compute_metrics` sequentially on a single thread.
- **Fix** Guard all reads, writes, and iterations of metrics deques with a threading lock (`self._lock`).
- **Merged from** SOAK-03

---

### ZC-137 — Soak test self-play disables resignation, tripling game length
- **Severity** High | **Confidence** CONFIRMED | **Section** SOAK
- **Locus** `scripts/soak_test_runner.py:140-148`
- **Invariant** Soak test configurations must reflect production self-play parameters to accurately model game length and memory footprint.
- **Reproduction** In `SoakTestOrchestrator`, `SelfPlayWorker` is constructed with `disable_resign_prob=0.10` but omits `allow_resignation=True`, leaving resignation disabled. Lost games play to the 400-ply cap, tripling average game length and falsely classifying every capped loss as a false resignation.
- **Why tests miss it** Resignation tests pass explicit `allow_resignation=True`.
- **Fix** Pass `allow_resignation=True` in `SoakTestOrchestrator`.
- **Merged from** SOAK-07

---

### ZC-138 — Self-play games do not clear C++ MCTS nn_cache_ on model weight push
- **Severity** High | **Confidence** CONFIRMED | **Section** SOAK
- **Locus** `python/selfplay/worker.py:982-990`
- **Invariant** MCTS neural evaluation caches must be purged when model weights are updated.
- **Reproduction** During self-play, `trainer.push_weights()` updates model weights. Running games spanning 80-120 plies continue searching without clearing `nn_cache_`. Subsequent MCTS searches in those games hit cached evaluations computed by older models, mixing evaluations across multiple network versions while stamping positions with the newest `model_version`.
- **Why tests miss it** Tests use static evaluators where weights never update during a game.
- **Fix** Clear `self.mcts.clear()` in active games when `aggregator.last_model_version` increases.
- **Merged from** SOAK-08

---
