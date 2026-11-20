# Brief for WP-H16-HARNESS

### ZC-146 — Parity verification tool crashes because `docs/rename/before/` does not exist
- **Severity** High | **Confidence** CONFIRMED | **Section** HARNESS
- **Locus** `scripts/verify_parity.py:50-52`
- **Invariant** Parity verification tools must validate engine correctness against independent reference implementations or committed fixtures.
- **Reproduction** Run `python scripts/verify_parity.py`. It fails immediately with `FileNotFoundError: Missing before snapshot perft_values.json` because `docs/rename/before/` does not exist in the repository. The script was constructed to compare ZeroPawn against ephemeral worktree snapshots rather than independent engines.
- **Why tests miss it** The script is not wired into continuous integration.
- **Fix** Replace ephemeral snapshot comparison with independent reference comparisons (e.g. python-chess perft tables).
- **Merged from** HARNESS-02

---

### ZC-147 — Baseline MCTS evaluator serializes FEN, artificially inflating batched speedup
- **Severity** High | **Confidence** CONFIRMED | **Section** HARNESS
- **Locus** `scripts/benchmark_batch_sweep.py:112-124`
- **Invariant** Comparative A/B benchmarks must evaluate serial and batched MCTS using identical evaluator representations.
- **Reproduction** In `benchmark_batch_sweep.py` and `benchmark_verification.py:63-75`, `serial_eval` serializes the position to FEN (`game.get_fen()`), reconstructs a new `ChessGame`, and allocates 4,672 Python floats via `.tolist()`. `batched_eval` evaluates contiguous NumPy arrays directly without FEN string serialization, artificially inflating reported "speedup vs serial" metrics.
- **Why tests miss it** The harness asserts no correctness properties on evaluation parity and outputs only relative speedups.
- **Fix** Pass native Game objects or raw state arrays directly in `serial_eval` without FEN round-trips.
- **Merged from** HARNESS-04

---

### ZC-148 — Warmup phase counters not reset in `bench_selfplay.py`, skewing metrics
- **Severity** High | **Confidence** CONFIRMED | **Section** HARNESS
- **Locus** `scripts/bench_selfplay.py:749-768`
- **Invariant** Telemetry counters from uncounted warmup phases must not contaminate measurement window statistics.
- **Reproduction** Run `bench_selfplay.py` with `--warmup-sec 120 --counted-sec 600`. At the warmup transition (lines 531-542), `flush_timeout_count`, `flush_capacity_count`, and cumulative GIL timers are not reset. The final summary divides total counts from both warmup and counted phases by `time.time() - trial_start`, skewing timeout share and GIL metrics.
- **Why tests miss it** Summaries check only that keys exist and metrics are positive floats.
- **Fix** Reset aggregator telemetry counters at the transition from warmup to counted phase.
- **Merged from** HARNESS-05

---

### ZC-149 — `bench_dispatcher_ceiling.py` divides burst latency by 8, reporting 1/8th latency
- **Severity** High | **Confidence** CONFIRMED | **Section** HARNESS
- **Locus** `scripts/bench_dispatcher_ceiling.py:90-95`
- **Invariant** Request turnaround latency must measure individual request duration rather than reciprocal burst throughput.
- **Reproduction** Run `bench_dispatcher_ceiling.py` with `burst_k=8`. A thread submits 8 requests and waits for all of them to complete over interval `burst_latency_ms`. Line 92 divides `burst_latency_ms / 8` and logs this as `per_req_latency_ms`, reporting 1/8th of the true turnaround time experienced by each request.
- **Why tests miss it** Benchmarks check for plausible small latency numbers (<10ms) without checking turnaround semantics.
- **Fix** Time each request event completion individually or label the metric as `amortized_service_time_per_req_ms`.
- **Merged from** HARNESS-07

---

### ZC-150 — Missing `torch.cuda.synchronize()` before stopping timer in GPU profiling
- **Severity** High | **Confidence** CONFIRMED | **Section** HARNESS
- **Locus** `scripts/profile_real_pacing.py:117-128`
- **Invariant** Wall-clock timing of asynchronous GPU operations must synchronize CUDA streams before recording stop time.
- **Reproduction** Run `profile_real_pacing.py`. Lines 117-119 measure `t0 = time.perf_counter(); trainer.train_step(); train_active_time += time.perf_counter() - t0` without calling `torch.cuda.synchronize()`, measuring only CPU kernel launch overhead and incorrectly reporting it as "Total Time Trainer Was Executing on GPU".
- **Why tests miss it** The script prints fractional percentages that look plausible (~5-15%).
- **Fix** Insert `torch.cuda.synchronize()` immediately before recording stop time.
- **Merged from** HARNESS-09

---

### ZC-151 — `profile_trace.py` instruments only sleeping main thread, omitting workers
- **Severity** High | **Confidence** CONFIRMED | **Section** HARNESS
- **Locus** `scripts/profile_trace.py:48-52`
- **Invariant** Multithreaded profiling harnesses must instrument worker threads where computation executes.
- **Reproduction** Run `python scripts/profile_trace.py`. `cProfile.Profile()` profiles only the main thread, which spends >99% of its time sleeping in `time.sleep()`. All MCTS simulations, network inference, and training occur in background worker threads, yielding an output trace that completely omits engine activity.
- **Why tests miss it** The script generates a non-empty text file containing cProfile statistics for the main thread.
- **Fix** Use a thread-aware profiler attached to worker and trainer threads.
- **Merged from** HARNESS-10

---

### ZC-152 — Search scaling benchmark linearly extrapolates from single 100-sim probe
- **Severity** High | **Confidence** CONFIRMED | **Section** HARNESS
- **Locus** `scripts/benchmark_verification.py:226-255`
- **Invariant** Search scaling benchmarks must run actual searches bounded by the target time budget.
- **Reproduction** Run `benchmark_verification.py`. In `benchmark_equal_time`, instead of running searches bounded by time budgets (0.25s, 0.5s, 1.0s), it runs a single 100-sim serial search and a single 500-sim batched search, multiplies rate by budget, and claims the resulting integers are "simulations achievable".
- **Why tests miss it** The report outputs reasonable-looking integers and depth multipliers without verifying against actual time-constrained searches.
- **Fix** Run actual searches with abort callbacks that terminate when the deadline expires.
- **Merged from** HARNESS-12

---

### ZC-153 — `ab_bench.py` passes unsupported `--flush-slack 0`, crashing every trial
- **Severity** High | **Confidence** CONFIRMED | **Section** HARNESS
- **Locus** `scripts/ab_bench.py:46-48`
- **Invariant** A/B benchmarking scripts must only pass CLI parameters supported by target subcommands.
- **Reproduction** Run `python scripts/ab_bench.py --chunk 0:2`. Lines 46-48 pass `--flush-slack 0` to `bench_selfplay.py`. `bench_selfplay.py` has no `--flush-slack` argument and exits with code 2 (`unrecognized arguments`), causing every flush-slack trial to fail.
- **Why tests miss it** `run_one` catches missing summaries and writes `summary_error` to `AB_DONE.json`, allowing the outer script to exit 0.
- **Fix** Remove `--flush-slack` from `CHANGES` or implement the argument in `bench_selfplay.py`.
- **Merged from** HARNESS-13

---

### ZC-154 — CPU fallback benchmark instantiates fresh untrained model instead of weights
- **Severity** High | **Confidence** CONFIRMED | **Section** HARNESS
- **Locus** `scripts/benchmark_concurrency_sweep.py:185-191`
- **Invariant** Fallback benchmarks assessing model inference on CPU must benchmark the evaluated model weights.
- **Reproduction** Run `benchmark_concurrency_sweep.py`. Function `benchmark_cpu_fallback(model: ChessNet, ...)` accepts `model` loaded from checkpoint, but line 190 immediately instantiates `cpu_model = ChessNet(12, 128).cpu().eval()` without loading `model`'s state dict, benchmarking an untrained random model on CPU.
- **Why tests miss it** Random weights have the same tensor shape and run without errors.
- **Fix** Load weights from `model.state_dict()` into `cpu_model`.
- **Merged from** HARNESS-14

---
