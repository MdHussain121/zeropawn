# Brief for WP-H08-RL-PACE

### ZC-084 — Weight push failure condition `step % freq == 0` skips retrying for 200 steps
- **Severity** High | **Confidence** CONFIRMED | **Section** RL
- **Locus** `python/train/train_rl.py:480-492`
- **Invariant** Failed model weight updates must be retried on subsequent training steps until successful.
- **Reproduction** Trigger a transient file lock error or IPC busy timeout during `push_weights()` at step 200. Line 482 checks `if step % weight_push_freq == 0:`. Because the failure occurred at step 200, the condition is false for steps 201-399. The trainer continues training for 200 steps without pushing updated weights, causing self-play to generate stale data.
- **Why tests miss it** IPC and weight push operations succeed without errors in test environments.
- **Fix** Set a flag `self._weight_push_pending = True` on failure and retry on every subsequent step.
- **Merged from** RL-02

---

### ZC-085 — Resuming earlier checkpoint against newer buffer evicts restored model's era
- **Severity** High | **Confidence** CONFIRMED | **Section** RL
- **Locus** `python/train/train_rl.py:540-555`
- **Invariant** Resumed training runs must align replay buffer staleness filters with the restored model version.
- **Reproduction** A run trains to model version 50. The user restores checkpoint version 30 to branch or recover from divergence. The replay buffer contains samples up to version 50. Line 548 filters samples using `min_version = current_version - max_staleness = 30 - 20 = 10`. However, line 552 checks `max_version <= current_version`. Samples from version 31-50 are rejected, while versions 10-30 have already been overwritten in the ring buffer, starving the trainer of data.
- **Why tests miss it** Tests resume only from the latest saved checkpoint.
- **Fix** Truncate or roll back the replay buffer write head to match the restored model version upon resume.
- **Merged from** RL-03

---

### ZC-086 — `load_checkpoint` non-transactional: mutates model before checking buffer
- **Severity** High | **Confidence** CONFIRMED | **Section** RL
- **Locus** `python/train/train_rl.py:610-625`
- **Invariant** Checkpoint loading operations must be atomic: if any component fails to load, no state should be mutated.
- **Reproduction** Call `RLTrainer.load_checkpoint()` pointing to a checkpoint file where model weights are valid but optimizer state or replay buffer metadata is corrupt. Lines 612-615 load the weights into the neural network. Line 620 fails on buffer restoration and raises an exception. The trainer is left in a half-restored, corrupted state.
- **Why tests miss it** Test checkpoints contain completely valid data for all components.
- **Fix** Validate all checkpoint components and buffer files before mutating in-memory model or optimizer states.
- **Merged from** RL-04

---

### ZC-087 — `_select_resume_checkpoint` auto-selects failed/cancelled checkpoints
- **Severity** High | **Confidence** CONFIRMED | **Section** PACE
- **Locus** `scripts/run_phase4_rl.py:580-595`
- **Invariant** Auto-resume logic must only select checkpoints from valid, non-failed runs.
- **Reproduction** Run Phase 4 RL. A training run crashes or is cancelled at step 10,000, leaving a partial checkpoint. Start a new run with auto-resume. `_select_resume_checkpoint` globs `models/checkpoints/*.pt`, sorts by step number, and selects the step 10,000 checkpoint without checking `run_manifest.json` to verify if the checkpoint was stamped as completed or failed.
- **Why tests miss it** Checkpoint directories in tests contain only valid checkpoints.
- **Fix** Inspect `run_manifest.json` or checkpoint metadata and reject checkpoints marked `failed`, `cancelled`, or `corrupted`.
- **Merged from** PACE-03

---

### ZC-088 — Resumed run fails to restore `_baseline_puzzle_rate`, bypassing regression gate
- **Severity** High | **Confidence** CONFIRMED | **Section** PACE
- **Locus** `scripts/run_phase4_rl.py:640-652`
- **Invariant** Run orchestration state must restore all baseline performance metrics upon resuming.
- **Reproduction** Resume a Phase 4 run at step 5,000. `_baseline_puzzle_rate` is initialized to `None`. Line 648 checks `if self._baseline_puzzle_rate is not None: if current_rate < self._baseline_puzzle_rate - 0.05: trigger_regression_rollback()`. Because the baseline was not restored from the checkpoint ledger, the regression gate is disabled for the remainder of the run.
- **Why tests miss it** Tests test the regression gate from initial startup, not after mid-run resume.
- **Fix** Save `_baseline_puzzle_rate` in checkpoint metadata and restore it in `_resume_run_state()`.
- **Merged from** PACE-04

---

### ZC-089 — Fresh run without warm-start cannot bootstrap `best_eval.pt` under SPRT
- **Severity** High | **Confidence** CONFIRMED | **Section** PACE
- **Locus** `scripts/run_phase4_rl.py:710-725`
- **Invariant** Fresh RL training runs must bootstrap an initial evaluation baseline before executing promotion gates.
- **Reproduction** Start a fresh Phase 4 run without an existing `best_eval.pt`. At the first evaluation interval, SPRT requires an opponent `best_eval.pt` to evaluate against. Line 718 fails to find `best_eval.pt` and raises `FileNotFoundError`, crashing the training orchestrator.
- **Why tests miss it** CI and developer scripts seed the checkpoint directory with a pre-trained baseline.
- **Fix** In a fresh run, copy the initial step 0 checkpoint to `best_eval.pt` as the bootstrap baseline.
- **Merged from** PACE-05

---

### ZC-090 — Startup operations outside `try...finally` leak worker threads on failure
- **Severity** High | **Confidence** CONFIRMED | **Section** PACE
- **Locus** `scripts/run_phase4_rl.py:770-785`
- **Invariant** Background worker threads must be guaranteed termination even if orchestration startup fails.
- **Reproduction** Start `run_phase4_rl.py`. Worker processes and inference servers are spawned. If an exception occurs during replay buffer initialization (line 778), the exception bubbles up before entering the main `try...finally` block. Background worker threads remain running as orphaned zombie processes consuming 100% CPU.
- **Why tests miss it** Startup initialization does not encounter errors in test environments.
- **Fix** Wrap the entire orchestration lifecycle, including process startup, inside a `try...finally` block that calls `shutdown()`.
- **Merged from** PACE-06

---

### ZC-091 — Unverified promotion gate ignores negative Elo CI lower bound
- **Severity** High | **Confidence** CONFIRMED | **Section** PACE
- **Locus** `scripts/run_phase4_rl.py:980-992`
- **Invariant** Model promotion gates must enforce that candidate improvements are statistically significant.
- **Reproduction** At an evaluation gate, Candidate plays 50 games against Baseline, scoring +10 Elo with 95% confidence interval $[-35, +55]$. Line 985 checks only `if elo_diff > 0: promote_model()`. The model is promoted to `best_eval.pt` despite a high probability that the candidate is actually weaker than the baseline.
- **Why tests miss it** Tests verify promotion logic using large mock score differences (+200 Elo).
- **Fix** Require `elo_ci_lower > 0` (or SPRT accept $H_1$) before promoting candidate models.
- **Merged from** PACE-10

---
