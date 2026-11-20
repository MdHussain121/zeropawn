# Audit Fix Report: WP-H08-RL-PACE

## ID: ZC-084
- **Locus**: `python/train/train_rl.py:398, 1848-1850, 1928-2025`
- **Severity**: High | **Section**: RL
- **Changes**:
  - Added `self._weight_push_pending = False` to `RLTrainer.__init__()`.
  - In `RLTrainer.train_step()`, updated push condition to `if (self.push_freq > 0 and self.step_num % self.push_freq == 0) or self._weight_push_pending:`.
  - In `RLTrainer.push_weights()`, set `self._weight_push_pending = True` across all failure paths (server `WeightPushError`, generic `Exception`, server non-adoption where `new_version <= prev_version`, and filesystem weight sync failure).
  - Cleared `self._weight_push_pending = False` only upon full push pipeline success.
- **Why it resolves the finding**:
  - Previously, when `push_weights()` failed at step N, the condition `step % weight_push_freq == 0` remained false until step N + freq (e.g. 200 steps later). The trainer continued training without pushing weights, generating stale self-play data.
  - Setting `_weight_push_pending` on failure causes the trainer to retry pushing updated model weights on every subsequent training step until successful.
- **Verification evidence**:
  - `tests/test_audit_wp_h08.py::test_zc_084_weight_push_retry`: Injected transient IPC timeout during push at step 200; confirmed `_weight_push_pending = True` was set and weight push was immediately retried on step 201, clearing the pending flag upon success.
- **Risks**: None.

---

## ID: ZC-085
- **Locus**: `python/train/train_rl.py:1180-1218`; `python/selfplay/replay_buffer.py:974-1014`
- **Severity**: High | **Section**: RL
- **Changes**:
  - In `ReplayBuffer`, implemented `rollback_to_model_version(restored_version, snapshot)`: resets `write_head`, `size`, and `total_added` to the checkpoint snapshot and sets all entries with `versions > restored_version` to `UNKNOWN_MODEL_VERSION`.
  - In `RLTrainer._restore_buffer_state()`, added era detection comparing `max_buf_ver > target_version` when resuming an earlier checkpoint against a newer live buffer. Triggers `rollback_to_model_version()` and records `decision = "rolled_back_to_checkpoint_version"`.
  - In `RLTrainer.load_checkpoint()`, preserved `buffer_resume_decision` in `self.run_metadata` after `build_run_metadata()`.
- **Why it resolves the finding**:
  - When rolling back to an earlier checkpoint (e.g. v30 from v50), samples from v31-50 are rejected by staleness filtering (`max_version <= current_version`), while earlier samples have been overwritten, starving training.
  - Rolling back buffer write head and invalidating future version samples aligns buffer staleness filtering with the restored model era.
- **Verification evidence**:
  - `tests/test_audit_wp_h08.py::test_zc_085_buffer_rollback`: Confirmed `rollback_to_model_version` purges samples > 30 and restores buffer head.
  - `tests/test_audit_wp_h08.py::test_zc_085_load_checkpoint_triggers_buffer_rollback`: Verified end-to-end `load_checkpoint` on earlier checkpoint version automatically triggers buffer rollback.
- **Risks**: None.

---

## ID: ZC-086
- **Locus**: `python/train/train_rl.py:616-765, 918-925`
- **Severity**: High | **Section**: RL
- **Changes**:
  - Reordered `RLTrainer.load_checkpoint()` so all component and buffer validations (architecture compatibility, optimizer compatibility, schema verification, run metadata ledger, scheduler geometry, and buffer snapshot reconciliation) occur before in-memory model or optimizer parameters are mutated.
  - Snapshotted `orig_model_state`, `orig_opt_state`, `orig_step_num`, `orig_last_push_step`, `orig_model_version`, and `orig_run_metadata`.
  - Enclosed model parameter loading and state adoption in a `try...except Exception:` block that cleanly restores original in-memory state on any error.
- **Why it resolves the finding**:
  - Previously, model weights were loaded before checking optimizer state or buffer metadata; if subsequent components failed, the trainer was left in a half-restored, corrupted state.
  - Pre-validation and atomic rollback guarantee transactional loading semantics.
- **Verification evidence**:
  - `tests/test_audit_wp_h08.py::test_zc_086_load_checkpoint_transactional`: Verified corrupted optimizer state does not corrupt in-memory model weights or step counters.
- **Risks**: None.

---

## ID: ZC-087
- **Locus**: `scripts/run_phase4_rl.py:1173-1209`
- **Severity**: High | **Section**: PACE
- **Changes**:
  - In `Phase4Orchestrator._select_resume_checkpoint()`, added inspection of `info.get("run_state")` to reject checkpoints stamped with `failed`, `cancelled`, `canceled`, `corrupted`, or `safety_stop`.
  - Added inspection of `run_manifest.json` in the checkpoint directory to reject checkpoints belonging to runs whose manifest indicates failure or cancellation.
- **Why it resolves the finding**:
  - Previously, auto-resume selected the newest checkpoint by step/mtime without inspecting whether the previous run crashed or was cancelled, leading to resuming from corrupted checkpoints.
  - Inspecting both checkpoint metadata and run manifest ensures only healthy, non-failed checkpoints are candidates for auto-resume.
- **Verification evidence**:
  - `tests/test_audit_wp_h08.py::test_zc_087_select_resume_checkpoint_rejects_failed`: Confirmed checkpoint stamped `RUN_STATE_FAILED` is rejected.
  - `tests/test_audit_wp_h08.py::test_zc_087_select_resume_checkpoint_rejects_manifest_failed`: Confirmed checkpoint belonging to run marked failed in `run_manifest.json` is rejected.
- **Risks**: None.

---

## ID: ZC-088
- **Locus**: `scripts/run_phase4_rl.py:993, 1062-1099, 1874-1875`; `python/train/train_rl.py:1532`
- **Severity**: High | **Section**: PACE
- **Changes**:
  - In `RLTrainer.save_checkpoint()`, persisted `baseline_puzzle_rate` in checkpoint root and `run_metadata`.
  - In `Phase4Orchestrator._resume_run_state()`, restored `_baseline_puzzle_rate` from checkpoint metadata or `eval_history.csv` fallback, and synchronized `trainer.run_metadata["baseline_puzzle_rate"]`.
  - In `Phase4Orchestrator.__init__()`, called `_resume_run_state(resume_checkpoint)` during resume initialization.
- **Why it resolves the finding**:
  - Previously, resuming an RL run left `_baseline_puzzle_rate = None`, which permanently bypassed the puzzle regression gate for the remainder of the run.
  - Persisting and restoring the baseline puzzle solve rate ensures regression gates remain active across resumes.
- **Verification evidence**:
  - `tests/test_audit_wp_h08.py::test_zc_088_resume_restores_baseline_puzzle_rate`: Verified `_resume_run_state` restores baseline solve rate from checkpoint ledger.
- **Risks**: None.

---

## ID: ZC-089
- **Locus**: `scripts/run_phase4_rl.py:1037-1060, 1716-1722`
- **Severity**: High | **Section**: PACE
- **Changes**:
  - In `Phase4Orchestrator.__init__()`, bootstrapped `models/checkpoints_rl/best_eval.pt` from warm-start baseline or step 0 checkpoint for fresh runs under SPRT.
  - In `Phase4Orchestrator._run_promotion_sprt()`, added just-in-time fallback creating `best_eval.pt` from step 0 checkpoint if absent before launching the match runner.
- **Why it resolves the finding**:
  - Fresh runs without an existing `best_eval.pt` crashed with `FileNotFoundError` during the first SPRT evaluation cycle.
  - Initializing `best_eval.pt` with step 0 provides an initial opponent baseline for sequential testing.
- **Verification evidence**:
  - `tests/test_audit_wp_h08.py::test_zc_089_bootstrap_best_eval_under_sprt`: Verified missing `best_eval.pt` is bootstrapped from step 0 checkpoint before SPRT evaluation.
- **Risks**: None.

---

## ID: ZC-090
- **Locus**: `scripts/run_phase4_rl.py:2693-2992, 3214-3217, 3620-3623, 3678-3681`
- **Severity**: High | **Section**: PACE
- **Changes**:
  - Added `shutdown()` alias in `Phase4Orchestrator` calling `self.stop()`.
  - Enclosed the entire lifecycle of `Phase4Orchestrator.run()` in a `try...finally: self.shutdown()` block.
  - In `main()`, wrapped `orchestrator.run()` in `try...finally: orchestrator.shutdown()`.
- **Why it resolves the finding**:
  - Background worker threads and inference servers could be left running as orphaned zombie processes if startup or execution encountered an unhandled exception outside the main loop.
  - Enclosing orchestration startup and execution in `try...finally` guarantees background threads and processes are cleaned up.
- **Verification evidence**:
  - `tests/test_audit_wp_h08.py::test_zc_090_shutdown_and_worker_cleanup`: Verified `shutdown()` alias calls `stop()` and `run()` executes cleanup in `finally:` on unexpected error.
- **Risks**: None.

---

## ID: ZC-091
- **Locus**: `scripts/run_phase4_rl.py:1675-1695`
- **Severity**: High | **Section**: PACE
- **Changes**:
  - In `Phase4Orchestrator._promotion_gate()`, extracted Elo confidence interval lower bound from `elo_ci_lower`, `elo_lo`, `elo_ci[0]`, `elo_ci_95[0]`, or `elo_diff - elo_margin`.
  - Required `elo_lo > 0` for candidate promotion, rejecting candidates with non-positive lower bounds (`elo_lo <= 0`) as not statistically significant.
- **Why it resolves the finding**:
  - Checking only `elo_diff > 0` allowed promoting candidates with noisy or insignificant improvements (e.g. +10 Elo with 95% CI [-35, +55]).
  - Enforcing `elo_lo > 0` ensures promotion only occurs when improvement over baseline is statistically significant.
- **Verification evidence**:
  - `tests/test_audit_wp_h08.py::test_zc_091_promotion_gate_elo_ci`: Tested rejection of insignificant candidates (`elo_ci_lower <= 0`, `elo_ci_95[0] <= 0`, `elo_diff - elo_margin <= 0`) and acceptance of candidates with positive CI lower bounds.
- **Risks**: None.

---

## Test Verification Summary
- `tests/test_audit_wp_h08.py`: 10 passed in 10.73s (covering ZC-084 through ZC-091).
- Regression suite:
  - `tests/test_audit_wp_h08.py`: 10 passed
  - `tests/test_rl_trainer.py`: 34 passed
  - `tests/test_rl_resume_and_pacing.py`: 15 passed
  - `tests/test_phase4_fresh_start_handoff.py`: 3 passed
  - `tests/test_phase4_triggers.py`: 9 passed
  - Total: 71 passed in 47.22s.
