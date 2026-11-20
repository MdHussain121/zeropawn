# WP-M08-SL-CKPT Audit Remediation Report

## Package Summary
- **Work Package**: WP-M08-SL-CKPT
- **Issues Owned**: ZC-203, ZC-206, ZC-207, ZC-209, ZC-236
- **Files Touched**:
  - `python/train/train_supervised.py`
  - `python/common/artifacts.py`
  - `scripts/validate_checkpoints.py`
  - `tests/test_wp_m08_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-203: `prune_checkpoints` candidate filter ignores `rl_ckpt_step_*.pt`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/common/artifacts.py:348-430` / `python/train/train_supervised.py:668-680`
- **Root Cause**: Checkpoint pruning glob patterns and candidate filtering in `artifacts.py` and `save_checkpoint` only checked prefixes `checkpoint_step_` and `phase4_ckpt_v`. RL checkpoints saved under the standard convention `rl_ckpt_step_{step}.pt` were ignored by candidate filtering, preventing periodic cleanup from pruning older RL step checkpoints.
- **Fix**:
  - In `python/common/artifacts.py`, defined `PRUNING_GLOB_PATTERNS = ("checkpoint_step_*.pt", "phase4_ckpt_v*.pt", "rl_ckpt_step_*.pt")`.
  - Added `prune_checkpoints()` in `python/common/artifacts.py` that targets `checkpoint_step_`, `phase4_ckpt_v`, and `rl_ckpt_step_` prefixes while protecting registered and designated artifacts.
  - In `python/train/train_supervised.py` (`save_checkpoint`), imported `prune_checkpoints` from `python.common.artifacts` and included `rl_ckpt_step_` in the candidate prefix check.
- **Verification Evidence**:
  - `tests/test_wp_m08_remediation.py::test_zc203_pruning_glob_patterns_includes_rl_ckpt`: Verified `PRUNING_GLOB_PATTERNS` includes `rl_ckpt_step_*.pt`.
  - `tests/test_wp_m08_remediation.py::test_zc203_prune_checkpoints_prunes_rl_checkpoints`: Created synthetic `rl_ckpt_step_*.pt` checkpoints and verified that pruning retains the newest N and deletes the older files.
  - `tests/test_wp_m08_remediation.py::test_zc203_prune_checkpoints_protects_registered_and_protected`: Verified that protected checkpoints (`best_model.pt`, `live_weights.pt`) are retained.
- **Risks**: None.

---

### ZC-206: Window WDL loss averages unscaled microbatch losses
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/train/train_supervised.py:1550-1605`
- **Root Cause**: `_step_window()` computed window summary metrics (`avg_wdl`, `avg_pol`, `avg_tot`, etc.) by taking an unweighted arithmetic mean over `window_losses` microbatches (`sum(x) / len(window_losses)`). When microbatches had unequal sample sizes (e.g. at dataset boundaries or variable microbatches), smaller microbatches had disproportionate influence on the reported window loss.
- **Fix**:
  - Recorded actual microbatch sample count (`mb_size = b["planes"].shape[0]`) in `window_losses`.
  - Aggregated `avg_wdl`, `avg_pol`, `avg_tot`, `avg_top1`, `avg_top3`, and `avg_ent` as weighted averages weighted by microbatch size (`sum(x * mb_size) / sum(mb_size)`).
  - Derived `effective_samples` and `sps` from actual total sample count in the window.
- **Verification Evidence**:
  - `tests/test_wp_m08_remediation.py::test_zc206_window_losses_weighted_by_microbatch_size`: Verified that with microbatches of unequal sizes (10 samples with loss 1.0, 90 samples with loss 0.0), the aggregated window loss evaluates to the true sample-weighted 0.10 instead of the unweighted 0.50.
- **Risks**: None; identical results on equal microbatches, mathematically exact on unequal microbatches.

---

### ZC-207: Accumulation remainder executes partial window, skewing schedule
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/train/train_supervised.py:365-475, 1520-1550, 1685-1710`
- **Root Cause**: When the number of microbatches in an epoch was not a multiple of `accum_steps`, the leftover microbatches in `batch_buffer` executed as a partial window (`w_size < accum_steps`). Each microbatch was divided by `w_size` rather than `accum_steps`, causing partial windows to execute with full 1.0x gradient magnitude and advancing the optimizer and learning rate scheduler by a full step on incomplete data.
- **Fix**:
  - Added `grad_scale = (w_size / target_accum)` on remainder windows (`w_size < target_accum`).
  - Passed `grad_scale` to `train_step()`, which scales gradients (`p.grad.data.mul_(grad_scale)`) and temporarily scales optimizer learning rate proportionally during `optimizer.step()` before restoring.
  - Added `drop_remainder: bool = False` parameter to `train_supervised()` so callers who require exact step budgets can optionally drop the partial tail.
- **Verification Evidence**:
  - `tests/test_wp_m08_remediation.py::test_zc207_train_step_scales_gradients_on_partial_remainder`: Verified that `train_step` applies `grad_scale` when executing optimizer step on partial remainder windows.
  - `tests/test_wp_m08_remediation.py::test_zc207_train_supervised_accepts_drop_remainder_argument`: Verified that `train_supervised` exposes `drop_remainder`.
- **Risks**: None.

---

### ZC-209: `validate_checkpoints.py` crashes on `sha256: null`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/validate_checkpoints.py:60-95`
- **Root Cause**: `validate_checkpoints.py` accessed `rec.get("sha256")[:16]` directly without checking for `None`. When a registry entry had `sha256: null` (such as legacy or placeholder records), Python raised `TypeError: 'NoneType' object is not subscriptable` or `TypeError: object of type 'NoneType' has no len()`.
- **Fix**:
  - In `scripts/validate_checkpoints.py`, checked `reg_sha = rec.get("sha256")`.
  - If `reg_sha is None`, logged `[UNVALIDATED] {rec['id']}: sha256 is null on disk=...`, added `rec["id"]` to `unvalidated`, and skipped hash verification without failing.
  - Updated the summary report line to include `len(unvalidated)`.
- **Verification Evidence**:
  - `tests/test_wp_m08_remediation.py::test_zc209_validate_checkpoints_null_sha256`: Configured synthetic registry with `sha256: null` records, executed `validate_checkpoints.main()`, and verified clean exit code 0 without `TypeError`.
- **Risks**: None.

---

### ZC-236: `artifact_lock` resolves paths relative to CWD instead of repo root
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/common/artifacts.py:474-515`
- **Root Cause**: In `artifact_lock` and `describe_lock_owner`, `resolved = Path(target)` resolved relative to the current working directory (`os.getcwd()`). This violated the core module invariant: *"1. No CWD-relative resolution. A relative artifact path is resolved against the repository root discovered from this file's location (python.cli.common.REPO_ROOT), never against os.getcwd."* Processes invoking `artifact_lock` from different working directories failed to share mutual exclusion locks.
- **Fix**:
  - In `python/common/artifacts.py`, updated `artifact_lock()` to use `resolved = resolve_artifact_path(target)`.
  - Updated `describe_lock_owner()` to use `resolved = resolve_artifact_path(target)`.
- **Verification Evidence**:
  - `tests/test_wp_m08_remediation.py::test_zc236_artifact_lock_resolves_relative_to_repo_root`: Changed process CWD to a temporary directory and verified that `artifact_lock("models/test.pt")` creates the lock file in `<REPO_ROOT>/models/test.pt.lock`, not in CWD.
  - `tests/test_wp_m08_remediation.py::test_zc236_describe_lock_owner_resolves_relative_to_repo_root`: Verified `describe_lock_owner` resolves paths relative to `REPO_ROOT` across CWD changes.
- **Risks**: None.

---

## Verification & Validation Summary
- `pytest tests/test_wp_m08_remediation.py -v`: 9 passed in 7.65s
- `pytest tests/test_artifact_path_policy.py tests/test_train_supervised.py tests/test_checkpoint_schema_and_modes.py tests/test_wp_h09_sl_ckpt.py`: 58 passed in 10.02s
- `ruff check python/train/train_supervised.py python/common/artifacts.py scripts/validate_checkpoints.py tests/test_wp_m08_remediation.py`: 0 errors (all checks passed)
