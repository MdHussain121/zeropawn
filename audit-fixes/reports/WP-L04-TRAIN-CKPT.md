# WP-L04-TRAIN-CKPT Remediation Report

## Package Summary
- **Work Package**: WP-L04-TRAIN-CKPT
- **Issues Remediated**:
  - **ZC-265**: train_connect4.py accepts and ignores epochs argument (`python/train/train_connect4.py:135-245`)
  - **ZC-282**: classify_optimizer_state misclassifies unstepped SGD as empty (`python/train/train_rl.py:118-175`)
  - **ZC-283**: _best_eval_comp_score lacks hash verification against best_eval.pt (`scripts/run_phase4_rl.py:482-504, 960-965, 1040-1070, 2080-2100, 2240-2245`)
  - **ZC-284**: --resume-weights-only enforces strict architecture equality (`python/train/train_supervised.py:122-185, 1265-1275, 1370-1395`)
  - **ZC-285**: Provenance builder omits seed and git commit in RL checkpoint metadata (`python/model/checkpoint_schema.py:335-375, 535-580`, `python/train/train_rl.py:1530-1560`, `python/train/train_supervised.py:635-655, 1550-1565`)
  - **ZC-286**: Supervised schema omits provenance from REQUIRED_FIELDS (`python/model/checkpoint_schema.py:76-88`)
  - **ZC-296**: cuDNN benchmark mode enabled without deterministic flag when seed provided (`python/train/train_supervised.py:1165-1175`)
  - **ZC-297**: RLTrainer.__init__ lacks seed parameter, hardcoding seed=None (`python/train/train_rl.py:295-325, 440-475`, `scripts/run_phase4_rl.py:962`)
- **Files Owned & Modified**:
  - `python/train/train_connect4.py`
  - `python/train/train_rl.py`
  - `scripts/run_phase4_rl.py`
  - `python/train/train_supervised.py`
  - `python/model/checkpoint_schema.py`
  - `tests/test_wp_l04_remediation.py`

---

## Detailed Remediation

### ZC-265: train_connect4.py accepts and ignores epochs argument
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/train/train_connect4.py:135-245`
- **Root Cause**: `train_connect4` declared `epochs: int = 3` in its signature and CLI callers passed `--epochs`, but inside the training loop only a single batch sampling and optimization step was executed whenever `len(buffer) >= batch_size and g % 5 == 0`, ignoring `epochs`. Additionally, running the script directly via `__main__` did not provide CLI argument parsing.
- **Fix**:
  - Added parameter validation: `if epochs < 1: raise ValueError(...)`.
  - Documented `epochs` parameter in the docstring.
  - Wired `for _ in range(epochs):` around the batch sampling and optimization step when the training buffer is updated.
  - Added an `argparse` CLI block in `if __name__ == "__main__":` to support `--epochs`, `--games` / `--num-games`, `--sims`, `--batch-size`, `--save-path`, and `--seed`.
- **Verification**:
  - `tests/test_wp_l04_remediation.py::test_zc265_train_connect4_epochs_validation`
  - `tests/test_wp_l04_remediation.py::test_zc265_train_connect4_epochs_execution`
  - `tests/test_wp_l04_remediation.py::test_zc265_train_connect4_cli_arguments`

---

### ZC-282: classify_optimizer_state misclassifies unstepped SGD as empty
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/train/train_rl.py:118-175`
- **Root Cause**: In PyTorch, an unstepped optimizer has `len(state["state"]) == 0` because per-parameter state (such as momentum buffers) is allocated lazily on the first `.step()`. However, `param_groups` contains optimizer-specific hyperparameters. `classify_optimizer_state` previously checked `if not isinstance(state, dict) or not state:` and returned `"empty"` unless stamped, incorrectly classifying unstepped SGD as `"empty"` rather than `"SGD"`.
- **Fix**:
  - Inspected `param_groups` in `classify_optimizer_state` when per-parameter `state` is empty or lacks keys.
  - Detected SGD-specific keys (`momentum`, `dampening`, `nesterov`) and Adam-specific keys (`betas`, `eps`, `amsgrad`).
  - Distinguished unstepped SGD/AdamW from truly empty state (e.g. absent optimizer state, empty dict, or generic param groups with only `lr` and `params`).
  - Maintained full backwards compatibility with all existing tests in `tests/test_rl_resume_and_pacing.py`.
- **Verification**:
  - `tests/test_wp_l04_remediation.py::test_zc282_classify_optimizer_state_unstepped_sgd`
  - `tests/test_wp_l04_remediation.py::test_zc282_classify_optimizer_state_unstepped_adamw`
  - `tests/test_wp_l04_remediation.py::test_zc282_classify_optimizer_state_truly_empty`
  - Existing suite `tests/test_rl_resume_and_pacing.py` passes 100%.

---

### ZC-283: _best_eval_comp_score lacks hash verification against best_eval.pt
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `scripts/run_phase4_rl.py:482-504, 960-965, 1040-1070, 2080-2100, 2240-2245`
- **Root Cause**: `_best_eval_comp_score` was read from `best_eval.json` on resume without verifying that the SHA-256 hash of `best_eval.pt` on disk matched the recorded `checkpoint_sha256`. If `best_eval.pt` was tampered with, truncated, or replaced, the orchestrator continued comparing candidates against an unverified baseline score.
- **Fix**:
  - Added `self._best_eval_sha256: Optional[str] = None` tracking in `Phase4Orchestrator`.
  - In `__init__`, verified on-disk `best_eval.pt` hash against `checkpoint_sha256` in `best_eval.json`; on hash mismatch, logged a loud warning and reset `_best_eval_comp_score` and `_best_eval_sha256` to `None`.
  - In bootstrap logic, computed and recorded the SHA-256 of `best_eval.pt` immediately upon copying.
  - In `_promote_best_eval`, recorded `self._best_eval_sha256 = candidate_sha` alongside updating `self._best_eval_comp_score`.
  - In `run_evaluation`, re-verified the on-disk SHA-256 of `best_eval.pt` against `_best_eval_sha256`; if mismatched or missing, reset `_best_eval_comp_score = None`.
- **Verification**:
  - `tests/test_wp_l04_remediation.py::test_zc283_best_eval_hash_verification`

---

### ZC-284: --resume-weights-only enforces strict architecture equality
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/train/train_supervised.py:122-185, 1265-1275, 1370-1395`
- **Root Cause**: When `--resume-weights-only` was specified for transfer learning or fine-tuning, `_validate_arch` strictly asserted that `num_blocks`, `num_filters`, and `in_channels` matched exactly, raising `RuntimeError` and preventing transfer between compatible models (e.g. 2-block backbone into 4-block model).
- **Fix**:
  - Added `relaxed: bool = False` parameter to `_validate_arch`. When `relaxed=True`, architecture differences are logged as warnings rather than raising `RuntimeError`.
  - Passed `relaxed=resume_weights_only` to `_validate_arch` during checkpoint loading.
  - In `model.load_state_dict`, implemented relaxed partial weight loading when `resume_weights_only=True`: filtered compatible tensors with matching shape, loaded with `strict=False`, and logged the count of loaded, missing, mismatched-shape, and extra keys. Full resume (`resume_weights_only=False`) continues to enforce strict matching.
- **Verification**:
  - `tests/test_wp_l04_remediation.py::test_zc284_validate_arch_relaxed_vs_strict`
  - `tests/test_wp_l04_remediation.py::test_zc284_partial_weight_loading_for_transfer_learning`

---

### ZC-285: Provenance builder omits seed and git commit in RL checkpoint metadata
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/model/checkpoint_schema.py:335-375, 535-580`, `python/train/train_rl.py:1530-1560`, `python/train/train_supervised.py:635-655, 1550-1565`
- **Root Cause**: `build_provenance` in `python/model/checkpoint_schema.py` omitted `seed` from its signature and output dict. In `build_run_metadata`, `git_commit` was not automatically resolved when omitted. In `RLTrainer.save_checkpoint`, `seed` and `git_commit` were not passed to `build_provenance`.
- **Fix**:
  - Added `seed: Optional[int] = None` and `git_commit: Optional[str] = None` to `build_provenance`, including `seed` and `git_commit` in the returned dictionary.
  - Auto-resolved git commit in `build_run_metadata` when `git_commit is None`.
  - Passed `seed=self.seed` and `git_commit=ledger.get("git_commit")` from `RLTrainer.save_checkpoint` to `build_provenance`.
  - Passed `seed=seed` and `git_commit=run_metadata.get("git_commit")` in `train_supervised.py`.
- **Verification**:
  - `tests/test_wp_l04_remediation.py::test_zc285_provenance_builder_seed_and_git_commit`
  - `tests/test_wp_l04_remediation.py::test_zc285_rl_checkpoint_records_seed_and_git_commit`

---

### ZC-286: Supervised schema omits provenance from REQUIRED_FIELDS
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/model/checkpoint_schema.py:76-88`
- **Root Cause**: `REQUIRED_FIELDS["supervised"]` in `python/model/checkpoint_schema.py` omitted `"provenance"`, whereas `REQUIRED_FIELDS["rl"]` included it and `train_supervised.py` already writes provenance into supervised checkpoints.
- **Fix**:
  - Added `"provenance"` to `REQUIRED_FIELDS["supervised"]`.
  - Enforced that modern non-legacy supervised checkpoints require `"provenance"`.
- **Verification**:
  - `tests/test_wp_l04_remediation.py::test_zc286_supervised_required_fields_includes_provenance`
  - `tests/test_wp_l04_remediation.py::test_zc286_validate_checkpoint_schema_supervised_provenance`

---

### ZC-296: cuDNN benchmark mode enabled without deterministic flag when seed provided
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/train/train_supervised.py:1165-1175`
- **Root Cause**: When `seed` was specified, `train_supervised` set RNG seeds but then executed `torch.backends.cudnn.benchmark = True if device.type == "cuda" else False` without setting `torch.backends.cudnn.deterministic = True`, compromising reproducibility due to cuDNN algorithm autotuning.
- **Fix**:
  - Updated cuDNN configuration in `train_supervised.py`:
    ```python
    if seed is not None:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True if device.type == "cuda" else False
    ```
- **Verification**:
  - `tests/test_wp_l04_remediation.py::test_zc296_cudnn_deterministic_when_seed_provided`

---

### ZC-297: RLTrainer.__init__ lacks seed parameter, hardcoding seed=None
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/train/train_rl.py:295-325, 440-475`, `scripts/run_phase4_rl.py:962`
- **Root Cause**: `RLTrainer.__init__` had no `seed` parameter and hardcoded `seed=None` when calling `build_run_metadata`. Callers like `scripts/run_phase4_rl.py` had a seed configured but could not pass it to `RLTrainer`.
- **Fix**:
  - Added `seed: Optional[int] = None` to `RLTrainer.__init__`.
  - Stored `self.seed = int(seed) if seed is not None else None`.
  - When `seed is not None`, seeded Python `random`, `np.random`, `torch.manual_seed`, and `torch.cuda.manual_seed_all`.
  - Passed `seed=self.seed` in `build_run_metadata`.
  - Passed `seed=self.seed` in `scripts/run_phase4_rl.py` when instantiating `RLTrainer`.
- **Verification**:
  - `tests/test_wp_l04_remediation.py::test_zc297_rl_trainer_init_seed_parameter`

---

## Verification Summary

All 15 targeted remediation tests pass cleanly:
```
tests/test_wp_l04_remediation.py ............... [100%]
15 passed in 5.16s
```

All existing regression tests pass cleanly:
```
tests/test_connect4.py ........ [ 16%]
tests/test_rl_resume_and_pacing.py ............... [ 47%]
tests/test_checkpoint_schema_and_modes.py ......................... [100%]
48 passed in 13.29s
```

Ruff linting clean across all modified files and directories:
```
ruff check python/train/ scripts/run_phase4_rl.py python/model/ tests/test_wp_l04_remediation.py
All checks passed!
```
