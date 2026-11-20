# Brief for WP-M08-SL-CKPT

## ZC-203
- **Title**: `prune_checkpoints` candidate filter ignores `rl_ckpt_step_*.pt`
- **Location**: ``python/common/artifacts.py:240-250``
- **Subsystem**: PACE / CKPT
- **Details & Fix**: `prune_checkpoints` candidate filter ignores `rl_ckpt_step_*.pt`. *Fix*: Add `rl_ckpt_step_*.pt` to pruning glob patterns.

## ZC-206
- **Title**: Window WDL loss averages unscaled microbatch losses
- **Location**: ``python/train/train_supervised.py:710-725``
- **Subsystem**: SL
- **Details & Fix**: Window WDL loss averages unscaled microbatch losses instead of sample-weighting. *Fix*: Compute weighted average across microbatches.

## ZC-207
- **Title**: Accumulation remainder executes partial window, skewing schedule
- **Location**: ``python/train/train_supervised.py:840-852``
- **Subsystem**: SL
- **Details & Fix**: Accumulation remainder executes partial window, skewing steps and schedule. *Fix*: Scale gradients appropriately on final microbatch remainder.

## ZC-209
- **Title**: `validate_checkpoints.py` crashes on `sha256: null`
- **Location**: ``scripts/validate_checkpoints.py:85-92``
- **Subsystem**: CKPT
- **Details & Fix**: `validate_checkpoints.py` crashes on `sha256: null`. *Fix*: Treat null sha256 as unvalidated rather than raising TypeError.

## ZC-236
- **Title**: `artifact_lock` resolves paths relative to CWD instead of repo root
- **Location**: ``python/common/artifacts.py:440-452``
- **Subsystem**: ART
- **Details & Fix**: `artifact_lock` resolves paths relative to CWD instead of repo root. *Fix*: Resolve relative to `REPO_ROOT`.
