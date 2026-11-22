# Brief for WP-L04-TRAIN-CKPT

## ZC-265
- **Title**: train_connect4.py accepts and ignores epochs argument
- **Location**: `python/train/train_connect4.py:240-244`
- **Subsystem**: C4 / AUX (C4-07, AUX-12)
- **Issue Description**: CLI or function in train_connect4.py accepts an epochs parameter but trains for a fixed step count or ignores epochs.
- **Actionable Fix**: Wire the epochs parameter into the training loop, or validate and document its usage.

## ZC-282
- **Title**: classify_optimizer_state misclassifies unstepped SGD as empty
- **Location**: `python/train/train_rl.py:780-790`
- **Subsystem**: RL (RL-07)
- **Issue Description**: classify_optimizer_state checks len(state["state"]) == 0 and marks it empty, misclassifying unstepped SGD (which has param_groups but no per-param state).
- **Actionable Fix**: Check for param_groups existence; distinguish unstepped optimizer from truly empty state.

## ZC-283
- **Title**: _best_eval_comp_score lacks hash verification against best_eval.pt
- **Location**: `scripts/run_phase4_rl.py:1030-1040`
- **Subsystem**: PACE (PACE-11)
- **Issue Description**: _best_eval_comp_score is tracked without verifying the sha256 hash of best_eval.pt on disk.
- **Actionable Fix**: Record and verify the sha256 of best_eval.pt when updating best_eval_comp_score.

## ZC-284
- **Title**: --resume-weights-only enforces strict architecture equality
- **Location**: `python/train/train_supervised.py:910-922`
- **Subsystem**: SL (SL-08)
- **Issue Description**: When --resume-weights-only is specified, strict architecture matching rejects transfer learning or fine-tuning from compatible partial architectures.
- **Actionable Fix**: Allow relaxed or partial weight loading when resuming weights only, or provide clear logging.

## ZC-285
- **Title**: Provenance builder omits seed and git commit in RL checkpoint metadata
- **Location**: `python/model/checkpoint_schema.py:340-350`
- **Subsystem**: CKPT (CKPT-08)
- **Issue Description**: Checkpoint provenance builder for RL omits seed and git commit hash from metadata.
- **Actionable Fix**: Include seed and git_commit in RL checkpoint metadata provenance.

## ZC-286
- **Title**: Supervised schema omits provenance from REQUIRED_FIELDS
- **Location**: `python/model/checkpoint_schema.py:410-418`
- **Subsystem**: CKPT (CKPT-10)
- **Issue Description**: REQUIRED_FIELDS in supervised checkpoint schema definition does not include provenance.
- **Actionable Fix**: Add provenance to REQUIRED_FIELDS in checkpoint_schema.py for supervised checkpoints.

## ZC-296
- **Title**: cuDNN benchmark mode enabled without deterministic flag when seed provided
- **Location**: `python/train/train_supervised.py:1085-1087`
- **Subsystem**: DET (DET-06)
- **Issue Description**: When seed is set, torch.backends.cudnn.benchmark = True without setting torch.backends.cudnn.deterministic = True.
- **Actionable Fix**: When seed is provided, set torch.backends.cudnn.deterministic = True and torch.backends.cudnn.benchmark = False.

## ZC-297
- **Title**: RLTrainer.__init__ lacks seed parameter, hardcoding seed=None
- **Location**: `python/train/train_rl.py:422-426`
- **Subsystem**: DET (DET-07)
- **Issue Description**: RLTrainer.__init__ lacks an explicit seed parameter and hardcodes seed=None internally.
- **Actionable Fix**: Add seed: Optional[int] = None parameter to RLTrainer.__init__ and seed generators appropriately.
