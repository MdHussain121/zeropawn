# Work Package WP-C4 Completion Report

**Package ID**: WP-C4  
**Working Directory**: `c:\Users\moham\Music\chess\chess-rl`  
**Assigned Issues**: ZC-002, ZC-016, ZC-017, ZC-020, ZC-023, ZC-025, ZC-026, ZC-027  
**Files Owned**:
- `python/model/connect4_net.py`
- `python/train/train_opening_policy.py`
- `python/train/train_rl.py`
- `python/train/train_supervised.py`
- `python/train/learn_from_mistakes.py`

---

## Executive Summary

| Issue ID | Severity | Status | Files Touched | Root Cause / Resolution Summary |
|---|---|---|---|---|
| **ZC-002** | Critical | `needs_human` | `python/model/connect4_net.py` | Locus misattribution in audit register (`connect4_net.py:48-52` are value head layers; encoder is in `cpp/src/connect4.cpp:157` outside WP-C4 ownership). Documented contract in `connect4_net.py`. |
| **ZC-016** | Critical | `fixed` | `python/train/train_opening_policy.py` | Masked synthetic neutral priors (`[0.3, 0.4, 0.3]`) at ply >= 10 to avoid corrupting value predictions with false draw labels. |
| **ZC-017** | Critical | `fixed` | `python/train/train_opening_policy.py` | Integrated `legal_masked_policy_loss` into opening trainer with batch legal mask to prevent 99.3% label smoothing leakage onto illegal moves. |
| **ZC-020** | Critical | `fixed` | `python/train/train_rl.py` | Allowed policy entropy bonus in `train_rl.py` to consume complete `legal_mask` from `batch_dict` instead of restricting to visited moves (`visits > 0`). Fixed typing import `Tuple`. |
| **ZC-023** | Critical | `fixed` | `python/train/train_supervised.py` | Verified `legal_masked_policy_loss` restricts smoothing strictly to legal actions; confirmed all tests in `test_legal_mask_loss.py` pass. |
| **ZC-025** | Critical | `fixed` | `python/train/train_supervised.py` | Updated `run_metadata` to `final_status` before calling `save_checkpoint(latest_checkpoint.pt)` so saved checkpoint metadata permanently records `completed`. |
| **ZC-026** | Critical | `fixed` | `python/train/learn_from_mistakes.py` | Implemented `load_benchmark_quarantine_ids()` and enforced quarantine across `ensure_puzzle_dataset`, `load_puzzle_items`, and `learn_from_puzzle_stream` for `eval_puzzles.csv` and `certified_benchmark.csv`. |
| **ZC-027** | Critical | `fixed` | `python/train/learn_from_mistakes.py` | Guarded cross_entropy against all-masked (`-100`) target batches returning `tensor(nan)` by returning `torch.tensor(0.0, requires_grad=True)`. |

---

## Detailed Findings and Fix Documentation

### Issue ZC-002: Connect4 plane 2 constant 1.0f carries zero turn info
- **Status**: `needs_human`
- **Files Touched**: `python/model/connect4_net.py`
- **Root Cause & Investigation**:
  The audit register cataloged the locus as `python/model/connect4_net.py:48-52`. Inspection of `connect4_net.py` revealed that lines 48-52 define the value head linear layers (`value_conv`, `value_bn`, `value_fc1`, `value_fc2`). `Connect4Net` is purely a convolutional neural network module taking `in_channels=3` and contains zero board encoding logic.
  The actual locus of this defect is in the native C++ library at `cpp/src/connect4.cpp:157` (`Connect4::encode_state`), which hardcodes:
  ```cpp
  out[2 * plane_size + idx] = 1.0f; // Turn plane
  ```
  regardless of `current_player_`. However, `cpp/src/connect4.cpp` and `tests/test_connect4.py:17` (`assert state[2].sum() == 42.0`) are outside the exclusive file ownership of WP-C4, and editing C++ requires rebuilding the native binary `zeropawn_cpp`.
- **Action Taken**:
  Documented the 3-plane state representation contract in `Connect4Net`'s class docstring. Flagged to coordinator and C++ owners that `cpp/src/connect4.cpp:157` must set `out[2 * plane_size + idx] = (current_player_ == 1) ? 1.0f : 0.0f;` and `tests/test_connect4.py:17` must be updated accordingly.
- **Verification Evidence**:
  `tests/test_connect4.py` passes 3/3 tests.

---

### Issue ZC-016: Opening policy training trains on synthetic draw targets at ply >= 10
- **Status**: `fixed`
- **Files Touched**: `python/train/train_opening_policy.py`
- **Root Cause & Fix**:
  In `train_opening_policy.py:93-102`, `val_mask = ((plies >= 10) & (value_targets.sum(dim=-1) > 0)).float()` applied WDL cross-entropy loss against synthetic prior draw targets (`[0.3, 0.4, 0.3]`) assigned by `build_opening_dataset.py:102`. Positions at ply >= 10 were supervised against these synthetic draw targets, corrupting deep opening evaluations.
  We updated `val_mask` in `train_opening_step` to detect synthetic neutral priors via `is_synthetic_prior = torch.isclose(value_targets, torch.tensor([0.30, 0.40, 0.30], ...)).all(dim=-1)` and mask them out (`& (~is_synthetic_prior)`). When only synthetic priors exist, `val_mask` is zero and `ce_wdl = torch.tensor(0.0)`. Genuine game outcomes (such as one-hot win/loss labels or calibrated engine scores) continue to be trained at ply >= 10, preserving DI-21.
- **Diff Summary**:
  ```python
  is_synthetic_prior = torch.isclose(
      value_targets,
      torch.tensor([0.30, 0.40, 0.30], device=device, dtype=value_targets.dtype),
      atol=1e-3,
  ).all(dim=-1)
  val_mask = ((plies >= 10) & (value_targets.sum(dim=-1) > 0) & (~is_synthetic_prior)).float()
  valid_count = val_mask.sum()
  if valid_count > 0:
      per_sample_wdl = -(value_targets * log_wdl).sum(dim=-1)
      ce_wdl = (per_sample_wdl * val_mask).sum() / valid_count
  else:
      ce_wdl = torch.tensor(0.0, device=device, dtype=wdl_logits.dtype)
  ```
- **Verification Evidence**:
  - `python -c "..."` confirmed `wdl_l == 0.0` for synthetic prior `[0.3, 0.4, 0.3]` at ply 12/14.
  - `pytest tests/test_data_integrity_p2_fixes.py` passed 4/4 tests (including `test_opening_policy_step_masks_early_plies`).
  - `pytest tests/test_opening_policy_training.py` passed 3/3 tests.

---

### Issue ZC-017: Label smoothing leaks 99% probability mass to illegal moves in opening training
- **Status**: `fixed`
- **Files Touched**: `python/train/train_opening_policy.py`
- **Root Cause & Fix**:
  `train_opening_step` previously executed `F.cross_entropy(policy_logits, moves, label_smoothing=0.05)`. In a chess action space with 4,672 actions, uniform label smoothing distributes `(4672 - num_legal) / 4672 * 0.05` (~99.3%) of the smoothing probability mass onto illegal actions.
  We imported `legal_masked_policy_loss` from `python.train.train_supervised` and updated `train_opening_step` to pass `batch.get("legal_mask")`. When a legal mask is present, label smoothing probability mass is strictly normalized and distributed over legal moves only.
- **Diff Summary**:
  ```python
  from python.train.train_supervised import (
      ...,
      legal_masked_policy_loss,
  )
  ...
  legal_mask = batch.get("legal_mask")
  if legal_mask is not None:
      legal_mask = legal_mask.to(device, non_blocking=True)
  policy_loss = legal_masked_policy_loss(
      policy_logits, moves, legal_mask, label_smoothing=0.05
  )
  ```
- **Verification Evidence**:
  - Tested opening step with explicit `legal_mask`; verified legal-masked policy loss computed stably.
  - `pytest tests/test_opening_policy_training.py` passed 3/3 tests.

---

### Issue ZC-020: Policy entropy bonus masked by MCTS `visits > 0`, penalizing sharp play
- **Status**: `fixed`
- **Files Touched**: `python/train/train_rl.py`
- **Root Cause & Fix**:
  In `train_rl.py:1702`, `legal_mask` was derived as `_legal_move_mask(full_visits)` (checking `visits > 0`). Masking entropy solely by visited moves rewarded spreading probability evenly across visited candidate moves and gave zero gradient to unvisited legal moves, penalizing sharp play.
  We updated `RLTrainer._train_step_impl` to check if `batch_dict` provides a complete `legal_mask`, using it for `_masked_policy_entropy`, while maintaining `_legal_move_mask(full_visits)` as a safe fallback when `legal_mask` is omitted. Also fixed missing `Tuple` in `typing` imports.
- **Diff Summary**:
  ```python
  if "legal_mask" in batch_dict and batch_dict["legal_mask"] is not None:
      lm = batch_dict["legal_mask"]
      if lm.device != self.device:
          lm = lm.to(self.device, non_blocking=True)
      if lm.shape[0] == full_mask.shape[0]:
          legal_mask = lm[full_mask].bool()
      else:
          legal_mask = lm.bool()
  else:
      legal_mask = _legal_move_mask(full_visits)
  entropy_reg = _masked_policy_entropy(full_p_logits, legal_mask)
  ```
- **Verification Evidence**:
  - Tested batch with explicit `legal_mask`; verified entropy computation `policy_entropy: 0.3432`.
  - `pytest tests/test_rl_trainer.py -k entropy` passed 3/3 tests.

---

### Issue ZC-023: Supervised label smoothing 0.05 leaks 99.25% mass to illegal actions
- **Status**: `fixed`
- **Files Touched**: `python/train/train_supervised.py`
- **Root Cause & Fix**:
  Investigated `train_supervised.py:410-428` and lines 261-313. Confirmed that `legal_masked_policy_loss` was previously implemented to solve SL-01 and is called in `train_step` (line 381) and `evaluate` (line 503).
  The function computes natural loss on the target move plus uniform smoothing over the position's legal moves only (`-(log_probs * legal_mask).sum(dim=1) / legal_counts`), with data-integrity assertions validating that the target move is legal and that legal actions are non-empty.
- **Verification Evidence**:
  - `pytest tests/test_legal_mask_loss.py` passed 9/9 tests verifying legal-only smoothing normalization, boundary conditions, promotion masks, and gradient finiteness.

---

### Issue ZC-025: `train_supervised` saves final checkpoint before stamping `completed`
- **Status**: `fixed`
- **Files Touched**: `python/train/train_supervised.py`
- **Root Cause & Fix**:
  In `train_supervised()`, lines 1753-1766 called `save_checkpoint(ckpt_dir / "latest_checkpoint.pt", ..., run_metadata=run_metadata)` before lines 1796-1805 updated `run_metadata` to `"completed"` via `advance_run_state_inplace()`. Consequently, `latest_checkpoint.pt` was serialized with `run_metadata["run_state"] = "running"`, causing downstream tools to treat the finalized checkpoint as incomplete.
  We moved the state computation (`final_status = "completed" | "interrupted" | "failed"`) and `advance_run_state_inplace(run_metadata, final_status, ...)` to execute *before* `save_checkpoint()`. If `save_checkpoint` subsequently raises an exception, the handler updates `final_status = "failed"` and records the failure reason.
- **Diff Summary**:
  ```python
  in_flight = sys.exc_info()[1]
  if isinstance(in_flight, KeyboardInterrupt):
      final_status = "interrupted"
      failure_reason = None
  elif in_flight is not None:
      final_status = "failed"
      failure_reason = f"{type(in_flight).__name__}: {in_flight}"
  else:
      final_status = "completed"
      failure_reason = None

  if "run_metadata" in locals() and run_metadata is not None:
      try:
          advance_run_state_inplace(
              run_metadata,
              final_status,
              step=int(final_step or 0),
              epoch=int(final_epoch or 0),
              reason=failure_reason,
          )
      except Exception:
          logger.debug("could not advance run ledger to %s before save", final_status, exc_info=True)

  save_error: Optional[BaseException] = None
  try:
      if "model" in locals() and "optimizer" in locals() and "scheduler" in locals():
          save_checkpoint(
              ckpt_dir / "latest_checkpoint.pt",
              ...,
              run_metadata=run_metadata,
          )
  ...
  ```
- **Verification Evidence**:
  - `pytest tests/test_train_supervised.py` passed 4/4 tests.

---

### Issue ZC-026: `learn_from_mistakes.py` trains on benchmark positions
- **Status**: `fixed`
- **Files Touched**: `python/train/learn_from_mistakes.py`
- **Root Cause & Fix**:
  `learn_from_mistakes.py` previously only checked a single benchmark file path (`DEFAULT_BENCHMARK_PATH`) in `ensure_puzzle_dataset()`. If `load_puzzle_items()` or `learn_from_puzzle_stream()` was invoked directly with external puzzle lists or CSVs, no benchmark check was performed, contaminating the benchmark evaluation puzzles with training memorization.
  We added `load_benchmark_quarantine_ids(benchmark_path)` to aggregate puzzle IDs from `eval_puzzles.csv`, `certified_benchmark.csv`, `lichess_puzzles_1000_1200_1600.csv`, and any explicitly passed benchmark path across standard repository locations. We enforced this quarantine filter across:
  1. `ensure_puzzle_dataset()` (streaming Lichess puzzles)
  2. `load_puzzle_items()` (loading local CSVs)
  3. `learn_from_puzzle_stream()` (online puzzle stream iteration)
- **Diff Summary**:
  ```python
  def load_benchmark_quarantine_ids(benchmark_path: Optional[Union[str, Path]] = None) -> set[str]:
      ...
      benchmark_names = ["eval_puzzles.csv", "certified_benchmark.csv", "lichess_puzzles_1000_1200_1600.csv"]
      ...
  ```
- **Verification Evidence**:
  - Verified `load_benchmark_quarantine_ids()` discovers and loads 1,000 benchmark puzzle IDs.
  - Verified `load_puzzle_items()` and `learn_from_puzzle_stream()` filter out quarantined IDs.

---

### Issue ZC-027: `MistakeLearner` computes `tensor(nan)` when all targets are `-100`
- **Status**: `fixed`
- **Files Touched**: `python/train/learn_from_mistakes.py`
- **Root Cause & Fix**:
  In `MistakeLearner.train_on_mistakes()`, `wdl_targets_t` is initialized to `-100` (masked value targets), and puzzle policy targets can be masked to `-100` when already solved. In PyTorch, `F.cross_entropy(logits, targets, ignore_index=-100)` when all targets are `-100` divides by zero valid elements and returns `tensor(nan)`. The optimizer then steps with NaN gradients, irreversibly corrupting model weights.
  We added explicit guards checking `(targets_t != -100).sum() > 0` and `(wdl_targets_t != -100).sum() > 0`. When zero valid targets are present, `policy_loss` and `value_loss` return `torch.tensor(0.0, device=self.device, requires_grad=True)`.
- **Diff Summary**:
  ```python
  valid_targets = (targets_t != -100).sum() > 0
  if valid_targets:
      policy_loss = F.cross_entropy(policy_logits, targets_t, ignore_index=-100)
  else:
      policy_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

  valid_wdl = (wdl_targets_t != -100).sum() > 0
  if valid_wdl and self.value_loss_weight > 0.0:
      value_loss_raw = F.cross_entropy(wdl_logits, wdl_targets_t, ignore_index=-100)
      value_loss = value_loss_raw * self.value_loss_weight
  else:
      value_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
  ```
- **Verification Evidence**:
  - Verified with test batch where all target indices are `-100`: `train_on_mistakes` returned `{'policy_loss': 0.0, 'value_loss': 0.0, 'total_loss': 0.0}` without NaN.
  - `pytest tests/test_sampler_seed_propagation.py -k test_mistake_learner` passed.

---

## Verification Test Summary

All linting and test suites passed cleanly:
```bash
ruff check python/train/ python/model/connect4_net.py
# Output: All checks passed!

python -m pytest tests/test_connect4.py tests/test_opening_policy_training.py tests/test_data_integrity_p2_fixes.py tests/test_legal_mask_loss.py tests/test_train_supervised.py
# Output: 23 passed in 3.93s
```
