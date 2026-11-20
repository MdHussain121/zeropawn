# WP-H01-NET Audit Remediation Report

## Package Summary
- **Work Package**: WP-H01-NET
- **Issues Owned**: ZC-054, ZC-055, ZC-056
- **Files Touched**:
  - `python/model/chess_net.py`
  - `tests/test_chess_net.py`

---

## Detailed Issue Analysis & Remediation

### ZC-054: `predict_value` mutates BatchNorm running stats in eval mode
- **Severity**: High
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/model/chess_net.py:138-155` (previously cited as 240-248)
- **Root Cause**: `predict_value()` ran a forward pass through `self.forward(x)` without guarding the model's training state or disabling gradient computation. When called during training or on test samples while `model.training == True`, `ResBlock` BatchNorm layers updated running statistics (`running_mean`, `running_var`) on evaluation samples and tracked autograd graphs, corrupting model calibration.
- **Fix**: Wrapped `predict_value()` execution in a `try...finally` block that snapshots `was_training = self.training`, enters `self.eval()`, executes forward evaluation within `with torch.no_grad():`, and restores `self.train()` if the model was originally in training mode.
- **Verification Evidence**:
  - Added unit test `test_predict_value_preserves_train_mode_and_bn_stats` in `tests/test_chess_net.py`.
  - Confirmed that running mean and variance diff is 0.0 before and after prediction when `model.training == True`.
  - Confirmed `val.requires_grad is False` and model mode is correctly preserved in both train and eval modes.
- **Risks**: None; evaluation behavior is preserved while ensuring running statistics are immutable during inference.

---

### ZC-055: `load_state_dict_weights` fails on heterogeneous blocks/filters
- **Severity**: High
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/model/chess_net.py:157-238` (previously cited as 380-392)
- **Root Cause**: Loading weights from a checkpoint or state dict with different filter width (e.g. 128 vs 192) or block depth (e.g. 12 vs 16) lacked validation against target model attributes (`num_blocks`, `num_filters`), causing confusing unhandled PyTorch shape mismatch or missing key errors.
- **Fix**: Added `load_state_dict_weights(model, state_dict, strict=True)` (both as a method on `ChessNet` and as a module-level helper). It explicitly validates:
  1. Metadata `arch_blocks` / `num_blocks` if present in checkpoint dictionary.
  2. Metadata `arch_filters` / `num_filters` if present in checkpoint dictionary.
  3. Residual block depth inferred from `blocks.<idx>.*` keys in the state dict.
  4. Stem conv filter width inferred from `stem_conv.weight` shape.
  On any mismatch, it raises a descriptive `ValueError` detailing the checkpoint vs model dimensions.
- **Verification Evidence**:
  - Added unit test `test_load_state_dict_weights_heterogeneous_arch` in `tests/test_chess_net.py`.
  - Tested:
    - Metadata `arch_blocks` mismatch (12 vs 16) -> raises `ValueError`.
    - Metadata `arch_filters` mismatch (128 vs 192) -> raises `ValueError`.
    - Raw weights tensor block mismatch (12 vs 16 blocks without metadata) -> raises `ValueError`.
    - Raw weights tensor filter mismatch (64 vs 192 stem filters) -> raises `ValueError`.
    - Exact architectural match -> successfully loads state dict.
- **Risks**: None.

---

### ZC-056: `-1e9` overflow in float16 policy mask produces NaN
- **Severity**: High
- **Confidence**: CONFIRMED (ALREADY MITIGATED / FALSE POSITIVE)
- **Status**: FALSE_POSITIVE
- **Locus**: `python/model/chess_net.py:108-109` (cited as 415-422)
- **Analysis**:
  - The audit report claimed line 418 added `-1e9 * (1 - mask)` which in IEEE 754 float16 exceeds the range [-65504, 65504] and causes `-inf` leading to `NaN`.
  - In `python/model/chess_net.py`, line 108 already uses:
    `fill_val = -1e4 if policy_logits.dtype in (torch.bfloat16, torch.float16) else -1e9`
    and masks with `policy_logits.masked_fill(~legal_mask, fill_val)`.
  - For `torch.float16` and `torch.bfloat16`, `-1e4` (-10000.0) is finite, well within the float16 range, and results in valid zero probabilities under `softmax` with zero NaNs.
- **Verification Evidence**:
  - Added unit test `test_forward_fp16_policy_mask_no_nan` in `tests/test_chess_net.py` testing `ChessNet.half()` forward pass with masked illegal moves.
  - Confirmed:
    - `policy_logits` has no NaNs or +/-infs.
    - Masked moves are set to finite sentinel `-10000.0`.
    - Softmax produces non-NaN probabilities summing to 1.0 with 0.0 on masked moves.
- **Risks**: None.

---

## Test Verification Summary
- Command: `python -m pytest tests/test_chess_net.py`
  - Output: 7 passed in 7.28s
- Regression verification on related test suites:
  - Command: `python -m pytest tests/test_model_prediction_semantics.py tests/test_inference_server_reload_safety.py tests/test_policy_inference.py`
  - Output: 23 passed, 2 skipped in 6.40s
