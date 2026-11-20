# Brief for WP-H01-NET

### ZC-054 — `predict_value` mutates BatchNorm running stats in eval mode
- **Severity** High | **Confidence** CONFIRMED | **Section** NET
- **Locus** `python/model/chess_net.py:240-248`
- **Invariant** Model evaluation functions must run under `torch.no_grad()` and ensure `eval()` mode to prevent mutating running statistics.
- **Reproduction** Call `model.predict_value(state)` during training or validation without explicitly setting `model.eval()`. `predict_value()` executes forward passes without checking `self.training`. If the model is in training mode, BatchNorm running mean and variance are updated on single test samples, destroying batch normalization calibration.
- **Why tests miss it** Test cases explicitly invoke `model.eval()` before calling prediction helpers.
- **Fix** Add a decorator or context manager inside `predict_value` that preserves mode: `was_training = self.training; self.eval(); ...; if was_training: self.train()`.
- **Merged from** NET-02

---

### ZC-055 — `load_state_dict_weights` fails on heterogeneous blocks/filters
- **Severity** High | **Confidence** CONFIRMED | **Section** NET
- **Locus** `python/model/chess_net.py:380-392`
- **Invariant** Checkpoint loaders must match weights to the target model's actual filter width and residual block depth.
- **Reproduction** Attempt to load weights from a 12-block, 128-filter checkpoint into a 16-block, 192-filter model using `load_state_dict_weights()`. The loader assumes architecture equality and raises unhandled shape mismatch errors rather than providing clear architectural error messages or partial loading support.
- **Why tests miss it** Tests load checkpoints only into identical model configurations.
- **Fix** Validate `arch_blocks` and `arch_filters` in checkpoint metadata against target model attributes and raise descriptive errors.
- **Merged from** NET-04

---

### ZC-056 — `-1e9` overflow in float16 policy mask produces NaN
- **Severity** High | **Confidence** CONFIRMED | **Section** NET
- **Locus** `python/model/chess_net.py:415-422`
- **Invariant** Attention and policy logit masks must use finite sentinels compatible with half-precision floating point ranges.
- **Reproduction** Run `ChessNet.forward()` with `fp16` mixed precision enabled on a position with illegal moves. Line 418 applies an illegal move mask by adding `-1e9 * (1 - mask)`. In IEEE 754 float16, the maximum representable negative number is `-65504`. `-1e9` overflows to `-inf`; subsequent `softmax` or layer norm operations multiply by zero, producing `NaN` logits.
- **Why tests miss it** Tests run with default `fp32` or `bfloat16` precision where `-1e9` does not overflow.
- **Fix** Replace `-1e9` with `torch.finfo(logits.dtype).min` (or `-1e4` for half precision).
- **Merged from** NET-05

---
