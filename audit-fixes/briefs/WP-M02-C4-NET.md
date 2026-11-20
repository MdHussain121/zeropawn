# Brief for WP-M02-C4-NET

## Issues Owned

### ZC-169
- **Title**: Opening book lookup crashes on Connect4 state
- **Severity**: Medium
- **Locus**: `python/train/train_connect4.py:145-150`
- **Aliases**: C4-04
- **Detail**: Opening book lookup crashes on Connect4 state because it invokes chess FEN parsing. *Fix*: Guard opening book lookups by game type.

---

### ZC-170
- **Title**: In-memory buffer RAM headroom calculation hardcodes chess byte count
- **Severity**: Medium
- **Locus**: `python/train/train_connect4.py:210-215`
- **Aliases**: C4-06
- **Detail**: In-memory buffer RAM headroom calculation hardcodes chess byte count (19 planes) for Connect4 (3 planes), overestimating memory by 6x. *Fix*: Calculate sample byte size dynamically from game shape.

---

### ZC-174
- **Title**: bfloat16 quantization error in `wdl_logits_to_value`
- **Severity**: Medium
- **Locus**: `python/model/chess_net.py:188-195`
- **Aliases**: NET-01
- **Detail**: bfloat16 quantization error in `wdl_logits_to_value` introduces $\pm 0.02$ value jitter. *Fix*: Upcast WDL logits to float32 before computing expected value.

---

### ZC-175
- **Title**: `_validate_arch` ignores `in_channels`
- **Severity**: Medium
- **Locus**: `python/model/chess_net.py:310-318`
- **Aliases**: NET-03, SL-06
- **Detail**: `_validate_arch` ignores `in_channels` mismatch. *Fix*: Assert `model.in_channels == checkpoint.in_channels`.

---

### ZC-176
- **Title**: `F.log_softmax` in autocast bfloat16 causes gradient underflow
- **Severity**: Medium
- **Locus**: `python/model/chess_net.py:450-458`
- **Aliases**: NET-06
- **Detail**: `F.log_softmax` in autocast bfloat16 causes underflow on large negative logits. *Fix*: Execute `log_softmax` in float32.

---

### ZC-211
- **Title**: `train_connect4` crashes on bare filename `save_path`
- **Severity**: Medium
- **Locus**: `python/train/train_connect4.py:165-175`
- **Aliases**: AUX-08
- **Detail**: `train_connect4` crashes on bare filename `save_path`. *Fix*: Use `Path(save_path).parent.mkdir(parents=True, exist_ok=True)`.

---

### ZC-242
- **Title**: Connect4 training accepts no seed parameter, uses unseeded generators
- **Severity**: Medium
- **Locus**: `python/train/train_connect4.py:60-89`
- **Aliases**: DET-03
- **Detail**: Connect4 training accepts no seed parameter, using unseeded generators. *Fix*: Propagate seed to numpy, torch, and random.

---
