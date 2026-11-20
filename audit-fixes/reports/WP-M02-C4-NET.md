# WP-M02-C4-NET Audit Remediation Report

## Package Summary
- **Work Package**: WP-M02-C4-NET
- **Issues Owned**: ZC-169, ZC-170, ZC-174, ZC-175, ZC-176, ZC-211, ZC-242
- **Files Touched**:
  - `python/train/train_connect4.py`
  - `python/model/chess_net.py`
  - `python/model/connect4_net.py`
  - `python/train/train_supervised.py`
  - `python/train/train_rl.py`
  - `python/selfplay/replay_buffer.py`
  - `python/data/opening_book.py`
  - `python/selfplay/worker.py`
  - `python/cli/commands_train.py`
  - `tests/test_connect4.py`
  - `tests/test_chess_net.py`

---

## Detailed Issue Analysis & Remediation

### ZC-169: Opening book lookup crashes on Connect4 state
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/worker.py:898-906`, `python/data/opening_book.py:168-255`, `python/train/train_connect4.py:46-75`
- **Root Cause**: Opening book lookups in selfplay workers did not guard against non-chess game types (`self.game_type == "chess"`). When `Connect4` was evaluated, `OpeningBook.lookup()` and `is_in_book()` invoked `_canonical_key()` / `_get_board_and_ply()`, which expected a `chess.Board` or an object with `.get_fen()`, raising an unhandled `TypeError: Unsupported board representation`.
- **Fix**: Guarded opening book lookups in `SelfPlayWorker._play_game` with `self.game_type == "chess"`. In `OpeningBook`, added graceful identification of `Connect4` states in `is_in_book` (returns `False`) and `lookup` (returns `None`) rather than crashing.
- **Verification Evidence**:
  - Unit test `test_connect4_opening_book_lookup_guarded` in `tests/test_connect4.py`.
  - Confirmed `OpeningBook().lookup(c4)` returns `None` and `OpeningBook().is_in_book(c4)` returns `False` without exception.
- **Risks**: None; chess book lookups remain unchanged while Connect4 evaluations are safely bypassed.

---

### ZC-170: In-memory buffer RAM headroom calculation hardcodes chess byte count
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/selfplay/replay_buffer.py:870-875`, `python/train/train_connect4.py:43-58`
- **Root Cause**: `ReplayBuffer` checked host RAM headroom before allocating an in-memory ring buffer using a hardcoded byte count `needed_bytes = self.capacity * 23573` (computed specifically for chess: 19 planes of 8x8 + 4672 visits + 21 bytes metadata = 23,573 bytes). For Connect4 (3 planes of 6x7 + 7 actions + 21 bytes metadata = 553 bytes), this overestimated memory requirement by ~42x (and planes by ~6x), causing false-positive memory exhaustion warnings and unwanted fallback to disk memmaps.
- **Fix**: Replaced hardcoded `23573` with dynamic sample byte size calculation based on `(in_channels * height * width * 4) + (num_actions * 4) + 21`. Added `estimate_connect4_sample_bytes()` helper in `python/train/train_connect4.py`.
- **Verification Evidence**:
  - Unit test `test_connect4_dynamic_sample_bytes_and_replay_buffer` in `tests/test_connect4.py`.
  - Verified exact calculation: 553 bytes for Connect4 vs 23,573 bytes for Chess, and verified in-memory `ReplayBuffer` initialization with Connect4 shapes without fallback.
- **Risks**: None.

---

### ZC-174: bfloat16 quantization error in `wdl_logits_to_value`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/model/chess_net.py:126-136`, `python/model/connect4_net.py:99-106`
- **Root Cause**: `wdl_logits_to_value()` computed `F.softmax(wdl_logits, dim=-1)` directly in the input tensor's dtype. When called under `bfloat16` or `float16`, the reduced mantissa precision (7-8 bits) introduced value jitter of up to +-0.02.
- **Fix**: Upcast `wdl_logits.float()` to `torch.float32` prior to softmax and scalar difference calculation in `ChessNet.wdl_logits_to_value` and `Connect4Net.predict_single`.
- **Verification Evidence**:
  - Unit test `test_wdl_logits_to_value_bfloat16_precision` in `tests/test_chess_net.py`.
  - Confirmed returned tensor has dtype `torch.float32` and deviation from theoretical float32 expectation is < 0.005.
- **Risks**: None.

---

### ZC-175: `_validate_arch` ignores `in_channels`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/model/chess_net.py:53, 172-237`, `python/train/train_supervised.py:122-156`
- **Root Cause**: `ChessNet.__init__` omitted `self.in_channels = in_channels`, preventing architectural introspection. Neither `load_state_dict_weights` in `chess_net.py` nor `_validate_arch` in `train_supervised.py` validated input channel count against checkpoint metadata (`in_channels`/`arch_in_channels`) or `stem_conv.weight` dimensions (`shape[1]`), leading to unhandled runtime shape mismatches if mismatched channel weights were loaded.
- **Fix**: Added `self.in_channels = in_channels` to `ChessNet`. Updated `load_state_dict_weights` and `_validate_arch` in `chess_net.py` and `train_supervised.py` to validate `in_channels` in both metadata and stem convolution tensor shapes, raising explicit `ValueError` / `RuntimeError` on mismatch.
- **Verification Evidence**:
  - Unit test `test_validate_arch_in_channels` in `tests/test_chess_net.py`.
  - Verified rejection of metadata `in_channels` mismatch and tensor weight input channel mismatch across all validation entry points.
- **Risks**: None.

---

### ZC-176: `F.log_softmax` in autocast bfloat16 causes gradient underflow
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/model/chess_net.py:172-176`, `python/train/train_rl.py:89-98`, `python/train/train_supervised.py:270-280, 410-415, 525-530`, `python/train/train_connect4.py:180-185`
- **Root Cause**: `F.log_softmax` executed in `bfloat16` on logits containing large negative numbers (e.g. `_MASKED_LOGIT = -1e9` or `-1e4` for illegal move masks) causes numerical underflow and vanishing or corrupt gradients.
- **Fix**: Wrapped log_softmax operations to execute in `float32` (`logits.float()`) across `_masked_policy_entropy` in `train_rl.py`, `compute_policy_entropy` and WDL cross-entropy in `train_supervised.py`, `train_connect4.py`, and added helper `log_softmax_fp32` in `chess_net.py`.
- **Verification Evidence**:
  - Unit test `test_log_softmax_fp32_underflow` in `tests/test_chess_net.py`.
  - Verified finite, positive entropy and valid gradients without underflow under large negative masked logits.
- **Risks**: None.

---

### ZC-211: `train_connect4` crashes on bare filename `save_path`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/train/train_connect4.py:141` (previously line 119)
- **Root Cause**: `train_connect4` called `os.makedirs(os.path.dirname(save_path), exist_ok=True)`. When `save_path` was a bare filename without directories (e.g. `"model.pt"`), `os.path.dirname()` returned `""`, which caused `os.makedirs` to crash with `FileNotFoundError`.
- **Fix**: Replaced with `Path(save_path).parent.mkdir(parents=True, exist_ok=True)` (where `Path("model.pt").parent` is `Path(".")`, safely treated as an existing directory).
- **Verification Evidence**:
  - Unit test `test_connect4_bare_filename_save_path` in `tests/test_connect4.py`.
  - Confirmed training runs and saves successfully with a bare filename in the current working directory.
- **Risks**: None.

---

### ZC-242: Connect4 training accepts no seed parameter, uses unseeded generators
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/train/train_connect4.py:46-160`, `python/cli/commands_train.py:649-655, 1315-1322`
- **Root Cause**: `train_connect4` and `play_selfplay_game` did not accept a `seed` parameter and used unseeded `random.sample`, `random.randint`, and `np.random.choice`, making Connect4 training non-deterministic and irreproducible.
- **Fix**: Added `seed: int | None = None` parameter to `train_connect4` and `play_selfplay_game`. Propagated seeds to `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, and `MCTSConfig.seed`. Wired `--seed` CLI argument into `c4_parser` in `commands_train.py`.
- **Verification Evidence**:
  - Unit test `test_connect4_seed_reproducibility` in `tests/test_connect4.py`.
  - Verified two runs with the same seed produce identical game winner, step count, and sample arrays.
- **Risks**: None.

---

## Test Verification Summary
- Primary test suites:
  - `pytest tests/test_connect4.py tests/test_chess_net.py`:
    - 18 passed in 11.72s
- Regression testing on related suites:
  - `pytest tests/test_model_prediction_semantics.py tests/test_policy_inference.py tests/test_opening_book.py`:
    - 21 passed, 2 skipped in 7.70s
  - `pytest tests/test_replay_buffer.py`:
    - 9 passed in 8.35s
