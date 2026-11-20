# WP-M05-BOOK Audit Remediation Report

## Package Summary
- **Work Package**: WP-M05-BOOK
- **Issues Remediated**:
  - **ZC-191**: `data build-openings` crashes on move-less EPD records
  - **ZC-192**: `_select_move` prefers un-evaluated moves over evaluated negative moves
  - **ZC-193**: `build_book.py` prefers short dead-ends over long mainlines
  - **ZC-194**: Data mixing drops 30% of opening batches on uneven loader lengths
  - **ZC-210**: Opening trainer blocks resuming from its own best checkpoint in same dir
  - **ZC-212**: `clip_grad_norm_` non-finite return not checked before `optimizer.step()`
  - **ZC-244**: Secondary and primary loaders share loader_generator, perturbing draws
- **Files Touched**:
  - `scripts/build_book.py`
  - `python/data/opening_book.py`
  - `python/train/train_opening_policy.py`
  - `tests/test_wp_m05_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-191: `data build-openings` crashes on move-less EPD records
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: BOOK (BOOK-04)
- **Loci**: `scripts/build_book.py:72-85, 127-133, 185-195`, `python/data/opening_book.py:110-115`
- **Root Cause**: During ECO and PGN ingestion, lines or games lacking moves (such as comment-only, move-less EPD or header-only PGN records) were either parsed into empty move lists or attempted indexing on empty sequences `ln["uci"][0]`, triggering `IndexError` or producing empty catalog records.
- **Fix**: Added explicit guards:
  - In `scripts/build_book.py:load_eco_table()`: `if not ucis: continue` skips entries with no legal moves parsed.
  - In `scripts/build_book.py:build_book()`: `if not list(game.mainline_moves()): continue` skips move-less games.
  - Guarded bucket sorting in `build_book()`: `if not ln.get("uci"): continue`.
  - In `python/data/opening_book.py:load()`: `if not uci_moves: continue` ignores move-less line items.
- **Verification Evidence**:
  - `tests/test_wp_m05_remediation.py::test_zc191_build_book_moveless_pgn`: Confirms `build_book` processes PGN files with move-less games cleanly without crashing.
  - `tests/test_wp_m05_remediation.py::test_zc191_opening_book_load_moveless_lines`: Confirms `OpeningBook.load` skips empty move lines and indexes remaining valid lines correctly.
- **Risks**: None.

---

### ZC-192: `_select_move` prefers un-evaluated moves over evaluated negative moves
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: BOOK (BOOK-06)
- **Locus**: `python/data/opening_book.py:321-385`
- **Root Cause**: In `OpeningBook._select_move()`, when a candidate move lacked an engine evaluation (`stockfish_cp is None`), it fell back to `0.0` in `score` and `weighted_blend` policies (and `-999.0` in `best`). When evaluated moves in the position had negative centipawn evaluations (e.g. -20 cp, representing standard, sound theoretical defenses for Black), the un-evaluated move with fallback `0.0` received higher softmax weight than known sound theoretical moves (`0.0 > -20.0`), preferring un-evaluated moves over evaluated negative moves.
- **Fix**: Assigned un-evaluated moves a neutral prior dynamically computed from evaluated candidate moves:
  ```python
  evaluated_cps = [
      float(ev["stockfish_cp"])
      for _, ev in candidates
      if ev.get("stockfish_cp") is not None
  ]
  neutral_cp = min(0.0, min(evaluated_cps)) if evaluated_cps else 0.0
  ```
  - In `score` and `weighted_blend` policies: un-evaluated moves receive `neutral_cp` so they never outrank evaluated negative theoretical continuations.
  - In `best` policy: tiebreak uses `neutral_cp` instead of hardcoded magic number `-999.0`.
- **Verification Evidence**:
  - `tests/test_wp_m05_remediation.py::test_zc192_select_move_neutral_prior_score_policy`: Verifies that an un-evaluated move is not preferred over an evaluated -30 cp move in `score` policy.
  - `tests/test_wp_m05_remediation.py::test_zc192_select_move_neutral_prior_best_policy`: Verifies tiebreak under `best` policy preserves evaluated moves over un-evaluated moves.
  - `tests/test_wp_m05_remediation.py::test_zc192_select_move_neutral_prior_positive_moves`: Verifies evaluated positive moves (+40 cp) strictly outrank un-evaluated moves (0.0 prior).
- **Risks**: None; maintains valid probability distributions under softmax and preserves frequency weighting.

---

### ZC-193: `build_book.py` prefers short dead-ends over long mainlines
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: BOOK (BOOK-07)
- **Locus**: `scripts/build_book.py:140-195`
- **Root Cause**: `build_book.py` previously ranked opening lines strictly by `ln["pop"]` (the game frequency of the final move in the line). A short dead-end line stopping at ply 6 had a high leaf move count because few branching decisions had pruned game counts. Conversely, deep 12-ply mainlines had smaller counts at ply 12 due to cumulative branching. Sorting purely by `ln["pop"]` preferentially selected 6-ply dead-ends over deep, high-value 12-ply mainlines.
- **Fix**:
  - Introduced `_branch_metric` in `build_book.walk()`: for each candidate continuation, lookahead measures the deepest reachable mainline continuation (`d`) and weights candidate branching by `count * d`.
  - Added `plies` tracking to raw extracted lines (`lines.append({"fen": ..., "uci": ..., "pop": cnt, "plies": len(ucis)})`).
  - Weighted line bucket sorting and global capping by `pop * plies`:
    ```python
    bucket.sort(key=lambda ln: -(ln["pop"] * ln.get("plies", len(ln["uci"]))))
    kept.sort(key=lambda ln: -(ln["pop"] * ln.get("plies", len(ln["uci"]))))
    ```
- **Verification Evidence**:
  - `tests/test_wp_m05_remediation.py::test_zc193_build_book_weights_mainline_depth_over_short_dead_ends`: Validates that a 12-ply mainline with count 10 is ranked above a 6-ply dead-end with count 11.
- **Risks**: None.

---

### ZC-194: Data mixing drops 30% of opening batches on uneven loader lengths
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: BOOK (BOOK-11)
- **Locus**: `python/train/train_opening_policy.py:223-228, 560-610`
- **Root Cause**: In `train_opening_policy`, the training loop iterated over `for batch in op_train_loader:`. When general data mixing was active (`mixing_ratio_opening = 0.7`), the trainer drew `mix_batch` whenever `mixing_rng.random() > 0.70` (30% of the time) and substituted `batch_to_use = mix_batch`. The current opening `batch` was completely discarded without training, dropping 30% of the opening supervision batches every epoch. Furthermore, uneven loader lengths caused premature exhaustion or uneven cycling.
- **Fix**:
  - Implemented `_cycle_loader` helper generator providing infinite cyclic batch delivery from secondary loaders.
  - Rewrote the epoch training loop to iterate over `op_iter = iter(op_train_loader)`. Secondary general batches are drawn from `gen_cycle_iter` without advancing or dropping batches from `op_iter`. Opening batches are only drawn when scheduled, running until `op_iter` is completely exhausted (`StopIteration`).
  - Every opening batch in `op_train_loader` is processed and trained on in each epoch (0% dropped).
  - Dynamically scaled `steps_per_epoch` so total scheduled steps accommodate both 100% of opening batches and the configured mixing ratio.
- **Verification Evidence**:
  - `tests/test_wp_m05_remediation.py::test_zc194_cycle_loader_infinite`: Confirms `_cycle_loader` cycles across finite datasets indefinitely without exhaustion.
  - `tests/test_wp_m05_remediation.py::test_zc194_data_mixing_trains_all_opening_batches`: Verifies that 100% of opening batches are consumed and trained on when mixed with secondary data.
- **Risks**: None.

---

### ZC-210: Opening trainer blocks resuming from its own best checkpoint in same dir
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: AUX (AUX-07)
- **Locus**: `python/train/train_opening_policy.py:317-325`
- **Root Cause**: `train_opening_policy` checked `target_best = (output_dir / "best_opening_model.pt").resolve()` against `provenance.path`. If `target_best == res_path`, it unconditionally raised `ValueError("Output checkpoint cannot be identical to resume_checkpoint")`. This blocked a user from resuming an opening training run in-place from its own previously saved best checkpoint.
- **Fix**: Removed the unconditional exception when `target_best == res_path`. The trainer now logs an informational notice that in-place resumption from the active directory's checkpoint is permitted:
  ```python
  if target_best == res_path:
      logger.info(
          "Resuming from active directory checkpoint %s; overwrite and in-place checkpointing permitted",
          res_path,
      )
  ```
  Checkpoint saving utilizes atomic replacement (`_atomic_torch_save`), ensuring safe in-place updates.
- **Verification Evidence**:
  - `tests/test_wp_m05_remediation.py::test_zc210_resume_from_own_best_checkpoint`: Verifies initial training produces `best_opening_model.pt`, and subsequent training resuming from `best_opening_model.pt` in the same directory succeeds cleanly without error.
- **Risks**: None.

---

### ZC-212: `clip_grad_norm_` non-finite return not checked before `optimizer.step()`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: AUX (AUX-09)
- **Locus**: `python/train/train_opening_policy.py:138-148`
- **Root Cause**: In `train_opening_step`, `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` was executed immediately followed by `optimizer.step()`. If gradients contained non-finite values (NaN / Inf) despite a finite loss, `clip_grad_norm_` returned NaN/Inf, which was not checked, causing corrupted parameter updates during `optimizer.step()`.
- **Fix**: Checked `grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`. If `not torch.isfinite(grad_norm)`, the trainer logs a warning, skips `optimizer.step()`, and calls `optimizer.zero_grad(set_to_none=True)` to flush corrupted gradients, matching the pattern in `python/train/train_rl.py`.
- **Verification Evidence**:
  - `tests/test_wp_m05_remediation.py::test_zc212_clip_grad_norm_non_finite_skips_step`: Mocks `clip_grad_norm_` to return NaN; confirms `optimizer.step()` is skipped and `optimizer.zero_grad(set_to_none=True)` is called.
- **Risks**: None.

---

### ZC-244: Secondary and primary loaders share loader_generator, perturbing draws
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: DET (DET-05)
- **Locus**: `python/train/train_opening_policy.py:270-278, 480-496, 580-588`
- **Root Cause**: `op_train_loader` (primary) and `gen_train_loader` (secondary) both passed `generator=loader_generator`. Sampling from the secondary loader advanced the RNG state of `loader_generator`, perturbing the random sampling sequence of the primary opening loader and breaking reproducible opening data ordering across runs with different mixing configurations.
- **Fix**:
  - Instantiated an independent generator for secondary data loaders:
    ```python
    gen_loader_generator = torch.Generator()
    gen_loader_generator.manual_seed(int(seed) + 2_000_003)
    ```
  - Assigned `generator=gen_loader_generator` to `gen_train_loader`.
  - Reseeded `gen_loader_generator.manual_seed(int(seed) + 2_000_003 + int(epoch))` per epoch alongside `loader_generator`.
- **Verification Evidence**:
  - `tests/test_wp_m05_remediation.py::test_zc244_secondary_loader_generator_independent`: Verifies that interleaved draws from a secondary loader using `gen_loader_generator` do not alter the sequence of primary loader draws.
- **Risks**: None.

---

## Verification Evidence & Test Summary

All tests executed with PyTorch 3.12 / pytest:
- `tests/test_wp_m05_remediation.py` (11 passed):
  - `test_zc191_build_book_moveless_pgn` -> PASSED
  - `test_zc191_opening_book_load_moveless_lines` -> PASSED
  - `test_zc192_select_move_neutral_prior_score_policy` -> PASSED
  - `test_zc192_select_move_neutral_prior_best_policy` -> PASSED
  - `test_zc192_select_move_neutral_prior_positive_moves` -> PASSED
  - `test_zc193_build_book_weights_mainline_depth_over_short_dead_ends` -> PASSED
  - `test_zc194_cycle_loader_infinite` -> PASSED
  - `test_zc194_data_mixing_trains_all_opening_batches` -> PASSED
  - `test_zc210_resume_from_own_best_checkpoint` -> PASSED
  - `test_zc212_clip_grad_norm_non_finite_skips_step` -> PASSED
  - `test_zc244_secondary_loader_generator_independent` -> PASSED
- `tests/test_opening_book.py` (7 passed) -> PASSED
- `tests/test_opening_corpus.py` (6 passed) -> PASSED
- Total: 24 passed tests across the opening subsystem.

## Linting & Code Hygiene
- `ruff check` on `scripts/build_book.py`, `python/data/opening_book.py`, `python/train/train_opening_policy.py`, `tests/test_wp_m05_remediation.py`: All checks passed cleanly with 0 errors.
