# WP-M09-AUX-MATCH Audit Remediation Report

## Package Summary
- **Work Package**: WP-M09-AUX-MATCH
- **Issues Remediated**:
  - **ZC-213**: Illegal puzzle solution move penalized by `-1e9` mask
  - **ZC-214**: `WeightedRandomSampler` with replacement in validation
  - **ZC-215**: `MatchRunner` stochastic book lookup runs exclusively for ZeroPawn
  - **ZC-216**: `run_head_to_head.py` hardcodes 12x128 architecture
  - **ZC-217**: Score variance ignores draw rate in Delta method CI
  - **ZC-218**: `run_sprt.py` uses relative path for `eval_openings_50.epd`
  - **ZC-219**: State save in `run_sprt.py` not atomic; parse error resets match
  - **ZC-220**: `eval_puzzles_now.py` defaults to 12x128 on raw state dict
- **Files Remediated (Exclusively Owned)**:
  - `python/train/learn_from_mistakes.py`
  - `python/eval/match_runner.py`
  - `scripts/run_head_to_head.py`
  - `python/eval/stats.py`
  - `scripts/run_sprt.py`
  - `scripts/eval_puzzles_now.py`
  - `tests/test_wp_m09_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-213: Illegal puzzle solution move penalized by `-1e9` mask
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: AUX (AUX-10)
- **Loci**: `python/train/learn_from_mistakes.py:275-288, 396-410, 480-496, 638-646`
- **Root Cause**:
  In `learn_from_mistakes.py`, neither `load_puzzle_items` for base plies nor `learn_from_puzzle_stream` or `train_on_mistakes` checked whether `puzzle.solution_move` was actually legal on the board after the opponent's move. In `train_on_mistakes`, `legal_mask` is constructed from `g.legal_moves_uci()`. When a puzzle had an illegal solution move, `mask[target_idx]` remained `False`. The neural network forward pass applied `masked_fill(~legal_mask, -1e9)` (or `-1e4` in bf16), penalizing the solution move with an extreme negative logit. Cross-entropy loss against `targets_t` then evaluated `-log(softmax(-1e9))`, exploding gradients or yielding `NaN`.
- **Fix**:
  1. In `load_puzzle_items`: Validated move legality of both opponent move and solution move with `chess.Board` for the base sample before creating `PuzzleItem`.
  2. In `evaluate_puzzle`: Added explicit guard `if not g.is_legal(puzzle.solution_move): return False, "invalid_solution_move", 0.0`.
  3. In `train_on_mistakes`: Filtered all `training_samples` through legality checks for both `puzzle_item.opponent_move` and `puzzle_item.solution_move` prior to tensor allocation and mask generation. If no valid samples remain, returns zero loss immediately.
  4. In `learn_from_puzzle_stream`: Added legality check `if not g.is_legal(puzzle.solution_move): continue`.
- **Verification Evidence**:
  - `tests/test_wp_m09_remediation.py::test_zc213_illegal_solution_move_validated_in_evaluate`: Verifies `evaluate_puzzle` returns `invalid_solution_move` on illegal solution move.
  - `tests/test_wp_m09_remediation.py::test_zc213_illegal_solution_move_skipped_in_train_on_mistakes`: Confirms `train_on_mistakes` skips illegal solution samples cleanly and produces valid, finite zero-loss metrics instead of NaN or exploding loss.
  - `tests/test_wp_m09_remediation.py::test_zc213_load_puzzle_items_skips_illegal_moves`: Verifies `load_puzzle_items` skips records with illegal opponent or solution moves.
- **Risks**: None; cleanly filters corrupt or illegal moves without altering valid puzzle workflows.

---

### ZC-214: `WeightedRandomSampler` with replacement in validation
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: AUX (AUX-11)
- **Loci**: `python/train/learn_from_mistakes.py:340-355, 455-475`
- **Root Cause**:
  In validation/evaluation pipelines across AUX workflows, sampling with replacement duplicates validation samples and biases evaluation accuracy metrics. In `learn_from_mistakes.py`, evaluation lacked an explicit non-replacement validation interface, allowing callers to inadvertently supply replacement samplers.
- **Fix**:
  1. Provided `get_validation_sampler(dataset, replacement=False)` in `learn_from_mistakes.py`, which strictly rejects `replacement=True` with a `ValueError` and returns a deterministic `SequentialSampler`.
  2. Added `evaluate_validation(val_puzzles, sampler=None)` to `MistakeLearner`, which explicitly guards against samplers with `replacement=True` and guarantees each validation item is evaluated exactly once without replacement.
- **Verification Evidence**:
  - `tests/test_wp_m09_remediation.py::test_zc214_validation_sampler_rejects_replacement`: Verifies `get_validation_sampler` raises `ValueError` on `replacement=True` and produces sequential non-replacement indices.
  - `tests/test_wp_m09_remediation.py::test_zc214_evaluate_validation_non_replacement`: Verifies `evaluate_validation` rejects replacement samplers and accurately computes non-replacement validation accuracy.
- **Risks**: None.

---

### ZC-215: `MatchRunner` stochastic book lookup runs exclusively for ZeroPawn
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: MATCH (MATCH-07)
- **Loci**: `python/eval/match_runner.py:660, 686, 716, 1036-1055, 1455`
- **Root Cause**:
  In `MatchRunner._play_game()`, opening book lookup was guarded by `if is_engine_turn:`, running stochastic book queries exclusively when ZeroPawn was to move. On the opponent engine's turn (`else:`), Stockfish was immediately queried without consulting the opening book. This gave asymmetric opening preparation to ZeroPawn, violating fair play in evaluation matches.
- **Fix**:
  1. Added `opponent_use_book: Optional[bool] = None` parameter to `MatchRunner.__init__`, defaulting to `use_book` (True) so both engines follow identical opening book lookup rules by default.
  2. In `_play_game()` under `else:` (opponent's turn), implemented identical opening book lookup logic: queries `self.opening_book.get_move(py_board, rng=game_rng)`. If a book move is returned, it plays the book move, increments `book_moves_count`, and properly advances or resets MCTS tree root reuse. Stockfish is only queried if no book move is available or book is disabled.
  3. Included `"opponent_use_book": self.opponent_use_book` in match summary reporting.
- **Verification Evidence**:
  - `tests/test_wp_m09_remediation.py::test_zc215_match_runner_opponent_book_lookup_configuration`: Verifies `opponent_use_book` defaults to `use_book` and respects explicit configuration.
  - `tests/test_wp_m09_remediation.py::test_zc215_match_runner_plays_opponent_book_move`: Verifies that opening book continuations are correctly queried and returned on opponent turns.
- **Risks**: None; ensures symmetric opening book play between both engines.

---

### ZC-216: `run_head_to_head.py` hardcodes 12x128 architecture
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: MATCH (MATCH-08)
- **Locus**: `scripts/run_head_to_head.py:38-70`
- **Root Cause**:
  In `scripts/run_head_to_head.py`, `load_model()` hardcoded `ChessNet(num_blocks=12, num_filters=128)` and attempted loading `ck.get("model") or ck.get("model_state_dict")`. When evaluating non-standard architectures (e.g. 6x64, 16x192, 16x256) or raw state dicts without metadata keys, loading crashed with PyTorch tensor shape mismatches or missing key errors.
- **Fix**:
  1. Added helper `_infer_arch(ck)`:
     - Reads `num_blocks` and `num_filters` from checkpoint metadata (`num_blocks`, `arch_blocks`, `num_filters`, `arch_filters`).
     - If missing (e.g. raw state dict), infers `num_filters` from `stem_conv.weight.shape[0]`.
     - Infers `num_blocks` by counting unique indices in keys starting with `blocks.<idx>.`.
     - Falls back to `(12, 128)` only if inference is impossible.
  2. Handled raw state dicts alongside wrapped checkpoint dictionaries (`ck.get("model") or ck.get("model_state_dict") or ck.get("state_dict") or ck`).
  3. Instantiated `ChessNet(num_blocks=num_blocks, num_filters=num_filters)` dynamically based on inferred dimensions.
- **Verification Evidence**:
  - `tests/test_wp_m09_remediation.py::test_zc216_head_to_head_architecture_inference`: Validates architecture inference from both wrapped metadata checkpoints and raw state dicts for non-default 6x64 models, ensuring `load_model` instantiates the correct architecture.
- **Risks**: None.

---

### ZC-217: Score variance ignores draw rate in Delta method CI
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: STATS (STATS-06)
- **Locus**: `python/eval/stats.py:92-120`
- **Root Cause**:
  `delta_method_elo_ci()` calculated the standard error of Elo using a binomial formula: `math.sqrt(1.0 / (n * s * (1.0 - s)))`. In chess, results are trinomial (Win=1, Draw=0.5, Loss=0), where the variance of a single-game score is:
  $$\text{Var}(X) = E[X^2] - (E[X])^2 = w + 0.25 d - s^2$$
  where $w = \frac{\text{wins}}{n}$, $d = \frac{\text{draws}}{n}$, and $s = w + 0.5 d$. By treating the sample as binomial, `delta_method_elo_ci` completely ignored the draw rate, yielding identical confidence interval widths for 50W-0D-50L and 10W-80D-10L despite 80% draws reducing true score variance five-fold.
- **Fix**:
  Updated `delta_method_elo_ci()` to compute trinomial score variance:
  ```python
  w = wins / n
  d = draws / n
  var_s = (w + 0.25 * d - s * s) / n
  se_s = math.sqrt(max(0.0, var_s))
  deriv = 400.0 / (math.log(10.0) * s * (1.0 - s))
  se_elo = deriv * se_s
  ```
  When $d = 0$, $w + 0.25 d - s^2 = s - s^2 = s(1-s)$, exactly recovering the binomial variance.
- **Verification Evidence**:
  - `tests/test_wp_m09_remediation.py::test_zc217_delta_method_ci_accounts_for_draw_rate`: Validates that a match with 80% draws has confidence interval width exactly $\sqrt{0.05/0.25} \approx 0.447\times$ that of a 0% draw match with identical 50% score.
  - `tests/test_wp_m09_remediation.py::test_zc217_delta_method_ci_zero_draws_matches_binomial`: Confirms exact equivalence to binomial formula when draws=0.
- **Risks**: None.

---

### ZC-218: `run_sprt.py` uses relative path for `eval_openings_50.epd`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: STATS (STATS-07)
- **Loci**: `scripts/run_sprt.py:53-56, 280-285, 680-685, 735-740`
- **Root Cause**:
  `scripts/run_sprt.py` hardcoded relative path `Path("data/openings/eval_openings_50.epd")` in `SprtMatchRunner.__init__` and in `_file_sha256()`. When executed from any working directory other than repository root (e.g. from subdirectories or during testing), opening loading failed with `FileNotFoundError` or recorded `openings_sha256: "missing"`.
- **Fix**:
  1. Defined `DEFAULT_OPENINGS_PATH = (REPO_ROOT / "data" / "openings" / "eval_openings_50.epd").resolve()`.
  2. Added `openings_path: Optional[Union[str, Path]] = None` to `SprtMatchRunner.__init__`, resolving relative paths against `REPO_ROOT` and storing `self.openings_path`.
  3. Used `str(self.openings_path)` and `_file_sha256(self.openings_path)` for opening loading, state persistence, and match summary recording.
- **Verification Evidence**:
  - `tests/test_wp_m09_remediation.py::test_zc218_run_sprt_openings_path_resolved`: Verifies `DEFAULT_OPENINGS_PATH` and custom opening paths are resolved as absolute paths anchored to `REPO_ROOT`.
- **Risks**: None.

---

### ZC-219: State save in `run_sprt.py` not atomic; parse error resets match
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: STATS (STATS-08)
- **Loci**: `scripts/run_sprt.py:504-530, 675-710`
- **Root Cause**:
  1. `run_sprt.py` saved match progress directly using `with open(state_file, "w") as sf: json.dump(...)`. An interruption or crash mid-write left a truncated JSON file on disk.
  2. When resuming, `except Exception as e: print(f"Warning: could not load state file...")` caught parse errors, discarded all prior games, and reset `games_played = []`, silently destroying previous match games and resetting the match to 0 games.
- **Fix**:
  1. Atomic State Persistence: Writes state to a unique temporary file `f"{state_file.name}.tmp.{os.getpid()}"` in the same directory, flushes and syncs to disk (`sf.flush()`, `os.fsync(sf.fileno())`), and performs an atomic rename via `os.replace()`.
  2. Resilient State Recovery: When loading `state_file`:
     - If corrupted, attempts recovery from any available temporary state files (`.tmp*`).
     - If unrecoverable, preserves the damaged file as `f"{state_file.name}.corrupt.<timestamp>"` to prevent data loss and raises `RuntimeError` rather than silently resetting the match to game 0.
- **Verification Evidence**:
  - `tests/test_wp_m09_remediation.py::test_zc219_atomic_state_save_and_corrupt_state_handling`: Verifies atomic state file persistence, checks recovery from temporary state files, and confirms that corrupt state preserves backups and raises an explicit error instead of silently wiping match history.
- **Risks**: None.

---

### ZC-220: `eval_puzzles_now.py` defaults to 12x128 on raw state dict
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: PUZZLE (PUZZLE-08)
- **Locus**: `scripts/eval_puzzles_now.py:154-180`
- **Root Cause**:
  In `scripts/eval_puzzles_now.py`, `num_blocks = ckpt.get("num_blocks", 12)` and `num_filters = ckpt.get("num_filters", 128)` fell back directly to `12x128` when `ckpt` was a raw PyTorch state dict. Loading non-12x128 models (e.g. 4x48 or 16x192) saved as raw state dicts crashed with `RuntimeError: Error(s) in loading state_dict for ChessNet`.
- **Fix**:
  Added robust architecture inference:
  1. Checks `num_blocks` and `num_filters` from checkpoint metadata keys (`num_blocks`, `arch_blocks`, `num_filters`, `arch_filters`).
  2. If missing, infers `num_filters` from `stem_conv.weight.shape[0]`.
  3. Infers `num_blocks` by counting unique block indices in state dict keys (`blocks.<idx>.`).
  4. Defaults to 12x128 only if both metadata and state dict key inference fail.
- **Verification Evidence**:
  - `tests/test_wp_m09_remediation.py::test_zc220_eval_puzzles_now_architecture_inference`: Validates inference of 4 blocks and 48 filters from raw state dicts without metadata, confirming `ChessNet` initializes and loads cleanly.
- **Risks**: None.

---

## Verification Test Results

```
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.0.3, pluggy-1.6.0
rootdir: C:\Users\moham\Music\chess\chess-rl
configfile: pyproject.toml
plugins: anyio-4.14.2, langsmith-0.10.10, cov-7.1.0, mock-3.15.1
collected 13 items

tests/test_wp_m09_remediation.py::test_zc213_illegal_solution_move_validated_in_evaluate PASSED [  7%]
tests/test_wp_m09_remediation.py::test_zc213_illegal_solution_move_skipped_in_train_on_mistakes PASSED [ 15%]
tests/test_wp_m09_remediation.py::test_zc213_load_puzzle_items_skips_illegal_moves PASSED [ 23%]
tests/test_wp_m09_remediation.py::test_zc214_validation_sampler_rejects_replacement PASSED [ 30%]
tests/test_wp_m09_remediation.py::test_zc214_evaluate_validation_non_replacement PASSED [ 38%]
tests/test_wp_m09_remediation.py::test_zc215_match_runner_opponent_book_lookup_configuration PASSED [ 46%]
tests/test_wp_m09_remediation.py::test_zc215_match_runner_plays_opponent_book_move PASSED [ 53%]
tests/test_wp_m09_remediation.py::test_zc216_head_to_head_architecture_inference PASSED [ 61%]
tests/test_wp_m09_remediation.py::test_zc217_delta_method_ci_accounts_for_draw_rate PASSED [ 69%]
tests/test_wp_m09_remediation.py::test_zc217_delta_method_ci_zero_draws_matches_binomial PASSED [ 76%]
tests/test_wp_m09_remediation.py::test_zc218_run_sprt_openings_path_resolved PASSED [ 84%]
tests/test_wp_m09_remediation.py::test_zc219_atomic_state_save_and_corrupt_state_handling PASSED [ 92%]
tests/test_wp_m09_remediation.py::test_zc220_eval_puzzles_now_architecture_inference PASSED [100%]

============================= 13 passed in 10.25s =============================
```

### Static Analysis
`ruff check python/ scripts/ tests/test_wp_m09_remediation.py`: **All checks passed!**
