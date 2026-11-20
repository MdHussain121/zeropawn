# WP-H10-MATCH-AUX Remediation Report

## IDs Remediated
- **ZC-098**: Multi-ply puzzle expansion trains opponent moves from root position (`python/train/learn_from_mistakes.py`)
- **ZC-099**: `SourceAwareCombinedDataset` collation crashes or drops `policy_target` (`python/train/train_opening_policy.py`, `python/data/dataset.py`)
- **ZC-100**: Opening policy trainer saves default 12x128 metadata for 16x192 model (`python/train/train_opening_policy.py`)
- **ZC-101**: Resuming opening trainer from supervised baseline crashes on manifest check (`python/train/train_opening_policy.py`, `python/cli/commands_book.py`)
- **ZC-102**: `run_head_to_head.py` scores 400-ply capped draws as 0.0 losses in paired stats (`scripts/run_head_to_head.py`)
- **ZC-103**: Countdown draw truncated at 60 plies and marked genuine draw (`python/eval/match_runner.py`)
- **ZC-104**: Puzzle baseline registry compares candidate against itself (`python/eval/baselines.py`, `scripts/run_sprt.py`)
- **ZC-105**: `run_calibrated_baseline.py` queries non-existent `elo_ci_95` (`scripts/run_calibrated_baseline.py`, `python/eval/match_runner.py`)
- **ZC-106**: Consecutive value cutoff flips sign every half-move, preventing adjudication (`python/eval/match_runner.py`)

---

## Changes

### ZC-098
- **Locus**: `python/train/learn_from_mistakes.py` (`load_puzzle_items`)
- **Problem**: When expanding multi-ply tactical puzzles (`expand_solver_plies > 1`), the expansion loop iterated over move sequence `[m1, m2, ...]`, generating training items from the root FEN without pushing intermediate moves (`m1`, `m2`) onto the board state. This caused deeper puzzle plies to be paired with illegal target moves or root board positions.
- **Fix**: Initialized `board = chess.Board(fen)` at the start of puzzle parsing, and pushed both opponent moves and solution moves via `board.push_uci(move)` as the sequence advanced. Extracted current board state FEN sequentially (`board.fen()`) for each generated `PuzzleTrainingItem`.

### ZC-099
- **Locus**: `python/data/dataset.py` (`source_aware_collate_fn`, `SourceAwareCombinedDataset`), `python/train/train_opening_policy.py`
- **Problem**: When combining opening datasets (which emit `"target_move"`) and general datasets (which emit `"policy_target"`), `torch.utils.data.dataloader.default_collate` crashed with `KeyError: 'policy_target'` or dropped policy targets because keys were heterogeneous across dataset samples.
- **Fix**: Implemented `source_aware_collate_fn(batch)` in `python/data/dataset.py` and attached it as a staticmethod `SourceAwareCombinedDataset.collate_fn`. The collator harmonizes keys across samples:
  - If `"target_move"` is present but `"policy_target"` is absent, generates a one-hot distribution tensor of size `NUM_ACTIONS` (4672).
  - Harmonizes `"move"` and `"target_move"`.
  - Harmonizes optional keys `"legal_mask"` and `"is_tactical"`.
  - In `python/train/train_opening_policy.py`, wired `collate_fn=source_aware_collate_fn` into train, val, and general DataLoaders.

### ZC-100
- **Locus**: `python/train/train_opening_policy.py` (`train_opening_policy`)
- **Problem**: When training non-default architectures (e.g. 16-block, 192-filter models), checkpoint metadata saved hardcoded default values `{"arch_blocks": 12, "arch_filters": 128}`, causing downstream evaluation scripts to fail with shape mismatches.
- **Fix**: Dynamically queried `model.num_blocks` and `model.num_filters` via `getattr(model, "num_blocks", num_blocks)` and `getattr(model, "num_filters", num_filters)`. Saved `num_blocks`, `num_filters`, `arch_blocks`, and `arch_filters` dynamically in checkpoint dictionaries.

### ZC-101
- **Locus**: `python/train/train_opening_policy.py` (`train_opening_policy`), `python/cli/commands_book.py`
- **Problem**: When warm-starting opening policy training from a supervised baseline checkpoint via `--warm-start`, `validate_manifest_for_resume` enforced manifest equality with the current opening run manifest. Because the baseline checkpoint originated from supervised training, the manifest check raised `OpeningRunProvenanceError`.
- **Fix**:
  - Added `warm_start: bool = False` flag to `train_opening_policy()`.
  - When `warm_start=True`, bypassed `require_manifest_for_resume_artifact` and `validate_manifest_for_resume`, allowing weights transfer from baseline checkpoints across training regimes while keeping strict manifest validation for true resumes (`resume_checkpoint` without `warm_start`).
  - Added `--warm-start` argument to `p_train` in `python/cli/commands_book.py`.

### ZC-102
- **Locus**: `scripts/run_head_to_head.py` (`compute_paired_stats`)
- **Problem**: In `run_head_to_head.py`, game outcomes were parsed with `if "1-0" in res: score = 1.0; elif "0-1" in res: score = 0.0`. Games ending in draws or reaching the 400-ply cap returned `"capped"`, `"draw"`, or `"*"` without explicit `"1/2-1/2"`, falling through the conditions and being incorrectly scored as `0.0` (losses).
- **Fix**: Explicitly parsed draw and capped outcomes (`"draw"`, `"capped"`, `"1/2-1/2"`, `"*"`, or string containing `"1/2"`) as `0.5`, with an explicit fallback to `0.5` for any non-decisive result.

### ZC-103
- **Locus**: `python/eval/match_runner.py` (`MatchRunner._play_game_impl`, `classify_game_record`)
- **Problem**: When `--max-game-plies` capped a game (e.g. at 60 plies), the game was terminated with `result = "1/2-1/2"` and recorded as a genuine draw, distorting SPRT and Elo calculations.
- **Fix**:
  - In `MatchRunner._play_game_impl`:
    - Adjudicated 100 plies with no pawn moves or captures as official FIDE 50-move rule (`fifty_move_rule`, `genuine_draw`, `result = "1/2-1/2"`).
    - Adjudicated the 60-ply countdown as `fifty_move_countdown`, `capped`, `result = "inconclusive"`.
    - Marked games reaching `max_plies` as `max_plies_cap`, `capped`, `result = "inconclusive"`.
  - In `classify_game_record`: Classified `termination_reason == "max_plies_cap"` and `"capped"` outcome class as `"capped"`, excluding truncated games from genuine draw statistics.

### ZC-104
- **Locus**: `python/eval/baselines.py` (`get_designated_baseline_path`, `get_baseline_for_model`), `scripts/run_sprt.py`
- **Problem**: When evaluating a candidate model without an explicit `--base-checkpoint`, CLI and baseline resolvers defaulted the baseline path to `candidate_checkpoint`, comparing the candidate model against itself and reporting 0.0 Elo delta.
- **Fix**:
  - In `python/eval/baselines.py`, implemented `get_designated_baseline_path(repo_root=None)` resolving strictly via `resolve_default_checkpoint()` from `checkpoint_registry.json`. Raises `DefaultCheckpointError` fail-closed if no designated baseline exists on disk.
  - Updated `get_baseline_for_model(None)` to resolve the designated baseline.
  - In `scripts/run_sprt.py`, defaulted `base_ckpt = args.base_checkpoint or default_ckpt` (instead of falling back to `args.candidate_checkpoint`).

### ZC-105
- **Locus**: `scripts/run_calibrated_baseline.py`, `python/eval/match_runner.py`
- **Problem**: `run_calibrated_baseline.py` crashed with `KeyError: 'elo_ci_95'` when formatting evaluation output because `compute_match_stats` returned `"elo_ci"`.
- **Fix**:
  - In `python/eval/match_runner.py`, included both `"elo_ci"` and `"elo_ci_95"` in `MatchRunner.run_match` output dict.
  - In `scripts/run_calibrated_baseline.py`, accessed `stats.get("elo_ci") or stats.get("elo_ci_95")` and cleanly formatted as `f"[{ci[0]:.1f}, {ci[1]:.1f}]"`.

### ZC-106
- **Locus**: `python/eval/match_runner.py` (`MatchRunner._play_game_impl`)
- **Problem**: Early value-cutoff adjudication checked `root_val > 0.95` or `root_val < -0.95` relative to the side to move. Because evaluations flip sign each half-move (e.g. $+0.95$ on White's turn, $-0.95$ on Black's turn when White is winning), consecutive turn counters reset every half-move, preventing adjudication of completely won positions.
- **Fix**: Converted evaluations to absolute White perspective (`val_white = root_val if white_to_move else -root_val`) before tracking consecutive winning (`val_white > 0.92`) and hopeless (`val_white < -0.92`) half-move thresholds.

---

## Verification Evidence
All 87 tests across affected test suites passed:
- `tests/test_wp_h10_match_aux.py` (9 passed):
  - `test_zc098_multi_ply_puzzle_expansion_advances_board`: Verifies sequential board state advance and distinct board FENs for multi-ply puzzle expansion.
  - `test_zc099_source_aware_collate_harmonizes_keys`: Verifies heterogeneous dataset collation maps `target_move` to one-hot `policy_target` and unifies batch keys.
  - `test_zc100_opening_trainer_saves_dynamic_model_architecture`: Verifies checkpoint state captures `model.num_blocks` (16) and `model.num_filters` (192) dynamically.
  - `test_zc101_warm_start_exempt_from_manifest_check`: Verifies manifest equality validation fails on mismatched runs and warm-start bypasses the check.
  - `test_zc102_paired_stats_scores_capped_draws_as_half`: Verifies capped and non-standard draw outcomes are scored as 0.5.
  - `test_zc103_countdown_draw_marked_capped_and_excluded_from_elo`: Verifies move-limit caps are classified as capped/inconclusive while 100-ply rule is genuine draw.
  - `test_zc104_designated_baseline_resolution`: Verifies fail-closed `DefaultCheckpointError` when baseline is missing and strict resolution when present.
  - `test_zc105_elo_ci_keys_in_results`: Verifies safe retrieval of both `elo_ci` and `elo_ci_95`.
  - `test_zc106_consecutive_value_cutoff_absolute_white_perspective`: Verifies that alternating side-to-move evaluations do not reset consecutive win adjudication counters.
- `tests/test_match_runner.py` (29 passed)
- `tests/test_sprt_cap_semantics.py` (35 passed)
- `tests/test_baselines.py` (14 passed)
- Total: 87 passed in 20.53s.
