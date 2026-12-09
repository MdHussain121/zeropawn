# WP7 Wave 3A Remediation Log

- **Branch:** `fix/audit-20261206`
- **Worktree:** `C:/Users/moham/Music/chess/fix-worktree`
- **Scope:** 42 findings assigned (`S05` 15, `S12` 17, `S15` 9, `S06-F30` 1) + 3 reconciled in-flight `S14` findings (`S14-F07, S14-F08, S14-F15`).
  - Note: `S15-F14` (`conftest.py`) and `S15-F16` (`python/chessrl_cpp.py`) are owned by Wave 3B and were left untouched per disjoint ownership rules.

## Commits

- `c22a597` — `fix(S14): resolve S14-F07, S14-F08, S14-F15 checkpoint registry & schema`
  - `python/model/checkpoint_registry.py`, `python/model/checkpoint_schema.py`
- `549b5a4` — `fix(S15): resolve S15-F06, F07, F09, F10, F12, F13, F15 and S06-F30`
  - `python/common/artifacts.py`, `python/common/cleanup.py`, `python/common/progress.py`, `python/common/quarantine.py`, `python/constants.py`, `python/data/dataset_contract.py`
- `855408c` — `fix(S12): resolve S12-F03, F10 (stockfish), F11, F12`
  - `python/data/stockfish_eval.py`, `python/data/stockfish_soundness.py`
- `8990f0a` — `fix(S12): resolve S12-F05, F07, F08, F10, F13..F17, F19..F23`
  - `python/data/filter.py`, `python/data/download.py`, `python/data/eval_certification.py`, `python/data/build_puzzle_dataset.py`, `python/data/syzygy_dataset.py`, `python/data/opening_corpus.py`, `python/data/opening_book.py`, `python/data/build_tactics.py`, `python/data/build_opening_dataset.py`
- `88ec353` — `fix(S05): resolve S05-F06, F08, F10, F14, F15, F17, F18, F22..F26, F28..F30`
  - `python/cli/commands_data.py`, `python/cli/commands_puzzles.py`, `python/cli/commands_match.py`, `python/cli/commands_book.py`, `python/cli/commands_tablebase.py`, `python/cli/commands_build.py`
- `9aca73c` — `test(WP7): add Wave 3A regression tests for S05, S06-F30, S12, S14, S15`
  - `tests/test_wp7_wave3a.py`

## Verification

- `tests/test_wp7_wave3a.py`: **28 passed** (0 failed).
- `tests/test_download.py`, `tests/test_opening_corpus.py`, `tests/test_opening_policy_training.py`, `tests/test_wp_m03_remediation.py`, `tests/test_wp_l02_remediation.py`, `tests/test_wp5a_data_rest.py`, `tests/test_audit_wp_h05.py`: **52 passed** (0 failed).
- `tests/test_wp5a_commands_puzzles.py`: **12 passed** (0 failed).
- Pre-commit reconciled checks (`test_wp5_common_fixes.py`, `test_wp4_registry_failclosed.py`, `test_wp5a_data_rest.py`, `test_wp_m04_remediation.py`, `test_wp_l02_remediation.py`, `test_shared_constants_parity_20261103.py`): **50 passed, 1 failed** (`test_zc189_tablebase_adjudicator_relative_path_idempotence` in `python/selfplay/tb_adjudicate.py`, unrelated to Wave 3A files).
- `test_wp5a_commands_data.py`, `test_wp5a_match_book_paths.py`, `test_wp5a_book_evaluate.py`, `test_wp1_data_leakage_exit.py`: **27 passed** (run together with `test_wp5a_commands_puzzles.py` before the `commands_puzzles.py` `_ReachedModelLoad` fix).
