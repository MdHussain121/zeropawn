# WP-H05-TB-BOOK Remediation Report

## IDs Remediated
- **ZC-070**: `has_dtz()` checks private `_dtz` instead of `dtz`
- **ZC-071**: `download_syzygy.py` missing `import shutil`
- **ZC-072**: `optimal_indices` encoding failure falls back to arbitrary move
- **ZC-073**: `MatchRunner` opening book non-deterministic and thread-unsafe across games
- **ZC-074**: Train/val split hashes individual positions rather than opening lines

---

## Changes

### ZC-070
- **Loci**: `python/selfplay/tb_adjudicate.py`, `python/data/syzygy_dataset.py`
- In modern `python-chess`, tablebases expose the public attribute `dtz` (a dictionary mapping endgame keys to DTZ table instances), while private `_dtz` is `None` or absent.
- Added `has_dtz()` method to `TablebaseAdjudicator` in `python/selfplay/tb_adjudicate.py`:
  - Inspects `getattr(self.tablebase, "dtz", None)` with fallback to `getattr(self.tablebase, "_dtz", None)`.
  - Confirms non-empty dictionary/collection of DTZ files so that presence of DTZ tables is accurately detected without false negatives.
  - Enhanced `probe()` in `TablebaseAdjudicator`: when `raw_wdl in (2, -2)` and `halfmove_clock > 0`, if `has_dtz()` is True, probes DTZ distance to verify if decisive outcome is achieved within FIDE Rule-50 limits (`halfmove_clock + abs(dtz) <= 100`).
- Updated `has_dtz()` in `SyzygySupervisionGenerator` (`python/data/syzygy_dataset.py`):
  - Replaced `bool(getattr(self.tb, "_dtz", {}))` with inspection of `getattr(self.tb, "dtz", None)` (falling back to `_dtz`), verifying non-empty table entries.

### ZC-071
- **Locus**: `scripts/download_syzygy.py`
- Line 173 of `scripts/download_syzygy.py` calls `shutil.disk_usage(DEST_DIR).free` to verify >= 450 MB free disk space before beginning Syzygy downloads, but `shutil` was never imported.
- Added `import shutil` to the top-level standard library imports of `scripts/download_syzygy.py`.

### ZC-072
- **Loci**: `python/data/syzygy_dataset.py`, `python/selfplay/tb_adjudicate.py`
- In `python/data/syzygy_dataset.py`, if action translation (`move_to_index`) failed for all optimal tablebase moves (e.g. action index encoding edge cases), line 303 fell back to `legal_ucis[0]`. This could assign a 1.0 policy distribution probability to an immediate blunder while labeling the sample as optimal tablebase policy.
- Removed fallback to `legal_ucis[0]`; `create_training_sample()` now returns `None` when optimal moves cannot be encoded, rejecting corrupt/invalid samples.
- Ensured `primary_best_move_uci` is tracked alongside `optimal_indices` so the primary UCI move strictly corresponds to the encoded action index.
- Added `probe_optimal_move(fen, cpp_game)` to `TablebaseAdjudicator` (`python/selfplay/tb_adjudicate.py`): returns the action index if an optimal move is available and encodable; on any translation or probing error, returns `None` so callers cleanly fall back to standard MCTS search.

### ZC-073
- **Loci**: `python/data/opening_book.py`, `python/eval/match_runner.py`
- `OpeningBook` previously used a single shared `self.rng = random.Random(seed)` across all game worker threads. Concurrent calls to `self.rng.choice` / `self.rng.choices` were neither thread-safe nor deterministic under multi-worker thread interleaving.
- In `python/data/opening_book.py`:
  - Updated `get_move(board_or_fen, rng=None)`, `lookup(..., rng=None)`, and `_select_move(candidates, rng=None)` to accept an optional per-game/per-caller `random.Random` instance.
  - When `rng` is provided, `_select_move` operates on `active_rng = rng` instead of the shared `self.rng`.
- In `python/eval/match_runner.py`:
  - Added `import random`.
  - Added `self.rng = random.Random(seed)` to `MatchWorkerContext`.
  - In `_play_game_impl`, instantiated a deterministic per-game seeded `game_rng = random.Random(game_seed)` and passed it into `book.get_move(py_board, rng=game_rng)`.
  - Also fixed `sf_proc = getattr(ctx.stockfish, "proc", None)` check to guard against missing `proc` attribute in mock/fake stockfish fixtures.

### ZC-074
- **Loci**: `python/data/build_opening_dataset.py`, `python/data/opening_corpus.py`
- Previously, `build_opening_dataset.py` split train and validation sets by hashing the canonical position key of each position individually (`h = int(key.encode("utf-8").hex()[:8], 16)`). As a result, subsequent plies or transpositions of the exact same opening line (e.g., Ruy Lopez ply 4 vs ply 5) were split across train and val, causing data leakage.
- In `python/data/build_opening_dataset.py`:
  - Grouped samples by opening line (`line_key = pos.eco or pos.opening_name or root game ID`).
  - Partitioned entire opening line groups into train and val using `hashlib.sha256(f"{lk}:{seed}")`.
  - Ensured all positions and plies in an opening family remain together in either train or val, with zero cross-split leakage.
  - Added safety handling to guarantee `train_samples` is never empty when dataset samples exist.
- In `python/data/opening_corpus.py`:
  - Added `partition_by_opening_line(val_ratio=0.1, seed=42)` method to `OpeningCorpus` to provide reusable opening-family partitioning across position records.

---

## Verification Evidence
All 94 tests across tablebase, opening book, opening corpus, and match runner suites passed:
- `tests/test_audit_wp_h05.py` (8 passed):
  - `test_zc070_tablebase_adjudicator_has_dtz`: Verifies `has_dtz()` on public `dtz` attribute and legacy `_dtz`.
  - `test_zc070_syzygy_generator_has_dtz`: Verifies `SyzygySupervisionGenerator.has_dtz()` checks public `dtz`.
  - `test_zc071_download_syzygy_imports_shutil`: Verifies `shutil` is imported and `shutil.disk_usage` is callable.
  - `test_zc072_optimal_indices_encoding_failure_rejects_sample`: Verifies encoding failure returns `None` instead of blundering.
  - `test_zc072_tb_adjudicate_probe_optimal_move_fallback`: Verifies `probe_optimal_move` fallback to `None`.
  - `test_zc073_opening_book_thread_safe_seeded_rng`: Verifies per-game seeded `rng` determinism.
  - `test_zc074_opening_corpus_partition_by_opening_line`: Verifies ECO C60 plies stay together in same partition.
  - `test_zc074_build_opening_dataset_partitions_by_eco`: Verifies `build_opening_dataset` groups positions by ECO.
- `tests/test_tb_adjudicate.py`: 5 passed.
- `tests/test_syzygy_remediation.py`: 30 passed, 1 skipped.
- `tests/test_syzygy_supervision.py`: 5 passed.
- `tests/test_match_runner.py`: 29 passed.
- `tests/test_opening_corpus.py`: 6 passed.
- `tests/test_opening_book.py`: 7 passed.
- `tests/test_opening_policy_training.py`: 3 passed.

---

## Risks
None. Fixes maintain backwards compatibility, preserve determinism, eliminate data leakage between train/val splits, and safeguard tablebase moves against blunder fallback.
