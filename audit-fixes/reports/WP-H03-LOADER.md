# Audit Fix Report: WP-H03-LOADER (Data Loaders & Tactical Datasets)

## Executive Summary
This work package resolves 5 High-severity audit findings spanning `python/data/build_puzzle_dataset.py`, `python/data/dataset.py`, and `python/data/build_opening_dataset.py`. All issues were reproduced, confirmed, minimally and robustly patched, and verified via dedicated unit tests in `tests/test_wp_h03_loader_fixes.py` alongside the existing data, loader, opening, and training test suites.

---

## ID: ZC-058
- **Title**: No cross-split deduplication in `build_puzzle_dataset.py`
- **File**: `python/data/build_puzzle_dataset.py`
- **Changes**:
  - Added tracking of canonical position keys (`(board.epd(en_passant="pawns"), hashlib.md5(planes).digest())`) during puzzle parsing.
  - Separated candidate assignment from final split materialization: candidate puzzles are assigned to train or val by puzzle hash, then partitioned through strict deduplication filters.
  - Candidate train samples populate `train_seen_keys`; duplicate positions within train are deduplicated.
  - Candidate val samples are checked against `train_seen_keys`: any position matching a train position is discarded to enforce zero cross-partition leakage. Duplicate positions within val are also deduplicated.
  - Added creation and emission of `stm.bin` (side to move) to satisfy the dataset contract validation requirements.
  - Reported deduplication counts (`dedup_removed_cross`, `dedup_removed_within_train`, `dedup_removed_within_val`) in the summary dict and `BuildRecord`.
- **Why it resolves the finding**: Puzzles sharing identical board positions across different puzzle IDs or move variations can no longer appear in both train and val splits, preventing test/val leakage into training.
- **Verification evidence**: Unit test `test_zc058_cross_split_deduplication` in `tests/test_wp_h03_loader_fixes.py` confirms duplicate positions across splits are filtered out (`dedup_removed_cross >= 1`) with 0 plane overlap between train and val.
- **Risks**: None.

---

## ID: ZC-059
- **Title**: Tactics detection by `outcome == 255` misclassifies checkmate puzzles
- **File**: `python/data/dataset.py`
- **Changes**:
  - Updated `determine_is_tactical` to check explicit metadata declarations: `is_tactics` boolean flag and `dataset_type` strings (`"tactics"`, `"puzzles"`, `"policy_tactics"`).
  - In `BinaryChessDataset.__getitem__`, ensured checkmate puzzles (`outcome in (0, 1)`) in tactical datasets retain their decisive outcomes (`outcome != OUTCOME_UNAVAILABLE`), allowing mate-labelled rows to supervise the value head rather than forcing them to `-1`.
  - In `GpuResidentDataLoader`, resolved `tactics_mask` using `tactics_n > 0` (samples concatenated from `tactics_dir`) or `self.is_tactical` rather than filtering on `outcomes_arr == OUTCOME_UNAVAILABLE`, preventing checkmate tactics from being excluded and preventing unlabelled master game records from being misclassified as tactics.
- **Why it resolves the finding**: Decouples tactical dataset classification from outcome byte values, ensuring decisive checkmate tactics are properly recognized as tactics while retaining their win labels.
- **Verification evidence**: Unit tests `test_zc059_tactics_detection_metadata` and `test_zc059_checkmate_puzzle_retains_outcome` in `tests/test_wp_h03_loader_fixes.py`, and `tests/test_tactical_sampling.py`.
- **Risks**: Low; respects legacy fallbacks for unannotated datasets.

---

## ID: ZC-060
- **Title**: `outcomes_m` UnboundLocalError when `value_targets.bin` exists
- **File**: `python/data/dataset.py`
- **Changes**:
  - Initialized `targets_m = None` and `outcomes_m = None` before conditional loading in `GpuResidentDataLoader.__init__`.
  - Loaded `outcomes_m` if `outcomes.bin` exists regardless of whether `value_targets.bin` is present.
  - Guarded missing `outcomes.bin` so if `value_targets.bin` is present, `outcomes_m` remains safely `None` without raising `UnboundLocalError`.
- **Why it resolves the finding**: Eliminates the uninitialized variable path when `value_targets.bin` exists and `outcomes.bin` is omitted.
- **Verification evidence**: Unit test `test_zc060_value_targets_without_outcomes_bin` in `tests/test_wp_h03_loader_fixes.py` passes without error.
- **Risks**: None.

---

## ID: ZC-061
- **Title**: Low VRAM headroom calculation crashes with CUDA OOM
- **File**: `python/data/dataset.py`
- **Changes**:
  - Added `model_vram_requirement: Optional[float] = None` parameter to `GpuResidentDataLoader.__init__`.
  - Set the required headroom to `max(4.0, 2.5 * model_vram_requirement)` GB by default (supporting `ZEROPAWN_HEADROOM_MB` override if explicitly provided).
  - If available free VRAM is less than or equal to the required headroom, set `budget_bytes = 0` and `gpu_capacity = 0`, gracefully falling back to host RAM spillover rather than forcing a 200MB allocation into an already constrained GPU.
- **Why it resolves the finding**: Guarantees sufficient VRAM headroom for PyTorch CUDA context, model weights, gradients, optimizer states, and backward pass activation buffers, preventing CUDA out-of-memory crashes on memory-constrained GPUs.
- **Verification evidence**: Unit test `test_zc061_vram_headroom_requirement` in `tests/test_wp_h03_loader_fixes.py` confirms `gpu_capacity = 0` when free memory is below the required headroom.
- **Risks**: Low; GPUs with ample VRAM continue to load resident datasets, while low-headroom configurations fall back safely to pinned RAM.

---

## ID: ZC-062
- **Title**: Opening dataset beyond ply 10 assigns dummy draw target with unmasked loss
- **File**: `python/data/build_opening_dataset.py`
- **Changes**:
  - In `build_opening_dataset`, positions with `pos.ply >= 10` are assigned `outcome = OUTCOME_UNAVAILABLE` (255) and `value_target = np.zeros(3, dtype=np.float32)`.
  - Positions with `pos.ply < 10` retain the opening prior `outcome = 1` and `value_target = [0.30, 0.40, 0.30]`.
  - Cleaned up debug log output to use Python logging.
- **Why it resolves the finding**: When training at ply >= 10, the WDL loss mask `((plies >= 10) & (value_targets.sum(dim=-1) > 0))` evaluates to 0 for these positions, masking the value loss and preventing the model from learning a synthetic draw bias on deep opening moves.
- **Verification evidence**: Unit test `test_zc062_opening_dataset_masks_deep_plies` in `tests/test_wp_h03_loader_fixes.py` verifies all samples at `ply >= 10` have `outcome == -1` and `value_target == [0, 0, 0]`.
- **Risks**: None; policy learning remains fully supervised while synthetic draw targets are masked.

---

## Verification
The following test suites passed:
- `tests/test_wp_h03_loader_fixes.py` (6 passed)
- `tests/test_puzzle_dataset.py` (2 passed)
- `tests/test_tactical_sampling.py` (11 passed)
- `tests/test_dataset.py` (6 passed)
- `tests/test_dataset_loader_immutability.py` (8 passed)
- `tests/test_split_integrity.py` (2 passed)
- `tests/test_gpu_resident_masks.py` (2 passed)
- `tests/test_opening_policy_training.py` (3 passed)
- `tests/test_opening_book_resume_provenance.py` (19 passed)
- `tests/test_supervised_remediation_regressions.py` (21 passed)
- `tests/test_sampler_seed_propagation.py` (17 passed)
