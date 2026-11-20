# WP-M03-DATA Audit Remediation Report

## Package Summary
- **Work Package**: WP-M03-DATA
- **Subsystems**: CONTRACT, LOADER, DATABUILD
- **Issues Remediated**:
  - **ZC-177** (CONTRACT-04): Missing file size checks for `game_ids.bin` and `plies.bin`
  - **ZC-178** (CONTRACT-05): `validate_split` passes missing `schema_version`
  - **ZC-179** (CONTRACT-10): `_check_st_size` allows trailing unaligned bytes
  - **ZC-180** (LOADER-07): Spilled rows contiguous vs GPU resident channels_last stride mismatch
  - **ZC-181** (LOADER-08): `shuffle=False` overridden when `sample_weights` is provided
  - **ZC-182** (LOADER-09): Multi-epoch training loop repeats epoch 0 permutation when generator not advanced
  - **ZC-183** (DATABUILD-06): Opening dataset builder emits no `BuildRecord` provenance
  - **ZC-184** (DATABUILD-08): 5-token EPD strings crash `ingest_epd` expecting 6 tokens
  - **ZC-185** (DATABUILD-10): Memmap handle leak on Windows in opening dataset builder
- **Files Touched**:
  - `python/data/dataset_validation.py`
  - `python/data/dataset.py`
  - `python/data/build_opening_dataset.py`
  - `python/data/fen_utils.py`
  - `tests/test_wp_m03_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-177: Missing file size checks for `game_ids.bin` and `plies.bin`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CONTRACT (CONTRACT-04)
- **Loci**: `python/data/dataset.py:239-265`, `python/data/dataset.py:714-725`
- **Root Cause**: In `BinaryChessDataset.__init__`, file sizes were verified via `_check_st_size` for `planes.bin`, `moves.bin`, and `outcomes.bin`, but `game_ids.bin` and `plies.bin` were opened with `np.memmap` without checking whether file sizes matched `num_samples * sizeof(dtype)`. In `GpuResidentDataLoader.__init__`, `planes.bin`, `moves.bin`, and `plies.bin` were similarly mapped without pre-flight size assertions. A truncated or corrupted file caused latent out-of-bounds or invalid memmap reads.
- **Fix**: Added explicit `_check_st_size` validations:
  - In `BinaryChessDataset.__init__`:
    - `_check_st_size(self.data_dir / "game_ids.bin", self.num_samples * np.dtype(np.uint64).itemsize, sample_stride=np.dtype(np.uint64).itemsize)`
    - `_check_st_size(self.data_dir / "plies.bin", self.num_samples * np.dtype(np.int16).itemsize, sample_stride=np.dtype(np.int16).itemsize)`
  - In `GpuResidentDataLoader.__init__`:
    - Added size assertions with strides for `planes.bin`, `moves.bin`, and `plies.bin`.
- **Verification Evidence**: `tests/test_wp_m03_remediation.py::test_zc177_game_ids_and_plies_file_size_check` confirms that truncated `game_ids.bin` or `plies.bin` raises `ValueError`, and correctly sized files load cleanly.
- **Risks**: None; adheres strictly to the required array contracts.

---

### ZC-178: `validate_split` passes missing `schema_version`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CONTRACT (CONTRACT-05)
- **Locus**: `python/data/dataset_validation.py:251-266`
- **Root Cause**: In `validate_split()`, `declared_schema = metadata.get("schema_version")` checked mismatch only if `declared_schema is not None and str(declared_schema) != SCHEMA_VERSION`. If `schema_version` was completely missing from `metadata.json`, it silently passed validation instead of failing closed as required by the dataset contract.
- **Fix**: Updated `validate_split` to explicitly enforce `schema_version` presence:
  ```python
  declared_schema = metadata.get("schema_version")
  if declared_schema is None:
      report.add(
          CheckResult(
              "schema_version",
              CheckStatus.FAIL,
              "metadata missing required schema_version field",
          )
      )
  elif str(declared_schema) != SCHEMA_VERSION:
      report.add(
          CheckResult(
              "schema_version",
              CheckStatus.FAIL,
              f"metadata schema_version {declared_schema!r} != current {SCHEMA_VERSION!r}",
          )
      )
  else:
      report.add(
          CheckResult(
              "schema_version",
              CheckStatus.PASS,
              f"schema_version={declared_schema}",
          )
      )
  ```
- **Verification Evidence**: `tests/test_wp_m03_remediation.py::test_zc178_validate_split_enforces_schema_version_existence` validates that missing `schema_version` yields `report.overall == "fail"` with an explicit failure detail, and passes when `schema_version` is present.
- **Risks**: None.

---

### ZC-179: `_check_st_size` allows trailing unaligned bytes
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CONTRACT (CONTRACT-10)
- **Loci**: `python/data/dataset.py:154-162`, `python/data/dataset.py:235-375`
- **Root Cause**: `_check_st_size(path, expected_bytes)` only verified `actual < expected_bytes`. If an array file contained trailing, unaligned bytes (e.g. 9 bytes for an int16 array with 2-byte items, or non-integral plane strides), the check passed, leaving unaligned, corrupt data on disk.
- **Fix**: Added `sample_stride: Optional[int] = None` to `_check_st_size`:
  ```python
  if sample_stride is not None and sample_stride > 0:
      if actual % sample_stride != 0:
          raise ValueError(
              f"{path.name} has trailing unaligned bytes: {actual} bytes is not a multiple of sample_stride {sample_stride}"
          )
  ```
  Updated all callers across `BinaryChessDataset` and `GpuResidentDataLoader` to pass `sample_stride` corresponding to the itemsize or sample byte size.
- **Verification Evidence**: `tests/test_wp_m03_remediation.py::test_zc179_check_st_size_enforces_stride_alignment` confirms that files with unaligned trailing bytes are rejected with `ValueError`.
- **Risks**: None; prevents corruption from malformed, misaligned binary files.

---

### ZC-180: Spilled rows contiguous vs GPU resident channels_last stride mismatch
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: LOADER (LOADER-07)
- **Loci**: `python/data/dataset.py:1055-1065, 1265-1275, 1360-1400`
- **Root Cause**: In `GpuResidentDataLoader`, `self.gpu_planes` and the batch staging buffer were allocated with `memory_format=torch.channels_last`, but `self.ram_planes` (for tiered host RAM spillover or CPU mode) was allocated in standard contiguous NCHW format. Batches served from RAM or mixed tiers had different tensor memory formats and strides than batches served from GPU VRAM, causing memory format inconsistency and stride mismatch across tiers.
- **Fix**: Harmonized memory layout across all tiers:
  - Allocated `self.ram_planes` with `memory_format=torch.channels_last`.
  - In batch generation (`__iter__`), transferred `self.ram_planes` slices with `memory_format=torch.channels_last` when moving to device.
- **Verification Evidence**: `tests/test_wp_m03_remediation.py::test_zc180_harmonized_channels_last_across_tiers` confirms that `self.ram_planes` and all yielded batch plane tensors are contiguous under `torch.channels_last`.
- **Risks**: None.

---

### ZC-181: `shuffle=False` overridden when `sample_weights` is provided
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: LOADER (LOADER-08)
- **Loci**: `python/data/dataset.py:880-928, 1220-1245`
- **Root Cause**: In `GpuResidentDataLoader.__iter__`, `if self.sample_weights is not None:` was evaluated before `elif self.shuffle:`. If a consumer requested an un-shuffled deterministic split (`shuffle=False`, e.g. for validation or test sets) but configured weighted sampling (or `tactics_ratio`), the loader performed random weighted sampling via `torch.multinomial(..., replacement=True)`, ignoring `shuffle=False` and producing non-deterministic evaluation splits.
- **Fix**:
  - In `__init__`, reject `tactics_ratio` when `shuffle=False`:
    `raise ValueError("Weighted sampling via tactics_ratio requires shuffle=True; cannot use weighted sampling on deterministic validation splits (shuffle=False)")`
  - In `__iter__`, check `not self.shuffle` first: if `self.sample_weights is not None`, reject weighted sampling with `ValueError("Weighted sampling requires shuffle=True; reject weighted sampling on deterministic validation splits")`; otherwise generate deterministic sequence `torch.arange(...)`.
- **Verification Evidence**: `tests/test_wp_m03_remediation.py::test_zc181_shuffle_false_rejects_sample_weights` confirms that un-shuffled weighted loaders fail closed with clear error messages.
- **Risks**: None; guarantees validation determinism.

---

### ZC-182: Multi-epoch loop repeats epoch 0 permutation when generator not advanced
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: LOADER (LOADER-09)
- **Loci**: `python/data/dataset.py:1210-1250`
- **Root Cause**: In `GpuResidentDataLoader.__iter__`, when `self.seed` was set, the RNG was seeded via `gen.manual_seed(int(self.seed) + int(self._epoch))`. If a multi-epoch training loop iterated over the loader without calling `loader.set_epoch(epoch)`, `self._epoch` remained `0` forever, repeating the epoch 0 permutation on every epoch.
- **Fix**:
  - Maintained `loader.set_epoch(epoch: int)` for explicit alignment from checkpointed training loops.
  - In `__iter__`, snapshotted `current_epoch = self._epoch` and automatically incremented `self._epoch += 1`.
  - When `loader.set_epoch(epoch)` is called at the start of each epoch, `self._epoch` is aligned to `epoch`.
  - If a loop omits `loader.set_epoch(epoch)`, `self._epoch` increments automatically across successive iterations, guaranteeing distinct permutations every epoch.
- **Verification Evidence**: `tests/test_wp_m03_remediation.py::test_zc182_multi_epoch_generator_advances_permutation` confirms that successive epochs without `set_epoch` produce distinct permutations, while calling `set_epoch(e)` deterministically reproduces epoch `e`.
- **Risks**: None.

---

### ZC-183: Opening dataset builder emits no `BuildRecord` provenance
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: DATABUILD (DATABUILD-06)
- **Locus**: `python/data/build_opening_dataset.py:175-225`
- **Root Cause**: `build_opening_dataset.py` produced binary splits and validation receipts, but failed to write `build_record.json` provenance. Consequently, `dataset_validation.py` could not verify artifact provenance and agreement.
- **Fix**:
  - Computed output file SHA-256 digests across `train` and `val` splits (`outputs={"train": {...}, "val": {...}}`).
  - Instantiated and wrote `BuildRecord` to `output_dir / "build_record.json"` prior to final split validation.
  - Ensured all written split `metadata.json` files contain `"schema_version": CURRENT_SCHEMA_VERSION`.
- **Verification Evidence**: `tests/test_wp_m03_remediation.py::test_zc183_opening_dataset_builder_emits_build_record` and `tests/test_opening_policy_training.py::test_checkpoint_isolation_rule` verify `build_record.json` emission, metadata schema version, and successful split validation.
- **Risks**: None.

---

### ZC-184: 5-token EPD strings crash `ingest_epd` expecting 6 tokens
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: DATABUILD (DATABUILD-08)
- **Loci**: `python/data/fen_utils.py:115-185`, `python/data/build_opening_dataset.py:27`
- **Root Cause**: EPD parsing routines expected either 4 tokens or >= 6 tokens. 5-token EPD strings (which include placement, active color, castling, en passant, and halfmove clock, omitting fullmove number) fell through to `raise ValueError(f"Too few fields for position: {fen_part}")`, crashing `ingest_epd`.
- **Fix**:
  - Implemented `parse_epd(epd_line: str) -> tuple[str, dict[str, str]]` and `epd_to_fen(epd_or_fen: str) -> str` in `python/data/fen_utils.py`:
    - 4 tokens: appends default halfmove and fullmove `" 0 1"`.
    - 5 tokens: appends default fullmove `" 1"`.
    - 6+ tokens: preserves all fields.
    - Parses EPD operation fields (e.g. `id "..."`).
  - Added seamless integration with `OpeningCorpus.ingest_epd` so that all EPD consumers benefit from 5-token support.
- **Verification Evidence**: `tests/test_wp_m03_remediation.py::test_zc184_epd_parsing_5_token_and_ingest_epd` and `tests/test_opening_corpus.py` confirm 4-, 5-, and 6-token parsing and successful ingestion into `OpeningCorpus`.
- **Risks**: None.

---

### ZC-185: Memmap handle leak on Windows in opening dataset builder
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: DATABUILD (DATABUILD-10)
- **Locus**: `python/data/build_opening_dataset.py:230-310`
- **Root Cause**: `_write_dataset_split` in `build_opening_dataset.py` opened memory-mapped arrays in `w+` mode and called `.flush()`, but did not close `_mmap` file handles. On Windows, open memory-mapped file handles place a mandatory lock on the files. Subsequent file renaming, replacement, or deletion failed with `PermissionError [WinError 32]`.
- **Fix**:
  - Wrote array data to `.part` files (`planes.bin.part`, etc.).
  - Wrapped writing and flushing in a `try...finally` block that explicitly closes `mm._mmap.close()` on all memory-mapped objects.
  - Deleted references to allow immediate garbage collection.
  - Atomically renamed `.part` files to final `.bin` files once all handles were guaranteed closed.
- **Verification Evidence**: `tests/test_wp_m03_remediation.py::test_zc185_memmap_handles_closed_before_atomic_rename` confirms that files can be renamed, replaced, or manipulated immediately following dataset generation without permission errors.
- **Risks**: None.

---

## Test & Verification Summary
- `ruff check`: All files clean (0 warnings / errors).
- `pytest tests/test_wp_m03_remediation.py`: 9/9 passed.
- `pytest tests/test_dataset_contract_validation_fixes.py tests/test_dataset_training.py tests/test_wp_h03_loader_fixes.py`: 21 passed, 3 skipped (all green).
- `pytest tests/test_opening_corpus.py tests/test_opening_book.py tests/test_opening_policy_training.py`: 16/16 passed.
