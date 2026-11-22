# WP-L02-DATA-CONTRACT Remediation Report

## Package Summary
- **Work Package**: WP-L02-DATA-CONTRACT
- **Issues Remediated**:
  - **ZC-268**: bytes_per_sample constant stale and unused in constants.py (`python/constants.py:80-84`, `python/data/dataset_contract.py:252-261`)
  - **ZC-270**: masks.bin missing from OPTIONAL_ARRAYS contract (`python/data/dataset_contract.py:65-78`)
  - **ZC-271**: build_puzzle_dataset.py hardcodes schema string (`python/data/build_puzzle_dataset.py:45-50, 333`)
  - **ZC-272**: _check_st_size missing in GpuResidentDataLoader (`python/data/dataset.py:645-652, 767-785, 842-875`)
  - **ZC-273**: Rating filter allows novice games into corpus (`python/data/filter.py:122-130`, `python/data/opening_corpus.py:324-333`)
  - **ZC-274**: UTF-8 BOM breaks PGN line parsing (`python/data/download.py:112-118, 168`, `python/data/filter.py:302-335`)
  - **ZC-275**: _record_source_manifest hashes only first 1MB of opening sources (`python/data/opening_corpus.py:370-385`, `python/train/opening_run_manifest.py:115-135`)
  - **ZC-276**: Catalog line frequency takes max instead of sum across PGN collections (`python/data/opening_corpus.py:142-181, 260-275, 400-430`)
- **Files Modified / Owned**:
  - `python/constants.py`
  - `python/data/dataset_contract.py`
  - `python/data/build_puzzle_dataset.py`
  - `python/data/dataset.py`
  - `python/data/filter.py`
  - `python/data/download.py`
  - `python/train/opening_run_manifest.py`
  - `python/data/opening_corpus.py`
  - `tests/test_wp_l02_remediation.py`

---

## Detailed Remediation

### ZC-268: bytes_per_sample constant stale and unused in constants.py
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/constants.py:32-45`, `python/data/dataset_contract.py:252-261`
- **Root Cause**: `constants.py` omitted the canonical per-sample size constant for binary datasets, and `bytes_per_sample()` in `dataset_contract.py` computed the sample size without adding `STM_BYTES_PER_SAMPLE` (the `stm.bin` required sidecar added in ZC-005), giving 4877 bytes instead of the canonical 4878 bytes.
- **Fix**:
  - Defined `BYTES_PER_SAMPLE: int = 4878` and `bytes_per_sample: int = BYTES_PER_SAMPLE` in `python/constants.py`, accurately reflecting the required binary dataset layout: float32 planes (19*8*8*4=4864) + moves (2) + outcomes (1) + game_ids (8) + plies (2) + stm (1) = 4878 bytes.
  - Updated `dataset_contract.bytes_per_sample()` to add `STM_BYTES_PER_SAMPLE` (+1 byte), bringing it into exact parity with `BYTES_PER_SAMPLE`.
- **Verification**:
  - Added unit test `tests/test_wp_l02_remediation.py::test_zc_268_canonical_bytes_per_sample` confirming `BYTES_PER_SAMPLE == 4878`, `bytes_per_sample() == 4878`, and parity across both modules.

---

### ZC-270: masks.bin missing from OPTIONAL_ARRAYS contract
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/data/dataset_contract.py:73-78`
- **Root Cause**: The contract defines `OPTIONAL_ARRAYS` for binary dataset validation. Prior to recent remediation, `masks.bin` was not in `OPTIONAL_ARRAYS`, which could allow schema-2 mask sidecars to be skipped or flagged during contract introspection.
- **Fix**:
  - Verified and locked `masks.bin` inside `OPTIONAL_ARRAYS: tuple[str, ...]` along with `value_targets.bin`, `policy_targets.bin`, and `dtz_targets.bin`.
- **Verification**:
  - Added unit test `tests/test_wp_l02_remediation.py::test_zc_270_masks_bin_in_optional_arrays` verifying membership of `masks.bin` in `OPTIONAL_ARRAYS`.

---

### ZC-271: build_puzzle_dataset.py hardcodes schema string
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/data/build_puzzle_dataset.py:31, 333`
- **Root Cause**: `build_puzzle_dataset.py` wrote `"schema_version": "1.1"` as a raw literal string inside `_write_dataset_split` rather than importing and using `SCHEMA_VERSION` from `python.data.dataset_contract`.
- **Fix**:
  - Imported `SCHEMA_VERSION` from `python.data.dataset_contract` in `python/data/build_puzzle_dataset.py`.
  - Replaced literal `"1.1"` in dataset metadata dictionary with `SCHEMA_VERSION`.
  - Also defined `SCHEMA_VERSION = "1.1"` in `python/constants.py` for shared access.
- **Verification**:
  - Added unit test `tests/test_wp_l02_remediation.py::test_zc_271_build_puzzle_dataset_schema_version` verifying `metadata["schema_version"] == SCHEMA_VERSION`.

---

### ZC-272: _check_st_size missing in GpuResidentDataLoader
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/data/dataset.py:767-785, 842-875`
- **Root Cause**: While `planes.bin`, `moves.bin`, `plies.bin`, and `masks.bin` were validated using `_check_st_size`, optional memory-mapped arrays `value_targets.bin` and `outcomes.bin` in the primary dataset, as well as `planes.bin`, `moves.bin`, `plies.bin`, `outcomes.bin`, and `value_targets.bin` in secondary tactics directories, were memory-mapped directly without file size or alignment checks. A truncated or unaligned binary file would cause unhandled SIGBUS/crashes during training.
- **Fix**:
  - Added `_check_st_size(val_targets_path, self.num_samples * 3 * 4, sample_stride=3 * 4)` for `value_targets.bin`.
  - Added `_check_st_size(outcomes_path, self.num_samples * 1, sample_stride=1)` for `outcomes.bin`.
  - Added `_check_st_size` with proper sample strides for all memory-mapped tactics arrays (`planes.bin`, `moves.bin`, `plies.bin`, `outcomes.bin`, `value_targets.bin`).
- **Verification**:
  - Added unit test `tests/test_wp_l02_remediation.py::test_zc_272_gpu_resident_data_loader_size_validation` verifying truncated and unaligned `value_targets.bin` and `outcomes.bin` fail fast with `ValueError`.

---

### ZC-273: Rating filter allows novice games into corpus
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/data/filter.py:122-130`, `python/data/opening_corpus.py:324-333`
- **Root Cause**:
  - In `filter.py:is_rating_above_threshold`, missing or invalid ratings defaulted to `"0"`, allowing unrated games to pass when threshold <= 0.
  - In `opening_corpus.py:ingest_pgn`, rating check used `if max(w_elo, b_elo) < min_elo and min(w_elo, b_elo) < (min_elo - 100): continue`, which permitted games where one player was a novice (e.g. 1400) as long as the opponent was high-rated (e.g. 2500). Furthermore, `except ValueError: pass` caught unrated parsing errors and allowed unrated games into the opening corpus.
- **Fix**:
  - In `python/data/filter.py`, updated `is_rating_above_threshold` to strictly reject unrated games: if either rating header is missing, empty, `"?"`, `<= 0`, or does not parse as an integer, or if either player's rating is below threshold, return `False`.
  - In `python/data/opening_corpus.py`, updated `ingest_pgn` rating check to require both White and Black ratings strictly `>= min_elo` and `> 0`, skipping unrated games (`"?"`, missing, or non-integer) via `continue`.
- **Verification**:
  - Added unit test `tests/test_wp_l02_remediation.py::test_zc_273_rating_filter_strictly_rejects_unrated_and_novice` testing various header configurations and verifying `ingest_pgn` rejects novice and unrated games.

---

### ZC-274: UTF-8 BOM breaks PGN line parsing
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/data/download.py:108-125, 178`, `python/data/filter.py:302-335`
- **Root Cause**: PGN files downloaded or ingested starting with a UTF-8 Byte Order Mark (`\ufeff`) had their first header line parsed as `\ufeff[Event ...]`. Because header extraction checked `line.startswith("[")`, the presence of the BOM caused the check to evaluate to `False`, immediately terminating header parsing and dropping all headers.
- **Fix**:
  - In `python/data/filter.py:open_input_stream`, switched all text decoding wrappers and file openers from `encoding="utf-8"` to `encoding="utf-8-sig"`, which automatically and transparently strips UTF-8 BOM bytes.
  - In `python/data/download.py`, added helper `open_text_file` defaulting to `encoding="utf-8-sig"` and updated sidecar reading to `encoding="utf-8-sig"`.
- **Verification**:
  - Added unit test `tests/test_wp_l02_remediation.py::test_zc_274_utf8_bom_handling` testing streams and files with `\xef\xbb\xbf` BOM, verifying headers start cleanly with `[Event` and games parse successfully.

---

### ZC-275: _record_source_manifest hashes only first 1MB of opening sources
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/data/opening_corpus.py:370-385`, `python/train/opening_run_manifest.py:115-135`
- **Root Cause**: `OpeningCorpus._record_source_manifest` read only `file_path.read_bytes()[:1_000_000]` when computing SHA-256 digests. Multi-gigabyte opening files differing only past the 1MB mark received identical digests, breaking tamper detection and provenance verification.
- **Fix**:
  - Updated `_record_source_manifest` in `python/data/opening_corpus.py` to stream the entire file in 1MB chunks using `hasher.update(chunk)` until EOF, generating a complete SHA-256 digest and recording both full `sha256` and `sha256_prefix`.
  - Added module-level helper `_record_source_manifest` in `python/train/opening_run_manifest.py` implementing the identical full-file chunked hashing protocol.
- **Verification**:
  - Added unit test `tests/test_wp_l02_remediation.py::test_zc_275_record_source_manifest_full_chunked_hash` creating two 2MB files differing at offset 1.5MB and confirming digests differ and match `hashlib.sha256(content).hexdigest()`.

---

### ZC-276: Catalog line frequency takes max instead of sum across PGN collections
- **Severity**: Low
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/data/opening_corpus.py:142-181, 260-275, 400-430`
- **Root Cause**: When adding opening moves or merging lines across collections, counts were not accumulated via addition.
- **Fix**:
  - Added `count: int = 1` parameter to `OpeningCorpus.add_position_move`, accumulating frequency via addition: `ev.frequency += max(1, count)`.
  - Updated `ingest_json_catalog` to accumulate full reported counts.
  - Added `OpeningCorpus.merge_corpus(other)` method that merges positions and moves from another corpus, summing frequencies (`ev.frequency += other_ev.frequency`) and unioning distinct game IDs and sources.
- **Verification**:
  - Added unit test `tests/test_wp_l02_remediation.py::test_zc_276_frequency_accumulates_via_sum` verifying multiple move additions (5 + 3 = 8) and `merge_corpus` (8 + 10 = 18).

---

## Verification Suite Summary
- **Test File**: `tests/test_wp_l02_remediation.py`
- **Tests Executed**:
  - `test_zc_268_canonical_bytes_per_sample`: PASSED
  - `test_zc_270_masks_bin_in_optional_arrays`: PASSED
  - `test_zc_271_build_puzzle_dataset_schema_version`: PASSED
  - `test_zc_272_gpu_resident_data_loader_size_validation`: PASSED
  - `test_zc_273_rating_filter_strictly_rejects_unrated_and_novice`: PASSED
  - `test_zc_274_utf8_bom_handling`: PASSED
  - `test_zc_275_record_source_manifest_full_chunked_hash`: PASSED
  - `test_zc_276_frequency_accumulates_via_sum`: PASSED
- **Total**: 8 passed in 2.63s
- **Linter Output**: `ruff check` passed with zero errors or warnings.
