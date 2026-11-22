# Brief for WP-L02-DATA-CONTRACT

## ZC-268
- **Title**: bytes_per_sample constant stale and unused in constants.py
- **Location**: `python/constants.py:80-84`
- **Subsystem**: CONTRACT (CONTRACT-06)
- **Issue Description**: constants.py defines a stale or unused bytes_per_sample constant.
- **Actionable Fix**: Remove stale unused constant or update it to reflect the canonical sample size contract.

## ZC-270
- **Title**: masks.bin missing from OPTIONAL_ARRAYS contract
- **Location**: `python/data/dataset_contract.py:65-70`
- **Subsystem**: CONTRACT (CONTRACT-08)
- **Issue Description**: OPTIONAL_ARRAYS in dataset_contract.py lists optional binary files but omits masks.bin.
- **Actionable Fix**: Add masks.bin to OPTIONAL_ARRAYS tuple/set in dataset_contract.py.

## ZC-271
- **Title**: build_puzzle_dataset.py hardcodes schema string
- **Location**: `python/data/build_puzzle_dataset.py:45-50`
- **Subsystem**: CONTRACT (CONTRACT-09)
- **Issue Description**: build_puzzle_dataset.py hardcodes a schema version string literal instead of referencing SCHEMA_VERSION from constants/contract.
- **Actionable Fix**: Import and use SCHEMA_VERSION from python.constants or python.data.dataset_contract.

## ZC-272
- **Title**: _check_st_size missing in GpuResidentDataLoader
- **Location**: `python/data/dataset.py:645-652`
- **Subsystem**: LOADER (LOADER-10)
- **Issue Description**: GpuResidentDataLoader opens certain dataset arrays without checking file sizes with _check_st_size.
- **Actionable Fix**: Ensure all mapped arrays in GpuResidentDataLoader validate file sizes using _check_st_size.

## ZC-273
- **Title**: Rating filter allows novice games into corpus
- **Location**: `python/data/filter.py:45-55`
- **Subsystem**: DATABUILD (DATABUILD-09)
- **Issue Description**: Rating filter in filter.py allows games below minimum threshold (e.g. novice rating) when one player is unrated or threshold logic uses OR instead of AND.
- **Actionable Fix**: Ensure both White and Black ratings meet the minimum threshold, or handle unrated games strictly.

## ZC-274
- **Title**: UTF-8 BOM breaks PGN line parsing
- **Location**: `python/data/download.py:112-118`
- **Subsystem**: DATABUILD (DATABUILD-11)
- **Issue Description**: PGN files starting with a UTF-8 Byte Order Mark (BOM: \ufeff) cause line parsing errors in download.py.
- **Actionable Fix**: Use encoding="utf-8-sig" when opening text files in download.py to automatically strip the UTF-8 BOM.

## ZC-275
- **Title**: _record_source_manifest hashes only first 1MB of opening sources
- **Location**: `python/train/opening_run_manifest.py:115-122`
- **Subsystem**: BOOK (BOOK-09)
- **Issue Description**: _record_source_manifest in opening_run_manifest.py hashes only the first 1MB of large opening files instead of full contents.
- **Actionable Fix**: Hash the entire file in chunks (e.g. 64KB or 1MB blocks) using hashlib.sha256 to ensure complete integrity verification.

## ZC-276
- **Title**: Catalog line frequency takes max instead of sum across PGN collections
- **Location**: `python/data/opening_corpus.py:165-172`
- **Subsystem**: BOOK (BOOK-10)
- **Issue Description**: When aggregating opening lines across multiple PGN collections, frequency count takes max() instead of accumulating sum().
- **Actionable Fix**: Accumulate line frequencies by adding counts (sum) rather than taking max.
