# Brief for WP-M03-DATA

## ZC-177
- **Title**: Missing file size checks for `game_ids.bin` and `plies.bin`
- **Location**: ``python/data/dataset_validation.py:85-92``
- **Subsystem**: CONTRACT
- **Details & Fix**: Missing file size checks for `game_ids.bin` and `plies.bin`. *Fix*: Validate file sizes match `N * sizeof(dtype)`.

## ZC-178
- **Title**: `validate_split` passes missing `schema_version`
- **Location**: ``python/data/dataset_validation.py:140-146``
- **Subsystem**: CONTRACT
- **Details & Fix**: `validate_split` passes missing `schema_version`. *Fix*: Enforce schema version existence in `validate_split`.

## ZC-179
- **Title**: `_check_st_size` allows trailing unaligned bytes
- **Location**: ``python/data/dataset_validation.py:210-218``
- **Subsystem**: CONTRACT
- **Details & Fix**: `_check_st_size` allows trailing unaligned bytes. *Fix*: Enforce `size % sample_stride == 0`.

## ZC-180
- **Title**: Spilled rows contiguous vs GPU resident channels_last stride mismatch
- **Location**: ``python/data/dataset.py:475-485``
- **Subsystem**: LOADER
- **Details & Fix**: Spilled rows contiguous vs GPU resident channels_last stride mismatch. *Fix*: Harmonize memory layout to contiguous NCHW or NHWC across tiers.

## ZC-181
- **Title**: `shuffle=False` overridden by `sample_weights`
- **Location**: ``python/data/dataset.py:530-538``
- **Subsystem**: LOADER
- **Details & Fix**: `shuffle=False` overridden when `sample_weights` is provided. *Fix*: Require `shuffle=True` or reject weighted sampling on deterministic validation splits.

## ZC-182
- **Title**: Multi-epoch loop repeats epoch 0 permutation when generator not advanced
- **Location**: ``python/data/dataset.py:590-598``
- **Subsystem**: LOADER
- **Details & Fix**: Multi-epoch training loop repeats epoch 0 permutation when generator not advanced. *Fix*: Call `loader.set_epoch(epoch)`.

## ZC-183
- **Title**: Opening dataset builder emits no `BuildRecord`
- **Location**: ``python/data/build_opening_dataset.py:310-318``
- **Subsystem**: DATABUILD
- **Details & Fix**: Opening dataset builder emits no `BuildRecord` provenance. *Fix*: Write `build_record.json` upon completion.

## ZC-184
- **Title**: 5-token EPD crashes `ingest_epd`
- **Location**: ``python/data/fen_utils.py:65-72``
- **Subsystem**: DATABUILD
- **Details & Fix**: 5-token EPD strings crash `ingest_epd` expecting 6 tokens. *Fix*: Support optional halfmove and fullmove fields in EPD parsing.

## ZC-185
- **Title**: Memmap handle leak on Windows in opening dataset builder
- **Location**: ``python/data/build_opening_dataset.py:370-378``
- **Subsystem**: DATABUILD
- **Details & Fix**: Memmap handle leak on Windows in opening dataset builder. *Fix*: Explicitly close memmaps before file renaming.
