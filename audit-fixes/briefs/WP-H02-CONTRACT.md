# Brief for WP-H02-CONTRACT

### ZC-057 — `verify_receipt` skips `schema_version` verification
- **Severity** High | **Confidence** CONFIRMED | **Section** CONTRACT
- **Locus** `python/data/dataset_contract.py:112-120`
- **Invariant** Dataset verification must check that the on-disk schema version matches the supported runtime schema.
- **Reproduction** Create a dataset directory with a receipt file containing `"schema_version": "v1.0"`. Call `verify_receipt()`. The function validates array shapes and file hashes but omits checking `schema_version`. Older datasets lacking required v2 columns (e.g. `stm.bin`) pass verification.
- **Why tests miss it** Newly created receipts always contain the latest schema version string.
- **Fix** Explicitly assert `receipt["schema_version"] == CURRENT_SCHEMA_VERSION` in `verify_receipt()`.
- **Merged from** CONTRACT-02

---

### ZC-063 — `require_validated_dataset` accepts `test` split as training data
- **Severity** High | **Confidence** CONFIRMED | **Section** DATABUILD
- **Locus** `python/data/dataset_validation.py:280-288`
- **Invariant** Dataset validation guards must strictly enforce that test splits are never loaded into training pipelines.
- **Reproduction** Run training pointing `--train-dir data/dataset/test`. `require_validated_dataset()` checks that the directory is valid and has a valid receipt, but fails to check whether the directory represents a `test` split, allowing the user to inadvertently train on the evaluation test set.
- **Why tests miss it** Test scripts invoke training pointing to `train` directories.
- **Fix** Check `receipt.get("split") != "test"` in `require_validated_dataset()` and raise `ValueError` if a test split is passed to training.
- **Merged from** DATABUILD-07

---
