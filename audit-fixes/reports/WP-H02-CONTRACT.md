# Audit Fix Report: WP-H02-CONTRACT

## ID: ZC-057
- **Locus**: `python/data/dataset_contract.py`, `python/data/dataset_validation.py`
- **Changes**:
  - Exported `CURRENT_SCHEMA_VERSION = SCHEMA_VERSION` ("1.1") and lazy `verify_receipt` re-export in `python/data/dataset_contract.py`.
  - Added schema version validation to `verify_receipt` in `python/data/dataset_validation.py` asserting `receipt.get("schema_version") == CURRENT_SCHEMA_VERSION` and appending a failure reason if mismatched.
- **Why it resolves the finding**:
  - Previously, `verify_receipt` only validated `receipt_version` and file hashes, skipping verification of `schema_version`. Datasets on disk with older schemas (e.g. "1.0", "v1.0") missing required schema-1.1 columns passed verification silently. With this check, older or mismatched schema versions are rejected during receipt verification.
- **Verification evidence**:
  - Verified reproduction: receipts with `"schema_version": "1.0"` now fail verification with `ok=False` and reason `"schema version mismatch: receipt '1.0' != supported '1.1'"`.
  - Unit tests in `tests/test_dataset_contract_validation_fixes.py::TestZC057SchemaVersionVerification` pass (5 tests).
- **Risks**: None.

## ID: ZC-063
- **Locus**: `python/data/dataset_validation.py`
- **Changes**:
  - Added test split detection and consumption guard in `require_validated_dataset` in `python/data/dataset_validation.py`.
  - Also updated `write_receipt` to record `receipt["split"]` for single-split validations and split-named directories.
  - The guard inspects `receipt.get("split")`, `metadata.get("split")`, and directory name; if the split is `"test"` and the consumer is a training pipeline (e.g. `supervised-trainer[train]`, default `consumer`, or any non-eval consumer), `DatasetContractError` (subclass of `ValueError`) is raised immediately.
  - The guard enforces the invariant even if `allow_uncertified=True` is passed.
- **Why it resolves the finding**:
  - Previously, pointing `--train-dir data/dataset/test` would pass validation gate checks if a receipt existed, allowing evaluation test sets to be inadvertently consumed as training data. The guard strictly prevents test splits from being loaded into training pipelines while permitting legitimate evaluation consumers (`consumer="eval"`, `consumer="test"`, etc.).
- **Verification evidence**:
  - Verified reproduction: calling `require_validated_dataset` on a test split with training consumers or default consumer raises `DatasetContractError: supervised-trainer[train]: cannot consume test split ... for training`.
  - Verified evaluation consumers (`consumer="eval"`) can legitimately load the test split.
  - Unit tests in `tests/test_dataset_contract_validation_fixes.py::TestZC063TestSplitRejectedForTraining` pass (6 tests).
- **Risks**: None.

## Verification
- Ran `pytest tests/test_dataset_contract_validation_fixes.py` (11 passed).
- Ran full dataset suite: `pytest tests/test_dataset_contract_validation_fixes.py tests/test_dataset.py tests/test_checkpoint_dataset_binding.py tests/test_dataset_loader_immutability.py tests/test_dataset_training.py` (29 passed, 4 skipped).
