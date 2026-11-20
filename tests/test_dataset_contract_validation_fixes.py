"""Tests for dataset contract and validation fixes (ZC-057, ZC-063)."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from python.data.dataset_contract import (
    CURRENT_SCHEMA_VERSION,
    RECEIPT_NAME,
    SCHEMA_VERSION,
    DatasetContractError,
    sha256_file,
    verify_receipt as contract_verify_receipt,
)
from python.data.dataset_validation import (
    require_validated_dataset,
    verify_receipt as validation_verify_receipt,
    write_receipt,
)


def _create_mock_split(
    dir_path: Path,
    split_name: str,
    role: str = "games_wdl",
    schema_version: str = CURRENT_SCHEMA_VERSION,
) -> None:
    """Helper to create a minimal valid binary split directory."""
    dir_path.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": schema_version,
        "split": split_name,
        "num_samples": 0,
        "role": role,
    }
    (dir_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    for name in ("outcomes.bin", "planes.bin", "moves.bin", "game_ids.bin", "plies.bin", "stm.bin"):
        (dir_path / name).write_bytes(b"")


class TestZC057SchemaVersionVerification:
    """ZC-057: verify_receipt must enforce schema_version == CURRENT_SCHEMA_VERSION."""

    def test_current_schema_version_exported(self):
        assert CURRENT_SCHEMA_VERSION == SCHEMA_VERSION
        assert CURRENT_SCHEMA_VERSION == "1.1"

    def test_verify_receipt_reexported_in_dataset_contract(self):
        assert callable(contract_verify_receipt)
        assert contract_verify_receipt is not None

    def test_verify_receipt_passes_with_matching_schema(self, tmp_path: Path):
        dummy_file = tmp_path / "dummy.bin"
        dummy_file.write_bytes(b"hello ZeroPawn")
        digest = sha256_file(dummy_file)

        receipt = {
            "receipt_version": "1.0",
            "schema_version": CURRENT_SCHEMA_VERSION,
            "overall": "pass",
            "files": {
                "dummy.bin": {"sha256": digest, "size": dummy_file.stat().st_size},
            },
        }

        ok, reasons, rcpt = validation_verify_receipt(tmp_path, receipt=receipt)
        assert ok is True
        assert reasons == []

    def test_verify_receipt_fails_with_outdated_schema(self, tmp_path: Path):
        dummy_file = tmp_path / "dummy.bin"
        dummy_file.write_bytes(b"hello ZeroPawn")
        digest = sha256_file(dummy_file)

        for old_version in ("1.0", "v1.0", "0.9", "2.0"):
            receipt = {
                "receipt_version": "1.0",
                "schema_version": old_version,
                "overall": "pass",
                "files": {
                    "dummy.bin": {"sha256": digest, "size": dummy_file.stat().st_size},
                },
            }

            ok, reasons, rcpt = validation_verify_receipt(tmp_path, receipt=receipt)
            assert ok is False
            assert any("schema version mismatch" in r for r in reasons)
            assert any(old_version in r for r in reasons)

    def test_verify_receipt_fails_with_missing_schema(self, tmp_path: Path):
        dummy_file = tmp_path / "dummy.bin"
        dummy_file.write_bytes(b"hello ZeroPawn")
        digest = sha256_file(dummy_file)

        receipt = {
            "receipt_version": "1.0",
            "overall": "pass",
            "files": {
                "dummy.bin": {"sha256": digest, "size": dummy_file.stat().st_size},
            },
        }

        ok, reasons, rcpt = validation_verify_receipt(tmp_path, receipt=receipt)
        assert ok is False
        assert any("schema version mismatch" in r for r in reasons)


class TestZC063TestSplitRejectedForTraining:
    """ZC-063: require_validated_dataset must reject test splits passed to training."""

    def test_test_split_rejected_for_training_pipeline(self, tmp_path: Path):
        test_dir = tmp_path / "test"
        _create_mock_split(test_dir, split_name="test")

        # Create valid receipt for this test split
        receipt = {
            "receipt_version": "1.0",
            "schema_version": CURRENT_SCHEMA_VERSION,
            "overall": "pass",
            "split": "test",
            "files": {},
        }
        (test_dir / RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")

        with pytest.raises(ValueError, match="cannot consume test split.*for training"):
            require_validated_dataset(test_dir, consumer="supervised-trainer[train]")

    def test_test_split_rejected_with_default_consumer(self, tmp_path: Path):
        test_dir = tmp_path / "test"
        _create_mock_split(test_dir, split_name="test")

        receipt = {
            "receipt_version": "1.0",
            "schema_version": CURRENT_SCHEMA_VERSION,
            "overall": "pass",
            "split": "test",
            "files": {},
        }
        (test_dir / RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")

        with pytest.raises(DatasetContractError, match="cannot consume test split"):
            require_validated_dataset(test_dir)

    def test_test_split_rejected_even_if_allow_uncertified(self, tmp_path: Path):
        test_dir = tmp_path / "test"
        _create_mock_split(test_dir, split_name="test")
        # No receipt written

        with pytest.raises(DatasetContractError, match="cannot consume test split"):
            require_validated_dataset(
                test_dir,
                allow_uncertified=True,
                consumer="supervised-trainer[train]",
            )

    def test_test_split_rejected_by_receipt_split_field(self, tmp_path: Path):
        custom_dir = tmp_path / "my_custom_split"
        _create_mock_split(custom_dir, split_name="custom")

        # Receipt explicitly says split is test
        receipt = {
            "receipt_version": "1.0",
            "schema_version": CURRENT_SCHEMA_VERSION,
            "overall": "pass",
            "split": "test",
            "files": {},
        }
        (custom_dir / RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")

        with pytest.raises(DatasetContractError, match="cannot consume test split"):
            require_validated_dataset(custom_dir, consumer="supervised-trainer[train]")

    def test_train_and_val_splits_accepted_for_training(self, tmp_path: Path):
        train_dir = tmp_path / "train"
        _create_mock_split(train_dir, split_name="train")
        train_receipt = {
            "receipt_version": "1.0",
            "schema_version": CURRENT_SCHEMA_VERSION,
            "overall": "pass",
            "split": "train",
            "files": {},
        }
        (train_dir / RECEIPT_NAME).write_text(json.dumps(train_receipt), encoding="utf-8")

        val_dir = tmp_path / "val"
        _create_mock_split(val_dir, split_name="val")
        val_receipt = {
            "receipt_version": "1.0",
            "schema_version": CURRENT_SCHEMA_VERSION,
            "overall": "pass",
            "split": "val",
            "files": {},
        }
        (val_dir / RECEIPT_NAME).write_text(json.dumps(val_receipt), encoding="utf-8")

        gate_train = require_validated_dataset(train_dir, consumer="supervised-trainer[train]")
        assert gate_train.certified is True

        gate_val = require_validated_dataset(val_dir, consumer="supervised-trainer[val]")
        assert gate_val.certified is True

    def test_test_split_allowed_for_eval_consumer(self, tmp_path: Path):
        test_dir = tmp_path / "test"
        _create_mock_split(test_dir, split_name="test")

        receipt = {
            "receipt_version": "1.0",
            "schema_version": CURRENT_SCHEMA_VERSION,
            "overall": "pass",
            "split": "test",
            "files": {},
        }
        (test_dir / RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")

        for eval_consumer in ("eval", "test", "evaluator", "benchmark_eval"):
            gate = require_validated_dataset(test_dir, consumer=eval_consumer)
            assert gate.certified is True
