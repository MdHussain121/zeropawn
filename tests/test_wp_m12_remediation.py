"""Comprehensive tests for Work Package WP-M12-CLICMD-ART remediation.

Remediated issues:
- ZC-232: zeropawn eval reliability falls back to hardcoded legacy paths
- ZC-233: KeyboardInterrupt in commands_train.py returns exit code 0 instead of 130
- ZC-234: zeropawn cleanup dry-run creates reports/ and writes report files
- ZC-235: QuarantineManager verifies missing legacy baseline instead of current
- ZC-237: cleanup_buffer deletes meta.json from active in-use buffers
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests._env_requirements import require_puzzle_csv

import pytest

from python.cli.commands_cleanup import register_parser as register_cleanup_parser, run_dry_run
from python.cli.commands_eval import register_parser as register_eval_parser, run_reliability
from python.cli.commands_train import (
    register_parser as register_train_parser,
    run_supervised_training,
    run_train_connect4,
    run_training,
)
from python.common.artifacts import artifact_lock
from python.common.cleanup import cleanup_buffer, is_buffer_in_use, is_file_locked_or_in_use
from python.common.quarantine import (
    EXPECTED_BASELINE_HASH_PREFIX,
    FULL_BASELINE_SHA256,
    QuarantineManager,
)
from python.model.checkpoint_registry import DefaultCheckpointError


# ==============================================================================
# ZC-232: zeropawn eval reliability resolves baseline from registry
# ==============================================================================


def test_zc232_eval_reliability_parser_help():
    """ZC-232: Parser provides auto-detected default for reliability checkpoint."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    register_eval_parser(sub)

    args = parser.parse_args(["eval", "reliability"])
    assert args.checkpoint is None
    assert args.val_dir is None
    assert args.max_samples is None


def test_zc232_eval_reliability_uses_explicit_checkpoint():
    """ZC-232: Explicit checkpoint flag is passed directly to runner."""
    args = argparse.Namespace(
        checkpoint="models/custom_eval.pt",
        val_dir="data/custom_val",
        max_samples=500,
    )
    with patch("python.cli.commands_eval.execute_script_with_monitoring") as mock_exec:
        mock_exec.return_value = 0
        ret = run_reliability(args)

        assert ret == 0
        mock_exec.assert_called_once()
        call_kwargs = mock_exec.call_args[1]
        assert "--checkpoint" in call_kwargs["args"]
        idx = call_kwargs["args"].index("--checkpoint")
        assert call_kwargs["args"][idx + 1] == "models/custom_eval.pt"
        assert call_kwargs["model_path"] == "models/custom_eval.pt"


def test_zc232_eval_reliability_resolves_default_from_registry():
    """ZC-232: Omitted checkpoint resolves designated baseline model from registry."""
    args = argparse.Namespace(
        checkpoint=None,
        val_dir=None,
        max_samples=None,
    )
    with (
        patch(
            "python.cli.commands_eval.get_default_model_path",
            return_value=Path("models/checkpoints_baseline_20261031/best_model.pt"),
        ),
        patch("python.cli.commands_eval.execute_script_with_monitoring") as mock_exec,
    ):
        mock_exec.return_value = 0
        ret = run_reliability(args)

        assert ret == 0
        mock_exec.assert_called_once()
        call_kwargs = mock_exec.call_args[1]
        assert "--checkpoint" in call_kwargs["args"]
        idx = call_kwargs["args"].index("--checkpoint")
        assert (
            Path(call_kwargs["args"][idx + 1])
            == Path("models/checkpoints_baseline_20261031/best_model.pt")
        )
        assert (
            Path(call_kwargs["model_path"])
            == Path("models/checkpoints_baseline_20261031/best_model.pt")
        )


def test_zc232_eval_reliability_fails_closed_when_default_missing():
    """ZC-232: When no designated default model exists, fails closed with exit code 1."""
    args = argparse.Namespace(
        checkpoint=None,
        val_dir=None,
        max_samples=None,
    )
    with (
        patch(
            "python.cli.commands_eval.get_default_model_path",
            side_effect=DefaultCheckpointError("No designated baseline available"),
        ),
        patch("python.cli.commands_eval.print_error") as mock_err,
        patch("python.cli.commands_eval.execute_script_with_monitoring") as mock_exec,
    ):
        ret = run_reliability(args)

        assert ret == 1
        mock_err.assert_called_once_with("No designated baseline available")
        mock_exec.assert_not_called()


# ==============================================================================
# ZC-233: KeyboardInterrupt returns exit code 130 instead of 0
# ==============================================================================


def test_zc233_keyboard_interrupt_supervised(tmp_path):
    """ZC-233: KeyboardInterrupt in supervised training loop returns exit code 130."""
    require_puzzle_csv()
    args = argparse.Namespace(
        epochs=1,
        batch_size=32,
        checkpoint=None,
        resume=None,
        lr=1e-3,
        val_split=0.1,
        seed=42,
        quiet=True,
        log_dir=str(tmp_path / "logs"),
        checkpoint_dir=str(tmp_path / "ckpts"),
        dataset_dir=str(tmp_path / "data"),
    )
    with (
        patch(
            "python.train.train_supervised.train_supervised",
            side_effect=KeyboardInterrupt(),
        ),
        patch("python.cli.commands_train.emit_report") as mock_report,
    ):
        code = run_supervised_training(args)
        assert code == 130
        mock_report.assert_called()
        last_report = mock_report.call_args[0][0]
        assert "INTERRUPTED" in last_report
        assert "EXIT: 130" in last_report


def test_zc233_keyboard_interrupt_connect4():
    """ZC-233: KeyboardInterrupt in Connect 4 training loop returns exit code 130."""
    args = argparse.Namespace(
        games=10,
        sims=50,
        epochs=1,
        save=None,
        seed=42,
        quiet=True,
    )
    with (
        patch(
            "python.train.train_connect4.train_connect4",
            side_effect=KeyboardInterrupt(),
        ),
        patch("python.cli.commands_train.emit_report") as mock_report,
    ):
        code = run_train_connect4(args)
        assert code == 130
        mock_report.assert_called()
        last_report = mock_report.call_args[0][0]
        assert "INTERRUPTED" in last_report
        assert "EXIT: 130" in last_report


def test_zc233_keyboard_interrupt_rl_run(tmp_path):
    """ZC-233: KeyboardInterrupt in RL training orchestrator returns exit code 130."""
    require_puzzle_csv()
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    register_train_parser(sub)
    args = parser.parse_args(["train", "--random-init"])

    mock_orch = MagicMock()
    mock_orch.run.side_effect = KeyboardInterrupt()

    with (
        patch("scripts.run_phase4_rl.Phase4Orchestrator", return_value=mock_orch),
        patch("python.cli.commands_train.emit_report") as mock_report,
    ):
        code = run_training(args)
        assert code == 130
        mock_report.assert_called()
        last_report = mock_report.call_args[0][0]
        assert "INTERRUPTED" in last_report
        assert "EXIT: 130" in last_report


# ==============================================================================
# ZC-234: cleanup dry-run does not write reports or create directories
# ==============================================================================


def test_zc234_cleanup_dry_run_flags_and_parser():
    """ZC-234: Parser supports --write-report flag defaulting to False."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    register_cleanup_parser(sub)

    # 1. Subcommand dry-run defaults to write_report=False
    args_dry = parser.parse_args(["cleanup", "dry-run"])
    assert getattr(args_dry, "write_report", False) is False

    # 2. Subcommand dry-run with explicit --write-report
    args_dry_flag = parser.parse_args(["cleanup", "dry-run", "--write-report"])
    assert args_dry_flag.write_report is True

    # 3. Top-level cleanup defaults to write_report=False
    args_top = parser.parse_args(["cleanup"])
    assert getattr(args_top, "write_report", False) is False


def test_zc234_run_dry_run_does_not_create_reports(tmp_path, monkeypatch):
    """ZC-234: run_dry_run does not create reports/ or write files by default."""
    monkeypatch.setattr("python.cli.commands_cleanup.REPO_ROOT", tmp_path)
    reports_dir = tmp_path / "reports"
    assert not reports_dir.exists()

    args = argparse.Namespace(write_report=False)
    with (
        patch("python.common.quarantine.QuarantineManager.verify_baseline_checkpoint", return_value=(True, "abc1234")),
        patch("python.common.quarantine.QuarantineManager.inventory_candidates", return_value=[]),
        patch("python.common.quarantine.QuarantineManager.write_dry_run_reports") as mock_write,
    ):
        code = run_dry_run(args)
        assert code == 0
        mock_write.assert_not_called()
        assert not reports_dir.exists(), "Dry run must not create reports/ directory"


def test_zc234_run_dry_run_writes_reports_only_when_requested(tmp_path, monkeypatch):
    """ZC-234: run_dry_run calls write_dry_run_reports only when --write-report is passed."""
    monkeypatch.setattr("python.cli.commands_cleanup.REPO_ROOT", tmp_path)
    args = argparse.Namespace(write_report=True)

    with (
        patch("python.common.quarantine.QuarantineManager.verify_baseline_checkpoint", return_value=(True, "abc1234")),
        patch("python.common.quarantine.QuarantineManager.inventory_candidates", return_value=[]),
        patch(
            "python.common.quarantine.QuarantineManager.write_dry_run_reports",
            return_value=(tmp_path / "reports" / "rep.md", tmp_path / "reports" / "rep.json"),
        ) as mock_write,
    ):
        code = run_dry_run(args)
        assert code == 0
        mock_write.assert_called_once()


# ==============================================================================
# ZC-235: QuarantineManager verifies current designated baseline
# ==============================================================================


def test_zc235_quarantine_manager_active_baseline_defaults(tmp_path):
    """ZC-235: QuarantineManager defaults to current designated baseline (ckpt-10)."""
    qm = QuarantineManager(repo_root=tmp_path)
    expected_path = tmp_path / "models" / "checkpoints_baseline_20261031" / "best_model.pt"
    assert qm.baseline_checkpoint == expected_path
    assert qm.expected_baseline_prefix == EXPECTED_BASELINE_HASH_PREFIX
    assert EXPECTED_BASELINE_HASH_PREFIX == "01cead16"
    assert FULL_BASELINE_SHA256.startswith("01cead16")


def test_zc235_quarantine_manager_verify_success(tmp_path):
    """ZC-235: verify_baseline_checkpoint verifies current baseline file and hash."""
    qm = QuarantineManager(repo_root=tmp_path)
    baseline_file = qm.baseline_checkpoint
    baseline_file.parent.mkdir(parents=True, exist_ok=True)

    content = b"ZERO_PAWN_DESIGNATED_BASELINE_TEST_DATA"
    baseline_file.write_bytes(content)
    file_sha = hashlib.sha256(content).hexdigest()

    # Set expected SHA-256 and prefix to match file (S15-F05 checks full SHA-256 first)
    qm.expected_baseline_sha256 = file_sha
    qm.expected_baseline_prefix = file_sha[:8]
    ok, hash_val = qm.verify_baseline_checkpoint()
    assert ok is True
    assert hash_val == file_sha


def test_zc235_quarantine_manager_verify_missing(tmp_path):
    """ZC-235: verify_baseline_checkpoint reports designated baseline path when missing."""
    qm = QuarantineManager(repo_root=tmp_path)
    ok, msg = qm.verify_baseline_checkpoint()
    assert ok is False
    assert "models/checkpoints_baseline_20261031/best_model.pt" in msg.replace("\\", "/")


def test_zc235_quarantine_manager_protects_both_baselines(tmp_path):
    """ZC-235: Both active designated baseline and legacy baseline paths are protected."""
    qm = QuarantineManager(repo_root=tmp_path)
    legacy = tmp_path / "models" / "checkpoints_scaled" / "best_model.pt"
    active = tmp_path / "models" / "checkpoints_baseline_20261031" / "best_model.pt"

    is_prot_legacy, _ = qm.is_protected(legacy)
    is_prot_active, _ = qm.is_protected(active)

    assert is_prot_legacy is True
    assert is_prot_active is True


# ==============================================================================
# ZC-237: cleanup_buffer preserves meta.json in active in-use buffers
# ==============================================================================


def test_zc237_cleanup_buffer_deletes_inactive_buffer(tmp_path):
    """ZC-237: cleanup_buffer deletes all files when buffer is inactive."""
    buf_dir = tmp_path / "runs" / "phase4_rl" / "buffer"
    buf_dir.mkdir(parents=True, exist_ok=True)

    planes = buf_dir / "planes.bin"
    meta = buf_dir / "meta.json"
    planes.write_bytes(b"planes_data")
    meta.write_text('{"num_samples": 100}')

    assert not is_buffer_in_use(buf_dir)

    stats = cleanup_buffer(buf_dir)
    assert stats["deleted"] == 2
    assert stats["failed"] == 0
    assert not meta.exists()
    assert not planes.exists()


def test_zc237_cleanup_buffer_preserves_meta_when_meta_locked(tmp_path):
    """ZC-237: cleanup_buffer preserves meta.json when meta.json is locked via companion lock."""
    buf_dir = tmp_path / "runs" / "phase4_rl" / "buffer"
    buf_dir.mkdir(parents=True, exist_ok=True)

    planes = buf_dir / "planes.bin"
    meta = buf_dir / "meta.json"
    planes.write_bytes(b"planes_data")
    meta.write_text('{"num_samples": 100}')

    with artifact_lock(meta, owner="test-runner"):
        # companion lock meta.json.lock is held
        assert is_file_locked_or_in_use(meta)
        assert is_buffer_in_use(buf_dir)

        stats = cleanup_buffer(buf_dir)
        # meta.json must NOT be deleted
        assert stats["failed"] >= 1
        assert meta.exists(), "meta.json must not be deleted from locked buffer"
        assert meta.read_text() == '{"num_samples": 100}'


def test_zc237_cleanup_buffer_preserves_meta_when_flush_lock_held(tmp_path):
    """ZC-237: cleanup_buffer preserves meta.json when flush.lock is held in buffer dir."""
    buf_dir = tmp_path / "runs" / "phase4_rl" / "buffer"
    buf_dir.mkdir(parents=True, exist_ok=True)

    planes = buf_dir / "planes.bin"
    meta = buf_dir / "meta.json"
    flush_lock = buf_dir / "flush.lock"
    planes.write_bytes(b"planes_data")
    meta.write_text('{"num_samples": 100}')

    with artifact_lock(flush_lock, owner="replay-flush"):
        assert is_buffer_in_use(buf_dir)

        stats = cleanup_buffer(buf_dir)
        assert stats["failed"] >= 1
        assert meta.exists(), "meta.json must be preserved while flush lock is held"
