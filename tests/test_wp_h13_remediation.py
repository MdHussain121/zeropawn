"""Unit and regression tests for Work Package WP-H13 (Issues ZC-118 through ZC-129)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from python.cli.common import REPO_ROOT
from python.cli.config import (
    CONFIG_REGISTRY,
    ALIAS_MAP,
    load_config_file,
    resolve_configuration,
    propagate_resolved_to_args,
)
from python.common.artifacts import to_repo_relative
from python.common.cleanup import sweep_stale_lock_files
from python.common.progress import ProgressReporter, emit_report, emit_error
from python.common.quarantine import QuarantineManager


# =====================================================================
# ZC-118: Interactive menu, wizard, and quick run honor 5-tier config
# =====================================================================
def test_zc118_load_config_file_zeropawn_json(tmp_path, monkeypatch):
    """C-7: load_config_file() finds repo-root zeropawn.json, not untrusted CWD-relative files."""
    import python.cli.config as cfg_mod

    repo = tmp_path / "repo"
    repo.mkdir()
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / "zeropawn.json").write_text(json.dumps({"settings": {"lr": 0.999}}))
    monkeypatch.chdir(cwd_dir)
    monkeypatch.setattr(cfg_mod, "_repo_root", lambda: repo)
    monkeypatch.setattr(cfg_mod, "get_default_config_file", lambda: repo / "configs" / "config.json")

    # CWD-only zeropawn.json must NOT be loaded
    assert load_config_file(None) == {}

    # Repo-root zeropawn.json IS loaded when default configs/config.json is absent
    (repo / "zeropawn.json").write_text(
        json.dumps({"training.batch_size": 256, "settings": {"lr": 0.005}})
    )
    data = load_config_file(None)
    assert data.get("lr") == 0.005


def test_zc118_interactive_runner_precedence(tmp_path, monkeypatch):
    """execute_operation_from_interactive resolves configuration honoring 5-tier precedence."""
    from python.cli.main import execute_operation_from_interactive, get_initial_params_for_op
    from python.cli.operations import OperationDef, OpArgument

    test_op = OperationDef(
        id="train_supervised",
        name="Train Supervised",
        category_id=1,
        category_name="Training",
        direct_command="zeropawn train supervised",
        description="Supervised training",
        arguments=[
            OpArgument(
                name="batch_size",
                flag="--batch-size",
                type="int",
                default=64,
                help="Batch size",
            ),
        ],
        requires_model="none",
    )

    # Set environment variable ZEROPAWN_BATCH_SIZE=128
    monkeypatch.setenv("ZEROPAWN_BATCH_SIZE", "128")

    initial_params = get_initial_params_for_op(test_op)
    assert initial_params["batch_size"] == 128

    executed_args = []

    def dummy_func(args):
        executed_args.append(args)
        return 0

    # Mock build_parser to return a parser executing dummy_func
    with patch("python.cli.main.build_parser") as mock_build_parser:
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="command")
        train_parser = sub.add_parser("train")
        train_sub = train_parser.add_subparsers(dest="subcommand")
        sup_parser = train_sub.add_parser("supervised")
        sup_parser.add_argument("--batch-size", type=int, default=64)
        sup_parser.set_defaults(func=dummy_func)
        mock_build_parser.return_value = parser

        # Pass empty/default params to simulate Quick Run
        exit_code = execute_operation_from_interactive(test_op, {"batch_size": 64})
        assert exit_code == 0
        assert len(executed_args) == 1
        # Tier 2 env var propagated to sub_args
        assert executed_args[0].batch_size == 128


# =====================================================================
# ZC-119: --resume on supervised parser registered in CONFIG_REGISTRY
# =====================================================================
def test_zc119_resume_registered_in_config_registry():
    """--resume must be registered in CONFIG_REGISTRY for model/checkpoint."""
    # Check that model.checkpoint or training.resume includes --resume
    assert "training.resume" in CONFIG_REGISTRY or "--resume" in CONFIG_REGISTRY["model.checkpoint"].cli_flags
    if "training.resume" in CONFIG_REGISTRY:
        assert "--resume" in CONFIG_REGISTRY["training.resume"].cli_flags
    if "model.checkpoint" in CONFIG_REGISTRY:
        assert "--resume" in CONFIG_REGISTRY["model.checkpoint"].cli_flags

    # Test resolving --resume via CLI
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args(["--resume", "checkpoints/epoch_5.pt"])
    raw_argv = ["--resume", "checkpoints/epoch_5.pt"]

    resolved = resolve_configuration(command_name="train", cli_args=args, raw_argv=raw_argv)
    rec = resolved.get_record("model.checkpoint") or resolved.get_record("training.resume")
    assert rec is not None
    assert rec.source == "cli"
    assert rec.effective_value == "checkpoints/epoch_5.pt"


# =====================================================================
# ZC-120: -n on search mapped to eval.mcts_sims and overrides env
# =====================================================================
def test_zc120_search_n_flag_overrides_simulations_env(monkeypatch):
    """search -n 100 overrides ZEROPAWN_SIMULATIONS=1600."""
    monkeypatch.setenv("ZEROPAWN_SIMULATIONS", "1600")

    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", "-n", dest="sims", type=int, default=400)
    args = parser.parse_args(["-n", "100"])
    raw_argv = ["search", "-n", "100"]

    resolved = resolve_configuration(command_name="search", cli_args=args, raw_argv=raw_argv)
    rec = resolved.get_record("eval.mcts_sims")
    assert rec is not None
    assert rec.source == "cli"
    assert rec.effective_value == 100

    # Propagate back to args
    propagate_resolved_to_args(resolved, args, parser=parser)
    assert args.sims == 100


def test_zc120_search_uses_env_when_no_cli_flag(monkeypatch):
    """When -n is not passed, ZEROPAWN_SIMULATIONS=1600 is picked up."""
    monkeypatch.setenv("ZEROPAWN_SIMULATIONS", "1600")

    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", "-n", dest="sims", type=int, default=400)
    args = parser.parse_args([])
    raw_argv = ["search"]

    resolved = resolve_configuration(command_name="search", cli_args=args, raw_argv=raw_argv)
    rec = resolved.get_record("eval.mcts_sims")
    assert rec is not None
    assert rec.source == "env"
    assert rec.effective_value == 1600

    propagate_resolved_to_args(resolved, args, parser=parser)
    assert args.sims == 1600


# =====================================================================
# ZC-121: --preset parameters registered in CONFIG_REGISTRY
# =====================================================================
def test_zc121_preset_parameters_registered_and_preserved():
    """Preset parameters like gradient_accumulation_steps and verify are recognized."""
    assert "training.gradient_accumulation_steps" in CONFIG_REGISTRY
    assert "training.verify" in CONFIG_REGISTRY

    preset = {
        "parameters": {
            "gradient_accumulation_steps": 4,
            "verify": True,
        }
    }
    resolved = resolve_configuration(command_name="train", preset_dict=preset)
    assert resolved.get("gradient_accumulation_steps") == 4
    assert resolved.get("verify") is True


# =====================================================================
# ZC-122: zeropawn bench forwards checkpoint, sims, and output
# =====================================================================
def test_zc122_bench_forwards_kwargs():
    """run_bench_default() must forward checkpoint, sims, and output to run_batch_sweep."""
    from python.cli.commands_bench import run_bench_default

    captured_call = {}

    def mock_exec(script_rel_path, args, **kwargs):
        captured_call["script"] = script_rel_path
        captured_call["args"] = args
        return 0

    with patch("python.cli.commands_bench.execute_script_with_monitoring", side_effect=mock_exec):
        args = argparse.Namespace(
            checkpoint="custom_model.pt",
            sims=800,
            output="custom_bench.json",
            batch_sizes=None,
        )
        exit_code = run_bench_default(args)
        assert exit_code == 0
        cmd_args = captured_call.get("args", [])
        assert "--checkpoint" in cmd_args and "custom_model.pt" in cmd_args
        assert "--sims" in cmd_args and "800" in cmd_args
        assert "--output" in cmd_args and "custom_bench.json" in cmd_args


# =====================================================================
# ZC-123: zeropawn finetune multi-dataset merge cleans up and certifies
# =====================================================================
def test_zc123_finetune_cleanup_and_receipt(tmp_path):
    """Multi-dataset finetuning cleans up temporary merge dir and certifies receipt."""
    from python.cli import commands_finetune
    from python.cli.commands_finetune import run_finetune

    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    ds1_dir = tmp_path / "ds1"
    ds2_dir = tmp_path / "ds2"
    for d in (ds1_dir, ds2_dir):
        (d / "train").mkdir(parents=True)
        (d / "val").mkdir(parents=True)
        meta = {"num_samples": 10}
        (d / "train" / "metadata.json").write_text(json.dumps(meta))
        (d / "val" / "metadata.json").write_text(json.dumps(meta))

    args = argparse.Namespace(
        dataset="1,2",
        resume="1",
        no_resume=False,
        batch_size=32,
        lr=0.001,
        warmup_steps=10,
        epochs=1,
        steps=None,
        gpu_budget=4.0,
        workers=0,
        no_gpu_resident=True,
    )

    mock_datasets = [
        {"name": "ds1", "dir": ds1_dir, "train_n": 10, "kind": "expert"},
        {"name": "ds2", "dir": ds2_dir, "train_n": 10, "kind": "puzzle"},
    ]
    mock_ckpts = [{"name": "ckpt1", "path": tmp_path / "ckpt.pt"}]

    seen_merge_dirs: list[Path] = []
    seen_verify_dirs: list[Path] = []
    merge_dir_existed_during_train: list[bool] = []

    def fake_merge(picked, merge_dir: Path):
        seen_merge_dirs.append(merge_dir)
        tr = merge_dir / "train"
        va = merge_dir / "val"
        tr.mkdir(parents=True, exist_ok=True)
        va.mkdir(parents=True, exist_ok=True)
        return tr, va

    def fake_train(**kwargs):
        merge_dir_existed_during_train.append(seen_merge_dirs[-1].exists())
        return {}

    def fake_verify_ok(merge_dir: Path):
        seen_verify_dirs.append(merge_dir)
        return (True, [], {})

    with patch.object(commands_finetune, "REPO_ROOT", tmp_path), \
         patch("python.cli.commands_finetune.scan_datasets", return_value=mock_datasets), \
         patch("python.cli.commands_finetune.scan_checkpoints", return_value=mock_ckpts), \
         patch("python.cli.commands_finetune.merge_datasets", side_effect=fake_merge), \
         patch("python.data.dataset_validation.verify_receipt", side_effect=fake_verify_ok), \
         patch("python.train.train_supervised.train_supervised", side_effect=fake_train) as mock_train:
        exit_code = run_finetune(args)

    assert exit_code == 0
    assert len(seen_merge_dirs) == 1
    assert seen_verify_dirs == seen_merge_dirs
    assert merge_dir_existed_during_train == [True]
    assert mock_train.call_count == 1
    assert not seen_merge_dirs[0].exists(), "temporary merge dir must be cleaned up after run_finetune"

    # Fail-closed receipt check: verify_receipt failure aborts before training and still cleans up
    seen_merge_dirs.clear()
    seen_verify_dirs.clear()

    def fake_verify_fail(merge_dir: Path):
        seen_verify_dirs.append(merge_dir)
        return (False, ["tampered"], {})

    with patch.object(commands_finetune, "REPO_ROOT", tmp_path), \
         patch("python.cli.commands_finetune.scan_datasets", return_value=mock_datasets), \
         patch("python.cli.commands_finetune.scan_checkpoints", return_value=mock_ckpts), \
         patch("python.cli.commands_finetune.merge_datasets", side_effect=fake_merge), \
         patch("python.data.dataset_validation.verify_receipt", side_effect=fake_verify_fail), \
         patch("python.train.train_supervised.train_supervised") as mock_train_fail:
        fail_rc = run_finetune(args)

    assert fail_rc == 1
    assert seen_verify_dirs == seen_merge_dirs
    assert mock_train_fail.call_count == 0
    assert not seen_merge_dirs[0].exists(), "temporary merge dir must be cleaned up even on receipt failure"


# =====================================================================
# ZC-124: Strict val_dir coupling in commands_train.py
# =====================================================================
def test_zc124_strict_val_dir_coupling(tmp_path):
    """When train_dir is given without val_dir, val_dir must strictly be in train_dir.parent/val."""
    from python.cli.commands_train import run_supervised_training

    # Scenario 1: parent has NO val directory -> fails
    isolated_train = tmp_path / "isolated" / "train"
    isolated_train.mkdir(parents=True)
    bad_args = argparse.Namespace(
        train_dir=str(isolated_train),
        val_dir=None,
        data_dir=None,
    )
    exit_code = run_supervised_training(bad_args)
    assert exit_code == 1

    # Scenario 2: parent DOES have paired val directory -> passes validation step
    paired_parent = tmp_path / "paired"
    (paired_parent / "train").mkdir(parents=True)
    (paired_parent / "val").mkdir(parents=True)
    good_args = argparse.Namespace(
        train_dir=str(paired_parent / "train"),
        val_dir=None,
        data_dir=None,
        verify=False,
    )
    with patch("python.cli.commands_train.safe_resolve", side_effect=lambda p: Path(p)), \
         patch("python.train.train_supervised.train_supervised", return_value={}):
        exit_code = run_supervised_training(good_args)
        assert exit_code == 0


# =====================================================================
# ZC-125: KeyboardInterrupt in puzzle add/import unlinks .tmp atomically
# =====================================================================
def test_zc125_puzzle_keyboard_interrupt_tmp_cleanup(tmp_path):
    """KeyboardInterrupt cleans up atomic .tmp file and returns code 130."""
    from python.cli.commands_add_puzzles import run_import_puzzles

    src_file = tmp_path / "puzzles_src.csv"
    src_file.write_text("PuzzleId,FEN,Moves,Rating\n00001,8/8/8/8/8/8/8/8 w - - 0 1,e2e4,1500\n")
    dst_file = tmp_path / "puzzles_dst.csv"
    dst_file.write_text("PuzzleId,FEN,Moves,Rating\n")

    args = argparse.Namespace(
        source_file=str(src_file),
        target_file=str(dst_file),
    )

    def mock_copy(s, d):
        Path(d).write_text("partial-copy")
        raise KeyboardInterrupt()

    with patch("shutil.copy2", side_effect=mock_copy):
        exit_code = run_import_puzzles(args)
        assert exit_code == 130

    # Ensure no .tmp file remained
    tmp_files = list(tmp_path.glob("*.tmp"))
    assert len(tmp_files) == 0


# =====================================================================
# ZC-126: Repo-relative paths in run manifests and artifacts
# =====================================================================
def test_zc126_repo_relative_paths():
    """Manifests store repo-relative paths and resolve dynamically."""
    abs_path = REPO_ROOT / "checkpoints" / "model.pt"
    rel_str = to_repo_relative(abs_path)
    assert not os.path.isabs(rel_str)
    assert "checkpoints" in rel_str

    # A repo-relative stored path resolves back to the same absolute location
    # when joined with the repository root.
    resolved = REPO_ROOT / rel_str
    assert resolved == abs_path


def test_zc126_manifest_validation_across_moved_roots(tmp_path):
    """Opening run manifest validates properly with repo-relative paths."""
    from python.train.opening_run_manifest import (
        ResumeProvenance,
        build_run_manifest,
        validate_manifest_for_resume,
    )

    prov = ResumeProvenance(
        path=REPO_ROOT / "checkpoints" / "best_opening_model.pt",
        sha256="abc123sha",
    )
    prov_dict = prov.to_dict()
    assert not os.path.isabs(prov_dict["path"])

    data_dir = REPO_ROOT / "data"
    dataset_id = {"primary": {"data_dir": str(data_dir)}}
    manifest_dict = build_run_manifest(
        config={"num_blocks": 6, "num_filters": 64},
        dataset_identity=dataset_id,
        resume_provenance=prov,
        output_dir=REPO_ROOT / "checkpoints",
    )

    assert not os.path.isabs(manifest_dict["output"]["dir"])
    assert not os.path.isabs(manifest_dict["resume_checkpoint"]["path"])

    # Validating against relative or absolute dataset_identity succeeds
    warning = validate_manifest_for_resume(
        manifest_dict,
        manifest_dir=tmp_path,
        dataset_identity={"primary": {"data_dir": to_repo_relative(data_dir)}},
        config={"num_blocks": 6, "num_filters": 64},
        resume_provenance=prov,
    )
    assert warning is None


# =====================================================================
# ZC-127: BrokenPipeError handling in progress.py
# =====================================================================
def test_zc127_progress_broken_pipe():
    """BrokenPipeError on stdout/stderr does not crash emit_report or emit_error."""
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    try:
        with patch("sys.stdout.write", side_effect=BrokenPipeError):
            # Must not raise BrokenPipeError
            emit_report("test report progress line")

        with patch("sys.stderr.write", side_effect=BrokenPipeError):
            # Must not raise BrokenPipeError
            emit_error("test error diagnostic line")
    finally:
        if sys.stdout is not orig_stdout:
            try:
                sys.stdout.close()
            except Exception:
                pass
            sys.stdout = orig_stdout
        if sys.stderr is not orig_stderr:
            try:
                sys.stderr.close()
            except Exception:
                pass
            sys.stderr = orig_stderr


# =====================================================================
# ZC-128: is_file_locked_or_in_use checks companion .lock file
# =====================================================================
def test_zc128_quarantine_checks_companion_lock(tmp_path):
    """is_file_locked_or_in_use returns True if companion .lock file is locked."""
    from python.common.artifacts import artifact_lock

    qm = QuarantineManager(repo_root=tmp_path)
    target = tmp_path / "target.bin"
    target.write_bytes(b"content")

    # Initially unlocked
    assert not qm.is_file_locked_or_in_use(target)

    # Acquire lock on target using artifact_lock (which creates target.bin.lock)
    with artifact_lock(target):
        # Now must detect locked
        assert qm.is_file_locked_or_in_use(target)

    # After releasing, unlocked again
    assert not qm.is_file_locked_or_in_use(target)


# =====================================================================
# ZC-129: sweep_stale_lock_files does not unlink .lock files
# =====================================================================
def test_zc129_sweep_stale_lock_files_preserves_locks(tmp_path):
    """sweep_stale_lock_files sweeps .owner sidecars but leaves .lock intact."""
    resource = tmp_path / "resource.bin"
    resource.write_text("hello")
    lock_file = tmp_path / "resource.bin.lock"
    lock_file.write_text("")
    owner_file = tmp_path / "resource.bin.lock.owner"
    owner_file.write_text('{"pid": 999999, "time": 0}')

    # Stale sweep with min_age_sec=0.0
    swept = sweep_stale_lock_files(resource, min_age_sec=0.0)

    # Lock file must still exist to preserve mutual exclusion
    assert lock_file.exists(), ".lock file was erroneously unlinked!"
    # Owner sidecar should have been cleaned up
    assert not owner_file.exists(), ".lock.owner sidecar was not swept!"


def test_finetune_standalone_main_parses():
    """NEW-BUG (audit 2026-11-28 w4b-2): `python -m python.cli.commands_finetune`
    must not crash with AttributeError. register_parser expects a subparsers
    action; the standalone main() used to pass a bare ArgumentParser."""
    from python.cli import commands_finetune

    with patch.object(sys, "argv", ["finetune"]):
        rc = commands_finetune.main()  # AttributeError before the fix
    assert rc == 1, "no subcommand dispatched -> help + exit code 1"
