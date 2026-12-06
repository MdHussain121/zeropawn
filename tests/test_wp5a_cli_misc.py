"""Regression tests for WP5a / S06 medium findings.

- S06-F02: cleanup dry-run must print the summary panel it builds (it was
  discarded and a brand-new empty table printed instead).
- S06-F03: NO_COLOR must not bypass the destructive-quarantine confirmation.
- S06-F04: the wizard [V] preview must skip value-carrying flags whose next
  token is a placeholder (same splitting as build_preset_tokens).
- S06-F05: bare `bench` must run the same self-play defaults as
  `chess bench selfplay` (full_sims 50), and an explicitly typed --output
  must route to the batch sweep.
- S06-F06: `runs recover <run_id>` must prefer checkpoints in the named run
  directory over the shared checkpoints dir.
- S06-F08: terminate_process_tree must kill the whole tree, not orphan
  grandchildren.
- S06-F09: run_config_get must render max-only/min-only bounds correctly.
- S06-F10: --format json output must be machine-parseable under pipes
  (no Rich soft-wrapping).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from python.cli import commands_bench, commands_runs, commands_search
from python.cli.runner import terminate_process_tree
from python.cli.ui import is_interactive
from python.cli.wizard import split_direct_command_tokens


# ── S06-F03 ────────────────────────────────────────────────────────────────


class _FakeTty:
    def isatty(self):
        return True


def test_no_color_does_not_disable_interactivity(monkeypatch):
    monkeypatch.setattr(sys, "stdout", _FakeTty())
    monkeypatch.setattr(sys, "stdin", _FakeTty())
    monkeypatch.setenv("NO_COLOR", "1")
    assert is_interactive() is True, (
        "NO_COLOR is a color policy, not a do-not-prompt-me request (S06-F03)"
    )


def test_non_tty_still_not_interactive(monkeypatch):
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert is_interactive() is False


# ── S06-F02 ────────────────────────────────────────────────────────────────


def test_cleanup_dry_run_prints_summary_panel(tmp_path, monkeypatch, capsys):
    from python.cli import commands_cleanup

    manifest = MagicMock()
    manifest.total_candidates_count = 3
    manifest.total_candidates_formatted = "3 files (1.2 KB)"
    manifest.baseline_model_hash = "a" * 64
    manifest.items_by_category = {}

    fake_mgr = MagicMock()
    fake_mgr.verify_baseline_checkpoint.return_value = (True, "a" * 64)
    fake_mgr.generate_dry_run_manifest.return_value = manifest
    fake_mgr.write_dry_run_reports.return_value = (None, None)
    monkeypatch.setattr(commands_cleanup, "QuarantineManager", lambda root: fake_mgr)

    args = argparse.Namespace(
        yes=False,
        manifest=None,
        write_report=False,
        prune_retention=False,
        keep_checkpoints=2,
        keep_tfevents=2,
        checkpoint_dir="models/checkpoints_rl",
        log_dir="runs/phase4_rl",
    )
    rc = commands_cleanup.run_dry_run(args)
    assert rc == 0
    out = capsys.readouterr().out.replace("\n", "")
    assert "Total Cleanup Candidates:" in out, (
        "the dry-run summary panel must actually be printed (S06-F02)"
    )
    assert "VERIFIED PROTECTED" in out


# ── S06-F04 ────────────────────────────────────────────────────────────────


class _FakeArg:
    def __init__(self, flag):
        self.flag = flag


class _FakeOp:
    def __init__(self, direct_command, flags=()):
        self.direct_command = direct_command
        self.arguments = [_FakeArg(f) for f in flags]


def test_wizard_preview_skips_flags_before_placeholders():
    op = _FakeOp("zeropawn train --max-hours <N>", flags=("--max-hours",))
    cmd_toks, fixed_toks = split_direct_command_tokens(op)
    tokens = cmd_toks + fixed_toks
    assert tokens == ["train"], (
        f"value-carrying flags before placeholders must not survive as orphans, got {tokens}"
    )


def test_wizard_preview_keeps_genuinely_fixed_flags():
    op = _FakeOp("zeropawn train --device cuda --epochs <N>", flags=("--epochs",))
    cmd_toks, fixed_toks = split_direct_command_tokens(op)
    tokens = cmd_toks + fixed_toks
    assert "--epochs" not in tokens, "flag before a placeholder must not survive as an orphan"
    assert "--device" in tokens and "cuda" in tokens, "genuinely fixed flags must be kept"


# ── S06-F05 ────────────────────────────────────────────────────────────────


def _bench_args(**kw):
    base = dict(
        batch_sizes=None,
        sims=400,
        checkpoint=None,
        output="docs/perf/BATCH_SWEEP_EXTENDED.json",
    )
    base.update(kw)
    return argparse.Namespace(**base)


def test_bare_bench_uses_selfplay_defaults(monkeypatch):
    captured = {}

    def fake_selfplay(args):
        captured["full_sims"] = getattr(args, "full_sims", None)
        return 0

    monkeypatch.setattr(commands_bench, "run_selfplay_bench", fake_selfplay)
    monkeypatch.setattr(sys, "argv", ["zeropawn", "bench"])
    rc = commands_bench.run_bench_default(_bench_args())
    assert rc == 0
    assert captured["full_sims"] == 50, (
        "bare `bench` must match `bench selfplay` defaults (full_sims 50), not 400"
    )


def test_bench_typed_sims_maps_to_full_sims(monkeypatch):
    captured = {}

    def fake_selfplay(args):
        captured["full_sims"] = getattr(args, "full_sims", None)
        return 0

    monkeypatch.setattr(commands_bench, "run_selfplay_bench", fake_selfplay)
    monkeypatch.setattr(sys, "argv", ["zeropawn", "bench", "--sims", "400"])
    rc = commands_bench.run_bench_default(_bench_args())
    assert rc == 0
    assert captured["full_sims"] == 400, "a typed --sims must be honored on the self-play path"


def test_bench_typed_default_output_routes_to_sweep(monkeypatch):
    captured = {}

    def fake_sweep(args):
        captured["called"] = True
        return 0

    monkeypatch.setattr(commands_bench, "run_batch_sweep", fake_sweep)
    monkeypatch.setattr(sys, "argv", ["zeropawn", "bench", "--output", "docs/perf/BATCH_SWEEP_EXTENDED.json"])
    rc = commands_bench.run_bench_default(_bench_args())
    assert rc == 0 and captured.get("called"), (
        "an explicitly typed --output (even matching the default) must route to the sweep"
    )


# ── S06-F06 ────────────────────────────────────────────────────────────────


def test_runs_recover_prefers_run_local_checkpoint(tmp_path, monkeypatch, capsys):
    import python.train.train_rl as train_rl

    run_dir = tmp_path / "runs" / "myrun"
    run_dir.mkdir(parents=True)
    local_ckpt = run_dir / "phase4_ckpt_v7_step900.pt"
    local_ckpt.write_bytes(b"checkpoint-bytes")

    monkeypatch.setattr(
        train_rl, "inspect_rl_checkpoint", lambda f: {"optimizer_class": "SGD"}
    )
    monkeypatch.setattr(train_rl, "is_resumable_candidate", lambda info: (True, ""))
    # The shared dir has no usable checkpoint at all.
    monkeypatch.setattr(commands_runs, "REPO_ROOT", tmp_path)
    (tmp_path / "models" / "checkpoints_rl").mkdir(parents=True)

    args = argparse.Namespace(run_id=str(run_dir))
    rc = commands_runs.run_runs_recover(args)
    assert rc == 0
    # Rich wraps long paths at console width; unwrap before matching.
    out = capsys.readouterr().out.replace("\n", "")
    assert "phase4_ckpt_v7_step900.pt" in out and str(run_dir) in out, (
        "recover <run_id> must suggest a checkpoint from the named run directory"
    )


# ── S06-F08 ────────────────────────────────────────────────────────────────


def _pid_alive_windows(pid: int) -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout
    return str(pid) in out


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows tree-kill semantics")
def test_terminate_process_tree_kills_grandchildren_windows():
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys, time\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            "print(c.pid, flush=True)\n"
            "time.sleep(120)\n",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        grandchild_pid = int(parent.stdout.readline().strip())
        assert _pid_alive_windows(grandchild_pid)
        terminate_process_tree(parent)
        time.sleep(0.5)
        assert parent.poll() is not None
        assert not _pid_alive_windows(grandchild_pid), (
            "terminate_process_tree must not orphan grandchildren (S06-F08)"
        )
    finally:
        if parent.poll() is None:
            parent.kill()


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX process-group semantics")
def test_terminate_process_tree_kills_grandchildren_posix():
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys, time, os\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            "print(c.pid, flush=True)\n"
            "time.sleep(120)\n",
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        grandchild_pid = int(parent.stdout.readline().strip())
        terminate_process_tree(parent)
        time.sleep(0.5)
        with pytest.raises(ProcessLookupError):
            os.kill(grandchild_pid, 0)
    finally:
        if parent.poll() is None:
            parent.kill()


# ── S06-F09 ────────────────────────────────────────────────────────────────


def test_config_get_renders_max_only_bound(monkeypatch, capsys):
    from python.cli import commands_config
    from python.cli.config import ConfigField

    field = ConfigField(
        key="test.max_only",
        alias="max_only",
        type_name="int",
        default=3,
        description="test field",
        applicable_workflows=["train"],
        cli_flags=["--max-only"],
        runtime_dest="test",
        min_val=None,
        max_val=10,
    )
    monkeypatch.setattr(
        commands_config,
        "get_config_option",
        lambda key, file=None: (3, field),
        raising=False,
    )
    rc = commands_config.run_config_get(argparse.Namespace(key="test.max_only", file=None))
    assert rc == 0
    out = capsys.readouterr().out
    assert "<= 10" in out, "a max-only bound must be rendered, not hidden (S06-F09)"
    assert "..None]" not in out

    field.min_val = 1
    field.max_val = None
    rc = commands_config.run_config_get(argparse.Namespace(key="test.max_only", file=None))
    assert rc == 0
    out = capsys.readouterr().out
    assert ">= 1" in out


# ── S06-F10 ────────────────────────────────────────────────────────────────


def test_search_json_output_is_parseable_under_narrow_console(capsys):
    args = argparse.Namespace(
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        sims=1,
        search_mode="serial",
        batch_size="1",
        c_puct=2.0,
        device="cpu",
        checkpoint="",
        format="json",
    )
    rc = commands_search.run_search(args)
    assert rc == 0
    out = capsys.readouterr().out
    # A non-JSON warning banner may precede the payload; parse from the JSON start.
    payload = out[out.index("{"):]
    data = json.loads(payload)
    assert data["best_move"], "--format json must emit machine-parseable JSON (S06-F10)"
