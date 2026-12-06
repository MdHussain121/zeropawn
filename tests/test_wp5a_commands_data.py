"""Regression tests for WP5a / S05-F02, S05-F03, S05-F04 in
python/cli/commands_data.py.

- S05-F02: `data inspect` crashed with ValueError/TypeError when
  metadata.json lacked `num_samples` or held null.
- S05-F03: the zip auto-extraction fallback left a truncated
  data/filtered_2200.pgn behind on a mid-copy failure (that file is the
  auto-discovery default input, so a corrupt PGN silently became the next
  run's pipeline input); a successful extraction now stages + atomically
  replaces.
- S05-F04: an explicitly user-supplied missing --input/--pgn path was
  silently substituted by auto-discovered unrelated files; explicit paths
  must fail closed (auto-discovery stays available for parser defaults).
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pytest

from python.cli import commands_data


# ── helpers ────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(commands_data, "REPO_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _filter_args(input_path: str) -> argparse.Namespace:
    return argparse.Namespace(
        input=input_path,
        output="data/out.pgn",
        max_kept=10,
        min_elo=2200,
        min_tc=180,
        min_plies=2,
        log_interval=1,
    )


def _inspect_args(d: Path) -> argparse.Namespace:
    return argparse.Namespace(dir_flag=str(d), dataset_dir=None)


def _make_acquisition_zip(repo: Path) -> Path:
    zdir = repo / "tmp" / "source_acquisition" / "master_games"
    zdir.mkdir(parents=True, exist_ok=True)
    zpath = zdir / "games.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("filtered.pgn", '[Event "g"]\n\n1. e4 e5 *\n' * 100)
    return zpath


# ── S05-F02 ────────────────────────────────────────────────────────────────


def test_inspect_missing_num_samples_does_not_crash(fake_repo):
    d = fake_repo / "ds"
    (d / "train").mkdir(parents=True)
    (d / "train" / "metadata.json").write_text(json.dumps({"kind": "games"}), encoding="utf-8")
    rc = commands_data.run_data_inspect(_inspect_args(d))
    assert rc == 0, "metadata.json without num_samples must not crash data inspect"


def test_inspect_null_num_samples_does_not_crash(fake_repo):
    d = fake_repo / "ds"
    (d / "train").mkdir(parents=True)
    (d / "train" / "metadata.json").write_text(
        json.dumps({"num_samples": None, "kind": "games"}), encoding="utf-8"
    )
    rc = commands_data.run_data_inspect(_inspect_args(d))
    assert rc == 0, "metadata.json with null num_samples must not crash data inspect"


def test_inspect_integer_num_samples_is_formatted(fake_repo, capsys):
    d = fake_repo / "ds"
    (d / "train").mkdir(parents=True)
    (d / "train" / "metadata.json").write_text(json.dumps({"num_samples": 1234}), encoding="utf-8")
    rc = commands_data.run_data_inspect(_inspect_args(d))
    assert rc == 0
    assert "1,234" in capsys.readouterr().out


# ── S05-F03 ────────────────────────────────────────────────────────────────


def test_zip_extraction_failure_leaves_no_partial_input(fake_repo, monkeypatch):
    _make_acquisition_zip(fake_repo)

    def boom(src, dst):
        dst.write(b"partial-bytes")
        raise OSError("disk full")

    monkeypatch.setattr("shutil.copyfileobj", boom)
    rc = commands_data.run_filter(_filter_args("data/filtered_2200.pgn"))
    assert rc == 1  # input still missing -> fail-closed panel
    data_dir = fake_repo / "data"
    leftovers = [p for p in data_dir.iterdir()] if data_dir.is_dir() else []
    assert leftovers == [], (
        f"a failed zip extraction must not leave a truncated/partial PGN behind: {leftovers}"
    )


def test_zip_extraction_success_is_atomic_and_used(fake_repo, monkeypatch):
    _make_acquisition_zip(fake_repo)
    calls = []

    def fake_execute(**kw):
        calls.append(kw)
        return 0

    monkeypatch.setattr(commands_data, "execute_script_with_monitoring", fake_execute)
    rc = commands_data.run_filter(_filter_args("data/filtered_2200.pgn"))
    assert rc == 0
    target = fake_repo / "data" / "filtered_2200.pgn"
    assert target.is_file()
    assert target.read_text(encoding="utf-8").count('1. e4 e5 *') == 100, (
        "the extracted PGN must be complete, not truncated"
    )
    assert calls, "the extracted archive member must become the filter input"
    assert calls[0]["args"][1] == str(target)
    leftovers = [
        p
        for p in (fake_repo / "data").iterdir()
        if p.name.endswith(".part") or p.name.endswith(".tmp")
    ]
    assert leftovers == [], "no staging file may survive a successful extraction"


# ── S05-F04 ────────────────────────────────────────────────────────────────


def test_filter_explicit_missing_input_fails_closed(fake_repo, monkeypatch):
    (fake_repo / "data").mkdir(parents=True)
    (fake_repo / "data" / "decoy.pgn").write_text("decoy games", encoding="utf-8")
    calls = []

    def fake_execute(**kw):
        calls.append(kw)
        return 0

    monkeypatch.setattr(commands_data, "execute_script_with_monitoring", fake_execute)
    rc = commands_data.run_filter(_filter_args("data/filteerd.pgn"))
    assert rc == 1, "an explicitly supplied missing --input must fail closed"
    assert not calls, "auto-discovery must not substitute an arbitrary file for an explicit path"


def test_filter_default_missing_input_still_autodiscovers(fake_repo, monkeypatch):
    (fake_repo / "data").mkdir(parents=True)
    (fake_repo / "data" / "decoy.pgn").write_text("decoy games", encoding="utf-8")
    calls = []

    def fake_execute(**kw):
        calls.append(kw)
        return 0

    monkeypatch.setattr(commands_data, "execute_script_with_monitoring", fake_execute)
    default_input = commands_data._DEFAULT_FILTER_INPUT
    rc = commands_data.run_filter(_filter_args(default_input))
    assert rc == 0
    assert calls and calls[0]["args"][1].endswith("decoy.pgn"), (
        "auto-discovery must remain available for the parser-default input"
    )


def test_build_dataset_explicit_missing_pgn_fails_closed(fake_repo, monkeypatch):
    (fake_repo / "data").mkdir(parents=True)
    (fake_repo / "data" / "decoy.pgn").write_text("decoy games", encoding="utf-8")
    calls = []

    def fake_execute(**kw):
        calls.append(kw)
        return 0

    monkeypatch.setattr(commands_data, "execute_script_with_monitoring", fake_execute)
    args = argparse.Namespace(pgn="data/typo_filteerd.pgn", output_dir="data/ds_new", max_games=10)
    rc = commands_data.run_build_dataset(args)
    assert rc == 1, "an explicitly supplied missing --pgn must fail closed"
    assert not calls, "auto-discovery must not build from an unrelated file for an explicit path"
