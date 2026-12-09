"""Regression tests for WP7 Wave 2A findings."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_s24_f12_manifest_does_not_include_native_extensions():
    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    python_lines = [
        line.strip()
        for line in manifest.splitlines()
        if line.strip().startswith("recursive-include python")
    ]
    assert python_lines, "MANIFEST.in must include python sources"
    for line in python_lines:
        for ext in ("*.pyd", "*.so", "*.dylib"):
            assert ext not in line, f"MANIFEST.in must not ship {ext} via {line}"


def test_s24_f13_stage_data_files_refreshes_same_length_newer_dst(tmp_path):
    import setup as setup_mod

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_file = src_dir / "presets.json"
    src_file.write_text('{"a": 1}', encoding="utf-8")

    data_dir = tmp_path / "python" / "_data"
    data_dir.mkdir(parents=True)
    dst_file = data_dir / "presets.json"
    dst_file.write_text('{"a": 2}', encoding="utf-8")

    # Make dst newer than src with identical byte length: old size/mtime check
    # would skip copying, leaving stale data.
    src_mtime = src_file.stat().st_mtime
    os.utime(dst_file, (src_mtime + 60, src_mtime + 60))

    with (
        patch.object(setup_mod, "REPO_ROOT", tmp_path),
        patch.object(setup_mod, "DATA_SOURCES", [(src_file, "presets.json")]),
    ):
        setup_mod.stage_data_files()

    assert dst_file.read_text(encoding="utf-8") == '{"a": 1}'
