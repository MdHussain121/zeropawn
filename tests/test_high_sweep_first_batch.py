"""Ordered first-batch High sweep (221-finding report numbering).

Covers ZC-017, ZC-058, ZC-059, ZC-060, ZC-040, ZC-041 and ZC-071 at their own
loci. The ``ZC-###`` strings in older ``audit-fixes`` comments/tests refer to a
different, superseded audit, so nothing here relies on those citations.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_setup_module():
    spec = importlib.util.spec_from_file_location("zp_setup_under_test", REPO_ROOT / "setup.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


# ── ZC-017: eval openings must not seed the opening dataset ─────────────────


def test_zc017_build_openings_refuses_eval_suite_by_default(tmp_path):
    from python.cli.commands_data import resolve_opening_epd

    eval_epd = tmp_path / "eval_openings_50.epd"
    eval_epd.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")
    train_epd = tmp_path / "train_openings.epd"
    train_epd.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")

    path, error = resolve_opening_epd(str(eval_epd), allow_eval_source=False)
    assert path is None
    assert error and "evaluation suite" in error

    path, error = resolve_opening_epd(str(eval_epd), allow_eval_source=True)
    assert error is None and path == eval_epd

    path, error = resolve_opening_epd(str(train_epd), allow_eval_source=False)
    assert error is None and path == train_epd

    path, error = resolve_opening_epd(None, allow_eval_source=False)
    assert path is None and error is None

    path, error = resolve_opening_epd(str(tmp_path / "missing.epd"), allow_eval_source=False)
    assert path is None and error and "not found" in error


def test_zc017_build_openings_parser_has_no_eval_default():
    from python.cli.main import build_parser

    parser = build_parser()
    # Walk to the data subparser by parsing a representative command.
    ns = parser.parse_args(["data", "build-openings"])
    assert getattr(ns, "epd", None) is None
    assert getattr(ns, "allow_eval_source", False) is False


# ── ZC-040: guardrail measurements must not be labelled GPU on CPU ──────────


def test_zc040_cpu_measurement_requires_explicit_opt_in():
    from scripts.verify_guardrails import measurement_device_gate

    assert measurement_device_gate(cuda_available=True, allow_cpu=False) is None
    assert measurement_device_gate(cuda_available=False, allow_cpu=True) is None
    refusal = measurement_device_gate(cuda_available=False, allow_cpu=False)
    assert refusal is not None
    assert "--allow-cpu" in refusal


# ── ZC-041: parity gates fail closed on missing artifacts ───────────────────


def test_zc041_parity_checks_fail_closed_without_baseline_or_checkpoint(tmp_path, monkeypatch):
    import scripts.verify_parity as vp

    before = tmp_path / "before"
    after = tmp_path / "after"
    before.mkdir()
    after.mkdir()
    monkeypatch.setattr(vp, "BEFORE_DIR", before)
    monkeypatch.setattr(vp, "AFTER_DIR", after)
    monkeypatch.setattr(vp, "REPO_ROOT", tmp_path)

    assert vp.verify_checkpoints()[0] is False
    assert vp.verify_puzzles()[0] is False
    assert vp.verify_selfplay()[0] is False


def test_zc041_missing_locked_checkpoint_fails_even_with_snapshot(tmp_path, monkeypatch):
    import json

    import scripts.verify_parity as vp

    before = tmp_path / "before"
    before.mkdir()
    (before / "checkpoints_info.json").write_text(json.dumps({}), encoding="utf-8")
    after = tmp_path / "after"
    after.mkdir()
    monkeypatch.setattr(vp, "BEFORE_DIR", before)
    monkeypatch.setattr(vp, "AFTER_DIR", after)
    monkeypatch.setattr(vp, "REPO_ROOT", tmp_path)  # no models/ directory

    ok, message = vp.verify_checkpoints()
    assert ok is False
    assert "best_model.pt" in message


# ── ZC-058: wrong-ABI binaries must never be packaged ───────────────────────


def test_zc058_find_native_extension_ignores_wrong_abi_binary(tmp_path, monkeypatch):
    from scripts import build_wheel as bw

    if sys.platform == "win32":
        wrong_abi = tmp_path / "zeropawn_cpp.cp37-win_amd64.pyd"
    else:
        wrong_abi = tmp_path / "zeropawn_cpp.cp37-x86_64-linux-gnu.so"
    wrong_abi.write_bytes(b"not a real extension")
    monkeypatch.setattr(bw, "NATIVE_SEARCH_DIRS", [tmp_path])

    assert bw.find_native_extension() is None


def test_zc058_untagged_binary_is_still_accepted(tmp_path, monkeypatch):
    from scripts import build_wheel as bw

    untagged = tmp_path / f"zeropawn_cpp{bw.EXT_SUFFIX}"
    untagged.write_bytes(b"not a real extension")
    monkeypatch.setattr(bw, "NATIVE_SEARCH_DIRS", [tmp_path])

    found = bw.find_native_extension()
    assert found is not None
    assert found[0] == untagged


# ── ZC-059: freshly built binaries outrank staged snapshots ─────────────────


def test_zc059_prebuilt_search_prefers_build_output_over_staged_copy(tmp_path, monkeypatch):
    setup_mod = _load_setup_module()

    build_dir = tmp_path / "build" / "cpp"
    staged_dir = tmp_path / "python" / "_native"
    build_dir.mkdir(parents=True)
    staged_dir.mkdir(parents=True)
    fresh = build_dir / f"zeropawn_cpp{setup_mod.EXT_SUFFIX}"
    stale = staged_dir / f"zeropawn_cpp{setup_mod.EXT_SUFFIX}"
    fresh.write_bytes(b"fresh")
    stale.write_bytes(b"stale")

    monkeypatch.setattr(setup_mod, "NATIVE_SEARCH_DIRS", [build_dir, staged_dir])
    cmd = setup_mod.CMakeBuild.__new__(setup_mod.CMakeBuild)
    ext = types.SimpleNamespace(name="zeropawn_cpp")

    found = cmd._find_prebuilt(ext)
    assert found is not None
    assert found[0] == fresh


# ── ZC-060: sdist carries the native build, pybind11 resolves locally ──────


def test_zc059_wheel_package_data_does_not_reship_the_extension():
    """ZC-059: build_ext installs the extension; package-data must not repeat it."""
    import tomllib

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    packaged = data["tool"]["setuptools"]["package-data"]["python"]
    assert not any(
        pattern.endswith(ext) for pattern in packaged for ext in (".pyd", ".so", ".dylib")
    ), f"native extension shipped twice via package-data: {packaged}"
    assert "_native/*.dll" in packaged


def test_zc060_manifest_includes_native_sources():
    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "include CMakeLists.txt" in manifest
    assert "recursive-include cpp" in manifest
    assert "recursive-include python" in manifest


def test_zc060_cmake_resolves_local_pybind11_before_fetchcontent():
    text = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    local_pos = text.find("find_package(pybind11 CONFIG QUIET)")
    fetch_pos = text.find("FetchContent_Declare")
    assert local_pos != -1, "local pybind11 discovery is missing"
    assert fetch_pos != -1, "FetchContent fallback expected"
    assert local_pos < fetch_pos, "local pybind11 must be resolved before any network fetch"


# ── ZC-071: syzygy rows with no tablebase outcome stay masked ───────────────


def test_zc071_syzygy_unavailable_outcome_stays_masked():
    from python.data.stockfish_eval import blend_targets

    sf_wdl = (0.7, 0.2, 0.1)
    target = blend_targets(sf_wdl, 255, is_syzygy=True)
    assert np.array_equal(np.asarray(target), np.zeros(3, dtype=np.float32))
    # The shallow Stockfish blend must not leak into a tablebase-backed row.
    shallow = blend_targets(sf_wdl, 255, is_syzygy=False)
    assert not np.array_equal(np.asarray(target), np.asarray(shallow))


def test_zc071_syzygy_mapped_outcomes_are_exact():
    from python.data.stockfish_eval import blend_targets

    assert np.array_equal(blend_targets((0.2, 0.3, 0.5), 0, is_syzygy=True), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    assert np.array_equal(blend_targets((0.2, 0.3, 0.5), 1, is_syzygy=True), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    assert np.array_equal(blend_targets((0.2, 0.3, 0.5), 4, is_syzygy=True), np.array([0.0, 0.0, 1.0], dtype=np.float32))
