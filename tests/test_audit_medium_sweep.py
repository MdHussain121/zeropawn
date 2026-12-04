"""Medium-severity audit sweep, batch 1 (ZeroPawn 220-finding report).

Covers findings verified against the code during the Medium/Low sweep.
"""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest


def _fake_spec_factory(fail_marker: str):
    def fake_spec(name: str, path: str):
        loader = types.SimpleNamespace()

        def exec_module(module):
            if fail_marker in path:
                raise ImportError("DLL load failed: wrong ABI")
            module.loaded_from = path

        loader.exec_module = exec_module
        return types.SimpleNamespace(name=name, loader=loader, origin=path)

    return fake_spec


def test_zc092_broken_candidate_does_not_abort_or_poison_sys_modules(tmp_path, monkeypatch):
    """ZC-092: an ABI-mismatched binary must be skipped, not fatal, and must
    not leave a half-initialised module cached in ``sys.modules``."""
    import python.chessrl_cpp as shim

    bad = tmp_path / "zeropawn_cpp_bad.pyd"
    good = tmp_path / "zeropawn_cpp_good.pyd"
    bad.write_text("not a real extension", encoding="utf-8")
    good.write_text("not a real extension", encoding="utf-8")

    monkeypatch.delitem(sys.modules, "zeropawn_cpp", raising=False)
    monkeypatch.delitem(sys.modules, "chessrl_cpp", raising=False)
    monkeypatch.setattr(importlib.util, "spec_from_file_location", _fake_spec_factory("_bad"))
    monkeypatch.setattr(
        importlib.util,
        "module_from_spec",
        lambda spec: types.SimpleNamespace(__name__=spec.name),
    )

    loaded = shim._load_native_impl([tmp_path])

    assert loaded.loaded_from == str(good)
    assert sys.modules["zeropawn_cpp"] is loaded
    assert sys.modules["chessrl_cpp"] is loaded


def test_zc092_all_candidates_broken_raises_import_error_without_cache_pollution(
    tmp_path, monkeypatch
):
    import python.chessrl_cpp as shim

    bad = tmp_path / "zeropawn_cpp_bad.pyd"
    bad.write_text("not a real extension", encoding="utf-8")

    monkeypatch.delitem(sys.modules, "zeropawn_cpp", raising=False)
    monkeypatch.delitem(sys.modules, "chessrl_cpp", raising=False)
    monkeypatch.setattr(importlib.util, "spec_from_file_location", _fake_spec_factory("_bad"))
    monkeypatch.setattr(
        importlib.util,
        "module_from_spec",
        lambda spec: types.SimpleNamespace(__name__=spec.name),
    )

    with pytest.raises(ImportError) as excinfo:
        shim._load_native_impl([tmp_path])

    assert "bad.pyd" in str(excinfo.value)
    assert "zeropawn_cpp" not in sys.modules
    assert "chessrl_cpp" not in sys.modules


def test_zc111_uci_mode_detected_behind_global_options():
    """ZC-111: ``zeropawn --config x.json uci`` must still enter protocol mode."""
    from python.cli.main import _invoked_uci

    assert _invoked_uci(["uci"])
    assert _invoked_uci(["--config", "x.json", "uci"])
    assert _invoked_uci(["--config=x.json", "uci"])
    assert _invoked_uci(["--preset", "fast", "--non-interactive", "uci"])
    assert _invoked_uci(["--print-resolved", "uci"])
    assert not _invoked_uci(["config", "resolved"])
    assert not _invoked_uci(["--config", "uci", "status"])
    assert not _invoked_uci([])


def test_zc092_candidate_enumeration_covers_platform_suffixes(tmp_path):
    import python.chessrl_cpp as shim

    (tmp_path / "zeropawn_cpp.cp312-win_amd64.pyd").write_text("x", encoding="utf-8")
    (tmp_path / "zeropawn_cpp.so").write_text("x", encoding="utf-8")
    names = {p.name for p in shim._candidate_paths([tmp_path])}
    assert "zeropawn_cpp.so" in names
    assert "zeropawn_cpp.cp312-win_amd64.pyd" in names
