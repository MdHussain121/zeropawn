"""Verification tests for Work Package WP-H17-PKG-DOCS (ZC-155 through ZC-164)."""

import importlib.util
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_zc155_cmake_legacy_options_mapping():
    """ZC-155: Verify CMakeLists.txt checks CHESSRL_* flags before option(ZEROPAWN_*)."""
    cmake_text = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    legacy_pos = cmake_text.find("if(DEFINED CHESSRL_BUILD_TESTS)")
    option_pos = cmake_text.find("option(ZEROPAWN_BUILD_TESTS")
    assert legacy_pos != -1, "CHESSRL_BUILD_TESTS check not found in CMakeLists.txt"
    assert option_pos != -1, "ZEROPAWN_BUILD_TESTS option not found in CMakeLists.txt"
    assert legacy_pos < option_pos, (
        f"Legacy flag check (pos {legacy_pos}) must occur before option() (pos {option_pos})"
    )


def test_zc156_presets_in_search_paths():
    """ZC-156: Verify CMakePresets build directories exist in build_wheel and python/__init__."""
    init_text = (REPO_ROOT / "python" / "__init__.py").read_text(encoding="utf-8")
    assert "cmake-default" in init_text
    assert "cmake-windows-mingw" in init_text

    wheel_text = (REPO_ROOT / "scripts" / "build_wheel.py").read_text(encoding="utf-8")
    assert "cmake-default" in wheel_text
    assert "cmake-windows-mingw" in wheel_text

    from scripts.build_wheel import NATIVE_SEARCH_DIRS
    dir_names = [d.name for d in NATIVE_SEARCH_DIRS]
    assert "cpp" in dir_names
    preset_paths = [str(d) for d in NATIVE_SEARCH_DIRS if "cmake-default" in str(d)]
    assert len(preset_paths) >= 1


def test_zc157_packaging_dynamic_ext_and_dll_guard():
    """ZC-157: Verify build_wheel.py uses EXT_SUFFIX, ABI tag matching, and OS DLL guard."""
    from scripts.build_wheel import EXT_SUFFIX, ABI_TAG, find_native_extension, NATIVE_RUNTIME_DLLS

    expected_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if sys.platform == "win32" else ".so")
    assert EXT_SUFFIX == expected_suffix
    assert ABI_TAG == f"cp{sys.version_info.major}{sys.version_info.minor}"

    if sys.platform != "win32":
        assert len(NATIVE_RUNTIME_DLLS) == 0, "Windows DLLs should not be staged on non-Windows"

    found = find_native_extension()
    assert found is not None, "find_native_extension should locate built extension"
    ext_file, sdir = found
    assert ext_file.is_file()
    assert ext_file.name.startswith("zeropawn_cpp")


def test_zc158_setup_py_has_build_ext_and_cmake_extension():
    """ZC-158: Verify setup.py defines CMakeExtension and CMakeBuild command."""
    setup_text = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
    assert "CMakeExtension" in setup_text
    assert "CMakeBuild" in setup_text
    assert "ext_modules" in setup_text
    assert "stage_data_files" in setup_text


def test_zc159_chessrl_cpp_fallback_registers_sys_modules():
    """ZC-159: Verify python/chessrl_cpp.py registers loaded module in sys.modules."""
    cpp_text = (REPO_ROOT / "python" / "chessrl_cpp.py").read_text(encoding="utf-8")
    # The fallback registers both the discovered name and the legacy alias,
    # and (ZC-092) only after exec_module succeeded.
    assert "sys.modules[mod_name] = module" in cpp_text
    assert 'sys.modules["chessrl_cpp"] = module' in cpp_text


def test_zc160_model_io_contract_ep_validity():
    """ZC-160: Verify docs/model_io_contract.md reflects isEpSquareValid and no phantom EP."""
    doc_text = (REPO_ROOT / "docs" / "model_io_contract.md").read_text(encoding="utf-8")
    assert "phantom EP" not in doc_text
    assert "isEpSquareValid" in doc_text
    assert "makeMove<true>" in doc_text


def test_zc161_ml_training_audit_report_planes_and_files():
    """ZC-161: Verify audit report documents accurate planes and C++ encoder.

    The source report is an external audit input, not a repository artifact:
    ``audit-reports/`` is gitignored (``.gitignore``) and has never been
    tracked, so a fresh checkout cannot contain it and no build step
    regenerates it. When it is absent the documented wording cannot be
    checked, so the probe skips honestly instead of failing on missing
    external input; with the report present locally every assertion runs.
    """
    report_path = (
        REPO_ROOT / "audit-reports" / "ZERO_PAWN_COMPLETE_ML_TRAINING_PIPELINE_AUDIT_REPORT.md"
    )
    if not report_path.is_file():
        pytest.skip(
            "external audit input missing: audit-reports/ is gitignored and untracked, "
            f"so {report_path.name} is not part of this checkout"
        )
    report_text = report_path.read_text(encoding="utf-8")
    assert "python/data/encoder.py" not in report_text
    assert "Side to move (all 1s" not in report_text
    assert "cpp/src/encoder.cpp" in report_text
    assert "Halfmove clock / 100.0" in report_text
    assert "One-fold repetition flag" in report_text


def test_zc162_readme_download_allow_superseded():
    """ZC-162: Verify README.md documents --allow-superseded for models download."""
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "zeropawn models download --model finetuned --allow-superseded" in readme_text
    assert "zeropawn models download --model scaled --allow-superseded" in readme_text
    assert "(Strongest, recommended for play)" not in readme_text


def test_zc163_github_actions_no_v7():
    """ZC-163: Verify .github/workflows/ci.yml uses valid action versions (no @v7)."""
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "@v7" not in ci_text
    assert "actions/checkout@v4" in ci_text
    assert "actions/setup-python@v5" in ci_text


def test_zc164_gitignore_does_not_ignore_docs():
    """ZC-164: Verify .gitignore does not ignore the docs/ directory."""
    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    lines = [line.strip() for line in gitignore_text.splitlines()]
    assert "/docs/" not in lines
    assert "docs/" not in lines
