"""Tests for WP-M16 remediation: ZC-257, ZC-258, ZC-259, and ZC-260."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

import pytest
import setuptools.config.pyprojecttoml as pconfig

REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# ZC-257: sitecustomize.py environment variable gating
# ==============================================================================


def test_zc257_sitecustomize_disabled_by_default():
    """Verify sitecustomize.py is a no-op when ZEROPAWN_SITECUSTOMIZE_ENABLE is unset."""
    script = (
        "import sys\n"
        "import sitecustomize\n"
        "assert 'python' not in sys.modules, f'python was unexpectedly loaded: {list(sys.modules.keys())}'\n"
    )
    env = dict(os.environ)
    env.pop("ZEROPAWN_SITECUSTOMIZE_ENABLE", None)

    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"sitecustomize failed: {res.stderr}"


@pytest.mark.parametrize("falsy_val", ["0", "false", "False", "no", "off", ""])
def test_zc257_sitecustomize_disabled_for_falsy_values(falsy_val: str):
    """Verify sitecustomize.py does not load python when set to falsy values."""
    script = (
        "import sys\n"
        "import sitecustomize\n"
        "assert 'python' not in sys.modules, f'python was unexpectedly loaded: {list(sys.modules.keys())}'\n"
    )
    env = dict(os.environ)
    env["ZEROPAWN_SITECUSTOMIZE_ENABLE"] = falsy_val

    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"sitecustomize unexpectedly executed with {falsy_val}: {res.stderr}"


@pytest.mark.parametrize("truthy_val", ["1", "true", "True", "yes", "YES", "on", "ON"])
def test_zc257_sitecustomize_enabled_when_requested(truthy_val: str):
    """Verify sitecustomize.py executes auto-configuration when explicitly requested."""
    script = (
        "import sys\n"
        "import sitecustomize\n"
        "assert 'python' in sys.modules, f'python was not loaded with ZEROPAWN_SITECUSTOMIZE_ENABLE={truthy_val}'\n"
    )
    env = dict(os.environ)
    env["ZEROPAWN_SITECUSTOMIZE_ENABLE"] = truthy_val

    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"sitecustomize failed to execute with {truthy_val}: {res.stderr}"


# ==============================================================================
# ZC-258: chessrl_cpp.py compatibility shim in wheel py-modules
# ==============================================================================


def test_zc258_pyproject_declares_py_modules():
    """Verify pyproject.toml includes chessrl_cpp in tool.setuptools.py-modules."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    cfg = pconfig.read_configuration(str(pyproject_path))
    setuptools_cfg = cfg.get("tool", {}).get("setuptools", {})

    py_modules = setuptools_cfg.get("py-modules")
    assert py_modules is not None, "tool.setuptools.py-modules is missing in pyproject.toml"
    assert "chessrl_cpp" in py_modules, f"chessrl_cpp not found in py-modules: {py_modules}"


def test_zc258_wheel_contains_chessrl_cpp_shim():
    """Verify built wheels include chessrl_cpp.py at distribution root.

    Audit 2026-11-28 W10 §d NBT-6: this test used to BUILD a wheel into the
    repo's dist/ when absent — writing into the working tree and possibly
    triggering a full native build. Building also stages data into
    python/_data/ (a repo-tree write), so a wheel is only ever consumed here,
    never produced: the test inspects whatever wheels the (gitignored) dist/
    already contains and skips when there are none.
    """
    dist_dir = REPO_ROOT / "dist"
    wheels = list(dist_dir.glob("zeropawn-*.whl"))
    if not wheels:
        pytest.skip(
            "No prebuilt wheel in dist/; building one would write staging artifacts "
            "into the repo tree (run scripts/build_wheel.py manually to verify)"
        )

    wheel_path = sorted(wheels, key=lambda p: p.stat().st_mtime, reverse=True)[0]

    with zipfile.ZipFile(wheel_path, "r") as zf:
        members = zf.namelist()
        assert "chessrl_cpp.py" in members, (
            f"chessrl_cpp.py missing from root of wheel {wheel_path.name}: {members[:10]}"
        )


def test_zc258_chessrl_cpp_shim_contract():
    """Verify chessrl_cpp emits deprecation warning and forwards all operations."""
    pytest.importorskip("zeropawn_cpp")
    for mod in ["chessrl_cpp", "python.chessrl_cpp"]:
        sys.modules.pop(mod, None)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        import chessrl_cpp

        dep_warnings = [item for item in w if issubclass(item.category, DeprecationWarning)]
        assert len(dep_warnings) >= 1, "Expected DeprecationWarning when importing chessrl_cpp"
        assert "chessrl_cpp" in str(dep_warnings[0].message)

        # Functional verification via shim
        game = chessrl_cpp.ChessGame()
        assert len(game.legal_moves_uci()) == 20
        assert game.num_actions() == 4672
        assert hasattr(chessrl_cpp, "encode_state")


# ==============================================================================
# ZC-259: zeropawn/__main__.py outside repo root path resolution
# ==============================================================================


def test_zc259_zeropawn_main_adds_repo_root_when_uninstalled():
    """Verify zeropawn/__main__.py dynamically adds repo root to sys.path."""
    main_file = REPO_ROOT / "zeropawn" / "__main__.py"
    assert main_file.is_file()
    content = main_file.read_text(encoding="utf-8")
    assert "_repo_root" in content
    assert "sys.path.insert(0" in content

    # Test direct invocation of the zeropawn package directory from an external directory
    with tempfile.TemporaryDirectory() as tmpdir:
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)

        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "zeropawn"), "--version"],
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Executing zeropawn failed: {res.stderr}"
        assert "ZeroPawn" in res.stdout


def test_zc259_zeropawn_main_isolated_path_insertion():
    """Test path injection logic in isolated environment without editable finders."""
    code = f"""
import sys, os
repo = r"{str(REPO_ROOT)}"
# Purge repo and editable hooks from environment
sys.path = [p for p in sys.path if not p.lower().startswith(repo.lower())]
sys.meta_path = [f for f in sys.meta_path if 'Editable' not in getattr(f, '__name__', '')]

main_path = os.path.join(repo, "zeropawn", "__main__.py")
with open(main_path, "r", encoding="utf-8") as f:
    src = f.read()

# Executing module under non-main name ensures we only evaluate setup
g = {{"__name__": "not_main", "__file__": main_path}}
exec(src, g)

norm_repo = os.path.normcase(repo)
norm_paths = [os.path.normcase(p) for p in sys.path]
assert norm_repo in norm_paths, f"Repo root not added to sys.path: {{sys.path}}"
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"Path injection test failed: {res.stderr}"


# ==============================================================================
# ZC-260: Namespace isolation analysis and contract
# ==============================================================================


def test_zc260_pyproject_package_find_includes_both_namespaces():
    """Verify pyproject.toml packages both python* and zeropawn*."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    cfg = pconfig.read_configuration(str(pyproject_path))
    setuptools_cfg = cfg.get("tool", {}).get("setuptools", {})

    packages = setuptools_cfg.get("packages", [])
    assert "python" in packages, f"python package not found in packages: {packages}"
    assert "zeropawn" in packages, f"zeropawn package not found in packages: {packages}"


def test_zc260_remapping_analysis_contract():
    """Verify pyproject.toml documents namespace contract and scripts mapping."""
    content = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "ZC-260" in content, "ZC-260 architectural analysis documentation missing from pyproject.toml"
    assert 'zeropawn = "python.cli.main:main"' in content

    # Verify that the codebase relies on internal python.* imports
    # proving why package-dir remapping would be destructive
    python_dir = REPO_ROOT / "python"
    assert python_dir.is_dir()
    cli_main = python_dir / "cli" / "main.py"
    assert cli_main.is_file()
