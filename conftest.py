"""pytest conftest — add C++ build directories to sys.path and DLL
search path so zeropawn_cpp can be imported without manual installation."""

import os
import sys
from pathlib import Path
import pytest

_repo_root = Path(__file__).resolve().parent

def _is_repo_editable_finder(finder: object) -> bool:
    """True only for editable-install finders that would shadow this repo's packages."""
    name = getattr(finder, "__name__", "") or type(finder).__name__
    if "Editable" not in name:
        return False
    find_spec = getattr(finder, "find_spec", None)
    if not callable(find_spec):
        return True
    for mod in ("zeropawn", "python", "chessrl_cpp"):
        try:
            if find_spec(mod, None) is not None:
                return True
        except Exception:
            continue
    return False


# Purge only editable install finders that shadow this repo so worktree imports local modules
sys.meta_path = [f for f in sys.meta_path if not _is_repo_editable_finder(f)]
if str(_repo_root) in sys.path:
    sys.path.remove(str(_repo_root))
sys.path.insert(0, str(_repo_root))

# Check multiple standard build directories. A parallel dev build tree
# (build_zeropawn_dev) wins when present: it lets C++ changes be built and
# tested while the primary build's .pyd is locked by a running process.
_build_candidates = [
    _repo_root / "build_zeropawn_dev" / "cpp",
    _repo_root / "build" / "cpp",
    _repo_root / "build_zeropawn" / "cpp",
    _repo_root / "build_zeropawn",
    _repo_root / "build",
    _repo_root / "build" / "Release",
    _repo_root / "build" / "Debug",
    _repo_root / "build" / "branch" / "cpp",
    _repo_root / "build" / "cmake" / "cpp",
]
for _candidate in reversed(_build_candidates):
    if _candidate.is_dir():
        if str(_candidate) in sys.path:
            sys.path.remove(str(_candidate))
        sys.path.insert(0, str(_candidate))

# On Windows with MinGW, discover runtime DLL directories portably (ZC-145)
if sys.platform == "win32":
    import shutil
    import subprocess

    _dll_dirs: list[Path] = []

    # 1. Dynamically locate compiler bin directory via gcc / g++ (ZC-145)
    for _tool in ("gcc", "g++"):
        _tool_path = shutil.which(_tool)
        if _tool_path:
            _bin_dir = Path(_tool_path).resolve().parent
            _dll_dirs.append(_bin_dir)
            try:
                # Query gcc for program directory via -print-prog-name
                _prog = subprocess.check_output(
                    [_tool, "-print-prog-name=gcc"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip()
                if _prog and Path(_prog).is_file():
                    _dll_dirs.append(Path(_prog).resolve().parent)
                # Query gcc for runtime library locations (e.g. libwinpthread-1.dll)
                _lib = subprocess.check_output(
                    [_tool, "-print-file-name=libwinpthread-1.dll"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip()
                if _lib and Path(_lib).is_file():
                    _dll_dirs.append(Path(_lib).resolve().parent)
            except Exception:
                pass
            break

    # 2. Portable well-known MinGW / MSYS2 / Chocolatey install roots
    _local_app = os.environ.get("LOCALAPPDATA", "")
    _well_known = [
        Path("C:/msys64/mingw64/bin"),
        Path("C:/mingw64/bin"),
        Path("C:/ProgramData/chocolatey/bin"),
    ]
    if _local_app:
        _winget_pkgs = Path(_local_app) / "Microsoft" / "WinGet" / "Packages"
        if _winget_pkgs.is_dir():
            for _p in _winget_pkgs.glob("*WinLibs*"):
                _cand_bin = _p / "mingw64" / "bin"
                if _cand_bin.is_dir():
                    _well_known.append(_cand_bin)

    for _d in _well_known:
        if _d.is_dir() and _d not in _dll_dirs:
            _dll_dirs.append(_d)

    for _cdir in _dll_dirs:
        if _cdir and _cdir.is_dir():
            try:
                os.add_dll_directory(str(_cdir))
            except (AttributeError, OSError):
                pass
            if str(_cdir) not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{_cdir};{os.environ.get('PATH', '')}"


# Lazy fixture for zeropawn_cpp extension
@pytest.fixture
def zeropawn_cpp():
    """Lazily import and return the zeropawn_cpp extension, skipping the test if unavailable."""
    return pytest.importorskip("zeropawn_cpp")


@pytest.fixture
def repo_root():
    """Absolute path to the repository root."""
    return str(_repo_root)


def pytest_sessionstart(session):  # noqa: ARG001
    """Refuse to run with a shadowing native extension at the repo root.

    ``pythonpath = ["."]`` makes the repository root importable, and
    ``*.py[cod]`` in .gitignore hides a stray ``zeropawn_cpp*.pyd`` copied
    there by hand, so such a file is importable, untracked, and silently wins
    whenever the root is ahead of the build directories on sys.path. That is
    exactly how an old extension (one without the non-finite evaluator
    validation of ZC-049) was served during the audit: isolated runs passed,
    the same test inside a larger process failed. Fail loudly instead.
    """
    stale = sorted(_repo_root.glob("zeropawn_cpp*.pyd")) + sorted(
        _repo_root.glob("zeropawn_cpp*.so")
    )
    if stale:
        names = ", ".join(p.name for p in stale)
        raise pytest.UsageError(
            f"stale native extension at the repository root ({names}) shadows the "
            "build tree; it is gitignored, so remove it before running the suite"
        )
    loaded = sys.modules.get("zeropawn_cpp")
    origin = Path(getattr(loaded, "__file__", "") or "").parent if loaded else None
    if origin is not None and origin == _repo_root:
        raise pytest.UsageError(
            "zeropawn_cpp was imported from the repository root, not from a build "
            "directory; remove the stray copy so the suite exercises the real build"
        )
