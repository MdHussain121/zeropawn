"""Compatibility wrapper for legacy chessrl_cpp imports.

Emits a one-time DeprecationWarning and transparently delegates all attribute
lookups to zeropawn_cpp.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Iterable, List, Optional

warnings.warn(
    "'chessrl_cpp' is deprecated and will be removed in a future release. "
    "Please import 'zeropawn_cpp' instead.",
    DeprecationWarning,
    stacklevel=2,
)

_REPO = Path(__file__).resolve().parent.parent

#: Directories searched (in order) for a compiled native extension.
NATIVE_SEARCH_DIRS = [
    _REPO / "build_zeropawn" / "cpp",
    _REPO / "build" / "cpp",
    _REPO / "build" / "cmake-default" / "cpp",
    _REPO / "build" / "cmake-windows-mingw" / "cpp",
    _REPO / "build" / "cmake-linux-gcc" / "cpp",
    _REPO / "build" / "cmake-macos-clang" / "cpp",
    _REPO / "build" / "cmake-default-debug" / "cpp",
    _REPO / "build" / "cmake-windows-mingw-debug" / "cpp",
    _REPO / "build" / "cmake-linux-gcc-debug" / "cpp",
    _REPO / "build" / "cmake-macos-clang-debug" / "cpp",
    _REPO / "build" / "cmake" / "cpp",
    _REPO / "build" / "Release" / "cpp",
    _REPO / "build" / "Debug" / "cpp",
    _REPO / "python",
    _REPO / "python" / "_native",
]


def _candidate_paths(search_dirs: Iterable[Path]) -> List[Path]:
    """Enumerate plausible native-extension files across search dirs."""
    # Dynamically discover supported extension suffixes across platforms (ZC-172)
    suffixes = list(
        dict.fromkeys(list(importlib.machinery.EXTENSION_SUFFIXES) + [".so", ".pyd", ".dylib"])
    )
    candidates: List[Path] = []
    for directory in search_dirs:
        directory = Path(directory)
        if not directory.is_dir():
            continue
        for mod in ("zeropawn_cpp", "chessrl_cpp"):
            for suffix in suffixes:
                candidates.extend(sorted(directory.glob(f"*{mod}*{suffix}")))
    return candidates


def _load_native_impl(search_dirs: Optional[Iterable[Path]] = None):
    """Import the first loadable native extension candidate.

    ZC-092: a candidate that fails to import (wrong ABI, missing DLL, corrupt
    build) must not abort the search, and a half-initialised module must never
    be left in ``sys.modules``. Entries are therefore registered only after
    ``exec_module`` succeeds, and each failure is dropped again before the next
    candidate is tried.
    """
    failures: List[str] = []
    for candidate in _candidate_paths(NATIVE_SEARCH_DIRS if search_dirs is None else search_dirs):
        if not candidate.is_file():
            continue
        mod_name = "zeropawn_cpp" if "zeropawn" in candidate.name else "chessrl_cpp"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, str(candidate))
            if spec is None or spec.loader is None:
                failures.append(f"{candidate.name}: no import spec")
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except (ImportError, OSError) as exc:
            failures.append(f"{candidate.name}: {exc}")
            sys.modules.pop(mod_name, None)
            sys.modules.pop("chessrl_cpp", None)
            continue
        # Success: publish the module only now. Self-replacement under
        # sys.modules["chessrl_cpp"] is intentional (ZC-092 / ZC-159): after the
        # wrapper emits its one-time DeprecationWarning on first import, later
        # imports resolve directly to the native extension without wrapper overhead.
        sys.modules[mod_name] = module
        sys.modules["chessrl_cpp"] = module
        return module
    detail = f" (tried: {', '.join(failures)})" if failures else ""
    raise ImportError(
        "Neither zeropawn_cpp nor legacy chessrl_cpp binary extension could be loaded." + detail
    )


try:
    import zeropawn_cpp as _impl
except ImportError:
    _impl = _load_native_impl()

for _k, _v in _impl.__dict__.items():
    if not _k.startswith("__"):
        globals()[_k] = _v


def __getattr__(name: str):
    return getattr(_impl, name)
