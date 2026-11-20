"""Compatibility wrapper for legacy chessrl_cpp imports.

Emits a one-time DeprecationWarning and transparently delegates all attribute
lookups to zeropawn_cpp.
"""

from __future__ import annotations

import warnings

warnings.warn(
    "'chessrl_cpp' is deprecated and will be removed in a future release. "
    "Please import 'zeropawn_cpp' instead.",
    DeprecationWarning,
    stacklevel=2,
)

# Import zeropawn_cpp (or load fallback during transition)
try:
    import zeropawn_cpp as _impl
except ImportError:
    import importlib.machinery
    import importlib.util
    import sys
    from pathlib import Path

    _repo = Path(__file__).resolve().parent.parent
    _search_dirs = [
        _repo / "build_zeropawn" / "cpp",
        _repo / "build" / "cpp",
        _repo / "build" / "cmake-default" / "cpp",
        _repo / "build" / "cmake-windows-mingw" / "cpp",
        _repo / "build" / "cmake-linux-gcc" / "cpp",
        _repo / "build" / "cmake-macos-clang" / "cpp",
        _repo / "build" / "cmake-default-debug" / "cpp",
        _repo / "build" / "cmake-windows-mingw-debug" / "cpp",
        _repo / "build" / "cmake-linux-gcc-debug" / "cpp",
        _repo / "build" / "cmake-macos-clang-debug" / "cpp",
        _repo / "build" / "cmake" / "cpp",
        _repo / "build" / "Release" / "cpp",
        _repo / "build" / "Debug" / "cpp",
        _repo / "python",
        _repo / "python" / "_native",
    ]
    # Dynamically discover supported extension suffixes across platforms (ZC-172)
    _suffixes = list(dict.fromkeys(list(importlib.machinery.EXTENSION_SUFFIXES) + [".so", ".pyd", ".dylib"]))
    _candidates = []
    for _d in _search_dirs:
        if _d.is_dir():
            for _mod in ("zeropawn_cpp", "chessrl_cpp"):
                for _suf in _suffixes:
                    _candidates.extend(sorted(_d.glob(f"*{_mod}*{_suf}")))
    _impl = None
    for cand in _candidates:
        if cand.is_file():
            mod_name = "zeropawn_cpp" if "zeropawn" in cand.name else "chessrl_cpp"
            spec = importlib.util.spec_from_file_location(mod_name, str(cand))
            if spec and spec.loader:
                _impl = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = _impl
                sys.modules["chessrl_cpp"] = _impl
                spec.loader.exec_module(_impl)
                break
    if _impl is None:
        raise ImportError(
            "Neither zeropawn_cpp nor legacy chessrl_cpp binary extension could be loaded."
        )

for _k, _v in _impl.__dict__.items():
    if not _k.startswith("__"):
        globals()[_k] = _v


# Delegate attribute access
def __getattr__(name: str):
    return getattr(_impl, name)
