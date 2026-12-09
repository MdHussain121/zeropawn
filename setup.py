"""Setuptools shim for ZeroPawn's binary-bearing wheel (audit S6-01, ZC-158).

All project metadata lives in ``pyproject.toml``. This file defines the PEP 517
build hooks to ensure the native C++ extension module (zeropawn_cpp) is built
via CMake and packaged into the wheel / installation during standard ``pip install .``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

REPO_ROOT = Path(__file__).resolve().parent

DATA_SOURCES = (
    (REPO_ROOT / "docs" / "checkpoint_registry.json", "checkpoint_registry.json"),
    (REPO_ROOT / "configs" / "presets.json", "presets.json"),
)

EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if sys.platform == "win32" else ".so")
ABI_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"
CPYTHON_TAG = f"cpython-{sys.version_info.major}{sys.version_info.minor}"

# Build output first, staged copies last (ZC-059): the old order preferred the
# stale staged binary in python/_native over a freshly built one, so a wheel
# could ship yesterday's extension.
NATIVE_SEARCH_DIRS = [
    REPO_ROOT / "build" / "cpp",
    REPO_ROOT / "build" / "cmake-default" / "cpp",
    REPO_ROOT / "build" / "cmake-windows-mingw" / "cpp",
    REPO_ROOT / "build" / "cmake-linux-gcc" / "cpp",
    REPO_ROOT / "build" / "cmake-macos-clang" / "cpp",
    REPO_ROOT / "build" / "cmake-default-debug" / "cpp",
    REPO_ROOT / "build" / "cmake-windows-mingw-debug" / "cpp",
    REPO_ROOT / "build" / "cmake-linux-gcc-debug" / "cpp",
    REPO_ROOT / "build" / "cmake-macos-clang-debug" / "cpp",
    REPO_ROOT / "build_zeropawn" / "cpp",
    REPO_ROOT / "build_zeropawn_dev" / "cpp",
    REPO_ROOT / "build" / "cmake" / "cpp",
    REPO_ROOT / "build" / "Release" / "cpp",
    REPO_ROOT / "build" / "Debug" / "cpp",
    REPO_ROOT / "build" / "Release",
    REPO_ROOT / "build" / "Debug",
    REPO_ROOT / "build",
    REPO_ROOT / "python" / "_native",
]

NATIVE_RUNTIME_DLLS = ("libwinpthread-1.dll",) if sys.platform == "win32" else ()


def _file_sha256(path: Path) -> bytes:
    import hashlib
    return hashlib.sha256(path.read_bytes()).digest()


def stage_data_files() -> None:
    """Stage metadata/presets into python/_data so wheels include them."""
    data_dir = REPO_ROOT / "python" / "_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for src, name in DATA_SOURCES:
        if src.is_file():
            dst = data_dir / name
            # Refresh whenever file contents differ (not just size/mtime), so
            # same-length authority edits or fresh-clone checkout mtimes cannot
            # leave a stale copy in python/_data (ZC-148 / S24-F13).
            if not dst.is_file() or _file_sha256(dst) != _file_sha256(src):
                shutil.copy2(src, dst)


class BinaryDistribution(Distribution):
    """A distribution that always reports containing extension modules."""

    def has_ext_modules(self) -> bool:  # noqa: D102 - setuptools contract
        return True


class CMakeExtension(Extension):
    """A setuptools extension built via CMake."""

    def __init__(self, name: str, sourcedir: str = "") -> None:
        super().__init__(name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    """Custom build_ext command that invokes CMake or links prebuilt binaries."""

    def _find_prebuilt(self, ext: Extension) -> tuple[Path, Path] | None:
        """Find prebuilt matching native extension."""
        for sdir in NATIVE_SEARCH_DIRS:
            if not sdir.is_dir():
                continue
            exact = sdir / f"{ext.name}{EXT_SUFFIX}"
            if exact.is_file():
                return exact, sdir

            candidates: list[Path] = []
            for cand in sdir.glob(f"{ext.name}*"):
                if not cand.is_file():
                    continue
                if sys.platform == "win32" and not cand.name.endswith(".pyd"):
                    continue
                if sys.platform != "win32" and not (
                    cand.name.endswith(".so") or cand.name.endswith(".dylib")
                ):
                    continue
                candidates.append(cand)

            abi_matches = [
                c for c in candidates
                if ABI_TAG in c.name or CPYTHON_TAG in c.name
            ]
            if abi_matches:
                return sorted(abi_matches)[0], sdir

            untagged = [
                c for c in candidates
                if not any(f"cp{v}" in c.name or f"cpython-{v}" in c.name for v in range(37, 45))
            ]
            if untagged:
                return sorted(untagged)[0], sdir

            # No ABI-matched or untagged binary here. Never fall back to a bare
            # `sorted(candidates)` pick: a cp313/cp312-mismatched .pyd copied into
            # the wheel imports with `undefined symbol` at best and corrupts
            # memory at worst (ZC-058). Fall through so CMake builds it instead.

        return None

    def _stage_native_and_dlls(self, src_ext: Path, src_dir: Path, target_dir: Path) -> None:
        # Only the runtime DLLs are staged into python/_native. The extension
        # itself already lands in the wheel via build_ext's out_path; copying it
        # into the package-data tree too shipped the same binary twice (ZC-059).
        native_dir = REPO_ROOT / "python" / "_native"
        native_dir.mkdir(parents=True, exist_ok=True)

        if sys.platform == "win32":
            for dll_name in NATIVE_RUNTIME_DLLS:
                dll_src = src_dir / dll_name
                if not dll_src.is_file():
                    for d in NATIVE_SEARCH_DIRS:
                        if (d / dll_name).is_file():
                            dll_src = d / dll_name
                            break
                if dll_src.is_file():
                    dll_target = target_dir / dll_name
                    if not dll_target.is_file():
                        shutil.copy2(dll_src, dll_target)
                    dll_staged = native_dir / dll_name
                    if not dll_staged.is_file():
                        shutil.copy2(dll_src, dll_staged)

    def _find_built_binary(self, build_temp: Path, ext_name: str) -> Path | None:
        exact = build_temp / "cpp" / f"{ext_name}{EXT_SUFFIX}"
        if exact.is_file():
            return exact
        for p in build_temp.glob(f"**/{ext_name}*"):
            if not p.is_file():
                continue
            if sys.platform == "win32" and p.name.endswith(".pyd"):
                return p
            if sys.platform != "win32" and (p.name.endswith(".so") or p.name.endswith(".dylib")):
                return p
        return None

    def build_extension(self, ext: Extension) -> None:
        if not isinstance(ext, CMakeExtension):
            super().build_extension(ext)
            return

        out_path = Path(self.get_ext_fullpath(ext.name)).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Reuse existing pre-built binary if available
        prebuilt = self._find_prebuilt(ext)
        if prebuilt is not None:
            src_ext, src_dir = prebuilt
            shutil.copy2(src_ext, out_path)
            self._stage_native_and_dlls(src_ext, src_dir, out_path.parent)
            return

        # 2. Invoke CMake to build the extension module
        build_temp = Path(self.build_temp) / ext.name
        build_temp.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-S{ext.sourcedir}",
            f"-B{build_temp}",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DZEROPAWN_BUILD_PYTHON=ON",
            "-DZEROPAWN_BUILD_TESTS=OFF",
            f"-DPython3_EXECUTABLE={sys.executable}",
        ]
        build_args = ["--build", str(build_temp), "--config", "Release", "--target", ext.name]

        try:
            subprocess.check_call(["cmake"] + cmake_args)
            subprocess.check_call(["cmake"] + build_args)
        except (subprocess.CalledProcessError, FileNotFoundError) as err:
            raise RuntimeError(
                f"Failed to build CMake extension {ext.name}: {err}\n"
                "Ensure CMake and a compatible C++17 compiler are installed and on PATH."
            ) from err

        built_ext = self._find_built_binary(build_temp, ext.name)
        if not built_ext:
            raise RuntimeError(f"CMake built successfully but no {ext.name} binary was found in {build_temp}")

        shutil.copy2(built_ext, out_path)
        self._stage_native_and_dlls(built_ext, built_ext.parent, out_path.parent)


class BuildPyCommand(build_py):
    def run(self) -> None:
        stage_data_files()
        super().run()


# Guarded so tests can import the prebuilt-binary discovery logic without
# triggering a build; PEP 517 and legacy `pip install .` both execute setup.py
# as __main__, so packaging behaviour is unchanged.
if __name__ == "__main__":
    setup(
        distclass=BinaryDistribution,
        ext_modules=[CMakeExtension("zeropawn_cpp", sourcedir=".")],
        cmdclass={
            "build_ext": CMakeBuild,
            "build_py": BuildPyCommand,
        },
    )
