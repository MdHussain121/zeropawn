"""Build the ZeroPawn wheel: stage native extension + data files, then PEP 517 build.

Audit S6-01: the historical wheel shipped only ``python*`` with no native
extension, no checkpoint registry, and no presets, so nothing engine-related
worked in an installed context. This script is the documented build step that
makes the wheel functional:

1. **Stage the native extension** — COPY (never move, never modify) the built
   pyd from ``build/cpp/`` into ``python/_native/``, together with the MinGW
   runtime DLL if present. ``python/_native/`` is gitignored; the binary is a
   build artifact, not source.
2. **Stage data files** — COPY ``docs/checkpoint_registry.json`` and
   ``configs/presets.json`` into ``python/_data/`` (also declared as
   ``[tool.setuptools.package-data]`` so direct ``python -m build`` without
   this script still ships the tracked copies).
3. **Build the wheel** via ``python -m build --wheel --no-isolation``, with
   setuptools' intermediate build base redirected OUT of ``build/`` (that
   name is a junction to the production build tree in remediation worktrees,
   and a setuptools build would otherwise create ``build/lib`` inside it).

Usage::

    python scripts/build_wheel.py [--output-dir dist] [--skip-native] [--check-only]

``--check-only`` stages nothing and only verifies the expected sources exist.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "python" / "_native"
DATA_DIR = REPO_ROOT / "python" / "_data"

# Candidate build directories (including CMakePresets targets)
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
]

# Keep NATIVE_SOURCE_DIR as first candidate for backwards compatibility
NATIVE_SOURCE_DIR = NATIVE_SEARCH_DIRS[0]

EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if sys.platform == "win32" else ".so")
ABI_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"
CPYTHON_TAG = f"cpython-{sys.version_info.major}{sys.version_info.minor}"

if sys.platform == "win32":
    NATIVE_SOURCE_GLOB = f"zeropawn_cpp*{EXT_SUFFIX}"
    NATIVE_RUNTIME_DLLS = ("libwinpthread-1.dll",)
else:
    NATIVE_SOURCE_GLOB = f"zeropawn_cpp*{EXT_SUFFIX}"
    NATIVE_RUNTIME_DLLS = ()

DATA_SOURCES = (
    (REPO_ROOT / "docs" / "checkpoint_registry.json", "checkpoint_registry.json"),
    (REPO_ROOT / "configs" / "presets.json", "presets.json"),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_native_extension() -> tuple[Path, Path] | None:
    """Find the best matching native extension binary and its source directory.

    Prioritizes matching the current Python interpreter's ABI tag and EXT_SUFFIX.
    """
    for sdir in NATIVE_SEARCH_DIRS:
        if not sdir.is_dir():
            continue
        # 1. Exact match with current Python EXT_SUFFIX
        exact = sdir / f"zeropawn_cpp{EXT_SUFFIX}"
        if exact.is_file():
            return exact, sdir

        # 2. Match with current ABI tag (e.g. cp312, cpython-312)
        candidates: list[Path] = []
        for cand in sdir.glob("zeropawn_cpp*"):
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

        # 3. Fallback: non-ABI-tagged candidate (e.g. zeropawn_cpp.pyd or zeropawn_cpp.so)
        untagged = [
            c for c in candidates
            if not any(f"cp{v}" in c.name or f"cpython-{v}" in c.name for v in range(37, 45))
        ]
        if untagged:
            return sorted(untagged)[0], sdir

        # No ABI-matched or untagged binary here. Never fall back to a bare
        # `sorted(candidates)` pick: a cp313/cp312-mismatched binary copied into
        # the wheel fails at import or corrupts memory (ZC-058). Fall through so
        # the caller rebuilds instead of shipping a wrong-ABI file.

    return None


def stage_native() -> list[Path]:
    """Copy the built native extension (+ runtime DLLs) into python/_native/."""
    found = find_native_extension()
    if not found:
        active_dirs = [str(d) for d in NATIVE_SEARCH_DIRS if d.is_dir()]
        raise SystemExit(
            f"No native extension matching {EXT_SUFFIX} found in search directories: {active_dirs}. "
            "Build the C++ extension first (e.g. zeropawn.cmd build python), "
            "or pass --skip-native for a library-only wheel."
        )
    src, sdir = found
    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    dst = NATIVE_DIR / src.name
    shutil.copy2(src, dst)  # copy, never move
    print(f"[stage-native] {src} -> {dst}")
    print(f"[stage-native]   sha256 {sha256(dst)}  size {dst.stat().st_size} bytes")
    staged.append(dst)

    if sys.platform == "win32":
        for dll_name in NATIVE_RUNTIME_DLLS:
            dll_src = sdir / dll_name
            if not dll_src.is_file():
                for d in NATIVE_SEARCH_DIRS:
                    if (d / dll_name).is_file():
                        dll_src = d / dll_name
                        break
            if dll_src.is_file():
                dll_dst = NATIVE_DIR / dll_name
                shutil.copy2(dll_src, dll_dst)
                print(f"[stage-native] {dll_src} -> {dll_dst}")
                staged.append(dll_dst)
    return staged


def stage_data() -> list[Path]:
    """Copy the tracked registry + presets into python/_data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    for src, name in DATA_SOURCES:
        if not src.is_file():
            raise SystemExit(f"Data source not found: {src}")
        dst = DATA_DIR / name
        shutil.copy2(src, dst)
        print(f"[stage-data] {src} -> {dst}")
        staged.append(dst)
    return staged


def check_sources(native: bool) -> int:
    """Verify the staging sources exist; report what a build would stage."""
    ok = True
    for src, _ in DATA_SOURCES:
        exists = src.is_file()
        print(f"[check] {'OK ' if exists else 'MISSING'} {src}")
        ok &= exists
    if native:
        found = find_native_extension()
        if found:
            src, _ = found
            print(f"[check] OK  {src}")
        else:
            print(f"[check] MISSING zeropawn_cpp extension ({EXT_SUFFIX}) in search paths")
        ok &= bool(found)
    return 0 if ok else 1


def inject_root_extension(wheel_path: Path) -> None:
    """Inject native extension at site-packages root via ``<name>.data``.

    NOTE (ZC-301): This is disabled by default because it packages the native
    extension binary a second time in the wheel, doubling wheel size.
    The canonical package location is ``python/_native/``, which is loaded
    by ``python/__init__.py``.
    """
    import base64
    import csv
    import hashlib
    import io
    import zipfile

    stem = wheel_path.name[: -len(".whl")]  # zeropawn-0.1.0-cp312-cp312-win_amd64
    parts = stem.split("-")
    dist = f"{parts[0]}-{parts[1]}"  # zeropawn-0.1.0
    data_prefix = f"{dist}.data/platlib/"
    record_name = f"{dist}.dist-info/RECORD"

    payloads: list[tuple[str, bytes]] = []
    staged_extensions = [
        p
        for p in NATIVE_DIR.iterdir()
        if p.is_file()
        and p.name.startswith("zeropawn_cpp")
        and (p.suffix in {".pyd", ".so", ".dylib"} or any(p.name.endswith(s) for s in [".pyd", ".so", ".dylib"]))
    ]
    abi_matches = [
        p for p in staged_extensions if ABI_TAG in p.name or CPYTHON_TAG in p.name
    ]
    target_ext = abi_matches[0] if abi_matches else (staged_extensions[0] if staged_extensions else None)

    staged_payloads: list[Path] = []
    if target_ext:
        staged_payloads.append(target_ext)
    if sys.platform == "win32":
        for dll in NATIVE_RUNTIME_DLLS:
            dll_path = NATIVE_DIR / dll
            if dll_path.is_file():
                staged_payloads.append(dll_path)

    for staged in staged_payloads:
        payloads.append((data_prefix + staged.name, staged.read_bytes()))
    if not payloads:
        print("[inject] no staged native extension found; skipping root injection")
        return

    def digest_row(data: bytes) -> str:
        b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        return f"sha256={b64}"

    with zipfile.ZipFile(wheel_path, "r") as zin:
        entries = {info.filename: zin.read(info.filename) for info in zin.infolist()}
        record_text = entries[record_name].decode("utf-8")
        rows = list(csv.reader(io.StringIO(record_text)))
        record_self_row = [r for r in rows if r and r[0] == record_name]
        keep = [
            r for r in rows if r and r[0] != record_name and r[0] not in {p for p, _ in payloads}
        ]

    for path, data in payloads:
        keep.append([path, digest_row(data), str(len(data))])
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(keep + record_self_row)
    entries[record_name] = buf.getvalue().encode("utf-8")
    for path, data in payloads:
        entries[path] = data

    tmp = wheel_path.with_suffix(".whl.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in entries.items():
            zout.writestr(name, data)
    tmp.replace(wheel_path)
    for path, data in payloads:
        print(f"[inject] {path} ({len(data)} bytes; sha256 {hashlib.sha256(data).hexdigest()})")


def build_wheel(output_dir: Path) -> Path:
    """Run ``python -m build --wheel --no-isolation`` with a redirected build base."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Redirect setuptools' intermediate build dir: `build` is a junction to the
    # production build tree in remediation worktrees, and a default build would
    # create build/lib inside it. DIST_EXTRA_CONFIG is honored by setuptools'
    # config file parsing (verified: intermediate dirs land in build_base).
    with tempfile.TemporaryDirectory(prefix="zeropawn-wheel-build-") as tmp:
        build_base = Path(tmp) / "setuptools-build"
        cfg = Path(tmp) / "dist-extra.cfg"
        cfg.write_text(f"[build]\nbuild_base = {build_base.as_posix()}\n", encoding="utf-8")
        env = dict(os.environ)
        env["DIST_EXTRA_CONFIG"] = str(cfg)
        cmd = [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(output_dir),
        ]
        print(f"[build] {' '.join(cmd)}  (build_base={build_base})")
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
    wheels = sorted(output_dir.glob("zeropawn-*.whl"))
    if not wheels:
        raise SystemExit("Wheel build reported success but no zeropawn-*.whl was produced.")
    return wheels[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument(
        "--skip-native",
        action="store_true",
        help="Do not stage the native extension (library-only wheel; engine will not load).",
    )
    parser.add_argument(
        "--check-only", action="store_true", help="Verify staging sources exist and exit."
    )
    parser.add_argument(
        "--inject-root",
        action="store_true",
        default=False,
        help="Also inject extension at platlib root (deprecated; duplicates binary in wheel, ZC-301).",
    )
    args = parser.parse_args(argv)

    if args.check_only:
        return check_sources(native=not args.skip_native)

    if not args.skip_native:
        stage_native()
    stage_data()
    wheel = build_wheel(args.output_dir)
    # ZC-301: Package native extension in canonical location python/_native only, avoiding duplicate
    if not args.skip_native and args.inject_root:
        inject_root_extension(wheel)
    print(f"[done] {wheel}")
    print(f"[done]   sha256 {sha256(wheel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
