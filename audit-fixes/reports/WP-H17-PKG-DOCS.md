# WP-H17-PKG-DOCS Remediation Report

## IDs Remediated
- **ZC-155**: Legacy build flags ignored because `option(ZEROPAWN_*)` executes unconditionally (`CMakeLists.txt`)
- **ZC-156**: Wheel build script and import hooks ignore CMakePresets build directories (`scripts/build_wheel.py`, `python/__init__.py`)
- **ZC-157**: Packaging scripts hardcode Windows `.pyd`/DLLs, breaking Linux/macOS wheels (`scripts/build_wheel.py`, `pyproject.toml`)
- **ZC-158**: Standard `pip install .` defines no C++ build hook, omitting native extension (`setup.py`)
- **ZC-159**: Fallback loader catches ImportError without registering module in `sys.modules` (`python/chessrl_cpp.py`)
- **ZC-160**: Model contract claims raw EP square is hashed even when no legal capture exists (`docs/model_io_contract.md`)
- **ZC-161**: ML training audit report documents non-existent planes and files (`audit-reports/ZERO_PAWN_COMPLETE_ML_TRAINING_PIPELINE_AUDIT_REPORT.md`)
- **ZC-162**: `README.md` download commands fail because `--allow-superseded` is required (`README.md`)
- **ZC-163**: GitHub Actions workflow references non-existent `@v7` action tags (`.github/workflows/ci.yml`)
- **ZC-164**: `.gitignore:64` specifies `/docs/`, causing git to ignore all new documentation (`.gitignore`)

---

## Changes

### ZC-155
- **Locus**: `CMakeLists.txt`
- **Root Cause**: `option(ZEROPAWN_BUILD_TESTS ... ON)` and `option(ZEROPAWN_BUILD_PYTHON ... ON)` were declared before checking legacy `CHESSRL_*` flags, making `ZEROPAWN_*` already defined and causing `if(NOT DEFINED ZEROPAWN_BUILD_TESTS)` to always evaluate false.
- **Fix**: Reordered `CMakeLists.txt` so legacy `CHESSRL_BUILD_TESTS` and `CHESSRL_BUILD_PYTHON` backward-compatibility checks execute *before* `option(ZEROPAWN_* ...)`. Passed cache attributes (`CACHE BOOL "..." FORCE`) so the mapped variable is stored in CMake's cache and respected by downstream `option()` calls.

### ZC-156
- **Locus**: `scripts/build_wheel.py`, `python/__init__.py`
- **Root Cause**: `scripts/build_wheel.py` and `python/__init__.py` hardcoded search paths to `build/cpp`, missing preset binary directories such as `build/cmake-default/cpp`, `build/cmake-windows-mingw/cpp`, `build/cmake-linux-gcc/cpp`, `build/cmake-macos-clang/cpp`, and debug variants.
- **Fix**:
  - Expanded `_build_candidates` in `python/__init__.py` to include CMakePresets build directories (`build/cmake-default/cpp`, `build/cmake-windows-mingw/cpp`, `build/cmake-linux-gcc/cpp`, `build/cmake-macos-clang/cpp`, etc.).
  - Replaced hardcoded single-directory lookup in `scripts/build_wheel.py` with `NATIVE_SEARCH_DIRS` scanning all preset build locations and build configurations.

### ZC-157
- **Locus**: `scripts/build_wheel.py`, `pyproject.toml`
- **Root Cause**: `scripts/build_wheel.py` hardcoded `NATIVE_SOURCE_GLOB = "zeropawn_cpp.cp*.pyd"` and staged Windows-only DLLs unconditionally. In addition, alphabetical sorting on Windows picked cp311 pyds under Python 3.12, and `inject_root_extension()` only looked for `.pyd`.
- **Fix**:
  - In `scripts/build_wheel.py`, dynamically determine extension suffix using `sysconfig.get_config_var("EXT_SUFFIX")`.
  - Implemented `find_native_extension()` to match the running interpreter's exact ABI tag (`cp{major}{minor}` / `cpython-{major}{minor}`) before considering fallbacks, avoiding ABI mismatches.
  - Guarded DLL staging and root injection with `sys.platform == "win32"` checks so non-Windows platforms do not stage Windows DLLs.
  - Updated `inject_root_extension()` to support `.so` and `.dylib` native shared libraries.
  - Updated `pyproject.toml` package-data to declare `_native/*.so` and `_native/*.dylib` in addition to `.pyd`.

### ZC-158
- **Locus**: `setup.py`
- **Root Cause**: `setup.py` defined only a stub `BinaryDistribution` with no `ext_modules` or `build_ext` command class. Running standard `pip install .` built no C++ extension, leaving the installed wheel missing `zeropawn_cpp`.
- **Fix**:
  - Implemented `CMakeExtension` and `CMakeBuild(build_ext)` in `setup.py`.
  - `CMakeBuild` checks candidate build directories and staged native directories for existing matching binaries to avoid redundant recompilation, and otherwise invokes CMake configure and build (`cmake -S . -B ...`, `cmake --build ... --target zeropawn_cpp`).
  - Staged output into setuptools' expected `ext_fullpath` (root of wheel/site-packages) and `python/_native/`.
  - Implemented `BuildPyCommand(build_py)` to ensure `python/_data/` assets (`checkpoint_registry.json`, `presets.json`) are automatically staged during standard builds.

### ZC-159
- **Locus**: `python/chessrl_cpp.py`
- **Root Cause**: Fallback import loader caught `ImportError` and executed `spec.loader.exec_module(_impl)` without assigning to `sys.modules[mod_name]`. Subsequent `import zeropawn_cpp` in the same process loaded the dynamic library a second time, triggering pybind11 type registration collision.
- **Fix**: Added `sys.modules[mod_name] = _impl` and `sys.modules["chessrl_cpp"] = _impl` immediately after `importlib.util.module_from_spec(spec)`. Added preset build directories and `.so`/`.dylib` globbing to fallback search candidates.

### ZC-160
- **Locus**: `docs/model_io_contract.md`
- **Root Cause**: Section 6 retained obsolete claims that `ChessGame.get_fen()` uses classic FEN en passant and Zobrist hashing hashes phantom EP squares.
- **Fix**: Aligned Section 6 with canonical `isEpSquareValid` en-passant policy as implemented in `cpp/src/chess_game.cpp` (`makeMove<true>`) and documented in `docs/chess_rules_contracts.md`: the EP square exists in FEN, Zobrist hash, and plane 16 if and only if an en-passant capture is fully legal for the side to move; phantom EP squares are never hashed.

### ZC-161
- **Locus**: `audit-reports/ZERO_PAWN_COMPLETE_ML_TRAINING_PIPELINE_AUDIT_REPORT.md`
- **Root Cause**: Component inventory listed non-existent `python/data/encoder.py`, and plane table listed plane 17 as "Side to move" and plane 18 as "Fifty-move rule counter".
- **Fix**: Updated component inventory to reference `cpp/src/encoder.cpp` (`zeropawn_cpp.encode_state`). Corrected plane table: piece positions are side-to-move relative (planes 0-5 friendly, 6-11 opponent, 12-15 castling), plane 16 is capturable EP square, plane 17 is halfmove clock / 100.0, and plane 18 is one-fold repetition flag (`is_repetition(1)`).

### ZC-162
- **Locus**: `README.md`
- **Root Cause**: User-facing download commands documented `zeropawn models download --model finetuned` without `--allow-superseded`, causing CLI error `✗ Refusing to download superseded-lineage artifact`. Also contained unjustified "(Strongest, recommended for play)" claim.
- **Fix**: Updated quickstart download examples in `README.md` to pass `--allow-superseded` for non-designated release checkpoints and removed the unsubstantiated strength recommendation.

### ZC-163
- **Locus**: `.github/workflows/ci.yml`
- **Root Cause**: Workflow steps referenced non-existent action major version `actions/checkout@v7` and `actions/setup-python@v7`.
- **Fix**: Pinned `actions/checkout` to `@v4` and `actions/setup-python` to `@v5`.

### ZC-164
- **Locus**: `.gitignore`
- **Root Cause**: Line 64 of `.gitignore` specified `/docs/`, causing git to ignore newly created documentation files.
- **Fix**: Removed `/docs/` exclusion rule from `.gitignore`.

---

## Verification
- Added automated test suite `tests/test_audit_wp_h17.py` covering all 10 issues (10/10 passed).
- Verified CMake option mapping with `cmake -DCHESSRL_BUILD_TESTS=OFF -B ...`: mapped successfully.
- Verified wheel build via `python scripts/build_wheel.py`: successfully built `dist/zeropawn-0.1.0-cp312-cp312-win_amd64.whl` containing root `zeropawn_cpp` extension, runtime DLL, package data, and platlib entries.
- Verified git status no longer ignores new documentation files (e.g. `docs/new_guide.md`).
- Verified existing tests: `tests/test_compat_shim.py`, `tests/test_import.py` (all passed).
- Ran `ruff check` on modified files (clean).
