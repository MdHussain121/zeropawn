# Brief for WP-H17-PKG-DOCS

### ZC-155 — Legacy build flags ignored because `option(ZEROPAWN_*)` executes unconditionally
- **Severity** High | **Confidence** CONFIRMED | **Section** PKG
- **Locus** `CMakeLists.txt:32-47`
- **Invariant** Passing legacy build flags `-DCHESSRL_BUILD_TESTS=<val>` to CMake must map to `ZEROPAWN_BUILD_TESTS`.
- **Reproduction** Run `cmake -DCHESSRL_BUILD_TESTS=OFF -B build`. Because `option(ZEROPAWN_BUILD_TESTS ... ON)` executes unconditionally on line 25, `ZEROPAWN_BUILD_TESTS` is already defined in CMake scope, causing `if(NOT DEFINED ZEROPAWN_BUILD_TESTS)` on line 33 to evaluate to false and print "Ignoring legacy CHESSRL_BUILD_TESTS=OFF", silently building tests anyway.
- **Why tests miss it** CI invokes CMake with modern `-DZEROPAWN_*` options.
- **Fix** Check and map legacy `CHESSRL_*` variables before calling `option(ZEROPAWN_* ...)`.
- **Merged from** PKG-01

---

### ZC-156 — Wheel build script and import hooks ignore CMakePresets build directories
- **Severity** High | **Confidence** CONFIRMED | **Section** PKG / DOCS
- **Locus** `scripts/build_wheel.py:46`
- **Invariant** Wheel build scripts and import hooks must discover native extensions built via CMakePresets.
- **Reproduction** Build the project using `cmake --preset default && cmake --build --preset default`. The binary is created in `build/cmake-default/cpp/`. Run `python scripts/build_wheel.py` or `pytest`. Both fail with `SystemExit: Native build directory not found: .../build/cpp` because `NATIVE_SOURCE_DIR` and `_build_candidates` in `python/__init__.py:33-43` hardcode `build/cpp`, completely ignoring preset output directories.
- **Why tests miss it** Developers run ad-hoc build commands that populate `build/cpp` directly.
- **Fix** Add preset binary directories (`build/cmake-default/cpp`, `build/cmake-windows-mingw/cpp`, etc.) to search paths.
- **Merged from** PKG-02, DOCS-03

---

### ZC-157 — Packaging scripts hardcode Windows `.pyd`/DLLs, breaking Linux/macOS wheels
- **Severity** High | **Confidence** CONFIRMED | **Section** PKG / DOCS
- **Locus** `scripts/build_wheel.py:46-48`
- **Invariant** Wheel packaging scripts must dynamically package shared library extensions appropriate for the host OS.
- **Reproduction** On Linux or macOS, run `python scripts/build_wheel.py`. `NATIVE_SOURCE_GLOB` is hardcoded to `zeropawn_cpp.cp*.pyd` and `NATIVE_RUNTIME_DLLS` to `("libwinpthread-1.dll",)`. Globbing `.pyd` yields no files, triggering `SystemExit("No zeropawn_cpp.cp*.pyd found...")`. Furthermore, alphabetical sorting on Windows picks cp311 `.pyd` on cp312 Python.
- **Why tests miss it** Wheel building is tested only on Windows under a single Python 3.12 installation.
- **Fix** Use `sysconfig.get_config_var('EXT_SUFFIX')` to determine extension filename, filter by interpreter ABI tag, and guard DLL staging under Windows.
- **Merged from** PKG-03, DOCS-06

---

### ZC-158 — Standard `pip install .` defines no C++ build hook, omitting native extension
- **Severity** High | **Confidence** CONFIRMED | **Section** PKG
- **Locus** `setup.py:21-28`
- **Invariant** Standard `pip install .` must build and package the native C++ extension module.
- **Reproduction** In a clean virtualenv without running `scripts/build_wheel.py`, execute `pip install .`. Build finishes successfully and `zeropawn --version` runs, but `setup.py` defines no `ext_modules` or `build_ext` command class. As a result, the installed package contains no `zeropawn_cpp` binary; executing `zeropawn uci` fails with `ImportError: No module named 'zeropawn_cpp'`.
- **Why tests miss it** Developers run in editable checkouts where pre-built binaries exist.
- **Fix** Implement a standard PEP 517 build hook in `setup.py` / `pyproject.toml` invoking CMake during `pip install .`.
- **Merged from** PKG-04

---

### ZC-159 — Fallback loader catches ImportError without registering module in `sys.modules`
- **Severity** High | **Confidence** CONFIRMED | **Section** PKG
- **Locus** `python/chessrl_cpp.py:37-47`
- **Invariant** Dynamic extension fallback loaders must register loaded extension modules in `sys.modules`.
- **Reproduction** In an environment where `zeropawn_cpp` is only in `build/cpp`, execute `import python.chessrl_cpp`. Line 21 catches `ImportError` and executes `spec.loader.exec_module(_impl)` without assigning to `sys.modules[mod_name]`. Subsequent `import zeropawn_cpp` in the same process loads the shared library a second time, triggering pybind11 duplicate type registration abort (`RuntimeError: generic_type: ... is already registered!`).
- **Why tests miss it** `python/__init__.py` adds `build/cpp` to `sys.path` in normal workflows before `chessrl_cpp.py` is imported.
- **Fix** Set `sys.modules[mod_name] = _impl` immediately after `importlib.util.module_from_spec(spec)`.
- **Merged from** PKG-05

---

### ZC-160 — Model contract claims raw EP square is hashed even when no legal capture exists
- **Severity** High | **Confidence** CONFIRMED | **Section** DOCS
- **Locus** `docs/model_io_contract.md:148-155`
- **Invariant** Architectural documentation must accurately describe canonical position serialization and hashing.
- **Reproduction** Compare `docs/model_io_contract.md:148-155` ("Zobrist hashing: the raw EP square is hashed even when no legal EP capture exists (phantom EP)") with `docs/chess_rules_contracts.md:59-89` and `cpp/src/chess_game.cpp:20-26, 244-245`, where `makeMove<true>` enforces that the EP square exists in FEN, hash, and encoder if and only if legally capturable.
- **Why tests miss it** Markdown documentation is not parsed by the automated test suite.
- **Fix** Update `docs/model_io_contract.md` §6 to delete the superseded claims and align with `isEpSquareValid`.
- **Merged from** DOCS-01

---

### ZC-161 — ML training audit report documents non-existent planes and files
- **Severity** High | **Confidence** CONFIRMED | **Section** DOCS
- **Locus** `audit-reports/...:160-166`
- **Invariant** Certification audit reports must accurately reflect production encoder planes and code files.
- **Reproduction** Inspect `audit-reports/ZERO_PAWN_COMPLETE_ML_TRAINING_PIPELINE_AUDIT_REPORT.md:113, 160-166` which states data is encoded by nonexistent `python/data/encoder.py`, plane 17 is "Side to move", and plane 18 is "Fifty-move rule counter". In reality, piece positions are side-to-move relative (no side-to-move plane), plane 17 is halfmove clock / 100.0, and plane 18 is the repetition flag.
- **Why tests miss it** The audit report is a static text deliverable.
- **Fix** Correct the plane assignment table and component inventory in the audit report.
- **Merged from** DOCS-02

---

### ZC-162 — `README.md` download commands fail because `--allow-superseded` is required
- **Severity** High | **Confidence** CONFIRMED | **Section** DOCS
- **Locus** `README.md:167-175`
- **Invariant** User-facing quickstart commands in README.md must execute successfully on supported configurations.
- **Reproduction** Run `zeropawn models download --model finetuned` exactly as documented in `README.md:168`. The command terminates with exit code 1 and error message `✗ Refusing to download superseded-lineage artifact` because `commands_models.py:669` requires `--allow-superseded` for non-designated checkpoints.
- **Why tests miss it** Tests pass `--allow-superseded` in CLI tests.
- **Fix** Update `README.md` to document `--allow-superseded` and remove the erroneous recommendation.
- **Merged from** DOCS-04

---

### ZC-163 — GitHub Actions workflow references non-existent `@v7` action tags
- **Severity** High | **Confidence** CONFIRMED | **Section** DOCS
- **Locus** `.github/workflows/ci.yml:15-55`
- **Invariant** CI workflow files must reference existing GitHub Actions action tags and versions.
- **Reproduction** Trigger the CI workflow on GitHub. The workflow fails immediately before running any steps with `Unable to resolve action actions/checkout@v7` and `actions/setup-python@v7` because major version 7 does not exist for either action.
- **Why tests miss it** Workflow syntax was committed without a live GitHub Actions push run.
- **Fix** Pin `actions/checkout` to `@v4` and `actions/setup-python` to `@v5`.
- **Merged from** DOCS-05

---

### ZC-164 — `.gitignore:64` specifies `/docs/`, causing git to ignore all new documentation
- **Severity** High | **Confidence** CONFIRMED | **Section** DOCS
- **Locus** `.gitignore:64`
- **Invariant** Repository documentation directories must not be globally excluded by version control.
- **Reproduction** Create a new file `docs/new_guide.md` and run `git status`. Git ignores the file because line 64 of `.gitignore` specifies `/docs/`.
- **Why tests miss it** Existing files in `docs/` were tracked prior to the rule, masking that new files are ignored.
- **Fix** Remove `/docs/` from `.gitignore:64`.
- **Merged from** DOCS-07

---
