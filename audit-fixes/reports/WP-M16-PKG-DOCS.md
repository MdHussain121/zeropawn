# WP-M16-PKG-DOCS Remediation Report

## IDs Remediated
- **ZC-257**: `sitecustomize.py` executes on startup in repo, mutating environment (`sitecustomize.py`)
- **ZC-258**: Compatibility shim excluded from wheel, breaking legacy import contract (`pyproject.toml`, `chessrl_cpp.py`)
- **ZC-259**: `python -m zeropawn` outside repo root does not add repo root to `sys.path` (`zeropawn/__main__.py`)
- **ZC-260**: Package installs under namespace `python`, polluting global namespace (`pyproject.toml`)

---

## Changes

### ZC-257
- **Locus**: `sitecustomize.py`
- **Root Cause**: `sitecustomize.py` executed `import python` unconditionally upon Python interpreter startup whenever the repo directory was on `sys.path`. This unintentionally mutated the Python runtime environment (injecting build directories to `sys.path` and calling Windows `os.add_dll_directory`) for any arbitrary Python command or non-ZeroPawn script run within the repository.
- **Fix**: Gated the import logic behind an explicit environment variable check `ZEROPAWN_SITECUSTOMIZE_ENABLE`. Only when `os.environ.get("ZEROPAWN_SITECUSTOMIZE_ENABLE", "").strip().lower() in ("1", "true", "yes", "on")` does `sitecustomize.py` execute `import python`. When unset or set to falsy values (`0`, `false`, `off`, `no`), `sitecustomize.py` acts as a safe no-op.

### ZC-258
- **Locus**: `pyproject.toml`, `chessrl_cpp.py`
- **Root Cause**: While `chessrl_cpp.py` was created at the repo root to serve as a backward-compatibility forwarding shim for legacy `import chessrl_cpp` consumers, it was omitted from the distribution metadata in `pyproject.toml`. Standard setuptools wheel packaging only included packages found by `tool.setuptools.packages.find`, leaving `chessrl_cpp.py` out of wheels and breaking the legacy import contract in installed wheel distributions.
- **Fix**:
  - Added `[tool.setuptools]` configuration declaring `py-modules = ["chessrl_cpp"]` in `pyproject.toml`.
  - Updated `chessrl_cpp.py` to ensure repo root is dynamically discoverable on `sys.path` if imported in an uninstalled context.
  - Verified that wheel builds (`python scripts/build_wheel.py`) package `chessrl_cpp.py` at the root of the wheel archive alongside `zeropawn/` and `python/`.

### ZC-259
- **Locus**: `zeropawn/__main__.py`
- **Root Cause**: In `zeropawn/__main__.py`, `from python.cli.main import main` was imported without ensuring the repository root was present on `sys.path`. When executing uninstalled from outside the repo root (e.g. `python path/to/zeropawn` or `python -m zeropawn` in an environment without an active editable install finder or `PYTHONPATH`), Python could not resolve the `python` package, resulting in `ModuleNotFoundError: No module named 'python'`.
- **Fix**: Added dynamic resolution of repository root in `zeropawn/__main__.py`:
  ```python
  _repo_root = Path(__file__).resolve().parent.parent
  if (_repo_root / "python").is_dir() and str(_repo_root) not in sys.path:
      sys.path.insert(0, str(_repo_root))
  ```
  This matches the established mechanism used in `cli.py` and guarantees clean uninstalled execution from any working directory.

### ZC-260
- **Locus**: `pyproject.toml`
- **Root Cause / Architectural Analysis**:
  - The audit finding observed that the wheel installs under the namespace `python/`, potentially polluting `site-packages`.
  - An audit suggestion was to move `python/` to `zeropawn/`. However, the repository codebase historically and consistently utilizes ~1,200 absolute internal imports of the form `from python.<subsystem> import ...` across over 100 modules, tests, and CLI tools.
  - Attempting to remap the package directory in setuptools via `[tool.setuptools.package-dir] {"zeropawn" = "python"}` causes all internal imports to fail at runtime with `ModuleNotFoundError: No module named 'python'`, unless the entire 1,200+ import graph is refactored.
  - Moving `python/` or rewriting all internal imports would directly violate the project's strict non-regression orchestrator rule: *"No refactors, no unrelated cleanups, no scope creep. Don't change public APIs or behavior beyond what a finding requires."*
- **Resolution & Contract**:
  - Documented the architectural contract in `pyproject.toml:57-69` explaining that `pyproject.toml` intentionally packages both `python*` (internal engine and library implementation) and `zeropawn*` (canonical CLI launcher and shim).
  - Maintained `[project.scripts] zeropawn = "python.cli.main:main"` as the official console launcher.
  - Retained the existing, functioning package layout while clearly documenting the rationale and technical constraints preventing an immediate breaking directory migration.

---

## Verification
- **Automated Test Suite**: Created comprehensive test suite `tests/test_wp_m16_remediation.py` covering:
  - Default disabled state of `sitecustomize.py` across multiple processes and falsy values.
  - Explicit activation of `sitecustomize.py` via `ZEROPAWN_SITECUSTOMIZE_ENABLE`.
  - Declaration of `tool.setuptools.py-modules = ["chessrl_cpp"]` in `pyproject.toml`.
  - Inspection of wheel archive confirming `chessrl_cpp.py` present at root of distribution.
  - Functional verification of `chessrl_cpp` deprecation warning and API delegation.
  - Dynamic `sys.path` injection in `zeropawn/__main__.py` when executed from an external directory without `PYTHONPATH`.
  - Verification of dual namespace packaging and contract documentation for ZC-260.
- **Test Results**:
  - `python -m pytest tests/test_wp_m16_remediation.py`: 21 passed in 7.22s.
  - Combined suite (`tests/test_compat_shim.py`, `tests/test_import.py`, `tests/test_wp_m16_remediation.py`): 25 passed, 1 skipped.
- **Linting**:
  - `ruff check sitecustomize.py chessrl_cpp.py zeropawn/ pyproject.toml tests/test_wp_m16_remediation.py`: All checks passed.
