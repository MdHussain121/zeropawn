# Brief for WP-M16-PKG-DOCS

## ZC-257
- **Title**: `sitecustomize.py` executes on startup in repo, mutating environment
- **Location**: ``sitecustomize.py:1-6``
- **Subsystem**: PKG
- **Details & Fix**: `sitecustomize.py` executes on startup in repo, mutating environment. *Fix*: Gate logic behind explicit environment variable check.

## ZC-258
- **Title**: Compatibility shim excluded from wheel, breaking legacy import contract
- **Location**: ``chessrl_cpp.py:1-8``
- **Subsystem**: PKG
- **Details & Fix**: Compatibility shim excluded from wheel, breaking legacy import contract. *Fix*: Include `chessrl_cpp.py` in `py-modules`.

## ZC-259
- **Title**: `python -m zeropawn` outside repo root does not add repo root to `sys.path`
- **Location**: ``zeropawn/__main__.py:3-4``
- **Subsystem**: PKG
- **Details & Fix**: `python -m zeropawn` outside repo root does not add repo root to `sys.path`. *Fix*: Add repo root to `sys.path` when uninstalled.

## ZC-260
- **Title**: Package installs under namespace `python`, polluting global namespace
- **Location**: ``pyproject.toml:56-59``
- **Subsystem**: PKG
- **Details & Fix**: Package installs under namespace `python`, polluting global namespace. *Fix*: Move `python/` contents into `zeropawn/`.
