"""Root compatibility shim for chessrl_cpp -> python.chessrl_cpp."""

import sys
from pathlib import Path

# Ensure repo root is discoverable when loaded uninstalled
_repo_root = Path(__file__).resolve().parent
if (_repo_root / "python").is_dir() and str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from python.chessrl_cpp import *  # noqa: F401,F403
import python.chessrl_cpp as _shim


def __getattr__(name: str):
    return getattr(_shim, name)
