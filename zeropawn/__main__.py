"""Entrypoint for python -m zeropawn."""

import sys
from pathlib import Path

# Add repo root to path when run as uninstalled module/script
_repo_root = Path(__file__).resolve().parent.parent
if (_repo_root / "python").is_dir() and str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from python.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
