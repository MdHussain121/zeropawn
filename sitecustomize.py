"""Auto-configure ZeroPawn C++ extension and Windows DLL dependencies."""

import os

if os.environ.get("ZEROPAWN_SITECUSTOMIZE_ENABLE", "").strip().lower() in ("1", "true", "yes", "on"):
    try:
        import python  # noqa: F401
    except Exception:
        pass
