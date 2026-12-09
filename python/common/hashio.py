"""Shared file-hashing and Git-revision helpers."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Optional, Union


def sha256_file(
    path: Union[str, Path],
    *,
    chunk_size: int = 1 << 20,
    max_bytes: Optional[int] = None,
) -> str:
    """Return the hex SHA-256 digest of *path*, optionally capped at *max_bytes*."""
    h = hashlib.sha256()
    bytes_read = 0
    with open(path, "rb") as fh:
        while True:
            to_read = chunk_size
            if max_bytes is not None:
                remaining = max_bytes - bytes_read
                if remaining <= 0:
                    break
                to_read = min(chunk_size, remaining)
            chunk = fh.read(to_read)
            if not chunk:
                break
            h.update(chunk)
            bytes_read += len(chunk)
    return h.hexdigest()


def git_commit(
    repo_root: Optional[Union[str, Path]] = None,
    *,
    short: bool = True,
    timeout: float = 5.0,
) -> str:
    """Return the current Git HEAD hash, or ``"unknown"`` when unavailable."""
    cmd = ["git"]
    if repo_root is not None:
        cmd.extend(["-C", str(repo_root)])
    cmd.append("rev-parse")
    if short:
        cmd.append("--short")
    cmd.append("HEAD")
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        lines = out.stdout.splitlines()
        text = lines[0].strip() if lines else ""
        return text if text else "unknown"
    except (OSError, ValueError, subprocess.SubprocessError):
        return "unknown"
