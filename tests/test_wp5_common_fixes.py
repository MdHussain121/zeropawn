"""Regression tests for WP5 S15 common-library fixes (S15-F01, S15-F03, S15-F05)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest import mock

import pytest

from python.common import artifacts, hashio
from python.common.quarantine import QuarantineManager


# ---------------------------------------------------------------------------
# S15-F01: git_commit(short=False) must return a single-line commit hash
# ---------------------------------------------------------------------------

def test_s15_f01_git_commit_full_returns_single_line(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    full = hashio.git_commit(repo_root, short=False)
    assert "\n" not in full, f"Expected single-line hash, got {full!r}"
    assert len(full) == 40
    int(full, 16)

    short = hashio.git_commit(repo_root, short=True)
    assert "\n" not in short
    assert full.startswith(short)


# ---------------------------------------------------------------------------
# S15-F03: atomic_write_text / atomic_torch_save use unique per-writer tmp
# ---------------------------------------------------------------------------

def test_s15_f03_atomic_write_uses_unique_tmp_and_cleans_up_on_error(tmp_path: Path) -> None:
    target = tmp_path / "record.txt"
    stale_tmp = tmp_path / "record.txt.tmp"
    stale_tmp.write_text("unrelated-stale-tmp", encoding="utf-8")

    replaced_srcs: list[Path] = []
    real_replace = os.replace

    def spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        replaced_srcs.append(Path(src))
        real_replace(src, dst)

    with mock.patch("python.common.artifacts.os.replace", side_effect=spy_replace):
        artifacts.atomic_write_text(target, "hello\n")
        artifacts.atomic_write_text(target, "world\n")

    assert target.read_text(encoding="utf-8") == "world\n"
    # Pre-existing deterministic <name>.tmp must never be hijacked
    assert stale_tmp.read_text(encoding="utf-8") == "unrelated-stale-tmp"
    assert len(replaced_srcs) == 2
    assert replaced_srcs[0] != stale_tmp
    assert replaced_srcs[1] != stale_tmp
    assert replaced_srcs[0].name != replaced_srcs[1].name

    # Failed write must not leave stray temp files behind
    before = set(tmp_path.iterdir())
    with mock.patch("python.common.artifacts.os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            artifacts.atomic_write_text(target, "boom\n")
    after = set(tmp_path.iterdir())
    assert after == before


def test_s15_f03_atomic_torch_save_uses_unique_tmp_and_cleans_up(tmp_path: Path) -> None:
    target = tmp_path / "ckpt.pt"
    stale_tmp = tmp_path / "ckpt.pt.tmp"
    stale_tmp.write_bytes(b"stale")

    replaced_srcs: list[Path] = []
    real_replace = os.replace

    def spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        replaced_srcs.append(Path(src))
        real_replace(src, dst)

    with mock.patch("python.common.artifacts.os.replace", side_effect=spy_replace):
        artifacts.atomic_torch_save({"step": 1}, target)

    assert stale_tmp.read_bytes() == b"stale"
    assert len(replaced_srcs) == 1
    assert replaced_srcs[0] != stale_tmp

    before = set(tmp_path.iterdir())
    with mock.patch("python.common.artifacts.os.replace", side_effect=OSError("boom")):
        with pytest.raises(OSError, match="boom"):
            artifacts.atomic_torch_save({"step": 2}, target)
    after = set(tmp_path.iterdir())
    assert after == before


# ---------------------------------------------------------------------------
# S15-F05: verify_baseline_checkpoint compares full 64-char SHA-256
# ---------------------------------------------------------------------------

def test_s15_f05_verify_baseline_rejects_prefix_only_collision(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.pt"
    payload = b"forged-baseline-bytes"
    baseline.write_bytes(payload)
    actual_sha = hashlib.sha256(payload).hexdigest()

    # Construct an expected full hash that shares the 8-char prefix but differs later
    forged_expected = actual_sha[:8] + ("0" * 56 if actual_sha[8:] != "0" * 56 else "1" * 56)

    qm = QuarantineManager(repo_root=tmp_path)
    qm.baseline_checkpoint = baseline
    qm.expected_baseline_sha256 = forged_expected
    qm.expected_baseline_prefix = forged_expected[:8]

    ok, msg = qm.verify_baseline_checkpoint()
    assert not ok, f"Expected full SHA-256 mismatch to fail, but got ok=True ({msg})"
    assert "mismatch" in msg.lower()

    # Exact 64-char match must pass
    qm.expected_baseline_sha256 = actual_sha
    ok_full, msg_full = qm.verify_baseline_checkpoint()
    assert ok_full, msg_full
    assert msg_full == actual_sha
