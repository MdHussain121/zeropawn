"""WP4 regression tests: S14-F01 / S14-F09 / S14-F10 / S15-F04.

* S14-F01 — verify_checkpoint_identity must not bless unknown registry
  statuses as 'verified' (fail-open catch-all removed).
* S14-F09 — a corrupt/truncated registry raises the module's actionable
  DefaultCheckpointError instead of a raw json.JSONDecodeError.
* S14-F10 — the multiple-designated-checkpoint tie-break sorts ids by their
  numeric component ('ckpt-100' beats 'ckpt-99'), matching the documented
  designation-order rule beyond the zero-padded scheme.
* S15-F04 — the ZC-095/ZC-010 disqualification screen stays fail-open for
  infrastructure failures but logs a WARNING instead of degrading silently.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from python.model.checkpoint_registry import (
    DefaultCheckpointError,
    compute_sha256,
    load_registry,
    resolve_default_checkpoint,
    verify_checkpoint_identity,
    write_registry,
)


def _ckpt(tmp_path: Path, name: str, payload: bytes = b"weights-bytes") -> Path:
    p = tmp_path / "models" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(payload)
    return p


# ───────────────────────────── S14-F01 ─────────────────────────────


class TestS14F01UnknownStatusFailClosed:
    @pytest.mark.parametrize("status", ["unverified", "deprecated", "superseded", "verifed"])
    def test_non_verified_status_is_not_blessed(self, tmp_path, status):
        ckpt = _ckpt(tmp_path, "ckpt.pt")
        write_registry(
            {
                "checkpoints": [
                    {
                        "id": "ckpt-01",
                        "file": "models/ckpt.pt",
                        "status": status,
                        "sha256": compute_sha256(ckpt),
                    }
                ]
            },
            tmp_path,
        )
        verdict = verify_checkpoint_identity(ckpt, repo_root=tmp_path)
        assert verdict["status"] != "verified"
        assert verdict["status"] == status

    def test_designated_warm_start_passthrough_not_blessed(self, tmp_path):
        """A designated_warm_start entry whose status is not 'verified' must
        not be reported as verified by every resume gate."""
        ckpt = _ckpt(tmp_path, "ckpt.pt")
        write_registry(
            {
                "checkpoints": [
                    {
                        "id": "ckpt-01",
                        "file": "models/ckpt.pt",
                        "status": "unverified",
                        "sha256": compute_sha256(ckpt),
                        "designated_warm_start": True,
                    }
                ]
            },
            tmp_path,
        )
        verdict = verify_checkpoint_identity(ckpt, repo_root=tmp_path)
        assert verdict["status"] == "unverified"
        assert verdict["designated_warm_start"] is True

    def test_genuinely_verified_entry_still_verified(self, tmp_path):
        ckpt = _ckpt(tmp_path, "ckpt.pt")
        write_registry(
            {
                "checkpoints": [
                    {
                        "id": "ckpt-01",
                        "file": "models/ckpt.pt",
                        "status": "verified",
                        "sha256": compute_sha256(ckpt),
                    }
                ]
            },
            tmp_path,
        )
        verdict = verify_checkpoint_identity(ckpt, repo_root=tmp_path)
        assert verdict["status"] == "verified"
        assert verdict["entry_id"] == "ckpt-01"


# ───────────────────────────── S14-F09 ─────────────────────────────


class TestS14F09CorruptRegistry:
    def test_load_registry_raises_actionable_error_for_torn_json(self, tmp_path):
        reg = tmp_path / "docs" / "checkpoint_registry.json"
        reg.parent.mkdir(parents=True)
        reg.write_text('{"checkpoints": [ {"id": ', encoding="utf-8")  # torn write
        with pytest.raises(DefaultCheckpointError) as excinfo:
            load_registry(tmp_path)
        assert "corrupt" in str(excinfo.value)
        assert str(reg) in str(excinfo.value)

    def test_resolver_fails_closed_on_corrupt_registry(self, tmp_path):
        reg = tmp_path / "docs" / "checkpoint_registry.json"
        reg.parent.mkdir(parents=True)
        reg.write_text(json.dumps({"checkpoints": "not-a-list"})[:20], encoding="utf-8")
        with pytest.raises(DefaultCheckpointError):
            resolve_default_checkpoint(repo_root=tmp_path, verify_hash=False)


# ───────────────────────────── S14-F10 ─────────────────────────────


class TestS14F10NumericTieBreak:
    def test_three_digit_id_beats_two_digit_id(self, tmp_path):
        """'ckpt-100' is designation-newer than 'ckpt-99' despite sorting
        before it lexicographically."""
        older = _ckpt(tmp_path, "older.pt", b"older-weights")
        newer = _ckpt(tmp_path, "newer.pt", b"newer-weights")
        older_sha = compute_sha256(older)
        newer_sha = compute_sha256(newer)
        write_registry(
            {
                "checkpoints": [
                    {
                        "id": "ckpt-99",
                        "file": "models/older.pt",
                        "status": "verified",
                        "sha256": older_sha,
                        "designated_warm_start": True,
                    },
                    {
                        "id": "ckpt-100",
                        "file": "models/newer.pt",
                        "status": "verified",
                        "sha256": newer_sha,
                        "designated_warm_start": True,
                    },
                ]
            },
            tmp_path,
        )
        resolution = resolve_default_checkpoint(repo_root=tmp_path, verify_hash=False)
        assert resolution.entry_id == "ckpt-100"

    def test_non_numeric_ids_still_resolve_deterministically(self, tmp_path):
        only = _ckpt(tmp_path, "only.pt")
        write_registry(
            {
                "checkpoints": [
                    {
                        "id": "release-candidate",
                        "file": "models/only.pt",
                        "status": "verified",
                        "sha256": compute_sha256(only),
                        "designated_warm_start": True,
                    }
                ]
            },
            tmp_path,
        )
        resolution = resolve_default_checkpoint(repo_root=tmp_path, verify_hash=False)
        assert resolution.entry_id == "release-candidate"


# ───────────────────────────── S15-F04 ─────────────────────────────


class TestS15F04ScreenDegradationWarns:
    def test_unreadable_registry_logs_warning_and_stays_fail_open(
        self, tmp_path, monkeypatch, caplog
    ):
        from python.common import quarantine as q

        ckpt = _ckpt(tmp_path, "m.pt")

        def broken_manager(*args, **kwargs):
            raise RuntimeError("registry unreadable (simulated torn state)")

        monkeypatch.setattr(q, "QuarantineManager", broken_manager)
        with caplog.at_level(logging.WARNING, logger="python.common.quarantine"):
            result = q.is_checkpoint_disqualified(ckpt, repo_root=tmp_path)
        assert result is False  # fail-open preserved
        assert any(
            "disqualification screen skipped" in rec.message.lower() for rec in caplog.records
        )

    def test_unhashable_file_logs_warning_and_stays_fail_open(
        self, tmp_path, monkeypatch, caplog
    ):
        from python.common import quarantine as q

        ckpt = _ckpt(tmp_path, "m.pt")
        monkeypatch.setattr(q, "compute_file_sha256", lambda *a, **k: "")
        with caplog.at_level(logging.WARNING, logger="python.common.quarantine"):
            result = q.is_checkpoint_disqualified(ckpt, repo_root=tmp_path)
        assert result is False
        assert any(
            "disqualification screen skipped" in rec.message.lower() for rec in caplog.records
        )

    def test_healthy_screen_still_detects_disqualified_hash(self, tmp_path, monkeypatch):
        from python.common import quarantine as q

        ckpt = _ckpt(tmp_path, "m.pt", b"disqualified-content")
        sha = q.compute_file_sha256(ckpt)

        class FakeManager:
            def __init__(self, *args, **kwargs):
                pass

            def is_disqualified_hash(self, s):
                return s == sha

        monkeypatch.setattr(q, "QuarantineManager", FakeManager)
        assert q.is_checkpoint_disqualified(ckpt, repo_root=tmp_path) is True
