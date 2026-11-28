"""Unit tests for model checkpoint acquisition, verification, and missing checkpoint handling."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from python.cli.commands_models import run_models_download
from python.cli.common import REPO_ROOT


def test_models_download_verify_only_nonexistent(tmp_path: Path):
    """--verify-only fails with exit code 1 if target file does not exist."""
    fake_path = tmp_path / "nonexistent.pt"
    args = argparse.Namespace(
        output=str(fake_path),
        verify_only=True,
        url=None,
    )
    ret = run_models_download(args)
    assert ret == 1


def test_models_download_verify_only_corrupted(tmp_path: Path):
    """--verify-only fails if file exists but has an invalid SHA-256 hash."""
    corrupt_file = tmp_path / "corrupt.pt"
    corrupt_file.write_bytes(b"corrupted model bytes")
    args = argparse.Namespace(
        output=str(corrupt_file),
        verify_only=True,
        url=None,
    )
    ret = run_models_download(args)
    assert ret == 1


def test_models_download_no_url_and_missing_file(tmp_path: Path):
    """Running download with network error returns 1 with helpful guidance."""
    import urllib.error

    target_file = tmp_path / "target.pt"
    args = argparse.Namespace(
        output=str(target_file),
        verify_only=False,
        url=None,
    )
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Network unreachable")):
        ret = run_models_download(args)
    assert ret == 1
    assert not target_file.exists()


def test_models_download_already_valid_skips_download(tmp_path: Path):
    """If target file already exists and matches a known valid hash, download is skipped (exit 0)."""
    # Audit 2026-11-28 W9 §d: the checks used to be silently conditional on
    # gitignored models/ artifacts (zero assertions on clean checkouts) — an
    # explicit skip keeps the environment dependence visible.
    scaled_ckpt = REPO_ROOT / "models" / "checkpoints_scaled" / "best_model.pt"
    finetuned_ckpt = REPO_ROOT / "models" / "checkpoints_finetune" / "best_model.pt"
    if not scaled_ckpt.is_file() or not finetuned_ckpt.is_file():
        pytest.skip(
            "gitignored models/ artifacts absent on this checkout "
            "(models/checkpoints_scaled|checkpoints_finetune/best_model.pt)"
        )

    args_scaled = argparse.Namespace(
        model="scaled",
        output=str(scaled_ckpt),
        verify_only=False,
        url=None,
    )
    assert run_models_download(args_scaled) == 0

    args_finetuned = argparse.Namespace(
        model="finetuned",
        output=str(finetuned_ckpt),
        verify_only=False,
        url=None,
    )
    assert run_models_download(args_finetuned) == 0


def test_models_download_verify_both(tmp_path: Path):
    """--model both --verify-only verifies both scaled and fine-tuned models if present."""
    args = argparse.Namespace(
        model="both",
        output=None,
        verify_only=True,
        url=None,
    )
    # Audit 2026-11-28 W9 §d: explicit skip instead of a silent conditional pass
    # when the gitignored models/ artifacts are absent.
    scaled_ckpt = REPO_ROOT / "models" / "checkpoints_scaled" / "best_model.pt"
    finetuned_ckpt = REPO_ROOT / "models" / "checkpoints_finetune" / "best_model.pt"
    if not (scaled_ckpt.is_file() and finetuned_ckpt.is_file()):
        pytest.skip(
            "gitignored models/ artifacts absent on this checkout "
            "(both checkpoints required for --model both --verify-only)"
        )
    assert run_models_download(args) == 0


def test_models_download_network_error_cleanup(tmp_path: Path):
    """Network failure cleans up temporary download file and returns 1."""
    dest_path = tmp_path / "failed_model.pt"
    # S6-02: --allow-superseded confirms the superseded-lineage acquisition so
    # this test exercises the network path (without it the download is refused
    # before any request is made).
    args = argparse.Namespace(
        output=str(dest_path),
        verify_only=False,
        url="https://mock.invalid.example/weights.pt",
        allow_superseded=True,
    )
    import urllib.error

    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Host not found")):
        ret = run_models_download(args)
    assert ret == 1
    assert not dest_path.exists()
    assert not dest_path.with_suffix(".tmp").exists()


def test_models_download_mocked_success(tmp_path: Path):
    """Successful download writes file atomically and verifies true cryptographic hash (ZC-140)."""
    dest_path = tmp_path / "downloaded_model.pt"
    test_content = b"MockedModelBytes"
    true_sha = hashlib.sha256(test_content).hexdigest().upper()

    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": str(len(test_content))}
    mock_resp.read.side_effect = [test_content, b""]
    mock_resp.__enter__.return_value = mock_resp

    from python.cli.commands_models import build_model_catalog

    mock_catalog = build_model_catalog()
    mock_catalog["scaled"]["sha256"] = true_sha

    args = argparse.Namespace(
        model="scaled",
        output=str(dest_path),
        verify_only=False,
        url="https://mock.example.com/best_model.pt",
        allow_superseded=True,
    )

    with (
        patch("python.cli.commands_models.build_model_catalog", return_value=mock_catalog),
        patch("urllib.request.urlopen", return_value=mock_resp),
    ):
        ret = run_models_download(args)

    assert ret == 0
    assert dest_path.is_file()
    assert dest_path.read_bytes() == test_content
    assert not dest_path.with_suffix(".tmp").exists()


def test_models_download_mocked_corrupted_payload_fails(tmp_path: Path):
    """Download fails and temporary files are cleaned up when payload hash mismatches (ZC-140)."""
    dest_path = tmp_path / "downloaded_model.pt"
    expected_content = b"MockedModelBytes"
    true_sha = hashlib.sha256(expected_content).hexdigest().upper()
    corrupted_content = b"corrupted payload"

    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": str(len(corrupted_content))}
    mock_resp.read.side_effect = [corrupted_content, b""]
    mock_resp.__enter__.return_value = mock_resp

    from python.cli.commands_models import build_model_catalog

    mock_catalog = build_model_catalog()
    mock_catalog["scaled"]["sha256"] = true_sha

    args = argparse.Namespace(
        model="scaled",
        output=str(dest_path),
        verify_only=False,
        url="https://mock.example.com/best_model.pt",
        allow_superseded=True,
    )

    with (
        patch("python.cli.commands_models.build_model_catalog", return_value=mock_catalog),
        patch("urllib.request.urlopen", return_value=mock_resp),
    ):
        ret = run_models_download(args)

    assert ret == 1
    assert not dest_path.exists()
    assert not dest_path.with_suffix(".tmp").exists()
