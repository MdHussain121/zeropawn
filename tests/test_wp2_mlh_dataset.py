"""WP2 remediation (audit 2026-12-06), S11: plies_left stream integrity gates.

- S11-F01: ``BinaryChessDataset.close()`` leaked the ``plies_left`` memmap (the
  only per-sample stream missing from the close list).
- S11-F02: ``plies_left.bin`` (the ADP-13 MLH target) was the only per-sample
  stream with no integrity gate: absent from ``ARRAY_DTYPES`` (no size check,
  no sha256 in the receipt), absent from ``verify_receipt``'s sidecar re-check,
  and accepted by both loaders with a soft ``st_size >= need`` check — a
  truncated stream silently disabled the MLH loss, trailing bytes were ignored,
  and a full-size corrupted stream trained on garbage unchecked.
"""

from __future__ import annotations

import io

import chess.pgn
import pytest

from python.data.build_dataset import process_pgn_game, save_dataset_split


TINY_PGN = (
    '[Event "tiny"]\n[Site "?"]\n[Date "2026.12.04"]\n[Round "1"]\n'
    '[White "A"]\n[Black "B"]\n[Result "1-0"]\n\n'
    "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0\n"
)


@pytest.fixture
def tiny_split(tmp_path):
    """A real split with the ADP-13 plies_left stream (6 positions)."""
    game = chess.pgn.read_game(io.StringIO(TINY_PGN))
    assert game is not None
    _gid, _split, positions = process_pgn_game(game)
    # Named "train" so receipt resolution (read_receipt/verify_receipt
    # candidate-root logic) treats it as a proper split directory.
    data_dir = tmp_path / "train"
    save_dataset_split(data_dir, positions, "train")
    assert (data_dir / "plies_left.bin").is_file()
    return data_dir


# ─────────────────────────────── S11-F01 ───────────────────────────────


def test_binary_dataset_close_releases_plies_left_memmap(tiny_split):
    """S11-F01: close() must release the plies_left memmap like every other."""
    from python.data.dataset import BinaryChessDataset

    dataset = BinaryChessDataset(tiny_split)
    assert dataset.plies_left is not None
    dataset.close()
    assert dataset.plies_left._mmap.closed, (
        "plies_left memmap leaked by BinaryChessDataset.close()"
    )


# ─────────────────────────────── S11-F02 ───────────────────────────────


def test_truncated_plies_left_fails_closed_disk_loader(tiny_split):
    """S11-F02: a truncated plies_left.bin must be a hard error, not a silent
    MLH-off (the exact silent-skip failure mode the codebase fails closed on)."""
    from python.data.dataset import BinaryChessDataset

    path = tiny_split / "plies_left.bin"
    raw = path.read_bytes()
    path.write_bytes(raw[:-2])  # one sample short

    with pytest.raises(ValueError, match="plies_left"):
        BinaryChessDataset(tiny_split)


def test_trailing_plies_left_bytes_fail_closed_disk_loader(tiny_split):
    """S11-F02: trailing bytes must be rejected (exact-size contract)."""
    from python.data.dataset import BinaryChessDataset

    path = tiny_split / "plies_left.bin"
    raw = path.read_bytes()
    path.write_bytes(raw + b"\x00\x00")

    with pytest.raises(ValueError, match="plies_left"):
        BinaryChessDataset(tiny_split)


def test_truncated_plies_left_fails_closed_gpu_loader(tiny_split):
    """S11-F02: the GPU-resident loader enforces the same exact-size gate."""
    from python.data.dataset import GpuResidentDataLoader

    path = tiny_split / "plies_left.bin"
    raw = path.read_bytes()
    path.write_bytes(raw[:-2])

    with pytest.raises(ValueError, match="plies_left"):
        GpuResidentDataLoader(tiny_split, batch_size=4, device="cpu")


def test_missing_plies_left_still_loads(tiny_split):
    """Legacy datasets (no plies_left.bin at all) keep loading; the key is
    simply absent (ADP-13 backward-compat contract)."""
    from python.data.dataset import BinaryChessDataset

    (tiny_split / "plies_left.bin").unlink()
    dataset = BinaryChessDataset(tiny_split)
    assert dataset.plies_left is None
    assert "plies_left" not in dataset[0]


def test_validate_split_checks_plies_left_size_and_identity(tiny_split):
    """S11-F02: validate_split must size-check and hash plies_left.bin."""
    from python.data.dataset_validation import validate_split

    report = validate_split(tiny_split, scan_planes="off", check_build_record=False)
    names = [c.name for c in report.results]
    assert "exact_size:plies_left.bin" in names
    assert "plies_left.bin" in report.file_identities

    # Truncate => structural FAIL with the exact-size check.
    path = tiny_split / "plies_left.bin"
    raw = path.read_bytes()
    path.write_bytes(raw[:-2])
    bad = validate_split(tiny_split, scan_planes="off", check_build_record=False)
    assert bad.has_fail
    failed = {c.name for c in bad.results if c.status.value == "fail"}
    assert "exact_size:plies_left.bin" in failed


def test_verify_receipt_binds_plies_left_sidecar(tiny_split):
    """S11-F02: a receipt that predates plies_left.bin must not certify a
    dataset whose loaders consume the stream (sidecar re-check)."""
    from python.data.dataset_validation import (
        read_receipt,
        validate_split,
        verify_receipt,
        write_receipt,
    )

    report = validate_split(tiny_split, scan_planes="full", check_build_record=False)
    assert report.overall == "pass"
    write_receipt(tiny_split.parent, {"train": report}, overall="pass")

    receipt = read_receipt(tiny_split)
    assert receipt is not None
    files = receipt.get("files", {})
    plies_left_keys = [k for k in files if k.endswith("plies_left.bin")]
    assert plies_left_keys, "receipt must record the plies_left identity"
    ok, reasons, _ = verify_receipt(tiny_split, deep=True)
    assert ok, f"clean receipt must verify: {reasons}"

    # Now simulate a pre-ADP-13 receipt: drop the plies_left identity. The
    # mutated receipt is passed explicitly (verify_receipt re-reads from disk
    # when no receipt is supplied).
    for k in plies_left_keys:
        files.pop(k)
    ok2, reasons2, _ = verify_receipt(tiny_split, deep=True, receipt=receipt)
    assert not ok2
    assert any("plies_left" in r for r in reasons2), reasons2
