"""Comprehensive regression test suite for WP-M03-DATA remediation.

Covers:
- ZC-177: File size checks for game_ids.bin and plies.bin (N * sizeof(dtype))
- ZC-178: validate_split enforces schema_version existence
- ZC-179: _check_st_size enforces size % sample_stride == 0 (no trailing unaligned bytes)
- ZC-180: Harmonized memory layout across tiers (channels_last for both GPU and RAM)
- ZC-181: shuffle=False with sample_weights rejected on deterministic splits
- ZC-182: Multi-epoch loader advances generator permutation across epochs
- ZC-183: Opening dataset builder emits BuildRecord provenance (build_record.json)
- ZC-184: 5-token EPD parsing supports optional halfmove and fullmove fields
- ZC-185: Opening dataset builder closes memmaps before atomic rename on Windows
"""

from __future__ import annotations

import json
from pathlib import Path
import chess
import numpy as np
import pytest
import torch

from python.constants import NUM_ACTIONS, PLANES_SHAPE
from python.data.build_opening_dataset import build_opening_dataset
from python.data.dataset import (
    BinaryChessDataset,
    GpuResidentDataLoader,
    _check_st_size,
)
from python.data.dataset_contract import (
    BUILD_RECORD_NAME,
    CURRENT_SCHEMA_VERSION,
    MASK_PACKED_BYTES,
    SCHEMA_VERSION,
)
from python.data.dataset_validation import (
    CheckStatus,
    validate_split,
)
from python.data.fen_utils import (
    epd_to_fen,
    parse_epd,
)
from python.data.opening_corpus import (
    MoveEvidence,
    OpeningCorpus,
)


def _create_mock_dataset(
    d: Path,
    num_samples: int = 5,
    schema_version: str | None = CURRENT_SCHEMA_VERSION,
    split: str = "train",
) -> None:
    """Helper to populate a standard minimal dataset directory."""
    d.mkdir(parents=True, exist_ok=True)
    n = num_samples
    planes = np.zeros((n, *PLANES_SHAPE), dtype=np.float32)
    moves = np.arange(n, dtype=np.int16)
    outcomes = np.ones(n, dtype=np.uint8)  # 1 = draw
    game_ids = np.arange(1, n + 1, dtype=np.uint64)
    plies = np.full(n, 10, dtype=np.int16)
    stm = np.ones(n, dtype=np.uint8)

    planes.tofile(d / "planes.bin")
    moves.tofile(d / "moves.bin")
    outcomes.tofile(d / "outcomes.bin")
    game_ids.tofile(d / "game_ids.bin")
    plies.tofile(d / "plies.bin")
    stm.tofile(d / "stm.bin")

    metadata: dict[str, object] = {
        "num_samples": n,
        "planes_shape": list(PLANES_SHAPE),
        "split": split,
        "kind": "games",
        "role": "games_wdl",
    }
    if schema_version is not None:
        metadata["schema_version"] = schema_version
    with open(d / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


# ===========================================================================
# ZC-177: Missing file size checks for game_ids.bin and plies.bin
# ===========================================================================


def test_zc177_game_ids_and_plies_file_size_check(tmp_path: Path):
    """BinaryChessDataset must validate that game_ids.bin and plies.bin match N * sizeof(dtype)."""
    d = tmp_path / "ds_zc177"
    _create_mock_dataset(d, num_samples=6)

    # Clean dataset loads without issue
    ds = BinaryChessDataset(d)
    assert len(ds) == 6
    ds.close()

    # Truncate game_ids.bin by 4 bytes (expected 6 * 8 = 48 bytes, write 44)
    (d / "game_ids.bin").write_bytes(b"\x00" * 44)
    with pytest.raises(ValueError, match="game_ids.bin truncated"):
        BinaryChessDataset(d)

    # Restore game_ids.bin
    np.arange(1, 7, dtype=np.uint64).tofile(d / "game_ids.bin")

    # Truncate plies.bin by 2 bytes (expected 6 * 2 = 12 bytes, write 10)
    (d / "plies.bin").write_bytes(b"\x00" * 10)
    with pytest.raises(ValueError, match="plies.bin truncated"):
        BinaryChessDataset(d)


# ===========================================================================
# ZC-178: validate_split passes missing schema_version
# ===========================================================================


def test_zc178_validate_split_enforces_schema_version_existence(tmp_path: Path):
    """validate_split must fail closed when schema_version is missing from metadata.json."""
    d = tmp_path / "ds_zc178"
    _create_mock_dataset(d, num_samples=4, schema_version=None)

    report = validate_split(d, scan_planes="off", compute_hashes=False)
    assert report.overall == "fail"

    schema_checks = [r for r in report.results if r.name == "schema_version"]
    assert len(schema_checks) == 1
    assert schema_checks[0].status == CheckStatus.FAIL
    assert "missing required schema_version" in schema_checks[0].detail

    # Now add valid schema_version: must pass
    with open(d / "metadata.json", "r+", encoding="utf-8") as f:
        meta = json.load(f)
        meta["schema_version"] = SCHEMA_VERSION
        f.seek(0)
        json.dump(meta, f)
        f.truncate()

    report_ok = validate_split(d, scan_planes="off", compute_hashes=False)
    schema_ok = [r for r in report_ok.results if r.name == "schema_version"]
    assert len(schema_ok) == 1
    assert schema_ok[0].status == CheckStatus.PASS


# ===========================================================================
# ZC-179: _check_st_size allows trailing unaligned bytes
# ===========================================================================


def test_zc179_check_st_size_enforces_stride_alignment(tmp_path: Path):
    """_check_st_size must reject files with trailing unaligned bytes (size % stride != 0)."""
    p = tmp_path / "test_array.bin"

    # 10 bytes is not divisible by sample_stride=4
    p.write_bytes(b"\x00" * 10)
    with pytest.raises(ValueError, match="trailing unaligned bytes"):
        _check_st_size(p, expected_bytes=8, sample_stride=4)

    # 12 bytes is divisible by sample_stride=4
    p.write_bytes(b"\x00" * 12)
    _check_st_size(p, expected_bytes=8, sample_stride=4)  # No exception

    # In BinaryChessDataset: test unaligned moves.bin (2 bytes per item)
    d = tmp_path / "ds_zc179"
    _create_mock_dataset(d, num_samples=4)
    # Add 1 odd trailing byte to moves.bin (8 + 1 = 9 bytes)
    (d / "moves.bin").write_bytes(b"\x00" * 9)
    with pytest.raises(ValueError, match="trailing unaligned bytes"):
        BinaryChessDataset(d)


# ===========================================================================
# ZC-180: Harmonize memory layout across tiers (channels_last)
# ===========================================================================


def test_zc180_harmonized_channels_last_across_tiers(tmp_path: Path):
    """Host RAM spillover and GPU resident buffers must both be torch.channels_last."""
    d = tmp_path / "ds_zc180"
    _create_mock_dataset(d, num_samples=10)

    # Force CPU device so all samples spill over to host RAM
    loader = GpuResidentDataLoader(d, batch_size=4, device="cpu", max_gpu_memory_gb=0.0)
    assert loader.spillover_count == 10
    assert loader.ram_planes is not None
    assert loader.ram_planes.is_contiguous(memory_format=torch.channels_last)

    # Batches emitted from host RAM must also maintain channels_last
    batch = next(iter(loader))
    assert batch["planes"].is_contiguous(memory_format=torch.channels_last)
    loader.close()


# ===========================================================================
# ZC-181: shuffle=False overridden when sample_weights is provided
# ===========================================================================


def test_zc181_shuffle_false_rejects_sample_weights(tmp_path: Path):
    """shuffle=False must reject weighted sampling on deterministic validation splits."""
    d = tmp_path / "ds_zc181"
    _create_mock_dataset(d, num_samples=8)

    # Initializing with tactics_ratio and shuffle=False must fail
    with pytest.raises(ValueError, match="Weighted sampling via tactics_ratio requires shuffle=True"):
        GpuResidentDataLoader(d, batch_size=4, shuffle=False, tactics_ratio=0.5, device="cpu")

    # Manually setting sample_weights on an un-shuffled loader must be rejected during iteration
    loader = GpuResidentDataLoader(d, batch_size=4, shuffle=False, device="cpu")
    loader.sample_weights = torch.ones(8, dtype=torch.float32)
    with pytest.raises(ValueError, match="reject weighted sampling on deterministic validation splits"):
        next(iter(loader))
    loader.close()


# ===========================================================================
# ZC-182: Multi-epoch loop repeats epoch 0 permutation when generator not advanced
# ===========================================================================


def test_zc182_multi_epoch_generator_advances_permutation(tmp_path: Path):
    """Seeded GpuResidentDataLoader must produce distinct permutations across epochs."""
    d = tmp_path / "ds_zc182"
    _create_mock_dataset(d, num_samples=100)

    loader = GpuResidentDataLoader(d, batch_size=10, shuffle=True, seed=42, device="cpu")

    # Epoch 0: collect all indices
    epoch0_moves = [batch["move"].clone() for batch in loader]
    # Epoch 1 without manual set_epoch call: must advance automatically
    epoch1_moves = [batch["move"].clone() for batch in loader]

    # Must NOT repeat epoch 0 permutation
    assert not torch.equal(epoch0_moves[0], epoch1_moves[0]), "Epoch 1 repeated Epoch 0 permutation!"

    # Calling loader.set_epoch(0) explicitly must reliably reproduce epoch 0
    loader.set_epoch(0)
    epoch0_replay_moves = [batch["move"].clone() for batch in loader]
    assert torch.equal(epoch0_moves[0], epoch0_replay_moves[0]), "set_epoch(0) failed to reproduce epoch 0"

    # Calling loader.set_epoch(1) explicitly must reproduce epoch 1
    loader.set_epoch(1)
    epoch1_replay_moves = [batch["move"].clone() for batch in loader]
    assert torch.equal(epoch1_moves[0], epoch1_replay_moves[0]), "set_epoch(1) failed to reproduce epoch 1"
    loader.close()


# ===========================================================================
# ZC-183: Opening dataset builder emits BuildRecord provenance
# ===========================================================================


def test_zc183_opening_dataset_builder_emits_build_record(tmp_path: Path):
    """build_opening_dataset must write build_record.json with full provenance upon completion."""
    corpus = OpeningCorpus(min_game_frequency=1)
    board = chess.Board()
    pos = corpus.get_or_create_position(board, ply=2, name="Starting Position", eco="A00")
    pos.moves["e2e4"] = MoveEvidence(
        uci="e2e4", san="e4", qualification="frequency", frequency=10, distinct_game_ids={"g1", "g2"}
    )

    out_dir = tmp_path / "opening_dataset"
    summary = build_opening_dataset(corpus, out_dir, val_ratio=0.5, seed=42)

    assert (out_dir / BUILD_RECORD_NAME).is_file(), "build_record.json not emitted by opening builder!"

    with open(out_dir / BUILD_RECORD_NAME, "r", encoding="utf-8") as f:
        rec = json.load(f)

    assert rec["builder"] == "python.data.build_opening_dataset.build_opening_dataset"
    assert rec["schema_version"] == SCHEMA_VERSION
    assert "counts" in rec
    assert rec["counts"]["total_samples"] == summary["total_samples"]

    # Verify both splits include schema_version in metadata
    for split in ("train", "val"):
        meta_file = out_dir / split / "metadata.json"
        assert meta_file.is_file()
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta.get("schema_version") == CURRENT_SCHEMA_VERSION


# ===========================================================================
# ZC-184: 5-token EPD strings crash ingest_epd
# ===========================================================================


def test_zc184_epd_parsing_5_token_and_ingest_epd(tmp_path: Path):
    """EPD parsing and ingest_epd must support 4-token, 5-token, and 6-token representations."""
    # 1. 4-token EPD (no halfmove, no fullmove)
    epd4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3"
    fen4 = epd_to_fen(epd4)
    assert fen4 == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"

    # 2. 5-token EPD (halfmove clock provided, no fullmove)
    epd5 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 7"
    fen5 = epd_to_fen(epd5)
    assert fen5 == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 7 1"

    # 3. 5-token EPD with operation string
    epd5_op = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 5 ; id "King Pawn";'
    fen5_op, ops = parse_epd(epd5_op)
    assert fen5_op == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 5 1"
    assert ops.get("id") == "King Pawn"

    # 4. Ingest into OpeningCorpus via ingest_epd from file
    epd_file = tmp_path / "test_openings.epd"
    epd_lines = [
        'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 ; id "e4";\n',
        'rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 3 ; id "d4";\n',
        'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - ; id "start";\n',
    ]
    epd_file.write_text("".join(epd_lines), encoding="utf-8")

    corpus = OpeningCorpus()
    n_ingested = corpus.ingest_epd(epd_file)
    assert n_ingested == 3
    assert len(corpus.positions) == 3


# ===========================================================================
# ZC-185: Memmap handle leak on Windows in opening dataset builder
# ===========================================================================


def test_zc185_memmap_handles_closed_before_atomic_rename(tmp_path: Path):
    """Opening dataset builder must explicitly close memmaps so files can be renamed on Windows."""
    corpus = OpeningCorpus(min_game_frequency=1)
    board = chess.Board()
    pos = corpus.get_or_create_position(board, ply=1, name="Starting Position", eco="A00")
    pos.moves["e2e4"] = MoveEvidence(
        uci="e2e4", san="e4", qualification="frequency", frequency=10, distinct_game_ids={"g1"}
    )

    out_dir = tmp_path / "book_leak_test"
    build_opening_dataset(corpus, out_dir, val_ratio=0.0, seed=1)

    # If memmaps were held open, Windows would raise PermissionError (WinError 32)
    train_planes = out_dir / "train" / "planes.bin"
    assert train_planes.is_file()

    # Rename should succeed without permission error
    renamed = out_dir / "train" / "planes_renamed.bin"
    train_planes.rename(renamed)
    assert renamed.is_file()
    renamed.rename(train_planes)
