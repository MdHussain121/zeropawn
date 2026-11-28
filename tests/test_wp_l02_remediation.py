"""Comprehensive unit and integration test suite for Work Package WP-L02-DATA-CONTRACT.

Verifies fixes for:
- ZC-268: Canonical bytes_per_sample constant in constants.py and dataset_contract.py.
- ZC-270: masks.bin included in OPTIONAL_ARRAYS contract in dataset_contract.py.
- ZC-271: build_puzzle_dataset.py references SCHEMA_VERSION from contract.
- ZC-272: GpuResidentDataLoader validates file sizes with _check_st_size.
- ZC-273: Rating filter strictly rejects novice and unrated games.
- ZC-274: UTF-8 BOM handling in PGN stream opening and download text helpers.
- ZC-275: _record_source_manifest hashes full file in chunks instead of first 1MB only.
- ZC-276: Opening line frequencies accumulate via sum across collections and corpora.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import chess
import numpy as np
import pytest

from python.constants import BYTES_PER_SAMPLE, NUM_PLANES, PLANES_SHAPE, bytes_per_sample as const_bytes_per_sample, SCHEMA_VERSION as CONST_SCHEMA_VERSION
from python.data.dataset_contract import (
    OPTIONAL_ARRAYS,
    REQUIRED_ARRAYS,
    SCHEMA_VERSION,
    STM_BYTES_PER_SAMPLE,
    bytes_per_sample,
)
from python.data.build_puzzle_dataset import _write_dataset_split
from python.data.dataset import GpuResidentDataLoader
from python.data.filter import is_rating_above_threshold, open_input_stream
from python.data.opening_corpus import OpeningCorpus, canonical_position_key
from python.train.opening_run_manifest import _record_source_manifest as manifest_record_source


# =====================================================================
# ZC-268: Canonical bytes_per_sample contract
# =====================================================================
def test_zc_268_canonical_bytes_per_sample():
    """Verify canonical sample size constant in constants.py and dataset_contract.py."""
    # Canonical record layout:
    # float32 planes: NUM_PLANES * 8 * 8 * 4
    # int16 moves: 2
    # uint8 outcome: 1
    # uint64 game_id: 8
    # int16 ply: 2
    # uint8 stm: 1
    expected_sample_bytes = NUM_PLANES * 8 * 8 * 4 + 2 + 1 + 8 + 2 + STM_BYTES_PER_SAMPLE
    assert BYTES_PER_SAMPLE == expected_sample_bytes
    assert const_bytes_per_sample == expected_sample_bytes
    assert bytes_per_sample() == expected_sample_bytes
    assert bytes_per_sample() == BYTES_PER_SAMPLE

    # Required arrays all match the fields counted in bytes_per_sample
    expected_arrays = ("planes.bin", "moves.bin", "outcomes.bin", "game_ids.bin", "plies.bin", "stm.bin")
    assert REQUIRED_ARRAYS == expected_arrays


# =====================================================================
# ZC-270: masks.bin in OPTIONAL_ARRAYS
# =====================================================================
def test_zc_270_masks_bin_in_optional_arrays():
    """Verify masks.bin is explicitly included in OPTIONAL_ARRAYS contract."""
    assert "masks.bin" in OPTIONAL_ARRAYS
    assert "value_targets.bin" in OPTIONAL_ARRAYS
    assert "policy_targets.bin" in OPTIONAL_ARRAYS
    assert "dtz_targets.bin" in OPTIONAL_ARRAYS


# =====================================================================
# ZC-271: build_puzzle_dataset references SCHEMA_VERSION
# =====================================================================
def test_zc_271_build_puzzle_dataset_schema_version(tmp_path: Path):
    """Verify build_puzzle_dataset outputs SCHEMA_VERSION from contract."""
    assert CONST_SCHEMA_VERSION == SCHEMA_VERSION

    split_dir = tmp_path / "train"
    split_dir.mkdir(parents=True)

    # Invoke _write_dataset_split with empty samples to inspect metadata.json
    _write_dataset_split(split_dir, samples=[], split_name="train")

    meta_path = split_dir / "metadata.json"
    assert meta_path.is_file()

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["schema_version"] == "1.1"


# =====================================================================
# ZC-272: GpuResidentDataLoader validates file sizes with _check_st_size
# =====================================================================
def test_zc_272_gpu_resident_data_loader_size_validation(tmp_path: Path):
    """Verify GpuResidentDataLoader checks sizes on value_targets and outcomes."""
    num_samples = 10
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()

    # Create metadata
    meta = {
        "num_samples": num_samples,
        "planes_shape": list(PLANES_SHAPE),
        "split": "train",
        "kind": "games_wdl",
        "schema_version": SCHEMA_VERSION,
    }
    with open(data_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    # Valid required arrays
    plane_stride = NUM_PLANES * 8 * 8 * 4
    (data_dir / "planes.bin").write_bytes(b"\x00" * (num_samples * plane_stride))
    (data_dir / "moves.bin").write_bytes(b"\x00" * (num_samples * 2))
    (data_dir / "plies.bin").write_bytes(b"\x00" * (num_samples * 2))

    # 1. Truncated value_targets.bin should trigger ValueError
    (data_dir / "value_targets.bin").write_bytes(b"\x00" * 10)  # truncated
    (data_dir / "outcomes.bin").write_bytes(b"\x00" * num_samples)

    with pytest.raises(ValueError, match="value_targets.bin truncated"):
        GpuResidentDataLoader(data_dir=data_dir, device="cpu")

    # 2. Fix value_targets but truncate outcomes.bin
    (data_dir / "value_targets.bin").write_bytes(b"\x00" * (num_samples * 3 * 4))
    (data_dir / "outcomes.bin").write_bytes(b"\x00" * (num_samples - 1))  # truncated

    with pytest.raises(ValueError, match="outcomes.bin truncated"):
        GpuResidentDataLoader(data_dir=data_dir, device="cpu")

    # 3. Unaligned value_targets should trigger ValueError
    (data_dir / "outcomes.bin").write_bytes(b"\x00" * num_samples)
    (data_dir / "value_targets.bin").write_bytes(b"\x00" * (num_samples * 3 * 4 + 3))

    with pytest.raises(ValueError, match="trailing unaligned bytes"):
        GpuResidentDataLoader(data_dir=data_dir, device="cpu")

    # 4. Valid sizes should pass size checks cleanly
    (data_dir / "value_targets.bin").write_bytes(b"\x00" * (num_samples * 3 * 4))
    loader = GpuResidentDataLoader(data_dir=data_dir, device="cpu")
    assert loader.num_samples == num_samples


# =====================================================================
# ZC-273: Rating filter strictly rejects novice and unrated games
# =====================================================================
def test_zc_273_rating_filter_strictly_rejects_unrated_and_novice(tmp_path: Path):
    """Verify is_rating_above_threshold rejects missing, '?', 0, and below-threshold ratings."""
    threshold = 2200

    # Both valid master ratings
    assert is_rating_above_threshold({"WhiteElo": "2400", "BlackElo": "2350"}, threshold) is True
    assert is_rating_above_threshold({"WhiteElo": "2200", "BlackElo": "2200"}, threshold) is True

    # One player below threshold
    assert is_rating_above_threshold({"WhiteElo": "2400", "BlackElo": "2199"}, threshold) is False
    assert is_rating_above_threshold({"WhiteElo": "1500", "BlackElo": "2500"}, threshold) is False

    # Unrated or question mark
    assert is_rating_above_threshold({"WhiteElo": "2400", "BlackElo": "?"}, threshold) is False
    assert is_rating_above_threshold({"WhiteElo": "?", "BlackElo": "2400"}, threshold) is False
    assert is_rating_above_threshold({"WhiteElo": "?", "BlackElo": "?"}, threshold) is False

    # Missing rating headers
    assert is_rating_above_threshold({"WhiteElo": "2400"}, threshold) is False
    assert is_rating_above_threshold({"BlackElo": "2400"}, threshold) is False
    assert is_rating_above_threshold({}, threshold) is False

    # Zero or negative ratings
    assert is_rating_above_threshold({"WhiteElo": "0", "BlackElo": "2500"}, threshold) is False
    assert is_rating_above_threshold({"WhiteElo": "0", "BlackElo": "0"}, threshold=0) is False

    # Test OpeningCorpus.ingest_pgn with rating filter
    pgn_text = """[Event "Rated Game 1"]
[WhiteElo "2400"]
[BlackElo "2300"]

1. e4 e5 2. Nf3 Nc6 *

[Event "Novice Game 2"]
[WhiteElo "2400"]
[BlackElo "1400"]

1. d4 d5 2. c4 e6 *

[Event "Unrated Game 3"]
[WhiteElo "2400"]
[BlackElo "?"]

1. c4 c5 *
"""
    pgn_file = tmp_path / "test_corpus.pgn"
    pgn_file.write_text(pgn_text, encoding="utf-8")
    corpus = OpeningCorpus(min_game_frequency=1)
    ingested = corpus.ingest_pgn(pgn_file, min_elo=2200)
    # Only Game 1 should be ingested; Game 2 (1400) and Game 3 (unrated) must be rejected
    assert ingested == 1


# =====================================================================
# ZC-274: UTF-8 BOM handling in PGN stream opening and download
# =====================================================================
def test_zc_274_utf8_bom_handling(tmp_path: Path):
    """Verify that opening PGN streams with UTF-8 BOM does not corrupt headers."""
    pgn_content = '[Event "Rated Tournament"]\n[WhiteElo "2500"]\n[BlackElo "2450"]\n\n1. e4 e5 *\n'
    bom_pgn_bytes = b"\xef\xbb\xbf" + pgn_content.encode("utf-8")

    bom_file = tmp_path / "game_with_bom.pgn"
    bom_file.write_bytes(bom_pgn_bytes)

    # 1. Test open_input_stream automatically strips UTF-8 BOM
    with open_input_stream(str(bom_file)) as stream:
        first_line = stream.readline()
        # Without BOM stripping, first_line would be '\ufeff[Event "Rated Tournament"]\n'
        # which fails first_line.startswith('[')
        assert first_line.startswith("[Event")
        assert not first_line.startswith("\ufeff")

    # 2. Test filter stream processing with BOM file
    from python.data.filter import stream_pgn_raw_games
    with open_input_stream(str(bom_file)) as stream:
        raw_games = list(stream_pgn_raw_games(stream))
        assert len(raw_games) == 1
        assert raw_games[0].startswith("[Event")


# =====================================================================
# ZC-275: _record_source_manifest hashes full file in chunks (>1MB)
# =====================================================================
def test_zc_275_record_source_manifest_full_chunked_hash(tmp_path: Path):
    """Verify that _record_source_manifest hashes beyond the first 1MB of large files."""
    # Create a 2MB file
    size_2mb = 2 * 1024 * 1024
    content1 = bytearray(b"A" * size_2mb)
    content2 = bytearray(b"A" * size_2mb)
    # Modify a single byte in the 2nd megabyte (offset 1.5MB)
    content2[int(1.5 * 1024 * 1024)] = ord("B")

    file1 = tmp_path / "source1.bin"
    file2 = tmp_path / "source2.bin"
    file1.write_bytes(content1)
    file2.write_bytes(content2)

    # 1. In OpeningCorpus
    corpus = OpeningCorpus()
    corpus._record_source_manifest("source1", file1, count=100)
    corpus._record_source_manifest("source2", file2, count=100)

    rec1 = corpus.sources_manifest["source1"]
    rec2 = corpus.sources_manifest["source2"]

    assert rec1["size_bytes"] == size_2mb
    assert rec2["size_bytes"] == size_2mb
    # With full hashing, the digests must differ even though the first 1MB was identical!
    assert rec1["sha256"] != rec2["sha256"]
    assert rec1["sha256"] == hashlib.sha256(content1).hexdigest()
    assert rec2["sha256"] == hashlib.sha256(content2).hexdigest()

    # 2. In opening_run_manifest
    m_rec1 = manifest_record_source("source1", file1, count=100)
    m_rec2 = manifest_record_source("source2", file2, count=100)
    assert m_rec1["sha256"] != m_rec2["sha256"]
    assert m_rec1["sha256"] == hashlib.sha256(content1).hexdigest()


# =====================================================================
# ZC-276: Opening line frequencies accumulate via sum across collections
# =====================================================================
def test_zc_276_frequency_accumulates_via_sum():
    """Verify line frequency accumulation adds counts (sum) rather than max."""
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")

    corpus = OpeningCorpus()
    # Ingest same move with count 5 from collection A
    corpus.add_position_move(board, move, game_id="game_1", source="coll_A", count=5)
    ev = corpus.positions[canonical_position_key(board)].moves["e2e4"]
    assert ev.frequency == 5

    # Ingest same move with count 3 from collection B
    corpus.add_position_move(board, move, game_id="game_2", source="coll_B", count=3)
    # Should accumulate by sum: 5 + 3 = 8 (not max(5, 3) = 5)
    assert ev.frequency == 8

    # Test merge_corpus sums frequencies across corpora
    corpus2 = OpeningCorpus()
    corpus2.add_position_move(board, move, game_id="game_3", source="coll_C", count=10)

    corpus.merge_corpus(corpus2)
    ev_merged = corpus.positions[canonical_position_key(board)].moves["e2e4"]
    # 8 + 10 = 18
    assert ev_merged.frequency == 18
    assert "coll_A" in ev_merged.sources
    assert "coll_B" in ev_merged.sources
    assert "coll_C" in ev_merged.sources
    assert len(ev_merged.distinct_game_ids) == 3


# =====================================================================
# NEW-BUG-1 (audit 2026-11-28 w3): merge_corpus must not read undeclared
# MoveEvidence.stockfish_depth — merging a corpus with a Stockfish-evaluated
# move used to raise AttributeError.
# =====================================================================
def test_merge_corpus_stockfish_evaluated_move_merges_without_undeclared_depth():
    """Merging a corpus containing a Stockfish-evaluated move copies eval fields."""
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")

    source = OpeningCorpus()
    source.add_position_move(board, move, game_id="game_sf", source="sf_coll", count=1)
    ev = source.positions[canonical_position_key(board)].moves["e2e4"]
    ev.stockfish_evaluated = True
    ev.stockfish_cp = 42.0
    ev.stockfish_mate = None
    ev.stockfish_sound = True

    target = OpeningCorpus()
    target.merge_corpus(source)  # raised AttributeError before the fix
    merged = target.positions[canonical_position_key(board)].moves["e2e4"]
    assert merged.stockfish_evaluated is True
    assert merged.stockfish_cp == 42.0
    assert merged.stockfish_sound is True
    # The undeclared attribute must not be planted on the merged evidence.
    assert not hasattr(merged, "stockfish_depth")
    # Serialization consistency: to_dict never exposes a depth field.
    assert "stockfish_depth" not in merged.to_dict()


# =====================================================================
# NEW-BUG-3 (audit 2026-11-28 w3): GpuResidentDataLoader must warn loudly
# when a dataset carries a valid dtz_targets.bin it will not stream.
# =====================================================================
def test_gpu_loader_warns_on_valid_dtz_stream(tmp_path: Path, caplog):
    """A dataset with a valid (non-all-NaN) dtz_targets.bin loaded through the
    GPU loader must produce a LOUD parity-gap warning, not silence."""
    import logging

    num_samples = 10
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    meta = {
        "num_samples": num_samples,
        "planes_shape": list(PLANES_SHAPE),
        "split": "train",
        "kind": "games_wdl",
        "schema_version": SCHEMA_VERSION,
    }
    with open(data_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    plane_stride = NUM_PLANES * 8 * 8 * 4
    (data_dir / "planes.bin").write_bytes(b"\x00" * (num_samples * plane_stride))
    (data_dir / "moves.bin").write_bytes(b"\x00" * (num_samples * 2))
    (data_dir / "plies.bin").write_bytes(b"\x00" * (num_samples * 2))
    (data_dir / "outcomes.bin").write_bytes(b"\x00" * num_samples)
    (data_dir / "value_targets.bin").write_bytes(b"\x00" * (num_samples * 3 * 4))

    # Valid dtz stream: float32 with real (non-NaN) values.
    dtz = np.arange(num_samples, dtype=np.float32)
    dtz.tofile(data_dir / "dtz_targets.bin")

    with caplog.at_level(logging.WARNING, logger="python.data.dataset"):
        GpuResidentDataLoader(data_dir=data_dir, device="cpu")
    assert any("dtz" in r.message.lower() and "parity" in r.message.lower() for r in caplog.records), (
        "GPU loader must warn loudly when it will not stream a valid dtz_targets.bin"
    )


def test_gpu_loader_quiet_on_legacy_all_nan_dtz(tmp_path: Path, caplog):
    """A legacy all-NaN dtz_targets.bin (SY-04) carries no DTZ information —
    the loader must NOT emit the parity warning for it (BinaryChessDataset
    would ignore it too)."""
    import logging

    num_samples = 10
    data_dir = tmp_path / "dataset_nan"
    data_dir.mkdir()
    meta = {
        "num_samples": num_samples,
        "planes_shape": list(PLANES_SHAPE),
        "split": "train",
        "kind": "games_wdl",
        "schema_version": SCHEMA_VERSION,
    }
    with open(data_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    plane_stride = NUM_PLANES * 8 * 8 * 4
    (data_dir / "planes.bin").write_bytes(b"\x00" * (num_samples * plane_stride))
    (data_dir / "moves.bin").write_bytes(b"\x00" * (num_samples * 2))
    (data_dir / "plies.bin").write_bytes(b"\x00" * (num_samples * 2))
    (data_dir / "outcomes.bin").write_bytes(b"\x00" * num_samples)
    (data_dir / "value_targets.bin").write_bytes(b"\x00" * (num_samples * 3 * 4))

    np.full(num_samples, np.nan, dtype=np.float32).tofile(data_dir / "dtz_targets.bin")

    with caplog.at_level(logging.WARNING, logger="python.data.dataset"):
        GpuResidentDataLoader(data_dir=data_dir, device="cpu")
    assert not any("parity" in r.message.lower() for r in caplog.records), (
        "all-NaN dtz streams are ignored by the disk-backed loader too; no warning"
    )
