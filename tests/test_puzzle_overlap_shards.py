"""Tests for the binary-shard contamination check (UQ-3 / C2).

The certified eval set must be checked against the FULL training corpus,
including binary shards that carry no FENs (dataset_tactics). Positions are
matched by a digest of the color-invariant planes (0-16).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import python  # noqa: F401
import zeropawn_cpp
from python.data.eval_certification import (
    certified_subset,
    get_puzzle_fens,
    position_key,
    verify_eval_certification,
)
from scripts.check_puzzle_overlap import (
    _plane_key,
    eval_plane_keys,
    evaluate,
    load_shard_keys,
)


def _write_shard(tmp_path: Path, planes: np.ndarray) -> Path:
    d = tmp_path / "shard_train"
    d.mkdir()
    (d / "planes.bin").write_bytes(planes.astype(np.float32).tobytes())
    (d / "metadata.json").write_text(json.dumps({"num_samples": int(planes.shape[0])}))
    return d


def _encode_fen(fen: str) -> np.ndarray:
    return zeropawn_cpp.encode_state(zeropawn_cpp.ChessGame(fen))


STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"


def test_shard_mode_detects_and_clears_overlap(tmp_path):
    # A "training shard" containing the start position and the position after e4.
    shard_planes = np.stack([_encode_fen(STARTPOS), _encode_fen(AFTER_E4)])
    shard_dir = _write_shard(tmp_path, shard_planes)

    eval_rows = [
        {"PuzzleId": "inTrain", "FEN": STARTPOS, "Rating": "1500"},
        {"PuzzleId": "afterE4", "FEN": AFTER_E4, "Rating": "1500"},
        {
            "PuzzleId": "clean",
            "FEN": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            "Rating": "1500",
        },
    ]
    keys = load_shard_keys([shard_dir])
    assert len(keys) == 2

    ekeys = eval_plane_keys(eval_rows)
    hits = [k in keys for k in ekeys]
    assert hits == [True, True, False]


def test_plane_key_ignores_halfmove_and_repetition_planes(tmp_path):
    """Halfmove-clock and repetition differences must NOT create false
    negatives: a position's identity is its pieces/castling/EP, not its clocks."""
    same_position_different_history = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 17 30"
    planes_a = _encode_fen(STARTPOS)
    planes_b = _encode_fen(same_position_different_history)
    assert not np.array_equal(planes_a, planes_b)  # they differ somewhere...
    assert _plane_key(planes_a) == _plane_key(planes_b)  # ...only on masked planes


def test_shard_mode_handles_missing_metadata(tmp_path):
    planes = np.stack([_encode_fen(STARTPOS)])
    d = tmp_path / "shard_nometa"
    d.mkdir()
    (d / "planes.bin").write_bytes(planes.astype(np.float32).tobytes())
    keys = load_shard_keys([d])
    assert len(keys) == 1


def test_shard_mode_reports_metadata_size_mismatch(tmp_path, capsys):
    planes = np.stack([_encode_fen(STARTPOS), _encode_fen(AFTER_E4)])
    d = _write_shard(tmp_path, planes)
    (d / "metadata.json").write_text(json.dumps({"num_samples": 99}))
    keys = load_shard_keys([d])
    assert len(keys) == 2  # file size wins over the wrong metadata
    assert "file size implies" in capsys.readouterr().err


def test_certified_subset_stratifies_by_shard_keys():
    """ZC-108 / PUZZLE-02: certified_subset must partition across shard keys for stratified sampling."""
    eval_rows = []
    # 2 themes (mate, fork), 2 ratings (1200, 1600)
    for i in range(10):
        eval_rows.append(
            {"PuzzleId": f"m12_{i}", "FEN": f"8/8/8/8/8/8/8/K{i}k w - - 0 1", "Themes": "mate mateIn2", "Rating": "1200"}
        )
        eval_rows.append(
            {"PuzzleId": f"m16_{i}", "FEN": f"8/8/8/8/8/8/8/K{i+10}k w - - 0 1", "Themes": "mate mateIn2", "Rating": "1600"}
        )
        eval_rows.append(
            {"PuzzleId": f"f12_{i}", "FEN": f"8/8/8/8/8/8/8/K{i+20}k w - - 0 1", "Themes": "fork middlegame", "Rating": "1200"}
        )
        eval_rows.append(
            {"PuzzleId": f"f16_{i}", "FEN": f"8/8/8/8/8/8/8/K{i+30}k w - - 0 1", "Themes": "fork middlegame", "Rating": "1600"}
        )

    # Naive slicing [:4] would pick only mate / 1200
    subset = certified_subset(
        eval_rows,
        train_ids=set(),
        train_fens=set(),
        max_puzzles=4,
        shard_keys=["theme", "rating"],
    )
    assert len(subset) == 4
    strata_counts = {}
    for r in subset:
        t = r["Themes"].split()[0]
        rt = r["Rating"]
        strata_counts[(t, rt)] = strata_counts.get((t, rt), 0) + 1

    assert strata_counts.get(("mate", "1200")) == 1
    assert strata_counts.get(("mate", "1600")) == 1
    assert strata_counts.get(("fork", "1200")) == 1
    assert strata_counts.get(("fork", "1600")) == 1


def test_verify_eval_certification_enforces_zero_overlap(tmp_path):
    """ZC-109 / PUZZLE-05: verify_eval_certification must reject certificates with non-zero overlap."""
    eval_csv = tmp_path / "eval.csv"
    eval_csv.write_text("PuzzleId,FEN,Moves,Rating\np1,8/8/8/8/8/8/8/K6k w - - 0 1,a1a2,1500\n", encoding="utf-8")
    import hashlib

    h = hashlib.sha256(eval_csv.read_bytes()).hexdigest()
    manifest_path = Path(str(eval_csv) + ".certified.json")
    # A certificate must name the training sets it was checked against (ZC-061).
    train_csv = tmp_path / "train.csv"
    train_csv.write_text(
        "PuzzleId,FEN,Moves,Rating\nt1,8/8/8/8/8/8/8/K6k w - - 0 1,a1a2,1500\n",
        encoding="utf-8",
    )
    train_sources = [{"path": str(train_csv), "sha256": hashlib.sha256(train_csv.read_bytes()).hexdigest()}]

    # Non-zero overlap must fail
    manifest_data = {
        "certified": True,
        "output_sha256": h,
        "output_row_count": 1,
        "overlap_in_output": 500,
        "train_sources": train_sources,
    }
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    ok, reasons, _ = verify_eval_certification(eval_csv)
    assert not ok
    assert any("Overlap detected" in r for r in reasons)

    # Missing overlap must fail
    del manifest_data["overlap_in_output"]
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    ok, reasons, _ = verify_eval_certification(eval_csv)
    assert not ok
    assert any("does not record overlap" in r for r in reasons)

    # Zero overlap must pass
    manifest_data["overlap_in_output"] = 0
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    ok, reasons, _ = verify_eval_certification(eval_csv)
    assert ok, reasons

    # An empty train_sources list is not a certification (ZC-061).
    manifest_data["train_sources"] = []
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    ok, reasons, _ = verify_eval_certification(eval_csv)
    assert not ok
    assert any("no train_sources" in r for r in reasons)


def test_multi_ply_continuation_overlap_detection():
    """ZC-111 / PUZZLE-07: Overlap check must detect transpositions on continuation plies."""
    eval_rows = [
        {
            "PuzzleId": "multi_ply_overlap",
            "FEN": STARTPOS,
            "Moves": "e2e4 e7e5",
            "Rating": "1500",
        }
    ]
    # Training set only contains AFTER_E4, NOT STARTPOS
    train_ids = set()
    train_fens = {position_key(AFTER_E4)}

    # Root FEN alone does not match train_fens
    assert position_key(STARTPOS) not in train_fens

    # evaluate() must catch that ply 1 reaches a training FEN!
    stats = evaluate(eval_rows, train_ids, train_fens)
    assert stats["fen"] == 1
    assert stats["either"] == 1

    # certified_subset() must drop this contaminated puzzle!
    subset = certified_subset(eval_rows, train_ids, train_fens, max_puzzles=10)
    assert len(subset) == 0
