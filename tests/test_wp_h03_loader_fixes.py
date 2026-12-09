"""Regression tests for WP-H03-LOADER remediation.

Covers:
- ZC-058: Cross-split deduplication in build_puzzle_dataset.
- ZC-059: Tactics detection by metadata (is_tactics, dataset_type) and checkmate outcome handling.
- ZC-060: outcomes_m definition when value_targets.bin exists but outcomes.bin is omitted.
- ZC-061: Free VRAM headroom requirement calculation in GpuResidentDataLoader.
- ZC-062: Opening dataset beyond ply 10 masks value targets (OUTCOME_UNAVAILABLE, [0,0,0]).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch
import chess
import numpy as np
import pytest
import torch

from python.constants import NUM_ACTIONS, NUM_PLANES, PLANES_SHAPE
from python.data.build_dataset import OUTCOME_UNAVAILABLE, hash_game_id
from python.data.build_opening_dataset import build_opening_dataset
from python.data.build_puzzle_dataset import build_puzzle_dataset
from python.data.dataset import (
    BinaryChessDataset,
    GpuResidentDataLoader,
    determine_is_tactical,
)
from python.data.opening_corpus import OpeningCorpus


# ---------------------------------------------------------------------------
# ZC-058: Cross-split deduplication in build_puzzle_dataset
# ---------------------------------------------------------------------------


def test_zc058_cross_split_deduplication(tmp_path: Path):
    """Ensure identical board positions across different puzzle IDs do not leak between train and val."""
    csv_file = tmp_path / "cross_leak_puzzles.csv"

    # Both share the EXACT same FEN and opponent move
    fen = "8/7R/8/5p2/4bk1P/8/2r2K2/6R1 w - - 7 51"
    opp_move = "f2f1"
    sol_1 = "f4f3"
    sol_2 = "f4e3"  # Alternative legal move from the exact same dilemma

    id_val = None
    id_train = None
    indep_val = None
    indep_train = None

    for i in range(1000):
        gid = hash_game_id(f"puzzle_puz_{i}")
        if gid % 100 < 50:
            if id_val is None:
                id_val = f"puz_{i}"
            elif indep_val is None:
                indep_val = f"puz_{i}"
        else:
            if id_train is None:
                id_train = f"puz_{i}"
            elif indep_train is None:
                indep_train = f"puz_{i}"
        if id_val and id_train and indep_val and indep_train:
            break

    assert id_val and id_train and indep_val and indep_train

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["PuzzleId", "FEN", "Moves", "Rating"])
        # Both share the same tactical position; one candidate train, one candidate val
        writer.writerow([id_train, fen, f"{opp_move} {sol_1}", "2100"])
        writer.writerow([id_val, fen, f"{opp_move} {sol_2}", "2100"])

        # Independent puzzles to ensure both splits remain non-empty after dedup
        writer.writerow(
            [
                indep_val,
                "6k1/pp1r1pp1/1qp1p2p/4P2P/5Q2/1P4R1/P1Pr1PP1/R5K1 b - - 4 23",
                "b6d4 f4f6",
                "2200",
            ]
        )
        writer.writerow(
            [
                indep_train,
                "r6k/pp2r2p/4Rp1Q/3p4/8/1N1P2R1/PqP2bPP/7K b - - 0 24",
                "f2g3 e6e7",
                "2200",
            ]
        )

    out_dir = tmp_path / "out_puz"
    summary = build_puzzle_dataset(
        csv_path=csv_file,
        output_dir=out_dir,
        min_rating=2000,
        val_ratio=0.5,
    )

    assert summary["dedup_removed_cross"] >= 1, "Duplicate position must be removed across splits"

    # Verify positions in train and val do not intersect
    ds_train = BinaryChessDataset(out_dir / "train")
    ds_val = BinaryChessDataset(out_dir / "val")

    train_planes = [ds_train[i]["planes"].numpy().tobytes() for i in range(len(ds_train))]
    val_planes = [ds_val[i]["planes"].numpy().tobytes() for i in range(len(ds_val))]

    overlap = set(train_planes).intersection(set(val_planes))
    assert len(overlap) == 0, "No cross-split leakage allowed"
    assert (out_dir / "train" / "stm.bin").is_file()
    assert (out_dir / "val" / "stm.bin").is_file()


# ---------------------------------------------------------------------------
# ZC-059: Tactics detection by metadata and checkmate outcome handling
# ---------------------------------------------------------------------------


def test_zc059_tactics_detection_metadata():
    """Verify determine_is_tactical respects is_tactics and dataset_type flags."""
    assert determine_is_tactical("some/path", {"is_tactics": True}) is True
    assert determine_is_tactical("some/path", {"is_tactics": False}) is False
    assert determine_is_tactical("some/path", {"dataset_type": "tactics"}) is True
    assert determine_is_tactical("some/path", {"dataset_type": "policy_tactics"}) is True
    assert determine_is_tactical("some/path", {"dataset_type": "master_games"}) is False


def test_zc059_checkmate_puzzle_retains_outcome(tmp_path: Path):
    """Checkmate puzzles (outcome=0 or 1) in a tactical dataset must retain their outcome and not be forced to -1."""
    d = tmp_path / "tactics_mate"
    d.mkdir()
    n = 2

    planes = np.zeros((n, NUM_PLANES, 8, 8), dtype=np.float32)
    moves = np.zeros(n, dtype=np.int16)
    # Row 0: checkmate win (outcome=0); Row 1: unlabelled (outcome=255)
    outcomes = np.array([0, OUTCOME_UNAVAILABLE], dtype=np.uint8)
    game_ids = np.zeros(n, dtype=np.uint64)
    plies = np.array([10, 0], dtype=np.int16)
    stm = np.ones(n, dtype=np.uint8)

    planes.tofile(d / "planes.bin")
    moves.tofile(d / "moves.bin")
    outcomes.tofile(d / "outcomes.bin")
    game_ids.tofile(d / "game_ids.bin")
    plies.tofile(d / "plies.bin")
    stm.tofile(d / "stm.bin")

    meta = {
        "num_samples": n,
        "is_tactics": True,
        "planes_shape": list(PLANES_SHAPE),
    }
    with open(d / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    ds = BinaryChessDataset(d)
    assert ds.is_tactical is True

    s0 = ds[0]
    assert s0["is_tactical"].item() is True
    assert s0["outcome"].item() == 0, "Checkmate win outcome must not be overwritten to -1"

    s1 = ds[1]
    assert s1["is_tactical"].item() is True
    assert s1["outcome"].item() == 255, "Unavailable outcome must be OUTCOME_UNAVAILABLE (255)"


# ---------------------------------------------------------------------------
# ZC-060: outcomes_m defined when value_targets.bin exists but outcomes.bin is omitted
# ---------------------------------------------------------------------------


def test_zc060_value_targets_without_outcomes_bin(tmp_path: Path):
    """Loading a dataset with value_targets.bin but no outcomes.bin must not raise UnboundLocalError."""
    d = tmp_path / "ds_no_outcomes"
    d.mkdir()
    n = 4

    planes = np.zeros((n, NUM_PLANES, 8, 8), dtype=np.float32)
    moves = np.zeros(n, dtype=np.int16)
    plies = np.zeros(n, dtype=np.int16)
    vt = np.zeros((n, 3), dtype=np.float32)
    vt[:, 1] = 1.0  # draw targets

    planes.tofile(d / "planes.bin")
    moves.tofile(d / "moves.bin")
    plies.tofile(d / "plies.bin")
    vt.tofile(d / "value_targets.bin")

    meta = {
        "num_samples": n,
        "planes_shape": list(PLANES_SHAPE),
        "is_tactical": True,
    }
    with open(d / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    # Must load cleanly without UnboundLocalError
    loader = GpuResidentDataLoader(d, batch_size=2, device="cpu")
    assert loader.num_samples == n
    batch = next(iter(loader))
    assert batch["planes"].shape[0] == 2


# ---------------------------------------------------------------------------
# ZC-061: Free VRAM headroom requirement calculation
# ---------------------------------------------------------------------------


def test_zc061_vram_headroom_requirement(tmp_path: Path):
    """Ensure GpuResidentDataLoader requires at least max(4.0, 2.5 * model_vram_requirement) GB headroom."""
    d = tmp_path / "ds_vram"
    d.mkdir()
    n = 10
    planes = np.zeros((n, NUM_PLANES, 8, 8), dtype=np.float32)
    moves = np.zeros(n, dtype=np.int16)
    plies = np.zeros(n, dtype=np.int16)
    outcomes = np.zeros(n, dtype=np.uint8)

    planes.tofile(d / "planes.bin")
    moves.tofile(d / "moves.bin")
    plies.tofile(d / "plies.bin")
    outcomes.tofile(d / "outcomes.bin")

    meta = {"num_samples": n, "planes_shape": list(PLANES_SHAPE)}
    with open(d / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)

    real_empty = torch.empty
    cuda_alloc_calls = []

    def cpu_backed_empty(*size, **kwargs):
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            cuda_alloc_calls.append(size)
            kwargs["device"] = torch.device("cpu")
        if kwargs.get("pin_memory"):
            kwargs["pin_memory"] = False
        return real_empty(*size, **kwargs)

    with patch("torch.empty", side_effect=cpu_backed_empty), \
         patch("torch.cuda.current_device", return_value=0):
        # 3.0 GB free < 4.0 GB minimum headroom -> gpu_capacity must be 0
        with patch("torch.cuda.mem_get_info", return_value=(int(3.0 * 1e9), int(8.0 * 1e9))):
            loader = GpuResidentDataLoader(
                d, batch_size=2, device="cuda", model_vram_requirement=1.0
            )
            assert loader.gpu_capacity == 0
            assert loader.spillover_count == n
            assert cuda_alloc_calls == []

        # 4.5 GB free < 2.5 * 2.0 = 5.0 GB headroom -> gpu_capacity must be 0
        with patch("torch.cuda.mem_get_info", return_value=(int(4.5 * 1e9), int(8.0 * 1e9))):
            loader = GpuResidentDataLoader(
                d, batch_size=2, device="cuda", model_vram_requirement=2.0
            )
            assert loader.gpu_capacity == 0
            assert loader.spillover_count == n
            assert cuda_alloc_calls == []

        # 12.0 GB free >= 4.0 GB headroom -> 8 GB budget -> fits all n (CPU-backed, no VRAM touched)
        with patch("torch.cuda.mem_get_info", return_value=(int(12.0 * 1e9), int(16.0 * 1e9))):
            loader = GpuResidentDataLoader(
                d, batch_size=2, device="cuda", model_vram_requirement=1.0
            )
            assert loader.gpu_capacity == n
            assert loader.spillover_count == 0
            assert len(cuda_alloc_calls) >= 4
            assert loader.gpu_planes.device.type == "cpu"


# ---------------------------------------------------------------------------
# ZC-062: Opening dataset beyond ply 10 masks value targets
# ---------------------------------------------------------------------------


def test_zc062_opening_dataset_masks_deep_plies(tmp_path: Path):
    """Ensure opening dataset at ply >= 10 writes OUTCOME_UNAVAILABLE and all-zero value targets."""
    corpus = OpeningCorpus()
    board = chess.Board()

    # Create shallow position (ply 2) and deep position (ply 12)
    for i in range(10):
        corpus.add_position_move(board, chess.Move.from_uci("e2e4"), game_id=f"g1_{i}", source="test")
        corpus.add_position_move(board, chess.Move.from_uci("d2d4"), game_id=f"g1_d_{i}", source="test")
    pos_shallow = corpus.get_or_create_position(board)
    pos_shallow.ply = 2

    # Deep position: ply 12
    board_deep = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4")
    for i in range(10):
        corpus.add_position_move(
            board_deep, chess.Move.from_uci("d2d4"), game_id=f"g2_{i}", source="test"
        )
        corpus.add_position_move(
            board_deep, chess.Move.from_uci("f1b5"), game_id=f"g2_b_{i}", source="test"
        )
    pos_deep = corpus.get_or_create_position(board_deep)
    pos_deep.ply = 12

    out_dir = tmp_path / "opening_ds"
    build_opening_dataset(corpus, out_dir, val_ratio=0.5, seed=42)

    # Check both train and val splits
    for split in ("train", "val"):
        split_dir = out_dir / split
        if not split_dir.exists():
            continue
        ds = BinaryChessDataset(split_dir)
        for i in range(len(ds)):
            sample = ds[i]
            ply = sample["ply"].item()
            vt = sample["value_target"]
            outcome = sample["outcome"].item()

            if ply >= 10:
                assert torch.allclose(vt, torch.zeros(3)), (
                    f"Sample at ply {ply} must have masked [0,0,0] value target"
                )
                # OUTCOME_UNAVAILABLE (255) is the canonical masked sentinel;
                # mapping it to -1 broke remap_syzygy_outcomes (ZC-167).
                assert outcome == 255, f"Sample at ply {ply} must have outcome 255 (masked)"
            else:
                assert torch.isclose(vt.sum(), torch.tensor(1.0)), (
                    f"Sample at ply {ply} must have valid prior"
                )
                assert outcome == 1, f"Sample at ply {ply} must have draw outcome"
