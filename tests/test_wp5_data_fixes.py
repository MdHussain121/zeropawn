"""Regression tests for WP5 S11 data-core fixes (S11-F04, S11-F10)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np

from python.constants import PLANES_SHAPE
from python.data import dataset_validation


def _write_minimal_split(
    split_dir: Path,
    *,
    num_samples: int,
    seed: int,
    game_id_offset: int,
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    planes = rng.random((num_samples, *PLANES_SHAPE), dtype=np.float32)
    moves = np.arange(num_samples, dtype=np.int16)
    outcomes = np.zeros(num_samples, dtype=np.uint8)
    game_ids = np.arange(game_id_offset, game_id_offset + num_samples, dtype=np.uint64)
    plies = np.arange(num_samples, dtype=np.int16)

    planes.tofile(split_dir / "planes.bin")
    moves.tofile(split_dir / "moves.bin")
    outcomes.tofile(split_dir / "outcomes.bin")
    game_ids.tofile(split_dir / "game_ids.bin")
    plies.tofile(split_dir / "plies.bin")
    (split_dir / "metadata.json").write_text(
        json.dumps({"num_samples": num_samples, "planes_shape": list(PLANES_SHAPE)}),
        encoding="utf-8",
    )


def test_s11_f04_check_split_integrity_hashes_each_split_once(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    test_dir = tmp_path / "test"

    _write_minimal_split(train_dir, num_samples=3, seed=1, game_id_offset=100)
    _write_minimal_split(val_dir, num_samples=2, seed=2, game_id_offset=200)
    _write_minimal_split(test_dir, num_samples=2, seed=3, game_id_offset=300)

    with mock.patch(
        "python.data.dataset_validation._plane_row_hashes",
        wraps=dataset_validation._plane_row_hashes,
    ) as spy_hash:
        results = dataset_validation.check_split_integrity(
            train_dir, val_dir, exhaustive_states=True, test_dir=test_dir
        )

    overlap_results = [r for r in results if r.name == "encoded_state_overlap"]
    assert len(overlap_results) == 3
    assert all(r.status == dataset_validation.CheckStatus.PASS for r in overlap_results)
    # 3 splits => each split's planes.bin must be hashed at most once (was 6 before fix).
    assert spy_hash.call_count == 3, f"Expected 3 _plane_row_hashes calls, got {spy_hash.call_count}"


def test_s11_f10_dataset_imports_without_build_dataset_or_native_ext() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; "
        "sys.modules['zeropawn_cpp'] = None; "
        "sys.modules['chess'] = None; "
        "sys.modules['chess.pgn'] = None; "
        "import python.data.dataset as ds; "
        "import python.data.dataset_validation as dv; "
        "import python.data.stockfish_eval as se; "
        "from python.data.dataset_contract import OUTCOME_UNAVAILABLE; "
        "assert ds.OUTCOME_UNAVAILABLE == OUTCOME_UNAVAILABLE; "
        "assert se.OUTCOME_UNAVAILABLE == OUTCOME_UNAVAILABLE; "
        "assert 'python.data.build_dataset' not in sys.modules, "
        "'dataset/stockfish_eval transitively imported build_dataset'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
