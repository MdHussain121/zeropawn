"""Adoption ADP-13 (supervised half): the dataset builder emits `plies_left`.

Proven on real generator output: a tiny PGN is pushed through the actual
`process_pgn_game` replay/encoder path, saved with the real `save_dataset_split`
writer, and read back through the real dataset loader. No hand-built rows.
"""

from __future__ import annotations

import io

import chess.pgn
import numpy as np

from python.data.build_dataset import process_pgn_game, save_dataset_split
from python.data.dataset import BinaryChessDataset

TINY_PGN = """[Event "tiny"]
[Site "?"]
[Date "2026.12.04"]
[Round "1"]
[White "A"]
[Black "B"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0
"""

EXPECTED_PLIES = 6


def _positions(tmp_path):
    game = chess.pgn.read_game(io.StringIO(TINY_PGN))
    assert game is not None
    diag: dict = {}
    _game_id, _split, positions = process_pgn_game(game, diag_out=diag)
    assert len(positions) == EXPECTED_PLIES, (len(positions), diag)
    return positions


def test_builder_computes_plies_left_per_position(tmp_path):
    positions = _positions(tmp_path)
    # Six stored positions: the first has five plies left in this game, the last
    # (the move just before the result) has none.
    assert [p.plies_left for p in positions] == list(range(EXPECTED_PLIES - 1, -1, -1))


def test_plies_left_is_written_and_loaded(tmp_path):
    data_dir = tmp_path / "split"
    positions = _positions(tmp_path)
    save_dataset_split(data_dir, positions, "train")

    path = data_dir / "plies_left.bin"
    assert path.exists(), "builder did not emit plies_left.bin"
    raw = np.fromfile(path, dtype=np.int16)
    assert raw.tolist() == list(range(EXPECTED_PLIES - 1, -1, -1))

    dataset = BinaryChessDataset(data_dir)
    assert dataset.plies_left is not None
    sample = dataset[0]
    assert "plies_left" in sample
    assert int(sample["plies_left"]) == EXPECTED_PLIES - 1
    # Existing streams are untouched.
    assert int(sample["ply"]) == 0
    assert "move" in sample and "outcome" in sample


def test_old_dataset_without_plies_left_still_loads(tmp_path):
    data_dir = tmp_path / "split"
    positions = _positions(tmp_path)
    save_dataset_split(data_dir, positions, "train")
    (data_dir / "plies_left.bin").unlink()

    dataset = BinaryChessDataset(data_dir)
    assert dataset.plies_left is None
    assert "plies_left" not in dataset[0]


def test_no_position_carries_the_unknown_sentinel(tmp_path):
    """Every emitted row has a real target; -1 means "never computed"."""
    positions = _positions(tmp_path)
    assert all(p.plies_left >= 0 for p in positions)
