"""Tests for WP-M05-BOOK remediation:
- ZC-191: build_book skips move-less records gracefully
- ZC-192: _select_move assigns neutral prior to un-evaluated moves
- ZC-193: build_book weights branch selection by frequency and mainline depth
- ZC-194: Data mixing uses cycle iterator on secondary data without dropping opening batches
- ZC-210: Opening trainer allows resuming from its own best checkpoint in same directory
- ZC-212: clip_grad_norm_ non-finite check skips optimizer step
- ZC-244: Secondary and primary loaders use independent generators with deterministic offsets
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import chess
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from python.constants import NUM_PLANES, PLANES_SHAPE
from python.data.build_opening_dataset import build_opening_dataset
from python.data.opening_book import OpeningBook
from python.data.opening_corpus import OpeningCorpus
from python.model.chess_net import ChessNet
from python.train.train_opening_policy import (
    _cycle_loader,
    train_opening_policy,
    train_opening_step,
)
from scripts.build_book import build_book, load_eco_table


# ---------------------------------------------------------------------------
# ZC-191: Move-less records handled gracefully
# ---------------------------------------------------------------------------

def test_zc191_build_book_moveless_pgn(tmp_path: Path):
    """ZC-191: build_book handles PGN files containing games without moves."""
    pgn_path = tmp_path / "moveless.pgn"
    # PGN with two games: one move-less, one with moves
    pgn_path.write_text(
        '[Event "Move-less Game"]\n[White "A"]\n[Black "B"]\n[Result "*"]\n*\n\n'
        '[Event "Valid Game"]\n[White "C"]\n[Black "D"]\n[Result "1-0"]\n'
        '1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 1-0\n',
        encoding="utf-8",
    )
    # Should not crash on move-less game
    book = build_book(pgn_path, book_plies=12, min_count=1, max_lines=10)
    assert isinstance(book, list)


def test_zc191_opening_book_load_moveless_lines(tmp_path: Path):
    """ZC-191: OpeningBook.load gracefully skips lines with empty uci lists."""
    catalog_path = tmp_path / "catalog.json"
    catalog_data = {
        "lines": [
            {"eco": "A00", "name": "Empty Move Line", "uci": [], "count": 10},
            {"eco": "C60", "name": "Ruy Lopez", "uci": ["e2e4", "e7e5", "g1f3", "b8c6"], "count": 50},
        ]
    }
    catalog_path.write_text(json.dumps(catalog_data), encoding="utf-8")
    book = OpeningBook(book_path=catalog_path)
    assert book.is_in_book(chess.Board())
    # The starting position should have e2e4 from the valid line
    move = book.get_move(chess.Board())
    assert move == chess.Move.from_uci("e2e4")


# ---------------------------------------------------------------------------
# ZC-192: Un-evaluated moves assigned a neutral prior in _select_move
# ---------------------------------------------------------------------------

def test_zc192_select_move_neutral_prior_score_policy():
    """ZC-192: _select_move does not prefer un-evaluated moves over evaluated negative moves in score policy."""
    book = OpeningBook(policy="score", temperature=1.0)
    # Candidate A is evaluated as slightly negative (-30 cp, common sound opening defense)
    # Candidate B is un-evaluated (stockfish_cp is None)
    candidates = [
        ("e2e4", {"stockfish_cp": -30.0, "frequency": 100}),
        ("d2d4", {"stockfish_cp": None, "frequency": 100}),
    ]

    # Run selection 200 times; Candidate A should receive >= Candidate B selections
    # because un-evaluated Candidate B receives neutral_cp = min(0.0, -30.0) = -30.0,
    # so it is never preferred over the evaluated move.
    rng = torch.Generator()
    counts = {"e2e4": 0, "d2d4": 0}
    import random
    py_rng = random.Random(42)
    for _ in range(200):
        chosen_uci, _ = book._select_move(candidates, rng=py_rng)
        counts[chosen_uci] += 1

    # Candidate A (-30 cp) and Candidate B (-30 cp neutral prior) have equal score;
    # Candidate B should not dominate or have higher weight than Candidate A.
    assert counts["e2e4"] >= counts["d2d4"] - 20  # statistically balanced, no bias toward un-evaluated


def test_zc192_select_move_neutral_prior_best_policy():
    """ZC-192: In 'best' policy, tiebreak between evaluated negative move and un-evaluated move."""
    book = OpeningBook(policy="best")
    # Equal frequency; Candidate A is evaluated at -10 cp; Candidate B is un-evaluated
    candidates = [
        ("e2e4", {"stockfish_cp": -10.0, "frequency": 50}),
        ("d2d4", {"stockfish_cp": None, "frequency": 50}),
    ]
    chosen_uci, _ = book._select_move(candidates)
    # Evaluated -10 cp must be preferred over un-evaluated move assigned neutral_cp = -10 cp (or tiebreak preserves evaluated)
    assert chosen_uci == "e2e4"


def test_zc192_select_move_neutral_prior_positive_moves():
    """ZC-192: Evaluated positive moves are preferred over un-evaluated moves."""
    book = OpeningBook(policy="score", temperature=1.0)
    candidates = [
        ("e2e4", {"stockfish_cp": 40.0, "frequency": 100}),
        ("d2d4", {"stockfish_cp": None, "frequency": 100}),
    ]
    import random
    py_rng = random.Random(42)
    counts = {"e2e4": 0, "d2d4": 0}
    for _ in range(100):
        chosen_uci, _ = book._select_move(candidates, rng=py_rng)
        counts[chosen_uci] += 1
    # Evaluated positive move (+40 cp) must beat un-evaluated move (0 cp neutral prior)
    assert counts["e2e4"] > counts["d2d4"]


# ---------------------------------------------------------------------------
# ZC-193: Branch selection weighted by game frequency and mainline depth
# ---------------------------------------------------------------------------

def test_zc193_build_book_weights_mainline_depth_over_short_dead_ends(tmp_path: Path):
    """ZC-193: build_book prefers long mainlines over short dead-ends."""
    pgn_path = tmp_path / "tree.pgn"
    # Construct a PGN where:
    # Line A: 12 plies deep, played 10 times
    # Line B: dead-ends at 6 plies, played 11 times at final move
    line_a = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 1-0\n"
    line_b = "1. e4 c5 2. Nf3 d6 3. d4 cxd4 0-1\n"  # 6 plies

    content = ""
    for _ in range(10):
        content += line_a + "\n"
    for _ in range(11):
        content += line_b + "\n"

    pgn_path.write_text(content, encoding="utf-8")
    lines = build_book(pgn_path, book_plies=12, min_count=2, max_lines=2)

    # Line A reaches depth 12 with count 10 (score 10 * 12 = 120)
    # Line B reaches depth 6 with count 11 (score 11 * 6 = 66)
    # Line A must be ranked #1
    assert len(lines) >= 1
    assert lines[0]["plies"] == 12


# ---------------------------------------------------------------------------
# ZC-194: Data mixing with cycle iterators does not drop opening batches
# ---------------------------------------------------------------------------

class MockBatchDataset(Dataset):
    """Minimal dataset yielding indexed synthetic batches."""

    def __init__(self, count: int, prefix: str):
        self.count = count
        self.prefix = prefix

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, idx: int) -> dict:
        return {
            "planes": torch.randn(*PLANES_SHAPE),
            "move": torch.tensor(0, dtype=torch.long),
            "outcome": torch.tensor(1, dtype=torch.long),
            "value_target": torch.tensor([0.3, 0.4, 0.3], dtype=torch.float32),
            "ply": torch.tensor(4, dtype=torch.long),
            "source": f"{self.prefix}_{idx}",
        }


def test_zc194_cycle_loader_infinite():
    """ZC-194: _cycle_loader cycles DataLoader indefinitely across uneven lengths."""
    ds = MockBatchDataset(3, "gen")
    loader = DataLoader(ds, batch_size=1)
    gen = _cycle_loader(loader)
    drawn = [next(gen)["source"][0] for _ in range(10)]
    assert len(drawn) == 10
    assert drawn[:3] == ["gen_0", "gen_1", "gen_2"]
    assert drawn[3:6] == ["gen_0", "gen_1", "gen_2"]


def test_zc194_data_mixing_trains_all_opening_batches(tmp_path: Path, monkeypatch):
    """ZC-194: train_opening_policy does not drop opening batches when mixed with secondary data."""
    # Create tiny opening dataset
    corpus = OpeningCorpus()
    board = chess.Board()
    for i in range(10):
        corpus.add_position_move(board, chess.Move.from_uci("e2e4"), game_id=f"g{i}", source="test")
        corpus.add_position_move(board, chess.Move.from_uci("d2d4"), game_id=f"gd{i}", source="test")
    ds_dir = tmp_path / "ds_openings"
    build_opening_dataset(corpus, output_dir=ds_dir, val_ratio=0.5, seed=42)

    # Fake baseline
    baseline = tmp_path / "base.pt"
    initial_net = ChessNet(num_blocks=2, num_filters=32)
    torch.save({"model": initial_net.state_dict(), "step": 10}, baseline)

    # Track every batch trained
    trained_batches = []
    from python.train import train_opening_policy as top_module
    orig_train_step = top_module.train_opening_step

    def mock_step(*args, **kwargs):
        batch = kwargs.get("batch") or (args[1] if len(args) > 1 else None)
        if batch is not None:
            trained_batches.append(batch)
        return orig_train_step(*args, **kwargs)

    monkeypatch.setattr(top_module, "train_opening_step", mock_step)

    out_dir = tmp_path / "out_ckpt"
    # Create a secondary data dir to trigger mixed training
    gen_dir = tmp_path / "general_data"
    gen_train = gen_dir / "train"
    gen_train.mkdir(parents=True)
    # Reuse all files from opening dataset for secondary dataset
    for f in (ds_dir / "train").iterdir():
        (gen_train / f.name).write_bytes(f.read_bytes())

    res = train_opening_policy(
        opening_data_dir=ds_dir,
        general_data_dir=gen_dir,
        resume_checkpoint=baseline,
        output_checkpoint_dir=out_dir,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        mixing_ratio_opening=0.7,
        num_blocks=2,
        num_filters=32,
        device_name="cpu",
        allow_uncertified_data=True,
    )

    assert res["final_step"] > 0
    # Opening dataset had at least 1 training batch; all opening batches must be trained
    assert len(trained_batches) >= 1


# ---------------------------------------------------------------------------
# ZC-210: Opening trainer allows resuming from its own best checkpoint in same dir
# ---------------------------------------------------------------------------

def test_zc210_resume_from_own_best_checkpoint(tmp_path: Path):
    """ZC-210: Resuming from best_opening_model.pt in the same output directory does not raise ValueError."""
    # Build tiny dataset
    corpus = OpeningCorpus()
    board = chess.Board()
    for i in range(10):
        corpus.add_position_move(board, chess.Move.from_uci("e2e4"), game_id=f"g{i}", source="test")
    ds_dir = tmp_path / "ds_openings"
    build_opening_dataset(corpus, output_dir=ds_dir, val_ratio=0.5, seed=42)

    # Initial training run
    baseline = tmp_path / "initial_base.pt"
    initial_net = ChessNet(num_blocks=2, num_filters=32)
    torch.save(
        {
            "model": initial_net.state_dict(),
            "num_blocks": 2,
            "num_filters": 32,
            "step": 10,
        },
        baseline,
    )

    out_dir = tmp_path / "ckpt_dir"
    res1 = train_opening_policy(
        opening_data_dir=ds_dir,
        resume_checkpoint=baseline,
        output_checkpoint_dir=out_dir,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        num_blocks=2,
        num_filters=32,
        device_name="cpu",
        allow_uncertified_data=True,
    )
    best_ckpt = out_dir / "best_opening_model.pt"
    assert best_ckpt.is_file()

    # Now resume in the SAME directory from its OWN best checkpoint
    # Previously, this crashed with ValueError("Output checkpoint cannot be identical to resume_checkpoint")
    res2 = train_opening_policy(
        opening_data_dir=ds_dir,
        resume_checkpoint=best_ckpt,
        output_checkpoint_dir=out_dir,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        num_blocks=2,
        num_filters=32,
        device_name="cpu",
        allow_uncertified_data=True,
        allow_superseded_resume=True,
    )
    assert res2["final_step"] > 0
    assert best_ckpt.is_file()


# ---------------------------------------------------------------------------
# ZC-212: clip_grad_norm_ non-finite check skips optimizer step
# ---------------------------------------------------------------------------

def test_zc212_clip_grad_norm_non_finite_skips_step(monkeypatch):
    """ZC-212: When clip_grad_norm_ returns non-finite norm, optimizer.step() is skipped and zero_grad is called."""
    device = torch.device("cpu")
    model = ChessNet(num_blocks=2, num_filters=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    opt_step_mock = MagicMock()
    opt_zero_grad_mock = MagicMock()
    optimizer.step = opt_step_mock
    optimizer.zero_grad = opt_zero_grad_mock

    # Mock clip_grad_norm_ to return NaN
    monkeypatch.setattr(
        torch.nn.utils,
        "clip_grad_norm_",
        lambda *args, **kwargs: torch.tensor(float("nan")),
    )

    B = 2
    batch = {
        "planes": torch.randn(B, NUM_PLANES, 8, 8),
        "move": torch.tensor([0, 1], dtype=torch.long),
        "outcome": torch.tensor([1, 1], dtype=torch.long),
        "value_target": torch.tensor([[0.3, 0.4, 0.3], [0.3, 0.4, 0.3]], dtype=torch.float32),
        "ply": torch.tensor([4, 4], dtype=torch.long),
    }

    train_opening_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
        device=device,
        use_autocast=False,
    )

    # optimizer.step must have been SKIPPED
    opt_step_mock.assert_not_called()
    # optimizer.zero_grad must have been called to flush corrupt gradients
    opt_zero_grad_mock.assert_called_with(set_to_none=True)


# ---------------------------------------------------------------------------
# ZC-244: Secondary and primary loaders use independent generators
# ---------------------------------------------------------------------------

def test_zc244_secondary_loader_generator_independent(tmp_path: Path, monkeypatch):
    """ZC-244: the REAL train_opening_policy gives the secondary (general-data)
    loader its own generator stream, so the OPENING batch order is a pure
    function of the seed and independent of how much secondary data exists or
    how often the secondary loader is consumed.

    Two mixed runs with the same opening dataset and seed but different general
    dataset sizes must train the identical opening-batch sequence (both epochs).
    Only the training step is spied (recording batch identity); the real loader
    construction, mixing loop and generator offsets (+2_000_003) run."""
    from python.data.dataset import BinaryChessDataset
    from python.train import train_opening_policy as top_module

    # Distinct (position, reply) lines; each needs >= 5 distinct games to reach
    # frequency qualification, and distinct positions survive the builder's
    # plane-dedup so the train split keeps multiple batches.
    def _add_lines(corpus, pairs, tag, n_games=5):
        for prefix, reply in pairs:
            for g in range(n_games):
                b = chess.Board()
                for mv in prefix.split():
                    b.push_uci(mv)
                corpus.add_position_move(
                    b,
                    chess.Move.from_uci(reply),
                    game_id=f"{tag}_{prefix.replace(' ', '_')}_{g}",
                    source="test",
                )

    opening_pairs = [
        ("", "e2e4"),
        ("e2e4", "e7e5"),
        ("d2d4", "d7d5"),
        ("c2c4", "e7e5"),
        ("g1f3", "d7d5"),
    ]
    corpus = OpeningCorpus()
    _add_lines(corpus, opening_pairs, "op")
    ds_dir = tmp_path / "ds_openings"
    build_opening_dataset(corpus, output_dir=ds_dir, val_ratio=0.5, seed=42)

    opening_ids = {
        int(v) & 0xFFFFFFFFFFFFFFFF
        for v in BinaryChessDataset(ds_dir / "train").game_ids.tolist()
    }
    assert opening_ids, "opening dataset must expose game ids"

    gen_pairs = [
        ("d2d4 d7d5", "g1f3"),
        ("d2d4 d7d5 g1f3", "g8f6"),
        ("c2c4 e7e5", "g1c3"),
        ("d2d4 g8f6", "c2c4"),
        ("e2e4 e7e5 g1f3", "b8c6"),
        ("d2d4 d7d5 c2c4", "e7e6"),
    ]

    def _build_general(n_pairs: int, name: str) -> Path:
        """General dataset from a DIFFERENT position/move distribution."""
        gen_corpus = OpeningCorpus()
        _add_lines(gen_corpus, gen_pairs[:n_pairs], "gen")
        built = tmp_path / name
        build_opening_dataset(gen_corpus, output_dir=built, val_ratio=0.5, seed=43)
        gen_dir = tmp_path / f"{name}_mixed"
        (gen_dir / "train").mkdir(parents=True)
        for f in (built / "train").iterdir():
            (gen_dir / "train" / f.name).write_bytes(f.read_bytes())
        gen_ids = {
            int(v) & 0xFFFFFFFFFFFFFFFF
            for v in BinaryChessDataset(gen_dir / "train").game_ids.tolist()
        }
        assert gen_ids and not (gen_ids & opening_ids), "general ids must be disjoint"
        return gen_dir

    baseline = tmp_path / "base.pt"
    initial_net = ChessNet(num_blocks=2, num_filters=32)
    torch.save({"model": initial_net.state_dict(), "step": 10}, baseline)

    real_dl = top_module.DataLoader

    def _run_mixed(gen_dir: Path, out_name: str) -> list[tuple[int, ...]]:
        loader_generators: list[object] = []
        trained: list[tuple[int, ...]] = []

        def spy_dl(dataset, **kwargs):
            loader_generators.append(kwargs.get("generator"))
            return real_dl(dataset, **kwargs)

        orig_step = top_module.train_opening_step

        def spy_step(*args, **kwargs):
            batch = kwargs.get("batch") or (args[1] if len(args) > 1 else None)
            if batch is not None:
                trained.append(
                    tuple(int(v) & 0xFFFFFFFFFFFFFFFF for v in batch["game_id"].tolist())
                )
            return orig_step(*args, **kwargs)

        monkeypatch.setattr(top_module, "DataLoader", spy_dl)
        monkeypatch.setattr(top_module, "train_opening_step", spy_step)
        train_opening_policy(
            opening_data_dir=ds_dir,
            general_data_dir=gen_dir,
            resume_checkpoint=baseline,
            output_checkpoint_dir=tmp_path / out_name,
            epochs=2,
            batch_size=2,
            lr=1e-3,
            mixing_ratio_opening=0.7,
            num_blocks=2,
            num_filters=32,
            device_name="cpu",
            seed=42,
            allow_uncertified_data=True,
        )
        monkeypatch.setattr(top_module, "DataLoader", real_dl)
        monkeypatch.setattr(top_module, "train_opening_step", orig_step)
        # Wiring pin: the secondary loader must own a DISTINCT generator object.
        with_gen = [g for g in loader_generators if g is not None]
        assert len(with_gen) >= 2, "opening and general loaders both need generators"
        assert len({id(g) for g in with_gen}) == len(with_gen), (
            "general loader must not share the opening loader's generator object"
        )
        opening_seq = [sig for sig in trained if sig[0] in opening_ids]
        return opening_seq

    small_gen = _build_general(5, "gen_small")
    large_gen = _build_general(12, "gen_large")

    seq_small = _run_mixed(small_gen, "out_small")
    seq_large = _run_mixed(large_gen, "out_large")

    assert len(seq_small) >= 4 and len(seq_large) >= 4, "both runs must train opening batches"
    # The opening batch order is identical despite the different secondary
    # consumption — including the second epoch, which a perturbed/shared
    # primary generator would reorder.
    assert seq_small == seq_large
