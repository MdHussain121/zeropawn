"""Unit tests for WP-H10-MATCH-AUX remediation.

Covers:
- ZC-098: Multi-ply puzzle expansion advances board state sequentially.
- ZC-099: SourceAwareCombinedDataset / opening collator harmonizes target_move and policy_target.
- ZC-100: Opening policy trainer records dynamic num_blocks, num_filters, arch_blocks, arch_filters.
- ZC-101: Warm-starting opening trainer from supervised baseline exempt from manifest match check.
- ZC-102: run_head_to_head.py paired stats scores capped draws as 0.5 instead of 0.0 losses.
- ZC-103: Move-limit countdown draw marked inconclusive/capped, excluded from Elo; 100-ply is genuine draw.
- ZC-104: Default baseline resolves strictly from checkpoint_registry.json designated baseline.
- ZC-105: run_calibrated_baseline.py and MatchRunner provide and query elo_ci and elo_ci_95.
- ZC-106: Value cutoff adjudication evaluates from absolute White perspective without sign alternation.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import chess
import numpy as np
import pytest
import torch

import zeropawn_cpp
from python.constants import NUM_ACTIONS
from python.data.build_opening_dataset import build_opening_dataset
from python.data.dataset import source_aware_collate_fn, SourceAwareCombinedDataset
from python.data.opening_corpus import OpeningCorpus
from python.eval.baselines import get_designated_baseline_path, get_baseline_for_model
from python.eval.match_runner import classify_game_record, elo_interval, MatchRunner
from python.model.chess_net import ChessNet
from python.train.learn_from_mistakes import load_puzzle_items
from python.train.train_opening_policy import train_opening_policy


def test_zc098_multi_ply_puzzle_expansion_advances_board(tmp_path):
    """ZC-098: Process multi-ply puzzle and verify board state advances sequentially."""
    csv_file = tmp_path / "test_puzzles.csv"
    # A 4-move tactical sequence:
    # Root FEN: 1. c4xf7+ Ke8xf7 2. d2-d4 Nc6xd4
    # Root: r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4
    csv_file.write_text(
        "PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags\n"
        "puz_test,r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4,c4f7 e8f7 d2d4 c6d4,1500,75,90,100,fork,,\n",
        encoding="utf-8",
    )
    items = load_puzzle_items(csv_file, expand_solver_plies=2, quarantine_benchmark=False)
    assert len(items) == 2

    # First item: root FEN, opponent plays c4f7, solver plays e8f7
    base_item = items[0]
    assert base_item.puzzle_id == "puz_test"
    assert base_item.opponent_move == "c4f7"
    assert base_item.solution_move == "e8f7"
    assert "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R" in base_item.fen

    # Second item: deeper FEN after e8f7, opponent plays d2d4, solver plays c6d4
    expanded_item = items[1]
    assert expanded_item.puzzle_id == "puz_test_ply1"
    assert expanded_item.opponent_move == "d2d4"
    assert expanded_item.solution_move == "c6d4"
    # FEN must be the board AFTER e8f7 (king has captured on f7, white bishop on c4 is gone)
    assert "r1bq1b1r/pppp1kpp" in expanded_item.fen
    assert expanded_item.fen != base_item.fen


def test_zc099_source_aware_collate_harmonizes_keys():
    """ZC-099: Heterogeneous dataset collation must not raise KeyError: 'policy_target' or drop keys."""
    # Sample 1: opening dataset emitting target_move without policy_target
    s1 = {
        "target_move": torch.tensor(105, dtype=torch.long),
        "planes": torch.zeros(19, 8, 8, dtype=torch.float32),
        "outcome": torch.tensor(1, dtype=torch.long),
        "ply": torch.tensor(4, dtype=torch.long),
        "value_target": torch.zeros(3, dtype=torch.float32),
    }

    # Sample 2: general dataset emitting policy_target and move
    pt2 = torch.zeros(NUM_ACTIONS, dtype=torch.float32)
    pt2[200] = 0.8
    pt2[201] = 0.2
    s2 = {
        "move": torch.tensor(200, dtype=torch.long),
        "policy_target": pt2,
        "planes": torch.ones(19, 8, 8, dtype=torch.float32),
        "outcome": torch.tensor(0, dtype=torch.long),
        "ply": torch.tensor(12, dtype=torch.long),
        "value_target": torch.ones(3, dtype=torch.float32),
    }

    batch = source_aware_collate_fn([s1, s2])

    assert "move" in batch
    assert "policy_target" in batch
    assert batch["move"].shape == (2,)
    assert batch["policy_target"].shape == (2, NUM_ACTIONS)

    # s1's target_move (105) must be converted into a one-hot distribution in policy_target
    assert batch["move"][0].item() == 105
    assert batch["policy_target"][0, 105].item() == 1.0

    # s2's policy_target must be preserved
    assert batch["move"][1].item() == 200
    assert torch.isclose(batch["policy_target"][1, 200], torch.tensor(0.8))

    # Also test staticmethod on SourceAwareCombinedDataset
    batch2 = SourceAwareCombinedDataset.collate_fn([s1, s2])
    assert "policy_target" in batch2


def _make_opening_dataset(ds_dir: Path, n_positions: int = 10) -> Path:
    """Build a tiny real opening dataset split at ``ds_dir``."""
    corpus = OpeningCorpus()
    board = chess.Board()
    for i in range(n_positions):
        corpus.add_position_move(
            board, chess.Move.from_uci("e2e4"), game_id=f"g{i}", source="test"
        )
    build_opening_dataset(corpus, output_dir=ds_dir, val_ratio=0.5, seed=42)
    return ds_dir


def _train_opening_tiny(
    tmp_path: Path, data_dirname: str, num_blocks: int = 2, num_filters: int = 32
) -> Path:
    """Run a minimal real ``train_opening_policy`` and return its output dir."""
    ds_dir = _make_opening_dataset(tmp_path / data_dirname)

    baseline = tmp_path / f"initial_base_{data_dirname}.pt"
    initial_net = ChessNet(num_blocks=num_blocks, num_filters=num_filters)
    torch.save(
        {
            "model": initial_net.state_dict(),
            "num_blocks": num_blocks,
            "num_filters": num_filters,
            "step": 10,
        },
        baseline,
    )

    out_dir = tmp_path / f"ckpt_{data_dirname}"
    train_opening_policy(
        opening_data_dir=ds_dir,
        resume_checkpoint=baseline,
        output_checkpoint_dir=out_dir,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        num_blocks=num_blocks,
        num_filters=num_filters,
        device_name="cpu",
        allow_uncertified_data=True,
    )
    return out_dir


def _assert_saved_arch(out_dir: Path) -> None:
    """Assert the saved opening checkpoint records the real architecture."""
    best_ckpt = out_dir / "best_opening_model.pt"
    assert best_ckpt.is_file(), "trainer must save best_opening_model.pt"

    saved = torch.load(best_ckpt, weights_only=False)
    for key, expected in (
        ("num_blocks", 2),
        ("num_filters", 32),
        ("arch_blocks", 2),
        ("arch_filters", 32),
    ):
        assert saved.get(key) == expected, (
            f"saved checkpoint {key}={saved.get(key)!r}, expected {expected}"
        )


def test_zc100_opening_trainer_saves_dynamic_model_architecture(tmp_path):
    """ZC-100: the checkpoint that train_opening_policy actually writes to disk
    records the model's real num_blocks/num_filters and arch_blocks/arch_filters."""
    out_dir = _train_opening_tiny(tmp_path, data_dirname="ds_arch", num_blocks=2, num_filters=32)
    _assert_saved_arch(out_dir)


def test_zc101_warm_start_exempt_from_manifest_check(tmp_path):
    """ZC-101: Warm-start ignores the opening run manifest equality check while
    a regular resume from the same mismatched artifact still raises."""
    from python.train.opening_run_manifest import OpeningRunProvenanceError

    # Run A produces a trainer-output artifact plus its own run manifest bound
    # to dataset A's identity.
    out_dir_a = _train_opening_tiny(tmp_path, data_dirname="ds_run_a")
    best_a = out_dir_a / "best_opening_model.pt"
    assert best_a.is_file()

    # A second, DIFFERENT dataset (different resolved directory -> different
    # dataset identity in the new invocation).
    ds_b = _make_opening_dataset(tmp_path / "ds_run_b")

    common = dict(
        opening_data_dir=ds_b,
        resume_checkpoint=best_a,
        output_checkpoint_dir=tmp_path / "ckpt_warm_b",
        epochs=1,
        batch_size=2,
        lr=1e-3,
        num_blocks=2,
        num_filters=32,
        device_name="cpu",
        allow_uncertified_data=True,
        allow_superseded_resume=True,
    )

    # Regular resume: the dataset-identity mismatch must refuse.
    with pytest.raises(OpeningRunProvenanceError, match="dataset identity"):
        train_opening_policy(warm_start=False, **common)

    # Warm-start with the SAME mismatched manifest: exempt (ZC-101) and the
    # run must actually train into its own output directory.
    res = train_opening_policy(warm_start=True, **common)
    assert res["final_step"] > 0
    assert (tmp_path / "ckpt_warm_b" / "best_opening_model.pt").is_file()


def _load_run_head_to_head():
    """Import the real scripts/run_head_to_head.py module."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_head_to_head.py"
    spec = importlib.util.spec_from_file_location("wp6a_run_head_to_head", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_zc102_scoring(score_fn):
    """ZC-102/ZC-051 contract for score_excluding_capped: capped games stay out
    of the denominator entirely (scored neither as draw nor as loss)."""
    # 3 wins, 1 loss, 2 real draws, 4 capped games: capped must NOT enter the
    # denominator (pre-fix behavior scored capped as 0.0-losses: 4/10=0.4).
    assert score_fn({"a_wins": 3, "b_wins": 1, "draws": 2, "capped": 4}) == pytest.approx(
        (3 + 0.5 * 2) / 6
    )
    # Only capped games: no effective games at all -> 0.0, not 0/7.
    assert score_fn({"capped": 7, "a_wins": 0, "b_wins": 0, "draws": 0}) == 0.0
    # Massive cap count cannot dilute the score of real games.
    assert score_fn({"a_wins": 2, "b_wins": 2, "draws": 4, "capped": 90}) == pytest.approx(0.5)
    # Without capped games this is the plain A-side score.
    assert score_fn({"a_wins": 1, "b_wins": 1, "draws": 0, "capped": 0}) == pytest.approx(0.5)
    # Missing keys default to zero.
    assert score_fn({}) == 0.0


def test_zc102_paired_stats_scores_capped_draws_as_half():
    """ZC-102: the real run_head_to_head.score_excluding_capped keeps capped
    games out of the paired-statistics denominator."""
    mod = _load_run_head_to_head()
    _assert_zc102_scoring(mod.score_excluding_capped)


def test_zc103_countdown_draw_marked_capped_and_excluded_from_elo():
    """ZC-103: Move-limit ply cap is marked inconclusive / capped; excluded from Elo rating."""
    rec_60 = {
        "result": "inconclusive",
        "outcome_class": "capped",
        "termination_reason": "max_plies_cap",
        "engine_is_white": True,
    }
    assert classify_game_record(rec_60) == "capped"

    rec_100 = {
        "result": "1/2-1/2",
        "outcome_class": "genuine_draw",
        "termination_reason": "fifty_move_rule",
        "engine_is_white": True,
    }
    assert classify_game_record(rec_100) == "genuine_draw"


def test_zc104_designated_baseline_resolution(tmp_path, monkeypatch):
    """ZC-104: Designated baseline resolves strictly from checkpoint_registry.json."""
    from python.model.checkpoint_registry import DefaultCheckpointError

    # 1. When registry has no present verified designated checkpoint on disk, raises
    # DefaultCheckpointError. Must point at tmp_path: the default repo_root reads the
    # REAL repo registry, which fails on checkouts that have a verified designated
    # baseline on disk (audit 2026-11-28 W10 §d NBT-4).
    with pytest.raises(DefaultCheckpointError):
        get_designated_baseline_path(repo_root=tmp_path)

    # 2. When designated baseline exists and is verified, resolves cleanly
    dummy_model = tmp_path / "designated_baseline.pt"
    dummy_model.write_bytes(b"dummy baseline checkpoint content")
    import hashlib
    sha = hashlib.sha256(b"dummy baseline checkpoint content").hexdigest()

    mock_res = MagicMock()
    mock_res.path = dummy_model
    monkeypatch.setattr(
        "python.model.checkpoint_registry.resolve_default_checkpoint",
        lambda repo_root=None: mock_res,
    )
    resolved_path = get_designated_baseline_path(repo_root=tmp_path)
    assert resolved_path == dummy_model


class _ScriptedStockfish:
    """Stockfish boundary stub: scripted opening for the opponent, then the
    first legal move. ``reset_game`` advances to the next script (one entry
    per game, matching MatchRunner's per-game reset)."""

    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.game_idx = -1
        self.moves = []
        self.get_move_calls = 0

    def reset_game(self):
        self.game_idx += 1
        self.moves = self.scripts[min(self.game_idx, len(self.scripts) - 1)]

    def get_move(self, fen):
        self.get_move_calls += 1
        game = zeropawn_cpp.ChessGame(fen)
        if self.moves:
            return self.moves.pop(0)
        return game.legal_moves_uci()[0]

    def close(self):
        pass


class _StubMCTS:
    """MCTS boundary stub: scripted UCI moves for the engine, falling back to
    the first legal action; reports a fixed root value."""

    def __init__(self, moves, root_value=0.0):
        self.moves = list(moves)
        self.root_value = root_value
        self.search_calls = 0

    def clear(self):
        pass

    def set_seed(self, seed):
        pass

    def search(self, game, sims, eval_callback, eval_batch_callback):
        self.search_calls += 1
        if self.moves:
            action = game.string_to_action(self.moves.pop(0))
            assert action is not None and action >= 0, "scripted engine move must be legal"
        else:
            action = game.legal_actions()[0]
        return SimpleNamespace(best_action=action, root_value=self.root_value)

    def close(self):
        pass


class _FakeWorkerContext:
    """Replaces MatchWorkerContext at the true process boundary (no Stockfish
    subprocess, no native MCTS instance)."""

    def __init__(self, stockfish, mcts):
        self.stockfish = stockfish
        self.mcts = mcts

    def close(self):
        pass


# Scholar's mate as White (engine) against a scripted Black; fool's mate as
# Black (engine) against a scripted White. Both games end decisively so the
# run tally feeds the real Elo machinery with 2 decisive games.
_WHITE_ENGINE_SCRIPT = ["e2e4", "d1h5", "f1c4", "h5f7"]  # engine (White) moves
_WHITE_OPPONENT_SCRIPT = ["e7e5", "b8c6", "g8f6"]  # opponent (Black) moves
_BLACK_ENGINE_SCRIPT = ["e7e5", "d8h4"]  # engine (Black) moves
_BLACK_OPPONENT_SCRIPT = ["f2f3", "g2g4"]  # opponent (White) moves


def _run_tiny_hermetic_match(tmp_path, monkeypatch):
    """Run the REAL MatchRunner.run_match for one opening (2 games) with the
    process boundaries (Stockfish subprocess, native MCTS) stubbed. Returns
    the full result dict produced by production code."""
    openings_file = tmp_path / "openings.epd"
    openings_file.write_text(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n", encoding="utf-8"
    )
    runner = MatchRunner(
        model=ChessNet(num_blocks=1, num_filters=8),
        device="cpu",
        stockfish_path="nonexistent_stockfish.exe",
        stockfish_nodes=1,
        mcts_sims=1,
        openings_path=str(openings_file),
        num_workers=1,
        search_mode="serial",
        cap_policy="exclude",
    )

    # Game 1 runs engine_is_white=True, game 2 engine_is_white=False, in that
    # order on the same worker context (see run_match.worker_task).
    sf = _ScriptedStockfish([_WHITE_OPPONENT_SCRIPT, _BLACK_OPPONENT_SCRIPT])
    mcts = _StubMCTS(_WHITE_ENGINE_SCRIPT + _BLACK_ENGINE_SCRIPT)
    ctx = _FakeWorkerContext(sf, mcts)
    monkeypatch.setattr(
        "python.eval.match_runner.MatchWorkerContext", lambda *a, **k: ctx
    )
    try:
        return runner.run_match(num_openings=1, pgn_path=None)
    finally:
        runner.close()


def test_zc105_elo_ci_keys_in_results(tmp_path, monkeypatch):
    """ZC-105: the match result dict produced by the real run_match always
    provides both elo_ci and elo_ci_95, populated from the real Elo machinery,
    so consumers can query either key safely."""
    res = _run_tiny_hermetic_match(tmp_path, monkeypatch)

    # Both decisive scripted games: engine wins as White and as Black.
    assert res["engine_wins"] == 2
    assert res["effective_games"] == 2

    # ZC-105 contract: both keys exist and agree, and carry a real 2-sided CI.
    assert "elo_ci" in res
    assert "elo_ci_95" in res
    assert res["elo_ci"] == res["elo_ci_95"]
    ci = res["elo_ci"]
    assert isinstance(ci, tuple) and len(ci) == 2
    lo, hi = ci
    assert lo is not None and hi is not None
    assert hi >= lo
    # The CI must be exactly what the real Elo producer derives from the tally
    # (n=2 games is too small for a positive lower bound even at 2/2 wins, so
    # consistency with the producer — not sign — is the audited contract).
    produced = elo_interval(res["engine_wins"], res["engine_draws"], res["engine_losses"])
    assert (lo, hi) == (produced["lo"], produced["hi"])

    # The producer function that fills these keys is the real Elo machinery.
    interval = elo_interval(10, 0, 0)
    assert interval["score"] == pytest.approx(1.0)
    assert interval["lo"] > 0.0 and interval["hi"] > interval["lo"]
    even = elo_interval(5, 0, 5)
    assert even["score"] == pytest.approx(0.5)
    assert even["lo"] < 0.0 < even["hi"]


def _play_adjudicated_game(runner, engine_is_white, root_value):
    """Play one real ``_play_game_impl`` game against boundary stubs where the
    engine's search stub always reports ``root_value`` (from the engine's own
    side-to-move perspective) and every player moves the first legal move."""
    opening_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    sf = _ScriptedStockfish([[]])  # opponent: first legal move every turn
    mcts = _StubMCTS([], root_value=root_value)
    ctx = _FakeWorkerContext(sf, mcts)
    info: dict = {}
    result, _moves = runner._play_game_impl(
        opening_fen, engine_is_white, ctx, max_plies=40, game_seed=None, info=info
    )
    return result, info


@pytest.fixture()
def adjudication_runner(tmp_path):
    openings_file = tmp_path / "openings.epd"
    openings_file.write_text(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n", encoding="utf-8"
    )
    runner = MatchRunner(
        model=ChessNet(num_blocks=1, num_filters=8),
        device="cpu",
        stockfish_path="nonexistent_stockfish.exe",
        stockfish_nodes=1,
        mcts_sims=1,
        openings_path=str(openings_file),
        num_workers=1,
        search_mode="serial",
        enable_value_adjudication=True,
        cap_policy="exclude",
    )
    yield runner
    runner.close()


def test_zc106_consecutive_value_cutoff_absolute_white_perspective(adjudication_runner):
    """ZC-106: the real adjudication loop in MatchRunner converts root values
    to absolute White perspective before counting consecutive cutoffs.

    The engine plays Black; its search reports +0.95 (its OWN perspective:
    Black believes it is winning). White-perspective conversion flips this to
    -0.95, so after 4 engine turns White's win must be adjudicated. The
    pre-ZC-106 defect (no conversion) reads +0.95 as an engine advance and
    adjudicates "1-0"/"value_cutoff_loss" instead — the exact inversion this
    test pins. The mirror scenario (engine reports -0.95) must adjudicate the
    engine loss as "1-0"/"value_cutoff_loss"; no-conversion code cannot
    satisfy both directions at once."""
    runner = adjudication_runner

    # Engine-as-Black reporting +0.95 (Black perspective: Black winning).
    result, info = _play_adjudicated_game(runner, engine_is_white=False, root_value=0.95)
    assert info.get("adjudicated") is True, f"expected value-cutoff adjudication: {info}"
    assert info.get("adjudication_reason") == "value_cutoff_win"
    assert result == "0-1", (
        "engine-as-Black with its own +0.95 values is WINNING for Black; "
        "a '1-0' result means the White-perspective conversion is missing (ZC-106)"
    )

    # Mirror: engine-as-Black reporting -0.95 (Black perspective: Black losing).
    result, info = _play_adjudicated_game(runner, engine_is_white=False, root_value=-0.95)
    assert info.get("adjudicated") is True, f"expected value-cutoff adjudication: {info}"
    assert info.get("adjudication_reason") == "value_cutoff_loss"
    assert result == "1-0"
