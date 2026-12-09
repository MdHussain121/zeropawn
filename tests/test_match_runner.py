"""Unit tests for MatchRunner and StockfishPlayer."""

from __future__ import annotations

import inspect
import threading
import time
from pathlib import Path
import pytest
import torch

import zeropawn_cpp
from python.model.chess_net import ChessNet
from python.cli.common import get_default_stockfish_path
from python.eval.match_runner import (
    StockfishPlayer,
    MatchRunner,
    check_search_mode,
    require_serial_search,
    engine_outcome,
    score_board_results,
)


def _resolve_test_stockfish() -> str:
    sf = get_default_stockfish_path()
    if sf is None or not sf.is_file():
        pytest.skip("Stockfish executable not found in tools/ or system PATH.")
    return str(sf)


def test_stockfish_player_basic():
    sf_bin = _resolve_test_stockfish()
    print("\n  [Op 1/2] Connecting to Stockfish engine (nodes=100)...")
    sf = StockfishPlayer(stockfish_path=sf_bin, nodes=100)
    try:
        start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        print("  [Op 2/2] Querying best move for standard starting position...")
        move = sf.get_move(start_fen)
        assert move != ""
        assert len(move) in (4, 5)
        print(f"    [OK] Stockfish responded with valid move: '{move}'")
    finally:
        sf.close()


def test_match_runner_single_pair(tmp_path):
    sf_bin = _resolve_test_stockfish()
    openings_file = Path("data/openings/eval_openings_50.epd")
    if not openings_file.is_file():
        openings_file = tmp_path / "test_openings.epd"
        openings_file.write_text(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1\n", encoding="utf-8"
        )

    print(
        "\n  [Op 1/2] Initializing MatchRunner (ChessNet dummy model, Stockfish at 50 nodes, 10 MCTS sims)..."
    )
    model = ChessNet(num_blocks=2, num_filters=32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runner = MatchRunner(
        model=model,
        device=device,
        stockfish_path=sf_bin,
        stockfish_nodes=50,
        mcts_sims=10,
        openings_path=str(openings_file),
    )
    try:
        # Run match with 1 opening (2 games total: 1 White, 1 Black)
        print("  [Op 2/2] Executing 1 opening pair match (2 games: White & Black)...")
        results = runner.run_match(num_openings=1)
        assert results["total_games"] == 2
        decided = results["engine_wins"] + results["engine_draws"] + results["engine_losses"]
        assert decided <= 2
        assert results.get("capped_games", 0) == 2 - decided
        assert 0.0 <= results["engine_score"] <= 1.0
        assert 0.0 <= results["draw_rate"] <= 1.0
        print(
            f"    [OK] Match Completed: {results['total_games']} games | Wins: {results['engine_wins']} | Draws: {results['engine_draws']} | Losses: {results['engine_losses']} | Score: {results['engine_score']:.2f}"
        )
    finally:
        runner.close()


def test_elo_diff_ci_shape_and_edges():
    from python.cli.commands_match import _elo_diff_ci

    mid = _elo_diff_ci(3, 4, 3)
    assert "95% CI" in mid and "N=10" in mid
    # Even score centers near zero
    assert "+0.0" in _elo_diff_ci(1, 2, 1) or "-0.0" in _elo_diff_ci(1, 2, 1)
    # Edges never invent numbers
    assert _elo_diff_ci(0, 0, 2).startswith("n/a")
    assert _elo_diff_ci(2, 0, 0).startswith("n/a")
    assert _elo_diff_ci(0, 0, 0).startswith("n/a")


# ---------------------------------------------------------------------------
# Stage 1 Item 3b: board-relative results (no Stockfish binary / model needed)
# ---------------------------------------------------------------------------

WHITE_MATED_FEN = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 1"
BLACK_MATED_FEN = "r1bqkbnr/pppp1Qpp/2n5/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 1"
STALEMATE_FEN = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"


class _FakeSearchResult:
    def __init__(self, best_action: int, root_value: float) -> None:
        self.best_action = best_action
        self.root_value = root_value


class _FakeMCTS:
    """Stub MCTS: scripted root value; best action picked by callback."""

    def __init__(self, root_value: float = 0.0, move_fn=None) -> None:
        self.root_value = root_value
        self.move_fn = move_fn
        self.seen_sides: list[bool] = []

    def clear(self) -> None:
        pass

    def reset_root(self) -> None:
        pass

    def search(self, game, sims, cb, batch_cb=None):
        assert callable(cb), "eval callback must be callable"
        if batch_cb is not None:
            assert callable(batch_cb), "batch eval callback must be callable"
        self.seen_sides.append(bool(game.side_to_move()))
        if self.move_fn is not None:
            best = self.move_fn(game)
        else:
            legal = game.legal_actions()
            best = legal[0]
        return _FakeSearchResult(best, self.root_value)


class _FakeStockfish:
    def __init__(self, move_fn) -> None:
        self.move_fn = move_fn

    def reset_game(self) -> None:
        pass

    def get_move(self, fen: str) -> str:
        return self.move_fn(fen)


class _FakeCtx:
    def __init__(self, mcts, stockfish) -> None:
        self.mcts = mcts
        self.stockfish = stockfish


def _bare_runner(mcts_sims: int = 10) -> MatchRunner:
    runner = MatchRunner.__new__(MatchRunner)
    runner.mcts_sims = mcts_sims
    runner.search_mode = "serial"
    return runner


def _legal_reply(fen: str) -> str:
    import chess

    moves = list(chess.Board(fen).legal_moves)
    assert moves, f"no legal moves in {fen}"
    return moves[0].uci()


def test_engine_outcome_table():
    assert engine_outcome("1-0", True) == "win"
    assert engine_outcome("1-0", False) == "loss"
    assert engine_outcome("0-1", True) == "loss"
    assert engine_outcome("0-1", False) == "win"
    assert engine_outcome("1/2-1/2", True) == "draw"
    assert engine_outcome("1/2-1/2", False) == "draw"


def test_score_board_results_split_colors():
    tally = score_board_results(["1-0", "0-1", "1/2-1/2"], ["1-0", "0-1"])
    # As White: 1W/1D/1L; as Black: "1-0" is a loss, "0-1" is a win.
    assert tally == {"engine_wins": 2, "engine_draws": 1, "engine_losses": 2}


@pytest.mark.parametrize(
    ("fen", "engine_is_white", "expected"),
    [
        (WHITE_MATED_FEN, True, "0-1"),  # engine (White) mated
        (WHITE_MATED_FEN, False, "0-1"),  # board-relative: same string
        (BLACK_MATED_FEN, True, "1-0"),  # board-relative: Black mated
        (BLACK_MATED_FEN, False, "1-0"),  # engine (Black) mated
        (STALEMATE_FEN, True, "1/2-1/2"),
        (STALEMATE_FEN, False, "1/2-1/2"),
    ],
)
def test_worker_terminal_results_board_relative(fen, engine_is_white, expected):
    runner = _bare_runner()
    ctx = _FakeCtx(_FakeMCTS(), _FakeStockfish(_legal_reply))
    assert runner._play_game_worker(fen, engine_is_white, ctx) == expected


@pytest.mark.parametrize(
    ("engine_is_white", "expected"),
    [(True, "0-1"), (False, "1-0")],
)
def test_worker_resign_adjudication_board_relative(engine_is_white, expected):
    # Engine losing on its own turns 4x -> engine forfeits, board-relative.
    runner = _bare_runner()
    ctx = _FakeCtx(_FakeMCTS(root_value=-1.0), _FakeStockfish(_legal_reply))
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert runner._play_game_worker(start, engine_is_white, ctx, max_plies=150) == expected


@pytest.mark.parametrize(
    ("engine_is_white", "expected"),
    [(True, "1-0"), (False, "0-1")],
)
def test_worker_winning_adjudication_board_relative(engine_is_white, expected):
    runner = _bare_runner()
    ctx = _FakeCtx(_FakeMCTS(root_value=1.0), _FakeStockfish(_legal_reply))
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert runner._play_game_worker(start, engine_is_white, ctx, max_plies=150) == expected


def test_worker_stockfish_illegal_move_forfeit_board_relative():
    # Stockfish to move replies illegally -> mover (NOT engine) forfeits.
    runner = _bare_runner()
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    ctx = _FakeCtx(_FakeMCTS(), _FakeStockfish(lambda fen: "0000"))
    # Engine White: stockfish (Black) never moves; engine moves e2e4-like first
    # legal move, then stockfish replies illegally on its turn.
    assert runner._play_game_worker(start, True, ctx) == "1-0"
    assert runner._play_game_worker(start, False, ctx) == "0-1"


def test_worker_engine_illegal_move_forfeit_board_relative():
    # Engine to move returns an illegal action -> engine forfeits.
    runner = _bare_runner()
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"  # after 1.e4
    probe = zeropawn_cpp.ChessGame(fen)
    illegal_idx = zeropawn_cpp.move_to_index(probe, "e2e4")
    assert not probe.is_legal("e2e4")
    ctx = _FakeCtx(_FakeMCTS(move_fn=lambda game: illegal_idx), _FakeStockfish(_legal_reply))
    # Engine Black to move plays illegally -> Black loses -> White wins -> "1-0".
    assert runner._play_game_worker(fen, False, ctx) == "1-0"


@pytest.mark.parametrize("engine_is_white", [True, False])
def test_worker_engine_moves_own_color(engine_is_white):
    """Regression: side_to_move() is bool; engine must move its own pieces."""
    runner = _bare_runner()
    mcts = _FakeMCTS()
    ctx = _FakeCtx(mcts, _FakeStockfish(_legal_reply))
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    runner._play_game_worker(start, engine_is_white, ctx, max_plies=6)
    assert mcts.seen_sides, "MCTS was never asked to move"
    assert all(s == engine_is_white for s in mcts.seen_sides)


def test_search_mode_plumbing():
    assert check_search_mode("serial") == "serial"
    assert check_search_mode("batched") == "batched"
    with pytest.raises(ValueError):
        check_search_mode("hyper")
    require_serial_search("serial", "test")
    # With search_batched implemented in zeropawn_cpp, batched passes
    require_serial_search("batched", "test")
    # If search_batched were absent, require_serial_search raises RuntimeError
    orig = getattr(zeropawn_cpp.MCTS, "search_batched", None)
    try:
        delattr(zeropawn_cpp.MCTS, "search_batched")
        with pytest.raises(RuntimeError):
            require_serial_search("batched", "test")
    finally:
        if orig is not None:
            setattr(zeropawn_cpp.MCTS, "search_batched", orig)
    # Default is serial (contract: behavior == today's serial path).
    sig = inspect.signature(MatchRunner.__init__)
    assert sig.parameters["search_mode"].default == "serial"
    # NOTE: no clock/time-loss path exists in this runner (no chess clocks),
    # so resignation/checkmate/illegal-move cover all terminal adjudications.


def test_elo_interval_shape():
    from python.eval.match_runner import elo_interval

    even = elo_interval(2, 4, 2)
    assert even["elo_diff"] == 0.0
    assert even["lo"] < 0.0 < even["hi"]
    assert even["score"] == 0.5
    strong = elo_interval(60, 8, 32)
    assert 90.0 < strong["elo_diff"] < 110.0  # s=0.64 -> ~+100
    assert strong["lo"] < strong["elo_diff"] < strong["hi"]
    empty = elo_interval(0, 0, 0)
    assert empty == {"elo_diff": None, "lo": None, "hi": None, "score": 0.0}
    shutout = elo_interval(0, 0, 5)
    assert shutout["elo_diff"] is None and shutout["score"] == 0.0


def test_pgn_write_and_rescore_roundtrip(tmp_path):
    import chess
    from python.eval.match_runner import write_match_pgn, rescore_pgn

    # Fool's mate: black mates white.
    start = chess.Board()
    for mv in ["f2f3", "e7e5", "g2g4", "d8h4"]:
        start.push_uci(mv)
    assert start.is_checkmate()
    games = [
        {
            "opening_idx": 0,
            "opening_fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "engine_is_white": False,
            "result": "0-1",
            "moves": ["f2f3", "e7e5", "g2g4", "d8h4"],
            "seed": 42,
        },
        {
            "opening_idx": 0,
            "opening_fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "engine_is_white": True,
            "result": "1/2-1/2",
            "moves": ["e2e4", "e7e5"],
            "seed": 43,
        },
    ]
    pgn = write_match_pgn(games, tmp_path / "m.pgn")
    resc = rescore_pgn(pgn)
    assert resc["games"] == 2 and resc["clean_games"] == 2
    assert resc["problem_rows"] == []
    # Engine black won game 0, drew game 1 as white.
    assert (resc["engine_wins"], resc["engine_draws"], resc["engine_losses"]) == (1, 1, 0)

    # A contradictory record is flagged.
    bad = [dict(games[0], result="1-0")]
    resc2 = rescore_pgn(write_match_pgn(bad, tmp_path / "b.pgn"))
    assert len(resc2["problem_rows"]) == 1


def test_stockfish_elo_validation():
    import inspect
    from python.eval.match_runner import StockfishPlayer

    assert "set_elo" in dir(StockfishPlayer)
    sig = inspect.signature(MatchRunner.__init__)
    assert sig.parameters["seed"].default == 42
    assert sig.parameters["stockfish_elo"].default is None


def test_match_runner_batched_mode(tmp_path):
    sf_bin = _resolve_test_stockfish()
    openings_file = Path("data/openings/eval_openings_50.epd")
    if not openings_file.is_file():
        openings_file = tmp_path / "test_openings.epd"
        openings_file.write_text(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1\n", encoding="utf-8"
        )

    model = ChessNet(num_blocks=2, num_filters=32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runner = MatchRunner(
        model=model,
        device=device,
        stockfish_path=sf_bin,
        stockfish_nodes=50,
        mcts_sims=10,
        search_mode="batched",
        batch_size=8,
        openings_path=str(openings_file),
    )
    assert runner.search_mode == "batched"
    assert runner.batch_size == 8
    results = runner.run_match(num_openings=1)
    assert results["total_games"] == 2
    assert results["search_mode"] == "batched"


# ---------------------------------------------------------------------------
# Stage A: Elo argument order (P0-5) and interruption-safe match persistence
# ---------------------------------------------------------------------------


def test_elo_interval_w5_d10_l85_is_minus_382_not_minus_17():
    """The audit's regression case: W=5, D=10, L=85 -> ~-382 Elo, not ~-17.

    -382 is the correct logistic score for s = 0.10; -17 is what the swapped
    (wins, losses, draws) call produced (s = 0.475)."""
    from python.eval.match_runner import elo_interval

    result = elo_interval(5, 10, 85)
    assert result["elo_diff"] == pytest.approx(-381.7, abs=2.0)
    assert result["elo_diff"] < -300.0  # never the sign-flipped ~-17 value
    assert result["score"] == pytest.approx(0.10)
    assert result["lo"] < result["elo_diff"] < result["hi"]
    # And the mirrored result flips the sign exactly.
    mirrored = elo_interval(85, 10, 5)
    assert mirrored["elo_diff"] == pytest.approx(-result["elo_diff"])


def test_eval_elo_columns_from_orchestrator():
    """The orchestrator's Elo CSV helper yields real numbers in signature order."""
    from scripts.run_phase4_rl import eval_elo_columns

    cols = eval_elo_columns(5, 10, 85)
    assert cols[0] == pytest.approx(-381.7, abs=2.0)
    assert cols[1] < cols[0] < cols[2]  # lo < diff < hi
    assert all(isinstance(c, float) for c in cols)  # never "n/a"

    # Zero completed games (e.g. interrupted before any game): unbounded -> n/a.
    assert eval_elo_columns(0, 0, 0) == ["n/a", "n/a", "n/a"]
    # Shutout: point estimate exists but the Wald interval is unbounded.
    shutout = eval_elo_columns(0, 0, 100)
    assert shutout[0] is not None and shutout[1] == "n/a" and shutout[2] == "n/a"


def test_run_match_interrupt_preserves_completed_games(tmp_path, monkeypatch):
    """Interrupting a match keeps every finished game (PGN + callback), marks the
    result partial, and never fabricates a full-match tally (Stage A §7)."""
    import python.eval.match_runner as mr

    class FakeContext:
        def __init__(self, *args, **kwargs):
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(mr, "MatchWorkerContext", FakeContext)

    openings_file = tmp_path / "openings.epd"
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1",
    ]
    openings_file.write_text("\n".join(fens) + "\n", encoding="utf-8")

    model = ChessNet(num_blocks=1, num_filters=8)
    runner = MatchRunner(
        model=model,
        device="cpu",
        stockfish_path="nonexistent_stockfish.exe",
        stockfish_nodes=1,
        mcts_sims=1,
        openings_path=str(openings_file),
        num_workers=2,
        search_mode="serial",
    )
    # Patch out the instance bound method (workers call self._play_game_worker).
    persisted: list[dict] = []
    four_completed = threading.Event()
    slow = threading.Event()

    def _on_result(rec):
        persisted.append(rec)
        if len(persisted) >= 4:
            four_completed.set()

    def fake_play(
        opening_fen,
        engine_is_white,
        ctx,
        max_plies=150,
        game_seed=None,
        move_log=None,
        info_log=None,
    ):  # noqa: E501 - RL-20 adds the info_log channel
        if opening_fen == fens[1]:
            # Wait deterministically until the 4 non-interrupt games finish,
            # with a generous fallback timeout.
            four_completed.wait(timeout=10.0)
            slow.wait(timeout=0.05)
            raise KeyboardInterrupt("simulated user interrupt")
        if move_log is not None:
            move_log.extend(["e2e4", "e7e5"])
        return "1-0" if engine_is_white else "1/2-1/2"

    monkeypatch.setattr(runner, "_play_game_worker", fake_play)

    pgn_path = tmp_path / "match.pgn"
    result = runner.run_match(num_openings=3, pgn_path=pgn_path, on_game_result=_on_result)
    slow.set()

    assert result["interrupted"] is True
    assert "KeyboardInterrupt" in (result["error"] or "")
    assert result["completed_games"] == 4
    # No fabricated full-match tally: total_games reflects only played games.
    assert result["total_games"] == 4
    assert result["engine_wins"] + result["engine_draws"] + result["engine_losses"] == 4
    assert len(persisted) == 4
    # Incremental PGN survived the interruption.
    pgn_text = pgn_path.read_text(encoding="utf-8")
    assert pgn_text.count("[Event ") == 4
    # Engine identity is recorded (hash unavailable for a nonexistent binary).
    assert result["engine"]["path"] == "nonexistent_stockfish.exe"
    assert result["engine"]["sha256"] is None


def test_orchestrator_eval_persistence_helpers(tmp_path):
    """_init_eval_csv/_persist_* build durable artifacts without a live orchestrator."""
    from types import SimpleNamespace

    from scripts.run_phase4_rl import Phase4Orchestrator

    orch = object.__new__(Phase4Orchestrator)
    orch.log_dir = tmp_path
    orch.eval_csv_path = tmp_path / "eval_history.csv"
    orch.match_games_csv_path = tmp_path / "match_games.csv"
    orch.puzzle_eval_jsonl_path = tmp_path / "eval_puzzle_history.jsonl"
    orch._run_commit = "testcommit"
    orch.trainer = SimpleNamespace(step_num=7)
    orch.server = SimpleNamespace(model_version=3)
    orch.stockfish_elo = None
    orch.stockfish_nodes = 1000
    orch.eval_sims = None
    orch.is_verify_mode = True
    dummy_ckpt = tmp_path / "phase4_ckpt_v3_step7.pt"
    dummy_ckpt.write_bytes(b"dummy")
    orch._last_saved_ckpt_name = dummy_ckpt.name
    orch._last_saved_ckpt_path = str(dummy_ckpt)

    orch._init_eval_csv()
    orch._persist_puzzle_result(0.5, 5, 10)
    orch._persist_match_game(
        {
            "opening_idx": 1,
            "engine_is_white": True,
            "result": "1-0",
            "seed": 42,
            "moves": ["e2e4"],
        }
    )
    orch._append_eval_row(
        [
            1.0,
            0.1,
            7,
            3,
            dummy_ckpt.name,
            0.5,
            5,
            10,
            0.75,
            3,
            1,
            0,
            0.25,
            4,
            0,
            "cfg",
            "serial",
            0,
            -381.7,
            -500.0,
            -250.0,
            "abc123",
            "sf123",
            "testcommit",
            0,
            "stockfish",
            1500,
            1,
            200,
            4,
            10,
            0.4,
        ]
    )

    # eval_history: header + one row, with the partial/provenance columns.
    lines = orch.eval_csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].endswith(
        ",model_sha256,stockfish_sha256_16,commit,partial,"
        "sf_engine,sf_elo,sf_elo_verified,mcts_puzzle_sims,"
        "mcts_puzzle_solved,mcts_puzzle_total,mcts_puzzle_rate,"
        # Promotion evidence columns appended by the 2026-10-31 checkpoint &
        # artifact lifecycle remediation (audit CKP-15).
        "promotion_decision,promotion_reason,promotion_generation"
    )
    assert len(lines) == 2
    # match_games ledger: header + one per-game row.
    mg_lines = orch.match_games_csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(mg_lines) == 2 and "1-0" in mg_lines[1]
    # Puzzle JSONL written before the match with commit provenance.
    import json as _json

    record = _json.loads(orch.puzzle_eval_jsonl_path.read_text(encoding="utf-8").strip())
    assert record["type"] == "puzzle_policy" and record["commit"] == "testcommit"
    assert record["solve_rate"] == 0.5

    # A header-only file with the old schema is upgraded in place.
    old_csv = tmp_path / "old.csv"
    old_csv.write_text("timestamp,step\n", encoding="utf-8")
    orch.eval_csv_path = old_csv
    orch._init_eval_csv()
    assert old_csv.read_text(encoding="utf-8").startswith("timestamp,elapsed_hours")

    # A file WITH data rows and an old schema must fail closed, not mix schemas.
    old_csv.write_text("timestamp,step\n1,2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="archive"):
        orch._init_eval_csv()


def test_match_runner_eval_callback_array_contract():
    """MatchRunner serial eval callbacks return contiguous float32 ndarrays with
    finite, probability-like outputs (Stage A §8; the native binding fast-paths
    arrays — .tolist() returns are the historical 9-10% overhead)."""
    import numpy as np
    from types import SimpleNamespace

    import zeropawn_cpp

    runner = object.__new__(MatchRunner)
    runner.model = ChessNet(num_blocks=1, num_filters=8)
    runner.device = "cpu"
    runner._lock = threading.Lock()

    game = zeropawn_cpp.ChessGame()
    policy, value = runner._eval_callback(game)
    assert isinstance(policy, np.ndarray)
    assert policy.dtype == np.float32
    assert policy.shape == (4672,)
    assert policy.flags["C_CONTIGUOUS"]
    assert np.isfinite(policy).all()
    assert isinstance(value, float) and -1.0 <= value <= 1.0

    batch_policy, batch_values = runner._batched_eval_callback(
        np.stack([zeropawn_cpp.encode_state(game)] * 3)
    )
    assert batch_policy.dtype == np.float32 and batch_policy.shape == (3, 4672)
    assert batch_values.dtype == np.float32 and batch_values.shape == (3,)
    assert np.isfinite(batch_policy).all() and np.isfinite(batch_values).all()

    list_based = runner._eval_batch_callback([game, game])
    assert len(list_based) == 2
    for policy_item, _ in list_based:
        assert isinstance(policy_item, np.ndarray)
        assert policy_item.dtype == np.float32


def test_run_match_paired_analysis_with_capped_and_incomplete_games(tmp_path, monkeypatch):
    """Opening pairs with capped or incomplete games (regardless of whether the capped
    game occurs first or second in the pair) must be discarded cleanly without raising
    TypeError: 'NoneType' object does not support item assignment or iterating None."""
    import python.eval.match_runner as mr

    class FakeContext:
        def __init__(self, *args, **kwargs):
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(mr, "MatchWorkerContext", FakeContext)

    openings_file = tmp_path / "openings.epd"
    fens = [f"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 {i + 1}" for i in range(4)]
    openings_file.write_text("\n".join(fens) + "\n", encoding="utf-8")

    model = ChessNet(num_blocks=1, num_filters=8)
    runner = MatchRunner(
        model=model,
        device="cpu",
        stockfish_path="nonexistent_stockfish.exe",
        stockfish_nodes=1,
        mcts_sims=1,
        openings_path=str(openings_file),
        num_workers=1,
        search_mode="serial",
    )

    # Outcomes for openings:
    # Opening 0: White normal ("1-0"), Black capped ("1/2-1/2", outcome_class="capped")
    # Opening 1: White capped ("1/2-1/2", outcome_class="capped"), Black normal ("0-1") -> triggers None[black] bug
    # Opening 2: White normal ("1-0"), Black normal ("1/2-1/2") -> valid pair
    # Opening 3: White incomplete ("*"), Black normal ("1-0") -> triggers None[black] bug
    def fake_play(
        opening_fen,
        engine_is_white,
        ctx,
        max_plies=150,
        game_seed=None,
        move_log=None,
        info_log=None,
    ):
        idx = fens.index(opening_fen)
        if move_log is not None:
            move_log.extend(["e2e4", "e7e5"])
        if idx == 0:
            return "1-0" if engine_is_white else "1/2-1/2"
        elif idx == 1:
            return "1/2-1/2" if engine_is_white else "0-1"
        elif idx == 2:
            return "1-0" if engine_is_white else "1/2-1/2"
        else:
            return "*" if engine_is_white else "1-0"

    monkeypatch.setattr(runner, "_play_game_worker", fake_play)

    # Monkeypatch classify_game_record to set outcome_class="capped" for the capped draws
    orig_classify = mr.classify_game_record

    def patched_classify(rec):
        cls = orig_classify(rec)
        if rec.get("opening_idx") in (0, 1) and rec.get("result") == "1/2-1/2":
            rec["outcome_class"] = "capped"
            return "capped"
        return cls

    monkeypatch.setattr(mr, "classify_game_record", patched_classify)

    res = runner.run_match(num_openings=4)
    assert res is not None
    # Only opening 2 is a complete, uncapped pair
    assert res["pairing_analysis"]["pair_count"] == 1
    assert res["pairing_analysis"]["score"] == 0.75  # White win (1.0) + Black draw (0.5) -> (1.0 + 0.5)/2 = 0.75

