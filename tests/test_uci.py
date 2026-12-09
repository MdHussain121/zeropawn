"""Tests for UCI Protocol Engine implementation."""

import io
import sys

from python.uci.uci_engine import UCIEngine


def test_uci_protocol_handshake():
    """Verify standard UCI handshake (uci -> uciok, isready -> readyok)."""
    # S20-F04: explicit model-less CPU engine — never resolve the
    # registry-designated default or cuda-if-available.
    engine = UCIEngine(checkpoint_path="", device="cpu")

    # Capture stdout
    stdout_buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = stdout_buf
        assert engine.handle_line("uci") is True
        output = stdout_buf.getvalue()
        assert "id name ZeroPawn" in output
        assert "uciok" in output

        # Audit S5-09.4: the advertised-but-inert "Hash" option was removed
        # from the protocol surface (the C++ engine has no transposition
        # table and no setoption handler for it). The remaining 12 options
        # must still be advertised.
        assert "option name Hash" not in output
        for opt in (
            "WeightsFile",
            "Simulations",
            "CP_UCT",
            "FPU",
            "ReuseTree",
            "Device",
            "SearchMode",
            "BatchSize",
            "OwnBook",
            "BookFile",
            "BookPolicy",
            "BookMaxPly",
        ):
            assert f"option name {opt}" in output
        # A floor, not a snapshot: the adopted search/protocol options must all
        # be advertised, and the count may grow without breaking this check.
        assert output.count("option name ") >= 12
        for adopted in (
            "CP_UCT",
            "FPU",
            "Move Overhead",
            "MultiPV",
            "UCI_ShowWDL",
            "DirichletAlpha",
            "DirichletWeight",
            "VirtualLoss",
            "AdaptiveCPuct",
            "CPuctBase",
            "CPuctFactor",
            "RootOwnCPuct",
            "CPuctAtRoot",
            "FPUStrategy",
            "FPUValue",
        ):
            assert f"option name {adopted} " in output

        stdout_buf.truncate(0)
        stdout_buf.seek(0)
        assert engine.handle_line("isready") is True
        assert "readyok" in stdout_buf.getvalue()
    finally:
        sys.stdout = old_stdout


def test_uci_position_and_go():
    """Verify setting positions and searching with nodes limit."""
    engine = UCIEngine(checkpoint_path="", device="cpu")  # S20-F04: hermetic

    stdout_buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = stdout_buf
        # Initialize new game and play 2 plies
        assert engine.handle_line("ucinewgame") is True
        assert engine.handle_line("position startpos moves e2e4 e7e5") is True
        assert engine.game.get_fen().split()[1] == "w"  # White to move after e2e4 e7e5

        # Search with a small node limit
        stdout_buf.truncate(0)
        stdout_buf.seek(0)
        assert engine.handle_line("go nodes 15") is True
        if engine._search_thread is not None:
            engine._search_thread.join(timeout=30)  # async go: wait for bestmove
        output = stdout_buf.getvalue()
        assert "bestmove" in output
        # S5-09.4: depth is the honest constant 1 (MCTS exposes no depth);
        # the completed simulation count is reported as nodes.
        # Adoption ADP-05: `info` now carries the REAL tree depth reached plus
        # nps/time, instead of a hardcoded `depth 1` pretence.
        assert "info depth " in output
        assert " nodes " in output
        assert " nps " in output

        # Test quit
        assert engine.handle_line("quit") is False
    finally:
        sys.stdout = old_stdout


def test_uci_batched_search_options():
    """Verify SearchMode and BatchSize options and batched search execution."""
    engine = UCIEngine(checkpoint_path="", device="cpu")  # S20-F04: hermetic

    stdout_buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = stdout_buf
        engine.handle_line("uci")
        out = stdout_buf.getvalue()
        assert "option name SearchMode type combo default serial var serial var batched" in out
        assert "option name BatchSize type spin default 1 min 1 max 64" in out

        # Configure batched search
        assert engine.handle_line("setoption name SearchMode value batched") is True
        assert engine.search_mode == "batched"
        assert engine.handle_line("setoption name BatchSize value 8") is True
        assert engine.batch_size == 8

        # Run batched search
        stdout_buf.truncate(0)
        stdout_buf.seek(0)
        assert engine.handle_line("ucinewgame") is True
        assert engine.handle_line("position startpos") is True
        assert engine.handle_line("go nodes 20") is True
        if engine._search_thread is not None:
            engine._search_thread.join(timeout=30)  # async go: wait for bestmove
        go_out = stdout_buf.getvalue()
        assert "bestmove" in go_out
        assert "info depth " in go_out
        assert " nodes " in go_out
    finally:
        sys.stdout = old_stdout


def test_uci_auto_batch_size():
    """Verify UCIEngine supports batch_size='auto' and setoption BatchSize value auto."""
    engine = UCIEngine(batch_size="auto", checkpoint_path="", device="cpu")  # S20-F04: hermetic
    assert engine.batch_size in (4, 16, 24, 32, 64)

    assert engine.handle_line("setoption name BatchSize value 32") is True
    assert engine.batch_size == 32

    assert engine.handle_line("setoption name BatchSize value auto") is True
    assert engine.batch_size in (4, 16, 24, 32, 64)


def _dummy_engine(tmp_path):
    """UCIEngine backed by a tiny deterministic checkpoint (no opening book)."""
    import torch

    from python.model.chess_net import ChessNet

    ckpt = tmp_path / "dummy_uci_model.pt"
    if not ckpt.exists():
        model = ChessNet(num_blocks=2, num_filters=32)
        torch.save(
            {"model": model.state_dict(), "num_blocks": 2, "num_filters": 32, "step": 1},
            ckpt,
        )
    return UCIEngine(checkpoint_path=str(ckpt), use_book=False)


def test_eval_callback_returns_contiguous_f32(tmp_path):
    """N-07 regression: the leaf callback returns a contiguous f32 ndarray policy.

    A Python-list policy forces a slow element-wise cast inside the pybind
    evaluator; the contiguous ndarray keeps the zero-copy numpy fast path.
    """
    import numpy as np

    engine = _dummy_engine(tmp_path)
    game = engine.zeropawn_cpp.ChessGame()
    policy, value = engine._eval_callback(game)

    assert isinstance(policy, np.ndarray)
    assert policy.dtype == np.float32
    assert policy.flags["C_CONTIGUOUS"]
    assert policy.shape == (game.num_actions(),)
    assert abs(float(policy.sum()) - 1.0) < 1e-4
    assert -1.0 <= value <= 1.0

    # No-model fallback is also ndarray-shaped (uniform policy).
    engine.model = None
    policy0, value0 = engine._eval_callback(game)
    assert isinstance(policy0, np.ndarray)
    assert abs(float(policy0.sum()) - 1.0) < 1e-4
    assert value0 == 0.0


def test_eval_callback_preserves_repetition_plane(tmp_path):
    """N-07 correctness: encoding the live game keeps the repetition flag on
    plane 30 (cpp/src/encoder.cpp "Plane 30: Repetition flag").

    The removed ChessGame(get_fen()) round-trip reconstructed the position
    without move history, so any once-repeated position encoded with the
    repetition plane all zeros — subtly different network inputs than every
    other path. A non-repetition control position with history proves the
    flag is actually repetition-driven, not just history-driven (S20-F02:
    the old assertion read plane 18, inside the t=-1 history block, which is
    1.0 after ANY first move and therefore passed vacuously).
    """
    import numpy as np

    engine = _dummy_engine(tmp_path)

    def play(ucis):
        game = engine.zeropawn_cpp.ChessGame()
        for target_uci in ucis:
            uci_list = [game.action_to_string(a) for a in game.legal_actions()]
            game.apply_action(game.legal_actions()[uci_list.index(target_uci)])
        return game

    # Knight shuffle out-and-back twice: the startpos position recurs, so the
    # repetition flag must be set on plane 30 of the live encoding.
    game = play(("g1f3", "g8f6", "f3g1", "f6g8"))
    live_planes = engine.zeropawn_cpp.encode_state(game)
    assert float(live_planes[30].max()) > 0.0, (
        "repetition flag (plane 30) must survive live encoding of a repeated position"
    )

    # Control: same history depth, no repetition — plane 30 must stay zero
    # while the t=-1 history block (plane 18) is populated.
    control = play(("e2e4", "e7e5", "g1f3"))
    control_planes = engine.zeropawn_cpp.encode_state(control)
    assert float(control_planes[30].max()) == 0.0, (
        "non-repetition position with history must not set the repetition plane"
    )
    assert float(control_planes[18].max()) > 0.0, (
        "control must carry t=-1 history (proves the plane-30 check is repetition-driven)"
    )

    # The engine callback must agree with the direct live encoding.
    policy, value = engine._eval_callback(game)
    assert policy.shape[0] == game.num_actions()
    assert np.isfinite(policy).all()


def _write_one_position_book(tmp_path, uci_move: str = "e2e4") -> str:
    """Synthesize a tiny one-position book: startpos -> ``uci_move``."""
    import json

    import chess as pychess

    board = pychess.Board()
    key = board.epd(en_passant="pawns")
    book = {
        "positions": {
            key: {
                "canonical_key": key,
                "fen": board.fen(),
                "side_to_move": True,
                "ply": 0,
                "moves": {
                    uci_move: {
                        "uci": uci_move,
                        "frequency": 10,
                        "qualification": "frequency",
                    }
                },
            }
        },
        "summary": {},
    }
    book_path = tmp_path / "tiny_book.json"
    book_path.write_text(json.dumps(book), encoding="utf-8")
    return str(book_path)


def test_book_move_announced_and_no_search(tmp_path):
    """S8-01: in-book `go` short-circuits and must announce it.

    The reply must be prefixed with `info string book move <uci>` so GUIs and
    measurement harnesses can distinguish a book reply from a searched one,
    and no MCTS search may run (the go budget is not honored on this path).
    """
    book_path = _write_one_position_book(tmp_path)
    # checkpoint_path="" = explicit model-less engine (uniform policy):
    # fast, CPU-only, and guarantees no checkpoint is loaded.
    engine = UCIEngine(checkpoint_path="", book_path=book_path, use_book=True)

    search_calls = []

    class _SearchCountingMCTS:
        """Forwarding proxy: the pybind MCTS object is read-only, so wrap it."""

        def __init__(self, inner):
            self._inner = inner

        def search(self, *args, **kwargs):
            search_calls.append(args)
            return self._inner.search(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    engine.mcts = _SearchCountingMCTS(engine.mcts)

    stdout_buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = stdout_buf
        assert engine.handle_line("ucinewgame") is True
        assert engine.handle_line("position startpos") is True
        assert engine.handle_line("go nodes 15") is True
        if engine._search_thread is not None:
            engine._search_thread.join(timeout=30)
        output = stdout_buf.getvalue()
    finally:
        sys.stdout = old_stdout

    assert "info string book move e2e4" in output, output
    assert "bestmove e2e4" in output, output
    # Book short-circuit: exactly one node "searched" (the book lookup), and
    # the MCTS search never ran despite the nodes budget.
    assert "info depth 1 nodes 1" in output, output
    assert search_calls == [], "in-book go must not run the MCTS search"
    assert engine._last_search_ran is False


def test_model_less_engine_reports_honest_depth(tmp_path):
    """S5-09.4: a searched (non-book) go reports the real tree depth (>= 1), never the fabricated constant 10."""
    book_path = _write_one_position_book(tmp_path)
    engine = UCIEngine(checkpoint_path="", book_path=book_path, use_book=False)

    stdout_buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = stdout_buf
        assert engine.handle_line("ucinewgame") is True
        assert engine.handle_line("position startpos") is True
        assert engine.handle_line("go nodes 12") is True
        if engine._search_thread is not None:
            engine._search_thread.join(timeout=60)
        output = stdout_buf.getvalue()
    finally:
        sys.stdout = old_stdout

    assert "bestmove" in output, output
    depth_line = [line for line in output.splitlines() if line.startswith("info depth ")][0]
    reported_depth = int(depth_line.split()[2])
    # The reported depth is the tree depth the selection phase actually
    # reached: at least 1 for a searched (non-book) move, and never the old
    # fabricated constant.
    assert reported_depth >= 1, output
    assert "seldepth" in depth_line, output
    assert "info depth 10 nodes" not in output, output
