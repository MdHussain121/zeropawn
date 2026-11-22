"""Tests for Work Package WP-L01-CPP-BUILD-DOCS remediation.

Covers:
- ZC-263: UCI uppercase underpromotion alias to queen (e7e8N parsed as knight)
- ZC-264: Duplicated root aggregation logic in search() vs aggregate()
- ZC-266: THIRD_PARTY_NOTICES.md author attribution and NNUE notice
- ZC-267: LOCAL_PATCHES.md accurate description of Square::NO_SQ
- ZC-302: FetchContent pybind11 commit hash pin
- ZC-303: README.md PyTorch version verification
- ZC-304: CONTRIBUTING.md unit test executable path
"""

from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_zc263_uci_uppercase_underpromotion():
    """Verify uppercase underpromotion moves are parsed correctly and not aliased."""
    try:
        import python  # noqa: F401 - injects DLL paths on Windows
        import zeropawn_cpp
        ChessGame = zeropawn_cpp.ChessGame
    except ImportError:
        pytest.skip("zeropawn_cpp native module not compiled/available")

    # White promotion test
    g = ChessGame()
    assert g.set_fen("8/4P3/8/8/8/8/8/k6K w - - 0 1")

    # Legality checks
    assert g.is_legal("e7e8n") and g.is_legal("e7e8N")
    assert g.is_legal("e7e8r") and g.is_legal("e7e8R")
    assert g.is_legal("e7e8b") and g.is_legal("e7e8B")
    assert g.is_legal("e7e8q") and g.is_legal("e7e8Q")

    # Invalid promotion
    assert not g.is_legal("e7e8k")
    assert not g.is_legal("e7e8K")

    # e7e8N must promote to Knight ('N'), not Queen ('Q')
    gn = ChessGame()
    gn.set_fen("8/4P3/8/8/8/8/8/k6K w - - 0 1")
    assert gn.make_move_uci("e7e8N")
    fen_n = gn.get_fen()
    assert "4N3" in fen_n, f"e7e8N promoted incorrectly: {fen_n}"
    assert "4Q3" not in fen_n

    # e7e8R must promote to Rook ('R')
    gr = ChessGame()
    gr.set_fen("8/4P3/8/8/8/8/8/k6K w - - 0 1")
    assert gr.make_move_uci("e7e8R")
    fen_r = gr.get_fen()
    assert "4R3" in fen_r, f"e7e8R promoted incorrectly: {fen_r}"

    # e7e8B must promote to Bishop ('B')
    gb = ChessGame()
    gb.set_fen("8/4P3/8/8/8/8/8/k6K w - - 0 1")
    assert gb.make_move_uci("e7e8B")
    fen_b = gb.get_fen()
    assert "4B3" in fen_b, f"e7e8B promoted incorrectly: {fen_b}"

    # Black promotion with uppercase
    g_black = ChessGame()
    assert g_black.set_fen("8/8/8/8/8/8/4p3/k6K b - - 0 1")
    assert g_black.is_legal("e2e1N")
    assert g_black.make_move_uci("e2e1N")
    fen_black = g_black.get_fen()
    assert "k3n2K" in fen_black, f"e2e1N promoted incorrectly: {fen_black}"
    assert "q" not in fen_black.split()[0]


def test_zc264_mcts_root_aggregation():
    """Verify MCTS search() correctly aggregates root visits and values."""
    try:
        import python  # noqa: F401
        import zeropawn_cpp
        ChessGame = zeropawn_cpp.ChessGame
        MCTS = zeropawn_cpp.MCTS
        MCTSConfig = zeropawn_cpp.MCTSConfig
    except ImportError:
        pytest.skip("zeropawn_cpp native module not compiled/available")

    cfg = MCTSConfig()
    cfg.batch_size = 1
    cfg.reuse_tree = False
    mcts = MCTS(cfg)
    game = ChessGame()

    def dummy_eval(g):
        actions = g.legal_actions()
        p = [0.0] * g.num_actions()
        for a in actions:
            p[a] = 1.0 / len(actions)
        return p, 0.0

    res = mcts.search(game, 25, dummy_eval)
    assert res.best_action >= 0
    assert res.new_simulations == 25
    assert len(res.action_visits) == game.num_actions()
    total_prob = sum(res.action_visits)
    assert abs(total_prob - 1.0) < 1e-4


def test_zc266_third_party_notices_attribution():
    """Verify THIRD_PARTY_NOTICES.md has correct author attribution and NNUE notices."""
    tpn = REPO_ROOT / "THIRD_PARTY_NOTICES.md"
    assert tpn.is_file(), "THIRD_PARTY_NOTICES.md missing"
    content = tpn.read_text(encoding="utf-8")

    # Section 1 should attribute chess-library to Disservin, without Niklas Fiekas conflation
    assert "chess-library (Disservin)" in content
    assert "Disservin / Niklas Fiekas" not in content

    # Section 4 should include NNUE attribution and GPL licensing
    assert "Stockfish & NNUE" in content
    assert "NNUE (Efficiently Updatable Neural Network)" in content or "NNUE" in content
    assert "Yu Nasu" in content
    assert "GPL" in content


def test_zc267_local_patches_no_sq_semantics():
    """Verify LOCAL_PATCHES.md documents Square::NO_SQ semantics and patches accurately."""
    lp = REPO_ROOT / "cpp" / "vendor" / "chess-library" / "LOCAL_PATCHES.md"
    assert lp.is_file(), "cpp/vendor/chess-library/LOCAL_PATCHES.md missing"
    content = lp.read_text(encoding="utf-8")

    # Accurate description of Square::NO_SQ as 64, not -1
    assert "64" in content
    assert "underlying::NO_SQ" in content
    # Mentions total bounds check [0, 64)
    assert "[0, 64)" in content or "0 <=" in content or ">= 0" in content

    # Root copy also exists and matches
    root_lp = REPO_ROOT / "LOCAL_PATCHES.md"
    assert root_lp.is_file(), "LOCAL_PATCHES.md missing at root"
    assert root_lp.read_text(encoding="utf-8") == content


def test_zc302_cmake_fetchcontent_pinned():
    """Verify CMakeLists.txt pins pybind11 to an immutable git commit hash."""
    cmake = REPO_ROOT / "CMakeLists.txt"
    assert cmake.is_file()
    content = cmake.read_text(encoding="utf-8")

    # pybind11 tag must be pinned to full SHA
    assert "a2e59f0e7065404b44dfe92a28aca47ba1378dc4" in content
    assert "GIT_SHALLOW" in content


def test_zc303_readme_pytorch_version():
    """Verify README.md does not claim testing on non-existent PyTorch 2.13."""
    readme = REPO_ROOT / "README.md"
    assert readme.is_file()
    content = readme.read_text(encoding="utf-8")

    assert "PyTorch 2.13" not in content
    assert "PyTorch 2.1+" in content or "PyTorch 2.5+" in content


def test_zc304_contributing_test_path():
    """Verify CONTRIBUTING.md references canonical test commands and paths."""
    contrib = REPO_ROOT / "CONTRIBUTING.md"
    assert contrib.is_file()
    content = contrib.read_text(encoding="utf-8")

    assert "python cli.py build test" in content
    assert "build_zeropawn" in content
    assert "build/cmake/cpp/zeropawn_tests" not in content
