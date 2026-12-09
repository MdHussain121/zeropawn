"""UCI protocol surface adopted from lc0-era conventions (adoption ADP-04..ADP-07).

These tests drive the engine in-process with no model (uniform evaluator), so
they exercise the PROTOCOL, not network strength:

* numeric option types (a `string` option renders as a free-text box in GUIs),
* MultiPV / UCI_ShowWDL / Move Overhead advertised,
* `go searchmoves` actually restricts the root move set,
* `go depth` becomes a real tree-depth cap,
* `go mate` is announced instead of silently ignored,
* a ponder move is emitted, and WDL is never invented without a model.
"""

from __future__ import annotations

import pytest

from python.uci.uci_engine import UCIEngine


@pytest.fixture()
def engine():
    eng = UCIEngine(checkpoint_path="", default_sims=24, use_book=False)
    eng.default_sims = 24
    lines: list[str] = []
    eng._write_stdout = lambda text, flush=True: lines.append(text.rstrip("\n")) or True
    eng.lines = lines  # type: ignore[attr-defined]
    return eng


def _out(engine) -> str:
    return "\n".join(engine.lines)


def test_options_are_numeric_and_advertised(engine):
    engine._handle_line_impl("uci")
    out = _out(engine)
    assert "option name CP_UCT type double" in out
    assert "option name FPU type double" in out
    assert "option name MultiPV type spin" in out
    assert "option name UCI_ShowWDL type check" in out
    assert "option name Move Overhead type spin" in out
    assert "option name FPUStrategy type combo default reduction" in out
    assert "uciok" in out


def test_setoption_reaches_the_native_config(engine):
    engine._handle_line_impl("setoption name MultiPV value 3")
    assert engine.multi_pv == 3

    engine._handle_line_impl("setoption name FPUStrategy value absolute")
    assert engine.fpu_strategy == 1
    assert engine.mcts_config.fpu_strategy == 1

    engine._handle_line_impl("setoption name CPuctBase value 5000")
    assert engine.cpuct_base == 5000
    assert engine.mcts_config.cpuct_base == 5000

    engine._handle_line_impl("setoption name AdaptiveCPuct value true")
    assert engine.mcts_config.adaptive_cpuct is True


def test_searchmoves_restricts_the_root(engine):
    engine._handle_line_impl("position startpos")
    root_moves, max_depth, _notes = engine._go_search_limits({"searchmoves": ["e2e4"]})
    assert max_depth == 0
    assert len(root_moves) == 1

    move = engine.search_and_respond(24, None, root_moves, max_depth)
    assert move == "e2e4"
    assert any(line.startswith("bestmove e2e4") for line in engine.lines)


def test_illegal_searchmove_is_reported(engine):
    engine._handle_line_impl("position startpos")
    root_moves, _depth, notes = engine._go_search_limits({"searchmoves": ["e2e5"]})
    assert root_moves == []
    assert any("ignoring illegal move e2e5" in note for note in notes)


def test_go_depth_caps_the_reported_tree_depth(engine):
    engine._handle_line_impl("position startpos")
    root_moves, max_depth, _notes = engine._go_search_limits({"depth": "2"})
    assert max_depth == 2

    engine.search_and_respond(64, None, root_moves, max_depth)
    info_lines = [line for line in engine.lines if line.startswith("info depth")]
    assert info_lines, "search produced no info line"
    for line in info_lines:
        assert int(line.split()[2]) <= 2


def test_go_mate_is_announced_not_ignored(engine):
    _root, _depth, notes = engine._go_search_limits({"mate": "2"})
    assert any(note.startswith("mate: unsupported by MCTS") for note in notes)


def test_bestmove_carries_a_ponder_move(engine):
    engine._handle_line_impl("position startpos")
    engine.search_and_respond(64, None)
    bestmove = [line for line in engine.lines if line.startswith("bestmove")][-1]
    assert " ponder " in bestmove
    parts = bestmove.split()
    assert parts[2] == "ponder"
    best, ponder = parts[1], parts[3]
    legal = set(engine.game.legal_moves_uci())
    assert ponder in legal
    assert ponder != best


def test_info_reports_nps_and_time(engine):
    engine._handle_line_impl("position startpos")
    engine.search_and_respond(32, None)
    info = [line for line in engine.lines if line.startswith("info depth")][0]
    assert " nps " in info
    assert " time " in info
    assert " multipv 1" in info


def test_mlh_weight_option_reaches_the_native_config(engine):
    engine._handle_line_impl("uci")
    assert "option name MLHWeight type double default 0.0" in _out(engine)

    engine._handle_line_impl("setoption name MLHWeight value 0.25")
    assert engine.mlh_weight == 0.25
    assert engine.mcts_config.mlh_weight == 0.25

    engine._handle_line_impl("setoption name MLHWeight value 0")
    assert engine.mcts_config.mlh_weight == 0.0


def test_wdl_is_not_invented_without_a_model(engine):
    engine.show_wdl = True
    engine._handle_line_impl("position startpos")
    engine.search_and_respond(8, None)
    assert not any("score wdl" in line for line in engine.lines)
