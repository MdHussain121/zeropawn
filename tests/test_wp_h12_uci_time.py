"""Regression tests for Work Package WP-H12-UCI-TIME.

Covers:
- ZC-112: Failed WeightsFile setoption marks engine unready, withholds readyok, and refuses search.
- ZC-113: Illegal move suffix in position command rejects command and preserves existing board state.
- ZC-114: Low clock (< 100 ms) allocation clamped to half remaining time, never over-allocates.
- ZC-115: Low clock with large increment never exceeds remaining clock minus safety margin.
- ZC-116: Move overhead margin defaults to 50 ms and is configurable via setoption.
- ZC-117: movestogo 1 allocates at most 85% of remaining time.
"""

from __future__ import annotations

import io
import sys
import pytest

from python.uci.time_management import (
    DEFAULT_MOVE_OVERHEAD_MS,
    SearchTimeManager,
    ThroughputKey,
    allocate_clock_ms,
)
from python.uci.uci_engine import UCIEngine


def test_zc112_failed_weights_file_setoption():
    """ZC-112: Failed WeightsFile setoption marks engine unready, withholds readyok, and refuses search."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    assert engine.handle_line("isready") is True  # model-less starts ready

    stdout_buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = stdout_buf
        # Set nonexistent weights file
        assert engine.handle_line("setoption name WeightsFile value nonexistent_model_xyz.pt") is True
        out = stdout_buf.getvalue()
        assert "info string error loading weights" in out
        assert engine._init_done is False
        assert engine.model is None

        # isready must withhold readyok
        stdout_buf.truncate(0)
        stdout_buf.seek(0)
        assert engine.handle_line("isready") is True
        out_ready = stdout_buf.getvalue()
        assert "readyok" not in out_ready
        assert "info string engine initialization failed" in out_ready

        # go must refuse to search and return bestmove 0000
        stdout_buf.truncate(0)
        stdout_buf.seek(0)
        assert engine.handle_line("go movetime 100") is True
        out_go = stdout_buf.getvalue()
        assert "bestmove 0000" in out_go
        assert "engine not initialized" in out_go
    finally:
        sys.stdout = old_stdout


def test_zc113_illegal_move_suffix_rejects_and_preserves_position():
    """ZC-113: Illegal move in position command rejects the command and keeps previous position."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos moves e2e4 e7e5")
    assert engine.prev_moves == ["e2e4", "e7e5"]
    assert engine.game.full_move_number() == 2
    initial_fen = engine.game.get_fen()

    stdout_buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = stdout_buf
        # Send position command with valid moves followed by an illegal move suffix
        assert (
            engine.handle_line(
                "position startpos moves e2e4 e7e5 g1f3 g8f6 f1c4 d7d5 e4d5 e5e4 f3e5 f8d6 d2d4 e4d3 invalid_move e8g8"
            )
            is True
        )
        out = stdout_buf.getvalue()
        assert "rejected illegal move" in out or "rejected invalid move" in out

        # Must not install the truncated diverged board; must keep original state
        assert engine.prev_moves == ["e2e4", "e7e5"]
        assert engine.game.get_fen() == initial_fen
    finally:
        sys.stdout = old_stdout


def test_zc114_low_clock_floor_clamped():
    """ZC-114: Under bullet/low clock (< 100 ms), allocation must never exceed remaining_time * 0.5."""
    # 45 ms clock, 0 inc
    allocated_45 = allocate_clock_ms(45.0, 0.0)
    assert allocated_45 <= 22.5
    assert allocated_45 > 0.0

    # 80 ms clock, 0 inc
    allocated_80 = allocate_clock_ms(80.0, 0.0)
    assert allocated_80 <= 40.0
    assert allocated_80 > 0.0

    # 150 ms clock, 0 inc
    allocated_150 = allocate_clock_ms(150.0, 0.0)
    assert allocated_150 <= 75.0

    # Check sweep across small clock values
    for t in [10.0, 20.0, 45.0, 60.0, 99.0, 180.0]:
        assert allocate_clock_ms(t, 0.0) <= t * 0.5


def test_zc115_low_clock_with_large_increment():
    """ZC-115: Low clock with large increment must never exceed remaining_time - safety_margin."""
    # 50 ms remaining with 1000 ms increment
    allocated_50 = allocate_clock_ms(50.0, 1000.0)
    assert allocated_50 <= 25.0
    assert allocated_50 < 50.0

    # 500 ms remaining with 2000 ms increment, move_overhead 50 ms
    allocated_500 = allocate_clock_ms(500.0, 2000.0, move_overhead_ms=50.0)
    assert allocated_500 <= 450.0  # 500 - 50 safety margin
    assert allocated_500 < 500.0

    # 1000 ms remaining with 5000 ms increment
    allocated_1000 = allocate_clock_ms(1000.0, 5000.0, move_overhead_ms=50.0)
    assert allocated_1000 <= 950.0


def test_zc116_move_overhead_margin():
    """ZC-116: Move overhead margin defaults to 50 ms and can be configured."""
    assert DEFAULT_MOVE_OVERHEAD_MS == 50.0
    tm = SearchTimeManager()
    assert tm.move_overhead == 50.0
    assert tm.move_overhead_ms == 50.0

    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    assert engine.move_overhead == 50.0

    # setoption updates move overhead
    assert engine.handle_line("setoption name Move Overhead value 75") is True
    assert engine.move_overhead == 75.0
    assert engine.time_manager.move_overhead == 75.0


def test_zc117_movestogo_1_allocates_at_most_85_percent():
    """ZC-117: movestogo 1 allocates at most 85% of remaining time to reserve execution margin."""
    # 2000 ms remaining, movestogo = 1 -> at most 0.85 * 2000 = 1700 ms
    allocated = allocate_clock_ms(2000.0, 0.0, moves_to_go=1)
    assert allocated == pytest.approx(1700.0)

    # 5000 ms remaining, movestogo = 1 -> at most 0.85 * 5000 = 4250 ms
    allocated_5000 = allocate_clock_ms(5000.0, 0.0, moves_to_go=1)
    assert allocated_5000 == pytest.approx(4250.0)

    # With increment, movestogo 1 still respects 0.85 * total_ms
    allocated_inc = allocate_clock_ms(2000.0, 500.0, moves_to_go=1)
    assert allocated_inc <= 1700.0
