"""WP3 regression tests (S13-F01, S13-F02, S13-F18): StockfishPlayer
restart / handshake contracts.

* S13-F01 — a restarted subprocess lost every UCI option (set_elo was only
  ever called from MatchWorkerContext.__init__), so a fresh engine played at
  FULL strength while results were still attributed to the limited-Elo
  opponent.
* S13-F02 — the old reader thread dereferenced ``self._line_queue`` at
  put-time; a restart reassigns the queue, so the old thread's EOF sentinel
  could poison the NEW queue and the next readline would spuriously raise
  "closed stdout unexpectedly", aborting the whole match.
* S13-F18 — every handshake loop broke on the FIRST timed-out read, so a
  slow-starting engine was treated as ready before ``uciok``/``readyok``.

The tests drive the REAL StockfishPlayer code paths against a fake UCI
engine (a Python script); a Popen shim rewrites the engine path to the
current interpreter so no real Stockfish binary is required.
"""

from __future__ import annotations

import queue
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from python.eval.match_runner import StockfishPlayer

_FAKE_STEM = "wp3_fake_stockfish_engine"

_ENGINE_SCRIPT = textwrap.dedent(
    """
    import sys, time

    def log(line, path):
        if path:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\\n")

    def main():
        mode = sys.argv[1]
        log_path = sys.argv[2] if len(sys.argv) > 2 else ""
        ready_count = 0
        greeted = False
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            log(line, log_path)
            if line == "uci":
                if mode == "never_uci":
                    continue  # stay silent, stay alive
                if mode == "slow" and not greeted:
                    time.sleep(1.5)
                    greeted = True
                sys.stdout.write("uciok\\n")
                sys.stdout.flush()
            elif line == "isready":
                ready_count += 1
                if mode == "never_readyok" and ready_count >= 2:
                    continue  # handshake ok, later isready never answered
                sys.stdout.write("readyok\\n")
                sys.stdout.flush()
            elif line.startswith("go"):
                sys.stdout.write("bestmove e2e4\\n")
                sys.stdout.flush()
            elif line == "quit":
                if mode == "silent":
                    continue  # force the kill path; stay alive
                return
            # "position" / "ucinewgame" / "setoption": logged, no reply

    main()
    """
)


@pytest.fixture()
def fake_engine(monkeypatch, tmp_path):
    """Create the fake engine (placeholder .exe + script) and shim Popen so
    the placeholder path is launched through the current interpreter."""
    exe_path = tmp_path / f"{_FAKE_STEM}.exe"
    exe_path.write_bytes(b"")  # placeholder; passes the constructor validation
    script_path = tmp_path / f"{_FAKE_STEM}.py"
    script_path.write_text(_ENGINE_SCRIPT, encoding="utf-8")
    log_path = tmp_path / "engine_log.txt"

    real_popen = subprocess.Popen

    def shimmed_popen(argv, *args, **kwargs):
        argv = [str(a) for a in argv]
        if argv and Path(argv[0]).stem == _FAKE_STEM:
            argv = [
                sys.executable,
                str(script_path),
                state.get("mode", "normal"),
                str(log_path),
            ]
        return real_popen(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", shimmed_popen)
    state = {"exe": exe_path, "log": log_path, "mode": "normal"}
    return state


def _start(mode: str, fake_engine, handshake_timeout: float = 30.0) -> StockfishPlayer:
    fake_engine["mode"] = mode
    return StockfishPlayer(
        stockfish_path=fake_engine["exe"], nodes=100, handshake_timeout=handshake_timeout
    )


def test_elo_reapplied_after_restart(fake_engine):
    """S13-F01: the exact restart path get_move uses on a wedge must re-apply
    UCI_LimitStrength / UCI_Elo; otherwise the fresh engine plays at full
    strength under the limited-Elo label."""
    sf = _start("normal", fake_engine)
    try:
        sf.set_elo(1500)
        assert sf.elo == 1500
        log = fake_engine["log"]
        assert log.read_text(encoding="utf-8").count("setoption name UCI_Elo value 1500") == 1

        sf._start_process()  # the restart path (get_move wedge recovery)

        text = log.read_text(encoding="utf-8")
        assert text.count("setoption name UCI_Elo value 1500") == 2
        assert text.count("setoption name UCI_LimitStrength value true") == 2
        assert sf.elo == 1500
    finally:
        sf.close()


def test_reader_sentinel_binds_queue_generation(fake_engine):
    """S13-F02: deterministically recreate the restart race — the old reader
    thread is provably blocked on the silent engine's pipe when the queue is
    reassigned; its EOF sentinel must land in the OLD queue, never poison the
    new generation's queue."""
    sf = _start("silent", fake_engine)
    old_queue = sf._line_queue
    old_thread = sf._reader_thread
    assert old_thread is not None and old_thread.is_alive()
    try:
        # The reassignment _start_process performs while the old reader is
        # blocked reading the (silent, alive) old process:
        sf._line_queue = queue.Queue()
        sf.close()  # kills the old process; unblocks the old reader
        old_thread.join(timeout=5.0)
        assert not old_thread.is_alive()

        assert old_queue.get_nowait() is None  # sentinel in its own generation
        assert sf._line_queue.empty(), (
            "old reader's EOF sentinel must never poison the new queue "
            "(next readline would raise 'closed stdout unexpectedly')"
        )
    finally:
        sf.close()


def test_handshake_deadline_raises_when_engine_never_sends_uciok(fake_engine):
    """S13-F18: an engine that never becomes ready must raise loudly after
    the deadline — not be silently treated as ready by the first timed-out
    read."""
    with pytest.raises(RuntimeError, match="uciok"):
        _start("never_uci", fake_engine, handshake_timeout=1.5)


def test_slow_start_engine_still_connects(fake_engine):
    """S13-F18: a slow-starting engine (uciok after a timed-out read) must
    complete its handshake instead of being marked ready early and wedging
    on the first go."""
    sf = _start("slow", fake_engine, handshake_timeout=10.0)
    try:
        assert sf.proc is not None
        move = sf.get_move("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        assert move == "e2e4"
    finally:
        sf.close()


def test_reset_game_handshake_deadline_raises(fake_engine):
    """S13-F18: post-handshake loops (ucinewgame/set_elo) must also wait for
    readyok instead of accepting a timed-out read as success."""
    sf = _start("never_readyok", fake_engine, handshake_timeout=1.0)
    try:
        with pytest.raises(RuntimeError, match="readyok"):
            sf.reset_game()
    finally:
        sf.close()
