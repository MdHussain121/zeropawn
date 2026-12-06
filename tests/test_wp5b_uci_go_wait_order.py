"""WP5b regression test (S13-F05): the ``go`` handler must not touch the
native Game before the search-finish guard.

The ``go`` branch read ``self.game.side_to_move()`` (and, via
``_go_search_limits``, ``legal_moves_uci()`` / ``string_to_action()``) BEFORE
calling ``_wait_for_running_search()``, violating the module's own F-03
invariant: while a search thread is alive the native MCTS/Game objects must
not be touched from the UCI thread, because the search walks them with the
GIL released. A ``go`` arriving during a stalled or long-running search could
therefore race the search thread's native access. The fix moves the wait to
the top of the ``go`` branch; the ponder-flag mutation still happens after
the wait (ZC-215).
"""

from __future__ import annotations

import threading
import time

import pytest

from python.uci.uci_engine import UCIEngine


@pytest.fixture()
def engine():
    # checkpoint_path="" is the explicit model-less configuration: ready by
    # construction, uniform-policy evaluator, no artifacts needed.
    eng = UCIEngine(checkpoint_path="", device="cpu", use_book=False)
    eng._stall_timeout = 0.2
    yield eng
    eng._stop_event.set()
    thread = eng._search_thread
    if thread is not None and thread.is_alive():
        thread.join(timeout=30)


def _start_blocked_search(engine, release: threading.Event) -> None:
    """Start a `go infinite` search whose evaluator blocks until released."""
    entered = threading.Event()
    original_eval = engine._eval_callback

    def blocking_eval(game):
        entered.set()
        release.wait(timeout=60)
        return original_eval(game)

    engine._eval_callback = blocking_eval
    assert engine.handle_line("go infinite") is True
    assert entered.wait(timeout=30), "search never reached the evaluator"


def test_go_during_active_search_waits_before_touching_native_game(engine):
    release = threading.Event()
    _start_blocked_search(engine, release)

    order = []
    real_game = engine.game

    class _TrackingGame:
        """Records every native-game read the go handler performs."""

        def side_to_move(self):
            order.append("game_read")
            return real_game.side_to_move()

        def legal_moves_uci(self):
            order.append("game_read")
            return real_game.legal_moves_uci()

        def string_to_action(self, uci):
            order.append("game_read")
            return real_game.string_to_action(uci)

        def __getattr__(self, name):
            return getattr(real_game, name)

    real_wait = engine._wait_for_running_search

    def tracking_wait(*args, **kwargs):
        order.append("wait")
        return real_wait(*args, **kwargs)

    engine.game = _TrackingGame()
    engine._wait_for_running_search = tracking_wait
    try:
        # A `go` arriving while the previous search is still running (the
        # evaluator is blocked) must be refused WITHOUT any native game
        # access: the guard runs first and the 0.2 s stall timeout expires.
        assert engine.handle_line("go infinite") is True
        assert order, "handler touched neither the guard nor the game"
        assert order[0] == "wait", (
            f"'go' touched the native game before the search-finish guard: {order}"
        )
        # Refusal path: the blocked search cannot finish, so no game read
        # may happen at all (pre-fix: side_to_move() ran before the guard).
        assert "game_read" not in order
        assert engine._search_stalled, "blocked search must mark the engine stalled"
    finally:
        engine.game = real_game
        engine._wait_for_running_search = real_wait
        release.set()
        thread = engine._search_thread
        if thread is not None:
            thread.join(timeout=60)
    assert not engine._search_thread.is_alive()
    # Recovery is automatic once the search actually finished.
    assert engine.handle_line("go movetime 100") is True


def test_go_happy_path_after_finished_search_still_runs(engine):
    """No active search: the guard short-circuits and the go proceeds."""
    assert engine.handle_line("go movetime 100") is True
    deadline = time.time() + 15
    while time.time() < deadline and engine._search_thread.is_alive():
        time.sleep(0.02)
    assert not engine._search_thread.is_alive(), "search did not finish after movetime"
    assert engine._bestmove_emitted
