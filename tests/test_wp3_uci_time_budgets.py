"""WP3 regression tests (S13-F03): the hardcoded 10,000-simulation cap must
not truncate ``go movetime`` / clock budgets on fast hardware.

``allocate_time`` used to bind ``min(10000, tm.sims_for_budget(...))`` before
the wall-clock deadline whenever the measured rate exceeded ~1250 sims/s, so
``go movetime 60000`` aborted after ~2-7 s instead of honoring the 60 s the
GUI requested. The returned deadline is the real time bound; the simulation
ceiling now scales with the measured rate (floored at the historical 10,000)
so the deadline binds first.

These tests drive the REAL ``UCIEngine.allocate_time`` with a seeded
throughput EWMA (the search thread itself is not exercised here).
"""

from __future__ import annotations

import pytest

from python.uci.time_management import ThroughputKey
from python.uci.uci_engine import UCIEngine


@pytest.fixture()
def engine():
    eng = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    yield eng


def _seed_rate(engine, sims_per_sec: float) -> ThroughputKey:
    key = ThroughputKey.from_engine(
        engine.device, engine.search_mode, getattr(engine, "batch_size", 1)
    )
    engine.time_manager.reset_throughput()
    engine.time_manager.record(key, sims=int(sims_per_sec), elapsed_sec=1.0)
    assert engine.time_manager.estimate_rate(key) == pytest.approx(sims_per_sec)
    return key


def test_movetime_budget_not_truncated_by_hardcoded_cap(engine):
    """At 5000 sims/s a 60 s movetime implies 5000*60*0.9 = 270,000 sims;
    the old hardcoded 10,000 cap truncated the budget to ~2 s of work."""
    _seed_rate(engine, 5000.0)

    sims, deadline, infinite = engine.allocate_time({"movetime": "60000"}, True)

    assert infinite is False
    assert deadline is not None
    assert sims == 270_000


def test_clock_budget_not_truncated_by_hardcoded_cap(engine):
    """Clock play: 600 s clock -> 10,000 ms allocated (policy cap) ->
    5000*10*0.8 = 40,000 sims; the old cap silently played 10,000."""
    _seed_rate(engine, 5000.0)

    sims, _deadline, _infinite = engine.allocate_time(
        {"wtime": "600000", "btime": "600000", "winc": "0", "binc": "0"}, True
    )

    assert sims == 40_000


def test_slow_hardware_keeps_conservative_floor(engine):
    """The historical 10,000 ceiling stays as the floor for slow engines:
    a low rate still yields the same budget as before."""
    _seed_rate(engine, 100.0)

    sims, _deadline, _infinite = engine.allocate_time({"movetime": "60000"}, True)

    # 100 sims/s * 60 s * 0.9 margin = 5400 — unchanged, cap never bound here.
    assert sims == 5400
