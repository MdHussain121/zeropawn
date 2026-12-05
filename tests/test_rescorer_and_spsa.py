"""Adoption ADP-17 (rescorer) and ADP-18 (SPSA): tool self-tests + unit contracts."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.rescore_buffer import (
    ORIG_Q,
    ROOT_Q,
    occupied_slots,
    rescore_buffer,
)
from scripts.spsa_tune import gain, minimise, parse_param, rademacher, spsa_step


# --------------------------------------------------------------------------- #
# ADP-17 rescorer
# --------------------------------------------------------------------------- #
def test_rescorer_self_test():
    from scripts.rescore_buffer import _self_test

    assert _self_test() == 0


def test_occupied_slots_follows_the_ring():
    class _B:
        size = 3
        capacity = 5
        write_head = 1  # wrapped: live slots are 3,4,0

    assert occupied_slots(_B()) == [3, 4, 0]
    assert occupied_slots(_B(), limit=2) == [3, 4]


def test_rescore_is_a_dry_run_unless_asked(tmp_path):
    from python.selfplay.replay_buffer import ReplayBuffer
    from python.selfplay.worker import SavedPosition

    buf = ReplayBuffer(buffer_dir=tmp_path / "b", capacity=4, create_new=True)
    visits = np.zeros(4672, dtype=np.float32)
    visits[0] = 1.0
    buf.add_positions(
        [
            SavedPosition(
                planes=np.zeros((32, 8, 8), dtype=np.float32),
                visits=visits,
                outcome=1,
                is_full_search=True,
                model_version=0,
                game_id=1,
                root_q=-0.75,
            )
        ]
    )

    def evaluator(planes):
        return np.full((planes.shape[0], 4672), 1.0 / 4672, dtype=np.float32), np.full(
            (planes.shape[0],), 0.25, dtype=np.float32
        )

    stats = rescore_buffer(buf, evaluator, write=False)
    assert stats["rows"] == 1
    assert stats["written"] == 0
    assert float(buf.extras[0, ROOT_Q]) == -0.75, "dry run must not touch root_q"

    stats = rescore_buffer(buf, evaluator, write=True)
    assert stats["written"] == 1
    assert math.isclose(float(buf.extras[0, ROOT_Q]), 0.25, rel_tol=1e-6)
    # The production-time Q is preserved for audit, not overwritten.
    assert math.isclose(float(buf.extras[0, ORIG_Q]), -0.75, rel_tol=1e-6)
    buf.close()


def test_rescore_does_not_invent_best_or_played_q(tmp_path):
    from python.selfplay.replay_buffer import ReplayBuffer

    from scripts.rescore_buffer import BEST_Q, PLAYED_Q
    from python.selfplay.worker import SavedPosition

    buf = ReplayBuffer(buffer_dir=tmp_path / "b", capacity=4, create_new=True)
    visits = np.zeros(4672, dtype=np.float32)
    visits[0] = 1.0
    buf.add_positions(
        [
            SavedPosition(
                planes=np.zeros((32, 8, 8), dtype=np.float32),
                visits=visits,
                outcome=0,
                is_full_search=True,
                model_version=0,
                game_id=1,
            )
        ]
    )

    def evaluator(planes):
        return np.full((planes.shape[0], 4672), 1.0 / 4672, dtype=np.float32), np.zeros(
            planes.shape[0], dtype=np.float32
        )

    rescore_buffer(buf, evaluator, write=True)
    assert np.isnan(float(buf.extras[0, BEST_Q]))
    assert np.isnan(float(buf.extras[0, PLAYED_Q]))
    buf.close()


# --------------------------------------------------------------------------- #
# ADP-18 SPSA
# --------------------------------------------------------------------------- #
def test_spsa_self_test():
    from scripts.spsa_tune import _self_test

    assert _self_test() == 0


def test_parse_param_validation():
    assert parse_param("cpuct=1.745:0.5:4.0") == ("cpuct", 1.745, 0.5, 4.0)
    with pytest.raises(Exception):
        parse_param("cpuct=9:0.5:4.0")  # start outside bounds
    with pytest.raises(Exception):
        parse_param("cpuct")  # no start:low:high


def test_gain_schedules_decay():
    a0, c0 = gain(0.3, 0.15, 0, 10.0, 0.602, 0.101)
    a9, c9 = gain(0.3, 0.15, 9, 10.0, 0.602, 0.101)
    assert a9 < a0 and c9 < c0


def test_spsa_step_projects_into_bounds():
    out = spsa_step([1.0, 5.0], [10.0, -10.0], 1.0, bounds=[(0.0, 2.0), (0.0, 6.0)])
    assert out == [0.0, 6.0]


def test_rademacher_is_binary():
    import random

    values = rademacher(random.Random(3), 50)
    assert set(values) <= {1.0, -1.0}
    assert len(values) == 50


def test_spsa_minimises_a_shifted_quadratic():
    best, history = minimise(
        lambda p: (p["x"] - 2.0) ** 2, [("x", -3.0, -5.0, 5.0)], iterations=40, seed=1
    )
    assert abs(best["x"] - 2.0) < 0.3
    assert history[-1]["score"] < history[0]["score"]


def test_spsa_maximise_flips_the_sign():
    best, _history = minimise(
        lambda p: -((p["x"] - 1.0) ** 2), [("x", 4.0, -5.0, 5.0)], iterations=40, seed=2, maximise=True
    )
    assert abs(best["x"] - 1.0) < 0.3
