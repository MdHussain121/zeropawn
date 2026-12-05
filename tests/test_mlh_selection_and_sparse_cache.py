"""Adoption ADP-12 (MLH selection term) and ADP-16 (sparse top-K policy cache).

Both are opt-in C++ features, and these tests are written to FAIL if the wiring
is removed:

* ADP-12: the evaluator returns a third element (moves left). With
  ``mlh_weight > 0`` the visit distribution must change; with the term off the
  distribution must be bit-identical to a 2-tuple evaluator run.
* ADP-16: ``nn_cache_topk > 0`` must (a) store far fewer floats in the NN cache
  and (b) produce exactly the same search result as a full-policy cache, because
  every legal move survives the truncation.
"""

from __future__ import annotations

import numpy as np
import pytest

import zeropawn_cpp


def _uniform_2tuple(state):
    legal = state.legal_actions()
    policy = np.zeros(state.num_actions(), dtype=np.float32)
    policy[legal] = 1.0 / len(legal)
    return policy, 0.0


def _m_of(state) -> float:
    """Deterministic, per-position "moves left" probe value.

    Chess children after one move all have 20 legal moves, so the legal count
    cannot distinguish them. The state hash can, and the test derives the SAME
    value from the same child state, which is what makes the assertion below
    meaningful rather than decorative.
    """
    return float(state.get_hash() % 10)


def _mlh_3tuple(state):
    """Uniform policy/value plus the deterministic moves-left probe."""
    legal = state.legal_actions()
    policy = np.zeros(state.num_actions(), dtype=np.float32)
    policy[legal] = 1.0 / len(legal)
    return policy, 0.0, _m_of(state)


def _chess(weight: float, *, three_tuple: bool = True, sims: int = 96):
    cfg = zeropawn_cpp.MCTSConfig()
    cfg.mlh_weight = weight
    cfg.add_noise = False
    cfg.seed = 5
    cfg.nn_cache_cap = 4096
    mcts = zeropawn_cpp.MCTS(cfg)
    evaluator = _mlh_3tuple if three_tuple else _uniform_2tuple
    visits = mcts.search(zeropawn_cpp.ChessGame(), sims, evaluator).action_visits
    return np.array(visits, dtype=np.float64)


def _root_child_moves_left():
    """Per root action: the probe m the evaluator reports for that child."""
    actions = zeropawn_cpp.ChessGame().legal_actions()
    counts = []
    for action in actions:
        child = zeropawn_cpp.ChessGame()
        child.apply_action(action)
        counts.append(_m_of(child))
    return np.array(actions), np.array(counts, dtype=np.float64)


def _weighted_m(visits: np.ndarray, actions: np.ndarray, counts: np.ndarray) -> float:
    total = visits.sum()
    return float((visits[actions] * counts).sum() / total) if total else 0.0


def test_mlh_term_is_off_by_default_and_matches_two_tuple():
    default = _chess(0.0, three_tuple=True)
    legacy = _chess(0.0, three_tuple=False)
    np.testing.assert_allclose(default, legacy, atol=0.0)


def test_mlh_term_changes_selection_when_enabled():
    off = _chess(0.0)
    on = _chess(5.0)
    # If the C++ ignored the third evaluator element, these would be identical.
    assert not np.allclose(off, on), "mlh_weight had no effect on the search"


def test_mlh_favours_children_with_more_moves_left():
    off = _chess(0.0)
    on = _chess(5.0)
    actions, counts = _root_child_moves_left()
    assert len(set(counts.tolist())) > 1, "probe needs children with different m"
    assert _weighted_m(on, actions, counts) > _weighted_m(off, actions, counts)


def test_two_tuple_evaluator_still_accepted_with_mlh_enabled():
    """Back-compat: an evaluator that supplies no m must not crash the search."""
    visits = _chess(2.0, three_tuple=False)
    assert visits.sum() > 0.0


def test_non_finite_moves_left_is_rejected():
    cfg = zeropawn_cpp.MCTSConfig()
    cfg.mlh_weight = 1.0
    mcts = zeropawn_cpp.MCTS(cfg)
    game = zeropawn_cpp.ChessGame()

    def bad(state):
        policy, value = _uniform_2tuple(state)
        return policy, value, float("nan")

    with pytest.raises(Exception):
        mcts.search(game, 4, bad)


def _chess_search(topk: int, sims: int = 64):
    cfg = zeropawn_cpp.MCTSConfig()
    cfg.nn_cache_topk = topk
    cfg.add_noise = False
    cfg.seed = 5
    cfg.nn_cache_cap = 4096
    mcts = zeropawn_cpp.MCTS(cfg)
    game = zeropawn_cpp.ChessGame()
    result = mcts.search(game, sims, _uniform_2tuple)
    return result, mcts


def test_sparse_cache_preserves_search_result():
    full_result, _ = _chess_search(0)
    sparse_result, _ = _chess_search(32)

    assert full_result.best_action == sparse_result.best_action
    np.testing.assert_allclose(
        np.array(full_result.action_visits),
        np.array(sparse_result.action_visits),
        atol=1e-6,
    )


def test_sparse_cache_stores_far_fewer_floats():
    _full_result, full_mcts = _chess_search(0)
    _sparse_result, sparse_mcts = _chess_search(32)

    full_floats = full_mcts.cache_policy_floats()
    sparse_floats = sparse_mcts.cache_policy_floats()
    assert full_mcts.cache_size() == sparse_mcts.cache_size()
    assert sparse_floats > 0
    # 4672-float policies vs 32 (idx, prob) pairs: an order of magnitude is a
    # deliberately loose bound, the real ratio is ~70x.
    assert sparse_floats * 10 < full_floats, (sparse_floats, full_floats)
