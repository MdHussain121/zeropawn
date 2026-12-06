"""WP3 regression tests (S18-F01): SPRT pentanomial pairing order.

``scripts/run_sprt.py`` submits games in color-reversed opening pairs
(candidate-white then candidate-black) but assigned ``game_idx`` in thread
COMPLETION order and sorted by it before extending ``games_played``.
``sprt_paired_games`` treats CONSECUTIVE stored records as one color-reversed
pair (ZC-078), so completion-order storage paired games from DIFFERENT
openings, destroyed the intra-opening correlation the pentanomial test exists
to capture, and made the SPRT anti-conservative (S18-F01).

These tests exercise the production ordering used by the run loop with
out-of-order (completion-order) futures and assert the corrected WDL /
pentanomial tally pairing.
"""

from __future__ import annotations

from scripts.run_sprt import order_batch_results_for_pairs, sprt_paired_games

_OUTCOME_CLASS = {"win": "decisive", "loss": "decisive", "draw": "genuine_draw"}
_TERM = {"win": "checkmate", "loss": "checkmate", "draw": "rule_draw"}
_RESULTS = {
    True: {"win": "1-0", "loss": "0-1", "draw": "1/2-1/2"},
    False: {"win": "0-1", "loss": "1-0", "draw": "1/2-1/2"},
}


def _record(pair_idx: int, cand_white: bool, outcome: str) -> dict:
    """Minimal SPRT-style game record (see classify_game_record contract)."""
    return {
        "pair_idx": pair_idx,
        "opening_idx": pair_idx,
        "opening_fen": f"opening-{pair_idx}",
        "cand_white": cand_white,
        "board_result": _RESULTS[cand_white][outcome],
        "moves": [],
        "outcome_class": _OUTCOME_CLASS[outcome],
        "termination_reason": _TERM[outcome],
        "plies": 40,
    }


def test_completion_order_does_not_corrupt_pentanomial_pairing():
    # Two pairs; per-pair candidate scores: pair 0 -> (1.0, 0.5) = 0.75,
    # pair 1 -> (0.0, 0.0) = 0.0. Submission order is white-then-black per
    # pair; threads complete interleaved across pairs.
    truth = [
        _record(0, True, "win"),
        _record(0, False, "draw"),
        _record(1, True, "loss"),
        _record(1, False, "loss"),
    ]
    completion_order = [truth[2], truth[0], truth[3], truth[1]]

    ordered = order_batch_results_for_pairs(completion_order, n_already_played=0)
    _, pair_scores = sprt_paired_games(ordered)

    # Consecutive stored records must be the color-reversed games of the SAME
    # opening pair, so the pentanomial pair scores are the per-pair means.
    assert pair_scores == [0.75, 0.0]
    # game_idx must reflect the stored order, not completion order.
    assert [r["game_idx"] for r in ordered] == [1, 2, 3, 4]


def test_wrong_pairing_yields_different_tally():
    """Discriminating property: completion-order pairing must NOT coincide
    with the correct pairing for this outcome pattern."""
    truth = [
        _record(0, True, "win"),
        _record(0, False, "draw"),
        _record(1, True, "loss"),
        _record(1, False, "loss"),
    ]
    completion_order = [truth[2], truth[0], truth[3], truth[1]]

    # Raw completion order pairs (pair1-white, pair0-white) and
    # (pair1-black, pair0-black) — cross-opening pairs.
    _, wrong_scores = sprt_paired_games(completion_order)
    assert wrong_scores == [0.5, 0.25]
    assert wrong_scores != [0.75, 0.0]


def test_ordering_offsets_game_idx_for_resumed_batches():
    # Records keep their stored position even when a pair contains a capped
    # game (that pair drops out of the pentanomial tally), and game_idx is
    # offset by the games already present from a resumed state.
    truth = [_record(0, True, "win"), _record(0, False, "draw")]
    completion_order = [truth[1], truth[0]]

    ordered = order_batch_results_for_pairs(completion_order, n_already_played=6)

    assert [r["game_idx"] for r in ordered] == [7, 8]
    _, pair_scores = sprt_paired_games(ordered)
    assert pair_scores == [0.75]
