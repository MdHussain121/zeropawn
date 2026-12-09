"""Shared test helpers for WP regression tests."""

from __future__ import annotations


def make_game_summary(**overrides):
    """Build a valid ``GameSummary`` instance with sensible test defaults."""
    from python.selfplay.worker import GameSummary

    payload = dict(
        game_id=1,
        length_plies=42,
        result="1/2-1/2",
        resigned=False,
        resigned_side_white=None,
        would_have_resigned=False,
        is_false_resign=False,
        duration_sec=1.0,
        total_simulations=100,
        model_version=0,
        aborted=False,
    )
    payload.update(overrides)
    return GameSummary(**payload)
