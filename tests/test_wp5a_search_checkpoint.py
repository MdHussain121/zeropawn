"""Regression tests for WP5a / S06-F01: `chess search --checkpoint <path>`
must fail closed when the checkpoint file does not exist instead of silently
rendering a plausible result panel produced by the uniform-policy evaluator.

The explicit ``--checkpoint ''`` request remains the only way to opt into the
uniform evaluator (audit M-2 convention, kept intact here).
"""

from __future__ import annotations

import argparse

import pytest

from python.cli import commands_search

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _args(checkpoint: str, fmt: str = "json") -> argparse.Namespace:
    return argparse.Namespace(
        fen=STARTPOS,
        sims=1,
        search_mode="serial",
        batch_size="1",
        c_puct=2.0,
        device="cpu",
        checkpoint=checkpoint,
        format=fmt,
    )


def test_missing_explicit_checkpoint_fails_closed(capsys):
    rc = commands_search.run_search(_args("models/definitely-missing-zc142probe.pt"))
    assert rc == 1, "a nonexistent --checkpoint path must not silently run the uniform evaluator"
    captured = capsys.readouterr()
    assert "not found" in (captured.out + captured.err).lower()


def test_explicit_empty_checkpoint_still_runs_uniform(capsys):
    rc = commands_search.run_search(_args(""))
    assert rc == 0
