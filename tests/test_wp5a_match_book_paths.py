"""Regression tests for WP5a / S05-F16 and S05-F21.

- S05-F16: `match batch` crashed with a raw ValueError traceback for
  --pgn/--output-json paths that safe_resolve rejects (parent traversal, NUL),
  while the identical hazard for --openings was routed through the tidy _fail
  path. Both are now fail-closed with clean messages.
- S05-F21: `book build --output <staging> --force` silently copied the staged
  export over the canonical data/openings/curated_book.json. The canonical
  sync now happens only when the export target *is* the canonical book, and
  sync failures are reported instead of swallowed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from python.cli import commands_book, commands_match


# ── S05-F16 ────────────────────────────────────────────────────────────────


def _batch_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"weights")
    sf = tmp_path / "stockfish.exe"
    sf.write_bytes(b"engine")
    openings = tmp_path / "openings.epd"
    openings.write_text(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -\n",
        encoding="utf-8",
    )
    base = dict(
        checkpoint=str(ckpt),
        stockfish_path=str(sf),
        device="cpu",
        games=2,
        mcts_sims=1,
        stockfish_nodes=10,
        workers=1,
        c_puct=2.0,
        delay=0,
        batch_size="auto",
        openings=str(openings),
        no_pgn=False,
        pgn=None,
        output_json=None,
        reuse_tree=False,
        batch_mode="batched",
    )
    base.update(overrides)
    return argparse.Namespace(**base)


@pytest.fixture
def stub_match_engines(monkeypatch, tmp_path):
    monkeypatch.setattr(commands_match, "resolve_device", lambda d: "cpu")
    monkeypatch.setattr(
        commands_match,
        "load_engine_model",
        lambda p, device=None: (MagicMock(), {"step": 1}),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pgn": "../../escape.pgn"},
        {"output_json": "../../escape.json"},
        {"pgn": "bad\x00name.pgn"},
    ],
)
def test_batch_match_rejects_unsafe_pgn_and_json_paths(
    tmp_path, monkeypatch, stub_match_engines, kwargs
):
    rc = commands_match.run_batch_match(_batch_args(tmp_path, **kwargs))
    assert rc == 1, f"unsafe path {kwargs} must fail closed, not crash with a traceback"


def test_batch_match_accepts_safe_pgn_and_json_paths(tmp_path, monkeypatch, stub_match_engines):
    """A well-formed --pgn must get past path resolution (the stubbed match
    runner marks how far execution got; a raw safe_resolve ValueError is the
    bug)."""

    class _ReachedMatchRun(RuntimeError):
        pass

    class _StubRunner:
        def __init__(self, *a, **kw):
            pass

        def run_match(self, *a, **kw):
            raise _ReachedMatchRun()

    monkeypatch.setattr("python.eval.match_runner.MatchRunner", _StubRunner)
    args = _batch_args(
        tmp_path,
        pgn=str(tmp_path / "games.pgn"),
        output_json=str(tmp_path / "summary.json"),
    )
    (tmp_path / "games.pgn").write_text("", encoding="utf-8")
    with pytest.raises(_ReachedMatchRun):
        commands_match.run_batch_match(args)


# ── S05-F21 ────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    # commands_book imports REPO_ROOT inside its handlers from python.cli.common
    monkeypatch.setattr("python.cli.common.REPO_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _write_epd(repo: Path) -> Path:
    epd = repo / "openings.epd"
    epd.write_text(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -\n",
        encoding="utf-8",
    )
    return epd


def test_book_build_force_staging_output_does_not_touch_canonical(fake_repo):
    canonical = fake_repo / "data" / "openings" / "curated_book.json"
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text('{"sentinel": true}', encoding="utf-8")

    args = argparse.Namespace(
        epd=str(_write_epd(fake_repo)),
        allow_eval_source=False,
        catalog=None,
        pgn=None,
        max_pgn_games=0,
        min_frequency=5,
        output=str(fake_repo / "scratch" / "staged_book.json"),
        force=True,
    )
    rc = commands_book.run_book_build(args)
    assert rc == 0
    assert (fake_repo / "scratch" / "staged_book.json").is_file()
    assert canonical.read_text(encoding="utf-8") == '{"sentinel": true}', (
        "--force with a staging --output must not replace the canonical book"
    )


def test_book_build_to_canonical_updates_it(fake_repo):
    args = argparse.Namespace(
        epd=str(_write_epd(fake_repo)),
        allow_eval_source=False,
        catalog=None,
        pgn=None,
        max_pgn_games=0,
        min_frequency=5,
        output="data/openings/curated_book.json",
        force=True,
    )
    rc = commands_book.run_book_build(args)
    assert rc == 0
    canonical = fake_repo / "data" / "openings" / "curated_book.json"
    assert canonical.is_file()
    data = json.loads(canonical.read_text(encoding="utf-8"))
    assert "positions" in data
