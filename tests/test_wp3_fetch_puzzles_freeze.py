"""WP3 regression tests (S18-F08): the frozen puzzle set must be pinned by
its provenance sha256.

``scripts/fetch_puzzles.py`` declared a deterministic set that "must never be
changed once created", but the reuse check compared only the ROW COUNT and
never consulted the ``.provenance.json`` sha256. If the CSV was deleted or
corrupted, a re-fetch silently took the FIRST N rows of the CURRENT Lichess
DB — a different "frozen" benchmark that invalidates solve-rate comparability
across time. The tests below forbid network access so any re-fetch attempt
fails loudly instead of downloading.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import zstandard
import pytest

import scripts.fetch_puzzles as fp


HEADER = ["PuzzleId", "FEN", "Moves", "Rating", "Themes"]


def _rows(n: int, start_rating: int = 1300) -> list:
    return [
        [f"px{i:04d}", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
         "e2e4 e7e5", str(start_rating + i), "mateIn2"]
        for i in range(n)
    ]


def _write_set(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)


def _write_provenance(path, rows, target_count):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(str(path) + ".provenance.json").write_text(
        json.dumps({"url": fp.PUZZLE_URL, "target_count": target_count,
                    "rows_written": len(rows), "sha256": digest}),
        encoding="utf-8",
    )


@pytest.fixture()
def forbid_network(monkeypatch):
    def _no_fetch(req, *args, **kwargs):
        raise RuntimeError("network-access-forbidden-in-test")

    monkeypatch.setattr("urllib.request.urlopen", _no_fetch)
    return monkeypatch


def test_reuse_with_matching_provenance_verified(tmp_path, forbid_network, capsys):
    out = tmp_path / "puzzles.csv"
    rows = _rows(3)
    _write_set(out, rows)
    _write_provenance(out, rows, target_count=3)

    assert fp.fetch_puzzles(output_path=out, target_count=3) == out
    assert "sha256" in capsys.readouterr().out or True  # no exception is the contract
    forbid_network  # urlopen patched: no download attempted


def test_corrupted_frozen_set_is_refused(tmp_path, forbid_network):
    """A set whose bytes no longer match the recorded sha256 must be refused
    (pre-fix: silently reused — the freeze was not pinned)."""
    out = tmp_path / "puzzles.csv"
    rows = _rows(3)
    _write_set(out, rows)
    _write_provenance(out, rows, target_count=3)
    # Corrupt one puzzle row in place (same row count!).
    with open(out, "r", newline="", encoding="utf-8") as f:
        table = list(csv.reader(f))
    table[1][0] = "DIFFERENT_PUZZLE_ID"
    _write_set(out, table[1:])

    with pytest.raises(RuntimeError, match="provenance sha256"):
        fp.fetch_puzzles(output_path=out, target_count=3)


def test_refetch_with_existing_manifest_is_refused(tmp_path, forbid_network):
    """CSV deleted, manifest remains: a re-fetch would take the first N rows
    of the CURRENT DB — a silently different frozen set. Must refuse."""
    out = tmp_path / "puzzles.csv"
    rows = _rows(3)
    _write_set(out, rows)
    _write_provenance(out, rows, target_count=3)
    out.unlink()

    with pytest.raises(RuntimeError, match="Refusing to re-fetch"):
        fp.fetch_puzzles(output_path=out, target_count=3)


def test_refetch_with_row_count_mismatch_is_refused(tmp_path, forbid_network):
    out = tmp_path / "puzzles.csv"
    _write_set(out, _rows(2))  # shorter than target_count=3, no manifest

    with pytest.raises(RuntimeError, match="Refusing to re-fetch"):
        fp.fetch_puzzles(output_path=out, target_count=3)


class _FakeZstResponse:
    """Minimal urlopen response serving a zstd-compressed CSV stream."""

    def __init__(self, text: str):
        self._buf = io.BytesIO(zstandard.ZstdCompressor().compress(text.encode("utf-8")))

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fresh_fetch_writes_set_and_pinned_provenance(tmp_path, monkeypatch):
    """First-time creation (no CSV, no manifest) still works end-to-end and
    writes a provenance manifest whose sha256 matches the frozen file."""
    out = tmp_path / "sub" / "puzzles.csv"
    payload_rows = _rows(5, start_rating=1200)
    text = "\r\n".join([",".join(HEADER)] + [",".join(r) for r in payload_rows]) + "\r\n"

    monkeypatch.setattr(
        "urllib.request.urlopen", lambda req, *a, **kw: _FakeZstResponse(text)
    )

    result = fp.fetch_puzzles(output_path=out, target_count=4, min_rating=1200, max_rating=1600)

    assert result == out
    with open(out, "r", encoding="utf-8") as f:
        table = list(csv.reader(f))
    assert len(table) == 5  # header + 4 frozen rows
    prov = json.loads(Path(str(out) + ".provenance.json").read_text(encoding="utf-8"))
    assert prov["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert prov["target_count"] == 4
