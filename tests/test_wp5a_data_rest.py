"""Regression tests for WP5a / S12 findings in python/data/.

- S12-F01: a failed Stockfish UCI handshake must close the spawned engine
  process instead of leaking one child process (plus pipes) per attempt.
- S12-F02: centipawns_to_wdl fallback keeps its documented heavy-draw-mass
  calibration (characterization pin for the corrected comment).
- S12-F04: position_key must collapse the legal-ep and standard-ep spellings
  of one position to one key.
- S12-F06: resumed downloads need a stored validator (If-Range); without one
  they must restart from byte 0 instead of risking a mixed old/new file.
- S12-F09: the build_puzzle_dataset docstring must describe the masked value
  target, not the removed synthetic [0.98, 0.01, 0.01] label.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from python.data.download import download_file
from python.data.eval_certification import _dedupe_position_fens, position_key
from python.data.stockfish_eval import centipawns_to_wdl


# ── S12-F01 ────────────────────────────────────────────────────────────────


def test_failed_stockfish_handshake_closes_process(tmp_path, monkeypatch):
    fake_bin = tmp_path / "sf_fake.exe"
    fake_bin.write_bytes(b"not-a-real-engine")

    closed = {"count": 0}
    real_close = __import__(
        "python.data.stockfish_eval", fromlist=["StockfishEvaluator"]
    ).StockfishEvaluator.close

    import python.data.stockfish_eval as sfe

    def recording_close(self):
        closed["count"] += 1
        real_close(self)

    monkeypatch.setattr(sfe.StockfishEvaluator, "close", recording_close)
    monkeypatch.setattr(
        sfe.subprocess,
        "Popen",
        lambda *a, **kw: MagicMock(),
    )
    monkeypatch.setattr(
        sfe.StockfishEvaluator,
        "_reader_worker",
        lambda self: None,
    )
    monkeypatch.setattr(sfe.StockfishEvaluator, "_send_cmd", lambda self, cmd: None)

    def timeout_wait(self, target, timeout=10.0):
        raise TimeoutError(f"no {target}")

    monkeypatch.setattr(sfe.StockfishEvaluator, "_wait_for", timeout_wait)

    with pytest.raises(TimeoutError):
        sfe.StockfishEvaluator(stockfish_path=fake_bin, threads=1)

    assert closed["count"] == 1, (
        "a failed UCI handshake must close the spawned engine process (S12-F01)"
    )


# ── S12-F02 ────────────────────────────────────────────────────────────────


def test_centipawns_to_wdl_fallback_keeps_documented_draw_mass():
    w, d, l = centipawns_to_wdl(0.0)
    assert d > 0.9, "fallback calibration is draw-heavy near equality by design"
    assert w < 0.05 and l < 0.05
    assert abs(w + d + l - 1.0) < 1e-6
    # Monotonic: more material advantage -> more win mass.
    assert centipawns_to_wdl(300.0)[0] > centipawns_to_wdl(100.0)[0] > w


# ── S12-F04 ────────────────────────────────────────────────────────────────

_FEN_EP_STD = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
_FEN_EP_LEGAL = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def test_position_key_collapses_legal_ep_spellings():
    assert position_key(_FEN_EP_STD) == position_key(_FEN_EP_LEGAL), (
        "the legal-ep and standard-ep spellings of one position must share a key"
    )


def test_dedupe_position_fens_collapses_ep_spellings():
    out = _dedupe_position_fens([_FEN_EP_LEGAL, _FEN_EP_STD])
    assert len(out) == 1, "one position spelled two ways must dedupe to one ply"


def test_position_key_still_distinguishes_real_positions():
    a = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    b = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    assert position_key(a) != position_key(b)


# ── S12-F06 ────────────────────────────────────────────────────────────────


def _mock_resp(status, headers, chunks):
    resp = MagicMock()
    resp.__enter__.return_value = resp
    resp.status = status
    resp.headers.get.side_effect = lambda k, default=None: headers.get(k, default)
    resp.read.side_effect = list(chunks) + [b""]
    return resp


def test_resume_without_validator_restarts_from_zero(tmp_path):
    dest = tmp_path / "f.bin"
    part = Path(str(dest) + ".part")
    part.write_bytes(b"OLD-PREFIX")
    # No .etag sidecar: a previous pre-S12-F06 partial download.

    new_data = b"NEW" * 10
    resp = _mock_resp(200, {"Content-Length": str(len(new_data))}, [new_data])

    with patch("python.data.download.get_remote_file_size", return_value=len(new_data)):
        with patch("urllib.request.urlopen", return_value=resp):
            download_file(url="https://fake.url/f.bin", destination=dest, allow_over_30gb=False)

    assert dest.read_bytes() == new_data, (
        "resume without a stored validator must restart from byte 0, never mix prefixes"
    )


def test_resume_with_changed_remote_restarts_from_zero(tmp_path):
    dest = tmp_path / "f2.bin"
    part = Path(str(dest) + ".part")
    part.write_bytes(b"OLD-PREFIX")
    Path(str(part) + ".etag").write_text('"etag-v1"', encoding="utf-8")

    # Server sees a non-matching If-Range and answers 200 with the NEW object.
    new_data = b"FRESH-BYTES" * 8
    resp = _mock_resp(200, {"Content-Length": str(len(new_data))}, [new_data])

    with patch("python.data.download.get_remote_file_size", return_value=len(new_data)):
        with patch("urllib.request.urlopen", return_value=resp):
            download_file(url="https://fake.url/f2.bin", destination=dest, allow_over_30gb=False)

    assert dest.read_bytes() == new_data, "a changed remote must restart from byte 0"


def test_fresh_download_records_validator_sidecar(tmp_path):
    dest = tmp_path / "f3.bin"
    data = b"x" * 128
    resp = _mock_resp(200, {"Content-Length": str(len(data))}, [data])

    with patch("python.data.download.get_remote_file_size", return_value=len(data)):
        with patch("urllib.request.urlopen", return_value=resp):
            download_file(url="https://fake.url/f3.bin", destination=dest, allow_over_30gb=False)

    assert dest.read_bytes() == data
    # The validator sidecar is removed at publish time (served its purpose).
    assert not Path(str(dest) + ".part.etag").exists()


# ── S12-F09 ────────────────────────────────────────────────────────────────


def test_build_puzzle_dataset_docstring_describes_masked_value_target():
    import python.data.build_puzzle_dataset as bpd

    doc = bpd.__doc__ or ""
    assert "0.98, 0.01, 0.01] (mover is winning)" not in doc, (
        "docstring must not advertise the removed synthetic winning label"
    )
    assert "mask" in doc.lower()
