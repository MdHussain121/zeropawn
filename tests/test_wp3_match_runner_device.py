"""WP3 regression tests (S13-F11): an indexed CUDA device ("cuda:0") must
take the same evaluator path as "cuda".

MatchRunner's evaluator closures gated autocast + channels_last on
``self.device == "cuda"`` exact equality, so a caller passing
``device="cuda:0"`` silently got different numerics/perf (no bf16 autocast,
no channels-last layout). ``python/eval/puzzles.py`` had already fixed its
own copy of this defect (ZC-149). The tests run the REAL
``MatchRunner._batched_eval_callback`` on CPU with torch's ``Tensor.to``
diverting cuda-device transfers to cpu, recording which path the closure
takes — so the behavioral difference is observable without a GPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

import python.eval.match_runner as mr
from python.constants import NUM_ACTIONS, NUM_PLANES
from python.eval.match_runner import MatchRunner, _is_cuda_device
from python.model.chess_net import ChessNet


def test_is_cuda_device_semantics():
    assert _is_cuda_device("cuda")
    assert _is_cuda_device("cuda:0")
    assert not _is_cuda_device("cpu")
    assert not _is_cuda_device("")
    # torch device strings are lowercase; an upper-case token is not a CUDA
    # device and must not take the CUDA path.
    assert not _is_cuda_device("CUDA")


class _StubNet(nn.Module):
    def forward(self, t):
        n = t.shape[0]
        p_logits = torch.zeros(n, NUM_ACTIONS)
        v_wdl = torch.zeros(n, 3)
        return p_logits, v_wdl


def _make_runner(tmp_path, device):
    openings = tmp_path / "openings.epd"
    openings.write_text(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n", encoding="utf-8"
    )
    return MatchRunner(
        model=ChessNet(num_blocks=1, num_filters=8),
        device=device,
        openings_path=openings,
        num_workers=1,
        use_book=False,
        book_path=None,
    )


@pytest.fixture()
def cuda_path_recorder(monkeypatch):
    """Divert cuda-device transfers to cpu (no GPU here) and record which
    device kind the autocast context is built with and whether the
    channels-last conversion runs."""
    calls = {"autocast_devices": [], "channels_last": 0}
    real_autocast = mr.torch.amp.autocast
    real_to = torch.Tensor.to

    def rec_autocast(device, *args, **kwargs):
        calls["autocast_devices"].append(str(device))
        return real_autocast(device, *args, **kwargs)

    def fake_to(self, *args, **kwargs):
        if args and isinstance(args[0], (str, torch.device)) and str(args[0]).startswith("cuda"):
            kwargs.pop("non_blocking", None)
            args = ("cpu",) + tuple(args[1:])
        if kwargs.get("memory_format") == torch.channels_last:
            calls["channels_last"] += 1
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(mr.torch.amp, "autocast", rec_autocast)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    return calls


def test_cuda_index_device_takes_cuda_eval_path(tmp_path, cuda_path_recorder):
    runner = _make_runner(tmp_path, "cpu")
    runner.device = "cuda:0"  # indexed CUDA device, model stays on cpu
    batch = np.zeros((2, NUM_PLANES * 64), dtype=np.float32)

    policy, values = runner._batched_eval_callback(batch)

    assert policy.shape == (2, NUM_ACTIONS)
    assert values.shape == (2,)
    # The CUDA eval path must be taken for "cuda:0" (pre-fix: exact-equality
    # gate skipped autocast AND channels_last for an indexed device).
    assert cuda_path_recorder["autocast_devices"] == ["cuda"]
    assert cuda_path_recorder["channels_last"] >= 1


def test_plain_cpu_device_stays_out_of_cuda_path(tmp_path, cuda_path_recorder):
    runner = _make_runner(tmp_path, "cpu")
    batch = np.zeros((2, NUM_PLANES * 64), dtype=np.float32)

    runner._batched_eval_callback(batch)

    assert cuda_path_recorder["autocast_devices"] == []
    assert cuda_path_recorder["channels_last"] == 0
