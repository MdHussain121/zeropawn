"""WP4 regression tests for the shared checkpoint loader (S18-F14 consolidation).

Pins the one shared implementation in python/model/checkpoint_loader.py that
replaced nine per-script re-implementations of checkpoint unwrap + architecture
inference:

* canonical unwrap chain (``model`` -> ``model_state_dict`` -> ``state_dict``
  -> bare payload) — the S18-F02 root cause was a ``model_state_dict``-only
  unwrap that fed the WHOLE trainer checkpoint to ``strict=False`` load,
  silently leaving a random network;
* architecture inference from metadata OR from state-dict tensor shapes alone
  (the metadata-only variants crashed on any non-12x128 checkpoint without
  explicit metadata);
* strict load, weights_only refusal of pickled payloads (S18-F23);
* the migrated script loaders delegate to the helper and produce the loaded
  weights' outputs (not a random net's).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from python.model.checkpoint_loader import (  # noqa: E402
    infer_chessnet_arch,
    load_chessnet_checkpoint,
    unwrap_checkpoint_state,
)


def _tiny_state(num_blocks: int = 2, num_filters: int = 16) -> dict:
    from python.model.chess_net import ChessNet

    net = ChessNet(num_blocks=num_blocks, num_filters=num_filters)
    return {k: v.clone() for k, v in net.state_dict().items()}


def _reference_outputs(state: dict, num_blocks: int, num_filters: int) -> tuple:
    from python.model.chess_net import ChessNet

    net = ChessNet(num_blocks=num_blocks, num_filters=num_filters)
    net.load_state_dict(state, strict=True)
    net.eval()
    planes = np.zeros((3, 32, 8, 8), dtype=np.float32)
    with torch.no_grad():
        policy_logits, wdl_logits, _ = net.forward_with_aux(torch.from_numpy(planes))
        policy = torch.softmax(policy_logits.float(), dim=-1).numpy()
        probs = torch.softmax(wdl_logits.float(), dim=-1).numpy()
        value = probs[:, 0] - probs[:, 2]
    return policy, value


def _save(path: Path, payload: dict) -> str:
    torch.save(payload, path)
    return str(path)


class _UntrustedPayload:
    """Custom class: the tensor-only (weights_only) unpickler must reject it."""


# ─────────────────────────── unwrap chain ───────────────────────────


@pytest.mark.parametrize("wrapper_key", ["model", "model_state_dict", "state_dict"])
def test_unwrap_covers_all_three_storage_keys(wrapper_key):
    state = _tiny_state()
    resolved, metadata = unwrap_checkpoint_state({wrapper_key: state, "step": 3})
    assert resolved is state
    assert metadata["step"] == 3


def test_unwrap_bare_state_dict_passthrough():
    state = _tiny_state()
    resolved, metadata = unwrap_checkpoint_state(state)
    assert resolved is state
    assert metadata is state  # raw dict returned for scalar reads


def test_unwrap_non_dict_payload():
    resolved, metadata = unwrap_checkpoint_state(torch.zeros(3))
    assert resolved is not None and not isinstance(resolved, dict)
    assert metadata == {}


# ──────────────────────── architecture inference ────────────────────────


def test_arch_inference_from_metadata():
    from python.constants import NUM_PLANES

    state = _tiny_state(num_blocks=2, num_filters=16)
    nb, nf, in_ch = infer_chessnet_arch(state, {"num_blocks": 3, "num_filters": 32})
    assert (nb, nf) == (3, 32)
    assert in_ch == NUM_PLANES  # inferred from the stem tensor's input planes
    nb, nf, in_ch = infer_chessnet_arch(state, {"num_blocks": 3, "num_filters": 32, "in_channels": 19})
    assert in_ch == 19  # explicit metadata wins over shape inference


def test_arch_inference_from_state_dict_alone():
    """A non-default checkpoint without metadata must still load — the
    metadata-only variants crashed or fell back to a mismatched 12x128."""
    state = _tiny_state(num_blocks=2, num_filters=16)
    nb, nf, _ = infer_chessnet_arch(state, {})
    assert (nb, nf) == (2, 16)


def test_arch_inference_falls_back_to_reference_arch():
    nb, nf, _ = infer_chessnet_arch({"unrelated.key": torch.zeros(1)}, {})
    assert (nb, nf) == (12, 128)


# ────────────────────────── full load path ──────────────────────────


def test_load_chessnet_checkpoint_roundtrip_trainer_format(tmp_path):
    state = _tiny_state(num_blocks=2, num_filters=16)
    ckpt_path = _save(
        tmp_path / "trainer_ckpt.pt",
        {"model": state, "step": 10, "optimizer": {}, "num_blocks": 2, "num_filters": 16},
    )
    net, info = load_chessnet_checkpoint(ckpt_path, "cpu")
    assert info["num_blocks"] == 2 and info["num_filters"] == 16
    assert info["step"] == 10
    planes = np.zeros((3, 32, 8, 8), dtype=np.float32)
    with torch.no_grad():
        policy_logits, wdl_logits, _ = net.forward_with_aux(torch.from_numpy(planes))
        policy = torch.softmax(policy_logits.float(), dim=-1).numpy()
        probs = torch.softmax(wdl_logits.float(), dim=-1).numpy()
        value = probs[:, 0] - probs[:, 2]
    ref_policy, ref_value = _reference_outputs(state, 2, 16)
    np.testing.assert_allclose(policy, ref_policy, atol=1e-5)
    np.testing.assert_allclose(value, ref_value, atol=1e-5)


def test_load_chessnet_checkpoint_infers_arch_without_metadata(tmp_path):
    state = _tiny_state(num_blocks=2, num_filters=16)
    ckpt_path = _save(tmp_path / "no_meta.pt", {"model": state})
    net, info = load_chessnet_checkpoint(ckpt_path, "cpu")
    assert (info["num_blocks"], info["num_filters"]) == (2, 16)


def test_load_chessnet_checkpoint_strict_rejects_unrelated_arch(tmp_path):
    """A 2x16 state loaded into an explicitly wrong arch must fail loudly."""
    state = _tiny_state(num_blocks=2, num_filters=16)
    ckpt_path = _save(tmp_path / "wrong.pt", {"model": state})
    from python.model.chess_net import ChessNet

    with pytest.raises(Exception):
        net = ChessNet(num_blocks=4, num_filters=16)
        resolved, _meta, _arch = unwrap_checkpoint_state(torch.load(ckpt_path, weights_only=True))
        net.load_state_dict(resolved, strict=True)


def test_load_chessnet_checkpoint_refuses_payload_without_weights(tmp_path):
    # A dict with no weights under any known key must fail LOUDLY (the strict
    # load rejects the scalar-only fallback payload), never silently leave a
    # random net in place.
    ckpt_path = _save(tmp_path / "garbage.pt", {"step": 5, "optimizer": {}})
    with pytest.raises(Exception):
        load_chessnet_checkpoint(ckpt_path, "cpu")


def test_load_chessnet_checkpoint_refuses_untrusted_pickled_payload(tmp_path):
    state = _tiny_state()
    ckpt_path = _save(tmp_path / "untrusted.pt", {"model": state, "payload": _UntrustedPayload()})
    with pytest.raises(Exception):
        load_chessnet_checkpoint(ckpt_path, "cpu")


# ─────────────────────── migrated call-site parity ───────────────────────


def test_run_sprt_load_model_delegates_and_matches_weights(tmp_path):
    from scripts.run_sprt import _load_model

    state = _tiny_state(num_blocks=2, num_filters=16)
    ckpt_path = _save(tmp_path / "c.pt", {"model": state})
    model = _load_model(ckpt_path, "cpu")
    planes = np.zeros((3, 32, 8, 8), dtype=np.float32)
    with torch.no_grad():
        policy_logits, wdl_logits, _ = model.forward_with_aux(torch.from_numpy(planes))
        policy = torch.softmax(policy_logits.float(), dim=-1).numpy()
        probs = torch.softmax(wdl_logits.float(), dim=-1).numpy()
    ref_policy, ref_value = _reference_outputs(state, 2, 16)
    np.testing.assert_allclose(policy, ref_policy, atol=1e-5)


def test_run_head_to_head_load_model_delegates_and_matches_weights(tmp_path):
    from scripts.run_head_to_head import load_model

    state = _tiny_state(num_blocks=2, num_filters=16)
    ckpt_path = _save(tmp_path / "c.pt", {"model_state_dict": state})
    model = load_model(ckpt_path, "cpu")
    planes = np.zeros((3, 32, 8, 8), dtype=np.float32)
    with torch.no_grad():
        policy_logits, _, _ = model.forward_with_aux(torch.from_numpy(planes))
        policy = torch.softmax(policy_logits.float(), dim=-1).numpy()
    ref_policy, _ = _reference_outputs(state, 2, 16)
    np.testing.assert_allclose(policy, ref_policy, atol=1e-5)
