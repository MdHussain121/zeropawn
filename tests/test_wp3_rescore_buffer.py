"""WP3 regression tests (S18-F02, S18-F23): rescore_buffer must never
re-score the live replay buffer with a random/fresh network.

``scripts/rescore_buffer.py`` unwrapped checkpoints with
``state.get("model_state_dict", state)`` only, but the supervised trainer
saves the weights under ``"model"`` (train_supervised). For a standard
training checkpoint the WHOLE checkpoint dict was passed to
``load_state_dict(..., strict=False)``: every tensor key was "unexpected",
every model key "missing", nothing was loaded and ``strict=False`` swallowed
it — the network stayed randomly initialized and (with ``--write``) the tool
overwrote ``root_q``/policy targets in the live replay buffer with garbage.
It also built ``ChessNet()`` with the default architecture and used
``torch.load`` without ``weights_only=True`` (S18-F23).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.rescore_buffer import _torch_evaluator, rescore_buffer  # noqa: E402


class _UntrustedPayload:
    """Custom class: the tensor-only (weights_only) unpickler must reject it."""


def _tiny_state(num_blocks: int = 2, num_filters: int = 16) -> dict:
    from python.model.chess_net import ChessNet

    net = ChessNet(num_blocks=num_blocks, num_filters=num_filters)
    return {k: v.clone() for k, v in net.state_dict().items()}


def _save(path: Path, payload: dict) -> str:
    torch.save(payload, path)
    return str(path)


def _reference_outputs(state: dict, num_blocks: int, num_filters: int) -> tuple:
    from python.model.chess_net import ChessNet

    net = ChessNet(num_blocks=num_blocks, num_filters=num_filters)
    net.load_state_dict(state, strict=True)
    net.eval()
    planes = np.zeros((3, 32, 8, 8), dtype=np.float32)
    with torch.no_grad():
        tensor = torch.from_numpy(planes)
        policy_logits, wdl_logits, _ = net.forward_with_aux(tensor)
        policy = torch.softmax(policy_logits.float(), dim=-1).numpy()
        probs = torch.softmax(wdl_logits.float(), dim=-1).numpy()
        value = probs[:, 0] - probs[:, 2]
    return policy, value


def test_evaluator_requires_a_checkpoint(tmp_path):
    # A random/fresh net must NEVER re-score the live buffer: no --checkpoint
    # means refusal, not a silently random ChessNet.
    with pytest.raises(ValueError):
        _torch_evaluator(None, "cpu")
    with pytest.raises(ValueError):
        _torch_evaluator("", "cpu")


def test_evaluator_uses_certified_trainer_checkpoint_weights(tmp_path):
    # Trainer-format checkpoint (weights under "model", non-default arch):
    # the evaluator must produce the loaded weights' outputs, not a random
    # net's. Pre-fix, the whole checkpoint dict was passed with strict=False
    # so the net stayed randomly initialized (default 12x128 arch).
    state = _tiny_state(num_blocks=2, num_filters=16)
    ckpt_path = _save(
        tmp_path / "trainer_ckpt.pt",
        {"model": state, "step": 10, "optimizer": {}, "num_blocks": 2, "num_filters": 16},
    )

    evaluate = _torch_evaluator(ckpt_path, "cpu")
    planes = np.zeros((3, 32, 8, 8), dtype=np.float32)
    policy, value = evaluate(planes)

    ref_policy, ref_value = _reference_outputs(state, num_blocks=2, num_filters=16)
    np.testing.assert_allclose(policy, ref_policy, atol=1e-5)
    np.testing.assert_allclose(value, ref_value, atol=1e-5)


def test_evaluator_refuses_checkpoint_without_model_weights(tmp_path):
    # A dict with no weights under any known key must fail LOUDLY (strict
    # load), never silently leave a random net in place.
    ckpt_path = _save(tmp_path / "garbage.pt", {"step": 5, "optimizer": {}})
    with pytest.raises(Exception):
        _torch_evaluator(ckpt_path, "cpu")


def test_evaluator_rejects_non_tensor_checkpoint_payload(tmp_path):
    # S18-F23: operator-supplied checkpoint files load through the
    # tensor-only unpickler; a pickled custom-class payload must be refused.
    state = _tiny_state()
    ckpt_path = _save(tmp_path / "untrusted.pt", {"model": state, "payload": _UntrustedPayload()})
    with pytest.raises(Exception):
        _torch_evaluator(ckpt_path, "cpu")


def test_rescore_write_uses_certified_net_values(tmp_path):
    # End-to-end over a real (tiny) ReplayBuffer: with --write semantics the
    # stored root_q must come from the certified checkpoint, not a random net.
    from python.selfplay.replay_buffer import ReplayBuffer
    from python.selfplay.worker import SavedPosition

    state = _tiny_state(num_blocks=2, num_filters=16)
    ckpt_path = _save(
        tmp_path / "certified.pt",
        {"model": state, "step": 1, "num_blocks": 2, "num_filters": 16},
    )
    evaluate = _torch_evaluator(ckpt_path, "cpu")

    buffer = ReplayBuffer(buffer_dir=tmp_path / "buf", capacity=4, create_new=True)
    try:
        rows = []
        for i in range(3):
            visits = np.zeros(4672, dtype=np.float32)
            visits[0] = 1.0
            rows.append(
                SavedPosition(
                    planes=np.zeros((32, 8, 8), dtype=np.float32),
                    visits=visits,
                    outcome=1,
                    is_full_search=True,
                    model_version=1,
                    game_id=i + 1,
                    root_q=-0.5,
                )
            )
        buffer.add_positions(rows)

        stats = rescore_buffer(buffer, evaluate, write=True)
        assert stats["written"] == 3
        _policy, value = evaluate(np.zeros((3, 32, 8, 8), dtype=np.float32))
        stored = np.array(buffer.extras[:3, 0], dtype=np.float32)
        np.testing.assert_allclose(stored, value.astype(np.float32), atol=1e-6)
    finally:
        buffer.close()
