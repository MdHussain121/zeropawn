"""Shared ChessNet checkpoint loading — single implementation (S18-F14).

Nine scripts re-implemented checkpoint unwrap + architecture inference with
three incompatible behaviors (audit finding S18-F14; the broken variant was
S18-F02, where a ``model_state_dict``-only unwrap passed the WHOLE trainer
checkpoint to ``load_state_dict(..., strict=False)`` and silently left the
network randomly initialized).  This module is the single source of truth:

* canonical unwrap chain: ``model`` -> ``model_state_dict`` -> ``state_dict``,
  falling back to the payload itself for bare state-dict files;
* architecture inference from checkpoint metadata (``num_blocks`` /
  ``arch_blocks``, ``num_filters`` / ``arch_filters``, ``in_channels``) or from
  the state-dict tensor shapes (``stem_conv.weight``, ``blocks.*`` keys);
* strict state-dict load: a key/shape mismatch raises instead of silently
  leaving a randomly initialized network (S18-F02);
* ``weights_only=True`` deserialization: operator-supplied files are consumed
  through the tensor-only unpickler (S18-F23).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

DEFAULT_NUM_BLOCKS = 12
DEFAULT_NUM_FILTERS = 128

_STATE_KEYS = ("model", "model_state_dict", "state_dict")


def unwrap_checkpoint_state(ckpt: Any) -> Tuple[Any, Dict[str, Any]]:
    """Split a loaded checkpoint payload into ``(state_dict, checkpoint_dict)``.

    The trainer saves weights under ``"model"`` (train_supervised), the RL
    checkpoint registry under ``"model_state_dict"``; ``"state_dict"`` is the
    generic fallback, and a payload that is already a bare state dict is
    returned unchanged.  The second element is the raw checkpoint dict (empty
    for non-dict payloads) so callers can read scalars (step, optimizer, ...).
    """
    if not isinstance(ckpt, dict):
        return ckpt, {}
    state = ckpt.get("model")
    if state is None:
        state = ckpt.get("model_state_dict")
    if state is None:
        state = ckpt.get("state_dict", ckpt)
    return state, ckpt


def infer_chessnet_arch(
    state: Any, metadata: Optional[Dict[str, Any]] = None
) -> Tuple[int, int, Optional[int]]:
    """Infer ``(num_blocks, num_filters, in_channels)`` for a ChessNet.

    Metadata keys win (``num_blocks``/``arch_blocks``, ``num_filters``/
    ``arch_filters``, ``in_channels``); missing values are inferred from the
    state-dict tensors (``stem_conv.weight`` shape, ``blocks.<i>.*`` keys) and
    finally fall back to the 12x128 reference architecture.  ``in_channels`` is
    ``None`` when it cannot be inferred (the caller/model default applies).
    """
    md = metadata if isinstance(metadata, dict) else {}
    num_blocks: Optional[int] = md.get("num_blocks") or md.get("arch_blocks")
    num_filters: Optional[int] = md.get("num_filters") or md.get("arch_filters")
    in_channels: Optional[int] = md.get("in_channels")

    if isinstance(state, dict):
        stem = state.get("stem_conv.weight")
        if (
            num_filters is None
            and stem is not None
            and hasattr(stem, "shape")
            and len(stem.shape) > 0
        ):
            num_filters = int(stem.shape[0])
        if (
            in_channels is None
            and stem is not None
            and hasattr(stem, "shape")
            and len(stem.shape) > 1
        ):
            in_channels = int(stem.shape[1])
        if num_blocks is None:
            block_ids = {
                int(k.split(".")[1])
                for k in state
                if str(k).startswith("blocks.")
                and len(str(k).split(".")) > 1
                and str(k).split(".")[1].isdigit()
            }
            if block_ids:
                num_blocks = len(block_ids)

    return (
        int(num_blocks or DEFAULT_NUM_BLOCKS),
        int(num_filters or DEFAULT_NUM_FILTERS),
        in_channels,
    )


def load_checkpoint_state(
    path: Any, *, weights_only: bool = True
) -> Tuple[Dict[str, Any], Dict[str, Any], Tuple[int, int, Optional[int]]]:
    """``torch.load`` + canonical unwrap + architecture inference.

    Returns ``(state_dict, checkpoint_dict, (num_blocks, num_filters,
    in_channels))`` without constructing a model — for callers that need the
    raw state (e.g. building several models from one load, or applying a
    caller-specific ``in_channels`` fallback).
    """
    import torch

    ckpt = torch.load(str(path), map_location="cpu", weights_only=weights_only)
    state, metadata = unwrap_checkpoint_state(ckpt)
    arch = infer_chessnet_arch(state, metadata)
    return state, metadata, arch


def load_chessnet_checkpoint(
    path: Any,
    device: Any = "cpu",
    *,
    strict: bool = True,
    weights_only: bool = True,
    in_channels: Optional[int] = None,
    num_actions: Optional[int] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a ChessNet from a checkpoint file; returns ``(net, info)``.

    The network is built with the inferred architecture, loaded with
    ``strict=strict`` (default strict: a mismatch must fail loudly, S18-F02),
    moved to ``device`` and set to ``eval()``.  ``info`` carries the resolved
    architecture and checkpoint scalars for reporting.
    """
    import torch

    from python.model.chess_net import ChessNet

    state, metadata, (num_blocks, num_filters, inferred_in) = load_checkpoint_state(
        path, weights_only=weights_only
    )
    if not isinstance(state, dict) or not state:
        raise ValueError(f"checkpoint {str(path)!r} contains no state_dict to load")

    resolved_in = in_channels if in_channels is not None else inferred_in
    kwargs: Dict[str, Any] = {"num_blocks": num_blocks, "num_filters": num_filters}
    if resolved_in is not None:
        kwargs["in_channels"] = resolved_in
    if num_actions is not None:
        kwargs["num_actions"] = num_actions
    net = ChessNet(**kwargs)
    net.load_state_dict(state, strict=strict)
    net = net.to(device)
    net.eval()
    info = {
        "path": str(path),
        "num_blocks": num_blocks,
        "num_filters": num_filters,
        "in_channels": resolved_in,
        "step": metadata.get("step") if isinstance(metadata, dict) else None,
        "metadata": metadata,
    }
    return net, info
