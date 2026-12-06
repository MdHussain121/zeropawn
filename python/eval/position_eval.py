"""Shared leaf-evaluation core for the model-consuming play/eval paths.

Audit S13-F11 (remainder): the encode -> tensor -> (autocast +
channels_last) -> softmax -> (policy, scalar value) evaluator pattern was
duplicated 7+ times across python/eval/match_runner.py,
python/uci/uci_engine.py and python/eval/puzzles.py, and the copies had
already drifted (autocast/channels_last gated on ``device == "cuda"`` exact
equality in two of the three files, so ``cuda:0`` silently took a different
numerics/perf path; puzzles.py had the ZC-149 fix). This module is the
single source for device gating, autocast, channels-last layout, no_grad and
the softmax/value derivation; the three consumers call
:func:`evaluate_positions` instead of maintaining their own copies.

Thread-safety: callers that share one model across threads (MatchRunner,
UCIEngine) hold their own lock around the :func:`evaluate_positions` call —
this module intentionally acquires no lock.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Optional, Tuple, Union

import numpy as np
import torch


def is_cuda_device(device: Any) -> bool:
    """True for any CUDA device string ("cuda", "cuda:0", ...).

    S13-F11: the evaluator closures used to gate autocast/channels_last on
    ``device == "cuda"`` exact equality, so a caller passing ``cuda:0``
    silently lost the bf16/channels-last path (numerics + perf drift).
    ``torch.amp.autocast`` itself rejects an indexed device string, so the
    context is built with the bare ``"cuda"`` kind (ZC-149).
    """
    return str(device).startswith("cuda")


def autocast_ctx(device: Any):
    """Device-agnostic bf16 autocast context.

    ``torch.amp.autocast`` rejects a device string with an index such as
    ``cuda:0``, which is exactly what a caller passing ``--device cuda:0``
    supplied (ZC-149).
    """
    if is_cuda_device(device):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def evaluate_positions(
    model: Any,
    planes: Union[np.ndarray, torch.Tensor],
    device: Any,
    *,
    moves_left: bool = False,
    non_blocking: bool = False,
) -> Tuple[Any, Any, Optional[Any]]:
    """Run one model forward pass over encoded leaf planes.

    ``planes`` is a ``(C, H, W)`` single position or an ``(N, C, H, W)``
    batch (numpy float32, or a torch.Tensor already reshaped by the caller).
    The tensor is moved to ``device``, laid out channels-last on CUDA, and
    run under ``no_grad`` + bf16 autocast (CUDA only, bare "cuda" kind).

    When ``moves_left`` is True and the model exposes ``forward_with_aux``,
    the aux head supplies the moves-left prediction in the SAME single
    forward pass (S13-F12: MLH mode must not run the model twice).

    Returns ``(policy, values, moves_left_pred)``:
      single position -> policy ``(num_actions,)`` float32 ndarray,
                         values ``float``, moves_left ``float | None``;
      batch           -> policy ``(N, num_actions)`` float32,
                         values ``(N,)`` float32 ndarray,
                         moves_left ``(N,)`` float32 ndarray | None.

    A failed forward propagates to the caller, which must fail the affected
    searches closed (a failed evaluation is never a neutral one).
    """
    if isinstance(planes, torch.Tensor):
        t = planes.to(device, non_blocking=non_blocking)
        single = t.dim() == 3
    else:
        arr = np.ascontiguousarray(planes, dtype=np.float32)
        single = arr.ndim == 3
        t = torch.from_numpy(arr).to(device, non_blocking=non_blocking)
        if single:
            t = t.unsqueeze(0)
    if is_cuda_device(device):
        t = t.to(memory_format=torch.channels_last)

    # MLH mode (Adoption ADP-12 / audit S13-F12): forward_with_aux already
    # returns policy and value, so it is the only forward pass when the
    # moves-left head is requested.
    use_aux = bool(moves_left) and hasattr(model, "forward_with_aux")
    with torch.no_grad():
        with autocast_ctx(device):
            if use_aux:
                p_logits, v_wdl, aux = model.forward_with_aux(t)
            else:
                p_logits, v_wdl = model(t)
                aux = None
        p_probs = torch.softmax(p_logits.float(), dim=-1)
        v_probs = torch.softmax(v_wdl.float(), dim=-1)

        if single:
            policy = np.ascontiguousarray(
                p_probs.squeeze(0).cpu().numpy(), dtype=np.float32
            )
            value = float(v_probs.squeeze(0)[0] - v_probs.squeeze(0)[2])
            if use_aux:
                return policy, value, float(aux.reshape(-1)[0].float().item())
            return policy, value, None

        policy_np = np.ascontiguousarray(p_probs.cpu().numpy(), dtype=np.float32)
        values = np.ascontiguousarray(
            (v_probs[:, 0] - v_probs[:, 2]).cpu().numpy(), dtype=np.float32
        )
        if use_aux:
            mlh_vals = np.ascontiguousarray(
                aux.reshape(-1).float().cpu().numpy(), dtype=np.float32
            )
            return policy_np, values, mlh_vals
        return policy_np, values, None
