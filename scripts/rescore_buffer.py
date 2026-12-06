"""Adoption ADP-17: re-score stored self-play targets with the current network.

Stockfish/lc0 both re-score stale training data when a stronger net appears.
ZeroPawn's buffer already stores the input planes, so a stored row can be
re-evaluated without re-running self-play or needing a FEN.

What this tool changes (and what it deliberately does not):

* writes ``root_q`` = the re-evaluated value, and moves the previous root Q into
  ``orig_q`` so the change is auditable (record-v3 column contract);
* with ``--write-visits`` also replaces the policy target with the re-evaluated
  policy, renormalised over the row's EXACT legal mask when one was recorded;
* never touches ``best_q``/``played_q``: this tool cannot know which root action
  was best or played from planes alone, so it leaves those unknown (NaN) instead
  of inventing them.

Default is a DRY RUN. Writing needs ``--write``.

Usage::

    python scripts/rescore_buffer.py --buffer-dir data/replay_buffer --dry-run
    python scripts/rescore_buffer.py --buffer-dir data/replay_buffer \
        --checkpoint models/best_model.pt --write
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT_Q = 0
BEST_Q = 1
PLAYED_Q = 2
PLIES_LEFT = 3
ORIG_Q = 4

Evaluator = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def occupied_slots(buffer, limit: Optional[int] = None) -> List[int]:
    """Physical ring slots of the live records, oldest first."""
    size = int(buffer.size)
    capacity = int(buffer.capacity)
    count = size if limit is None else min(int(limit), size)
    start = (int(buffer.write_head) - size) % capacity
    return [(start + i) % capacity for i in range(count)]


def _renormalise_over_mask(policy: np.ndarray, buffer, slots: Sequence[int]) -> np.ndarray:
    """Zero illegal moves (where an exact mask exists) and renormalise."""
    out = np.array(policy, dtype=np.float32, copy=True)
    try:
        masks, exact, _extras = buffer._sidecar_rows(np.asarray(slots, dtype=np.int64))
    except Exception:  # pragma: no cover - defensive for exotic buffer stands
        return out
    for i in range(out.shape[0]):
        if not bool(exact[i]):
            continue
        legal = masks[i]
        out[i, ~legal] = 0.0
        total = float(out[i].sum())
        if total > 0.0:
            out[i] /= total
    return out


def rescore_buffer(
    buffer,
    evaluator: Evaluator,
    *,
    limit: Optional[int] = None,
    chunk_size: int = 256,
    write: bool = False,
    write_visits: bool = False,
) -> Dict[str, float]:
    """Re-evaluate stored rows in place; returns summary statistics."""
    slots = occupied_slots(buffer, limit)
    stats: Dict[str, float] = {
        "rows": 0,
        "changed_root_q": 0,
        "mean_abs_root_q_delta": 0.0,
        "written": 0,
    }
    if not slots:
        return stats

    delta_total = 0.0
    delta_count = 0
    for begin in range(0, len(slots), max(1, int(chunk_size))):
        batch = slots[begin : begin + max(1, int(chunk_size))]
        planes = np.asarray(buffer.planes[batch], dtype=np.float32)
        policy, value = evaluator(planes)
        value = np.asarray(value, dtype=np.float32).reshape(len(batch))
        policy = np.asarray(policy, dtype=np.float32)
        if policy.shape[0] != len(batch):
            raise ValueError(
                f"evaluator returned {policy.shape[0]} policies for {len(batch)} rows"
            )

        previous_root = np.asarray(buffer.extras[batch, ROOT_Q], dtype=np.float32)
        known = np.isfinite(previous_root)
        if known.any():
            diff = np.abs(value[known] - previous_root[known])
            delta_total += float(diff.sum())
            delta_count += int(known.sum())

        stats["rows"] += len(batch)
        stats["changed_root_q"] += int((~(value == previous_root)).sum())

        if write:
            buffer.extras[batch, ROOT_Q] = value
            # Preserve the production-time Q only if we actually had one.
            buffer.extras[batch, ORIG_Q] = np.where(known, previous_root, value)
            if write_visits:
                visits = _renormalise_over_mask(policy, buffer, batch)
                buffer.visits[batch] = visits
            stats["written"] += len(batch)

    if delta_count:
        stats["mean_abs_root_q_delta"] = delta_total / float(delta_count)
    if write:
        buffer.flush_to_disk()
    return stats


def _load_checkpoint_state(checkpoint: str, torch_device) -> Tuple[dict, Optional[int], Optional[int]]:
    """Load a checkpoint and return (state_dict, num_blocks, num_filters).

    Canonical unwrap chain (S18-F02): the supervised trainer saves the weights
    under ``"model"`` (train_supervised), the RL checkpoint registry under
    ``"model_state_dict"``; ``"state_dict"`` is the generic fallback. The old
    ``model_state_dict``-only unwrap passed the WHOLE checkpoint dict to
    ``load_state_dict(..., strict=False)``, which silently left the network
    randomly initialized. Architecture is inferred from checkpoint metadata or
    the state-dict keys themselves (same approach as run_sprt._load_model).
    """
    import torch

    # weights_only=True (S18-F23): the payload needs only tensors + scalars,
    # so the operator-supplied file must go through the tensor-only unpickler.
    ckpt = torch.load(checkpoint, map_location=torch_device, weights_only=True)
    if not isinstance(ckpt, dict):
        return ckpt, None, None  # raw tensor payload; strict load will reject it
    state = ckpt.get("model")
    if state is None:
        state = ckpt.get("model_state_dict")
    if state is None:
        state = ckpt.get("state_dict", ckpt)
    num_blocks = ckpt.get("num_blocks") or ckpt.get("arch_blocks")
    num_filters = ckpt.get("num_filters") or ckpt.get("arch_filters")
    if isinstance(state, dict):
        if num_filters is None:
            stem = state.get("stem_conv.weight")
            if stem is not None and hasattr(stem, "shape") and len(stem.shape) > 0:
                num_filters = int(stem.shape[0])
        if num_blocks is None:
            b_ids = {
                int(k.split(".")[1])
                for k in state
                if k.startswith("blocks.") and k.split(".")[1].isdigit()
            }
            if b_ids:
                num_blocks = len(b_ids)
    return state, num_blocks, num_filters


def _torch_evaluator(checkpoint: Optional[str], device: str) -> Evaluator:
    import torch

    from python.model.chess_net import ChessNet

    if not checkpoint:
        # S18-F02: a random/fresh net must never re-score the live replay
        # buffer — with --write it would overwrite root_q/policy targets
        # with garbage.
        raise ValueError(
            "rescore_buffer requires --checkpoint: refusing to re-score the "
            "live replay buffer with a random/fresh network."
        )

    torch_device = torch.device(device)
    state, num_blocks, num_filters = _load_checkpoint_state(checkpoint, torch_device)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"checkpoint {checkpoint!r} contains no state_dict to load")
    net = ChessNet(
        num_blocks=int(num_blocks or 12),
        num_filters=int(num_filters or 128),
    )
    # strict=True (S18-F02): a key/shape mismatch must fail loudly instead of
    # silently leaving the network randomly initialized.
    net.load_state_dict(state, strict=True)
    net.to(torch_device).eval()

    def evaluate(planes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            tensor = torch.from_numpy(planes).to(torch_device)
            policy_logits, wdl_logits, _moves_left = net.forward_with_aux(tensor)
            policy = torch.softmax(policy_logits.float(), dim=-1).cpu().numpy()
            # WDL -> [-1, 1] value, matching the self-play root-value convention.
            probs = torch.softmax(wdl_logits.float(), dim=-1).cpu().numpy()
            value = probs[:, 0] - probs[:, 2]
        return policy, value

    return evaluate


def _stub_evaluator(planes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform policy, constant value: used by --self-test only."""
    n_actions = 4672
    policy = np.full((planes.shape[0], n_actions), 1.0 / n_actions, dtype=np.float32)
    return policy, np.full((planes.shape[0],), 0.5, dtype=np.float32)


def _self_test() -> int:
    import tempfile

    from python.selfplay.replay_buffer import ReplayBuffer
    from python.selfplay.worker import SavedPosition

    # On Windows an mmap keeps the shard file open until GC, so temp cleanup can
    # fail after the assertions have already answered the question.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        buffer = ReplayBuffer(buffer_dir=Path(tmp) / "buf", capacity=8, create_new=True)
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
                    game_id=i + 1,  # 0 is the "no game" sentinel
                    root_q=-0.5,  # finite, so the dry-run comparison is exact
                )
            )
        buffer.add_positions(rows)
        before = np.array(buffer.extras[:, ROOT_Q], dtype=np.float32)

        dry = rescore_buffer(buffer, _stub_evaluator, write=False)
        assert dry["rows"] == 3, dry
        assert np.array_equal(before, np.array(buffer.extras[:, ROOT_Q], np.float32)), (
            "dry run must not write"
        )

        stats = rescore_buffer(buffer, _stub_evaluator, write=True, write_visits=True)
        assert stats["written"] == 3, stats
        roots = np.array(buffer.extras[:3, ROOT_Q], dtype=np.float32)
        assert np.allclose(roots, 0.5), roots
        visits = np.asarray(buffer.visits[:3], dtype=np.float32)
        assert np.allclose(visits.sum(axis=1), 1.0, atol=1e-5), "visits must renormalise"
        buffer.close()

    print(json.dumps({"self_test": "ok", "stats": stats}, indent=2))
    return 0


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Re-score replay-buffer targets (ADP-17)")
    parser.add_argument("--buffer-dir", type=Path)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--write", action="store_true", help="actually write (default: dry run)")
    parser.add_argument("--dry-run", action="store_true", help="explicit no-op write mode")
    parser.add_argument("--write-visits", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        return _self_test()
    if args.buffer_dir is None:
        parser.error("--buffer-dir is required (or use --self-test)")
    if not args.checkpoint:
        # S18-F02: never re-score the live replay buffer with a random/fresh
        # net — a certified checkpoint is mandatory.
        parser.error(
            "--checkpoint is required: refusing to re-score the live replay "
            "buffer with a random/fresh network."
        )

    from python.selfplay.replay_buffer import ReplayBuffer

    buffer = ReplayBuffer(buffer_dir=args.buffer_dir, create_new=False)
    write = bool(args.write) and not bool(args.dry_run)
    evaluator = _torch_evaluator(args.checkpoint, args.device)
    stats = rescore_buffer(
        buffer,
        evaluator,
        limit=args.limit,
        chunk_size=args.chunk_size,
        write=write,
        write_visits=args.write_visits,
    )
    stats["write"] = float(write)
    print(json.dumps(stats, indent=2))
    buffer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
