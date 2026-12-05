"""Adoption ADP-10 / ADP-14: exact legal masks and record-v3 fields in the buffer.

The contract under test:

* a record that carries a legal mask round-trips it EXACTLY (packed, 584 B/row);
* a record that does not carry one is reported as ``legal_mask_exact == False``
  and falls back to the visited-move mask — never silently treated as exact;
* ``root_q`` / ``plies_left`` survive insertion, sampling and a flush/reload;
* ``plies_left`` defaults to the explicit unknown sentinel, not to a plausible
  training target;
* mask and record fields stay PAIRED through ring wrap-around.

Sampling is uniform *with replacement*, so these tests check per-row invariants
that pair a row's mask with its own extras instead of assuming a permutation.
"""

from __future__ import annotations

import numpy as np

from python.constants import NUM_ACTIONS, NUM_PLANES
from python.selfplay.replay_buffer import (
    EXTRAS_COLUMNS,
    NO_PLIES_LEFT,
    ReplayBuffer,
    pack_legal_mask,
    unpack_legal_mask,
)
from python.selfplay.worker import SavedPosition

LEGAL_ACTIONS = (4, 6, 12, 100, 2000)


def _legal_row() -> np.ndarray:
    row = np.zeros(NUM_ACTIONS, dtype=np.bool_)
    row[list(LEGAL_ACTIONS)] = True
    return row


def _record(*, with_mask: bool, plies_left: float, root_q: float) -> SavedPosition:
    visits = np.zeros(NUM_ACTIONS, dtype=np.float32)
    visits[6] = 0.7
    visits[4] = 0.3
    return SavedPosition(
        planes=np.zeros((NUM_PLANES, 8, 8), dtype=np.float32),
        visits=visits,
        outcome=1,
        is_full_search=True,
        model_version=3,
        game_id=11,
        legal_mask=pack_legal_mask(_legal_row()) if with_mask else None,
        root_q=root_q,
        orig_q=root_q,
        plies_left=plies_left,
    )


def _variant(idx: int) -> SavedPosition:
    """Record `idx` carries `1 + idx` legal moves and its own plies_left/root_q.

    The invariant ``mask.sum() == 1 + idx == plies_left - 99`` lets a test prove
    that a sampled row's mask and its extras still belong to the same record.
    """
    row = np.zeros(NUM_ACTIONS, dtype=np.bool_)
    row[: 1 + idx] = True
    visits = np.zeros(NUM_ACTIONS, dtype=np.float32)
    visits[0] = 1.0
    return SavedPosition(
        planes=np.zeros((NUM_PLANES, 8, 8), dtype=np.float32),
        visits=visits,
        outcome=1,
        is_full_search=True,
        model_version=3,
        game_id=11,
        legal_mask=pack_legal_mask(row),
        root_q=float(idx),
        orig_q=float(idx),
        plies_left=float(100 + idx),
    )


def _assert_paired(batch) -> None:
    masks = batch["legal_mask"].cpu().numpy()
    plies = batch["plies_left"].cpu().numpy()
    roots = batch["root_q"].cpu().numpy()
    assert masks.shape[0] == plies.shape[0] == roots.shape[0]
    for row, plies_left, root_q in zip(masks, plies, roots):
        idx = int(round(float(plies_left) - 100.0))
        assert int(row.sum()) == 1 + idx, "mask/extras pairing broke"
        assert float(root_q) == float(idx), "root_q/extras pairing broke"


def _buffer(path) -> ReplayBuffer:
    return ReplayBuffer(buffer_dir=path, capacity=16, create_new=True)


def test_pack_unpack_roundtrip():
    packed = pack_legal_mask(_legal_row())
    assert packed.dtype == np.uint8
    assert packed.size == (NUM_ACTIONS + 7) // 8
    recovered = unpack_legal_mask(packed, NUM_ACTIONS)
    assert recovered.shape == (1, NUM_ACTIONS)
    assert bool((recovered[0] == _legal_row()).all())
    assert int(recovered.sum()) == len(LEGAL_ACTIONS)


def test_exact_mask_and_record_fields_survive_sampling(tmp_path):
    buf = _buffer(tmp_path / "b")
    buf.add_positions([_record(with_mask=True, plies_left=12.0, root_q=0.25)])

    batch, _mix = buf.sample_batch_tensors(1)

    assert bool(batch["legal_mask_exact"][0].item()) is True
    mask = batch["legal_mask"][0].cpu().numpy()
    assert int(mask.sum()) == len(LEGAL_ACTIONS)
    assert bool(mask[list(LEGAL_ACTIONS)].all())
    # A visited move is legal, so its bit must be set by the TRUE mask too.
    assert bool(mask[6]) and bool(mask[4])

    assert float(batch["root_q"][0].item()) == 0.25
    assert float(batch["plies_left"][0].item()) == 12.0
    extras = batch["record_extras"][0].cpu().numpy()
    assert float(extras[EXTRAS_COLUMNS.index("root_q")]) == 0.25
    assert float(extras[EXTRAS_COLUMNS.index("orig_q")]) == 0.25
    buf.close()


def test_missing_mask_is_reported_as_not_exact(tmp_path):
    buf = _buffer(tmp_path / "b")
    # No legal mask at all: the row must fall back to visits and SAY it is inexact.
    rec = _record(with_mask=False, plies_left=NO_PLIES_LEFT, root_q=float("nan"))
    rec.legal_mask = None
    buf.add_positions([rec])

    batch, _mix = buf.sample_batch_tensors(1)

    assert bool(batch["legal_mask_exact"][0].item()) is False
    mask = batch["legal_mask"][0].cpu().numpy()
    assert int(mask.sum()) == 2  # visits-derived fallback only
    assert np.isnan(float(batch["root_q"][0].item()))
    buf.close()


def test_fields_survive_flush_and_reload(tmp_path):
    path = tmp_path / "b"
    buf = _buffer(path)
    buf.add_positions([_variant(0), _variant(1)])
    buf.flush_to_disk()
    buf.close()

    reopened = ReplayBuffer(buffer_dir=path, capacity=16, create_new=False)
    assert len(reopened) == 2
    batch, _mix = reopened.sample_batch_tensors(16)
    _assert_paired(batch)
    assert bool(batch["legal_mask_exact"].all())
    assert set(np.unique(batch["plies_left"].cpu().numpy())) <= {100.0, 101.0}
    reopened.close()


def test_ring_wraparound_keeps_masks_aligned(tmp_path):
    buf = ReplayBuffer(buffer_dir=tmp_path / "b", capacity=4, create_new=True)
    buf.add_positions([_variant(i) for i in range(6)])

    # Only the newest 4 records (indices 2..5) may be visible, and each sampled
    # row's mask must still agree with its own plies_left/root_q.
    batch, _mix = buf.sample_batch_tensors(32)
    _assert_paired(batch)
    assert set(np.unique(batch["plies_left"].cpu().numpy())) <= {102.0, 103.0, 104.0, 105.0}
    buf.close()
