"""Binary memory-mapped dataset implementation for ZeroPawn.

Loads pre-encoded board states, move targets, and game outcomes stored
as raw binary files mapped directly into memory via numpy.memmap.
"""

from __future__ import annotations

import json
import logging
import os
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Optional, Union, Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset

from python.constants import NUM_ACTIONS, PLANES_SHAPE
from python.data.build_dataset import OUTCOME_UNAVAILABLE
from python.data.dataset_contract import MASK_PACKED_BYTES, ROLE_SYZYGY, classify_role

logger = logging.getLogger(__name__)

# Known exact historical tactical dataset-root folder names (must match path component exactly)
KNOWN_TACTICAL_COMPONENTS: set[str] = {
    "dataset_tactics",
    "dataset_tactics_v1",
    "dataset_puzzles",
    "dataset_puzzle",
}

# Recognized tactical dataset kinds from metadata
KNOWN_TACTICAL_KINDS: set[str] = {
    "tactics",
    "tactics_puzzles",
    "tactics-fullline",
    "dataset_tactics",
    "dataset_tactics_v1",
    "puzzles",
}

# Recognized non-tactical / master game dataset kinds from metadata
KNOWN_MASTER_KINDS: set[str] = {
    "games",
    "master",
    "master-games",
    "master_games",
    "master_games_2500",
    "master_games_additional",
    "openings",
    "endgame_syzygy",
    "unified_training",
    "unified",
}


def determine_is_tactical(
    data_dir: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
    is_tactical: Optional[bool] = None,
) -> bool:
    """Determine whether a dataset source represents tactical puzzles or game data.

    Follows a strict 4-tier precedence:
    1. Explicit caller override: is_tactical boolean when explicitly passed.
    2. Authoritative metadata: recognized kind, source, or is_tactical flag in metadata.json.
    3. Narrow legacy compatibility: exact matching of known historical tactical directory components.
    4. Safe default: False (never falsely classify ordinary master-game positions as tactical).
    """
    # 1. Explicit caller override
    if is_tactical is not None:
        return bool(is_tactical)

    # 2. Authoritative metadata declaration
    if metadata and isinstance(metadata, dict):
        if "is_tactical" in metadata and metadata["is_tactical"] is not None:
            return bool(metadata["is_tactical"])
        if "is_tactics" in metadata and metadata["is_tactics"] is not None:
            return bool(metadata["is_tactics"])

        dataset_type = str(metadata.get("dataset_type", "")).strip().lower()
        if dataset_type:
            if (
                dataset_type in ("tactics", "puzzles", "puzzle", "policy_tactics")
                or dataset_type.startswith("tactic")
                or dataset_type.startswith("puzzle")
            ):
                return True
            if (
                dataset_type in ("master", "game", "games", "opening", "syzygy")
                or dataset_type.startswith("master")
                or dataset_type.startswith("game")
            ):
                return False

        kind = str(metadata.get("kind", "")).strip().lower()
        if kind:
            if (
                kind in KNOWN_TACTICAL_KINDS
                or kind.startswith("tactics")
                or kind.startswith("puzzle")
            ):
                return True
            if (
                kind in KNOWN_MASTER_KINDS
                or kind.startswith("master")
                or kind.startswith("opening")
                or kind.startswith("syzygy")
                or kind.startswith("game")
            ):
                return False

        source = str(metadata.get("source", "")).strip().lower()
        if source:
            if (
                source in ("tactics", "puzzles", "lichess_puzzles")
                or source.startswith("tactics")
                or source.startswith("puzzle")
            ):
                return True
            if (
                source in ("master", "pgn", "games", "lichess_elite")
                or source.startswith("master")
                or source.startswith("game")
            ):
                return False

    # 3. Narrow legacy compatibility rule (exact path components, not substring on absolute path)
    p = Path(data_dir)
    for part in p.parts:
        part_clean = part.strip().lower()
        if part_clean in KNOWN_TACTICAL_COMPONENTS:
            return True

    # 4. Safe fallback: unclassified datasets preserve standard master game value supervision
    return False


def _validate_meta(metadata: Dict[str, Any]) -> tuple[int, tuple[int, ...]]:
    try:
        num_samples = int(metadata["num_samples"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"Invalid dataset metadata num_samples: {e}") from e
    if not 0 <= num_samples <= 1_000_000_000:
        raise ValueError(f"num_samples {num_samples} out of range [0, 1e9]")
    # A stale schema version means the array layout may differ from what this
    # loader assumes; every consumer must fail closed (ZC-032).
    from python.data.dataset_contract import SCHEMA_VERSION

    recorded_schema = metadata.get("schema_version")
    # Legacy metadata without the key is accepted (its arrays are validated
    # structurally below); a RECORDED version that disagrees is stale layout
    # and must fail closed (ZC-032).
    if recorded_schema is not None and str(recorded_schema) != SCHEMA_VERSION:
        raise ValueError(
            f"dataset schema_version {recorded_schema!r} != supported {SCHEMA_VERSION!r}; "
            "rebuild or migrate the dataset before loading it"
        )
    planes_shape = tuple(metadata.get("planes_shape", list(PLANES_SHAPE)))
    if tuple(planes_shape) != PLANES_SHAPE:
        raise ValueError(f"planes_shape must be {list(PLANES_SHAPE)}, got {list(planes_shape)}")
    return num_samples, planes_shape  # type: ignore[return-value]


def _check_st_size(
    path: Path,
    expected_bytes: int,
    sample_stride: Optional[int] = None,
    exact: bool = False,
) -> None:
    try:
        actual = path.stat().st_size
    except OSError as e:
        raise ValueError(f"Cannot stat {path}: {e}") from e
    if actual < expected_bytes:
        raise ValueError(f"{path.name} truncated: {actual} < {expected_bytes} bytes")
    if sample_stride is not None and sample_stride > 0:
        if actual % sample_stride != 0:
            raise ValueError(
                f"{path.name} has trailing unaligned bytes: {actual} bytes is not a multiple of sample_stride {sample_stride}"
            )
    if exact and actual > expected_bytes:
        raise ValueError(f"{path.name} has trailing data: {actual} > {expected_bytes} bytes")


def _outcome_to_value_target(outcomes: np.ndarray, is_syzygy: bool) -> np.ndarray:
    """Map stored outcome labels to (N, 3) one-hot value targets.

    3-class master labels are mover-relative 0=W, 1=D, 2=L. 5-class Syzygy
    labels map 0 (win) -> W, 1/2/3 (cursed win/draw/blessed loss) -> D, 4 (loss) -> L
    under FIDE rule 50 (SY-02). OUTCOME_UNAVAILABLE (255) rows are left all-zero so the
    WDL loss masks them. This is the single source of truth for both loaders;
    the GPU chunk loop previously applied the Syzygy mapping unconditionally,
    decoding 3-class draws as wins (mover-relative semantics, Stage A §3.3).
    Corrupt or out-of-domain outcome values immediately raise ValueError (ZC-006).
    """
    outcomes = np.asarray(outcomes)
    mask_unavailable = outcomes == OUTCOME_UNAVAILABLE
    if is_syzygy:
        invalid = (~mask_unavailable) & ((outcomes < 0) | (outcomes > 4))
        if np.any(invalid):
            bad_vals = np.unique(outcomes[invalid]).tolist()
            raise ValueError(f"Corrupt outcome byte(s): {bad_vals}; expected Syzygy 0..4 or 255")
        valid = ~mask_unavailable
        cls = np.where(outcomes[valid] == 0, 0, np.where(outcomes[valid] == 4, 2, 1))
    else:
        invalid = (~mask_unavailable) & ((outcomes < 0) | (outcomes > 2))
        if np.any(invalid):
            bad_vals = np.unique(outcomes[invalid]).tolist()
            raise ValueError(f"Corrupt outcome byte(s): {bad_vals}; expected 0..2 or 255")
        valid = ~mask_unavailable
        cls = outcomes[valid].astype(np.int64)

    targets = np.zeros((outcomes.shape[0], 3), dtype=np.float32)
    targets[np.nonzero(valid)[0], cls] = 1.0
    return targets


# Bit shift for big-endian (np.packbits-default) unpacking: bit i of a byte is
# (byte >> shift[i]) & 1 with shift = [7, 6, ..., 0].
_PACK_SHIFT = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.uint8)


def decode_packed_masks(packed: torch.Tensor) -> torch.Tensor:
    """Decode bit-packed legal masks to a bool tensor, identical to np.unpackbits.

    ``packed``: (B, 584) uint8 → returns (B, 4672) bool. 4672 = 584 × 8 exactly,
    so no padding bits exist. Runs on whatever device the tensor lives on.
    """
    shift = _PACK_SHIFT.to(packed.device)
    bits = (packed.unsqueeze(-1) >> shift) & 1
    return bits.reshape(packed.shape[0], -1).to(torch.bool)


class BinaryChessDataset(Dataset):
    """Memory-mapped PyTorch Dataset for ZeroPawn supervised training."""

    def __init__(self, data_dir: Union[str, Path], is_tactical: Optional[bool] = None) -> None:
        self.data_dir = Path(data_dir)
        meta_path = self.data_dir / "metadata.json"
        if not meta_path.exists():
            meta_path = self.data_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Dataset metadata not found at {self.data_dir / 'metadata.json'}")

        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata: Dict[str, Any] = json.load(f)

        self.is_tactical = determine_is_tactical(self.data_dir, self.metadata, is_tactical)
        role = classify_role(self.metadata)
        if role is not None:
            self.is_syzygy = (role == ROLE_SYZYGY)
        else:
            kind = str(self.metadata.get("kind") or self.metadata.get("source") or "").lower()
            self.is_syzygy = kind.startswith("endgame_syzygy") or kind.startswith("syzygy")

        self.num_samples, self.planes_shape = _validate_meta(self.metadata)
        plane_bytes_per_sample = int(np.prod(self.planes_shape) * np.dtype(np.float32).itemsize)
        _check_st_size(
            self.data_dir / "planes.bin",
            self.num_samples * plane_bytes_per_sample,
            sample_stride=plane_bytes_per_sample,
            exact=True,
        )
        _check_st_size(
            self.data_dir / "moves.bin",
            self.num_samples * np.dtype(np.int16).itemsize,
            sample_stride=np.dtype(np.int16).itemsize,
            exact=True,
        )
        _check_st_size(
            self.data_dir / "outcomes.bin",
            self.num_samples * np.dtype(np.uint8).itemsize,
            sample_stride=np.dtype(np.uint8).itemsize,
            exact=True,
        )
        _check_st_size(
            self.data_dir / "game_ids.bin",
            self.num_samples * np.dtype(np.uint64).itemsize,
            sample_stride=np.dtype(np.uint64).itemsize,
            exact=True,
        )
        _check_st_size(
            self.data_dir / "plies.bin",
            self.num_samples * np.dtype(np.int16).itemsize,
            sample_stride=np.dtype(np.int16).itemsize,
            exact=True,
        )

        # Adoption ADP-13: optional supervised MLH target (moves left). Datasets
        # built before record v3 simply do not have the file, in which case the
        # key is not emitted at all rather than filled with zeros.
        # Audit S11-F02: when the stream IS present it must pass the same
        # exact-size gate as every other per-sample array — a truncated file
        # used to be silently dropped (MLH loss silently disabled) and trailing
        # bytes were silently ignored.
        self.plies_left = None
        _plies_left_path = self.data_dir / "plies_left.bin"
        if self.num_samples > 0 and _plies_left_path.exists():
            _need = self.num_samples * np.dtype(np.int16).itemsize
            _check_st_size(
                _plies_left_path,
                _need,
                sample_stride=np.dtype(np.int16).itemsize,
                exact=True,
            )
            self.plies_left = np.memmap(
                _plies_left_path, dtype=np.int16, mode="r", shape=(self.num_samples,)
            )

        # Open memmap arrays in read-only mode
        if self.num_samples > 0:
            self.planes = np.memmap(
                self.data_dir / "planes.bin",
                dtype=np.float32,
                mode="r",
                shape=(self.num_samples, *self.planes_shape),
            )
            self.moves = np.memmap(
                self.data_dir / "moves.bin",
                dtype=np.int16,
                mode="r",
                shape=(self.num_samples,),
            )
            self.outcomes = np.memmap(
                self.data_dir / "outcomes.bin",
                dtype=np.uint8,
                mode="r",
                shape=(self.num_samples,),
            )
            self.game_ids = np.memmap(
                self.data_dir / "game_ids.bin",
                dtype=np.uint64,
                mode="r",
                shape=(self.num_samples,),
            )
        else:
            self.planes = np.array([], dtype=np.float32)
            self.moves = np.array([], dtype=np.int16)
            self.outcomes = np.array([], dtype=np.uint8)
            self.game_ids = np.array([], dtype=np.uint64)
        if self.num_samples > 0:
            self.plies = np.memmap(
                self.data_dir / "plies.bin",
                dtype=np.int16,
                mode="r",
                shape=(self.num_samples,),
            )
        else:
            self.plies = np.array([], dtype=np.int16)

        stm_path = self.data_dir / "stm.bin"
        if stm_path.exists():
            _check_st_size(
                stm_path,
                self.num_samples * np.dtype(np.uint8).itemsize,
                sample_stride=np.dtype(np.uint8).itemsize,
            )
            if self.num_samples > 0:
                self.stm: Optional[Union[np.memmap, np.ndarray]] = np.memmap(
                    stm_path,
                    dtype=np.uint8,
                    mode="r",
                    shape=(self.num_samples,),
                )
            else:
                self.stm = np.array([], dtype=np.uint8)
        else:
            self.stm = None

        # Optional Stockfish blended value targets: (N, 3) float32
        val_targets_path = self.data_dir / "value_targets.bin"
        if val_targets_path.exists() and self.num_samples > 0:
            _check_st_size(val_targets_path, self.num_samples * 3 * 4, sample_stride=3 * 4)
            self.value_targets = np.memmap(
                val_targets_path,
                dtype=np.float32,
                mode="r",
                shape=(self.num_samples, 3),
            )
            # Consistency check (DI-22): spot-check row consistency against outcomes.bin
            check_n = min(self.num_samples, 1000)
            if check_n > 0:
                sample_outcomes = np.array(self.outcomes[:check_n])
                sample_vt = np.array(self.value_targets[:check_n])
                if not np.all(np.isfinite(sample_vt)) or np.any(sample_vt < 0.0):
                    raise ValueError(
                        f"Non-finite or negative values in value_targets.bin in {self.data_dir}"
                    )
                valid_outcomes = (sample_outcomes != OUTCOME_UNAVAILABLE) & (sample_outcomes <= 2)
                if np.any(valid_outcomes):
                    vt_sums = sample_vt[valid_outcomes].sum(axis=-1)
                    if np.any(vt_sums <= 0.0):
                        raise ValueError(
                            f"value_targets.bin row sum is 0 for unmasked outcomes in {self.data_dir}"
                        )
        else:
            self.value_targets = None

        # Optional full policy probability targets: (N, 4672) float32
        policy_targets_path = self.data_dir / "policy_targets.bin"
        if policy_targets_path.exists() and self.num_samples > 0:
            _check_st_size(
                policy_targets_path, self.num_samples * NUM_ACTIONS * 4, sample_stride=NUM_ACTIONS * 4
            )
            self.policy_targets = np.memmap(
                policy_targets_path,
                dtype=np.float32,
                mode="r",
                shape=(self.num_samples, NUM_ACTIONS),
            )
        else:
            self.policy_targets = None

        # Optional DTZ distance-to-zero targets: (N,) float32
        dtz_targets_path = self.data_dir / "dtz_targets.bin"
        if dtz_targets_path.exists() and self.num_samples > 0:
            _check_st_size(
                dtz_targets_path, self.num_samples * 4, sample_stride=4, exact=True
            )
            dtz_mm = np.memmap(
                dtz_targets_path,
                dtype=np.float32,
                mode="r",
                shape=(self.num_samples,),
            )
            # Guard against legacy all-NaN DTZ files (SY-04): ignore if entirely NaN
            check_len = min(1024, self.num_samples)
            if np.isnan(dtz_mm[:check_len]).all() and np.isnan(dtz_mm).all():
                logger.debug(
                    "dtz_targets.bin in %s contains all-NaN entries; ignoring unsupported DTZ targets",
                    self.data_dir,
                )
                self.dtz_targets = None
            else:
                self.dtz_targets = dtz_mm
        else:
            self.dtz_targets = None

        # Optional packed legal-action masks: (N, 584) uint8, bit-packed over
        # 4672 actions (schema_version 2 datasets). A size mismatch is a hard
        # error — silently ignoring a corrupt mask stream would corrupt the
        # masked loss in subtle ways.
        self.masks = None
        masks_path = self.data_dir / "masks.bin"
        packed_bytes = (NUM_ACTIONS + 7) // 8
        if masks_path.exists() and self.num_samples > 0:
            _check_st_size(masks_path, self.num_samples * packed_bytes, sample_stride=packed_bytes)
            self.masks = np.memmap(
                masks_path,
                dtype=np.uint8,
                mode="r",
                shape=(self.num_samples, packed_bytes),
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Copy numpy slices so memory can be loaded without memmap lock
        planes_np = np.array(self.planes[idx], dtype=np.float32)
        move = int(self.moves[idx])
        outcome = int(self.outcomes[idx])
        # Support 3-class master outcomes (0-2) and 5-class syzygy outcomes (0-4), plus 255 unavailable
        is_syzygy = getattr(self, "is_syzygy", False)
        valid_outcomes = (
            {0, 1, 2, 3, 4, OUTCOME_UNAVAILABLE} if is_syzygy else {0, 1, 2, OUTCOME_UNAVAILABLE}
        )
        if outcome not in valid_outcomes:
            raise ValueError(
                f"Invalid outcome {outcome} at idx {idx}; expected one of {sorted(valid_outcomes)}"
            )
        # Bit-cast uint64 to signed int64 safely to avoid overflow error on Windows
        game_id_val = int(np.int64(np.uint64(self.game_ids[idx])))
        ply = int(self.plies[idx])

        is_tac = self.is_tactical or (outcome == OUTCOME_UNAVAILABLE)
        sample: dict[str, Any] = {
            "planes": torch.from_numpy(planes_np),
            "move": torch.tensor(move, dtype=torch.long),
            # Keep OUTCOME_UNAVAILABLE (255) intact: remap_syzygy_outcomes and
            # the value-loss mask key on the sentinel, and mapping it to -1
            # made unavailable rows look like corrupt labels (ZC-167).
            "outcome": torch.tensor(outcome, dtype=torch.long),
            "game_id": torch.tensor(game_id_val, dtype=torch.int64),
            # Stored ply passes through for every row (SLQ-06): supervision is
            # decided by the WDL loss mask (ply >= 10 and target sum > 0) and the
            # stored label, never by the dataset kind. Mate-labelled tactical
            # rows (ply=10, outcome=0) therefore reach the value head, while
            # OUTCOME_UNAVAILABLE rows stay masked by their zero target.
            "ply": torch.tensor(ply, dtype=torch.long),
            "is_tactical": torch.tensor(is_tac, dtype=torch.bool),
        }

        if self.masks is not None:
            unpacked = np.unpackbits(np.array(self.masks[idx]), count=NUM_ACTIONS)
            sample["legal_mask"] = torch.from_numpy(unpacked.astype(np.bool_))

        if self.stm is not None:
            sample["stm"] = torch.tensor(int(self.stm[idx]), dtype=torch.uint8)

        if self.plies_left is not None:
            sample["plies_left"] = torch.tensor(int(self.plies_left[idx]), dtype=torch.long)

        if outcome == OUTCOME_UNAVAILABLE:
            # Masked value target — the only contract for unavailable outcomes
            # (audit SLQ-06: never decode a masked row into a real class).
            sample["value_target"] = torch.zeros(3, dtype=torch.float32)
        elif self.value_targets is not None:
            vt = np.array(self.value_targets[idx], dtype=np.float32)
            sample["value_target"] = torch.from_numpy(vt)
        else:
            # One-hot outcome by default: [P(win), P(draw), P(loss)]
            one_hot = np.zeros(3, dtype=np.float32)
            if getattr(self, "is_syzygy", False):
                # Map 5-class syzygy outcomes back to 3-class value targets under FIDE rule 50 (SY-02).
                if 0 <= outcome <= 4:
                    if outcome == 0:
                        # Win (+2) -> Win
                        one_hot[0] = 1.0
                    elif outcome in (1, 2, 3):
                        # Cursed Win (+1), Draw (0), Blessed Loss (-1) -> Draw
                        one_hot[1] = 1.0
                    elif outcome == 4:
                        # Loss (-2) -> Loss
                        one_hot[2] = 1.0
            elif 0 <= outcome <= 2:
                one_hot[outcome] = 1.0
            sample["value_target"] = torch.from_numpy(one_hot)

        # Read policy_targets.bin when available and return in batch dict
        if self.policy_targets is not None:
            policy_target_np = np.array(self.policy_targets[idx], dtype=np.float32)
            sample["policy_target"] = torch.from_numpy(policy_target_np)

        # Read dtz_targets.bin when available and return in batch dict
        if self.dtz_targets is not None:
            dtz_target_np = np.array(self.dtz_targets[idx], dtype=np.float32)
            sample["dtz_target"] = torch.from_numpy(dtz_target_np)

        return sample

    def close(self) -> None:
        for name in (
            "planes",
            "moves",
            "outcomes",
            "game_ids",
            "plies",
            "stm",
            "masks",
            "value_targets",
            "policy_targets",
            "dtz_targets",
            "plies_left",  # audit S11-F01: the ADP-13 stream leaked here
        ):
            arr = getattr(self, name, None)
            if isinstance(arr, np.memmap):
                try:
                    arr._mmap.close()  # type: ignore[attr-defined]
                except (AttributeError, ValueError, OSError):
                    logger.debug("memmap close failed for %s", name, exc_info=True)

    def __enter__(self) -> BinaryChessDataset:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class SourceAwareCombinedDataset(Dataset):
    """Combines a master-game dataset and a tactical puzzle dataset.

    Guarantees:
    - Each sample's ply and value target pass through from its source dataset
      (audit SLQ-06): mate-labelled tactical rows (ply=10, outcome=0) keep
      their value supervision; OUTCOME_UNAVAILABLE rows stay masked by their
      zero target. Supervision is decided by the trainer's WDL loss mask.
    - Master samples preserve valid game outcome targets.
    - An explicit is_tactical boolean tensor is included in each sample dict.
    - Ratio sampling: ratio 0.0 guarantees exact exclusion of tactical positions;
      ratio 1.0 guarantees pure tactical positions; intermediate ratios (0 < r < 1)
      target the requested proportion in expectation via weighted random sampling
      with replacement (exhibiting natural binomial variation across finite samples).
    """

    def __init__(
        self,
        master_ds: BinaryChessDataset,
        tactics_ds: BinaryChessDataset,
        tactics_ratio: float = 0.0,
    ) -> None:
        if not (0.0 <= tactics_ratio <= 1.0):
            raise ValueError(f"tactics_ratio must be between 0.0 and 1.0, got {tactics_ratio}")
        if len(master_ds) == 0 and len(tactics_ds) == 0:
            raise ValueError("Both master and tactical datasets are empty")
        self.master_ds = master_ds
        self.tactics_ds = tactics_ds
        self.tactics_ratio = float(tactics_ratio)
        self.n_master = len(master_ds)
        self.n_tactics = len(tactics_ds)
        self.total_len = self.n_master + self.n_tactics

    def __len__(self) -> int:
        # Total rows across both sources (audit SLQ-19): direct iteration must
        # see every sample. Epoch length under ratio sampling is chosen
        # explicitly via get_sampler(num_samples=...) by the trainer.
        return self.total_len

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < self.n_master:
            sample = self.master_ds[idx]
            sample["is_tactical"] = torch.tensor(False, dtype=torch.bool)
            return sample
        # Tactical rows pass through the underlying dataset's stored ply and
        # value labels (audit SLQ-06): mate-labelled rows supervise the value
        # head, OUTCOME_UNAVAILABLE rows stay masked. Only the is_tactical
        # marker is enforced here.
        sample = self.tactics_ds[idx - self.n_master]
        is_syzygy = getattr(self.tactics_ds, "is_syzygy", False)
        sample["is_tactical"] = torch.tensor(not is_syzygy, dtype=torch.bool)
        return sample

    def get_sampler(
        self,
        num_samples: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.utils.data.WeightedRandomSampler:
        n_samples = num_samples if num_samples is not None else len(self)
        weights = np.zeros(self.total_len, dtype=np.float32)
        if self.tactics_ratio == 0.0:
            if self.n_master == 0:
                raise ValueError("Cannot sample tactics_ratio=0.0 with empty master dataset")
            weights[: self.n_master] = 1.0 / self.n_master
        elif self.tactics_ratio == 1.0:
            if self.n_tactics == 0:
                raise ValueError("Cannot sample tactics_ratio=1.0 with empty tactical dataset")
            weights[self.n_master :] = 1.0 / self.n_tactics
        else:
            if self.n_master == 0 or self.n_tactics == 0:
                raise ValueError(
                    f"Requested tactics_ratio={self.tactics_ratio}, but master_count={self.n_master} and tactics_count={self.n_tactics}"
                )
            weights[: self.n_master] = (1.0 - self.tactics_ratio) / self.n_master
            weights[self.n_master :] = self.tactics_ratio / self.n_tactics

        return torch.utils.data.WeightedRandomSampler(
            weights=torch.from_numpy(weights),
            num_samples=n_samples,
            replacement=True,
            # SA5-03: an explicitly seeded generator makes the sampled index
            # stream reproducible; without one the sampler draws its seed from
            # the process-global torch RNG at every epoch, so batch order
            # silently depends on whatever else consumed that RNG.
            generator=generator,
        )

    collate_fn = staticmethod(lambda batch: source_aware_collate_fn(batch))


def source_aware_collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Harmonize heterogeneous dataset dictionary keys into unified batch tensors (ZC-099).

    Ensures:
    - 'move' is present in all samples (derived from 'target_move' or argmax of 'policy_target' if missing)
    - 'policy_target' is present in all samples if present in any sample (converted from one-hot 'move' if missing)
    - 'target_move' is mapped to 'move'
    - 'legal_mask' and 'is_tactical' are harmonized across samples if present in any sample
    """
    if not batch:
        return {}

    harmonized = []
    has_policy_target = any("policy_target" in s for s in batch)
    has_legal_mask = any("legal_mask" in s for s in batch)
    has_is_tactical = any("is_tactical" in s for s in batch)

    for item in batch:
        s = dict(item)
        if "target_move" in s and "move" not in s:
            s["move"] = s.pop("target_move")
        elif "target_move" in s:
            s.pop("target_move", None)

        if "move" not in s and "policy_target" in s:
            pt = s["policy_target"]
            s["move"] = torch.as_tensor(pt.argmax().item(), dtype=torch.long)

        if has_policy_target:
            if "policy_target" not in s or s["policy_target"] is None:
                m = int(s.get("move", 0))
                pt = torch.zeros(NUM_ACTIONS, dtype=torch.float32)
                if 0 <= m < NUM_ACTIONS:
                    pt[m] = 1.0
                s["policy_target"] = pt
            elif not isinstance(s["policy_target"], torch.Tensor):
                s["policy_target"] = torch.as_tensor(s["policy_target"], dtype=torch.float32)

        if has_legal_mask and "legal_mask" not in s:
            # Fail closed (adoption ADP-10). Filling `ones(NUM_ACTIONS)` claimed
            # every one of the 4,672 moves was legal, which turns a masked
            # policy softmax into a uniform distribution over the whole
            # vocabulary — a silent, wrong objective rather than a visible
            # error. A row that needs a mask and has none is a data bug.
            raise ValueError(
                "legal_mask is required for this batch but the row carries none; "
                "refusing to substitute an all-legal mask (every move of "
                f"{NUM_ACTIONS} would be treated as legal)"
            )

        if has_is_tactical and "is_tactical" not in s:
            s["is_tactical"] = torch.tensor(False, dtype=torch.bool)

        harmonized.append(s)

    from torch.utils.data import default_collate
    return default_collate(harmonized)


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: derive each worker's RNGs from the loader.

    PyTorch already gives every worker a distinct base seed derived from the
    DataLoader's generator (``torch.initial_seed()`` == base seed + worker_id).
    This propagates it into numpy's and python's process-global RNGs, so any
    random transform inside ``Dataset.__getitem__`` is reproducible whenever
    the loader itself was constructed with a seeded generator (audit SA5-03).
    Without this, worker-side randomness is seeded from entropy and identical
    runs diverge inside the workers even when the batch index order matches.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class GpuResidentDataLoader:
    """High-throughput GPU-resident dataset loader with tiered host RAM spillover.

    Maximizes GPU VRAM utilization by preloading board planes, moves, plies, and
    value targets directly into GPU memory in bfloat16 channels-last format.
    Any dataset excess beyond the safe VRAM budget is placed into pinned host RAM,
    ensuring maximum throughput while eliminating disk I/O and CPU collation bottlenecks.

    Schema-2 datasets' packed legal-action masks (``masks.bin``) are loaded with
    the same tiering and decoded per batch, so the legal-masked policy loss
    behaves identically on the GPU path and the disk-backed path (audit SLQ-05).
    Combined tactics shards are read segment-wise; no multi-gigabyte array is
    ever materialized in host RAM (audit SLQ-12).
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        batch_size: int = 256,
        shuffle: bool = True,
        drop_last: bool = False,
        device: Union[str, torch.device] = "cuda",
        storage_dtype: torch.dtype = torch.bfloat16,
        max_gpu_memory_gb: Optional[float] = None,
        chunk_size: int = 100_000,
        tactics_ratio: Optional[float] = None,
        tactics_dir: Optional[Union[str, Path]] = None,
        seed: Optional[int] = None,
        model_vram_requirement: Optional[float] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.device = torch.device(device)
        self.storage_dtype = storage_dtype
        self.tactics_dir = Path(tactics_dir) if tactics_dir is not None else None
        self.tactics_ratio = tactics_ratio
        self.sample_weights: Optional[torch.Tensor] = None
        # SA5-03: when a seed is given, the per-epoch permutation / weighted
        # draw is a pure function of (seed, epoch) — call set_epoch() each
        # training epoch so a resumed run reproduces the uninterrupted run's
        # batch order from the checkpointed epoch counter alone. With
        # seed=None the historical behavior (draw from the process-global
        # torch RNG on the loader's device) is preserved.
        self.seed = seed
        self._epoch = 0
        self._memmaps: list[np.memmap] = []

        meta_path = self.data_dir / "metadata.json"
        if not meta_path.exists():
            meta_path = self.data_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Dataset metadata not found at {self.data_dir / 'metadata.json'}")

        with open(meta_path, "r", encoding="utf-8") as f:
            metadata: Dict[str, Any] = json.load(f)

        self.is_tactical = determine_is_tactical(self.data_dir, metadata, None)
        role = classify_role(metadata)
        if role is not None:
            self.is_syzygy = (role == ROLE_SYZYGY)
        else:
            kind = str(metadata.get("kind") or metadata.get("source") or "").lower()
            self.is_syzygy = kind.startswith("endgame_syzygy") or kind.startswith("syzygy")

        self.num_samples, self.planes_shape = _validate_meta(metadata)

        if self.num_samples > 0:
            plane_stride = int(np.prod(self.planes_shape) * 4)
            _check_st_size(
                self.data_dir / "planes.bin",
                self.num_samples * plane_stride,
                sample_stride=plane_stride,
                exact=True,
            )
            _check_st_size(
                self.data_dir / "moves.bin", self.num_samples * 2, sample_stride=2, exact=True
            )
            _check_st_size(
                self.data_dir / "plies.bin", self.num_samples * 2, sample_stride=2, exact=True
            )

        # Open memmaps. An empty split has zero-byte .bin files, and
        # np.memmap refuses to map an empty file, so use in-memory empties
        # (ZC-134).
        if self.num_samples > 0:
            planes_m = np.memmap(
                self.data_dir / "planes.bin",
                dtype=np.float32,
                mode="r",
                shape=(self.num_samples, *self.planes_shape),
            )
            moves_m = np.memmap(
                self.data_dir / "moves.bin",
                dtype=np.int16,
                mode="r",
                shape=(self.num_samples,),
            )
            plies_m = np.memmap(
                self.data_dir / "plies.bin",
                dtype=np.int16,
                mode="r",
                shape=(self.num_samples,),
            )
            self._memmaps.extend([planes_m, moves_m, plies_m])
            # Optional ADP-13 stream: carried into batches as "plies_left" so the
            # MLH auxiliary loss fires on the GPU-resident path exactly as on the
            # disk-backed path. Absent stream => key absent => MLH off (legacy).
            # Audit S11-F02: a present stream must pass the exact-size gate — a
            # truncated file used to be silently dropped (MLH silently disabled).
            plies_left_path = self.data_dir / "plies_left.bin"
            if plies_left_path.exists():
                _check_st_size(
                    plies_left_path, self.num_samples * 2, sample_stride=2, exact=True
                )
                plies_left_m: Optional[np.ndarray] = np.memmap(
                    plies_left_path, dtype=np.int16, mode="r", shape=(self.num_samples,)
                )
                self._memmaps.append(plies_left_m)  # type: ignore[arg-type]
            else:
                plies_left_m = None
        else:
            planes_m = np.zeros((0, *self.planes_shape), dtype=np.float32)
            moves_m = np.zeros((0,), dtype=np.int16)
            plies_m = np.zeros((0,), dtype=np.int16)
            plies_left_m = None

        # Packed legal-action masks (schema-2 datasets). The GPU path MUST
        # consume the same mask stream as BinaryChessDataset (audit SLQ-05):
        # without it the legal-masked policy loss can never activate on the
        # production CUDA default path.
        masks_m: Optional[Union[np.ndarray, np.memmap]] = None
        masks_path = self.data_dir / "masks.bin"
        if masks_path.exists():
            if self.num_samples > 0:
                _check_st_size(
                    masks_path, self.num_samples * MASK_PACKED_BYTES, sample_stride=MASK_PACKED_BYTES
                )
                masks_m = np.memmap(
                    masks_path,
                    dtype=np.uint8,
                    mode="r",
                    shape=(self.num_samples, MASK_PACKED_BYTES),
                )
                self._memmaps.append(masks_m)
            else:
                _check_st_size(
                    masks_path, 0, sample_stride=MASK_PACKED_BYTES, exact=True
                )
                masks_m = np.zeros((0, MASK_PACKED_BYTES), dtype=np.uint8)

        stm_arr: Optional[np.ndarray] = None
        stm_path = self.data_dir / "stm.bin"
        if stm_path.exists():
            if self.num_samples > 0:
                _check_st_size(stm_path, self.num_samples * 1, sample_stride=1)
                _stm_mm = np.memmap(stm_path, dtype=np.uint8, mode="r", shape=(self.num_samples,))
                try:
                    stm_arr = np.array(_stm_mm, dtype=np.uint8)
                finally:
                    try:
                        _stm_mm._mmap.close()  # type: ignore[attr-defined]
                    except (AttributeError, ValueError, OSError):
                        logger.debug("stm memmap close failed", exc_info=True)
            else:
                _check_st_size(stm_path, self.num_samples * 1, sample_stride=1, exact=True)
                stm_arr = np.array([], dtype=np.uint8)

        targets_m: Optional[Union[np.ndarray, np.memmap]] = None
        policy_targets_m: Optional[np.memmap] = None
        outcomes_m: Optional[Union[np.ndarray, np.memmap]] = None

        val_targets_path = self.data_dir / "value_targets.bin"
        if val_targets_path.exists():
            if self.num_samples > 0:
                _check_st_size(
                    val_targets_path, self.num_samples * 3 * 4, sample_stride=3 * 4, exact=True
                )
                targets_m = np.memmap(
                    val_targets_path,
                    dtype=np.float32,
                    mode="r",
                    shape=(self.num_samples, 3),
                )
                self._memmaps.append(targets_m)
            else:
                _check_st_size(val_targets_path, 0, sample_stride=3 * 4, exact=True)
                targets_m = np.zeros((0, 3), dtype=np.float32)

        policy_targets_path = self.data_dir / "policy_targets.bin"
        if policy_targets_path.exists() and self.num_samples > 0:
            _check_st_size(
                policy_targets_path,
                self.num_samples * NUM_ACTIONS * 4,
                sample_stride=NUM_ACTIONS * 4,
                exact=True,
            )
            policy_targets_m = np.memmap(
                policy_targets_path,
                dtype=np.float32,
                mode="r",
                shape=(self.num_samples, NUM_ACTIONS),
            )
            self._memmaps.append(policy_targets_m)

        outcomes_path = self.data_dir / "outcomes.bin"
        if outcomes_path.exists():
            if self.num_samples > 0:
                _check_st_size(outcomes_path, self.num_samples * 1, sample_stride=1, exact=True)
                outcomes_m = np.memmap(
                    outcomes_path,
                    dtype=np.uint8,
                    mode="r",
                    shape=(self.num_samples,),
                )
                self._memmaps.append(outcomes_m)
            else:
                _check_st_size(outcomes_path, 0, sample_stride=1, exact=True)
                outcomes_m = np.zeros((0,), dtype=np.uint8)
        elif self.is_tactical:
            # Tactical shards may legitimately ship without outcome labels;
            # treat every row as value-unavailable in memory. The source
            # tree is never written (audit V-1, data-integrity F-series).
            outcomes_m = np.full(self.num_samples, OUTCOME_UNAVAILABLE, dtype=np.uint8)
        elif targets_m is None:
            raise FileNotFoundError(
                f"Dataset is missing outcomes.bin and metadata does not declare it "
                f"tactical: {self.data_dir}. "
                "The loader will not synthesize labels or write to the dataset."
            )

        # Value-target availability is decided in memory only (audit V-1): the
        # former branch reopened the master outcomes.bin in "r+" mode and
        # overwrote every stored label with the 255 sentinel whenever
        # tactics_dir was set, destroying the canonical master-game training
        # shard on disk. The loader now never mutates the source dataset tree:
        # BinaryChessDataset.__getitem__ and the GPU chunk loop below mask
        # OUTCOME_UNAVAILABLE (255) rows in memory, and rows that carry valid
        # W/D/L labels keep them.

        # Audit 2026-11-28 NEW-BUG-3 (w3) / loader duality: this GPU loader
        # does NOT stream dtz_targets.bin, so a dataset loaded through the
        # production GPU default path never carries the `dtz_target` batch key
        # that BinaryChessDataset.__getitem__ emits for the same shard. There
        # is currently no DTZ loss consumer in any training path, so the
        # practical effect is batch-key parity rather than silent label loss —
        # but the gap must be LOUD, not silent. Full stream wiring is deferred
        # to the GPU-loader Split/Redesign (it touches every storage tier's
        # staging buffers and VRAM budget for a stream no loss consumes yet).
        dtz_path = self.data_dir / "dtz_targets.bin"
        if dtz_path.exists() and self.num_samples > 0:
            _dtz_mm = np.memmap(
                dtz_path, dtype=np.float32, mode="r", shape=(self.num_samples,)
            )
            try:
                # Same SY-04 guard shape as BinaryChessDataset: a legacy
                # all-NaN stream carries no DTZ information and would have
                # been ignored on the disk-backed path too.
                _check_len = min(1024, self.num_samples)
                _all_nan = bool(np.isnan(_dtz_mm[:_check_len]).all()) and bool(
                    np.isnan(_dtz_mm).all()
                )
            finally:
                try:
                    _dtz_mm._mmap.close()  # type: ignore[attr-defined]
                except (AttributeError, ValueError, OSError):
                    logger.debug("dtz probe memmap close failed", exc_info=True)
            if _all_nan:
                logger.debug(
                    "dtz_targets.bin in %s is all-NaN (SY-04); nothing to warn about",
                    self.data_dir,
                )
            else:
                logger.warning(
                    "DATASET LOADER PARITY GAP: %s contains a valid dtz_targets.bin "
                    "(%d samples), but GpuResidentDataLoader does not stream DTZ "
                    "targets — batches from this loader carry no 'dtz_target' key "
                    "(BinaryChessDataset would emit one). No training-path loss "
                    "currently consumes DTZ supervision, so training output is "
                    "unaffected; see audit 2026-11-28 w3 NEW-BUG-3.",
                    self.data_dir,
                    self.num_samples,
                )

        # Load a separate tactics dataset and concatenate it with the master
        # rows when tactics_dir is set (the --tactics-dir flag must never be
        # silently ignored). Planes and masks — the two multi-gigabyte arrays
        # — are kept as two segments and read segment-aware in the populate
        # loop below, so neither is ever fully materialized in host RAM
        # (audit SLQ-12: the previous implementation built ~3–4 full fp32
        # copies ≈ 36–48 GB for the 2.49M-sample corpus, guaranteed OOM on the
        # 16 GB host). Only the small per-row arrays are concatenated.
        tactics_n = 0
        master_n = self.num_samples
        t_planes_m: Optional[np.memmap] = None
        t_masks_m: Optional[np.memmap] = None
        t_policy_targets_m: Optional[np.memmap] = None
        master_moves_m = moves_m
        t_moves_raw: Optional[np.ndarray] = None
        if self.tactics_dir is not None and not self.tactics_dir.is_dir():
            # A requested tactics stream that is absent must fail closed; the
            # old silent skip trained on master-only data (ZC-136).
            raise FileNotFoundError(f"tactics_dir not found: {self.tactics_dir}")
        if self.tactics_dir is not None and self.tactics_dir.is_dir():
            t_meta_path = self.tactics_dir / "metadata.json"
            if not t_meta_path.exists():
                t_meta_path = self.tactics_dir / "meta.json"
            t_is_syzygy = False
            if t_meta_path.exists():
                with open(t_meta_path, "r", encoding="utf-8") as f:
                    t_metadata: Dict[str, Any] = json.load(f)
                tactics_n, _ = _validate_meta(t_metadata)
                t_role = classify_role(t_metadata)
                if t_role is not None:
                    t_is_syzygy = (t_role == ROLE_SYZYGY)
                else:
                    t_kind = str(t_metadata.get("kind") or t_metadata.get("source") or "").lower()
                    t_is_syzygy = t_kind.startswith("endgame_syzygy") or t_kind.startswith("syzygy")
            else:
                t_planes_path = self.tactics_dir / "planes.bin"
                t_moves_path = self.tactics_dir / "moves.bin"
                if t_planes_path.exists() and t_moves_path.exists():
                    # Infer count from file sizes
                    plane_bytes = int(np.prod(PLANES_SHAPE)) * 4
                    t_bytes = t_planes_path.stat().st_size
                    tactics_n = max(t_bytes // plane_bytes, 0)
            if tactics_n > 0:
                t_plane_stride = int(np.prod(self.planes_shape) * 4)
                _check_st_size(
                    self.tactics_dir / "planes.bin",
                    tactics_n * t_plane_stride,
                    sample_stride=t_plane_stride,
                )
                _check_st_size(
                    self.tactics_dir / "moves.bin",
                    tactics_n * 2,
                    sample_stride=2,
                )
                _check_st_size(
                    self.tactics_dir / "plies.bin",
                    tactics_n * 2,
                    sample_stride=2,
                )
                t_planes_m = np.memmap(
                    self.tactics_dir / "planes.bin",
                    dtype=np.float32,
                    mode="r",
                    shape=(tactics_n, *self.planes_shape),
                )
                t_moves_m: Optional[np.memmap] = None
                t_plies_m: Optional[np.memmap] = None
                t_outcomes_m: Optional[np.memmap] = None
                t_targets_m: Optional[np.memmap] = None
                t_stm_m: Optional[np.memmap] = None
                try:
                    t_moves_m = np.memmap(
                        self.tactics_dir / "moves.bin", dtype=np.int16, mode="r", shape=(tactics_n,)
                    )
                    t_plies_m = np.memmap(
                        self.tactics_dir / "plies.bin", dtype=np.int16, mode="r", shape=(tactics_n,)
                    )
                    # Value targets: prefer an explicit stream; otherwise decode
                    # from the shard's own outcomes so mate-labelled rows keep
                    # their labels (SLQ-06) and 255 rows stay masked.
                    t_targets_path = self.tactics_dir / "value_targets.bin"
                    t_outcomes_path = self.tactics_dir / "outcomes.bin"
                    if t_outcomes_path.exists():
                        _check_st_size(t_outcomes_path, tactics_n * 1, sample_stride=1)
                        t_outcomes_m = np.memmap(
                            t_outcomes_path,
                            dtype=np.uint8,
                            mode="r",
                            shape=(tactics_n,),
                        )
                    if t_targets_path.exists():
                        _check_st_size(t_targets_path, tactics_n * 3 * 4, sample_stride=3 * 4)
                        t_targets_m = np.memmap(
                            t_targets_path, dtype=np.float32, mode="r", shape=(tactics_n, 3)
                        )
                        t_targets_arr = np.array(t_targets_m, dtype=np.float32)
                    elif t_outcomes_m is not None:
                        t_targets_arr = _outcome_to_value_target(
                            np.asarray(t_outcomes_m), t_is_syzygy
                        )
                    else:
                        t_targets_arr = np.zeros((tactics_n, 3), dtype=np.float32)

                    # Small arrays: concatenate in RAM (a few MB each).
                    moves_m = np.concatenate(
                        [np.asarray(moves_m), np.asarray(t_moves_m, dtype=np.int16)]
                    )
                    t_moves_raw = moves_m[master_n:]
                    plies_m = np.concatenate(
                        [np.asarray(plies_m), np.asarray(t_plies_m, dtype=np.int16)]
                    )
                    if plies_left_m is not None:
                        # Tactics shards carry no plies_left stream; use the -1
                        # "unknown" sentinel so moves_left_loss skips those rows.
                        plies_left_m = np.concatenate(
                            [
                                np.asarray(plies_left_m, dtype=np.int16),
                                np.full(tactics_n, -1, dtype=np.int16),
                            ]
                        )
                    # Stored plies pass through for tactics rows (SLQ-06): mate
                    # rows carry ply=10 from the builder and must not be reset to 0.
                    if targets_m is not None:
                        master_targets = np.asarray(targets_m, dtype=np.float32)
                    elif outcomes_m is not None:
                        master_targets = _outcome_to_value_target(
                            np.asarray(outcomes_m, dtype=np.uint8), self.is_syzygy
                        )
                    else:
                        master_targets = np.zeros((master_n, 3), dtype=np.float32)
                    targets_m = np.concatenate([master_targets, t_targets_arr])

                    master_outcomes = (
                        np.asarray(outcomes_m, dtype=np.uint8)
                        if outcomes_m is not None
                        else np.zeros(master_n, dtype=np.uint8)
                    )
                    t_outcomes_arr = (
                        np.asarray(t_outcomes_m, dtype=np.uint8)
                        if t_outcomes_m is not None
                        else np.full(tactics_n, OUTCOME_UNAVAILABLE, dtype=np.uint8)
                    )
                    outcomes_m = np.concatenate([master_outcomes, t_outcomes_arr])

                    t_stm_path = self.tactics_dir / "stm.bin"
                    if t_stm_path.exists():
                        _check_st_size(t_stm_path, tactics_n * 1, sample_stride=1)
                        if stm_arr is not None:
                            t_stm_m = np.memmap(
                                t_stm_path, dtype=np.uint8, mode="r", shape=(tactics_n,)
                            )
                            stm_arr = np.concatenate([stm_arr, np.asarray(t_stm_m, dtype=np.uint8)])
                    elif stm_arr is not None:
                        stm_arr = None
                finally:
                    for _mm in (t_moves_m, t_plies_m, t_outcomes_m, t_targets_m, t_stm_m):
                        if _mm is not None:
                            try:
                                _mm._mmap.close()  # type: ignore[attr-defined]
                            except (AttributeError, ValueError, OSError):
                                logger.debug("tactics memmap close failed", exc_info=True)

                t_masks_path = self.tactics_dir / "masks.bin"
                if t_masks_path.exists():
                    _check_st_size(
                        t_masks_path, tactics_n * MASK_PACKED_BYTES, sample_stride=MASK_PACKED_BYTES
                    )
                    t_masks_m = np.memmap(
                        t_masks_path,
                        dtype=np.uint8,
                        mode="r",
                        shape=(tactics_n, MASK_PACKED_BYTES),
                    )

                t_policy_targets_path = self.tactics_dir / "policy_targets.bin"
                if t_policy_targets_path.exists():
                    _check_st_size(
                        t_policy_targets_path,
                        tactics_n * NUM_ACTIONS * 4,
                        sample_stride=NUM_ACTIONS * 4,
                    )
                    t_policy_targets_m = np.memmap(
                        t_policy_targets_path,
                        dtype=np.float32,
                        mode="r",
                        shape=(tactics_n, NUM_ACTIONS),
                    )

                self.num_samples = master_n + tactics_n

        self.epoch_num_samples = self.num_samples
        self.sample_weights: Optional[torch.Tensor] = None
        # Build source-aware sampling weights if tactics_ratio is requested
        if tactics_ratio is not None:
            if not self.shuffle:
                raise ValueError(
                    "Weighted sampling via tactics_ratio requires shuffle=True; "
                    "cannot use weighted sampling on deterministic validation splits (shuffle=False)"
                )
            if not (0.0 <= tactics_ratio <= 1.0):
                raise ValueError(f"tactics_ratio must be between 0.0 and 1.0, got {tactics_ratio}")
            if tactics_n > 0:
                # Concatenated tactics from tactics_dir
                tactics_mask = np.zeros(self.num_samples, dtype=bool)
                tactics_mask[master_n:] = True
            elif self.is_tactical:
                # Entire dataset is declared tactical
                tactics_mask = np.ones(self.num_samples, dtype=bool)
            elif outcomes_m is not None:
                # Combined or master outcomes: check unavailable sentinel
                outcomes_arr = np.asarray(outcomes_m, dtype=np.uint8)
                tactics_mask = outcomes_arr == OUTCOME_UNAVAILABLE
            else:
                # No outcomes file and no tactics concatenated; relying on ply==0
                # without explicit confirmation is unsafe (opening positions are at ply 0).
                raise ValueError(
                    f"Cannot infer tactical mask in {self.data_dir}: outcomes.bin is missing. "
                    f"Relying on ply==0 as a tactics proxy is unsafe without explicit outcomes."
                )
            n_tactics = int(tactics_mask.sum())
            n_master = self.num_samples - n_tactics
            if n_master > 0:
                self.epoch_num_samples = n_master

            if tactics_ratio > 0.0 and n_tactics == 0:
                raise ValueError(
                    f"Requested tactics_ratio={tactics_ratio}, but no tactical samples found in {self.data_dir}"
                )
            if tactics_ratio == 0.0:
                if n_master == 0:
                    raise ValueError("Cannot sample tactics_ratio=0.0 with empty master dataset")
                w_np = np.where(tactics_mask, 0.0, 1.0 / n_master).astype(np.float32)
                self.sample_weights = torch.from_numpy(w_np).to(self.device)
            elif tactics_ratio == 1.0:
                if n_tactics == 0:
                    raise ValueError("Cannot sample tactics_ratio=1.0 with empty tactical dataset")
                w_np = np.where(tactics_mask, 1.0 / n_tactics, 0.0).astype(np.float32)
                self.sample_weights = torch.from_numpy(w_np).to(self.device)
            else:
                if n_master > 0 and n_tactics > 0:
                    w_tactics = tactics_ratio / n_tactics
                    w_master = (1.0 - tactics_ratio) / n_master
                    w_np = np.where(tactics_mask, w_tactics, w_master).astype(np.float32)
                    self.sample_weights = torch.from_numpy(w_np).to(self.device)

        # Segment layout for the (possibly combined) dataset. Planes and masks
        # are read segment-aware so no full-size copy is ever materialized in
        # host RAM (audit SLQ-12). A combined dataset carries a mask stream
        # only when BOTH sources have one — a partial stream would silently
        # change loss semantics for the uncovered rows.
        if t_planes_m is not None:
            planes_segments = [
                (planes_m, 0, master_n),
                (t_planes_m, master_n, master_n + tactics_n),
            ]
            if masks_m is not None and t_masks_m is not None:
                mask_segments = [
                    (masks_m, 0, master_n),
                    (t_masks_m, master_n, master_n + tactics_n),
                ]
            else:
                if masks_m is not None or t_masks_m is not None:
                    print(
                        "[GpuResidentDataLoader] WARNING: legal masks dropped for the combined "
                        f"dataset — masks.bin exists on only one of the two sources "
                        f"({self.data_dir} vs {self.tactics_dir}). Batches will carry no "
                        "legal_mask (full-vocabulary smoothing fallback in the loss)."
                    )
                mask_segments = None
        else:
            planes_segments = [(planes_m, 0, self.num_samples)]
            mask_segments = [(masks_m, 0, self.num_samples)] if masks_m is not None else None
        self.has_masks = mask_segments is not None

        if policy_targets_m is not None or t_policy_targets_m is not None:
            if t_planes_m is not None:
                policy_segments: Optional[list[tuple[Optional[np.memmap], np.ndarray, int, int]]] = [
                    (policy_targets_m, master_moves_m, 0, master_n),
                    (t_policy_targets_m, t_moves_raw, master_n, master_n + tactics_n),
                ]
            else:
                policy_segments = [(policy_targets_m, master_moves_m, 0, self.num_samples)]
        else:
            policy_segments = None
        self.has_policy_targets = policy_segments is not None

        def _read_segments(segments, start: int, end: int) -> np.ndarray:
            """Concatenated rows [start, end) across (array, global_begin, global_end) segments."""
            pieces = []
            for arr, seg_begin, seg_end in segments:
                lo = max(start, seg_begin)
                hi = min(end, seg_end)
                if lo < hi:
                    pieces.append(np.asarray(arr[lo - seg_begin : hi - seg_begin]))
            if not pieces:
                raise RuntimeError(f"no segment covers rows [{start}, {end})")
            return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

        def _read_policy_segments(segments, start: int, end: int) -> np.ndarray:
            """Read policy_targets across segments, synthesizing one-hot from moves if absent."""
            pieces = []
            for arr, mv_arr, seg_begin, seg_end in segments:
                lo = max(start, seg_begin)
                hi = min(end, seg_end)
                if lo < hi:
                    if arr is not None:
                        pieces.append(np.asarray(arr[lo - seg_begin : hi - seg_begin], dtype=np.float32))
                    else:
                        sub_moves = np.asarray(mv_arr[lo - seg_begin : hi - seg_begin], dtype=np.int64)
                        oh = np.zeros((hi - lo, NUM_ACTIONS), dtype=np.float32)
                        valid = (sub_moves >= 0) & (sub_moves < NUM_ACTIONS)
                        rows = np.nonzero(valid)[0]
                        oh[rows, sub_moves[valid]] = 1.0
                        pieces.append(oh)
            if not pieces:
                raise RuntimeError(f"no policy segment covers rows [{start}, {end})")
            return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

        # Calculate bytes per sample
        self.has_plies_left = plies_left_m is not None
        elem_size = torch.tensor([], dtype=self.storage_dtype).element_size()
        bytes_per_sample = (
            int(np.prod(self.planes_shape)) * elem_size
            + 8  # moves (long)
            + 3 * elem_size  # targets
            + 8  # plies (long)
            + (8 if self.has_plies_left else 0)  # plies_left (long, ADP-13)
            + (MASK_PACKED_BYTES if mask_segments is not None else 0)  # packed legal masks
            + (NUM_ACTIONS * elem_size if self.has_policy_targets else 0)  # policy targets
        )

        # Determine how many samples fit in GPU VRAM
        if self.device.type == "cuda":
            if max_gpu_memory_gb is not None:
                budget_bytes = int(max_gpu_memory_gb * 1e9)
            else:
                dev_idx = (
                    self.device.index
                    if self.device.index is not None
                    else torch.cuda.current_device()
                )
                free_bytes, total_bytes = torch.cuda.mem_get_info(dev_idx)
                # Adaptive headroom calculation (audit ZC-061):
                # Require at least max(4.0, 2.5 * model_vram_requirement) GB of free VRAM headroom
                # to account for PyTorch context overhead (~1GB) and backward pass activation buffers (~3GB).
                model_req = (
                    model_vram_requirement if model_vram_requirement is not None else 1.0
                )
                min_headroom_gb = max(4.0, 2.5 * model_req)
                min_headroom_bytes = int(min_headroom_gb * 1e9)

                env_headroom = os.environ.get("ZEROPAWN_HEADROOM_MB")
                if env_headroom is not None:
                    try:
                        headroom_bytes = int(float(env_headroom) * 1e6)
                    except ValueError:
                        headroom_bytes = min_headroom_bytes
                else:
                    headroom_bytes = min_headroom_bytes

                if free_bytes <= headroom_bytes:
                    budget_bytes = 0
                    logger.info(
                        "Insufficient free VRAM headroom (free: %.2f GB, required: %.2f GB). "
                        "GPU residency disabled; all samples will reside in host RAM.",
                        free_bytes / 1e9,
                        headroom_bytes / 1e9,
                    )
                else:
                    budget_bytes = free_bytes - headroom_bytes
            self.gpu_capacity = (
                min(self.num_samples, budget_bytes // bytes_per_sample) if budget_bytes > 0 else 0
            )
        else:
            # On CPU device, all tensors reside in host memory
            self.gpu_capacity = 0

        self.spillover_count = self.num_samples - self.gpu_capacity

        # Allocate GPU tensors
        if self.gpu_capacity > 0:
            self.gpu_planes = torch.empty(
                (self.gpu_capacity, *self.planes_shape),
                dtype=self.storage_dtype,
                device=self.device,
                memory_format=torch.channels_last,
            )
            self.gpu_moves = torch.empty((self.gpu_capacity,), dtype=torch.long, device=self.device)
            self.gpu_targets = torch.empty(
                (self.gpu_capacity, 3), dtype=self.storage_dtype, device=self.device
            )
            self.gpu_plies = torch.empty((self.gpu_capacity,), dtype=torch.long, device=self.device)
            self.gpu_plies_left = (
                torch.empty((self.gpu_capacity,), dtype=torch.long, device=self.device)
                if self.has_plies_left
                else None
            )
            self.gpu_masks = (
                torch.empty(
                    (self.gpu_capacity, MASK_PACKED_BYTES), dtype=torch.uint8, device=self.device
                )
                if mask_segments is not None
                else None
            )
            self.gpu_policy_targets = (
                torch.empty(
                    (self.gpu_capacity, NUM_ACTIONS), dtype=self.storage_dtype, device=self.device
                )
                if self.has_policy_targets
                else None
            )
        else:
            self.gpu_planes = None
            self.gpu_moves = None
            self.gpu_targets = None
            self.gpu_plies = None
            self.gpu_plies_left = None
            self.gpu_masks = None
            self.gpu_policy_targets = None

        # Allocate pinned host RAM tensors for spillover (or full dataset if on CPU)
        if self.spillover_count > 0:
            pin = self.device.type == "cuda"
            self.ram_planes = torch.empty(
                (self.spillover_count, *self.planes_shape),
                dtype=self.storage_dtype,
                pin_memory=pin,
                memory_format=torch.channels_last,
            )
            self.ram_moves = torch.empty((self.spillover_count,), dtype=torch.long, pin_memory=pin)
            self.ram_targets = torch.empty(
                (self.spillover_count, 3), dtype=self.storage_dtype, pin_memory=pin
            )
            self.ram_plies = torch.empty((self.spillover_count,), dtype=torch.long, pin_memory=pin)
            self.ram_plies_left = (
                torch.empty((self.spillover_count,), dtype=torch.long, pin_memory=pin)
                if self.has_plies_left
                else None
            )
            self.ram_masks = (
                torch.empty(
                    (self.spillover_count, MASK_PACKED_BYTES), dtype=torch.uint8, pin_memory=pin
                )
                if mask_segments is not None
                else None
            )
            self.ram_policy_targets = (
                torch.empty(
                    (self.spillover_count, NUM_ACTIONS), dtype=self.storage_dtype, pin_memory=pin
                )
                if self.has_policy_targets
                else None
            )
        else:
            self.ram_planes = None
            self.ram_moves = None
            self.ram_targets = None
            self.ram_plies = None
            self.ram_plies_left = None
            self.ram_masks = None
            self.ram_policy_targets = None

        # Populate tensors from the source arrays in streaming chunks (single
        # copy). Planes and masks read segment-aware (master rows, then tactics
        # rows) so neither multi-GB array is ever fully materialized in RAM.
        for start in range(0, self.num_samples, chunk_size):
            end = min(start + chunk_size, self.num_samples)
            p_chunk = torch.from_numpy(
                np.array(_read_segments(planes_segments, start, end), dtype=np.float32)
            )
            m_chunk = torch.from_numpy(np.array(moves_m[start:end], dtype=np.int64))
            pl_chunk = torch.from_numpy(np.array(plies_m[start:end], dtype=np.int64))
            plleft_chunk = (
                torch.from_numpy(np.array(plies_left_m[start:end], dtype=np.int64))
                if plies_left_m is not None
                else None
            )
            mk_chunk = (
                torch.from_numpy(np.array(_read_segments(mask_segments, start, end)))
                if mask_segments is not None
                else None
            )
            pt_chunk = (
                torch.from_numpy(_read_policy_segments(policy_segments, start, end))
                if policy_segments is not None
                else None
            )

            if targets_m is not None:
                t_np = np.array(targets_m[start:end], dtype=np.float32)
                if outcomes_m is not None:
                    out_chunk = np.asarray(outcomes_m[start:end], dtype=np.uint8)
                    unavail_mask = out_chunk == OUTCOME_UNAVAILABLE
                    if unavail_mask.any():
                        t_np[unavail_mask] = 0.0
                t_chunk = torch.from_numpy(t_np)
            else:
                out_chunk = np.array(outcomes_m[start:end], dtype=np.uint8)
                # Single mapping source of truth (3-class master vs 5-class
                # syzygy), mirroring BinaryChessDataset.__getitem__.
                t_chunk = torch.from_numpy(_outcome_to_value_target(out_chunk, self.is_syzygy))

            # Fill GPU portion
            if start < self.gpu_capacity:
                gpu_start = start
                gpu_end = min(end, self.gpu_capacity)
                chunk_slice_end = gpu_end - gpu_start

                self.gpu_planes[gpu_start:gpu_end].copy_(p_chunk[:chunk_slice_end])
                self.gpu_moves[gpu_start:gpu_end].copy_(m_chunk[:chunk_slice_end])
                self.gpu_targets[gpu_start:gpu_end].copy_(t_chunk[:chunk_slice_end])
                self.gpu_plies[gpu_start:gpu_end].copy_(pl_chunk[:chunk_slice_end])
                if plleft_chunk is not None:
                    self.gpu_plies_left[gpu_start:gpu_end].copy_(plleft_chunk[:chunk_slice_end])
                if mk_chunk is not None:
                    self.gpu_masks[gpu_start:gpu_end].copy_(mk_chunk[:chunk_slice_end])
                if pt_chunk is not None:
                    self.gpu_policy_targets[gpu_start:gpu_end].copy_(pt_chunk[:chunk_slice_end])

                # Remainder goes to RAM
                if end > self.gpu_capacity:
                    ram_start = 0
                    ram_end = end - self.gpu_capacity
                    rem_slice = slice(chunk_slice_end, end - start)
                    self.ram_planes[ram_start:ram_end].copy_(p_chunk[rem_slice])
                    self.ram_moves[ram_start:ram_end].copy_(m_chunk[rem_slice])
                    self.ram_targets[ram_start:ram_end].copy_(t_chunk[rem_slice])
                    self.ram_plies[ram_start:ram_end].copy_(pl_chunk[rem_slice])
                    if plleft_chunk is not None:
                        self.ram_plies_left[ram_start:ram_end].copy_(plleft_chunk[rem_slice])
                    if mk_chunk is not None:
                        self.ram_masks[ram_start:ram_end].copy_(mk_chunk[rem_slice])
                    if pt_chunk is not None:
                        self.ram_policy_targets[ram_start:ram_end].copy_(pt_chunk[rem_slice])
            else:
                # All in RAM
                ram_start = start - self.gpu_capacity
                ram_end = end - self.gpu_capacity
                self.ram_planes[ram_start:ram_end].copy_(p_chunk)
                self.ram_moves[ram_start:ram_end].copy_(m_chunk)
                self.ram_targets[ram_start:ram_end].copy_(t_chunk)
                self.ram_plies[ram_start:ram_end].copy_(pl_chunk)
                if plleft_chunk is not None:
                    self.ram_plies_left[ram_start:ram_end].copy_(plleft_chunk)
                if mk_chunk is not None:
                    self.ram_masks[ram_start:ram_end].copy_(mk_chunk)
                if pt_chunk is not None:
                    self.ram_policy_targets[ram_start:ram_end].copy_(pt_chunk)

        # Explicitly release disk memmaps (close file handles). Planes/masks
        # have been fully copied into the GPU/RAM buffers; segment references
        # (including the tactics shards, which are not tracked in _memmaps)
        # are dropped so every mapping can be released.
        for mm in self._memmaps:
            try:
                mm._mmap.close()  # type: ignore[attr-defined]
            except (AttributeError, ValueError, OSError):
                logger.debug("memmap close failed", exc_info=True)
        self._memmaps.clear()
        del planes_m, moves_m, plies_m, plies_left_m
        if t_planes_m is not None:
            try:
                t_planes_m._mmap.close()  # type: ignore[attr-defined]
            except (AttributeError, ValueError, OSError):
                logger.debug("tactics planes memmap close failed", exc_info=True)
        if t_masks_m is not None:
            try:
                t_masks_m._mmap.close()  # type: ignore[attr-defined]
            except (AttributeError, ValueError, OSError):
                logger.debug("tactics masks memmap close failed", exc_info=True)
        if t_policy_targets_m is not None:
            try:
                t_policy_targets_m._mmap.close()  # type: ignore[attr-defined]
            except (AttributeError, ValueError, OSError):
                logger.debug("tactics policy_targets memmap close failed", exc_info=True)
        planes_segments = None
        mask_segments = None
        policy_segments = None

        self.has_stm = stm_arr is not None
        if stm_arr is not None:
            stm_t = torch.from_numpy(stm_arr)
            self.stm_tensor: Optional[torch.Tensor] = (
                stm_t.to(self.device) if self.spillover_count == 0 else stm_t
            )
        else:
            self.stm_tensor = None

        gpu_mb = (self.gpu_capacity * bytes_per_sample) / (1024 * 1024)
        ram_mb = (self.spillover_count * bytes_per_sample) / (1024 * 1024)
        print(
            f"[GpuResidentDataLoader] Loaded {self.num_samples:,} samples: "
            f"{self.gpu_capacity:,} in GPU VRAM ({gpu_mb:.1f} MB), "
            f"{self.spillover_count:,} in RAM ({ram_mb:.1f} MB). "
            f"legal masks: {'yes' if self.has_masks else 'NO (schema-1 dataset)'}"
        )

    def __len__(self) -> int:
        if self.drop_last:
            return self.epoch_num_samples // self.batch_size
        return (self.epoch_num_samples + self.batch_size - 1) // self.batch_size

    def close(self) -> None:
        for mm in getattr(self, "_memmaps", []):
            try:
                mm._mmap.close()  # type: ignore[attr-defined]
            except (AttributeError, ValueError, OSError):
                logger.debug("memmap close failed", exc_info=True)
        self._memmaps.clear()
        self.gpu_planes = None
        self.gpu_moves = None
        self.gpu_targets = None
        self.gpu_plies = None
        self.gpu_plies_left = None
        self.gpu_masks = None
        self.gpu_policy_targets = None
        self.ram_planes = None
        self.ram_moves = None
        self.ram_targets = None
        self.ram_plies = None
        self.ram_plies_left = None
        self.ram_masks = None
        self.ram_policy_targets = None
        self.sample_weights = None
        if hasattr(self, "device") and getattr(self.device, "type", None) == "cuda":
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __enter__(self) -> GpuResidentDataLoader:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def set_epoch(self, epoch: int) -> None:
        """Align the seeded sampling stream with the training epoch (SA5-03).

        Batch order for epoch ``e`` is derived from ``seed + e``; the trainer
        calls this at the top of every epoch so an interrupted-then-resumed
        run reconstructs the same order from the checkpointed epoch counter.
        A no-op for the permutation itself when ``seed`` is None.
        """
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        current_epoch = self._epoch
        # Advance internal counter so multi-epoch loops without explicit set_epoch do not repeat permutations
        self._epoch += 1

        if not self.shuffle:
            if self.sample_weights is not None:
                raise ValueError(
                    "Weighted sampling requires shuffle=True; reject weighted sampling on deterministic validation splits"
                )
            perm = torch.arange(self.num_samples, device=self.device)
        elif self.sample_weights is not None:
            if self.seed is not None:
                gen = torch.Generator()
                gen.manual_seed(int(self.seed) + int(current_epoch))
                weights_cpu = self.sample_weights.detach().to("cpu")
                perm = torch.multinomial(
                    weights_cpu, num_samples=self.epoch_num_samples, replacement=True, generator=gen
                ).to(self.device)
            else:
                perm = torch.multinomial(
                    self.sample_weights, num_samples=self.epoch_num_samples, replacement=True
                )
        else:
            if self.seed is None:
                perm = torch.randperm(self.num_samples, device=self.device)
            else:
                # SA5-03: explicit CPU generator — the permutation is
                # reproducible across identical runs and does not depend on
                # whichever consumer touched the global torch (or CUDA) RNG
                # last. CPU-side generation then a device transfer keeps the
                # order identical between CUDA and CPU runs of the same seed.
                gen = torch.Generator()
                gen.manual_seed(int(self.seed) + int(current_epoch))
                perm = torch.randperm(self.num_samples, generator=gen).to(self.device)

        limit = (
            (self.epoch_num_samples // self.batch_size) * self.batch_size
            if self.drop_last
            else self.epoch_num_samples
        )

        # Reusable mixed-tier staging buffers (avoid per-batch allocation).
        _buf: Dict[str, Optional[torch.Tensor]] = {
            "planes": None,
            "moves": None,
            "targets": None,
            "plies": None,
            "masks": None,
            "policy_targets": None,
        }

        def _staging(curr_bs: int) -> tuple[torch.Tensor, ...]:
            bp = _buf["planes"]
            if bp is None or bp.shape[0] < curr_bs:
                bp = torch.empty(
                    (self.batch_size, *self.planes_shape),
                    dtype=self.storage_dtype,
                    device=self.device,
                    memory_format=torch.channels_last,
                )
                bm = torch.empty((self.batch_size,), dtype=torch.long, device=self.device)
                bt = torch.empty((self.batch_size, 3), dtype=self.storage_dtype, device=self.device)
                bl = torch.empty((self.batch_size,), dtype=torch.long, device=self.device)
                bpl = (
                    torch.empty((self.batch_size,), dtype=torch.long, device=self.device)
                    if self.has_plies_left
                    else None
                )
                bmk = (
                    torch.empty(
                        (self.batch_size, MASK_PACKED_BYTES), dtype=torch.uint8, device=self.device
                    )
                    if self.has_masks
                    else None
                )
                bpt = (
                    torch.empty(
                        (self.batch_size, NUM_ACTIONS), dtype=self.storage_dtype, device=self.device
                    )
                    if self.has_policy_targets
                    else None
                )
                _buf.update(
                    {
                        "planes": bp,
                        "moves": bm,
                        "targets": bt,
                        "plies": bl,
                        "plies_left": bpl,
                        "masks": bmk,
                        "policy_targets": bpt,
                    }
                )
            assert (
                _buf["moves"] is not None
                and _buf["targets"] is not None
                and _buf["plies"] is not None
            )
            # Return CLONED slices to prevent staging-buffer aliasing across batches.
            return (
                bp[:curr_bs].clone(),
                _buf["moves"][:curr_bs].clone(),
                _buf["targets"][:curr_bs].clone(),
                _buf["plies"][:curr_bs].clone(),
                _buf["masks"][:curr_bs].clone() if _buf["masks"] is not None else None,
                _buf["policy_targets"][:curr_bs].clone()
                if _buf["policy_targets"] is not None
                else None,
                _buf["plies_left"][:curr_bs].clone() if _buf["plies_left"] is not None else None,
            )

        for start in range(0, limit, self.batch_size):
            end = min(start + self.batch_size, self.epoch_num_samples)
            if self.drop_last and (end - start < self.batch_size):
                break
            idx = perm[start:end]

            if self.spillover_count == 0:
                # 100% GPU VRAM resident: instantaneous tensor slice
                batch = {
                    "planes": self.gpu_planes[idx],
                    "move": self.gpu_moves[idx],
                    "value_target": self.gpu_targets[idx],
                    "ply": self.gpu_plies[idx],
                }
                if self.gpu_plies_left is not None:
                    batch["plies_left"] = self.gpu_plies_left[idx]
                if self.has_masks:
                    batch["legal_mask"] = decode_packed_masks(self.gpu_masks[idx])
                if self.has_policy_targets:
                    batch["policy_target"] = self.gpu_policy_targets[idx]
                if self.has_stm and self.stm_tensor is not None:
                    batch["stm"] = self.stm_tensor[idx]
                yield batch
            elif self.gpu_capacity == 0:
                # 100% Host RAM resident
                idx_cpu = idx.cpu()
                batch = {
                    "planes": self.ram_planes[idx_cpu].to(
                        self.device, memory_format=torch.channels_last, non_blocking=True
                    ),
                    "move": self.ram_moves[idx_cpu].to(self.device, non_blocking=True),
                    "value_target": self.ram_targets[idx_cpu].to(self.device, non_blocking=True),
                    "ply": self.ram_plies[idx_cpu].to(self.device, non_blocking=True),
                }
                if self.ram_plies_left is not None:
                    batch["plies_left"] = self.ram_plies_left[idx_cpu].to(
                        self.device, non_blocking=True
                    )
                if self.has_masks:
                    batch["legal_mask"] = decode_packed_masks(
                        self.ram_masks[idx_cpu].to(self.device, non_blocking=True)
                    )
                if self.has_policy_targets:
                    batch["policy_target"] = self.ram_policy_targets[idx_cpu].to(
                        self.device, non_blocking=True
                    )
                if self.has_stm and self.stm_tensor is not None:
                    batch["stm"] = self.stm_tensor[idx_cpu].to(self.device, non_blocking=True)
                yield batch
            else:
                # Tiered storage: blend GPU VRAM + host RAM spillover
                mask_gpu = idx < self.gpu_capacity
                if mask_gpu.all():
                    batch = {
                        "planes": self.gpu_planes[idx],
                        "move": self.gpu_moves[idx],
                        "value_target": self.gpu_targets[idx],
                        "ply": self.gpu_plies[idx],
                    }
                    if self.gpu_plies_left is not None:
                        batch["plies_left"] = self.gpu_plies_left[idx]
                    if self.has_masks:
                        batch["legal_mask"] = decode_packed_masks(self.gpu_masks[idx])
                    if self.has_policy_targets:
                        batch["policy_target"] = self.gpu_policy_targets[idx]
                    if self.has_stm and self.stm_tensor is not None:
                        batch["stm"] = self.stm_tensor[idx.cpu()].to(
                            self.device, non_blocking=True
                        )
                    yield batch
                elif (~mask_gpu).all():
                    idx_ram = (idx - self.gpu_capacity).cpu()
                    batch = {
                        "planes": self.ram_planes[idx_ram].to(
                            self.device, memory_format=torch.channels_last, non_blocking=True
                        ),
                        "move": self.ram_moves[idx_ram].to(self.device, non_blocking=True),
                        "value_target": self.ram_targets[idx_ram].to(
                            self.device, non_blocking=True
                        ),
                        "ply": self.ram_plies[idx_ram].to(self.device, non_blocking=True),
                    }
                    if self.ram_plies_left is not None:
                        batch["plies_left"] = self.ram_plies_left[idx_ram].to(
                            self.device, non_blocking=True
                        )
                    if self.has_masks:
                        batch["legal_mask"] = decode_packed_masks(
                            self.ram_masks[idx_ram].to(self.device, non_blocking=True)
                        )
                    if self.has_policy_targets:
                        batch["policy_target"] = self.ram_policy_targets[idx_ram].to(
                            self.device, non_blocking=True
                        )
                    if self.has_stm and self.stm_tensor is not None:
                        batch["stm"] = self.stm_tensor[idx_ram + self.gpu_capacity].to(
                            self.device, non_blocking=True
                        )
                    yield batch
                else:
                    curr_bs = end - start
                    (
                        b_planes,
                        b_moves,
                        b_targets,
                        b_plies,
                        b_masks,
                        b_policy_targets,
                        b_plies_left,
                    ) = _staging(curr_bs)

                    idx_gpu = idx[mask_gpu]
                    idx_ram = (idx[~mask_gpu] - self.gpu_capacity).cpu()

                    b_planes[mask_gpu] = self.gpu_planes[idx_gpu]
                    b_planes[~mask_gpu] = self.ram_planes[idx_ram].to(
                        self.device, non_blocking=True
                    )

                    b_moves[mask_gpu] = self.gpu_moves[idx_gpu]
                    b_moves[~mask_gpu] = self.ram_moves[idx_ram].to(self.device, non_blocking=True)

                    b_targets[mask_gpu] = self.gpu_targets[idx_gpu]
                    b_targets[~mask_gpu] = self.ram_targets[idx_ram].to(
                        self.device, non_blocking=True
                    )

                    b_plies[mask_gpu] = self.gpu_plies[idx_gpu]
                    b_plies[~mask_gpu] = self.ram_plies[idx_ram].to(self.device, non_blocking=True)

                    if b_plies_left is not None:
                        b_plies_left[mask_gpu] = self.gpu_plies_left[idx_gpu]
                        b_plies_left[~mask_gpu] = self.ram_plies_left[idx_ram].to(
                            self.device, non_blocking=True
                        )

                    batch = {
                        "planes": b_planes,
                        "move": b_moves,
                        "value_target": b_targets,
                        "ply": b_plies,
                    }
                    if b_plies_left is not None:
                        batch["plies_left"] = b_plies_left
                    if self.has_masks and b_masks is not None:
                        b_masks[mask_gpu] = self.gpu_masks[idx_gpu]
                        b_masks[~mask_gpu] = self.ram_masks[idx_ram].to(
                            self.device, non_blocking=True
                        )
                        batch["legal_mask"] = decode_packed_masks(b_masks)
                    if self.has_policy_targets and b_policy_targets is not None:
                        b_policy_targets[mask_gpu] = self.gpu_policy_targets[idx_gpu]
                        b_policy_targets[~mask_gpu] = self.ram_policy_targets[idx_ram].to(
                            self.device, non_blocking=True
                        )
                        batch["policy_target"] = b_policy_targets
                    if self.has_stm and self.stm_tensor is not None:
                        batch["stm"] = self.stm_tensor[idx.cpu()].to(
                            self.device, non_blocking=True
                        )
                    yield batch
