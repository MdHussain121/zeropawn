"""Build Supervised Opening Training Dataset from Curated Opening Corpus.

Converts verified opening positions and qualified candidate moves into
canonical binary memory-mapped datasets (planes.bin, moves.bin, outcomes.bin,
value_targets.bin, metadata.json) compatible with BinaryChessDataset.

Supports:
- Single-move representation (frequency/score-weighted sampling across accepted moves)
- Multiple-move distribution targets (policy_targets.bin)
- Clean train/validation splits by opening family (ECO prefix) or hash, preventing data leakage.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import random
from typing import Any, Dict, List, Union

import numpy as np

import python  # noqa: F401  (ensures zeropawn_cpp + DLL paths)
import zeropawn_cpp
from python.data.opening_corpus import OpeningCorpus
import python.data.fen_utils  # noqa: F401
from python.data.build_dataset import hash_game_id
from python.data.dataset_contract import OUTCOME_UNAVAILABLE
from python.constants import NUM_ACTIONS, NUM_PLANES, BOARD_SIZE

logger = logging.getLogger(__name__)


def build_opening_dataset(
    corpus: OpeningCorpus,
    output_dir: Union[str, Path],
    val_ratio: float = 0.02,
    test_ratio: float = 0.01,
    include_all_qualified: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Export opening corpus into binary train, val, and test datasets."""
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(
            f"Invalid split ratios val_ratio={val_ratio}, test_ratio={test_ratio}; "
            "must be >= 0.0 and sum to < 1.0"
        )

    output_dir = Path(output_dir)
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    test_dir = output_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(seed)

    # Collect qualified position samples grouped by opening line (ECO code / line key)
    samples_by_group: Dict[str, List[Dict[str, Any]]] = {}
    train_samples: List[Dict[str, Any]] = []
    val_samples: List[Dict[str, Any]] = []
    test_samples: List[Dict[str, Any]] = []
    skipped_encode = 0

    corpus.update_qualification_status()

    for key, pos in corpus.positions.items():
        # Get qualified moves
        qual_moves = []
        for uci, ev in pos.moves.items():
            # Qualification must gate lookup: include all qualified moves,
            # or include everything when the flag is False.
            if include_all_qualified and ev.qualification not in ("frequency", "stockfish", "both"):
                continue
            qual_moves.append(ev)

        if not qual_moves:
            continue

        # Encode board planes
        try:
            cpp_game = zeropawn_cpp.ChessGame(pos.fen)
            planes = zeropawn_cpp.encode_state(cpp_game)
        except Exception as exc:
            skipped_encode += 1
            logger.warning("Skipping opening position %s due to C++ encode error: %s", pos.fen, exc)
            continue

        # Build policy distribution across qualified moves
        weights = []
        indices = []
        for ev in qual_moves:
            try:
                idx = zeropawn_cpp.move_to_index(cpp_game, ev.uci)
                if 0 <= idx < NUM_ACTIONS:
                    indices.append(idx)
                    # Weight by frequency (at least 1)
                    w = max(1.0, float(ev.frequency))
                    if ev.stockfish_cp is not None and ev.stockfish_cp > 0:
                        w *= 1.0 + ev.stockfish_cp / 100.0
                    weights.append(w)
            except Exception:
                pass

        if not indices:
            continue

        tot_w = sum(weights)
        probs = [w / tot_w for w in weights]

        # For single-move dataset compatibility: sample primary move
        chosen_idx = rng.choice(indices, p=probs)

        # Policy distribution (4672,)
        policy_dist = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for idx, p in zip(indices, probs):
            policy_dist[idx] = p

        # Positions beyond ply 10 must not be assigned arbitrary synthetic draw
        # targets (ZC-062). Synthetic uncompleted positions mask value loss
        # (outcome=OUTCOME_UNAVAILABLE, value_target=[0,0,0]) to prevent
        # teaching the model that deep opening play guarantees a draw.
        if pos.ply >= 10:
            outcome = OUTCOME_UNAVAILABLE
            value_target = np.zeros(3, dtype=np.float32)
        else:
            outcome = 1  # Draw
            value_target = np.array([0.30, 0.40, 0.30], dtype=np.float32)

        # Group by opening ECO code / opening line to prevent data leakage between splits (ZC-074)
        line_key = pos.eco or pos.opening_name
        if not line_key:
            game_ids = set()
            for ev in pos.moves.values():
                game_ids.update(ev.distinct_game_ids)
            if game_ids:
                line_key = f"game_{sorted(game_ids)[0]}"
            else:
                line_key = key

        sample = {
            "fen": pos.fen,
            "planes": planes,
            "move_idx": int(chosen_idx),
            "outcome": outcome,
            "value_target": value_target,
            "policy_dist": policy_dist,
            "ply": pos.ply,
            "eco": pos.eco or "A00",
            "side_to_move": pos.side_to_move,
            "gid": hash_game_id(f"opening_{line_key}"),
        }
        samples_by_group.setdefault(line_key, []).append(sample)

    # Partition groups across train, val, and test splits by opening line
    sorted_line_keys = sorted(samples_by_group.keys())
    if len(sorted_line_keys) <= 1:
        single_samples = [s for group in samples_by_group.values() for s in group]
        num_val = (
            max(1, int(len(single_samples) * val_ratio))
            if val_ratio > 0.0 and len(single_samples) > 1
            else 0
        )
        remaining = len(single_samples) - num_val
        num_test = (
            max(1, int(len(single_samples) * test_ratio))
            if test_ratio > 0.0 and remaining > 1
            else 0
        )
        perm_rng = random.Random(seed)
        shuffled = list(single_samples)
        perm_rng.shuffle(shuffled)
        val_samples = shuffled[:num_val]
        test_samples = shuffled[num_val : num_val + num_test]
        train_samples = shuffled[num_val + num_test :]
    else:
        val_pct = int(round(val_ratio * 100))
        test_pct = int(round(test_ratio * 100))
        for lk in sorted_line_keys:
            group_samples = samples_by_group[lk]
            h = int(hashlib.sha256(f"{lk}:{seed}".encode("utf-8")).hexdigest()[:8], 16)
            bucket = h % 100
            if bucket < val_pct:
                val_samples.extend(group_samples)
            elif bucket < val_pct + test_pct:
                test_samples.extend(group_samples)
            else:
                train_samples.extend(group_samples)

        if not train_samples and (val_samples or test_samples):
            sorted_groups = sorted(
                sorted_line_keys, key=lambda k: len(samples_by_group[k]), reverse=True
            )
            transfer_key = sorted_groups[0]
            transfer_samples = samples_by_group[transfer_key]
            train_samples.extend(transfer_samples)
            transfer_set = {id(s) for s in transfer_samples}
            val_samples = [s for s in val_samples if id(s) not in transfer_set]
            test_samples = [s for s in test_samples if id(s) not in transfer_set]

    # Cross-split position deduplication (ZC-135): train > val > test precedence
    seen_states: set[bytes] = set()
    dedup_train: List[Dict[str, Any]] = []
    for s in train_samples:
        key = s["planes"].tobytes()
        if key not in seen_states:
            seen_states.add(key)
            dedup_train.append(s)
    train_samples = dedup_train

    dedup_val: List[Dict[str, Any]] = []
    for s in val_samples:
        key = s["planes"].tobytes()
        if key not in seen_states:
            seen_states.add(key)
            dedup_val.append(s)
    val_samples = dedup_val

    dedup_test: List[Dict[str, Any]] = []
    for s in test_samples:
        key = s["planes"].tobytes()
        if key not in seen_states:
            seen_states.add(key)
            dedup_test.append(s)
    test_samples = dedup_test

    if not train_samples:
        raise RuntimeError("No qualified opening samples found to build dataset.")

    _write_dataset_split(train_dir, train_samples, "train")
    _write_dataset_split(val_dir, val_samples, "val")
    if test_samples:
        test_dir.mkdir(parents=True, exist_ok=True)
        _write_dataset_split(test_dir, test_samples, "test")

    # ZC-183: Opening dataset builder emits BuildRecord provenance
    from python.data.dataset_contract import BuildRecord, detect_git_commit, sha256_file

    split_dirs_to_record = [("train", train_dir), ("val", val_dir)]
    if test_samples:
        split_dirs_to_record.append(("test", test_dir))

    outputs: Dict[str, Dict[str, str]] = {}
    for s_name, s_dir in split_dirs_to_record:
        outputs[s_name] = {}
        for f_name in (
            "planes.bin",
            "moves.bin",
            "outcomes.bin",
            "game_ids.bin",
            "plies.bin",
            "value_targets.bin",
            "policy_targets.bin",
            "stm.bin",
        ):
            p = s_dir / f_name
            if p.is_file():
                outputs[s_name][f_name] = sha256_file(p)

    summary = {
        "output_dir": str(output_dir),
        "total_samples": len(train_samples) + len(val_samples) + len(test_samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "skipped_encode": skipped_encode,
    }

    BuildRecord(
        builder="python.data.build_opening_dataset.build_opening_dataset",
        source={"type": "OpeningCorpus", "num_positions": len(corpus.positions)},
        config={
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "include_all_qualified": include_all_qualified,
            "seed": seed,
        },
        label_semantics={
            "role": "unified",
            "description": "Supervised opening positions with policy targets and masked deep values",
        },
        counts={k: v for k, v in summary.items() if k != "output_dir"},
        outputs=outputs,
        git_commit=detect_git_commit(),
    ).write(output_dir)

    # Final explicit validation of splits
    from python.data.dataset_validation import validate_split, write_receipt
    for d, s in [(s_dir, s_name) for s_name, s_dir in split_dirs_to_record]:
        has_build_rec = (d / "build_record.json").is_file() or (d.parent / "build_record.json").is_file()
        rep = validate_split(d, scan_planes="full", compute_hashes=True, check_build_record=has_build_rec)
        
        failures = [r.name for r in rep.results if r.status == 'fail']
        if failures:
            logger.warning("Split %s failed validation checks: %s", s, failures)
        
        write_receipt(d, {s: rep}, overall=rep.overall)

    logger.info("Built opening supervised dataset: %s", summary)
    return summary


def _write_dataset_split(split_dir: Path, samples: List[Dict[str, Any]], split_name: str) -> None:
    num = len(samples)
    planes_path = split_dir / "planes.bin"
    moves_path = split_dir / "moves.bin"
    outcomes_path = split_dir / "outcomes.bin"
    game_ids_path = split_dir / "game_ids.bin"
    plies_path = split_dir / "plies.bin"
    stm_path = split_dir / "stm.bin"
    val_targets_path = split_dir / "value_targets.bin"
    policy_targets_path = split_dir / "policy_targets.bin"
    meta_path = split_dir / "metadata.json"

    split_dir.mkdir(parents=True, exist_ok=True)
    
    if num == 0:
        for p in (
            planes_path,
            moves_path,
            outcomes_path,
            game_ids_path,
            plies_path,
            stm_path,
            val_targets_path,
            policy_targets_path,
        ):
            # Create a 0-byte file
            with open(p, 'wb') as f:
                pass
        
        from python.data.dataset_contract import CURRENT_SCHEMA_VERSION
        metadata = {
            "num_samples": 0,
            "planes_shape": [NUM_PLANES, BOARD_SIZE, BOARD_SIZE],
            "split": split_name,
            "kind": "openings",
            "schema_version": CURRENT_SCHEMA_VERSION,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
            
        # Write empty receipt
        from python.data.dataset_validation import validate_split, write_receipt
        rep = validate_split(split_dir, scan_planes="off", compute_hashes=True, check_build_record=False)
        write_receipt(split_dir, {split_name: rep}, overall="pass")
        return

    # ZC-185: Write to .part files and explicitly close memmaps before atomic rename
    planes_path_part = split_dir / "planes.bin.part"
    moves_path_part = split_dir / "moves.bin.part"
    outcomes_path_part = split_dir / "outcomes.bin.part"
    game_ids_path_part = split_dir / "game_ids.bin.part"
    plies_path_part = split_dir / "plies.bin.part"
    stm_path_part = split_dir / "stm.bin.part"
    val_targets_path_part = split_dir / "value_targets.bin.part"
    policy_targets_path_part = split_dir / "policy_targets.bin.part"

    planes_mm = np.memmap(
        planes_path_part, dtype=np.float32, mode="w+", shape=(num, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)
    )
    moves_mm = np.memmap(moves_path_part, dtype=np.int16, mode="w+", shape=(num,))
    outcomes_mm = np.memmap(outcomes_path_part, dtype=np.uint8, mode="w+", shape=(num,))
    game_ids_mm = np.memmap(game_ids_path_part, dtype=np.uint64, mode="w+", shape=(num,))
    plies_mm = np.memmap(plies_path_part, dtype=np.int16, mode="w+", shape=(num,))
    stm_mm = np.memmap(stm_path_part, dtype=np.uint8, mode="w+", shape=(num,))
    val_targets_mm = np.memmap(val_targets_path_part, dtype=np.float32, mode="w+", shape=(num, 3))
    policy_targets_mm = np.memmap(
        policy_targets_path_part, dtype=np.float32, mode="w+", shape=(num, NUM_ACTIONS)
    )

    try:
        for i, s in enumerate(samples):
            planes_mm[i] = s["planes"]
            moves_mm[i] = np.int16(s["move_idx"])
            outcomes_mm[i] = np.uint8(s["outcome"])
            game_ids_mm[i] = np.uint64(
                s["gid"]
                if "gid" in s
                else hash_game_id(f"opening_{s.get('eco', '')}_{s.get('fen', '')}")
            )
            plies_mm[i] = np.int16(s["ply"])
            stm_mm[i] = np.uint8(1 if s["side_to_move"] else 0)
            val_targets_mm[i] = s["value_target"]
            policy_targets_mm[i] = s["policy_dist"]

        planes_mm.flush()
        moves_mm.flush()
        outcomes_mm.flush()
        game_ids_mm.flush()
        plies_mm.flush()
        stm_mm.flush()
        val_targets_mm.flush()
        policy_targets_mm.flush()
    finally:
        for mm in (
            planes_mm,
            moves_mm,
            outcomes_mm,
            game_ids_mm,
            plies_mm,
            stm_mm,
            val_targets_mm,
            policy_targets_mm,
        ):
            try:
                mm._mmap.close()
            except (AttributeError, ValueError, OSError):
                pass
        del planes_mm, moves_mm, outcomes_mm, game_ids_mm, plies_mm, stm_mm, val_targets_mm, policy_targets_mm

    # Atomically rename .part files to final .bin files now that memmaps are closed
    for p_part, p_final in (
        (planes_path_part, planes_path),
        (moves_path_part, moves_path),
        (outcomes_path_part, outcomes_path),
        (game_ids_path_part, game_ids_path),
        (plies_path_part, plies_path),
        (stm_path_part, stm_path),
        (val_targets_path_part, val_targets_path),
        (policy_targets_path_part, policy_targets_path),
    ):
        p_part.replace(p_final)

    from python.data.dataset_contract import CURRENT_SCHEMA_VERSION
    metadata = {
        "num_samples": num,
        "planes_shape": [NUM_PLANES, BOARD_SIZE, BOARD_SIZE],
        "split": split_name,
        "kind": "openings",
        "role": "unified",
        "schema_version": CURRENT_SCHEMA_VERSION,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    try:
        from python.data.dataset_validation import validate_split, write_receipt

        has_build_rec = (split_dir / "build_record.json").is_file() or (
            split_dir.parent / "build_record.json"
        ).is_file()
        if not (split_dir / "stm.bin").exists():
            logger.error("stm.bin not found in %s", split_dir)
        else:
            size = (split_dir / "stm.bin").stat().st_size
            logger.info("stm.bin found in %s, size: %d", split_dir, size)
            if size == 0 and num > 0:
                logger.warning("stm.bin size is 0 but num_samples is %d!", num)
        rep = validate_split(
            split_dir, scan_planes="full", compute_hashes=True, check_build_record=has_build_rec
        )
        write_receipt(split_dir, {split_name: rep}, overall=rep.overall)
    except Exception as e:
        logger.exception("Receipt generation failed for %s: %s", split_dir, e)
        raise
