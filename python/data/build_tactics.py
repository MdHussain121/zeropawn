"""Convert a tactics CSV (PuzzleId,FEN,Moves,Rating,...) to binary training bins.

Every solver ply (up to ``max_solver_plies``) of every puzzle becomes one
policy example:

  - board = FEN with the opponent move(s) applied (player to move)
  - policy target = that solver move (moves.bin), value target masked
    (outcome = 255, ply = 0), so the supervised trainer's value loss is
    masked for these rows (policy-only role).

Split integrity (audit F-02/F-06):

  Puzzles are assigned to train/val candidates by the deterministic
  98/2 ``hash(PuzzleId)`` rule, then puzzle families are grouped by shared
  encoded state: every two puzzles that serialize the SAME encoded position
  (exact 32x8x8 plane bytes) are joined into one connected component, and
  every component is assigned to a single split (train if any member hashes
  to train, else val). A position family therefore can never be independently
  assigned across train and validation merely because its source PuzzleIds
  differ, and no puzzle spans both splits.

  Same-state/different-target conflicts and exact duplicates inside a split
  are detected, counted, and recorded in the build record (first-by-(PuzzleId,
  sequence) wins; never silently discarded).

  The SERIALIZED OUTPUT is re-read and exhaustively verified (zero cross-split
  encoded states, counts match) before the build reports success.

Usage:
    python python/data/build_tactics.py --csv data/tactics_train_300k.csv \\
        --output-dir data/dataset_tactics --max-solver-plies 6
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import python  # noqa: F401  (ensures zeropawn_cpp + DLL paths)
import zeropawn_cpp
from python.constants import NUM_ACTIONS, NUM_PLANES, BOARD_SIZE
from python.data.build_dataset import (
    DEFAULT_TEST_RATIO,
    DEFAULT_VAL_RATIO,
    PositionData,
    hash_game_id,
    _flush_positions_chunk,
)
from python.data.dataset_contract import (
    OUTCOME_UNAVAILABLE,
    SCHEMA_VERSION,
    BuildRecord,
    detect_git_commit,
    sha256_file,
)

SKIP_REASONS = (
    "short_line",
    "duplicate_puzzle_id",
    "illegal_opponent_move",
    "unencodable_move",
    "illegal_solution_move",
    "no_solver_positions",
    "malformed_row",
)


class _PuzzleRecord:
    __slots__ = ("puzzle_id", "gid", "row_no", "fen", "moves", "entries")

    def __init__(self, puzzle_id: str, gid: int, row_no: int, fen: str, moves: list[str]):
        self.puzzle_id = puzzle_id
        self.gid = gid
        self.row_no = row_no
        self.fen = fen
        self.moves = moves
        # entries: list of (solver_seq, pos_key_md5_bytes, move_idx)
        self.entries: list[tuple[int, bytes, int]] = []


def _collect_puzzle_records(
    csv_path: Path, max_solver_plies: int
) -> tuple[dict[str, _PuzzleRecord], dict[str, int], int]:
    """Parse the CSV once, encoding every candidate solver position to derive
    its exact serialized-state key (planes bytes MD5)."""
    import numpy as np

    puzzles: dict[str, _PuzzleRecord] = {}
    skip_reasons = {reason: 0 for reason in SKIP_REASONS}
    total_rows = 0

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_no, row in enumerate(reader):
            total_rows += 1
            try:
                pid = (row.get("PuzzleId") or "").strip()
                fen = (row.get("FEN") or "").strip()
                moves = (row.get("Moves") or "").split()
            except Exception:
                skip_reasons["malformed_row"] += 1
                continue
            if not pid or not fen or len(moves) < 2:
                skip_reasons["short_line"] += 1
                continue
            if pid in puzzles:
                skip_reasons["duplicate_puzzle_id"] += 1
                continue

            try:
                game = zeropawn_cpp.ChessGame(fen)
            except Exception:
                skip_reasons["malformed_row"] += 1
                continue

            record = _PuzzleRecord(pid, hash_game_id(f"tactics_{pid}"), row_no, fen, moves)
            i = 0
            solver_seq = 0
            while i + 1 < len(moves) and solver_seq < max_solver_plies:
                opp_move, sol_move = moves[i], moves[i + 1]
                if not game.legal_moves_uci():
                    # Normal mate/stalemate-terminated puzzle line after prior solver move.
                    break
                if not game.is_legal(opp_move):
                    skip_reasons["illegal_opponent_move"] += 1
                    break
                game.make_move_uci(opp_move)
                i += 1
                try:
                    move_idx = zeropawn_cpp.move_to_index(game, sol_move)
                except Exception:
                    move_idx = -1
                if not (0 <= move_idx < NUM_ACTIONS):
                    skip_reasons["unencodable_move"] += 1
                    break
                if sol_move not in game.legal_moves_uci():
                    skip_reasons["illegal_solution_move"] += 1
                    break
                planes = zeropawn_cpp.encode_state(game)
                pos_key = hashlib.md5(np.ascontiguousarray(planes).tobytes()).digest()
                record.entries.append((solver_seq, pos_key, int(move_idx)))
                solver_seq += 1
                game.make_move_uci(sol_move)
                i += 1
            if solver_seq == 0:
                skip_reasons["no_solver_positions"] += 1
                continue
            puzzles[pid] = record

    return puzzles, skip_reasons, total_rows


def _candidate_split_for_gid(gid: int, val_pct: int, test_pct: int) -> str:
    bucket = gid % 100
    if bucket < val_pct:
        return "val"
    if bucket < val_pct + test_pct:
        return "test"
    return "train"


def _assign_split_by_family(
    puzzles: dict[str, _PuzzleRecord],
    val_pct: int = 2,
    test_pct: int = 1,
) -> tuple[dict[str, str], dict[str, int]]:
    """Group puzzles into connected components by shared encoded state and
    assign each component to one split (audit F-02/F-06).

    Component rule: train if any member puzzle's own hash-based candidate is
    train, else val if any is val, else test (preserving the 97/2/1 balance).
    Deterministic and input order independent. Returns (puzzle_id -> split,
    component size histogram).
    """
    candidate_split = {
        pid: _candidate_split_for_gid(rec.gid, val_pct, test_pct)
        for pid, rec in puzzles.items()
    }

    # Union-find over puzzles sharing an exact encoded state.
    parent: dict[str, str] = {pid: pid for pid in puzzles}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pos_owners: dict[bytes, str] = {}
    for pid, rec in puzzles.items():
        for _seq, pos_key, _move in rec.entries:
            prev = pos_owners.get(pos_key)
            if prev is None:
                pos_owners[pos_key] = pid
            elif prev != pid:
                union(prev, pid)

    precedence = {"test": 0, "val": 1, "train": 2}
    component_split: dict[str, str] = {}
    for pid in puzzles:
        root = find(pid)
        cand = candidate_split[pid]
        if root not in component_split:
            # A component's initial split is its FIRST member's hash-based
            # candidate (not "train" — that default made every component
            # train and left the val split permanently empty, a latent bug in
            # this builder surfaced by the 2026-10-31 rebuild, audit SLQ-10).
            component_split[root] = cand
        elif precedence[cand] > precedence[component_split[root]]:
            component_split[root] = cand

    final_split = {pid: component_split[find(pid)] for pid in puzzles}

    sizes: dict[str, int] = {}
    components: dict[str, list[str]] = {}
    for pid in puzzles:
        components.setdefault(find(pid), []).append(pid)
    for members in components.values():
        sizes[str(len(members))] = sizes.get(str(len(members)), 0) + 1
    return final_split, sizes


def _detect_conflicts_and_dedup(
    puzzles: dict[str, _PuzzleRecord], split_of: dict[str, str]
) -> dict[str, dict]:
    """Within each split, resolve exact duplicates and same-state/different-target
    conflicts explicitly (first by (PuzzleId, solver_seq) wins)."""
    stats = {
        "train": {"exact_duplicates_removed": 0, "target_conflicts": 0},
        "val": {"exact_duplicates_removed": 0, "target_conflicts": 0},
        "test": {"exact_duplicates_removed": 0, "target_conflicts": 0},
    }
    conflict_examples: list[dict] = []
    kept: dict[str, dict[bytes, tuple[str, int, int]]] = {"train": {}, "val": {}, "test": {}}
    for pid in sorted(puzzles):
        split = split_of[pid]
        seen = kept[split]
        for seq, pos_key, move_idx in puzzles[pid].entries:
            prev = seen.get(pos_key)
            if prev is None:
                seen[pos_key] = (pid, seq, move_idx)
                continue
            prev_pid, prev_seq, prev_move = prev
            if prev_move == move_idx:
                stats[split]["exact_duplicates_removed"] += 1
            else:
                stats[split]["target_conflicts"] += 1
                if len(conflict_examples) < 20:
                    conflict_examples.append(
                        {
                            "split": split,
                            "state_md5": pos_key.hex(),
                            "kept": {
                                "puzzle_id": prev_pid,
                                "solver_seq": prev_seq,
                                "move": prev_move,
                            },
                            "discarded": {"puzzle_id": pid, "solver_seq": seq, "move": move_idx},
                        }
                    )
    return {
        "stats": stats,
        "conflict_examples": conflict_examples,
        "kept": kept,
    }


def _write_split_from_records(
    split_dir: Path,
    kept: dict[bytes, tuple[str, int, int]],
    puzzles: dict[str, _PuzzleRecord],
    chunk_size: int,
    promote: bool = True,
) -> tuple[int, int]:
    """Re-encode and stream the accepted records to split part files, then
    atomically promote them. Rows are written in ascending (PuzzleId,
    solver_seq) order, so each puzzle's solution line is replayed
    incrementally exactly once. Returns (rows_written, mate_rows_labelled)."""
    import numpy as np

    from python.data.build_dataset import compute_legal_mask

    split_dir.mkdir(parents=True, exist_ok=True)
    part_paths = {
        k: split_dir / f"{k}.bin.part"
        for k in ("planes", "moves", "outcomes", "game_ids", "plies", "masks", "stm")
    }

    rows: list[tuple[str, int, bytes, int]] = []
    for pos_key, (pid, seq, move_idx) in kept.items():
        rows.append((pid, seq, pos_key, move_idx))
    rows.sort()

    n_rows = 0
    n_mate = 0
    chunk: list[PositionData] = []
    with (
        open(part_paths["planes"], "wb") as f_planes,
        open(part_paths["moves"], "wb") as f_moves,
        open(part_paths["outcomes"], "wb") as f_outcomes,
        open(part_paths["game_ids"], "wb") as f_gids,
        open(part_paths["plies"], "wb") as f_plies,
        open(part_paths["masks"], "wb") as f_masks,
        open(part_paths["stm"], "wb") as f_stm,
    ):
        current_pid: str | None = None
        game = None
        current_seq = 0
        move_idx_in_line = 0
        for pid, seq, pos_key, move_idx in rows:
            rec = puzzles[pid]
            if pid != current_pid:
                game = zeropawn_cpp.ChessGame(rec.fen)
                current_pid = pid
                current_seq = 0
                move_idx_in_line = 0
            assert game is not None
            # Advance the incremental replay up to this row's solver position.
            while current_seq <= seq:
                opp_move = rec.moves[move_idx_in_line]
                sol_move = rec.moves[move_idx_in_line + 1]
                game.make_move_uci(opp_move)
                move_idx_in_line += 1
                row: PositionData | None = None
                if current_seq == seq:
                    planes = zeropawn_cpp.encode_state(game)
                    actual_key = hashlib.md5(np.ascontiguousarray(planes).tobytes()).digest()
                    if actual_key != pos_key:
                        raise RuntimeError(
                            f"Re-encode mismatch for puzzle {pid} solver_seq {seq}: "
                            "serialized state changed between collection and write"
                        )
                    # Schema-2 sidecars at the exact stored position: the
                    # packed legal mask (masked policy loss) and the side to
                    # move (held-out STM resolution; the 19-plane encoder is
                    # side-relative).
                    legal_mask = compute_legal_mask(game)
                    stm_val = 1 if game.side_to_move() else 0
                    game.make_move_uci(sol_move)
                    move_idx_in_line += 1
                    current_seq += 1
                    # Mate contract (audit SLQ-06, ZC-009): resolve checkmate
                    # status BEFORE appending row to disk chunk buffer so that
                    # chunk flushes never write outcome 255 for checkmate rows.
                    is_mate = game.is_checkmate()
                    outcome = 0 if is_mate else OUTCOME_UNAVAILABLE
                    ply = 10 if is_mate else 0
                    if is_mate:
                        n_mate += 1
                    row = PositionData(
                        planes=planes,
                        move_idx=move_idx,
                        outcome=outcome,
                        game_id=rec.gid,
                        ply=ply,
                        pos_hash=0,
                        legal_mask=legal_mask,
                        stm=stm_val,
                    )
                    chunk.append(row)
                    n_rows += 1
                    if len(chunk) >= chunk_size:
                        _flush_positions_chunk(
                            chunk,
                            f_planes,
                            f_moves,
                            f_outcomes,
                            f_gids,
                            f_plies,
                            f_masks=f_masks,
                            f_stm=f_stm,
                        )
                        chunk.clear()
                    if is_mate:
                        break
                else:
                    game.make_move_uci(sol_move)
                    move_idx_in_line += 1
                    current_seq += 1
                    if game.is_checkmate():
                        break
        if chunk:
            _flush_positions_chunk(
                chunk, f_planes, f_moves, f_outcomes, f_gids, f_plies, f_masks=f_masks, f_stm=f_stm
            )
            chunk.clear()

    if promote:
        for name, part_path in part_paths.items():
            final_path = split_dir / f"{name}.bin"
            if final_path.exists():
                final_path.unlink()
            part_path.replace(final_path)
    return n_rows, n_mate


def _promote_split_parts(split_dir: Path) -> None:
    """Atomically promote staged .bin.part files in split_dir to .bin."""
    for name in ("planes", "moves", "outcomes", "game_ids", "plies", "masks", "stm"):
        part_path = split_dir / f"{name}.bin.part"
        final_path = split_dir / f"{name}.bin"
        if part_path.exists():
            if final_path.exists():
                final_path.unlink()
            part_path.replace(final_path)


def _verify_serialized_output(
    output_dir: Path,
    n_train: int,
    n_val: int,
    n_test: int = 0,
    use_part: bool = False,
) -> dict:
    """Exhaustive final verification of the SERIALIZED artifacts: re-read all
    splits' planes row-wise and assert zero cross-split encoded states."""
    import numpy as np

    planes_name = "planes.bin.part" if use_part else "planes.bin"

    def row_hashes(split_dir: Path, n: int) -> set[bytes]:
        if n == 0:
            return set()
        mm = np.memmap(
            split_dir / planes_name,
            dtype=np.float32,
            mode="r",
            shape=(n, NUM_PLANES, BOARD_SIZE, BOARD_SIZE),
        )
        keys: set[bytes] = set()
        chunk = 2048
        try:
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                block = np.ascontiguousarray(mm[start:end])
                for offset in range(end - start):
                    keys.add(hashlib.md5(block[offset].tobytes()).digest())
        finally:
            try:
                mm._mmap.close()  # type: ignore[attr-defined]
            except Exception:
                pass
        return keys

    train_keys = row_hashes(output_dir / "train", n_train)
    val_keys = row_hashes(output_dir / "val", n_val)
    test_keys = row_hashes(output_dir / "test", n_test)
    overlap = (train_keys & val_keys) | (train_keys & test_keys) | (val_keys & test_keys)
    return {
        "exhaustive": True,
        "train_unique_states": len(train_keys),
        "val_unique_states": len(val_keys),
        "test_unique_states": len(test_keys),
        "cross_split_overlap": len(overlap),
        "passed": len(overlap) == 0,
    }


def build_tactics_dataset(
    csv_path: str | Path,
    output_dir: str | Path,
    max_solver_plies: int = 4,
    chunk_size: int = 10_000,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> tuple[int, int]:
    """Build the tactics dataset with position-family split integrity."""
    val_pct = int(round(val_ratio * 100))
    test_pct = int(round(test_ratio * 100))
    if val_ratio < 0.0 or test_ratio < 0.0 or not (0 <= val_pct + test_pct <= 99):
        raise ValueError(
            f"val_ratio={val_ratio}, test_ratio={test_ratio} outside valid [0.0, 0.99] sum range"
        )

    csv_path = Path(csv_path)
    out_dir = Path(output_dir)
    train_dir = out_dir / "train"
    val_dir = out_dir / "val"
    test_dir = out_dir / "test"

    source_sha = sha256_file(csv_path)
    puzzles, skip_reasons, total_rows = _collect_puzzle_records(csv_path, max_solver_plies)
    print(f"Parsed {len(puzzles):,} puzzles from {total_rows:,} rows; skip reasons: {skip_reasons}")

    split_of, component_sizes = _assign_split_by_family(puzzles, val_pct=val_pct, test_pct=test_pct)
    n_cross_family = sum(
        1
        for pid, rec in puzzles.items()
        if _candidate_split_for_gid(rec.gid, val_pct, test_pct) != split_of[pid]
    )
    if n_cross_family:
        print(
            f"Position-family integrity: {n_cross_family:,} puzzles reassigned across the "
            "hash-based candidate split to keep shared encoded states in one split"
        )

    conflict_report = _detect_conflicts_and_dedup(puzzles, split_of)
    for split in ("train", "val", "test"):
        s = conflict_report["stats"][split]
        print(
            f"{split}: exact duplicates removed {s['exact_duplicates_removed']:,}, "
            f"target conflicts {s['target_conflicts']:,}"
        )

    try:
        n_train, train_mate_rows = _write_split_from_records(
            train_dir, conflict_report["kept"]["train"], puzzles, chunk_size, promote=False
        )
        n_val, val_mate_rows = _write_split_from_records(
            val_dir, conflict_report["kept"]["val"], puzzles, chunk_size, promote=False
        )
        n_test, test_mate_rows = _write_split_from_records(
            test_dir, conflict_report["kept"]["test"], puzzles, chunk_size, promote=False
        )
        print(
            f"Serialized train {n_train:,} rows ({train_mate_rows:,} mate-labelled), "
            f"val {n_val:,} rows ({val_mate_rows:,} mate-labelled), "
            f"test {n_test:,} rows ({test_mate_rows:,} mate-labelled)"
        )

        verification = _verify_serialized_output(out_dir, n_train, n_val, n_test, use_part=True)
        if not verification["passed"]:
            raise RuntimeError(
                "Final serialized-output verification FAILED: "
                f"{verification['cross_split_overlap']} encoded states cross split boundaries"
            )
        print(
            f"Final serialized verification PASSED: 0 cross-split states "
            f"(train {verification['train_unique_states']:,} unique, "
            f"val {verification['val_unique_states']:,} unique, "
            f"test {verification['test_unique_states']:,} unique)"
        )

        # Promote staged .bin.part files to .bin only after verification passes
        for split_dir in (train_dir, val_dir, test_dir):
            _promote_split_parts(split_dir)
    except Exception:
        for split_dir in (train_dir, val_dir, test_dir):
            if split_dir.exists():
                for p in split_dir.glob("*.bin.part"):
                    try:
                        p.unlink()
                    except OSError:
                        pass
        raise

    label_semantics = {
        "role": "policy_tactics",
        "outcome_encoding": (
            "mover perspective: 0=win (solver move delivers checkmate, ply=10), "
            "255=masked (policy-only example, ply=0)"
        ),
        "wdl_supervised": False,
        "value_loss": "masked except mate-delivering rows (outcome=0, ply=10) per the SLQ-06 contract",
    }
    metadata_common = {
        "planes_shape": [NUM_PLANES, BOARD_SIZE, BOARD_SIZE],
        "dtype_planes": "float32",
        "dtype_moves": "int16",
        "dtype_outcomes": "uint8",
        "dtype_game_ids": "uint64",
        "dtype_plies": "int16",
        "dtype_stm": "uint8 (1 = white to move, 0 = black)",
        "dtype_masks": "uint8-bitpacked-4672",
        "schema_version": SCHEMA_VERSION,
        "role": "policy_tactics",
        "label_semantics": label_semantics,
        "kind": "tactics-fullline",
        "source": str(csv_path),
        "source_sha256": source_sha,
    }
    with open(train_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"split": "train", "num_samples": n_train, **metadata_common}, f, indent=2)
    with open(val_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"split": "val", "num_samples": n_val, **metadata_common}, f, indent=2)
    with open(test_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"split": "test", "num_samples": n_test, **metadata_common}, f, indent=2)

    output_hashes = {"train": {}, "val": {}, "test": {}}
    for split_name, split_dir in (("train", train_dir), ("val", val_dir), ("test", test_dir)):
        for array_file in sorted(split_dir.glob("*.bin")) + [split_dir / "metadata.json"]:
            output_hashes[split_name][array_file.name] = sha256_file(array_file)

    BuildRecord(
        builder="python.data.build_tactics.build_tactics_dataset",
        source={"path": str(csv_path), "sha256": source_sha, "rows": total_rows},
        config={
            "max_solver_plies": max_solver_plies,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "split_rule": (
                f"hash_game_id('tactics_'+PuzzleId) % 100: <{val_pct} -> val candidate, "
                f"{val_pct}..<{val_pct + test_pct} -> test candidate, else train candidate; "
                "puzzle families connected by shared encoded states assigned to one split "
                "(train > val > test precedence)"
            ),
            "write_order": "(PuzzleId, solver_seq) ascending",
            "conflict_policy": "same-state/different-target: first by (PuzzleId, solver_seq) wins; "
            "all conflicts counted and exampled in this record",
        },
        label_semantics=label_semantics,
        counts={
            "csv_rows": total_rows,
            "puzzles_accepted": len(puzzles),
            "puzzles_reassigned_for_family_integrity": n_cross_family,
            "component_size_histogram": component_sizes,
            "skip_reasons": skip_reasons,
            "train_rows": n_train,
            "train_mate_rows": train_mate_rows,
            "val_rows": n_val,
            "val_mate_rows": val_mate_rows,
            "test_rows": n_test,
            "test_mate_rows": test_mate_rows,
            **{
                f"{split}_{key}": value
                for split in ("train", "val", "test")
                for key, value in conflict_report["stats"][split].items()
            },
        },
        outputs=output_hashes,
        git_commit=detect_git_commit(),
        notes={
            "serialized_output_verification": verification,
            "target_conflict_examples": conflict_report["conflict_examples"],
        },
    ).write(out_dir)

    return n_train, n_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert tactics CSV to training bins.")
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="data/dataset_tactics")
    parser.add_argument(
        "--max-solver-plies",
        type=int,
        default=4,
        help="Cap solver positions per puzzle (bounds veryLong skew).",
    )
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_RATIO)
    args = parser.parse_args()
    n_tr, n_val = build_tactics_dataset(
        args.csv,
        args.output_dir,
        args.max_solver_plies,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(f"DONE: train={n_tr} val={n_val} in {args.output_dir}")


if __name__ == "__main__":
    main()
