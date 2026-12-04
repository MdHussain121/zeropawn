"""Check that an evaluation puzzle set is disjoint from tactics training data.

The RL loop reports a puzzle solve rate as a generalisation signal and the
puzzle-decline safety trigger stops the run on it. Both are only meaningful if the
evaluation puzzles never appear in training data. Lichess puzzle CSVs share one
database, so an eval set drawn from it will silently overlap any tactics training
set unless it is checked.

This tool compares every evaluation puzzle against one or more training CSVs by
Lichess PuzzleId and by position key (board, side to move, castling rights and
en-passant square of the FEN) and reports the contamination. With ``--output`` it
writes a certified eval CSV containing only non-overlapping puzzles plus a
``.certified.json`` manifest recording provenance and the measured overlap.

Usage:
    # Report only
    python scripts/check_puzzle_overlap.py \
        data/puzzles/lichess_puzzles_1000_1200_1600.csv data/tactics_train_300k.csv

    # Build a certified, contamination-free eval set from a larger pool
    python scripts/check_puzzle_overlap.py \
        --eval-csv data/puzzles/lichess_puzzles_50000_1200_3000.csv \
        --train-csv data/tactics_train_300k.csv \
        --output data/puzzles/eval_certified_1200_1800.csv \
        --max-puzzles 1000 --min-rating 1200 --max-rating 1800
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys

import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# The C++ extension lives in a build directory that is not on sys.path for
# direct script runs (pytest's conftest.py handles this for the test suite),
# and on Windows/MinGW its runtime DLLs need an explicit DLL search directory.
import os as _os

for _build_candidate in (
    _REPO_ROOT / "build_zeropawn" / "cpp",
    _REPO_ROOT / "build" / "cpp",
    _REPO_ROOT / "build" / "cmake" / "cpp",
):
    if _build_candidate.is_dir() and str(_build_candidate) not in sys.path:
        sys.path.insert(0, str(_build_candidate))
if _os.name == "nt":
    _local_app = _os.environ.get("LOCALAPPDATA", "")
    for _cdir in (
        Path(_local_app)
        / "Microsoft"
        / "WinGet"
        / "Packages"
        / "BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe"
        / "mingw64"
        / "bin"
        if _local_app
        else None,
        Path("C:/mingw64/bin"),
        Path("C:/msys64/mingw64/bin"),
    ):
        if _cdir and _cdir.is_dir():
            try:
                _os.add_dll_directory(str(_cdir))
            except OSError:
                pass


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file() and not p.is_absolute():
        candidate = _REPO_ROOT / p
        if candidate.is_file():
            return candidate
    return p


from python.data.eval_certification import (
    certified_subset as certified_subset,
    get_puzzle_fens as get_puzzle_fens,
    position_key as position_key,
)


def _sha256(path: Path) -> str:
    from python.common.hashio import sha256_file

    return sha256_file(path)


def read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r and r.get("FEN")]
    if not rows:
        print(f"WARNING: no usable rows in {path}", file=sys.stderr)
    return rows


def load_overlap_keys(paths: Sequence[Path]) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    fens: set[str] = set()
    for path in paths:
        for row in read_rows(path):
            if row.get("PuzzleId"):
                ids.add(row["PuzzleId"])
            for f in get_puzzle_fens(row):
                fens.add(position_key(f))
    return ids, fens


def _plane_key(planes) -> bytes:
    """Digest of the color-invariant position identity from a plane set.

    Hashes current-position own/opponent pieces, castling rights, and
    en-passant square (excluding history, halfmove clock, and repetition
    planes, which are not recoverable from an evaluation FEN alone).
    """
    import hashlib as _hl

    h = _hl.blake2b(digest_size=16)
    if planes.shape[0] >= 32:
        h.update(np.ascontiguousarray(planes[:12], dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(planes[24:29], dtype=np.float32).tobytes())
    else:
        h.update(np.ascontiguousarray(planes[:17], dtype=np.float32).tobytes())
    return h.digest()


def load_shard_keys(shard_dirs: Sequence[Path]) -> set[bytes]:
    """Position-key digests for every row of binary training shards."""
    from python.constants import NUM_PLANES

    keys: set[bytes] = set()
    for d in shard_dirs:
        planes_path = d / "planes.bin"
        meta_path = d / "metadata.json"
        if not planes_path.is_file():
            print(f"WARNING: no planes.bin in {d}; skipped", file=sys.stderr)
            continue
        n = None
        shard_planes = NUM_PLANES
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                n = int(meta["num_samples"])
                if "planes_shape" in meta and len(meta["planes_shape"]) == 3:
                    shard_planes = int(meta["planes_shape"][0])
            except (ValueError, KeyError, json.JSONDecodeError, TypeError):
                n = None
        size = planes_path.stat().st_size
        row_bytes = shard_planes * 8 * 8 * 4
        inferred = size // row_bytes
        if n is None:
            n = inferred
        if n != inferred:
            print(
                f"WARNING: {planes_path}: metadata says {n} rows, file size implies "
                f"{inferred}; using the smaller",
                file=sys.stderr,
            )
            n = min(n, inferred)
        mm = np.memmap(planes_path, dtype=np.float32, mode="r", shape=(n, shard_planes, 8, 8))
        chunk = 4096
        for start in range(0, n, chunk):
            block = np.asarray(mm[start : start + chunk])
            for row in block:
                keys.add(_plane_key(row))
        del mm
    return keys


def eval_plane_row_keys(eval_rows: Sequence[dict[str, str]]) -> list[list[bytes]]:
    """Digest keys for every ply of each eval puzzle (shared C++ encoder).

    The pre-move setup FEN alone misses the solved position and the continuation
    plies, so a training corpus built from the solution moves looked disjoint
    (ZC-005). One digest per reachable puzzle ply closes that gap.
    """
    import zeropawn_cpp

    per_row: list[list[bytes]] = []
    for row in eval_rows:
        fens = get_puzzle_fens(row) or ([row["FEN"]] if row.get("FEN") else [])
        row_keys: list[bytes] = []
        for fen in fens:
            try:
                game = zeropawn_cpp.ChessGame(fen)
                row_keys.append(_plane_key(zeropawn_cpp.encode_state(game)))
            except Exception:
                continue
        per_row.append(row_keys)
    return per_row


def eval_plane_keys(eval_rows: Sequence[dict[str, str]]) -> list[bytes]:
    """One digest per eval puzzle (its setup position).

    Multi-ply contamination is detected with :func:`eval_plane_row_keys`, which
    returns every reachable ply; this helper keeps the long-standing one-key-
    per-row shape for callers that align it with their input rows.
    """
    return [row_keys[0] if row_keys else b"" for row_keys in eval_plane_row_keys(eval_rows)]


def evaluate(
    eval_rows: Sequence[dict[str, str]], train_ids: set[str], train_fens: set[str]
) -> dict[str, int]:
    id_hits = 0
    fen_hits = 0
    either = 0
    for row in eval_rows:
        by_id = bool(row.get("PuzzleId")) and row["PuzzleId"] in train_ids
        puzzle_fens = get_puzzle_fens(row)
        by_fen = any(position_key(f) in train_fens for f in puzzle_fens)
        id_hits += int(by_id)
        fen_hits += int(by_fen)
        either += int(by_id or by_fen)
    return {"total": len(eval_rows), "id": id_hits, "fen": fen_hits, "either": either}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Check eval puzzle CSV(s) for contamination against tactics training data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "paths",
        nargs="*",
        help="[EVAL_CSV TRAIN_CSV ...] positional form; the first path is the eval set",
    )
    p.add_argument("--eval-csv", action="append", default=[], help="Evaluation puzzle CSV")
    p.add_argument(
        "--train-csv",
        action="append",
        default=[],
        help="Tactics training CSV to check against (repeatable)",
    )
    p.add_argument(
        "--train-shards",
        action="append",
        default=[],
        help=(
            "Directory of binary training shards (planes.bin + metadata.json) to check "
            "against — e.g. the full dataset_tactics corpus. Positions are matched by "
            "a digest of the color-invariant planes (0-16), which is conservative: "
            "positions identical except for side-to-move also count as overlaps."
        ),
    )
    p.add_argument("--output", default=None, help="Write a certified disjoint eval CSV here")
    p.add_argument("--max-puzzles", type=int, default=None, help="Cap the certified set size")
    p.add_argument("--min-rating", type=int, default=None, help="Minimum puzzle rating")
    p.add_argument("--max-rating", type=int, default=None, help="Maximum puzzle rating")
    p.add_argument(
        "--shard-keys",
        nargs="*",
        default=None,
        help="Shard keys to stratify subset sampling across (e.g. theme rating)",
    )
    p.add_argument(
        "--fail-on-overlap",
        action="store_true",
        help="Exit non-zero if any eval puzzle appears in the training data",
    )
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    eval_paths = [_resolve(p) for p in args.eval_csv]
    train_paths = [_resolve(p) for p in args.train_csv]
    shard_dirs = [_resolve(p) for p in args.train_shards]
    if args.paths:
        positional = [_resolve(p) for p in args.paths]
        if not eval_paths:
            eval_paths = [positional[0]]
        train_paths.extend(positional[1:])

    if not eval_paths or (not train_paths and not shard_dirs):
        print(
            "ERROR: need at least one eval CSV and one train CSV or shard dir "
            "(positional: EVAL TRAIN..., or --eval-csv/--train-csv/--train-shards)",
            file=sys.stderr,
        )
        return 2

    for path in [*eval_paths, *train_paths]:
        if not path.is_file():
            print(f"ERROR: file not found: {path}", file=sys.stderr)
            return 2
    for d in shard_dirs:
        if not (d / "planes.bin").is_file():
            print(f"ERROR: no planes.bin under: {d}", file=sys.stderr)
            return 2

    eval_rows: list[dict[str, str]] = []
    for path in eval_paths:
        eval_rows.extend(read_rows(path))
    train_ids, train_fens = load_overlap_keys(train_paths)

    plane_keys: list[list[bytes]] | None = None
    shard_keys: set[bytes] = set()
    shard_key_count = 0
    if shard_dirs:
        shard_keys = load_shard_keys(shard_dirs)
        shard_key_count = len(shard_keys)
        plane_keys = eval_plane_row_keys(eval_rows)

    stats = evaluate(eval_rows, train_ids, train_fens)
    if plane_keys is not None:
        plane_hits = sum(1 for row_keys in plane_keys if any(k in shard_keys for k in row_keys))
        stats["shard_planes"] = plane_hits
        stats["either"] = max(stats["either"], plane_hits)
    pct = (100.0 * stats["either"] / stats["total"]) if stats["total"] else 0.0
    print("=" * 68)
    print("PUZZLE EVAL CONTAMINATION REPORT")
    print("=" * 68)
    print(f"  eval files   : {', '.join(str(p) for p in eval_paths)}")
    print(f"  train files  : {', '.join(str(p) for p in train_paths)}")
    print(f"  train shards : {', '.join(str(d) for d in shard_dirs)}")
    if shard_key_count:
        print(f"  shard positions hashed: {shard_key_count}")
    print(f"  eval puzzles : {stats['total']}")
    print(f"  overlap by PuzzleId : {stats['id']}")
    print(f"  overlap by FEN      : {stats['fen']}")
    if plane_keys is not None:
        print(f"  overlap by shard planes : {stats['shard_planes']}")
    print(f"  overlap (either)    : {stats['either']}  ({pct:.2f}%)")
    print("=" * 68)

    if args.output:
        # Binary shard overlaps must be excluded from the certified subset too
        # (ZC-004); the CSV-ID/FEN filter alone certified contaminated rows.
        subset_pool = eval_rows
        if plane_keys is not None:
            subset_pool = [
                row
                for row, row_keys in zip(eval_rows, plane_keys)
                if not any(k in shard_keys for k in row_keys)
            ]
        subset = certified_subset(
            subset_pool,
            train_ids,
            train_fens,
            max_puzzles=args.max_puzzles,
            min_rating=args.min_rating,
            max_rating=args.max_rating,
            shard_keys=args.shard_keys,
        )
        if not subset:
            print("ERROR: no disjoint puzzles available for the requested band", file=sys.stderr)
            return 1
        fieldnames = list(eval_rows[0].keys())
        output = _resolve(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in subset:
                writer.writerow(row)

        # Final verification of the actual serialized output (audit F-10): the
        # certified claim must hold for the file on disk, not just the intent.
        output_rows = read_rows(output)
        verify = evaluate(output_rows, train_ids, train_fens)
        output_shard_hits = 0
        if shard_dirs:
            output_shard_hits = sum(
                1
                for row_keys in eval_plane_row_keys(output_rows)
                if any(k in shard_keys for k in row_keys)
            )
        if verify["either"] != 0 or output_shard_hits != 0 or len(output_rows) != len(subset):
            print(
                f"ERROR: certified output verification failed "
                f"(rows {len(output_rows)}/{len(subset)}, overlap {verify['either']}, "
                f"shard overlap {output_shard_hits}); "
                "refusing to write a certification manifest",
                file=sys.stderr,
            )
            return 1

        import hashlib as _hashlib

        ids_digest = _hashlib.sha256(
            "\n".join(sorted(str(r.get("PuzzleId", "")) for r in subset)).encode("utf-8")
        ).hexdigest()
        provenance = {
            "certified": True,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "generator": "scripts/check_puzzle_overlap.py",
            "eval_sources": [{"path": str(p), "sha256": _sha256(p)} for p in eval_paths],
            "train_sources": [
                {"path": str(p), "sha256": _sha256(p)} for p in train_paths
            ]
            + [
                {
                    "path": str(d),
                    "kind": "shard_dir",
                    "metadata_sha256": _sha256(d / "metadata.json")
                    if (d / "metadata.json").is_file()
                    else None,
                    "planes_sha256": _sha256(d / "planes.bin"),
                }
                for d in shard_dirs
            ],
            "candidate_puzzles": stats["total"],
            "overlap_by_id": stats["id"],
            "overlap_by_fen": stats["fen"],
            "overlap_either": stats["either"],
            "output_puzzles": len(subset),
            "output_row_count": len(output_rows),
            "output_sha256": _sha256(output),
            "output_puzzle_ids_sha256": ids_digest,
            "min_rating": args.min_rating,
            "max_rating": args.max_rating,
            "overlap_in_output": verify["either"],
            "shard_overlap_in_output": output_shard_hits,
            "train_shard_positions": shard_key_count,
            "identity_rule": (
                "PuzzleId equality, or canonical FEN key (placement, side to move, "
                "castling rights, en-passant target; halfmove/fullmove clocks excluded)"
            ),
            "scope": (
                "source-ID and per-ply position separation of the selected output from the "
                "listed training CSVs and binary training shards, verified against the "
                "serialized output file"
            ),
            "limitations": [
                "does not establish independence from game-data positions, unlisted source "
                "versions, or external corpora",
                "does not reconstruct historical adaptive evaluation use of other puzzle sets",
            ],
        }
        manifest = output.with_name(output.name + ".certified.json")
        with open(manifest, "w", encoding="utf-8") as f:
            json.dump(provenance, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"Certified {len(subset)} puzzles -> {output}")
        print(f"Manifest                     -> {manifest}")
        print(f"Output sha256                -> {provenance['output_sha256']}")

    if args.fail_on_overlap and stats["either"] > 0:
        print(
            f"FAIL: {stats['either']} of {stats['total']} eval puzzles appear in training data",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
