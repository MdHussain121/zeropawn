"""Fixed evaluation-set certification verification (audit F-10).

A certified evaluation CSV is produced by ``scripts/check_puzzle_overlap.py``
with a ``.certified.json`` sidecar recording the training-source hashes, the
output CSV hash, and the measured overlap. This module re-verifies such a
certificate against the CURRENT bytes before an evaluation is allowed to
report itself as certified:

- the manifest must exist, parse, and assert ``certified: true``;
- the evaluated CSV's SHA-256 must still match the recorded ``output_sha256``;
- the recorded row count must match;
- every recorded training source must still exist with the recorded hash.

The verdict is bounded by the certificate's own scope: source-ID and
starting-FEN separation from the LISTED training CSVs. It is not a claim of
global or historical adaptive independence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from python.data.dataset_contract import sha256_file


def verify_eval_certification(
    csv_path: str | Path,
) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    """Re-verify an eval CSV's certification against current bytes.

    Returns:
        (certified, failure_reasons, manifest_or_none)
    """
    csv_path = Path(csv_path)
    manifest_path = Path(str(csv_path) + ".certified.json")
    if not manifest_path.is_file():
        return False, [f"no certification manifest at {manifest_path}"], None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"unreadable certification manifest: {exc}"], None
    if not isinstance(data, dict) or data.get("certified") is not True:
        return False, ["manifest does not assert certified=true"], data

    reasons: List[str] = []
    recorded_output = data.get("output_sha256")
    if not recorded_output:
        reasons.append("manifest does not record the output CSV sha256")
    elif not csv_path.is_file():
        reasons.append(f"eval CSV missing: {csv_path}")
    else:
        actual = sha256_file(csv_path)
        if actual != recorded_output:
            reasons.append(
                f"eval CSV bytes changed since certification ({actual[:12]}… != {str(recorded_output)[:12]}…)"
            )
    recorded_rows = data.get("output_row_count")
    if recorded_rows is not None and csv_path.is_file():
        with open(csv_path, "r", encoding="utf-8") as f:
            actual_rows = max(0, sum(1 for _ in f) - 1)
        if actual_rows != recorded_rows:
            reasons.append(f"eval CSV row count {actual_rows} != certified {recorded_rows}")

    # ZC-109 / PUZZLE-05: Enforce zero overlap with training data
    overlap = data.get("overlap_in_output")
    if overlap is None:
        overlap = data.get("overlap_count")
    if overlap is None:
        reasons.append("manifest does not record overlap count (missing overlap_in_output / overlap_count)")
    elif overlap != 0:
        reasons.append(f"Certification failed: Overlap detected ({overlap} overlapping positions)")

    # A certificate that names no training source certifies nothing (ZC-061).
    train_sources = data.get("train_sources")
    if not isinstance(train_sources, list) or not train_sources:
        reasons.append(
            "manifest records no train_sources; an eval set certified against zero "
            "training sets is not certified"
        )
        train_sources = []

    for source in train_sources:
        raw_path = source.get("path", "")
        src_path = Path(raw_path)
        src_hash = source.get("sha256")
        if not src_path.is_file():
            # DI-13 / P2-4: Resolve relative to repo root or manifest directory before failing
            try:
                from python.cli.common import REPO_ROOT

                if (REPO_ROOT / src_path).is_file():
                    src_path = REPO_ROOT / src_path
            except Exception:
                pass
            if not src_path.is_file() and (manifest_path.parent / src_path.name).is_file():
                src_path = manifest_path.parent / src_path.name
        if not src_path.is_file():
            reasons.append(f"training source missing: {src_path}")
        elif not src_hash:
            reasons.append(f"training source {src_path} recorded without a hash")
        elif sha256_file(src_path) != src_hash:
            reasons.append(f"training source {src_path} changed since certification")
    return (not reasons), reasons, data


def position_key(fen: str) -> str:
    """Position identity: piece placement, side to move, castling, en passant.

    Halfmove clock and fullmove number are excluded because they do not change the
    position's identity for training/evaluation contamination purposes.

    The en-passant field is canonicalized by LEGALITY (S12-F04): python-chess's
    default ``fen()`` spelling only omits an unusable ep square, so the
    legal-ep and standard-ep spellings of one position previously produced two
    different keys and were never collapsed. Rebuilding the ep field the way
    ``Board.fen(en_passant="legal")`` does maps both spellings to one key.
    Malformed FENs fall back to the raw spelling.
    """
    fields = fen.strip().split()
    if len(fields) < 4:
        return fen.strip()
    try:
        import chess

        canon = chess.Board(fen).fen(en_passant="legal").split()
        if len(canon) >= 4:
            return f"{canon[0]} {canon[1]} {canon[2]} {canon[3]}"
    except Exception:
        pass
    placement, side, castling, ep = fields[0], fields[1], fields[2], fields[3]
    if ep == "-":
        ep = ""
    return f"{placement} {side} {castling} {ep}"


def _dedupe_position_fens(fens: list[str]) -> list[str]:
    """Collapse FEN spellings that denote the same position.

    The legal-ep and standard-ep spellings of one position must not be counted
    as two distinct plies (which inflated per-puzzle key counts).
    """
    seen: set[str] = set()
    out: list[str] = []
    for f in fens:
        key = position_key(f)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def get_puzzle_fens(row: dict[str, str]) -> list[str]:
    """Generate and return canonical FENs for every position along the puzzle solution move path."""
    fen = row.get("FEN")
    if not fen:
        return []
    fens = [fen]
    # Normalize the root position's en-passant square exactly like the generated
    # continuation FENs; an unnormalized root FEN produced false-negative
    # overlap misses (ZC-063).
    try:
        import chess as _chess_root

        _board_root = _chess_root.Board(fen)
        _legal = _board_root.fen(en_passant="legal")
        _fen = _board_root.fen(en_passant="fen")
        fens = [_legal] if _legal == _fen else [_legal, _fen]
    except Exception:
        fens = [fen]
    moves_str = row.get("Moves")
    if not moves_str:
        return _dedupe_position_fens(fens)

    # Primary: python-chess generates both legal-ep and standard FEN representations
    try:
        import chess

        board = chess.Board(fen)
        for m in moves_str.strip().split():
            try:
                mv = chess.Move.from_uci(m)
                if mv in board.legal_moves:
                    board.push(mv)
                    fen_ep = board.fen(en_passant="fen")
                    fens.append(fen_ep)
                    fen_std = board.fen()
                    if fen_std != fen_ep:
                        fens.append(fen_std)
                else:
                    break
            except Exception:
                break
        return _dedupe_position_fens(fens)
    except Exception:
        pass

    # Fallback to zeropawn_cpp if python-chess is not available
    try:
        import zeropawn_cpp

        game = zeropawn_cpp.ChessGame(fen)
        for m in moves_str.strip().split():
            if not game.is_legal(m):
                break
            game.make_move_uci(m)
            fens.append(game.get_fen())
        return _dedupe_position_fens(fens)
    except Exception:
        pass
    return _dedupe_position_fens(fens)


def _extract_key_val(row: dict[str, str], key: str) -> str:
    k_lower = key.lower()
    val = ""
    if key in row:
        val = row[key]
    else:
        for rk, rv in row.items():
            if rk.lower() == k_lower:
                val = rv
                break
            if k_lower == "theme" and rk.lower() in ("themes", "theme"):
                val = rv
                break
    val_str = str(val).strip()
    if k_lower in ("theme", "themes") and " " in val_str:
        return val_str.split()[0]
    return val_str


def certified_subset(
    eval_rows: Sequence[dict[str, str]],
    train_ids: set[str],
    train_fens: set[str],
    max_puzzles: int | None = None,
    min_rating: int | None = None,
    max_rating: int | None = None,
    shard_keys: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Non-overlapping puzzles, deterministically sampled and stratified across shard keys."""
    candidates: list[dict[str, str]] = []
    for row in eval_rows:
        if row.get("PuzzleId") and row["PuzzleId"] in train_ids:
            continue
        puzzle_fens = get_puzzle_fens(row)
        if any(position_key(f) in train_fens for f in puzzle_fens):
            continue
        try:
            rating = int(float(row.get("Rating", "")))
        except (TypeError, ValueError):
            continue
        if min_rating is not None and rating < min_rating:
            continue
        if max_rating is not None and rating > max_rating:
            continue
        candidates.append(row)

    # Deterministic order: by rating then puzzle id, so the selection is reproducible.
    candidates.sort(key=lambda r: (int(float(r["Rating"])), r.get("PuzzleId", "")))

    if max_puzzles is not None and max_puzzles <= 0:
        return []

    if max_puzzles is None or len(candidates) <= max_puzzles:
        return candidates

    # ZC-108 / PUZZLE-02: Partition across shard keys to preserve stratified sampling
    if shard_keys:
        strata: dict[tuple[str, ...], list[dict[str, str]]] = {}
        for row in candidates:
            s_key = tuple(_extract_key_val(row, k) for k in shard_keys)
            strata.setdefault(s_key, []).append(row)

        total_candidates = len(candidates)
        # Largest remainder method for proportional allocation
        allocations: dict[tuple[str, ...], int] = {}
        remainders: list[tuple[float, tuple[str, ...]]] = []
        allocated_total = 0

        for s_key, s_rows in strata.items():
            quota = max_puzzles * (len(s_rows) / float(total_candidates))
            base = min(len(s_rows), int(quota))
            allocations[s_key] = base
            allocated_total += base
            remainders.append((quota - base, s_key))

        remainder_slots = max_puzzles - allocated_total
        remainders.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for _, s_key in remainders:
            if remainder_slots <= 0:
                break
            if allocations[s_key] < len(strata[s_key]):
                allocations[s_key] += 1
                remainder_slots -= 1

        selected: list[dict[str, str]] = []
        for s_key in sorted(strata.keys()):
            s_rows = strata[s_key]
            n_s = allocations.get(s_key, 0)
            if n_s >= len(s_rows):
                selected.extend(s_rows)
            elif n_s > 0:
                step = len(s_rows) / float(n_s)
                selected.extend([s_rows[int(i * step)] for i in range(n_s)])

        selected.sort(key=lambda r: (int(float(r["Rating"])), r.get("PuzzleId", "")))
        return selected

    step = len(candidates) / float(max_puzzles)
    return [candidates[int(i * step)] for i in range(max_puzzles)]

