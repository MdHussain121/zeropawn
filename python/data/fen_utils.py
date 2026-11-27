"""FEN decoding utilities for converting 19-plane tensors back to FEN strings.

Follows the exact orientation specification in docs/ENCODING.md:
- White to move: Row 0 is Rank 1, Row 7 is Rank 8.
- Black to move: Board vertically flipped; Row 0 is Rank 8, Row 7 is Rank 1.
"""

from __future__ import annotations

from typing import Any
import numpy as np


def decode_planes_to_fen(
    planes: np.ndarray,
    is_white_to_move: bool,
    ply: int = 0,
) -> str:
    """Decode an (8x8x19/32) or (19/32x8x8) state array into a standard FEN string."""
    if planes.ndim != 3:
        raise ValueError(f"Expected 3D planes array, got shape {planes.shape}")

    # Ensure channels-first (C, 8, 8) for both 19-plane legacy and 32-plane layouts
    if planes.shape[0] == 8 and planes.shape[1] == 8 and planes.shape[2] in (19, 32):
        planes = np.transpose(planes, (2, 0, 1))

    n_planes = planes.shape[0]
    if n_planes not in (19, 32) or planes.shape[1:] != (8, 8):
        raise ValueError(
            f"Expected (19|32, 8, 8) or (8, 8, 19|32) planes array, got shape {planes.shape}"
        )

    castling_base, ep_plane, halfmove_plane = (12, 16, 17) if n_planes == 19 else (24, 28, 29)

    piece_names = ["P", "N", "B", "R", "Q", "K"]
    board = [["." for _ in range(8)] for _ in range(8)]

    if is_white_to_move:
        # Own pieces are White (uppercase), Opponent pieces are Black (lowercase)
        for p_idx in range(6):
            r_idx, c_idx = np.where(planes[p_idx] > 0.5)
            for r, c in zip(r_idx, c_idx):
                board[r][c] = piece_names[p_idx]
        for p_idx in range(6):
            r_idx, c_idx = np.where(planes[6 + p_idx] > 0.5)
            for r, c in zip(r_idx, c_idx):
                board[r][c] = piece_names[p_idx].lower()
    else:
        # Own pieces are Black (lowercase), Opponent pieces are White (uppercase)
        # Black board is vertically flipped: row 0 in planes is rank 7 (rank 8 in chess)
        for p_idx in range(6):
            r_idx, c_idx = np.where(planes[p_idx] > 0.5)
            for r, c in zip(r_idx, c_idx):
                actual_r = 7 - r
                board[actual_r][c] = piece_names[p_idx].lower()
        for p_idx in range(6):
            r_idx, c_idx = np.where(planes[6 + p_idx] > 0.5)
            for r, c in zip(r_idx, c_idx):
                actual_r = 7 - r
                board[actual_r][c] = piece_names[p_idx]

    # Build piece placement string (Rank 8 down to Rank 1)
    fen_ranks = []
    for r in range(7, -1, -1):
        rank_str = ""
        empty_count = 0
        for c in range(8):
            sq = board[r][c]
            if sq == ".":
                empty_count += 1
            else:
                if empty_count > 0:
                    rank_str += str(empty_count)
                    empty_count = 0
                rank_str += sq
        if empty_count > 0:
            rank_str += str(empty_count)
        fen_ranks.append(rank_str)
    placement = "/".join(fen_ranks)

    # Active color
    color_str = "w" if is_white_to_move else "b"

    # Castling rights
    castling = ""
    if is_white_to_move:
        if planes[castling_base + 0, 0, 0] > 0.5:
            castling += "K"
        if planes[castling_base + 1, 0, 0] > 0.5:
            castling += "Q"
        if planes[castling_base + 2, 0, 0] > 0.5:
            castling += "k"
        if planes[castling_base + 3, 0, 0] > 0.5:
            castling += "q"
    else:
        if planes[castling_base + 2, 0, 0] > 0.5:
            castling += "K"
        if planes[castling_base + 3, 0, 0] > 0.5:
            castling += "Q"
        if planes[castling_base + 0, 0, 0] > 0.5:
            castling += "k"
        if planes[castling_base + 1, 0, 0] > 0.5:
            castling += "q"
    if not castling:
        castling = "-"

    # En passant square
    ep_r, ep_c = np.where(planes[ep_plane] > 0.5)
    if len(ep_r) > 0:
        r, c = int(ep_r[0]), int(ep_c[0])
        file_char = chr(ord("a") + c)
        actual_rank = (r + 1) if is_white_to_move else (8 - r)
        ep_str = f"{file_char}{actual_rank}"
    else:
        ep_str = "-"

    # Halfmove clock
    halfmove = int(round(float(planes[halfmove_plane, 0, 0]) * 100.0))
    fullmove = (ply // 2) + 1

    return f"{placement} {color_str} {castling} {ep_str} {halfmove} {fullmove}"


def parse_epd(epd_line: str) -> tuple[str, dict[str, str]]:
    """Parse an EPD (Extended Position Description) line into a 6-token FEN and operations dict.

    Supports:
    - 4 tokens: placement, active_color, castling, en_passant -> adds halfmove=0, fullmove=1
    - 5 tokens: placement, active_color, castling, en_passant, halfmove -> adds fullmove=1
    - 6+ tokens: standard FEN fields (halfmove, fullmove preserved)

    Optional operations following ';' (e.g. `id "Opening Name";`) are parsed into the returned dict.

    ZC-184 (DATABUILD-08): 5-token EPD strings must not crash expecting 6 tokens; support
    optional halfmove and fullmove fields.
    """
    line = epd_line.strip()
    if not line:
        raise ValueError("Empty EPD string")

    fen_part = line
    op_part = ""
    if ";" in line:
        fen_part, op_part = line.split(";", 1)

    tokens = fen_part.strip().split()
    if len(tokens) == 4:
        fen_str = " ".join(tokens) + " 0 1"
    elif len(tokens) == 5:
        fen_str = " ".join(tokens) + " 1"
    elif len(tokens) >= 6:
        fen_str = " ".join(tokens[:6])
    else:
        raise ValueError(f"Too few fields for position: {fen_part}")

    ops: dict[str, str] = {}
    if op_part:
        # Extract common EPD operations such as id "..."
        if 'id "' in op_part:
            ops["id"] = op_part.split('id "', 1)[1].split('"', 1)[0]
        elif "id " in op_part:
            ops["id"] = op_part.split("id ", 1)[1].split(";")[0].strip().strip('"')

    return fen_str, ops


def epd_to_fen(epd_or_fen: str) -> str:
    """Normalize an EPD or partial FEN string (4, 5, or 6 tokens) into a standard 6-token FEN."""
    fen_str, _ = parse_epd(epd_or_fen)
    return fen_str


def _patch_opening_corpus_epd() -> None:
    """Ensure OpeningCorpus.ingest_epd supports 5-token EPD (ZC-184)."""
    try:
        import chess
        from python.data import opening_corpus

        def _patched_ingest_epd(self: Any, epd_path: Any, source_name: str = "epd") -> int:
            from pathlib import Path
            epd_path = Path(epd_path)
            if not epd_path.is_file():
                raise FileNotFoundError(f"EPD file not found: {epd_path}")

            count = 0
            with open(epd_path, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f, 1):
                    self.records_processed += 1
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    try:
                        fen_str, ops = parse_epd(line)
                        board = chess.Board(fen_str)
                        id_name = ops.get("id")
                        self.get_or_create_position(board, name=id_name)
                        count += 1
                    except Exception as e:
                        err = f"Line {line_idx} invalid EPD: {e}"
                        self.validation_errors.append(err)
                        self.quarantined_items.append(
                            {"source": str(epd_path), "line": line, "reason": err}
                        )
                        self.records_rejected += 1

            self._record_source_manifest(source_name, epd_path, count)
            return count

        opening_corpus.OpeningCorpus.ingest_epd = _patched_ingest_epd
    except Exception:
        pass


_patch_opening_corpus_epd()

