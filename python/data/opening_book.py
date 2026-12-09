"""Runtime Opening Book Implementation for ZeroPawn.

Provides fast, in-memory opening book lookups with configurable selection policies:
- `frequency`: Sample proportionally to master-game frequency.
- `score`: Sample or select according to Stockfish soundness evaluations.
- `weighted_blend`: Balanced combination of frequency and engine score.
- `uniform`: Uniform random selection among all qualified book moves.
- `best`: Deterministic selection of the top-ranked qualified move.

Invariants:
- Selected move is strictly validated against current legal moves.
- Transpositions with identical board states resolve to the same canonical book entry.
- Clean fallback to MCTS / neural search when position is outside book or beyond max depth.
- Reproducible seeded random generator for matches and tournaments.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import chess

logger = logging.getLogger(__name__)

DEFAULT_BOOK_PATH = Path("data/openings/curated_book.json")

# In-memory cache of parsed (positions, metadata) keyed by (resolved_path, mtime)
# Prevents duplicate disk reads and redundant log spam across concurrent workers
_BOOK_CACHE: Dict[Tuple[str, float], Tuple[Dict[str, Any], Dict[str, Any]]] = {}
_BOOK_CACHE_MAX_ENTRIES = 32


def _resolve_book_path(book_path: Union[str, Path]) -> Path:
    path = Path(book_path)
    if not path.is_file() and not path.is_absolute():
        try:
            from python.cli.common import REPO_ROOT

            if (REPO_ROOT / path).is_file():
                return REPO_ROOT / path
        except Exception:
            pass
    return path


def _is_non_chess_game(board_or_fen: Any) -> bool:
    return type(board_or_fen).__name__ == "Connect4" or (
        hasattr(board_or_fen, "encode_state") and not hasattr(board_or_fen, "get_fen")
    )


class OpeningBook:
    """In-memory opening book index with configurable move selection."""

    def __init__(
        self,
        book_path: Union[str, Path] = DEFAULT_BOOK_PATH,
        policy: str = "frequency",
        max_depth_plies: int = 24,
        temperature: float = 1.0,
        seed: Optional[int] = None,
        enabled: bool = True,
    ) -> None:
        self.book_path = _resolve_book_path(book_path)
        self.policy = policy.lower()
        self.max_depth_plies = max_depth_plies
        self.temperature = max(1e-4, float(temperature))
        self.enabled = enabled
        self.rng = random.Random(seed)

        self.positions: Dict[str, Dict[str, Any]] = {}
        self.metadata: Dict[str, Any] = {}
        # Polyglot (.bin) reader; mutually exclusive with the JSON index.
        self._polyglot: Optional[Any] = None
        if self.book_path.is_file():
            self.load(self.book_path)
        else:
            # Loud, not silent (adoption ADP-08): an ENABLED book with no file
            # used to look armed while lookup() always returned None, so
            # OwnBook quietly did nothing.
            logger.warning(
                "Opening book enabled but no book file at %s; book moves are NOT "
                "available (point BookFile at a JSON catalog or a Polyglot .bin)",
                self.book_path,
            )

    @property
    def available(self) -> bool:
        """True when the book can actually produce a move."""
        return bool(self.positions) or self._polyglot is not None

    def close(self) -> None:
        """Release an open Polyglot reader (no-op for the JSON index)."""
        if self._polyglot is not None:
            try:
                self._polyglot.close()
            except Exception:  # pragma: no cover - defensive
                logger.debug("Polyglot reader close failed", exc_info=True)
            self._polyglot = None

    @staticmethod
    def _is_polyglot_path(path: Path) -> bool:
        return path.suffix.lower() in (".bin", ".polyglot")

    def load(self, book_path: Union[str, Path]) -> None:
        """Load curated opening book from JSON file.

        Supports both the `positions` schema (canonical position -> moves dict)
        and the `lines` / line-catalog schema (list of opening sequences indexed
        by replaying from the initial position).
        """
        self.book_path = _resolve_book_path(book_path)
        if self._is_polyglot_path(self.book_path):
            self._load_polyglot(self.book_path)
            return
        if self.book_path.is_file():
            try:
                cache_key = (str(self.book_path.resolve()), self.book_path.stat().st_mtime)
                if cache_key in _BOOK_CACHE:
                    cached_pos, cached_meta = _BOOK_CACHE[cache_key]
                    self.positions = copy.deepcopy(cached_pos)
                    self.metadata = copy.deepcopy(cached_meta)
                    return
            except Exception:
                cache_key = None
        else:
            cache_key = None

        with open(self.book_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Normalise top-level list to a dict with a `lines` key.
        if isinstance(data, list):
            data = {"lines": data}

        if "lines" in data:
            # Build in-memory index from line-catalog by replaying each line
            # from the initial board position.
            self.positions = {}
            for item in data.get("lines", []):
                uci_moves = item.get("uci", [])
                if not uci_moves:
                    continue
                eco = item.get("eco")
                name = item.get("name")
                count = item.get("count", 1)
                board = chess.Board()
                for ply, uci_str in enumerate(uci_moves):
                    try:
                        move = chess.Move.from_uci(uci_str)
                    except Exception:
                        # Skip invalid UCI strings in the catalog.
                        break
                    key = board.epd(en_passant="pawns")
                    if key not in self.positions:
                        self.positions[key] = {
                            "canonical_key": key,
                            "fen": board.fen(),
                            "side_to_move": bool(board.turn == chess.WHITE),
                            "ply": ply,
                            "eco": eco,
                            "opening_name": name,
                            "moves": {},
                        }
                    # Preserve or accumulate frequency across lines.
                    moves_dict = self.positions[key]["moves"]
                    existing = moves_dict.get(uci_str)
                    if existing is None:
                        moves_dict[uci_str] = {
                            "uci": uci_str,
                            "frequency": int(count),
                            "stockfish_cp": item.get("stockfish_cp"),
                            "qualification": "frequency",
                        }
                    else:
                        # Sum frequencies across lines, consistent with OpeningCorpus (ZC-276).
                        existing["frequency"] = existing.get("frequency", 0) + int(count)
                        if item.get("stockfish_cp") is not None:
                            existing["stockfish_cp"] = item["stockfish_cp"]
                    board.push(move)
            self.metadata = data.get("summary", {})
        else:
            # "positions" schema (or unknown schema — same defaults apply).
            self.metadata = data.get("summary", {})
            self.positions = data.get("positions", {})

        if cache_key is not None:
            if len(_BOOK_CACHE) >= _BOOK_CACHE_MAX_ENTRIES:
                _BOOK_CACHE.clear()
            _BOOK_CACHE[cache_key] = (copy.deepcopy(self.positions), copy.deepcopy(self.metadata))

        logger.info(
            "Loaded OpeningBook from %s (%d positions indexed)",
            self.book_path,
            len(self.positions),
        )

    def _load_polyglot(self, path: Path) -> None:
        """Open a Polyglot (.bin) book through python-chess.

        Polyglot has its own 781-entry Zobrist table, so it cannot share the
        JSON catalog's EPD keys. The FORMAT is a published fact; this is a thin
        adapter over an existing dependency — no GPL source is vendored into
        ZeroPawn's native core.
        """
        try:
            import chess.polyglot
        except ImportError as exc:  # pragma: no cover - python-chess ships it
            raise ValueError("Polyglot book support requires python-chess") from exc
        if not path.is_file():
            logger.warning("Polyglot book not found at %s", path)
            return
        self._polyglot = chess.polyglot.open_reader(str(path))
        # A .bin must not be shadowed by positions left over from a JSON load.
        self.positions = {}
        self.metadata = {
            "format": "polyglot",
            "path": str(path),
            "entries": getattr(self._polyglot, "num_entries", None),
        }
        logger.info("Loaded Polyglot opening book from %s", path)

    def _lookup_polyglot(
        self, board: chess.Board
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Pick one move from the Polyglot book for `board`."""
        if self._polyglot is None:
            return None
        entry = None
        if self.policy == "best":
            # Deterministic: heaviest weight wins.
            best_weight = None
            for candidate in self._polyglot.find_all(board):
                weight = int(getattr(candidate, "weight", 0))
                if best_weight is None or weight > best_weight:
                    entry = candidate
                    best_weight = weight
        else:
            # frequency / score / weighted_blend / uniform all reduce to
            # Polyglot's own weight-proportional choice. python-chess RAISES
            # IndexError when the position is absent (it does not return None),
            # so an uncaught miss would look like an engine bug instead of
            # "position is not in book".
            try:
                entry = self._polyglot.weighted_choice(board)
            except IndexError:
                return None
        if entry is None or entry.move is None:
            return None
        uci = entry.move.uci()
        if uci not in {move.uci() for move in board.legal_moves}:
            return None
        weight = int(getattr(entry, "weight", 0))
        return uci, {
            "source": "polyglot",
            "policy": self.policy,
            "weight": weight,
            "learn": int(getattr(entry, "learn", 0)),
            "move_metadata": {"uci": uci, "frequency": weight, "qualification": "polyglot"},
        }

    def is_in_book(self, board_or_fen: Union[chess.Board, str, Any]) -> bool:
        """Check whether the given position exists in the book."""
        if not self.enabled or _is_non_chess_game(board_or_fen):
            return False
        if self._polyglot is not None:
            board, ply = self._get_board_and_ply(board_or_fen)
            if ply >= self.max_depth_plies:
                return False
            return self._polyglot.get(board) is not None
        key = self._canonical_key(board_or_fen)
        return key in self.positions and bool(self.positions[key].get("moves"))

    def _canonical_key(self, board_or_fen: Union[chess.Board, str, Any]) -> str:
        """Extract canonical position key from chess.Board, FEN string, or C++ ChessGame."""
        board, _ = self._get_board_and_ply(board_or_fen)
        return board.epd(en_passant="pawns")

    def _get_board_and_ply(
        self, board_or_fen: Union[chess.Board, str, Any]
    ) -> Tuple[chess.Board, int]:
        """Convert input to a python-chess Board and determine current ply count."""
        if isinstance(board_or_fen, chess.Board):
            return board_or_fen, board_or_fen.ply()
        if isinstance(board_or_fen, str):
            board = chess.Board(board_or_fen)
            return board, board.ply()
        if hasattr(board_or_fen, "get_fen"):
            board = chess.Board(board_or_fen.get_fen())
            ply = getattr(board_or_fen, "history_len", lambda: board.ply())()
            return board, ply
        if _is_non_chess_game(board_or_fen):
            raise ValueError(f"Opening book does not support {type(board_or_fen).__name__} game states")
        raise TypeError(f"Unsupported board representation: {type(board_or_fen)}")

    def get_move(
        self,
        board_or_fen: Union[chess.Board, str, Any],
        rng: Optional[random.Random] = None,
    ) -> Optional[chess.Move]:
        """Look up opening move and return a python-chess Move (or None)."""
        res = self.lookup(board_or_fen, rng=rng)
        if res is None:
            return None
        chosen_uci, _ = res
        return chess.Move.from_uci(chosen_uci)

    def lookup(
        self,
        board_or_fen: Union[chess.Board, str, Any],
        current_ply: Optional[int] = None,
        rng: Optional[random.Random] = None,
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Look up opening move for position.

        Returns:
            (best_move_uci, metadata) or None if no book move qualifies.
        """
        if not self.enabled or not self.available or _is_non_chess_game(board_or_fen):
            return None

        board, ply = self._get_board_and_ply(board_or_fen)
        ply_to_check = current_ply if current_ply is not None else ply
        if ply_to_check >= self.max_depth_plies:
            return None

        if self._polyglot is not None:
            return self._lookup_polyglot(board)

        key = board.epd(en_passant="pawns")
        if key not in self.positions:
            return None

        pos_data = self.positions[key]
        moves_dict = pos_data.get("moves", {})
        if not moves_dict:
            return None

        # Filter strictly for currently legal moves
        legal_ucis = {m.uci(): m for m in board.legal_moves}
        candidate_moves: List[Tuple[str, Dict[str, Any]]] = []

        for uci, ev in moves_dict.items():
            if uci in legal_ucis:
                candidate_moves.append((uci, ev))

        if not candidate_moves:
            return None

        # Apply selection policy (using per-game/per-caller rng if provided for thread safety)
        chosen_uci, chosen_meta = self._select_move(candidate_moves, rng=rng)

        result_meta = {
            "source": "opening_book",
            "policy": self.policy,
            "eco": pos_data.get("eco"),
            "opening_name": pos_data.get("opening_name"),
            "candidate_count": len(candidate_moves),
            "move_metadata": chosen_meta,
        }
        return chosen_uci, result_meta

    def _select_move(
        self,
        candidates: List[Tuple[str, Dict[str, Any]]],
        rng: Optional[random.Random] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Select a move from legal candidates according to self.policy."""
        active_rng = rng if rng is not None else self.rng
        if len(candidates) == 1:
            return candidates[0]

        policy = self.policy

        # Neutral prior for un-evaluated moves (ZC-192):
        # Prevent un-evaluated moves from being preferred over evaluated negative moves.
        evaluated_cps = [
            float(ev["stockfish_cp"])
            for _, ev in candidates
            if ev.get("stockfish_cp") is not None
        ]
        neutral_cp = min(0.0, min(evaluated_cps)) if evaluated_cps else 0.0

        if policy == "best":
            # Highest frequency, tiebreak by stockfish_cp (with neutral prior for unevaluated)
            candidates_sorted = sorted(
                candidates,
                key=lambda x: (
                    x[1].get("frequency", 0),
                    float(x[1]["stockfish_cp"])
                    if x[1].get("stockfish_cp") is not None
                    else neutral_cp,
                ),
                reverse=True,
            )
            return candidates_sorted[0]

        if policy == "uniform":
            return active_rng.choice(candidates)

        if policy == "score":
            # Softmax over Stockfish scores with neutral prior
            scores = []
            for _, ev in candidates:
                cp = ev.get("stockfish_cp")
                if cp is None:
                    cp = neutral_cp
                else:
                    cp = float(cp)
                scores.append(cp / (100.0 * self.temperature))
            max_s = max(scores)
            exp_scores = [math.exp(s - max_s) for s in scores]
            total_exp = sum(exp_scores)
            weights = [s / total_exp for s in exp_scores]
            return active_rng.choices(candidates, weights=weights, k=1)[0]

        if policy == "weighted_blend":
            # 50% frequency weight, 50% score weight
            freqs = [float(ev.get("frequency", 1)) for _, ev in candidates]
            tot_freq = sum(freqs) or 1.0
            norm_freqs = [f / tot_freq for f in freqs]

            scores = [
                float(ev["stockfish_cp"]) if ev.get("stockfish_cp") is not None else neutral_cp
                for _, ev in candidates
            ]
            max_s = max(scores)
            exp_scores = [math.exp((s - max_s) / (100.0 * self.temperature)) for s in scores]
            tot_exp = sum(exp_scores) or 1.0
            norm_scores = [s / tot_exp for s in exp_scores]

            blended_weights = [0.5 * nf + 0.5 * ns for nf, ns in zip(norm_freqs, norm_scores)]
            return active_rng.choices(candidates, weights=blended_weights, k=1)[0]

        # Default: frequency-weighted selection
        freqs = [float(ev.get("frequency", 1)) for _, ev in candidates]
        tot_f = sum(freqs)
        if tot_f <= 0:
            return active_rng.choice(candidates)
        weights = [f / tot_f for f in freqs]
        return active_rng.choices(candidates, weights=weights, k=1)[0]
