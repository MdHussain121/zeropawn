"""Stockfish Soundness Evaluation for Candidate Opening Moves.

Evaluates candidate moves with normalized perspective:
- Position P: side to move is M.
- Candidate move m produces child position P' where opponent O is to move.
- When Stockfish evaluates child P', Stockfish returns evaluation from O's perspective.
- Moving player's evaluation is:
    score_mover = -score_child
- Mate scores:
    If child position P' has mate in +k (O mates M): score_mover = -10000.0 (mover lost)
    If child position P' has mate in -k (M mates O): score_mover = +10000.0 (mover won)
- Soundness threshold:
    score_mover >= -30.0 centipawns (-0.30 pawns)

Includes a disk-backed resumable cache to eliminate redundant engine queries.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import chess
from python.data.stockfish_eval import DEFAULT_STOCKFISH_PATH, StockfishEvaluator

logger = logging.getLogger(__name__)

DEFAULT_CACHE_PATH = Path("data/openings/stockfish_eval_cache.json")
MIN_SOUNDNESS_NODES: int = 50000


class StockfishSoundnessEvaluator:
    """Evaluates opening candidate moves against allowable centipawn drop (ZC-065)."""

    def __init__(
        self,
        stockfish_path: Union[str, Path] = DEFAULT_STOCKFISH_PATH,
        soundness_threshold_cp: Optional[float] = None,
        allowable_drop_cp: float = 50.0,
        nodes: int = MIN_SOUNDNESS_NODES,
        threads: int = 1,
        hash_mb: int = 32,
        cache_path: Optional[Union[str, Path]] = DEFAULT_CACHE_PATH,
    ) -> None:
        self.stockfish_path = Path(stockfish_path)
        self.soundness_threshold_cp = soundness_threshold_cp
        self.allowable_drop_cp = allowable_drop_cp
        self.nodes = max(MIN_SOUNDNESS_NODES, int(nodes))
        self.threads = threads
        self.hash_mb = hash_mb
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: Dict[str, Dict[str, Any]] = {}
        self._load_cache()

        self._evaluator: Optional[StockfishEvaluator] = None

    def _load_cache(self) -> None:
        if self.cache_path and self.cache_path.is_file():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
                logger.info(
                    "Loaded %d evaluations from Stockfish cache at %s",
                    len(self.cache),
                    self.cache_path,
                )
            except Exception as e:
                logger.warning("Could not load Stockfish cache: %s", e)
                self.cache = {}

    def _save_cache(self) -> None:
        if self.cache_path:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, "w", encoding="utf-8") as f:
                    json.dump(self.cache, f, indent=2)
            except Exception as e:
                logger.warning("Failed to save Stockfish cache: %s", e)

    def _get_evaluator(self) -> StockfishEvaluator:
        if self._evaluator is None or not self._evaluator.is_alive():
            if self._evaluator is not None:
                try:
                    self._evaluator.close()
                except Exception:
                    pass
            self._evaluator = StockfishEvaluator(
                stockfish_path=self.stockfish_path,
                threads=self.threads,
                hash_mb=self.hash_mb,
            )
        return self._evaluator

    def _evaluate_fen(
        self,
        fen: str,
        nodes: int,
        timeout: float = 15.0,
    ) -> Tuple[Optional[float], Optional[int]]:
        """Evaluate a FEN position with Stockfish; returns (cp, mate) from side-to-move perspective."""
        evaluator = self._get_evaluator()
        if hasattr(evaluator, "clear_hash"):
            evaluator.clear_hash()
        evaluator.flush_queue()
        evaluator._send_cmd(f"position fen {fen}")
        evaluator._send_cmd(f"go nodes {nodes}")

        cp: Optional[float] = None
        mate: Optional[int] = None
        bestmove_received = False
        start = time.monotonic()

        while time.monotonic() - start < timeout:
            if not evaluator.is_alive() and evaluator._line_queue.empty():
                break
            remaining = max(0.05, timeout - (time.monotonic() - start))
            line_str = evaluator._readline(timeout=min(0.2, remaining))
            if line_str is None:
                if not evaluator.is_alive() and evaluator._line_queue.empty():
                    break
                continue
            # Aspiration-window bounds are not the position's score: a
            # `score cp X upperbound` line only proves the true score is below X,
            # so recording it as exact biased soundness both ways (ZC-069).
            if "upperbound" in line_str or "lowerbound" in line_str:
                continue
            if "score cp" in line_str:
                parts = line_str.split()
                try:
                    idx = parts.index("cp")
                    cp = float(parts[idx + 1])
                    mate = None
                except (ValueError, IndexError):
                    pass
            elif "score mate" in line_str:
                parts = line_str.split()
                try:
                    idx = parts.index("mate")
                    mate = int(parts[idx + 1])
                    cp = 10000.0 if mate > 0 else -10000.0
                except (ValueError, IndexError):
                    pass
            if line_str.startswith("bestmove"):
                bestmove_received = True
                break

        if not bestmove_received:
            evaluator.recover_from_timeout()
            return None, None

        return cp, mate

    def evaluate_candidate_move(
        self,
        parent_board: chess.Board,
        move: chess.Move,
        nodes: Optional[int] = None,
        timeout: float = 15.0,
        parent_eval_cp: Optional[float] = None,
        retries: int = 1,
    ) -> Tuple[Optional[float], Optional[int], Optional[bool]]:
        """Evaluate a candidate move from parent_board.

        Returns:
            (score_mover_cp, mate_dist_for_mover, is_sound)
            If Stockfish evaluation fails (timeout/crash/no bestmove),
            returns (None, None, None) (ZC-066). Caching is skipped for failed evaluations.

            Soundness is the centipawn-drop test relative to the parent
            (parent_score - child_score <= allowable_drop_cp). When
            ``soundness_threshold_cp`` is provided, the resulting score must
            also clear that absolute bar; it is None by default, so the
            historical drop-only contract is unchanged.
        """
        if move not in parent_board.legal_moves:
            raise ValueError(f"Move {move.uci()} is not legal in {parent_board.fen()}")

        nodes_budget = max(MIN_SOUNDNESS_NODES, nodes if nodes is not None else self.nodes)
        # The threshold is part of the cached answer: `sound` is computed against
        # ``allowable_drop_cp``, so a different threshold must not reuse the
        # previous verdict (ZC-070).
        cache_key = (
            f"{parent_board.epd(en_passant='pawns')}_{parent_board.halfmove_clock}"
            f"_{move.uci()}_{nodes_budget}"
        )

        if cache_key in self.cache:
            entry = self.cache[cache_key]
            # `sound` was computed against the threshold in force when it was
            # stored. A different ``allowable_drop_cp`` must not reuse that
            # verdict, so the entry is recomputed instead (ZC-070).
            if (
                "allowable_drop_cp" not in entry
                or entry.get("allowable_drop_cp") != self.allowable_drop_cp
                or "soundness_threshold_cp" not in entry
                or entry.get("soundness_threshold_cp") != self.soundness_threshold_cp
            ):
                self.cache.pop(cache_key, None)
            else:
                cp = entry["cp"]
                mate = entry.get("mate")
                sound = entry["sound"]
                return cp, mate, sound

        # Resolve parent position score for drop measurement (ZC-065)
        if parent_eval_cp is None:
            parent_cache_key = f"{parent_board.epd(en_passant='pawns')}_{parent_board.halfmove_clock}_pos_{nodes_budget}"
            if parent_cache_key in self.cache:
                parent_eval_cp = self.cache[parent_cache_key]["cp"]
            else:
                p_cp, p_mate = None, None
                for _ in range(retries + 1):
                    p_cp, p_mate = self._evaluate_fen(parent_board.fen(), nodes=nodes_budget, timeout=timeout)
                    if p_cp is not None or p_mate is not None:
                        break
                if p_cp is None and p_mate is None:
                    # Failed parent evaluation -> return unknown (ZC-066)
                    return None, None, None
                parent_eval_cp = p_cp if p_cp is not None else (10000.0 if p_mate and p_mate > 0 else -10000.0)
                self._cache_result(parent_cache_key, parent_eval_cp, p_mate, True)

        # Construct child board
        child = parent_board.copy(stack=False)
        child.push(move)

        # If child board is checkmate, mover wins immediately!
        if child.is_checkmate():
            cp = 10000.0
            mate = 1
            sound = True
            self._cache_result(cache_key, cp, mate, sound)
            return cp, mate, sound

        if child.is_stalemate() or child.is_insufficient_material():
            cp = 0.0
            mate = None
            drop = parent_eval_cp - cp
            sound = drop <= self.allowable_drop_cp and (
                self.soundness_threshold_cp is None
                or cp >= self.soundness_threshold_cp
            )
            self._cache_result(cache_key, cp, mate, sound)
            return cp, mate, sound

        # Query Stockfish on child position with retry support (ZC-066)
        child_cp, child_mate = None, None
        for _ in range(retries + 1):
            child_cp, child_mate = self._evaluate_fen(child.fen(), nodes=nodes_budget, timeout=timeout)
            if child_cp is not None or child_mate is not None:
                break

        # If evaluation failed (timeout/crash/no bestmove), return unknown (ZC-066)
        if child_cp is None and child_mate is None:
            return None, None, None

        # Convert perspective: mover score is -child score!
        if child_mate is not None:
            # If child has mate in +k, opponent mates mover: mover mate is -k!
            # If child has mate in -k, mover mates opponent: mover mate is +k!
            mate_for_mover = -child_mate
            score_mover_cp = 10000.0 if mate_for_mover > 0 else -10000.0
        else:
            mate_for_mover = None
            score_mover_cp = -child_cp

        # Measure soundness against parent position evaluation drop (ZC-065).
        # Re-evaluate borderline positions near allowable_drop_cp at 4x nodes (ZC-155).
        eval_drop = parent_eval_cp - score_mover_cp
        if child_mate is None and abs(eval_drop - self.allowable_drop_cp) < 25.0:
            deep_cp, deep_mate = self._evaluate_fen(
                child.fen(), nodes=nodes_budget * 4, timeout=timeout
            )
            if deep_mate is not None:
                mate_for_mover = -deep_mate
                score_mover_cp = 10000.0 if mate_for_mover > 0 else -10000.0
            elif deep_cp is not None:
                score_mover_cp = -deep_cp
            eval_drop = parent_eval_cp - score_mover_cp
        # Both conditions matter: a small drop still lands unsound when the
        # resulting position is below the absolute soundness bar (ZC-152).
        is_sound = eval_drop <= self.allowable_drop_cp and (
            self.soundness_threshold_cp is None
            or score_mover_cp >= self.soundness_threshold_cp
        )

        self._cache_result(cache_key, score_mover_cp, mate_for_mover, is_sound)
        return score_mover_cp, mate_for_mover, is_sound

    def _cache_result(self, key: str, cp: float, mate: Optional[int], sound: bool) -> None:
        self.cache[key] = {
            "cp": cp,
            "mate": mate,
            "sound": sound,
            "allowable_drop_cp": self.allowable_drop_cp,
            "soundness_threshold_cp": self.soundness_threshold_cp,
            "timestamp": time.time(),
        }
        # Periodically persist cache
        if len(self.cache) % 10 == 0:
            self._save_cache()

    def evaluate_corpus_positions(
        self,
        corpus: Any,
        max_positions: Optional[int] = None,
        max_moves_per_pos: int = 5,
        nodes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Evaluate unevaluated candidate moves in the opening corpus."""
        evaluated_moves = 0
        sound_moves_found = 0
        positions_processed = 0

        for key, pos in corpus.positions.items():
            if max_positions is not None and positions_processed >= max_positions:
                break

            board = chess.Board(pos.fen)
            moves_to_eval = list(pos.moves.keys())[:max_moves_per_pos]

            # Pre-evaluate parent board once for the position if any moves need evaluation
            needs_eval = any(not pos.moves[u].stockfish_evaluated for u in moves_to_eval)
            parent_eval_cp: Optional[float] = None
            if needs_eval:
                nodes_budget = max(MIN_SOUNDNESS_NODES, nodes if nodes is not None else self.nodes)
                parent_cache_key = f"{board.epd(en_passant='pawns')}_{board.halfmove_clock}_pos_{nodes_budget}"
                if parent_cache_key in self.cache:
                    parent_eval_cp = self.cache[parent_cache_key]["cp"]
                else:
                    p_cp, p_mate = self._evaluate_fen(board.fen(), nodes=nodes_budget)
                    if p_cp is not None or p_mate is not None:
                        parent_eval_cp = p_cp if p_cp is not None else (10000.0 if p_mate and p_mate > 0 else -10000.0)
                        self._cache_result(parent_cache_key, parent_eval_cp, p_mate, True)

            for uci in moves_to_eval:
                ev = pos.moves[uci]
                if ev.stockfish_evaluated:
                    continue

                try:
                    move = chess.Move.from_uci(uci)
                    if move in board.legal_moves:
                        cp, mate, is_sound = self.evaluate_candidate_move(
                            board, move, nodes=nodes, parent_eval_cp=parent_eval_cp
                        )
                        if is_sound is None:
                            # Evaluation failed/timed out: leave pending, do NOT mark evaluated or rejected (ZC-066)
                            logger.warning("Failed evaluation for move %s in %s; left pending", uci, pos.fen)
                            continue
                        ev.stockfish_cp = cp
                        ev.stockfish_mate = mate
                        ev.stockfish_sound = is_sound
                        ev.stockfish_evaluated = True
                        evaluated_moves += 1
                        if is_sound:
                            sound_moves_found += 1
                except Exception as e:
                    logger.warning("Failed to evaluate %s in %s: %s", uci, pos.fen, e)

            positions_processed += 1

        self._save_cache()
        corpus.update_qualification_status()

        return {
            "positions_processed": positions_processed,
            "moves_evaluated": evaluated_moves,
            "sound_moves_found": sound_moves_found,
            "cache_size": len(self.cache),
        }

    def close(self) -> None:
        self._save_cache()
        if self._evaluator is not None:
            self._evaluator.close()
            self._evaluator = None

    def __enter__(self) -> StockfishSoundnessEvaluator:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
