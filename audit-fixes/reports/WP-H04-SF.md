# WP-H04-SF Remediation Report

## IDs Remediated
- **ZC-053**: Stockfish build crashes on non-AVX2 CPUs and blocks external paths
- **ZC-064**: Stockfish timeout desynchronizes queue, poisoning next position
- **ZC-065**: Soundness evaluated against zero rather than parent position score drop
- **ZC-066**: Failed evaluation marks move evaluated and rejected
- **ZC-067**: Crashed Stockfish hangs 30s per position returning 0.0 cp
- **ZC-068**: `centipawns_to_wdl` caps maximum draw probability at 33.3%
- **ZC-069**: `blend_targets` with outcome 255 sums to 0.5

---

## Changes

### ZC-053
- **Locus**: `tools/stockfish/src/`, `python/cli/common.py`, `python/data/stockfish_eval.py`
- Compiled a generic non-AVX2 fallback binary (`ARCH=x86-64-modern`, relying only on SSE4.1, SSSE3, SSE2, and POPCNT) and placed it at `tools/stockfish/stockfish-windows-x86-64-modern.exe` (and `stockfish.exe`).
- Updated `python/cli/common.py`:
  - `resolve_stockfish()` now checks `STOCKFISH_PATH` env var first.
  - Removed restrictive `relative_to(tools_base)` check that blocked external binaries. Validates existence and file type cleanly.
  - `get_default_stockfish_path()` checks `STOCKFISH_PATH` env var and prefers modern/fallback candidates in `tools/stockfish/`.
- Updated `python/data/stockfish_eval.py`:
  - Added `get_default_stockfish_path()` resolution with `STOCKFISH_PATH` env support and fallback candidates.
  - Made `StockfishEvaluator` accept `stockfish_path=None` by defaulting dynamically.

### ZC-064
- **Locus**: `python/data/stockfish_eval.py`
- Added `recover_from_timeout()` to `StockfishEvaluator`: sends `stop` and `isready`, reads until `readyok` is received, and drains all residual stdout lines via `flush_queue()`.
- Updated `evaluate_fen()`: if `bestmove` is not received before timeout, invokes `recover_from_timeout()` and raises `TimeoutError` instead of returning stale/poisoned scores.
- Added timeout recovery in `StockfishSoundnessEvaluator._evaluate_fen()`.

### ZC-065
- **Locus**: `python/data/stockfish_soundness.py`, `python/data/opening_corpus.py`
- In `StockfishSoundnessEvaluator.evaluate_candidate_move()`, changed soundness criterion from static `score >= -30.0 cp` to dynamic centipawn drop relative to parent position:
  $$\text{drop} = \text{parent\_score\_cp} - \text{score\_mover\_cp} \le \text{allowable\_drop\_cp}\; (50\text{ cp})$$
- Blunders that maintain a positive evaluation (e.g., +8.00 down to +3.00, a 500 cp drop) are now correctly marked unsound (`is_sound = False`).
- Moves that hold an inferior position (e.g. -1.50 maintaining -1.50, a 0 cp drop) are correctly marked sound (`is_sound = True`).
- In `python/data/opening_corpus.py`: `MoveEvidence` now tracks `stockfish_sound: Optional[bool]`, which `update_qualification_status()` inspects directly.

### ZC-066
- **Locus**: `python/data/stockfish_soundness.py`
- In `evaluate_candidate_move()`, when Stockfish evaluation fails (engine timeout, crash, or no bestmove), returns `(None, None, None)` (`is_sound = None`) instead of `(None, None, False)`.
- Added retry capability (`retries=1`) before declaring failure.
- In `evaluate_corpus_positions()`, if `is_sound is None`, skips setting `stockfish_evaluated = True`. Transient engine timeouts leave the move pending rather than permanently rejecting valid moves as blunders.

### ZC-067
- **Locus**: `python/data/stockfish_eval.py`
- In `StockfishEvaluator._readline()`, added fast termination check: if `self.proc.poll() is not None and self._line_queue.empty()`, returns `None` immediately without waiting for the 30-second `queue.get()` timeout.
- In `evaluate_fen()`, added `is_alive()` check: immediately raises `RuntimeError("Stockfish process terminated unexpectedly")` if the subprocess is dead.
- Prevents hours of hanging on dead processes during batch evaluation.

### ZC-068
- **Locus**: `python/data/stockfish_eval.py`
- Replaced the flawed ad-hoc logistic formula that capped draw probability at 33.3% with the calibrated Stockfish / Lichess sigmoid WDL model based on Fishtest anchors ($a = 371.66$, $b = 75.44$):
  $$z_w = \frac{a}{b} \left(1.0 - \frac{\text{cp}}{100.0}\right),\quad z_l = \frac{a}{b} \left(1.0 + \frac{\text{cp}}{100.0}\right)$$
  $$P(\text{win}) = \frac{1}{1 + e^{z_w}},\quad P(\text{loss}) = \frac{1}{1 + e^{z_l}},\quad P(\text{draw}) = \max(0.0, 1.0 - P(\text{win}) - P(\text{loss}))$$
- For $\text{cp} = 0.0$, draw probability is ~98.6% (approaching 1.0) and symmetric across win/loss.

### ZC-069
- **Locus**: `python/data/stockfish_eval.py`
- In `blend_targets()`, added target vector normalization `target /= target.sum()` when blending with sentinel outcomes (such as 255 for unlabelled game outcomes).
- Guaranteed that target probability distributions sum to 1.0 across all outcomes, preserving cross-entropy gradient scales.

---

## Verification Evidence
All 14 tests across stockfish evaluation and soundness pass:
- `tests/test_stockfish_eval.py` (5 passed):
  - `test_zc053_stockfish_path_env_and_external`: Verifies `STOCKFISH_PATH` env and external paths.
  - `test_zc068_centipawns_to_wdl_draw_rate`: Verifies high draw probability at cp=0 and symmetry.
  - `test_zc069_blend_targets_outcome_255_normalization`: Verifies outcome 255 sums to 1.0.
  - `test_zc067_crashed_stockfish_fast_exit`: Verifies fast exit (< 1s) and RuntimeError on dead process.
  - `test_zc064_stockfish_timeout_recovery`: Verifies `recover_from_timeout` is invoked on timeout.
- `tests/test_stockfish_soundness.py` (5 passed):
  - `test_perspective_normalization_mock`: Cache perspective inversion verification.
  - `test_mate_score_handling`: Mate score normalization.
  - `test_union_qualification_rule`: Union qualification rule logic.
  - `test_zc065_score_drop_soundness`: Verifies +800 -> +300 is unsound, -150 -> -150 is sound.
  - `test_zc066_failed_evaluation_leaves_move_pending`: Verifies failed evaluation returns None and leaves move pending.
- `tests/test_stockfish_target.py` (4 passed):
  - `test_centipawns_to_wdl_properties`
  - `test_blend_targets`
  - `test_decode_planes_to_fen_roundtrip`
  - `test_stockfish_evaluator_live`: Live evaluation with compiled modern Stockfish binary.

---

## Risks
None. Fixes maintain backwards compatibility, conform to standard UCI protocol specifications, and follow established project patterns.
