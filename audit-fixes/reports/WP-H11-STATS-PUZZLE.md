# WP-H11-STATS-PUZZLE Remediation Report

## IDs Remediated
- **ZC-107**: Early-stopped SPRT reports naive unadjusted sample Elo
- **ZC-108**: `certified_subset()` ignores `shard_keys`
- **ZC-109**: `verify_eval_certification` skips checking `overlap_in_output == 0`
- **ZC-110**: Subset puzzle evaluation takes top N sorted by rating, testing only 1200-1221
- **ZC-111**: Overlap check misses multi-ply continuations reaching identical FENs

---

## Changes

### ZC-107
- **Locus**: `python/eval/sprt.py` (`compute_sprt_llr`), `python/eval/stats.py` (`compute_sprt_llr`), `scripts/run_sprt.py`
- In `compute_sprt_llr()`, stopping rules in sequential testing introduce upward sampling bias when stopping early at a local random walk maximum.
- Added explicit tracking of early stopping:
  - `is_early_stopped = decision in ("ACCEPT_H1", "REJECT_H1")`
  - Added `"unadjusted_early_stopping_estimate": is_early_stopped` to the returned dictionary.
  - Added `"conservative_lower_bound": lo_elo` providing the Agresti-Caffo lower confidence bound (honest conservative lower bound on candidate strength).
  - When `n == 0`, returns `"unadjusted_early_stopping_estimate": False, "conservative_lower_bound": None`.
- In `scripts/run_sprt.py`:
  - When SPRT stops early (`sprt["decision"] != "CONTINUE"`), logs notice indicating the sample Elo is unadjusted for early stopping along with the conservative lower bound.

### ZC-108
- **Locus**: `python/data/eval_certification.py`, `scripts/check_puzzle_overlap.py`
- Added `shard_keys: Sequence[str] | None = None` support to `certified_subset()`:
  - If `shard_keys` is supplied (e.g. `["theme", "rating"]`):
    - Groups candidate puzzles into strata based on extracted shard key values (with case-insensitivity and primary theme extraction).
    - Uses the Hare-Niemeyer (largest remainder) method for exact proportional allocation across strata to meet `max_puzzles`.
    - Samples proportionally and evenly within each stratum.
  - Exposes `certified_subset` in `python.data.eval_certification` and re-exports it in `scripts/check_puzzle_overlap.py`.
  - Added `--shard-keys` argument to `check_puzzle_overlap.py` CLI parser.

### ZC-109
- **Locus**: `python/data/eval_certification.py` (`verify_eval_certification`)
- Enforced zero-overlap requirement for certification validation:
  - Inspects `manifest_data` for `"overlap_in_output"` (or `"overlap_count"`).
  - Appends failure reason `"Certification failed: Overlap detected (<count> overlapping positions)"` if non-zero.
  - Appends failure reason `"manifest does not record overlap count (missing overlap_in_output / overlap_count)"` if neither field is recorded.
  - Prevents manifests with recorded contamination from passing certification.

### ZC-110
- **Locus**: `python/eval/puzzles.py`, `scripts/run_phase4_rl.py`
- Implemented `select_puzzle_subset(puzzles: list[Puzzle], max_puzzles: Optional[int] = None) -> list[Puzzle]`:
  - When `max_puzzles` is specified and smaller than dataset size, samples puzzles uniformly across the sorted rating distribution (`step = len(sorted_puzzles) / float(max_puzzles)`).
  - Avoids naive sequential slicing `[:max_puzzles]` which sampled only ratings 1200-1221, leaving higher tiers untested.
  - Updated `PuzzleEvaluator.evaluate_mcts` to use `select_puzzle_subset(self.puzzles, max_puzzles)`.
  - Updated `PuzzleEvaluator.evaluate_policy` to accept `max_puzzles: Optional[int] = None` and use `select_puzzle_subset`.
  - Updated `Phase4Orchestrator.run_eval_cycle` in `scripts/run_phase4_rl.py` to use `select_puzzle_subset`.

### ZC-111
- **Locus**: `scripts/check_puzzle_overlap.py`, `python/data/eval_certification.py`
- Implemented `get_puzzle_fens(row: dict[str, str]) -> list[str]`:
  - Walks the puzzle's solution move path (`Moves`) using `chess.Board` (with fallback to `zeropawn_cpp.ChessGame`), generating canonical FENs for every position reached along the continuation line.
  - Includes both standard FEN and `en_passant="fen"` representations so en-passant square differences across engines/parsers do not cause false negatives.
- Updated `load_overlap_keys()` to index continuation FENs for training sources.
- Updated `evaluate()` and `certified_subset()` to verify that neither the root FEN nor any ply along the solution path appears in training FEN sets.

---

## Verification Evidence
All 81 tests across the relevant test suites passed cleanly:
- `tests/test_sprt.py` (16 passed):
  - Verified `test_sprt_early_stopping_unadjusted_flag_and_conservative_bound`: checks `unadjusted_early_stopping_estimate` and `conservative_lower_bound` on zero games, continue, accept, and reject decisions.
- `tests/test_puzzles.py` (5 passed):
  - Verified `test_select_puzzle_subset_uniform_stratification`: checks that subset selection on 1,000 puzzles across 1200-1800 rating span yields puzzles evenly distributed across the full rating distribution.
- `tests/test_puzzle_overlap_shards.py` (7 passed):
  - Verified `test_certified_subset_stratifies_by_shard_keys`: checks stratified sampling by `["theme", "rating"]` preserves proportional representation across all strata.
  - Verified `test_verify_eval_certification_enforces_zero_overlap`: checks `verify_eval_certification` rejects manifests recording non-zero overlap or missing overlap counts.
  - Verified `test_multi_ply_continuation_overlap_detection`: checks multi-ply tactical continuations transposing into training positions are caught as overlap hits and dropped from certified subsets.
- `tests/test_sprt_cap_semantics.py` (35 passed)
- `tests/test_evaluation_remediation.py` (18 passed)
- Total: 81 passed in 7.48s.
