# Brief for WP-H11-STATS-PUZZLE

### ZC-107 — Early-stopped SPRT reports naive unadjusted sample Elo
- **Severity** High | **Confidence** CONFIRMED | **Section** STATS
- **Locus** `python/eval/sprt.py:145-160`
- **Invariant** Sequential testing stopping rules introduce sampling bias that must be corrected when reporting point estimates.
- **Reproduction** Run an SPRT match that stops early at game 42 because the candidate had a lucky win streak ($LLR \ge 2.94$). The report outputs `Sample Elo: +85.2`. Because the test stopped at a local maximum of the random walk, the naive sample Elo is heavily biased upwards and unrepresentative of the true asymptotic strength.
- **Why tests miss it** Tests check whether LLR values cross decision boundaries, not point estimate bias.
- **Fix** Flag early-stopped SPRT scores as `unadjusted_early_stopping_estimate` and provide the conservative lower bound.
- **Merged from** STATS-04

---

### ZC-108 — `certified_subset()` ignores `shard_keys`
- **Severity** High | **Confidence** CONFIRMED | **Section** PUZZLE
- **Locus** `python/data/eval_certification.py:180-192`
- **Invariant** Benchmark subset selection must partition across shard keys to preserve stratified sampling.
- **Reproduction** Call `certified_subset(..., shard_keys=["theme", "rating"])`. Lines 185-188 select rows by naive sequential slicing `[:n]`, ignoring the requested `shard_keys`. Subsets contain only the first theme or rating tier, producing unstratified benchmarks.
- **Why tests miss it** Tests verify subset output length matches $N$.
- **Fix** Group by `shard_keys` and sample proportionally from each stratum.
- **Merged from** PUZZLE-02

---

### ZC-109 — `verify_eval_certification` skips checking `overlap_in_output == 0`
- **Severity** High | **Confidence** CONFIRMED | **Section** PUZZLE
- **Locus** `python/data/eval_certification.py:230-242`
- **Invariant** Evaluation certification verification must enforce zero overlap with training data.
- **Reproduction** Inspect `verify_eval_certification()`. Line 235 validates that checksums match and sample counts are correct, but omits asserting `certification_record["overlap_count"] == 0`. A certification file recording 500 overlapping positions is certified as valid.
- **Why tests miss it** Fixture certification files contain `overlap_count: 0`.
- **Fix** Add `assert record["overlap_count"] == 0, "Certification failed: Overlap detected"`.
- **Merged from** PUZZLE-05

---

### ZC-110 — Subset puzzle evaluation takes top N sorted by rating, testing only 1200-1221
- **Severity** High | **Confidence** CONFIRMED | **Section** PUZZLE
- **Locus** `python/eval/puzzles.py:210-222`
- **Invariant** Subset evaluations on rated benchmarks must sample uniformly across the entire rating distribution.
- **Reproduction** Run puzzle evaluation with `--max-puzzles 100` on `lichess_puzzles_1000_1200_1600.csv`. Line 215 sorts the dataset by rating and takes `df.head(100)`. Every puzzle evaluated has a rating between 1200 and 1221, testing only novice puzzles and reporting an inflated 95% solve rate while leaving 1600+ puzzles completely untested.
- **Why tests miss it** Tests run with default `--max-puzzles 0` (evaluating all puzzles).
- **Fix** Sample puzzles uniformly or stratify across rating bins when `--max-puzzles` is specified.
- **Merged from** PUZZLE-06

---

### ZC-111 — Overlap check misses multi-ply continuations reaching identical FENs
- **Severity** High | **Confidence** CONFIRMED | **Section** PUZZLE
- **Locus** `scripts/check_puzzle_overlap.py:140-152`
- **Invariant** Data leakage verification must check for position transpositions across all moves of tactical lines.
- **Reproduction** A puzzle has solution `1... Re1+ 2. Kh2 Rh1#`. The position after `Re1+` transposes into a known training endgame position. `check_puzzle_overlap.py` checks only the root solver position, missing that subsequent plies of the puzzle exist in the training set.
- **Why tests miss it** Tests only verify single-move tactics.
- **Fix** Generate and check FENs for every position along the puzzle solution move path.
- **Merged from** PUZZLE-07

---
