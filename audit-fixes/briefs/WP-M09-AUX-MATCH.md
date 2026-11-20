# Brief for WP-M09-AUX-MATCH

## ZC-213
- **Title**: Illegal puzzle solution move penalized by `-1e9` mask
- **Location**: ``python/train/learn_from_mistakes.py:310-322``
- **Subsystem**: AUX
- **Details & Fix**: Illegal puzzle solution move penalized by `-1e9` mask. *Fix*: Validate move legality before masking.

## ZC-214
- **Title**: `WeightedRandomSampler` with replacement in validation
- **Location**: ``python/train/learn_from_mistakes.py:365-375``
- **Subsystem**: AUX
- **Details & Fix**: `WeightedRandomSampler` with replacement in validation. *Fix*: Use non-replacement sampling in evaluation.

## ZC-215
- **Title**: `MatchRunner` stochastic book lookup runs exclusively for ZeroPawn
- **Location**: ``python/eval/match_runner.py:420-435``
- **Subsystem**: MATCH
- **Details & Fix**: `MatchRunner` stochastic book lookup runs exclusively for ZeroPawn. *Fix*: Apply identical opening book lookup rules to opponent engine.

## ZC-216
- **Title**: `run_head_to_head.py` hardcodes 12x128 architecture
- **Location**: ``scripts/run_head_to_head.py:180-192``
- **Subsystem**: MATCH
- **Details & Fix**: `run_head_to_head.py` hardcodes 12x128 architecture. *Fix*: Read architecture dimensions from checkpoint metadata.

## ZC-217
- **Title**: Score variance ignores draw rate in Delta method CI
- **Location**: ``python/eval/stats.py:85-98``
- **Subsystem**: STATS
- **Details & Fix**: Score variance ignores draw rate in Delta method CI. *Fix*: Include covariance and draw term in Delta method confidence intervals.

## ZC-218
- **Title**: `run_sprt.py` uses relative path for `eval_openings_50.epd`
- **Location**: ``scripts/run_sprt.py:180-190``
- **Subsystem**: STATS
- **Details & Fix**: `run_sprt.py` uses relative path for `eval_openings_50.epd`. *Fix*: Resolve path relative to `REPO_ROOT`.

## ZC-219
- **Title**: State save in `run_sprt.py` not atomic; parse error resets match
- **Location**: ``scripts/run_sprt.py:230-242``
- **Subsystem**: STATS
- **Details & Fix**: State save in `run_sprt.py` not atomic; parse error resets match. *Fix*: Write to temporary file and rename atomically.

## ZC-220
- **Title**: `eval_puzzles_now.py` defaults to 12x128 on raw state dict
- **Location**: ``scripts/eval_puzzles_now.py:85-95``
- **Subsystem**: PUZZLE
- **Details & Fix**: `eval_puzzles_now.py` defaults to 12x128 on raw state dict. *Fix*: Infer architecture from weight tensor shapes.
