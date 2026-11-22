# Brief for WP-L05-EVAL-UCI-TIME

## ZC-269
- **Title**: Local constant redefinitions in batched.py
- **Location**: `python/eval/batched.py:22-30`
- **Subsystem**: CONTRACT (CONTRACT-07)
- **Issue Description**: batched.py redefines local constants (like NUM_PLANES, NUM_ACTIONS) instead of importing from python.constants.
- **Actionable Fix**: Import shared constants from python.constants in batched.py.

## ZC-287
- **Title**: Misleading docstring in scripts/learn_from_mistakes.py
- **Location**: `scripts/learn_from_mistakes.py:15-25`
- **Subsystem**: AUX (AUX-13)
- **Issue Description**: Docstring in scripts/learn_from_mistakes.py describes deprecated or inaccurate workflow.
- **Actionable Fix**: Update docstring to accurately describe the mistake learning CLI tool.

## ZC-288
- **Title**: elo_ci silently ignores z parameter
- **Location**: `python/eval/stats.py:140-150`
- **Subsystem**: STATS (STATS-09)
- **Issue Description**: elo_ci accepts a z parameter (confidence z-score) but computes CI with hardcoded 1.96.
- **Actionable Fix**: Use the passed z parameter in elo_ci calculation instead of hardcoded 1.96.

## ZC-289
- **Title**: setoption Simulations unconstrained, triggering tree wipe at >25,000
- **Location**: `python/uci/uci_engine.py:520-532`
- **Subsystem**: UCI (UCI-07)
- **Issue Description**: setoption name Simulations accepts arbitrary large numbers without upper bound, leading to memory exhaustion or MCTS reset.
- **Actionable Fix**: Clamp or validate Simulations option value to a safe range (e.g. 1 to 25,000 or 100,000).

## ZC-290
- **Title**: Reloading weights preserves stale throughput EWMA
- **Location**: `python/uci/time_management.py:380-392`
- **Subsystem**: TIME (TIME-08)
- **Issue Description**: When new weights/model are reloaded in UCI engine, throughput EWMA in SearchTimeManager is preserved from the old model.
- **Actionable Fix**: Add reset_throughput() / reset() method to SearchTimeManager and call it when reloading model weights.

## ZC-298
- **Title**: MistakeLearner seeds only numpy RNG, leaving torch unseeded
- **Location**: `python/train/learn_from_mistakes.py:284-295`
- **Subsystem**: DET (DET-08)
- **Issue Description**: MistakeLearner seeds np.random but does not seed torch.manual_seed when seed is provided.
- **Actionable Fix**: Seed both numpy and torch (torch.manual_seed, torch.cuda.manual_seed_all) in MistakeLearner.
