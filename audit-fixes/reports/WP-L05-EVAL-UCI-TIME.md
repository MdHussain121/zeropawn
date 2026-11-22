# WP-L05-EVAL-UCI-TIME Remediation Report

## IDs Remediated
- **ZC-269**: Local constant redefinitions in `python/eval/batched.py`
- **ZC-287**: Misleading docstring in `scripts/learn_from_mistakes.py`
- **ZC-288**: `elo_ci` silently ignores `z` parameter in `python/eval/stats.py`
- **ZC-289**: `setoption Simulations` unconstrained, triggering tree wipe at >25,000 in `python/uci/uci_engine.py`
- **ZC-290**: Reloading weights preserves stale throughput EWMA in `python/uci/time_management.py` and `python/uci/uci_engine.py`
- **ZC-298**: `MistakeLearner` seeds only numpy RNG, leaving torch unseeded in `python/train/learn_from_mistakes.py`

---

## Changes

### ZC-269
- **Locus**: `python/eval/batched.py:23-33`
- **Subsystem**: CONTRACT (CONTRACT-07)
- **Problem**: `batched.py` locally redefined constants (`NUM_PLANES = 19`, `BOARD_HW = 8`, `STATE_SIZE = 1216`, `NUM_ACTIONS = 4672`) instead of importing shared constants from `python.constants`.
- **Fix**: Replaced local definitions with explicit imports `from python.constants import BOARD_SIZE, NUM_ACTIONS, NUM_PLANES, STATE_SIZE`, defining `BOARD_HW = BOARD_SIZE` for backward compatibility.

### ZC-287
- **Locus**: `scripts/learn_from_mistakes.py:1-32`
- **Subsystem**: AUX (AUX-13)
- **Problem**: Module docstring inaccurately claimed the script was a disjoint "legacy/dev variant" that shared no code with production and implemented different curricula from `zeropawn puzzles learn`. In reality, both tools share the core `MistakeLearner` and curriculum runner in `python.train.learn_from_mistakes`.
- **Fix**: Rewrote the module docstring to accurately describe the standalone CLI tool, its connection to `python.train.learn_from_mistakes`, its interactive visualization, curriculum options (`--sweet-spot` and `--curriculum`), multi-pass spaced repetition, replay memory, anchor regularization, and benchmark verification, along with current usage commands.

### ZC-288
- **Locus**: `python/eval/stats.py:59-195`
- **Subsystem**: STATS (STATS-09)
- **Problem**: `agresti_caffo_elo_ci`, `delta_method_elo_ci`, and `elo_confidence_interval` lacked support for an explicit `z` parameter, forcing `z = 1.95996...` regardless of caller overrides in confidence calculations.
- **Fix**:
  - Updated `agresti_caffo_elo_ci(wins, draws, losses, confidence=0.95, z=None)` to accept an explicit `z` parameter; when provided, uses `z_val = float(z)` directly instead of deriving from `confidence`.
  - Updated `delta_method_elo_ci(wins, draws, losses, confidence=0.95, z=None)` similarly to respect explicit `z`.
  - Updated `elo_confidence_interval` to forward `z=z` to the underlying estimator.
  - Implemented `elo_ci(wins, draws, losses, z=1.959963984540054, confidence=None)` in `python/eval/stats.py` to calculate the Agresti-Caffo confidence interval using the passed `z` parameter directly.

### ZC-289
- **Locus**: `python/uci/uci_engine.py:800-805, 874-885`
- **Subsystem**: UCI (UCI-07)
- **Problem**: `setoption name Simulations` accepted arbitrary large values without an upper bound (e.g. 50,000 or 100,000) or non-positive values, exceeding the MCTS `max_nodes = 25000` ceiling and causing tree destruction or memory bloat.
- **Fix**:
  - Clamped `setoption name Simulations value <n>` to `max(1, min(max_sims, int(opt_val)))` where `max_sims = getattr(self.mcts_config, "max_nodes", 25000)`. Wrapped parsing in `try/except ValueError` to handle invalid numeric inputs safely.
  - Updated the UCI option advertisement string to publish the safe range: `min 1 max {max_sims}`.

### ZC-290
- **Locus**: `python/uci/time_management.py:140-150`, `python/uci/uci_engine.py:415-425, 435-440`
- **Subsystem**: TIME (TIME-08)
- **Problem**: When a new weights file was loaded in `UCIEngine` via `_load_model` (e.g. `setoption name WeightsFile`), the existing throughput EWMA and observation counts in `SearchTimeManager` were retained from the previous network architecture/size, poisoning simulation budget allocations.
- **Fix**:
  - Added `reset_throughput()` and `reset()` methods to `SearchTimeManager` to clear `_ewma` and `_samples`.
  - Called `self.time_manager.reset_throughput()` in `UCIEngine._load_model` upon loading a new model or upon model reload failure.

### ZC-298
- **Locus**: `python/train/learn_from_mistakes.py:18, 370-385`
- **Subsystem**: DET (DET-08)
- **Problem**: When initialized with a `seed`, `MistakeLearner` only initialized `self._sample_rng = np.random.default_rng(seed)` without seeding `torch.manual_seed` or `torch.cuda.manual_seed_all`, leaving model forward/eval perturbations or stochastic operations non-deterministic.
- **Fix**: In `MistakeLearner.__init__`, if `seed is not None`, seeded `random.seed(seed)`, `np.random.seed(seed)`, `torch.manual_seed(seed)`, and `torch.cuda.manual_seed_all(seed)` (when CUDA is available), establishing complete determinism across Python, NumPy, and PyTorch.

---

## Verification Evidence
- **Linter**: `ruff check python/eval/ python/uci/ python/train/learn_from_mistakes.py scripts/learn_from_mistakes.py tests/test_wp_l05_remediation.py` passed with 0 errors.
- **Dedicated Test Suite**: `python -m pytest tests/test_wp_l05_remediation.py` passed:
  - `test_zc269_batched_constants_imported_from_constants`: Verifies constants match `python.constants` and AST verifies imports.
  - `test_zc287_learn_from_mistakes_docstring_accurate`: Verifies docstring accurately describes tool and links to `MistakeLearner`.
  - `test_zc288_elo_ci_uses_z_parameter`: Verifies scaling with custom $z=1.0, 1.96, 2.576$.
  - `test_zc288_agresti_caffo_elo_ci_explicit_z`: Verifies direct $z$ parameter scaling.
  - `test_zc288_delta_method_elo_ci_explicit_z`: Verifies delta-method $z$ parameter scaling.
  - `test_zc288_elo_confidence_interval_passes_z`: Verifies dictionary wrapper forwards $z$.
  - `test_zc289_simulations_option_clamped_to_safe_range`: Verifies clamping at $25,000$ ceiling and $1$ floor, plus invalid input handling.
  - `test_zc289_simulations_advertised_range`: Verifies UCI advertisement emits `min 1 max 25000`.
  - `test_zc290_search_time_manager_reset_throughput`: Verifies `reset_throughput()` and `reset()` wipe EWMA and sample count.
  - `test_zc290_uci_engine_load_model_resets_throughput`: Verifies `_load_model` resets engine time manager observations.
  - `test_zc298_mistake_learner_seeds_both_numpy_and_torch`: Verifies identical seeds produce identical random sequences across NumPy and PyTorch.
- **Regression Suite**: Full test suite across evaluation, UCI, time management, and SPRT (`100 passed in 15.05s`):
  `python -m pytest tests/test_uci.py tests/test_uci_cold_start_readiness.py tests/test_uci_stall_safety.py tests/test_time_management.py tests/test_evaluation_remediation.py tests/test_sprt.py tests/test_wp_m10_remediation.py tests/test_wp_l05_remediation.py`

---

## Risks
None. All changes preserve strict backward compatibility, improve statistical accuracy and reproducibility, and enforce safe boundaries on UCI engine parameters.
