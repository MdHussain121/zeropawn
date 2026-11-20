# WP-M14-TESTS Audit Remediation Report

## Package Summary
- **Work Package**: WP-M14-TESTS
- **Subsystem**: TESTS
- **Issues Remediated**:
  - **ZC-248** (TESTS-06): Parity tests skip silently on every checkout due to uncommitted scratch files
  - **ZC-249** (TESTS-07): Reference MCTS lacks transposition caching, causing parity divergence
  - **ZC-250** (TESTS-08): Test asserts Python dict built-in get() on local literal without parser
  - **ZC-251** (TESTS-09): Tautological assertion `name in stray or not exists()` can never fail
- **Files Touched**:
  - `tests/test_subtree_reuse.py`
  - `tests/reference/ref_mcts.py`
  - `tests/test_performance_hardware_remediation.py`
  - `tests/test_repository_test_layout.py`
  - `tests/test_wp_m14_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-248: Parity tests skip silently on every checkout due to uncommitted scratch files
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: TESTS (TESTS-06)
- **Loci**: `tests/test_subtree_reuse.py:38-41`, `tests/test_subtree_reuse.py:72-119`
- **Root Cause**: `test_disabled_mode_parity_20_positions` and `test_disabled_mode_nn_parity_20_positions` checked for uncommitted files in `scratch/` (`scratch/baseline_20pos_dummy.json`, `scratch/baseline_20pos_nn.json`) and `models/checkpoints_finetune/best_model.pt`. On any fresh repository checkout, these files do not exist, causing pytest to execute `pytest.skip()` silently and skip regression verification of disabled-mode subtree reuse.
- **Fix**:
  1. Defined a hermetic list of 20 diverse, valid chess FEN positions (`BASELINE_20_FENS`).
  2. Implemented `_load_or_generate_dummy_baseline()`, which checks if `scratch/baseline_20pos_dummy.json` exists; if absent, it deterministically generates the 20 baseline records inline using clean MCTS.
  3. Updated `test_disabled_mode_nn_parity_20_positions` to use a deterministic synthetic `ChessNet(num_blocks=2, num_filters=32)` with fixed random seed when external scratch/finetuned checkpoints are absent.
  4. Updated `test_uci_weights_reload_failure_preserves_engine` to align with the ZC-112 readiness contract (`engine._init_done is False` and `engine.model is None` on weight load failure).
- **Verification Evidence**:
  - `tests/test_subtree_reuse.py` now runs all 17 tests with 0 skips and 0 failures.
  - `tests/test_wp_m14_remediation.py::TestZC248HermeticParity` verifies `_load_or_generate_dummy_baseline()` produces all 20 records and verifies bit-for-bit parity with disabled-mode MCTS.
- **Risks**: None; tests now run hermetically on every checkout.

---

### ZC-249: Reference MCTS lacks transposition caching, causing parity divergence
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: TESTS (TESTS-07)
- **Locus**: `tests/reference/ref_mcts.py:202-337`
- **Root Cause**: The C++ MCTS search engine maintains an LRU evaluation cache (`MCTS::nn_cache_`, capped by `MCTSConfig::nn_cache_cap`, default 100,000) keyed on `MCTS::cache_key(state)` (mixing board hash with draw history / repetition flag per SR-02). In contrast, `ref_mcts.py` (`reference_serial_search` and `reference_internal_batched_search`) lacked any transposition/evaluation cache and invoked `eval_fn(sim)` repeatedly on identical states, causing parity divergence on positions with transpositions.
- **Fix**:
  1. Implemented `cache_key(game)` in `ref_mcts.py` exactly matching `MCTS::cache_key(state)`:
     `h = ((game.get_hash() ^ (draw_hist * 0xBF58476D1CE4E5B9 + 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF)`
  2. Implemented `LRUEvalCache` in `ref_mcts.py` matching C++ LRU cache semantics (lookup, insert, LRU move-to-MRU, capacity eviction, clear).
  3. Updated `_make_node`, `reference_serial_search`, and `reference_internal_batched_search` to support and use the LRU evaluation cache matching C++ MCTS:
     - Check cache lookup before evaluating.
     - On cache hit: reuse cached policy and scalar value without invoking `eval_fn`.
     - On cache miss: invoke `eval_fn`, insert into cache, and create node.
     - In batched search: mark non-eval candidates for cached states, fetch policy/value from cache, and populate child nodes without batch evaluation calls.
- **Verification Evidence**:
  - `tests/test_mcts_search_correctness.py` and `tests/test_mcts_internal_batched_parity.py` pass.
  - `tests/test_wp_m14_remediation.py::TestZC249ReferenceMCTSInspection` verifies:
    - LRU eviction and lookup ordering.
    - `cache_key` distinctness across draw history differences.
    - Caching of evaluations across transpositions in `reference_serial_search` and `reference_internal_batched_search`.
- **Risks**: None; improves reference fidelity to production C++ search.

---

### ZC-250: Test asserts Python dict built-in get() on local literal without parser
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: TESTS (TESTS-08)
- **Locus**: `tests/test_performance_hardware_remediation.py:123-154`
- **Root Cause**: `test_bench_pipelined_paired_schema_handling` defined a local dictionary literal `dummy_sync_summary` and asserted `sync_trials = dummy_sync_summary.get("trial_summaries") or []`. It did not invoke or test the schema parsing logic in `scripts/bench_pipelined_paired.py`.
- **Fix**:
  1. Updated `test_bench_pipelined_paired_schema_handling` to import `run_window` from `scripts.bench_pipelined_paired`.
  2. Created real JSON summary files on disk in temporary directories (`selfplay_summary.json`) containing both the new `trial_summaries` list schema (audit F-14) and legacy `trials` list schema.
  3. Mocked `subprocess.run` and invoked `run_window(args, arm, pair_idx, tmp_path)`.
  4. Asserted against the parsed outputs returned by `run_window`, directly executing the script's actual schema parsing code.
- **Verification Evidence**:
  - `tests/test_performance_hardware_remediation.py` passes completely (9/9 passed).
  - `tests/test_wp_m14_remediation.py::TestZC250SchemaParserExecution` confirms `run_window` correctly parses both `trial_summaries` lists and legacy `trials` lists from real JSON files.
- **Risks**: None.

---

### ZC-251: Tautological assertion `name in stray or not exists()` can never fail
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: TESTS (TESTS-09)
- **Locus**: `tests/test_repository_test_layout.py:46-59`
- **Root Cause**: In `test_the_known_root_tests_are_still_documented()`, `stray` was computed as `_root_level_tests()` (finding all existing root `test_*.py` files). The loop iterated `for name in KNOWN_ROOT_TESTS` and asserted `assert name in stray or not (REPO_ROOT / name).exists()`. If the file exists, `name in stray` is true; if it does not exist, `not exists()` is true. Hence the assertion was a tautology and could never fail under any circumstance.
- **Fix**:
  1. Replaced the tautological check with a strict bidirectional equality check:
     `assert stray == list(KNOWN_ROOT_TESTS)`
  2. Added an explicit existence verification for every entry in `KNOWN_ROOT_TESTS`:
     `assert (REPO_ROOT / name).is_file()`
  3. If a stray root file is present, `stray == list(KNOWN_ROOT_TESTS)` strictly fails. If an entry in `KNOWN_ROOT_TESTS` does not exist on disk, the loop strictly fails.
- **Verification Evidence**:
  - `tests/test_repository_test_layout.py` passes (2/2 passed).
  - `tests/test_wp_m14_remediation.py::TestZC251NonTautologicalTestLayout` explicitly verifies that a simulated stray file or simulated phantom file in `KNOWN_ROOT_TESTS` raises `AssertionError`.
- **Risks**: None.

---

## Verification Test Results

```
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.0.3, pluggy-1.6.0
rootdir: C:\Users\moham\Music\chess\chess-rl
configfile: pyproject.toml
plugins: anyio-4.14.2, langsmith-0.10.10, cov-7.1.0, mock-3.15.1
collected 39 items

tests\test_subtree_reuse.py .................                            [ 43%]
tests\test_performance_hardware_remediation.py .........                 [ 66%]
tests\test_repository_test_layout.py ..                                  [ 71%]
tests\test_wp_m14_remediation.py ...........                             [100%]

============================= 39 passed in 24.31s =============================
```

Ruff lint check:
```
$ ruff check tests/
All checks passed!
```
