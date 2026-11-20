# WP-H15-TESTS Remediation Report

## IDs Remediated
- **ZC-139**: Test injects scores directly into cache, bypassing perspective normalization (`tests/test_stockfish_soundness.py`)
- **ZC-140**: Test mocks `hashlib.sha256`, passing on corrupted byte payload (`tests/test_model_acquisition.py`)
- **ZC-141**: Test evaluates duplicate frontier nodes with uniform priors, masking update (`tests/test_mcts_search_correctness.py`)
- **ZC-142**: Test executes `pytest.skip` when stray root test files exist, passing CI (`tests/test_repository_test_layout.py`)
- **ZC-143**: Checkpoint preservation test skips on hash mismatch rather than asserting (`tests/test_dataset_training.py`)
- **ZC-144**: Reference MCTS invokes neural network evaluator on terminal states (`tests/reference/ref_mcts.py`)
- **ZC-145**: `conftest.py` hardcodes winget WinLibs path and leaks parent worktree (`conftest.py`)

---

## Detailed Changes

### ZC-139
- **Locus**: `tests/test_stockfish_soundness.py`
- **Root Cause**: `test_perspective_normalization_mock` and `test_mate_score_handling` previously injected mock evaluations directly into `evaluator.cache`, testing only dictionary lookup rather than perspective inversion arithmetic (`score_mover_cp = -child_cp`, `mate_for_mover = -child_mate`).
- **Remediation**:
  - Implemented `_MockStockfishProcess` to simulate UCI stdout lines (`info depth 10 score cp ...`, `bestmove ...`, `score mate ...`).
  - Updated `test_perspective_normalization_mock` to route candidate move evaluation through `_evaluate_fen` and `evaluate_candidate_move(parent, move, parent_eval_cp=0.0)`.
  - Verified child score of -40 cp negates to mover score of +40 cp (`sound = True`), and child score of +200 cp negates to -200 cp (`sound = False`).
  - Updated `test_mate_score_handling` to verify mate distance normalization: child `mate -2` inverts to mover `+2` (+10000 cp), and child `mate 3` inverts to mover `-3` (-10000 cp).
- **Verification**: Confirmed that inverting `score_mover_cp = -child_cp` in `python/data/stockfish_soundness.py` triggers `AssertionError: assert -40.0 == 40.0`. Tests pass (5/5) with correct logic.

### ZC-140
- **Locus**: `tests/test_model_acquisition.py`
- **Root Cause**: `test_models_download_mocked_success` mocked `hashlib.sha256` to return a mock hasher whose `hexdigest()` unconditionally returned `canonical_sha`, allowing arbitrary corrupted byte payloads to pass download integrity checks.
- **Remediation**:
  - Removed `patch("hashlib.sha256")` in `test_models_download_mocked_success` so real SHA-256 cryptographic hashing executes over downloaded bytes.
  - Dynamically patched the catalog's expected SHA-256 to match `hashlib.sha256(test_content).hexdigest().upper()`.
  - Added `test_models_download_mocked_corrupted_payload_fails` verifying that when a corrupted byte payload (`b"corrupted payload"`) is returned by `urlopen`, `run_models_download` detects the checksum mismatch, returns exit code 1, and deletes destination and temporary `.tmp` files.
- **Verification**: `pytest tests/test_model_acquisition.py` passes 8/8.

### ZC-141
- **Locus**: `tests/test_mcts_search_correctness.py`
- **Root Cause**: `test_s4_legacy_search_batched_duplicate_nodes_receive_priors` returned uniform `1.0 / n` policy vectors from `raw_batch_eval`. Because unscored nodes are initialized with uniform priors (`1.0 / k`), `set_priors` updates on duplicate nodes were unobservable no-ops.
- **Remediation**:
  - Configured `raw_batch_eval` with non-uniform priors (assigning 0.8 mass to `favored_action` and distributing the remainder).
  - Asserted `res.best_action == favored_action` and verified `res.action_visits[favored_action]` strongly diverges from uniform (`> 0.5` visits and `> 5x` uniform probability).
  - Added alias `test_s4_duplicate_frontier_leaf_evaluation` referencing this test for audit brief compatibility.
- **Verification**: `pytest tests/test_mcts_search_correctness.py -k test_s4` passes.

### ZC-142
- **Locus**: `tests/test_repository_test_layout.py`
- **Root Cause**: `test_every_test_file_lives_under_tests` executed `pytest.skip(...)` whenever stray test files were discovered at repository root, allowing CI to pass green with exit code 0 despite layout violations.
- **Remediation**:
  - Replaced the conditional `pytest.skip` block with a direct assertion: `assert stray == [], f"The repository root holds stray test file(s) {stray}. Every test file must live under tests/."`.
- **Verification**: Created a temporary `test_rogue.py` at repository root; verified `pytest tests/test_repository_test_layout.py` fails with exit code 1 (`AssertionError: The repository root holds stray test file(s) ['test_rogue.py']`). Clean repository passes (2/2).

### ZC-143
- **Locus**: `tests/test_dataset_training.py`
- **Root Cause**: `test_syzygy_and_checkpoint_preservation` used `if h.hexdigest().lower() != expected_sha: pytest.skip(...)`, silently passing when checkpoint weights were modified. Additionally, missing `data/syzygy` caused the entire test to abort before checking checkpoint integrity.
- **Remediation**:
  - Decoupled `data/syzygy` tablebase verification from model checkpoint verification.
  - Replaced conditional `pytest.skip` on hash mismatch with an explicit assertion: `assert h.hexdigest().lower() == expected_sha, ...`.
- **Verification**: Created corrupted `best_model.pt`; verified `pytest tests/test_dataset_training.py -k test_syzygy_and_checkpoint_preservation` fails with `AssertionError: best_model.pt hash 62d64eb9 differs from supervised-audit baseline 79a72ef7 (ZC-143)`.

### ZC-144
- **Locus**: `tests/reference/ref_mcts.py`
- **Root Cause**: In `reference_internal_batched_search`, lines 328-333 iterated over candidates where `not cand["needs_eval"]` (terminal states) and unconditionally called `policy, val = eval_fn(cand["sim"])`, crashing on terminal leaves when evaluators disallow terminal evaluation. Production C++ (`mcts.cpp:737-753`) explicitly excludes terminal leaves from batch evaluation.
- **Remediation**:
  - Removed `eval_fn(cand["sim"])` invocation for non-eval/terminal candidates in `reference_internal_batched_search`.
  - Constructed terminal nodes directly via `_build_node(cand["sim"], [], cand["leaf_val"], False, cfg)`.
  - Added regression test `test_zc144_reference_mcts_never_evaluates_terminal_state` in `tests/test_mcts_internal_batched_parity.py` using an evaluator that raises an exception if called on a terminal game state.
- **Verification**: Confirmed reproduction of `RuntimeError: Evaluation function invoked on terminal state (ZC-144 violation)` under the old code; confirmed clean pass with the fix.

### ZC-145
- **Locus**: `conftest.py`
- **Root Cause**: Lines 40-54 hardcoded a specific winget package path (`BrechtSanders.WinLibs...`), failing to find runtime DLLs (like `libwinpthread-1.dll`) on MSYS2, Chocolatey, or other standard MinGW installations. Furthermore, lines 65-72 appended `_repo_root.parent / "chess-rl"` to `sys.path`, causing git worktrees to silently import compiled binaries from the parent repository.
- **Remediation**:
  - Dynamically discover compiler runtime DLL directories by querying `gcc -print-prog-name=gcc`, `gcc -print-file-name=libwinpthread-1.dll`, and `shutil.which("gcc")`, augmented with portable MSYS2, MinGW64, and Chocolatey roots.
  - Removed `_main_candidates` (`_repo_root.parent / "chess-rl"`) fallback to prevent worktree cross-import leakage.
- **Verification**: Verified `zeropawn_cpp` imports cleanly and passes across all native-dependent test suites (`tests/test_connect4.py`, `tests/test_mcts_search_correctness.py`, `tests/test_mcts_internal_batched_parity.py`).

---

## Test Suites Verified
- `tests/test_stockfish_soundness.py` (5 passed)
- `tests/test_model_acquisition.py` (8 passed)
- `tests/test_mcts_search_correctness.py` (5 passed)
- `tests/test_repository_test_layout.py` (2 passed)
- `tests/test_dataset_training.py` (4 passed, 3 skipped due to optional large datasets)
- `tests/test_mcts_internal_batched_parity.py` (23 passed, 2 pre-existing skipped/excluded)
