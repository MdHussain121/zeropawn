# Brief for WP-H15-TESTS

### ZC-139 — Test injects scores directly into cache, bypassing perspective normalization
- **Severity** High | **Confidence** CONFIRMED | **Section** TESTS
- **Locus** `tests/test_stockfish_soundness.py:26-37`
- **Invariant** Unit tests asserting perspective normalization must execute candidate move evaluation through the perspective inversion logic.
- **Reproduction** Delete or invert `score_mover_cp = -child_cp` in `python/data/stockfish_soundness.py:181`. Run `pytest tests/test_stockfish_soundness.py`. The tests pass unchanged because lines 26 and 34 inject pre-inverted scores directly into `evaluator.cache`, completely bypassing the perspective inversion code path.
- **Why tests miss it** The test tests dictionary lookup rather than perspective arithmetic.
- **Fix** Mock Stockfish stdout lines and assert that `evaluate_candidate_move` correctly negates child scores to mover perspective.
- **Merged from** TESTS-01

---

### ZC-140 — Test mocks `hashlib.sha256`, passing on corrupted byte payload
- **Severity** High | **Confidence** CONFIRMED | **Section** TESTS
- **Locus** `tests/test_model_acquisition.py:129-142`
- **Invariant** Download integrity tests must compute cryptographic hashes over downloaded bytes and assert equality against canonical digests.
- **Reproduction** Pass corrupted bytes `b"corrupted payload"` to `urlopen` in `test_models_download_mocked_success`. The test passes with exit code 0 because lines 129-130 patch `hashlib.sha256` to return a mock whose `hexdigest()` unconditionally returns `canonical_sha`.
- **Why tests miss it** The test mocks the hashing library itself rather than checking real hash calculation.
- **Fix** Remove the patch on `hashlib.sha256` and assert against the true hash of `test_content`.
- **Merged from** TESTS-02

---

### ZC-141 — Test evaluates duplicate frontier nodes with uniform priors, masking update
- **Severity** High | **Confidence** CONFIRMED | **Section** TESTS
- **Locus** `tests/test_mcts_search_correctness.py:313-331`
- **Invariant** Tests asserting that duplicate frontier nodes receive evaluated priors must evaluate with non-uniform priors.
- **Reproduction** In `cpp/src/mcts.cpp:1104-1109`, delete the loop updating duplicate nodes (`for (Node* dup_node : leaf.duplicate_nodes) set_priors(...)`). Run `pytest tests/test_mcts_search_correctness.py -k test_s4_duplicate_frontier_leaf_evaluation`. The test passes because `raw_batch_eval` returns uniform `1.0 / n` priors for every state, which is identical to the default unscored node initialization.
- **Why tests miss it** Unscored nodes already have uniform priors, making `set_priors` an unobservable no-op under uniform evaluations.
- **Fix** Use non-uniform priors in `raw_batch_eval` (e.g. 0.8 on move 0) and assert that duplicate nodes' priors diverge from uniform.
- **Merged from** TESTS-03

---

### ZC-142 — Test executes `pytest.skip` when stray root test files exist, passing CI
- **Severity** High | **Confidence** CONFIRMED | **Section** TESTS
- **Locus** `tests/test_repository_test_layout.py:30-43`
- **Invariant** Repository layout tests asserting no root-level test files exist must fail when stray files are present.
- **Reproduction** Create an empty file `test_rogue.py` at repository root. Run `pytest tests/test_repository_test_layout.py`. The suite reports 1 skipped, 0 failed, and exits with code 0. Line 35 executes `pytest.skip(...)` whenever stray files are found, rendering the assertion `assert stray == []` unreachable.
- **Why tests miss it** CI runs exit green because `pytest.skip` produces exit code 0.
- **Fix** Replace `pytest.skip` with `pytest.fail` or let `assert stray == []` fail directly.
- **Merged from** TESTS-04

---

### ZC-143 — Checkpoint preservation test skips on hash mismatch rather than asserting
- **Severity** High | **Confidence** CONFIRMED | **Section** TESTS
- **Locus** `tests/test_dataset_training.py:145-150`
- **Invariant** Checkpoint preservation regression tests must fail if baseline weights are modified.
- **Reproduction** Modify any byte of `models/checkpoints_scaled/best_model.pt`. Run `pytest tests/test_dataset_training.py -k test_syzygy_and_checkpoint_preservation`. The test executes line 147 `pytest.skip(...)` and exits green instead of asserting the expected hash.
- **Why tests miss it** The test uses an `if mismatch: pytest.skip()` guard.
- **Fix** Replace conditional `pytest.skip` with `assert h.hexdigest().lower() == expected_sha`.
- **Merged from** TESTS-05

---

### ZC-144 — Reference MCTS invokes neural network evaluator on terminal states
- **Severity** High | **Confidence** CONFIRMED | **Section** TESTS
- **Locus** `tests/reference/ref_mcts.py:328-333`
- **Invariant** Reference MCTS implementations must not invoke neural network evaluators on terminal game states.
- **Reproduction** Run `reference_internal_batched_search` with an evaluator that raises an exception on terminal game states. When a rollout reaches checkmate, line 330 executes `policy, val = eval_fn(cand["sim"])` on the terminal state and crashes. Production C++ (`mcts.cpp:677-720`) excludes terminal leaves from batch evaluation.
- **Why tests miss it** Scripted test evaluators defensively handle terminal states by returning dummy zeroes.
- **Fix** Exclude terminal leaves from `eval_fn` calls in `ref_mcts.py` and construct terminal nodes using `cand["leaf_val"]`.
- **Merged from** TESTS-08

---

### ZC-145 — `conftest.py` hardcodes winget WinLibs path and leaks parent worktree
- **Severity** High | **Confidence** CONFIRMED | **Section** TESTS
- **Locus** `conftest.py:38-72`
- **Invariant** Pytest configuration must portably locate native compiler runtimes and never import binaries from parent repositories.
- **Reproduction** Run pytest on Windows where MinGW was installed via MSYS2 or Chocolatey. Line 45 hardcodes an exact winget package path (`BrechtSanders.WinLibs...`), failing to find `libwinpthread-1.dll`. Furthermore, lines 65-71 append `_repo_root.parent / "chess-rl"` to `sys.path`, causing test runs in git worktrees to silently import compiled binaries from the main repository.
- **Why tests miss it** Developers have MinGW in their global PATH, masking the winget hardcoding.
- **Fix** Discover runtime DLLs via `gcc -print-prog-name` and remove `_repo_root.parent / "chess-rl"` fallback paths.
- **Merged from** TESTS-09

---
