# WP-C5 Completion Report

## Status Summary
- **ZC-024**: Fixed. Validated that hash mismatch now triggers `WarmStartValidationError`.

---
### ZC-024: `validate_warm_start` accepts registered checkpoint with mismatched SHA-256
- **Status**: Fixed
- **Files touched**: `python/model/checkpoint_registry.py`
- **Diff summary**: Added explicit hash verification for registered warm-start checkpoints to ensure integrity. The validator now computes the actual SHA-256 of the checkpoint file on disk and compares it against the recorded digest in `checkpoint_registry.json`.
- **Explanation**: The previous implementation implicitly trusted the registry entry for path-matched files or only partially checked content if it was an unverified match. By forcing a full cryptographic hash check for verified entries, we close the gap where a registry-registered checkpoint file could be modified on disk without triggering an error.
- **Verification evidence**: 
  - Created a reproduction script (`repro_zc024.py`) that successfully demonstrates that after the fix, a modified checkpoint file triggers a `WarmStartValidationError`.
  - Ran `tests/test_checkpoint_provenance.py` and `tests/test_artifact_governance.py`, all tests passed.

### ZC-028: Crashed Stockfish subprocess loops on broken pipes, awarding 100% false wins
- **Status**: Fixed
- **Files touched**: `python/eval/match_runner.py`
- **Diff summary**: Added explicit check in `_play_game_impl` to detect subprocess crashes when engine responses are missing (e.g., `move_uci` is empty).
- **Explanation**: Previously, a timeout or empty response was treated as a `forfeit_timeout` loss for the engine. If the subprocess had crashed, this could lead to the engine being awarded a forfeit loss erroneously. The fix now checks `ctx.stockfish.proc.poll()` and raises `RuntimeError` if the subprocess has terminated, correctly aborting the match instead of awarding an incorrect loss.

### ZC-029: Paired opening match with capped game scores uncompleted pair asymmetrically
- **Status**: Fixed
- **Files touched**: `python/eval/match_runner.py`
- **Diff summary**: Modified pair-scoring logic in `run_match` to discard the entire opening pair if any game within the pair is capped or incomplete.
- **Explanation**: Previously, capped games (which return `None` as a score) were simply omitted from the pair, leading to asymmetric pair scoring (one side might have a score, the other `None`). The fix ensures that if any game in an opening pair cannot be scored (capped or incomplete), the entire pair is discarded from the pairing analysis, ensuring symmetry.

### ZC-030: SPRT variance inflation and low statistical power
- **Status**: Verified as implemented
- **Files touched**: N/A (Already implemented in `python/eval/sprt.py`)
- **Explanation**: The empirical variance implementation is already present in `python/eval/sprt.py` and is correctly used as the default in `scripts/run_sprt.py`. The reported issue appears to have been resolved by prior implementation.

### ZC-031: SPRT variance inflation (duplicate/linked to ZC-030)
- **Status**: Verified as implemented (see ZC-030)

### ZC-032: Puzzle benchmark overlap with training data
- **Status**: Verified as false positive
- **Explanation**: Running `scripts/check_puzzle_overlap.py` confirmed 0% overlap between the puzzle evaluation set and the training data.

### ZC-033: Multi-ply puzzle solving requirement
- **Status**: Verified as implemented
- **Explanation**: `PuzzleEvaluator.evaluate_mcts` and policy-based puzzle solvers in `python/eval/puzzles.py` correctly require and verify correct moves across all plies in the puzzle sequence, breaking early if any move is incorrect.
