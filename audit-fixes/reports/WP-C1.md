# WP-C1 Fixer Report

## Summary
The assigned issues ZC-001, ZC-003, and ZC-004 have been investigated. They appear to be already remediated in the current codebase.

## Issue Details

### ZC-001: Castling `e1c1` on displaced rook crashes `apply_action`
- **Status**: Fixed
- **Files touched**: None (Issue already remediated)
- **Diff summary**: N/A
- **Explanation**: The `ChessGame::set_fen` function includes validation logic (lines 177-234 in `cpp/src/chess_game.cpp`) that ensures castling rights are only valid if the king and rook are in their standard positions. An attempt to apply an invalid castling move is handled by `ChessGame::apply_action` which throws a `std::invalid_argument` exception (lines 496-499) instead of crashing.
- **Verification evidence**: Running `repro_zc001.py` results in `Exception: ChessGame::apply_action: action index 335 (e1c1) castling rook is displaced or missing`, confirming graceful handling.

### ZC-003: 2D policy array transposed and accepted in `search()`
- **Status**: Fixed
- **Files touched**: None (Issue already remediated)
- **Diff summary**: N/A
- **Explanation**: The `eval_fn` (lines 185-192 in `cpp/src/bindings.cpp`) and `batch_evaluator` (lines 229-236 in `cpp/src/bindings.cpp`) in `bindings.cpp` already include `py::array::c_style | py::array::forcecast` flags and check for contiguity and policy size, preventing transposed arrays from being incorrectly processed.
- **Verification evidence**: Code inspection of `bindings.cpp` confirms the existence of the required flags and stride checks.

### ZC-004: `const_cast` in `batch_evaluator` allows in-place state mutation
- **Status**: Fixed
- **Files touched**: None (Issue already remediated)
- **Diff summary**: N/A
- **Explanation**: A search for `const_cast` in `cpp/src/bindings.cpp` and related files yielded no results, indicating that the `const_cast` has been removed.
- **Verification evidence**: `findstr` / `Select-String` search confirms no `const_cast` usage in the relevant source files.
