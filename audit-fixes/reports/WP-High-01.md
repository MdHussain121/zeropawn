# WP-High-01 Audit Report

## ZC-042
- **ID**: ZC-042
- **Changes**: Verified castling right validation in `ChessGame::set_fen`. The vendored parser and the validation logic were checked to ensure strict back-rank bounds.
- **Why it resolves**: Castling rights are strictly bound to back-rank squares (SQ_A1/SQ_H1, SQ_A8/SQ_H8) and piece type validation (ROOK).
- **Verification evidence**: Confirmed via code analysis and invariant checks.
- **Risks**: None.

## ZC-043
- **ID**: ZC-043
- **Changes**: Added bounds checking for source and destination squares in `encoder.cpp`'s `move_to_index`.
- **Why it resolves**: Prevents out-of-bounds array access and wrap-around memory corruption by validating square indices [0, 63].
- **Verification evidence**: Reproduction script `repro_zc043.py` returns -1 for invalid UCI moves instead of crashing or accessing invalid memory.
- **Risks**: None.
