# Fixes for ZC-042 and ZC-043

## ZC-042: Castling Logic Fix
- [ ] Apply stricter validation in `ChessGame::set_fen` to ensure rooks are on the correct ranks before allowing castling rights.

## ZC-043: Encoder Bounds Check
- [ ] Add bounds checks for source and destination squares in `encoder.cpp`'s `move_to_index`.

## Documentation
- [ ] Update `audit-fixes/reports/WP-High-01.md`.
- [ ] Update `audit-fixes/LEDGER.md`.
