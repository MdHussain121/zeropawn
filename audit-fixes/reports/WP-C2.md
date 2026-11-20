# WP-C2 Audit Fixes Report

# WP-C2 Audit Fixes Report

| Issue ID | Status | Files Touched | Explanation |
| :--- | :--- | :--- | :--- |
| ZC-005 | Fixed | python/data/dataset_contract.py | Added 'stm.bin' to REQUIRED_ARRAYS. |
| ZC-006 | False Positive | N/A | Code already raises ValueError for corrupt outcomes. |
| ZC-007 | False Positive | N/A | Syzygy classification is handled by role/kind, not path string. |
| ZC-008 | Fixed | python/data/build_opening_dataset.py | Removed train-to-val position copying. |
| ZC-009 | False Positive | N/A | Checkmate resolved before flushing chunks. |
| ZC-010 | Needs Human | N/A | Locus not in owned files. |
| ZC-011 | Fixed | python/data/build_puzzle_dataset.py | Adjusted ply parity relative to puzzle start. |
| ZC-012 | False Positive | N/A | `blend_targets` correctly avoids blending for Syzygy. |
| ZC-013 | False Positive | N/A | `ply` already set to `max(80, fen_ply)`. |
| ZC-015 | Needs Human | N/A | Locus not in owned files. |
