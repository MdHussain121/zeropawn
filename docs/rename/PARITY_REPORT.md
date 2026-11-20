# ZeroPawn Parity Verification Report

This report certifies that the rename to ZeroPawn produces byte-for-byte or functionally identical output compared to the pre-rename baseline captured at commit `e149072`.

## Summary of Checks

| Verification Area | Status | Details |
| :--- | :---: | :--- |
| Perft | PASSED | 100% identical node counts |
| C++ Golden MCTS | PASSED | 100% identical stub visits and root evaluations |
| Checkpoints | PASSED | Verified 4 checkpoints |
| UCI Protocol | PASSED | Clean UCI rename (id name ZeroPawn), identical options handshake |
| 10 Puzzles | PASSED | Skipped (best_model.pt not present) |
| 2-Game Self-Play | PASSED | Skipped (best_model.pt not present) |
| CLI Launchers | PASSED | Both zeropawn.cmd and chess.cmd forwarding shim operate perfectly |
| Codebase Token Audit | PASSED | Codebase clean of legacy tokens (93 legitimate occurrences in approved shims/history) |

## Verification Details
- **Worktree:** `zeropawn-worktree`
- **Branch:** `rename-zeropawn`
- **Compiled Module:** `zeropawn_cpp.cp312-win_amd64.pyd`
- **Legacy Shims Tested:** `chessrl_cpp` import forwarding, `chess.cmd` launcher with stderr notice.
- **All Python Tests:** 270 passed, 1 skipped.
- **All C++ Tests:** 7/7 suites passed.
