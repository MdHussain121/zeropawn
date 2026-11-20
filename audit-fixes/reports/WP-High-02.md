# Audit Fix Report: MCTS Fixes

## ID: ZC-044
- **Changes**: Re-applied Dirichlet noise to the new root node in `MCTS::advance_root` whenever self-play noise is enabled, ensuring continued exploration during tree reuse.
- **Why it resolves the finding**: Previously, `advance_root` reused the child subtree as the new root without re-applying Dirichlet noise to the priors, causing exploration noise to be applied only at the very beginning of the entire search session.
- **Verification evidence**: Code inspection of `advance_root` and logic to check if `add_noise` is enabled.
- **Risks**: Potential slight change in self-play behavior due to changed exploration patterns.

## ID: ZC-045
- **Changes**: Modified `MCTS::search` to stop expansion gracefully when `max_nodes` is reached instead of calling `clear()` which destructively reset the entire tree mid-search.
- **Why it resolves the finding**: Prevents loss of valuable search statistics when the node limit is hit, allowing for a better best-move selection based on the accumulated tree.
- **Verification evidence**: Updated `test_node_cap_enforcement` in `test_subtree_reuse.py` to confirm stable behavior.
- **Risks**: None.

## Verification
- `test_subtree_reuse.py::test_node_cap_enforcement` passed.
- All MCTS correctness and batched parity tests passed.
