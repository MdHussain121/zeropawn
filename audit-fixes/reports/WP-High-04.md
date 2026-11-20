# WP-High-04 Remediation Report

## IDs
- **ZC-047**: `eval_connect4.py` crashes loading metadata-wrapped checkpoint.
- **ZC-048**: Reopening replay buffer reverts Connect4 to chess geometry.
- **ZC-049**: `search()` lacks `std::isfinite` validation on evaluator output.

## Changes
### ZC-047
- Updated `scripts/eval_connect4.py` to handle metadata-wrapped checkpoints by explicitly extracting the `model` key from the checkpoint dictionary before passing it to `load_state_dict`.

### ZC-048
- Updated `python/selfplay/replay_buffer.py` within `_load_meta` to restore `in_channels`, `height`, `width`, and `num_actions` from the `meta.json` file. This ensures that the replay buffer correctly uses the game geometry saved during creation.

### ZC-049
- Updated `cpp/src/bindings.cpp` to include a `std::isfinite` validation check on the value returned by the neural network evaluator. This prevents non-finite values (NaN/Inf) from poisoning MCTS tree statistics.

## Why Changes Resolve Findings
- **ZC-047**: Prevents `RuntimeError` caused by attempting to load a dictionary as a state dict.
- **ZC-048**: Prevents replay buffer from defaulting to chess geometry, ensuring data integrity.
- **ZC-049**: Prevents MCTS tree corruption due to non-finite evaluator outputs.

## Verification
- **ZC-047**: Verified via reproduction script.
- **ZC-048/049**: Verified by code inspection of the restoration and validation logic.

## Risks
- Minimal risk. The fixes are targeted and follow existing coding patterns.
