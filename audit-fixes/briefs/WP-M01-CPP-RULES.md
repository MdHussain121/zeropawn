# Brief for WP-M01-CPP-RULES

- **ZC-165 (RULES-01, `cpp/src/chess_game.cpp:66`)**: Halfmove clock stored as `uint8_t` in chess-library, wrapping modulo 256 on positions reaching ply 256. *Fix*: Cast or extend halfmove clock storage to `uint16_t`.
- **ZC-166 (ENC-02, `python/constants.py:38-42`)**: Stale en-passant documentation in `constants.py` describes phantom EP hashing. *Fix*: Update docstring to match canonical `isEpSquareValid` semantics.
- **ZC-167 (ENC-03, `cpp/src/encoder.cpp:210-218`)**: `index_to_move` missing friendly piece color validation on source square. *Fix*: Assert `piece_at(from_sq).color() == side_to_move`.
- **ZC-168 (MCTS-02, `cpp/src/mcts.cpp:312-328`)**: Batched vs serial search visit dispersion on small simulation counts ($N \le 50$). *Fix*: Add visit redistribution smoothing for batched root expansions.
- **ZC-171 (BIND-06, `cpp/src/bindings.cpp:330-338`)**: `is_repetition(0)` returns True on non-repeated states due to boundary comparison. *Fix*: Require `history_count >= count`.
- **ZC-172 (BIND-08, `python/chessrl_cpp.py:18-24`)**: Hardcoded `.pyd` extension in `chessrl_cpp.py` breaks Linux/macOS shared object loading. *Fix*: Use `importlib.machinery.EXTENSION_SUFFIXES`.
- **ZC-173 (VEND-02, `cpp/src/mcts.cpp:610-618`)**: MCTS tree reuse depends on unspecified vendor move generation ordering. *Fix*: Sort legal moves deterministically before assigning action indices.
- **ZC-226 (TIME-07, `cpp/src/mcts.cpp:780-795`)**: Batched MCTS loops omit 1 ms wall-clock poll, creating 300 ms abort latency. *Fix*: Poll abort callback every 10 iterations.
