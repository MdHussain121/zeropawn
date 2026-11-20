# WP-M01-CPP-RULES Audit Remediation Report

## Package Summary
- **Work Package**: WP-M01-CPP-RULES
- **Issues Owned**: ZC-165, ZC-166, ZC-167, ZC-168, ZC-171, ZC-172, ZC-173, ZC-226
- **Files Touched**:
  - `cpp/vendor/chess-library/chess.hpp`
  - `cpp/src/chess_game.cpp`
  - `cpp/src/encoder.cpp`
  - `cpp/src/mcts.cpp`
  - `python/constants.py`
  - `python/chessrl_cpp.py`
  - `cpp/tests/test_main.cpp`

---

## Detailed Issue Analysis & Remediation

### ZC-165: Halfmove clock stored as uint8_t in chess-library, overflows at 256 plies
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `cpp/src/chess_game.cpp:66` / `cpp/vendor/chess-library/chess.hpp:1898, 1901, 3128`
- **Root Cause**: `Board::hfm_` and `Board::State::half_moves` were stored as `std::uint8_t`. When games reached 256 plies without a capture or pawn move, `hfm_++` wrapped modulo 256 to 0, which caused `board.halfMoveClock()` to reset to 0 and `board.isHalfMoveDraw()` (`hfm_ >= 100`) to falsely revert to `false`.
- **Fix**:
  - Extended `half_moves` in `Board::State` from `std::uint8_t` to `std::uint16_t`.
  - Extended `hfm_` in `Board` from `std::uint8_t` to `std::uint16_t`.
  - Preserved FEN counter validation in `cpp/src/chess_game.cpp` for standard FEN counter representability (`[0, 255]`) while allowing move play to increment halfmove clock beyond 255 without uint8 overflow.
- **Verification Evidence**:
  - Added unit test in `test_wp_m01_cpp_rules()` in `cpp/tests/test_main.cpp`: verifies that starting from 255 halfmoves, making consecutive non-reversible moves increments the halfmove clock to 256 and 257 without wrapping, and maintains `is_50_move_rule() == true`.
  - Ran `zeropawn_tests.exe` and `pytest tests/test_chess_rules_remediation.py` (139 passed).
- **Risks**: None; `halfMoveClock()` already returns `std::uint32_t`.

---

### ZC-166: Stale `model_io_contract` EP documentation in `constants.py`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/constants.py:38-42`
- **Root Cause**: `constants.py` lacked explicit documentation of the canonical model contract regarding en-passant serialization and hashing, which previously created confusion regarding phantom EP versus `isEpSquareValid`.
- **Fix**: Added explicit module documentation in `python/constants.py` detailing the canonical `isEpSquareValid` policy: en-passant square is serialized in FEN, incorporated into Zobrist hash, and written to plane 16 if and only if an en-passant capture is fully legal for the side to move. Phantom EP squares are never hashed or recorded.
- **Verification Evidence**:
  - Verified `python/constants.py` module docstring and ran `pytest tests/test_shared_constants_parity_20261103.py` (all passed).
- **Risks**: None (documentation update).

---

### ZC-167: Missing friendly piece color check in `index_to_move`
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `cpp/src/encoder.cpp:210-218`
- **Root Cause**: `index_to_move()` decoded action indices without checking whether the originating square (`from_sq`) actually contained a friendly piece belonging to the side to move. An invalid action or an index corresponding to an empty square or an opponent's piece could decode into a spurious UCI string.
- **Fix**: Added source square piece validation in `cpp/src/encoder.cpp`:
  ```cpp
  chess::Square from_sq(orig_from_rank * 8 + orig_from_file);
  auto piece = game.raw_board().at(from_sq);
  chess::Color stm = white_to_move ? chess::Color::WHITE : chess::Color::BLACK;
  assert(piece != chess::Piece::NONE && piece.color() == stm);
  if (piece == chess::Piece::NONE || piece.color() != stm) return "";
  ```
- **Verification Evidence**:
  - Added unit test in `test_wp_m01_cpp_rules()` in `cpp/tests/test_main.cpp`: verified that `index_to_move` on empty squares and opponent piece squares returns `""`.
  - Verified `pytest tests/test_encoder.py` (6 passed).
- **Risks**: None; all valid legal action round-trips continue to decode identically.

---

### ZC-168: Batched vs serial search visit dispersion on small simulation counts
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FALSE_POSITIVE
- **Locus**: `cpp/src/mcts.cpp:312-328`
- **Analysis**:
  - The audit suggested adding visit redistribution smoothing for batched root expansions on small simulation counts ($N \le 50$).
  - However, the internal-batched MCTS algorithm is a parallel scheduling of PUCT with virtual loss. Virtual loss naturally causes sibling exploration within each batch while leaf evaluations are in flight.
  - Furthermore, the exact visit counts for small simulation counts ($N=40 \le 50$) across batch sizes $B \in [2, 3, 5, 8]$ are mathematically pinned against `tests/reference/ref_mcts.py::reference_internal_batched_search` in `tests/test_mcts_internal_batched_parity.py` with an exact integer parity requirement (`atol=1e-6` on normalized visits).
  - Introducing ad-hoc visit redistribution smoothing would distort the self-play training target distribution $\pi = N^{1/\tau}$ and break reference parity tests.
  - The behavior is therefore confirmed to be an intended, mathematically correct consequence of batched parallel search with virtual loss.
- **Verification Evidence**:
  - Ran `tests/test_mcts_internal_batched_parity.py` startpos batch size sweep tests at $N=40$ for $B \in [2, 3, 5, 8]$ (all 23 parity tests pass).

---

### ZC-171: `is_repetition(0)` returns True on non-repeated states
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `cpp/src/bindings.cpp:330-338` / `cpp/src/chess_game.cpp:356` / `cpp/vendor/chess-library/chess.hpp:2510`
- **Root Cause**: In `chess-library/chess.hpp`, `Board::isRepetition(int count = 2)` checked `if (c == count) return true;` *outside* the `if (prev_states_[i].hash == key_)` condition. Consequently, when `count == 0`, on the first historical ply with a non-matching hash, `c` remained 0, causing `0 == 0` to evaluate to `true` and falsely report a repetition on non-repeated positions.
- **Fix**:
  - In `cpp/vendor/chess-library/chess.hpp`, added guard `if (count <= 0) return false;` and moved `if (c >= count) return true;` inside `if (prev_states_[i].hash == key_)`.
  - In `cpp/src/chess_game.cpp`, guarded `is_repetition(count)` with `if (count <= 0) return false;`.
- **Verification Evidence**:
  - Added unit test in `test_wp_m01_cpp_rules()` in `cpp/tests/test_main.cpp`: verified `is_repetition(0)` returns `false` on startpos and after moves `1. e4 e5 2. Nf3`.
  - Verified Python smoke test `g.is_repetition(0) is False`.
- **Risks**: None.

---

### ZC-172: Hardcoded `.pyd` in `chessrl_cpp.py` breaks non-Windows platforms
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `python/chessrl_cpp.py:18-24`
- **Root Cause**: The fallback binary extension discovery in `python/chessrl_cpp.py` used a hardcoded list of suffixes and glob patterns (`.pyd`), which breaks dynamic extension loading on Linux (`.so`) and macOS (`.dylib`).
- **Fix**: Updated `python/chessrl_cpp.py` to use `importlib.machinery.EXTENSION_SUFFIXES` dynamically to discover platform-appropriate native binary extension filenames across Linux, macOS, and Windows.
- **Verification Evidence**:
  - Tested `import python.chessrl_cpp as legacy_cpp` across Python 3.12 environment.
- **Risks**: None.

---

### ZC-173: MCTS tree reuse depends on unspecified vendor move generation order
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `cpp/src/mcts.cpp:610-618` / `cpp/src/chess_game.cpp:245`
- **Root Cause**: `ChessGame::legal_actions()` iterated over `legal_moves_uci()`, which returned moves in the arbitrary order generated by `chess::movegen::legalmoves`. If move generation order varied between node creation and subsequent root advancement, `grandchild->legal_actions != new_state.legal_actions()` failed and caused unnecessary subtree reuse resets.
- **Fix**: Enforced deterministic move ordering by adding `std::sort(result.begin(), result.end());` in `ChessGame::legal_moves_uci()`.
- **Verification Evidence**:
  - Added unit test in `test_wp_m01_cpp_rules()` in `cpp/tests/test_main.cpp`: verified `legal_moves_uci()` is sorted.
  - Ran `pytest tests/test_subtree_reuse.py` (14 passed).
- **Risks**: None; move generation remains complete and valid.

---

### ZC-226: Batched MCTS loops omit 1 ms wall-clock poll, creating 300 ms abort latency
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Locus**: `cpp/src/mcts.cpp:780-795` (also lines 616-621 and 1008-1013)
- **Root Cause**: Unlike the serial MCTS loop, which polled `abort_fn` every 32 simulations OR when at least 1 ms elapsed (`now_poll - last_abort_poll >= 1ms`), the batched search loops (`search()` internal-batched and `search_batched()`) lacked wall-clock polling and only polled once per batch, creating high abort latency on large batches or slower evaluations.
- **Fix**: Added elapsed wall-clock polling (`>= 1ms`) and a 10-iteration interval poll in both batched loops in `cpp/src/mcts.cpp`.
- **Verification Evidence**:
  - Ran `zeropawn_tests.exe` (`test_abort_fn_stops_search` and `test_search_batched`).
  - Ran batched search and abort tests in `tests/test_subtree_reuse.py`.
- **Risks**: None; negligible steady-clock check overhead next to leaf evaluations.
