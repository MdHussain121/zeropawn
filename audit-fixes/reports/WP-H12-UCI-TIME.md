# WP-H12-UCI-TIME Remediation Report

## IDs Remediated
- **ZC-112**: Failed `WeightsFile` setoption leaves engine emitting `readyok` with random net
- **ZC-113**: Illegal move suffix in `position` installs truncated diverged board
- **ZC-114**: 100 ms floor over-allocates time when clock < 100 ms
- **ZC-115**: Low clock with increment over-allocates time past remaining clock
- **ZC-116**: 0 ms overhead margin allows uninterruptible leaf eval to overrun deadline
- **ZC-117**: `movestogo 1` allocates 100% of remaining time, forfeiting on time at move 40

---

## Changes

### ZC-112
- **Locus**: `python/uci/uci_engine.py` (`_load_model`, `setoption`)
- In `_load_model()`, when loading a requested weights file fails (e.g. `FileNotFoundError` or corrupted weights):
  - Sets `self._init_done = False` and `self._model_required = True`.
  - Sets `self.checkpoint_path = path`.
  - Clears `self.model = None` and `self.model_info = {}` (and clears MCTS tree / move history) to ensure an untrained random net or stale net is never used.
- In `setoption`:
  - When `opt_name == "weightsfile"`, if `_load_model` returns `False`, an error info string is written to stdout: `info string error loading weights: <reason>`.
- In `isready`:
  - `_ensure_initialized("isready")` attempts to load `checkpoint_path`, fails, emits `info string engine initialization failed: <reason>`, and withholds `readyok`.
- In `go`:
  - `_ensure_initialized("go")` fails closed, emitting `info string engine not initialized: <reason>` followed by `bestmove 0000`, refusing to search.

### ZC-113
- **Locus**: `python/uci/uci_engine.py` (`position` command handler)
- In `position`, when replaying moves from the `moves` suffix:
  - Validates each move with `new_game.is_legal(move_uci)`.
  - If any move is illegal or fails `make_move_uci()`, logs an error and emits an info string: `info string rejected illegal move in position command: <move_uci>`.
  - Returns `True` immediately, rejecting the position command and leaving `self.game`, `self.prev_fen`, `self.prev_moves`, and `self.mcts` unchanged.
  - Prevents installing a truncated, diverged board.

### ZC-114
- **Locus**: `python/uci/time_management.py` (`allocate_clock_ms`)
- In `allocate_clock_ms()`, when the clock is low (`total_ms < 200.0 ms`, including `< 100 ms` bullet situations):
  - Clamps allocated time to `min(total_ms * 0.5, allocated)`.
  - Guarantees the 100 ms floor never over-allocates beyond remaining clock time, preventing immediate forfeit on time.

### ZC-115
- **Locus**: `python/uci/time_management.py` (`allocate_clock_ms`)
- In `allocate_clock_ms()`, when increments are present:
  - Increments are credited only *after* a move is completed.
  - For `total_ms >= 200.0 ms`, clamps allocated time to `max_spendable = max(1.0, total_ms - safety_margin)` where `safety_margin = move_overhead_ms` (50 ms default).
  - For `total_ms < 200.0 ms`, clamps to `min(total_ms * 0.5, allocated)`.
  - Guarantees search time allocation incorporating increments never exceeds the currently available clock time.

### ZC-116
- **Locus**: `python/uci/time_management.py`, `python/uci/uci_engine.py`
- Defined `DEFAULT_MOVE_OVERHEAD_MS = 50.0` and `move_overhead = DEFAULT_MOVE_OVERHEAD_MS` in `time_management.py`.
- Updated `SearchTimeManager.__init__(move_overhead=50.0)` to maintain `self.move_overhead = 50.0` and `self.move_overhead_ms = 50.0`.
- Initialized `self.move_overhead = DEFAULT_MOVE_OVERHEAD_MS` in `UCIEngine.__init__()`.
- Exposed `setoption name Move Overhead value <val>` in `UCIEngine` to update both engine and time manager overhead values.
- Passed `move_overhead_ms` to `allocate_clock_ms()` in `UCIEngine.allocate_time()` so the search deadline is set to allow leaf evaluation batch latency and IPC without deadline overruns.

### ZC-117
- **Locus**: `python/uci/time_management.py` (`allocate_clock_ms`)
- In `allocate_clock_ms()`, when `moves_to_go == 1`:
  - Computes `share = total_ms * 0.85`.
  - Enforces `allocated = min(allocated, total_ms * 0.85)`.
  - Guarantees the engine reserves at least a 15% execution margin on the final move before time control, avoiding time forfeits on move 40.

---

## Verification Evidence
All 47 tests across the UCI and time management test suites pass cleanly:
- `tests/test_wp_h12_uci_time.py` (6 passed):
  - `test_zc112_failed_weights_file_setoption`: Verifies `WeightsFile` failure sets `_init_done=False`, withholds `readyok`, and causes `go` to return `bestmove 0000` with `engine not initialized`.
  - `test_zc113_illegal_move_suffix_rejects_and_preserves_position`: Verifies illegal move suffix rejects the command, emits info string, and preserves existing position without truncated state.
  - `test_zc114_low_clock_floor_clamped`: Verifies 45 ms clock allocates <= 22.5 ms, never exceeding 50% remaining time.
  - `test_zc115_low_clock_with_large_increment`: Verifies low clock with 1,000 ms increment never exceeds remaining clock time.
  - `test_zc116_move_overhead_margin`: Verifies default 50 ms move overhead in `SearchTimeManager` and `UCIEngine`, and `setoption name Move Overhead` dynamically updates it.
  - `test_zc117_movestogo_1_allocates_at_most_85_percent`: Verifies `movestogo 1` allocates at most 85% of remaining time.
- `tests/test_time_management.py` (15 passed)
- `tests/test_uci.py` (8 passed)
- `tests/test_uci_cold_start_readiness.py` (9 passed)
- `tests/test_uci_protocol.py` (1 passed)
- `tests/test_uci_stall_safety.py` (8 passed)

---

## Risks
None. Fixes strictly preserve established UCI protocol compliance and time management shapes for normal clocks while enforcing safety invariants under extreme clock conditions and error states.
