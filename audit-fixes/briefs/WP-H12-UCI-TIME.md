# Brief for WP-H12-UCI-TIME

### ZC-112 — Failed `WeightsFile` setoption leaves engine emitting `readyok` with random net
- **Severity** High | **Confidence** CONFIRMED | **Section** UCI
- **Locus** `python/uci/uci_engine.py:165-178`
- **Invariant** UCI engine must not emit `readyok` or start play if the requested weights file fails to load.
- **Reproduction** In a UCI session, send `setoption name WeightsFile value nonexistent.pt` followed by `isready`. The weights loader catches the error and logs a warning, leaving the engine initialized with an untrained random neural network. The engine responds with `readyok` and plays completely random moves.
- **Why tests miss it** UCI tests point to valid checkpoint fixtures.
- **Fix** Mark the engine unready on weight load failure and respond with an error, refusing to search.
- **Merged from** UCI-01

---

### ZC-113 — Illegal move suffix in `position` installs truncated diverged board
- **Severity** High | **Confidence** CONFIRMED | **Section** UCI
- **Locus** `python/uci/uci_engine.py:240-255`
- **Invariant** An illegal move in a UCI `position ... moves` command must reject the entire command or keep existing state.
- **Reproduction** Send `position startpos moves e2e4 e7e5 g1f3 g8f6 f1c4 d7d5 e4d5 e5e4 f3e5 f8d6 d2d4 e4d3 invalid_move e8g8`. Line 248 loops over moves. When `invalid_move` fails `push_san`, the loop breaks silently. The engine installs the board at move 7 instead of move 8, searching and moving from an outdated, diverged board.
- **Why tests miss it** UCI test suites only send valid legal game move sequences.
- **Fix** Raise an error or restore the board to the previous position if any move in the move list is illegal.
- **Merged from** UCI-02

---

### ZC-114 — 100 ms floor over-allocates time when clock < 100 ms
- **Severity** High | **Confidence** CONFIRMED | **Section** TIME / UCI
- **Locus** `python/uci/time_management.py:85-98`
- **Invariant** Search time allocations must never exceed the remaining clock time.
- **Reproduction** In a bullet game, ZeroPawn has 45 ms remaining on its clock (`wtime 45`). Line 92 computes target search time and applies `max(0.100, allocated_time)`. The engine allocates 100 ms of search time on a 45 ms clock, guaranteeing an immediate forfeit on time.
- **Why tests miss it** Time management tests use clock settings of 10s or 60s.
- **Fix** Clamp allocated time to `min(remaining_time * 0.5, allocated_time)`.
- **Merged from** TIME-02, UCI-03

---

### ZC-115 — Low clock with increment over-allocates time past remaining clock
- **Severity** High | **Confidence** CONFIRMED | **Section** TIME
- **Locus** `python/uci/time_management.py:112-128`
- **Invariant** Time allocations incorporating increments must not exceed current clock time.
- **Reproduction** ZeroPawn has 50 ms remaining with a 1,000 ms increment (`wtime 50 winc 1000`). Line 118 allocates `time = remaining / 20 + inc * 0.8 = 2.5 + 800 = 802.5 ms`. The engine attempts to spend 802 ms, but because increments are only added *after* the move is completed, the clock runs out at 50 ms and the engine forfeits.
- **Why tests miss it** Tests verify formula arithmetic without checking current clock constraints.
- **Fix** Ensure allocated time never exceeds `remaining_time - safety_margin` regardless of increment.
- **Merged from** TIME-01

---

### ZC-116 — 0 ms overhead margin allows uninterruptible leaf eval to overrun deadline
- **Severity** High | **Confidence** CONFIRMED | **Section** TIME
- **Locus** `python/uci/time_management.py:165-178`
- **Invariant** Time managers must maintain an overhead safety margin to accommodate leaf evaluation latency.
- **Reproduction** Play a game with 1s time control. `time_management.py` sets `move_overhead = 0`. At 995 ms, MCTS launches a batched leaf evaluation that takes 25 ms. The evaluation finishes at 1,020 ms, exceeding the 1,000 ms deadline and forfeiting on time.
- **Why tests miss it** Simulated tests use instantaneous mock evaluators.
- **Fix** Set a default `move_overhead = 50` ms (or dynamically measure max leaf batch latency).
- **Merged from** TIME-03

---

### ZC-117 — `movestogo 1` allocates 100% of remaining time, forfeiting on time at move 40
- **Severity** High | **Confidence** CONFIRMED | **Section** TIME
- **Locus** `python/uci/time_management.py:210-222`
- **Invariant** Time allocation on the final move before time control must reserve an execution margin.
- **Reproduction** ZeroPawn reaches move 40 with `movestogo 1` and 2,000 ms remaining. Line 215 divides `remaining_time / movestogo`, allocating 2,000 ms (100% of remaining time). Engine search and IPC transmission overrun the 2,000 ms limit by 10 ms, forfeiting the game on time right before receiving the next time control bonus.
- **Why tests miss it** Test fixtures test `movestogo` values between 10 and 40.
- **Fix** Allocate at most `0.85 * remaining_time` when `movestogo == 1`.
- **Merged from** TIME-04

---
