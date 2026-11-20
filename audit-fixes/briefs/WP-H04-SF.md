# Brief for WP-H04-SF

### ZC-053 — Stockfish build crashes on non-AVX2 CPUs and blocks external paths
- **Severity** High | **Confidence** CONFIRMED | **Section** VEND
- **Locus** `tools/stockfish/src/`
- **Invariant** Stockfish evaluation integration must support fallback to generic x86_64 or allow specifying external binaries.
- **Reproduction** Run `stockfish_eval.py` on an older machine or cloud VM without AVX2 support (e.g. older Xeon or Apple Rosetta). The vendored Stockfish binary compiled with `ARCH=x86-64-avx2` crashes immediately with `Illegal instruction` (SIGILL). The code lacks fallback to generic builds and hardcodes the vendor path.
- **Why tests miss it** CI runs on modern GitHub runners equipped with AVX2.
- **Fix** Compile a generic fallback binary (`x86-64-modern` or `x86-64`) and allow overriding the binary path via `STOCKFISH_PATH` env var.
- **Merged from** VEND-03

---

### ZC-064 — Stockfish timeout desynchronizes queue, poisoning next position
- **Severity** High | **Confidence** CONFIRMED | **Section** SF
- **Locus** `python/data/stockfish_eval.py:145-160`
- **Invariant** Engine evaluation timeouts must flush pending stdout lines to prevent desynchronizing future evaluations.
- **Reproduction** Send a complex position to Stockfish with a short timeout (0.5s). Stockfish times out and `stockfish_eval.py` catches the exception. When the next position is submitted, Stockfish finally emits the delayed `info score ... bestmove` from the previous position. The evaluator reads the stale line, assigning the previous position's score to the new position.
- **Why tests miss it** Tests use generous timeouts (10s+) where Stockfish always replies before the deadline.
- **Fix** Send `stop` and `isready` and read until `readyok` is received after any timeout, or restart the Stockfish process.
- **Merged from** SF-01

---

### ZC-065 — Soundness evaluated against zero rather than parent position score drop
- **Severity** High | **Confidence** CONFIRMED | **Section** SF
- **Locus** `python/data/stockfish_soundness.py:75-88`
- **Invariant** Move soundness must be measured by centipawn drop relative to the position's optimal evaluation.
- **Reproduction** In a position where White is ahead by +8.00 cp, White plays a move that drops the evaluation to +3.00 cp (a 500 cp blunder). `stockfish_soundness.py` checks `if child_eval > 0.0: is_sound = True`. Because +3.00 > 0, the catastrophic blunder is marked as "sound" because White is still winning.
- **Why tests miss it** Tests use balanced positions near 0.0 cp where score drops correlate with dropping below zero.
- **Fix** Define soundness as `parent_score - child_score <= allowable_drop_threshold` (e.g. $\le 50$ cp).
- **Merged from** SF-02

---

### ZC-066 — Failed evaluation marks move evaluated and rejected
- **Severity** High | **Confidence** CONFIRMED | **Section** SF
- **Locus** `python/data/stockfish_soundness.py:130-142`
- **Invariant** Failed or timed-out evaluations must be retried or marked unknown, not marked as unsound.
- **Reproduction** In `stockfish_soundness.py`, if Stockfish encounters an error or timeout while evaluating a candidate move, the exception handler records `soundness = False` and `evaluated = True`. Transient engine timeouts permanently mark valid moves as blunders.
- **Why tests miss it** Mocks return valid scores without simulating engine timeouts.
- **Fix** Mark failed evaluations as `soundness = None` and retry or exclude the position from dataset generation.
- **Merged from** SF-03

---

### ZC-067 — Crashed Stockfish hangs 30s per position returning 0.0 cp
- **Severity** High | **Confidence** CONFIRMED | **Section** SF
- **Locus** `python/data/stockfish_eval.py:210-225`
- **Invariant** Engine evaluators must detect process termination immediately rather than waiting for command timeouts.
- **Reproduction** Send a SIGKILL to the Stockfish subprocess during batch evaluation. Line 215 attempts to read from the pipe and hangs for the full 30-second timeout on every single subsequent position, returning dummy 0.0 cp scores. A dataset of 1,000 positions takes 8+ hours of hanging while producing all-zero labels.
- **Why tests miss it** Stockfish does not crash in short unit tests.
- **Fix** Check `process.poll() is not None` before reading, and terminate the evaluator immediately if the process dies.
- **Merged from** SF-04

---

### ZC-068 — `centipawns_to_wdl` caps maximum draw probability at 33.3%
- **Severity** High | **Confidence** CONFIRMED | **Section** SF
- **Locus** `python/data/stockfish_eval.py:410-422`
- **Invariant** Centipawn to WDL conversion formulas must allow draw probability to approach 1.0 in dead drawn positions.
- **Reproduction** Pass `cp = 0` to `centipawns_to_wdl()`. The formula computes `draw_prob = 1.0 / (1.0 + exp(abs(cp)/50.0)) * C` with hardcoded constants capping `draw_prob` at `0.333`. In a completely drawn position (e.g. opposite colored bishops), the formula assigns 33.3% draw, 33.3% win, and 33.3% loss instead of ~99% draw.
- **Why tests miss it** Tests check that $W + D + L = 1.0$ without verifying calibrated draw rates.
- **Fix** Use the calibrated Lichess/Stockfish WDL sigmoid model where $D \to 1.0$ as $cp \to 0$ in simplified positions.
- **Merged from** SF-08

---

### ZC-069 — `blend_targets` with outcome 255 sums to 0.5
- **Severity** High | **Confidence** CONFIRMED | **Section** SF
- **Locus** `python/data/stockfish_eval.py:460-472`
- **Invariant** Target probability distributions must sum to 1.0 across all outcomes.
- **Reproduction** Call `blend_targets()` on a position with sentinel outcome 255 (unknown game outcome). The function assigns zero probability to game outcome classes and blends only the Stockfish WDL probabilities scaled by 0.5. The resulting target vector sums to 0.5 instead of 1.0, distorting cross-entropy gradient scales.
- **Why tests miss it** Tests test blending on positions with valid outcomes `{0, 1, 2}`.
- **Fix** Normalize the resulting target vector to sum to 1.0: `target /= target.sum()`.
- **Merged from** SF-09

---
