# Brief for WP-M10-UCI-TIME

## ZC-221
- **Title**: Broken stdout pipe on GUI disconnect crashes with unhandled exception
- **Location**: ``python/uci/uci_engine.py:320-335``
- **Subsystem**: UCI
- **Details & Fix**: Broken stdout pipe on GUI disconnect crashes with unhandled exception. *Fix*: Catch `BrokenPipeError` and exit cleanly.

## ZC-222
- **Title**: `go ponder` exits and moves before `ponderhit`
- **Location**: ``python/uci/uci_engine.py:390-405``
- **Subsystem**: UCI
- **Details & Fix**: `go ponder` exits and moves before `ponderhit`. *Fix*: Wait for `ponderhit` before emitting `bestmove`.

## ZC-223
- **Title**: `score cp` raises on non-finite root value, discarding best move
- **Location**: ``python/uci/uci_engine.py:460-472``
- **Subsystem**: UCI
- **Details & Fix**: `score cp` raises on non-finite root value, discarding best move. *Fix*: Clamp non-finite scores to $\pm 10000$ cp.

## ZC-224
- **Title**: `max(10, ...)` simulation cap clamp forces late abort on slow CPU
- **Location**: ``python/uci/time_management.py:260-272``
- **Subsystem**: TIME
- **Details & Fix**: `max(10, ...)` simulation cap clamp forces late abort on slow CPU. *Fix*: Allow simulation cap to scale down to 1.

## ZC-225
- **Title**: EWMA throughput inflated by transposition cache hits to 20,000 sims/s
- **Location**: ``python/uci/time_management.py:310-325``
- **Subsystem**: TIME
- **Details & Fix**: EWMA throughput inflated by transposition cache hits to 20,000 sims/s. *Fix*: Count only genuine neural network evaluations in throughput EWMA.
