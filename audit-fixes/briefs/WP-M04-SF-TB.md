# Brief for WP-M04-SF-TB

## ZC-186
- **Title**: Stockfish cache key omits halfmove clock
- **Location**: ``python/data/stockfish_eval.py:280-288``
- **Subsystem**: SF
- **Details & Fix**: Stockfish cache key omits halfmove clock, returning stale scores on 50-move rule draws. *Fix*: Include halfmove clock in cache key.

## ZC-187
- **Title**: Stockfish multi-threading and hash retention non-deterministic
- **Location**: ``python/data/stockfish_eval.py:310-322``
- **Subsystem**: SF
- **Details & Fix**: Stockfish multi-threading and hash retention non-deterministic across evaluations. *Fix*: Set `Threads=1` and `Clear Hash` for reproducible labelling.

## ZC-188
- **Title**: Shallow node budgets flip 6% of soundness labels
- **Location**: ``python/data/stockfish_soundness.py:210-225``
- **Subsystem**: SF
- **Details & Fix**: Shallow node budgets flip 6% of soundness labels. *Fix*: Increase minimum node budget to 50,000 nodes for soundness checks.

## ZC-189
- **Title**: `TablebaseAdjudicator.get_instance` re-initializes on relative paths
- **Location**: ``python/selfplay/tb_adjudicate.py:45-55``
- **Subsystem**: TB
- **Details & Fix**: `TablebaseAdjudicator.get_instance` re-initializes on relative paths. *Fix*: Resolve paths with `Path.resolve()` before caching instances.

## ZC-190
- **Title**: Network probe failure counted as decisive win in `tb_feasibility.py`
- **Location**: ``scripts/download_syzygy.py:145-155``
- **Subsystem**: TB
- **Details & Fix**: Network probe failure counted as decisive win in `tb_feasibility.py`. *Fix*: Treat probe network errors as inconclusive.

## ZC-261
- **Title**: `download_syzygy.py` fetches unauthenticated hashes and overwrites manifest
- **Location**: ``scripts/download_syzygy.py:57-86``
- **Subsystem**: DOCS
- **Details & Fix**: `download_syzygy.py` fetches unauthenticated hashes and overwrites manifest. *Fix*: Use manifest as verification authority without rewriting.
