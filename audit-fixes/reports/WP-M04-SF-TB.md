# WP-M04-SF-TB Remediation Report

## IDs Remediated
- **ZC-186** (SF-05): Stockfish cache key omits halfmove clock, returning stale scores on 50-move rule draws.
- **ZC-187** (SF-06): Stockfish multi-threading and hash retention non-deterministic across evaluations.
- **ZC-188** (SF-10): Shallow node budgets flip 6% of soundness labels (minimum 50,000 nodes).
- **ZC-189** (TB-03): `TablebaseAdjudicator.get_instance` re-initializes on relative paths.
- **ZC-190** (TB-06): Network probe failure counted as decisive win in `tb_feasibility.py`.
- **ZC-261** (DOCS-08): `download_syzygy.py` fetches unauthenticated hashes and overwrites manifest.

---

## Changes

### ZC-186
- **Locus**: `python/data/stockfish_soundness.py:171, 182, 280`, `python/data/stockfish_eval.py:331`
- Updated cache key generation in `StockfishSoundnessEvaluator.evaluate_candidate_move()` and `StockfishSoundnessEvaluator.evaluate_corpus_positions()` to incorporate `parent_board.halfmove_clock` (and `board.halfmove_clock`).
- Added `make_stockfish_cache_key()` helper in `python/data/stockfish_eval.py` that formats keys as `{epd}_{halfmove}_{move}_{nodes}` or `{epd}_{halfmove}_pos_{nodes}`.
- Prevents cache collisions where a position near a 50-move rule draw (e.g., halfmove clock = 98) would erroneously return the non-draw score evaluated at halfmove clock = 0 (or vice versa).

### ZC-187
- **Locus**: `python/data/stockfish_eval.py:148, 245, 348, 444`, `python/data/stockfish_soundness.py:43, 103`
- Set `Threads=1` as the default in `StockfishEvaluator.__init__`, `generate_value_targets_for_dataset()`, and CLI arguments. Single-threaded search eliminates multi-threaded split-point non-determinism at fixed node counts.
- Added `clear_hash()` method to `StockfishEvaluator`: sends `setoption name Clear Hash` and `isready`, waits for `readyok`, and flushes queue.
- Updated `evaluate_fen(..., clear_hash=True)` to clear transposition table entries prior to search by default, ensuring position evaluations are deterministic and independent of prior evaluation history.
- Added transposition table clearing before queries in `StockfishSoundnessEvaluator._evaluate_fen()`.

### ZC-188
- **Locus**: `python/data/stockfish_soundness.py:32, 42, 173, 283`
- Introduced `MIN_SOUNDNESS_NODES = 50000` constant.
- Updated `StockfishSoundnessEvaluator.__init__` default node budget from 25,000 to 50,000 nodes, and clamped `self.nodes = max(MIN_SOUNDNESS_NODES, int(nodes))`.
- Updated `evaluate_candidate_move()` and `evaluate_corpus_positions()` to enforce `nodes_budget = max(MIN_SOUNDNESS_NODES, nodes if nodes is not None else self.nodes)`, preventing shallow searches from flipping soundness labels.

### ZC-189
- **Locus**: `python/selfplay/tb_adjudicate.py:40-52, 126-140`
- Added `_resolve_tablebase_path()` static helper using `Path.resolve()` to normalize tablebase paths into canonical absolute paths before instance creation or comparison.
- Updated `TablebaseAdjudicator.__init__` and `TablebaseAdjudicator.get_instance()` to resolve `tablebase_path` before checking `cls._instance.tablebase_path != resolved_path`.
- Relative paths (e.g. `"data/syzygy"`, `Path("data/syzygy")`, `"./data/syzygy"`) now resolve identically to canonical absolute paths, preserving singleton idempotence without re-initializing or closing existing tablebase handles.

### ZC-190
- **Locus**: `scripts/tb_feasibility.py:142-180`
- Identified root cause in `tb_feasibility.py` where `new_decisive = len(games) - new_draws` implicitly counted all unresolved network probes (`cat is None`) on drawn games as decisive wins.
- Fixed accounting: network probe failures are categorized as inconclusive (`inconclusive_draws` and `inconclusive_decisive`).
- Games where network probes fail retain their original outcome (inconclusive draw / inconclusive decisive) and are reported distinctly under `network_failures` and `inconclusive`. Failed probes are never counted as decisive wins or converted to wins.

### ZC-261
- **Locus**: `scripts/download_syzygy.py:36-125, 175-300`
- Replaced unauthenticated HTTP/HTTPS checksum scraping from external mirrors with `load_manifest()` and `get_expected_checksums()`, reading directly from the checked-in `docs/syzygy_manifest.txt`.
- Manifest serves as the authoritative verification authority containing piece coverage, byte sizes, magic bytes (`71e8235d`), and SHA-256 hashes for all 145 .rtbw tablebase files.
- `download_single_file()` validates files using streaming SHA-256 and expected size.
- Removed the manifest overwrite logic in `main()`, ensuring `docs/syzygy_manifest.txt` remains intact and unmodified.

---

## Verification Evidence
- Linting: `ruff check` passes cleanly on all modified files with 0 warnings:
  - `python/data/stockfish_eval.py`
  - `python/data/stockfish_soundness.py`
  - `python/selfplay/tb_adjudicate.py`
  - `scripts/download_syzygy.py`
  - `scripts/tb_feasibility.py`
  - `tests/test_wp_m04_remediation.py`
- Pytest suite:
  - `tests/test_wp_m04_remediation.py` (6 passed in 0.35s):
    - `test_zc186_halfmove_clock_in_cache_keys`: Cache key isolation across different halfmove clocks.
    - `test_zc187_stockfish_threads_one_and_clear_hash`: Threads=1 default and Clear Hash execution.
    - `test_zc188_soundness_minimum_node_budget_50000`: Minimum 50k node budget clamping.
    - `test_zc189_tablebase_adjudicator_relative_path_idempotence`: Relative path singleton idempotence.
    - `test_zc190_tb_feasibility_probe_network_error_not_decisive`: Network error inconclusive accounting.
    - `test_zc261_download_syzygy_manifest_authority_no_overwrite`: Manifest authority verification without rewriting.
  - `tests/test_stockfish_soundness.py` (5 passed)
  - `tests/test_stockfish_eval.py` (5 passed)
  - `tests/test_stockfish_target.py` (4 passed)
  - `tests/test_syzygy_remediation.py` (30 passed, 1 skipped)
  - `tests/test_audit_wp_h05.py` (8 passed)

---

## Risks
None. All changes preserve public API contracts, ensure determinism across evaluations, and eliminate data contamination risks.
