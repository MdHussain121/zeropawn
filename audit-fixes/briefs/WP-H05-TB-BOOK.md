# Brief for WP-H05-TB-BOOK

### ZC-070 — `has_dtz()` checks private `_dtz` instead of `dtz`
- **Severity** High | **Confidence** CONFIRMED | **Section** TB
- **Locus** `python/selfplay/tb_adjudicate.py:180-186`
- **Invariant** Tablebase adjudicators must query public tablebase properties.
- **Reproduction** Call `TablebaseAdjudicator.has_dtz()`. Line 182 inspects `hasattr(self.tablebase, "_dtz")`. In modern versions of python-chess, the tablebase wrapper exposes the public attribute `dtz`. The check returns `False`, causing the adjudicator to believe DTZ tables are absent and disabling DTZ adjudication entirely.
- **Why tests miss it** Test fixtures use mock tablebase objects that define `_dtz`.
- **Fix** Check `getattr(self.tablebase, "dtz", None) is not None`.
- **Merged from** TB-04

---

### ZC-071 — `download_syzygy.py` missing `import shutil`
- **Severity** High | **Confidence** CONFIRMED | **Section** TB
- **Locus** `scripts/download_syzygy.py:12-18`
- **Invariant** Standalone scripts must import all standard library modules required by their execution paths.
- **Reproduction** Run `python scripts/download_syzygy.py --destination /tmp/tb`. When extracting or moving downloaded tablebase shards, line 145 calls `shutil.move()`. The script crashes immediately with `NameError: name 'shutil' is not defined`.
- **Why tests miss it** Tablebase downloading is not run in continuous integration due to network and bandwidth constraints.
- **Fix** Add `import shutil` at the top of `scripts/download_syzygy.py`.
- **Merged from** TB-05

---

### ZC-072 — `optimal_indices` encoding failure falls back to arbitrary move
- **Severity** High | **Confidence** CONFIRMED | **Section** TB
- **Locus** `python/selfplay/tb_adjudicate.py:240-252`
- **Invariant** Tablebase move selection must fall back to valid legal moves when action index translation fails.
- **Reproduction** In `tb_adjudicate.py`, if translating an optimal tablebase move to an action index fails (e.g. underpromotion indexing edge case), the exception handler catches the error and selects `legal_moves[0]`. This often plays an immediate blunder (such as offering queen for free) while reporting that the move was tablebase-adjudicated.
- **Why tests miss it** Synthetic tests use simple pawnless endgame positions where move encoding never fails.
- **Fix** Fall back to standard MCTS search when tablebase move encoding encounters an error.
- **Merged from** TB-07

---

### ZC-073 — `MatchRunner` opening book non-deterministic and thread-unsafe across games
- **Severity** High | **Confidence** CONFIRMED | **Section** BOOK
- **Locus** `python/eval/match_runner.py:145-158`
- **Invariant** Match evaluations with randomized opening selection must be deterministic and thread-safe.
- **Reproduction** Run `MatchRunner` with multiple concurrent game threads. Line 150 calls `random.choice(book_openings)` using Python's global unseeded `random` module. Thread scheduling races scramble the order of opening selection across runs, yielding non-reproducible match results between identical commits.
- **Why tests miss it** Tests run sequentially on a single thread.
- **Fix** Pass a seeded `random.Random(seed + game_id)` instance to each game worker.
- **Merged from** BOOK-03

---

### ZC-074 — Train/val split hashes individual positions rather than opening lines
- **Severity** High | **Confidence** CONFIRMED | **Section** BOOK
- **Locus** `python/data/opening_corpus.py:85-96`
- **Invariant** Opening dataset partitions must split entire game trees or opening lines to prevent data leakage.
- **Reproduction** Split an opening corpus into train and val using `opening_corpus.py`. The script hashes individual FEN strings. In an opening sequence (e.g. Ruy Lopez), ply 4 is assigned to train while ply 5 of the same line is assigned to val. The model is tested on transpositions and subsequent plies of positions it trained on.
- **Why tests miss it** Cross-validation metrics look excellent because the model memorizes the continuations.
- **Fix** Partition datasets by opening ECO code or root game PGN identifier.
- **Merged from** BOOK-08

---
