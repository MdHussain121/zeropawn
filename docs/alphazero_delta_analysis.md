# ZeroPawn ↔ AlphaZero: Delta Analysis and Change-Impact Study

> **Historical snapshot (superseded 2026-12-04):** This 2026-11-17 analysis reflects the v1 19-plane / 8.6M-parameter architecture (`STATE_SIZE = 1216`), which was superseded by the 32-plane v2 / 4.39M-parameter architecture (`STATE_SIZE = 2048`).

**Status:** Reference analysis. Not a strength claim. Not a reproduction claim.
**Date:** 2026-11-17
**Subject:** ZeroPawn (this repository) vs. the AlphaZero chess system of
Silver et al., *Science* 362, 1140–1144 (2018) and its supplementary material.
**Scope:** Structural deltas (model, search, data, training, infrastructure,
wall-clock cost); impact analysis for architecture changes toward AlphaZero;
pruning feasibility in search and training; dataset representation and storage
economics.

**Verification status:** every ZeroPawn number below is read from the code or
measured on the machine (disk sizes, parameter counts, MAC arithmetic). Every
AlphaZero number is cited to its paper. **No training campaign, self-play
benchmark, match, or A/B experiment was run for this report.** All
"would it help?" answers are reasoned estimates; §VII lists exactly what is
unmeasured and what would settle each question.

---

## Table of contents

| Part | Contents |
|---|---|
| **0** | Executive summary |
| **I** | AlphaZero delta: side-by-side, model, search, data, objective, time |
| **II** | Change-impact analysis: what each AlphaZero trait would cost |
| **III** | Pruning: what exists, what helps, what hurts |
| **IV** | Data representation and storage: uint8, VRAM, byte budgets |
| **V** | Findings register (prioritized) |
| **VI** | Corrections log |
| **VII** | Verification status, open questions, reproduction |
| **VIII** | Memory budget: VRAM and host RAM per scenario |
| **IX** | Core audit: search engine and trainer defects |
| **A** | Appendix: measured constants |
| **B** | Appendix: sources |

---

# Part 0 — Executive summary

ZeroPawn is **not** a reproduction of AlphaZero. It is an
**AlphaZero-inspired system in the Leela Chess Zero / KataGo family**. It shares
AlphaZero's PUCT search and self-play closure, and differs in five structural ways:

1. **Supervised warm start** on human master games. AlphaZero starts from random
   weights and never sees human data.
2. **Human and tactical positions mixed into the RL replay buffer** (25% → 5%)
   where AlphaZero uses 100% self-play.
3. **A smaller network** (8,624,931 params vs ≈24M) whose **policy head is a dense
   `Linear(1024→4672)`** holding 56% of all parameters, and whose **value head is
   a 3-way WDL softmax** where AlphaZero uses a scalar `tanh`.
4. **Playout-cap randomization** (800 sims on 25% of moves, 150 otherwise) instead
   of a uniform 800-sim budget.
5. **≈4,000× less self-play volume in the same wall-clock time** on this hardware —
   which is the reason items 1 and 2 exist.

The headline AlphaZero claim — chess learned from rules alone, with no human
knowledge — **cannot be reproduced by this codebase, by construction.** Calling
ZeroPawn "AlphaZero-style" is accurate as architecture, not as methodology.

**Ten headline results:**

| # | Result | Where |
|---|---|---|
| 1 | Forward cost is **233.3M MACs/position** vs AlphaZero's **1.53B** — a **6.6×** ratio | §2.1 |
| 2 | The dense policy head is **56% of parameters but only 2.1% of compute** — it is an overfitting problem, not a speed problem | §2.1 |
| 3 | **Throughput is bounded by self-play generation**, not training: 43 positions/s measured, ~4.2 years to AlphaZero's game count | §6.3 |
| 4 | **Tree reuse is off by default** and every move rebuilds from scratch — the cheapest available throughput win | §3.2 |
| 5 | **75% of self-play positions carry no policy signal**, because policy CE is masked to full-search rows | §3.1 |
| 6 | Of four AlphaZero architecture traits, **three are nearly free in FLOPs**; only 20×256 costs anything (**×6.6**) | §9–§13 |
| 7 | **Two of the four traits would make the engine worse** here: scalar value head (draw modelling) and 20×256 (capacity without data) | §11, §12 |
| 8 | Of four pruning candidates, **one helps** (the `max_nodes` cliff), one is marginal, and **two don't move the needle** | §15–§20 |
| 9 | **uint8 plane storage is lossless** — 18 of 19 planes are exactly binary, the 19th is a 101-value clock — but the real risk is **train/serve parity**, not precision | §21–§22 |
| 10 | Your storage problem is **not** the 6.2 GB supervised dataset; it is the **11.79 GB replay buffer**, of which 9.34 GB is visit vectors that are **75% unused** | §24 |

---

# Part I — The AlphaZero delta

## 1. Side-by-side

| Dimension | AlphaZero (DeepMind) | ZeroPawn (this repo) |
|---|---|---|
| Initialization | random weights | supervised warm start on human 2500+ Elo PGNs |
| Human data in training | none, ever | 384,587 SL positions + 754,453 tactics; 25%→5% of every RL batch |
| Network | 20 res blocks, 256 filters, ≈24M params | 12 res blocks, 128 filters, **8,624,931 params** |
| Input representation | 119 planes (8-ply history) | **19 planes** (one position + repeat flag) |
| Value head | scalar `tanh`, MSE | 3-way WDL softmax, cross-entropy |
| Policy head | 1×1 conv → 73 planes → softmax | flatten 16×8×8 → dense 4672 |
| Optimizer | SGD, momentum 0.9, L2 c=1e-4 | SGD, momentum 0.9, weight decay 1e-4 |
| LR schedule | 0.2 → 0.02 → 0.002 → 0.0002 | 0.01 → 1e-4 cosine, 500-step warmup |
| Mini-batch | 4,096 | 256 |
| Training steps | 700,000 | 100,000 configured |
| Positions trained on | ≈2.87 billion | ≈25.6 million |
| Search budget (training) | 800 sims, every move | 800 sims at p=0.25, else 150 |
| Self-play games | 44,000,000 | 19 (audited run) |
| Hardware | 5,000 TPUv1 + 16 TPUv2 | 1× RTX 4060 Laptop, 8 GB |
| Wall clock, chess | ≈9 hours | 2,490 positions / 57.9 s |
| Replay buffer | ≈1M positions | 500k mmap ring + 160k GPU cache |
| Tablebases / book | none | 145 Syzygy 3-4-5 files; 1,145-position book |

---

## 2. Model

### 2.1 Parameters and per-position cost

Measured by instantiating `ChessNet()`:

```
total params        8,624,931
stem                   21,888
one residual block    295,424   (×12 = 3,545,088)
policy_fc           4,788,800
value_fc1             262,272
num_actions             4,672
```

Per-position forward cost, derived from layer shapes (input 19×8×8, 128 filters):

| Component | MACs | Params |
|---|---|---|
| Stem, 3×3, 19→128 | 1,400,832 | 21,888 |
| 12 residual blocks (2×3×3 @128) | 226,492,416 | 3,545,088 |
| Policy 1×1 128→16 + FC 1024→4672 | 4,919,872 | 4,795,552 |
| Value 1×1 128→32 + FC 2048→128 + FC 128→3 | 524,672 | 262,272 |
| **Total** | **233,337,792 (≈0.47 GFLOP)** | **8,624,931** |

AlphaZero's network, from the published figure (119 planes, 256 filters, 20 blocks):

| Component | MACs | Params |
|---|---|---|
| Stem, 3×3, 119→256 | 17,547,264 | 274,176 |
| 20 residual blocks (2×3×3 @256) | 1,509,949,440 | 23,592,960 |
| Policy 1×1 convs | 5,390,336 | 18,688 |
| Value 1×1 + 2 FC | 33,024 | 17,153 |
| **Total** | **≈1.53B (≈3.07 GFLOP)** | **≈24M** |

**Ratio: 6.6× per position.**

### 2.2 Where the parameters sit versus where the time goes

| | ZeroPawn | AlphaZero |
|---|---|---|
| Policy-head params | 4,788,800 (**56%**) | 18,688 (0.08%) |
| Policy-head compute | 4.92M MACs (**2.1%**) | 5.39M (0.35%) |
| Conv backbone compute | 226.5M (97%) | 1.51B (98%) |

The dense policy head is a **parameter-efficiency and overfitting** problem —
4.79M weights fitted on 384,587 supervised positions — **not a throughput problem**.
Swapping it for a 1×1-conv head saves ≈2.1% of FLOPs and 56% of parameters.
Throughput is governed by depth × width, i.e. the 3×3 residual convolutions that
are 97% of the cost.

### 2.3 Input representation

Verified against `cpp/src/encoder.cpp::encode_state`:

| Plane | Contents | Value range |
|---|---|---|
| 0–5 | own pieces (P, N, B, R, Q, K) | exactly {0,1} |
| 6–11 | opponent pieces | exactly {0,1} |
| 12–15 | castling rights (own K/Q, opp K/Q) | exactly {0,1} |
| 16 | en passant, only when legally capturable | exactly {0,1} |
| 17 | `halfMoveClock() / 100.0` | 0.00–1.00 step 0.01 |
| 18 | repetition flag, `game.is_repetition(1)` | exactly {0,1} |

**There is no side-to-move plane.** Orientation is implicit: own pieces occupy
planes 0–5, opponent 6–11, and the board is mirrored (rank → 7−rank) when Black is
to move. This contradicts the audit report's plane list, which places side-to-move
at plane 17 and the clock at 18 (see correction C-02).

Versus AlphaZero: 19 planes vs 119. AlphaZero carries the current plus **seven
preceding plies** with per-square repetition counts, plus castling, side to move
and move counter. ZeroPawn carries one position and a **single-bit "this position
has occurred before"** flag.

Practical consequence: ZeroPawn can react to an existing repetition but cannot
count occurrences beyond one, cannot see which move created it, and has no ply
history. Threefold-repetition avoidance therefore leans on the C++ search rather
than on the network, and there are no threat/velocity features.

### 2.4 Value head

- **AlphaZero:** one scalar, `tanh`, MSE against `z ∈ {−1,0,+1}`.
- **ZeroPawn:** 3-way softmax over (win, draw, loss), cross-entropy; search value is
  `P(win) − P(loss)` (`ChessNet.wdl_logits_to_value`).

The supervision source is the same (final game result, not a bootstrap). The
difference is representational: WDL models draw probability explicitly; a scalar
head collapses "probably drawn" and "unclear" into `v ≈ 0`. This is the
Leela/KataGo convention, adopted *after* both projects started with AZ's scalar head.

### 2.5 Identical elements

3×3 convolutions, batch normalization, ReLU, residual skips, 8×8×73 = 4,672 action
space, illegal-move masking before softmax. AlphaZero's paper does not specify
mixed precision; ZeroPawn runs bf16 autocast with fp32 losses and channels-last.

---

## 3. Search

| | AlphaZero | ZeroPawn | Source |
|---|---|---|---|
| `c_puct` | **unpublished** in both AZ and AGZ | 2.0 | `mcts.hpp:18` |
| First-play-urgency | none | 0.2 reduction | `mcts.hpp:21` |
| Virtual loss | 1 | 1 | `mcts.hpp:22` |
| Dirichlet α (chess) | 0.3 | 0.3 | `mcts.hpp:19` |
| Dirichlet ε | 0.25 | 0.25 | `mcts.hpp:20` |
| Sims per training move | 800 always | 800 (p=0.25) / 150 | `constants.py` |
| Temperature | τ=1 first 15 moves, then argmax | τ=1 first 15–30 plies | `worker.py` |
| Tree reuse | carried between moves | **`reuse_tree=False`** | `mcts.hpp:25` |
| Node cap | — | `max_nodes = 25000`, full reset on exceed | `mcts.hpp:26` |
| NN cache | — | `NN_CACHE_CAP=100000` default; 2,048 self-play / 16,384 UCI | `mcts.hpp:65` |
| Transposition table | none | **none** (documented in `uci_engine.py`) | — |

### 3.1 Playout cap randomization

`FULL_SIMS=800`, `FAST_SIMS=150`, `FULL_SEARCH_PROB=0.25` — a KataGo innovation
absent from AlphaZero.

**Trainer side effect:** policy cross-entropy is computed **only on
`is_full_search` rows** (`RLTrainer._train_step_impl`, `full_mask = is_full`).
So ≈75% of generated positions train the value head only. AlphaZero trained the
policy on every position, because every position had a full 800-sim distribution.

### 3.2 Tree reuse disabled

`reuse_tree` defaults to `False` in `UCIEngine` (`uci_engine.py:73`) and the
self-play worker never enables it. Every ply rebuilds the tree from zero,
discarding up to a full simulation budget of statistics per move. This is a direct
throughput loss with no correctness justification; AlphaZero carried its tree
forward.

### 3.3 Node geometry (relevant to Part III)

Each expanded node allocates five `k`-sized arrays — `priors` (f32),
`visit_counts` (i32), `total_values` (f32), `virtual_losses` (i32),
`children` (unique_ptr) — i.e. **24 bytes × k**, ≈840 B at k=35
(`create_node_from_eval`).

---

## 4. Data

### 4.1 Philosophy

AlphaZero: 44M games from random init, no human games, no book, no tablebases —
the paper's thesis is that domain knowledge is unnecessary.

ZeroPawn uses all three external sources:

| Source | Role | Volume | On-disk planes |
|---|---|---|---|
| `data/dataset_training` | supervised warm start + RL human mix | 384,587 / 6,120 / 3,266 | 1.87 GB |
| `data/dataset_tactics` | RL tactical anchor | 754,453 / 15,511 | 3.67 GB |
| `data/syzygy` | 3-4-5 piece WDL/DTZ adjudication | 145 files | — |
| `data/openings/curated_book.json` | evaluation opening book | 1,145 positions | — |

### 4.2 Human data inside RL

`replay_buffer.py` mixes human positions at **25%, tapering linearly to 5% over
50,000 steps**, with an 80,000-position human cache and a tactical anchor mix.
AlphaZero has no analogous term: every training position is produced by the
current network.

**Implication:** early RL batches are substantially imitation of humans rather than
self-play improvement. This is the LCZero recipe and the main pragmatic
compensation for §6.3.

### 4.3 Replay buffer

| | AlphaZero | ZeroPawn |
|---|---|---|
| Capacity | ≈1M positions (follow-up paper) | 500,000 ring + 160,000 GPU cache |
| Sampling | uniform over recent window | uniform, plus two filters |
| Per-game cap | ≤30 positions per game | none |
| Staleness filter | none | `STALENESS_WINDOW = 20` pushes |
| Position reuse cap | n/a | `max_reuse_ratio = 16` |
| Storage | in memory | memory-mapped shards, resumable |

Both filters are KataGo-style hygiene for small buffers; neither exists in
AlphaZero. Storage economics are quantified in Part IV.

---

## 5. Training objective and optimizer

| Element | AlphaZero | ZeroPawn |
|---|---|---|
| Loss | `(z−v)² + −πᵀ log p + c‖θ‖²`, c=1e-4 | policy CE + WDL CE (+ entropy 0.001) |
| Policy target | raw normalized visits `π = N(s,a)/N(s)` | visits sharpened by `1/τ`, τ=0.5 |
| Policy scope | every position | full-search rows only |
| Value target | scalar MSE | 3-class CE; SL masks ply < 10 |
| Label smoothing | none | 0.05 (SL only) |
| Optimizer | SGD m=0.9, L2 1e-4 | SGD m=0.9, wd 1e-4 |
| LR | 0.2, ×0.1 at 100k/300k/500k | 0.01 → 1e-4 cosine, warmup 500 |
| Steps | 700,000 | 100,000 |
| Weight publication | retrain, then regenerate | hot-reload push every 200 steps |

### 5.1 Learning-rate scaling is already correct — do not copy 0.2

Per-sample step size: ZeroPawn `0.01/256 = 3.9e-5`; AlphaZero `0.2/4096 = 4.9e-5`.
ZeroPawn is already **1.25× cooler per sample** than AlphaZero — i.e. already at
the linear-scaling point AZ used. Copying `lr=0.2` at batch 256 would be
**7.8e-4 per sample, ≈20× hotter**, which on a warm start means catastrophic
forgetting or divergence. (§14.)

### 5.2 Policy target temperature

AlphaZero deliberately does **not** apply the self-play temperature to the training
target. ZeroPawn defaults to `policy_target_temp = 0.5`, squaring visit counts,
making targets much peakier and reducing the intended benefit of a distributional
target (learning the ranking of the 2nd and 3rd best moves). The code logs an
`audit RL-29` warning about this parameter itself.

---

## 6. Time and compute

### 6.1 Published AlphaZero

| Metric | Value |
|---|---|
| Steps × batch | 700,000 × 4,096 |
| Positions trained on | ≈2.87 billion |
| Self-play games | 44,000,000 |
| Sims per move | 800 |
| Wall clock (chess) | ≈9 hours |
| Beat Stockfish at | 4 hours / 300,000 steps |
| Generation fleet | 5,000 TPUv1 |
| Training fleet | 16 TPUv2 |

### 6.2 Measured ZeroPawn

From the audited run (24 concurrent games, RTX 4060 Laptop 8 GB):

```
19 games / 2,490 positions / 57.9 s
→ 43 positions/s
→ ≈13,400 NN evaluations/s (312.5 avg sims/move)
→ ≈1,180 games/hour
```

**Current trained lineage: none.** Per `README.md` the 2026-10-26 RL campaign
applied **zero** optimizer updates; the audited run performed 501 gradient steps
from a supervised warm start. There is no measured playing strength to compare
against Stockfish.

### 6.3 Extrapolation to AlphaZero scale

| Comparison | Result |
|---|---|
| Games in the same 9 hours | ≈10,600 vs 44,000,000 → **≈4,150× fewer** |
| Time to 44M games at measured rate | ≈37,000 h ≈ **4.2 years** |
| Equal evaluation count (≈4.6 trillion) | ≈**11 years** at 13,400 evals/s |
| Training positions seen | 25.6M vs 2.87B → **112× less** |
| Raw compute gap | order **500–1,000×** (estimate) |

**Conclusion:** training is not the bottleneck — 100k steps at batch 256 is
hours-to-days here. **Self-play generation is**, by ~3.6 orders of magnitude.
Matching AlphaZero from scratch is a hardware problem, not a schedule problem,
which is exactly what the warm start (§4.1) and human mix (§4.2) compensate for.

---

## 7. What is genuinely identical

- PUCT selection with network priors and visit-count normalisation.
- Visit distribution as the policy regression target.
- Root Dirichlet noise α=0.3 / ε=0.25 for chess.
- 8×8×73 = 4,672 action space with illegal-move masking.
- τ=1 for opening plies, then argmax.
- 800 sims as the nominal training budget.
- Self-play closure: latest weights generate the next data tranche.
- Batch-norm ReLU residual tower with 3×3 convolutions.

---

# Part II — Change-impact analysis

## 8. Method and the three cost axes

For each AlphaZero trait, four questions decide whether it is worth adopting:

| Axis | Governs | Measure used |
|---|---|---|
| **FLOPs** | self-play throughput (the binding constraint) | MACs/position |
| **Parameters** | capacity vs. available data | param count vs. 384,587 SL positions |
| **Warm-start survival** | retraining cost | which tensors remain shape-compatible |
| **Pipeline blast radius** | engineering cost, schema/data invalidation | files and datasets touched |

**Summary of all four changes:**

| Change | Δ params | Δ FLOPs | Self-play speed | Warm start survives | Expected strength |
|---|---|---|---|---|---|
| A. 19→119 planes | +0.12M | **+3.2%** | ≈ −3% | trunk only | **↑↑** |
| B. Conv-73 policy head | **−4.8M** | **−2.1%** | ≈ +2% | trunk only | **↑** |
| C. Scalar `tanh` value | −0.51M | −0.2% | 0 | no | **↓** |
| D. 20 blocks × 256 | **+20M** | **×6.6** | ÷6 → ~6–7 pos/s | no | needs 10×+ data |
| **A+B+C+D** | ~24M | **×6.6** | **÷6** | **no** | worse here |

Note the shape of this table: **three of four changes are nearly free in compute.**
All the cost is in depth × width. Only D (and its blast radius) matters for speed.

---

## 9. Change A — input planes 19 → 119

### 9.1 Compute: trivial
Only the stem changes: 19→128 becomes 119→128, i.e. 21,888 → 137,088 params and
1.4M → 8.8M MACs. **+3.2% of total FLOPs.** The 12 residual blocks are untouched.

### 9.2 Infrastructure: a data-pipeline project

| Item | Consequence |
|---|---|
| `encode_state` | Must carry 8-ply history; today it takes one board position. History must thread through `ChessGame`/`encoder.cpp` **and** the Python encoder |
| `NUM_PLANES`, `STATE_SIZE` | 1216 → 7616; contract mirrored in `encoder.hpp` |
| Replay buffer schema | v2 → v3; `SavedPosition.planes` shape change |
| SL datasets | Full rebuild + re-certification: planes 5.54 GB → **34.70 GB** float32 (or 8.67 GB uint8 — Part IV). All 48 + 30 validation checks re-run; receipts and hashes invalidated |
| VRAM | bf16 resident planes 0.94 GB → **5.86 GB**, beyond an 8 GB card's budget → spills to pinned host RAM (§23) |

### 9.3 Warm start: trunk transplantable

Blocks stay 128-channel, so the 12 residual blocks can be transplanted into a
119-plane net; only the stem (input channels) and the heads must be re-initialised.
This is a partial warm start, not a restart from scratch — materially cheaper than
Change D.

### 9.4 Strength: the best of the four

The network currently cannot count repetitions or see the previous move. Both are
real capability gaps closed by this change, mostly affecting drawing technique and
repetition blunders, which today are carried entirely by the search.

> **Verdict:** worth doing, but schedule it as a dataset rebuild with a schema bump
> and a new supervised run, not as a model tweak.

---

## 10. Change B — policy head → 1×1 conv, 73 planes

### 10.1 Numbers
4,788,800 → ≈9,400 params. Net **8.62M → 3.84M**. FLOPs **−2.1%**. So the
motivation is *not* speed: it is that 56% of the network's parameters are a dense
layer fitted on 384,587 positions, and AZ's convolutional head shares weights
spatially as chess requires.

### 10.2 The real risk is the move encoding, not the network
The flat action space is already `from_square × 73 + move_type`, which is AZ's
convention, but the head's output must be laid out `(B, 73, 8, 8)` and the 73-channel
order must match exactly (AZ: 56 queen moves = 8 directions × 7, 8 knight moves,
9 underpromotions). A wrong permutation trains happily on a scrambled target with
**no error message**. This is the highest-risk detail in Part II.

Also touched: `legal_mask` reshape in `ChessNet.forward`, `_legal_move_mask` and
entropy masking in `train_rl.py`, `(B,4672)` aggregation in the inference server.

### 10.3 Warm start
Head re-initialises; trunk survives. Train head-only, then unfreeze.

> **Verdict:** do this first. Highest reward-to-risk in the whole list.

---

## 11. Change C — value head → scalar `tanh` + MSE

**Nearly free in compute** (524,672 → ≈17,000 params, −0.2% FLOPs) and
**the one change this report recommends against.**

Chess self-play draws heavily. A scalar head squeezes "probable draw" and "unclear"
both into `v ≈ 0`, so PUCT cannot distinguish them, and MSE gives weaker gradients
than cross-entropy for a three-way outcome. This is precisely the AZ design choice
that Leela and KataGo both abandoned; AZ could afford it because komi makes Go
draws rare.

Blast radius: `wdl_logits_to_value` plus every consumer — UCI, match runner,
puzzles, self-play aggregator, and the −0.95 resign threshold.

> **Verdict: skip.** This is the one place where matching AlphaZero makes the
> engine worse.

---

## 12. Change D — 20 blocks × 256 filters

### 12.1 Cost
Blocks 226.5M → 1,509.9M MACs (**×6.7**); params +20M (≈24M total).

- Self-play: 43 → **~6–7 positions/s**.
- 44M games: **4.2 years → ~27 years** (estimate; larger nets are somewhat more
  GPU-efficient per FLOP, so ÷6 rather than ÷6.6).
- Data: 24M parameters against 384,587 supervised positions and ~1,180 games/hour.
  AZ's net saw ≈2.87B positions — roughly **7,400× more data per parameter**.

### 12.2 VRAM is not the blocker
At batch 256 with 256 channels, activations are ~17 MB per buffer; AdamW state is
192 MB. Even batch 4,096 is borderline-but-feasible. The problem is wall clock.

> **Verdict: no, not on this GPU.** Network size should track data volume. If you
> outgrow 12×128, `num_filters=96/192` and `models/rl_16x192` already exist as
> supported configurations — prefer those over AZ's exact shape.

---

## 13. Combined effect (A+B+C+D)

You get an AZ-faithful ~24M-parameter, 3.07 GFLOP network, and:

- **~6–7 positions/s**; ~27 years to AZ's game count. Worse on every measurable
  axis on this hardware except paper fidelity.
- **Zero surviving checkpoints.** The registry-designated warm start becomes
  unusable — and there is a concrete latent trap: `_validate_arch` checks
  `num_blocks` and `num_filters` but **not `in_channels`**, so loading a 19-plane
  checkpoint into a 119-plane net fails as an opaque
  `RuntimeError: size mismatch for stem_conv.weight` inside `load_state_dict`
  rather than a clean architecture error. Several call sites hardcode
  `expected_arch=(12, 128)` the same way (finding F-11).
- All datasets invalid; 34.70 GB of planes to rebuild and re-certify.

**Staging recommendation:** B now (trunk survives, ~2% FLOPs), A later with a fresh
supervised run (trunk survives), D only when games/hour and dataset size grow ~10×.
This captures AZ's *inductive biases* at ≈1× current cost instead of paying AZ's
*scale* at 6.6×.

---

## 14. Training-procedure parity items (§5 of AZ's appendix)

| AZ setting | Copying it here |
|---|---|
| **lr = 0.2** | Already at the right scaling (§5.1). Literal 0.2 is a **20× overshoot** → divergence or catastrophic forgetting of the warm start. **Do not copy.** |
| **No warm start / no human data** | Guarantees failure here: random init with ≈4,000× less self-play. This is the entire reason the warm start and human mix exist. |
| **Batch 4,096** | Fits VRAM, buys nothing on one GPU (FLOPs/position unchanged), needs a full LR retune. |
| **Step LR decay** | Cosine-with-warmup is a superset in practice; no reason to switch. |

---

# Part III — Pruning

## 15. Current inventory

| Mechanism | Location | Is it pruning? |
|---|---|---|
| Legal-move masking (4,672 → legal) | `create_node_from_eval`, `ChessNet.forward` | **Yes** — the only structural pruning |
| Terminal-node cutoff | `node->is_terminal` | Yes, natural cutoff |
| `max_nodes = 25000` | `mcts.cpp:793`, `:405` | **No** — full `reset_root()` |
| `cache_evict_lru` | `mcts.cpp:136`, cap set at `:882` | **No** — a position cache, not the tree |
| Staleness filter, `max_reuse_ratio` | `replay_buffer.py` | Data pruning (present) |
| Checkpoint pruning | `common/cleanup.py` | Housekeeping |
| Resignation + 10% holdout | `worker.py` | Game truncation (present) |
| **Move / prior pruning** | — | **Does not exist** |
| **Model / weight pruning** | — | **Does not exist** |

Every legal action gets a node slot: `k = legal_actions.size()`, then all five
child arrays are sized `k`, and `select_action` scores all of them. No top-K, no
prior threshold, no progressive widening.

**Verdict matrix:**

| Item | Helps? | Gain | Confidence |
|---|---|---|---|
| Move/prior pruning | **No** | ~0% speed, negative quality | High |
| Model/weight pruning | Marginal | ≈1.3× | Medium |
| `max_nodes` cliff | **Yes** | Removes a cold-search wipe | High |
| NN cache eviction | **No** | ≈0% | Medium (unmeasured hit rate) |

---

## 16. Move / prior pruning — no

**Speed: barely anything to gain.** Per simulation the dominant cost is one NN
evaluation (233.3M MACs). Selection is an O(k) scan of float comparisons per tree
level. Pruning children attacks only that scan: a **single-digit percent** of
per-simulation time at most, and possibly much less. (Unmeasured — §VII. My earlier
estimate of "0.1%" was too confident in the other direction; the defensible claim
is "small, because the NN eval dominates".)

**Memory: nothing either.** 24 bytes × k ≈ 840 B per node at k=35. Pruning to 15
saves ~480 B/node ≈ **12 MB** across a 25,000-node tree.

**Quality: actively harmful, and this is the real objection.** The policy target is
the normalised root visit distribution computed *only over expanded children*.
Prune low-prior moves and they get π = 0 **permanently**; the network is then
trained to assign them zero probability, so the next search prunes them harder. A
self-reinforcing blind spot written directly into the training signal — precisely
where quiet defensive resources and zwischenzugs live.

The one honest argument *for*: at 150 fast-search sims over ~35 legal moves you get
≈4.3 sims per root child, too thin to rank reliably; top-12 pruning would give
≈12.5 each. But PUCT already starves low-prior moves by construction, and the sim
budget already *is* a hard breadth cap. Explicit pruning removes information rather
than adding it.

> **Verdict: no.** The only variant worth considering later is
> **progressive widening** (start at K≈20–25 children, widen as `N(s)` grows),
> which is a memory/allocation measure, not a strength measure.

---

## 17. Model / weight pruning — marginal, and the wrong tool

The only item that touches the actual bottleneck (NN evals/s). Structured channel
pruning of ~30% gives roughly **1.3–1.4×** (cost scales ~quadratically in channels)
→ 43 → ~57 positions/s.

Why it is still not the right move:

1. Must be **structured**. Magnitude pruning leaves dense matmuls: **0% speedup**
   without sparse kernels.
2. It breaks `_validate_arch`, which reads a single `num_filters` integer from the
   checkpoint header; non-uniform per-layer widths cannot be expressed by that
   contract.
3. You are **data-limited, not capacity-limited**: 8.6M params on 384,587 positions.
   A pruned-then-finetuned net starts from a worse basin than one trained at that
   width from the start.
4. **`num_filters=96` already exists** and is arch-valid. "Train narrower" is
   strictly simpler than "prune then recover" and yields the same ~1.3× with a
   cleaner lineage.
5. If GPU utilisation at batch 128–512 is already low, raising concurrency helps
   more than shrinking the model, and pruning would deliver less than the FLOPs
   ratio suggests. **Unmeasured.**

> **Verdict: train narrower instead.** Pruning is a 1.3× lever competing with a
> 6.6× lever (width) and a free lever (tree reuse).

---

## 18. `max_nodes` cliff — the one real fix

### 18.1 Reachability (this is narrower than it looks)

At most one node is added per simulation, so one search has ≤ S+1 nodes. And
`reuse_tree` is `False` everywhere by default:

| Context | Sim cap | Nodes per search | Reuse | Can it hit 25,000? |
|---|---|---|---|---|
| Self-play | 800 | ~801 | reset each move | **No** |
| UCI default | 10,000 (option max) | ~10,001 | reset each search | **No** |
| UCI + `ReuseTree=true` | 800/move | accumulates | retained | **Yes, ≈ move 31** |
| UCI + `ReuseTree=true` | 10,000/move | accumulates | retained | **Yes, after 3 moves** |

So with shipped defaults the cliff is **unreachable**. It exists only once tree
reuse is enabled — which is exactly the throughput change recommended in §3.2.
Enabling the obvious performance fix walks straight into a cap that reacts by
discarding the tree, silently, mid-game.

### 18.2 Fix, in increasing effort

1. **Raise the cap** and expose `max_nodes` as a UCI option (it is not one today).
   At ~840 B/node, 250,000 nodes ≈ **210 MB** — comfortable, 10× current.
2. **Replace `reset_root()` with selective subtree drop** — discard the
   lowest-visit subtrees down to the cap, keeping the root and the best lines.
   ~20 lines in `mcts.cpp`; converts a cliff into graceful degradation.

> **Verdict: yes — do it together with enabling tree reuse, not before.**

---

## 19. NN cache eviction — already pruning, and probably irrelevant

`cache_evict_lru` **is** cache pruning. A "smarter policy" would refine an existing
mechanism, not add a capability — and the number that would justify it is
**unmeasured: there are no cache hit/miss counters anywhere** in `mcts.cpp`,
`metrics.py`, or `inference_server.py` (finding F-10).

Estimate: each new node costs one lookup, and duplicates arise only from real
transpositions; an 800-sim search touches ≤800 distinct positions against a
2,048-entry cap, so the hit rate is plausibly **low single digits**. The cache's
real cost is memory: 4,672 floats × 4 B = **18,688 B/entry**, × 2,048 =
**38.3 MB per worker**, × 24 workers ≈ **919 MB host RAM**. It is a memory knob,
not a speed knob.

> **Verdict: leave alone.** Instrument hits/misses first if curious.
> Improving it is worth at most a few percent of evals, against 97% of compute
> sitting in the convolutions.

---

## 20. Pruning conclusion

**Three of these four are at most a few percent, and one is negative.**

- Move pruning: attacks the selection scan and corrupts π. **Don't.**
- Model pruning: ~1.3×, but `num_filters=96` dominates it on every axis.
- `max_nodes`: the genuine win; do it with tree reuse, as cap-raise + subtree drop.
- Cache: already pruned, unmeasured, likely negligible.

The framing that matters: **97% of every forward pass is the 3×3 residual
convolutions, and 100% of the binding cost is NN evals at 43 positions/s.** None of
these four is where that time goes. Real levers: tree reuse, batch/concurrency
tuning, and width.

---

# Part IV — Data representation and storage

## 21. Plane contents and uint8 losslessness

From §2.3, the planes split cleanly:

| Planes | Value set | uint8 |
|---|---|---|
| 0–11 pieces | exactly {0,1} | **bit-exact** |
| 12–15 castling | exactly {0,1} | **bit-exact** |
| 16 en passant | exactly {0,1} | **bit-exact** |
| 18 repetition | exactly {0,1} | **bit-exact** |
| **17 clock/100** | 101 discrete values | **exact if the raw clock is stored** |

The clock is the only non-binary plane and is trivially exact: `halfMoveClock()`
ranges 0–100, so storing it as a uint8 and dividing by 100 on load is lossless
(101 values into 256 levels). Even the lazy route — `round(v × 255)` — errs by at
most **0.196 clock ticks** on one plane.

**Precision argument:** the network computes in **bf16 under autocast**, i.e. an
8-bit mantissa. Storing inputs at 8 bits is at or below the precision the forward
pass already uses, so uint8 storage cannot be the numerical bottleneck.

> **Answer: no quality issue, provided the clock is stored as a raw integer (or the
> quantization is applied identically on both sides — §22).**

## 22. The real risk: train/serve parity

`encode_state` produces exact float32 at inference and in self-play. If the dataset
becomes quantised but the encoder does not, training sees values the engine never
sees at play time — a distribution shift, not a rounding error.

Fix: make both paths produce identical values (store raw clock → `/100` on load;
apply the same cast in the loader and in the encoder), and pin it with a round-trip
test.

Cost to change: `dataset.py:207` asserts
`num_samples * 19 * 8 * 8 * float32.itemsize`, and `dataset_contract.py:245`
hardcodes `* 4 # float32 planes`. This is a **schema bump plus re-certification**
(48 + 30 checks, new hashes), not a flag flip.

## 23. uint8 does not reduce VRAM — and 119 planes do not OOM

`GpuResidentDataLoader` stores planes as **bfloat16** in VRAM
(`storage_dtype=torch.bfloat16`) and explicitly tiers the remainder into pinned host
RAM: *"Any dataset excess beyond the safe VRAM budget is placed into pinned host
RAM."*

| | 19 planes | 119 planes |
|---|---|---|
| Disk, float32 | 5.54 GB | **34.70 GB** |
| Disk, uint8 | 1.39 GB | **8.67 GB** |
| VRAM demand, bf16 (384,587 samples) | **0.94 GB** | **5.86 GB** |

So uint8 shrinks **disk and host-RAM tiers only**. VRAM is set by the bf16 resident
copy; changing on-disk dtype does not change it unless uint8 is kept resident and
converted per batch. And 119 planes **degrades by spilling, not by crashing**.

## 24. Where the bytes actually are

Measured on disk:

```
data/dataset_training/train/planes.bin   1.87 GB   384,587 × 19 × 64 × 4
data/dataset_tactics/train/planes.bin    3.67 GB   754,453 × 19 × 64 × 4
masks.bin (train + tactics)              0.67 GB   already uint8, 584 B/sample
moves/plies/ids/stm (all)                0.02 GB
                                        ─────────
supervised total                         ~6.2 GB

replay buffer, 500k capacity:
  planes.bin                             2.43 GB
  visits.bin                             9.34 GB
  scalars (outcomes, ids, versions, ...)  ~0.01 GB
                                        ─────────
buffer total                            11.79 GB
```

**The 11.79 GB replay buffer is the storage problem; the 6.2 GB supervised corpus is
not.** And within the buffer, `visits.bin` is 9.34 GB — while policy CE is computed
**only on `is_full_search` rows**, so ~75% of those 18,688-byte vectors are stored
and never used.

## 25. Safe reductions, ranked

| Change | Saves | Quality impact |
|---|---|---|
| `visits` f32 → f16 (buffer) | **−4.67 GB** | none — probabilities; fp16 relative precision 5e-4; targets already τ=0.5 sharpened |
| Skip `visits` on non-full-search rows | **−7.0 GB** | **none** — their policy loss is masked off. Needs a schema flag + relaxing the "sum ≈ 1" insertion check |
| `planes` f32 → uint8 | −1.82 GB (buffer) / −4.15 GB (SL) | none, per §21–§22 |
| `outcomes` int64 → uint8 | −3.5 MB | nil |
| `masks` (0.67 GB) | nothing | already bit-packed uint8, 584 B/sample |

Buffer outcomes:

| State | Total |
|---|---|
| Current | 11.79 GB |
| uint8 planes + f16 visits | **5.29 GB** |
| + skip unused visits (f16, 25% of rows) | **≈1.80 GB** |

## 26. Supervised dataset sizing guidance

**Keep the current representation and the current size.**

- 6.2 GB is negligible on an SSD, and 0.94 GB of VRAM-resident planes fits an
  8 GB card with room for the model.
- Headroom at 19 planes bf16 is **2,432 B/position**: an ~6 GB VRAM budget holds
  **≈2.4M positions** before spilling. At 384,587 you are at **15% of capacity** —
  the human corpus could grow ~6× on float32 before VRAM pressure appears.
- Every byte removed from SL data is policy/value signal spent. uint8 is lossless
  but buys nothing at current size while costing a schema bump, a re-certification,
  and a parity audit.

**Decision rule:**

| Situation | Action |
|---|---|
| Stay at 19 planes | Keep float32. Do nothing. |
| Grow beyond ~2M positions | Consider uint8 or partial GPU residency |
| Move to 119 planes | uint8 becomes mandatory: 34.70 GB → 8.67 GB |
| At any size | Do the buffer reductions in §25 first — that is where 11.79 GB sits |

---

# Part V — Findings register

Ordered by expected value (impact ÷ effort). "Evidence" cites the mechanism.

| ID | Finding | Severity | Effort | Risk | Expected effect | Evidence |
|---|---|---|---|---|---|---|
| **F-01** | Tree reuse disabled by default; every ply rebuilds from zero | High | Low | Low | Direct throughput gain, unmeasured | `uci_engine.py:73`, `mcts.hpp:25` |
| **F-02** | Policy CE computed only on `is_full_search` rows → 75% of positions value-only | High | Med | Med | More policy signal per game | `train_rl.py:_train_step_impl` |
| **F-03** | `policy_target_temp=0.5` squares visits, contradicting AZ's raw-π target | Med | Low | Low | A/B against 1.0 | `train_rl.py`, audit RL-29 warning |
| **F-04** | Dense policy head = 56% of params, 2.1% of compute | Med | Med | Med | Regularisation/overfit win | §2.1 |
| **F-05** | No ply history; only a 1-bit repetition flag | Med | High | Low | ↑↑ drawing technique | §2.3 |
| **F-06** | `max_nodes` discards the whole tree on exceed; unreachable unless reuse on | Med | Low | Low | Removes cold-search cliff | `mcts.cpp:793` |
| **F-07** | Buffer = 11.79 GB, of which 9.34 GB is visits; 75% unused | Med | Med | Low | −7 GB | §24 |
| **F-08** | uint8 planes lossless; blocked on parity + schema bump | Low | Med | Med | 4× disk | §21–§22 |
| **F-09** | 119 planes → 5.86 GB bf16 VRAM demand → host-RAM spill | Med | High | Med | Prerequisite for F-05 | §23 |
| **F-10** | No NN cache hit/miss instrumentation | Low | Low | Low | Enables §19 decision | grep: none |
| **F-11** | `_validate_arch` ignores `in_channels` → opaque shape error on plane change | Low | Low | Low | Clean diagnostics | `train_supervised.py` |
| **F-12** | Scalar value head would regress chess draw modelling | — | — | — | **Do not do** | §11 |
| **F-13** | 20×256 costs ×6.6 FLOPs with 7,400× less data per param | — | — | — | **Do not do** | §12 |
| **F-14** | LR already at AZ's per-sample scaling; literal 0.2 = 20× overshoot | — | — | — | **Do not copy** | §5.1 |
| **F-15** | No RL-trained lineage exists; audited run = 501 steps | High | — | — | Blocks any strength claim | `README.md`, `models/manifest.json` |
| **F-16** | Audit report's plane list is stale (claims a side-to-move plane) | Low | Low | Low | Corrects documentation | §2.3, C-02 |
| **F-17** | Batched search: one leaf collision truncates the whole batch | Med | Low | Low | Restores GPU batch utilisation | A-01, `mcts.cpp:669` |
| **F-18** | Virtual loss can go negative on an exception mid-backup | Low | Low | Low | Removes an over-exploration path | A-02 |
| **F-19** | Root FPU is a constant 0; unvisited root moves always score −0.2 | Med | Low | Low | A/B at 150 sims | A-03, §37 |
| **F-20** | Tree reuse fails unless the opponent's reply is already expanded (≈65%) | Med | Med | Low | Reframes F-01's expected gain | A-04 |
| **F-21** | Nothing asserts virtual losses drain to zero after a search | Low | Low | Low | Makes F-18 permanently catchable | B-02 |
| **F-22** | 119 planes + tactics spills 11.39 GB pinned RAM | **High** | Med | Med | Hard gate on F-05/F-09 | Part VIII §33 |

**Recommended execution order:**

1. **F-06 + F-01 together** — raise/prune the tree cap, then enable reuse, with a
   positions/s measurement before and after.
2. **F-07** — fp16 visits + skip unused vectors. Zero quality impact, −7 GB.
3. **F-04** — conv-73 head + encode/decode round-trip test, head-only retrain.
4. **F-02** — decide policy scope for fast-search rows; A/B.
5. **F-03** — A/B τ=1.0 vs 0.5.
6. **F-05/F-09** — only as a deliberate dataset-rebuild project, with uint8 and a
   fresh supervised run.
7. **Never**: F-12, F-13, F-14.
8. **F-17 + F-18 + F-21** — batched `break` fix, guard commit ordering, and the
   drain assertion. ~10 lines, no change to search results beyond batch shape.
9. **F-22** — treat as a hard gate on any 119-plane work: master corpus only, or
   uint8, or fewer planes. f32 planes with the tactics mix is not runnable here.

---

# Part VI — Corrections log

Errors found and fixed in the course of this analysis. Recorded so downstream
readers do not re-inherit them.

| ID | Original claim | Correction | Cause |
|---|---|---|---|
| **C-01** | "The dense policy head is more than half of every forward pass; 12 res blocks ≈ 3.54M MACs" | 12 blocks = **226.5M MACs**; total = **233.3M**; the head is **2.1%** of compute (56% of *parameters*) | Parameter counts were mislabelled as MACs |
| **C-02** | "Plane 17: side to move; plane 18: halfmove clock" | Plane 17 = `clock/100.0`; plane 18 = repetition flag; **there is no side-to-move plane** | Stale audit-report description, carried into §2.2 without checking `encoder.cpp` |
| **C-03** | "The network cannot see repetition history at all" | It sees a **1-bit current-position repeat flag** (`is_repetition(1)`), but no ply history and no counts beyond one | Overstated from C-02 |
| **C-04** | "119 planes would OOM the 8 GB card" | The loader **spills to pinned host RAM** by design; it degrades, it does not crash | Assumed a hard VRAM limit |
| **C-05** | "Move pruning attacks ~0.1% of runtime" | Defensible statement is "a small, single-digit percent at most, unmeasured" — the NN eval dominates but selection is not literally free | Estimate stated with false precision |

---

# Part VII — Verification status

## 27. What is measured

| Value | Method |
|---|---|
| 8,624,931 params | instantiated `ChessNet()`, summed `p.numel()` |
| 233.3M / 1.53B MACs | derived from layer shapes, arithmetic in §2.1 |
| 1.87 GB / 3.67 GB planes; 0.67 GB masks | `ls -l` on the actual shards |
| 11.79 GB buffer, 9.34 GB visits | capacity × record size |
| 43 positions/s, 1,180 games/hour | audited run: 2,490 positions / 57.9 s |
| `reuse_tree=False`, sim caps, cache caps | read from source |

## 28. What is estimated, not measured

| Claim | Confidence | How to settle it |
|---|---|---|
| ≈1.3× from channel pruning | Medium | train 12×96, compare positions/s |
| Cache hit rate is low single digits | Medium | add hit/miss counters |
| Selection scan is a small % of sim cost | Medium | profile `select_action` vs eval |
| uint8 causes no val-loss change | High (argument) | 2×2,000-step A/B on val loss |
| 6.6× FLOPs ⇒ ÷6 positions/s | Medium | run 16×192 and 20×256 configs |
| Growth to 119 planes improves strength | Medium | supervised + puzzle eval A/B |
| Every VRAM/RAM figure in Part VIII | Medium (model-derived) | audit logged 1,114.2 MB vs 1.17 GB predicted; measure 119-plane and tactics runs the same way |
| A-01 collision rate actually truncates batches | Medium | add a collision counter (B-03) and log batch fill |
| A-04 reuse hit rate ≈65% | Medium | count `advance_root` successes vs resets over 100 games |

## 29. Reproduction steps for the cheap ones

1. **Plane round-trip (gate for all uint8 work).** For a few thousand positions,
   assert `load_uint8(store(planes)) == planes_float32` for planes 0–16 and 18, and
   exact equality for 17 with raw-clock storage.
2. **FLOPs/VRAM harness.** ~40 lines: instantiate `ChessNet` at any
   `(planes, blocks, filters, head)`, report MACs, VRAM at a given batch, and
   projected positions/s from the measured 43.
3. **Head-swap validation.** For every legal move in a sample, assert
   `decode(encode(move)) == move` under the new 73-plane layout.
4. **Throughput A/B.** `reuse_tree` off/on, and cap 25k vs 250k: report positions/s
   and nodes retained.

## 30. Non-claims

- No playing-strength comparison between ZeroPawn and AlphaZero, or between any two
  ZeroPawn checkpoints, was performed or is implied.
- No RL checkpoint with real training exists in this repository (F-15).
- No performance change claimed here has been benchmarked.

---

# Part VIII — Memory budget: VRAM and host RAM per scenario

Every number here is derived from the formulas the code itself uses, not from a
benchmark. §31 validates the model against the one audited measurement that
exists; read §28 before quoting any of it as fact.

## 31. The four formulas, and their validation

These come from `python/data/dataset.py:855–893`, `python/train/train_supervised.py:900–922`,
and `python/selfplay/replay_buffer.py:1630–1649`.

```
loader bytes/sample (bf16) = planes×64×2 + 584 (masks) + 24 (moves/plies/targets)
loader VRAM budget         = free_VRAM − ZEROPAWN_HEADROOM_MB      (default 750 MB)
train footprint            = 4 × params × 4 B  (params + grad + AdamW m, v)
                           + micro-batch activations + ~300 MB workspace
RL GPU-cache bytes/pos     = planes×64×dtype + 4672×4 (visits) + 9
RL cache budget            = free_VRAM − 2 GB
```

The first formula is confirmed by the loader's own constants: at 19 planes it
predicts **1.17 GB** of residency, and the audited run logged
**1,114.2 MB in VRAM, 0 in host RAM**. Agreement within 5%.

Two consequences that shape everything below:

1. **VRAM is dominated by the dataset, not the model.** 8.62M parameters is
   34 MB in fp32; the loader is 1.17 GB. No architecture change in Part II moves
   VRAM by more than ~330 MB.
2. **The trainer already micro-batches.** `--batch-size` defaults to 512 and is
   split into micro-batches of 64 for batches ≥ 128, so activation memory is
   sized by 64, not 512. A 512-row batch does *not* cost 8× a 64-row batch.

## 32. Supervised training — VRAM

Assumptions: 8 GB card, ~7.4 GB free after the CUDA context, default batch 512
with micro-batch 64, master corpus only (384,587 rows).

| Scenario | B/sample | Loader VRAM | Train | **Total VRAM** | Spill |
|---|---|---|---|---|---|
| **Current** (19p, 12×128) | 3,038 | 1.17 GB | 0.47 GB | **2.24 GB** | 0 |
| **119 planes**, f32 on disk | 15,838 | 6.09 GB | 0.47 GB | **7.16 GB** | 0 |
| **119 planes**, uint8 on disk | 8,219 | 3.16 GB | 0.47 GB | **4.23 GB** | 0 |
| **35 planes** (2-ply history) | 5,086 | 1.96 GB | 0.47 GB | **3.03 GB** | 0 |
| 19p + conv-73 head | 3,038 | 1.17 GB | 0.40 GB | **2.04 GB** | 0 |
| 19p + scalar value head | 3,038 | 1.17 GB | 0.47 GB | **2.24 GB** | 0 |
| 19p + 20×256 | 3,038 | 1.17 GB | 0.80 GB | **2.56 GB** | 0 |
| 119p + 20×256 + conv-73 | 15,838 | 6.09 GB | 0.80 GB | **7.49 GB** | 0 |

The answer to "what does 119 planes plus supervised training cost": **7.16 GB of
an 8 GB card, with the master corpus only and zero spill.** It fits, with roughly
0.8 GB of total headroom — a knife-edge, not a margin. Any other GPU consumer, a
larger micro-batch, or a lower free-VRAM reading at start pushes rows into
spill.

Note the last three rows: **20×256 costs +330 MB and the scalar value head costs
nothing measurable.** The head swap is ~2,050 parameters (3,075 → 1,025) — 8 KB.
This confirms the objection to both changes from §11 and §12 is compute and
draw-modelling, never memory.

## 33. The tactics trap — where 119 planes actually breaks

The realistic supervised invocation passes `--tactics-dir`, which defaults
`tactics_ratio=0.3` and makes the loader treat **1,139,040 rows** as one residency
pool (`train_supervised.py:951`).

| Scenario | B/sample | Loader VRAM | Train | Total | **Spill (pinned RAM)** |
|---|---|---|---|---|---|
| Current (19p + tactics) | 3,038 | 3.46 GB | 0.47 GB | 4.53 GB | **0** |
| **119p + tactics**, f32 | 15,838 | 6.65 GB (capped) | 0.47 GB | 7.72 GB | **11.39 GB / 719,164 rows** |
| **119p + tactics**, uint8 | 8,219 | 6.65 GB (capped) | 0.47 GB | 7.72 GB | **2.71 GB / 329,940 rows** |
| **35p (2-ply) + tactics** | 5,086 | 5.79 GB | 0.47 GB | 6.86 GB | **0** |
| **119p + tactics + 20×256** | 15,838 | 6.65 GB (capped) | 0.80 GB | 8.05 GB | **11.39 GB** |

**11.39 GB of pinned host RAM is fatal on this machine** — 16 GB total, a 7.5 GB
process-RSS ceiling and a 2 GB free-RAM floor. uint8 gets spill to 2.71 GB, which
survives but consumes most of the headroom the guard exists to protect.

So the correct statement of F-09 is narrower than "119 planes needs more VRAM":
**119 planes is viable only against the master corpus, or with uint8, or with
fewer planes.** A 2-ply encoding lands at 6.86 GB with zero spill and is the
largest history expansion this hardware supports alongside the tactics mix.

## 34. Host RAM, supervised

| Scenario | Pinned spill | Expected RSS | vs 7.5 GB guard |
|---|---|---|---|
| Current | 0 | 2.0–3.0 GB | comfortable |
| 119p, master only | 0 | 2.5–3.5 GB (+ page cache) | OK |
| 119p + tactics | **11.39 GB** | >13 GB | **fails** |
| 119p uint8 + tactics | 2.71 GB | 5–6 GB | tight but passes |
| 35p (2-ply) + tactics | 0 | 4–5 GB | OK |

The 24 concurrent self-play workers add **38.3 MB each** of NN cache
(`2,048 × 18,688 B`), i.e. **0.92 GB** across 24.

## 35. Self-play — GPU replay cache and buffer

The cache is clamped to `free_VRAM − 2 GB` and requested at 160,000 positions
(`replay_buffer.py:1630`). Its per-position record is **f32 planes** — the code's
own comment states the 23,561-byte record — so the plane change hits it hard.

| Planes | Bytes/position | Effective capacity | Cache VRAM |
|---|---|---|---|
| 19p f32 | 23,561 | 160,000 (full) | **3.77 GB** |
| 119p f32 | 49,161 | **109,843 — clamped, −31%** | 5.40 GB |
| 119p uint8 | 26,313 | 160,000 (full) | 4.21 GB |

And the replay buffer on disk, 500k capacity:

| Planes / dtype | Total buffer | Note |
|---|---|---|
| 19p f32 | 11.79 GB | today; 9.34 GB is visits |
| 19p uint8 planes + f16 visits | 5.29 GB | the F-07 reduction |
| 119p f32 | **24.59 GB** | planes 2.43 → 15.23 GB |
| 119p uint8 + f16 visits | **8.49 GB** | best case |

Self-play total VRAM stays comfortable in every case (cache ≤ 5.40 GB +
inference server ≈ 0.25 GB + trainer ≈ 0.5 GB ≈ 6.2 GB worst case). **The RL
constraint is host RAM and disk, not VRAM** — which is the opposite of the
supervised constraint and worth remembering when tuning either.

---

# Part IX — Core audit: search engine and trainer

## 36. Scope and method

A second, deeper pass over the two hot cores, looking for defects that a
structure/lint/contract audit would not surface. Findings are grounded in source
reads of `cpp/src/mcts.cpp` (selection, backup, virtual-loss guards, batched
path, cache, re-rooting), `cpp/include/zeropawn/mcts.hpp`, and
`python/train/train_rl.py::_train_step_impl`.

**Audited:** MCTS search engine, RL loss and numerical guards.
**Not audited:** `worker.py` concurrency, `inference_server.py` IPC, replay
sampling distribution, evaluation validity (SPRT/Elo/puzzle leakage), UCI races.
The absence of a finding in those areas means "not looked at", not "clean".

## 37. Findings

| ID | Severity | Finding | Location |
|---|---|---|---|
| **A-01** | Medium (perf) | One leaf collision discards the entire remaining batch | `mcts.cpp:669` |
| **A-02** | Low–Med | Virtual loss goes **negative** if an exception fires mid-backup | `mcts.cpp:519–531`, `729–736` |
| **A-03** | Medium (quality) | Root FPU is a constant 0, so unvisited root moves always score −0.2 | `mcts.cpp:486`, `273` |
| **A-04** | Medium (systems) | Tree reuse fails hard unless the opponent's reply is already expanded (≈65% hit) | `mcts.cpp:302–330` |
| **A-05** | Low | Full subtree walk on every re-root (`count_nodes`) | `mcts.cpp:328`, `794` |
| **A-06** | Low | "Legal" mask for the entropy bonus is really the "visited" mask | `train_rl.py:1705` |

### A-01 — a collision truncates the batch

```cpp
if (collided) {
    for (auto& step : cand.search_path) step.first->virtual_losses[step.second] -= config_.virtual_loss;
    cand.search_path.clear();
    break;              // exits the `for (b < target_batch)` loop, not just this candidate
}
```

The `break` abandons every remaining slot of that batch. Two candidates reaching
the same unexpanded leaf is common in a partly-built tree — the
`pending_expansions` list exists precisely to detect it. Effect: batch size
collapses toward 1–2 in later iterations, destroying the GPU utilisation the
batched path exists for. `sims_done` accounting stays correct (adds
`candidates.size()`), so search quality is unaffected — only throughput.
**Fix:** `continue` the per-candidate loop after unwinding, instead of `break`.

### A-02 — virtual loss can go negative

The RAII guard decrements only when `!committed`, and `committed = true` is set
*after* the backup loop. If the loop throws partway, already-decremented steps are
decremented a second time by the destructor. With `vl < 0`, `n = visits + vl`
understates visits and `q = (sum − vl)/n` inflates Q, so the node is
over-explored. Requires an exception (e.g. allocation failure) mid-backup.
**Fix:** commit before the loop and decrement per step inside a small RAII, or
decrement after the loop completes.

### A-03 — root FPU ignores the root's own evaluation

`parent_q` starts at `0.0f`, so every unvisited root child scores `0 − 0.2`. In a
lost position where visited moves sit near −0.8, unvisited moves look *better*
than they are; in a won position, worse. This matters most at **150 sims** (75% of
moves), where many root children are never visited — and it distorts π, which is
the training target. KataGo uses 0 at root by default, LCZero uses the parent's
average Q; both are defensible. This is a **design question with a clean A/B**,
not a defect.

### A-04 — tree reuse will underdeliver

`advance_root` requires the opponent's actual reply to *already be an expanded
child* of the chosen node, else `reset_root()`. After 800 sims over ~35 legal
moves the chosen node carries ~23 visits, so its reply was expanded with
probability ≈23/35 ≈ **65%**. Combined with the `max_nodes` full-reset (F-06),
enabling `reuse_tree` gets materially less than the theoretical reuse. Each piece
is correct in isolation; only the composition is wrong. This reframes F-01's
expected gain.

### A-05, A-06

`count_nodes` walks the whole subtree on every re-root, and again to check the cap
(`:794`) — negligible in absolute time, but it is an O(nodes) pass per move where
a maintained counter would be O(1). In the trainer, `_legal_move_mask(full_visits)`
derives the entropy regulariser's support from `visits > 0`, i.e. *moves MCTS
happened to visit*, not the legal-move set. The comment on line 1705 concedes
this ("visited slots"). The regulariser therefore never acts on legal-but-unvisited
moves.

## 38. Verified correct

Recorded because a normal audit reports only problems, and these are the places
this one tried to break and could not:

| Property | Location | Why it usually breaks |
|---|---|---|
| Duplicate cache keys cannot desync the LRU list | `mcts.cpp:872–888` | `cache_insert` refreshes an existing key via `splice` and returns — no second list node |
| No double-free on re-root | `mcts.cpp:338` | The grandchild is moved out *before* `safe_delete_tree(root_)` |
| Collision path unwinds exactly what it incremented | `mcts.cpp:673–679` | Manual decrement covers the current step too, and the candidate never reaches the guard |
| Policy loss normalisation | `train_rl.py:1701` | `.mean()` over the full-search subset is the correct reduction; it does not distort effective LR |
| Non-finite loss *and* grad-norm both skip without advancing `step_num` | `train_rl.py:1748–1753` | Schedule corruption on a bad batch is otherwise silent |

## 39. Improvement opportunities from the audit

| ID | Improvement | Why it beats the defects it sits next to |
|---|---|---|
| **B-01** | Fix A-01 (`continue` instead of `break`) | Recovers batch utilisation in the default batched path |
| **B-02** | Assert `total_active_virtual_losses() == 0` after every search | The accessor exists but is unused by tests; makes A-02 permanently catchable |
| **B-03** | Add cache hit/miss and collision-rate counters | Settles F-10 and §19 with data instead of estimates |
| **B-04** | Expose `max_nodes`, `nn_cache_cap`, FPU as UCI options | Required before reuse (F-01/F-20) can be tuned from a GUI |
| **B-05** | A/B root FPU = parent Q versus 0 (A-03) | Cheapest quality experiment available at a 150-sim budget |
| **B-06** | Audit the staleness filter for distributional bias | Version-based dropping is not uniform across position types; rare endgames generated early are discarded over a long run. Unverified |

---

# Appendix A — Measured constants

```
ChessNet (12 blocks, 128 filters, 19 planes)
  total params            8,624,931
  MACs / position        233,337,792   (0.467 GFLOP)
  policy head share        2.1% compute / 56% params
  node size                ~840 B at k=35 (24 B × k)
  NN cache entry          18,688 B (4,672 × f32)

Search
  c_puct 2.0 | FPU 0.2 | virtual loss 1 | Dirichlet 0.3 / 0.25
  FULL_SIMS 800 | FAST_SIMS 150 | FULL_SEARCH_PROB 0.25
  max_nodes 25,000 (full reset on exceed)
  nn_cache_cap 100,000 default | 2,048 self-play | 16,384 UCI
  reuse_tree False (UCI + self-play)
  UCI Simulations option: min 10, max 10,000

Training
  RL: SGD m0.9 wd1e-4 | lr 0.01→1e-4 cosine | warmup 500 | 100k steps | batch 256
      push_freq 200 | policy_target_temp 0.5 | entropy_bonus 0.001
  SL: AdamW | label smoothing 0.05 | loss = policy + 0.5 × wdl
  per-sample LR: 3.9e-5 (ZeroPawn) vs 4.9e-5 (AlphaZero)

Data
  SL 384,587 / 6,120 / 3,266   planes 1.87 GB
  Tactics 754,453 / 15,511      planes 3.67 GB
  Buffer 500k ring + 160k GPU cache = 11.79 GB
  staleness window 20 | reuse cap 16 | human mix 25%→5% over 50k steps

Throughput (audited)
  43 positions/s | ~13,400 evals/s | ~1,180 games/hour
```

# Appendix B — Sources

**Code read:** `python/model/chess_net.py`, `python/train/train_rl.py`,
`python/train/train_supervised.py`, `python/selfplay/worker.py`,
`python/selfplay/replay_buffer.py`, `python/data/dataset.py`,
`python/data/dataset_contract.py`, `cpp/include/zeropawn/mcts.hpp`,
`cpp/src/mcts.cpp`, `cpp/src/encoder.cpp`, `python/constants.py`,
`python/uci/uci_engine.py`, `scripts/run_phase4_rl.py`,
`python/cli/commands_train.py`,
`audit-reports/ZERO_PAWN_COMPLETE_ML_TRAINING_PIPELINE_AUDIT_REPORT.md`,
`README.md`, `models/manifest.json`.

**AlphaZero:**
- Silver et al., *A general reinforcement learning algorithm that masters chess,
  shogi and Go through self-play*, Science 362, 1140–1144 (2018); arXiv:1712.01815 —
  700k steps × 4,096, 44M chess games, 9 h, 5,000 TPUv1 + 16 TPUv2, 800 sims,
  lr 0.2 with three ×0.1 drops, MSE + CE + L2, 119 input planes,
  Dirichlet α = {0.3, 0.15, 0.03}.
- McGrath et al., *Acquisition of Chess Knowledge in AlphaZero*, PNAS 2022;
  arXiv:2111.09259 — 20 blocks × 256 filters, scalar `tanh` head, 1M-position
  buffer, ≤30 positions sampled per game.
- *ELF OpenGo: An Analysis and Open Reimplementation of AlphaZero*,
  arXiv:1902.04522 — establishes `c_puct` is unspecified in both AGZ and AZ.
