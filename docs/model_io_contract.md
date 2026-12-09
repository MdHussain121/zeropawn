# ZeroPawn Model Input/Output Contract (tracked reference)

Canonical, repository-tracked statement of the neural-model interface. It
exists because the same contract facts were previously spread across vault
notes, audit reports, and code comments — including stale references (the
removed `python/model/policy_inference.py`, the "8x8x19" plane-order
phrasing). This file is authoritative for the current implementation (updated
2026-12-09 for the 2026-12-04 32-plane v2 / ADP-01..03, ADP-12 adoption); the
legacy internal notes are the project's general documentation (read-only for
agent sessions) and pre-date the 2026-10-29/31 and 2026-12-04 changes.

Established by the 2026-10-31 model-architecture/inference remediation
(branch `fix/model-inference-remediation-20261031`; findings M-1, M-2, L-1,
L-2, L-3, I-1..I-5; audit baseline `main` @ `a2f348b`) and updated for the
32-plane v2 architecture (`cpp/include/zeropawn/encoder.hpp`, `adoption.md`).

## 1. Model

- Sole chess architecture: `ChessNet` in `python/model/chess_net.py`
  (conv stem + 12 residual blocks x 128 filters, `in_channels=32`, Conv73 policy
  head, 256-unit WDL value head, moves-left auxiliary head). `Connect4Net` is a
  separate game. The C++ extension performs **no neural arithmetic** — it
  provides state encoding, move<->index mapping, and MCTS.
- Parameter / `state_dict` numel signature: **4,393,289** (`in_channels=32`,
  `docs/checkpoint_registry.json` `ckpt-12`, `python/model/checkpoint_registry.py`
  fallback signature `4_393_289`). The superseded v1 19-plane architecture had
  8,624,931 trainable parameters / 8,631,454 `state_dict` numel (now matching
  only disqualified legacy artifacts such as `ckpt-11`).
- `forward(x, legal_mask=None) -> (policy_logits (B,4672), wdl_logits (B,3))`
  returns **raw logits**; no softmax inside the model (`forward_with_aux` also
  returns `moves_left (B, 1)`).

## 2. Input contract (32 x 8 x 8, side-to-move perspective)

Producer: `zeropawn_cpp.encode_state(game)` -> float32 `(32, 8, 8)`,
plane-major (`cpp/include/zeropawn/encoder.hpp`: `NUM_PLANES = 32`,
`STATE_SIZE = 2048`). C++: `cpp/src/encoder.cpp`. Flattened boundary form
(legacy batched path): row-major `(n, 2048)`, `plane*64 + r*8 + c`.

Orientation: own pieces are always planes 0-5 (and 12-17 for `t=-1`);
`r = rank` for White, `r = 7 - rank` for Black; files never flipped.
Consequently a color-mirrored position ("White up a queen, White to move" vs
"Black up a queen, Black to move") encodes to **identical** planes.

| Planes | Content |
|---|---|
| 0-5 | own pieces P,N,B,R,Q,K at `t=0` (side to move) |
| 6-11 | opponent pieces at `t=0` |
| 12-17 | own pieces P,N,B,R,Q,K at `t=-1` (previous ply, current STM perspective; 0 if unavailable) |
| 18-23 | opponent pieces at `t=-1` (0 if unavailable) |
| 24-27 | castling: own-KS, own-QS, opp-KS, opp-QS (side-to-move relative) |
| 28 | en-passant target square — **written only when an en-passant capture is actually legal** |
| 29 | halfmove clock / 100.0 (broadcast over the plane) |
| 30 | one-fold repetition flag (`is_repetition(1)`) — **requires move history** |
| 31 | history-presence mask (`1.0` across all 64 squares when `t=-1` history is present, `0.0` otherwise) |

Two contract points that external tooling gets wrong:

1. **Plane 28 is not raw-FEN en passant.** The chess library normalizes
   obsolete ep fields on move application, so after `1.e4` the FEN still
   says `e3` but plane 28 is empty (no capturer exists); after
   `1.e4 c5 2.e5 d5` plane 28 is set (d6 capturable). Pinned by
   `tests/test_encoder.py::test_ep_plane_written_only_for_capturable_en_passant`.
2. **Plane 30 needs history.** Any consumer holding a live game object MUST
   pass that object to the encoder. Rebuilding the position with
   `ChessGame(game.get_fen())` erases history and zeroes plane 30
   (2026-10-31 audit M-1; the fixed 2026-10-26 H-2 class; updated to plane 30 in
   ADP-02). All play paths (UCI, match runner, puzzles library, and the CLI
   `match live` / `match human` / `puzzles solve` callbacks via
   `python/cli/eval_callbacks.py`) encode the passed game directly; pinned by
   `tests/test_repetition_plane_parity.py`, `tests/test_repetition_play_path.py`,
   and `tests/test_cli_eval_path_history.py`.

## 3. Output contract

- WDL class order: **0 = win for the side to move, 1 = draw, 2 = loss for
  the side to move**. Training labels share this convention.
- Every consumer applies **exactly one softmax** (over dim -1) to the WDL
  logits, and exactly one to the policy logits before search masking.
- Scalar search value = `P(win) - P(loss)` in [-1, 1], side-to-move relative.
  Canonical conversion helpers: `ChessNet.wdl_logits_to_value(logits)`
  (torch, used by `predict_value`, the CLI eval factory and this contract's
  consumers), and the identical numpy form `w_probs[0] - w_probs[2]` used by
  UCI/match/puzzle callbacks and the self-play aggregator.
- The model never sees terminal positions: C++ short-circuits
  `terminal_value()` (mate/draw) before any evaluator call. Consequently the
  value head is not calibrated on checkmate positions (diagnostic note).
- Policy head: 4,672 outputs = canonical AlphaZero `8 x 8 x 73` layout
  (from-square x plane; planes 0-55 queen rays dir-major x distance,
  56-63 knight, 64-72 underpromotions n/b/r x capture file). Queen
  promotion is the plain forward-one ray move. `move_to_index` /
  `index_to_move` are the bijection used by every path; spot check: e2e4
  from startpos = 877.
- Search consumes `(policy full-softmax [4672], scalar)`; C++ masks to legal
  actions and renormalizes, which is exactly softmax-over-legal-logits
  (common denominator cancels) — matching the masked cross-entropy used in
  training. Uniform fallback fires only if legal mass <= 1e-8.
- Legacy raw batched path (`search_batched`): evaluator must return exactly
  `policy (n, 4672) float32` + `values (n,) float32`, finite; anything else
  raises (shape, dtype, NaN/Inf are all rejected — never truncated or
  zero-filled).

## 4. Checkpoint resolution (single authoritative policy)

`python/model/checkpoint_registry.py::resolve_default_checkpoint` is the one
resolver every CLI/inference consumer uses (`common.get_default_checkpoint_path`
and `models.get_default_model_path` both delegate to it). Policy:

1. The default is the registry (`docs/checkpoint_registry.json`) entry with
   `status == "verified"` AND `designated_warm_start == true`.
2. Its SHA-256 is re-computed and compared to the registry record before use
   (size pre-checked when recorded).
3. Multiple designated entries resolve deterministically (highest registry
   id wins; a warning is logged).
4. Anything else — no designated entry, missing file, hash/size mismatch,
   missing registry — raises `DefaultCheckpointError` with the expected
   artifact, the ineligibility reasons of every candidate, and recovery
   actions. There is no "newest file on disk" fallback; a checkpoint that
   merely exists or loads is not eligible (2026-10-31 audit M-2).
5. Explicit operator paths (`--checkpoint`) are honored after validation
   (strict load, architecture derivation) with provenance warnings for
   unregistered / disqualified / hash-drifted files.
6. Empty-string checkpoint semantics (`""`): "no checkpoint requested" —
   `zeropawn search` runs the uniform-policy evaluator and says so; UCI
   starts model-less (uniform evaluator) only with a warning log.

As of this writing (2026-12-09) the designated default is
`models/checkpoints_scaled_5ep/best_model.pt`
(sha256 `92f88d75a4c02cb8...`, registry `ckpt-12-supervised_scaled_5ep_20261204`,
epoch 4, step 33304, 32-plane v2). The former default
`models/checkpoints_baseline_20261031/best_model.pt` (`ckpt-10`) is
missing-from-disk/un-designated, and the historical
`checkpoints_scaled/latest_checkpoint.pt`, `checkpoints_finetune/latest_checkpoint.pt`,
and `ckpt-11` (`8,631,454` params) are **disqualified** and can never be a
default.

## 5. Vault references known to be stale (vault is read-only)

- `01 Work/Projects/Project - Chess RL Engine.md` and
  `Reference - Chess RL Test Verification Baseline and Hardware Benchmarks.md`:
  DEF-30 references `python/model/policy_inference.py`, which no longer
  exists — the prior normalization logic lives in C++
  (`MCTS::set_priors`) and `tests/test_policy_inference.py`.
- `Reference - Chess RL Test Verification Baseline and Hardware Benchmarks.md`
  and `Reference - ZeroPawn Retired Experiment Branch Archive`: "8x8x19"
  plane-order phrasing — the actual tensor is `(B, 19, 8, 8)` (planes
  first), written here as "19x8x8" or "(19, 8, 8)".

## 6. Native game/MCTS API contract (folded from the removed `zeropawn_cpp.pyi` stub)

Audit S6-11 (2026-11-02): `python/zeropawn_cpp.pyi` was documentation-only —
no type checker was configured, it was not shipped, and it sat beside no
importable module. Its contract notes are preserved here; the stub is
removed. The API signatures remain discoverable in the pybind11 bindings
(`cpp/src/bindings.cpp`).

- **En-passant FEN & hashing policy:** ZeroPawn uses one canonical en-passant
  convention everywhere: the EP square exists in `ChessGame.get_fen()`, the
  Zobrist hash (`board_.hash()`), and plane 16 if and only if an en-passant
  capture is fully legal for the side to move (`isEpSquareValid`). All move
  application uses `makeMove<true>` and FEN loading validates EP, ensuring
  play-reached and FEN-loaded positions share identical FEN, hash, and plane
  encodings, matching python-chess's default (legal-EP) convention. Phantom EP
  squares are never recorded in FEN or hashed.
- **Repetition / draws:** `is_repetition(count)` counts *prior* occurrences
  of the current position, so the threefold rule is `is_repetition(2)`.
  `is_game_over()` auto-draws at threefold repetition, the 50-move clock
  reaching 100, and insufficient material — a deliberate RL-efficiency
  policy, stricter than python-chess's fivefold/75-move auto-draws.
- **perft:** depth must satisfy `0 <= depth <= 32` (`perft(0) == 1`);
  negative or excessive depths raise `ValueError`.
- **Connect4:** `cell(r, c)` raises `ValueError` outside
  `[0,6) x [0,7)`; `apply_action(col)` raises `ValueError` on out-of-range
  columns, full columns, and finished games; only a single column digit
  `"0".."6"` is decodable by `string_to_action`.
- **MCTSConfig:** validated when `MCTS` is constructed — `c_puct >= 0`,
  `dirichlet_alpha > 0`, `dirichlet_weight >= 0`, `fpu_reduction >= 0`,
  `virtual_loss >= 0`, `batch_size >= 1`, `max_nodes >= 1`; violations raise
  `ValueError`. `seed` is a uint64 (values >= 2**64 overflow).
- **apply_action (ChessGame):** the action index must decode to a *legal*
  move; illegal or undecodable indices raise `ValueError` and leave the
  game state untouched.
- **Evaluator callbacks:** receive a non-owning `Game` wrapper that is valid
  only for the duration of the callback — never store it. Callbacks must not
  re-enter the owning `MCTS` (search/clear/advance_root). Evaluator output is
  validated exactly: a wrong-shaped policy or value is rejected with
  `RuntimeError`, never truncated.
- **Threading:** `cache_size()` / `live_node_count()` must be called from the
  thread that owns the MCTS while no search is in flight on it.
