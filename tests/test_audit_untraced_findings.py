"""Per-finding dispositions for audit findings that had no ZC-id trace.

Each test names its finding in the docstring so the finding is traceable from
the suite. Findings whose code already handled the audited defect get a test
tied to that behaviour; findings that were genuinely open get a fix plus a test
that fails against the audited defect.

Covered here: ZC-014, ZC-031, ZC-037, ZC-039, ZC-040, ZC-041, ZC-046, ZC-047,
ZC-049, ZC-168. ZC-042/043/044/045 are pinned by native tests in
cpp/tests/test_main.cpp; ZC-018 by test_zc018_human_rows_carry_dataset_legal_mask
below.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from python.constants import NUM_ACTIONS, NUM_PLANES, PLANES_SHAPE

PACKED_MASK_BYTES = (NUM_ACTIONS + 7) // 8


# ---------------------------------------------------------------------------
# ZC-014 — tablebase adjudication must never invent a policy from partial tables
# ---------------------------------------------------------------------------


def test_zc014_missing_tables_never_adjudicate(tmp_path):
    """ZC-014: an unprobed child position must never be scored as a loss.

    The adjudicator only ever probes the position on the board; a missing table
    returns None (counted as ``missing_tables``) and the game keeps playing under
    normal search, so no policy probability is fabricated from absent tables.
    """
    from python.selfplay.tb_adjudicate import TablebaseAdjudicator

    TablebaseAdjudicator.reset_instance()
    adjudicator = TablebaseAdjudicator(tmp_path, max_pieces=5)
    try:
        outcome, meta = adjudicator.probe("7k/8/8/8/8/8/8/KRR5 w - - 0 1")
        assert outcome is None
        assert meta.get("qualified") is True
        assert meta.get("missing_table") is True
        assert adjudicator.missing_tables >= 1
        # No policy is produced anywhere in the module: the adjudicator reports
        # an outcome for the current position only.
        assert not hasattr(adjudicator, "probe_policy")
        assert not hasattr(adjudicator, "child_policy")
    finally:
        adjudicator.close()
        TablebaseAdjudicator.reset_instance()


# ---------------------------------------------------------------------------
# ZC-031 — SPRT promotion gate default must have the power the audit requires
# ---------------------------------------------------------------------------


def test_zc031_sprt_default_max_games_supports_target_power():
    """ZC-031: the default --max-games must allow the +30 Elo gate to conclude.

    Reaching the upper SPRT threshold at H0=0/H1=+30 in a high-draw regime needs
    ~650-900 games; the old default of 200 capped the gate below 0.5% power.
    """
    from scripts.run_sprt import build_arg_parser

    parser = build_arg_parser()
    assert parser.parse_args([]).max_games >= 1000
    assert parser.parse_args(["--max-games", "1000"]).max_games == 1000


# ---------------------------------------------------------------------------
# ZC-037 — pruning must preserve checkpoints registered as baselines
# ---------------------------------------------------------------------------


def test_zc037_prune_preserves_registered_baseline(tmp_path):
    """ZC-037: prune_checkpoints must never delete a registry-listed checkpoint."""
    from python.common.artifacts import prune_checkpoints

    ckpt_dir = tmp_path / "models"
    ckpt_dir.mkdir()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "checkpoint_registry.json").write_text(
        json.dumps({"checkpoints": [{"path": "models/phase4_ckpt_v5_step997.pt"}]}),
        encoding="utf-8",
    )
    baseline = ckpt_dir / "phase4_ckpt_v5_step997.pt"
    newer_a = ckpt_dir / "phase4_ckpt_v6_step2000.pt"
    newer_b = ckpt_dir / "phase4_ckpt_v6_step3000.pt"
    for path in (baseline, newer_a, newer_b):
        path.write_bytes(b"x")

    stats = prune_checkpoints(ckpt_dir, keep_last_n=1)

    assert baseline.is_file(), "a registered baseline must survive pruning"
    assert stats["deleted"] == 1, "the single unregistered older checkpoint is pruned"


# ---------------------------------------------------------------------------
# ZC-039 — the soak trainer loop must obey the pacing gate
# ---------------------------------------------------------------------------


def test_zc039_soak_loop_is_paced():
    """ZC-039: the soak loop must gate training on pacing_target_step."""
    from scripts.soak_test_runner import SoakTestOrchestrator

    src = inspect.getsource(SoakTestOrchestrator.run)
    assert "pacing_target_step(" in src
    assert "if self.trainer.step_num > target_max_step:" in src
    # the gate must skip the step, not merely log it
    gate = src.split("if self.trainer.step_num > target_max_step:", 1)[1]
    assert "continue" in gate.split("train_metrics = self.trainer.train_step()")[0]


# ---------------------------------------------------------------------------
# ZC-040 — validation decoding must respect side to move
# ---------------------------------------------------------------------------


def _write_minimal_dataset(directory: Path, *, samples: int, stm: np.ndarray,
                           planes: np.ndarray, moves: np.ndarray, masks: np.ndarray | None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metadata.json").write_text(
        json.dumps({"num_samples": samples, "planes_shape": list(PLANES_SHAPE)}),
        encoding="utf-8",
    )
    planes.astype(np.float32).tofile(directory / "planes.bin")
    np.asarray(moves, dtype=np.int16).tofile(directory / "moves.bin")
    np.zeros(samples, dtype=np.uint8).tofile(directory / "outcomes.bin")
    np.arange(1, samples + 1, dtype=np.uint64).tofile(directory / "game_ids.bin")
    np.full(samples, 20, dtype=np.int16).tofile(directory / "plies.bin")
    stm.astype(np.uint8).tofile(directory / "stm.bin")
    if masks is not None:
        masks.astype(np.uint8).tofile(directory / "masks.bin")


def test_zc040_black_to_move_positions_decode_from_black_perspective(tmp_path, monkeypatch):
    """ZC-040: stm.bin must drive turn, colour assignment and rank orientation."""
    from scripts import verify_guardrails as vg

    import zeropawn_cpp

    fen = "4k3/8/8/8/8/8/8/4K3 b - - 0 1"
    game = zeropawn_cpp.ChessGame(fen)
    encoded = np.asarray(zeropawn_cpp.encode_state(game), dtype=np.float32)[:NUM_PLANES]
    _write_minimal_dataset(
        tmp_path,
        samples=1,
        stm=np.array([0], dtype=np.uint8),  # Black to move
        planes=encoded[None, ...],
        moves=np.array([0], dtype=np.int16),
        masks=None,
    )

    seen: list[str] = []

    class _RecordingGame:
        def __init__(self, fen):
            seen.append(fen)

        def legal_actions(self):
            return [0]

    monkeypatch.setattr(vg.zeropawn_cpp, "ChessGame", _RecordingGame)
    decoded = vg.load_real_val_positions(str(tmp_path), num_positions=1)

    assert len(decoded) == 1
    assert seen, "the decoder must build a ChessGame"
    fen = seen[0]
    assert fen.split()[1] == "b", f"Black-to-move row decoded as White to move: {fen}"
    assert fen.split()[0] == "4k3/8/8/8/8/8/8/4K3", (
        f"board orientation inverted: {fen} (encode/decode round-trip failed)"
    )


# ---------------------------------------------------------------------------
# ZC-041 — pacing harnesses must never forge replay-buffer occupancy
# ---------------------------------------------------------------------------


def test_zc041_pacing_harnesses_never_forge_buffer_size():
    """ZC-041: measure_model_lag/profile_real_pacing seed real records only."""
    from scripts import measure_model_lag as mml
    from scripts import profile_real_pacing as prp

    for fn in (mml.run_model_lag_measurement, prp.run_paced_combined):
        src = inspect.getsource(fn)
        assert "buffer.size = " not in src, f"{fn.__module__} forges buffer.size"
        assert "buffer.total_added = " not in src, f"{fn.__module__} forges total_added"
    assert "SavedPosition(" in inspect.getsource(mml.seed_replay_buffer)
    assert "seed_replay_buffer(" in inspect.getsource(mml.run_model_lag_measurement)
    assert "seed_replay_buffer(" in inspect.getsource(prp.run_paced_combined)


# ---------------------------------------------------------------------------
# ZC-046 — Connect4 self-play must use Connect4-tuned search constants
# ---------------------------------------------------------------------------


def test_zc046_connect4_selfplay_uses_connect4_search_params():
    """ZC-046: c_puct 1.0 and Dirichlet alpha 1.0 fit a 7-action game."""
    from python.train import train_connect4 as tc

    src = inspect.getsource(tc.play_selfplay_game)
    compact = src.replace(" ", "")
    assert "cfg.c_puct=1.0" in compact, "Connect4 self-play must not use chess c_puct"
    assert "cfg.dirichlet_alpha=1.0" in compact


# ---------------------------------------------------------------------------
# ZC-047 — the Connect4 evaluator must load metadata-wrapped checkpoints
# ---------------------------------------------------------------------------


def test_zc047_connect4_loader_unwraps_metadata_checkpoint(tmp_path):
    """ZC-047: eval_connect4 must accept wrapped and raw state dicts."""
    from python.model.connect4_net import Connect4Net
    from scripts.eval_connect4 import load_connect4_state_dict

    model = Connect4Net()
    wrapped = tmp_path / "wrapped.pt"
    torch.save({"model_state_dict": model.state_dict(), "epoch": 3}, wrapped)
    legacy = tmp_path / "legacy.pt"
    torch.save({"model": model.state_dict(), "checkpoint_type": "connect4"}, legacy)
    raw = tmp_path / "raw.pt"
    torch.save(model.state_dict(), raw)

    for path in (wrapped, legacy, raw):
        state = load_connect4_state_dict(path, device="cpu")
        Connect4Net().load_state_dict(state)  # must not raise


# ---------------------------------------------------------------------------
# ZC-015 — evaluator state must outlive the search that produced it
# ---------------------------------------------------------------------------


def test_zc015_evaluator_state_outlives_the_search():
    """ZC-015: the Game handed to a Python evaluator is an owned snapshot.

    A retained wrapper must keep answering with the state it scored after the
    search has returned and its node storage has been recycled, and mutating
    the object inside a callback must not reach the live search tree.
    """
    import zeropawn_cpp

    saved: list[tuple[str, object]] = []

    def eval_fn(game):
        saved.append((game.get_fen(), game))
        n = game.num_actions()
        return [1.0 / n] * n, 0.0

    mcts = zeropawn_cpp.MCTS()
    mcts.search(zeropawn_cpp.ChessGame(), 6, eval_fn)
    assert saved, "the evaluator must have been called"

    # Churn node storage: a dangling wrapper points into allocations the next
    # search reuses.
    mcts.clear()
    other = zeropawn_cpp.ChessGame("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    for _ in range(2):
        mcts.search(other, 12, eval_fn)

    for fen, game in saved:
        assert game.get_fen() == fen, (
            "a retained evaluator state must not be recycled search memory"
        )

    def plain_eval(game):
        n = game.num_actions()
        return [1.0 / n] * n, 0.0

    def mutating_eval(game):
        legal = game.legal_actions()
        if legal:
            game.apply_action(legal[0])
        n = game.num_actions()
        return [1.0 / n] * n, 0.0

    plain = zeropawn_cpp.MCTS()
    plain.set_seed(7)
    mutating = zeropawn_cpp.MCTS()
    mutating.set_seed(7)
    expected = plain.search(zeropawn_cpp.ChessGame(), 16, plain_eval)
    observed = mutating.search(zeropawn_cpp.ChessGame(), 16, mutating_eval)

    assert observed.best_action == expected.best_action
    assert np.allclose(
        np.array(observed.action_visits), np.array(expected.action_visits)
    ), "an evaluator must not be able to mutate the live search state"


# ---------------------------------------------------------------------------
# ZC-049 — the Python-facing search must reject non-finite evaluator output
# ---------------------------------------------------------------------------


def test_zc049_nonfinite_evaluator_output_is_rejected():
    """ZC-049: NaN/Inf policy or value from Python must raise, not poison search."""
    import zeropawn_cpp

    game = zeropawn_cpp.ChessGame()

    def nan_policy(g):
        return ([float("nan")] * g.num_actions(), 0.0)

    def inf_value(g):
        policy = [0.0] * g.num_actions()
        policy[0] = 1.0
        return (policy, float("inf"))

    mcts = zeropawn_cpp.MCTS()
    with pytest.raises(RuntimeError, match="non-finite"):
        mcts.search(game, 4, nan_policy)
    with pytest.raises(RuntimeError, match="non-finite"):
        mcts.search(game, 4, inf_value)


# ---------------------------------------------------------------------------
# ZC-018 — human rows must carry the dataset's exact legal mask
# ---------------------------------------------------------------------------


def _write_human_dataset(directory: Path, rows: int = 3) -> np.ndarray:
    planes = np.zeros((rows, NUM_PLANES, 8, 8), dtype=np.float32)
    planes[:, 5, 7, 4] = 1.0  # a king so the rows are non-degenerate
    moves = np.array([3, 4, 5], dtype=np.int16)[:rows]
    masks = np.zeros((rows, PACKED_MASK_BYTES), dtype=np.uint8)
    # A mask with exactly two legal actions (3 and 11), bit-packed MSB-first.
    for row in range(rows):
        bits = np.zeros(NUM_ACTIONS, dtype=np.uint8)
        bits[[3, 11]] = 1
        masks[row] = np.packbits(bits)
    _write_minimal_dataset(
        directory,
        samples=rows,
        stm=np.zeros(rows, dtype=np.uint8),
        planes=planes,
        moves=moves,
        masks=masks,
    )
    return masks


def test_zc018_human_rows_carry_dataset_legal_mask(tmp_path, monkeypatch):
    """ZC-018: sampled human rows must expose masks.bin bits, not all-ones."""
    import python.data.dataset_validation as dv
    from python.selfplay.replay_buffer import ReplayBuffer

    human_dir = tmp_path / "human"
    masks = _write_human_dataset(human_dir)

    class _Gate:
        role = None
        certified = False
        masked_fraction = 1.0
        num_samples = 3
        warnings: list[str] = []

    monkeypatch.setattr(
        dv, "require_validated_dataset", lambda *a, **k: _Gate(), raising=True
    )

    buf = ReplayBuffer(
        buffer_dir=tmp_path / "buf",
        capacity=16,
        human_data_dir=human_dir,
        gpu_device="cpu",
        create_new=True,
    )
    try:
        batch, _mix = buf.sample_batch_tensors(batch_size=4, device="cpu")
        assert "legal_mask" in batch, "sampled batch must carry legal masks"
        mask = batch["legal_mask"]
        assert mask.shape == (4, NUM_ACTIONS)
        expected = np.unpackbits(masks[0], count=NUM_ACTIONS).astype(bool)
        assert not bool(mask[0].all()), "human mask must not be the all-ones fallback"
        for row in range(mask.shape[0]):
            assert int(mask[row].sum()) == 2, "each human row keeps exactly its 2 legal moves"
            assert bool((mask[row].cpu().numpy() == expected).all())
    finally:
        buf.close()


# ---------------------------------------------------------------------------
# ZC-168 — the legacy-batched reference must key its cache like production
# ---------------------------------------------------------------------------


def _import_ref_mcts():
    ref_dir = Path(__file__).resolve().parent / "reference"
    if str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))
    import ref_mcts  # noqa: PLC0415

    return ref_mcts


def test_zc168_legacy_batched_reference_keys_cache_by_draw_history(monkeypatch):
    """ZC-168: the legacy-batched reference must store transpositions in the
    shared LRUEvalCache under ``cache_key`` (draw-history aware), never in a
    per-call dict keyed by the raw ``get_hash()``."""
    import zeropawn_cpp

    ref_mcts = _import_ref_mcts()
    inserted: list[int] = []

    class _RecordingCache(ref_mcts.LRUEvalCache):
        def insert(self, key, policy, value):
            inserted.append(int(key))
            return super().insert(key, policy, value)

    monkeypatch.setattr(ref_mcts, "LRUEvalCache", _RecordingCache)

    evaluated: list[tuple[int, int]] = []

    def eval_fn(game):
        evaluated.append((ref_mcts.cache_key(game), game.get_hash()))
        policy = [0.0] * game.num_actions()
        policy[0] = 1.0
        return policy, 0.0

    cfg = {
        "c_puct": 2.0,
        "fpu": 0.2,
        "fpu_reduction": 0.2,
        "virtual_loss": 1,
        "add_noise": False,
        "seed": 42,
    }
    ref_mcts.reference_legacy_batched_search(
        zeropawn_cpp.ChessGame(), 8, eval_fn, cfg, 2
    )

    assert inserted, "legacy-batched reference must use the shared LRUEvalCache"
    draw_keys = {key for key, _ in evaluated}
    raw_hashes = {h for _, h in evaluated}
    assert set(inserted) <= draw_keys, "cache keys must come from cache_key()"
    assert set(inserted) - raw_hashes, (
        "cache keys must mix draw history, not the raw position hash"
    )
