"""Adoption ADP-12/ADP-13: the last two half-wired moves-left paths.

1. The self-play inference protocol now carries a per-leaf moves-left value from
   the server (shared memory) to the client, which returns it as the third
   evaluator element. These tests drive the REAL shared-memory pool, request
   queue and completion events through a stand-in server, then run the REAL C++
   search with the client as its evaluator: if the channel were removed, the
   distribution would stop reacting to ``mlh_weight``.
2. The streaming ``build_binary_dataset`` pipeline now writes ``plies_left.bin``
   exactly like ``save_dataset_split``. Proven on real generator output, and on
   an interrupted-then-resumed build.
"""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

import zeropawn_cpp
from python.data.build_dataset import build_binary_dataset
from python.data.dataset import BinaryChessDataset
from python.selfplay.client import ShmInferenceClient
from python.selfplay.ipc import SharedMemoryPool

TINY_PGN = """[Event "tiny"]
[Site "?"]
[Date "2026.12.04"]
[Round "1"]
[White "A"]
[Black "B"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0
"""

EXPECTED_PLIES_LEFT = [5, 4, 3, 2, 1, 0]


def _m_from_planes(planes: np.ndarray) -> float:
    """Deterministic moves-left derived from the request payload itself.

    A plane *sum* is nearly constant across sibling positions (the same pieces,
    the same castling planes), so it cannot discriminate root children; the
    payload's leading bytes can. The test recomputes this from the same request,
    so the round-trip assertion is real rather than decorative.
    """
    digest = int.from_bytes(np.ascontiguousarray(planes, dtype=np.float32).tobytes()[:64], "little")
    return float(digest % 10)


class _StubInferenceServer:
    """Answers inference requests through the real queues/pool, like the server."""

    def __init__(self, pool: SharedMemoryPool, request_queue, events, *, write_moves_left=True):
        self.pool = pool
        self.request_queue = request_queue
        self.events = events
        self.write_moves_left = write_moves_left
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            item = self.request_queue.get()
            if item is None:
                return
            worker_id, slots, req_id = item
            slots = [int(s) for s in slots]
            self.pool.policy[slots] = 0.0
            self.pool.wdl[slots] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            self.pool.versions[slots] = 1
            ml_arr = self.pool.arrays.get("moves_left")
            if self.write_moves_left and ml_arr is not None:
                states = self.pool.inputs[slots]
                for k, slot in enumerate(slots):
                    ml_arr[slot] = _m_from_planes(states[k])
            self.pool.req_ids[slots] = req_id
            self.events[worker_id].set()


def _shm_client(pool: SharedMemoryPool, *, write_moves_left=True):
    request_queue = __import__("queue").Queue()
    event = threading.Event()
    events = {0: event}
    server = _StubInferenceServer(
        pool, request_queue, events, write_moves_left=write_moves_left
    )
    client = ShmInferenceClient(0, pool, request_queue, event, range(4))
    return client, server, request_queue


@pytest.fixture
def pool():
    p = SharedMemoryPool("zp_test_mlh_protocol", capacity=8, create=True)
    try:
        yield p
    finally:
        p.cleanup()


def _evaluator(client: ShmInferenceClient, *, with_moves_left: bool):
    """Evaluator tuple straight from the inference protocol."""

    def evaluate(state):
        planes = np.ascontiguousarray(
            zeropawn_cpp.encode_state(state)[None], dtype=np.float32
        )
        out = client.evaluate_leaves(planes, return_moves_left=with_moves_left)
        legal = state.legal_actions()
        policy = np.zeros(state.num_actions(), dtype=np.float32)
        policy[legal] = 1.0 / len(legal)
        if with_moves_left:
            return policy, 0.0, float(out[3][0])
        return policy, 0.0

    return evaluate


def _search(evaluator, weight: float, sims: int = 64) -> np.ndarray:
    cfg = zeropawn_cpp.MCTSConfig()
    cfg.mlh_weight = weight
    cfg.add_noise = False
    cfg.seed = 5
    cfg.nn_cache_cap = 4096
    mcts = zeropawn_cpp.MCTS(cfg)
    result = mcts.search(zeropawn_cpp.ChessGame(), sims, evaluator)
    return np.array(result.action_visits, dtype=np.float64)


def test_protocol_round_trip_carries_moves_left(pool):
    client, _server, q = _shm_client(pool)
    planes = np.ones((1, *pool.inputs.shape[1:]), dtype=np.float32)
    expected = _m_from_planes(planes[0])

    # Default stays the historical 3-tuple.
    policy, wdl, version = client.evaluate_leaves(planes)
    assert policy.shape[0] == 1 and wdl.shape == (1, 3) and version == 1

    policy, wdl, version, moves_left = client.evaluate_leaves(
        planes, return_moves_left=True
    )
    assert moves_left.shape == (1,)
    assert float(moves_left[0]) == expected

    q.put(None)


def test_moves_left_from_the_protocol_reaches_the_search(pool):
    client, _server, q = _shm_client(pool)
    off = _search(_evaluator(client, with_moves_left=True), 0.0)
    legacy = _search(_evaluator(client, with_moves_left=False), 0.0)
    on = _search(_evaluator(client, with_moves_left=True), 5.0)

    # weight 0: identical whether or not the channel is used at all
    np.testing.assert_allclose(off, legacy, atol=0.0)
    # weight > 0: the protocol-supplied m must change the visit distribution
    assert not np.allclose(off, on), "moves-left from the protocol had no effect"
    q.put(None)


def test_peer_without_a_moves_left_channel_keeps_working(pool):
    """Backward compatibility: a pool (peer) that predates the channel."""
    pool.arrays.pop("moves_left")
    client, _server, q = _shm_client(pool)
    planes = np.ones((1, *pool.inputs.shape[1:]), dtype=np.float32)

    out = client.evaluate_leaves(planes, return_moves_left=True)
    assert len(out) == 3, "client must not invent a moves-left value"

    visits = _search(_evaluator(client, with_moves_left=False), 5.0)
    assert visits.sum() > 0.0
    q.put(None)


def test_server_returns_moves_left_only_when_asked():
    """The server half: the aux head is used on request and only on request."""
    import torch

    from python.selfplay.inference_server import InferenceServer

    class _AuxModel(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 4672), torch.zeros(x.shape[0], 3)

        def forward_with_aux(self, x):
            p, w = self.forward(x)
            return p, w, torch.arange(x.shape[0], dtype=torch.float32) + 1.0

    server = object.__new__(InferenceServer)
    server.model = _AuxModel()
    server.model_version = 7
    server.device = torch.device("cpu")
    server.stream = None
    server.channels_last = False
    server.use_bfloat16 = False
    server._weights_lock = threading.Lock()
    server._window_lock = threading.Lock()
    server.total_batches = 0
    server.total_batch_size_sum = 0
    server.total_evaluations = 0
    server.total_inference_time_sec = 0.0
    server._window_batches = 0
    server._window_evaluations = 0
    server._window_time_sec = 0.0

    states = np.zeros((2, 32, 8, 8), dtype=np.float32)
    default_out = server.predict_batch(states)
    assert len(default_out) == 3, "the default response must stay a 3-tuple"

    _p, _w, version, moves_left = server.predict_probs_batch(
        states, return_moves_left=True
    )
    assert version == 7
    assert moves_left.tolist() == [1.0, 2.0]


def _write_pgn(tmp_path):
    path = tmp_path / "tiny.pgn"
    path.write_text(TINY_PGN, encoding="utf-8")
    return path


def _load_nonempty_split(out_dir) -> BinaryChessDataset:
    for split_dir in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        meta_path = split_dir / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["dtype_plies_left"].startswith("int16")
        if int(meta["num_samples"]) > 0:
            return BinaryChessDataset(split_dir)
    raise AssertionError("no non-empty split produced")


def test_streaming_builder_emits_plies_left(tmp_path):
    out_dir = tmp_path / "out"
    build_binary_dataset(_write_pgn(tmp_path), out_dir, chunk_size=2)

    dataset = _load_nonempty_split(out_dir)
    assert dataset.plies_left is not None
    values = [int(dataset[i]["plies_left"]) for i in range(len(dataset))]
    assert values == EXPECTED_PLIES_LEFT
    # Every .part was promoted; nothing is left half-written.
    assert not list(out_dir.rglob("*.bin.part"))


def test_interrupted_streaming_build_resumes_to_a_loadable_dataset(tmp_path):
    """A killed run leaves .part files (and a half-written metadata.json).

    Resuming into the same directory must truncate/rewrite those streams rather
    than append to them, and must still produce a loadable dataset whose
    plies_left column matches the games.
    """
    out_dir = tmp_path / "out"
    streams = ("planes", "moves", "outcomes", "game_ids", "plies", "plies_left", "masks", "stm")
    for split_name in ("train", "val", "test"):
        split_dir = out_dir / split_name
        split_dir.mkdir(parents=True)
        (split_dir / "metadata.json").write_text('{"partial": true}', encoding="utf-8")
        for stream in streams:
            # Junk of the wrong length that a killed run could leave behind.
            (split_dir / f"{stream}.bin.part").write_bytes(b"\x00\x01stale-partial")

    build_binary_dataset(_write_pgn(tmp_path), out_dir, chunk_size=1, force=True)

    dataset = _load_nonempty_split(out_dir)
    assert dataset.plies_left is not None
    values = [int(dataset[i]["plies_left"]) for i in range(len(dataset))]
    assert values == EXPECTED_PLIES_LEFT
    assert not list(out_dir.rglob("*.bin.part"))
