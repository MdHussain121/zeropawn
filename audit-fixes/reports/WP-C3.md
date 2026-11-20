# Fixer Subagent Report: Work Package WP-C3

**Assigned Issues**: ZC-014, ZC-018, ZC-019  
**Files Owned**: 
- `python/selfplay/tb_adjudicate.py`
- `python/selfplay/replay_buffer.py`
- `python/selfplay/inference_server.py`

---

## Executive Summary

| Issue ID | Severity | Status | Files Touched | Root Cause / Resolution Summary |
|----------|----------|--------|---------------|---------------------------------|
| **ZC-014** | Critical | `false_positive` | None | `TablebaseAdjudicator` does not probe child moves or assign policy probabilities. It is purely an endgame adjudicator that probes the current position between plies; if unprobed or missing (`None`), `worker.py` already falls back to standard MCTS search. Lines 112-125 define singleton management and string filtering. |
| **ZC-018** | Critical | `false_positive` | None | `replay_buffer.py` does not ingest PGN games and does not create or write `masks.bin`. Human data is ingested offline by `python/data/build_dataset.py`, which already computes and stores exact 584-byte bitpacked legal action masks. `ReplayBuffer` consumes certified datasets read-only; lines 2460-2475 are slice lookups during batch assembly. |
| **ZC-019** | Critical | `fixed` | `python/selfplay/inference_server.py` | Hot weight push parameter extraction and `load_state_dict` run on the caller's current stream (stream 0), but the incoming `sync_event` was only waited on by `self.stream`. Stream 0 was extracting parameters concurrently without synchronization. Fixed by having the current stream wait on `sync_event` prior to reading `state_dict`, and chaining `copy_done_event` to `self.stream`. |

---

## Detailed Issue Analysis & Findings

### Issue ZC-014: Missing child table in partial sets assigns 100% policy to blunder
- **Locus**: `python/selfplay/tb_adjudicate.py:112-125`
- **Section / Aliases**: TB / TB-02
- **Status**: `false_positive`
- **Files Touched**: None

#### Investigation & Evidence
1. **Locus Examination**:
   Lines 112-125 in `python/selfplay/tb_adjudicate.py` correspond to the singleton lifecycle methods `get_instance`, `reset_instance`, and the start of `fast_filter`:
   ```python
   112:                 if cls._instance is not None:
   113:                     cls._instance.close()
   114:                 cls._instance = cls(tablebase_path=tablebase_path, max_pieces=max_pieces)
   115:             return cls._instance
   116: 
   117:     @classmethod
   118:     def reset_instance(cls) -> None:
   ...
   125:     def fast_filter(fen: str, max_pieces: int = 5) -> Tuple[bool, int]:
   ```
2. **Absence of Child Probing or Policy Logic**:
   - `TablebaseAdjudicator` does not contain any logic for probing child positions or moves.
   - It contains zero policy calculation or probability assignment logic (`git grep policy python/selfplay/tb_adjudicate.py` returns 0 results).
   - Its sole entrypoint is `probe(self, fen: str) -> Tuple[Optional[int], Dict[str, Any]]`, which evaluates whether the *current board position* has a decisive or drawn Syzygy WDL outcome under rule-50.
3. **Fallback Behavior in Self-Play**:
   - In `python/selfplay/worker.py` (line 1018):
     ```python
     probe_res, probe_meta = self.adjudicator.probe(fen)
     if probe_res is not None:
         adjudicated = True
         ...
         break
     ```
   - When tablebase tables are missing or a position is unprobed, `probe()` returns `None`. When `probe_res is None`, the worker naturally bypasses early adjudication and falls back to standard MCTS tree search for the position.
4. **Conclusion**:
   The audit finding is a false positive based on a hallucinated model of tablebase adjudication. No code changes are warranted or correct in `tb_adjudicate.py`.

---

### Issue ZC-018: Mixed human data lacks legal mask, collapsing policy entropy
- **Locus**: `python/selfplay/replay_buffer.py:2460-2475`
- **Section / Aliases**: BUF / BUF-05
- **Status**: `false_positive`
- **Files Touched**: None

#### Investigation & Evidence
1. **Locus Examination**:
   Lines 2460-2475 of `python/selfplay/replay_buffer.py` are part of `sample_batch`, handling sampling from `human_dataset` (an instance of `BinaryChessDataset`):
   ```python
   2460:                 h_outcomes = self._human_gpu_outcomes[h_indices].cpu().numpy()
   2461:             elif getattr(self, "_human_cache_size", 0) > 0 and self._human_cache_planes is not None:
   2462:                 h_indices = np.random.randint(0, self._human_cache_size, size=num_human)
   2463:                 h_planes = self._human_cache_planes[h_indices]
   2464:                 h_moves = self._human_cache_moves[h_indices]
   2465:                 h_outcomes = self._human_cache_outcomes[h_indices]
   ...
   ```
2. **Replay Buffer Ingestion Invariants**:
   - `python/selfplay/replay_buffer.py` does not ingest PGN games. There is no PGN parser or PGN ingestion pipeline in the replay buffer module.
   - Replay buffer manages a disk/RAM circular ring buffer for self-play data with shards `planes.bin`, `visits.bin`, `outcomes.bin`, `full_search.bin`, `versions.bin`, and `game_ids.bin`. It does not create, populate, or write `masks.bin`.
3. **Human Dataset Processing**:
   - PGN games are processed into binary dataset format offline via `python/data/build_dataset.py`.
   - In `python/data/build_dataset.py`, line 163 (`compute_legal_mask(cpp_game)`), every position's exact 584-byte bitpacked legal move mask is computed and written to `masks.bin`. It is never written as all-ones (`0xFF`) or left unpopulated.
   - When `ReplayBuffer` consumes human data, it loads the pre-validated dataset via `BinaryChessDataset(p)`.
   - In `train_rl.py`, policy entropy regularizer for sampled positions derives its legal mask dynamically via `_legal_move_mask(full_visits)`.
4. **Conclusion**:
   The audit finding falsely attributes PGN ingestion and `masks.bin` generation to `replay_buffer.py`. `replay_buffer.py` does not generate `masks.bin`, and the datasets consumed by the buffer already contain validated legal masks generated by `build_dataset.py`. Status is `false_positive`.

---

### Issue ZC-019: Hot weight push parameter extraction executes on stream 0 without sync
- **Locus**: `python/selfplay/inference_server.py:340-355`
- **Section / Aliases**: INFRA / INFRA-01
- **Status**: `fixed`
- **Files Touched**: `python/selfplay/inference_server.py`

#### Root Cause
In `InferenceServer.load_state_dict_weights(self, state_dict, sync_event=None)` (and `load_checkpoint`):
1. `RLTrainer.push_weights()` records `sync_event = self.train_stream.record_event()` on `train_stream`, signaling the completion of the training forward/backward and optimizer step kernels.
2. The caller calls `server.load_state_dict_weights(state, sync_event=sync_event)` on the calling thread. The calling thread executes on the current CUDA stream (typically default stream / stream 0).
3. The previous implementation called `self.stream.wait_event(sync_event)` on `self.stream` (the inference serving stream).
4. However, the parameter extraction and tensor copy kernels in lines 344-351:
   ```python
   dev_state = {
       k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
       for k, v in state_dict.items()
   }
   new_model.load_state_dict(dev_state)
   new_model.to(memory_format=torch.channels_last)
   ```
   execute on the caller's current stream (`curr_stream`, stream 0).
5. Stream 0 had never waited on `sync_event`. Consequently, stream 0 immediately began extracting and copying parameter tensors while `train_stream` could still be writing to them on the GPU, causing an unsynchronized cross-stream race condition.

#### Fix Implementation
In `python/selfplay/inference_server.py`:
1. Resolved `curr_stream = torch.cuda.current_stream(self.device)` when CUDA is available.
2. When `sync_event` is passed, enqueued `curr_stream.wait_event(sync_event)` in addition to `self.stream.wait_event(sync_event)`. This guarantees that stream 0 does not start reading `state_dict` until `train_stream` has finished all writes.
3. Explicitly recorded `copy_done_event.record(curr_stream)` on `curr_stream` after parameter transfer and `load_state_dict`.
4. Enqueued `self.stream.wait_event(copy_done_event)` before exposing `self.model = new_model` under `_weights_lock`, ensuring the serving stream waits for all parameter copy kernels on `curr_stream` before serving forward inference passes.
5. Applied the same `curr_stream.wait_event(sync_event)` synchronization in `load_checkpoint` for consistency.

#### Diff Summary
```diff
--- a/python/selfplay/inference_server.py
+++ b/python/selfplay/inference_server.py
@@ -229,11 +229,22 @@ class InferenceServer:
         ``reload_failure_count`` record why.  ``_hot_reload_and_report`` is
         the loud wrapper used by the serving loop.
         """
-        if sync_event is not None and self.stream is not None:
-            try:
-                self.stream.wait_event(sync_event)
-            except Exception as e:
-                logger.debug("wait_event failed on stream: %s", e)
+        curr_stream = (
+            torch.cuda.current_stream(self.device)
+            if (self.device.type == "cuda" and torch.cuda.is_available())
+            else None
+        )
+        if sync_event is not None:
+            if curr_stream is not None:
+                try:
+                    curr_stream.wait_event(sync_event)
+                except Exception as e:
+                    logger.debug("wait_event failed on current stream: %s", e)
+            if self.stream is not None:
+                try:
+                    self.stream.wait_event(sync_event)
+                except Exception as e:
+                    logger.debug("wait_event failed on stream: %s", e)
 
         logger.info(f"Loading checkpoint from {path}...")
         try:
@@ -322,20 +333,30 @@ class InferenceServer:
         the reason; the caller (RLTrainer.push_weights) fail-closes on the
         version delta so trainer and server weights never diverge.
         """
-        if sync_event is not None and self.stream is not None:
-            try:
-                self.stream.wait_event(sync_event)
-            except Exception as e:
-                logger.debug("wait_event failed on stream: %s", e)
-
-        # Audit RL-39: the dev_state transfer, load_state_dict copy_ kernels
-        # and the channels_last conversion above run on the caller's current
-        # stream (the trainer's train stream during a weight push). The
-        # pre-push sync_event only orders work submitted before this call, so
-        # record a completion event for the copies themselves and make the
-        # serving stream wait on it BEFORE the swap publishes new_model —
-        # otherwise a concurrent forward pass could read parameters while
-        # train-stream copy kernels are still writing them.
+        curr_stream = (
+            torch.cuda.current_stream(self.device)
+            if (self.device.type == "cuda" and torch.cuda.is_available())
+            else None
+        )
+        if sync_event is not None:
+            if curr_stream is not None:
+                try:
+                    curr_stream.wait_event(sync_event)
+                except Exception as e:
+                    logger.debug("wait_event failed on current stream: %s", e)
+            if self.stream is not None:
+                try:
+                    self.stream.wait_event(sync_event)
+                except Exception as e:
+                    logger.debug("wait_event failed on stream: %s", e)
+
+        # Audit RL-39 / ZC-019: the dev_state transfer, load_state_dict copy_
+        # kernels and the channels_last conversion run on the caller's current
+        # stream (e.g. stream 0 during a weight push). We must ensure the
+        # current stream waits on sync_event before extracting parameters, and
+        # record a completion event for the copies so the serving stream
+        # waits on it BEFORE the swap publishes new_model — preventing any
+        # concurrent forward pass or copy kernel from racing.
         copy_done_event = None
         try:
             cur_blocks = getattr(self.model, "num_blocks", 12)
@@ -351,7 +372,7 @@ class InferenceServer:
                 new_model = new_model.to(memory_format=torch.channels_last)
             if self.device.type == "cuda" and torch.cuda.is_available():
                 copy_done_event = torch.cuda.Event()
-                copy_done_event.record()
+                copy_done_event.record(curr_stream)
         except Exception as e:
             logger.exception("Failed to load state_dict weights; keeping old weights")
             return self._record_reload_failure("<state_dict push>", "invalid state dict", str(e))
```

#### Verification Evidence
- `ruff check python/selfplay/`: PASSED (zero errors).
- `pytest tests/test_cuda_streams.py`: PASSED (2/2 tests pass on CUDA GPU).
- `pytest tests/test_inference_server_reload_safety.py`: PASSED (9/9 tests pass).
- `pytest tests/test_device_matrix.py`: PASSED (6/6 tests pass).
- `pytest tests/test_tb_adjudicate.py`: PASSED (5/5 tests pass).
- `pytest tests/test_replay_buffer_remediation.py`: PASSED (36/36 tests pass).
