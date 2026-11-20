# Audit Fix Report: WP-H07-INFRA

## ID: ZC-080
- **Locus**: `python/selfplay/ipc.py:54-75`, `130-137`; `python/selfplay/client.py:40-100`; `python/selfplay/inference_server.py:600-725`
- **Severity**: High | **Section**: INFRA
- **Changes**:
  - Added `req_ids` shared memory segment to `SharedMemoryPool` (`shape=(capacity,)`, `dtype=np.int64`) with public property `req_ids`.
  - In `ShmInferenceClient.evaluate_leaves()`, initialized `req_ids` for the assigned slots to 0 before queueing the request with a monotonically increasing `req_counter` / `current_req_id`.
  - In `ShmInferenceClient.evaluate_leaves()`, wrapped completion wait in a transaction alignment loop that inspects `resp_req_id = int(self.shm_pool.req_ids[assigned_slots[0]])`. If `resp_req_id != current_req_id`, the client logs a warning, discards the stale response, clears `completion_event`, and continues waiting for the matching request response until timeout.
  - In `run_inference_server_process()`, tagged `shm_pool.req_ids[req["slot_indices"]] = req["req_id"]` upon request completion or error sentinel emission.
- **Why it resolves the finding**:
  - Previously, shared memory had no request ID tracking. If a client timed out waiting for inference under high load and returned, a subsequent call would immediately pick up the late result written by the server for the previous request, corrupting transaction alignment.
  - Tagging every request and response slot with a monotonically increasing `request_id` and discarding mismatched responses guarantees that stale responses are safely skipped and client reads stay strictly synchronized with their matching requests.
- **Verification evidence**:
  - `tests/test_wp_h07_infra.py::test_zc080_timeout_transaction_alignment`: Sent Request 1 with 0.02s timeout (which timed out), simulated late server fulfillment with `req_id=1`, sent Request 2, and verified that `ShmInferenceClient` discarded the stale response and returned the correct matching response for Request 2.
- **Risks**: None. Backward compatible: if `req_ids` is missing on custom mock pools, it safely falls back.

---

## ID: ZC-081
- **Locus**: `python/selfplay/inference_server.py:640-675`
- **Severity**: High | **Section**: INFRA
- **Changes**:
  - In `run_inference_server_process()`, expanded the CUDA OOM exception handler to drain all queued requests from `request_queue` via non-blocking `get_nowait()`.
  - For all requests in `current_batch_slots`, all `pending_requests`, and all drained requests from `request_queue`, wrote error sentinel `versions = -1` and matching `req_ids`, and signaled each worker's `worker_events[worker_id].set()`.
- **Why it resolves the finding**:
  - Previously, the OOM handler only set `-1` and signaled events for the currently executing batch and existing `pending_requests`. Requests that arrived in `request_queue` while the batch was failing remained stranded in the queue, leaving those worker threads hung indefinitely waiting for `completion_event`.
  - Draining `request_queue` and broadcasting error sentinels to all queued workers ensures no client thread hangs upon a server-side CUDA OOM.
- **Verification evidence**:
  - `tests/test_wp_h07_infra.py::test_zc081_cuda_oom_notifies_queued_workers`: Enqueued requests across 3 workers, triggered a CUDA OOM in `predict_batch()`, and verified that all 3 workers received notification within 5.0s, had their slots set to `-1`, and raised `RuntimeError`.
- **Risks**: None.

---

## ID: ZC-082
- **Locus**: `python/selfplay/client.py:90-115`
- **Severity**: High | **Section**: INFRA
- **Changes**:
  - In `ShmInferenceClient.evaluate_leaves()`, added error check `if model_version < 0: raise RuntimeError(f"Inference server encountered an error (model_version={model_version})")`.
  - In `DirectInferenceClient.evaluate_leaves()`, added symmetric check `if version < 0: raise RuntimeError(f"Inference server encountered an error (model_version={version})")`.
- **Why it resolves the finding**:
  - Previously, `ShmInferenceClient` unpacked shared memory outputs and returned `model_version` directly without checking if the server set the `-1` failure sentinel. As a result, upon server-side failures, uninitialized tensor memory was returned as valid policy and value predictions to MCTS.
  - Adding the negative version check ensures client callers receive an immediate, descriptive `RuntimeError` rather than propagating garbage data.
- **Verification evidence**:
  - `tests/test_wp_h07_infra.py::test_zc082_shm_client_raises_on_negative_version`: Verified that `ShmInferenceClient.evaluate_leaves()` raises `RuntimeError` when `model_version == -1`.
  - `tests/test_wp_h07_infra.py::test_zc082_direct_client_raises_on_negative_version`: Verified that `DirectInferenceClient.evaluate_leaves()` raises `RuntimeError` when server returns `model_version == -1`.
- **Risks**: None.

---

## ID: ZC-083
- **Locus**: `python/selfplay/inference_server.py:620-660`, `700-725`
- **Severity**: High | **Section**: INFRA
- **Changes**:
  - Redesigned batch building in `run_inference_server_process()`: tracked `unprocessed_slots` per pending request.
  - When a request's remaining slots exceed `max_batch_size` (or the current batch has remaining capacity), chunked the request into a sub-batch of size `min(len(unprocessed), remaining_capacity)`.
  - Only marked the request completed and signaled `worker_events[worker_id].set()` after all sub-batch chunks have been evaluated and written to shared memory.
- **Why it resolves the finding**:
  - Previously, `run_inference_server_process()` checked `if slots_handled + len(req_slots) <= batch_size:`. If `len(req_slots) > max_batch_size`, it was never $\le$ `batch_size`, so the entire request was repeatedly re-added to `remaining_slots`. The server evaluated `max_batch_size` slots on GPU, never marked the request completed, and looped infinitely.
  - Chunking requests larger than `max_batch_size` into sub-batches allows arbitrary request sizes up to worker slot capacity to be evaluated across successive batches and signaled upon completion without infinite spin loops.
- **Verification evidence**:
  - `tests/test_wp_h07_infra.py::test_zc083_request_larger_than_max_batch_size_chunked`: Configured server with `max_batch_size=64`, submitted a 128-position request, and verified that the server executed exactly two 64-size sub-batches (`[64, 64]`), completed evaluation, and successfully returned all 128 results to the client without looping.
- **Risks**: None.

---

## Test Verification Summary
- `tests/test_wp_h07_infra.py`: 5 passed in 5.25s (covering all 4 issues ZC-080, ZC-081, ZC-082, ZC-083).
- Regression suite:
  - `tests/test_inference_server.py`: 4 passed
  - `tests/test_selfplay_replay_remediation.py`: 13 passed
  - `tests/test_batched_selfplay.py`: 9 passed
  - `tests/test_worker.py`: 5 passed
  - `tests/test_wp_h07_infra.py`: 5 passed
  - Total: 36 passed in 48.41s.
