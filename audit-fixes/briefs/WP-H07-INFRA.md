# Brief for WP-H07-INFRA

### ZC-080 — Client timeout desynchronizes shared memory request/response sequence
- **Severity** High | **Confidence** CONFIRMED | **Section** INFRA
- **Locus** `python/selfplay/ipc.py:120-135`
- **Invariant** IPC request-response protocols over shared memory must maintain strict transaction alignment.
- **Reproduction** In `ShmInferenceClient`, send an inference request with `timeout=0.01s` while the GPU is under heavy load. The client times out and returns. The inference server eventually processes the request and writes the result into the client's shared memory slot. When the client sends its next request, it immediately reads the stale result from the previous request.
- **Why tests miss it** Tests run with small loads where inference responses arrive in <2ms.
- **Fix** Tag every request and response slot with a monotonically increasing `request_id` and discard mismatched responses.
- **Merged from** INFRA-02

---

### ZC-081 — CUDA OOM failure sentinel `-1` set only for current batch, not pending workers
- **Severity** High | **Confidence** CONFIRMED | **Section** INFRA
- **Locus** `python/selfplay/inference_server.py:460-475`
- **Invariant** Server-side CUDA exceptions must notify all waiting clients to prevent client hangs.
- **Reproduction** Trigger a CUDA OOM in `InferenceServer.predict_batch()`. The exception handler catches the OOM and sets the failure sentinel `-1` on the current batch's responses. However, requests that arrived in the queue while the failing batch was executing remain unnotified, leaving those worker threads hung indefinitely.
- **Why tests miss it** Tests do not simulate CUDA OOM exceptions under high queue depth.
- **Fix** In the OOM handler, drain the entire pending queue and signal error sentinels to all queued requests.
- **Merged from** INFRA-03

---

### ZC-082 — `ShmInferenceClient` ignores negative model version sentinel
- **Severity** High | **Confidence** CONFIRMED | **Section** INFRA
- **Locus** `python/selfplay/client.py:85-95`
- **Invariant** IPC clients must check server response error sentinels and raise appropriate exceptions.
- **Reproduction** The inference server signals an execution error by writing `model_version = -1` in the IPC response header. In `client.py:88`, `ShmInferenceClient` reads `model_version` without checking if it is negative, unpacks the uninitialized output tensor, and returns garbage predictions to MCTS.
- **Why tests miss it** Tests only test successful response paths.
- **Fix** Add `if response.model_version < 0: raise RuntimeError("Inference server encountered an error")`.
- **Merged from** INFRA-04

---

### ZC-083 — Worker request > max_batch_size causes infinite GPU spin loop
- **Severity** High | **Confidence** CONFIRMED | **Section** INFRA
- **Locus** `python/selfplay/inference_server.py:520-532`
- **Invariant** Requests exceeding server batch capacity must be rejected or partitioned, not looped indefinitely.
- **Reproduction** Submit a request with 128 positions to an inference server configured with `max_batch_size = 64`. In the dispatcher loop, line 524 checks `if req.size <= remaining_capacity:`. Because `128 > 64`, the request is never added to the batch and remains at the head of the queue, causing the GPU dispatcher to spin in an infinite loop without processing any requests.
- **Why tests miss it** Worker requests are generated with sizes equal to worker concurrency ($\le 24$).
- **Fix** Chunk requests larger than `max_batch_size` into multiple smaller sub-batches.
- **Merged from** INFRA-05

---
