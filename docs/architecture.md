# Architecture

TurboServe is a small, single-device CPU inference prototype for studying greedy decoding, KV reuse, and request scheduling. The engine supports full-attention Qwen2 models on CPU. It uses the Hugging Face Qwen2 model implementation and a pinned Qwen2.5-0.5B-Instruct checkpoint. It is not a replacement for a production serving system.

```mermaid
flowchart LR
    HTTP[Local HTTP clients] --> S[server.py threaded HTTP handlers]
    S --> W[Service command queue and single inference worker]
    W --> A[Tokenized requests]
    A --> B[Bounded FIFO queue]
    B --> C[Admission policy]
    C --> D[Prompt prefill]
    D --> E[Active batch and shared KV cache]
    E --> F[One-token greedy decode]
    F --> G{EOS or output budget?}
    G -- No --> E
    G -- Yes --> H[Complete request and reclaim row]
    H --> C
    F --> I[Token events]
    I --> O[Bounded per-request stream buffers]
    O --> S
```

## Decode paths

`baseline.decode` accepts one unpadded request. Without caching, each model call processes the complete growing prefix. With caching, the first call processes the prompt and each subsequent call processes one new token while retaining prior keys and values. Cache state is local to that invocation.

`baseline.reference_decode` uses Transformers generation with explicit plain greedy settings. Disabling checkpoint-specific generation defaults makes this a reference for the same decoding rule, rather than a comparison against sampling or repetition penalties.

## Scheduling and cache layout

`Engine` accepts token IDs with a request ID and output budget. `submit` queues work, `step` advances inference, and emitted events identify the request, selected token, completion status, and finish reason. `has_work` permits a synchronous driver loop. The engine API is synchronous and in-process. The separate `server.py` serving layer provides HTTP handlers and a background worker that drives this API.

The continuous policy admits queued requests into free slots while other requests remain active. The fixed policy waits for the current cohort to complete before admitting the next cohort. Both use the same underlying model and decoding rule, so controlled experiments can isolate admission policy.

The engine stores request rows in a dense, padded Hugging Face `DynamicCache`. Attention masks distinguish real context from padding. Combining newly prefilled prompts with ongoing requests requires aligning their cached context lengths. Finished or cancelled rows are removed; surviving rows retain their state. Stationary batches reuse the shared cache across decode calls.

This is **not paged attention**: it does not implement a block allocator, custom attention kernel, or CPU/GPU cache swapping. Padding and cache packing can consume memory and time. On small CPU workloads these costs can outweigh batching benefits; throughput improvement must be measured rather than assumed.

## Optional chunked prefill

With `prefill_chunk_size=N`, the engine reserves one active slot for a pending prompt and processes at most N of its tokens per step. Existing requests decode before that chunk. The pending request emits no output until its full prompt is cached, then joins the shared decode batch. Partial cache state is included in metrics, is cancellable, and is committed transactionally with the rest of each step.

Only one prompt is prefilled at a time in this mode. Extra forwards and reduced prefill batching can worsen completion latency even when the largest token stall shrinks. Chunking defaults to off. The [design decisions](design-decisions.md) and [paired experiment](../site/data/experiments/chunked-prefill.json) record this trade-off.

## HTTP serving layer

`server.py` uses `ThreadingHTTPServer`, bound to `127.0.0.1`, for concurrent client connections, via `LocalHTTPServer` with a 128-connection listen backlog. This transport backlog is distinct from the bounded engine queue. Its `Service` tokenizes chat-formatted prompts, reserves bounded capacity, and sends engine operations to a single background worker. That worker owns engine state, handles submitted commands between model steps, and forwards token events to bounded per-request buffers. HTTP handlers stream these events as newline-delimited JSON. PyTorch's `--threads` setting controls CPU computation threads; it does not create additional inference workers.

`POST /generate` accepts a prompt and an output budget of 1–64 tokens. Prompts longer than 512 tokens after chat formatting are rejected. The default engine permits four active and sixteen queued requests, with a 576-token context limit. Invalid input returns 400; capacity overflow returns 429. `DELETE /requests/{id}` requests cancellation. Disconnects release request state; shutdown signals streams and drains engine state. Cancellation cannot interrupt a model forward already in progress.

`GET /health` reports readiness, `GET /metrics` reports counters and occupancy, and `GET /events` exposes a bounded scheduler trace. The server is for local experiments and does not provide authentication or a public inference deployment. The static website runs independently and displays recorded measurements and illustrative simulations.

## Bounds and cancellation

Batch size, waiting-queue size, and context length are explicit engine limits. Queue overflow is reported by `QueueFull`. `cancel(request_id)` supports removing work. Trace storage is bounded separately from the request queue. These controls are useful for a prototype but do not constitute production admission control, authentication, tenant isolation, or recovery.

## Verification boundaries

Offline tests construct tiny seeded models. The notebook additionally loads the pinned public checkpoint and compares cached, uncached, and reference token IDs, then compares continuous-batch outputs with independent cached decoding. Exact equality is checked on the exercised inputs and environment; different hardware or floating-point execution can affect near-tied greedy decisions.

The notebook's timing cell measures only single-request cache reuse. Scheduler performance requires equal workloads, arrival patterns, output budgets, warmups and repeat counts across policies. Report loading/tokenization exclusions, generated-token counts and raw observations with any throughput or latency claim.

## Local playground

`GET /` serves the bundled HTML/CSS/JavaScript client from an explicit asset allowlist. The browser uses the same `/generate` NDJSON stream and cancellation endpoint as other clients. `/status` captures metrics and request metadata together on the owning worker, without exposing prompts or outputs. States are sampled between forwards; full prefill may finish between observations. The optional chunked-prefill path can expose a pending `prefilling` state.

The client limits generation connections to five, leaving room for status and cancellation on HTTP/1. Additional cards wait locally and are labelled separately from engine-queued requests. Card history is capped at 40 and can be cleared. Generated text is inserted as text, never HTML. KV bytes represent resident tensor payload, not process RSS or model weights.

## Bulk jobs

`bulk_client.py` reads JSONL prompts and calls the same streaming HTTP API through a bounded thread pool. Each request retains its input ID, server ID, output tokens, retry count and timing. Failed requests remain visible in the output, and the process exits nonzero if any request is unsuccessful. `benchmarks/verify_bulk.py` compares completed results with independent cached decoding outside the timed client interval.

The planned scheduler study in `benchmarks/bulk.py` is separate: it measures serial, fixed, continuous and Transformers policies in-process on one predeclared workload, with identical output budgets and EOS disabled. HTTP timings must not be mixed with that dataset. See [bulk workflows and protocol](bulk-workloads.md).
