# Architecture

TurboServe is a small, single-device CPU inference prototype for studying greedy decoding, KV reuse, and request scheduling. The engine supports full-attention Qwen2 models on CPU. It uses the Hugging Face Qwen2 model implementation and a pinned Qwen2.5-0.5B-Instruct checkpoint. It is not a replacement for a production serving system.

```mermaid
flowchart LR
    A[Tokenized requests] --> B[Bounded FIFO queue]
    B --> C[Admission policy]
    C --> D[Prompt prefill]
    D --> E[Active batch and shared KV cache]
    E --> F[One-token greedy decode]
    F --> G{EOS or output budget?}
    G -- No --> E
    G -- Yes --> H[Complete request and reclaim row]
    H --> C
    F --> I[Token events]
```

## Decode paths

`baseline.decode` accepts one unpadded request. Without caching, each model call processes the complete growing prefix. With caching, the first call processes the prompt and each subsequent call processes one new token while retaining prior keys and values. Cache state is local to that invocation.

`baseline.reference_decode` uses Transformers generation with explicit plain greedy settings. Disabling checkpoint-specific generation defaults makes this a reference for the same decoding rule, rather than a comparison against sampling or repetition penalties.

## Scheduling and cache layout

`Engine` accepts token IDs with a request ID and output budget. `submit` queues work, `step` advances inference, and emitted events identify the request, selected token, completion status, and finish reason. `has_work` permits a synchronous driver loop. This is an in-process interface; there is no HTTP server or background worker implied by the API.

The continuous policy admits queued requests into free slots while other requests remain active. The fixed policy waits for the current cohort to complete before admitting the next cohort. Both use the same underlying model and decoding rule, so controlled experiments can isolate admission policy.

The engine stores request rows in a dense, padded Hugging Face `DynamicCache`. Attention masks distinguish real context from padding. Combining newly prefilled prompts with ongoing requests requires aligning their cached context lengths. Finished or cancelled rows are removed; surviving rows retain their state. Stationary batches reuse the shared cache across decode calls.

This is **not paged attention**: it does not implement a block allocator, custom attention kernel, or CPU/GPU cache swapping. Padding and cache packing can consume memory and time. On small CPU workloads these costs can outweigh batching benefits; throughput improvement must be measured rather than assumed.

## Bounds and cancellation

Batch size, waiting-queue size, and context length are explicit engine limits. Queue overflow is reported by `QueueFull`. `cancel(request_id)` supports removing work. Trace storage is bounded separately from the request queue. These controls are useful for a prototype but do not constitute production admission control, authentication, tenant isolation, or recovery.

## Verification boundaries

Offline tests construct tiny seeded models. The notebook additionally loads the pinned public checkpoint and compares cached, uncached, and reference token IDs, then compares continuous-batch outputs with independent cached decoding. Exact equality is checked on the exercised inputs and environment; different hardware or floating-point execution can affect near-tied greedy decisions.

The notebook's timing cell measures only single-request cache reuse. Scheduler performance requires equal workloads, arrival patterns, output budgets, warmups and repeat counts across policies. Report loading/tokenization exclusions, generated-token counts and raw observations with any throughput or latency claim.
