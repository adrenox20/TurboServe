# Design decisions

## Left-padding and a shared dense cache

Every active request's valid KV positions end at the same physical column. Left-padding lets the decoder select the last logit consistently across unequal prompt lengths. Attention masks hide padding; position IDs follow each request's unpadded history, so rotary positions remain correct after a new request joins. Admission aligns independently prefilled cache rows, and cancellation compacts surviving rows. Tests compare mixed-length and late-arrival outputs with independent decoding.

The cost is unused padded space and tensor copies when membership changes. The cache is not paged: there is no block table or attention kernel that can consume noncontiguous blocks. Adding an allocator alone would not provide PagedAttention. Using the standard Qwen2 attention implementation keeps the experiment small and makes correctness checks practical.

## Profile before changing allocation

The initial real-checkpoint diagnostic measured `_merge` and `_Batch.select` wall time, including no-op calls, as a fraction of total step time. In 16 heterogeneous requests with four active slots, they consumed 0.45% of step time (about 49 ms of 10.83 s). This is one diagnostic run, not a general bound. It does not include DynamicCache's internal per-token concatenation, temporary peak memory, or workloads with much larger contexts.

That result did not justify preallocated KV storage as the first optimization. It would complicate cache indexing, cancellation and rollback while targeting a small measured fraction. The experiment therefore investigates chunked prefill instead. This measures the two explicit cache transformations, not all cache allocation overhead. The original diagnostic is retained in `site/data/experiments/cache-profile.json`; it predates machine-state telemetry and is labelled accordingly.

## Optional chunked prefill

`prefill_chunk_size` caps the prompt tokens processed in one step. One pending prefill occupies an active slot. Each step first decodes existing rows, then advances that pending prompt; its first output token is emitted only after the prompt is complete. Partial prompt KV state is included in cache statistics and can be cancelled. Chunking defaults to off.

The implementation handles one pending prefill at a time. This simplifies transactional retry and bounds per-step prompt work, but sacrifices batched prefill and increases forward-call overhead. A lower maximum token gap does not necessarily mean better p95 completion latency or higher throughput. The paired experiment measures resident completion, p95 and maximum inter-token gaps, and total makespan. Completion got slower with 64-token chunks, so the default remains full prefill.

An exploratory 32-token single-resident trial showed forward-call overhead, but its final export failed during machine-state collection. The reported experiment instead uses 64-token chunks and three residents with a fresh warmup and ten paired repetitions. It is not a preregistered chunk-size search or evidence that 64 is optimal.

## One owner and transactional steps

A single inference worker owns queue and cache mutations. HTTP handlers communicate through commands and stream buffers. PyTorch CPU threads parallelize computation inside a forward pass, not ownership of the scheduler. Commands run between steps; cancellation does not interrupt a forward pass.

A step constructs its next state before releasing queued requests or replacing active state. Shallow DynamicCache wrappers isolate layer-reference mutations while preserving previous tensors if a later forward fails. Partial-prefill progress is committed only after all forwards in the step succeed. Tests exercise failed forwards and retry, including partial prompts.

## Benchmark comparability

The expanded experiment uses a fixed seeded workload, steady and burst arrivals, rotating policy order, per-policy warmup and repeated runs on the same model and CPU. The external baseline uses Transformers' own cached `generate` with fixed FIFO cohorts of up to four. It computes each cohort to its largest output budget; shorter outputs are sliced and only requested tokens count toward throughput. Extra computation still counts in elapsed time. Streamer callbacks timestamp generated tokens, including the requested completion point for shorter rows.

Confidence intervals resample whole repetitions, not individual requests. Repeated measurements on one shared desktop do not establish hardware-independent performance. Machine load, logical core count and process count are recorded; application names and command lines are not published. Queue-size limits do not imply a universal 429 rate: arrival rate, service time and client backoff also determine rejection frequency.

## At ten times the offered load

First measure queue residence, service time, token gaps and rejection rate under a realistic arrival process. Keep admission bounded rather than increasing the queue to hide overload. Add request deadlines and a token-based admission budget, then tune chunk size and batching against latency targets. Investigate reusable buffers only if profiles show material allocation/copy cost or memory pressure.

For a public deployment, add authentication, per-client quotas, structured error reporting and isolated worker processes before exposing the server. Route requests across workers or use an established GPU engine when the workload requires it. Paged attention, prefix reuse and speculative decoding would require separate correctness and performance studies; they are not implied by the current implementation.
