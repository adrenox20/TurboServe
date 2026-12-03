# Bulk prompt workloads

TurboServe has three layers: the inference engine, a file-based HTTP client for bulk jobs, and a small browser playground for inspecting request lifetimes. The client is useful without opening the playground.

## Run a job

Start the server using the README setup. In a second terminal:

```sh
python bulk_client.py examples/prompts.jsonl --output results/my-job.jsonl --concurrency 8
python benchmarks/verify_bulk.py results/my-job.jsonl
```

Input is one JSON object per line:

```json
{"id":"request-1","prompt":"Explain a queue.","max_new_tokens":24,"arrival_seconds":0}
```

`id` is optional (defaults to the input line number). Explicit IDs must be unique strings. `max_new_tokens` defaults to 32 and must be 1–64. `arrival_seconds` defaults to zero and schedules arrival relative to job start. Prompts must also fit the server's 512-token chat-formatted limit. Use synthetic or suitable local data: output files retain the original prompts and generated text.

The client writes one record per request as it finishes, including failures and rejected requests. Records contain client and server IDs, token IDs, output text, attempts, HTTP 429 count, finish reason, time to first token, and completion latency. File order is completion order; join by `id`. A sibling `.summary.json` reports total job time, completed-output throughput and p50/p95 latency for completed requests. The client exits nonzero if any request is unsuccessful. Existing result files are never overwritten.

At most `--concurrency` HTTP requests run at once. Latencies start at scheduled arrival, including time waiting for a client thread and capacity-rejection backoff. A scheduled arrival is not a promise that the server receives the request at that instant. Ordinary server jobs honor EOS; the output budget is a maximum.

Capacity rejections are retried at most `--max-retries` times (default 10), with `--retry-delay` seconds between attempts (default 0.25). Every rejection remains in the record. Other HTTP errors and broken streams are reported rather than silently rerun. `--timeout` is the socket-operation timeout, not an overall job deadline. Interrupted runs may contain partial results; keep that file and use a new output path for another run.

The separate verifier loads the pinned checkpoint, decodes every prompt independently with caching and the same EOS policy, and compares exact token IDs. It writes `.parity.json` and fails on mismatches or unsuccessful requests. Verification is outside the client timing interval. The source, revision and environment still matter: exact greedy output can change across hardware near tied logits.

## Predeclared scheduler study — not run

The machine-readable protocol is [bulk-protocol.json](../benchmarks/bulk-protocol.json). It defines a future study, not new performance evidence. The existing 50-request, nine-repetition experiment remains published separately.

- **Workload:** 200 prompts generated with seed 20261203. Context repetition counts 0, 2, 8, 24 and 44 are sampled with weights 30%, 30%, 25%, 10% and 5%. Output budgets 8, 16, 32 and 64 are equally likely and independent of prompt length. The generated token IDs are saved; every policy and regime uses exactly those jobs. The long-prompt category has expected frequency 5%, not a guaranteed count.
- **Model:** pinned Qwen2.5-0.5B-Instruct, CPU float32, four Torch threads. Serial uses one slot; fixed, continuous and Transformers use up to four.
- **Steady:** one scheduled arrival per second.
- **Bursts:** 20 arrivals together every five seconds.
- **Saturated:** all prompts available at time zero, with at most 32 outstanding requests submitted to the scheduler at once. Completion releases an outstanding slot. Latency includes waiting outside that window, so a later-admitted request does not get an artificially shorter clock.
- **Repetitions:** ten per policy/regime, 120 runs total. Regime and policy orders rotate. Unmeasured reference generation and per-policy warmup precede measurement; warmup repeats on each resumed session.
- **Metrics:** total job time, output tokens/s, p50/p95 completion, p95 first-token latency and sampled peak KV payload. Bootstrap resamples whole repetitions 10,000 times. Paired differences match continuous and each baseline by repetition within a regime.
- **Primary criterion:** in the saturated regime, both total job time and p95 latency must have a continuous-minus-fixed median-difference 95% interval entirely below zero. Every run must pass parity and all 120 runs must be present before reporting success. Other comparisons are secondary. A failed criterion is reported as failed, not replaced with a better-looking regime.

This scheduler comparison is **in-process**, so the Transformers baseline and engine policies share a timing boundary. It is separate from the HTTP client's operational timings: model loading, tokenization, reference generation and warmup are excluded. All policies disable EOS in the controlled study to fix output work. Transformers cohorts compute to their largest output budget; extra work counts in job time even though shorter rows retain only their requested tokens. No external-engine comparison is included.

Memory has a specific measurement boundary: engine KV payload is sampled after scheduler steps; Transformers KV payload is sampled after model forwards. Neither captures all temporary allocations or process memory. Treat peak values as sampled payload observations, not a universal memory-efficiency ranking. Padding is part of resident payload.

## Prepare now; run only when resources are available

Preparation downloads/loads only the tokenizer and writes the workload. It does not load model weights or execute inference:

```sh
python benchmarks/bulk.py prepare --output results/bulk-study
```

This saves the fixed protocol, jobs, prompt files for each arrival schedule, machine state, and source hashes. HTTP concurrency is set separately when using those prompt files with the client; it does not reproduce the in-process scheduler study automatically.

The following commands are intentionally **not part of the quick start**. They perform the expensive study:

```sh
python benchmarks/bulk.py run --output results/bulk-study --max-runs 4
python benchmarks/bulk.py run --output results/bulk-study
python benchmarks/bulk.py summarize --output results/bulk-study
```

Each accepted run stores all request tokens and timings in one atomically written file. Existing files are checked against the manifest and independent reference before resuming. Completed combinations are skipped, and incomplete summaries cannot claim success. A directory lock prevents concurrent writers; after a hard process kill, remove `.running` only after confirming that no study process remains. A source or protocol change requires a new study directory. Keep all failed regimes, interrupted sessions and raw records; do not pool this dataset with the earlier experiment.

The shared desktop remains a limitation. Per-run load, core and process counts help describe conditions but do not make repeats independent hardware trials. The earlier chunked-prefill regression remains published; no new optimization or speedup is claimed by adding this workflow.
