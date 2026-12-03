# TurboServe

A continuous-batching CPU inference server for bulk prompt workloads, using Qwen2.5-0.5B-Instruct. Requests can join a running batch, stream tokens, and release their cache state when they finish or are cancelled.

The implementation includes greedy serial decoding, cached decoding, fixed batches, continuous batches, a bounded request queue, a local streaming HTTP server, and reproducible measurements. The engine uses dense padded KV tensors. The website's block allocator is an educational simulation. Paged-attention kernels and prefix sharing are future work.

[Live demo & results](https://turboserve-site.vercel.app/) · [Watch the walkthrough](https://turboserve-site.vercel.app/media/bulk-workflow.mp4) · [Run in Colab](https://colab.research.google.com/github/adrenox20/TurboServe/blob/main/notebooks/turboserve.ipynb) · [Final report](docs/project-report.pdf)

[![CPU tests](https://github.com/adrenox20/TurboServe/actions/workflows/tests.yml/badge.svg)](https://github.com/adrenox20/TurboServe/actions/workflows/tests.yml)

**Stack:** Python · PyTorch · Hugging Face Transformers · HTTP/NDJSON · JavaScript

[Try the public playground preview](https://turboserve-site.vercel.app/playground/) — an interactive, scripted walkthrough of admission, decoding and cancellation. Real inference runs locally using the instructions below.

## Run a bulk prompt job

After [installing the dependencies](#install-and-check), start the server:

```sh
python server.py --threads 4 --port 8000
```

In a second terminal, submit the sample prompt file and verify the generated tokens:

```sh
python bulk_client.py examples/prompts.jsonl --output results/my-job.jsonl --concurrency 8
python benchmarks/verify_bulk.py results/my-job.jsonl
```

Each JSONL input row supplies a prompt, an output budget, and an optional scheduled arrival. Results retain every outcome, token IDs, streamed text, first-token/completion timings, and retry counts. The client bounds concurrency and handles HTTP 429 responses with limited retries. The verifier compares outputs with independent serial cached decoding. See [input format and timing definitions](docs/bulk-workloads.md).

**Next study, not yet run:** 200 seeded mixed-length prompts, ten repetitions, and steady, burst and saturated regimes against serial, fixed-batch and Transformers baselines. The predeclared primary criterion requires paired 95% intervals below zero for both total job time and p95 latency versus fixed batching in the saturated regime. The [fixed protocol](benchmarks/bulk-protocol.json) and [resumable runner](docs/bulk-workloads.md#prepare-now-run-only-when-resources-are-available) are ready; the results below are still the earlier 50-request experiment. No new speedup is claimed.

## Run the local playground

Install the dependencies below, then start the server:

```sh
python server.py --threads 4 --port 8000
```

Open **http://127.0.0.1:8000**. Submit a prompt or choose **Run 6 concurrent examples** to watch real Qwen outputs stream while requests share the decode batch. Cancel individual requests and observe queue occupancy, resident KV payload, and padding overhead return toward zero as work finishes.

The playground is a thin client over the inference engine, not a separate chatbot backend. It exposes greedy decoding, continuous admission, and cache lifetimes. Five generation connections can run from one page; extra cards wait in the browser so HTTP status and cancellation requests retain a connection. Server queue state is labelled separately from browser waiting. Timing shown on cards includes browser/HTTP overhead and is not benchmark evidence.

The public website contains the showcase and saved results. The playground runs locally with the model; it needs no API key or frontend build step.

## How it works

TurboServe runs several requests against one model. The scheduler controls when each prompt enters the batch, which cache rows belong to it, and when those rows can be released.

- **KV reuse:** prefill a prompt once, then process one new token per decode step.
- **Continuous batching:** admit waiting requests as slots become available while other requests keep decoding.
- **Request lifecycle:** bounded admission, streaming, cancellation, disconnect cleanup and cache-row reclamation.
- **Correctness checks:** 27 offline tests, an opt-in test against the pinned checkpoint, and token comparisons for every benchmark request.

The scheduling, cache coordination, serving layer and experiments are project code. Model architecture, pretrained weights and attention operations come from Qwen and Hugging Face/PyTorch; this project does not train a model or implement custom attention kernels.

## Code layout

```mermaid
flowchart LR
    A[HTTP clients] --> B[Validation and tokenization]
    B --> C[Bounded admission]
    C --> D[Single inference worker]
    D --> E[Prefill and shared cached decode]
    E --> F[Per-request NDJSON streams]
    F --> A
```

| Component | Responsibility |
| --- | --- |
| [baseline.py](baseline.py) | Cached, uncached and reference greedy decoding |
| [turboserve/engine.py](turboserve/engine.py) | Admission policies, batched cache state and token events |
| [server.py](server.py) | Local HTTP streaming, cancellation and observability |
| [bulk_client.py](bulk_client.py) | JSONL bulk jobs, bounded clients, retries and per-request timings |
| [benchmarks/bulk.py](benchmarks/bulk.py) | Predeclared workload, resumable runs and paired analysis |
| [playground/](playground/) | Browser client for real streams, queue state and KV memory |
| [benchmarks/credible.py](benchmarks/credible.py) | Seeded workloads, Transformers baseline and run-level confidence intervals |
| [tests/](tests/) | Offline correctness and lifecycle tests |
| [notebooks/turboserve.ipynb](notebooks/turboserve.ipynb) | Hosted CPU reproduction |
| [site/](site/) and [demo/](demo/) | Interactive results and recorded inference walkthrough |

Read the [architecture](docs/architecture.md) for cache layout and worker ownership, the [design decisions](docs/design-decisions.md) for trade-offs, or the [reproduction guide](docs/reproduction.md) for experiment details.

## Install and check

Python 3.12 is the validated local environment. Create an environment and install the pinned framework versions. For the tested Apple Silicon setup, use the [full runtime constraints](constraints/README.md). A fresh environment and separate source copy passed all 28 tests and a four-request real-model bulk/parity check; [evidence](docs/clean-install-validation.json) records the exact scope.

```sh
git clone https://github.com/adrenox20/TurboServe.git
cd TurboServe
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
export HF_HOME="$PWD/.cache/huggingface"
python baseline.py "What is a queue?" --tokens 8 --cache --check
```

First use downloads approximately 1 GB of weights. The checkpoint and tokenizer are pinned to revision `7ae557604adf67be50417f59c2c2f167def9a775`. The reference check compares token IDs from cached decoding, uncached decoding, and Transformers using matching plain greedy settings. The tests use tiny seeded models and run offline after installation.

## Stream requests

```sh
python server.py --threads 4 --port 8000
# Optional experiment: add --prefill-chunk-size 64
```

In another terminal, submit a request.

```sh
curl -N http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain a queue in one sentence.","max_new_tokens":32}'
```

The server emits newline-delimited JSON. Token events include a request ID, token ID, cumulative decoded text, and completion state; terminal error events can omit token fields. The response header `X-Request-ID` identifies the stream. Run multiple clients to exercise shared decode batches.

| Endpoint | Behavior |
| --- | --- |
| `GET /` | Local inference playground |
| `GET /status` | Step-boundary request states, capacity, model configuration and cache metrics |
| `GET /health` | Readiness |
| `POST /generate` | Stream a prompt with 1–64 output tokens |
| `DELETE /requests/{id}` | Cancel an active or queued request |
| `GET /metrics` | Request counters, current occupancy and KV payload |
| `GET /events` | Bounded scheduler event trace |

The local server binds to `127.0.0.1`, with four active slots, sixteen queued slots, and a 512-token prompt cap. Invalid inputs return 400 and capacity overflow returns 429. A single worker owns the engine and processes admissions and cancellation between model steps. Client buffers are bounded by the output cap. The server is intended for local experiments.

## Measured results

Continuous batching had the highest median throughput in both arrival patterns, but the confidence intervals overlap. These results support a comparison on this workload, not a general claim of faster inference.

The experiment uses **50 seeded requests, nine repetitions per policy and arrival pattern, and two arrival patterns**. Ten repetitions were planned; nine were completed. Prompt lengths and output budgets vary; seed 2026 fixes the workload. The comparison includes Transformers' own cached batched `generate`, alongside TurboServe cached serial, fixed and continuous batching. All **3,600 measured request outputs matched independent cached decoding**.

Cells show **median [95% bootstrap confidence interval]** across nine repetitions. Latency columns summarize the p50/p95 request latency within each run. Intervals resample whole runs (10,000 fixed-seed resamples), not individual requests.

### Steady arrivals: one request every 250 ms

| Policy | Output tokens/s | p50 completion (s) | p95 completion (s) |
| --- | ---: | ---: | ---: |
| Cached serial | 12.94 [10.97, 16.93] | 12.42 [9.42, 14.89] | 25.64 [17.01, 32.90] |
| Fixed batch | 16.37 [14.92, 17.89] | 12.82 [9.39, 14.43] | 18.53 [15.57, 21.49] |
| Continuous batch | 18.56 [13.61, 22.01] | 8.21 [7.13, 10.98] | 15.16 [10.87, 24.45] |
| Transformers generate | 15.77 [14.17, 16.65] | 11.13 [9.78, 16.03] | 19.29 [17.84, 22.79] |

### Burst: all 50 requests at once

| Policy | Output tokens/s | p50 completion (s) | p95 completion (s) |
| --- | ---: | ---: | ---: |
| Cached serial | 14.38 [12.39, 16.64] | 17.51 [15.41, 20.43] | 33.86 [29.25, 37.34] |
| Fixed batch | 16.06 [12.44, 19.77] | 17.38 [14.37, 25.12] | 30.02 [24.26, 39.20] |
| Continuous batch | 19.27 [14.72, 22.52] | 15.48 [12.87, 19.19] | 24.97 [21.61, 33.54] |
| Transformers generate | 14.47 [11.05, 15.44] | 18.42 [16.05, 27.55] | 33.28 [30.60, 44.14] |

CPU float32, four Torch threads, pinned Qwen2.5-0.5B-Instruct; batch cap four (serial cap one). Model loading, tokenization and per-policy warmup are excluded. Completion and TTFT start at scheduled arrival, including submission delay to the next scheduler/cohort boundary. No EOS stopping is used, so every policy emits the same requested token counts.

The Transformers baseline uses FIFO cohorts and computes to the largest output budget in each cohort. Shorter rows are sliced at their requested budget, while excess computation stays in makespan. Token timestamps come from its streamer callback. This is an in-process comparison, not an HTTP server benchmark.

These are repeated measurements on a **shared desktop**, not isolated hardware trials. Core count, load averages and process counts are saved before and after each run; other applications were not controlled. The 72 measured runs span two sessions, with separate unmeasured warmups. The [reproduction guide](docs/reproduction.md#resume-without-repeating-completed-measurements) explains how completed runs were preserved. Run-level confidence intervals do not control for session effects or remove the shared-machine limitation. No vLLM or GPU comparison was performed.

[Workload and environment](site/data/experiments/expanded/manifest.json) · [Summary and intervals](site/data/experiments/expanded/summary.json) · [Raw runs](site/data/experiments/expanded/runs.jsonl) · [All request records](site/data/experiments/expanded/requests.jsonl)

The [earlier six-request pilot](site/data/benchmark.json) is retained for historical comparison and appears in the original video. It is not pooled with this experiment.

## Before and after: chunked prefill

Instrumentation found `_merge` and row `select` took **0.45% of total step time** in a separate 16-request diagnostic. That did not justify preallocated cache buffers as the first change. Instead, an opt-in chunked-prefill path caps prompt processing per step while existing requests decode.

The paired experiment introduces a 480-token prompt after the first token of three resident requests, with ten alternating-order pairs after one warmup pair. Output parity is checked in both modes. Values are median [95% bootstrap CI].

| Metric | Full prefill | 64-token chunks |
| --- | ---: | ---: |
| Resident p95 remaining completion (s) | 3.76 [3.57, 4.50] | 5.44 [4.44, 6.95] |
| Resident p95 token gap (ms) | 212.58 [139.90, 381.85] | 405.46 [277.11, 702.46] |
| Maximum resident token gap (ms) | 751.47 [659.69, 805.98] | 575.02 [377.66, 918.61] |
| Total remaining makespan (s) | 3.79 [3.60, 4.55] | 5.50 [4.47, 7.11] |

**Chunked prefill made completion slower on this workload.** It reduced the median maximum token gap, but increased p95 token gaps and remaining completion time. The maximum-gap intervals overlap. Extra forward calls and serialized prefill add overhead; chunking remains **disabled by default**. The paired completion-difference interval is included in the raw evidence. Completion here means remaining time from the long prompt's arrival, not end-to-end latency from the residents' original submission.

[Cache profile](site/data/experiments/cache-profile.json) · [Paired measurements](site/data/experiments/chunked-prefill.json) · [Design decisions](docs/design-decisions.md)

## HTTP load test

Fifty concurrent client loops offered load for **180 seconds** against the pinned real checkpoint. Clients backed off 100 ms after 429, and selected clients deliberately disconnected. The load harness disables EOS stopping and fixes 16-token budgets; the normal server honors model EOS. The listener and handlers are the same as `server.py`.

- **357 accepted streams:** 326 completed and 31 cancelled after deliberate disconnects.
- **51,056 HTTP 429 responses**, exactly matching the server rejection counter; no unexpected client errors or failed model requests.
- Sampled peaks: **4 active, 16 queued, 20 streams**.
- After draining: **zero active requests, queued requests, streams and resident KV bytes**.

The rejection rate is workload-dependent, not a fixed percentage implied by queue size. This is an overload/reclamation check, not a claim that 50 clients receive low-latency service. Injected forward failures and retry behavior are covered separately by unit tests.

[Load-test summary](site/data/experiments/http-stress.json) · [Raw client observations (gzip)](site/data/experiments/http-stress-observations.jsonl.gz)

## Reproduce the experiments

```sh
python benchmarks/credible.py --requests 50 --repeats 10 --seed 2026 --output results/expanded
python benchmarks/profile_cache.py
python benchmarks/chunked.py
python benchmarks/stress.py --clients 50 --seconds 180
```

Run inference experiments sequentially. New outputs go under `results/`; the site displays the separately checked-in release artifacts under `site/data/experiments/`. See the [reproduction guide](docs/reproduction.md) for methodology, output files and limitations.

## Recorded walkthroughs

The [bulk workflow video](https://turboserve-site.vercel.app/media/bulk-workflow.mp4) shows the file-based client, real saved outputs, independent verification and local playground workflow. It is a 36-second explanatory replay of the clean-install check, not a screen capture or a timing visualization. [Source recording](demo/bulk-recording.json).

The [earlier scheduler video](https://turboserve-site.vercel.app/media/turboserve-demo.mp4) retains the pilot results and cancellation trace.

## Reproduce the demo

```sh
python demo/record.py
python -m pip install -r demo/requirements.txt
python demo/render.py
```

To render the bulk walkthrough from its checked-in real-output recording, run `python demo/render_bulk.py` after installing the demo requirements.

The renderer also needs FFmpeg on the executable search path. The video replays actual model outputs and scheduler events with slowed playback and captions. Its displayed elapsed times come from the recording. The end card reads the published benchmark JSON.

## Engineering checks

```sh
python -m pip install -r requirements-dev.txt
ruff check turboserve
ruff format --check turboserve
mypy turboserve
TURBOSERVE_REAL_MODEL=1 python -m unittest discover -s tests -v
```

CI runs linting, formatting, strict type checking and offline tests. A manual workflow dispatch enables the separate real-model parity job. The checkpoint test downloads about 1 GB on first use; it is skipped unless the environment flag is set.

## Current validation

The suite includes 27 offline tests and one opt-in real-checkpoint test, covering token parity, mixed-length batches, late arrivals, EOS, cache compaction, queue limits, cancellation, failed-forward retry, disconnects and shutdown. The load test above checks these request lifetimes under sustained overload.

A fresh Colab CPU runtime completed all six code cells on 3 December 2026 at commit `19d4be4`, using Python 3.13.18. The run passed 17 tests (one opt-in test skipped), two cached/uncached/reference comparisons, and three continuous-request comparisons. No manual setup repair was needed. That execution record predates the playground and its additional status test; it is retained as historical notebook validation. [Execution evidence](docs/colab-validation.json) · [Validation summary](docs/validation.json)

## Known limits

- **Padded KV cache:** active requests share dense padded tensors. Unequal context lengths waste cache space, and admitting or removing rows can require packing and copying. There is no paged attention, prefix sharing, or cache swapping.
- **Single inference worker:** one background worker owns and advances the engine. HTTP handlers can run concurrently, and PyTorch uses CPU computation threads, but model steps are serialized through that worker. Admissions and cancellations wait for a model-step boundary; long prefills can delay active requests.
- **512-token prompt cap:** the HTTP API rejects prompts exceeding 512 tokens **after the chat template is applied**, including template tokens. Output is limited to 1–64 tokens per request; the server configures a 576-token engine context limit. These are server limits, not the checkpoint's maximum context length.
- **Local CPU prototype:** the engine supports CPU full-attention Qwen2 models. The server binds to localhost and has no authentication or production isolation. The public website shows saved results and simulations, not a hosted inference service.
- **Limited performance evidence:** the expanded scheduler experiment covers one seeded workload and one shared CPU environment. Confidence intervals resample repetitions on that machine, not independent machines. No GPU or vLLM comparison was performed; the observed timing ranges are wide.

## License and research

Project code is MIT licensed. Model weights have their own terms in the [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).

The design studies [Orca's iteration-level scheduling](https://www.usenix.org/conference/osdi22/presentation/yu), [vLLM's PagedAttention](https://arxiv.org/abs/2309.06180), and [Sarathi-Serve's prefill/decode trade-offs](https://www.usenix.org/conference/osdi24/presentation/agrawal). Their published performance numbers belong to their respective experiments.
