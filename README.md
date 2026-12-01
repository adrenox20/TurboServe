# TurboServe

A CPU inference engine for Qwen2.5-0.5B-Instruct, built to study KV caching and request scheduling. Requests can join a running batch, stream tokens, and release their cache state when they finish or are cancelled.

The implementation includes greedy serial decoding, cached decoding, fixed batches, continuous batches, a bounded request queue, a local streaming HTTP server, and reproducible measurements. The engine uses dense padded KV tensors. The website's block allocator is an educational simulation. Paged-attention kernels and prefix sharing are future work.

## Explore the project

- [Live website](https://turboserve-site.vercel.app/) with measured results and scheduler controls · [website source](site/).
- [Colab notebook](notebooks/turboserve.ipynb) · [Open in Colab](https://colab.research.google.com/github/adrenox20/TurboServe/blob/main/notebooks/turboserve.ipynb).
- [Demo video](site/media/turboserve-demo.mp4) and [recorded inference events](demo/recording.json).
- [Architecture](docs/architecture.md), [reproduction guide](docs/reproduction.md), and [final project report](docs/project-report.pdf).

## Install and check

Python 3.12 is the validated local environment. Create an environment and install the pinned framework versions.

```sh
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
```

In another terminal, submit a request.

```sh
curl -N http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain a queue in one sentence.","max_new_tokens":32}'
```

The server emits newline-delimited JSON. Each event includes a request ID, token ID, cumulative decoded text, and completion state. The response header `X-Request-ID` identifies the stream. Run multiple clients to exercise shared decode batches.

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Readiness |
| `POST /generate` | Stream a prompt with 1–64 output tokens |
| `DELETE /requests/{id}` | Cancel an active or queued request |
| `GET /metrics` | Request counters, current occupancy and KV payload |
| `GET /events` | Bounded scheduler event trace |

The local server binds to `127.0.0.1`, with four active slots, sixteen queued slots, and a 512-token prompt cap. Invalid inputs return 400 and capacity overflow returns 429. A single worker owns the engine and processes admissions and cancellation between model steps. Client buffers are bounded by the output cap. The server is intended for local experiments.

## Run the measured comparison

```sh
python benchmarks/run.py --threads 4 --repeats 3 --output site/data
python -m http.server 8080 --directory site
```

Open `http://localhost:8080` to view the scheduler and results. The script uses six staggered requests and rotates serial, fixed and continuous execution order. Each policy emits the same fixed output counts, with EOS disabled for this experiment. The script checks every output against independent serial decoding before saving measurements.

| Policy | Median output tokens/s | Observed range over 3 runs |
| --- | ---: | ---: |
| Cached serial | 12.89 | 7.89–20.54 |
| Fixed batch | 22.68 | 8.56–23.66 |
| Continuous batch | 26.64 | 14.76–28.45 |

These are measurements from a local Apple Silicon CPU, float32, four Torch threads, six requests per run, and three repetitions. The wide ranges show substantial run variability. They describe this small workload. A vLLM comparison has not been run.

[Full environment and timings](site/data/benchmark.json) · [Per-request records](site/data/requests.jsonl) · [Scheduler traces](site/data/traces.json)

TTFT and completion latency start at the scheduled arrival time, including delay until the next engine boundary. The measured interval excludes downloads and model loading. A single-row cached warmup precedes the experiment. First encounters with batched shapes can still affect timings. KV statistics measure resident key/value tensor payload between steps and exclude temporary merges. Process RSS is a high-water mark for the entire benchmark process.

## Reproduce the demo

```sh
python demo/record.py
python -m pip install -r demo/requirements.txt
python demo/render.py
```

The renderer also needs FFmpeg on the executable search path. The video replays actual model outputs and scheduler events with slowed playback and captions. Its displayed elapsed times come from the recording. The end card reads the published benchmark JSON.

## Current validation

The local test suite covers baseline parity, mixed-length batching, late arrivals, cache compaction, EOS, queue limits, cancellation, retry after failed forwards, HTTP stream isolation, disconnect cleanup and shutdown. The scheduler benchmark passed all 54 request-output comparisons. The 15-test suite passed on 30 November 2026. A real-model HTTP smoke check also completed two concurrent eight-token streams and returned to zero active requests, queued requests, streams and resident KV bytes.

Colab CPU checks passed on Python 3.13.18: 15 tests, two prompts with three-way token equality, and three continuous requests matching independent cached decoding. The hosted run required removing incompatible preinstalled vision/audio packages; the notebook setup now includes this fix. A second fresh Run all of the final setup edit has not been performed. See [retained verification outputs](docs/colab-validation.json). The website is static and offers a simulation plus saved measurements. Live inference runs on the local Python server.

## Known limits

- **Padded KV cache:** active requests share dense padded tensors. Unequal context lengths waste cache space, and admitting or removing rows can require packing and copying. There is no paged attention, prefix sharing, or cache swapping.
- **Single inference worker:** one background worker owns and advances the engine. HTTP handlers can run concurrently, and PyTorch uses CPU computation threads, but model steps are serialized through that worker. Admissions and cancellations wait for a model-step boundary; long prefills can delay active requests.
- **512-token prompt cap:** the HTTP API rejects prompts exceeding 512 tokens **after the chat template is applied**, including template tokens. Output is limited to 1–64 tokens per request; the server configures a 576-token engine context limit. These are server limits, not the checkpoint's maximum context length.
- **Local CPU prototype:** the engine supports CPU full-attention Qwen2 models. The server binds to localhost and has no authentication or production isolation. The public website shows saved results and simulations, not a hosted inference service.
- **Limited performance evidence:** the published scheduler results cover six requests and three repetitions on one CPU environment. No GPU or vLLM comparison was performed; the observed timing ranges are wide.

## License and research

Project code is MIT licensed. Model weights have their own terms in the [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).

The design studies [Orca's iteration-level scheduling](https://www.usenix.org/conference/osdi22/presentation/yu), [vLLM's PagedAttention](https://arxiv.org/abs/2309.06180), and [Sarathi-Serve's prefill/decode trade-offs](https://www.usenix.org/conference/osdi24/presentation/agrawal). Their published performance numbers belong to their respective experiments.
