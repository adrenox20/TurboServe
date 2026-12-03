# Reproduction

## Google Colab

Open [the notebook](https://colab.research.google.com/github/adrenox20/TurboServe/blob/main/notebooks/turboserve.ipynb) and select **Run all** in a fresh runtime. CPU is the default; no accelerator, API key, or private data is required. First use downloads Python dependencies and the public model checkpoint (approximately 1 GB for the weights). Internet access is required for setup.

The notebook clones the repository, installs `requirements.txt`, runs the offline tests, downloads the pinned checkpoint, verifies three-way greedy-token equality, measures cached and uncached decoding, and exercises continuous batching. It saves `results/colab-cache-comparison.json` and `results/colab-continuous-events.json`. Download these from the Colab Files panel.

Set `REPO_REF` in the first cell to a published commit SHA when repeating a particular version. Its default, `main`, follows repository changes and is not an immutable source reference. The result JSON records the actual checked-out commit.

A fresh hosted CPU runtime completed Run all on 3 December 2026 at source `19d4be4`, using Python 3.13.18. All six code cells passed without manual repair: 17 tests passed, one opt-in test was skipped, and the real-model reference and continuous-batching checks passed. The setup automatically removes unused optional vision/audio packages for compatibility. See [verification evidence](colab-validation.json). This record predates the local playground/status addition; it is not a fresh notebook run of that addition. Retained timing output contains medians only and is not included in the expanded benchmark dataset.

## Clean-install validation

On 4 December 2026 a new Python 3.12 environment and separate source directory passed all 28 tests, then served a four-prompt HTTP bulk job whose tokens matched independent serial decoding. Request/stream/KV state returned to zero. The pinned model cache was reused; this was not a cold-download test. The [platform-specific constraints](../constraints/README.md) and [validation record](clean-install-validation.json) capture the environment and source hashes. The earlier Colab record remains separate.

## Local CPU environment

Python 3.12 is the validated environment. The notebook checks for Python 3.10–3.13 before installing the pinned Torch 2.8.0 and Transformers 4.57.1 versions. Colab's runtime image can change; version assertions prevent silently reporting results from a different framework version. If either package was imported before installation, restart the runtime and begin again.

```sh
git clone https://github.com/adrenox20/TurboServe.git
cd TurboServe
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
HF_HOME="$PWD/.cache/huggingface" python baseline.py "What is a queue?" --tokens 8 --cache --check
```

The offline suite needs installed dependencies but no model download. For an exact source reproduction, check out the recorded commit before installation. The top-level framework versions are pinned; transitive dependencies are not fully locked, so retain the installed package list (`python -m pip freeze`) for archival reproduction.

## Model and decoding

- Model: `Qwen/Qwen2.5-0.5B-Instruct`.
- Revision: `7ae557604adf67be50417f59c2c2f167def9a775` for weights and tokenizer.
- Notebook default: CPU, float32, at most four Torch CPU threads.
- Inputs: chat-template-formatted prompts; token equality includes any generated EOS token.
- Rule: deterministic greedy argmax, without checkpoint-specific repetition penalties.

The project code's MIT license does not replace the model's license. See the [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) for model terms and intended use.

## What the notebook measures

The cache comparison runs one short prompt, up to eight output tokens, one warmup per mode and three timed repetitions per mode. It alternates which mode runs first. The measured interval includes model prefill and decoding, and excludes model loading and tokenization. CUDA runs, if explicitly selected, synchronize before and after the interval. The JSON retains every duration and generated-token count, the median duration for each mode, and the ratio of uncached to cached median duration.

A ratio above one means cached execution was faster for that run. Short CPU measurements vary with machine load, processor, thread count and prompt length. They do not establish production throughput, scheduler speedup, streaming time-to-first-token, or a general GPU performance claim. Compare only like-for-like configurations and keep raw samples.

The last cell is a correctness exercise for the continuous engine: two active requests have different output budgets and a third waits for a slot. Each final output is checked against independent cached decoding. Its event log is not a serving latency benchmark.

## Troubleshooting

An unavailable package wheel indicates an incompatible Python/runtime platform; use Python 3.12. A failed first model download requires network access and sufficient disk space; rerun the load cell once connectivity is restored. If memory is limited, keep CPU float32 with the 0.5B checkpoint and reduce batch size rather than substituting a model while comparing recorded results. A failed token assertion must be investigated and reported; do not drop the assertion to obtain a successful-looking run.

## Expanded scheduler benchmark

```sh
python benchmarks/credible.py --requests 50 --repeats 10 --seed 2026 --output results/expanded
```

This uses 50 seeded prompts and output budgets, four policies, and two arrival patterns: one request every 250 ms and a simultaneous burst. The command above requests ten measured repetitions per policy/pattern after warmup; the published dataset contains nine. Order rotates between policies and alternates between patterns. The Transformers baseline calls its own cached batched `generate`; EOS is disabled in every policy to hold requested output counts fixed. Shorter Transformers rows are sliced at their budget, but excess cohort computation remains in makespan. Callback timestamps track the requested last token, not the time the cohort's `generate` call returns.

The bootstrap resamples the available whole-run statistics 10,000 times with a fixed seed (nine per policy/pattern in the published dataset). Tables show the median and percentile 95% interval, including for each run's p50 and p95 latency; requests are not treated as independent experimental repetitions. Intervals describe variation on this shared machine and workload, not a population of hardware or users. The manifest includes all prompt token IDs, budgets, source revision and engine hash. Raw run and request JSONL files retain timings and generated tokens. Every measured output must match independent cached decoding before the run is recorded. Existing output directories with run data are refused to prevent accidental mixing.

## Cache profile and chunked-prefill experiment

```sh
python benchmarks/profile_cache.py
python benchmarks/chunked.py
python server.py --prefill-chunk-size 64
```

The profile wraps `_merge` and row `select` without changing the cache algorithm. The paired experiment establishes three resident requests, then introduces a 480-token prompt. Full prefill and 64-token chunking run in alternating order after one warmup pair, with ten measured pairs. It checks all outputs and reports remaining resident completion latency, token gaps and total makespan. Chunking is opt-in and may regress total latency. See [design decisions](design-decisions.md) for the trade-off and retry semantics.

## Load and real-checkpoint checks

```sh
python benchmarks/stress.py --clients 50 --seconds 180
TURBOSERVE_REAL_MODEL=1 python -m unittest discover -s tests -v
python -m pip install -r requirements-dev.txt
ruff check turboserve
ruff format --check turboserve
mypy turboserve
```

The stress runner starts an ephemeral localhost server with the pinned real checkpoint. Fifty concurrent client loops run for three minutes; some deliberately disconnect. This load harness disables EOS stopping and fixes output budgets at 16 tokens to hold service work consistent; the normal server honors model EOS tokens. It verifies status/error accounting, bounded sampled occupancy, and complete reclamation after draining. A 429 rate is an observed workload outcome, not a constant determined only by queue size. Default unit tests skip the real-model test; GitHub Actions offers a separate manual real-model job so ordinary CI does not download weights. Machine-state collection publishes only aggregate core, load and process counts.


### Resume without repeating completed measurements

```sh
python benchmarks/resume.py --repeats 9 --output results/expanded
```

The published release contains nine repetitions rather than the originally planned ten. The resume tool checks unique run keys, complete request groups, consistent saved outputs and the engine source hash. It reuses saved parity outputs, performs only unmeasured per-policy warmups, and skips every completed policy/pattern/repetition combination. The original ledgers must remain exact byte prefixes after appending. A resume-session record captures starting machine state and hashes of the preserved files. The two sessions are disclosed because load and thermal state can differ.
