# Reproduction

## Google Colab

Open [the notebook](https://colab.research.google.com/github/adrenox20/TurboServe/blob/main/notebooks/turboserve.ipynb) and select **Run all** in a fresh runtime. CPU is the default; no accelerator, API key, or private data is required. First use downloads Python dependencies and the public model checkpoint (approximately 1 GB for the weights). Internet access is required for setup.

The notebook clones the repository, installs `requirements.txt`, runs the offline tests, downloads the pinned checkpoint, verifies three-way greedy-token equality, measures cached and uncached decoding, and exercises continuous batching. It saves `results/colab-cache-comparison.json` and `results/colab-continuous-events.json`. Download these from the Colab Files panel.

Set `REPO_REF` in the first cell to a published commit SHA when repeating a particular version. Its default, `main`, follows repository changes and is not an immutable source reference. The result JSON records the actual checked-out commit.

The hosted CPU checks were verified on 1 December 2026 with Python 3.13.18 after removing incompatible preinstalled `torchvision` and `torchaudio` packages. TurboServe is text-only and does not use these packages. The setup cell now removes them in Colab before importing Transformers. See [verification evidence](colab-validation.json); a second fresh Run all of the final setup edit was not performed. The retained timing output contains medians only, so it is not used as a new published benchmark dataset.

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
