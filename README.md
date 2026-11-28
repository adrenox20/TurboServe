# TurboServe

A small, single-device inference engine. The first milestone generates one response at a time on CPU and checks its greedy token IDs against Hugging Face Transformers. The original loop recomputes the entire prefix on each step. Add --cache to prefill the prompt once and reuse its keys and values while processing each new token.

## Run locally

Use Python 3.12. From this folder on macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
HF_HOME="$PWD/.cache/huggingface" python baseline.py "What is a queue?" --tokens 8 --cache --check
```

The test constructs a tiny seeded Qwen2 model offline. The command downloads the pinned Qwen2.5-0.5B-Instruct checkpoint on first use. The parity check compares cached decoding, uncached decoding and Transformers generation, including any end-of-sequence token. Cache state belongs to a single request and is discarded after generation. This baseline accepts one unpadded request at a time.

## Four deliverables

| Deliverable | Location and status |
| --- | --- |
| GitHub repository | [adrenox20/TurboServe](https://github.com/adrenox20/TurboServe). CPU baseline and KV cache implemented. |
| GitHub Pages site | Planned in docs/ with a scheduler simulation and measured graphs. |
| Demo video | Planned in demo/ after concurrent inference works. |
| Colab notebook | Planned in notebooks/ with a CPU reproduction path. |

[Project report](docs/project-report.pdf) · [Model card and license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

Next milestone: fixed batching followed by continuous scheduling and controlled benchmarks.

## Verified caching milestone

The offline suite passes four tests covering token parity, early stopping,
request isolation and one-token decode inputs after prefill. On CPU with the
pinned pretrained checkpoint, the prompt "What is a queue?" produced identical
eight-token output in cached, uncached and Transformers reference execution:
"A queue is a data structure that allows". This is a correctness check.
Performance benchmarking is pending.

A 32-token check with "Explain why computers use a cache." also matched all
three paths. The reference uses explicit plain greedy settings and disables
checkpoint-specific generation defaults, including Qwen’s repetition penalty.
