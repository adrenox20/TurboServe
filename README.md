# TurboServe

A student-built, single-device inference engine. The first milestone generates one response at a time on CPU and checks its greedy token IDs against Hugging Face Transformers. The initial loop recomputes the entire prefix on each step.

## Run locally

Use Python 3.12. From this folder on macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
HF_HOME="$PWD/.cache/huggingface" python baseline.py "What is a queue?" --tokens 8 --check
```

The test constructs a tiny seeded Qwen2 model offline. The command downloads the pinned Qwen2.5-0.5B-Instruct checkpoint on first use. A parity check compares the new token IDs, including any end-of-sequence token.

## Four deliverables

| Deliverable | Location and status |
| --- | --- |
| GitHub repository | Local Git repository started here. Publication pending. |
| GitHub Pages site | Planned in docs/ with a scheduler simulation and measured graphs. |
| Demo video | Planned in demo/ after concurrent inference works. |
| Colab notebook | Planned in notebooks/ with a CPU reproduction path. |

[Project report](docs/project-report.pdf) · [Model card and license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

Next milestone: add cached decoding behind the same token-parity check. Scheduling and benchmark comparisons follow that check.
