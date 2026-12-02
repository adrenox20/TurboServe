"""Paired long-prefill interference experiment with three existing requests."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL, REVISION, decode
from benchmarks.common import machine_state, median_ci, quantile
from turboserve import Engine


def main():
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32
    ).eval()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    jobs = {}
    for i, (prompt, budget) in enumerate(
        [
            ("Explain a queue.", 16),
            ("Name two uses of memory.", 24),
            ("Explain request scheduling.", 32),
        ]
    ):
        jobs[str(i)] = (
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True
            ),
            budget,
        )
    long = tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Context: "
                + "Memory stores data for subsequent requests. " * 60
                + " Summarize.",
            }
        ],
        add_generation_prompt=True,
    )[:480]
    jobs["long"] = (long, 8)
    expected = {
        name: decode(model, torch.tensor([ids]), budget, [], use_cache=True)
        for name, (ids, budget) in jobs.items()
    }
    samples = []
    initial = machine_state()
    for repeat in range(11):
        for chunk in [None, 64] if repeat % 2 == 0 else [64, None]:
            engine = Engine(model, max_batch_size=4)
            tokens = {name: [] for name in jobs}
            times = {name: [] for name in jobs}
            steps = []
            for name, (ids, budget) in jobs.items():
                if name != "long":
                    engine.submit(name, ids, budget)
            # Identical batched prefill establishes three residents in both modes.
            for e in engine.step():
                tokens[e["request_id"]].append(e["token_id"])
                times[e["request_id"]].append(0.0)
            engine.prefill_chunk_size = chunk
            engine.submit("long", long, 8)
            start = time.perf_counter()
            while engine.has_work:
                a = time.perf_counter()
                events = engine.step()
                now = time.perf_counter() - start
                steps.append(time.perf_counter() - a)
                for e in events:
                    tokens[e["request_id"]].append(e["token_id"])
                    times[e["request_id"]].append(now)
            assert tokens == expected, (chunk, "parity")
            if repeat:
                gaps = [
                    (b - a) * 1000
                    for name, ts in times.items()
                    if name != "long"
                    for a, b in zip(ts, ts[1:])
                ]
                completion = [ts[-1] * 1000 for name, ts in times.items() if name != "long"]
                sample = {
                    "repeat": repeat,
                    "chunk": chunk,
                    "resident_p95_completion_ms": quantile(completion, 0.95),
                    "resident_p95_token_gap_ms": quantile(gaps, 0.95),
                    "resident_max_token_gap_ms": max(gaps),
                    "total_seconds": time.perf_counter() - start,
                    "step_seconds": steps,
                    "token_times": times,
                }
                samples.append(sample)
                with Path("results/chunked-prefill-runs.jsonl").open("a") as f:
                    f.write(json.dumps(sample) + "\n")
            print(
                f"pair {repeat}: chunk={chunk}, elapsed={time.perf_counter() - start:.3f}s",
                flush=True,
            )
    result = {
        "machine_start": initial,
        "machine_end": machine_state(),
        "jobs": {
            name: {"prompt_tokens": len(ids), "output_tokens": budget}
            for name, (ids, budget) in jobs.items()
        },
        "method": "One unmeasured pair then 10 alternating-order paired repeats. Long 480-token prompt arrives after first token of three residents. Completion latency is remaining time from long arrival; p95 across three residents per run. Token gaps pool resident decode intervals within a run. EOS disabled; exact parity checked for all outputs.",
        "samples": samples,
        "summary": [],
    }
    for chunk in [None, 64]:
        subset = [s for s in samples if s["chunk"] == chunk]
        result["summary"].append(
            {
                "chunk": chunk,
                **{
                    k: median_ci([s[k] for s in subset])
                    for k in [
                        "resident_p95_completion_ms",
                        "resident_p95_token_gap_ms",
                        "resident_max_token_gap_ms",
                        "total_seconds",
                    ]
                },
            }
        )
    result["paired_p95_completion_improvement_ms"] = median_ci(
        [
            next(
                s["resident_p95_completion_ms"]
                for s in samples
                if s["repeat"] == i and s["chunk"] is None
            )
            - next(
                s["resident_p95_completion_ms"]
                for s in samples
                if s["repeat"] == i and s["chunk"] == 64
            )
            for i in range(1, 11)
        ]
    )
    Path("results/chunked-prefill.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
