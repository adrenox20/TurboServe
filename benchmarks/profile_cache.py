"""Measure cache transformation wall time without changing the engine."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL, REVISION
from turboserve import Engine
from turboserve import engine as implementation


def main():
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    totals = dict(merge_seconds=0.0, select_seconds=0.0, step_seconds=0.0, steps=0)

    def timed(fn, key):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                totals[key] += time.perf_counter() - start

        return wrapper

    jobs = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "Explain caching. " * n}], add_generation_prompt=True
        )
        for n in [1, 4, 16, 48]
    ]
    engine = Engine(model, max_batch_size=4)
    engine.submit("warmup", jobs[0], 4)
    while engine.has_work:
        engine.step()
    with (
        patch.object(implementation, "_merge", timed(implementation._merge, "merge_seconds")),
        patch.object(
            implementation._Batch, "select", timed(implementation._Batch.select, "select_seconds")
        ),
    ):
        for i in range(16):
            engine.submit(str(i), jobs[i % 4], [8, 16, 24, 32][i % 4])
        while engine.has_work:
            start = time.perf_counter()
            engine.step()
            totals["step_seconds"] += time.perf_counter() - start
            totals["steps"] += 1
    totals["cache_transform_percent"] = (
        100 * (totals["merge_seconds"] + totals["select_seconds"]) / totals["step_seconds"]
    )
    totals["method"] = (
        "16 requests, four varied prompt and output lengths, continuous batch cap 4; wall time wrappers include no-op calls; warmup excluded. One diagnostic run, not a confidence interval."
    )
    totals["decision"] = (
        "Choose chunked prefill if cache transformations are a small fraction of step time; retain dense cache and measure long-prefill interference."
    )
    path = Path("results/cache-profile.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
