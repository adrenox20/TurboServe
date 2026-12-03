"""Seeded, repeated scheduler comparison with Transformers batched generate."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.generation.streamers import BaseStreamer

from baseline import MODEL, REVISION, decode
from benchmarks.common import machine_state, median_ci, quantile, workload
from turboserve import Engine


class TimedStreamer(BaseStreamer):
    def __init__(self):
        self.times = []
        self.prompt = True

    def put(self, value):
        if self.prompt:
            self.prompt = False
        else:
            self.times.append(time.perf_counter())

    def end(self):
        pass


@torch.inference_mode()
def run(
    model,
    jobs,
    arrivals,
    mode,
    *,
    max_outstanding=None,
    measure_transformers_cache=False,
    batch_size=4,
):
    records = {
        j["id"]: {"id": j["id"], "tokens": [], "times": [], "arrival": a}
        for j, a in zip(jobs, arrivals)
    }
    engine = Engine(
        model,
        max_batch_size=1 if mode == "serial" else batch_size,
        max_queue_size=len(jobs),
        stop_ids=(),
    )
    if mode == "fixed":
        engine.policy = "fixed"
    begin = time.perf_counter()
    cursor = 0
    peak = 0
    waiting = []
    outstanding = 0
    while cursor < len(jobs) or engine.has_work or waiting:
        elapsed = time.perf_counter() - begin
        while (
            cursor < len(jobs)
            and arrivals[cursor] <= elapsed
            and (max_outstanding is None or outstanding < max_outstanding)
        ):
            j = jobs[cursor]
            if mode == "transformers":
                waiting.append(j)
            else:
                engine.submit(j["id"], j["ids"], j["limit"])
            cursor += 1
            outstanding += 1
        if mode == "transformers" and waiting:
            batch = waiting[:batch_size]
            del waiting[:batch_size]
            width = max(len(j["ids"]) for j in batch)
            ids = torch.zeros((len(batch), width), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for i, j in enumerate(batch):
                ids[i, -len(j["ids"]) :] = torch.tensor(j["ids"])
                mask[i, -len(j["ids"]) :] = 1
            streamer = TimedStreamer()
            config = GenerationConfig(
                do_sample=False,
                use_cache=True,
                max_new_tokens=max(j["limit"] for j in batch),
                eos_token_id=None,
                pad_token_id=0,
            )

            def observe_cache(module, inputs, output):
                nonlocal peak
                cache = output.past_key_values
                if cache is not None:
                    peak = max(
                        peak, sum(t.numel() * t.element_size() for layer in cache for t in layer)
                    )

            hook = (
                model.register_forward_hook(observe_cache) if measure_transformers_cache else None
            )
            try:
                out = model.generate(
                    ids,
                    attention_mask=mask,
                    generation_config=config,
                    use_model_defaults=False,
                    streamer=streamer,
                )
            finally:
                if hook is not None:
                    hook.remove()
            outstanding -= len(batch)
            for i, j in enumerate(batch):
                r = records[j["id"]]
                r["tokens"] = out[i, width : width + j["limit"]].tolist()
                r["times"] = [t - begin for t in streamer.times[: j["limit"]]]
                # Cohort compute beyond this row's budget remains in makespan.
        elif engine.has_work:
            events = engine.step()
            now = time.perf_counter() - begin
            peak = max(peak, engine.cache_stats["kv_bytes"])
            for e in events:
                r = records[e["request_id"]]
                r["tokens"].append(e["token_id"])
                r["times"].append(now)
                if e["finished"]:
                    outstanding -= 1
        elif cursor < len(jobs):
            time.sleep(max(0, arrivals[cursor] - (time.perf_counter() - begin)))
    elapsed = time.perf_counter() - begin
    for r in records.values():
        r["latency_ms"] = (r["times"][-1] - r["arrival"]) * 1000
        r["ttft_ms"] = (r["times"][0] - r["arrival"]) * 1000
    return {
        "throughput": sum(len(r["tokens"]) for r in records.values()) / elapsed,
        "p50_latency_ms": quantile([r["latency_ms"] for r in records.values()], 0.5),
        "p95_latency_ms": quantile([r["latency_ms"] for r in records.values()], 0.95),
        "p95_ttft_ms": quantile([r["ttft_ms"] for r in records.values()], 0.95),
        "elapsed_seconds": elapsed,
        "peak_resident_kv_bytes": peak
        if mode != "transformers" or measure_transformers_cache
        else None,
    }, list(records.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", type=int, default=50)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path, default=Path("results/expanded"))
    args = p.parse_args()
    if args.requests < 1 or args.repeats < 1:
        p.error("counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "runs.jsonl").exists():
        p.error("output already contains runs; choose a new output directory")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32
    ).eval()
    jobs = workload(tokenizer, args.requests, args.seed)
    manifest = {
        "seed": args.seed,
        "requests": args.requests,
        "repeats": args.repeats,
        "model": MODEL,
        "revision": REVISION,
        "jobs": jobs,
        "machine_start": machine_state(),
        "method": "CPU float32, 4 Torch threads. EOS disabled. Per-policy warmup. 95% percentile bootstrap CI of median over repetitions (10000 resamples), not requests. Shared machine, temporal samples not independent machines.",
        "baseline": "Transformers generate, fixed FIFO cohorts <=4, left padding, cache enabled; computes to longest output budget, slices shorter outputs and counts only requested tokens. Latency timestamps from streamer, batch compute still charged to makespan.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Computing independent reference outputs", flush=True)
    expected = {
        j["id"]: decode(model, torch.tensor([j["ids"]]), j["limit"], [], use_cache=True)
        for j in jobs
    }
    modes = ["serial", "fixed", "continuous", "transformers"]
    samples = []
    for mode in modes:
        run(model, jobs[:4], [0.0] * min(4, len(jobs)), mode)
    for repeat in range(args.repeats):
        for pattern in ["steady", "burst"] if repeat % 2 == 0 else ["burst", "steady"]:
            arrivals = (
                [i * 0.25 for i in range(len(jobs))] if pattern == "steady" else [0.0] * len(jobs)
            )
            order = modes[repeat % 4 :] + modes[: repeat % 4]
            for mode in order:
                state = machine_state()
                summary, records = run(model, jobs, arrivals, mode)
                mismatches = [r["id"] for r in records if r["tokens"] != expected[r["id"]]]
                if mismatches:
                    raise RuntimeError(f"Parity failed: {mode} {mismatches}")
                entry = {
                    "repeat": repeat,
                    "pattern": pattern,
                    "mode": mode,
                    "machine_before": state,
                    "machine_after": machine_state(),
                    **summary,
                }
                samples.append(entry)
                with (args.output / "runs.jsonl").open("a") as f:
                    f.write(json.dumps(entry) + "\n")
                with (args.output / "requests.jsonl").open("a") as f:
                    for r in records:
                        f.write(
                            json.dumps({"repeat": repeat, "pattern": pattern, "mode": mode, **r})
                            + "\n"
                        )
                print(
                    f"{repeat + 1}/{args.repeats} {pattern} {mode}: {summary['throughput']:.2f} tok/s; parity OK",
                    flush=True,
                )
    result = []
    for pattern in ["steady", "burst"]:
        for mode in modes:
            subset = [s for s in samples if s["pattern"] == pattern and s["mode"] == mode]
            result.append(
                {
                    "pattern": pattern,
                    "mode": mode,
                    **{
                        key: median_ci([s[key] for s in subset])
                        for key in ["throughput", "p50_latency_ms", "p95_latency_ms", "p95_ttft_ms"]
                    },
                }
            )
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "results": result,
                "parity_comparisons": len(samples) * len(jobs),
                "machine_end": machine_state(),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
