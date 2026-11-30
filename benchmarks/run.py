"""Reproduce the CPU scheduler experiment and raw request measurements."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import resource
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from baseline import MODEL, REVISION, decode
from turboserve import Engine

PROMPTS = [
    "What is a queue?",
    "Explain why computers use a cache.",
    "Name two uses of a stack.",
    "Write one sentence about memory allocation.",
    "How does a web server handle requests?",
    "Explain the difference between latency and throughput in simple language.",
]
LIMITS = [8, 16, 8, 12, 8, 16]
ARRIVALS = [0.0, 0.0, 0.10, 0.15, 0.20, 0.30]


def quantile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def run(model, prompts, mode, repeat):
    engine = Engine(model, max_batch_size=1 if mode == "serial" else 4,
                    max_queue_size=16, stop_ids=(),
                    policy="fixed" if mode == "fixed" else "continuous")
    records = {}
    start = time.perf_counter()
    cursor = 0
    peak_kv = 0
    while cursor < len(prompts) or engine.has_work:
        elapsed = time.perf_counter() - start
        while cursor < len(prompts) and elapsed >= ARRIVALS[cursor]:
            request_id = str(cursor)
            engine.submit(request_id, prompts[cursor], LIMITS[cursor])
            records[request_id] = dict(
                mode=mode, repeat=repeat, request_id=request_id,
                scheduled_arrival_s=ARRIVALS[cursor],
                admission_to_engine_s=time.perf_counter() - start,
                prompt_tokens=len(prompts[cursor]), token_times_s=[], token_ids=[],
            )
            cursor += 1
        if not engine.has_work:
            time.sleep(max(0, ARRIVALS[cursor] - (time.perf_counter() - start)))
            continue
        events = engine.step()
        observed = time.perf_counter() - start
        peak_kv = max(peak_kv, engine.cache_stats["kv_bytes"])
        for event in events:
            record = records[event["request_id"]]
            record["token_times_s"].append(observed)
            record["token_ids"].append(event["token_id"])
    elapsed = time.perf_counter() - start
    for record in records.values():
        # Scheduled arrivals include scheduler boundary delay.
        arrival = record["scheduled_arrival_s"]
        record["ttft_ms"] = (record["token_times_s"][0] - arrival) * 1000
        record["latency_ms"] = (record["token_times_s"][-1] - arrival) * 1000
    return list(records.values()), dict(
        total_time_s=elapsed, throughput_tokens_per_s=sum(LIMITS) / elapsed,
        peak_resident_kv_bytes=peak_kv,
    ), engine.trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("site/data"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("repeats and threads must be positive")
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    prompts = [tokenizer.apply_chat_template(
        [{"role":"user", "content":prompt}], add_generation_prompt=True
    ) for prompt in PROMPTS]
    # Shared warm-up excludes cold downloads/loading and initial CPU dispatch.
    decode(model, torch.tensor([prompts[0]]), 4, [], use_cache=True)
    records, samples, traces = [], {mode:[] for mode in ("serial","fixed","continuous")}, {}
    for repeat in range(args.repeats):
        order = ["serial","fixed","continuous"]
        order = order[repeat % 3:] + order[:repeat % 3]
        for mode in order:
            current, sample, trace = run(model, prompts, mode, repeat)
            records.extend(current)
            samples[mode].append(sample)
            traces[mode] = trace
            print(f"{mode} run {repeat+1}: {sample['throughput_tokens_per_s']:.2f} tokens/s", flush=True)
    # Verify every request against independent cached serial decode.
    expected = [decode(model, torch.tensor([p]), limit, [], use_cache=True)
                for p, limit in zip(prompts,LIMITS)]
    for record in records:
        if record["token_ids"] != expected[int(record["request_id"])]:
            raise RuntimeError(f"Parity failed for {record['mode']} request {record['request_id']}")
    results = []
    for mode in samples:
        subset = [record for record in records if record["mode"] == mode]
        rates = [sample["throughput_tokens_per_s"] for sample in samples[mode]]
        results.append(dict(
            mode=mode, label={"serial":"Cached serial","fixed":"Fixed batch","continuous":"Continuous batch"}[mode],
            throughput_tokens_per_s=statistics.median(rates),
            throughput_range=[min(rates),max(rates)],
            total_time_s=statistics.median(s["total_time_s"] for s in samples[mode]),
            mean_latency_ms=statistics.mean(r["latency_ms"] for r in subset),
            p95_latency_ms=quantile([r["latency_ms"] for r in subset],.95),
            p50_ttft_ms=quantile([r["ttft_ms"] for r in subset],.5),
            p95_ttft_ms=quantile([r["ttft_ms"] for r in subset],.95),
            request_count=len(subset), runs=samples[mode],
        ))
    cache_samples = {"uncached":[], "cached":[]}
    for repeat in range(args.repeats):
        for cached in ([False,True] if repeat % 2 == 0 else [True,False]):
            begin = time.perf_counter()
            decode(model, torch.tensor([prompts[-1]]),16,[],use_cache=cached)
            cache_samples["cached" if cached else "uncached"].append(time.perf_counter()-begin)
    report = dict(
        status="measured", generated_at=datetime.now(timezone.utc).isoformat(),
        environment=dict(device=f"{platform.system()} {platform.machine()} CPU", model=MODEL,
                         model_revision=REVISION, runtime=f"Python {platform.python_version()}, PyTorch {torch.__version__}, Transformers {transformers.__version__}",
                         torch_threads=args.threads, dtype="float32"),
        workload=dict(requests=6, repeats=args.repeats, prompt_tokens=[len(p) for p in prompts],
                      output_tokens=LIMITS, arrival_seconds=ARRIVALS, prompts=PROMPTS, seed=0),
        results=results, cache_comparison_seconds=cache_samples,
        correctness=dict(all_scheduled_outputs_match_serial=True, comparisons=len(records)),
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=="darwin" else 1024),
        notes=[
            "Measured in-process CPU experiment. Downloads, model loading and warm-up excluded.",
            "Six staggered requests per run. Fixed and continuous batch caps are 4. Serial cap is 1.",
            "All modes use KV caching. EOS stopping is disabled to fix the output token counts.",
            "Arrivals are submitted at the next engine step boundary. Latency includes this boundary delay.",
            "Throughput is the median across repetitions. Latency percentiles pool the small sample and are descriptive.",
            "Resident KV counts exclude temporary merges and model weights. RSS is process-wide high-water memory.",
            "These measurements describe this machine and small workload. vLLM comparison has not been run.",
        ])
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"benchmark.json").write_text(json.dumps(report,indent=2)+"\n")
    (args.output/"requests.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    (args.output/"traces.json").write_text(json.dumps(traces,indent=2)+"\n")
    print(f"Saved {args.output}; {len(records)} parity checks passed.",flush=True)


if __name__ == "__main__":
    main()
