"""Prepare, resume and analyze the predeclared bulk scheduler study. Never runs by default."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.common import machine_state, median_ci

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "benchmarks/bulk-protocol.json"
METRICS = [
    "elapsed_seconds",
    "throughput",
    "p50_latency_ms",
    "p95_latency_ms",
    "p95_ttft_ms",
    "peak_resident_kv_bytes",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    return {
        name: digest(ROOT / name)
        for name in [
            "turboserve/engine.py",
            "baseline.py",
            "benchmarks/credible.py",
            "benchmarks/common.py",
            "benchmarks/bulk.py",
            "requirements.txt",
        ]
    }


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def make_jobs(tokenizer, protocol):
    rng = random.Random(protocol["seed"])
    jobs = []
    for i in range(protocol["requests"]):
        repetitions = rng.choices(
            protocol["prompt_context_repetitions"], protocol["prompt_context_weights"]
        )[0]
        prompt = (
            "Context: "
            + "A system handles requests and stores intermediate results. " * repetitions
            + "Explain "
            + rng.choice(
                ["queues", "memory caches", "network latency", "CPU scheduling", "data structures"]
            )
            + " briefly."
        )
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True
        )
        if len(ids) > 512:
            raise ValueError(
                "Predeclared prompt exceeds server cap; revise protocol before running"
            )
        jobs.append(
            dict(id=str(i), prompt=prompt, ids=ids, limit=rng.choice(protocol["output_budgets"]))
        )
    return jobs


def arrivals_for(protocol, regime, count):
    config = protocol["regimes"][regime]
    if "burst_size" in config:
        return [(i // config["burst_size"]) * config["interval_seconds"] for i in range(count)]
    return [i * config["interval_seconds"] for i in range(count)]


def prepare(output):
    from transformers import AutoTokenizer

    protocol = json.loads(PROTOCOL.read_text())
    if output.exists():
        raise ValueError(
            "Preparation requires a new directory; use run to resume an existing study"
        )
    tokenizer = AutoTokenizer.from_pretrained(protocol["model"], revision=protocol["revision"])
    jobs = make_jobs(tokenizer, protocol)
    output.mkdir(parents=True)
    (output / "runs").mkdir()
    manifest = dict(
        protocol=protocol,
        protocol_sha256=digest(PROTOCOL),
        source_hashes=source_hashes(),
        jobs=jobs,
        machine_prepared=machine_state(),
    )
    write_json(output / "manifest.json", manifest)
    for regime in protocol["regimes"]:
        with (output / f"prompts-{regime}.jsonl").open("w") as stream:
            for job, arrival in zip(jobs, arrivals_for(protocol, regime, len(jobs))):
                stream.write(
                    json.dumps(
                        dict(
                            id=job["id"],
                            prompt=job["prompt"],
                            max_new_tokens=job["limit"],
                            arrival_seconds=arrival,
                        )
                    )
                    + "\n"
                )
    print(f"Prepared {len(jobs)} jobs. No inference or measurements executed. {output}")


def interval(values):
    if len(values) == 1:
        return dict(median=values[0], ci95=None, samples=values)
    return median_ci(values)


def analyze(manifest, entries):
    protocol = manifest["protocol"]
    seen = set()
    for entry in entries:
        key = (entry["repeat"], entry["regime"], entry["mode"])
        if key in seen:
            raise ValueError("Duplicate run")
        if (
            not 0 <= entry["repeat"] < protocol["repeats"]
            or entry["regime"] not in protocol["regimes"]
            or entry["mode"] not in protocol["policies"]
            or entry["parity_comparisons"] != protocol["requests"]
        ):
            raise ValueError("Invalid run metadata or parity count")
        seen.add(key)
    results, comparisons = [], []
    for regime in protocol["regimes"]:
        for mode in protocol["policies"]:
            subset = [e for e in entries if e["regime"] == regime and e["mode"] == mode]
            if subset:
                results.append(
                    dict(
                        regime=regime,
                        mode=mode,
                        repetitions=len(subset),
                        **{m: interval([e[m] for e in subset]) for m in METRICS},
                    )
                )
        for baseline in ["serial", "fixed", "transformers"]:
            left = {
                e["repeat"]: e
                for e in entries
                if e["regime"] == regime and e["mode"] == "continuous"
            }
            right = {
                e["repeat"]: e for e in entries if e["regime"] == regime and e["mode"] == baseline
            }
            pairs = sorted(left.keys() & right.keys())
            if pairs:
                comparisons.append(
                    dict(
                        regime=regime,
                        baseline=baseline,
                        paired_repeats=pairs,
                        difference="continuous minus baseline; negative favors continuous for time, positive for throughput",
                        **{m: interval([left[i][m] - right[i][m] for i in pairs]) for m in METRICS},
                    )
                )
    complete = len(seen) == protocol["repeats"] * len(protocol["policies"]) * len(
        protocol["regimes"]
    )
    primary = next(
        (
            r
            for r in comparisons
            if r["regime"] == protocol["primary_regime"] and r["baseline"] == "fixed"
        ),
        None,
    )
    success = (
        all(primary[m]["ci95"][1] < 0 for m in protocol["primary_metrics"])
        if complete and primary
        else None
    )
    return dict(
        status="complete" if complete else "incomplete; no success claim",
        measured_runs=len(entries),
        planned_runs=protocol["repeats"] * len(protocol["policies"]) * len(protocol["regimes"]),
        parity_comparisons=sum(e["parity_comparisons"] for e in entries),
        primary_success=success,
        results=results,
        paired_comparisons=comparisons,
        success_rule=protocol["success_rule"],
        limitations=protocol["limitations"],
    )


def read_runs(output, manifest):
    entries = []
    job_map = {j["id"]: j for j in manifest["jobs"]}
    reference_path = output / "reference.json"
    reference = json.loads(reference_path.read_text()) if reference_path.exists() else None
    for path in sorted((output / "runs").glob("*.json")):
        saved = json.loads(path.read_text())
        if saved["manifest_sha256"] != digest(output / "manifest.json"):
            raise ValueError("Run belongs to another manifest")
        records = saved["requests"]
        if len(records) != len(job_map) or {r["id"] for r in records} != set(job_map):
            raise ValueError("Incomplete request group")
        if reference is None or any(r["tokens"] != reference[r["id"]] for r in records):
            raise ValueError("Saved output parity failure")
        entries.append(saved["run"])
    analyze(manifest, entries)  # Validate keys before resume.
    return entries


def execute(output, max_runs):
    import torch
    from transformers import AutoModelForCausalLM

    from baseline import decode
    from benchmarks.credible import run

    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["source_hashes"] != source_hashes() or manifest["protocol_sha256"] != digest(
        PROTOCOL
    ):
        raise ValueError("Source/protocol changed; start a new study rather than mixing runs")
    protocol, jobs = manifest["protocol"], manifest["jobs"]
    entries = read_runs(output, manifest)
    done = {(e["repeat"], e["regime"], e["mode"]) for e in entries}
    if len(done) == protocol["repeats"] * len(protocol["regimes"]) * len(protocol["policies"]):
        print("All runs already complete; nothing rerun.")
        return
    torch.set_num_threads(protocol["threads"])
    model = AutoModelForCausalLM.from_pretrained(
        protocol["model"], revision=protocol["revision"], dtype=torch.float32
    ).eval()
    reference_path = output / "reference.json"
    if reference_path.exists():
        expected = json.loads(reference_path.read_text())
    else:
        print("Computing independent cached reference outputs (unmeasured)", flush=True)
        expected = {
            j["id"]: decode(model, torch.tensor([j["ids"]]), j["limit"], [], use_cache=True)
            for j in jobs
        }
        write_json(reference_path, expected)
    if set(expected) != {j["id"] for j in jobs}:
        raise ValueError("Incomplete reference")
    state = machine_state()
    with (output / "sessions.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(machine_start=state, preserved_runs=len(done))) + "\n")
    for mode in protocol["policies"]:
        run(model, jobs[:4], [0.0] * min(4, len(jobs)), mode, measure_transformers_cache=True)
    added = 0
    for repeat in range(protocol["repeats"]):
        regimes = list(protocol["regimes"])
        modes = protocol["policies"]
        for regime in regimes[repeat % len(regimes) :] + regimes[: repeat % len(regimes)]:
            for mode in modes[repeat % len(modes) :] + modes[: repeat % len(modes)]:
                if (repeat, regime, mode) in done:
                    continue
                before = machine_state()
                stats, records = run(
                    model,
                    jobs,
                    arrivals_for(protocol, regime, len(jobs)),
                    mode,
                    max_outstanding=protocol["regimes"][regime]["max_outstanding"],
                    measure_transformers_cache=True,
                    batch_size=protocol["batch_size"],
                )
                if any(r["tokens"] != expected[r["id"]] for r in records):
                    write_json(
                        output / "parity-failure.json",
                        dict(repeat=repeat, regime=regime, mode=mode, requests=records),
                    )
                    raise RuntimeError("Parity failed; run not accepted")
                entry = dict(
                    repeat=repeat,
                    regime=regime,
                    mode=mode,
                    machine_before=before,
                    machine_after=machine_state(),
                    parity_comparisons=len(records),
                    **stats,
                )
                write_json(
                    output / "runs" / f"{repeat:02d}-{regime}-{mode}.json",
                    dict(
                        manifest_sha256=digest(output / "manifest.json"),
                        run=entry,
                        requests=records,
                    ),
                )
                entries.append(entry)
                write_json(output / "summary.json", analyze(manifest, entries))
                added += 1
                print(
                    f"Saved {repeat + 1}/{protocol['repeats']} {regime} {mode}: parity OK",
                    flush=True,
                )
                if max_runs and added >= max_runs:
                    return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "summarize"])
    parser.add_argument("--output", type=Path, default=Path("results/bulk-study"))
    parser.add_argument(
        "--max-runs", type=int, help="Stop after this many new runs; saved runs are skipped"
    )
    args = parser.parse_args()
    if args.max_runs is not None and args.max_runs < 1:
        parser.error("max-runs must be positive")
    if args.action == "prepare":
        prepare(args.output)
    elif args.action == "run":
        lock = args.output / ".running"
        try:
            with lock.open("x") as stream:
                stream.write(
                    "Study in progress. Remove only after confirming its process has stopped.\n"
                )
        except FileExistsError:
            parser.error("Study already running or interrupted; inspect .running before resuming")
        try:
            execute(args.output, args.max_runs)
        finally:
            lock.unlink()

    else:
        manifest = json.loads((args.output / "manifest.json").read_text())
        summary = analyze(manifest, read_runs(args.output, manifest))
        write_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
