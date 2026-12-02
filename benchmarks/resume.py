"""Resume a verified saved experiment, preserving every completed run."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoModelForCausalLM

from baseline import MODEL, REVISION
from benchmarks.common import machine_state, median_ci
from benchmarks.credible import run


def key(row):
    return row["repeat"], row["pattern"], row["mode"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/expanded"))
    parser.add_argument("--repeats", type=int, required=True)
    args = parser.parse_args()
    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    run_path, request_path = args.output / "runs.jsonl", args.output / "requests.jsonl"
    original = {p.name: p.read_bytes() for p in (run_path, request_path)}
    samples = [json.loads(line) for line in original["runs.jsonl"].splitlines()]
    records = [json.loads(line) for line in original["requests.jsonl"].splitlines()]
    done = {key(row) for row in samples}
    assert len(done) == len(samples), "Duplicate run summaries"
    assert Counter(key(row) for row in records) == Counter(
        {k: manifest["requests"] for k in done}
    ), "Incomplete or unmatched saved request group"
    assert manifest["model"] == MODEL and manifest["revision"] == REVISION
    assert all(
        row["machine_before"]["engine_sha256"]
        == hashlib.sha256(Path("turboserve/engine.py").read_bytes()).hexdigest()
        for row in samples
    ), "Engine changed since saved runs"
    assert args.repeats > max(row["repeat"] for row in samples)
    jobs = manifest["jobs"]
    expected = {}
    for row in records:
        assert row["id"] not in expected or row["tokens"] == expected[row["id"]], (
            "Saved parity mismatch"
        )
        expected[row["id"]] = row["tokens"]
    assert set(expected) == {j["id"] for j in jobs}
    for k in done:
        assert {r["id"] for r in records if key(r) == k} == set(expected)
    state = machine_state()
    manifest.setdefault("resume_sessions", []).append(
        {
            "machine_start": state,
            "target_repeats": args.repeats,
            "preserved_runs": len(samples),
            "preserved_file_sha256": {
                name: hashlib.sha256(data).hexdigest() for name, data in original.items()
            },
            "note": "New process and later shared-desktop session. Completed runs retained byte-for-byte; only missing combinations measured. Per-policy unmeasured warmup repeated.",
        }
    )
    manifest["planned_repeats"] = manifest.get("planned_repeats", manifest["repeats"])
    manifest["repeats"] = args.repeats
    manifest["status"] = "nine-repetition release" if args.repeats == 9 else "resumed"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32
    ).eval()
    modes = ["serial", "fixed", "continuous", "transformers"]
    for mode in modes:
        run(model, jobs[:4], [0.0] * 4, mode)
    print(
        f"Preserved {len(done)} runs; executing {args.repeats * 8 - len(done)} missing runs only.",
        flush=True,
    )
    for repeat in range(args.repeats):
        for pattern in ["steady", "burst"] if repeat % 2 == 0 else ["burst", "steady"]:
            arrivals = (
                [i * 0.25 for i in range(len(jobs))] if pattern == "steady" else [0.0] * len(jobs)
            )
            for mode in modes[repeat % 4 :] + modes[: repeat % 4]:
                if (repeat, pattern, mode) in done:
                    continue
                before = machine_state()
                stats, current = run(model, jobs, arrivals, mode)
                assert all(r["tokens"] == expected[r["id"]] for r in current), (
                    "New output parity failure"
                )
                entry = {
                    "repeat": repeat,
                    "pattern": pattern,
                    "mode": mode,
                    "machine_before": before,
                    "machine_after": machine_state(),
                    **stats,
                }
                # Preserve a complete recoverable pair before appending either ledger.
                checkpoint = args.output / "latest-resumed-run.json"
                checkpoint.write_text(json.dumps({"run": entry, "requests": current}) + "\n")
                with request_path.open("a") as f:
                    for r in current:
                        f.write(
                            json.dumps({"repeat": repeat, "pattern": pattern, "mode": mode, **r})
                            + "\n"
                        )
                with run_path.open("a") as f:
                    f.write(json.dumps(entry) + "\n")
                samples.append(entry)
                print(
                    f"{repeat + 1}/{args.repeats} {pattern} {mode}: {stats['throughput']:.2f} tok/s; parity OK",
                    flush=True,
                )
    for p in (run_path, request_path):
        assert p.read_bytes().startswith(original[p.name]), "Saved data was changed"
    results = []
    for pattern in ["steady", "burst"]:
        for mode in modes:
            subset = [s for s in samples if s["pattern"] == pattern and s["mode"] == mode]
            assert len(subset) == args.repeats
            results.append(
                {
                    "pattern": pattern,
                    "mode": mode,
                    **{
                        metric: median_ci([s[metric] for s in subset])
                        for metric in [
                            "throughput",
                            "p50_latency_ms",
                            "p95_latency_ms",
                            "p95_ttft_ms",
                        ]
                    },
                }
            )
    summary = {
        "status": "complete at user-requested cap",
        "completed_repeats": args.repeats,
        "planned_repeats": manifest["planned_repeats"],
        "results": results,
        "parity_comparisons": len(samples) * len(jobs),
        "machine_end": machine_state(),
        "preserved_prior_runs": len(done),
        "new_runs": len(samples) - len(done),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Complete: {len(samples)} runs, {len(samples) * len(jobs)} comparisons. Original files preserved as exact prefixes.",
        flush=True,
    )


if __name__ == "__main__":
    main()
