"""Reproducible workload, uncertainty and machine-state helpers."""

import hashlib
import os
import platform
import random
import statistics
import subprocess
from pathlib import Path


def machine_state():
    # Counts only; do not publish application names, commands or user data.
    try:
        process_count = len(
            subprocess.check_output(
                ["ps", "-e", "-o", "pid="], text=True, stderr=subprocess.DEVNULL
            ).splitlines()
        )
    except (OSError, subprocess.SubprocessError):
        process_count = None
    return {
        "platform": platform.platform(),
        "logical_cores": os.cpu_count(),
        "load_average_1_5_15": list(os.getloadavg()),
        "process_count": process_count,
        "other_apps": "Shared desktop; other applications were not closed or controlled.",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "engine_sha256": hashlib.sha256(Path("turboserve/engine.py").read_bytes()).hexdigest(),
    }


def quantile(values, q):
    values = sorted(values)
    x = (len(values) - 1) * q
    lo = int(x)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (x - lo)


def median_ci(values, seed=2026):
    rng = random.Random(seed)
    samples = [statistics.median(rng.choices(values, k=len(values))) for _ in range(10000)]
    return {
        "median": statistics.median(values),
        "ci95": [quantile(samples, 0.025), quantile(samples, 0.975)],
        "samples": values,
    }


def workload(tokenizer, count, seed):
    rng = random.Random(seed)
    topics = ["queues", "memory caches", "network latency", "CPU scheduling", "data structures"]
    jobs = []
    for i in range(count):
        prompt = (
            "Context: "
            + "A system handles requests and stores intermediate results. "
            * rng.choice([0, 2, 8, 24])
            + "Explain "
            + rng.choice(topics)
            + " briefly."
        )
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True
        )
        jobs.append(
            {"id": str(i), "prompt": prompt, "ids": ids, "limit": rng.choice([4, 8, 12, 16])}
        )
    return jobs
