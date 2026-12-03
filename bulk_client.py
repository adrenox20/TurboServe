"""Submit a JSONL prompt file to a local TurboServe server and retain every outcome."""

import argparse
import concurrent.futures
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


def load_jobs(path):
    jobs, seen = [], set()
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"line {number}: expected an object")
        request_id = row.get("id", str(number))
        prompt, limit = row.get("prompt"), row.get("max_new_tokens", 32)
        arrival = row.get("arrival_seconds", 0)
        if not isinstance(request_id, str) or not request_id or request_id in seen:
            raise ValueError(f"line {number}: id must be a unique nonempty string")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
            raise ValueError(f"line {number}: prompt must contain 1–8192 characters")
        if type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError(f"line {number}: max_new_tokens must be 1–64")
        if type(arrival) not in (int, float) or not math.isfinite(arrival) or arrival < 0:
            raise ValueError(f"line {number}: arrival_seconds must be finite and nonnegative")
        seen.add(request_id)
        jobs.append(
            dict(id=request_id, prompt=prompt, max_new_tokens=limit, arrival_seconds=arrival)
        )
    if not jobs:
        raise ValueError("input has no prompts")
    return sorted(jobs, key=lambda job: job["arrival_seconds"])


def perform(job, base_url, begin, timeout, max_retries, retry_delay):
    scheduled = begin + job["arrival_seconds"]
    time.sleep(max(0, scheduled - time.perf_counter()))
    started = time.perf_counter()
    result = dict(
        id=job["id"],
        prompt=job["prompt"],
        max_new_tokens=job["max_new_tokens"],
        arrival_seconds=job["arrival_seconds"],
        client_queue_ms=(started - scheduled) * 1000,
        server_request_id=None,
        status="error",
        attempts=0,
        rejections_429=0,
        tokens=[],
        text="",
        ttft_ms=None,
        finish_reason=None,
    )
    try:
        for attempt in range(max_retries + 1):
            result["attempts"] += 1
            request = urllib.request.Request(
                base_url + "/generate",
                method="POST",
                headers={"Content-Type": "application/json"},
                data=json.dumps(
                    {"prompt": job["prompt"], "max_new_tokens": job["max_new_tokens"]}
                ).encode(),
            )
            try:
                response = urllib.request.urlopen(request, timeout=timeout)
            except urllib.error.HTTPError as error:
                result["http_status"] = error.code
                message = error.read().decode(errors="replace")
                error.close()
                if error.code == 429:
                    result["rejections_429"] += 1
                    if attempt < max_retries:
                        time.sleep(retry_delay)
                        continue
                    result["status"] = "rejected"
                result["error"] = message
                break
            with response:
                result["http_status"] = response.status
                result["server_request_id"] = response.headers.get("X-Request-ID")
                terminal = False
                for line in response:
                    event = json.loads(line)
                    if event.get("request_id") != result["server_request_id"]:
                        raise ValueError("stream request ID changed")
                    if "token_id" in event:
                        if result["ttft_ms"] is None:
                            result["ttft_ms"] = (time.perf_counter() - scheduled) * 1000
                        result["tokens"].append(event["token_id"])
                        result["text"] = event.get("text", "")
                    if event.get("finished"):
                        terminal = True
                        result["finish_reason"] = event.get("finish_reason")
                        result["status"] = (
                            "completed"
                            if event.get("finish_reason") in ("eos", "length")
                            else event.get("finish_reason", "error")
                        )
                        if event.get("error"):
                            result["error"] = event["error"]
                        break
                if not terminal:
                    raise ValueError("stream ended without a terminal event")
            break
    except Exception as error:
        result["status"] = "error"
        result["error"] = str(error)
    finally:
        # A truncated/failed stream may leave an accepted request running.
        if result["status"] == "error" and result["server_request_id"]:
            try:
                request = urllib.request.Request(
                    base_url + "/requests/" + result["server_request_id"], method="DELETE"
                )
                with urllib.request.urlopen(request, timeout=timeout):
                    pass
            except Exception:
                pass
    result["latency_ms"] = (time.perf_counter() - scheduled) * 1000
    result["output_tokens"] = len(result["tokens"])
    return result


def run_bulk(
    jobs, base_url, output, *, concurrency=8, timeout=120, max_retries=10, retry_delay=0.25
):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of existing results.
    with output.open("x") as stream:
        begin = time.perf_counter()
        records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(
                    perform, job, base_url.rstrip("/"), begin, timeout, max_retries, retry_delay
                )
                for job in jobs
            ]
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                records.append(record)
        elapsed = time.perf_counter() - begin
    completed = [r for r in records if r["status"] == "completed"]
    latencies = sorted(r["latency_ms"] for r in completed)

    def percentile(q):
        if not latencies:
            return None
        x = (len(latencies) - 1) * q
        lo = int(x)
        return latencies[lo] + (latencies[min(lo + 1, len(latencies) - 1)] - latencies[lo]) * (
            x - lo
        )

    summary = dict(
        requests=len(records),
        completed=len(completed),
        unsuccessful=len(records) - len(completed),
        concurrency=concurrency,
        elapsed_seconds=elapsed,
        completed_output_tokens_per_second=sum(r["output_tokens"] for r in completed) / elapsed,
        p50_completed_latency_ms=percentile(0.5),
        p95_completed_latency_ms=percentile(0.95),
        rejections_429=sum(r["rejections_429"] for r in records),
        timing="From scheduled arrival, including client queue and 429 backoff; loading excluded. Latency percentiles cover completed requests only. All outcomes retained.",
    )
    output.with_suffix(output.suffix + ".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-retries", type=int, default=10)
    parser.add_argument("--retry-delay", type=float, default=0.25)
    args = parser.parse_args()
    if (
        args.concurrency < 1
        or args.concurrency > 128
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
        or args.max_retries < 0
        or not math.isfinite(args.retry_delay)
        or args.retry_delay < 0
    ):
        parser.error("use 1–128 clients, positive timeout, and nonnegative retries/backoff")
    if urlparse(args.url).scheme not in ("http", "https"):
        parser.error("URL must use http or https")
    summary = run_bulk(
        load_jobs(args.input),
        args.url,
        args.output,
        concurrency=args.concurrency,
        timeout=args.timeout,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
    )
    print(json.dumps(summary, indent=2))
    if summary["unsuccessful"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
