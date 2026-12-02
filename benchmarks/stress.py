"""Sustained real-model HTTP load, rejection accounting and disconnect cleanup."""

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL, REVISION
from benchmarks.common import machine_state
from server import Service, handler_for
from turboserve import Engine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=180)
    p.add_argument("--clients", type=int, default=50)
    args = p.parse_args()
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32
    ).eval()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    engine = Engine(model, max_batch_size=4, max_queue_size=16, max_context_tokens=576, stop_ids=())
    service = Service(engine, tok, worker_threads=4)

    class LoadServer(ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True

    server = LoadServer(("127.0.0.1", 0), handler_for(service))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    start = time.perf_counter()
    deadline = start + args.seconds
    barrier = threading.Barrier(args.clients)
    observations = []
    lock = threading.Lock()
    samples = []

    def worker(index):
        barrier.wait()
        attempt = 0
        while time.perf_counter() < deadline:
            attempt += 1
            status = None
            terminal = None
            disconnected = False
            error = None
            payload = json.dumps(
                {"prompt": "Explain how a queue works.", "max_new_tokens": 16}
            ).encode()
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(
                        url + "/generate",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                    ),
                    timeout=120,
                ) as response:
                    status = response.status
                    for line in response:
                        event = json.loads(line)
                        # Every fifth client deliberately abandons alternating streams.
                        if index % 5 == 0 and attempt % 2 == 0:
                            disconnected = True
                            break
                        if event.get("finished"):
                            terminal = event.get("finish_reason")
            except urllib.error.HTTPError as e:
                status = e.code
            except Exception as e:
                error = type(e).__name__
            with lock:
                observations.append(
                    {
                        "client": index,
                        "status": status,
                        "terminal": terminal,
                        "disconnect": disconnected,
                        "error": error,
                    }
                )
            if status == 429:
                time.sleep(0.1)

    initial = machine_state()
    try:
        with ThreadPoolExecutor(max_workers=args.clients) as pool:
            futures = [pool.submit(worker, i) for i in range(args.clients)]
            while not all(f.done() for f in futures):
                samples.append(service.snapshot())
                time.sleep(0.25)
            for f in futures:
                f.result()
        for _ in range(200):
            final = service.snapshot()
            if not any(final[k] for k in ["active", "queued", "streams", "kv_bytes"]):
                break
            time.sleep(0.1)
        assert all(final[k] == 0 for k in ["active", "queued", "streams", "kv_bytes"]), final
        assert all(s["active"] <= 4 and s["queued"] <= 16 and s["streams"] <= 20 for s in samples)
        assert final["rejected"] == sum(o["status"] == 429 for o in observations)
        assert not any(o["error"] or o["status"] not in (200, 429) for o in observations)
        assert all(
            o["disconnect"] or o["terminal"] == "length" for o in observations if o["status"] == 200
        )
        result = {
            "model": MODEL,
            "revision": REVISION,
            "seconds_requested": args.seconds,
            "elapsed_seconds": time.perf_counter() - start,
            "clients": args.clients,
            "machine_start": initial,
            "machine_end": machine_state(),
            "counts": {
                str(code): sum(o["status"] == code for o in observations) for code in [200, 429]
            },
            "deliberate_disconnects": sum(o["disconnect"] for o in observations),
            "final": final,
            "peak_sampled": {
                k: max(s[k] for s in samples) for k in ["active", "queued", "streams", "kv_bytes"]
            },
            "observations": observations,
            "note": "50 client loops, 100ms backoff after 429. Rejection count equals server counter; occupancy bounded by 4 active + 16 queued. Exact rejection rate depends on arrivals and service time, not queue size alone. Graceful completions and deliberate disconnects; failure injection is covered separately by unit tests.",
        }
        Path("results/http-stress.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=2),
            flush=True,
        )
    finally:
        server.shutdown()
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()
