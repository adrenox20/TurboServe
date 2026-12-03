"""Local HTTP streaming server for TurboServe (standard library only)."""
import argparse
import json
import queue
import threading
import uuid
from pathlib import Path
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL, REVISION
from turboserve import Engine, QueueFull


class LocalHTTPServer(ThreadingHTTPServer):
    """Allow connection bursts without conflating TCP backlog with engine capacity."""

    request_queue_size = 128
    daemon_threads = True


class ServiceClosed(RuntimeError):
    """The service is draining or has stopped."""


class Service:
    """Run engine mutations on one worker and process commands between model steps."""

    def __init__(self, engine, tokenizer, *, worker_threads=None):
        if worker_threads is not None and (type(worker_threads) is not int or worker_threads < 1):
            raise ValueError("worker_threads must be a positive integer")
        self.engine = engine
        self.tokenizer = tokenizer
        self.tokenizer_lock = threading.Lock()
        self.condition = threading.Condition()
        self.commands = []
        self.slots = threading.BoundedSemaphore(engine.max_batch_size + engine.max_queue_size)
        self.streams = {}
        self.counters = dict(submitted=0, completed=0, cancelled=0, rejected=0, failed=0)
        self.closed = False
        self.worker_threads = worker_threads
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _call(self, fn, *args):
        result = Future()
        with self.condition:
            if self.closed:
                raise ServiceClosed("service is shutting down")
            self.commands.append((fn, args, result))
            self.condition.notify()
        return result.result()

    def submit(self, prompt, limit):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
            raise ValueError("prompt must be a nonempty string of at most 8192 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 64:
            raise ValueError("max_new_tokens must be an integer from 1 to 64")
        if self.closed:
            raise ServiceClosed("service is shutting down")
        # Reserve capacity before tokenization or waiting for the worker.
        if not self.slots.acquire(blocking=False):
            with self.condition:
                self.counters["rejected"] += 1
            raise QueueFull("request capacity is full")
        try:
            with self.tokenizer_lock:
                ids = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], add_generation_prompt=True
                )
            if len(ids) > 512:
                raise ValueError("formatted prompt exceeds 512 tokens")
            return self._call(self._accept, ids, limit)
        except Exception:
            self.slots.release()
            raise

    def text(self, tokens):
        with self.tokenizer_lock:
            return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def _accept(self, ids, limit):
        request_id = uuid.uuid4().hex
        try:
            self.engine.submit(request_id, ids, limit)
        except QueueFull:
            with self.condition:
                self.counters["rejected"] += 1
            raise
        # Each token is delivered once. One extra slot permits terminal errors
        # or cancellation even if the HTTP reader has stalled.
        stream = queue.Queue(maxsize=limit + 1)
        self.streams[request_id] = stream
        self.counters["submitted"] += 1
        return request_id, stream

    def _cancel(self, request_id):
        if not self.engine.cancel(request_id):
            return False
        self.counters["cancelled"] += 1
        self.streams[request_id].put_nowait(
            dict(request_id=request_id, finished=True, finish_reason="cancelled")
        )
        return True

    def cancel(self, request_id):
        return self._call(self._cancel, request_id)

    def _release(self, request_id):
        self._cancel(request_id)
        if self.streams.pop(request_id, None) is not None:
            self.slots.release()

    def release(self, request_id):
        try:
            self._call(self._release, request_id)
        except ServiceClosed:
            pass

    def snapshot(self):
        return self._call(self._snapshot)

    def _snapshot(self):
        return dict(
            **self.counters, active=self.engine.active_count,
            queued=self.engine.queued_count, streams=len(self.streams),
            **self.engine.cache_stats,
        )

    def playground_snapshot(self):
        return self._call(lambda: dict(
            metrics=self._snapshot(), requests=self.engine.request_states,
            limits=dict(active=self.engine.max_batch_size, queued=self.engine.max_queue_size),
            model=MODEL, revision=REVISION, policy=self.engine.policy,
            prefill_chunk_size=self.engine.prefill_chunk_size,
        ))

    def events(self):
        return self._call(lambda: self.engine.trace)

    def _advance(self):
        try:
            events = self.engine.step()
        except Exception as error:
            for request_id, stream in self.streams.items():
                if self.engine.cancel(request_id):
                    self.counters["failed"] += 1
                    stream.put_nowait(dict(request_id=request_id, finished=True,
                                           finish_reason="error", error=type(error).__name__))
            return
        for event in events:
            self.streams[event["request_id"]].put_nowait(event)
            if event["finished"]:
                self.counters["completed"] += 1

    def _run(self):
        if self.worker_threads is not None:
            torch.set_num_threads(self.worker_threads)
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.commands or self.engine.has_work)
                commands, self.commands = self.commands, []
                closing = self.closed
            if closing:
                for _, _, result in commands:
                    result.set_exception(ServiceClosed("service is shutting down"))
                for request_id in list(self.streams):
                    self._release(request_id)
                return
            for fn, args, result in commands:
                try:
                    value = fn(*args)
                except Exception as error:
                    result.set_exception(error)
                else:
                    result.set_result(value)
            if self.engine.has_work:
                self._advance()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.worker.join()


def handler_for(service):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def log_message(self, format, *args):
            pass

        def json_response(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            assets = {"/": ("index.html", "text/html; charset=utf-8"),
                      "/playground.js": ("playground.js", "text/javascript; charset=utf-8"),
                      "/playground.css": ("playground.css", "text/css; charset=utf-8")}
            if self.path in assets:
                name, content_type = assets[self.path]
                body = (Path(__file__).parent / "playground" / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                if service.closed:
                    return self.json_response(503, {"status": "stopped"})
                return self.json_response(200, {"status": "ready", "model": MODEL})
            try:
                if self.path == "/status":
                    return self.json_response(200, service.playground_snapshot())
                if self.path == "/metrics":
                    return self.json_response(200, service.snapshot())
                if self.path == "/events":
                    return self.json_response(200, service.events())
            except ServiceClosed as error:
                return self.json_response(503, {"error": str(error)})
            self.json_response(404, {"error": "unknown endpoint"})

        def do_DELETE(self):
            prefix = "/requests/"
            if not self.path.startswith(prefix):
                return self.json_response(404, {"error": "unknown endpoint"})
            try:
                cancelled = service.cancel(self.path[len(prefix):])
            except ServiceClosed as error:
                return self.json_response(503, {"error": str(error)})
            self.json_response(200 if cancelled else 404, {"cancelled": cancelled})

        def do_POST(self):
            if self.path != "/generate":
                return self.json_response(404, {"error": "unknown endpoint"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 32768:
                    raise ValueError("body length must be from 1 to 32768 bytes")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("body must be a JSON object")
                request_id, stream = service.submit(
                    payload.get("prompt"), payload.get("max_new_tokens", 32)
                )
            except QueueFull as error:
                return self.json_response(429, {"error": str(error)})
            except (ValueError, TypeError) as error:
                return self.json_response(400, {"error": str(error)})
            except RuntimeError as error:
                return self.json_response(503, {"error": str(error)})
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("X-Request-ID", request_id)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                tokens = []
                while True:
                    event = stream.get()
                    if "token_id" in event:
                        tokens.append(event["token_id"])
                        event = dict(event, text=service.text(tokens))
                    self.wfile.write((json.dumps(event) + "\n").encode())
                    self.wfile.flush()
                    if event["finished"]:
                        break
            except OSError:
                pass
            finally:
                service.release(request_id)
                self.close_connection = True
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--prefill-chunk-size", type=int, default=None, help="Opt-in per-step prompt token cap (one prefill request at a time)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    stop_ids = model.generation_config.eos_token_id
    engine = Engine(model, max_batch_size=4, max_queue_size=16,
                    max_context_tokens=576, prefill_chunk_size=args.prefill_chunk_size, stop_ids=stop_ids if isinstance(stop_ids, list) else [stop_ids])
    service = Service(engine, tokenizer, worker_threads=args.threads)
    server = LocalHTTPServer(("127.0.0.1", args.port), handler_for(service))
    print(f"TurboServe ready at http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()
