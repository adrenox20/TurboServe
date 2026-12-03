import http.client
import json
import socket
import struct
import threading
import tempfile
from pathlib import Path

from bulk_client import run_bulk
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from baseline import decode
from server import Service, handler_for
from turboserve import Engine


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [ord(c) % 31 for c in messages[0]["content"]]

    def decode(self, tokens, **kwargs):
        return " ".join(map(str, tokens))


class ServerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
            eos_token_id=None, pad_token_id=0,
        )).eval()

    def start(self, *, batch=2, waiting=4):
        self.engine = Engine(self.model, max_batch_size=batch, max_queue_size=waiting)
        self.service = Service(self.engine, Tokenizer(), worker_threads=1)
        self.addCleanup(self.service.close)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.service))
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.addCleanup(self.pool.shutdown)

    def call(self, method, path, data=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=15)
        self.addCleanup(connection.close)
        connection.request(method, path, body=data)
        response = connection.getresponse()
        self.addCleanup(response.close)
        return response

    def test_bulk_client_matches_serial_and_preserves_results(self):
        self.start()
        jobs = [dict(id=str(i), prompt=prompt, max_new_tokens=limit, arrival_seconds=0)
                for i, (prompt, limit) in enumerate([("a", 2), ("abc", 5), ("abcd", 3)])]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "results.jsonl"
            summary = run_bulk(jobs, f"http://127.0.0.1:{self.server.server_port}", output,
                               concurrency=3, max_retries=0)
            self.assertEqual(summary["completed"], 3)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            for row in rows:
                ids = self.service.tokenizer.apply_chat_template([{"content":row["prompt"]}])
                expected = decode(self.model, torch.tensor([ids]), row["max_new_tokens"], [], use_cache=True)
                self.assertEqual(row["tokens"], expected)
                self.assertGreaterEqual(row["latency_ms"], row["ttft_ms"])
                self.assertEqual(row["attempts"], 1)
            preserved = output.read_bytes()
            with self.assertRaises(FileExistsError):
                run_bulk(jobs, "http://127.0.0.1:1", output)
            self.assertEqual(output.read_bytes(), preserved)

    def test_playground_assets_and_status(self):
        self.start()
        response = self.call("GET", "/")
        self.assertEqual(response.status, 200)
        self.assertIn(b"shared decode batch", response.read())
        self.assertIn("frame-ancestors 'none'", response.getheader("Content-Security-Policy"))
        for path in ("/playground.js", "/playground.css"):
            response = self.call("GET", path)
            self.assertEqual(response.status, 200)
            self.assertTrue(response.read())
        response = self.call("GET", "/../server.py")
        self.assertEqual(response.status, 404)
        response.read()
        snapshot = json.loads(self.call("GET", "/status").read())
        self.assertEqual(snapshot["requests"], [])
        self.assertEqual(snapshot["metrics"]["kv_bytes"], 0)
        self.assertEqual(snapshot["limits"], dict(active=2, queued=4))
        # Run on the owning worker to inspect the queue before it advances.
        def inspect_queue():
            self.engine.submit("visible", [1, 2], 4)
            state = self.engine.request_states
            self.engine.cancel("visible")
            return state
        state = self.service._call(inspect_queue)
        self.assertEqual(state, [dict(request_id="visible", state="queued", generated=0,
                                     limit=4, prompt_tokens=2)])

    def generate(self, prompt, count):
        return self.call("POST", "/generate", json.dumps(dict(prompt=prompt, max_new_tokens=count)))

    def gated_forwards(self, count):
        # Hold real model calls briefly while a second HTTP thread posts a
        # command. This exercises step boundaries without relying on CPU speed.
        gates = [(threading.Event(), threading.Event()) for _ in range(count)]
        remaining = iter(gates)

        def block(_, args):
            gate = next(remaining, None)
            if gate:
                entered, resume = gate
                entered.set()
                if not resume.wait(10):
                    raise RuntimeError("test did not release forward")

        hook = self.model.register_forward_pre_hook(block)
        self.addCleanup(hook.remove)
        for entered, resume in gates:
            self.addCleanup(resume.set)
        return gates

    def await_commands(self, count):
        with self.service.condition:
            self.assertTrue(self.service.condition.wait_for(
                lambda: len(self.service.commands) >= count, timeout=5
            ))

    def metrics_after_release(self):
        deadline = time.monotonic() + 5
        while True:
            metrics = json.load(self.call("GET", "/metrics"))
            if metrics["streams"] == 0:
                return metrics
            if time.monotonic() > deadline:
                self.fail(f"streams did not drain: {metrics}")
            time.sleep(0.01)

    def test_concurrent_streams_are_isolated_and_batched(self):
        self.start()
        (entered, resume), = self.gated_forwards(1)
        first = self.generate("abc", 5)
        self.assertTrue(entered.wait(5))
        pending = self.pool.submit(self.generate, "d", 3)
        self.await_commands(1)
        resume.set()
        second = pending.result(timeout=10)
        ids = []
        for response, text, limit in [(first, "abc", 5), (second, "d", 3)]:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("Content-Type"), "application/x-ndjson")
            request_id = response.getheader("X-Request-ID")
            events = [json.loads(line) for line in response]
            self.assertEqual([e["request_id"] for e in events], [request_id] * limit)
            ids.append(request_id)
            tokens = [e["token_id"] for e in events]
            prompt = Tokenizer().apply_chat_template([{"content": text}])
            expected = decode(self.model, torch.tensor([prompt]), limit, [])
            self.assertEqual(tokens, expected)
            self.assertEqual([e["text"] for e in events],
                             [Tokenizer().decode(expected[:i+1]) for i in range(limit)])
            self.assertEqual([e["finished"] for e in events], [False] * (limit - 1) + [True])
            self.assertEqual(events[-1]["finish_reason"], "length")
        self.assertNotEqual(*ids)
        trace = json.load(self.call("GET", "/events"))
        self.assertTrue(any(e["event"] == "batch" and e["request_ids"] == ids for e in trace))
        metrics = self.metrics_after_release()
        self.assertEqual((metrics["completed"], metrics["cached_tokens"]), (2, 0))

    def test_overflow_and_cancellation_of_running_and_waiting_requests(self):
        self.start(batch=1, waiting=1)
        (first_entered, first_resume), (next_entered, next_resume) = self.gated_forwards(2)
        first = self.generate("x", 8)
        self.assertTrue(first_entered.wait(5))
        pending = self.pool.submit(self.generate, "long", 4)
        self.await_commands(1)
        overflow = self.generate("third", 2)
        self.assertEqual(overflow.status, 429)
        self.assertIn("full", json.load(overflow)["error"])
        first_resume.set()
        second = pending.result(timeout=10)
        self.assertTrue(next_entered.wait(5))
        ids = [r.getheader("X-Request-ID") for r in (first, second)]
        deletes = [self.pool.submit(self.call, "DELETE", "/requests/" + rid) for rid in ids]
        self.await_commands(2)
        next_resume.set()
        for deleted in deletes:
            response = deleted.result(timeout=10)
            self.assertEqual(response.status, 200)
            self.assertTrue(json.load(response)["cancelled"])
        for response, token_count in [(first, 2), (second, 0)]:
            events = [json.loads(line) for line in response]
            self.assertEqual(sum("token_id" in e for e in events), token_count)
            self.assertEqual(events[-1]["finish_reason"], "cancelled")
        self.assertEqual(self.call("DELETE", "/requests/" + ids[0]).status, 404)
        metrics = self.metrics_after_release()
        self.assertEqual((metrics["cancelled"], metrics["rejected"], metrics["kv_bytes"],
                          metrics["queued"], metrics["active"]), (2, 1, 0, 0, 0))

    def test_invalid_inputs_and_failed_forward_release_capacity(self):
        self.start(batch=1, waiting=1)
        for payload in ["{broken", "[]", '{"prompt": ""}',
                        '{"prompt": "a", "max_new_tokens": true}',
                        json.dumps({"prompt": "x" * 513})]:
            with self.subTest(payload=payload[:25]):
                self.assertEqual(self.call("POST", "/generate", payload).status, 400)
        self.assertEqual(self.call("GET", "/missing").status, 404)

        def fail(_, args):
            raise RuntimeError("model failed")

        hook = self.model.register_forward_pre_hook(fail)
        try:
            events = [json.loads(line) for line in self.generate("x", 4)]
        finally:
            hook.remove()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["finish_reason"], "error")
        self.assertEqual(events[0]["error"], "RuntimeError")
        recovered = [json.loads(line) for line in self.generate("retry", 2)]
        self.assertEqual(recovered[-1]["finish_reason"], "length")
        metrics = self.metrics_after_release()
        self.assertEqual((metrics["failed"], metrics["completed"], metrics["active"]), (1, 1, 0))

    def test_disconnected_reader_releases_active_request(self):
        self.start()
        (first_entered, first_resume), (next_entered, next_resume) = self.gated_forwards(2)
        # Abort the reader after its headers arrive, before the first token.
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=10) as client:
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            body = json.dumps({"prompt": "abandon", "max_new_tokens": 8}).encode()
            headers = f"POST /generate HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n".encode()
            client.sendall(headers + body)
            with http.client.HTTPResponse(client) as response:
                response.begin()
                self.assertEqual(response.status, 200)
                self.assertTrue(first_entered.wait(5))
        first_resume.set()
        with self.service.condition:
            self.assertTrue(self.service.condition.wait_for(
                lambda: self.service.commands or not self.service.streams, timeout=5
            ))
        next_resume.set()
        metrics = self.metrics_after_release()
        self.assertEqual((metrics["cancelled"], metrics["completed"], metrics["kv_bytes"]), (1, 0, 0))

    def test_shutdown_signals_stream_and_drains_state(self):
        self.start()
        (entered, resume), = self.gated_forwards(1)
        stream = self.generate("running", 8)
        self.assertTrue(entered.wait(5))
        closing = self.pool.submit(self.service.close)
        with self.service.condition:
            self.assertTrue(self.service.condition.wait_for(lambda: self.service.closed, timeout=5))
        resume.set()
        closing.result(timeout=10)
        events = [json.loads(line) for line in stream]
        self.assertEqual(events[-1]["finish_reason"], "cancelled")
        self.assertFalse(self.engine.has_work)
        self.assertFalse(self.service.streams)
        self.assertEqual(self.generate("later", 1).status, 503)
        self.assertEqual(self.call("GET", "/health").status, 503)
