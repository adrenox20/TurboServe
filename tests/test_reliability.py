"""Small failure/recovery checks; these never execute the production workload."""

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from benchmarks.bulk import digest, execute, source_hashes, write_json
from bulk_client import perform


class Response(io.BytesIO):
    status = 200
    headers = {"X-Request-ID": "test-request"}


class ReliabilityTest(unittest.TestCase):
    def test_broken_streams_preserve_partial_tokens_and_cancel(self):
        first = (
            json.dumps(dict(request_id="test-request", token_id=3, text="hello", finished=False))
            + "\n"
        )
        for ending in [
            "",
            "not-json\n",
            json.dumps(dict(request_id="wrong", finished=True)) + "\n",
        ]:
            with self.subTest(ending=ending):
                with patch(
                    "bulk_client.urllib.request.urlopen",
                    side_effect=[Response((first + ending).encode()), Response(b"{}")],
                ) as opened:
                    result = perform(
                        dict(id="a", prompt="hello", max_new_tokens=4, arrival_seconds=0),
                        "http://localhost",
                        time.perf_counter(),
                        1,
                        0,
                        0,
                    )
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["tokens"], [3])
                self.assertEqual(result["text"], "hello")
                self.assertEqual(opened.call_args_list[-1].args[0].get_method(), "DELETE")

    def test_connection_timeout_is_not_retried(self):
        with patch(
            "bulk_client.urllib.request.urlopen", side_effect=TimeoutError("timed out")
        ) as opened:
            result = perform(
                dict(id="a", prompt="hello", max_new_tokens=4, arrival_seconds=0),
                "http://localhost",
                time.perf_counter(),
                1,
                10,
                0,
            )
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(opened.call_count, 1)
        self.assertIsNone(result["ttft_ms"])

    def test_tiny_study_interrupts_resumes_and_skips_saved_runs(self):
        torch.manual_seed(41)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                max_position_embeddings=64,
                eos_token_id=None,
                pad_token_id=0,
            )
        ).eval()
        protocol = json.loads(Path("benchmarks/bulk-protocol.json").read_text())
        protocol.update(
            requests=2,
            repeats=2,
            threads=1,
            regimes={"saturated": {"interval_seconds": 0, "max_outstanding": 2}},
        )
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            (output / "runs").mkdir()
            protocol_path = output / "protocol.json"
            write_json(protocol_path, protocol)
            manifest = dict(
                protocol=protocol,
                protocol_sha256=digest(protocol_path),
                source_hashes=source_hashes(),
                jobs=[dict(id="a", ids=[1, 2], limit=2), dict(id="b", ids=[3, 4, 5], limit=3)],
            )
            write_json(output / "manifest.json", manifest)
            with (
                patch("benchmarks.bulk.PROTOCOL", protocol_path),
                patch("benchmarks.bulk.machine_state", return_value={"test_fixture": True}),
                patch(
                    "transformers.AutoModelForCausalLM.from_pretrained", return_value=model
                ) as loader,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                execute(output, 1)
                first = next((output / "runs").glob("*.json"))
                preserved = first.read_bytes()
                from benchmarks.credible import run

                calls = 0

                def interrupted(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 5:  # Four unmeasured policy warmups, then interruption.
                        raise KeyboardInterrupt()
                    return run(*args, **kwargs)

                with patch("benchmarks.credible.run", side_effect=interrupted):
                    with self.assertRaises(KeyboardInterrupt):
                        execute(output, None)
                self.assertEqual(first.read_bytes(), preserved)
                self.assertEqual(len(list((output / "runs").glob("*.json"))), 1)
                execute(output, None)
                self.assertEqual(first.read_bytes(), preserved)
                files = {p.name: p.read_bytes() for p in (output / "runs").glob("*.json")}
                self.assertEqual(len(files), 8)
                summary = json.loads((output / "summary.json").read_text())
                self.assertEqual(summary["status"], "complete")
                self.assertEqual(summary["parity_comparisons"], 16)
                count = loader.call_count
                execute(output, None)
                self.assertEqual(loader.call_count, count)
                self.assertEqual(
                    files, {p.name: p.read_bytes() for p in (output / "runs").glob("*.json")}
                )
