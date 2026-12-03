import io
import json
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from baseline import decode
from benchmarks.bulk import analyze, arrivals_for, digest, read_runs, write_json
from benchmarks.credible import run
from bulk_client import load_jobs, perform


class BulkTest(unittest.TestCase):
    def test_validation_and_arrival_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "jobs.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        dict(id="b", prompt="later", arrival_seconds=2),
                        dict(id="a", prompt="first", arrival_seconds=0),
                    ]
                )
            )
            self.assertEqual([j["id"] for j in load_jobs(path)], ["a", "b"])
            for bad in [
                dict(prompt="a", max_new_tokens=True),
                dict(prompt=""),
                dict(prompt="x", arrival_seconds=float("nan")),
            ]:
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_jobs(path)

    def test_capacity_retries_are_bounded_and_recorded(self):
        def reject(*args, **kwargs):
            raise urllib.error.HTTPError("http://localhost", 429, "busy", {}, io.BytesIO(b"busy"))

        with patch("bulk_client.urllib.request.urlopen", side_effect=reject):
            result = perform(
                dict(id="a", prompt="hello", max_new_tokens=2, arrival_seconds=0),
                "http://localhost",
                time.perf_counter(),
                1,
                2,
                0,
            )
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["rejections_429"], 3)
        self.assertEqual(result["tokens"], [])

    def test_windowed_policies_match_reference_and_measure_cache(self):
        torch.manual_seed(14)
        torch.set_num_threads(1)
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                max_position_embeddings=128,
                eos_token_id=None,
                pad_token_id=0,
            )
        ).eval()
        jobs = [dict(id=str(i), ids=list(range(1, i + 3)), limit=i + 2) for i in range(4)]
        expected = {
            j["id"]: decode(model, torch.tensor([j["ids"]]), j["limit"], [], use_cache=True)
            for j in jobs
        }
        for mode in ["serial", "fixed", "continuous", "transformers"]:
            stats, records = run(
                model,
                jobs,
                [0] * len(jobs),
                mode,
                max_outstanding=2,
                measure_transformers_cache=True,
            )
            self.assertGreater(stats["peak_resident_kv_bytes"], 0)
            for row in records:
                self.assertEqual(row["tokens"], expected[row["id"]])
        self.assertEqual(len(model._forward_hooks), 0)

    def test_saved_runs_reject_truncation_and_wrong_manifest(self):
        protocol = json.loads(Path("benchmarks/bulk-protocol.json").read_text())
        protocol["requests"] = 1
        manifest = dict(protocol=protocol, jobs=[dict(id="a", ids=[1], limit=1)])
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            (output / "runs").mkdir()
            write_json(output / "manifest.json", manifest)
            write_json(output / "reference.json", {"a": [2]})
            entry = dict(
                repeat=0,
                regime="steady",
                mode="serial",
                parity_comparisons=1,
                elapsed_seconds=1,
                throughput=1,
                p50_latency_ms=1,
                p95_latency_ms=1,
                p95_ttft_ms=1,
                peak_resident_kv_bytes=8,
            )
            saved = dict(
                manifest_sha256=digest(output / "manifest.json"),
                run=entry,
                requests=[dict(id="a", tokens=[2])],
            )
            path = output / "runs/00-steady-serial.json"
            write_json(path, saved)
            original = path.read_bytes()
            self.assertEqual(read_runs(output, manifest), [entry])
            self.assertEqual(path.read_bytes(), original)
            saved["requests"] = []
            write_json(path, saved)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                read_runs(output, manifest)
            saved["manifest_sha256"] = "wrong"
            write_json(path, saved)
            with self.assertRaisesRegex(ValueError, "another manifest"):
                read_runs(output, manifest)

    def test_paired_analysis_requires_complete_study(self):
        protocol = json.loads(Path("benchmarks/bulk-protocol.json").read_text())
        protocol.update(
            repeats=2, requests=1, regimes={"saturated": protocol["regimes"]["saturated"]}
        )
        entries = []
        for repeat in range(2):
            for mode in protocol["policies"]:
                value = 10 if mode == "continuous" else 20
                entries.append(
                    dict(
                        repeat=repeat,
                        regime="saturated",
                        mode=mode,
                        parity_comparisons=1,
                        elapsed_seconds=value,
                        throughput=100 / value,
                        p50_latency_ms=value,
                        p95_latency_ms=value,
                        p95_ttft_ms=value,
                        peak_resident_kv_bytes=value,
                    )
                )
        self.assertIsNone(analyze({"protocol": protocol}, entries[:-1])["primary_success"])
        result = analyze({"protocol": protocol}, entries)
        self.assertTrue(result["primary_success"])
        fixed = next(r for r in result["paired_comparisons"] if r["baseline"] == "fixed")
        self.assertEqual(fixed["elapsed_seconds"]["samples"], [-10, -10])
        with self.assertRaises(ValueError):
            analyze({"protocol": protocol}, entries + entries[:1])
        self.assertEqual(arrivals_for(protocol, "saturated", 4), [0, 0, 0, 0])
