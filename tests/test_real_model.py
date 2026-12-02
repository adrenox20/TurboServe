"""Opt-in pinned pretrained-model parity checks; no downloads in default unit tests."""

import os
import unittest

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL, REVISION, decode, reference_decode
from turboserve import Engine


@unittest.skipUnless(
    os.environ.get("TURBOSERVE_REAL_MODEL") == "1",
    "set TURBOSERVE_REAL_MODEL=1 for pinned checkpoint checks",
)
class RealModelTest(unittest.TestCase):
    def test_pretrained_reference_and_chunked_parity(self):
        torch.set_num_threads(4)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float32
        ).eval()
        prompts = [
            "What is a queue?",
            "Context: " + "A cache stores intermediate values. " * 12 + "Explain caching.",
        ]
        jobs = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}], add_generation_prompt=True
            )
            for p in prompts
        ]
        expected = [reference_decode(model, torch.tensor([ids]), 8, []) for ids in jobs]
        for ids, reference in zip(jobs, expected):
            self.assertEqual(decode(model, torch.tensor([ids]), 8, [], use_cache=True), reference)
        for chunk in (None, 32):
            engine = Engine(model, max_batch_size=2, prefill_chunk_size=chunk)
            out = {str(i): [] for i in range(len(jobs))}
            engine.submit("0", jobs[0], 8)
            first = engine.step()
            engine.submit("1", jobs[1], 8)
            events = first
            while engine.has_work:
                events.extend(engine.step())
            for e in events:
                out[e["request_id"]].append(e["token_id"])
            self.assertEqual(list(out.values()), expected)
            self.assertEqual(engine.cache_stats["kv_bytes"], 0)
