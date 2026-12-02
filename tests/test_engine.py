import unittest
from collections import defaultdict
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from baseline import decode
from turboserve import Engine, QueueFull


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(41)
        cls.model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
            eos_token_id=None, pad_token_id=0,
        )).eval()

    def independent(self, ids, count):
        return decode(self.model, torch.tensor([ids]), count, [], use_cache=False)

    def test_heterogeneous_arrivals_match_independent_and_share_forwards(self):
        for policy in ("continuous", "fixed"):
            with self.subTest(policy=policy):
                engine = Engine(self.model, max_batch_size=2, policy=policy)
                jobs = dict(a=([2, 7, 0, 3], 6), b=([0], 2), c=([5, 8, 4], 3))
                shapes = []
                handle = self.model.register_forward_pre_hook(
                    lambda _, args, kwargs: shapes.append(tuple(kwargs["input_ids"].shape)),
                    with_kwargs=True,
                )
                emitted = defaultdict(list)
                try:
                    engine.submit("a", *jobs["a"])
                    for event in engine.step():
                        emitted[event["request_id"]].append(event["token_id"])
                    engine.submit("b", *jobs["b"])
                    engine.submit("c", *jobs["c"])
                    while engine.has_work:
                        for event in engine.step():
                            emitted[event["request_id"]].append(event["token_id"])
                finally:
                    handle.remove()
                self.assertIn((2, 1), shapes)
                for name, (prompt, limit) in jobs.items():
                    self.assertEqual(emitted[name], self.independent(prompt, limit))
                admitted = {e["request_id"]: e["tick"] for e in engine.trace
                            if e["event"] == "admitted"}
                self.assertEqual(admitted, {"a": 1, "b": 2, "c": 4} if policy == "continuous"
                                 else {"a": 1, "b": 7, "c": 7})
                self.assertEqual(engine.cache_stats["kv_bytes"], 0)

    def test_cancellation_compacts_cache_and_frees_request_ids(self):
        engine = Engine(self.model, max_batch_size=2, max_queue_size=2)
        engine.submit("short", [0], 3)
        engine.submit("long", [2, 0, 3, 4, 5], 4)
        first = engine.step()
        self.assertEqual(engine.cache_stats["cached_tokens"], 6)
        self.assertEqual(engine.cache_stats["allocated_token_slots"], 10)
        before = engine.cache_stats["kv_bytes"]
        engine.submit("queued", [3], 5)
        engine.submit("extra", [4], 2)
        with self.assertRaises(QueueFull):
            engine.submit("overflow", [2], 2)
        self.assertTrue(engine.cancel("queued"))
        self.assertFalse(engine.cancel("unknown"))
        self.assertTrue(engine.cancel("long"))
        self.assertEqual(engine.cache_stats["allocated_token_slots"], 1)
        self.assertEqual(engine.cache_stats["kv_bytes"] * 10, before)
        engine.submit("long", [7, 0, 8], 2)
        rest = []
        while engine.has_work:
            rest.extend(engine.step())
        short = [e["token_id"] for e in first + rest if e["request_id"] == "short"]
        self.assertEqual(short, self.independent([0], 3))
        self.assertEqual([e["token_id"] for e in rest if e["request_id"] == "long"],
                         self.independent([7, 0, 8], 2))
        self.assertFalse(engine.cancel("long"))
        self.assertEqual(engine.step(), [])

    def test_longer_arrival_and_mixed_eos_row_match_reference(self):
        prompts = ([1], [2], list(range(10, 27)))
        references = [self.independent(prompt, 5) for prompt in prompts]
        eos = references[1][0]
        self.assertNotIn(eos, references[0][:2])
        engine = Engine(self.model, max_batch_size=3, stop_ids=[eos])
        engine.submit("0", prompts[0], 5)
        events = engine.step()
        engine.submit("1", prompts[1], 5)
        engine.submit("2", prompts[2], 5)
        events.extend(engine.step())
        while engine.has_work:
            events.extend(engine.step())
        for i, reference in enumerate(references):
            expected = reference[:reference.index(eos) + 1] if eos in reference else reference
            observed = [e for e in events if e["request_id"] == str(i)]
            self.assertEqual([e["token_id"] for e in observed], expected)
            self.assertEqual(observed[-1]["finish_reason"], "eos" if eos in reference else "length")
        self.assertEqual(engine.cache_stats["allocated_token_slots"], 0)

    def test_retry_preserves_previous_state_after_second_forward_fails(self):
        engine = Engine(self.model, max_batch_size=2)
        engine.submit("resident", [1, 2], 3)
        tokens = engine.step()
        engine.submit("arrival", [3, 4], 2)
        before = engine.trace
        real_forward = self.model.forward

        def fail_on_prefill(**kw):
            if kw["past_key_values"] is None:
                raise RuntimeError("simulated prefill failure")
            return real_forward(**kw)

        with patch.object(self.model, "forward", side_effect=fail_on_prefill):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                engine.step()
        self.assertEqual(engine.trace, before)
        self.assertEqual(engine.cache_stats["cached_tokens"], 2)
        self.assertEqual(engine.queued_count, 1)
        while engine.has_work:
            tokens.extend(engine.step())
        for name, prompt, limit in [("resident", [1, 2], 3), ("arrival", [3, 4], 2)]:
            self.assertEqual([e["token_id"] for e in tokens if e["request_id"] == name],
                             self.independent(prompt, limit))

    def test_eos_precedes_length_and_trace_is_bounded(self):
        eos = self.independent([1], 1)[0]
        engine = Engine(self.model, stop_ids=[eos], trace_capacity=3)
        engine.submit("one", [1], 1)
        self.assertEqual(engine.step(), [
            dict(request_id="one", token_id=eos, finished=True, finish_reason="eos")
        ])
        self.assertFalse(engine.has_work)
        self.assertEqual([e["event"] for e in engine.trace], ["batch", "token", "finished"])
        self.assertEqual([e["seq"] for e in engine.trace], [3, 4, 5])

    def test_admission_validation(self):
        engine = Engine(self.model, max_context_tokens=5)
        for prompt, count in [([], 2), ([48], 1), ([1], 0), ([1], True),
                              ([1, 2, 3, 4], 2), ([1.0], 1), ([True], 1)]:
            with self.subTest(prompt=prompt, count=count), self.assertRaises(ValueError):
                engine.submit("bad", prompt, count)
        engine.submit("valid", [0, 1], 3)
        with self.assertRaisesRegex(ValueError, "already in use"):
            engine.submit("valid", [0], 1)
        engine.step()
        with self.assertRaisesRegex(ValueError, "already in use"):
            engine.submit("valid", [0], 1)
        self.assertTrue(engine.cancel("valid"))
        self.assertFalse(engine.has_work)

    def test_chunked_prefill_interleaves_and_preserves_parity(self):
        engine = Engine(self.model, max_batch_size=2, prefill_chunk_size=3)
        engine.submit("resident", [1, 2], 8)
        events = engine.step()
        engine.submit("long", list(range(3, 23)), 4)
        while engine.has_work:
            events.extend(engine.step())
        for name, prompt, budget in [("resident", [1, 2], 8), ("long", list(range(3, 23)), 4)]:
            self.assertEqual([e["token_id"] for e in events if e["request_id"] == name],
                             self.independent(prompt, budget))
        chunks = [e for e in engine.trace if e.get("phase") == "prefill_chunk"]
        self.assertEqual(len(chunks), 6)
        self.assertTrue(all(e["input_width"] <= 3 for e in chunks))
        self.assertEqual(engine.cache_stats["kv_bytes"], 0)

    def test_chunked_prefill_failure_retry_and_cancellation(self):
        engine = Engine(self.model, max_batch_size=2, prefill_chunk_size=2)
        engine.submit("long", [1, 2, 3, 4, 5], 3)
        self.assertEqual(engine.step(), [])
        before = engine.cache_stats.copy()
        with patch.object(self.model, "forward", side_effect=RuntimeError("failure")):
            with self.assertRaises(RuntimeError):
                engine.step()
        self.assertEqual(engine.cache_stats, before)
        events = []
        while engine.has_work:
            events.extend(engine.step())
        self.assertEqual([e["token_id"] for e in events], self.independent([1, 2, 3, 4, 5], 3))
        engine.submit("cancel", [1, 2, 3, 4, 5], 3)
        engine.step()
        self.assertEqual(engine.active_count, 1)
        self.assertTrue(engine.cancel("cancel"))
        self.assertFalse(engine.has_work)
        self.assertEqual(engine.cache_stats["kv_bytes"], 0)
