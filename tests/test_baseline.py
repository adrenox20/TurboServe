import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from baseline import decode, reference_decode


class BaselineTest(unittest.TestCase):
    def test_reference_and_early_stop(self):
        torch.manual_seed(7)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, eos_token_id=None, pad_token_id=0)).eval()
        prompt = torch.tensor([[1, 2, 3]])
        expected = model.generate(prompt, max_new_tokens=4, do_sample=False,
                                  use_cache=False)[0, 3:].tolist()
        self.assertEqual(decode(model, prompt, 4, []), expected)
        self.assertEqual(decode(model, prompt, 4, [expected[0]]), expected[:1])


    def test_cached_parity_and_request_isolation(self):
        torch.manual_seed(19)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            eos_token_id=None, pad_token_id=0,
        )).eval()
        for prompt in [torch.tensor([[1]]), torch.tensor([[1, 2, 3, 4]]),
                       torch.tensor([[1]])]:
            for length in [0, 1, 8]:
                with self.subTest(prompt=prompt.tolist(), length=length):
                    expected = decode(model, prompt, length, [])
                    self.assertEqual(decode(model, prompt, length, [], use_cache=True), expected)
                    if expected:
                        self.assertEqual(
                            decode(model, prompt, length, [expected[0]], use_cache=True),
                            expected[:1],
                        )

    def test_cache_processes_only_new_tokens(self):
        torch.manual_seed(7)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        )).eval()
        lengths = []
        def record_inputs(module, args, kwargs):
            lengths.append(kwargs["input_ids"].shape[1])
        handle = model.register_forward_pre_hook(record_inputs, with_kwargs=True)
        try:
            decode(model, torch.tensor([[1, 2, 3]]), 4, [], use_cache=True)
        finally:
            handle.remove()
        self.assertEqual(lengths, [3, 1, 1, 1])

    def test_reference_ignores_checkpoint_penalties(self):
        torch.manual_seed(23)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            eos_token_id=None, pad_token_id=0,
        )).eval()
        model.generation_config.repetition_penalty = 100.0
        model.generation_config.no_repeat_ngram_size = 1
        prompt = torch.tensor([list(range(1, 32))])
        expected = decode(model, prompt, 8, [])
        self.assertEqual(reference_decode(model, prompt, 8, None), expected)
        self.assertEqual(decode(model, prompt, 8, [], use_cache=True), expected)
