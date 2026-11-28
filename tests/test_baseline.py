import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from baseline import decode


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
