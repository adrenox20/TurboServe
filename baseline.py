"""Single-request greedy CPU baseline for TurboServe."""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


@torch.inference_mode()
def decode(model, input_ids, max_new_tokens, stop_ids, *, use_cache=False):
    """Return greedy token IDs for one unpadded request, optionally reusing KV state."""
    generated = []
    past_key_values = None
    for _ in range(max_new_tokens):
        output = model(input_ids=input_ids, use_cache=use_cache,
                       past_key_values=past_key_values)
        token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated.append(token.item())
        if generated[-1] in stop_ids:
            break
        if use_cache:
            past_key_values = output.past_key_values
            input_ids = token
        else:
            input_ids = torch.cat((input_ids, token), dim=1)
    return generated


@torch.inference_mode()
def reference_decode(model, input_ids, max_new_tokens, stop_ids):
    """Compare plain greedy decoding without checkpoint-specific score penalties."""
    config = GenerationConfig(
        do_sample=False,
        use_cache=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=stop_ids,
        pad_token_id=model.generation_config.pad_token_id,
    )
    result = model.generate(
        input_ids,
        attention_mask=torch.ones_like(input_ids),
        generation_config=config,
        use_model_defaults=False,
    )
    return result[0, input_ids.shape[1]:].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--tokens", type=int, default=8, choices=range(1, 65), metavar="1..64")
    parser.add_argument("--check", action="store_true", help="Compare against Transformers generate")
    parser.add_argument("--cache", action="store_true", help="Reuse KV state after prompt prefill")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True, return_tensors="pt"
    )
    if ids.shape[1] > 512:
        parser.error("The formatted prompt exceeds 512 tokens.")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    stops = model.generation_config.eos_token_id
    stop_ids = stops if isinstance(stops, list) else [stops]
    generated = decode(model, ids, args.tokens, stop_ids, use_cache=args.cache)
    if args.check:
        expected = reference_decode(model, ids, args.tokens, stops)
        if generated != expected:
            raise RuntimeError(f"Token mismatch: baseline={generated}, reference={expected}")
        alternative = decode(model, ids, args.tokens, stop_ids, use_cache=not args.cache)
        if generated != alternative:
            raise RuntimeError(f"Cache mismatch: selected={generated}, alternative={alternative}")
        print(f"Cached, uncached and reference match: {generated}")
    print(tokenizer.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()
