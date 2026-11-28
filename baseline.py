"""Single-request greedy CPU baseline for TurboServe."""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


@torch.inference_mode()
def decode(model, input_ids, max_new_tokens, stop_ids):
    """Recompute the full prefix at every step and return new token IDs."""
    generated = []
    for _ in range(max_new_tokens):
        logits = model(input_ids=input_ids, use_cache=False).logits
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        generated.append(token.item())
        if generated[-1] in stop_ids:
            break
        input_ids = torch.cat((input_ids, token), dim=1)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--tokens", type=int, default=8, choices=range(1, 65), metavar="1..64")
    parser.add_argument("--check", action="store_true", help="Compare against Transformers generate")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True, return_tensors="pt"
    )
    if ids.shape[1] > 512:
        parser.error("The formatted prompt exceeds 512 tokens.")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    stops = model.generation_config.eos_token_id
    generated = decode(model, ids, args.tokens, stops if isinstance(stops, list) else [stops])
    if args.check:
        result = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                use_cache=False, max_new_tokens=args.tokens)
        expected = result[0, ids.shape[1]:].tolist()
        if generated != expected:
            raise RuntimeError(f"Token mismatch: baseline={generated}, reference={expected}")
        print(f"Reference match: {generated}")
    print(tokenizer.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()
