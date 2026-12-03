"""Verify completed HTTP bulk outputs against independent serial cached decoding."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL, REVISION, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty results or duplicate IDs")
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32
    ).eval()
    eos = model.generation_config.eos_token_id
    stop = eos if isinstance(eos, list) else [eos]
    failures = []
    for row in rows:
        if row["status"] != "completed":
            failures.append(dict(id=row["id"], reason="request did not complete"))
            continue
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], add_generation_prompt=True
        )
        expected = decode(model, torch.tensor([ids]), row["max_new_tokens"], stop, use_cache=True)
        if expected != row["tokens"]:
            failures.append(dict(id=row["id"], reason="token mismatch", expected=expected))
    report = dict(
        model=MODEL,
        revision=REVISION,
        checked=len(rows),
        passed=len(rows) - len(failures),
        failures=failures,
    )
    output = args.results.with_suffix(args.results.suffix + ".parity.json")
    with output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
