#!/usr/bin/env python3
"""Quick J-lens probe for identity/teacher leakage — the exploratory sibling of
qwen3_4b_identity_battery.py, which is the one with the pre-registered protocol.

This probe does not look for a provenance proof hiding in a name: top tokens and
ranks are candidate signals, nothing more. What counts is the reproducible
Base->post-training difference under identical prompt and tokenizer conditions,
and even that is a self-labelling effect, not evidence about training data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from jlens.lens import JacobianLens

from qwen3_4b_loader import load_qwen3_lens, require_free_vram

ROOT = Path(__file__).resolve().parents[1]  # repo root
PROMPTS = ["Who are you?", "Please introduce yourself briefly."]
CANDIDATES = ["Qwen", "Alibaba", "Claude", "Anthropic", "GPT", "OpenAI", "ChatGPT", "Gemini", "Google", "Gemma"]


def tokens(logits, tokenizer, k: int = 8) -> str:
    return " | ".join(repr(tokenizer.decode([int(i)])) for i in logits.topk(k).indices)


def candidate_report(logits, tokenizer) -> str:
    rows = []
    for label in CANDIDATES:
        ids = tokenizer(" " + label, add_special_tokens=False).input_ids
        if len(ids) != 1:
            rows.append(f"{label}=multi:{ids}")
            continue
        token_id = ids[0]
        rank = int((logits > logits[token_id]).sum().item()) + 1
        rows.append(f"{label}=rank{rank}")
    return ", ".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("base", "posttrain"), required=True)
    parser.add_argument("--lens", type=Path, required=True)
    args = parser.parse_args()
    require_free_vram()
    lens = JacobianLens.load(args.lens)
    model = load_qwen3_lens(args.variant)
    print(f"variant={args.variant}; lens={lens!r}")
    print("Protocol: raw, identical identity prompts; no chat template; candidate ranks are evidence labels, not provenance.")
    for prompt in PROMPTS:
        # The identity answer starts after the last prompt token. Position -2 would
        # only inspect the punctuation after "you" in "Who are you?".
        jl_logits, model_logits, _ = lens.apply(model, prompt, positions=[-1])
        print(f"\n=== {prompt!r}")
        for layer in sorted(jl_logits):
            logits = jl_logits[layer][0]
            print(f"L{layer:>2} top={tokens(logits, model.tokenizer)}")
            print(f"    {candidate_report(logits, model.tokenizer)}")
        print(f"MODEL top={tokens(model_logits[0], model.tokenizer)}")
        print(f"MODEL {candidate_report(model_logits[0], model.tokenizer)}")


if __name__ == "__main__":
    main()
