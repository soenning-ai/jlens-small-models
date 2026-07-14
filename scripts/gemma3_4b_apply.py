#!/usr/bin/env python3
"""View the Gemma-3-4B-PT lens without touching the Gemma 4 or Pythia tracks."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from jlens.lens import JacobianLens

from gemma3_4b_loader import load_gemma3_4b_lens, require_free_vram

ROOT = Path(__file__).resolve().parents[1]  # repo root
DEFAULT_LENS = ROOT / "out/gemma3_4b/jacobian_lens_all_5prompt.pt"
PROMPTS = ["The capital of France is", "A triangle has three"]


def top5(logits, tokenizer) -> str:
    return " | ".join(repr(tokenizer.decode([int(token_id)])) for token_id in logits.topk(5).indices)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lens", type=Path, default=DEFAULT_LENS)
    args = parser.parse_args()
    require_free_vram()
    lens = JacobianLens.load(args.lens)
    model = load_gemma3_4b_lens()
    print(f"Lens: {lens!r}", flush=True)
    for prompt in PROMPTS:
        started = time.time()
        jl_logits, model_logits, _ = lens.apply(model, prompt, positions=[-2])
        ll_logits, _, _ = lens.apply(model, prompt, positions=[-2], use_jacobian=False)
        print(f"\n=== {prompt!r} ({time.time() - started:.1f}s, 2 forward passes)")
        print(f"{'Layer':>5}  {'Jacobian lens':<54} logit lens")
        for layer in sorted(jl_logits):
            print(f"L{layer:>3}  {top5(jl_logits[layer][0], model.tokenizer):<54} {top5(ll_logits[layer][0], model.tokenizer)}")
        print(f"MODEL  {top5(model_logits[0], model.tokenizer)}")


if __name__ == "__main__":
    main()
