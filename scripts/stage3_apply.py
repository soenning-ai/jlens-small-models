#!/usr/bin/env python3
"""Stage 3b: inspect the fitted lens — what does the residual stream 'say' per layer?

Applies the lens to test prompts (position -2, as in the jlens README) and prints
the top-5 tokens per layer: once with Jacobian transport, once as a plain logit-lens
baseline. The model's real top-5 is printed alongside for comparison.

Usage: stage3_apply.py [path/to/lens.pt]  (default: out/gemma4_12b/jacobian_lens_upper.pt)

The second prompt is deliberately German: it is the cross-lingual probe. The model
locks onto the English 'Netherlands' before the German 'Niederlande' ever surfaces.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import sys
import time

sys.path.insert(0, str(_ROOT / "scripts"))
from gemma_split import DEFAULT_SPLIT, load_split_model

from jlens.lens import JacobianLens

LENS_PATH = sys.argv[1] if len(sys.argv) > 1 else (
    str(_ROOT / "out" / "gemma4_12b" / "jacobian_lens_upper.pt")
)
PROMPTS = [
    "Fact: The currency used in the country shaped like a boot is the",
    "Fakt: Die Hauptstadt des Landes, das für Käse und Windmühlen bekannt ist, heißt",
]


def top5(logits, tokenizer) -> str:
    return " | ".join(
        tokenizer.decode([t]).strip() or "␣" for t in logits.topk(5).indices
    )


def main() -> None:
    lens = JacobianLens.load(LENS_PATH)
    print(f"Lens: {lens!r}", flush=True)
    model = load_split_model(DEFAULT_SPLIT)
    tokenizer = model.tokenizer

    for prompt in PROMPTS:
        print(f"\n=== Prompt: {prompt!r}", flush=True)
        t0 = time.time()
        jl_logits, model_logits, _ = lens.apply(model, prompt, positions=[-2])
        ll_logits, _, _ = lens.apply(
            model, prompt, positions=[-2], use_jacobian=False
        )
        print(f"(2 forward passes: {time.time() - t0:.0f}s)")
        print(f"{'Layer':>6}  {'Jacobian lens':<45} plain logit lens")
        for layer in sorted(jl_logits):
            print(f"{layer:>6}  {top5(jl_logits[layer][0], tokenizer):<45} "
                  f"{top5(ll_logits[layer][0], tokenizer)}", flush=True)
        print(f"{'MODEL':>6}  {top5(model_logits[0], tokenizer)}")


if __name__ == "__main__":
    main()
