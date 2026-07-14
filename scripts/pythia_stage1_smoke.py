#!/usr/bin/env python3
"""Pythia stage 1: gradient smoke test, run before any lens fit.

Checks on the full GPU model that ∂h_final/∂h_l is finite and non-zero all the way
down to the input embeddings. If this fails, the fit would silently produce garbage.
Touches no Gemma artifacts and saves nothing.
"""

from __future__ import annotations

import resource
import time

from pythia_loader import load_hf_pythia, require_free_vram

import torch

PROMPT = (
    "A local research team compares language models with controlled prompts. "
    "Summarize why an experiment needs a matched control condition."
)


def log(message: str) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    free, total = torch.cuda.mem_get_info()
    print(
        f"[{time.strftime('%H:%M:%S')}] RSS {rss:.1f} GB, "
        f"VRAM {(total - free) / 1e9:.1f} GB: {message}",
        flush=True,
    )


def main() -> None:
    require_free_vram()
    hf_model, tokenizer = load_hf_pythia()
    hf_model.requires_grad_(False)
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to("cuda")
    inputs_embeds = hf_model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
    log(f"loaded: {type(hf_model).__name__}, {input_ids.shape[1]} tokens")

    started = time.time()
    output = hf_model(
        inputs_embeds=inputs_embeds,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = output.hidden_states
    log(f"forward done in {time.time() - started:.1f}s, {len(hidden)} levels")

    probes = sorted({0, len(hidden) // 2, len(hidden) - 2})
    for layer in probes:
        hidden[layer].retain_grad()
    started = time.time()
    hidden[-1][0, -1].float().sum().backward()
    log(f"backward done in {time.time() - started:.1f}s")

    ok = True
    for layer in probes:
        grad = hidden[layer].grad
        norm = 0.0 if grad is None else grad.float().norm().item()
        finite = grad is not None and torch.isfinite(grad.float()).all().item()
        print(f"layer {layer}: grad norm = {norm:.4e}", flush=True)
        ok = ok and finite and norm > 0.0
    input_norm = 0.0 if inputs_embeds.grad is None else inputs_embeds.grad.float().norm().item()
    print(f"input embeddings: grad norm = {input_norm:.4e}", flush=True)
    ok = ok and input_norm > 0.0
    print("PYTHIA STAGE 1 PASSED" if ok else "PYTHIA STAGE 1 FAILED")


if __name__ == "__main__":
    main()
