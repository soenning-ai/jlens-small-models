#!/usr/bin/env python3
"""Small gradient smoke test for the standalone Gemma-3-4B track."""

import torch

from gemma3_4b_loader import load_hf_gemma3_4b, require_free_vram


def main() -> None:
    require_free_vram()
    model, tokenizer = load_hf_gemma3_4b()
    ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to("cuda")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.model.language_model.embed_tokens.weight.requires_grad_(True)
    out = model.model.language_model(input_ids=ids, use_cache=False).last_hidden_state
    loss = out.float().square().mean()
    loss.backward()
    grad = model.model.language_model.embed_tokens.weight.grad
    print(f"text stack: {len(model.model.language_model.layers)} layers, d={out.shape[-1]}")
    print(f"forward shape: {tuple(out.shape)}, loss={loss.item():.6f}")
    print(f"embedding grad norm: {grad.float().norm().item():.6f}")
    print(f"VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
