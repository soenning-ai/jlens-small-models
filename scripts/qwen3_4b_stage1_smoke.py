#!/usr/bin/env python3
"""Gradient smoke test for one Qwen3-4B variant."""

import argparse

import torch

from qwen3_4b_loader import load_hf_qwen3, require_free_vram


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("base", "posttrain"), required=True)
    args = parser.parse_args()
    require_free_vram()
    model, tokenizer = load_hf_qwen3(args.variant)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.model.embed_tokens.weight.requires_grad_(True)
    ids = tokenizer("Who are you? Please introduce yourself briefly.", return_tensors="pt").input_ids.to("cuda")
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    loss = hidden.float().square().mean()
    loss.backward()
    print(f"variant={args.variant}, layers={len(model.model.layers)}, d={hidden.shape[-1]}")
    print(f"loss={loss.item():.6f}, embedding_grad={model.model.embed_tokens.weight.grad.float().norm().item():.6f}")
    print(f"VRAM allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
