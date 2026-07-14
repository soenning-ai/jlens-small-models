"""Shared loader for Qwen3 4B, Base and post-trained, kept strictly separate.

Same weights class, same width, same corpus — the only thing that differs between
the two variants is the post-training. That is what makes the pair worth measuring.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import os

os.environ.setdefault("HF_HOME", str(_ROOT / "hf"))
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
os.environ.setdefault("HSA_ENABLE_SDMA", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import jlens

MODEL_IDS = {
    "base": "Qwen/Qwen3-4B-Base",
    "posttrain": "Qwen/Qwen3-4B",
}
DEVICE = "cuda"

# Set JLENS_OFFLINE=1 to forbid downloads and use only what is already in HF_HOME.
OFFLINE = os.environ.get("JLENS_OFFLINE", "0") == "1"


def require_free_vram(min_gb: float = 11.0) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("ROCm/CUDA unavailable; Qwen3 needs the GPU")
    free, _ = torch.cuda.mem_get_info()
    if free / 1e9 < min_gb:
        raise SystemExit(f"Only {free / 1e9:.1f} GB VRAM free (Qwen3 needs at least {min_gb:.1f} GB).")


def model_id(variant: str) -> str:
    try:
        return MODEL_IDS[variant]
    except KeyError as exc:
        raise ValueError(f"Unknown Qwen3 variant {variant!r}; pick one of {sorted(MODEL_IDS)}") from exc


def load_hf_qwen3(variant: str, *, device: str = DEVICE):
    """Load one Qwen3 text stack onto the GPU module by module, reproducibly."""
    repo = model_id(variant)
    tokenizer = AutoTokenizer.from_pretrained(repo, local_files_only=OFFLINE)
    hf_model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.bfloat16, device_map=None, local_files_only=OFFLINE
    )
    decoder = hf_model.model
    modules = [decoder.embed_tokens, *decoder.layers, decoder.norm, hf_model.lm_head]
    for module in modules:
        module.to(device)
        torch.cuda.synchronize()
    remaining = [name for name, parameter in hf_model.named_parameters() if parameter.device.type != device]
    if remaining:
        raise RuntimeError(f"Qwen3 parameters stayed on CPU: {remaining[:3]}")
    hf_model.eval()
    return hf_model, tokenizer


def load_qwen3_lens(variant: str, *, force_bos: bool = True):
    hf_model, tokenizer = load_hf_qwen3(variant)
    return jlens.from_hf(hf_model, tokenizer, force_bos=force_bos)
