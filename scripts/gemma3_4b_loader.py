"""Standalone offline-capable loader for Gemma 3 4B PT.

This control track stays deliberately independent of Gemma 4 (CPU/GPU split) and
of Pythia. The text J-lens only ever uses ``model.language_model``; the vision
tower stays CPU-resident and is never pulled into the text forward pass.

PT, not IT — that is the entire point of this track. It shares Pythia's width
(d_model 2560), so the comparison between them isolates training from scale.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import os

os.environ.setdefault("HF_HOME", str(_ROOT / "hf"))
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
os.environ.setdefault("HSA_ENABLE_SDMA", "0")

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

import jlens

MODEL_ID = "google/gemma-3-4b-pt"
DEVICE = "cuda"

# Set JLENS_OFFLINE=1 to forbid downloads and use only what is already in HF_HOME.
OFFLINE = os.environ.get("JLENS_OFFLINE", "0") == "1"


def require_free_vram(min_gb: float = 11.0) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("ROCm/CUDA unavailable; Gemma 3 needs the GPU")
    free, _ = torch.cuda.mem_get_info()
    if free / 1e9 < min_gb:
        raise SystemExit(
            f"Only {free / 1e9:.1f} GB VRAM free (Gemma 3 4B needs at least {min_gb:.1f} GB)."
        )


def load_hf_gemma3_4b(*, device: str = DEVICE):
    """Load the text stack fully onto the GPU, module by module.

    The staged transfer with synchronisation avoids the ROCm SDMA page faults seen
    on this RX 6700 XT. The multimodal vision tower stays on CPU, because the
    J-lens text forward never calls it.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=OFFLINE)
    hf_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map=None,
        local_files_only=OFFLINE,
    )
    decoder = hf_model.model.language_model
    modules = [decoder.embed_tokens, *decoder.layers, decoder.norm, hf_model.lm_head]
    for module in modules:
        module.to(device)
        torch.cuda.synchronize()
    text_parameter_names = {
        f"model.language_model.{name}" for name, _ in decoder.named_parameters()
    } | {f"lm_head.{name}" for name, _ in hf_model.lm_head.named_parameters()}
    remaining = [
        name for name, parameter in hf_model.named_parameters()
        if name in text_parameter_names and parameter.device.type != device
    ]
    if remaining:
        raise RuntimeError(f"Gemma 3 text parameters stayed on CPU: {remaining[:3]}")
    hf_model.eval()
    return hf_model, tokenizer


def load_gemma3_4b_lens(*, force_bos: bool = True):
    hf_model, tokenizer = load_hf_gemma3_4b()
    return jlens.from_hf(hf_model, tokenizer, force_bos=force_bos)
