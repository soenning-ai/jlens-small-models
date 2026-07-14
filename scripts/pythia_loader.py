"""Standalone loader for the Pythia control track.

Pythia 2.8B fits entirely in bf16 on the RX 6700 XT, so unlike Gemma it needs no
CPU/GPU split and no accelerate offload — this is the first model here where the
lens sees the *full* stack. The file deliberately sits next to ``gemma_split.py``
rather than inside it: the two models stay independently reproducible.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import os

os.environ.setdefault("HF_HOME", str(_ROOT / "hf"))
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
# On the RX 6700 XT this prevents the sporadic SDMA page faults seen while
# transferring Pythia's many small modules. It only affects the ROCm transfer
# path — never the weights, the prompts, or the lens computation.
os.environ.setdefault("HSA_ENABLE_SDMA", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import jlens

MODEL_ID = "EleutherAI/pythia-2.8b"
DEVICE = "cuda"

# Set JLENS_OFFLINE=1 to forbid downloads and use only what is already in HF_HOME.
OFFLINE = os.environ.get("JLENS_OFFLINE", "0") == "1"


def require_free_vram(min_gb: float = 8.0) -> None:
    """Stops a half-loaded control run from landing next to another GPU job."""
    if not torch.cuda.is_available():
        raise SystemExit("ROCm/CUDA unavailable; the Pythia lens needs the GPU")
    free, total = torch.cuda.mem_get_info()
    if free / 1e9 < min_gb:
        raise SystemExit(
            f"Only {free / 1e9:.1f} GB VRAM free (Pythia needs at least {min_gb:.1f} GB). "
            "Let the running GPU job finish first."
        )


def load_hf_pythia(*, device: str = DEVICE):
    """Load the bf16 checkpoint fully onto one device.

    The obvious monolithic ``hf_model.to("cuda")`` triggered a ROCm SDMA page fault
    on the RX 6700 XT. So we move it module by module and synchronise between the
    transfers, the same way the Gemma harness does. Pythia still ends up entirely
    on the GPU afterwards.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=OFFLINE)
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map=None,
        local_files_only=OFFLINE,
    )
    decoder = hf_model.gpt_neox
    modules = [decoder.embed_in, *decoder.layers, decoder.final_layer_norm, hf_model.embed_out]
    for module in modules:
        module.to(device)
        torch.cuda.synchronize()
    remaining = [name for name, parameter in hf_model.named_parameters() if parameter.device.type != device]
    if remaining:
        raise RuntimeError(f"Pythia parameters stayed on CPU: {remaining[:3]}")
    hf_model.eval()
    return hf_model, tokenizer


def load_pythia_lens(*, force_bos: bool = True):
    """Return the jlens protocol model; the weights stay frozen."""
    hf_model, tokenizer = load_hf_pythia()
    return jlens.from_hf(hf_model, tokenizer, force_bos=force_bos)
