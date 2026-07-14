#!/usr/bin/env python3
"""Stage 1: prove backprop works at all.

Loads google/gemma-4-12B-it in bf16 on CPU (weights frozen, mmap-backed), runs a
forward pass over a short prompt, then differentiates from the final hidden state
back to the input embeddings. Success criterion: finite, non-zero gradient norms at
every probed intermediate layer (i.e. ∂h_final/∂h_ℓ exists) — exactly what the
Jacobian lens needs later.

Deliberately CPU rather than ROCm here: accelerate's offload hooks are forward-only,
and for gradients every layer must permanently live on its device. Frozen weights
also mean the safetensors stay mmap-backed, so loading costs ~0.7 GB RSS; the graph
still forms because inputs_embeds carries requires_grad.

Expect ~15 s forward and ~17 min backward. That backward is the number that
scripts/stage2_gpu_bench.py takes down to 1.2 s.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import os
import resource
import time

os.environ.setdefault("HF_HOME", str(_ROOT / "hf"))

import torch
from transformers import AutoConfig, AutoTokenizer

MODEL_ID = "google/gemma-4-12B-it"
# Arbitrary short stimulus; the smoke test only looks at gradient norms, not at what
# the model says. German is incidental — see stage3_apply.py for why that is fine.
PROMPT = "Nenne drei Farben und begründe kurz, welche dir am besten gefällt."


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] (peak RSS {rss_gb():.1f} GB) {msg}", flush=True)


def load_model():
    """Load the model through whichever Auto class matches the architecture."""
    from transformers import AutoModel, AutoModelForCausalLM

    last_err = None
    for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel"):
        try:
            import transformers

            cls = getattr(transformers, cls_name, None)
            if cls is None:
                continue
            model = cls.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=None)
            log(f"loaded via {cls_name}: {type(model).__name__}")
            return model
        except Exception as e:  # noqa: BLE001 - deliberately trying the chain
            last_err = e
            log(f"{cls_name} does not fit: {type(e).__name__}: {str(e)[:200]}")
    raise SystemExit(f"no load path worked, last error: {last_err}")


def main() -> None:
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    text_cfg = getattr(cfg, "text_config", cfg)
    n_layers = getattr(text_cfg, "num_hidden_layers", "?")
    log(f"architecture {cfg.model_type}, {n_layers} text layers")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = load_model()
    model.eval()
    model.requires_grad_(False)  # the J-lens only needs activation gradients
    log("weights frozen")

    messages = [{"role": "user", "content": PROMPT}]
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    input_ids = encoded["input_ids"]
    log(f"prompt: {input_ids.shape[1]} tokens")

    # Embeddings as a differentiable leaf, so autograd builds a graph through the
    # (frozen) layers at all.
    embed = model.get_input_embeddings()
    inputs_embeds = embed(input_ids).detach().requires_grad_(True)

    t0 = time.time()
    out = model(
        inputs_embeds=inputs_embeds,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = out.hidden_states
    log(f"forward done in {time.time() - t0:.1f}s, {len(hidden)} hidden-state levels")

    n = len(hidden)
    probe_layers = sorted({0, n // 4, n // 2, 3 * n // 4, n - 2})
    for i in probe_layers:
        hidden[i].retain_grad()

    # A scalar from the final hidden state of the last token. A plain sum is enough
    # for a smoke test; the real J-lens projects deliberately here.
    scalar = hidden[-1][0, -1].float().sum()
    t0 = time.time()
    scalar.backward()
    log(f"backward done in {time.time() - t0:.1f}s")

    ok = True
    for i in probe_layers:
        g = hidden[i].grad
        if g is None:
            log(f"layer {i}: NO gradient — the graph is torn!")
            ok = False
            continue
        norm = g.float().norm().item()
        log(f"layer {i}: grad norm = {norm:.4e}")
        if not torch.isfinite(g.float()).all() or norm == 0.0:
            ok = False
    g_in = inputs_embeds.grad
    log(f"input embeddings: grad norm = {g_in.float().norm().item():.4e}"
        if g_in is not None else "input embeddings: NO gradient!")
    ok = ok and g_in is not None

    print()
    print("STAGE 1 PASSED — ∂h_final/∂h_ℓ is computable on this machine."
          if ok else "STAGE 1 FAILED — see the log above.")


if __name__ == "__main__":
    main()
