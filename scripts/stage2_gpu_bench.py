#!/usr/bin/env python3
"""Stage 2b: GPU/CPU split benchmark for the jlens fit.

Layers SPLIT..47 live permanently in VRAM, everything below stays on the CPU. The
autograd graph is rooted at the output of layer SPLIT (start_graph_at), which puts
the entire backward pass on the GPU — the CPU->GPU transition at the input of layer
SPLIT sits *before* the root and is invisible to autograd. That is the trick: it
takes the backward from 17 minutes (stage 1, pure CPU) to ~1.2 seconds.

Measures: forward (CPU base + GPU head), a few backward passes over the reused
graph, VRAM usage. Extrapolates to per-prompt and per-corpus cost.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import os
import resource
import time

os.environ.setdefault("HF_HOME", str(_ROOT / "hf"))
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import jlens
from jlens.fitting import valid_position_mask
from jlens.hooks import ActivationRecorder

MODEL_ID = "google/gemma-4-12B-it"
SPLIT = 33          # layers >= SPLIT go to the GPU
DIM_BATCH = 8
SEQ_LEN = 128
N_BENCH_PASSES = 5
# Arbitrary filler prose, only there to reach the full 128-token sequence length.
# Kept verbatim (and in German) because this exact text produced the timings quoted
# in the README — a translation would tokenize to a different length.
PROMPT = (
    "Die lokale Ausführung großer Sprachmodelle hat sich im vergangenen Jahr "
    "von einer Nischenbeschäftigung zu einer ernsthaften Alternative entwickelt. "
    "Wer heute ein Modell mit zwölf Milliarden Parametern auf eigener Hardware "
    "betreibt, profitiert von Datensouveränität, planbaren Kosten und der "
    "Möglichkeit, das Verhalten des Systems bis auf die Ebene einzelner "
    "Systemaufrufe zu beobachten. Gleichzeitig bleiben echte Hürden: begrenzter "
    "Grafikspeicher, Quantisierungsartefakte und die Frage, wie sich die "
    "Qualität der Ausgaben systematisch messen lässt, ohne auf die Infrastruktur "
    "großer Anbieter zurückzugreifen. Dieser Text dient als realistischer "
    "Fließtext-Stimulus und wird bei Bedarf einfach fortgesetzt, damit die "
    "Sequenz die volle Länge von einhundertachtundzwanzig Tokens erreicht."
)


def log(msg: str) -> None:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    vram = ""
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        vram = f", VRAM used {(total - free) / 1e9:.1f} GB"
    print(f"[{time.strftime('%H:%M:%S')}] (RSS {ru.ru_maxrss / 1024**2:.1f} GB"
          f"{vram}) {msg}", flush=True)


def _move_tensors(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_move_tensors(o, device) for o in obj)
    if isinstance(obj, dict):
        return {k: _move_tensors(v, device) for k, v in obj.items()}
    return obj


def split_to_gpu(hf_model, split: int) -> int:
    """Move language_model.layers[split:] permanently onto the GPU.

    No accelerate offload — that is forward-only and leaves the weights on meta.
    These layers LIVE in VRAM. Pre-hooks hand every GPU layer its inputs and kwargs
    (hidden state, RoPE cos/sin, masks) on the card; the final norm pulls its input
    back to the CPU. That return trip is behind the fit target and is never
    traversed backwards.
    """
    decoder = hf_model.model.language_model
    layers = decoder.layers

    def to_cuda_hook(module, args, kwargs):
        return _move_tensors(args, "cuda"), _move_tensors(kwargs, "cuda")

    def to_cpu_hook(module, args, kwargs):
        return _move_tensors(args, "cpu"), _move_tensors(kwargs, "cpu")

    for i in range(split, len(layers)):
        layers[i].to("cuda")
        layers[i].register_forward_pre_hook(to_cuda_hook, with_kwargs=True)
    decoder.norm.register_forward_pre_hook(to_cpu_hook, with_kwargs=True)
    return len(layers) - split


def main() -> None:
    log(f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map=None
    )
    n_gpu = split_to_gpu(hf_model, SPLIT)
    log(f"{n_gpu} layers on GPU (from L{SPLIT}), rest on CPU")

    model = jlens.from_hf(hf_model, tokenizer)
    input_ids = model.encode(PROMPT, max_length=SEQ_LEN)
    seq_len = input_ids.shape[1]
    log(f"wrapped: {model!r}, prompt {seq_len} tokens")

    source_layers = [SPLIT, (SPLIT + model.n_layers - 1) // 2]  # e.g. 33 and 40
    target_layer = model.n_layers - 1
    d_model = model.d_model
    position_mask = valid_position_mask(seq_len)

    with (
        ActivationRecorder(
            model.layers,
            at=[*source_layers, target_layer],
            start_graph_at=min(source_layers),
        ) as recorder,
        torch.enable_grad(),
    ):
        t0 = time.time()
        model.forward(input_ids.expand(DIM_BATCH, -1))
        log(f"forward (batch {DIM_BATCH}): {time.time() - t0:.1f}s")

        target_act = recorder.activations[target_layer]
        source_acts = [recorder.activations[l] for l in source_layers]
        # This line is the whole point: the graph root must report a cuda device.
        log(f"graph root L{min(source_layers)} on {source_acts[0].device}, "
            f"target L{target_layer} on {target_act.device}")

        valid_positions = position_mask.nonzero(as_tuple=True)[0].to(target_act.device)
        batch_idx = torch.arange(DIM_BATCH, device=target_act.device)
        cotangent = torch.zeros_like(target_act)

        times = []
        for pass_idx in range(N_BENCH_PASSES):
            dim_start = pass_idx * DIM_BATCH
            cotangent.zero_()
            cotangent[batch_idx[:, None], valid_positions[None, :],
                      dim_start + batch_idx[:, None]] = 1.0
            t0 = time.time()
            grads = torch.autograd.grad(
                outputs=target_act,
                inputs=source_acts,
                grad_outputs=cotangent,
                retain_graph=True,
            )
            torch.cuda.synchronize()
            dt = time.time() - t0
            times.append(dt)
            norms = ", ".join(
                f"L{l}={g.float().norm().item():.3e}"
                for l, g in zip(source_layers, grads)
            )
            log(f"backward pass {pass_idx + 1}: {dt:.2f}s ({norms})")
            del grads

    per_pass = min(times)
    n_passes = -(-d_model // DIM_BATCH)
    per_prompt = per_pass * n_passes
    log(f"=> {n_passes} passes/prompt ≈ {per_prompt / 60:.1f} min backward/prompt")
    log(f"=> 100 prompts ≈ {(per_prompt + 60) * 100 / 3600:.1f} h "
        f"(incl. ~60s CPU forward per prompt)")


if __name__ == "__main__":
    main()
