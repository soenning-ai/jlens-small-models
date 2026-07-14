#!/usr/bin/env python3
"""Lock-in trajectories as a PNG — concept probability across depth.

Where stage3_apply.py prints token tables, this draws continuous curves: per layer,
a softmax over the lens logits, then the probability of the tracked concept tokens
(summed over surface variants with and without a leading space). Needs the GPU
(two forward passes, ~1 min).

Usage: .venv/bin/python scripts/make_lockin_trajectories.py [lens.pt] [out.png]
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import sys

sys.path.insert(0, str(_ROOT / "scripts"))
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gemma_split import DEFAULT_SPLIT, load_split_model
from jlens.lens import JacobianLens

LENS_PATH = sys.argv[1] if len(sys.argv) > 1 else (
    str(_ROOT / "out" / "gemma4_12b" / "jacobian_lens_upper.pt")
)
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else (
    str(_ROOT / "out" / "gemma4_12b" / "lockin_trajectories.png")
)

# (prompt, [(curve label, colour, surface variants), ...])
EN_C, DE_C, GRAY = "#5ec8f2", "#f2a65e", "#8b93a7"
CASES = [
    (
        "Fakt: Die Hauptstadt des Landes, das für Käse und Windmühlen bekannt ist, heißt",
        "German prompt — “the capital of the country known for cheese and windmills”",
        [
            ("“Netherlands” (EN)", EN_C, ["Netherlands", " Netherlands"]),
            ("“Niederlande” (DE)", DE_C, ["Niederlande", " Niederlande"]),
            ("“Spain” (distractor)", GRAY, ["Spain", " Spain"]),
            ("“Switzerland” (distractor)", "#5a637a", ["Switzerland", " Switzerland"]),
        ],
    ),
    (
        "Fact: The currency used in the country shaped like a boot is the",
        "English prompt — “the currency of the country shaped like a boot”",
        [
            ("“boot” (surface cue)", EN_C, ["boot", " boot"]),
            ("“Italy” (referent)", DE_C, ["Italy", " Italy"]),
            ("“peninsula” (distractor)", GRAY, ["peninsula", " peninsula"]),
            ("“continent” (distractor)", "#5a637a", ["continent", " continent"]),
        ],
    ),
]


def variant_ids(tokenizer, variants):
    ids = set()
    for v in variants:
        enc = tokenizer.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            ids.add(enc[0])
    if not ids:
        print(f"WARNING: no single-token variant for {variants!r}")
    return sorted(ids)


def main() -> None:
    lens = JacobianLens.load(LENS_PATH)
    print(f"Lens: {lens!r}", flush=True)
    model = load_split_model(DEFAULT_SPLIT)
    tokenizer = model.tokenizer

    results = []  # (subtitle, [(label, farbe, {layer: prob}), ...])
    for prompt, subtitle, tracks in CASES:
        jl_logits, _, _ = lens.apply(model, prompt, positions=[-2])
        layers = sorted(jl_logits)
        curves = []
        for label, color, variants in tracks:
            ids = variant_ids(tokenizer, variants)
            probs = {}
            for layer in layers:
                p = torch.softmax(jl_logits[layer][0].float(), dim=-1)
                probs[layer] = sum(p[i].item() for i in ids)
            curves.append((label, color, probs))
            print(f"  {label}: ids={ids} "
                  f"p(L33)={probs[layers[0]]:.3f} p(L44)={probs[44]:.3f}", flush=True)
        results.append((subtitle, layers, curves))

    # ---------------------------------------------------------------- Plot
    BG, PANEL, FG, DIM = "#0e1117", "#161b24", "#e6e8ee", "#8b93a7"
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL,
        "axes.edgecolor": "#2c3444", "axes.labelcolor": FG,
        "xtick.color": DIM, "ytick.color": DIM, "text.color": FG,
        "font.family": "DejaVu Sans", "axes.grid": True,
        "grid.color": "#232a38", "grid.linewidth": 0.7,
    })
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.16, wspace=0.18)

    fig.text(0.06, 0.945, "Watching a concept lock in, layer by layer",
             fontsize=21, fontweight="bold", color=FG)
    fig.text(0.06, 0.885,
             "Jacobian-Lens read-out probability across depth — Gemma 4 12B, "
             "100-prompt lens (layers 33–46 → 47)",
             fontsize=12, color=DIM)

    for ax, (subtitle, layers, curves) in zip(axes, results):
        for label, color, probs in curves:
            ax.plot(layers, [probs[l] for l in layers], "-", color=color,
                    lw=2.2, marker="o", ms=4.5, label=label)
        ax.set_title(subtitle, fontsize=10.5, loc="left", pad=8, color=FG)
        ax.set_xlabel("source layer", fontsize=10)
        ax.set_ylabel("lens probability of token", fontsize=10)
        ax.set_xticks(layers[::2])
        ax.legend(loc="upper left", fontsize=9, framealpha=0.2)

    fig.text(0.06, 0.065,
             "Probability = softmax over the full vocab of unembed(J_l·h_l) at the concept "
             "position; curves sum surface variants (with/without leading space).\n"
             "Left: in a German prompt the English name of the referent wins mid-stack — the "
             "German surface form never leads. Right: a relay of concepts, "
             "continent → peninsula → Italy → boot.",
             fontsize=9.5, color=DIM, va="top")

    fig.savefig(OUT_PATH, facecolor=BG)
    print(f"saved: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
