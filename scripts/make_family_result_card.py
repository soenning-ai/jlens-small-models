#!/usr/bin/env python3
"""The family card: Gemma 4 12B (IT) vs. Gemma 3 4B (PT) vs. Pythia-2.8b.

Panel A: PR profile over distance to the target, all three models
Panel B: top-25 energy share, same axis
Panel C: averaging test in the comparable depth window (3-14 layers below the
         target — Gemma 4's measured range, minus the target anomaly zone)
Panel D: numbers at comparison depth + verdict + caveats

Reads ONLY the six spectrum logs — no torch, no GPU, no model weights.
Usage: .venv/bin/python scripts/make_family_result_card.py [out.png]
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

BASE = _ROOT
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else f"{BASE}/out/family/result_card_family.png"

NEAR_TARGET_EXCLUDE = 2   # bekannte Schätzer-Anomalie nahe Target
WINDOW = (3, 14)          # comparison window for the averaging test


def read_spectrum(path):
    rows = {}
    for line in open(path):
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", line)
        if m:
            rows[int(m.group(1))] = tuple(float(m.group(i)) for i in range(2, 6))
    return rows


# (short name, colour, marker, target, few-prompt lens, many-prompt lens, label)
MODELS = {
    "g4": ("#2196ce", "o", 47,
           read_spectrum(f"{BASE}/out/gemma4_12b/spectrum_gemma_5prompt.log"),
           read_spectrum(f"{BASE}/out/gemma4_12b/spectrum_gemma_100prompt.log"),
           "Gemma 4 12B · IT · 100p"),
    "g3": ("#199e70", "s", 33,
           read_spectrum(f"{BASE}/out/gemma3_4b/spectrum_5prompt.log"),
           read_spectrum(f"{BASE}/out/gemma3_4b/spectrum_20prompt.log"),
           "Gemma 3 4B · PT · 20p"),
    "py": ("#d3782a", "D", 31,
           read_spectrum(f"{BASE}/out/pythia/spectrum_5prompt.log"),
           read_spectrum(f"{BASE}/out/pythia/spectrum_20prompt.log"),
           "Pythia-2.8b · scratch · 20p"),
}

# ---------------------------------------------------------------- Design
BG, PANEL = "#0e1117", "#161b24"
FG, DIM = "#e6e8ee", "#8b93a7"
BAND = "#2a3550"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": "#2c3444", "axes.labelcolor": FG,
    "xtick.color": DIM, "ytick.color": DIM, "text.color": FG,
    "font.family": "DejaVu Sans", "axes.grid": True,
    "grid.color": "#232a38", "grid.linewidth": 0.7,
})

fig = plt.figure(figsize=(16, 9), dpi=200)
gs = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.80, bottom=0.09,
                      hspace=0.42, wspace=0.22, width_ratios=[1.05, 1])

fig.text(0.06, 0.955, "The family reunion: the workspace bottleneck is set in pretraining",
         fontsize=21, fontweight="bold", color=FG)
fig.text(0.06, 0.902,
         "Gemma 4 12B (instruction-tuned) · Gemma 3 4B (pretrained-only) · "
         "Pythia-2.8b (from scratch) — same corpus, same Jacobian-Lens, one 12 GB card",
         fontsize=12.5, color=DIM)
fig.text(0.06, 0.865,
         "lenses: gemma 4 L33–46 → 47 · gemma 3 full stack L0–32 → 33 · pythia full stack L0–30 → 31 · "
         "hollow markers = layers next to the target (estimator anomaly), excluded from all criteria",
         fontsize=10.5, color=DIM)


def profile(ax, key, col):
    color, marker, target, _, many, label = MODELS[key]
    layers = sorted(many)
    dist = np.array([target - l for l in layers])
    vals = np.array([many[l][col] for l in layers])
    order = np.argsort(dist)
    dist, vals = dist[order], vals[order]
    solid = dist > NEAR_TARGET_EXCLUDE
    ax.plot(dist[solid], vals[solid], "-", color=color, lw=2, marker=marker,
            ms=4.5, label=label, zorder=3)
    ax.plot(dist[~solid], vals[~solid], marker, color=color, ms=4.5,
            mfc="none", mew=1.4, zorder=3)
    return {d: v for d, v in zip(dist, vals)}


# Panel A — PR profile
axA = fig.add_subplot(gs[0, 0])
axA.set_yscale("log")
axA.axhspan(10, 25, color=BAND, alpha=0.9, zorder=0)
pA = {k: profile(axA, k, 0) for k in MODELS}
axA.text(23, 15.7, "10–25 direction corridor (frontier models, paper)",
         fontsize=9, color="#9db4e8", va="center", ha="center")
axA.text(24, pA["py"][24] * 1.7, "Pythia", fontsize=10, color=MODELS["py"][0],
         fontweight="bold", ha="center")
axA.text(7, 120, "Gemma 3 PT", fontsize=10,
         color=MODELS["g3"][0], fontweight="bold", ha="center")
axA.text(8, pA["g4"][8] * 0.55, "Gemma 4", fontsize=10, color=MODELS["g4"][0],
         fontweight="bold", ha="center", va="top")
axA.set_title("Effective rank of the layer→output transport  (participation ratio, log scale)",
              fontsize=11.5, loc="left", pad=8)
axA.set_xlabel("layers below the read-out target", fontsize=10)
axA.set_ylabel("effective # of directions", fontsize=10)
axA.set_xlim(0, 34.5)
axA.invert_xaxis()
axA.legend(loc="upper left", fontsize=8.5, framealpha=0.2)

# Panel B — top-25 energy
axB = fig.add_subplot(gs[1, 0])
pB = {k: profile(axB, k, 2) for k in MODELS}
axB.set_title("Share of transport energy carried by the top-25 singular directions",
              fontsize=11.5, loc="left", pad=8)
axB.set_xlabel("layers below the read-out target", fontsize=10)
axB.set_ylabel("% of Σσ²", fontsize=10)
axB.set_xlim(0, 34.5)
axB.invert_xaxis()
axB.set_ylim(0, 108)
axB.legend(loc="center right", fontsize=8.5, framealpha=0.2)
for key, d, dy, va in [("g4", 14, -16, "top"), ("g3", 14, 10, "bottom"),
                       ("py", 15, -16, "top")]:
    axB.annotate(f"{pB[key][d]:.0f} %", (d, pB[key][d]),
                 textcoords="offset points", xytext=(0, dy), fontsize=10,
                 color=MODELS[key][0], fontweight="bold", ha="center", va=va)

# Panel C — averaging test in the comparison window
axC = fig.add_subplot(gs[0, 1])
axC.set_yscale("log")


def slope_group(ax, x0, x1, key):
    color, _, target, few, many, _ = MODELS[key]
    layers = [l for l in sorted(few) if l in many
              and WINDOW[0] <= target - l <= WINDOW[1]]
    f = np.array([few[l][0] for l in layers])
    m = np.array([many[l][0] for l in layers])
    for a, b in zip(f, m):
        ax.plot([x0, x1], [a, b], "-", color=color, lw=0.8, alpha=0.35, zorder=2)
    gm_f = float(np.exp(np.mean(np.log(f))))
    gm_m = float(np.exp(np.mean(np.log(m))))
    ax.plot([x0, x1], [gm_f, gm_m], "-", color=color, lw=3, marker="o", ms=7,
            zorder=4)
    return gm_f, gm_m


heads = {"g4": "Gemma 4", "g3": "Gemma 3 PT", "py": "Pythia"}
verdicts = {"g4": "sharpens", "g3": "sharpens", "py": "widens"}
positions = {"g4": (0, 1), "g3": (2.2, 3.2), "py": (4.4, 5.4)}
axC.set_ylim(3.5, 6000)
for key, (x0, x1) in positions.items():
    gm_f, gm_m = slope_group(axC, x0, x1, key)
    color = MODELS[key][0]
    axC.text((x0 + x1) / 2, max(gm_f, gm_m) * 2.2, heads[key], fontsize=10.5,
             color=color, fontweight="bold", ha="center")
    axC.text(x1 + 0.12, gm_m, f"{gm_f:.1f} → {gm_m:.1f}\n{verdicts[key]}",
             fontsize=9, color=color, ha="left", va="center")
axC.set_xticks([0, 1, 2.2, 3.2, 4.4, 5.4])
axC.set_xticklabels(["5", "100", "5", "20", "5", "20"], fontsize=10)
axC.set_xlabel("prompts averaged into the lens", fontsize=10)
axC.set_ylabel("participation ratio (geo. mean + per layer)", fontsize=10)
axC.set_xlim(-0.4, 6.9)
axC.set_title("The averaging test, matched window (3–14 layers below target)",
              fontsize=11.5, loc="left", pad=8)

# Panel D — numbers + verdict
axD = fig.add_subplot(gs[1, 1])
axD.set_axis_off()
axD.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=axD.transAxes,
                             boxstyle="round,pad=0.012", fc=PANEL,
                             ec="#2c3444", zorder=0))
axD.text(0.04, 0.94, "At matched depth (14–15 layers below the target):",
         fontsize=11, fontweight="bold", transform=axD.transAxes)
ROWS = [
    ("model", "PR", "top-25", DIM),
    ("Gemma 4 12B · IT",  "  6.1", "86 %", MODELS["g4"][0]),
    ("Gemma 3 4B · PT",   " 18.8", "41 %", MODELS["g3"][0]),
    ("Pythia-2.8b",       "459  ", "14 %", MODELS["py"][0]),
]
y = 0.845
for name, pr, t25, color in ROWS:
    axD.text(0.07, y, name, fontsize=10, color=color, fontweight="bold",
             transform=axD.transAxes, family="DejaVu Sans Mono")
    axD.text(0.58, y, pr, fontsize=10, color=color, fontweight="bold",
             transform=axD.transAxes, family="DejaVu Sans Mono", ha="right")
    axD.text(0.72, y, t25, fontsize=10, color=color, fontweight="bold",
             transform=axD.transAxes, family="DejaVu Sans Mono", ha="right")
    y -= 0.075
axD.text(0.04, y - 0.02,
         "The base model is tight before it ever sees an instruction, and\n"
         "averaging sharpens its window — the workspace is inherited from\n"
         "pretraining. Same size class as Pythia, so scale isn’t the driver.\n"
         "Prime suspect: the pretraining recipe, incl. teacher distillation.",
         fontsize=9.5, color=FG, transform=axD.transAxes, va="top",
         linespacing=1.35)
axD.text(0.04, y - 0.31,
         "Caveats: 20-prompt fits (Gemma 4: 100) · average-Jacobian spectra ·\n"
         "one ‖J‖-outlier prompt, absorbed by the running mean · Gemma 3’s\n"
         "ultra-tight lowest layers widen slightly (their own puzzle) ·\n"
         "architecture & data confounds remain · n=1 per rung.",
         fontsize=8.5, color=DIM, transform=axD.transAxes, va="top",
         linespacing=1.3)

fig.text(0.06, 0.025,
         "Next rung: Qwen3 base vs. post-trained (lineage forensics) — and per-prompt concept counting. "
         "Method: J-Lens = ∂h_final/∂h_l through frozen bf16 weights, fits on one RX 6700 XT.",
         fontsize=9.5, color=DIM)

fig.savefig(OUT_PATH, facecolor=BG)
print(f"saved: {OUT_PATH}", flush=True)
