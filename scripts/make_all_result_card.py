#!/usr/bin/env python3
"""The overview card: all five measured training histories in one view.

Gemma 4 12B (IT) · Gemma 3 4B (PT) · Pythia-2.8b (from scratch) ·
Qwen3-4B-Base · Qwen3-4B (post-trained)

Panel A: PR profile over distance to the target, all five
Panel B: top-25 energy share, same axis
Panel C: averaging test in the family window (3-14 below the target)
Panel D: numbers at comparison depth (14-15 below the target) + overall verdict

Reads ONLY spectrum logs — no torch, no GPU, no model weights.
Usage: .venv/bin/python scripts/make_all_result_card.py [out.png]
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
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else f"{BASE}/out/family/result_card_all.png"

NEAR_TARGET_EXCLUDE = 2
WINDOW = (3, 14)


def read_spectrum(path):
    rows = {}
    for line in open(path):
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", line)
        if m:
            rows[int(m.group(1))] = tuple(float(m.group(i)) for i in range(2, 6))
    return rows


# (colour, marker, target, few-prompt lens, many-prompt lens, label, many-N)
MODELS = {
    "g4": ("#2196ce", "o", 47,
           read_spectrum(f"{BASE}/out/gemma4_12b/spectrum_gemma_5prompt.log"),
           read_spectrum(f"{BASE}/out/gemma4_12b/spectrum_gemma_100prompt.log"),
           "Gemma 4 12B · IT", "100"),
    "qi": ("#9d6fe8", "^", 35,
           read_spectrum(f"{BASE}/out/qwen3_4b_posttrain/spectrum_5prompt.log"),
           read_spectrum(f"{BASE}/out/qwen3_4b_posttrain/spectrum_20prompt.log"),
           "Qwen3 4B · post-trained", "20"),
    "qb": ("#d1568c", "v", 35,
           read_spectrum(f"{BASE}/out/qwen3_4b_base/spectrum_5prompt.log"),
           read_spectrum(f"{BASE}/out/qwen3_4b_base/spectrum_20prompt.log"),
           "Qwen3 4B · Base", "20"),
    "g3": ("#199e70", "s", 33,
           read_spectrum(f"{BASE}/out/gemma3_4b/spectrum_5prompt.log"),
           read_spectrum(f"{BASE}/out/gemma3_4b/spectrum_20prompt.log"),
           "Gemma 3 4B · PT", "20"),
    "py": ("#d3782a", "D", 31,
           read_spectrum(f"{BASE}/out/pythia/spectrum_5prompt.log"),
           read_spectrum(f"{BASE}/out/pythia/spectrum_20prompt.log"),
           "Pythia-2.8b · scratch", "20"),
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

fig.text(0.06, 0.955,
         "One lens, five training histories: the tight channel follows the recipe",
         fontsize=21, fontweight="bold", color=FG)
fig.text(0.06, 0.902,
         "Gemma 4 12B (IT) · Qwen3 4B (post-trained / Base) · Gemma 3 4B "
         "(pretrained-only) · Pythia-2.8b (from scratch) — same corpus, "
         "same Jacobian-Lens, one 12 GB card",
         fontsize=12.5, color=DIM)
fig.text(0.06, 0.865,
         "lenses: gemma 4 L33–46 → 47 · qwen full stack L0–34 → 35 · gemma 3 full stack L0–32 → 33 · "
         "pythia full stack L0–30 → 31 · hollow markers = layers next to the target, excluded from criteria",
         fontsize=10.5, color=DIM)


def profile(ax, key, col):
    color, marker, target, _, many, label, n = MODELS[key]
    layers = sorted(many)
    dist = np.array([target - l for l in layers])
    vals = np.array([many[l][col] for l in layers])
    order = np.argsort(dist)
    dist, vals = dist[order], vals[order]
    solid = dist > NEAR_TARGET_EXCLUDE
    ax.plot(dist[solid], vals[solid], "-", color=color, lw=2, marker=marker,
            ms=4, label=f"{label} · {n}p", zorder=3)
    ax.plot(dist[~solid], vals[~solid], marker, color=color, ms=4,
            mfc="none", mew=1.3, zorder=3)
    return {d: v for d, v in zip(dist, vals)}


# Panel A — PR profile
axA = fig.add_subplot(gs[0, 0])
axA.set_yscale("log")
axA.axhspan(10, 25, color=BAND, alpha=0.9, zorder=0)
pA = {k: profile(axA, k, 0) for k in MODELS}
axA.text(24.5, 15.7, "10–25 direction corridor (frontier models, paper)",
         fontsize=9, color="#9db4e8", va="center", ha="center")
axA.text(26, pA["py"][26] * 1.8, "Pythia", fontsize=10, color=MODELS["py"][0],
         fontweight="bold", ha="center")
axA.text(30, pA["qb"][30] * 0.4, "Qwen Base", fontsize=10,
         color=MODELS["qb"][0], fontweight="bold", ha="center", va="top")
axA.text(13, pA["g3"][13] * 3.2, "Gemma 3 PT", fontsize=10,
         color=MODELS["g3"][0], fontweight="bold", ha="center")
axA.text(17, pA["qi"][17] * 0.4, "Qwen post-tr.", fontsize=10,
         color=MODELS["qi"][0], fontweight="bold", ha="center", va="top")
axA.text(6, pA["g4"][6] * 0.42, "Gemma 4", fontsize=10, color=MODELS["g4"][0],
         fontweight="bold", ha="center", va="top")
axA.set_title("Effective rank of the layer→output transport  (participation ratio, log scale)",
              fontsize=11.5, loc="left", pad=8)
axA.set_xlabel("layers below the read-out target", fontsize=10)
axA.set_ylabel("effective # of directions", fontsize=10)
axA.set_xlim(0, 36)
axA.invert_xaxis()
axA.legend(loc="upper left", fontsize=8, framealpha=0.2)

# Panel B — top-25 energy
axB = fig.add_subplot(gs[1, 0])
pB = {k: profile(axB, k, 2) for k in MODELS}
axB.set_title("Share of transport energy carried by the top-25 singular directions",
              fontsize=11.5, loc="left", pad=8)
axB.set_xlabel("layers below the read-out target", fontsize=10)
axB.set_ylabel("% of Σσ²", fontsize=10)
axB.set_xlim(0, 36)
axB.invert_xaxis()
axB.set_ylim(0, 108)
axB.legend(loc="upper right", fontsize=8, framealpha=0.2)

# Panel C — averaging test
axC = fig.add_subplot(gs[0, 1])
axC.set_yscale("log")


def slope_group(ax, x0, x1, key):
    color, _, target, few, many, _, _ = MODELS[key]
    layers = [l for l in sorted(few) if l in many
              and WINDOW[0] <= target - l <= WINDOW[1]]
    f = np.array([few[l][0] for l in layers])
    m = np.array([many[l][0] for l in layers])
    for a, b in zip(f, m):
        ax.plot([x0, x1], [a, b], "-", color=color, lw=0.8, alpha=0.35, zorder=2)
    gm_f = float(np.exp(np.mean(np.log(f))))
    gm_m = float(np.exp(np.mean(np.log(m))))
    ax.plot([x0, x1], [gm_f, gm_m], "-", color=color, lw=3, marker="o", ms=6,
            zorder=4)
    return gm_f, gm_m


heads = {"g4": "Gemma 4", "qi": "Qwen IT", "qb": "Qwen Base",
         "g3": "Gemma 3", "py": "Pythia"}
positions = {"g4": (0, 1), "qi": (2.1, 3.1), "qb": (4.2, 5.2),
             "g3": (6.3, 7.3), "py": (8.4, 9.4)}
axC.set_ylim(1.2, 9000)
for key, (x0, x1) in positions.items():
    gm_f, gm_m = slope_group(axC, x0, x1, key)
    color = MODELS[key][0]
    verdict = "sharpens" if gm_m < gm_f else "widens"
    axC.text((x0 + x1) / 2, max(gm_f, gm_m) * 2.4, heads[key], fontsize=9.5,
             color=color, fontweight="bold", ha="center")
    axC.text((x0 + x1) / 2, min(gm_f, gm_m) * 0.42, verdict, fontsize=8.5,
             color=color, ha="center")
ticks, labels = [], []
for key, (x0, x1) in positions.items():
    ticks += [x0, x1]
    labels += ["5", MODELS[key][6]]
axC.set_xticks(ticks)
axC.set_xticklabels(labels, fontsize=9)
axC.set_xlabel("prompts averaged into the lens", fontsize=10)
axC.set_ylabel("participation ratio (geo. mean + per layer)", fontsize=10)
axC.set_xlim(-0.5, 10.2)
axC.set_title("The averaging test, matched window (3–14 layers below target)",
              fontsize=11.5, loc="left", pad=8)
axC.text(0.02, 0.975,
         "Qwen also widens in its deep tight zone, L2–20 (Base 3.2→7.2 · post-tr. 1.8→3.2):\n"
         "tightness is inherited, but Qwen’s direction sharing across prompts is only partial",
         fontsize=8, color=DIM, transform=axC.transAxes, va="top")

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
    ("Gemma 4 12B · IT",        "  6.1", "86 %", MODELS["g4"][0]),
    ("Qwen3 4B · post-trained", "  4.0", "63 %", MODELS["qi"][0]),
    ("Qwen3 4B · Base",         " 15.3", "49 %", MODELS["qb"][0]),
    ("Gemma 3 4B · PT",         " 18.8", "41 %", MODELS["g3"][0]),
    ("Pythia-2.8b · scratch",   "459  ", "14 %", MODELS["py"][0]),
]
y = 0.845
for name, pr, t25, color in ROWS:
    axD.text(0.07, y, name, fontsize=10, color=color, fontweight="bold",
             transform=axD.transAxes, family="DejaVu Sans Mono")
    axD.text(0.66, y, pr, fontsize=10, color=color, fontweight="bold",
             transform=axD.transAxes, family="DejaVu Sans Mono", ha="right")
    axD.text(0.80, y, t25, fontsize=10, color=color, fontweight="bold",
             transform=axD.transAxes, family="DejaVu Sans Mono", ha="right")
    y -= 0.062
axD.text(0.04, y - 0.015,
         "Two families, both with documented distillation in the recipe,\n"
         "carry a tight channel before any instruction tuning — post-training\n"
         "preserves it closer to the read-out; the from-scratch control stays\n"
         "diffuse. Gemma’s directions sharpen under averaging, Qwen’s widen\n"
         "slightly: recipe-level fingerprints — not scale, not instruction tuning.",
         fontsize=9.5, color=FG, transform=axD.transAxes, va="top",
         linespacing=1.3)
axD.text(0.04, 0.135,
         "Caveats: average-Jacobian spectra · 20-prompt fits (Gemma 4: 100) ·\n"
         "architecture & data confounds remain · no provenance claims · n=1 per rung.",
         fontsize=8.5, color=DIM, transform=axD.transAxes, va="top",
         linespacing=1.3)

fig.text(0.06, 0.025,
         "Depth measured as distance to each lens target (Gemma 4: upper half only, VRAM). "
         "Method: J-Lens = ∂h_target/∂h_l through frozen bf16 weights, all fits on one RX 6700 XT.",
         fontsize=9.5, color=DIM)

fig.savefig(OUT_PATH, facecolor=BG)
print(f"saved: {OUT_PATH}", flush=True)
