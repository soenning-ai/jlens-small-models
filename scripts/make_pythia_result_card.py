#!/usr/bin/env python3
"""The Pythia control card, as a PNG.

Panel A: PR profile over distance to the target — Pythia (full stack) against
         Gemma 4 12B (upper half), with the paper's 10-25 corridor drawn in
Panel B: top-25 energy share, same axis
Panel C: averaging test — do more prompts sharpen the spectrum (Gemma) or not
         (Pythia)? This is the control that decides whether the channel is shared.
Panel D: verdict by the pre-registered rule + the concept sequence from the
         viewer + caveats + next step

Reads ONLY the four spectrum logs — no torch, no GPU, no model weights:
  out/gemma4_12b/spectrum_gemma_100prompt.log   out/gemma4_12b/spectrum_gemma_5prompt.log
  out/pythia/spectrum_20prompt.log   out/pythia/spectrum_5prompt.log

Usage: .venv/bin/python scripts/make_pythia_result_card.py [out.png]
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
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else f"{BASE}/out/pythia/result_card_pythia.png"

# Hidden-state index of the lens target (source: the lens repr in the logs)
GEMMA_TARGET, PYTHIA_TARGET = 47, 31
NEAR_TARGET_EXCLUDE = 2  # bekannte Schätzer-Anomalie nahe Target (§5)


def read_spectrum(path):
    rows = {}
    for line in open(path):
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", line)
        if m:
            layer = int(m.group(1))
            rows[layer] = tuple(float(m.group(i)) for i in range(2, 6))  # PR, top10, top25, top100
    return rows


gemma100 = read_spectrum(f"{BASE}/out/gemma4_12b/spectrum_gemma_100prompt.log")
gemma5 = read_spectrum(f"{BASE}/out/gemma4_12b/spectrum_gemma_5prompt.log")
pythia20 = read_spectrum(f"{BASE}/out/pythia/spectrum_20prompt.log")
pythia5 = read_spectrum(f"{BASE}/out/pythia/spectrum_5prompt.log")


def series(rows, target, col):
    layers = sorted(rows)
    dist = np.array([target - l for l in layers])
    vals = np.array([rows[l][col] for l in layers])
    solid = dist > NEAR_TARGET_EXCLUDE  # ausgeklammerte Layer nur markieren
    return dist, vals, solid


# ---------------------------------------------------------------- Design
BG, PANEL = "#0e1117", "#161b24"
FG, DIM = "#e6e8ee", "#8b93a7"
GEMMA_C, PYTHIA_C, BAND = "#2196ce", "#d3782a", "#2a3550"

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

fig.text(0.06, 0.955, "Control run: does a from-scratch 2.8B share the workspace bottleneck?",
         fontsize=21, fontweight="bold", color=FG)
fig.text(0.06, 0.902,
         "Pythia-2.8b (GPT-NeoX, The Pile, no teacher, no post-training) vs. Gemma 4 12B — "
         "same corpus, same Jacobian-Lens, same 12 GB card",
         fontsize=12.5, color=DIM)
fig.text(0.06, 0.865,
         "pythia lens: full stack L0–30 → 31, d_model 2560, 5- & 20-prompt fits · "
         "gemma lens: L33–46 → 47, d_model 3840, 5- & 100-prompt fits",
         fontsize=10.5, color=DIM)


def plot_profile(ax, rows, target, col, color, label, n_prompts):
    dist, vals, solid = series(rows, target, col)
    order = np.argsort(dist)
    dist, vals, solid = dist[order], vals[order], solid[order]
    ax.plot(dist[solid], vals[solid], "-", color=color, lw=2, marker="o",
            ms=4.5, label=f"{label} ({n_prompts}-prompt fit)", zorder=3)
    ax.plot(dist[~solid], vals[~solid], "o", color=color, ms=4.5, mfc="none",
            mew=1.4, zorder=3)
    return dist, vals


# Panel A — PR profile
axA = fig.add_subplot(gs[0, 0])
axA.set_yscale("log")
axA.axhspan(10, 25, color=BAND, alpha=0.9, zorder=0)
dg, vg = plot_profile(axA, gemma100, GEMMA_TARGET, 0, GEMMA_C, "Gemma 4 12B", 100)
dp, vp = plot_profile(axA, pythia20, PYTHIA_TARGET, 0, PYTHIA_C, "Pythia-2.8b", 20)
axA.text(22, 15.7, "10–25 direction corridor (frontier models, paper)",
         fontsize=9, color="#9db4e8", va="center", ha="center")
axA.text(dp[-1], vp[-1] * 1.5, "Pythia", fontsize=10, color=PYTHIA_C,
         fontweight="bold", ha="center")
axA.text(dg[-1], vg[-1] * 1.45, "Gemma", fontsize=10, color=GEMMA_C,
         fontweight="bold", ha="center")
axA.set_title("Effective rank of the layer→output transport  (participation ratio, log scale)",
              fontsize=11.5, loc="left", pad=8)
axA.set_xlabel("layers below the read-out target", fontsize=10)
axA.set_ylabel("effective # of directions", fontsize=10)
axA.set_xlim(0, 32)
axA.invert_xaxis()  # Ausgabe rechts — Leserichtung "durchs Modell nach vorn"
axA.legend(loc="upper left", fontsize=9, framealpha=0.2)
axA.text(0.99, 0.03, "hollow markers: layers next to the target,\nexcluded per pre-registered rule",
         fontsize=8, color=DIM, transform=axA.transAxes, ha="right")

# Panel B — top-25 energy
axB = fig.add_subplot(gs[1, 0])
plot_profile(axB, gemma100, GEMMA_TARGET, 2, GEMMA_C, "Gemma 4 12B", 100)
plot_profile(axB, pythia20, PYTHIA_TARGET, 2, PYTHIA_C, "Pythia-2.8b", 20)
axB.set_title("Share of transport energy carried by the top-25 singular directions",
              fontsize=11.5, loc="left", pad=8)
axB.set_xlabel("layers below the read-out target", fontsize=10)
axB.set_ylabel("% of Σσ²", fontsize=10)
axB.set_xlim(0, 32)
axB.invert_xaxis()
axB.set_ylim(0, 105)
axB.legend(loc="upper left", fontsize=9, framealpha=0.2)
axB.annotate("~86 %", (14, gemma100[33][2]), textcoords="offset points",
             xytext=(0, -16), fontsize=10, color=GEMMA_C, fontweight="bold",
             ha="center")
axB.annotate("13.6 %", (15, pythia20[16][2]), textcoords="offset points",
             xytext=(0, 10), fontsize=10, color=PYTHIA_C, fontweight="bold",
             ha="center")

# Panel C — averaging test
axC = fig.add_subplot(gs[0, 1])
axC.set_yscale("log")


def slope_group(ax, x0, x1, rows_few, rows_many, target, color, head):
    layers = [l for l in sorted(rows_few) if l in rows_many
              and target - l > NEAR_TARGET_EXCLUDE]
    few = np.array([rows_few[l][0] for l in layers])
    many = np.array([rows_many[l][0] for l in layers])
    for f, m in zip(few, many):
        ax.plot([x0, x1], [f, m], "-", color=color, lw=0.8, alpha=0.35, zorder=2)
    gm_f = float(np.exp(np.mean(np.log(few))))
    gm_m = float(np.exp(np.mean(np.log(many))))
    ax.plot([x0, x1], [gm_f, gm_m], "-", color=color, lw=3, marker="o", ms=7,
            zorder=4)
    ax.text((x0 + x1) / 2, max(gm_f, gm_m) * 1.7, head, fontsize=10.5,
            color=color, fontweight="bold", ha="center")
    return gm_f, gm_m


gf, gm = slope_group(axC, 0, 1, gemma5, gemma100, GEMMA_TARGET, GEMMA_C, "Gemma")
pf, pm = slope_group(axC, 2.4, 3.4, pythia5, pythia20, PYTHIA_TARGET, PYTHIA_C, "Pythia")
axC.set_xticks([0, 1, 2.4, 3.4])
axC.set_xticklabels(["5", "100", "5", "20"], fontsize=10)
axC.set_xlabel("prompts averaged into the lens", fontsize=10)
axC.set_ylabel("participation ratio (per layer + geo. mean)", fontsize=10)
axC.set_xlim(-0.5, 4.9)
axC.set_title("The averaging test: shared directions sharpen, private ones blur",
              fontsize=11.5, loc="left", pad=8)
axC.text(1.15, gm, f"{gf:.1f} → {gm:.1f}\nsharpens", fontsize=9.5,
         color=GEMMA_C, ha="left", va="center")
axC.text(3.55, pm, f"{pf:.0f} → {pm:.0f}\nstays broad", fontsize=9.5,
         color=PYTHIA_C, ha="left", va="center")

# Panel D — verdict + concept sequence
axD = fig.add_subplot(gs[1, 1])
axD.set_axis_off()
axD.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=axD.transAxes,
                             boxstyle="round,pad=0.012", fc=PANEL,
                             ec="#2c3444", zorder=0))
axD.text(0.04, 0.94, "Verdict (pre-registered rule): concept transport YES —",
         fontsize=12.5, fontweight="bold", transform=axD.transAxes)
axD.text(0.04, 0.855, "Gemma-style workspace NO", fontsize=12.5,
         fontweight="bold", color=PYTHIA_C, transform=axD.transAxes)
axD.text(0.04, 0.795,
         "No teacher, yet semantics emerge — the lens shows a clean concept relay:",
         fontsize=10, color=DIM, transform=axD.transAxes, va="top")
RELAY = [
    ("“The capital of France is …”", [("France", "L0+"), ("Paris", "L17–18")]),
    ("“A triangle has three …”", [("geometry/math", "L15–16"),
                                  ("triangle/three", "L17"),
                                  ("vertices", "L20+")]),
]
y = 0.68
for prompt, steps in RELAY:
    axD.text(0.04, y, prompt, fontsize=10, style="italic", color=FG,
             transform=axD.transAxes)
    x = 0.08
    y -= 0.072
    for tok, layer in steps:
        axD.text(x, y, tok, fontsize=10, color=PYTHIA_C, fontweight="bold",
                 transform=axD.transAxes)
        axD.text(x, y - 0.055, layer, fontsize=8.5, color=DIM,
                 transform=axD.transAxes)
        x += 0.0145 * len(tok)
        if (tok, layer) != steps[-1]:
            axD.text(x + 0.02, y, "→", fontsize=10, color=DIM,
                     transform=axD.transAxes)
            x += 0.07
    y -= 0.13
axD.text(0.04, y,
         "But the geometry is the opposite: PR grows to ~2 000 of 2 560;\n"
         "top-25 carry 14 % where Gemma carries 86 %; averaging does not\n"
         "sharpen. Evidence against “any transformer does this” — not yet\n"
         "proof of distillation (size, data and post-training still differ).",
         fontsize=9, color=FG, transform=axD.transAxes, va="top",
         linespacing=1.3)

fig.text(0.06, 0.025,
         "Next: Gemma 3 4B pretrained-only — Pythia's size class, Gemma's family recipe, zero post-training: "
         "does the bottleneck appear before instruction tuning?",
         fontsize=9.5, color=DIM)

fig.savefig(OUT_PATH, facecolor=BG)
print(f"saved: {OUT_PATH}", flush=True)
