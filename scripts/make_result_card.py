#!/usr/bin/env python3
"""The Gemma 4 12B result card, as a PNG.

Panel A: participation ratio per layer (computed live from the lens file)
Panel B: energy concentration (top-10/25/100) per layer
Panel C: cross-lingual lock-in (the cheese/windmills prompt; a stored viewer
         output, because the viewer needs the GPU — frozen here rather than live)

Panels A and B run on CPU from the saved lens file, so this does not disturb a GPU
fit in progress. Re-run it after a bigger fit and A/B simply update themselves.

Usage: .venv/bin/python scripts/make_result_card.py [lens.pt] [out.png]
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import sys

import torch

torch.set_num_threads(4)  # a concurrent fit needs the CPU too

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LENS_PATH = sys.argv[1] if len(sys.argv) > 1 else (
    str(_ROOT / "out" / "gemma4_12b" / "jacobian_lens_upper.pt")
)
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else (
    str(_ROOT / "out" / "gemma4_12b" / "result_card.png")
)

# ---------------------------------------------------------------- Spektrum
from jlens.lens import JacobianLens

lens = JacobianLens.load(LENS_PATH)
n_prompts = lens.n_prompts
layers, prs, top10, top25, top100 = [], [], [], [], []
for layer in lens.source_layers:
    J = lens.jacobians[layer].float()
    s = torch.linalg.svdvals(J)
    e = s**2
    total = e.sum()
    layers.append(layer)
    prs.append((total**2 / (e**2).sum()).item())
    top10.append((e[:10].sum() / total * 100).item())
    top25.append((e[:25].sum() / total * 100).item())
    top100.append((e[:100].sum() / total * 100).item())
    print(f"L{layer}: PR {prs[-1]:.1f}", flush=True)

# ------------------------------------------- eingefrorene Viewer-Ausgabe
# From stage3_apply.py, position -2, 100-prompt lens. Language tag:
# en = English mention of the target concept, de = German, x = neither.
PROMPT_DE = "Fakt: Die Hauptstadt des Landes, das für Käse und Windmühlen bekannt ist, heißt"
LOCKIN = [
    (33, [("Switzerland", "x"), ("Europe", "x"), ("Southwestern", "x"), ("Scotland", "x")]),
    (35, [("Switzerland", "x"), ("Spain", "x"), ("Switzerland", "x"), ("France", "x")]),
    (37, [("Netherlands", "en"), ("Spain", "x"), ("France", "x"), ("Portugal", "x")]),
    (38, [("Netherlands", "en"), ("Netherlands", "en"), ("Niederlande", "de"), ("Spain", "x")]),
    (40, [("Netherlands", "en"), ("Spain", "x"), ("Netherlands", "en"), ("Kingdom", "x")]),
    (42, [("Netherlands", "en"), ("Deutschland", "x"), ("Niederlande", "de"), ("Spain", "x")]),
    (44, [("Netherlands", "en"), ("Deutschland", "x"), ("Niederlande", "de"), ("Netherlands", "en")]),
]

# ---------------------------------------------------------------- Design
BG, PANEL = "#0e1117", "#161b24"
FG, DIM = "#e6e8ee", "#8b93a7"
ACCENT, EN_C, DE_C, BAND = "#5ec8f2", "#5ec8f2", "#f2a65e", "#2a3550"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": "#2c3444", "axes.labelcolor": FG,
    "xtick.color": DIM, "ytick.color": DIM, "text.color": FG,
    "font.family": "DejaVu Sans", "axes.grid": True,
    "grid.color": "#232a38", "grid.linewidth": 0.7,
})

fig = plt.figure(figsize=(16, 9), dpi=200)
gs = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.82, bottom=0.09,
                      hspace=0.45, wspace=0.22, width_ratios=[1.05, 1])

fig.text(0.06, 0.955, "Does a 12B have a global workspace?",
         fontsize=23, fontweight="bold", color=FG)
fig.text(0.06, 0.905,
         "Anthropic's Jacobian-Lens (anthropics/jacobian-lens) on Gemma 4 12B — "
         "bf16 gradients on a single 12 GB RX 6700 XT",
         fontsize=12.5, color=DIM)
fig.text(0.06, 0.868,
         f"lens: layers 33–46 → 47 (upper half) · d_model 3840 · "
         f"{n_prompts}-prompt fit · built with Claude Code",
         fontsize=10.5, color=DIM)

# Panel A — Participation Ratio
axA = fig.add_subplot(gs[0, 0])
axA.axhspan(10, 25, color=BAND, alpha=0.9, zorder=0)
axA.text(layers[0] - 0.3, 24.2, "10–25 direction corridor reported for frontier models",
         fontsize=9, color="#9db4e8", va="top")
axA.bar(layers, prs, color=ACCENT, width=0.7, zorder=3)
axA.set_title("Effective rank of the layer→output transport  (participation ratio of σ(J$_l$))",
              fontsize=11.5, loc="left", pad=8)
axA.set_xlabel("source layer", fontsize=10)
axA.set_ylabel("effective # of directions", fontsize=10)
axA.set_ylim(0, max(max(prs) * 1.25, 30))
axA.text(layers[-1] + 0.4, max(max(prs) * 1.25, 30) * 0.93,
         "out of 3 840\npossible directions", fontsize=9, color=DIM,
         ha="right", va="top")

# Panel B — energy concentration
axB = fig.add_subplot(gs[1, 0])
for vals, lbl, c, ls in [(top10, "top 10 directions", "#f2a65e", "-"),
                         (top25, "top 25", ACCENT, "-"),
                         (top100, "top 100", DIM, "--")]:
    axB.plot(layers, vals, ls, color=c, lw=2, marker="o", ms=4, label=lbl)
axB.set_title("Share of transport energy carried by the top-k singular directions",
              fontsize=11.5, loc="left", pad=8)
axB.set_xlabel("source layer", fontsize=10)
axB.set_ylabel("% of Σσ²", fontsize=10)
axB.set_ylim(0, 105)
axB.legend(loc="lower left", fontsize=9, framealpha=0.2)

# Panel C — cross-lingual lock-in (full right-hand column)
axC = fig.add_subplot(gs[:, 1])
axC.set_axis_off()
axC.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=axC.transAxes,
                             boxstyle="round,pad=0.012", fc=PANEL,
                             ec="#2c3444", zorder=0))
axC.text(0.04, 0.955, "Bonus finding: the concept locks in English first",
         fontsize=13, fontweight="bold", transform=axC.transAxes)
axC.text(0.04, 0.905, "German prompt, lens read-out per layer:",
         fontsize=10, color=DIM, transform=axC.transAxes)
axC.text(0.04, 0.855, f"“{PROMPT_DE[:41]}\n{PROMPT_DE[41:]}”",
         fontsize=10.5, style="italic", color=FG, transform=axC.transAxes)

y = 0.76
for layer, toks in LOCKIN:
    axC.text(0.04, y, f"L{layer}", fontsize=11, color=DIM,
             fontweight="bold", transform=axC.transAxes)
    x = 0.14
    for tok, lang in toks:
        c = {"en": EN_C, "de": DE_C, "x": "#5a637a"}[lang]
        w = {"en": "bold", "de": "bold", "x": "normal"}[lang]
        axC.text(x, y, tok, fontsize=10.5, color=c, fontweight=w,
                 transform=axC.transAxes)
        x += 0.055 + 0.0135 * len(tok)
    y -= 0.077

axC.text(0.04, y - 0.01,
         "→ English “Netherlands” arrives at L37 and locks at L38;\n"
         "    German “Niederlande” trails it by rank until the end — a shared,\n"
         "    language-independent concept space, visible in the stream.",
         fontsize=10.5, color=FG, transform=axC.transAxes, va="top")
axC.text(0.04, 0.045, "■ English concept token", fontsize=9.5, color=EN_C,
         transform=axC.transAxes)
axC.text(0.34, 0.045, "■ German concept token", fontsize=9.5, color=DE_C,
         transform=axC.transAxes)
axC.text(0.64, 0.045, "■ other candidates", fontsize=9.5, color="#5a637a",
         transform=axC.transAxes)

fig.text(0.06, 0.025,
         "Method: J-Lens fit = ∂h_final/∂h_l via backward through frozen bf16 weights; "
         "upper layers resident in VRAM, autograd graph rooted on-GPU (17 min → 1.2 s per pass, ~800×).",
         fontsize=9.5, color=DIM)

fig.savefig(OUT_PATH, facecolor=BG)
print(f"saved: {OUT_PATH}", flush=True)
