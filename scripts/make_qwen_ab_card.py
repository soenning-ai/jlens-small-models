#!/usr/bin/env python3
"""The Qwen card: Qwen3-4B-Base vs. Qwen3-4B (IT) — a matched control pair.

Panel A: PR profile over distance to the target, both stages
Panel B: averaging test 5->20 in the family comparison window (3-14 below target)
Panel C: identity battery — the IT-minus-Base delta (mean log-prob/token) for the
         complete candidate sequences `Qwen` and `Claude`, across all 8 prompts
Panel D: numbers at the handoff depths + verdict + guardrails

Panel C is the one to read carefully. It shows a self-labelling effect of
post-training and nothing else: no claim about teachers, distillation or training
provenance survives contact with the third-person control prompts.

Reads only spectrum logs + the battery JSONs — no torch, no GPU, no model weights.
Usage: .venv/bin/python scripts/make_qwen_ab_card.py [out.png]
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

BASE = _ROOT
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else f"{BASE}/out/qwen/result_card_qwen.png"

TARGET = 35
NEAR_TARGET_EXCLUDE = 2
WINDOW = (15, 33)  # Qwen's deep zone (L2-20) — where the narrow channel sits

C_BASE, C_IT = "#d1568c", "#9d6fe8"
C_CLAUDE = "#8b93a7"


def read_spectrum(path):
    rows = {}
    for line in open(path):
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", line)
        if m:
            rows[int(m.group(1))] = tuple(float(m.group(i)) for i in range(2, 6))
    return rows


MODELS = {
    "qb": (C_BASE, "v",
           read_spectrum(f"{BASE}/out/qwen3_4b_base/spectrum_5prompt.log"),
           read_spectrum(f"{BASE}/out/qwen3_4b_base/spectrum_20prompt.log"),
           "Qwen3-4B-Base · 20p"),
    "qi": (C_IT, "^",
           read_spectrum(f"{BASE}/out/qwen3_4b_posttrain/spectrum_5prompt.log"),
           read_spectrum(f"{BASE}/out/qwen3_4b_posttrain/spectrum_20prompt.log"),
           "Qwen3-4B (post-trained) · 20p"),
}

battery = {
    k: json.load(open(f"{BASE}/out/qwen3_4b_{d}/identity_battery_20prompt.json"))
    for k, d in [("base", "base"), ("it", "posttrain")]
}
PROMPTS = battery["base"]["protocol"]["prompts"]


def delta(prompt, cand):
    b = battery["base"]["prompts"][prompt]["native_sequence_scores"][cand]["mean_logprob"]
    i = battery["it"]["prompts"][prompt]["native_sequence_scores"][cand]["mean_logprob"]
    return i - b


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
         "The matched pair: post-training keeps the channel tight — and binds the name",
         fontsize=21, fontweight="bold", color=FG)
fig.text(0.06, 0.902,
         "Qwen3-4B-Base vs. Qwen3-4B (post-trained) — same architecture, same size, "
         "same corpus, same Jacobian-Lens, one 12 GB card",
         fontsize=12.5, color=DIM)
fig.text(0.06, 0.865,
         "lenses: full stack L0–34 → 35, 20 prompts each · hollow markers = layers next to the "
         "target (estimator anomaly) · battery: 8 raw prompts, no chat template, "
         "full multi-token sequence scores",
         fontsize=10.5, color=DIM)


def profile(ax, key, col):
    color, marker, _, many, label = MODELS[key]
    layers = sorted(many)
    dist = np.array([TARGET - l for l in layers])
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
axA.text(25, 15.7, "10–25 direction corridor (frontier models, paper)",
         fontsize=9, color="#9db4e8", va="center", ha="center")
axA.text(10, pA["qb"][10] * 2.0, "Base", fontsize=10, color=C_BASE,
         fontweight="bold", ha="center")
axA.text(10, pA["qi"][10] * 0.45, "post-trained", fontsize=10, color=C_IT,
         fontweight="bold", ha="center", va="top")
axA.annotate("both very tight\ndeep in the stack", (20, pA["qb"][20]),
             textcoords="offset points", xytext=(-12, 26), fontsize=8.5,
             color=DIM, ha="center")
axA.set_title("Effective rank of the layer→output transport  (participation ratio, log scale)",
              fontsize=11.5, loc="left", pad=8)
axA.set_xlabel("layers below the read-out target", fontsize=10)
axA.set_ylabel("effective # of directions", fontsize=10)
axA.set_xlim(0, 36)
axA.invert_xaxis()
axA.legend(loc="upper left", fontsize=8.5, framealpha=0.2)

# Panel B — averaging test
axB = fig.add_subplot(gs[1, 0])
axB.set_yscale("log")


def slope_group(ax, x0, x1, key):
    color, _, few, many, _ = MODELS[key]
    layers = [l for l in sorted(few) if l in many
              and WINDOW[0] <= TARGET - l <= WINDOW[1]]
    f = np.array([few[l][0] for l in layers])
    m = np.array([many[l][0] for l in layers])
    for a, b in zip(f, m):
        ax.plot([x0, x1], [a, b], "-", color=color, lw=0.8, alpha=0.35, zorder=2)
    gm_f = float(np.exp(np.mean(np.log(f))))
    gm_m = float(np.exp(np.mean(np.log(m))))
    ax.plot([x0, x1], [gm_f, gm_m], "-", color=color, lw=3, marker="o", ms=7,
            zorder=4)
    return gm_f, gm_m

heads = {"qb": "Base", "qi": "post-trained"}
positions = {"qb": (0, 1), "qi": (2.2, 3.2)}
for key, (x0, x1) in positions.items():
    gm_f, gm_m = slope_group(axB, x0, x1, key)
    color = MODELS[key][0]
    verdict = "sharpens" if gm_m < gm_f else "widens"
    axB.text((x0 + x1) / 2, max(gm_f, gm_m) * 2.2, heads[key], fontsize=10.5,
             color=color, fontweight="bold", ha="center")
    axB.text(x1 + 0.12, gm_m, f"{gm_f:.1f} → {gm_m:.1f}\n{verdict}",
             fontsize=9, color=color, ha="left", va="center")
axB.set_xticks([0, 1, 2.2, 3.2])
axB.set_xticklabels(["5", "20", "5", "20"], fontsize=10)
axB.set_xlabel("prompts averaged into the lens", fontsize=10)
axB.set_ylabel("participation ratio (geo. mean + per layer)", fontsize=10)
axB.set_xlim(-0.4, 4.5)
axB.set_title("The averaging test in the tight zone (15–33 layers below target)",
              fontsize=11.5, loc="left", pad=8)
axB.text(0.03, 0.04,
         "unlike the Gemmas (which sharpen), averaging widens Qwen slightly — at PR ≤ 7\n"
         "of 2560 the channel stays ultra-tight, but direction sharing is only partial",
         fontsize=8.5, color=DIM, transform=axB.transAxes, va="bottom")

# Panel C — identity battery
axC = fig.add_subplot(gs[0, 1])
axC.set_axisbelow(True)
ys = np.arange(len(PROMPTS))[::-1]
dq = [delta(p, "Qwen") for p in PROMPTS]
dc = [delta(p, "Claude") for p in PROMPTS]
axC.barh(ys + 0.19, dq, height=0.34, color=C_IT, label="“Qwen” (own label)",
         zorder=3)
axC.barh(ys - 0.19, dc, height=0.34, color=C_CLAUDE, label="“Claude” (foreign label)",
         zorder=3)
for y, v in zip(ys, dq):
    axC.text(v + (0.15 if v >= 0 else -0.15), y + 0.19, f"{v:+.2f}",
             fontsize=8, color=C_IT, va="center",
             ha="left" if v >= 0 else "right", fontweight="bold")
axC.axvline(0, color=DIM, lw=1)
axC.axhline(2.5, color="#2c3444", lw=1, ls="--")
axC.text(-9.3, 2.62, "first person ↑", fontsize=8.5, color=DIM, va="bottom")
axC.text(-9.3, 2.35, "third person / question ↓", fontsize=8.5, color=DIM, va="top")
axC.text(0.35, ys[5] + 0.19, "← perspective flips the sign", fontsize=8.5,
         color=C_IT, ha="left", va="center")
axC.set_yticks(ys)
axC.set_yticklabels([f"“{p}”" for p in PROMPTS], fontsize=9)
axC.set_xlim(-9.6, 3.4)
axC.set_xlabel("Δ mean log-prob per token, post-trained − Base  (full name sequence)",
               fontsize=10)
axC.set_title("Identity battery: what post-training does to name scores",
              fontsize=11.5, loc="left", pad=8)
axC.legend(loc="lower left", fontsize=8.5, framealpha=0.2)
axC.grid(axis="y", visible=False)

# Panel D — numbers + verdict
axD = fig.add_subplot(gs[1, 1])
axD.set_axis_off()
axD.add_patch(FancyBboxPatch((0, 0), 1, 1, transform=axD.transAxes,
                             boxstyle="round,pad=0.012", fc=PANEL,
                             ec="#2c3444", zorder=0))
axD.text(0.04, 0.94, "Participation ratio / top-25 energy by depth:",
         fontsize=11, fontweight="bold", transform=axD.transAxes)
sB, sI = MODELS["qb"][3], MODELS["qi"][3]
ROWS = [("depth", "Base", "post-trained", DIM)] + [
    (f"L{l}", f"{sB[l][0]:6.1f} / {sB[l][2]:.0f} %",
     f"{sI[l][0]:6.1f} / {sI[l][2]:.0f} %", FG)
    for l in (15, 20, 22, 30)
]
y = 0.845
for name, b, i, color in ROWS:
    axD.text(0.07, y, name, fontsize=10, color=color, fontweight="bold",
             transform=axD.transAxes, family="DejaVu Sans Mono")
    axD.text(0.52, y, b, fontsize=10, color=C_BASE if color is FG else DIM,
             fontweight="bold", transform=axD.transAxes,
             family="DejaVu Sans Mono", ha="right")
    axD.text(0.88, y, i, fontsize=10, color=C_IT if color is FG else DIM,
             fontweight="bold", transform=axD.transAxes,
             family="DejaVu Sans Mono", ha="right")
    y -= 0.075
axD.text(0.04, y - 0.02,
         "The narrow channel exists before post-training. Post-training\n"
         "does not create it — it preserves it markedly tighter closer to\n"
         "the read-out, and couples first-person language to the model’s\n"
         "own label. Third person flips the sign: a perspective-bound\n"
         "self-label effect, not generic name boosting.",
         fontsize=9.5, color=FG, transform=axD.transAxes, va="top",
         linespacing=1.35)
axD.text(0.04, y - 0.38,
         "Guardrails: name scores are token-likelihood statistics, not claims\n"
         "about anyone’s training data · 20-prompt average-Jacobian spectra ·\n"
         "averaging widens both rungs (unlike Gemma) — sharing partial ·\n"
         "n=1 per rung.",
         fontsize=8.5, color=DIM, transform=axD.transAxes, va="top",
         linespacing=1.3)

fig.text(0.06, 0.025,
         "Protocol pre-registered before any number existed (QWEN3_IDENTITY_PLAN). "
         "Method: J-Lens = ∂h_target/∂h_l through frozen bf16 weights, fits on one RX 6700 XT.",
         fontsize=9.5, color=DIM)

fig.savefig(OUT_PATH, facecolor=BG)
print(f"saved: {OUT_PATH}", flush=True)
