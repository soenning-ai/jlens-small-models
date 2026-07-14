#!/usr/bin/env python3
"""Subspace overlap across depth — one channel, or a relay race?

For every layer pair (l, m): the overlap of the top-k singular subspaces of the
fitted J_l, measured as ||U_l^T U_m||_F² / k ∈ [0, 1] (1 = identical subspace,
0 = orthogonal; the random baseline for k=25 in d=3840 is ~0.007).

Two sides: V (right singular vectors = which residual-stream directions the layer
READS) and U (left = where it WRITES at the target, L47). Runs on CPU from the
lens file.

Usage: .venv/bin/python scripts/make_subspace_overlap.py [lens.pt] [out.png]
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import sys

import torch

torch.set_num_threads(8)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jlens.lens import JacobianLens

LENS_PATH = sys.argv[1] if len(sys.argv) > 1 else (
    str(_ROOT / "out" / "gemma4_12b" / "jacobian_lens_upper.pt")
)
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else (
    str(_ROOT / "out" / "gemma4_12b" / "subspace_overlap.png")
)
K = 25

lens = JacobianLens.load(LENS_PATH)
layers = list(lens.source_layers)
n = len(layers)

Us, Vs = [], []
for layer in layers:
    J = lens.jacobians[layer].float()
    U, S, Vh = torch.linalg.svd(J, full_matrices=False)
    Us.append(U[:, :K])
    Vs.append(Vh[:K, :].T)
    print(f"SVD L{layer} fertig", flush=True)


def overlap_matrix(mats):
    M = torch.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            o = (mats[i].T @ mats[j]).pow(2).sum() / K
            M[i, j] = M[j, i] = o
    return M


OV = overlap_matrix(Vs)  # Lese-Seite (Residual-Stream-Richtungen)
OU = overlap_matrix(Us)  # Schreib-Seite (Ankunft bei L47)

# ---------------------------------------------------------------- Plot
BG, PANEL, FG, DIM = "#0e1117", "#161b24", "#e6e8ee", "#8b93a7"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": "#2c3444", "axes.labelcolor": FG,
    "xtick.color": DIM, "ytick.color": DIM, "text.color": FG,
    "font.family": "DejaVu Sans",
})
fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=200)
fig.subplots_adjust(left=0.05, right=0.98, top=0.78, bottom=0.14, wspace=0.15)

fig.text(0.05, 0.945, "One channel or a relay? Overlap of the top-25 transport directions",
         fontsize=20, fontweight="bold", color=FG)
fig.text(0.05, 0.885,
         "Subspace overlap ‖Uᵀ·U‖²_F / 25 between layer pairs — 1 = same subspace, "
         "0 = orthogonal (random baseline ≈ 0.007) — Gemma 4 12B, 100-prompt lens",
         fontsize=11.5, color=DIM)

TITLES = [
    "READ side (V of J$_l$): which residual-stream\ndirections each layer's transport picks up",
    "WRITE side (U of J$_l$): where the transport\nlands in the final layer (L47)",
]
for ax, M, title in zip(axes, [OV, OU], TITLES):
    im = ax.imshow(M.numpy(), vmin=0, vmax=1, cmap="magma")
    ax.set_title(title, fontsize=11.5, loc="left", pad=10, color=FG)
    ax.set_xticks(range(n), [str(l) for l in layers], fontsize=8.5)
    ax.set_yticks(range(n), [str(l) for l in layers], fontsize=8.5)
    ax.set_xlabel("source layer", fontsize=10)
    for i in range(n):
        for j in range(n):
            v = M[i, j].item()
            s = f"{v:.2f}"
            s = "1." if s == "1.00" else s[1:]
            ax.text(j, i, s, ha="center", va="center", fontsize=6.8,
                    color="#e6e8ee" if v < 0.55 else "#10131a")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=8, colors=DIM)
    cb.outline.set_edgecolor("#2c3444")

fig.text(0.05, 0.055,
         "Fitted J_l = mean Jacobian ∂h₄₇/∂h_l over 100 prompts; top-25 singular "
         "directions carry ~86% of transport energy per layer.",
         fontsize=9.5, color=DIM)

fig.savefig(OUT_PATH, facecolor=BG)
print(f"saved: {OUT_PATH}", flush=True)
