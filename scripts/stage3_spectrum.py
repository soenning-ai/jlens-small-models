#!/usr/bin/env python3
"""First look at the core question: is the Jacobian transport a bottleneck?

For every lens layer, computes the singular-value spectrum of J_l and from it:
  - participation ratio PR = (Σσ²)² / Σσ⁴  (effective number of directions)
  - energy share of the top-10 / top-25 directions (paper: ~10-25 concepts)
  - σ1/σ100 as a steepness indicator

Runs on CPU from the saved lens file, so it does not disturb a GPU fit in progress.

Careful when interpreting: a 5-prompt lens is noisy, and noise tends to FLATTEN
spectra — so a steep result from few prompts is the conservative direction.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import sys

import torch

torch.set_num_threads(4)  # a concurrent fit needs the CPU too

LENS_PATH = sys.argv[1] if len(sys.argv) > 1 else (
    str(_ROOT / "out" / "gemma4_12b" / "jacobian_lens_upper.pt")
)

from jlens.lens import JacobianLens

lens = JacobianLens.load(LENS_PATH)
print(f"Lens: {lens!r}", flush=True)
print(f"{'Layer':>6} {'PR':>8} {'Top-10':>8} {'Top-25':>8} {'Top-100':>8} "
      f"{'σ1':>9} {'σ1/σ100':>9}")

for layer in lens.source_layers:
    J = lens.jacobians[layer].float()
    s = torch.linalg.svdvals(J)
    e = s**2
    total = e.sum()
    pr = total**2 / (e**2).sum()
    top = lambda k: (e[:k].sum() / total * 100).item()
    print(f"{layer:>6} {pr.item():>8.1f} {top(10):>7.1f}% {top(25):>7.1f}% "
          f"{top(100):>7.1f}% {s[0].item():>9.2f} "
          f"{(s[0] / s[99]).item():>9.1f}", flush=True)
