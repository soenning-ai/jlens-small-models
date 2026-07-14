#!/usr/bin/env python3
"""Resumable Gemma-3-4B-PT Jacobian fit, separate from Gemma 4 and Pythia.

The full stack fits on the card here (34 layers, d_model 2560), so unlike Gemma 4
this lens sees every layer — including the strangely narrow lower half.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import jlens

from gemma3_4b_loader import load_gemma3_4b_lens, require_free_vram

ROOT = Path(__file__).resolve().parents[1]  # repo root
OUT_DIR = ROOT / "out/gemma3_4b"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--corpus", type=Path, default=ROOT / "corpus/prompts.json")
    parser.add_argument("--dim-batch", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    prompts = json.loads(args.corpus.read_text(encoding="utf-8"))["prompts"][:args.n_prompts]
    if not prompts:
        raise SystemExit("the corpus contains no prompts")
    require_free_vram()
    model = load_gemma3_4b_lens()
    source_layers = list(range(model.n_layers - 1))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT_DIR / "fit_ckpt_all.pt"
    print(
        f"Gemma 3 4B PT fit: {model.n_layers} layers, d_model {model.d_model}, "
        f"{len(source_layers)} source layers, {len(prompts)} prompts",
        flush=True,
    )
    lens = jlens.fit(
        model,
        prompts,
        source_layers=source_layers,
        dim_batch=args.dim_batch,
        max_seq_len=args.max_seq_len,
        checkpoint_path=str(checkpoint),
        checkpoint_every=1,
        resume=not args.fresh,
    )
    n_done = lens.n_prompts
    lens_out = OUT_DIR / f"jacobian_lens_all_{n_done}prompt.pt"
    lens.save(lens_out)
    checkpoint_snapshot = OUT_DIR / f"fit_ckpt_all_{n_done}prompt.pt"
    shutil.copy2(checkpoint, checkpoint_snapshot)
    print(f"lens saved: {lens_out}")
    print(f"checkpoint snapshot: {checkpoint_snapshot}")


if __name__ == "__main__":
    main()
