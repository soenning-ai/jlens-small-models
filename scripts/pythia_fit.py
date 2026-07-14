#!/usr/bin/env python3
"""Fit the Pythia Jacobian lens — kept separate from the Gemma track.

Uses exactly the same wikitext corpus, but Pythia's tokenizer and a complete
32-layer model on the GPU. One backward covers all source layers at once, so the
checkpoints live under ``out/pythia`` only.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from pythia_loader import load_pythia_lens, require_free_vram

import jlens

ROOT = Path(__file__).resolve().parents[1]  # repo root
DEFAULT_CORPUS = ROOT / "corpus/prompts.json"
OUT_DIR = ROOT / "out/pythia"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--dim-batch", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--fresh", action="store_true", help="ignore an existing Pythia checkpoint")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    prompts = json.loads(args.corpus.read_text(encoding="utf-8"))["prompts"][:args.n_prompts]
    if not prompts:
        raise SystemExit("the corpus contains no prompts")
    require_free_vram()
    model = load_pythia_lens()
    source_layers = list(range(model.n_layers - 1))  # L0..30, target L31
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT_DIR / "fit_ckpt_all.pt"
    print(
        f"Pythia fit: {model.n_layers} layers, d_model {model.d_model}, "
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
    # The live checkpoint stays the resume source. On top of that, every stage the
    # fit reaches is stored immutably: the 5-prompt spectrum and its Jacobian sums
    # therefore stay exactly comparable with the later 100-prompt fit, instead of
    # being overwritten on resume. The averaging test depends on that.
    n_done = lens.n_prompts
    lens_out = OUT_DIR / f"jacobian_lens_all_{n_done}prompt.pt"
    lens.save(lens_out)
    checkpoint_snapshot = OUT_DIR / f"fit_ckpt_all_{n_done}prompt.pt"
    shutil.copy2(checkpoint, checkpoint_snapshot)
    print(f"lens saved: {lens_out}")
    print(f"checkpoint snapshot: {checkpoint_snapshot}")


if __name__ == "__main__":
    main()
