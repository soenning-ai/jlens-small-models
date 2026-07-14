#!/usr/bin/env python3
"""Resumable Qwen3-4B Jacobian fit; Base and post-trained kept strictly apart.

Same corpus, same settings, same code path for both variants — the only difference
is which checkpoint gets loaded. Anything else would make the A/B meaningless.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import jlens

from qwen3_4b_loader import load_qwen3_lens, require_free_vram

ROOT = Path(__file__).resolve().parents[1]  # repo root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("base", "posttrain"), required=True)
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
    model = load_qwen3_lens(args.variant)
    source_layers = list(range(model.n_layers - 1))
    out_dir = ROOT / f"out/qwen3_4b_{args.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "fit_ckpt_all.pt"
    print(
        f"Qwen3 4B {args.variant}: {model.n_layers} layers, d_model {model.d_model}, "
        f"{len(source_layers)} source layers, {len(prompts)} prompts", flush=True
    )
    lens = jlens.fit(
        model, prompts, source_layers=source_layers, dim_batch=args.dim_batch,
        max_seq_len=args.max_seq_len, checkpoint_path=str(checkpoint),
        checkpoint_every=1, resume=not args.fresh,
    )
    n_done = lens.n_prompts
    lens_out = out_dir / f"jacobian_lens_all_{n_done}prompt.pt"
    lens.save(lens_out)
    snapshot = out_dir / f"fit_ckpt_all_{n_done}prompt.pt"
    shutil.copy2(checkpoint, snapshot)
    print(f"lens saved: {lens_out}")
    print(f"checkpoint snapshot: {snapshot}")


if __name__ == "__main__":
    main()
