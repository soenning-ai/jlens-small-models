#!/usr/bin/env python3
"""Stage 3: fit the Jacobian lens on Gemma 4 12B (upper half of the model).

Fits J_l for layers 33..46 (target: 47) over the corpus in corpus/prompts.json.
Checkpoints after every prompt (atomic, resumable) — an abort costs at most one
prompt (~14 min). One backward yields the gradients for ALL source layers at once,
so fitting all 14 lens levels costs exactly what fitting one would.

Only the upper half: layers 0-32 do not fit in 12 GB alongside the graph.

PREREQUISITE: the card must be free (~11.4 GB). If an inference server is running:
    systemctl stop ollama
Run:
    python scripts/stage3_fit.py            # from the repo root

Detach long runs from your shell — `setsid nohup python scripts/stage3_fit.py &` —
or a reaped parent process will take a 24-hour fit down with it.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import json
import logging
import sys

sys.path.insert(0, str(_ROOT / "scripts"))
from gemma_split import DEFAULT_SPLIT, load_split_model, require_free_vram

import jlens

CORPUS = str(_ROOT / "corpus" / "prompts.json")
N_PROMPTS = int(sys.argv[1]) if len(sys.argv) > 1 else 100  # e.g. `stage3_fit.py 5`
CHECKPOINT = str(_ROOT / "out" / "gemma4_12b" / "fit_ckpt_upper.pt")
LENS_OUT = str(_ROOT / "out" / "gemma4_12b" / "jacobian_lens_upper.pt")
DIM_BATCH = 8
MAX_SEQ_LEN = 128


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S"
    )
    import torch

    require_free_vram()
    with open(CORPUS, encoding="utf-8") as f:
        prompts = json.load(f)["prompts"][:N_PROMPTS]

    model = load_split_model(DEFAULT_SPLIT)
    source_layers = list(range(DEFAULT_SPLIT, model.n_layers - 1))  # 33..46

    import os

    os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)
    lens = jlens.fit(
        model,
        prompts,
        source_layers=source_layers,
        dim_batch=DIM_BATCH,
        max_seq_len=MAX_SEQ_LEN,
        checkpoint_path=CHECKPOINT,
        checkpoint_every=1,
        resume=True,
    )
    lens.save(LENS_OUT)
    print(f"lens saved: {LENS_OUT}")


if __name__ == "__main__":
    main()
