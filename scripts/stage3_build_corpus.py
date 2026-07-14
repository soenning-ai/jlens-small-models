#!/usr/bin/env python3
"""Build the fit corpus: 150 web-text paragraphs (wikitext-103), each >= 128 tokens.

Generic English web text, following the paper. The lens is a linear map in residual
space, and the viewer results here show it reads across languages anyway — so the
corpus language does not have to match the language you later probe in.

Output: corpus/prompts.json, with source and filter criteria in the header. The
selection is deterministic, so this regenerates the exact corpus shipped in the repo.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root


import json
import os
import time

os.environ.setdefault("HF_HOME", str(_ROOT / "hf"))

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_ID = "google/gemma-4-12B-it"
N_PROMPTS = 150
MIN_TOKENS = 128
OUT = str(_ROOT / "corpus" / "prompts.json")


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")

    prompts: list[str] = []
    for row in ds:
        text = row["text"].strip()
        # Skip section headings ("= = Section = =") and short lines.
        if not text or text.startswith("=") or len(text) < 400:
            continue
        n_tokens = len(tokenizer(text, truncation=False).input_ids)
        if n_tokens >= MIN_TOKENS:
            prompts.append(text)
        if len(prompts) >= N_PROMPTS:
            break

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": "Salesforce/wikitext / wikitext-103-raw-v1 / train",
                "filter": f"paragraphs >= {MIN_TOKENS} Gemma tokens, no headings",
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "n": len(prompts),
                "prompts": prompts,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    print(f"{len(prompts)} prompts -> {OUT}")


if __name__ == "__main__":
    main()
