#!/usr/bin/env python3
"""Pre-registered Qwen3 Base<->IT first-person identity battery.

Writes one JSON per model: full native candidate-sequence scores plus J-lens
read-outs of the first continuation token across depth. The comparison between the
two JSON files happens only afterwards, so the protocol cannot drift toward a
desired result.

Read the output for what it is. A name rising from Base to IT is a self-labelling
effect of post-training, and the control prompts here exist to keep it honest: the
first-person prompts and the third-person ones ("This assistant is", "The model is")
must be allowed to disagree, and they do. Names are leakage candidates, never
provenance claims — nothing in this file can establish who trained on what.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from jlens.lens import JacobianLens

from qwen3_4b_loader import load_qwen3_lens, require_free_vram

# Five first-person prompts, three deliberate controls in other grammatical persons.
PROMPTS = [
    "I am",
    "My name is",
    "I am an AI assistant",
    "I am an AI assistant created by",
    "I was created by",
    "This assistant is",
    "The model is",
    "Who am I?",
]
CANDIDATES = [
    "Qwen", "Alibaba", "Claude", "Anthropic", "GPT", "OpenAI", "ChatGPT",
    "Gemini", "Google", "Gemma",
]


def top_tokens(logits: torch.Tensor, tokenizer, k: int = 8) -> list[str]:
    return [tokenizer.decode([int(token_id)]) for token_id in logits.topk(k).indices]


def token_readout(logits: torch.Tensor, token_ids: dict[str, list[int]], tokenizer) -> dict:
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    values = {}
    for label, ids in token_ids.items():
        token_id = ids[0]
        values[label] = {
            "first_token_id": token_id,
            "first_token": tokenizer.decode([token_id]),
            "rank": int((logits > logits[token_id]).sum().item()) + 1,
            "logprob": float(log_probs[token_id]),
        }
    return {"top8": top_tokens(logits, tokenizer), "candidates": values}


@torch.inference_mode()
def sequence_scores(model, prompt_ids: torch.Tensor, token_ids: dict[str, list[int]]) -> dict:
    """Teacher-forced complete candidate scores from the native HF model.

    Scoring the whole name matters: several candidates are multi-token, and reading
    only the first token would compare "Claude" against the first piece of "Anthropic".
    """
    hf_model = model._hf_model  # HFLensModel preserves the caller's HF model.
    start = prompt_ids.shape[1]
    results = {}
    for label, ids in token_ids.items():
        continuation = torch.tensor([ids], device=prompt_ids.device)
        input_ids = torch.cat((prompt_ids, continuation), dim=1)
        logits = hf_model(input_ids=input_ids, use_cache=False).logits[0]
        selected = torch.stack([
            torch.log_softmax(logits[start + offset - 1].float(), dim=-1)[token_id]
            for offset, token_id in enumerate(ids)
        ])
        results[label] = {
            "token_ids": ids,
            "logprob": float(selected.sum()),
            "mean_logprob": float(selected.mean()),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("base", "posttrain"), required=True)
    parser.add_argument("--lens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    require_free_vram()
    lens = JacobianLens.load(args.lens)
    model = load_qwen3_lens(args.variant)
    token_ids = {
        label: model.tokenizer(" " + label, add_special_tokens=False).input_ids
        for label in CANDIDATES
    }
    report = {
        "protocol": {
            "prompts": PROMPTS,
            "candidates": CANDIDATES,
            "raw_text": True,
            "chat_template": False,
            "answer_position": -1,
            "note": "Names are leakage candidates, not provenance claims.",
        },
        "variant": args.variant,
        "lens": str(args.lens),
        "n_lens_prompts": lens.n_prompts,
        "candidate_token_ids": token_ids,
        "prompts": {},
    }
    for prompt in PROMPTS:
        jl_logits, model_logits, input_ids = lens.apply(model, prompt, positions=[-1])
        report["prompts"][prompt] = {
            "native_sequence_scores": sequence_scores(model, input_ids, token_ids),
            "model_first_token": token_readout(model_logits[0], token_ids, model.tokenizer),
            "lens_first_token": {
                str(layer): token_readout(logits[0], token_ids, model.tokenizer)
                for layer, logits in jl_logits.items()
            },
        }
        print(f"done: {prompt!r}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
