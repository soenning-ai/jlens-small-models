# Does a 12B model have a global workspace?

Anthropic's [jacobian-lens](https://github.com/anthropics/jacobian-lens) found that
verbalizable representations in frontier models are transported through a surprisingly
narrow bottleneck — a *global workspace* of roughly 10–25 active directions. This repo
applies the same instrument to four small, open models on a single consumer GPU
(Radeon RX 6700 XT, 12 GB) and asks a follow-up question:

**Is that bottleneck a universal consequence of the transformer architecture — or does it
come from how the model was trained?**

Short answer: a 12B distilled model has the signature, and it has it *more* strongly than
the paper's frontier models. A from-scratch model of comparable size does not. The narrow
channel is already present *before* post-training.

Results were first posted as a show-and-tell in
[google-deepmind/gemma discussion #725](https://github.com/google-deepmind/gemma/discussions/725).
This repo is the code and the data behind that post.

---

## The finding

The metric is the **participation ratio** (PR) of the singular-value spectrum of the fitted
Jacobian J_ℓ — informally, "how many directions does layer ℓ actually use to move
information toward the output?" PR is scale-invariant, so it can be compared across models
of different widths. Every number below is computed from the logs in `out/`.

| model | params | trained | PR at 15 layers below target | top-25 energy |
|---|---|---|---|---|
| Gemma 4 12B IT | 12B | distilled | **≈ 6** | ≈ 86 % |
| Gemma 3 4B **PT** | 4B | distilled (pretraining only) | **16.8** | ≈ 41 % |
| Qwen3 4B IT | 4B | post-trained | 15.2 (L22) | — |
| Qwen3 4B Base | 4B | base | 99.3 (L22) | — |
| Pythia 2.8B | 2.8B | from scratch (The Pile) | **459** | ≈ 14 % |

Pythia and Gemma 3 4B PT are nearly the same size and the same width (`d_model=2560`), so
the ~27× gap between them is not a scale artifact.

![all models](out/family/result_card_all.png)

### 1. Gemma 4 12B sits *below* the paper's corridor

PR ≈ 6–7 across L33–40 (minimum 5.8 at L34) out of 3840 possible directions; the top 25
singular directions carry ~86 % of the transported energy, the top 10 carry ~67–73 %. The
paper's frontier-model corridor is ~10–25 concepts. A 12B model is not a diluted version of
the phenomenon — its bottleneck is *at least as narrow*.

![gemma 4 workspace](out/gemma4_12b/result_card.png)

### 2. The averaging test: the channel is genuinely *shared*

This is the control that matters most. The lens is fitted over a corpus, so J_ℓ is an
average over prompts. If each prompt used its own private directions, averaging over more
prompts would have to *widen* the spectrum.

It does the opposite. Going from 5 to 100 prompts, Gemma 4's PR **falls** (8–9 → 6–7) and
the top-25 energy **rises** (83 % → 86 %). Pythia goes the other way (L30: 1946 → 1964).
The directions Gemma transports are shared across prompts — that is the workspace claim,
and it is not a fitting artifact.

### 3. The bottleneck predates post-training

Gemma 3 4B in its **PT** (pre-trained, no instruction tuning) checkpoint already shows the
narrow geometry: PR 16.8 at comparable depth against Pythia's 459. DeepMind documents
distillation *in pretraining* for Gemma 3. Whatever creates the channel is already done by
the time post-training starts.

![family](out/family/result_card_family.png)

### 4. A second family behaves differently in the deep zone

Qwen3 4B Base → IT shows the channel already exists in the base model (PR 2.7 at L15) and
that post-training keeps it narrow *closer to the output* (L22: 99.3 → 15.2). But under the
averaging test, Qwen **widens** in the deep zone (Base 3.2 → 7.2, IT 1.8 → 3.2) where both
Gemmas sharpen. Narrowness is inherited; sharing directions across prompts appears to be a
family trait.

![qwen](out/qwen/result_card_qwen.png)

### 5. Concepts, read through the lens

The Jacobian lens beats a plain logit lens badly in the deep layers. Two examples from
Gemma 4 (`out/gemma4_12b/`):

- **Concept staircase:** a boot-shaped-country prompt runs `continent` (L33) → `peninsula`
  (L37) → `Italy` (peak 0.79 at L38) → `boot` (≥ 0.9 from L41).
- **Cross-lingual:** a *German* prompt about cheese and windmills locks onto **`Netherlands`**
  (English) at L37/38. The German `Niederlande` shows up at L38 rank 3 and *never* takes the
  lead. The shared space is language-independent, and English is its interlingua.

![lock-in](out/gemma4_12b/lockin_trajectories.png)

### 6. One channel, not a relay

Overlap of the top-25 singular subspaces between all layer pairs (random baseline ≈ 0.007):
L33–44 form **one coherent channel** (blocks L33–38 and L41–44 internally ≥ 0.9, with a soft
handover around L40). L46, right next to the target, is nearly orthogonal to everything
(≈ 0.15–0.23) — it transports its own directions.

![subspace overlap](out/gemma4_12b/subspace_overlap.png)

---

## The engineering: gradients through a 12B model on a 12 GB consumer card

The lens needs ∂h_final/∂h_ℓ — real backward passes through the whole upper stack, not just
inference. Three things made this work on a Radeon RX 6700 XT:

**1. `accelerate` offloading is forward-only.** `device_map="auto"` hooks evict weights after
the forward pass, so the autograd graph is already torn when the backward starts
(`dispatch_model` also reads `"cpu"` in a device map as meta-offload → *"Cannot copy out of
meta tensor"*). The fix is a **fixed split** where every layer permanently lives on one
device: layers 33–47 `.to("cuda")`, everything below stays on CPU, pre-hooks move the
activations and RoPE embeddings across.

**2. Put the graph root on the GPU.** With `start_graph_at=33`, the autograd root sits *on the
card*, so the entire backward runs on-device and the CPU→GPU transition happens *before* the
root, invisible to autograd. This is the whole ballgame:

```
CPU backward (full stack):   17 min
GPU split, root on device:    1.22 s
```

**3. ROCm on gfx1031.** `HSA_OVERRIDE_GFX_VERSION=10.3.0` for the RX 6700 XT, and
`HSA_ENABLE_SDMA=0` in the Pythia loader — without it, the staged module transfer
reproducibly triggers SDMA page faults.

One backward yields the gradients for **all** source layers at once, so fitting all 14 lens
levels costs exactly what fitting one costs. A 100-prompt fit is ~14 min/prompt ≈ 24 h
wall-clock at 11.4 / 12.9 GB VRAM, holding steady at `max‖J‖/√d` 8–16 with the convergence
diagnostic falling two orders of magnitude. Checkpoint after every prompt, and detach long
runs from your shell (`setsid nohup …`) — a killed parent process cost exactly one prompt
each of the five times it happened.

---

## What this does *not* show

- **No causal proof of distillation.** Scale, architecture, training data and post-training
  all differ between these models. The comparison that would isolate it is the same family at
  the same scale before and after distillation — which is exactly what nobody outside the
  labs can run.
- **Averaged transport, not per-prompt concept counting.** PR is computed on a J_ℓ averaged
  over the corpus. It says the *shared* channel is narrow, not that any single forward pass
  activates exactly six concepts.
- **Control models got 20 prompts, Gemma 4 got 100.** Fewer prompts means more noise, and
  noise *widens* spectra — so the small-corpus numbers are conservative for the narrow models
  and if anything flatter the wide ones.
- **The two layers closest to the target are excluded** from the comparisons (L45/46 for
  Gemma 4 and the analogous zone elsewhere): the estimator is unstable there. This rule was
  fixed before the numbers were looked at.
- **The lower half of Gemma 4's stack was never measured** — it doesn't fit in 12 GB. Gemma 3
  PT's lower half is bizarrely narrow (PR 3–6, with `max‖J‖/√d` up to 104, which smells like
  massive activations). That's an open puzzle, not a result.

### On the Qwen identity probe

`scripts/qwen3_4b_identity_battery.py` measures a narrow, real effect: across five
first-person prompts, the sequence log-probability of `Qwen` rises from Base to IT
(+0.63 … +2.18 mean logprob/token) while `Claude` *falls* in those same prompts
(−2.28 … −5.75) — so it isn't a global lift of all model names. In the lens read-out for
`My name is`, the `Qwen` token goes from rank 625 (Base) to rank 41 (IT) at L20.

This is evidence of a **post-training-specific self-name binding**, and nothing more. It is
**not** evidence of a teacher, of distillation, or of training provenance. The control prompt
`This assistant is` moves the other way (`Qwen` −1.67): the effect is bound to grammatical
perspective, not to identity in any deeper sense. Please don't read it as an accusation
about anyone's training data — it isn't one, and the data wouldn't support it.

---

## Reproducing

```bash
git clone https://github.com/soenning-ai/jlens-small-models && cd jlens-small-models
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install git+https://github.com/anthropics/jacobian-lens   # provides `jlens`
```

Four of the seven figures rebuild from the shipped logs alone — **no GPU, no model weights,
no downloads**. Every number quoted in this README comes out of them:

```bash
.venv/bin/python scripts/make_all_result_card.py       # out/family/result_card_all.png
.venv/bin/python scripts/make_family_result_card.py
.venv/bin/python scripts/make_pythia_result_card.py
.venv/bin/python scripts/make_qwen_ab_card.py
```

The other three (`make_result_card`, `make_subspace_overlap`, `make_lockin_trajectories`)
need a fitted lens, and I am deliberately not shipping one. Fit it yourself: point the lens
at Gemma and run it. That is not an inconvenience, it is the actual experiment — a lens I
hand you is a lens you have to take my word for, and the whole claim of this repo is that
you don't have to. Everything you need is below, and a spare afternoon of GPU time is a
cheap price for checking someone else's geometry.

To fit from scratch (free the GPU first; ollama will happily hold the card hostage):

```bash
.venv/bin/python scripts/stage3_build_corpus.py    # 150 wikitext paragraphs ≥128 tokens
.venv/bin/python scripts/stage3_fit.py 100         # ~24 h on an RX 6700 XT
.venv/bin/python scripts/stage3_spectrum.py        # the PR numbers above
.venv/bin/python scripts/stage3_apply.py           # the concept read-outs
```

Per-model tracks: `pythia_*.py`, `gemma3_4b_*.py`, `qwen3_4b_*.py` — each has a loader, a
smoke test that checks gradients reach the embeddings, a fit and an apply script.

## Layout

```
scripts/    fit / apply / spectrum per model, plus the figure generators
corpus/     the 150-prompt wikitext fit corpus (exact, for reproducibility)
out/        spectrum + fit + apply logs per model, and the figures
```

## Credits

The lens, the method and the workspace hypothesis are Anthropic's — see
[jacobian-lens](https://github.com/anthropics/jacobian-lens) and the paper it accompanies,
*Verbalizable Representations Form a Global Workspace in Language Models* (2026). This repo
only points that instrument at smaller models and reports what it saw. Apache-2.0, same as
the lens.

Two prompts in the scripts are in German and stay that way on purpose: the cross-lingual
probe in `stage3_apply.py` (that's the experiment) and the 128-token filler in
`stage2_gpu_bench.py` (a translation would tokenize to a different length and quietly
change the benchmark everyone else is comparing against).

The research was done by Sebastian Sönning with an AI team: Claude — running as Fable 5 —
built the lens harness and the Gemma 4 fits and planned the control experiments, Codex built
those once the family grew, and a human decided what was allowed to count as a result. This
repository — what went into it, what stayed out, and the text you are reading — is Claude
again, this time as Opus 4.8.
