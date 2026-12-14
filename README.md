# LoRA Forge — Parameter-Efficient Fine-Tuning From Scratch (PyTorch, CPU)

[![CI](https://github.com/HarshTekwani21/lora-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshTekwani21/lora-forge/actions/workflows/ci.yml) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A complete, self-contained project that **hand-rolls LoRA** (no `peft`, no
`trl`, no downloads, no pretrained weights): a tiny character-level GPT is
pretrained briefly on a generated general corpus, then fine-tuned on a
kid-friendly science Q→A dataset by training **only** low-rank adapter
parameters while the base model stays frozen.

## LoRA math

For a frozen pretrained linear layer with weight `W ∈ R^{out×in}`, LoRA keeps
`W` fixed and learns a low-rank update

```
ΔW = (alpha / r) · B @ A        A ∈ R^{r×in}    B ∈ R^{out×r}    r ≪ min(in, out)
h  = W x + ΔW x = W x + (alpha/r) · B (A x)
```

- **Rank `r`** controls capacity/parameter count: each adapted matrix costs
  `r·(in + out)` trainable parameters instead of `in·out`.
- **`alpha`** sets the scale of the update (`alpha/r` here; default
  `r=8, alpha=16` → scale 2). It effectively acts like a learning-rate-style
  multiplier for the adapter path, independent of the optimizer LR.
- **Initialization:** `A` ~ Gaussian, `B = 0`, so `ΔW = 0` at step 0 — the
  adapted model starts out *exactly* equal to the base model.
- **Freezing:** only `A`/`B` get gradients; every base parameter (including
  embeddings, norms and the LM head in this project) is frozen.
- **Merge:** for inference, `merge()` folds the adapter in (`W ← W + ΔW`),
  giving a plain linear with zero extra latency; `unmerge()` undoes it.
  The demo and tests assert merged logits == adapter logits.

This project implements all of the above in `lora_forge/lora.py`
(`LoRALinear`, `inject_lora`, `save_adapter`/`load_adapter`).

## Project layout

```
main.py                  CLI: `demo` and `train` subcommands
lora_forge/
  lora.py                LoRALinear + inject_lora + adapter save/load
  model.py               tiny GPT (character-level, defined here)
  data.py                char tokenizer, corpus/JSONL loaders, batching
  train.py               pretrain loop + LoRA-only fine-tune loop, checkpoints
  evaluate.py            val loss (answer tokens), generation compare, merge check
data/
  build_corpus.py        generates general.txt from sentence templates (seeded)
  general.txt            ~40 KB generated general prose (committed)
  finetune.jsonl         122 authored kid-friendly science Q→A examples
tests/
  test_smoke.py          unittest (pytest-compatible) smoke tests
outputs/                 created by a run: base_checkpoint.pt, lora_adapter.pt, metrics.json
requirements.txt         torch>=2.0 only
```

## Model and data

- **Base model:** TinyGPT — `n_embd=128`, 4 layers, 4 heads, block size 96,
  character vocab 56 (incl. pad), 817,920 parameters. If
  `outputs/base_checkpoint.pt` exists it is loaded; otherwise the model is
  randomly initialized (seed 42) and briefly pretrained, then saved.
- **Pretraining:** 200 steps (batch 16, seq 96, AdamW lr 3e-3) on
  `data/general.txt` (39,909 chars of template-generated everyday prose).
- **Fine-tuning:** `data/finetune.jsonl` — 122 short science questions with
  simple kid-friendly answers (`Q: ...\nA: ...`), split 110 train / 12 val
  (90/10, seed 42). Loss is computed on **answer tokens only**. LoRA
  (`r=8, alpha=16`, dropout 0) is injected into all 16 transformer linears
  (`qkv`, `proj`, `fc1`, `fc2` per layer) and only the adapters train
  (200 steps, AdamW lr 5e-3).

## How to run

```bash
pip install -r requirements.txt
python data/build_corpus.py     # optional: regenerates data/general.txt (already committed)
python main.py demo             # full pipeline (fresh pretrain if no checkpoint)
python main.py demo --repretrain   # force fresh base pretraining
python main.py train --rank 8   # LoRA training only (loads base checkpoint if present)
python -m unittest discover -s tests -v      # or: python -m pytest tests -q
```

`demo` does: pretrain/load base → eval base on val → LoRA train → eval tuned
→ base-vs-tuned generations → merge-equivalence check → adapter save/reload
check → writes `outputs/metrics.json`. Recorded runtime: **~36 s CPU** for
the full fresh run on the reference machine (will vary with CPU load).

## Results (recorded run — see RESULTS.md for full detail)

| Metric | Base model | Tuned (LoRA) |
|---|---|---|
| Val loss (answer tokens, 12 held-out Q→A) | 2.9333 | **2.3348** |
| Trainable parameters | — | 65,536 of 883,456 total (**7.42%**, r=8) |

Val loss improves by 0.5986 (≈20%). LoRA-at-init val loss equals base val
loss exactly (B=0 init), merged-vs-adapter logits differ by ≤ 4.8e-06, and a
reloaded adapter in a fresh base copy reproduces the tuned val loss exactly.

**Honest generation note:** with only 200 pretraining steps the character
model is far from fluent — both base and tuned continuations are mostly
non-words (see RESULTS.md verbatim samples). The tuned output is slightly
more sentence-shaped (capital starts, full stops), but it is *not* readable
answers. The quantitative claim of this demo is the held-out val-loss
improvement, not generation quality.

## Adapting this to GPT-2 / Hugging Face models

The `LoRALinear` logic transfers directly; only the plumbing changes:

1. Load any causal LM (`AutoModelForCausalLM.from_pretrained(...)`) and your
   tokenizer; format instruction data as text and mask the prompt tokens in
   the labels (as `data.make_finetune_batch` does here).
2. Point `inject_lora`-style replacement at the attention/MLP projections
   (for GPT-2: `c_attn`, `c_proj`, and the MLP linears; note HF `Conv1D`
   stores weight as `(in, out)`, the transpose of `nn.Linear`'s `(out, in)` —
   `ΔW` must be applied in the stored orientation).
3. Freeze everything except `lora_A`/`lora_B`, train with the same loop
   (only the optimizer's parameter list differs), save just the adapter
   state dict (a few MB) and/or `merge()` it into the base weights for
   deployment. Sharing/merging adapters then needs no base-model retraining.

## Limitations

- Character-level toy model with a 200-step pretrain: generation quality is
  poor by design/budget; val loss is the meaningful metric (n=12 val
  examples, so treat the second decimal with care).
- Embeddings and the LM head are frozen during LoRA training, which caps how
  much new vocabulary/style the adapter can express (a real limitation of
  applying LoRA to a barely-pretrained base model).
- No LR schedule, no kernel fusion, CPU only; `merge()` is a correctness
  convenience, not a speed optimization.
- General corpus is template-generated prose, not natural text — pretraining
  loss numbers are not comparable to real-corpus LMs.


## Project layout (professional)

```
04_fine_tuning/
├── pyproject.toml          # packaging + `lora-forge` console entry point
├── main.py                 # thin shim -> lora_forge.cli (back-compat)
├── lora_forge/            # importable package (cli.py, __main__.py, modules)
├── scripts/run_demo.py     # run the demo
├── examples/             # small runnable examples
├── config/               # example configuration
├── docs/ARCHITECTURE.md
└── tests/
```

Install: `pip install -e .` then `lora-forge demo` (or `python -m lora_forge demo`).
