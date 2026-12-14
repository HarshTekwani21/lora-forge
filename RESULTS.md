# Results — recorded demo run

All numbers below are from a real run of `python main.py demo` in this
project (fresh base: no pre-existing checkpoint), and are also recorded in
`outputs/metrics.json` produced by that run. Seeds are fixed (seed 42);
`python main.py train --rank 8` in a separate output directory reproduced
the identical val losses (2.9333 → 2.3348), confirming determinism.

## Run configuration

| Item | Value |
|---|---|
| Command | `python main.py demo` |
| Total elapsed (this machine) | 36.2 s (pretrain 13.0 s + LoRA fine-tune 18.0 s + eval/generation overhead) |
| Base model | TinyGPT, n_embd=128, 4 layers, 4 heads, block 96, char vocab 56 |
| Base parameters | 817,920 |
| Pretraining | 200 steps, batch 16, seq 96, AdamW lr 3e-3, on `data/general.txt` (39,909 chars) |
| Fine-tune data | `data/finetune.jsonl`: 122 examples → 110 train / 12 val (90/10, seed 42) |
| LoRA | r=8, alpha=16 (scale 2.0), dropout 0.0, injected into 16 linears (qkv/proj/fc1/fc2 × 4 layers) |
| LoRA training | 200 steps, batch 16, AdamW lr 5e-3, loss on answer tokens only, base frozen |

## Losses

| Stage | Loss |
|---|---|
| Pretrain (general corpus, mean of first 10 steps) | 3.2669 |
| Pretrain (mean of last 10 steps) | 2.0972 |
| LoRA train loss (mean of first 10 steps) | 2.7368 |
| LoRA train loss (mean of last 10 steps) | 2.1561 |
| **Base model val loss** (no adapter, 12 held-out Q→A, answer tokens) | **2.9333** |
| LoRA-at-init val loss (B=0, must equal base) | 2.9333 |
| **Tuned model val loss** (with adapter) | **2.3348** |
| Reloaded adapter (fresh base copy) val loss | 2.3348 (diff 0.0) |
| Improvement (base − tuned) | **0.5986 (≈20.4% relative)** |
| Approx. per-character perplexity exp(loss) | 18.8 (base) → 10.3 (tuned) |

Merge-equivalence check: merged logits vs adapter logits max abs diff
**4.77e-06** (asserted < 1e-4 in `lora_forge/evaluate.merge_equivalence_check`).

## Parameter counts

| | Count |
|---|---|
| Base model total | 817,920 |
| Trainable LoRA parameters (r=8) | 65,536 |
| Total with adapters attached | 883,456 |
| Trainable ratio | **7.42%** |
| Adapter file `outputs/lora_adapter.pt` | 272,298 bytes (LoRA A/B tensors + config only) |
| Base checkpoint `outputs/base_checkpoint.pt` | 3,286,295 bytes |

## Sample generations (verbatim, temperature 0.8, 60 new tokens)

Honest assessment first: **neither model produces readable English.** After
only 200 pretraining steps the character LM's output is mostly non-words;
the tuned model tends to start with a capital and insert full stops (closer
to the Q→A answer shape) but its words are still largely invented. The
val-loss improvement above is the real result; generation is illustrative
only and is not evidence of a usable QA system.

| Prompt | Base continuation | Tuned (LoRA) continuation |
|---|---|---|
| `Q: Why does the moon change shape in the sky?\nA:` | `arcinstainstin bam forithunsthilets qun looun lly che ma be` | `Wathes ist in s banthithun. Sisuts t irigon flly che ma be` |
| `Q: How do plants make food from sunlight?\nA:` | `er the theal ly ofouby garonewulerarid ar. There poopoofuiar` | `Be d avedathend s tanygtarthes trm t. atht rmhes top sin te` |
| `Q: Why do we see lightning before we hear thunder?\nA:` | `unde cig the f llarengerindlin chede s ar n ooous ne l theta` | `Wipunt red ff llerengerindlin cly e s art t ghes Eaner thta` |

## Verification performed

- `python main.py demo` — **PASS** (full pipeline, writes
  `outputs/metrics.json`, `outputs/lora_adapter.pt`, `outputs/base_checkpoint.pt`).
- `python main.py train --rank 8` — **PASS** (separate out-dir; identical
  losses 2.9333 → 2.3348).
- `python -m unittest discover -s tests -v` — **PASS** (5 tests):
  B-zero init ⇒ wrapper output == base linear output; merge/unmerge
  equivalence (plus double-merge raises); frozen base ⇒ no base gradients
  and trainable ratio < 10% at r=4 (small test model);
  adapter save/load round-trip reproduces logits; few-step LoRA fine-tune on
  a tiny batch reduces loss.
- Adapter reload check inside `demo`: fresh base + loaded adapter reproduces
  tuned val loss exactly (diff 0.0).

## Reproduce

```bash
pip install -r requirements.txt
python main.py demo --repretrain   # optionally force a fresh base pretrain
python -m unittest discover -s tests -v
```

Runtime scales with CPU contention; the recorded 36 s run was on an
otherwise idle multi-core CPU. On a loaded/single-core machine the same run
can take 1–4 minutes.
