"""LoRA Forge CLI.

Examples:
    python main.py demo
    python main.py demo --repretrain
    python main.py train --rank 8

``demo`` pipeline:
  1. Load ``outputs/base_checkpoint.pt`` if present, else random-init the
     tiny GPT and pretrain it briefly on ``data/general.txt`` (then save the
     checkpoint).  Pass ``--repretrain`` to force a fresh pretrain.
  2. Evaluate the base model (no adapter) on the held-out fine-tune val set.
  3. Inject LoRA (base frozen), fine-tune only the adapter on the train split.
  4. Evaluate the tuned model on the same val set; compare generations.
  5. Verify merge equivalence, save adapter + metrics.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from lora_forge.data import (
    build_tokenizer,
    load_finetune,
    load_general_text,
    split_finetune,
)
from lora_forge.evaluate import (
    evaluate_finetune_loss,
    generation_comparison,
    merge_equivalence_check,
    prompts_from_examples,
)
from lora_forge.lora import count_parameters, inject_lora, load_adapter, save_adapter
from lora_forge.model import GPTConfig, TinyGPT
from lora_forge.train import (
    finetune_lora,
    freeze_for_lora,
    load_base_checkpoint,
    pretrain,
    save_base_checkpoint,
    set_seed,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

GEN_PROMPTS = [
    "Why does the moon change shape in the sky?",
    "How do plants make food from sunlight?",
    "Why do we see lightning before we hear thunder?",
]


def load_or_pretrain_base(args, tokenizer, out_dir: Path):
    """Return (model, info). Loads a checkpoint if present, else pretrains."""
    ckpt_path = out_dir / "base_checkpoint.pt"
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    if ckpt_path.exists() and not args.repretrain:
        print(f"[base] loading existing checkpoint {ckpt_path}")
        model, saved_tokenizer = load_base_checkpoint(ckpt_path)
        if saved_tokenizer.chars != tokenizer.chars:
            print("[base] WARNING: checkpoint tokenizer differs from current data; "
                  "rebuilding tokenizer from checkpoint alphabet for consistency.")
            tokenizer = saved_tokenizer
        return model, tokenizer, {"source": "checkpoint", "pretrain_steps": 0, "pretrain": None}

    print("[base] no usable checkpoint -- random init + quick pretraining on data/general.txt")
    set_seed(args.seed)
    model = TinyGPT(config)
    general_text = load_general_text(DATA_DIR / "general.txt")
    text_ids = torch.tensor(tokenizer.encode(general_text), dtype=torch.long)
    info = pretrain(
        model,
        text_ids,
        steps=args.pretrain_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr_pretrain,
        seed=args.seed,
    )
    save_base_checkpoint(model, tokenizer, ckpt_path)
    print(f"[base] saved checkpoint to {ckpt_path}")
    return model, tokenizer, {"source": "fresh_pretrain", "pretrain_steps": args.pretrain_steps, "pretrain": info}


def run_pipeline(args) -> dict:
    t_start = time.time()
    set_seed(args.seed)
    out_dir = (ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    general_text = load_general_text(DATA_DIR / "general.txt")
    examples = load_finetune(DATA_DIR / "finetune.jsonl")
    train_ex, val_ex = split_finetune(examples, val_fraction=0.1, seed=args.seed)
    print(f"[data] general corpus {len(general_text)} chars | finetune {len(examples)} examples "
          f"({len(train_ex)} train / {len(val_ex)} val)")

    tokenizer = build_tokenizer(general_text, examples)
    print(f"[data] char vocab size {tokenizer.vocab_size} (incl. pad)")

    model, tokenizer, base_info = load_or_pretrain_base(args, tokenizer, out_dir)
    trainable0, total0 = count_parameters(model)
    print(f"[model] base params total={total0:,} trainable={trainable0:,}")

    # Deep-copy the plain base model BEFORE injecting LoRA: used later for
    # fair base-vs-tuned generation comparison and adapter reload checks.
    base_plain = copy.deepcopy(model)
    base_plain.eval()

    # --- Eval base (no adapter) on held-out val ---
    base_val_loss = evaluate_finetune_loss(model, val_ex, tokenizer, seq_len=args.seq_len)
    print(f"[eval] BASE val loss (answer tokens, {len(val_ex)} examples): {base_val_loss:.4f}")

    # Base generations before any fine-tuning.
    base_gens = generation_comparison(
        base_plain, base_plain, tokenizer, prompts_from_examples(GEN_PROMPTS),
        max_new_tokens=args.gen_tokens, temperature=args.temperature, seed=args.seed + 100,
    )

    # --- Inject LoRA + fine-tune ONLY adapter ---
    replaced = inject_lora(model, r=args.rank, alpha=args.alpha, dropout=args.dropout)
    freeze_for_lora(model)  # only LoRA A/B remain trainable from here on
    trainable, total = count_parameters(model)
    print(f"[lora] injected into {len(replaced)} linears: {replaced}")
    print(f"[lora] trainable={trainable:,} total={total:,} ratio={trainable/total:.2%} "
          f"(r={args.rank}, alpha={args.alpha}, scaling={args.alpha/args.rank if args.rank else 0:.3g})")

    init_val_loss = evaluate_finetune_loss(model, val_ex, tokenizer, seq_len=args.seq_len)
    print(f"[eval] LoRA-at-init val loss (should ~= base): {init_val_loss:.4f}")

    ft_info = finetune_lora(
        model,
        train_ex,
        tokenizer,
        steps=args.finetune_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr_lora,
        seed=args.seed + 7,
    )

    tuned_val_loss = evaluate_finetune_loss(model, val_ex, tokenizer, seq_len=args.seq_len)
    print(f"[eval] TUNED val loss: {tuned_val_loss:.4f}  (base {base_val_loss:.4f} -> "
          f"{'improved' if tuned_val_loss < base_val_loss else 'NO improvement'})")

    # Tuned generations (same prompts/seeds as base -- note base text above).
    tuned_rows = generation_comparison(
        base_plain, model, tokenizer, prompts_from_examples(GEN_PROMPTS),
        max_new_tokens=args.gen_tokens, temperature=args.temperature, seed=args.seed + 100,
    )
    # Reuse base continuations from the pre-tuning pass for exact fairness.
    comparisons = []
    for row in tuned_rows:
        base_row = next(r for r in base_gens if r["prompt"] == row["prompt"])
        comparisons.append({"prompt": row["prompt"], "base": base_row["base"], "tuned": row["tuned"]})
        print(f"\n[gen] {row['prompt']}")
        print(f"  base : {base_row['base']!r}")
        print(f"  tuned: {row['tuned']!r}")

    # --- Merge equivalence + adapter save/reload ---
    max_diff = merge_equivalence_check(model, tokenizer, val_ex[0], seq_len=args.seq_len)
    print(f"\n[merge] merged-vs-adapter logits max abs diff: {max_diff:.2e} (asserted < 1e-4)")

    adapter_cfg = {"r": args.rank, "alpha": args.alpha, "dropout": args.dropout,
                   "target_names": ["qkv", "proj", "fc1", "fc2"]}
    adapter_path = save_adapter(model, adapter_cfg_path(out_dir), config=adapter_cfg)
    print(f"[adapter] saved to {adapter_path}")

    # Reload adapter into a fresh copy of the plain base and confirm it reproduces tuned loss.
    fresh = copy.deepcopy(base_plain)
    inject_lora(fresh, r=args.rank, alpha=args.alpha, dropout=args.dropout)
    load_adapter(fresh, adapter_path)
    reloaded_val_loss = evaluate_finetune_loss(fresh, val_ex, tokenizer, seq_len=args.seq_len)
    reload_diff = abs(reloaded_val_loss - tuned_val_loss)
    print(f"[adapter] reloaded-into-fresh-base val loss: {reloaded_val_loss:.4f} (|diff|={reload_diff:.2e})")

    metrics = {
        "seed": args.seed,
        "config": {
            "n_embd": args.n_embd, "n_layer": args.n_layer, "n_head": args.n_head,
            "seq_len": args.seq_len, "batch_size": args.batch_size,
            "rank": args.rank, "alpha": args.alpha,
            "pretrain_steps": args.pretrain_steps, "finetune_steps": args.finetune_steps,
            "lr_pretrain": args.lr_pretrain, "lr_lora": args.lr_lora,
            "vocab_size": tokenizer.vocab_size,
            "base_source": base_info["source"],
        },
        "data": {"general_chars": len(general_text), "finetune_examples": len(examples),
                 "train": len(train_ex), "val": len(val_ex)},
        "params": {"base_total": total0, "trainable_lora": trainable, "total_with_lora": total,
                   "trainable_ratio": trainable / total if total else 0.0,
                   "lora_modules": len(replaced)},
        "losses": {"base_val_loss": base_val_loss, "lora_init_val_loss": init_val_loss,
                   "tuned_val_loss": tuned_val_loss, "reloaded_val_loss": reloaded_val_loss,
                   "val_loss_improvement": base_val_loss - tuned_val_loss,
                   "pretrain": base_info.get("pretrain"), "finetune": ft_info},
        "merge_max_abs_diff": max_diff,
        "adapter_reload_loss_diff": reload_diff,
        "generations": comparisons,
        "adapter_path": str(adapter_path),
        "replaced_modules": replaced,
        "total_elapsed_sec": time.time() - t_start,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n[done] metrics -> {metrics_path}")
    print(f"[done] total elapsed {metrics['total_elapsed_sec']:.1f}s | "
          f"base val {base_val_loss:.4f} -> tuned val {tuned_val_loss:.4f}")
    return metrics


def adapter_cfg_path(out_dir: Path) -> Path:
    return out_dir / "lora_adapter.pt"


def add_common_args(p):
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--pretrain-steps", type=int, default=200)
    p.add_argument("--finetune-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr-pretrain", type=float, default=3e-3)
    p.add_argument("--lr-lora", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gen-tokens", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--out-dir", type=str, default="outputs")
    p.add_argument("--repretrain", action="store_true",
                   help="force fresh base pretraining even if a checkpoint exists")


def main() -> None:
    parser = argparse.ArgumentParser(prog="main.py", description="LoRA Forge -- fine-tune a tiny GPT with hand-rolled LoRA")
    sub = parser.add_subparsers(dest="command", required=True)
    demo_p = sub.add_parser("demo", help="full pipeline: pretrain -> eval base -> LoRA train -> eval tuned -> generations")
    add_common_args(demo_p)
    train_p = sub.add_parser("train", help="train LoRA adapter only (same pipeline, shorter defaults can be overridden)")
    add_common_args(train_p)
    args = parser.parse_args()
    # `train` with no explicit pretrain-steps still pretrains a base if none exists.
    run_pipeline(args)


if __name__ == "__main__":
    main()
