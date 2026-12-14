"""Evaluation: held-out fine-tune val loss, generation comparison, merge check."""

from __future__ import annotations

import copy
from typing import List, Optional

import torch

from .data import CharTokenizer, make_finetune_batch, prompt_of
from .lora import LoRALinear


@torch.no_grad()
def evaluate_finetune_loss(
    model: torch.nn.Module,
    examples: List[dict],
    tokenizer: CharTokenizer,
    seq_len: int = 96,
    batch_size: int = 16,
) -> float:
    """Mean per-token cross-entropy on **answer tokens** of ``examples``."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        x, y = make_finetune_batch(batch, tokenizer, seq_len)
        _, loss = model(x, y)
        n_tokens = int((y != -100).sum().item())
        total_loss += float(loss.item()) * max(n_tokens, 1)
        total_tokens += max(n_tokens, 1)
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def generate_text(
    model: torch.nn.Module,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 60,
    temperature: float = 0.8,
    seed: int = 7,
) -> str:
    """Generate a continuation of ``prompt``; returns only the new text."""
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    gen = torch.Generator()
    gen.manual_seed(seed)
    out = model.generate(ids, max_new_tokens=max_new_tokens, temperature=temperature, generator=gen)
    full = tokenizer.decode(out[0].tolist())
    return full[len(prompt):]


def generation_comparison(
    base_model,
    tuned_model,
    tokenizer: CharTokenizer,
    prompts: List[str],
    max_new_tokens: int = 60,
    temperature: float = 0.8,
    seed: int = 7,
) -> List[dict]:
    """Side-by-side base vs tuned continuations for the same prompts."""
    rows = []
    for i, prompt in enumerate(prompts):
        base_text = generate_text(base_model, tokenizer, prompt, max_new_tokens, temperature, seed + i)
        tuned_text = generate_text(tuned_model, tokenizer, prompt, max_new_tokens, temperature, seed + i)
        rows.append({"prompt": prompt, "base": base_text.strip(), "tuned": tuned_text.strip()})
    return rows


def prompts_from_examples(questions: List[str]) -> List[str]:
    return [f"Q: {q}\nA:" for q in questions]


def merge_equivalence_check(model: torch.nn.Module, tokenizer: CharTokenizer, example: dict, seq_len: int = 96) -> float:
    """Assert merged logits == adapter logits; return max abs diff.

    Deep-copies ``model``, records logits with the adapter active, merges
    every ``LoRALinear`` in the copy, records logits again and compares.
    Raises ``AssertionError`` if they differ materially.
    """
    x, _ = make_finetune_batch([example], tokenizer, seq_len)
    clone = copy.deepcopy(model)
    clone.eval()
    with torch.no_grad():
        logits_before, _ = clone(x)
    merged_any = False
    for module in clone.modules():
        if isinstance(module, LoRALinear) and module.r > 0 and not module.merged:
            module.merge()
            merged_any = True
    if not merged_any:
        raise AssertionError("No unmerged LoRA modules found to merge-check")
    with torch.no_grad():
        logits_after, _ = clone(x)
    max_diff = float((logits_before - logits_after).abs().max().item())
    if max_diff > 1e-4:
        raise AssertionError(f"Merged logits differ from adapter logits: max abs diff {max_diff}")
    return max_diff
