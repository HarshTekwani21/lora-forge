"""Pretraining and LoRA fine-tuning loops (CPU, fixed seeds)."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import List, Optional

import torch

from .data import CharTokenizer, get_pretrain_batch, make_finetune_batch, sample_batch
from .model import GPTConfig, TinyGPT


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def pretrain(
    model: TinyGPT,
    text_ids: torch.Tensor,
    steps: int = 200,
    batch_size: int = 16,
    seq_len: int = 96,
    lr: float = 3e-3,
    seed: int = 42,
    log_every: int = 50,
) -> dict:
    """Plain LM pretraining of the full base model on the general corpus."""
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    model.train()
    losses: List[float] = []
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = get_pretrain_batch(text_ids, batch_size, seq_len, rng)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
        if log_every and (step % log_every == 0 or step == 1):
            print(f"  [pretrain] step {step}/{steps} loss {loss.item():.4f}")
    elapsed = time.time() - t0
    head = losses[:10]
    tail = losses[-10:] if len(losses) >= 10 else losses
    return {
        "steps": steps,
        "first_loss": sum(head) / len(head),
        "last_loss": sum(tail) / len(tail),
        "history_tail": losses[-1],
        "elapsed_sec": elapsed,
    }


def freeze_for_lora(model: torch.nn.Module) -> None:
    """Freeze everything except LoRA A/B parameters."""
    for name, p in model.named_parameters():
        p.requires_grad = ("lora_A" in name) or ("lora_B" in name)


def finetune_lora(
    model: TinyGPT,
    train_examples: List[dict],
    tokenizer: CharTokenizer,
    steps: int = 200,
    batch_size: int = 16,
    seq_len: int = 96,
    lr: float = 5e-3,
    seed: int = 1234,
    log_every: int = 25,
) -> dict:
    """Fine-tune **only** LoRA parameters (base frozen) on the Q→A data.

    Loss is computed on answer tokens only (see ``data.make_finetune_batch``).
    """
    freeze_for_lora(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters -- did you inject LoRA first?")
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    model.train()
    losses: List[float] = []
    t0 = time.time()
    for step in range(1, steps + 1):
        batch = sample_batch(train_examples, batch_size, rng)
        x, y = make_finetune_batch(batch, tokenizer, seq_len)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
        if log_every and (step % log_every == 0 or step == 1):
            print(f"  [lora-ft ] step {step}/{steps} loss {loss.item():.4f}")
    elapsed = time.time() - t0
    head = losses[:10]
    tail = losses[-10:] if len(losses) >= 10 else losses
    return {
        "steps": steps,
        "first_loss": sum(head) / len(head),
        "last_loss": sum(tail) / len(tail),
        "history_tail": losses[-1],
        "elapsed_sec": elapsed,
    }


def save_base_checkpoint(model: TinyGPT, tokenizer: CharTokenizer, path) -> Path:
    """Save a plain (non-LoRA) base checkpoint + tokenizer alphabet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": model.config.to_dict(),
            "tokenizer_chars": list(tokenizer.chars),
        },
        path,
    )
    return path


def load_base_checkpoint(path) -> tuple:
    """Rebuild ``(model, tokenizer)`` from a checkpoint saved above."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = GPTConfig.from_dict(ckpt["config"])
    model = TinyGPT(config)
    # Strip any LoRA prefixes defensively: base checkpoints are plain models.
    state = {k.replace(".base_linear", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    tokenizer = CharTokenizer(list(ckpt["tokenizer_chars"]))
    return model, tokenizer


def get_or_build_tokenizer(general_text: str, examples: List[dict]) -> CharTokenizer:
    from .data import build_tokenizer

    return build_tokenizer(general_text, examples)
