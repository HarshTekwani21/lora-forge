"""Data handling: character tokenizer, general corpus, fine-tune JSONL.

The tokenizer is built from scratch from the characters that actually appear
in ``data/general.txt`` plus ``data/finetune.jsonl`` (id 0 = pad, real
characters start at 1).  Character-level modelling avoids out-of-vocabulary
problems when the fine-tune domain introduces words the general corpus
never used.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Sequence

import torch

PAD_ID = 0
IGNORE_INDEX = -100


class CharTokenizer:
    def __init__(self, chars: Sequence[str]) -> None:
        # chars: sorted unique real characters (pad excluded).
        self.chars = list(chars)
        self.char_to_id = {c: i + 1 for i, c in enumerate(self.chars)}
        self.id_to_char = {i + 1: c for i, c in enumerate(self.chars)}
        self.id_to_char[PAD_ID] = ""

    @classmethod
    def build(cls, texts: Sequence[str]) -> "CharTokenizer":
        seen = set()
        for text in texts:
            seen.update(text)
        return cls(sorted(seen))

    @property
    def vocab_size(self) -> int:
        return len(self.chars) + 1  # + pad

    def encode(self, text: str) -> List[int]:
        return [self.char_to_id.get(c, PAD_ID) for c in text]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            if isinstance(i, torch.Tensor):
                i = int(i.item())
            out.append(self.id_to_char.get(int(i), ""))
        return "".join(out)


def load_general_text(path) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_finetune(path) -> List[dict]:
    """Load JSONL examples, normalising q/a-style keys to question/answer."""
    examples: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            q = row.get("question") or row.get("q") or row.get("instruction") or ""
            a = row.get("answer") or row.get("a") or row.get("response") or ""
            examples.append({"question": str(q).strip(), "answer": str(a).strip()})
    return examples


def format_example(example: dict) -> str:
    return f"Q: {example['question']}\nA: {example['answer']}"


def prompt_of(example: dict) -> str:
    return f"Q: {example['question']}\nA:"


def build_tokenizer(general_text: str, examples: Sequence[dict]) -> CharTokenizer:
    texts = [general_text] + [format_example(e) for e in examples]
    return CharTokenizer.build(texts)


def split_finetune(examples: Sequence[dict], val_fraction: float = 0.1, seed: int = 42):
    """Deterministic 90/10 (by default) train/val split."""
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_fraction))
    val = shuffled[:n_val]
    train = shuffled[n_val:]
    return train, val


def get_pretrain_batch(text_ids: torch.Tensor, batch_size: int, seq_len: int, rng: random.Random):
    """Random contiguous windows from the general corpus → (x, y) shifted pairs."""
    max_start = len(text_ids) - seq_len - 1
    if max_start <= 0:
        raise ValueError("corpus is shorter than seq_len + 1")
    starts = [rng.randint(0, max_start) for _ in range(batch_size)]
    xs = torch.stack([text_ids[s : s + seq_len] for s in starts])
    ys = torch.stack([text_ids[s + 1 : s + seq_len + 1] for s in starts])
    return xs, ys


def make_finetune_batch(examples: Sequence[dict], tokenizer: CharTokenizer, seq_len: int):
    """Build padded (inputs, targets) with loss on the **answer tokens only**.

    Each example is formatted ``Q: ...\\nA: ...``.  Target positions belonging
    to the question/prompt are set to -100 (ignored); pad positions are also
    -100.  Inputs are padded with PAD_ID.
    """
    input_rows, target_rows = [], []
    for ex in examples:
        full = tokenizer.encode(format_example(ex))
        prompt_len = len(tokenizer.encode(prompt_of(ex)))  # chars in "Q: ...\nA:"
        # Truncate to seq_len+1 ids so shifted x/y both fit seq_len.
        ids = full[: seq_len + 1]
        x = ids[:-1]
        y = ids[1:]
        # y[j] = ids[j+1]; answer tokens start at ids[prompt_len], i.e. j >= prompt_len-1.
        masked_y = [
            tok if (j >= prompt_len - 1 and j < len(y)) else IGNORE_INDEX
            for j, tok in enumerate(y)
        ]
        pad_x = seq_len - len(x)
        pad_y = seq_len - len(masked_y)
        input_rows.append(x + [PAD_ID] * pad_x)
        target_rows.append(masked_y + [IGNORE_INDEX] * pad_y)
    inputs = torch.tensor(input_rows, dtype=torch.long)
    targets = torch.tensor(target_rows, dtype=torch.long)
    return inputs, targets


def sample_batch(examples: Sequence[dict], batch_size: int, rng: random.Random) -> List[dict]:
    return [examples[rng.randrange(len(examples))] for _ in range(batch_size)]
