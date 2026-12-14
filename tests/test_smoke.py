"""Smoke tests for LoRA Forge (unittest; also collectable by pytest).

Run:  python -m pytest tests -q     or     python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lora_forge.data import CharTokenizer, make_finetune_batch  # noqa: E402
from lora_forge.lora import (  # noqa: E402
    LoRALinear,
    count_parameters,
    inject_lora,
    load_adapter,
    save_adapter,
)
from lora_forge.model import GPTConfig, TinyGPT  # noqa: E402
from lora_forge.train import freeze_for_lora  # noqa: E402


def _small_model(vocab_size=40):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=vocab_size, block_size=32, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    return TinyGPT(cfg)


class TestLoRAInit(unittest.TestCase):
    def test_b_zero_init_is_identity(self):
        torch.manual_seed(0)
        wrapped = LoRALinear(8, 4, r=2, alpha=4.0, dropout=0.0)
        wrapped.eval()
        self.assertTrue(torch.all(wrapped.lora_B == 0))
        x = torch.randn(3, 8)
        with torch.no_grad():
            expected = wrapped.base_linear(x)
            actual = wrapped(x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_merge_equivalence_and_unmerge(self):
        torch.manual_seed(0)
        wrapped = LoRALinear(8, 6, r=3, alpha=6.0, dropout=0.0)
        with torch.no_grad():
            wrapped.lora_B.normal_(std=0.1)  # non-trivial adapter
        wrapped.eval()
        x = torch.randn(4, 8)
        with torch.no_grad():
            before = wrapped(x)
            wrapped.merge()
            merged_out = wrapped(x)
            wrapped.unmerge()
            unmerged_out = wrapped(x)
        self.assertTrue(torch.allclose(before, merged_out, atol=1e-5))
        self.assertTrue(torch.allclose(before, unmerged_out, atol=1e-5))
        with self.assertRaises(RuntimeError):
            wrapped.merge()
            wrapped.merge()


class TestFrozenBase(unittest.TestCase):
    def test_only_lora_trains_and_ratio_small(self):
        model = _small_model()
        replaced = inject_lora(model, r=4, alpha=8.0, dropout=0.0)
        self.assertEqual(len(replaced), 2 * 4)  # 2 layers x (qkv, proj, fc1, fc2)
        freeze_for_lora(model)
        trainable, total = count_parameters(model)
        self.assertLess(trainable / total, 0.10, f"trainable ratio {trainable/total:.3f} >= 10%")
        x = torch.randint(1, 40, (4, 16))
        y = torch.randint(1, 40, (4, 16))
        _, loss = model(x, y)
        loss.backward()
        for name, p in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                self.assertIsNotNone(p.grad, f"LoRA param {name} should have grad")
            else:
                self.assertTrue(p.grad is None or torch.all(p.grad == 0),
                                f"frozen param {name} unexpectedly has grad")


class TestAdapterRoundTrip(unittest.TestCase):
    def test_save_load_reproduces_logits(self):
        model = _small_model()
        inject_lora(model, r=4, alpha=8.0)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(std=0.05)
        model.eval()
        x = torch.randint(1, 40, (2, 12))
        with torch.no_grad():
            expected, _ = model(x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.pt"
            save_adapter(model, path, config={"r": 4, "alpha": 8.0})
            fresh = _small_model()
            inject_lora(fresh, r=4, alpha=8.0)
            cfg = load_adapter(fresh, path)
            fresh.eval()
            with torch.no_grad():
                actual, _ = fresh(x)
        self.assertEqual(cfg["r"], 4)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))


class TestTinyFinetuneReducesLoss(unittest.TestCase):
    def test_few_steps_reduce_loss_on_tiny_batch(self):
        torch.manual_seed(0)
        tokenizer = CharTokenizer.build(["Q: why is sky blue?\nA: air scatters blue light."])
        model = _small_model(vocab_size=tokenizer.vocab_size)
        inject_lora(model, r=4, alpha=8.0)
        freeze_for_lora(model)
        examples = [{"question": "why is sky blue?", "answer": "air scatters blue light."}]
        x, y = make_finetune_batch(examples * 4, tokenizer, seq_len=32)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=1e-2)
        model.train()
        with torch.no_grad():
            _, first = model(x, y)
        first_loss = float(first.item())
        for _ in range(40):
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            _, last = model(x, y)
        last_loss = float(last.item())
        self.assertLess(last_loss, first_loss * 0.9,
                        f"loss did not drop enough: {first_loss:.3f} -> {last_loss:.3f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
