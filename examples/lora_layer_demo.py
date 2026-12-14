"""LoRA layer shape/merge demo (no training)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from lora_forge.lora import LoRALinear

layer = LoRALinear(torch.nn.Linear(32, 16, bias=False), rank=4, alpha=8.0)
x = torch.randn(2, 32)
print("init output == base linear:", torch.allclose(layer(x), layer.base(x)))
layer.merge()
print("merged delta norm:", float(layer.base.weight.data.norm()))
