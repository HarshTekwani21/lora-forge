"""LoRA Forge: hand-rolled LoRA for a tiny GPT, PyTorch CPU only."""

from .lora import LoRALinear, inject_lora, load_adapter, save_adapter
from .model import GPTConfig, TinyGPT

__all__ = [
    "LoRALinear",
    "inject_lora",
    "save_adapter",
    "load_adapter",
    "TinyGPT",
    "GPTConfig",
]

__version__ = "1.0.0"
