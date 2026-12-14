"""LoRA Forge: hand-rolled LoRA for a tiny GPT, PyTorch CPU only."""

from .lora import LoRALinear, inject_lora, save_adapter, load_adapter
from .model import TinyGPT, GPTConfig

__all__ = [
    "LoRALinear",
    "inject_lora",
    "save_adapter",
    "load_adapter",
    "TinyGPT",
    "GPTConfig",
]

__version__ = "1.0.0"
