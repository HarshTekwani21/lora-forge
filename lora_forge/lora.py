"""Hand-rolled LoRA (Low-Rank Adaptation) -- no `peft` library.

For a frozen pretrained linear weight ``W`` (shape ``out x in``), LoRA learns
a low-rank update

    ΔW = (alpha / r) * B @ A

where ``A`` has shape ``(r, in)``, ``B`` has shape ``(out, r)`` and
``r << min(in, out)``.  Only ``A`` and ``B`` are trained; the base weight is
frozen.  At inference the adapter can be folded into the base weight with
``merge()`` (``W <- W + ΔW``) so there is zero extra latency, and unfolded
again with ``unmerge()``.

Initialization follows the original LoRA paper: ``A`` is random Gaussian and
``B`` is zero, so at step 0 the adapted layer is exactly the base layer
(ΔW = 0) and fine-tuning starts from the pretrained model's behaviour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wrap an ``nn.Linear`` with a trainable low-rank adapter path.

    Args:
        in_features: input dimension of the base linear.
        out_features: output dimension of the base linear.
        r: adapter rank. ``r=0`` disables the adapter (plain linear pass-through).
        alpha: LoRA alpha; the update is scaled by ``alpha / r``.
        dropout: dropout probability applied to the adapter path only.
        bias: whether the *base* linear has a bias (created only when
            ``base_linear`` is not supplied).
        base_linear: an existing ``nn.Linear`` to wrap (its weights are reused,
            not copied), e.g. a linear already inside a pretrained model.
        freeze_base: when True (default) base weights get
            ``requires_grad=False`` so only ``lora_A``/``lora_B`` train.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        bias: bool = True,
        base_linear: Optional[nn.Linear] = None,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        if r < 0:
            raise ValueError(f"r must be >= 0, got {r}")
        if base_linear is not None:
            if base_linear.in_features != in_features or base_linear.out_features != out_features:
                raise ValueError(
                    "base_linear shape "
                    f"({base_linear.in_features}->{base_linear.out_features}) does not match "
                    f"requested ({in_features}->{out_features})"
                )
            self.base_linear = base_linear
        else:
            self.base_linear = nn.Linear(in_features, out_features, bias=bias)

        self.in_features = in_features
        self.out_features = out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = (self.alpha / self.r) if self.r > 0 else 0.0
        self.merged = False

        if freeze_base:
            for p in self.base_linear.parameters():
                p.requires_grad = False

        if self.r > 0:
            # A: (r, in) random Gaussian.  B: (out, r) zero => ΔW = 0 at init.
            self.lora_A = nn.Parameter(torch.empty(self.r, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, self.r))
            nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
            self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        else:
            self.lora_A = None
            self.lora_B = None
            self.lora_dropout = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base_linear(x)
        if self.r == 0 or self.merged:
            return result
        # Adapter path: x (..., in) -> (..., r) -> (..., out), scaled by alpha/r.
        adapter_out = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
        return result + adapter_out * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the adapter into the base weight: ``W += (alpha/r) * B @ A``."""
        if self.r == 0:
            return
        if self.merged:
            raise RuntimeError("LoRALinear.merge() called while already merged")
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base_linear.weight.data.add_(delta)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Undo ``merge()``: ``W -= (alpha/r) * B @ A``."""
        if self.r == 0 or not self.merged:
            return
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base_linear.weight.data.sub_(delta)
        self.merged = False

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, scaling={self.scaling:.4g}, "
            f"merged={self.merged}"
        )


def inject_lora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_names: Iterable[str] = ("qkv", "proj", "fc1", "fc2"),
) -> List[str]:
    """Replace every targeted ``nn.Linear`` in ``model`` with a ``LoRALinear``.

    Matching is by leaf attribute name (e.g. every ``qkv``/``proj``/``fc1``/
    ``fc2`` linear inside attention/MLP blocks).  Base weights are reused and
    frozen.  Returns the list of replaced module paths.  Idempotent: existing
    ``LoRALinear`` modules are left alone.
    """
    targets = set(target_names)
    replaced: List[str] = []

    def _walk(module: nn.Module, prefix: str = "") -> None:
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LoRALinear):
                continue
            if isinstance(child, nn.Linear) and name in targets:
                wrapped = LoRALinear(
                    child.in_features,
                    child.out_features,
                    r=r,
                    alpha=alpha,
                    dropout=dropout,
                    bias=child.bias is not None,
                    base_linear=child,
                    freeze_base=True,
                )
                setattr(module, name, wrapped)
                replaced.append(full)
            else:
                _walk(child, full)

    _walk(model)
    return replaced


def adapter_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Collect only the trainable ``lora_A``/``lora_B`` tensors of ``model``."""
    return {
        name: p.detach().clone().cpu()
        for name, p in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }


def save_adapter(model: nn.Module, path, config: Optional[dict] = None) -> Path:
    """Save LoRA adapter weights (+ config) to ``path``; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "adapter_state_dict": adapter_state_dict(model),
        "config": dict(config or {}),
    }
    torch.save(payload, path)
    return path


def load_adapter(model: nn.Module, path) -> dict:
    """Load adapter weights saved by :func:`save_adapter` into ``model``.

    The model must already have LoRA injected with matching shapes.  Returns
    the saved config dict.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    state: Dict[str, torch.Tensor] = payload["adapter_state_dict"]
    current = dict(model.named_parameters())
    missing = [k for k in state if k not in current]
    if missing:
        raise KeyError(f"adapter keys not found in model: {missing[:5]} ...")
    with torch.no_grad():
        for key, tensor in state.items():
            param = current[key]
            if param.shape != tensor.shape:
                raise ValueError(f"shape mismatch for {key}: model {tuple(param.shape)} vs file {tuple(tensor.shape)}")
            param.data.copy_(tensor)
    return dict(payload.get("config", {}))


def count_parameters(model: nn.Module) -> tuple:
    """Return ``(trainable, total)`` parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
