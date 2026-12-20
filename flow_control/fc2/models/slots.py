"""Per-layer LoRA updates and whole-module replacements sharing a selector."""

import copy
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal, cast

import torch
from pydantic import PositiveInt
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional as F

from flow_control.fc2.runtime import Config

type Targets = Sequence[str] | Literal["all-linear"]


def _matches(path: str, names: Sequence[str]) -> bool:
    return any(path == name or path.endswith(f".{name}") for name in names)


class LoRAVariant(Config):
    """A low-rank update and optional trainable copies of selected base modules."""

    type: Literal["lora"] = "lora"
    of: str = "base"
    rank: PositiveInt
    alpha: float | None = None
    bias: bool = False
    target_modules: list[str] | Literal["all-linear"] | None = None
    extra_trainable: list[str] | None = None
    path: str | None = None
    init: Literal["kaiming", "gaussian"] = "kaiming"
    trainable: bool = True

    @property
    def scaling(self) -> float:
        return 1.0 if self.alpha is None else self.alpha / self.rank

    def metadata(self) -> dict[str, str]:
        """The shape a native file records, as FC1 wrote it."""
        return {"rank": str(self.rank), "alpha": str(self.scaling * self.rank)}

    def save(self, slots: Mapping[str, nn.Module], path: Path) -> None:
        """Write the native file `load` reads: each slot's `A.weight`,
        `B.weight` and `B.bias` under the path of the layer it extends."""
        tensors = {
            f"{layer}.{key}": value.detach().cpu().contiguous()
            for layer, slot in slots.items()
            for key, value in slot.state_dict().items()
        }
        save_file(tensors, path, metadata=self.metadata())

    def load(self, slots: dict[str, "LoRASlot"]) -> None:
        """Native safetensors use the layer path without a variant name."""
        if self.path is None:
            return
        expected = {
            f"{path}.{key}": value
            for path, slot in slots.items()
            for key, value in slot.state_dict().items()
        }
        with safe_open(self.path, framework="pt") as file:
            metadata = file.metadata() or {}
            if (
                int(metadata.get("rank", 0)) != self.rank
                or float(metadata.get("alpha", "nan")) != self.scaling * self.rank
            ):
                raise ValueError(
                    f"{self.path} needs rank={self.rank}, alpha={self.scaling * self.rank}. Found {metadata}"
                )
            keys = set(file.keys())
            if keys != expected.keys():
                raise ValueError(
                    f"{self.path} has unexpected keys {sorted(keys - expected.keys())[:5]} and missing keys {sorted(expected.keys() - keys)[:5]}"
                )
            for key, tensor in expected.items():
                source = file.get_tensor(key)
                if tensor.shape != source.shape:
                    raise ValueError(
                        f"{self.path} has shape {source.shape} for {key}, expected {tensor.shape}"
                    )
                tensor.copy_(source)


class _FrozenProjection(torch.autograd.Function):
    """Fuse the wide output projection without forming a gradient for the base."""

    @staticmethod
    def forward(
        ctx: Any, x: Tensor, down: Tensor, w: Tensor, up: Tensor, bias: Tensor | None
    ) -> Tensor:
        # Detached, the saved weight keeps the storage this forward read.
        # Layerwise upcasting puts the stored dtype back into `w` afterwards.
        ctx.save_for_backward(w.detach(), down, up)
        return F.linear(torch.cat((x, down), -1), torch.cat((w, up), 1), bias)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple:
        (dy,) = grad_outputs
        w, down, up = ctx.saved_tensors
        dx = dy @ torch.cat((w, up), 1)
        grad = None
        if ctx.needs_input_grad[3]:
            grad = dy.reshape(-1, dy.size(-1)).T @ down.reshape(-1, down.size(-1))
        # Independent slices preserve gradient accumulation order across versions
        # of the FLUX actor. A multi-output split changed the rounding on CPU.
        return dx[..., : w.size(1)], dx[..., w.size(1) :], None, grad, None


class LoRASlot(nn.Module):
    def __init__(self, base: nn.Linear, config: LoRAVariant) -> None:
        super().__init__()
        weight = base.weight
        self.A = nn.Linear(
            base.in_features,
            config.rank,
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        self.B = nn.Linear(
            config.rank,
            base.out_features,
            bias=config.bias,
            device=weight.device,
            dtype=weight.dtype,
        )
        if config.init == "gaussian":
            nn.init.normal_(self.A.weight, std=1 / config.rank)
        for parameter in self.B.parameters():
            nn.init.zeros_(parameter)
        self.scale = config.scaling
        self.requires_grad_(config.trainable)

    def forward(self, x: Tensor, base: nn.Linear) -> Tensor:
        fuse = (
            self.B.bias is None
            and base.out_features > base.in_features
            and not base.weight.requires_grad
        )
        base_output = None if fuse else F.linear(x, base.weight, base.bias)
        down = F.linear(x, self.A.weight.to(x.dtype))
        up = self.B.weight.to(x.dtype)
        if base_output is None:
            return _FrozenProjection.apply(
                x, down * self.scale, base.weight, up, base.bias
            )
        bias = self.B.bias.to(x.dtype) if self.B.bias is not None else None
        return base_output + F.linear(down, up, bias) * self.scale


class LoRALinear(nn.Linear):
    """Keep base parameter names and identity when adding the first slot."""

    def __init__(self, base: nn.Linear, active: ContextVar[str]) -> None:
        nn.Module.__init__(self)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.active = active
        self.lora = nn.ModuleDict()

    def forward(self, input: Tensor) -> Tensor:
        name = self.active.get()
        if name in self.lora:
            return self.lora[name](input, self)
        return super().forward(input)


class ClonedModule(nn.Module):
    def __init__(self, base: nn.Module, active: ContextVar[str]) -> None:
        super().__init__()
        self.active = active
        self.base = base
        self.clones = nn.ModuleDict()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        name = self.active.get()
        if name not in self.clones:
            return self.base(*args, **kwargs)
        clone = self.clones[name]
        # Like LoRA projections, cloned layers compute at the original layer's
        # precision while retaining FP32 optimizer or EMA weights.
        casts = {
            key: weight.to(original.dtype)
            for (key, weight), original in zip(
                clone.named_parameters(), self.base.parameters(), strict=True
            )
            if weight.dtype != original.dtype
        }
        if casts:
            return torch.func.functional_call(clone, casts, args, kwargs)
        return clone(*args, **kwargs)


class SlotTargets:
    """Index original layers once. A whole-module clone owns its entire subtree."""

    def __init__(
        self,
        model: nn.Module,
        active: ContextVar[str],
        extras: dict[str, Sequence[str]],
    ) -> None:
        self.model = model
        self.active = active
        self.linears: dict[str, nn.Linear] = {}
        self.clones: dict[str, list[ClonedModule]] = {name: [] for name in extras}
        self._index(model, "", extras)

    def _index(
        self, module: nn.Module, prefix: str, extras: dict[str, Sequence[str]]
    ) -> None:
        for key, child in module.named_children():
            path = prefix + key
            owners = [
                name for name, targets in extras.items() if _matches(path, targets)
            ]
            if owners:
                wrapper = ClonedModule(child, self.active)
                setattr(module, key, wrapper)
                for name in owners:
                    self.clones[name].append(wrapper)
            elif isinstance(child, nn.Linear):
                self.linears[path] = child
            else:
                self._index(child, path + ".", extras)

    def install(
        self,
        name: str,
        config: LoRAVariant,
        targets: Targets,
        exclude: Sequence[str],
        meta: bool,
    ) -> list[nn.ModuleDict]:
        holders: list[nn.ModuleDict] = []
        for wrapper in self.clones[name]:
            wrapper.clones[name] = copy.deepcopy(wrapper.base).requires_grad_(
                config.trainable
            )
            holders.append(wrapper.clones)
        slots: dict[str, LoRASlot] = {}
        for path, linear in self.linears.items():
            if targets != "all-linear" and not _matches(path, targets):
                continue
            if _matches(path, exclude):
                continue
            if not isinstance(linear, LoRALinear):
                linear = LoRALinear(linear, self.active)
                self.model.set_submodule(path, linear)
                self.linears[path] = linear
            slot = slots[path] = LoRASlot(linear, config)
            linear.lora[name] = slot
            holders.append(linear.lora)
        if not meta:
            config.load(slots)
        return holders


def lora_slots(model: nn.Module, name: str) -> dict[str, LoRASlot]:
    """`name`'s LoRA slots by the path of the layer each extends."""
    return {
        path: cast(LoRASlot, module.lora[name])
        for path, module in model.named_modules()
        if isinstance(module, LoRALinear) and name in module.lora
    }


def cloned_modules(model: nn.Module, name: str) -> list[str]:
    """Paths of the modules `name` replaces with a whole copy."""
    return [
        path
        for path, module in model.named_modules()
        if isinstance(module, ClonedModule) and name in module.clones
    ]
