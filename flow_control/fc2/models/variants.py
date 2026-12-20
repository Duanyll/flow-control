"""An actor's named weight sets, resolved before its first load."""

import copy
from abc import abstractmethod
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Annotated, Any, ClassVar, Literal

import torch
from pydantic import Field, PrivateAttr
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from flow_control.fc2.runtime import Actor, Config, op
from flow_control.utils.registry import Registry, RegistryUnion

from .loader import ModelLoader
from .slots import LoRAVariant, SlotTargets, Targets


class BaseWarmup(Config):
    @abstractmethod
    def decay(self, count: Tensor, target: float) -> float: ...


warmup_registry = Registry("fc2.ema_warmup", base=BaseWarmup)
Warmup = Annotated[BaseWarmup, RegistryUnion(warmup_registry, "type")]


@warmup_registry.register("none")
class NoWarmup(BaseWarmup):
    type: Literal["none"] = "none"

    def decay(self, count: Tensor, target: float) -> float:
        return target


@warmup_registry.register("standard")
class StandardWarmup(BaseWarmup):
    type: Literal["standard"] = "standard"

    def decay(self, count: Tensor, target: float) -> float:
        step = int(count)
        return min(target, (step + 1) / (step + 10))


@warmup_registry.register("linear_ramp")
class LinearRampWarmup(BaseWarmup):
    type: Literal["linear_ramp"] = "linear_ramp"
    flat_steps: int = 0
    ramp_rate: float = 0.001

    def decay(self, count: Tensor, target: float) -> float:
        return min(target, max(int(count) - self.flat_steps, 0) * self.ramp_rate)


class FullVariant(Config):
    """Load separate weights, or clone a full module when no loader is supplied."""

    type: Literal["full"] = "full"
    loader: ModelLoader | None = None
    of: str = "base"
    trainable: bool = False


class EmaVariant(Config):
    type: Literal["ema"] = "ema"
    of: str = "default"
    decay: float
    every: Literal["step", "epoch"] = "step"
    warmup: Warmup = NoWarmup()


class AliasVariant(Config):
    type: Literal["alias"] = "alias"
    of: str


Variant = Annotated[
    LoRAVariant | FullVariant | EmaVariant | AliasVariant, Field(discriminator="type")
]


class _ModelWeights:
    """Index modules, never tensors. FSDP and device moves can replace parameters."""

    def __init__(self, model: nn.Module) -> None:
        self.base = model
        self.full = nn.ModuleDict()
        self.counts = nn.Module()
        self.slots: dict[str, list[nn.ModuleDict]] = {}

    def owned(self) -> Iterator[nn.Module]:
        yield self.full
        yield self.counts
        for name, holders in self.slots.items():
            for holder in holders:
                yield holder[name]

    def parameters(self, name: str) -> list[Tensor]:
        if name == "base":
            owned = {p for module in self.owned() for p in module.parameters()}
            return [p for p in self.base.parameters() if p not in owned]
        if name in self.full:
            return list(self.full[name].parameters())
        return [p for holder in self.slots[name] for p in holder[name].parameters()]

    def checkpoint(self) -> dict[str, Tensor]:
        """Keep all trainable parameters, frozen variants and EMA counters."""
        keep: set[Tensor] = set()
        for module in self.owned():
            keep.update(module.parameters())
            keep.update(module.buffers())
        return {
            key: value.detach()
            for key, value in self.base.state_dict(keep_vars=True).items()
            if value.requires_grad or value in keep
        }


class VariantsMixin(Actor):
    """Resolve names once, then install a private set of weights on each load."""

    trainable: bool = False
    variants: dict[str, Variant] = {}
    lora_target_modules: ClassVar[Targets] = "all-linear"
    lora_exclude_modules: ClassVar[tuple[str, ...]] = ()
    lora_extra_trainable: ClassVar[tuple[str, ...]] = ()

    _resolved: dict[str, str] = PrivateAttr()
    _active: ContextVar[str] = PrivateAttr()
    _weights: _ModelWeights | None = PrivateAttr(default=None)
    _weights_version: int = PrivateAttr(default=0)

    @property
    def weights_version(self) -> int:
        """Changes whenever a forward could return something else for the same input."""
        return self._weights_version

    def weights_changed(self) -> None:
        """Device thread. Call after writing weights: a step, an EMA update, a restore."""
        self._weights_version += 1

    def model_post_init(self, context: object, /) -> None:
        super().model_post_init(context)
        self._resolved = {"base": "base"}
        if "default" not in self.variants:
            self._resolved["default"] = "base"
        visiting: set[str] = set()

        def visit(name: str) -> str:
            if name in self._resolved:
                return self._resolved[name]
            if name in visiting:
                raise ValueError(f"Cycle in variants at {name!r}")
            variant = self.variants.get(name)
            if variant is None:
                raise ValueError(f"Unknown variant source {name!r}")
            visiting.add(name)
            source = visit(variant.of)
            visiting.remove(name)
            if isinstance(variant, LoRAVariant) and source != "base":
                raise ValueError(f"LoRA {name!r} must target the base weights")
            self._resolved[name] = source if isinstance(variant, AliasVariant) else name
            return self._resolved[name]

        for name in self.variants:
            if name == "base" or not name or "." in name:
                raise ValueError(f"Invalid variant name {name!r}. 'base' is reserved")
            visit(name)
        default = self.resolve("default")
        self._active = ContextVar("variant", default=default)

    def resolve(self, name: str) -> str:
        if name not in self._resolved:
            raise ValueError(
                f"Unknown model variant {name!r}. Available names are {list(self._resolved)}"
            )
        return self._resolved[name]

    def origin(self, name: str) -> str:
        """Find the original loader through aliases, clones, LoRA and EMA."""
        name = self.resolve(name)
        while name != "base":
            variant = self.variants[name]
            if isinstance(variant, FullVariant) and variant.loader is not None:
                break
            name = self.resolve(variant.of)
        return name

    def lora_source(self, name: str) -> tuple[str, LoRAVariant]:
        """The LoRA whose declaration shapes the slots of `name`: `name` itself,
        or the source of an EMA of a LoRA, which keeps slots of its own."""
        source = self.resolve(name)
        variant = self.variants.get(source)
        while isinstance(variant, EmaVariant):
            source = self.resolve(variant.of)
            variant = self.variants.get(source)
        if not isinstance(variant, LoRAVariant):
            raise ValueError(
                f"Variant {name!r} is not realized by LoRA slots; a LoRA file cannot represent it."
            )
        return source, variant

    @property
    def active_variant(self) -> str:
        return self._active.get()

    @contextmanager
    def use_variant(self, name: str) -> Generator[None]:
        token = self._active.set(self.resolve(name))
        try:
            yield
        finally:
            self._active.reset(token)

    def pinned_checkpoint(self) -> Callable[..., Any]:
        """Backward can recompute several variants in any order."""
        select = self.use_variant
        active = self._active

        def run(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
            name = active.get()

            def pinned(*inputs: Any, **options: Any) -> Any:
                with select(name):
                    return function(*inputs, **options)

            return checkpoint(pinned, *args, use_reentrant=False, **kwargs)

        return run

    @property
    def weights(self) -> _ModelWeights:
        if self._weights is None:
            raise RuntimeError(f"Actor {self.name!r} has no loaded model")
        return self._weights

    @property
    def model(self) -> nn.Module:
        return self.weights.base

    @property
    def selected_model(self) -> nn.Module:
        active = self._active.get()
        copies = self.weights.full
        if active in copies:
            return copies[active]
        return self.model

    @abstractmethod
    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        """Materialize one weight source or construct its meta-device skeleton."""

    def _full_model(self, name: str, variant: FullVariant, meta: bool) -> nn.Module:
        if variant.loader is not None:
            return self.build_model(variant.loader, meta)
        source = self.resolve(variant.of)
        if source == "base":
            return copy.deepcopy(self.model)
        if source not in self.weights.full:
            raise ValueError(f"Full variant {name!r} cannot clone LoRA {source!r}")
        return copy.deepcopy(self.weights.full[source])

    def install_variants(self, model: nn.Module, meta: bool) -> None:
        weights = self._weights = _ModelWeights(model)
        # The resolver inserts sources before dependents, preserving declaration
        # order otherwise. This also fixes the RNG and optimizer parameter order.
        ordered = {
            name: self.variants[name]
            for name, target in self._resolved.items()
            if target == name and name != "base"
        }

        # Clone entire models before attaching any LoRA or EMA modules to the base.
        extras: dict[str, Sequence[str]] = {}
        for name, variant in ordered.items():
            if isinstance(variant, LoRAVariant):
                extras[name] = (
                    self.lora_extra_trainable
                    if variant.extra_trainable is None
                    else variant.extra_trainable
                )
            elif isinstance(variant, FullVariant):
                full = self._full_model(name, variant, meta)
                weights.full[name] = full.requires_grad_(variant.trainable)
            elif isinstance(variant, EmaVariant):
                source = self.resolve(variant.of)
                if source == "base" or source in weights.full:
                    origin = model if source == "base" else weights.full[source]
                    weights.full[name] = (
                        copy.deepcopy(origin).float().requires_grad_(False)
                    )
                count = torch.zeros(
                    (), dtype=torch.long, device="meta" if meta else "cpu"
                )
                weights.counts.register_buffer(name, count)

        if extras:
            self._install_slots(ordered, SlotTargets(model, self._active, extras), meta)

        model.add_module("variants", weights.full)
        model.add_module("variant_counts", weights.counts)

    def _install_slots(
        self, ordered: dict[str, Variant], layers: SlotTargets, meta: bool
    ) -> None:
        weights = self.weights
        for name, variant in ordered.items():
            if isinstance(variant, LoRAVariant):
                targets = (
                    self.lora_target_modules
                    if variant.target_modules is None
                    else variant.target_modules
                )
                weights.slots[name] = layers.install(
                    name, variant, targets, self.lora_exclude_modules, meta
                )
            elif isinstance(variant, EmaVariant) and name not in weights.full:
                source = self.resolve(variant.of)
                weights.slots[name] = weights.slots[source]
                for holder in weights.slots[name]:
                    holder[name] = (
                        copy.deepcopy(holder[source]).float().requires_grad_(False)
                    )

    def variant_config(self) -> dict[str, Any]:
        """Fields that determine the initialized weights and their state layout."""
        return self.model_dump(
            mode="json",
            include={
                "type": True,
                "loader": True,
                "trainable": True,
                "variants": True,
                "learn": {"seed", "trainable_dtype"},
            },
        )

    def checkpoint_weights(self) -> dict[str, Tensor]:
        return self.weights.checkpoint()

    @torch.no_grad()
    def update_variants(self, every: Literal["step", "epoch"]) -> None:
        # Sources must update before downstream EMAs, even for forward references.
        for name in self._resolved:
            variant = self.variants.get(name)
            if not isinstance(variant, EmaVariant) or variant.every != every:
                continue
            count = self.weights.counts.get_buffer(name)
            decay = variant.warmup.decay(count, variant.decay)
            if decay < 1:
                target = self.weights.parameters(name)
                source = self.weights.parameters(self.resolve(variant.of))
                torch._foreach_lerp_(target, [p.float() for p in source], 1 - decay)
            count.add_(1)

    async def update_epoch(self) -> None:
        if any(
            isinstance(v, EmaVariant) and v.every == "epoch"
            for v in self.variants.values()
        ):
            await self._epoch_ema()

    @op.spmd
    def _epoch_ema(self) -> None:
        self.update_variants("epoch")
        self.weights_changed()
