"""Named weights are part of one actor. Each forward selects a native LoRA slot."""

from typing import Annotated, Any

from pydantic import Field, PrivateAttr, field_validator
from torch import Tensor, nn

from flow_control.adapters.variants import AliasVariant, EmaVariant, LoraVariant
from flow_control.adapters.weights import VariantsMixin as NativeVariants
from flow_control.fc2.runtime import Actor, op

Variant = Annotated[
    LoraVariant | EmaVariant | AliasVariant, Field(discriminator="type")
]


class VariantsMixin(NativeVariants, Actor):
    """Reuse FC1 slot installation, alias resolution, pinned recompute and EMA."""

    variants: dict[str, Variant] = {}
    _model: nn.Module | None = PrivateAttr(default=None)

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError(f"Actor {self.name!r} has no loaded model")
        return self._model

    @property
    def transformer(self) -> nn.Module:
        return self.model

    @field_validator("variants")
    @classmethod
    def check_variants(cls, variants: dict[str, Variant]) -> dict[str, Variant]:
        if "base" in variants:
            raise ValueError("'base' names the loaded weights")
        for name, variant in variants.items():
            if not name or "." in name:
                raise ValueError(f"Invalid module name for variant {name!r}")
            if isinstance(variant, LoraVariant) and variant.rank <= 0:
                raise ValueError(f"LoRA {name!r} needs a positive rank")
            # Walk before the native selector resolves 'default' in model_post_init.
            seen = set()
            key = name
            while key in variants:
                if key in seen:
                    raise ValueError(f"Cycle in variant {name!r} at {key!r}")
                seen.add(key)
                key = variants[key].of
            if key not in {"default", "base"}:
                raise ValueError(f"Unknown source {key!r} for variant {name!r}")
        return variants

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
        """Views of all trainable state, frozen slots and EMA counters."""
        keep: set[Tensor] = set(self.trainable_parameters())
        for owner in self.variant_modules():
            keep.update(owner.parameters())
            keep.update(owner.buffers())
        return {
            key: value.detach()
            for key, value in self.model.state_dict(keep_vars=True).items()
            if value in keep
        }

    async def update_epoch(self) -> None:
        if any(
            isinstance(v, EmaVariant) and v.every == "epoch"
            for v in self.variants.values()
        ):
            await self._epoch_ema()

    @op
    def _epoch_ema(self) -> None:
        self.update_variants("epoch")
