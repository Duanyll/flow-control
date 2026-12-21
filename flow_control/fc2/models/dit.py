"""DiT actor lifecycle and the dense forward most families share."""

from __future__ import annotations

import json
from abc import abstractmethod
from itertools import groupby
from pathlib import Path
from typing import Any, ClassVar, Self

import torch
from pydantic import PositiveInt, field_validator, model_validator
from torch import Tensor, nn
from torch.distributed.device_mesh import DeviceMesh

from flow_control.fc2.runtime import Row, observe_forward, op
from flow_control.fc2.runtime.telemetry import active
from flow_control.utils.logging import get_logger, warn_once
from flow_control.utils.types import TorchDType
from flow_control.utils.upcasting import cast_trainable_parameters

from .blocks.checkpoint import (
    SDPA_BACKENDS,
    CheckpointingPolicy,
    checkpoint_blocks,
    find_blocks,
    sdpa_ops,
)
from .blocks.compile import TorchCompileConfig, check_dynamic_dims, compile_blocks
from .blocks.storage import store_frozen_weights
from .learning import LearnableMixin, Learning
from .loader import ModelLoader
from .parallelize import ensure_seed, shard
from .variants import EmaVariant

logger = get_logger(__name__)


class Trajectory:
    """What a model keeps between the steps of one sampling call.

    `Sampling` creates one on the process that runs the model and puts it in the
    row as `trajectory`. Only device methods read or write it, through
    `DiT.cache`. It is dropped with the rows of the call.
    """

    __slots__ = ("entries",)

    def __init__(self) -> None:
        self.entries: dict[
            tuple[Any, ...], tuple[int, tuple[Tensor, ...], dict[str, Any]]
        ] = {}


class _Padding(Row):
    """A synthetic input for a replica with no training row."""

    __slots__ = ()


class DiT(LearnableMixin):
    loader: ModelLoader
    seed_checkpoint: Path | None = None
    micro_batch_size: PositiveInt = 1
    storage_dtype: TorchDType | None = None
    """Keep the frozen linear and convolution weights in this dtype, for
    example `float8_e4m3fn`, and upcast each layer to `loader.dtype` for its
    forward."""
    attention_backend: str | None = None
    """A diffusers `AttentionBackendName`. None keeps the model's, `native` SDPA."""
    gradient_checkpointing: CheckpointingPolicy = "block"
    torch_compile: TorchCompileConfig | None = None
    use_cache: bool = True
    """Let a family reuse no-grad intermediates between the steps of a trajectory."""

    condition_keys: ClassVar[frozenset[str]] = frozenset()
    """Row fields the forward reads besides `noisy_latents`, `sigma` and `image_size`."""
    block_classes: ClassVar[tuple[str, ...]] = ()
    """Class names of the repeated blocks. Empty takes the model's
    `_no_split_modules` or `_repeated_blocks`."""
    dynamic_dims: ClassVar[dict[str, dict[str, int]]] = {}
    """Block class to {forward argument: sequence dimension} that varies between
    calls and stays symbolic under `torch_compile`. A tuple argument is marked
    element by element. List an argument of constant shape too when it is a
    slice of a tensor that varies: its stride varies, and Dynamo guards on it."""
    runtime_fields: ClassVar[frozenset[str]] = frozenset(
        {
            "seed_checkpoint",
            "micro_batch_size",
            "attention_backend",
            "gradient_checkpointing",
            "torch_compile",
            "use_cache",
        }
    )
    """Fields that leave the built weights and their layout alone. Every other
    field is part of the seed's signature. A family adds its own, such as a
    sampling constant, with `DenseDiT.runtime_fields | {...}`."""

    @field_validator("attention_backend")
    @classmethod
    def _no_flash_attn(cls, backend: str | None) -> str | None:
        if backend in ("flash", "flash_varlen"):
            raise ValueError(
                f"attention_backend {backend!r} needs the flash_attn package, which "
                "is not installed and may not be added. Leave it unset for PyTorch's "
                "scaled_dot_product_attention, whose CUDA kernel is FlashAttention-2."
            )
        return backend

    @model_validator(mode="after")
    def _check_compile(self) -> Self:
        compile = self.torch_compile
        if compile is None:
            return self
        if self.storage_dtype is not None:
            raise ValueError(
                "torch_compile cannot trace layerwise upcasting (storage_dtype). Its "
                "hooks swap each layer's parameters inside the compiled block."
            )
        if (
            not compile.fullgraph
            and self.learn is not None
            and self.gradient_checkpointing != "none"
        ):
            raise ValueError(
                'torch_compile.fullgraph: false needs gradient_checkpointing: "none". '
                "A block that falls back to eager would recompute under the variant "
                "of the backward."
            )
        return self

    def blocks(self, model: nn.Module) -> list[nn.Module]:
        names = (
            self.block_classes
            or getattr(model, "_no_split_modules", None)
            or getattr(model, "_repeated_blocks", None)
        )
        if not names:
            raise ValueError(
                f"{type(model).__name__} declares no repeated blocks. Set block_classes on {type(self).__name__}."
            )
        return find_blocks(model, names)

    def checkpoint_model(self, model: nn.Module) -> None:
        """Make backward recompute activations. Runs once every copy of the
        model exists. Each block recomputes under the variant its forward ran
        with, whichever variant backward runs under: an eager block pins it,
        a compiled block has it in its graph. A family whose blocks cannot be
        wrapped one at a time overrides this."""
        selective = self.gradient_checkpointing == "selective"
        if selective and self.attention_backend not in SDPA_BACKENDS:
            warn_once(
                logger,
                f'gradient_checkpointing "selective" keeps nothing for '
                f"attention_backend {self.attention_backend!r}: its kernel is not "
                "one of the SDPA operators, so each block is recomputed whole.",
            )
        checkpoint_blocks(
            self.blocks(model),
            self.pinned_checkpoint() if self.torch_compile is None else None,
            sdpa_ops() if selective else None,
        )

    def compile_model(self, model: nn.Module) -> None:
        """Compile what runs each block, its checkpoint included. Runs after
        `checkpoint_model` and before the model is sharded. A family whose
        blocks cannot be compiled one at a time overrides this."""
        assert self.torch_compile is not None
        compile_blocks(self.blocks(model), self.torch_compile, self.dynamic_dims)

    def _build(self, meta: bool = False) -> nn.Module:
        model = self.build_model(self.loader, meta).requires_grad_(self.trainable)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                self.learn.seed if self.learn else 0
            )
            self.install_variants(model, meta)
        if self.learn and self.learn.trainable_dtype is not None:
            cast_trainable_parameters(model, self.learn.trainable_dtype)
        storage, compute = self.storage_dtype, self.loader.dtype
        if storage is not None and storage != compute:
            copies = self.weights.full.items()
            fp32 = [copy for name, copy in copies if self._fp32_copy(name)]
            store_frozen_weights(model, storage, compute, keep=fp32)
        if self.attention_backend is not None:
            select = getattr(model, "set_attention_backend", None)
            if select is None:
                raise ValueError(
                    "attention_backend needs diffusers' attention dispatch. "
                    f"{type(model).__name__} has no set_attention_backend."
                )
            select(self.attention_backend)
        if self.dynamic_dims:
            check_dynamic_dims(self.blocks(model), self.dynamic_dims)
        if self.learn and self.gradient_checkpointing != "none":
            self.checkpoint_model(model)
        if self.torch_compile is not None:
            self.compile_model(model)
        return model

    def _fp32_copy(self, name: str) -> bool:
        """An EMA variant that owns a full module accumulates in fp32."""
        return name in self.weights.full and isinstance(self.variants[name], EmaVariant)

    def seed_config(self) -> dict[str, Any]:
        """What the seed was built from: the declaration without `runtime_fields`.

        Of `learn` only the fields that reach the weights count, and an actor
        without `learn` builds what the default `Learning` builds.
        """
        learn = self.learn or Learning()
        return self.model_dump(mode="json", exclude={*self.runtime_fields, "learn"}) | {
            "learn": learn.model_dump(mode="json", include={"seed", "trainable_dtype"})
        }

    def load(self) -> None:
        mesh = self.mesh
        if mesh is None:
            self._build()
        else:
            self._load_shards(mesh)
        logger.info(
            f"Loaded {self.name!r}: gradient checkpointing "
            f"{self.gradient_checkpointing if self.learn else 'none'!r}, "
            f"compile {self.torch_compile}, "
            f"attention {self.attention_backend or 'default'}, "
            f"storage {self.storage_dtype or self.loader.dtype}."
        )

    def _load_shards(self, mesh: DeviceMesh) -> None:
        path = self.seed_checkpoint
        if path is None:
            raise ValueError(f"Sharded actor {self.name!r} requires seed_checkpoint")
        # A placement can load this actor while the previous step is still
        # uploading. Seed I/O is synchronous in the placement sequence.
        group = self.mesh_group
        assert group is not None
        # DCP loads into a caller-provided key set. Keep the entire declaration
        # as one value so a removed slot is detected too.
        signature = json.dumps(self.seed_config(), sort_keys=True)
        ensure_seed(path, signature, self._build, group)
        self._weights = None
        model = self._build(meta=True)
        shard(model, self.blocks(model), mesh, self.device, group, path, signature)

    def wake(self, use: str) -> None:
        if use not in {"default", "sample", "train"}:
            raise ValueError(f"Unknown model use {use!r} for actor {self.name!r}")
        if use == "train" and self.learn is None:
            raise ValueError(f"Actor {self.name!r} requires 'learn' to train")
        if use == "sample":
            self._park_training()
        self.model.to(self.device)
        if use != "sample":
            self._enable_training(self.model)

    def sleep(self) -> None:
        self._park_training()
        self.model.cpu()

    def close(self) -> None:
        self._release_training()
        self._tail = None
        self._weights = None

    async def velocity(
        self, row: Row, *, variant: str = "default", grad: bool = False
    ) -> Tensor:
        if grad:
            self.check_training_use()
        return await self._velocity((self.resolve(variant), grad), row)

    async def padding_loss(self) -> Tensor:
        """An empty replica still needs a gradient graph for its reduction."""
        self.check_training_use()
        output = await self._velocity((self.resolve("default"), True), None)
        return output[:0].sum()

    @op.batch(limit="micro_batch_size", sharded=True)
    def _velocity(self, key: tuple[str, bool], rows: list[Row | None]) -> list[Tensor]:
        variant, grad = key
        if grad:
            # The placement can change while batching. Empty shard members
            # must perform the same check before the first collective.
            self.check_training_use()
        if self.model.training != grad:
            self.model.train(grad)
        with self.use_variant(variant), torch.set_grad_enabled(grad):
            return self.forward_batch(
                [_Padding(self._padding()) if row is None else row for row in rows]
            )

    def cache(self, row: Row, *anchors: Tensor) -> dict[str, Any] | None:
        """A dict this trajectory keeps for the active variant and these condition tensors.

        Call it inside a forward. Name as anchors the tensors the cached values
        were computed from, so that branches with other conditions get their
        own dict. None means nothing may be reused: the caller supplied no
        trajectory, gradients are enabled, or `use_cache` is off. The dict
        comes back empty once the weights have changed.
        """
        trajectory = row.get("trajectory")
        if trajectory is None or not self.use_cache or torch.is_grad_enabled():
            return None
        key = (self.name, self.active_variant, *map(id, anchors))
        version, _, kept = trajectory.entries.get(key, (-1, (), {}))
        if version != self.weights_version:
            kept = {}
            # Holding the anchors keeps their ids from being reused.
            trajectory.entries[key] = self.weights_version, anchors, kept
        return kept

    @abstractmethod
    def _padding(self) -> Row:
        """A minimal valid row for an otherwise idle shard member."""

    @abstractmethod
    def forward_batch(self, rows: list[Row]) -> list[Tensor]:
        """One fp32 velocity per input, in request order. May issue several forwards."""


class DenseDiT(DiT):
    """Group compatible rows into dense tensors and align forwards within a shard."""

    @abstractmethod
    def model_class(self) -> type[Any]:
        """Import the concrete model class only when loading this actor."""

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        cls = self.model_class()
        return loader.skeleton(cls) if meta else loader.build(cls)

    @abstractmethod
    def _layout(self, row: Row) -> tuple:
        """Consecutive rows share a forward when these keys match. A family that
        runs one row per forward returns `(id(row),)`."""

    @abstractmethod
    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        """Return one velocity per physical input. A family grouping by identity
        may evaluate a repeated row once. Sigma is fp32, x in the model dtype."""

    def forward_batch(self, rows: list[Row]) -> list[Tensor]:
        groups = [list(group) for _, group in groupby(rows, key=self._layout)]
        sharded = self.shard_group is not None
        count = max(self.shard_gather(len(groups)))
        outputs = []
        # An EMA of a full module accumulates in fp32 and computes like its
        # source. Stored weights are upcast to the loader's dtype layer by layer.
        fp32_copy = self._fp32_copy(self.active_variant)
        if fp32_copy or self.storage_dtype is not None:
            dtype = self.loader.dtype
        else:
            dtype = next(self.selected_model.parameters()).dtype
        autocast = torch.autocast(
            self.device.type, dtype, enabled=fp32_copy and dtype != torch.float32
        )
        for i in range(count):
            batch = groups[i] if i < len(groups) else [self._padding()]
            x = collate(batch, "noisy_latents", dtype)
            if self._tail is not None and torch.is_grad_enabled():
                x = x + self._tail.to(dtype)
            with autocast:
                y = self._predict(batch, x, sigmas(batch, x.device))
            if active.get() is not None:
                padding = (
                    1
                    if i >= len(groups)
                    else sum(isinstance(row, _Padding) for row in batch)
                )
                observe_forward(
                    self,
                    y.shape[0],
                    variant=self.active_variant,
                    grad=torch.is_grad_enabled(),
                    padding=padding,
                    group_rows=len(batch),
                )
            if y.shape[0] != len(batch):
                # Identity groups can serve repeated requests from one forward.
                if y.shape[0] != 1 or not all(row is batch[0] for row in batch):
                    raise ValueError(
                        f"{self.name} returned {y.shape[0]} velocities for {len(batch)} rows"
                    )
                y = y.expand(len(batch), -1, -1)
            y = y.float()
            if sharded and torch.is_grad_enabled():
                # Keep every rank's backward in reverse launch order. An empty
                # sum is zero even if the padding output would have been NaN.
                self._tail = y[:0].sum()
            if i < len(groups):
                outputs.extend(y.split(1))
        return outputs


def collate(rows: list[Row], key: str, dtype: torch.dtype) -> Tensor:
    """Concatenate one `[1, ...]` field of compatible rows in the compute dtype."""
    values = [row[key] for row in rows]
    return (torch.cat(values) if len(values) > 1 else values[0]).to(dtype=dtype)


def sigmas(rows: list[Row], device: torch.device) -> Tensor:
    """One fp32 sigma per row. Near the noise end bf16 would merge adjacent steps."""
    times = [row["sigma"] for row in rows]
    if any(isinstance(t, Tensor) for t in times):
        return torch.stack(
            [
                torch.as_tensor(t, device=device, dtype=torch.float32).reshape(())
                for t in times
            ]
        )
    return torch.tensor(times, dtype=torch.float32).to(device, non_blocking=True)


if __name__ == "__main__":
    # The trajectory cache on a toy family: one entry per variant and condition
    # for a whole CFG trajectory, none under grad, none after the weights move.
    from typing import Literal

    from rich import print

    # Run as a script, this file is a second copy of the module the package
    # imported. Bindings name the package's classes, so build on those.
    from flow_control.fc2.models import dit as package
    from flow_control.fc2.models.learning import Learning
    from flow_control.fc2.models.sampling import Sampling
    from flow_control.fc2.models.slots import LoRAVariant
    from flow_control.fc2.models.variants import EmaVariant
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime
    from flow_control.fc2.samplers import begin
    from flow_control.fc2.samplers.predictions.cfg import CfgPrediction
    from flow_control.fc2.samplers.predictions.model import ModelPrediction
    from flow_control.fc2.samplers.trajectories.grid import GridSampler
    from flow_control.fc2.samplers.transitions.euler import EulerTransition

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x: Tensor) -> Tensor:
            return x + self.proj(x)

    class _Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _Block()

        def forward(self, x: Tensor) -> Tensor:
            return self.block(x)

    builds: list[str] = []

    class _ToyDiT(package.DenseDiT):
        type: Literal["toy"] = "toy"
        condition_keys: ClassVar[frozenset[str]] = frozenset({"prompt_embeds"})
        block_classes: ClassVar[tuple[str, ...]] = ("_Block",)

        def model_class(self) -> type[Any]:
            return _Toy

        def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(5)
                return _Toy()

        def _layout(self, row: Row) -> tuple:
            return (id(row),)

        def _padding(self) -> Row:
            zeros = torch.zeros(1, 2, 4)
            return Row(
                image_size=(16, 32), sigma=0.5, noisy_latents=zeros, prompt_embeds=zeros
            )

        def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
            (row,) = rows
            text = row["prompt_embeds"]
            kept = self.cache(row, text)
            if kept is None or "summary" not in kept:
                # Stands for the text keys and values a real family extracts once.
                summary = text.mean(dim=1, keepdim=True)
                builds.append(self.active_variant)
                if kept is not None:
                    kept["summary"] = summary
            else:
                summary = kept["summary"]
            return self.selected_model(x) + summary * sigma

    class _Check(Entry):
        policy: ActorName[package.DiT] = Binding("policy", package.DiT)

        async def main(self) -> None:
            actor = self.policy.get()
            rng = torch.Generator().manual_seed(1)
            row = Row(
                image_size=(16, 32),
                noisy_latents=torch.randn(1, 2, 4, generator=rng),
                prompt_embeds=torch.randn(1, 3, 4, generator=rng),
                negative=Row(prompt_embeds=torch.randn(1, 3, 4, generator=rng)),
            )
            cfg = CfgPrediction(scale=2, negative=ModelPrediction(variant="ema"))
            sampler = GridSampler(steps=3, transition=EulerTransition(prediction=cfg))
            sample = Sampling(dit=self.policy, sampler=sampler)

            # No trajectory: every forward builds. This is the reference.
            state = await sampler.start(actor.velocity)(begin(row))
            reference = state["noisy_latents"]
            assert len(builds) == 6
            builds.clear()
            for _ in range(2):
                cached = (await sample(row))["latents"]
                assert sorted(builds) == ["default", "ema"], builds
                builds.clear()
                torch.testing.assert_close(cached, reference, rtol=0, atol=0)

            point = row | {"sigma": 0.5, "trajectory": package.Trajectory()}
            await actor.velocity(point)
            await actor.velocity(point)
            assert builds == ["default"]
            # A rewritten condition is another branch of the same trajectory.
            other = point | {"prompt_embeds": row["negative"]["prompt_embeds"]}
            await actor.velocity(other)
            assert builds == ["default", "default"]
            # A training forward neither reads nor fills the cache.
            output = await actor.velocity(point, grad=True)
            assert builds == ["default"] * 3
            await actor.backward(output.square().mean())
            await actor.step()
            await actor.velocity(point)
            await actor.velocity(point)
            assert builds == ["default"] * 4

    Runtime(
        actors={
            "policy": _ToyDiT(
                loader=ModelLoader(pretrained_model_id="toy", dtype=torch.float32),
                variants={
                    "default": LoRAVariant(rank=2, init="gaussian"),
                    "ema": EmaVariant(decay=0.5),
                },
                learn=Learning(),
            )
        },
        entry=_Check(),
        device="cpu",
    ).run()
    print("[green]trajectory cache: per variant and condition, off under grad[/green]")
