"""FC1's `flow-control lora` actions as entries: export a trained LoRA variant,
import, convert and fuse Diffusers-compatible LoRAs.

Each entry names a DiT actor and hands its declaration to
`models/export/lora.py`, which builds what the files need on CPU: a meta
skeleton for the slots of a snapshot, a real transformer for the official
Diffusers loaders. The actor itself is never used, so the job starts in a
placement without it:

```jsonc
{
  "actors": {"policy": {"type": "flux1", "variants": {"default": {"type": "lora", "rank": 16}}}},
  "placements": {"offline": {}},
  "initial": "offline",  // nothing loads
  "entry": {
    "type": "lora_export",
    "dit": "policy",
    "checkpoint": "runs/fc2/checkpoints",  // a .pt file, a snapshot directory or a root
    "output_dir": "runs/fc2/lora"  // must not exist
    // "variant": "default",  // a lora variant, or an ema of one
    // "native": false,       // true: <output_dir>/<variant>.safetensors for a variant's path
    // "weight_name": "pytorch_lora_weights.safetensors"
  }
}
```

`lora_import`, `lora_convert` and `lora_fuse` read `lora`, a Diffusers-compatible
file, directory or Hub id, and `weight_name`, the file inside a directory.
"""

import asyncio
from abc import abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

from diffusers.loaders.lora_base import LORA_WEIGHT_NAME_SAFE
from pydantic import AfterValidator, FiniteFloat

from flow_control.fc2.models import DiT
from flow_control.fc2.models.export.lora import (
    check_weight_name,
    convert,
    export,
    fuse,
    import_lora,
)
from flow_control.fc2.runtime import Actor, ActorName, Entry, current, entry_registry
from flow_control.utils.logging import get_logger

logger = get_logger(__name__)


def _file_name(name: str) -> str:
    check_weight_name(name)
    return name


WeightName = Annotated[str, AfterValidator(_file_name)]
"""A `.safetensors` file name for a Diffusers LoRA, checked before anything loads."""


class LoraTool(Entry):
    """Writes `output_dir` from the declaration of `dit`, on the entry leader."""

    dit: ActorName[DiT]
    output_dir: Path
    """Must not exist."""

    async def main(self) -> Path | None:
        """The file or directory written, on the entry leader."""
        rt = current()
        if rt.world.entries.rank:
            return None  # One writer owns the output.
        dit = self.dit.get()
        try:
            rt.targets(dit)
        except RuntimeError:
            pass  # Not loaded, as intended.
        else:
            logger.warning(
                f"Actor {dit.name!r} was loaded, but LoRA tools read only its "
                'declaration. Start in an empty placement to skip the load: "placements": '
                '{"offline": {}}, "initial": "offline".'
            )
        return await asyncio.to_thread(self.write, dit)

    @abstractmethod
    def write(self, dit: DiT) -> Path:
        """Blocking: check the paths, then build what the files need and write them."""


@entry_registry.register("lora_export")
class LoraExport(LoraTool):
    """One LoRA variant of a training snapshot, or an EMA of one, as a Diffusers
    LoRA, or with `native` as `<output_dir>/<variant>.safetensors`, the file a
    lora variant's `path` loads. `dit` declares the variants it was trained with."""

    type: Literal["lora_export"] = "lora_export"
    checkpoint: Path
    """A `.pt` file, a snapshot directory, or a checkpoint root for its newest snapshot."""
    variant: str = "default"
    native: bool = False
    weight_name: WeightName = LORA_WEIGHT_NAME_SAFE
    """The Diffusers file in `output_dir`."""

    def validate_actors(self, actors: Mapping[str, Actor]) -> None:
        self.dit.resolve(actors).lora_source(self.variant)

    def write(self, dit: DiT) -> Path:
        return export(
            dit,
            self.checkpoint,
            self.output_dir,
            variant=self.variant,
            weight_name=self.weight_name,
            native=self.native,
        )


class ExternalLoraTool(LoraTool):
    """Reads a Diffusers-compatible LoRA through the official loader of `dit`'s class."""

    lora: str
    """A file, a directory or a Hub id."""
    weight_name: str | None = None
    """The weight file inside a directory or Hub repository."""


@entry_registry.register("lora_import")
class LoraImport(ExternalLoraTool):
    """`lora` as `<output_dir>/<name>.safetensors`, the file a lora variant's `path` loads."""

    type: Literal["lora_import"] = "lora_import"
    name: str = "lora"

    def write(self, dit: DiT) -> Path:
        return import_lora(
            dit,
            self.lora,
            self.output_dir,
            name=self.name,
            weight_name=self.weight_name,
        )


@entry_registry.register("lora_convert")
class LoraConvert(ExternalLoraTool):
    """`lora` normalized through the official loader, as a Diffusers LoRA."""

    type: Literal["lora_convert"] = "lora_convert"
    output_weight_name: WeightName = LORA_WEIGHT_NAME_SAFE

    def write(self, dit: DiT) -> Path:
        return convert(
            dit,
            self.lora,
            self.output_dir,
            input_weight_name=self.weight_name,
            output_weight_name=self.output_weight_name,
        )


@entry_registry.register("lora_fuse")
class LoraFuse(ExternalLoraTool):
    """`lora` fused into a fresh transformer of `dit`, saved with `save_pretrained`."""

    type: Literal["lora_fuse"] = "lora_fuse"
    scale: FiniteFloat = 1.0

    def write(self, dit: DiT) -> Path:
        return fuse(
            dit,
            self.lora,
            self.output_dir,
            scale=self.scale,
            weight_name=self.weight_name,
        )


if __name__ == "__main__":
    # A toy DiT's snapshot exports to a native file that reloads as a variant
    # and to a Diffusers file that imports to the same native file, converts
    # and fuses into the variant's forward; bad fields fail validation.
    from tempfile import TemporaryDirectory
    from typing import Any

    import torch
    from diffusers import ConfigMixin, ModelMixin
    from diffusers.configuration_utils import register_to_config
    from diffusers.loaders import PeftAdapterMixin, SD3LoraLoaderMixin
    from pydantic import ValidationError
    from rich import print
    from safetensors.torch import load_file
    from torch import Tensor, nn

    from flow_control.fc2 import Runtime, register_builtins
    from flow_control.fc2.checkpoints import single
    from flow_control.fc2.models import DenseDiT, EmaVariant, LoRAVariant, ModelLoader
    from flow_control.fc2.models.export.lora import register_diffusers_lora_loader
    from flow_control.fc2.runtime import Row

    register_builtins()

    class _ToolsTiny(ModelMixin, ConfigMixin, PeftAdapterMixin):
        @register_to_config
        def __init__(self, width: int = 6) -> None:
            super().__init__()
            self.proj = nn.Linear(width, 2 * width)
            self.out = nn.Linear(2 * width, width)

        def forward(self, x: Tensor) -> Tensor:
            return self.out(torch.tanh(self.proj(x)))

    register_diffusers_lora_loader("_ToolsTiny", SD3LoraLoaderMixin)

    class _ToolsDiT(DenseDiT):
        type: Literal["tools_tiny"] = "tools_tiny"

        def model_class(self) -> "type[Any]":  # `type` is a field in this body
            return _ToolsTiny

        def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
            with (
                torch.random.fork_rng(devices=[]),
                torch.device("meta" if meta else "cpu"),
            ):
                torch.manual_seed(0)
                return _ToolsTiny()

        def _layout(self, row: Row) -> tuple:
            return (id(row),)

        def _padding(self) -> Row:
            raise NotImplementedError

        def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
            raise NotImplementedError

    lora = LoRAVariant(rank=2, alpha=3, bias=True, target_modules=["proj", "out"])
    declared = {"default": lora, "ema": EmaVariant(decay=0.5)}
    actor = _ToolsDiT(
        loader=ModelLoader(pretrained_model_id="tiny", dtype=torch.float32),
        variants=declared,
    )

    def built(dit: _ToolsDiT) -> nn.Module:
        model = dit.build_model(dit.loader, meta=False).requires_grad_(False)
        dit.install_variants(model, meta=False)
        return model

    def run(entry: dict[str, Any], dit: _ToolsDiT = actor) -> Any:
        return Runtime.model_validate(
            {
                "device": "cpu",
                "actors": {"policy": dit},
                "placements": {"offline": {}},
                "initial": "offline",
                "entry": {"dit": "policy"} | entry,
            }
        ).run()

    trained = type(actor).model_validate(actor)
    model = built(trained)
    with torch.no_grad():
        for parameter in trained.checkpoint_weights().values():
            if parameter.is_floating_point():
                parameter.normal_()
    x = torch.randn(3, 6, generator=torch.Generator().manual_seed(1))

    def output(variant: str) -> Tensor:
        with torch.no_grad(), trained.use_variant(variant):
            return model(x)

    # Set TMPDIR to a local directory on the sidecar: /tmp counts against memory.
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        single.write(
            root / "run.pt",
            {
                "step": 1,
                "model": {
                    "parameters": trained.checkpoint_weights(),
                    "variants": trained.variant_config(),
                },
            },
        )
        snapshot = {"type": "lora_export", "checkpoint": str(root / "run.pt")}
        native = run(
            snapshot | {"variant": "ema", "native": True, "output_dir": str(root / "n")}
        )
        assert native == root / "n/ema.safetensors", native
        reloaded = actor.model_copy(
            update={
                "variants": {"default": lora.model_copy(update={"path": str(native)})}
            }
        )
        reloaded = type(reloaded).model_validate(reloaded.model_dump())
        with torch.no_grad(), reloaded.use_variant("default"):
            torch.testing.assert_close(built(reloaded)(x), output("ema"))
        diffusers = run(snapshot | {"variant": "ema", "output_dir": str(root / "d")})
        imported = run(
            {"type": "lora_import", "lora": str(root / "d"), "name": "ema"}
            | {"output_dir": str(root / "i")}
        )
        expected, got = load_file(native), load_file(imported)
        assert expected.keys() == got.keys()
        assert all(torch.equal(expected[key], got[key]) for key in expected)
        converted = run(
            {"type": "lora_convert", "lora": str(diffusers.parent)}
            | {"output_dir": str(root / "c"), "output_weight_name": "x.safetensors"}
        )
        expected, got = load_file(diffusers), load_file(converted)
        assert expected.keys() == got.keys()
        assert all(torch.equal(expected[key], got[key]) for key in expected)
        fused = run(
            {"type": "lora_fuse", "lora": str(root / "d")}
            | {"output_dir": str(root / "f")}
        )
        with torch.no_grad():
            torch.testing.assert_close(
                _ToolsTiny.from_pretrained(fused)(x), output("ema")
            )
        try:
            run(snapshot | {"output_dir": str(root / "d")})
        except FileExistsError:
            pass
        else:
            raise AssertionError("overwrote an export")
        for entry, error in (
            (snapshot | {"weight_name": "sub/x.safetensors"}, "must be a file name"),
            (snapshot | {"weight_name": "x.bin"}, "must end with '.safetensors'"),
            (snapshot | {"variant": "base"}, "not realized by LoRA slots"),
            (snapshot | {"variant": "missing"}, "Unknown model variant"),
            ({"type": "lora_fuse", "lora": "x", "scale": float("nan")}, "finite"),
        ):
            try:
                run(entry | {"output_dir": str(root / "never")})
            except ValidationError as raised:
                assert error in str(raised), raised
            else:
                raise AssertionError(f"accepted {entry}")
        assert not (root / "never").exists()
    print("[green]the LoRA entries export, import, convert and fuse a toy DiT[/green]")
