"""Portable LoRA files: export a trained variant, import, convert and fuse others.

Everything runs offline in one process on CPU, without a runtime. A function
builds what it needs from a DiT declaration with the actor's own `build_model`
and `install_variants`: a meta skeleton to read a snapshot's slots into and to
host the PEFT copy of a Diffusers export, a real transformer for the official
Diffusers loaders. The declaration passed in is not modified.

The native file is what `LoRAVariant.path` loads: `<linear path>.{A.weight,
B.weight,B.bias}` with `rank` and `alpha` metadata, as FC1 wrote it. Diffusers
and PEFT read the other format, through the official loader mixin registered
for the transformer class.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed.checkpoint as dcp
from diffusers.loaders import (
    Flux2LoraLoaderMixin,
    FluxLoraLoaderMixin,
    Krea2LoraLoaderMixin,
    QwenImageLoraLoaderMixin,
    SD3LoraLoaderMixin,
    ZImageLoraLoaderMixin,
)
from diffusers.loaders.lora_base import (
    LORA_ADAPTER_METADATA_KEY,
    LORA_WEIGHT_NAME_SAFE,
    LoraBaseMixin,
    _fetch_state_dict,
)
from peft import LoraConfig
from peft.tuners.lora.layer import LoraLayer
from peft.utils import get_peft_model_state_dict
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from flow_control.fc2.checkpoints import manifest, single
from flow_control.utils.logging import get_logger

from ..dit import DiT
from ..slots import LoRASlot, LoRAVariant, cloned_modules, lora_slots

logger = get_logger(__name__)

type ExternalLora = tuple[dict[str, Tensor], dict[str, Any] | None]
"""A Diffusers-compatible LoRA as read: its tensors and Diffusers' adapter metadata."""

DIFFUSERS_LORA_LOADERS: dict[str, type[LoraBaseMixin]] = {}
"""Transformer class name to the official pipeline mixin that converts its LoRAs."""


def register_diffusers_lora_loader(
    transformer_class_name: str, loader_mixin: type[LoraBaseMixin]
) -> None:
    """Read LoRAs of another transformer class through its official converter."""
    existing = DIFFUSERS_LORA_LOADERS.get(transformer_class_name)
    if existing is not None and existing is not loader_mixin:
        raise ValueError(
            f"A Diffusers LoRA loader is already registered for "
            f"{transformer_class_name}: {existing.__name__}"
        )
    DIFFUSERS_LORA_LOADERS[transformer_class_name] = loader_mixin


for _class_name, _loader_mixin in (
    ("FluxTransformer2DModel", FluxLoraLoaderMixin),
    ("Flux2Transformer2DModel", Flux2LoraLoaderMixin),
    ("Krea2Transformer2DModel", Krea2LoraLoaderMixin),
    ("QwenImageTransformer2DModel", QwenImageLoraLoaderMixin),
    ("SD3Transformer2DModel", SD3LoraLoaderMixin),
    ("ZImageTransformer2DModel", ZImageLoraLoaderMixin),
):
    register_diffusers_lora_loader(_class_name, _loader_mixin)


# ------------------------- checks before any model loads ------------------------ #


def new_output(path: Path | str) -> Path:
    output = Path(path)
    if output.exists():
        raise FileExistsError(
            f"Output path already exists: {output}. Choose a new path to avoid "
            "mixing or overwriting model files."
        )
    return output


def check_weight_name(weight_name: str) -> None:
    if not weight_name or Path(weight_name).name != weight_name:
        raise ValueError(
            f"Output weight_name must be a file name, got {weight_name!r}."
        )
    if not weight_name.endswith(".safetensors"):
        raise ValueError(
            "Diffusers LoRA output uses safetensors; output weight_name must end "
            f"with '.safetensors', got {weight_name!r}."
        )


def check_scale(scale: float) -> None:
    if not math.isfinite(scale):
        raise ValueError(f"LoRA fuse scale must be finite, got {scale}.")


def snapshot(path: Path | str) -> Path:
    """A training snapshot: a `.pt` file, a committed DCP snapshot directory, or
    the newest committed snapshot of a checkpoint root (its final one, if any)."""
    path = Path(path)
    if path.suffix == ".pt":
        if not path.is_file():
            raise FileNotFoundError(f"No checkpoint file {path}")
        return path
    if (path / ".metadata").is_file():
        return path
    found = manifest.snapshots(path)
    if not found:
        raise FileNotFoundError(
            f"Not an FC2 checkpoint: {path} (no .pt file, committed snapshot "
            "directory or checkpoint root with one)"
        )
    logger.info("Reading the newest snapshot of %s: %s", path, found[-1].directory)
    return found[-1].directory


# --------------------------------- trained slots -------------------------------- #


def trained_slots(
    dit: DiT, checkpoint: Path, variant: str
) -> tuple[LoRAVariant, dict[str, LoRASlot]]:
    """`variant`'s slots on a meta skeleton of `dit`, holding the tensors of the
    snapshot `checkpoint` as stored, and the LoRA declaration that shapes them."""
    dit = type(dit).model_validate(dit)  # a private instance to install into
    model = dit.build_model(dit.loader, meta=True)
    dit.install_variants(model, meta=True)
    name = dit.resolve(variant)
    source, lora = dit.lora_source(name)
    clones = cloned_modules(model, name)
    if clones:
        raise ValueError(
            f"Variant {name!r} clones whole modules (extra_trainable) {clones[:5]}; "
            "a LoRA file cannot represent them."
        )
    slots = lora_slots(model, name)
    keys = [
        f"{path}.lora.{name}.{key}"
        for path, slot in slots.items()
        for key in slot.state_dict()
    ]
    tensors, variants = _stored(checkpoint, keys, name)
    recorded = variants.get(source)
    if (
        recorded is None
        or LoRAVariant.model_validate(recorded).metadata() != lora.metadata()
    ):
        raise ValueError(
            f"{checkpoint} was not trained with the LoRA {source!r} declared here "
            f"({lora.metadata()}); it declares {recorded}."
        )
    for path, slot in slots.items():
        slot.load_state_dict(
            {key: tensors[f"{path}.lora.{name}.{key}"] for key in slot.state_dict()},
            assign=True,
        )
    logger.info("Read variant %r from %s", name, checkpoint)
    return lora, slots


def _stored(
    checkpoint: Path, keys: list[str], name: str
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """The model tensors `keys` of a snapshot in their stored dtype, and the
    variants it was trained with."""

    def require(present: Collection[str]) -> None:
        missing = [key for key in keys if key not in present]
        if missing:
            raise ValueError(
                f"{checkpoint} lacks {len(missing)} tensors of variant {name!r}, "
                f"e.g. {missing[:3]}."
            )

    if checkpoint.suffix == ".pt":
        state = single.read(checkpoint)["model"]
        require(state["parameters"])
        tensors = {key: state["parameters"][key] for key in keys}
        return tensors, state["variants"]["variants"]
    # `LearnableMixin.state_dict` keeps the model's tensors under "parameters".
    reader = dcp.FileSystemReader(checkpoint)
    stored = reader.read_metadata().state_dict_metadata
    prefix = "parameters."
    require({key.removeprefix(prefix) for key in stored if key.startswith(prefix)})
    tensors = {}
    for key in keys:
        meta = cast(TensorStorageMetadata, stored[prefix + key])
        tensors[key] = torch.empty(meta.size, dtype=meta.properties.dtype)
    dcp.load({"parameters": tensors}, storage_reader=reader, no_dist=True)
    return tensors, manifest.header(checkpoint)["variants"]["variants"]


def export(
    dit: DiT,
    checkpoint: Path | str,
    output_dir: Path | str,
    *,
    variant: str = "default",
    weight_name: str = LORA_WEIGHT_NAME_SAFE,
    native: bool = False,
) -> Path:
    """One LoRA variant of a training snapshot, or an EMA of one, as a Diffusers
    LoRA in `output_dir`, or with `native` as `<output_dir>/<variant>.safetensors`
    for a lora variant's `path`. Returns the file written."""
    output = new_output(output_dir)
    check_weight_name(weight_name)
    lora, slots = trained_slots(dit, snapshot(checkpoint), variant)
    if native:
        output.mkdir(parents=True)
        path = output / f"{variant}.safetensors"
        lora.save(slots, path)
        logger.info("Saved native LoRA to %s", path)
        return path
    return save_diffusers(peft_host(dit, lora, slots), output, weight_name=weight_name)


def peft_host(dit: DiT, lora: LoRAVariant, slots: Mapping[str, LoRASlot]) -> Any:
    """A meta skeleton of `dit` whose PEFT adapter "default" holds the slots' tensors."""
    host: Any = dit.build_model(dit.loader, meta=True)
    host.add_adapter(
        LoraConfig(
            r=lora.rank,
            # PEFT annotates an int, but any real alpha works: scaling = alpha / r.
            lora_alpha=lora.scaling * lora.rank,  # ty: ignore[invalid-argument-type]
            target_modules=sorted(slots),
            lora_bias=lora.bias,
        )
    )
    for path, slot in slots.items():
        layer = cast(LoraLayer, host.get_submodule(path))
        layer.lora_A["default"].load_state_dict(slot.A.state_dict(), assign=True)
        layer.lora_B["default"].load_state_dict(slot.B.state_dict(), assign=True)
    return host


# ------------------------------ Diffusers LoRA files ----------------------------- #


def _json_default(value: Any) -> Any:
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, Tensor):
        if value.numel() == 1:
            return value.item()
        raise TypeError(
            f"Only scalar tensors can be encoded in LoRA metadata, got {value.shape}."
        )
    return str(value)


def save_diffusers(
    host: Any,
    output: Path,
    *,
    weight_name: str = LORA_WEIGHT_NAME_SAFE,
    adapter_name: str = "default",
) -> Path:
    """Write a PEFT adapter of `host` as `<output>/<weight_name>`, with its PEFT
    config as Diffusers' adapter metadata. `output` must not exist."""
    peft_config = getattr(host, "peft_config", {})
    if adapter_name not in peft_config:
        raise ValueError(f"Adapter {adapter_name!r} is not loaded in the transformer.")
    state_dict = get_peft_model_state_dict(host, adapter_name=adapter_name)
    if not state_dict:
        raise RuntimeError(f"Adapter {adapter_name!r} has no LoRA tensors to save.")
    packed_metadata = LoraBaseMixin.pack_weights(
        peft_config[adapter_name].to_dict(), "transformer"
    )
    output.mkdir(parents=True)
    path = output / weight_name
    save_file(
        LoraBaseMixin.pack_weights(state_dict, "transformer"),
        path,
        metadata={
            "format": "pt",
            LORA_ADAPTER_METADATA_KEY: json.dumps(
                packed_metadata, indent=2, sort_keys=True, default=_json_default
            ),
        },
    )
    logger.info("Saved Diffusers LoRA to %s", path)
    return path


def read_external(lora_path: Path | str, weight_name: str | None) -> ExternalLora:
    """A Diffusers-compatible LoRA file or directory, before any model loads.
    DoRA scales, which Diffusers would drop, are refused."""
    state, metadata = _fetch_state_dict(
        pretrained_model_name_or_path_or_dict=str(lora_path),
        weight_name=weight_name,
        use_safetensors=True,
        local_files_only=None,
        cache_dir=None,
        force_download=False,
        proxies=None,
        token=None,
        revision=None,
        subfolder=None,
        user_agent={"file_type": "attn_procs_weights", "framework": "pytorch"},
        allow_pickle=False,
    )
    dora_keys = sorted(key for key in state if "dora_scale" in key)
    if dora_keys:
        raise ValueError(
            "Diffusers would discard unsupported DoRA scale tensors; refusing a "
            f"lossy conversion: {dora_keys}"
        )
    return state, metadata


def load_external(
    host: Any, lora: ExternalLora, *, adapter_name: str = "default"
) -> None:
    """Install `lora` as the PEFT adapter `adapter_name` of `host` through the
    official converter of its class. Every converted tensor must load."""
    model_name = type(host).__name__
    loader_mixin = DIFFUSERS_LORA_LOADERS.get(model_name)
    if loader_mixin is None:
        raise TypeError(
            f"No Diffusers pipeline LoRA converter is registered for {model_name}. "
            "Call register_diffusers_lora_loader() before using external LoRA formats."
        )
    loader_api = cast(Any, loader_mixin)
    raw_state, metadata = lora
    if loader_mixin is FluxLoraLoaderMixin:
        state_dict, network_alphas, _ = loader_api.lora_state_dict(
            raw_state, return_alphas=True, return_lora_metadata=True
        )
    else:
        state_dict, _ = loader_api.lora_state_dict(raw_state, return_lora_metadata=True)
        network_alphas = None

    unsupported = [key for key in state_dict if not key.startswith("transformer.")]
    non_lora = [key for key in state_dict if "lora" not in key]
    if unsupported or non_lora:
        raise ValueError(
            "This converter handles transformer LoRA tensors only; the official "
            "Diffusers conversion produced unsupported keys: "
            f"{sorted(set(unsupported + non_lora))}"
        )

    options: dict[str, Any] = {}
    if loader_mixin is FluxLoraLoaderMixin:
        options["network_alphas"] = network_alphas
    loader_api.load_lora_into_transformer(
        state_dict=state_dict,
        transformer=host,
        adapter_name=adapter_name,
        metadata=metadata,
        low_cpu_mem_usage=True,
        **options,
    )
    if adapter_name not in getattr(host, "peft_config", {}):
        raise RuntimeError("Diffusers found no transformer LoRA weights to load.")
    loaded = LoraBaseMixin.pack_weights(
        get_peft_model_state_dict(host, adapter_name=adapter_name), "transformer"
    )
    missing = sorted(set(state_dict) - set(loaded))
    unexpected = sorted(set(loaded) - set(state_dict))
    shape_mismatches = {
        key: (tuple(state_dict[key].shape), tuple(loaded[key].shape))
        for key in set(state_dict) & set(loaded)
        if state_dict[key].shape != loaded[key].shape
    }
    if missing or unexpected or shape_mismatches:
        raise ValueError(
            "Diffusers did not materialize every converted LoRA tensor; refusing "
            "a partial conversion. "
            f"not loaded: {missing}, not in input: {unexpected}, "
            f"shape mismatches: {shape_mismatches}"
        )


def save_native(host: Any, path: Path, *, adapter_name: str = "default") -> None:
    """Write a PEFT adapter of `host` as a native file. It has one rank and alpha."""
    layers = {
        name: cast(LoraLayer, module)
        for name, module in host.named_modules()
        if isinstance(module, LoraLayer) and adapter_name in module.lora_A
    }
    shapes = {
        (layer.r[adapter_name], layer.scaling[adapter_name])
        for layer in layers.values()
    }
    if len(shapes) != 1:
        raise ValueError(
            f"A native LoRA file has one rank and alpha; the adapter has {sorted(shapes)}."
        )
    ((rank, scaling),) = shapes
    slots = {
        name: nn.ModuleDict(
            {"A": layer.lora_A[adapter_name], "B": layer.lora_B[adapter_name]}
        )
        for name, layer in layers.items()
    }
    LoRAVariant(rank=rank, alpha=scaling * rank).save(slots, path)
    logger.info("Saved native LoRA to %s", path)


# ------------------------------- external LoRAs -------------------------------- #


def _host(dit: DiT) -> Any:
    """A fresh frozen transformer of `dit` on CPU, without variants."""
    return dit.build_model(dit.loader, meta=False).requires_grad_(False)


def import_lora(
    dit: DiT,
    lora_path: Path | str,
    output_dir: Path | str,
    *,
    name: str = "lora",
    weight_name: str | None = None,
) -> Path:
    """A Diffusers-compatible LoRA as `<output_dir>/<name>.safetensors`, the
    native file a lora variant's `path` loads. Returns the file."""
    output = new_output(output_dir)
    lora = read_external(lora_path, weight_name)
    host = _host(dit)
    load_external(host, lora)
    output.mkdir(parents=True)
    path = output / f"{name}.safetensors"
    save_native(host, path)
    return path


def convert(
    dit: DiT,
    lora_path: Path | str,
    output_dir: Path | str,
    *,
    input_weight_name: str | None = None,
    output_weight_name: str = LORA_WEIGHT_NAME_SAFE,
) -> Path:
    """Normalize a Diffusers-compatible LoRA through its official loader."""
    output = new_output(output_dir)
    check_weight_name(output_weight_name)
    lora = read_external(lora_path, input_weight_name)
    host = _host(dit)
    load_external(host, lora)
    return save_diffusers(host, output, weight_name=output_weight_name)


def fuse(
    dit: DiT,
    lora_path: Path | str,
    output_dir: Path | str,
    *,
    scale: float = 1.0,
    weight_name: str | None = None,
) -> Path:
    """Fuse a Diffusers-compatible LoRA into a fresh transformer of `dit` and
    save it with `save_pretrained` in `output_dir`."""
    output = new_output(output_dir)
    check_scale(scale)
    lora = read_external(lora_path, weight_name)
    host = _host(dit)
    load_external(host, lora)
    host.fuse_lora(lora_scale=scale, safe_fusing=True, adapter_names=["default"])
    host.unload_lora()
    host.save_pretrained(output, safe_serialization=True)
    logger.info("Saved fused Diffusers transformer to %s", output)
    return output


if __name__ == "__main__":
    # A toy DiT with LoRA, EMA, clone and full variants: its snapshot exports
    # to a native file that reloads as a variant's `path` and to a Diffusers
    # file that the official loader reproduces; clones and copies are refused.
    from tempfile import TemporaryDirectory
    from typing import ClassVar, Literal

    from diffusers import ConfigMixin, ModelMixin
    from diffusers.configuration_utils import register_to_config
    from diffusers.loaders import PeftAdapterMixin
    from rich import print

    from flow_control.fc2.models import dit as package
    from flow_control.fc2.models.loader import ModelLoader
    from flow_control.fc2.models.variants import EmaVariant, FullVariant
    from flow_control.fc2.runtime import Row

    class _Tiny(ModelMixin, ConfigMixin, PeftAdapterMixin):
        @register_to_config
        def __init__(self, width: int = 6) -> None:
            super().__init__()
            self.proj = nn.Linear(width, 2 * width)
            self.norm = nn.LayerNorm(2 * width)
            self.out = nn.Linear(2 * width, width)

        def forward(self, x: Tensor) -> Tensor:
            return self.out(self.norm(torch.tanh(self.proj(x))))

    register_diffusers_lora_loader("_Tiny", SD3LoraLoaderMixin)

    class _TinyDiT(package.DenseDiT):
        type: Literal["tiny"] = "tiny"
        lora_target_modules: ClassVar[tuple[str, ...]] = ("proj", "out")

        def model_class(self) -> type[Any]:
            return _Tiny

        def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
            with (
                torch.random.fork_rng(devices=[]),
                torch.device("meta" if meta else "cpu"),
            ):
                torch.manual_seed(0)
                return _Tiny()

        def _layout(self, row: Row) -> tuple:
            return (id(row),)

        def _padding(self) -> Row:
            raise NotImplementedError

        def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
            raise NotImplementedError

    loader = ModelLoader(pretrained_model_id="tiny", dtype=torch.float32)

    def built(variants: dict[str, Any]) -> tuple[_TinyDiT, nn.Module]:
        actor = _TinyDiT(loader=loader, variants=variants)
        model = actor.build_model(loader, meta=False).requires_grad_(False)
        actor.install_variants(model, meta=False)
        return actor, model

    def output(actor: _TinyDiT, model: nn.Module, variant: str, x: Tensor) -> Tensor:
        with torch.no_grad(), actor.use_variant(variant):
            return model(x)

    lora = LoRAVariant(rank=2, alpha=3, bias=True, init="gaussian")
    declared = {
        "default": lora,
        "ema": EmaVariant(decay=0.5),
        "clone": LoRAVariant(rank=2, extra_trainable=["norm"]),
        "copy": FullVariant(),
    }
    trained, model = built(declared)
    with torch.no_grad():
        for parameter in trained.checkpoint_weights().values():
            if parameter.is_floating_point():
                parameter.normal_()
    x = torch.randn(3, 6, generator=torch.Generator().manual_seed(1))
    # A weight file mapped from the shared filesystem stays open; set TMPDIR
    # to a local directory on the sidecar, where /tmp counts against memory.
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
        for name in ("default", "ema"):
            path = export(
                trained, root / "run.pt", root / name, variant=name, native=True
            )
            reloaded = lora.model_copy(update={"path": str(path)})
            actor, copy = built({"default": reloaded})
            torch.testing.assert_close(
                output(actor, copy, "default", x), output(trained, model, name, x)
            )
        path = export(trained, root / "run.pt", root / "diffusers")
        host = _host(trained)
        load_external(host, read_external(path.parent, None))
        torch.testing.assert_close(host(x), output(trained, model, "default", x))
        for name, error in (("clone", "clones whole modules"), ("copy", "LoRA slots")):
            try:
                export(trained, root / "run.pt", root / name, variant=name)
            except ValueError as raised:
                assert error in str(raised), raised
            else:
                raise AssertionError(f"exported {name!r}")
        try:
            export(trained, root / "run.pt", root / "diffusers")
        except FileExistsError:
            pass
        else:
            raise AssertionError("overwrote an export")
    print("[green]native and Diffusers exports reproduce the variants[/green]")
