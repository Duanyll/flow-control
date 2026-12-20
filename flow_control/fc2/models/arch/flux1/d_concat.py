"""FLUX.1 with a control image's latents beside each image token, as in
FLUX.1 Canny and Depth."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import collate
from ...loader import ModelLoader
from ...slots import Targets
from .base import Flux1DiT


@actor_registry.register("flux1_d_concat")
class Flux1DConcatDiT(Flux1DiT):
    """The model reads `input_dimension` channels per token: the noisy latents,
    then `control_latents`. `x_embedder` is widened to take them, the new
    input channels starting at zero, so FLUX.1-dev starts out ignoring the
    control and a Canny or Depth checkpoint loads unchanged."""

    type: Literal["flux1_d_concat"] = "flux1_d_concat"
    input_dimension: int = 128
    condition_keys: ClassVar[frozenset[str]] = Flux1DiT.condition_keys | {
        "control_latents"
    }
    lora_target_modules: ClassVar[Targets] = "all-linear"
    # The widened x_embedder must train whole: its new channels start at zero.
    lora_extra_trainable: ClassVar[tuple[str, ...]] = (
        "x_embedder",
        "norm_q",
        "norm_k",
        "norm_added_q",
        "norm_added_k",
    )

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        model = super().build_model(loader, meta)
        narrow = cast(Any, model).x_embedder
        wide = nn.Linear(
            self.input_dimension,
            narrow.out_features,
            bias=narrow.bias is not None,
            device=narrow.weight.device,
            dtype=loader.dtype,
        )
        with torch.no_grad():
            wide.weight.zero_()
            wide.weight[:, : narrow.in_features].copy_(narrow.weight)
            if narrow.bias is not None:
                wide.bias.copy_(narrow.bias)
        model.x_embedder = wide
        return model

    def _padding(self) -> Row:
        row = super()._padding()
        width = self.input_dimension - row["noisy_latents"].shape[2]
        return row | {"control_latents": self._zeros(1, 1, width)}

    def _hidden_states(self, rows: list[Row], x: Tensor) -> Tensor:
        return torch.cat([x, collate(rows, "control_latents", x.dtype)], dim=2)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from diffusers import FluxTransformer2DModel
    from rich import print

    # The skeleton has the widened layout and takes the real weights back
    # after to_empty; the real build keeps the old columns and zeroes the new.
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            FluxTransformer2DModel(
                in_channels=64,
                num_layers=1,
                num_single_layers=1,
                attention_head_dim=16,
                num_attention_heads=2,
                joint_attention_dim=16,
                pooled_projection_dim=8,
                axes_dims_rope=(4, 6, 6),
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        dit = Flux1DConcatDiT(loader=loader, input_dimension=160)
        plain = loader.build(FluxTransformer2DModel)
        real = dit.build_model(loader, meta=False)
        meta = dit.build_model(loader, meta=True)
        layout = {k: (v.shape, v.dtype) for k, v in real.state_dict().items()}
        assert {k: (v.shape, v.dtype) for k, v in meta.state_dict().items()} == layout
        assert layout["x_embedder.weight"] == ((32, 160), torch.float32)
        weight = real.get_parameter("x_embedder.weight")
        assert torch.equal(weight[:, :64], plain.get_parameter("x_embedder.weight"))
        assert weight[:, 64:].eq(0).all()
        meta.to_empty(device="cpu").load_state_dict(real.state_dict(), strict=True)
    print("[green]flux1_d_concat: widened x_embedder, skeleton layout ok[/green]")
