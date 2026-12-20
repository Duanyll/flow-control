"""FLUX 3 Image Klein: per-mode blocks, then one joint stream over text, image and references."""

from __future__ import annotations

from functools import cache
from typing import Any, ClassVar, Literal, cast

import torch
from einops import rearrange
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry

from ..dit import DenseDiT, collate
from ..loader import ModelLoader

FLUX3_BASE = "black-forest-labs/flux-3-image-klein-base"
FLUX3_DISTILLED = "black-forest-labs/flux-3-image-klein"
IMAGE_ROPE_SCALE = 0.5
"""The image token grid is RoPE-encoded at half its coordinates (official `IMAGE_ROPE_SCALE`)."""


def image_ids(size: tuple[int, int], layer: int, device: torch.device) -> Tensor:
    """`(h*w, 4)` fp32 ids `(0, row/2, col/2, layer)` of one image's token grid
    (VAE stride 8, 2x2 packing). References sit at `layer = -(1+i)`."""
    h, w = size[0] // 16, size[1] // 16
    grid = torch.zeros(h, w, 4, device=device)
    grid[..., 1] = torch.arange(h, device=device)[:, None] * IMAGE_ROPE_SCALE
    grid[..., 2] = torch.arange(w, device=device) * IMAGE_ROPE_SCALE
    grid[..., 3] = layer
    return rearrange(grid, "h w c -> (h w) c")


def text_ids(length: int, device: torch.device) -> Tensor:
    """`(L, 4)` fp32 ids `(0, 0, 0, position)`; the padding tokens count too."""
    ids = torch.zeros(length, 4, device=device)
    ids[:, 3] = torch.arange(length, device=device)
    return ids


@cache
def _empty_safe_processor() -> type:
    """diffusers' processor, imported when a model is built."""
    from diffusers.models.transformers.transformer_flux3 import Flux3AttnProcessor

    class EmptySafeProcessor(Flux3AttnProcessor):
        """Rotating an empty sequence fails on a reshape; there is nothing to rotate."""

        def __call__(
            self,
            attn: Any,
            hidden_states: Tensor,
            attention_mask: Tensor | None = None,
            image_rotary_emb: tuple[Tensor, Tensor] | None = None,
        ) -> Tensor:
            if hidden_states.shape[1] == 0:
                image_rotary_emb = None
            return super().__call__(
                attn, hidden_states, attention_mask, image_rotary_emb
            )

    return EmptySafeProcessor


@actor_registry.register("flux3")
class Flux3DiT(DenseDiT):
    """The undistilled checkpoint, sampled with true CFG.

    References run in the transformer's own reference mode
    (`image_cond_hidden_states`), not in the noisy sequence. Position ids are
    shared by the rows of a forward, so its rows share `image_size`, the
    padded text length and the reference sizes; they may sit at different
    sigmas.
    """

    type: Literal["flux3"] = "flux3"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=FLUX3_BASE, subfolder="transformer"
    )
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {"prompt_embeds", "reference_latents", "reference_sizes"}
    )
    # Attention and MLP linears of the 15 per-mode and 28 joint blocks; the
    # embedders, modulation heads and output layer stay frozen.
    lora_target_modules: ClassVar[tuple[str, ...]] = (
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "ff.linear_in",
        "ff.linear_out",
    )
    flow_map: ClassVar[bool] = False
    """Whether the checkpoint of this tag embeds each step's target sigma."""

    def model_class(self) -> type[Any]:
        from diffusers import Flux3Transformer2DModel

        return Flux3Transformer2DModel

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        model = super().build_model(loader, meta)
        if bool(cast(Any, model).config["flow_map"]) != self.flow_map:
            kind = "a flow-map" if self.flow_map else "a CFG"
            raise ValueError(
                f"{self.type!r} expects {kind} checkpoint, but {loader.pretrained_model_id!r} "
                f"(the base or a full variant's loader) has flow_map={not self.flow_map}."
            )
        # A forward on a mesh runs the reference blocks even without references.
        for block in cast(Any, model).mode_blocks["image_cond"]:
            block.attn.set_processor(_empty_safe_processor()())
        return model

    def _layout(self, row: Row) -> tuple:
        sizes = tuple(tuple(size) for size in row.get("reference_sizes", ()))
        return tuple(row["image_size"]), row["prompt_embeds"].shape[1], sizes

    def _padding(self) -> Row:
        """One image token and one text token; on a mesh it visits every block."""
        cfg = cast(Any, self.selected_model).config

        def zeros(width: int) -> Tensor:
            return torch.zeros(
                (1, 1, width), device=self.device, dtype=self.loader.dtype
            )

        return Row(
            image_size=(16, 16),
            sigma=0.5,
            noisy_latents=zeros(cfg["in_channels"]),
            prompt_embeds=zeros(cfg["joint_attention_dim"]),
        )

    def _target(self, rows: list[Row], x: Tensor) -> Tensor | None:
        """The flow map's `target_timestep`; None for a CFG checkpoint."""
        return None

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        model = self.selected_model
        first, dtype, device = rows[0], x.dtype, x.device
        height, width = first["image_size"]
        img_ids = image_ids((height, width), 0, device)
        if len(img_ids) != x.shape[1]:
            raise ValueError(
                f"image_size {(height, width)} expects {len(img_ids)} packed latents, got {x.shape[1]}"
            )
        text = collate(rows, "prompt_embeds", dtype)
        sizes = first.get("reference_sizes", ())
        references: dict[str, Tensor] = {}
        if sizes:
            latents = [torch.cat(row["reference_latents"], dim=1) for row in rows]
            references = {
                "image_cond_hidden_states": torch.cat(latents).to(dtype),
                "image_cond_ids": torch.cat(
                    [image_ids(size, -(1 + i), device) for i, size in enumerate(sizes)]
                ),
            }
        elif self.mesh is not None:
            # Every rank of a mesh must reach the same FSDP units, and give
            # each trainable parameter a gradient, whether its rows have
            # references or not: run the reference blocks on an empty
            # sequence. The output is the same.
            channels = cast(Any, model).config["cond_in_channels"]
            references = {
                "image_cond_hidden_states": x.new_zeros(len(rows), 0, channels),
                "image_cond_ids": img_ids[:0],
            }
        return model(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=sigma.to(dtype),
            img_ids=img_ids,
            txt_ids=text_ids(text.shape[1], device),
            target_timestep=self._target(rows, x),
            return_dict=False,
            **references,
        )[0]


@actor_registry.register("flux3_distilled")
class Flux3DistilledDiT(Flux3DiT):
    """The 16-step flow map. It needs the sigma each step jumps to, which a
    grid sampler puts in the row as `sigma_next` for the duration of a step."""

    type: Literal["flux3_distilled"] = "flux3_distilled"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=FLUX3_DISTILLED, subfolder="transformer"
    )
    flow_map: ClassVar[bool] = True

    async def velocity(
        self, row: Row, *, variant: str = "default", grad: bool = False
    ) -> Tensor:
        if "sigma_next" not in row:
            raise ValueError(
                "flux3_distilled is a flow map and needs the target sigma of the step "
                "it is evaluated in (row['sigma_next'], set for each step of a grid "
                "sampler): sample it on a grid, not with a multistep solver such as "
                "dpm or unipc, and do not evaluate it at a training point."
            )
        return await super().velocity(row, variant=variant, grad=grad)

    def _padding(self) -> Row:
        return super()._padding() | {"sigma_next": 0.0}

    def _target(self, rows: list[Row], x: Tensor) -> Tensor:
        # Rows of a forward may sit at different steps: one target each, in
        # fp32 like sigma, then in the compute dtype.
        targets = [
            torch.as_tensor(row["sigma_next"], dtype=torch.float32, device=x.device)
            for row in rows
        ]
        return torch.stack([t.reshape(()) for t in targets]).to(x.dtype)


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from diffusers import Flux3Transformer2DModel
    from rich import print

    from flow_control.fc2.models.dit import DiT
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    ids = image_ids((64, 48), -2, torch.device("cpu"))
    # (t, h, w, l): the grid coordinates are halved, references sit at l = -(1+i).
    assert ids.shape == (4 * 3, 4) and ids[5].tolist() == [0.0, 0.5, 1.0, -2.0]
    assert text_ids(80, torch.device("cpu"))[79].tolist() == [0.0, 0.0, 0.0, 79.0]

    class _Check(Entry):
        policy: ActorName[DiT] = Binding("policy", DiT)

        async def main(self) -> None:
            actor = self.policy.get()
            sizes: list[tuple[int, int]] = []
            actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: sizes.append(
                    (len(kwargs["hidden_states"]), kwargs["target_timestep"] is None)
                ),
                with_kwargs=True,
            )
            rng = torch.Generator().manual_seed(0)

            def latents(size: tuple[int, int]) -> Tensor:
                return torch.randn(1, size[0] * size[1] // 256, 8, generator=rng)

            ref = (32, 16)
            base = Row(
                image_size=(32, 48),
                sigma=0.7,
                sigma_next=0.5,
                noisy_latents=latents((32, 48)),
                prompt_embeds=torch.randn(1, 5, 24, generator=rng),
            )
            with_ref = {"reference_latents": (latents(ref),), "reference_sizes": (ref,)}
            rows = [
                base,
                base | {"sigma": 0.4, "sigma_next": 0.2},
                base | with_ref,
                base | {"reference_latents": (), "reference_sizes": ()},
            ]
            together = await asyncio.gather(*map(actor.velocity, rows))
            # Rows at different steps share a forward; a reference is a layout.
            assert sizes == [(2, False), (1, False), (1, False)], sizes
            alone = [await actor.velocity(row) for row in rows]
            for row, velocity, single in zip(rows, together, alone, strict=True):
                assert velocity.shape == row["noisy_latents"].shape
                torch.testing.assert_close(velocity, single)
            # The target sigma and the reference are seen; no references is none.
            later = await actor.velocity(base | {"sigma_next": 0.1})
            assert not torch.allclose(later, alone[0])
            assert not torch.allclose(alone[2], alone[0])
            assert torch.equal(alone[3], alone[0])
            try:
                await actor.velocity(base.without("sigma_next"))
            except ValueError as error:
                assert "sigma_next" in str(error)
            else:
                raise AssertionError("a flow map outside a step must be refused")

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        for flow_map in (False, True):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                Flux3Transformer2DModel(
                    in_channels=8,
                    cond_in_channels=8,
                    num_layers=1,
                    num_single_layers=1,
                    attention_head_dim=16,
                    num_attention_heads=2,
                    joint_attention_dim=24,
                    axes_dims_rope=(4, 4, 4, 4),
                    flow_map=flow_map,
                ).save_pretrained(f"{directory}/{flow_map}")
        loader = ModelLoader(pretrained_model_id=f"{directory}/True", dtype="float32")
        # The tag decides which checkpoint kind it accepts.
        try:
            Flux3DiT(loader=loader).build_model(loader, meta=True)
        except ValueError as error:
            assert "flow_map=True" in str(error)
        else:
            raise AssertionError("flux3 must refuse a flow-map checkpoint")
        Runtime(
            actors={"policy": Flux3DistilledDiT(loader=loader, micro_batch_size=4)},
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=1,
        ).run()
    print("[green]flux3: ids, flow-map check, sigma_next, dense batches ok[/green]")
