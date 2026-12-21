"""FLUX.2 velocity: 4-axis rotary ids, reference latents after the image."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal, cast

import torch
from einops import rearrange
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import DenseDiT, collate
from ...loader import ModelLoader
from ..flux import guidance

STRIDE = 16
"""Pixels per token side: the VAE's factor 8 and 2x2 packing."""


def text_ids(length: int, device: torch.device) -> Tensor:
    """`(0, 0, 0, l)` for each of `length` text positions, `[length, 4]`."""
    ids = torch.zeros(length, 4, dtype=torch.long, device=device)
    ids[:, 3] = torch.arange(length, device=device)
    return ids


def image_ids(size: tuple[int, int], time: int, device: torch.device) -> Tensor:
    """`(time, h, w, 0)` for each token of an image of `size` pixels, row-major."""
    h, w = size[0] // STRIDE, size[1] // STRIDE
    ids = torch.zeros(h, w, 4, dtype=torch.long, device=device)
    ids[..., 0] = time
    ids[..., 1] = torch.arange(h, device=device)[:, None]
    ids[..., 2] = torch.arange(w, device=device)
    return rearrange(ids, "h w c -> (h w) c")


@actor_registry.register("flux2")
class Flux2DiT(DenseDiT):
    """FLUX.2-dev, and the klein releases named in `loader`.

    Text, the generated image and each reference carry `(t, h, w, l)` rotary
    ids: the text along `l`, the image at time 0 and reference `i` (from 1) at
    time `i * time_scale`. References follow the image on the token axis. A row
    may bring its own `txt_ids` and `img_ids`, image and references together.
    """

    type: Literal["flux2"] = "flux2"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.2-dev", subfolder="transformer"
    )
    guidance: float = 4.0
    """Embedded guidance of a guidance-distilled model (FLUX.2-dev). A model
    without a guidance embedding (klein) ignores it."""
    time_scale: int = 10
    """Time id distance between consecutive references."""
    runtime_fields: ClassVar[frozenset[str]] = DenseDiT.runtime_fields | {
        "guidance",
        "time_scale",
    }
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {
            "guidance",
            "prompt_embeds",
            "reference_latents",
            "reference_sizes",
            "txt_ids",
            "img_ids",
        }
    )
    dynamic_dims: ClassVar[dict[str, dict[str, int]]] = {
        # The text is padded to a fixed length; image and reference tokens vary.
        "Flux2TransformerBlock": {"hidden_states": 1, "image_rotary_emb": 0},
        "Flux2SingleTransformerBlock": {"hidden_states": 1, "image_rotary_emb": 0},
    }

    def model_class(self) -> type[Any]:
        from diffusers import Flux2Transformer2DModel

        return Flux2Transformer2DModel

    def _layout(self, row: Row) -> tuple:
        # The ids of the first row serve the whole forward. Explicit ones must
        # be the same tensor, or splitting the batch would change positions.
        return (
            tuple(row["image_size"]),
            row["prompt_embeds"].shape,
            tuple(tuple(size) for size in row.get("reference_sizes", ())),
            id(row.get("img_ids")),
            id(row.get("txt_ids")),
        )

    def _padding(self) -> Row:
        """One image token and one text token visit every block."""
        cfg = cast(Any, self.selected_model).config

        def zeros(width: int) -> Tensor:
            return torch.zeros(
                (1, 1, width), device=self.device, dtype=self.loader.dtype
            )

        return Row(
            image_size=(STRIDE, STRIDE),
            sigma=0.5,
            noisy_latents=zeros(cfg["in_channels"]),
            prompt_embeds=zeros(cfg["joint_attention_dim"]),
        )

    def reference_ids(
        self, sizes: Sequence[tuple[int, int]], device: torch.device
    ) -> list[Tensor]:
        """The ids of each reference, at times `time_scale`, `2 * time_scale`, ..."""
        return [
            image_ids(size, (i + 1) * self.time_scale, device)
            for i, size in enumerate(sizes)
        ]

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        model = self.selected_model
        dtype = x.dtype
        first = rows[0]
        text = collate(rows, "prompt_embeds", dtype)
        sizes = first.get("reference_sizes", ())
        # The rows of a forward have equal reference sizes; collate per reference.
        references = [
            torch.cat(latents).to(dtype)
            for latents in zip(
                *(row.get("reference_latents", ()) for row in rows), strict=True
            )
        ]
        hidden = torch.cat([x, *references], dim=1)
        img_ids = first.get("img_ids")
        if img_ids is None:
            image = image_ids(first["image_size"], 0, x.device)
            img_ids = torch.cat([image, *self.reference_ids(sizes, x.device)])
        if img_ids.shape[-2] != hidden.shape[1]:
            raise ValueError(
                f"{img_ids.shape[-2]} image ids for {x.shape[1]} latents of "
                f"image_size {tuple(first['image_size'])} and "
                f"{hidden.shape[1] - x.shape[1]} of reference_sizes {tuple(sizes)}"
            )
        txt_ids = first.get("txt_ids")
        if txt_ids is None:
            txt_ids = text_ids(text.shape[1], x.device)
        output = model(
            hidden_states=hidden,
            timestep=sigma.to(dtype),
            guidance=guidance(
                rows, x, self.guidance, cast(Any, model).config["guidance_embeds"]
            ),
            encoder_hidden_states=text,
            txt_ids=txt_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]
        return output[:, : x.shape[1]]


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from diffusers import Flux2Transformer2DModel
    from rich import print

    from flow_control.fc2.models.sampling import Sampling
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    # The klein layout of a 2 x 3 image and a 3 x 2 reference.
    ids = torch.cat([image_ids((32, 48), 0, torch.device("cpu")), image_ids((48, 32), 10, torch.device("cpu"))])  # fmt: skip
    assert ids[:6, 1:3].tolist() == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
    assert ids[6:, 0].eq(10).all() and ids[:6, 0].eq(0).all() and ids[:, 3].eq(0).all()
    assert text_ids(3, torch.device("cpu")).tolist() == [[0, 0, 0, i] for i in range(3)]

    class _Check(Entry):
        policy: ActorName[Flux2DiT] = Binding("policy", Flux2DiT)

        async def main(self) -> None:
            actor = self.policy.get()
            shapes: list[tuple[int, int]] = []
            actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: shapes.append(
                    tuple(kwargs["hidden_states"].shape[:2])
                ),
                with_kwargs=True,
            )
            rng = torch.Generator().manual_seed(0)

            def latents(size: tuple[int, int]) -> Tensor:
                return torch.randn(1, size[0] * size[1] // 256, 16, generator=rng)

            small, wide = (32, 32), (16, 64)
            first, second = latents(small), latents(wide)
            base = Row(
                image_size=(32, 48),
                sigma=0.7,
                noisy_latents=latents((32, 48)),
                prompt_embeds=torch.randn(1, 5, 24, generator=rng),
            )
            two = {"reference_latents": (first, second), "reference_sizes": (small, wide)}  # fmt: skip
            rows = [
                base | {"reference_latents": (first,), "reference_sizes": (small,)},
                base
                | {
                    "sigma": 0.4,
                    "reference_latents": (latents(small),),
                    "reference_sizes": (small,),
                },
                base | two,
                base
                | {
                    "reference_latents": (second, first),
                    "reference_sizes": (wide, small),
                },
                base,
            ]
            together = await asyncio.gather(*map(actor.velocity, rows))
            # One reference shares a forward; the order of two is a layout.
            assert shapes == [(2, 10), (1, 14), (1, 14), (1, 6)], shapes
            for row, velocity in zip(rows, together, strict=True):
                alone = await actor.velocity(row)
                assert velocity.shape == row["noisy_latents"].shape
                torch.testing.assert_close(velocity, alone)
            # References are seen, each at its own time.
            assert not torch.allclose(together[2], together[3])
            assert not torch.allclose(together[4], together[0])
            # Explicit ids equal to the derived ones give the same velocity;
            # other ids, even of one shape, never share a forward with them.
            device = torch.device("cpu")
            img = torch.cat([image_ids((32, 48), 0, device), *actor.reference_ids((small, wide), device)])  # fmt: skip
            explicit = base | two | {"img_ids": img[None], "txt_ids": text_ids(5, device)[None]}  # fmt: skip
            torch.testing.assert_close(await actor.velocity(explicit), together[2])
            moved = explicit | {"img_ids": (img + 1)[None]}
            shapes.clear()
            pair = await asyncio.gather(actor.velocity(explicit), actor.velocity(moved))
            assert shapes == [(1, 14), (1, 14)], shapes
            assert not torch.allclose(*pair)

            # Project as for an RPC. Distinct overrides and an omitted value
            # share a forward, then the next row still gets the actor default.
            sampling = Sampling(dit=self.policy)
            seen: list[Tensor] = []
            actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: seen.append(kwargs["guidance"]),
                with_kwargs=True,
            )
            mixed = [base, *(base | {"guidance": g} for g in (0, 1.5, 3))]
            projected = [sampling.project(row)[0] for row in mixed]
            batch = await asyncio.gather(*map(actor.velocity, projected))
            torch.testing.assert_close(await actor.velocity(base), batch[0])
            assert [g.tolist() for g in seen] == [
                [actor.guidance, 0, 1.5, 3],
                [actor.guidance],
            ]
            assert not torch.allclose(batch[0], batch[1])

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Flux2Transformer2DModel(
                in_channels=16,
                num_layers=2,
                num_single_layers=2,
                attention_head_dim=16,
                num_attention_heads=2,
                joint_attention_dim=24,
                timestep_guidance_channels=32,
                axes_dims_rope=(4, 4, 4, 4),
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        Runtime(
            actors={"policy": Flux2DiT(loader=loader, micro_batch_size=4)},
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=1,
        ).run()
    print(
        "[green]flux2: ids, references in order, explicit ids, dense batches ok[/green]"
    )
