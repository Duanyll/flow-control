"""LongCat-Image-Edit: the reference latents follow the generated image in the sequence."""

from __future__ import annotations

from typing import ClassVar, Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ...loader import ModelLoader
from ..flux1.base import grid, image_ids
from .base import LongCatDiT


@actor_registry.register("longcat_edit")
class LongCatEditDiT(LongCatDiT):
    """The reference sits at rotary index 2 with the generated image's offset,
    the prompt length. The release reads one reference: rows with more need
    their own `img_ids`."""

    type: Literal["longcat_edit"] = "longcat_edit"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="meituan-longcat/LongCat-Image-Edit",
        subfolder="transformer",
    )
    condition_keys: ClassVar[frozenset[str]] = LongCatDiT.condition_keys | {
        "reference_latents",
        "reference_sizes",
    }

    def _layout(self, row: Row) -> tuple:
        sizes = tuple(tuple(size) for size in row["reference_sizes"])
        return *super()._layout(row), sizes

    def _padding(self) -> Row:
        return super()._padding() | {"reference_latents": (), "reference_sizes": ()}

    def _hidden_states(self, rows: list[Row], x: Tensor) -> Tensor:
        # The rows of a forward have equal reference sizes; collate per reference.
        references = [
            torch.cat(latents).to(x.dtype)
            for latents in zip(*(row["reference_latents"] for row in rows), strict=True)
        ]
        return torch.cat([x, *references], dim=1)

    def _image_ids(self, row: Row, device: torch.device) -> Tensor:
        sizes = row["reference_sizes"]
        if len(sizes) > 1:
            raise ValueError(
                f"LongCat-Image-Edit places one reference image, row "
                f"{row.get('key')!r} has {len(sizes)}. Set max_reference_images "
                "to 1 (the longcat_image_edit preset's default)."
            )
        length = row["prompt_embeds"].shape[1]
        ids = [super()._image_ids(row, device)]
        ids += [image_ids(grid(size), 2, (length, length), device) for size in sizes]
        return torch.cat(ids)


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from diffusers import LongCatImageTransformer2DModel
    from rich import print

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    cpu = torch.device("cpu")
    # A 2 x 3 token image and a 2 x 2 token reference after a prompt of 4 tokens.
    ids = LongCatEditDiT()._image_ids(
        Row(
            image_size=(32, 48),
            prompt_embeds=torch.zeros(1, 4, 4),
            reference_sizes=((32, 32),),
        ),
        cpu,
    )
    assert ids[:6, 0].eq(1).all() and ids[6:, 0].eq(2).all()
    assert ids[6:, 1:].tolist() == [[4, 4], [4, 5], [5, 4], [5, 5]]
    try:
        LongCatEditDiT()._image_ids(
            Row(image_size=(32, 48), reference_sizes=((32, 32), (16, 16))), cpu
        )
    except ValueError as error:
        assert "one reference image" in str(error)
    else:
        raise AssertionError("two references without img_ids were placed")

    class _Check(Entry):
        policy: ActorName[LongCatEditDiT] = Binding("policy", LongCatEditDiT)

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
            base = Row(
                image_size=(32, 48),
                sigma=0.7,
                noisy_latents=latents((32, 48)),
                prompt_embeds=torch.randn(1, 5, 24, generator=rng),
            )
            rows = [
                base
                | {
                    "reference_latents": (latents(small),),
                    "reference_sizes": (small,),
                },  # fmt: skip
                base
                | {
                    "sigma": 0.4,
                    "reference_latents": (latents(small),),
                    "reference_sizes": (small,),
                },  # fmt: skip
                base
                | {
                    "reference_latents": (latents(wide),),
                    "reference_sizes": (wide,),
                },  # fmt: skip
                base | {"reference_latents": (), "reference_sizes": ()},
            ]
            together = await asyncio.gather(*map(actor.velocity, rows))
            # Equal reference sizes share a forward.
            assert shapes == [(2, 10), (1, 10), (1, 6)], shapes
            for row, velocity in zip(rows, together, strict=True):
                alone = await actor.velocity(row)
                assert velocity.shape == row["noisy_latents"].shape
                torch.testing.assert_close(velocity, alone)
            # The reference is seen.
            assert not torch.allclose(together[0], together[3])

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            LongCatImageTransformer2DModel(
                in_channels=16,
                num_layers=1,
                num_single_layers=1,
                attention_head_dim=16,
                num_attention_heads=2,
                joint_attention_dim=24,
                pooled_projection_dim=24,
                axes_dims_rope=(4, 6, 6),
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        Runtime(
            actors={"policy": LongCatEditDiT(loader=loader, micro_batch_size=4)},
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=1,
        ).run()
    print("[green]longcat_edit: reference at index 2, dense batches ok[/green]")
