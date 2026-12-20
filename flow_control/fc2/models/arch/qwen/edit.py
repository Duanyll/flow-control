"""Qwen-Image-Edit: reference latents follow the generated image in the sequence."""

from __future__ import annotations

from typing import ClassVar, Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ...loader import ModelLoader
from .base import QwenImageDiT, Shape


@actor_registry.register("qwen_edit")
class QwenImageEditDiT(QwenImageDiT):
    """Each reference is an image of its own size at the next time index.
    Edit-2509 and later releases name their repository in `loader`."""

    type: Literal["qwen_edit"] = "qwen_edit"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Qwen/Qwen-Image-Edit", subfolder="transformer"
    )
    condition_keys: ClassVar[frozenset[str]] = QwenImageDiT.condition_keys | {
        "reference_latents",
        "reference_sizes",
    }

    def _layout(self, row: Row) -> tuple:
        sizes = tuple(tuple(size) for size in row["reference_sizes"])
        return *super()._layout(row), sizes

    def _padding(self) -> Row:
        return super()._padding() | {"reference_latents": (), "reference_sizes": ()}

    def _images(self, rows: list[Row], x: Tensor) -> tuple[Tensor, list[Shape]]:
        target, shapes = super()._images(rows, x)
        # The rows of a forward have equal reference sizes; collate per reference.
        references = [
            torch.cat(latents).to(x.dtype)
            for latents in zip(*(row["reference_latents"] for row in rows), strict=True)
        ]
        shapes += [(1, h // 16, w // 16) for h, w in rows[0]["reference_sizes"]]
        return torch.cat([target, *references], dim=1), shapes


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from diffusers import QwenImageTransformer2DModel
    from rich import print

    from flow_control.fc2.models.dit import DiT
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    class _Check(Entry):
        policy: ActorName[DiT] = Binding("policy", DiT)

        async def main(self) -> None:
            actor = self.policy.get()
            sizes: list[tuple[int, int]] = []
            actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: sizes.append(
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
            rows = [
                base | {"reference_latents": (first,), "reference_sizes": (small,)},
                base
                | {
                    "sigma": 0.4,
                    "reference_latents": (latents(small),),
                    "reference_sizes": (small,),
                },
                base
                | {
                    "reference_latents": (first, second),
                    "reference_sizes": (small, wide),
                },
                base
                | {
                    "reference_latents": (second, first),
                    "reference_sizes": (wide, small),
                },
            ]
            together = await asyncio.gather(*map(actor.velocity, rows))
            # One reference shares a forward; the order of two is a layout.
            assert sizes == [(2, 10), (1, 14), (1, 14)], sizes
            for row, velocity in zip(rows, together, strict=True):
                alone = await actor.velocity(row)
                assert velocity.shape == row["noisy_latents"].shape
                torch.testing.assert_close(velocity, alone)
            # References are seen, each at its own position.
            assert not torch.allclose(together[2], together[3])
            plain = await actor.velocity(
                base | {"reference_latents": (), "reference_sizes": ()}
            )
            assert not torch.allclose(plain, together[0])

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            QwenImageTransformer2DModel(
                in_channels=16,
                out_channels=4,
                num_layers=2,
                attention_head_dim=16,
                num_attention_heads=2,
                joint_attention_dim=24,
                axes_dims_rope=(4, 6, 6),
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        Runtime(
            actors={"policy": QwenImageEditDiT(loader=loader, micro_batch_size=4)},
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=1,
        ).run()
    print("[green]qwen_edit: references in order, dense batches ok[/green]")
