"""Qwen-Image-Layered: the generated frames, then the source image as the condition frame."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import collate
from ...loader import ModelLoader
from .base import PatchedQwenEmbedRope, QwenImageDiT, Shape


class PatchedQwenEmbedLayer3DRope(PatchedQwenEmbedRope):
    """diffusers' `QwenEmbedLayer3DRope`: the last image is the condition, at
    time index -1, and the text starts past the layer count too."""

    def _times(
        self, index: int, count: int, frames: int, device: torch.device
    ) -> Tensor:
        if index == count - 1:
            return torch.full((frames,), -1.0, device=device)
        return super()._times(index, count, frames, device)

    def _text_start(self, extent: int, count: int) -> int:
        return max(extent, count - 1)


@actor_registry.register("qwen_layered")
class QwenImageLayeredDiT(QwenImageDiT):
    """`noisy_latents` hold `num_layers + 1` frames of `image_size`: the whole
    image, then each layer. `image_latents` encode the source image."""

    type: Literal["qwen_layered"] = "qwen_layered"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Qwen/Qwen-Image-Layered", subfolder="transformer"
    )
    condition_keys: ClassVar[frozenset[str]] = QwenImageDiT.condition_keys | {
        "image_latents",
        "num_layers",
    }

    def rope(self, original: Any) -> nn.Module:
        return PatchedQwenEmbedLayer3DRope(
            original.theta, original.axes_dim, original.scale_rope
        )

    def _layout(self, row: Row) -> tuple:
        return *super()._layout(row), row["num_layers"]

    def _padding(self) -> Row:
        cfg = cast(Any, self.selected_model).config
        return super()._padding() | {
            "image_latents": self._zeros(cfg["in_channels"]),
            "num_layers": 0,
        }

    def _images(self, rows: list[Row], x: Tensor) -> tuple[Tensor, list[Shape]]:
        target, (frame,) = super()._images(rows, x)
        source = collate(rows, "image_latents", x.dtype)
        frames = rows[0]["num_layers"] + 1
        return torch.cat([target, source], dim=1), [frame] * (frames + 1)

    def _inputs(self, rows: list[Row], x: Tensor) -> dict[str, Any]:
        # The release's RGB flag, 0 as in its pipeline.
        flags = torch.zeros(len(rows), dtype=torch.long, device=x.device)
        return {"additional_t_cond": flags}


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from diffusers import QwenImageTransformer2DModel
    from diffusers.models.transformers.transformer_qwenimage import (
        QwenEmbedLayer3DRope,
    )
    from rich import print

    from flow_control.fc2.models.dit import DiT
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    # The tables equal diffusers', the condition frame and the layer count
    # included: 2 x 3 tokens leave the layer count above the spatial extent.
    for scale in (True, False):
        ours = PatchedQwenEmbedLayer3DRope(10000, [16, 56, 56], scale_rope=scale)
        theirs = QwenEmbedLayer3DRope(10000, [16, 56, 56], scale_rope=scale)
        for shapes, text in (([(1, 6, 9)] * 3, 4), ([(1, 2, 3)] * 6, 11)):
            got = ours([shapes], max_txt_seq_len=text, device=torch.device("cpu"))
            want = theirs([shapes], max_txt_seq_len=text, device=torch.device("cpu"))
            for a, b in zip(got, want, strict=True):
                assert torch.equal(a, b), (scale, shapes)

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

            def row(layers: int, sigma: float) -> Row:
                return Row(
                    image_size=(32, 48),
                    sigma=sigma,
                    num_layers=layers,
                    noisy_latents=torch.randn(1, 6 * (layers + 1), 16, generator=rng),
                    image_latents=torch.randn(1, 6, 16, generator=rng),
                    prompt_embeds=torch.randn(1, 5, 24, generator=rng),
                )

            rows = [row(2, 0.8), row(2, 0.5), row(4, 0.8)]
            together = await asyncio.gather(*map(actor.velocity, rows))
            assert sizes == [(2, 24), (1, 36)], sizes
            for row_, velocity in zip(rows, together, strict=True):
                alone = await actor.velocity(row_)
                assert velocity.shape == row_["noisy_latents"].shape
                torch.testing.assert_close(velocity, alone)
            # The source image is seen.
            other = rows[0] | {"image_latents": rows[1]["image_latents"]}
            assert not torch.allclose(await actor.velocity(other), together[0])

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
                use_additional_t_cond=True,
                use_layer3d_rope=True,
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        Runtime(
            actors={"policy": QwenImageLayeredDiT(loader=loader, micro_batch_size=3)},
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=1,
        ).run()
    print(
        "[green]qwen_layered: RoPE as diffusers', layer frames, dense batches ok[/green]"
    )
