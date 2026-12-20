"""Z-Image: a single-stream DiT that takes each sample as its own latent and caption."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from einops import rearrange
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ..dit import DenseDiT, collate
from ..loader import ModelLoader


@actor_registry.register("zimage")
class ZImageDiT(DenseDiT):
    """The model reads a list of `[C, 1, H, W]` latents and a list of captions,
    with time running from 0 at the noise to 1 at the image, and predicts the
    negated velocity. Z-Image-Turbo names its repository in `loader`."""

    type: Literal["zimage"] = "zimage"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Tongyi-MAI/Z-Image", subfolder="transformer"
    )
    condition_keys: ClassVar[frozenset[str]] = frozenset({"prompt_embeds"})

    def model_class(self) -> type[Any]:
        from diffusers import ZImageTransformer2DModel

        return ZImageTransformer2DModel

    def _layout(self, row: Row) -> tuple:
        return tuple(row["image_size"]), row["prompt_embeds"].shape[1]

    def _padding(self) -> Row:
        """One image token and one text token visit every block."""
        cfg = cast(Any, self.selected_model).config

        def zeros(width: int) -> Tensor:
            return torch.zeros(
                (1, 1, width), device=self.device, dtype=self.loader.dtype
            )

        return Row(
            image_size=(16, 16),
            sigma=0.5,
            noisy_latents=zeros(cfg["in_channels"] * 4),
            prompt_embeds=zeros(cfg["cap_feat_dim"]),
        )

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        # Packed tokens hold 2 x 2 patches of the VAE's stride-8 latents.
        height = rows[0]["image_size"][0] // 16
        latents = rearrange(
            x, "b (h w) (c ph pw) -> b c 1 (h ph) (w pw)", h=height, ph=2, pw=2
        )
        text = collate(rows, "prompt_embeds", x.dtype)
        outputs = self.selected_model(
            x=list(latents.unbind()),
            t=1 - sigma.to(x.dtype),
            cap_feats=list(text.unbind()),
            return_dict=False,
        )[0]
        return -rearrange(
            torch.stack(outputs), "b c 1 (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2
        )


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from diffusers import ZImageTransformer2DModel
    from rich import print

    from flow_control.fc2.models.latents import pack, unpack
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    class _Check(Entry):
        policy: ActorName[ZImageDiT] = Binding("policy", ZImageDiT)

        async def main(self) -> tuple[Row, Tensor]:
            actor = self.policy.get()
            batches: list[int] = []
            actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: batches.append(len(kwargs["x"])),
                with_kwargs=True,
            )
            rng = torch.Generator().manual_seed(0)

            def row(size: tuple[int, int], text: int, sigma: float) -> Row:
                tokens = size[0] * size[1] // 256
                return Row(
                    image_size=size,
                    sigma=sigma,
                    noisy_latents=torch.randn(1, tokens, 16, generator=rng),
                    prompt_embeds=torch.randn(1, text, 24, generator=rng),
                )

            rows = [row((32, 48), 5, 0.9), row((32, 48), 5, 0.3), row((32, 48), 9, 0.6)]
            rows.append(row((48, 32), 5, 0.6))
            together = await asyncio.gather(*map(actor.velocity, rows))
            assert batches == [2, 1, 1], batches
            for each, velocity in zip(rows, together, strict=True):
                alone = await actor.velocity(each)
                assert velocity.shape == each["noisy_latents"].shape
                torch.testing.assert_close(velocity, alone)
            return rows[0], together[0]

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            ZImageTransformer2DModel(
                in_channels=4,
                dim=32,
                n_layers=2,
                n_refiner_layers=1,
                n_heads=2,
                n_kv_heads=2,
                cap_feat_dim=24,
                axes_dims=[4, 6, 6],
                axes_lens=[128, 32, 32],
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        first, velocity = Runtime(
            actors={"policy": ZImageDiT(loader=loader, micro_batch_size=4)},
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=1,
        ).run()
        # The native call: one [C, 1, H, W] latent per sample, time 1 - sigma,
        # the negated prediction.
        native = ZImageTransformer2DModel.from_pretrained(directory)(
            x=[unpack(first["noisy_latents"], (4, 6), 2)[0, :, None]],
            t=1 - torch.tensor([first["sigma"]]),
            cap_feats=[first["prompt_embeds"][0]],
            return_dict=False,
        )[0][0]
        torch.testing.assert_close(velocity, -pack(native[:, 0][None], 2))
    print("[green]zimage: per-sample latents, time and sign, dense batches ok[/green]")
