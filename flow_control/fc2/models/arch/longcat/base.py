"""LongCat-Image: a FLUX.1-like MMDiT over Qwen2.5-VL embeddings, whose image
positions start past the prompt."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import DenseDiT, collate
from ...loader import ModelLoader
from ..flux1.base import grid, image_ids


def text_ids(length: int, device: torch.device) -> Tensor:
    """fp32 `[length, 3]` rotary positions of the text: index 0, and the
    token's place as both row and column."""
    ids = torch.zeros(length, 3, device=device)
    ids[:, 1:] = torch.arange(length, device=device)[:, None]
    return ids


@actor_registry.register("longcat")
class LongCatDiT(DenseDiT):
    """The text runs along the diagonal of rotary index 0. The generated image
    sits at index 1, its rows and columns shifted by the prompt length, so
    rows of one image size but other text lengths place it differently. A row
    may bring its own `txt_ids` and `img_ids` (`[tokens, 3]`), which then
    cover the whole image stream."""

    type: Literal["longcat"] = "longcat"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="meituan-longcat/LongCat-Image", subfolder="transformer"
    )
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {"prompt_embeds", "txt_ids", "img_ids"}
    )

    def model_class(self) -> type[Any]:
        from diffusers import LongCatImageTransformer2DModel

        return LongCatImageTransformer2DModel

    def _layout(self, row: Row) -> tuple:
        # The ids of the first row serve the whole forward. Explicit ones must
        # be the same tensor, or splitting the batch would change positions.
        return (
            tuple(row["image_size"]),
            row["prompt_embeds"].shape[1],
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
            image_size=(16, 16),
            sigma=0.5,
            noisy_latents=zeros(cfg["in_channels"]),
            prompt_embeds=zeros(cfg["joint_attention_dim"]),
        )

    def _hidden_states(self, rows: list[Row], x: Tensor) -> Tensor:
        """The image stream of the forward, `x`'s tokens first. The velocity
        covers those."""
        return x

    def _image_ids(self, row: Row, device: torch.device) -> Tensor:
        """fp32 positions of the tokens `_hidden_states` returns."""
        length = row["prompt_embeds"].shape[1]
        return image_ids(grid(row["image_size"]), 1, (length, length), device)

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        first = rows[0]
        hidden = self._hidden_states(rows, x)
        text = collate(rows, "prompt_embeds", x.dtype)
        txt_ids = first.get("txt_ids")
        if txt_ids is None:
            txt_ids = text_ids(text.shape[1], x.device)
        img_ids = first.get("img_ids")
        if img_ids is None:
            img_ids = self._image_ids(first, x.device)
        if len(img_ids) != hidden.shape[1]:
            raise ValueError(
                f"{len(img_ids)} image ids for {hidden.shape[1]} image tokens of a "
                f"row of image_size {tuple(first['image_size'])}"
            )
        # The ids stay in fp32: the rotary embedding reads them as floats,
        # and bf16 would merge positions past 256.
        output = self.selected_model(
            hidden_states=hidden,
            timestep=sigma.to(x.dtype),
            encoder_hidden_states=text,
            txt_ids=txt_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]
        return output[:, : x.shape[1]]


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from diffusers import LongCatImageTransformer2DModel
    from rich import print

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    cpu = torch.device("cpu")
    assert text_ids(3, cpu).tolist() == [[0, 0, 0], [0, 1, 1], [0, 2, 2]]
    # A 32 x 48 image is 2 x 3 tokens; a prompt of 5 tokens shifts both axes by 5.
    ids = LongCatDiT()._image_ids(
        Row(image_size=(32, 48), prompt_embeds=torch.zeros(1, 5, 4)), cpu
    )
    assert ids.dtype == torch.float32 and ids[:, 0].eq(1).all()
    assert ids[:, 1:].tolist() == [[5, 5], [5, 6], [5, 7], [6, 5], [6, 6], [6, 7]]

    class _Check(Entry):
        policy: ActorName[LongCatDiT] = Binding("policy", LongCatDiT)

        async def main(self) -> None:
            actor = self.policy.get()
            batches: list[int] = []
            actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: batches.append(
                    len(kwargs["hidden_states"])
                ),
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
            # The first two share a forward; another text length is another layout.
            assert batches == [2, 1, 1], batches
            for each, velocity in zip(rows, together, strict=True):
                alone = await actor.velocity(each)
                assert velocity.shape == each["noisy_latents"].shape
                torch.testing.assert_close(velocity, alone)
            # Explicit ids equal to the derived ones give the same velocity.
            explicit = rows[2] | {
                "txt_ids": text_ids(9, cpu),
                "img_ids": actor._image_ids(rows[2], cpu),
            }
            torch.testing.assert_close(await actor.velocity(explicit), together[2])
            # The image positions follow the prompt length.
            shifted = explicit | {"img_ids": actor._image_ids(rows[0], cpu)}
            assert not torch.allclose(await actor.velocity(shifted), together[2])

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
            actors={"policy": LongCatDiT(loader=loader, micro_batch_size=4)},
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=1,
        ).run()
    print("[green]longcat: ids past the prompt, explicit ids, dense batches ok[/green]")
