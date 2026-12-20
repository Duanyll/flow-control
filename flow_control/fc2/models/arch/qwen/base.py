"""Qwen-Image: the packed image latents of a row and its Qwen2.5-VL embeddings
in one dual-stream sequence."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from einops import rearrange, repeat
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import DenseDiT, collate
from ...loader import ModelLoader

Shape = tuple[int, int, int]
"""Frames, height and width of one image in latent tokens."""

_LORA_TARGETS = (
    "attn.to_k",
    "attn.to_q",
    "attn.to_v",
    "attn.to_out.0",
    "attn.add_k_proj",
    "attn.add_q_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "img_mlp.net.2",
    "img_mod.1",
    "txt_mlp.net.2",
    "txt_mod.1",
)


class PatchedQwenEmbedRope(nn.Module):
    """diffusers' `QwenEmbedRope` in a form a meta skeleton can carry.

    The original keeps its complex tables as plain attributes, which `to_empty`
    leaves uninitialized. This keeps the inverse frequencies as persistent fp32
    buffers, which the seed carries, and computes the tables per call. Image
    `i` of a row sits at time index `i`; the text starts past the largest
    spatial index.
    """

    inv_freq_t: Tensor
    inv_freq_h: Tensor
    inv_freq_w: Tensor

    def __init__(
        self, theta: int, axes_dim: list[int], scale_rope: bool = False
    ) -> None:
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim
        self.scale_rope = scale_rope
        for axis, dim in zip("thw", axes_dim, strict=True):
            inv_freq = 1.0 / theta ** (torch.arange(0, dim, 2).float() / dim)
            self.register_buffer(f"inv_freq_{axis}", inv_freq)

    @staticmethod
    def _freqs(positions: Tensor, inv_freq: Tensor) -> Tensor:
        angles = torch.outer(positions.to(inv_freq.dtype), inv_freq)
        return torch.polar(torch.ones_like(angles), angles)

    def _times(
        self, index: int, count: int, frames: int, device: torch.device
    ) -> Tensor:
        """Time positions of the frames of image `index` of `count`."""
        return torch.arange(frames, device=device) + index

    def _text_start(self, extent: int, count: int) -> int:
        """The first text position, given the largest spatial position."""
        return extent

    def forward(
        self,
        video_fhw: list[list[Shape]],
        max_txt_seq_len: int | Tensor,
        device: torch.device | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Every row of a batch has the image shapes of the first."""
        shapes = video_fhw[0]
        device = self.inv_freq_t.device if device is None else device
        images, extent = [], 0
        for index, (frames, height, width) in enumerate(shapes):
            if self.scale_rope:
                rows = torch.arange(-(height - height // 2), height // 2, device=device)
                cols = torch.arange(-(width - width // 2), width // 2, device=device)
                extent = max(extent, height // 2, width // 2)
            else:
                rows = torch.arange(height, device=device)
                cols = torch.arange(width, device=device)
                extent = max(extent, height, width)
            times = self._times(index, len(shapes), frames, device)
            t = self._freqs(times, self.inv_freq_t)
            h = self._freqs(rows, self.inv_freq_h)
            w = self._freqs(cols, self.inv_freq_w)
            grid = torch.cat(
                [
                    repeat(t, "f d -> f h w d", h=height, w=width),
                    repeat(h, "h d -> f h w d", f=frames, w=width),
                    repeat(w, "w d -> f h w d", f=frames, h=height),
                ],
                dim=-1,
            )
            images.append(rearrange(grid, "f h w d -> (f h w) d"))
        start = self._text_start(extent, len(shapes))
        text = torch.arange(start, start + int(max_txt_seq_len), device=device)
        inv_freqs = (self.inv_freq_t, self.inv_freq_h, self.inv_freq_w)
        return torch.cat(images), torch.cat(
            [self._freqs(text, inv_freq) for inv_freq in inv_freqs], dim=1
        )


@actor_registry.register("qwen")
class QwenImageDiT(DenseDiT):
    """The generated image comes first in the sequence; the velocity covers its tokens."""

    type: Literal["qwen"] = "qwen"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Qwen/Qwen-Image", subfolder="transformer"
    )
    condition_keys: ClassVar[frozenset[str]] = frozenset({"prompt_embeds"})
    lora_target_modules: ClassVar[tuple[str, ...]] = _LORA_TARGETS
    # The last block's text stream is discarded, so its projections get no gradient.
    lora_exclude_modules: ClassVar[tuple[str, ...]] = (
        "59.txt_mlp.net.2",
        "59.attn.to_add_out",
    )

    def model_class(self) -> type[Any]:
        from diffusers import QwenImageTransformer2DModel

        return QwenImageTransformer2DModel

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        model = super().build_model(loader, meta)
        model.pos_embed = self.rope(cast(Any, model).pos_embed)
        return model

    def rope(self, original: Any) -> nn.Module:
        """The replacement of the model's `pos_embed`, with its settings."""
        return PatchedQwenEmbedRope(
            original.theta, original.axes_dim, original.scale_rope
        )

    def _layout(self, row: Row) -> tuple:
        return tuple(row["image_size"]), row["prompt_embeds"].shape[1]

    def _zeros(self, width: int) -> Tensor:
        return torch.zeros((1, 1, width), device=self.device, dtype=self.loader.dtype)

    def _padding(self) -> Row:
        """One image token and one text token visit every block."""
        cfg = cast(Any, self.selected_model).config
        return Row(
            image_size=(16, 16),
            sigma=0.5,
            noisy_latents=self._zeros(cfg["in_channels"]),
            prompt_embeds=self._zeros(cfg["joint_attention_dim"]),
        )

    def _images(self, rows: list[Row], x: Tensor) -> tuple[Tensor, list[Shape]]:
        """The image tokens of the sequence, the generated ones first, and the
        shape of each image among them. VAE stride 8 and 2x2 packing."""
        height, width = rows[0]["image_size"]
        return x, [(1, height // 16, width // 16)]

    def _inputs(self, rows: list[Row], x: Tensor) -> dict[str, Any]:
        """Further keyword arguments of the model's forward."""
        return {}

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        images, shapes = self._images(rows, x)
        tokens = sum(f * h * w for f, h, w in shapes)
        if tokens != images.shape[1]:
            raise ValueError(
                f"The images of a row of image_size {tuple(rows[0]['image_size'])} "
                f"take {tokens} latent tokens ({shapes}), the row has {images.shape[1]}"
            )
        output = self.selected_model(
            hidden_states=images,
            timestep=sigma.to(x.dtype),
            encoder_hidden_states=collate(rows, "prompt_embeds", x.dtype),
            img_shapes=[shapes] * len(rows),
            return_dict=False,
            **self._inputs(rows, x),
        )[0]
        return output[:, : x.shape[1]]


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from diffusers import QwenImageTransformer2DModel
    from diffusers.models.transformers.transformer_qwenimage import QwenEmbedRope
    from rich import print

    from flow_control.fc2.models.dit import DiT
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    # The tables equal diffusers' for several images per row, odd sizes and
    # both centerings.
    for scale in (True, False):
        ours = PatchedQwenEmbedRope(10000, [16, 56, 56], scale_rope=scale)
        theirs = QwenEmbedRope(10000, [16, 56, 56], scale_rope=scale)
        for shapes, text in (([(1, 6, 9)], 3), ([(1, 5, 7), (1, 4, 4), (2, 3, 3)], 17)):
            got = ours([shapes], max_txt_seq_len=text, device=torch.device("cpu"))
            want = theirs([shapes], max_txt_seq_len=text, device=torch.device("cpu"))
            for a, b in zip(got, want, strict=True):
                assert torch.equal(a, b), (scale, shapes)

    class _Check(Entry):
        policy: ActorName[DiT] = Binding("policy", DiT)

        async def main(self) -> None:
            actor = self.policy.get()
            sizes: list[int] = []
            actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: sizes.append(len(kwargs["hidden_states"])),
                with_kwargs=True,
            )
            rng = torch.Generator().manual_seed(0)
            rows = [
                Row(
                    image_size=size,
                    sigma=sigma,
                    noisy_latents=torch.randn(
                        1, size[0] * size[1] // 256, 16, generator=rng
                    ),  # fmt: skip
                    prompt_embeds=torch.randn(1, text, 24, generator=rng),
                )
                for size, text, sigma in (
                    ((32, 48), 5, 0.9),
                    ((32, 48), 5, 0.3),
                    ((48, 32), 7, 0.6),
                )
            ]
            together = await asyncio.gather(*map(actor.velocity, rows))
            # The first two rows share a forward; the third has its own.
            assert sizes == [2, 1], sizes
            for row, velocity in zip(rows, together, strict=True):
                alone = await actor.velocity(row)
                assert velocity.shape == row["noisy_latents"].shape
                torch.testing.assert_close(velocity, alone)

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
        dit = QwenImageDiT(
            loader=ModelLoader(pretrained_model_id=directory, dtype="float32"),
            micro_batch_size=3,
        )
        # The skeleton has the real state layout, RoPE buffers included, and
        # takes them back after to_empty.
        real = dit.build_model(dit.loader, meta=False)
        meta = dit.build_model(dit.loader, meta=True)
        layout = {k: (v.shape, v.dtype) for k, v in real.state_dict().items()}
        assert {k: (v.shape, v.dtype) for k, v in meta.state_dict().items()} == layout
        assert layout["pos_embed.inv_freq_h"] == ((3,), torch.float32)
        meta.to_empty(device="cpu").load_state_dict(real.state_dict(), strict=True)
        inputs: dict[str, Any] = {
            "hidden_states": torch.randn(1, 6, 16),
            "encoder_hidden_states": torch.randn(1, 3, 24),
            "timestep": torch.tensor([0.5]),
            "img_shapes": [[(1, 2, 3)]],
        }
        torch.testing.assert_close(meta(**inputs).sample, real(**inputs).sample)
        Runtime(
            actors={"policy": dit}, entry=_Check(), device="cpu", batch_wait_seconds=1
        ).run()
    print("[green]qwen: RoPE as diffusers', skeleton layout, dense batches ok[/green]")
