"""Human Preference Score v2.1: the HPSv2.1 fine-tune of open_clip's ViT-H-14.

https://github.com/tgxs002/HPSv2. Raw scores are the cosine similarity of
the prompt and the image, about `[0.20, 0.35]` in the paper.
"""

from functools import partial
from typing import Any, Literal

import torch
from huggingface_hub import hf_hub_download
from pydantic import Field, PrivateAttr
from torch import Tensor, nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from flow_control.fc2.runtime import Row, actor_registry
from flow_control.utils.logging import get_logger
from flow_control.utils.types import TorchDType

from ..base import RewardModel

logger = get_logger(__name__)


def hps_pixels(image: Tensor, size: int, mean: list[float], std: list[float]) -> Tensor:
    """HPSv2's `ResizeMaxSize` and mask-aware normalization of `[1, C, H, W]`
    in `[0, 1]`: bicubic resize of the longer side to `size`, centered zero
    padding to a square, normalization of the first three channels. An alpha
    channel passes through."""
    height, width = image.shape[-2:]
    scale = size / max(height, width)
    if scale != 1.0:
        new = [round(height * scale), round(width * scale)]
        image = TF.resize(image, new, InterpolationMode.BICUBIC)
    pad_h, pad_w = size - image.shape[-2], size - image.shape[-1]
    image = TF.pad(
        image, [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]
    )
    return torch.cat([TF.normalize(image[:, :3], mean, std), image[:, 3:]], dim=1)


@actor_registry.register("hpsv2")
class HPSv2Reward(RewardModel):
    """The HPSv2.1 score of the prompt and the image. A batch shares one forward."""

    type: Literal["hpsv2"] = "hpsv2"
    model_name: str = "ViT-H-14"
    pretrained: str = "laion2b_s32b_b79k"
    """open_clip weights the network starts from, before the checkpoint replaces them."""
    checkpoint_path: str | None = None
    """`HPS_v2.1_compressed.pt`. None reads it from the Hugging Face repository `xswu/HPSv2`."""
    dtype: TorchDType = Field(default="float32", validate_default=True)
    """Precision of the network and its inputs. Preprocessing runs in fp32."""

    _model: nn.Module | None = PrivateAttr(default=None)
    _tokenizer: Any = PrivateAttr(default=None)
    _transform: Any = PrivateAttr(default=None)

    @property
    def fields(self) -> frozenset[str]:
        return frozenset({"clean_image", "prompt"})

    @property
    def model(self) -> Any:
        """The open_clip `CLIP`."""
        if self._model is None:
            raise RuntimeError(f"{self.name} is not loaded")
        return self._model

    def load(self) -> None:
        import open_clip

        network = open_clip.create_model(self.model_name, pretrained=self.pretrained)
        path = self.checkpoint_path or hf_hub_download(
            repo_id="xswu/HPSv2", filename="HPS_v2.1_compressed.pt"
        )
        logger.info(f"Loading the HPSv2.1 weights from {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        network.load_state_dict(checkpoint["state_dict"])
        visual: Any = network.visual
        size = visual.image_size
        self._transform = partial(
            hps_pixels,
            size=size if isinstance(size, int) else size[0],
            mean=list(visual.image_mean),
            std=list(visual.image_std),
        )
        self._tokenizer = open_clip.get_tokenizer(self.model_name)
        self._model = network.to(self.dtype).eval().requires_grad_(False)

    def wake(self, use: str) -> None:
        self.model.to(self.device)

    def sleep(self) -> None:
        self.model.to("cpu")

    def close(self) -> None:
        self._model = self._tokenizer = self._transform = None

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        pixels = torch.cat(
            [self._transform(row["clean_image"].float()) for row in rows]
        )
        tokens = self._tokenizer([row["prompt"] for row in rows]).to(self.device)
        images = self.model.encode_image(pixels.to(self.dtype), normalize=True)
        texts = self.model.encode_text(tokens, normalize=True)
        return list((images * texts).sum(dim=-1).float().split(1))


if __name__ == "__main__":
    import asyncio
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import open_clip
    import torch.nn.functional as F
    from rich import print

    # Take classes from the package path; this file runs as a second copy.
    from flow_control.fc2.rewards.scorers import hpsv2
    from flow_control.fc2.runtime import Entry, Runtime, current

    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]

    # The longer side becomes 224 and the shorter one is centered in zero
    # padding: 120 x 40 resizes to 224 x 75 between 74 and 75 padded columns.
    # The padding of an alpha channel stays zero, unnormalized.
    generator = torch.Generator().manual_seed(0)
    out = hpsv2.hps_pixels(
        torch.rand(1, 4, 120, 40, generator=generator), 224, mean, std
    )
    assert out.shape == (1, 4, 224, 224), out.shape
    zero = (-torch.tensor(mean) / torch.tensor(std)).view(1, 3, 1, 1)
    margins = torch.cat([out[..., :74], out[..., 149:]], dim=-1)
    assert torch.equal(margins[:, :3], zero.expand(1, 3, 224, 149))
    assert not margins[:, 3:].any() and out[:, 3:, :, 74:149].all()
    # A longer side of 224 is only padded, which the ViT needs and FC1 skipped.
    edge = torch.rand(1, 3, 100, 224, generator=generator)
    padded = hpsv2.hps_pixels(edge, 224, mean, std)
    assert torch.equal(padded[:, :, 62:162], TF.normalize(edge, mean, std))

    class _Check(Entry):
        async def main(self) -> None:
            actors = current().actors
            sizes = ((64, 96), (80, 80), (120, 40), (100, 224), (300, 300))
            images = [torch.rand(1, 3, *size, generator=generator) for size in sizes]
            prompts = ["a cat", "two dogs on a sofa", "", "noise " * 100, "a b c"]
            rows = [
                Row(clean_image=image, prompt=prompt, unrelated=torch.zeros(1))
                for image, prompt in zip(images, prompts, strict=True)
            ]
            scores = {}
            for name in ("fp32", "bf16"):
                actor = actors[name]
                assert isinstance(actor, RewardModel)
                together = torch.stack(
                    await asyncio.gather(*(actor.score(row) for row in rows))
                )
                alone = torch.stack([await actor.score(row) for row in rows])
                assert together.shape == (5, 1) and together.dtype == torch.float32
                # Five rows through micro_batch_size 4 match five single calls.
                torch.testing.assert_close(together, alone, rtol=0, atol=1e-5)
                scores[name] = alone
            # The checkpoint replaced the random initialization: FC1's per-row
            # cosine of the saved network's features.
            with torch.no_grad():
                expected = torch.stack(
                    [
                        F.normalize(
                            saved.encode_image(hpsv2.hps_pixels(image, 224, mean, std))
                        )
                        @ F.normalize(saved.encode_text(tokenizer([prompt]))).T
                        for image, prompt in zip(images, prompts, strict=True)
                    ]
                ).view(5, 1)
            torch.testing.assert_close(scores["fp32"], expected, rtol=0, atol=1e-5)
            torch.testing.assert_close(scores["bf16"], expected, rtol=0, atol=3e-2)

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        path = Path(directory)
        tower = {"width": 64, "layers": 2}
        config = {
            "model_cfg": {
                "embed_dim": 32,
                "vision_cfg": tower
                | {"image_size": 224, "patch_size": 32, "head_width": 32},
                "text_cfg": tower
                | {"context_length": 77, "vocab_size": 49408, "heads": 2},
            }
        }
        (path / "open_clip_config.json").write_text(json.dumps(config))
        name = f"local-dir:{path}"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            saved: Any = open_clip.create_model(name).eval()
        torch.save({"state_dict": saved.state_dict()}, path / "hps.pt")
        tokenizer = open_clip.get_tokenizer(name)
        fp32 = hpsv2.HPSv2Reward(
            model_name=name, checkpoint_path=str(path / "hps.pt"), micro_batch_size=4
        )
        bf16 = fp32.model_copy(update={"dtype": torch.bfloat16})
        Runtime(device="cpu", actors={"fp32": fp32, "bf16": bf16}, entry=_Check()).run()
    print(
        "[green]HPSv2: max-size resize and centered padding, alpha kept, the checkpoint"
        " loaded, batched scores equal single calls, bf16 runs[/green]"
    )
