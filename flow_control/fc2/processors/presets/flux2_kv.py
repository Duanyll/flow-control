"""FLUX.2 klein 9B KV conventions: klein 9B's, with the official reference sizing."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from torch import Tensor

from flow_control.fc2.runtime import upload
from flow_control.utils.tensor import tensor_to_pil

from ..base import preset_registry
from .flux2 import Flux2Klein9BPreset, _klein_encoder

FLUX2_KLEIN_9B_KV = "black-forest-labs/FLUX.2-klein-9b-kv"
REFERENCE_PIXELS = 1024 * 1024


@preset_registry.register("flux2_klein_9b_kv")
class Flux2Klein9BKVPreset(Flux2Klein9BPreset):
    """FLUX.2 klein 9B KV with the encoder and VAE of its own release.

    References keep their size up to 1 megapixel, on a 16-pixel grid, whatever
    the size of the generated image.
    """

    type: Literal["flux2_klein_9b_kv"] = "flux2_klein_9b_kv"
    task_defaults: ClassVar[Mapping[str, Any]] = {
        **Flux2Klein9BPreset.task_defaults,
        "reference_image_resize_mode": "multiple_of",
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "encoder": _klein_encoder(FLUX2_KLEIN_9B_KV),
        "vae": {
            "type": "flux2_vae",
            "loader": {"pretrained_model_id": FLUX2_KLEIN_9B_KV, "subfolder": "vae"},
        },
    }

    def resize_reference_images(
        self, images: Sequence[Tensor], image_size: tuple[int, int]
    ) -> list[Tensor]:
        """The official pipeline's sizing, through its image processor: 8-bit
        RGB pixels, a Lanczos downscale to 1 megapixel when larger, then a
        centre crop to the 16-pixel grid. A side under 64 pixels or an aspect
        ratio over 8 raises. The PIL work runs on the calling thread, on a
        host copy of each image."""
        from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor

        processor = Flux2ImageProcessor(do_normalize=False)
        resized = []
        for image in images:
            pil = tensor_to_pil(image)
            processor.check_image_input(pil)
            if pil.width * pil.height > REFERENCE_PIXELS:
                pil = processor._resize_to_target_area(pil, REFERENCE_PIXELS)
            pixels = processor.preprocess(
                pil,
                height=pil.height // 16 * 16,
                width=pil.width // 16 * 16,
                resize_mode="crop",
            )
            resized.append(upload(pixels, image.device))
        return resized


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.processors.encoders.qwen3 import Qwen3Encoder
    from flow_control.fc2.processors.tasks import t2i, tie
    from flow_control.fc2.processors.vaes.flux2 import Flux2VAE
    from flow_control.fc2.runtime import actor_registry

    # Klein 9B's task defaults, and the components of the KV release.
    task = tie.TIEProcessor.model_validate({"preset": "flux2_klein_9b_kv"})
    assert task.encoder_prompt == "" and not task.save_negative
    assert task.max_reference_images == 10
    assert task.reference_image_resize_mode == "multiple_of"
    assert t2i.TextToImageProcessor.model_validate({"preset": "flux2_klein_9b_kv"}).encoder_prompt == ""  # fmt: skip
    preset = Flux2Klein9BKVPreset()
    encoder, vae = (
        actor_registry.members()[config["type"]].model_validate(config)
        for config in (preset.default_actors[k] for k in ("encoder", "vae"))
    )
    assert isinstance(encoder, Qwen3Encoder) and isinstance(vae, Flux2VAE)
    assert encoder.loader.pretrained_model_id == FLUX2_KLEIN_9B_KV
    assert vae.loader.pretrained_model_id == FLUX2_KLEIN_9B_KV
    assert encoder.hidden_state_layers == (9, 18, 27)

    # A reference of at most 1 MP keeps its pixels, 8-bit, cropped about its
    # centre to the 16-pixel grid; a larger one shrinks to 1 MP first. Alpha
    # is dropped. The generated image's size plays no part.
    rng = torch.Generator().manual_seed(0)
    small = torch.rand(1, 3, 250, 333, generator=rng)
    large = torch.rand(1, 4, 1500, 1200, generator=rng)
    kept, shrunk = preset.resize_reference_images([small, large], (64, 64))
    assert kept.shape == (1, 3, 240, 320) and kept.dtype == torch.float32
    crop = small[:, :, 5:245, 6:326]
    torch.testing.assert_close(kept, (crop * 255).round() / 255, rtol=0, atol=0)
    # 1500 x 1200 scales by sqrt(1024^2 / 1.8 MP) to 1144 x 915.
    assert shrunk.shape == (1, 3, 1136, 912)
    assert shrunk.min() >= 0 and shrunk.max() <= 1
    for bad in (torch.rand(1, 3, 48, 256), torch.rand(1, 3, 64, 640)):
        try:
            preset.resize_reference_images([bad], (64, 64))
        except ValueError as error:
            assert "too small" in str(error) or "Aspect ratio" in str(error), error
        else:
            raise AssertionError(f"{tuple(bad.shape)} passed the official limits")
    print("[green]flux2 kv preset: defaults, components, reference sizing ok[/green]")
