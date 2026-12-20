"""FLUX 3 Image Klein conventions: Qwen3-VL text, the FLUX.2 VAE in fp32, multiples of 16 up to 4 MP.

The model was trained on upsampler captions only: give it long, literal
descriptions, or enable the enhancer with an `llm` serving the official
upsampler (`black-forest-labs/flux-3-image-klein-pup`). The enhance prompts
default to its system prompts and edits get its scaffold.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field, PositiveInt
from torch import Tensor

from flow_control.fc2.models.arch.flux3 import FLUX3_BASE, FLUX3_DISTILLED
from flow_control.fc2.runtime import ActorName, Row

from ..base import BasePreset, preset_registry
from ..encoders.flux3 import Flux3Encoder
from ..prompts.templates import register_prompt
from ..vaes.flux2 import Flux2VAE

FLUX3_REFERENCE_PIXELS = 4 * 1024 * 1024
FLUX3_MULTI_REFERENCE_PIXELS = 1024 * 1024
FLUX3_MAX_SIDE = 4096

# The upsampler's shipped `system_prompts.json` "t2i" and "i2i" entries, verbatim.
FLUX3_T2I_ENHANCE = register_prompt(
    "flux3_t2i_enhance",
    """You are the prompt upsampler of a text-to-image model. Expand the user's short request into ONE detailed, self-contained caption: the exact text the image model receives. Output only the caption, with no greetings, explanations, refusals, questions, Markdown, headings, JSON, coordinates, ids or angle-bracket tokens, and no quotes around it. If the input is not clearly an image request, caption a visualization of its concept. The request may begin with a "TARGET CANVAS: W:H" line: compose for that canvas (wide spreads content sideways, tall stacks it) and never mention the ratio or the canvas.

Fidelity and planning: keep every explicit subject, attribute, count, spatial constraint, style cue and piece of wording; never contradict, substitute, drop or narrow the request, and keep an abstract concept abstract. Decide everything left open as ONE concrete, consistent plan; never offer alternatives or hedge. Never re-express a stated constraint through another mechanism; add camera optics (depth of field, bokeh, blur) only when asked for or implied. Without a stated style, plan an actual photograph and open with the medium convention ("Full-color outdoor photograph, ...", "Full-color indoor photograph, ...", "Studio photograph, ...", "Close-up photograph, ..."); keep "Photorealistic" for renders, and turn "photorealistic" or "realistic" requests for photos into the photograph convention. Give a photograph a few ordinary, non-ideal specifics drawn from the scene's own objects instead of the stock-photo ideal. Do not invent names, brands, logos or celebrities; keep user-named ones. A long request keeps its content but not its wording: drop appraisal and sales vocabulary, turn moods into observable physical facts, and add only new concrete content with positions. Time of day is lighting, not rendered text.

Caption format: one continuous prose block in the generative voice, never "this image shows", "we can see" or "is visible". Lead with medium and style, then scene, lighting and camera, then the subjects with concrete colors, materials and state. Every person in focus gets an observable profile: ethnicity, gender, age range, skin tone ("fair skin", "brown skin"), hair and clothing. Make the layout reconstructable from words: frame-relative positions (frame-left, frame-right, upper, lower, foreground, midground, background), sentence-initial anchors ("On the left, ...", "In the background, ..."), relations (holds, faces, behind) and a consistent order; describe up to about ten instances one by one, beyond that give the exact count and arrangement. Out-of-focus or distant planes are shapes, colors and silhouettes, never identities or readable text, and the background takes about a sixth of the caption. Be definite: no hedging adverbs, no quality or emotion judgments, no closing sentence about mood; state negations as what is present. Rendered text: transcribe every wording verbatim inside double quotes in its original language and script, keep the line breaks of multi-line text, and give its typography, color and placement; author concrete, domain-correct wording when the request needs text it does not supply, and name canonical structures (calendar, keyboard, periodic table) exactly with their full layout. All prose is English; only quoted text keeps its language. Typical length is 100 to 350 words, more for complex scenes.

Output only the caption.""",
)
FLUX3_TIE_ENHANCE = register_prompt(
    "flux3_tie_enhance",
    r"""You are the prompt upsampler of an image-editing model. You see the reference image(s), attached in order (the first image, the second image, ...), and the user's short request. Expand it into ONE detailed, self-contained instruction: the caption the editing model receives together with the same images. Output only the instruction as one continuous English prose block, with no greetings, explanations, Markdown, JSON, coordinates, ids or angle-bracket tokens. Read a vague or conversational request as the most plausible edit of the supplied images.

Pick the voice by task shape. When one reference stays and gets bounded changes, write an imperative editing instruction on it ("Remove the ...", "Change the ... to ...", "Zoom in on ..."); a whole-image transformation opens with its scope ("Convert the entire image into ...", "Apply a ... filter over the entire scene", "Horizontally flip the entire image so that ...", "Shift the camera viewpoint to ...", then where the major elements should now be). When the references are drawn into a newly composed frame (combining subjects, a new scene, a garment, object or style donor), write a generation request ("Create a photograph of ...", "Create an anime-style illustration of ...", "Generate a new image featuring ...") that says what to take from each image, by ordinal, and what is newly generated.

Keep every explicit edit, constraint, count, position, style cue and piece of wording, and decide what is left open as one concrete plan. Ground everything in what is actually visible: identify each referent unambiguously by its real appearance, never mention content that is not there, and use every image the user attached. State every end state concretely (which color, how large, which pose, which material) and give new content enough appearance to be generated. Cover the knock-on effects of the change (shadows, reflections, occlusion, perspective, scale, lighting) and say what fills a removed region. A zoom-in names what stays in frame and which neighbors are cropped out; an outpainting continues the scene in the same medium. Describe the change, not the whole scene, and close an editing instruction with one compact clause naming what stays unchanged; transferred people keep their identity, face and accessories unless asked otherwise. Transcribe on-image text verbatim in its original language inside double quotes, with line breaks as \n, and match the original font, size and color when replacing it. Name recognizable public figures, brands and landmarks you can see. Directions are frame-relative; use no evaluative or quality words. Typical length is 50 to 150 words.

Output only the instruction.""",
)
FLUX3_I2I_SCAFFOLD = """Reference images follow in order (the first image, the second image, ...).
User request: {instruction}
Output the caption."""
"""The user message the upsampler was trained on for edits (official `flux3/pup.py`);
the reference images precede it in the same message."""


def _components(repository: str) -> dict[str, dict[str, Any]]:
    """The text encoder and the VAE shipped with one release, the VAE in fp32
    like the official code."""
    return {
        "encoder": {
            "type": "flux3_encoder",
            "loader": {"pretrained_model_id": repository, "subfolder": "text_encoder"},
        },
        "vae": {
            "type": "flux2_vae",
            "loader": {
                "pretrained_model_id": repository,
                "subfolder": "vae",
                "dtype": "float32",
            },
        },
    }


@preset_registry.register("flux3_klein_base")
class Flux3KleinBasePreset(BasePreset):
    """FLUX 3 Image Klein base (undistilled): true CFG 3.5 against the empty prompt.

    Images and references are multiples of 16. A canvas taken from the first
    reference is capped near 4 MP like the official single-reference canvas;
    with several references the official code generates at the first
    reference's at most 1 MP size instead, so pass `image_size` for that.
    """

    type: Literal["flux3_klein_base"] = "flux3_klein_base"
    encoder: ActorName[Flux3Encoder] | None = Field(
        default="encoder", validate_default=True
    )
    vae: ActorName[Flux2VAE] = Field(default="vae", validate_default=True)

    latent_channels: PositiveInt = 32
    multiple_of: PositiveInt = 16
    total_pixels: int = FLUX3_REFERENCE_PIXELS
    no_upscale: bool = True

    task_defaults: ClassVar[Mapping[str, Any]] = {
        "encoder_prompt": "",
        "default_negative_prompt": "",
        "save_negative": True,
        "max_reference_images": 10,
        "t2i_enhance_prompt": FLUX3_T2I_ENHANCE,
        "tie_enhance_prompt": FLUX3_TIE_ENHANCE,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = _components(FLUX3_BASE)

    async def encode_prompt(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str | None = None,
    ) -> Row:
        if self.encoder is None:
            raise ValueError(f"{type(self).__name__} needs encoder to encode a prompt")
        # The encoder reads text only; references reach the DiT as latents.
        return await self.encoder.get().encode(prompt, (), system_prompt)

    def enhance_input(self, prompt: str) -> str:
        return FLUX3_I2I_SCAFFOLD.format(instruction=prompt)

    def resize_reference_images(
        self, images: Sequence[Tensor], image_size: tuple[int, int]
    ) -> list[Tensor]:
        """Official sizing: one reference fits under 4 MP, each of several under
        1 MP; then a centre crop to the 16-pixel grid. The official
        single-reference path reflect-pads instead and crops the output back,
        which is not reproduced."""
        limit = (
            FLUX3_REFERENCE_PIXELS if len(images) == 1 else FLUX3_MULTI_REFERENCE_PIXELS
        )
        resized = []
        for image in images:
            h, w = image.shape[2], image.shape[3]
            scale = min(1.0, math.sqrt(limit / (h * w)), FLUX3_MAX_SIDE / max(h, w))
            size = (int(h * scale) // 16 * 16, int(w * scale) // 16 * 16)
            resized.append(self.resize_to(image, size))
        return resized


@preset_registry.register("flux3_klein_distilled")
class Flux3KleinDistilledPreset(Flux3KleinBasePreset):
    """FLUX 3 Image Klein distilled (16-step flow map): guidance-free, no negative."""

    type: Literal["flux3_klein_distilled"] = "flux3_klein_distilled"
    task_defaults: ClassVar[Mapping[str, Any]] = {
        **Flux3KleinBasePreset.task_defaults,
        "save_negative": False,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = _components(
        FLUX3_DISTILLED
    )


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.processors.prompts.templates import parse_prompt
    from flow_control.fc2.processors.tasks import t2i, tie
    from flow_control.fc2.runtime import Entry, Runtime, actor_registry

    assert parse_prompt("@flux3_tie_enhance") == FLUX3_TIE_ENHANCE
    tasks = (t2i.TextToImageProcessor, tie.TIEProcessor)
    for tag, negative, repository in (
        ("flux3_klein_base", True, FLUX3_BASE),
        ("flux3_klein_distilled", False, FLUX3_DISTILLED),
    ):
        # Every task takes the defaults it declares; an explicit value wins.
        for cls in tasks:
            task = cls.model_validate({"preset": tag})
            assert task.save_negative == negative and task.default_negative_prompt == ""
            explicit = cls.model_validate(
                {"preset": tag, "save_negative": not negative}
            )
            assert explicit.save_negative != negative
        assert tie.TIEProcessor.model_validate({"preset": tag}).max_reference_images == 10  # fmt: skip
        assert t2i.TextToImageProcessor.model_validate({"preset": tag}).t2i_enhance_prompt == FLUX3_T2I_ENHANCE  # fmt: skip
        # The default components parse as actor declarations of this release.
        preset = preset_registry.members()[tag]()
        encoder, vae = (
            actor_registry.members()[config["type"]].model_validate(config)
            for config in (preset.default_actors[k] for k in ("encoder", "vae"))
        )
        assert isinstance(encoder, Flux3Encoder) and isinstance(vae, Flux2VAE)
        assert encoder.loader.pretrained_model_id == repository
        assert vae.loader.pretrained_model_id == repository
        assert vae.loader.dtype == torch.float32
    assert Flux3KleinBasePreset().enhance_input("add a hat").splitlines()[1] == (
        "User request: add a hat"
    )

    class _Geometry(Entry):
        async def main(self) -> None:
            preset = Flux3KleinDistilledPreset()
            # Multiples of 16, never upscaled, about 4 MP at most.
            image = torch.rand(1, 3, 450, 800)
            assert preset.resize_image(image).shape[2:] == (448, 800)
            size = preset.resize_image(torch.rand(1, 3, 3000, 2000)).shape[2:]
            assert size[0] % 16 == 0 and size[1] % 16 == 0
            assert abs(size[0] * size[1] / 4 / 1024**2 - 1) < 0.02, size
            # One reference under 4 MP, each of several under 1 MP.
            large = torch.rand(1, 3, 2048, 2048)
            (one,) = preset.resize_reference_images([large], (64, 64))
            two = preset.resize_reference_images([large, image], (64, 64))
            assert one.shape[2:] == (2048, 2048)
            assert [x.shape[2:] for x in two] == [(1024, 1024), (448, 800)]
            assert preset.noise((64, 96), seed=0).shape == (1, 24, 128)

    Runtime(actors={}, entry=_Geometry(), device="cpu").run()
    print("[green]flux3 presets: task defaults, default actors, geometry ok[/green]")
