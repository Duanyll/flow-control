"""CLIP as Stable Diffusion 3 reads it: hidden states and the projected pooled output."""

from typing import Literal

from pydantic import PositiveInt

from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry

from .clip_t5 import PaddedTextEncoder


@actor_registry.register("sd3_clip")
class Sd3ClipEncoder(PaddedTextEncoder):
    """A `CLIPTextModelWithProjection`. Returns `prompt_embeds`, the hidden
    states of `hidden_state_layer` (the penultimate by default), and
    `pooled_prompt_embeds`, the projected pooled output. SD3 binds CLIP-L
    (these defaults) and CLIP-G (`text_encoder_2`, `tokenizer_2`)."""

    type: Literal["sd3_clip"] = "sd3_clip"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="stabilityai/stable-diffusion-3.5-medium",
        subfolder="text_encoder",
    )
    tokenizer_subfolder: str = "tokenizer"
    max_length: PositiveInt | None = 77
    hidden_state_layer: int = -2

    def load(self) -> None:
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer

        self._tokenizer = self.loader.companion(CLIPTokenizer, self.tokenizer_subfolder)
        self.install(self.loader.build(CLIPTextModelWithProjection))

    def embeddings(self, inputs: Row) -> list[Row]:
        outputs = self.model(inputs["input_ids"], output_hidden_states=True)
        hidden = outputs.hidden_states[self.hidden_state_layer]
        return [
            Row(prompt_embeds=sequence, pooled_prompt_embeds=pooled)
            for sequence, pooled in zip(
                hidden.split(1), outputs.text_embeds.split(1), strict=True
            )
        ]


if __name__ == "__main__":
    import asyncio
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import torch
    from huggingface_hub import snapshot_download
    from rich import print
    from transformers import CLIPTextConfig, CLIPTextModelWithProjection

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    repo = "stabilityai/stable-diffusion-3.5-medium"
    tokenizer = Path(
        snapshot_download(repo, allow_patterns=["tokenizer/*"], local_files_only=True)
    )
    prompts = ("a red fox", "a quiet lake at dawn, mist over the water", "")

    class _Check(Entry):
        clip: ActorName[Sd3ClipEncoder] = Binding("clip", Sd3ClipEncoder)

        async def main(self) -> list[Row]:
            encoder = self.clip.get()
            together = await asyncio.gather(*map(encoder.encode, prompts))
            for prompt, row in zip(prompts, together, strict=True):
                alone = await encoder.encode(prompt)
                for key in ("prompt_embeds", "pooled_prompt_embeds"):
                    torch.testing.assert_close(row[key], alone[key])
            return together

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        root = Path(directory)
        config = CLIPTextConfig.from_pretrained(repo, subfolder="text_encoder")
        config.update(
            {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "projection_dim": 16,
            }
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = CLIPTextModelWithProjection(config).float()
        model.save_pretrained(root / "text_encoder")
        (root / "tokenizer").symlink_to(tokenizer / "tokenizer")
        loader = ModelLoader(
            pretrained_model_id=directory, subfolder="text_encoder", dtype="float32"
        )
        rows = Runtime(
            actors={"clip": Sd3ClipEncoder(loader=loader, micro_batch_size=3)},
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=1,
        ).run()
        # The official SD3 pipeline's CLIP path: padded to 77, the penultimate
        # hidden states and the projected pooled output.
        from transformers import CLIPTokenizer

        ids = CLIPTokenizer.from_pretrained(tokenizer / "tokenizer")(
            list(prompts), padding="max_length", max_length=77, truncation=True
        ).input_ids
        with torch.no_grad():
            native = model(torch.tensor(ids), output_hidden_states=True)
        for i, row in enumerate(rows):
            assert row["prompt_embeds"].shape == (1, 77, 32)
            assert row["pooled_prompt_embeds"].shape == (1, 16)
            torch.testing.assert_close(row["prompt_embeds"][0], native.hidden_states[-2][i])  # fmt: skip
            torch.testing.assert_close(row["pooled_prompt_embeds"][0], native.text_embeds[i])  # fmt: skip
    print("[green]sd3_clip: penultimate hidden states and projected pooled output ok[/green]")  # fmt: skip
