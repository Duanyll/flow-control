"""The online T2I transform is also the producer of FC1-compatible cache rows."""

import asyncio
import json
from base64 import urlsafe_b64decode
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from flow_control.fc2 import register_builtins
from flow_control.fc2.data.sources.cache import CacheSource
from flow_control.fc2.data.sources.plain_directory import PlainDirectorySource
from flow_control.fc2.processors.encoders.clip_t5 import (
    CLIPTextEncoder,
    PaddedTextEncoder,
    T5TextEncoder,
)
from flow_control.fc2.processors.vaes.flux1 import Flux1VAE
from flow_control.fc2.runtime import Row, Runtime


class _Embeddings(NamedTuple):
    hidden: Tensor
    pooler_output: Tensor


class _Text(nn.Module):
    def forward(self, ids: Tensor, output_hidden_states: bool) -> _Embeddings:
        x = ids.float() / 255
        return _Embeddings(x.unsqueeze(-1).expand(-1, -1, 16), x[:, :1].expand(-1, 8))


class _VAE(nn.Module):
    config = {"shift_factor": 0.0, "scaling_factor": 1.0}

    def encode(self, images: Tensor) -> SimpleNamespace:
        x = images[:, :1, ::8, ::8].expand(-1, 16, -1, -1)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: x))

    def decode(self, latents: Tensor, return_dict: bool) -> tuple[Tensor]:
        return (torch.nn.functional.interpolate(latents[:, :3], scale_factor=8),)


@pytest.fixture
def tiny_encoders(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real actor, op, resize, normalization and packing paths."""

    def tokenize(self: PaddedTextEncoder, prompt: str) -> Row:
        return Row(input_ids=torch.tensor([list(prompt.encode()[:3].ljust(3, b"\0"))]))

    def load_text(self: PaddedTextEncoder) -> None:
        self.install(_Text())

    def load_vae(self: Flux1VAE) -> None:
        self.install(_VAE())

    monkeypatch.setattr(PaddedTextEncoder, "tokenize", tokenize)
    monkeypatch.setattr(T5TextEncoder, "load", load_text)
    monkeypatch.setattr(CLIPTextEncoder, "load", load_text)
    monkeypatch.setattr(Flux1VAE, "load", load_vae)


def _preprocess(path: Path) -> Runtime:
    register_builtins()  # the preset and the task register from their own modules
    return Runtime.model_validate(
        {
            "device": "cpu",
            "actors": {
                "text": {"type": "t5", "micro_batch_size": 4},
                "clip": "clip",
                "vae": {"type": "flux1_vae", "micro_batch_size": 2},
            },
            "entry": {
                "type": "preprocess",
                "data": {"type": "plain_directory", "path": str(path)},
                "processor": {
                    "task": "t2i",
                    "preset": {
                        "type": "flux1",
                        "t5": "text",
                        "preferred_resolutions": ["32x32", "32x48"],
                    },
                    "save_negative": True,
                },
                "output": {"path": str(path / "cache")},
            },
        }
    )


@pytest.mark.usefixtures("tiny_encoders")
def test_materialize_mixed_shapes(tmp_path: Path) -> None:
    """Do not mix VAE shapes or serialize live Row objects into the FC1 cache."""
    wide = Image.new("RGB", (3, 2))
    wide.putpixel((1, 0), (130, 0, 0))
    for name, image in [("a", Image.new("RGB", (32, 32))), ("图 b", wide)]:
        image.save(tmp_path / f"{name}.png")
        (tmp_path / f"{name}.txt").write_text(name)

    original = _preprocess(tmp_path)
    Runtime.model_validate_json(original.model_dump_json()).run()
    cache = CacheSource(path=tmp_path / "cache")
    meta = json.loads((cache.path / "meta.json").read_text())
    assert meta["actors"]["text"]["loader"]["subfolder"] == "text_encoder_2"
    index = [
        json.loads(line)
        for line in (cache.path / "index.jsonl").read_text().splitlines()
    ]
    assert urlsafe_b64decode(index[0]["key"]).decode() == "图 b.png"
    assert index[1]["key"] == "a.png"
    assert [entry["cost"] for entry in index] == [9, 7]

    async def read() -> list[Row]:
        async with (
            PlainDirectorySource(path=tmp_path).open() as source,
            cache.open() as reader,
        ):
            rows = [await reader.get(i) for i in range(len(reader))]
            assert [(await source.get(i))["key"] for i in range(len(source))] == [
                row["key"] for row in rows
            ]
            return rows

    b, a = asyncio.run(read())
    assert a["clean_latents"].shape == (1, 4, 64)
    assert b["clean_latents"].shape == (1, 6, 64)
    assert (a["clean_latents"] == -1).all()
    # At x=24, bilinear interpolation gives the center pixel weight 31/32.
    # Rounding the resized image to bf16 before normalization loses precision.
    red = torch.tensor(130 / 255, dtype=torch.bfloat16).float()
    assert b["clean_latents"][0, 1, 1] == (2 * red * (31 / 32) - 1).bfloat16()
    assert not torch.equal(a["prompt_embeds"], b["prompt_embeds"])
    assert isinstance(a["negative"], Row)
    # The effective prompt is stored beside its embeddings, not in the negative.
    assert (a["prompt"], b["prompt"]) == ("a", "图 b") and "prompt" not in a["negative"]
    assert torch.equal(a["negative"]["prompt_embeds"], b["negative"]["prompt_embeds"])


@pytest.mark.usefixtures("tiny_encoders")
def test_incomplete_cache_is_not_published(tmp_path: Path) -> None:
    """A missing caption must not silently shrink a materialized training set."""
    Image.new("RGB", (32, 32)).save(tmp_path / "missing.png")
    with pytest.RaisesGroup(pytest.RaisesExc(ValueError, match="missing.png")):
        _preprocess(tmp_path).run()
    assert not (tmp_path / "cache" / "meta.json").exists()
