"""Run a CPU-only HTTP round trip with the built-in image tasks."""

if __name__ == "__main__":
    import base64
    import io
    from collections.abc import Sequence
    from typing import Any, ClassVar, Literal

    import torch
    from aiohttp import FormData
    from aiohttp.test_utils import TestClient, TestServer
    from PIL import Image
    from rich import print
    from torch import Tensor, nn

    from flow_control.fc2 import Runtime, register_builtins
    from flow_control.fc2.models import DiT
    from flow_control.fc2.models.loader import ModelLoader
    from flow_control.fc2.processors.base import BasePreset, preset_registry
    from flow_control.fc2.runtime import Entry, Row
    from flow_control.fc2.serving.entry import Serve, Server
    from flow_control.fc2.serving.protocol import png

    register_builtins()

    @preset_registry.register("_pixels")
    class _Pixels(BasePreset):
        type: Literal["_pixels"] = "_pixels"
        vae_scale_factor: int = 1
        patch_size: int = 1
        latent_channels: int = 4
        multiple_of: int = 1
        default_resolution: tuple[int, int] = (8, 12)

        async def encode_prompt(
            self,
            prompt: str,
            images: Sequence[Tensor] = (),
            system_prompt: str | None = None,
        ) -> Row:
            return Row(prompt_embeds=torch.ones(1, len(prompt), 1))

    masks: list[Tensor] = []

    class _Noise(DiT):
        condition_keys: ClassVar[frozenset[str]] = frozenset(
            {"inpaint_mask", "guidance"}
        )

        def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
            return nn.Identity()

        def _padding(self) -> Row:
            raise AssertionError

        def forward_batch(self, rows: list[Row]) -> list[Tensor]:
            masks.extend(row["inpaint_mask"] for row in rows if "inpaint_mask" in row)
            return [torch.zeros_like(row["noisy_latents"]) for row in rows]

    def generation(task: str) -> dict[str, Any]:
        prediction = "tiled" if task == "tiled_t2i" else "model"
        sampler = {
            "type": "grid",
            "steps": 1,
            "transition": {"type": "euler", "prediction": {"type": prediction}},
        }
        return {
            "processor": {"task": task, "preset": "_pixels"},
            "sampling": {"dit": "policy", "sampler": sampler},
        }

    class _Check(Entry):
        async def main(self) -> None:
            config = Serve.model_validate(
                {
                    "recipes": {
                        k: {"generation": generation(k)}
                        for k in ("t2i", "tie", "inpaint")
                    },
                    "default_model": "studio",
                    "models": {
                        "studio": {
                            "generations": {"auto": "t2i"},
                            "edits": {"auto": "tie"},
                            "inpaint": {"auto": "inpaint"},
                        }
                    },
                    "concurrency": 1,
                    "queue_size": 1,
                }
            )
            app = Server(config).application()
            async with TestClient(TestServer(app)) as client:
                assert (await client.get("/")).content_type == "text/html"
                info = await (await client.get("/v1/fc2/deployment")).json()
                assert info["models"]["studio"]["edits"]["auto"] == "tie"
                assert "loader" not in info["actors"]["policy"]
                schema = await (await client.get("/v1/fc2/schema")).json()
                # The preset was registered after importing the server.
                assert "_Pixels" in schema["$defs"]
                assert "seed" not in schema["$defs"]["Generation"]["properties"]
                assert "reference_images" in schema["$defs"]["InputRow"]["properties"]

                async def native(**fields: Any) -> list[dict[str, Any]]:
                    response = await client.post(
                        "/v1/fc2/generate", json={"seed": 0, **fields}
                    )
                    body = await response.json()
                    assert response.status == 200 and body["seed"] == 0, body
                    return body["data"]

                row = {"prompt": "sky", "unrecognized": 1, "key": "blue"}
                pair = await native(recipe="t2i", n=2, row=row)
                assert [sample["key"] for sample in pair] == ["blue:0", "blue:1"]
                assert pair[0]["clean_image"] != pair[1]["clean_image"]
                again = await native(
                    generation=info["recipes"]["t2i"]["template"],
                    row=row | {"key": "blue:1"},
                )
                assert again == pair[1:]
                image = png(torch.zeros(1, 3, 8, 12))
                layered = await native(
                    generation=generation("qwen_layered"),
                    row=row | {"clean_image": image, "num_layers": 2},
                )
                assert len(layered[0]["layer_images"]) == 2
                await native(
                    generation=generation("tiled_t2i"),
                    row=row | {"tiles": [{"prompt": "tile"}]},
                )
                await native(
                    generation=generation("t2i_control"),
                    row=row | {"control_image": image},
                )
                path = "/v1/images/generations"
                response = await client.post(
                    path, json={"prompt": "sky", "size": "10x8"}
                )
                result = await response.json()
                assert response.status == 200, result
                with Image.open(
                    io.BytesIO(base64.b64decode(result["data"][0]["b64_json"]))
                ) as im:
                    assert im.size == (10, 8)
                for masked in (False, True):
                    form = FormData()
                    form.add_field("prompt", "sea")
                    form.add_field("image[]", base64.b64decode(image), filename="a.png")
                    if masked:
                        form.add_field(
                            "mask",
                            base64.b64decode(png(torch.zeros(1, 4, 8, 12))),
                            filename="mask.png",
                        )
                    response = await client.post("/v1/images/edits", data=form)
                    assert response.status == 200, await response.text()
                assert masks and torch.all(masks[0] == 1)
                assert (
                    await client.post(path, json={"prompt": "x", "quality": "high"})
                ).status == 400
                assert (
                    await client.post(path, json={"prompt": "x", "n": 3})
                ).status == 429

    Runtime.model_rebuild(force=True)
    Runtime(
        device="cpu",
        actors={
            "policy": _Noise(loader=ModelLoader(pretrained_model_id="unused")),
            "vae": {"type": "identity_vae", "scaling": 1},
        },
        entry=_Check(),
    ).run()
    print(
        "[green]FC2 HTTP generation, edits, mask, six tasks and seed replay passed[/green]"
    )
