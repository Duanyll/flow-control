"""Exercise the checked-in jobs together, including their metadata and ordering."""

import json
from pathlib import Path

import pytest
import torch

from flow_control.fc2 import Runtime, register_builtins
from flow_control.utils.config import load_config_file

from .test_data import tiny_encoders as tiny_encoders
from .test_models import write_tiny_flux


@pytest.mark.usefixtures("tiny_encoders")
def test_online_matches_materialized_updates(tmp_path: Path) -> None:
    # Inference-mode tensors returned directly by the encoder would break
    # backward online, but work after saving and reloading the same tensors.
    register_builtins()
    write_tiny_flux(tmp_path / "flux")
    snapshots = []
    losses = []
    for name in ("preprocess", "cached", "online"):
        config = load_config_file(f"examples/fc2/{name}.jsonc")
        config["device"] = "cpu"
        entry = config["entry"]
        if name != "cached":
            entry["processor"]["preset"]["preferred_resolutions"] = ["32x32"]
        if name != "online":
            cache = entry["output"] if name == "preprocess" else entry["data"]
            cache["path"] = str(tmp_path / "cache")
        checkpoint = tmp_path / f"{name}.pt"
        if name != "preprocess":
            config["actors"]["policy"]["loader"] = {
                "pretrained_model_id": str(tmp_path / "flux"),
                "dtype": "float32",
            }
            entry["checkpoint"]["path"] = str(checkpoint)

            # Hold the input keys and noise fixed across inline and cached
            # validation. A cache-only run must need no text encoder actors.
            validation = load_config_file("examples/fc2/validation.jsonc")["entry"][
                "validation"
            ]
            validation.pop("placement")
            validation.update(
                every=2, variants=["default"], output=str(tmp_path / name)
            )
            validation["sampling"]["sampler"]["steps"] = 2
            if name == "cached":
                config["actors"]["vae"] = "flux1_vae"
                validation["data"] = entry["data"]
            else:
                validation["processor"] = entry["processor"]
                validation["data"] = {
                    "type": "inline",
                    "data": [
                        {
                            "key": f"{key}.png",
                            "prompt": Path(f"examples/fc2/images/{key}.txt")
                            .read_text()
                            .strip(),
                            "image_size": [32, 32],
                        }
                        for key in ("dog", "mug")
                    ],
                }
            entry["validation"] = validation

        program = Runtime.model_validate(config)
        loss = Runtime.model_validate_json(program.model_dump_json()).run()
        if name != "preprocess":
            losses.append(loss)
            snapshots.append(
                torch.load(checkpoint, map_location="cpu", weights_only=True)
            )
    assert losses[0] == losses[1]
    assert snapshots[0]["step"] == snapshots[1]["step"] == 2
    cached, online = (snapshot["model"] for snapshot in snapshots)
    assert cached["variants"] == online["variants"]
    for key in ("parameters", "optimizer", "scheduler"):
        torch.testing.assert_close(cached[key], online[key], rtol=0, atol=0)
    for i in range(2):
        preview = Path(f"step_0000002/default/{i:06d}.png")
        assert (tmp_path / "cached" / preview).read_bytes() == (
            tmp_path / "online" / preview
        ).read_bytes()
    # Each validation step is a merged report: a line per sample, no rank part.
    for name in ("cached", "online"):
        report = tmp_path / name / "step_0000002"
        lines = map(json.loads, (report / "metrics.jsonl").read_text().splitlines())
        assert [(line["key"], line["index"], line["rank"]) for line in lines] == [
            ("dog.png", 0, 0),
            ("mug.png", 1, 0),
        ]
        meta = json.loads((report / "meta.json").read_text())
        assert (meta["rows"], meta["ranks"]) == (2, 1)
        assert not list(report.glob("metrics-*.jsonl"))
