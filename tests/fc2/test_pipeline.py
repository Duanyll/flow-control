"""Exercise the checked-in jobs together, including their metadata and ordering."""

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
            entry["data"]["transform"]["preset"]["preferred_resolutions"] = ["32x32"]
        if name != "online":
            cache = entry["output"] if name == "preprocess" else entry["data"]
            cache["path"] = str(tmp_path / "cache")
        checkpoint = tmp_path / f"{name}.pt"
        if name != "preprocess":
            config["actors"]["policy"]["loader"] = {
                "pretrained_model_id": str(tmp_path / "flux"),
                "dtype": "float32",
            }
            entry["scheme"]["checkpoint"]["path"] = str(checkpoint)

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
    assert cached["tune"] == online["tune"]
    for key in ("parameters", "optimizer", "scheduler"):
        torch.testing.assert_close(cached[key], online[key], rtol=0, atol=0)
