"""Numerical checks across FC2's cache reader, prediction, device batching and training."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

from flow_control.fc2.data.cache.writer import CacheWriter
from flow_control.fc2.runtime import Runtime
from flow_control.fc2.training.entries.steps import Steps

from .test_models import write_tiny_flux


def _prepare(path: Path) -> None:
    write_tiny_flux(path / "flux")
    writer = CacheWriter(path / "cache")
    rng = torch.Generator().manual_seed(134)
    for i in range(5):
        clean = torch.randn(1, 4, 64, generator=rng)
        if i % 2:  # a stored (mean, std) posterior, drawn anew in every epoch
            clean = torch.cat([clean, 0.5 * torch.rand(1, 4, 64, generator=rng)])
        writer.write(
            {
                "key": str(i),
                "image_size": (32, 32),
                "cost": 8,
                "clean_latents": clean,
                "prompt_embeds": torch.randn(1, 4, 16, generator=rng),
                "pooled_prompt_embeds": torch.randn(1, 8, generator=rng),
            }
        )
    writer.finish({})


def _run(
    path: Path,
    name: str,
    *,
    steps: int,
    micro_batch: int,
    resume: bool = False,
    declared: int | None = None,
    tiers: dict[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    checkpoint = path / name
    runtime = Runtime.model_validate(
        {
            "device": "cpu",
            "actors": {
                "policy": {
                    "type": "flux1",
                    "loader": {
                        "pretrained_model_id": str(path / "flux"),
                        "dtype": "float32",
                    },
                    "micro_batch_size": 3,
                    "variants": {
                        "default": {"type": "lora", "rank": 2},
                        "ema": {
                            "type": "ema",
                            "of": "default",
                            "decay": 0.9,
                            "every": "epoch",
                        },
                    },
                    "learn": {
                        "schedule": {"type": "exponential", "gamma": 0.85},
                        "clip_grad_norm": 0,
                        "grad_forwards_per_backward": declared,
                    },
                }
            },
            "entry": {
                "type": "steps",
                "data": {"type": "cache", "path": str(path / "cache")},
                "dynamics": {"type": "sft", "dit": "policy"},
                "steps": steps,
                "seed": 71,
                "batch": 3,
                "micro_batch": micro_batch,
                "concurrency": 1 if resume else 3,
                "checkpoint": {
                    "path": str(checkpoint),
                    "resume": resume,
                    **(tiers or {}),
                },
            },
        }
    )
    assert isinstance(runtime.entry, Steps)
    loss = runtime.run()
    if checkpoint.is_dir():
        latest = json.loads((checkpoint / "latest.json").read_text())
        assert latest["step"] == steps
        output = path / "collected.pt"
        dcp_to_torch_save(checkpoint / latest["slot"], output)
        return loss, torch.load(output, map_location="cpu", weights_only=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["step"] == steps
    return loss, saved["model"]


def test_uneven_microbatches_preserve_the_update(tmp_path: Path) -> None:
    """A 2 + 1 split must not double the last row's weight by averaging two means."""
    _prepare(tmp_path)
    full_loss, full = _run(tmp_path, "full.pt", steps=1, micro_batch=3)
    for micro, declared in ((2, None), (1, 1)):
        split_loss, split = _run(
            tmp_path, "split.pt", steps=1, micro_batch=micro, declared=declared
        )
        torch.testing.assert_close(full_loss, split_loss, rtol=1e-5, atol=1e-6)
        # AdamW's first update can hide a gradient scale error. Compare moments.
        torch.testing.assert_close(
            full["optimizer"]["state"],
            split["optimizer"]["state"],
            rtol=1e-4,
            atol=1e-7,
        )
    # A wrong forward-count promise must fail locally before backward can hang.
    with pytest.raises(RuntimeError, match="grad_forwards_per_backward=2"):
        _run(tmp_path, "invalid.pt", steps=1, micro_batch=1, declared=2)


def test_restart_preserves_next_update_across_epoch(tmp_path: Path) -> None:
    """Resume before a short tail, then reshuffle. Prefetch must not move the cursor."""
    _prepare(tmp_path)
    # The last case resumes an archival snapshot, which `latest.json` names.
    archival = {"checkpoint_interval": 1, "max_checkpoints": 1, "seconds": 0}
    for suffix, tiers in ((".pt", None), (".dcp", None), (".tiers", archival)):
        full_loss, full = _run(
            tmp_path, "full" + suffix, steps=3, micro_batch=2, tiers=tiers
        )
        _run(tmp_path, "continued" + suffix, steps=1, micro_batch=2, tiers=tiers)
        loss, continued = _run(
            tmp_path,
            "continued" + suffix,
            steps=3,
            micro_batch=2,
            resume=True,
            tiers=tiers,
        )
        assert loss == full_loss
        assert full["scheduler"] == continued["scheduler"]
        assert (
            full["optimizer"]["param_groups"] == continued["optimizer"]["param_groups"]
        )
        torch.testing.assert_close(
            full["parameters"], continued["parameters"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            full["optimizer"]["state"], continued["optimizer"]["state"], rtol=0, atol=0
        )
    # Rotation spared the final snapshot of the shorter run.
    assert sorted(p.name for p in (tmp_path / "continued.tiers").iterdir()) == [
        "latest.json",
        "step_0000001_final",
        "step_0000003",
        "step_0000003_final",
    ]
