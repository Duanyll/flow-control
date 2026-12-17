"""Numerical checks across FC2's cache reader, prediction, device batching and training."""

from pathlib import Path
from typing import Any

import torch

from flow_control.data.writer import RandomCacheWriter, finalize_cache
from flow_control.fc2.runtime import Runtime
from flow_control.fc2.training import Train

from .test_models import write_tiny_flux


def _prepare(path: Path) -> None:
    write_tiny_flux(path / "flux")
    cache = str(path / "cache")
    writer = RandomCacheWriter(0, cache)
    rng = torch.Generator().manual_seed(134)
    for i in range(5):
        writer.write(
            {
                "key": str(i),
                "image_size": (32, 32),
                "cost": 8,
                "clean_latents": torch.randn(1, 4, 64, generator=rng),
                "prompt_embeds": torch.randn(1, 4, 16, generator=rng),
                "pooled_prompt_embeds": torch.randn(1, 8, generator=rng),
            }
        )
    writer.cleanup()
    finalize_cache(cache, meta={"backend": "directory"})


def _run(
    path: Path, name: str, *, steps: int, micro_batch: int, resume: bool = False
) -> tuple[float, dict[str, Any]]:
    checkpoint = path / f"{name}.pt"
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
                    "learn": {
                        "tune": {"rank": 2},
                        "lr_decay": 0.85,
                        "clip_grad_norm": 0,
                    },
                }
            },
            "entry": {
                "type": "train",
                "data": {"type": "cache", "path": str(path / "cache")},
                "dynamics": {"type": "sft", "dit": "policy"},
                "scheme": {
                    "steps": steps,
                    "seed": 71,
                    "batch": 3,
                    "micro_batch": micro_batch,
                    "concurrency": 1 if resume else 3,
                    "checkpoint": {"path": str(checkpoint), "resume": resume},
                },
            },
        }
    )
    assert isinstance(runtime.entry, Train)
    loss = runtime.run()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["step"] == steps
    return loss, saved["model"]


def test_uneven_microbatches_preserve_the_update(tmp_path: Path) -> None:
    """A 2 + 1 split must not double the last row's weight by averaging two means."""
    _prepare(tmp_path)
    full_loss, full = _run(tmp_path, "full", steps=1, micro_batch=3)
    split_loss, split = _run(tmp_path, "split", steps=1, micro_batch=2)
    torch.testing.assert_close(full_loss, split_loss, rtol=1e-5, atol=1e-6)
    # AdamW's first update can hide a gradient scale error. Compare moments.
    torch.testing.assert_close(
        full["optimizer"]["state"], split["optimizer"]["state"], rtol=1e-4, atol=1e-7
    )


def test_restart_preserves_next_update_across_epoch(tmp_path: Path) -> None:
    """Resume before a short tail, then reshuffle. Prefetch must not move the cursor."""
    _prepare(tmp_path)
    full_loss, full = _run(tmp_path, "full", steps=3, micro_batch=2)
    _run(tmp_path, "continued", steps=1, micro_batch=2)
    loss, continued = _run(tmp_path, "continued", steps=3, micro_batch=2, resume=True)
    assert loss == full_loss
    assert full["scheduler"] == continued["scheduler"]
    for key in ("parameters", "optimizer"):
        torch.testing.assert_close(full[key], continued[key], rtol=0, atol=0)
