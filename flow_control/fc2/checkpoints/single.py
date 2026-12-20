"""One `.pt` file written by a single rank."""

import tempfile
from pathlib import Path
from typing import Any

import torch


def write(path: Path, state: dict[str, Any]) -> None:
    """Replace `path` atomically. Blocking."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory, "checkpoint.pt")
        torch.save(state, tmp)
        tmp.replace(path)


def read(path: Path) -> dict[str, Any]:
    """Blocking."""
    return torch.load(path, map_location="cpu", weights_only=True)
