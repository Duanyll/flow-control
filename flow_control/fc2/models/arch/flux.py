"""Embedded guidance shared by FLUX.1 and FLUX.2, independent of CFG."""

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row


def guidance(rows: list[Row], x: Tensor, default: float, guided: bool) -> Tensor | None:
    """One scalar per sample, without splitting a batch by guidance."""
    if not guided:
        return None
    if not any("guidance" in row for row in rows):
        return x.new_full((len(rows),), default)
    values = [row.get("guidance", default) for row in rows]
    return torch.tensor(values, dtype=x.dtype, device="cpu").to(
        x.device, non_blocking=True
    )
