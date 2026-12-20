"""Which source rows one prompt batch reads."""

from typing import Literal

PromptSampling = Literal["chunked"]
"""`chunked` reads consecutive rows and wraps at the end of the source."""


def prompt_indices(
    sampling: PromptSampling, size: int, count: int, step: int, seed: int
) -> list[int]:
    """Source indices of prompt batch `step`, the same on every entry."""
    return [(step * count + i) % size for i in range(count)]
