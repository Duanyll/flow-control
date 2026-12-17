"""Small read-only snapshots. Tensors are borrowed, including any views."""

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import torch

from .device import upload


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return Row(value)
    if isinstance(value, list | tuple):
        return tuple(_freeze(x) for x in value)
    return value


class Row(Mapping[str, Any]):
    """Copy the keys at a branch, never the tensor storage or the history."""

    __slots__ = ("_fields",)

    def __init__(self, fields: Mapping[str, Any] | None = None, /, **updates: Any):
        self._fields = (
            {} if fields is None else {k: _freeze(v) for k, v in fields.items()}
        )
        self._fields.update((k, _freeze(v)) for k, v in updates.items())

    def __getitem__(self, key: str) -> Any:
        return self._fields[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)

    def __or__(self, changes: Mapping[str, Any]) -> "Row":
        out = Row()
        out._fields = self._fields.copy()
        out._fields.update((k, _freeze(v)) for k, v in changes.items())
        return out

    def pick(self, *keys: str) -> "Row":
        return Row({k: self[k] for k in keys if k in self})

    def without(self, *keys: str) -> "Row":
        return Row({k: v for k, v in self.items() if k not in keys})

    def to(self, device: torch.device) -> "Row":
        """Place only the selected values, including nested conditions."""
        return map_tensors(self, lambda value: upload(value, device))


def map_tensors(value: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Traverse row values and call arguments, leaving program configs intact."""
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, Row):
        return Row({k: map_tensors(v, fn) for k, v in value.items()})
    if isinstance(value, Mapping):
        return {k: map_tensors(v, fn) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(map_tensors(v, fn) for v in value)
    if isinstance(value, list):
        return [map_tensors(v, fn) for v in value]
    return value
