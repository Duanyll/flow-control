"""A plan orders a reader's rows for one epoch. Entries split the order."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Annotated

import torch
from pydantic import SerializeAsAny

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion

from ..cache.index import IndexEntry
from ..readers import Reader

PLAN_VERSION = 2
"""Part of the plan fingerprint a checkpoint stores. Bump it when a plan returns
another order for the same config, seed and epoch, so that a resume across the
change is rejected instead of skipping or repeating rows."""


def generator(seed: int, epoch: int) -> torch.Generator:
    """The random stream of one epoch, the same for every plan."""
    return torch.Generator().manual_seed(seed * 1_000_003 + epoch)


class BasePlan(Config, ABC):
    """A pure function of the reader's planning metadata, a seed and an epoch.

    The result holds global row indices, the same on every rank. Rows that
    should share a forward or run on different ranks at the same time are
    adjacent. Padding, the split across ranks and the cursor belong to the
    entry, so a plan that cuts rows into groups puts a short group last: in
    the middle it would shift every later batch boundary.
    """

    @abstractmethod
    def order(self, reader: Reader, *, seed: int, epoch: int) -> list[int]:
        """Every row of `reader` once. Blocking for a large index."""

    def entries(self, reader: Reader) -> Sequence[IndexEntry]:
        """The planning metadata a cost-aware plan requires."""
        if reader.index is None:
            raise ValueError(
                f"Plan {type(self).__name__} sorts by cost, which only a cache "
                "records. Preprocess the source or use the plain plan."
            )
        return reader.index


plan_registry = Registry("fc2.plan", base=BasePlan)
Plan = SerializeAsAny[Annotated[BasePlan, RegistryUnion(plan_registry, "type")]]
