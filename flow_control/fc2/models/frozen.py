"""An actor that owns one frozen network on one device."""

from abc import ABC, abstractmethod

from pydantic import PositiveInt, PrivateAttr
from torch import nn

from flow_control.fc2.runtime import Actor

from .loader import ModelLoader


class FrozenModel(Actor, ABC):
    """Encoders, autoencoders and scoring networks. Each rank that hosts one has a full copy."""

    loader: ModelLoader
    micro_batch_size: PositiveInt = 1

    _model: nn.Module | None = PrivateAttr(default=None)

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError(f"{self.name} is not loaded")
        return self._model

    @abstractmethod
    def load(self) -> None:
        """Build the network with `self.loader` and hand it to `install`."""

    def install(self, network: nn.Module) -> None:
        self._model = network.eval().requires_grad_(False)

    def sleep(self) -> None:
        self.model.to("cpu")

    def wake(self, use: str) -> None:
        self.model.to(self.device)

    def close(self) -> None:
        self._model = None
