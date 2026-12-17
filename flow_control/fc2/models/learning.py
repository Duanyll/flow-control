"""Local trainable state. Optimizer ownership follows placement and parameter identity."""

from typing import Any, Literal

import torch
from pydantic import NonNegativeFloat, PositiveFloat, PrivateAttr
from torch import Tensor, nn
from torch.optim.lr_scheduler import ExponentialLR

from flow_control.fc2.runtime import Config, op
from flow_control.utils.tensor import deep_apply_tensor_fn
from flow_control.utils.types import TorchDType

from .variants import VariantsMixin


class AdamW(Config):
    type: Literal["adamw"] = "adamw"
    lr: PositiveFloat = 1e-4
    weight_decay: NonNegativeFloat = 0.01

    def build(self, parameters: list[nn.Parameter]) -> torch.optim.AdamW:
        return torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.weight_decay)


class Learning(Config):
    trainable_dtype: TorchDType | None = None
    optimizer: AdamW = AdamW()
    clip_grad_norm: NonNegativeFloat = 1.0
    lr_decay: PositiveFloat = 1.0
    gradient_checkpointing: bool = True
    seed: int = 0


def _snapshot(state: dict[str, Any]) -> dict[str, Any]:
    """A checkpoint can outlive the next update even when training on CPU."""
    return deep_apply_tensor_fn(state, lambda t: t.detach().to("cpu", copy=True))


class LearnableMixin(VariantsMixin):
    learn: Learning | None = None
    _optimizer: torch.optim.Optimizer | None = PrivateAttr(default=None)
    _scheduler: ExponentialLR | None = PrivateAttr(default=None)
    _trainable: dict[str, nn.Parameter] = PrivateAttr(default_factory=dict)
    _parked: dict[str, Any] | None = PrivateAttr(default=None)
    _tail: Tensor | None = PrivateAttr(default=None)

    def _enable_training(self, model: nn.Module) -> None:
        """Build after placement. A device move can replace Parameter objects."""
        if self.learn is None or self._optimizer is not None:
            return
        self._trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if not self._trainable:
            raise ValueError(
                f"Actor {self.name!r} has 'learn' but no trainable parameters. Declare a trainable LoRA in variants or train the base."
            )
        self._optimizer = self.learn.optimizer.build(list(self._trainable.values()))
        self._scheduler = ExponentialLR(self._optimizer, gamma=self.learn.lr_decay)
        if self._parked is not None:
            self._load_optimizer(self._parked)
            self._parked = None

    def _release_training(self) -> None:
        self._trainable = {}
        self._optimizer = None
        self._scheduler = None
        self._parked = None

    def _park_training(self) -> None:
        if self._optimizer is not None:
            state = _snapshot(self._optimizer_state())
            self._release_training()
            self._parked = state

    def _optimizer_state(self) -> dict[str, Any]:
        if self._optimizer is None or self._scheduler is None:
            raise RuntimeError(
                "Training needs 'learn' and a resident training optimizer"
            )
        return {
            "optimizer": self._optimizer.state_dict(),
            "scheduler": self._scheduler.state_dict(),
        }

    def _load_optimizer(self, state: dict[str, Any]) -> None:
        assert self._optimizer is not None and self._scheduler is not None
        self._optimizer.load_state_dict(state["optimizer"])
        self._scheduler.load_state_dict(state["scheduler"])

    @op
    def backward(self, loss: Tensor) -> None:
        # Empty shard participants still own zero-contribution forwards.
        if self._tail is not None:
            loss = loss + self._tail
            self._tail = None
        # A no-grad call may have changed the mode since the training forward.
        if not self.model.training:
            self.model.train()
        loss.backward()

    @op
    def step(self) -> None:
        if self.learn is None or self._optimizer is None or self._scheduler is None:
            raise RuntimeError(
                "Training needs 'learn' and a resident training optimizer"
            )
        if self.learn.clip_grad_norm:
            nn.utils.clip_grad_norm_(
                self._trainable.values(), self.learn.clip_grad_norm
            )
        self._optimizer.step()
        self.update_variants("step")
        self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)

    @op
    def training_state(self) -> dict[str, Any]:
        state = self._optimizer_state()
        assert self.learn is not None
        return _snapshot(
            {
                "parameters": self.checkpoint_weights(),
                "variants": self.variant_config(),
                **state,
            }
        )

    @op
    @torch.no_grad()
    def restore(self, state: dict[str, Any]) -> None:
        if self.learn is None or self._optimizer is None:
            raise RuntimeError(
                "Training needs 'learn' and a resident training optimizer"
            )
        saved = state["parameters"]
        weights = self.checkpoint_weights()
        # AdamW assigns moments positionally. Check the order as well as the names.
        if state.get("variants") != self.variant_config() or list(saved) != list(
            weights
        ):
            raise ValueError("Checkpoint variants or parameter order differ")
        for name, parameter in weights.items():
            if saved[name].shape != parameter.shape:
                raise ValueError(
                    f"Checkpoint parameter {name} has shape {saved[name].shape}, expected {parameter.shape}"
                )
        for name, parameter in weights.items():
            parameter.copy_(saved[name])
        # AdamW can reuse the CPU step counters and same-device moments it loads.
        # The caller retains ownership of its checkpoint across future steps.
        self._load_optimizer(
            _snapshot({k: state[k] for k in ("optimizer", "scheduler")})
        )
        self._optimizer.zero_grad(set_to_none=True)
