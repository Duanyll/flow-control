"""Local trainable state. Only learned parameters and optimizer state travel to a checkpoint."""

from typing import Any, Literal

import torch
from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt, PrivateAttr
from torch import Tensor, nn
from torch.optim.lr_scheduler import ExponentialLR

from flow_control.fc2.runtime import Actor, Config, op
from flow_control.utils.tensor import deep_apply_tensor_fn
from flow_control.utils.types import TorchDType


class LoRA(Config):
    type: Literal["lora"] = "lora"
    rank: PositiveInt = 16
    alpha: PositiveInt | None = None
    target_modules: tuple[str, ...] | None = None

    def attach(self, model: nn.Module, defaults: tuple[str, ...]) -> None:
        from peft import LoraConfig, inject_adapter_in_model

        config = LoraConfig(
            r=self.rank,
            lora_alpha=self.alpha if self.alpha is not None else self.rank,
            target_modules=list(
                defaults if self.target_modules is None else self.target_modules
            ),
        )
        inject_adapter_in_model(config, model)


class AdamW(Config):
    type: Literal["adamw"] = "adamw"
    lr: PositiveFloat = 1e-4
    weight_decay: NonNegativeFloat = 0.01

    def build(self, parameters: list[nn.Parameter]) -> torch.optim.AdamW:
        return torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.weight_decay)


class Learning(Config):
    tune: LoRA = LoRA()
    trainable_dtype: TorchDType | None = None
    optimizer: AdamW = AdamW()
    clip_grad_norm: NonNegativeFloat = 1.0
    lr_decay: PositiveFloat = 1.0
    gradient_checkpointing: bool = True
    seed: int = 0

    def prepare(self, model: nn.Module, targets: tuple[str, ...]) -> None:
        # Inject on CPU before device placement. Isolate initialization from other actors.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.tune.attach(model, targets)
        if self.trainable_dtype is not None:
            from flow_control.utils.upcasting import cast_trainable_parameters

            cast_trainable_parameters(model, self.trainable_dtype)


def _snapshot(state: dict[str, Any]) -> dict[str, Any]:
    """A checkpoint can outlive the next update even when training on CPU."""
    return deep_apply_tensor_fn(state, lambda t: t.detach().to("cpu", copy=True))


class LearnableMixin(Actor):
    learn: Learning | None = None
    _optimizer: torch.optim.Optimizer | None = PrivateAttr(default=None)
    _scheduler: ExponentialLR | None = PrivateAttr(default=None)
    _trainable: dict[str, nn.Parameter] = PrivateAttr(default_factory=dict)
    _parked: dict[str, Any] | None = PrivateAttr(default=None)
    _model: nn.Module | None = PrivateAttr(default=None)

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError(f"Actor {self.name!r} has no loaded model")
        return self._model

    def setup_learning(self, model: nn.Module, targets: tuple[str, ...]) -> None:
        self._model = model.requires_grad_(False)
        if self.learn is not None:
            self.learn.prepare(model, targets)

    def wake(self, use: str) -> None:
        if use not in {"default", "sample", "train"}:
            raise ValueError(f"Unknown model use {use!r} for actor {self.name!r}")
        if use == "train" and self.learn is None:
            raise ValueError(f"Actor {self.name!r} requires 'learn' to train")
        if use == "sample":
            self._park_training()
        self.model.to(self.device)
        if use != "sample":
            self._enable_training(self.model)

    def sleep(self) -> None:
        self._park_training()
        self.model.cpu()

    def close(self) -> None:
        self._release_training()
        self._model = None

    def _enable_training(self, model: nn.Module) -> None:
        """Build after placement. A device move can replace Parameter objects."""
        if self.learn is None or self._optimizer is not None:
            return
        self._trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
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
        self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)

    @op
    def training_state(self) -> dict[str, Any]:
        state = self._optimizer_state()
        assert self.learn is not None
        return _snapshot(
            {
                "parameters": self._trainable,
                "tune": self.learn.tune.model_dump(mode="json"),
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
        # AdamW assigns moments positionally. Check the order as well as the names.
        if state["tune"] != self.learn.tune.model_dump(mode="json") or list(
            saved
        ) != list(self._trainable):
            raise ValueError(
                "Checkpoint LoRA configuration or trainable parameter order differs"
            )
        for name, parameter in self._trainable.items():
            if saved[name].shape != parameter.shape:
                raise ValueError(
                    f"Checkpoint parameter {name} has shape {saved[name].shape}, expected {parameter.shape}"
                )
        for name, parameter in self._trainable.items():
            parameter.copy_(saved[name])
        # AdamW can reuse the CPU step counters and same-device moments it loads.
        # The caller retains ownership of its checkpoint across future steps.
        self._load_optimizer(
            _snapshot({k: state[k] for k in ("optimizer", "scheduler")})
        )
        self._optimizer.zero_grad(set_to_none=True)
