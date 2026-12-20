"""Local trainable state. Optimizer ownership follows placement and parameter identity."""

import pickle
from typing import Any

import torch
from pydantic import NonNegativeFloat, PositiveInt, PrivateAttr
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.hooks import RemovableHandle

from flow_control.fc2.runtime import Config, current, op
from flow_control.utils.tensor import deep_apply_tensor_fn
from flow_control.utils.types import TorchDType

from .optim.optimizers import AdamW, Optimizer
from .optim.schedules import ConstantSchedule, Schedule
from .variants import VariantsMixin


class Learning(Config):
    trainable_dtype: TorchDType | None = None
    optimizer: Optimizer = AdamW()
    schedule: Schedule = ConstantSchedule()
    """Advanced after every optimizer step."""
    clip_grad_norm: NonNegativeFloat = 1.0
    """Clip the total gradient norm to this. 0 leaves the gradients alone."""
    grad_forwards_per_backward: PositiveInt | None = None
    """Declare a fixed number of grad forwards to overlap FSDP reduction with
    the last backward. Replicas must also reach the same trainable parameters
    in compatible order. By default reduce once after all backwards."""
    seed: int = 0


def _snapshot(state: dict[str, Any]) -> dict[str, Any]:
    """A checkpoint can outlive the next update even when training on CPU."""
    return deep_apply_tensor_fn(state, lambda t: t.detach().to("cpu", copy=True))


_OPTIMIZER_OPTIONS = StateDictOptions(ignore_frozen_params=True, strict=False)


class LearnableMixin(VariantsMixin):
    learn: Learning | None = None
    _optimizer: torch.optim.Optimizer | None = PrivateAttr(default=None)
    _scheduler: LRScheduler | None = PrivateAttr(default=None)
    _trainable: dict[str, nn.Parameter] = PrivateAttr(default_factory=dict)
    _parked: dict[str, Any] | None = PrivateAttr(default=None)
    _tail: Tensor | None = PrivateAttr(default=None)
    _grad_forwards: int = PrivateAttr(default=0)
    _count_hooks: list[RemovableHandle] = PrivateAttr(default_factory=list)

    def check_training_use(self) -> None:
        if (use := self.use) not in ("default", "train"):
            raise RuntimeError(
                f"Actor {self.name!r} cannot train while awake for {use!r}"
            )

    def check_training_mesh(self) -> None:
        world = current().world
        topology = world.topology.get(self.name)
        if topology is None and world.entries.size == 1:
            return
        if topology is None or topology.ranks != world.entries.ranks:
            raise ValueError(
                f"Training actor {self.name!r} must have a mesh matching entry ranks {world.entries.ranks}"
            )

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
        self._scheduler = self.learn.schedule.build(self._optimizer)
        if self._parked is not None:
            self._load_optimizer(self._parked)
            self._parked = None
        if self.learn.grad_forwards_per_backward is not None:
            for root in (self.weights.base, *self.weights.full.values()):
                self._count_hooks.append(root.register_forward_pre_hook(self._count))
        elif isinstance(model, FSDPModule):
            model.set_manual_backward_finalization(True)
            model.set_requires_gradient_sync(False)

    def _count(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        # Whole-model forwards include padding and exclude block recomputations.
        if torch.is_grad_enabled():
            self._grad_forwards += 1

    def _release_training(self) -> None:
        for hook in self._count_hooks:
            hook.remove()
        self._count_hooks.clear()
        self._grad_forwards = 0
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
        assert self.learn is not None
        assert self._optimizer is not None and self._scheduler is not None
        self._optimizer.load_state_dict(state["optimizer"])
        self.learn.optimizer.loaded(self._optimizer)
        self._scheduler.load_state_dict(state["scheduler"])

    @op.spmd
    def backward(self, loss: Tensor, *, sync: bool = True) -> None:
        self.check_training_use()
        assert self.learn is not None
        declared = self.learn.grad_forwards_per_backward
        if declared is not None:
            observed, self._grad_forwards = self._grad_forwards, 0
            if declared != observed:
                raise RuntimeError(
                    f"Actor {self.name!r} declared grad_forwards_per_backward={declared} "
                    f"but ran {observed} grad forwards. Check shape splits and "
                    "micro_batch_size, or omit the declaration for variable counts."
                )
            if isinstance(self.model, FSDPModule):
                self.model.set_requires_gradient_sync(sync)
        # Empty shard participants still own zero-contribution forwards.
        if self._tail is not None:
            loss = loss + self._tail
            self._tail = None
        # A no-grad call may have changed the mode since the training forward.
        if not self.model.training:
            self.model.train()
        loss.backward()

    @op.spmd
    def step(self) -> dict[str, Tensor]:
        """Clip, step, move the per-step EMAs, advance the schedule and zero the
        gradients. Returns 0-dim `grad_norm`, the total norm before clipping, the
        same on every rank of the mesh, and `lr`, the rate this step applied."""
        if self.learn is None or self._optimizer is None or self._scheduler is None:
            raise RuntimeError(
                "Training needs 'learn' and a resident training optimizer"
            )
        if (
            isinstance(self.model, FSDPModule)
            and self.learn.grad_forwards_per_backward is None
        ):
            # One reduction per unit in model order, even when replicas split
            # their local rows into different numbers of physical forwards.
            self.model.set_requires_gradient_sync(True)
            self.model.finalize_backward()
            self.model.set_requires_gradient_sync(False)
        lr = float(self._scheduler.get_last_lr()[0])
        trainable = list(self._trainable.values())
        norm = nn.utils.get_total_norm(
            [p.grad for p in trainable if p.grad is not None]
        )
        if isinstance(norm, DTensor):
            norm = norm.full_tensor()  # reduce the norms of the shards
        if self.learn.clip_grad_norm:
            nn.utils.clip_grads_with_norm_(trainable, self.learn.clip_grad_norm, norm)
        self._optimizer.step()
        self.update_variants("step")
        self.weights_changed()
        self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)
        return {"grad_norm": norm, "lr": torch.tensor(lr, dtype=torch.float64)}

    def state_dict(self) -> dict[str, Any]:
        """Device-thread DCP state. Preserve DTensor layouts and optimizer FQNs."""
        assert self._optimizer is not None and self._scheduler is not None
        return {
            "parameters": self.checkpoint_weights(),
            "optimizer": get_optimizer_state_dict(
                self.model, self._optimizer, options=_OPTIMIZER_OPTIONS
            ),
            # DCP turns every mapping key into a string, and MultiStepLR counts
            # its milestones by int. The state is small and the same on every
            # rank: keep it as one value.
            "scheduler": pickle.dumps(self._scheduler.state_dict()),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore mutable weights, including frozen EMA copies, and optimizer state."""
        assert self.learn is not None
        assert self._optimizer is not None and self._scheduler is not None
        set_model_state_dict(
            self.model, state["parameters"], options=StateDictOptions(strict=False)
        )
        self.weights_changed()
        set_optimizer_state_dict(
            self.model, self._optimizer, state["optimizer"], options=_OPTIMIZER_OPTIONS
        )
        self.learn.optimizer.loaded(self._optimizer)
        self._scheduler.load_state_dict(pickle.loads(state["scheduler"]))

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
        # The optimizer assigns its state positionally. Check the order as well as the names.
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
        self.weights_changed()
        # An optimizer can keep the tensors it loads, such as AdamW's CPU step
        # counters. The caller retains ownership of its checkpoint across steps.
        self._load_optimizer(
            _snapshot({k: state[k] for k in ("optimizer", "scheduler")})
        )
        self._optimizer.zero_grad(set_to_none=True)
