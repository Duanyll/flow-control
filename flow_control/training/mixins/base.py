import os
import pickle
import random
from collections.abc import Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any, ClassVar, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from pydantic import BaseModel, ConfigDict
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.profiler import ProfilerActivity
from torch.profiler import profile as torch_profiler

from flow_control.adapters.base import BaseModelAdapter
from flow_control.utils import device as devutil
from flow_control.utils.logging import get_logger
from flow_control.utils.registry import Registry
from flow_control.utils.types import (
    OptimizerConfig,
    SchedulerConfig,
    parse_optimizer,
    parse_scheduler,
)

from ..launch_config import LaunchConfig

logger = get_logger(__name__)


class TorchCompileConfig(BaseModel):
    """Options passed to :meth:`torch.nn.Module.compile`."""

    model_config = ConfigDict(extra="forbid")

    backend: str = "inductor"
    mode: str | None = None
    fullgraph: bool = False
    dynamic: bool | None = False
    options: dict[str, str | int | bool] | None = None
    recompile_limit: int | None = None

    def apply(self, module: torch.nn.Module) -> None:
        kwargs = self.model_dump(exclude_none=True)
        logger.info(f"Compiling {type(module).__name__} with torch.compile: {kwargs}")
        module.compile(**kwargs)


class ProfileConfig(BaseModel):
    """One ``torch.profiler`` (Kineto) trace per rank of one region of the run,
    exported as a gzipped Chrome trace: CPU ops (FSDP's ``FSDP::*`` ranges
    included), accelerator kernels with their grid/block dims, memcpys and the
    collective kernels. Which region is captured is the trainer's business
    (:meth:`BaseTrainer.profile_scope`): epoch-structured trainers capture outer
    epoch ``epoch``, inference captures its whole sampling loop."""

    model_config = ConfigDict(extra="forbid")

    output_dir: str
    """Traces land here as ``<tag>_rank<rank>.json.gz``."""
    epoch: int = 1
    """Outer epoch (0-based) captured by epoch-structured trainers. Epoch 0 pays
    the lazy initialization (autotuning, allocator growth), hence the default."""
    record_shapes: bool = False
    with_stack: bool = False
    """Python stack per op: a much heavier trace, but it attributes launch-side
    time to the code that issued it."""


class BaseTrainer(BaseModel):
    # ---------------------------------- Configs --------------------------------- #
    launch: LaunchConfig
    imports: list[str] = []
    """Out-of-tree plugin modules to import (for registry side effects) before
    constructing this config. Loaded explicitly by the launcher / CLI, never via
    an env var."""
    seed: int = 42
    hsdp_shard_dim: int = 1
    """
    The dimension along which to shard the model parameters in FSDP2. If set to 1, this
    means no sharding and equivalent to DDP. Usually you don't want to shard across 
    NUMA nodes or NVLink domain because of the communication overhead.
    """
    gradient_checkpointing: bool = True
    torch_compile: TorchCompileConfig | None = None
    """Compile the transformer after FSDP wrapping and checkpoint restoration."""
    profile: ProfileConfig | None = None
    """Capture a ``torch.profiler`` trace of one region of the run per rank."""

    # ------------------------------ Lifecycle hooks ----------------------------- #
    # The launchable entry points (launch / seed / export) construct a trainer and
    # call these uniformly; subclasses override as needed. No external code
    # special-cases a trainer type.

    def run(self) -> None:
        """Run the trainer's main loop. Subclasses implement this."""
        raise NotImplementedError(f"{type(self).__name__} does not implement run().")

    seed_config_keys: ClassVar[tuple[str, ...]] = ("model", "seed")
    """Top-level config keys :meth:`seed_checkpoint` depends on, besides
    ``launch.type``. ``launch.generate_dcp_seed`` reuses a seed stamped with the same
    values (``scripts/seed.py``). An override of :meth:`seed_checkpoint` declares its
    own; ``()`` writes no stamp, so every launch rebuilds the seed."""

    def seed_checkpoint(self) -> None:
        """Generate a DCP seed checkpoint (``flow-control seed``).

        Default: seed the transformer adapter (``self.model``) — the common case
        for the diffusion trainers. Trainers that train something else (e.g. the
        VAE trainer) override this.
        """
        # ``model`` / ``seed_checkpoint_dir`` are declared by the diffusion
        # trainers that use this default; the VAE trainer overrides instead.
        model = self.model  # ty: ignore[unresolved-attribute]
        model.load_transformer(device=torch.device("cpu"))
        self.save_transformer_to_seed(model, self.seed_checkpoint_dir)  # ty: ignore[unresolved-attribute]

    def export_checkpoint(self, checkpoint_dir: str, output_dir: str) -> None:
        """Export a trained DCP checkpoint to HuggingFace format (``export``).

        Not supported by default; trainers that can export (e.g. the VAE trainer)
        override this.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support checkpoint export."
        )

    # -------------------------------- Properties -------------------------------- #
    _world_size: int = 1

    @property
    def world_size(self) -> int:
        return self._world_size

    _rank: int = 0

    @property
    def rank(self) -> int:
        return self._rank

    _local_rank: int = 0

    @property
    def local_rank(self) -> int:
        return self._local_rank

    _mesh: dist.device_mesh.DeviceMesh | None = None

    @property
    def mesh(self):
        return self._mesh

    @property
    def is_main_process(self):
        return self.rank == 0

    @property
    def is_local_main_process(self):
        return self.local_rank == 0

    @property
    def device(self):
        return torch.device(devutil.current_device_type(), self.local_rank)

    # ---------------------------------- Methods --------------------------------- #

    def init_device_mesh(self):
        if not dist.is_torchelastic_launched():
            raise RuntimeError("HSDPTrainer requires torchelastic launch.")
        self._world_size = int(os.environ["WORLD_SIZE"])
        self._rank = int(os.environ["RANK"])
        self._local_rank = int(os.environ["LOCAL_RANK"])
        dev = self.device
        devutil.set_device(dev)
        dist.init_process_group(backend=devutil.dist_backend(dev), device_id=dev)
        self._mesh = dist.device_mesh.init_device_mesh(
            devutil.current_device_type(),
            mesh_shape=(
                self.world_size // self.hsdp_shard_dim,
                self.hsdp_shard_dim,
            ),
            mesh_dim_names=("replicate", "shard"),
        )
        logger.info(
            f"Initialized device mesh: "
            f"world_size={self.world_size}, "
            f"replicate_dim={self.world_size // self.hsdp_shard_dim}, "
            f"shard_dim={self.hsdp_shard_dim}"
        )

    def set_seed(self):
        seed = self.seed + self.rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        devutil.manual_seed_all(seed)
        logger.info(f"Random seed set to {seed} for rank {self.rank}.")

    def rng_state_dict(self) -> dict[str, bytes]:
        """This rank's global RNG state (torch/accelerator/numpy/random), keyed by rank.

        DCP keeps one copy of each non-tensor key, so a key shared by all ranks
        would restore one rank's state on every rank.
        """
        state: dict[str, object] = {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        }
        acc_state = devutil.get_rng_state(self.device)
        if acc_state is not None:
            state[devutil.current_device_type()] = acc_state
        return {str(self.rank): pickle.dumps(state)}

    def load_rng_state_dict(self, states: dict[str, bytes]) -> None:
        """Restore this rank's entry; a rank the checkpoint lacks loads back its own template."""
        state = pickle.loads(states[str(self.rank)])
        torch.set_rng_state(state["torch"])
        np.random.set_state(state["numpy"])
        random.setstate(state["python"])
        acc_state = state.get(devutil.current_device_type())
        if acc_state is not None:
            devutil.set_rng_state(acc_state, self.device)

    def compile_transformer(self, model: BaseModelAdapter) -> None:
        if self.torch_compile is not None:
            self.torch_compile.apply(model.transformer)

    @contextmanager
    def profile_scope(self, tag: str, epoch: int | None = None) -> Iterator[None]:
        """Trace the block under ``profile`` when it is configured (and, given
        *epoch*, when that is the configured epoch); otherwise a no-op. The
        device is synchronized before the trace is exported so the block's tail
        kernels are in it."""
        config = self.profile
        if config is None or (epoch is not None and epoch != config.epoch):
            yield
            return
        activities = [ProfilerActivity.CPU]
        device_activity = getattr(
            ProfilerActivity, devutil.current_device_type().upper(), None
        )
        if device_activity is not None:
            activities.append(device_activity)
        os.makedirs(config.output_dir, exist_ok=True)
        path = os.path.join(config.output_dir, f"{tag}_rank{self.rank}.json.gz")
        logger.info(f"Profiling {tag!r} with torch.profiler; trace -> {path}")
        with torch_profiler(
            activities=activities,
            record_shapes=config.record_shapes,
            with_stack=config.with_stack,
        ) as prof:
            yield
            devutil.synchronize(self.device)
        prof.export_chrome_trace(path)
        logger.info(f"Profiler trace written to {path}")

    def load_transformer_from_seed(
        self,
        model: BaseModelAdapter,
        seed_checkpoint_dir: str | None = None,
    ) -> BaseModelAdapter:
        if seed_checkpoint_dir is not None:
            with torch.device("meta"):
                model.load_transformer(device=torch.device("meta"))
        else:
            if self.hsdp_shard_dim > 1:
                logger.warning(
                    "HSDP sharding is enabled but loading transformer without DCP seed "
                    "checkpoint. The transformer will be loaded on CPU and then sharded, "
                    "which may be slow and memory-intensive for large models. "
                )
            load_device = (
                torch.device("cpu") if self.hsdp_shard_dim > 1 else self.device
            )
            model.load_transformer(device=load_device)

        if self.gradient_checkpointing:
            if getattr(model.transformer, "_supports_gradient_checkpointing", False):
                model.enable_gradient_checkpointing()
            else:
                logger.warning(
                    f"Gradient checkpointing is enabled but {model.transformer.__class__.__name__} does not support it."
                )

        self._shard(model)

        if seed_checkpoint_dir is not None:
            if not os.path.exists(os.path.join(seed_checkpoint_dir, ".metadata")):
                raise ValueError(
                    f"Seed checkpoint directory {seed_checkpoint_dir} does not exist or "
                    "is not a valid DCP checkpoint. Set launch.generate_dcp_seed = true or "
                    "manually generate the seed checkpoint with `flow-control seed` command."
                )
            model.transformer.to_empty(device=self.device)
            logger.info("Transformer is materialized on to GPU.")
            logger.info(
                f"Loading seed checkpoint from {seed_checkpoint_dir} into transformer..."
            )
            model_sd, _ = get_state_dict(
                model.transformer, [], options=StateDictOptions(strict=False)
            )
            dcp.load(
                model_sd,
                checkpoint_id=seed_checkpoint_dir,
                planner=dcp.default_planner.DefaultLoadPlanner(allow_partial_load=True),
            )
            logger.info("Seed checkpoint loaded into transformer.")

        self.compile_transformer(model)
        return model

    def _shard(self, model: BaseModelAdapter) -> None:
        """FSDP units: every block, every full variant copy, then the root."""
        transformer = cast(Any, model.transformer)
        fsdp_layers: list[str] = (
            transformer._no_split_modules or transformer._repeated_blocks
        )
        if not fsdp_layers:
            raise ValueError(
                "Model transformer must specify _no_split_modules or _repeated_blocks for FSDP sharding."
            )
        count = 0
        for _, module in transformer.named_modules():
            if type(module).__name__ in fsdp_layers:
                fully_shard(module, mesh=self.mesh)
                count += 1
        for copy in transformer.variants.values():
            fully_shard(copy, mesh=self.mesh)
        fully_shard(transformer, mesh=self.mesh)
        logger.info(f"Transformer is sharded with {count} FSDP layers.")

    def save_transformer_to_seed(
        self, model: BaseModelAdapter, seed_checkpoint_dir: str
    ):
        logger.info(f"Saving DCP seed checkpoint to {seed_checkpoint_dir}...")
        model_sd, _ = get_state_dict(
            model.transformer, [], options=StateDictOptions(strict=False)
        )
        dcp.save(model_sd, checkpoint_id=seed_checkpoint_dir, no_dist=True)
        logger.info(f"Saved DCP seed checkpoint to {seed_checkpoint_dir}.")

    def cleanup(self) -> None:
        if self.mesh is None or not dist.is_available() or not dist.is_initialized():
            logger.info(
                "Distributed resources were not initialized or already cleaned up."
            )
            return

        try:
            dist.destroy_process_group()
        except Exception:
            logger.exception("dist.destroy_process_group() failed during cleanup.")
        finally:
            self._mesh = None

        logger.info("Cleaned up distributed resources.")


def model_state_dict(model: BaseModelAdapter) -> dict[str, Any]:
    """The trainable weights plus every variant's, so frozen EMA / full copies survive a resume."""
    transformer = model.transformer
    owners = model.variant_modules()
    variant_prefixes = tuple(
        f"{name}." for name, module in transformer.named_modules() if module in owners
    )
    # Module names are the state-dict FQNs: compile and gradient checkpointing wrap nothing.
    frozen = {
        name
        for name, param in transformer.named_parameters(remove_duplicate=False)
        if not param.requires_grad and not name.startswith(variant_prefixes)
    }
    state = get_model_state_dict(transformer, options=StateDictOptions(strict=False))
    return {key: value for key, value in state.items() if key not in frozen}


def load_model_state_dict(model: BaseModelAdapter, state: dict[str, Any]) -> None:
    set_model_state_dict(
        model.transformer, state, options=StateDictOptions(strict=False)
    )


_OPTIMIZER_OPTIONS = StateDictOptions(strict=False, ignore_frozen_params=True)


def make_optimizer(
    model: BaseModelAdapter, optimizer: OptimizerConfig, scheduler: SchedulerConfig
) -> tuple[torch.optim.Optimizer, Any]:
    """An optimizer over every trainable parameter, and its scheduler."""
    params = model.trainable_parameters()
    count = sum(p.numel() for p in params)
    if count == 0:
        raise RuntimeError("No trainable parameters found in the model.")
    optim = parse_optimizer(optimizer, params)
    logger.info(f"Created optimizer with {count / 1e6:.2f}M trainable parameters.")
    return optim, parse_scheduler(scheduler, optim)


def optimizer_state_dict(
    model: BaseModelAdapter, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    return get_optimizer_state_dict(
        model.transformer, optimizer, options=_OPTIMIZER_OPTIONS
    )


def load_optimizer_state_dict(
    model: BaseModelAdapter, optimizer: torch.optim.Optimizer, state: dict[str, Any]
) -> None:
    set_optimizer_state_dict(
        model.transformer, optimizer, state, options=_OPTIMIZER_OPTIONS
    )


def optimizer_step(
    model: BaseModelAdapter,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    clip_grad_norm: float,
) -> dict[str, float]:
    """Clip (optional), step, move the per-step EMAs, advance the schedule, zero grads.
    Returns ``train/grad_norm`` (total norm before clipping, the same on every rank)
    and ``train/lr`` (the rate this step applied)."""
    lr = float(scheduler.get_last_lr()[0])
    params = [p for p in model.transformer.parameters() if p.grad is not None]
    grad_norm = torch.nn.utils.get_total_norm([p.grad for p in params])
    if isinstance(grad_norm, DTensor):
        grad_norm = grad_norm.full_tensor()  # FSDP2: reduce the shards' norms
    if clip_grad_norm > 0.0:
        torch.nn.utils.clip_grads_with_norm_(params, clip_grad_norm, grad_norm)
    optimizer.step()
    model.update_variants("step")
    scheduler.step()
    optimizer.zero_grad()
    return {"train/grad_norm": grad_norm.item(), "train/lr": lr}


# tag -> trainer class, mapping a config's ``launch.type`` to its trainer. Lives
# here next to ``BaseTrainer`` (like every other family's registry lives next to
# its base). ``base=BaseTrainer`` enforces that registered trainers implement the
# lifecycle interface. The launch *parent* never imports this module (it imports
# only ``launch_config``, staying torch-free); the child resolves trainers here.
trainer_registry: Registry[BaseTrainer] = Registry("trainer", base=BaseTrainer)


def distributed_main(func):
    @wraps(func)
    def wrapper(self: BaseTrainer, *args, **kwargs):
        try:
            self.init_device_mesh()
            return func(self, *args, **kwargs)
        except Exception:
            # Log the traceback to this rank's flushed log file BEFORE the
            # finally's cleanup(): destroy_process_group() can block (other
            # ranks still mid-collective), which would otherwise stop the
            # exception from ever reaching sys.excepthook -> the real error is
            # silently lost behind an NCCL-timeout hang.
            logger.exception("Uncaught exception in distributed_main run()")
            raise
        finally:
            self.cleanup()

    return wrapper


def main_process_only(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        is_main: bool = getattr(self, "is_main_process", True)
        return func(self, *args, **kwargs) if is_main else None

    return wrapper


def main_process_first(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        world_size = getattr(self, "world_size", 1)
        is_main: bool = getattr(self, "is_main_process", True)
        if world_size <= 1:
            return func(self, *args, **kwargs)

        if is_main:
            result = func(self, *args, **kwargs)
            dist.barrier()
            return result
        else:
            dist.barrier()
            return func(self, *args, **kwargs)

    return wrapper
