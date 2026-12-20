"""RAM: endpoints from the `old` policy, trained with `RamObjective` at eight
continuous power-law timesteps per endpoint (the reference's
`num_loss_targets_per_sample`).

The reference draws on the scheduler's shifted grid, so a faithful config sets
`train_timesteps.weighting.shift` to the rollout sampler's shift (SD3.5: 3);
the preset keeps 1. The reference does not clip gradients: set
`learn.clip_grad_norm` to 0 on the policy actor, which owns the optimizer.
"""

from typing import Literal

from ..objectives.base import Objective
from ..objectives.ram import RamObjective
from ..weighting.draw import ContinuousTimesteps, TrainTimesteps
from ..weighting.timestep import PowerLawTimestepWeighting
from .base import rollout_dynamics_registry
from .endpoint import EndpointDynamics


@rollout_dynamics_registry.register("ram")
class RamDynamics(EndpointDynamics):
    type: Literal["ram"] = "ram"
    objective: Objective = RamObjective()
    train_timesteps: TrainTimesteps = ContinuousTimesteps(
        count=8, weighting=PowerLawTimestepWeighting(alpha=1.0)
    )
