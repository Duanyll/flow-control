"""AWM: endpoints from the current policy (`old` off policy), trained with
`AwmObjective` at six stratified step starts of the noisiest 90 percent of the
rollout grid, the pure-noise step excluded (the reference's
`discrete_wo_init`). The reference's TRPO-EMA is an `old` EMA variant with
decay `min(0.3, 0.001 * step)`."""

from typing import Literal

from ..objectives.awm import AwmObjective
from ..objectives.base import Objective
from ..weighting.draw import GridTimesteps, TrainTimesteps
from .base import rollout_dynamics_registry
from .endpoint import EndpointDynamics


@rollout_dynamics_registry.register("awm")
class AwmDynamics(EndpointDynamics):
    type: Literal["awm"] = "awm"
    objective: Objective = AwmObjective()
    train_timesteps: TrainTimesteps = GridTimesteps(
        count=6, window=0.9, exclude_first=True, mode="stratified"
    )
