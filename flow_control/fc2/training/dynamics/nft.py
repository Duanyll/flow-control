"""Diffusion NFT: endpoints from the `old` policy, trained with `NftObjective`."""

from typing import Literal

from ..objectives.base import Objective
from ..objectives.nft import NftObjective
from ..weighting.draw import ContinuousTimesteps, TrainTimesteps
from .base import rollout_dynamics_registry
from .endpoint import EndpointDynamics


@rollout_dynamics_registry.register("nft")
class NftDynamics(EndpointDynamics):
    type: Literal["nft"] = "nft"
    objective: Objective = NftObjective()
    train_timesteps: TrainTimesteps = ContinuousTimesteps(count=1)
