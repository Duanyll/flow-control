"""Put the weights of a training snapshot into an actor that does not train."""

from pathlib import Path

import torch

from flow_control.fc2.models import VariantsMixin
from flow_control.fc2.runtime import current, op

from . import single


@op.world
def load_weights(actor: str, path: str) -> None:
    """Replace the mutable weights of `actor` with those of the `.pt` snapshot
    at `path`, on every rank that hosts it.

    Every entry awaits the same call under a placement that wakes the actor.
    No sampling of the actor may be in flight: forwards launched before the
    call use the old weights, later ones the new.
    """
    rt = current()
    model = rt.actors[actor]
    if not isinstance(model, VariantsMixin):
        raise TypeError(f"Actor {actor!r} has no variant weights to load")
    if rt.world.rank not in rt.targets(model):
        return
    rt.require(model)
    saved = single.read(Path(path))["model"]["parameters"]
    weights = model.checkpoint_weights()
    if saved.keys() != weights.keys():
        missing = sorted(weights.keys() - saved.keys())[:3]
        extra = sorted(saved.keys() - weights.keys())[:3]
        raise ValueError(
            f"Snapshot {path} does not match the variants of {actor!r}: "
            f"missing {missing}, unexpected {extra}"
        )
    with torch.no_grad():
        for name, parameter in weights.items():
            parameter.copy_(saved[name])
    model.weights_changed()
