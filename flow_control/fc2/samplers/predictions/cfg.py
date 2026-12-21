"""Classifier-free guidance between a conditional and a negative branch."""

import asyncio
from typing import Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import BasePrediction, Predict, Prediction, Velocity, prediction_registry
from .model import ModelPrediction


@prediction_registry.register("cfg")
class CfgPrediction(BasePrediction):
    type: Literal["cfg"] = "cfg"
    scale: float = 1.0
    prediction: Prediction = ModelPrediction()
    negative: Prediction | None = None
    """The negative branch. None evaluates `prediction` there too."""
    negative_condition: Literal["negative", "positive"] = "negative"
    """`positive` evaluates the row itself under `negative` (autoguidance
    between variants)."""
    renorm: bool = False
    """Rescale each token of the guided velocity by `|cond| / |guided|`."""
    renorm_eps: float = 1e-8
    renorm_min: float = 0.0
    renorm_max: float | None = 1.0
    """Cap of the per-token renorm factor. None rescales every token."""

    def guided(self) -> bool:
        """Whether the negative branch runs at all."""
        return self.scale != 1

    def guide(self, row: Row, cond: Tensor, neg: Tensor) -> Tensor:
        combined = neg + (cond - neg) * self.scale
        if self.renorm:
            cond_norm = torch.norm(cond, dim=2, keepdim=True)
            norm = torch.norm(combined, dim=2, keepdim=True)
            combined = combined * (cond_norm / (norm + self.renorm_eps)).clamp(
                min=self.renorm_min, max=self.renorm_max
            )
        return combined

    @property
    def extra_inputs(self) -> set[str]:
        if not self.guided():
            return self.prediction.extra_inputs
        fields = super().extra_inputs
        if self.negative_condition == "negative":
            fields.add("negative")
        return fields

    def start(self, velocity: Velocity) -> Predict:
        pos = self.prediction.start(velocity)
        if not self.guided():
            return pos
        neg = (self.negative or self.prediction).start(velocity)

        async def predict(row: Row) -> Tensor:
            other = row
            if self.negative_condition == "negative":
                if "negative" not in row:
                    raise ValueError(
                        f"{self.type} needs negative conditions. Enable save_negative "
                        "on the processor."
                    )
                other = row.without("negative") | row["negative"].without("guidance")
            async with asyncio.TaskGroup() as tasks:
                a = tasks.create_task(pos(row))
                b = tasks.create_task(neg(other))
            return self.guide(row, a.result(), b.result())

        return predict


@prediction_registry.register("cfg_pp")
class CfgPlusPlusPrediction(CfgPrediction):
    """First-order CFG++: guide, then keep the mean of the enclosing step by
    scaling the guidance with the `kappa` its transition puts in the row."""

    type: Literal["cfg_pp"] = "cfg_pp"

    def guided(self) -> bool:
        return True

    def guide(self, row: Row, cond: Tensor, neg: Tensor) -> Tensor:
        if "kappa" not in row:
            raise ValueError(
                "cfg_pp needs an enclosing euler or ddim step: only their "
                "transitions put the step's kappa in the row."
            )
        return neg + row["kappa"] * (super().guide(row, cond, neg) - neg)


if __name__ == "__main__":
    from pydantic import TypeAdapter
    from rich import print

    from flow_control.fc2.samplers.base import Prediction as PredictionField

    # Per-token velocities: the guided token's norm is capped at the
    # conditional one's, and CFG++ moves the guidance by the step's kappa.
    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        assert row["guidance"] == 0
        return row["prompt_embeds"] * row["sigma"]

    cond = torch.tensor([[[3.0, 4.0], [0.3, 0.4]]])
    neg = torch.tensor([[[0.0, 0.0], [0.6, 0.8]]])
    row = Row(
        prompt_embeds=cond,
        negative={"prompt_embeds": neg, "guidance": 9},
        guidance=0,
        sigma=1.0,
    )
    guided = neg + 2.5 * (cond - neg)
    codec = TypeAdapter(PredictionField)
    plain = codec.validate_python(2.5)
    assert isinstance(plain, CfgPrediction)
    torch.testing.assert_close(asyncio.run(plain.start(velocity)(row)), guided)
    renorm = codec.validate_python({"type": "cfg", "scale": 2.5, "renorm": True})
    capped = asyncio.run(renorm.start(velocity)(row))
    # The first token grows to 12.5 and is scaled back to norm 5. The second
    # flips to norm 0.25, below its conditional 0.5, and the cap keeps it.
    torch.testing.assert_close(capped[0, 0], guided[0, 0] * 5 / 12.5)
    torch.testing.assert_close(capped[0, 1], guided[0, 1])
    unbounded = codec.validate_python(
        {"type": "cfg", "scale": 2.5, "renorm": True, "renorm_max": None}
    )
    restored = asyncio.run(unbounded.start(velocity)(row))
    torch.testing.assert_close(restored.norm(dim=2), cond.norm(dim=2))

    pp = codec.validate_python({"type": "cfg_pp", "scale": 1})
    assert isinstance(pp, CfgPlusPlusPrediction) and "negative" in pp.extra_inputs
    assert codec.validate_json(codec.dump_json(pp)) == pp
    # Scale 1 still runs both branches: neg + kappa (cond - neg).
    stepped = asyncio.run(pp.start(velocity)(row | {"kappa": 0.5}))
    torch.testing.assert_close(stepped, neg + 0.5 * (cond - neg))
    try:
        asyncio.run(pp.start(velocity)(row))
    except ValueError as error:
        assert "enclosing euler or ddim" in str(error), error
    else:
        raise AssertionError("cfg_pp outside a step with kappa must be rejected")
    print("[green]cfg: renorm cap, unbounded renorm and cfg_pp's kappa ok[/green]")
