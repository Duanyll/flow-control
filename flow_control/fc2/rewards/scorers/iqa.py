"""Image quality metrics of `pyiqa <https://github.com/chaofengc/IQA-PyTorch>`_
(PSNR, SSIM, LPIPS, DISTS, NIQE, MUSIQ, ...) as one multi-component reward model.

Requires the ``iqa`` dependency group (``pyiqa``).
"""

import importlib.util
import runpy
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal

import torch
from pydantic import AfterValidator, Field, PrivateAttr, model_validator
from torch import Tensor, nn

from flow_control.fc2.runtime import Config, Row, actor_registry
from flow_control.utils.condition_image import ConditionImage, ConditionImageSpec

from ..base import RewardModel


@cache
def metric_table() -> dict[str, dict[str, Any]]:
    """pyiqa's `DEFAULT_CONFIGS`, read from its file. Labels and weights are
    read on every entry, also where the actor never loads, and importing
    pyiqa loads cv2 (which needs libGL) and every architecture."""
    spec = importlib.util.find_spec("pyiqa")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError(
            "The pyiqa reward model requires the optional iqa dependency group; "
            "install it with `uv sync --group iqa`."
        )
    path = Path(spec.submodule_search_locations[0], "default_model_configs.py")
    return runpy.run_path(str(path))["DEFAULT_CONFIGS"]


def _known_metric(name: str) -> str:
    if name not in metric_table():
        raise ValueError(
            f"Unknown pyiqa metric {name!r}. "
            f"See `pyiqa.list_models()` for available metric names."
        )
    return name


class PyIQAMetricSpec(Config):
    """One pyiqa metric of a `PyIQAReward` battery."""

    name: Annotated[str, AfterValidator(_known_metric)]
    """pyiqa metric id, e.g. ``"psnr"``, ``"lpips"``, ``"musiq"``."""
    label: str | None = None
    """Unique output label. Defaults to `name`; set it when configuring the
    same metric more than once with different parameters."""
    weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    """Aggregation weight (magnitude only; `PyIQAReward.flip_lower_better`
    handles the direction)."""
    params: dict[str, Any] = {}
    """Extra kwargs forwarded to ``pyiqa.create_metric``."""

    @property
    def full_reference(self) -> bool:
        return metric_table()[self.name]["metric_mode"] == "FR"

    @property
    def lower_better(self) -> bool:
        return metric_table()[self.name].get("lower_better", False)


@actor_registry.register("pyiqa")
class PyIQAReward(RewardModel):
    """A battery of pyiqa metrics, one component per metric, labelled by
    `PyIQAMetricSpec.label` or its name.

    Full-reference (FR) metrics compare `clean_image` with the `reference`
    condition image, which must have the same shape. No-reference (NR) metrics
    ignore it, so a battery of NR metrics scores images without ground truth.

    Raw scores stay model-native (PSNR in dB, LPIPS distance, ...), so a
    weighted sum is only meaningful with deliberately chosen normalization and
    weights. With `flip_lower_better` (default), lower-is-better metrics get
    negated weights so the weighted sum is higher-is-better; the components
    are unaffected. Rows are scored one after another.
    """

    type: Literal["pyiqa"] = "pyiqa"
    metrics: tuple[PyIQAMetricSpec, ...] = Field(min_length=1)
    flip_lower_better: bool = True
    reference: ConditionImageSpec = "reference"
    """Condition image of full-reference metrics, e.g. ``"reference[0]"`` or
    ``"control"``; it must have the generated image's shape."""

    _models: list[nn.Module] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def _unique_labels(self) -> "PyIQAReward":
        labels = self.labels
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        if duplicates:
            raise ValueError(
                "PyIQAReward metric labels must be unique; set an explicit label "
                f"for repeated metrics: {duplicates}"
            )
        return self

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(spec.label or spec.name for spec in self.metrics)

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(
            -spec.weight
            if spec.lower_better and self.flip_lower_better
            else spec.weight
            for spec in self.metrics
        )

    @property
    def fields(self) -> frozenset[str]:
        if not any(spec.full_reference for spec in self.metrics):
            return frozenset({"clean_image"})
        return frozenset(
            {"clean_image", ConditionImage.parse(self.reference).image_field}
        )

    def project(self, row: Row) -> tuple[Row]:
        """Check the reference on the sender: an error in `score_batch` would
        end the job."""
        spec = next((spec for spec in self.metrics if spec.full_reference), None)
        if spec is not None:
            image = row["clean_image"]
            reference = ConditionImage.parse(self.reference).image(row)
            if reference.shape != image.shape:
                raise ValueError(
                    f"FR metric {spec.name!r} requires matching shapes, got "
                    f"image {tuple(image.shape)} vs reference {tuple(reference.shape)}"
                )
        return super().project(row)

    def load(self) -> None:
        import pyiqa

        # Built on the device: tensors a metric keeps outside its parameters
        # and buffers stay there while `sleep` moves the rest to the host.
        self._models = [
            pyiqa.create_metric(spec.name, device=self.device, **spec.params)
            for spec in self.metrics
        ]

    def wake(self, use: str) -> None:
        for model in self._models:
            model.to(self.device)

    def sleep(self) -> None:
        for model in self._models:
            model.to("cpu")

    def close(self) -> None:
        self._models = []

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        return [self.score_one(row) for row in rows]

    def score_one(self, row: Row) -> Tensor:
        """`[C]`, one value per metric of the `[1, C, H, W]` image."""
        image = row["clean_image"].float()
        reference = ConditionImage.parse(self.reference)
        scores = []
        for spec, model in zip(self.metrics, self._models, strict=True):
            if spec.full_reference:
                value = model(image, reference.image(row).float())
            else:
                value = model(image)
            scores.append(value.reshape(-1).float())
        return torch.cat(scores)


if __name__ == "__main__":
    import asyncio
    import sys
    from types import ModuleType

    from pydantic import ValidationError
    from rich import print

    # Take classes from the package path; this file runs as a second copy.
    from flow_control.fc2.rewards.base import (
        ActorScorer,
        component_labels,
        component_weights,
        score_all,
    )
    from flow_control.fc2.rewards.scorers import iqa
    from flow_control.fc2.runtime import Entry, Runtime, current

    class _Stub(nn.Module):
        """Stand-ins under pyiqa names: "lpips" is the mean absolute
        difference, "musiq" the mean of the image. Their outputs are `[1, 1]`
        and `[1]`, as pyiqa's vary."""

        def __init__(self, name: str, device: torch.device, scale: float = 1.0):
            super().__init__()
            self.name = name
            self.scale = nn.Parameter(torch.tensor(float(scale), device=device))

        def forward(self, image: Tensor, reference: Tensor | None = None) -> Tensor:
            assert image.device == self.scale.device, "awake on the actor's device"
            if self.name == "lpips":
                assert reference is not None
                return self.scale * (image - reference).abs().mean().reshape(1, 1)
            assert reference is None
            return self.scale * image.mean().reshape(1)

    # The stub stands in for pyiqa, which cannot import where cv2 lacks libGL.
    # The real metric table is read first, from the installed package.
    iqa.metric_table()
    pyiqa = ModuleType("pyiqa")
    vars(pyiqa).update(create_metric=_Stub)
    sys.modules["pyiqa"] = pyiqa

    for bad, message in (
        ({"metrics": []}, "at least 1 item"),
        ({"metrics": [{"name": "no_such_metric"}]}, "Unknown pyiqa metric"),
        ({"metrics": [{"name": "lpips"}, {"name": "lpips"}]}, "labels must be unique"),
        ({"metrics": [{"name": "lpips", "weight": -1}]}, "greater than or equal"),
    ):
        try:
            iqa.PyIQAReward.model_validate(bad)
        except ValidationError as error:
            assert message in str(error), error
        else:
            raise AssertionError(f"{bad} must be rejected")

    battery = iqa.PyIQAReward(
        metrics=(
            iqa.PyIQAMetricSpec(name="lpips", weight=2),
            iqa.PyIQAMetricSpec(name="musiq"),
            iqa.PyIQAMetricSpec(name="lpips", label="lpips_x3", params={"scale": 3}),
        ),
        reference="reference[1]",
        micro_batch_size=2,
    )
    assert battery.labels == ("lpips", "musiq", "lpips_x3")
    assert battery.weights == (-2.0, 1.0, -1.0)
    assert battery.model_copy(update={"flip_lower_better": False}).weights == (2, 1, 1)
    assert battery.fields == {"clean_image", "reference_images"}
    nr = iqa.PyIQAReward(metrics=(iqa.PyIQAMetricSpec(name="niqe"),))
    assert nr.fields == {"clean_image"} and nr.weights == (-1.0,)

    class _Check(Entry):
        async def main(self) -> None:
            actor = current().actors["iqa"]
            assert isinstance(actor, iqa.PyIQAReward)
            generator = torch.Generator().manual_seed(0)
            rows = []
            for size in ((32, 48), (40, 40), (24, 64)):
                image = torch.rand(1, 3, *size, generator=generator)
                other = torch.rand(1, 3, *size, generator=generator)
                rows.append(
                    Row(
                        clean_image=image,
                        reference_images=(torch.zeros(1, 3, 2, 2), other),
                        prompt="unused",
                    )
                )
            together = torch.stack(
                await asyncio.gather(*(actor.score(row) for row in rows))
            )
            for row, scores in zip(rows, together, strict=True):
                l1 = (row["clean_image"] - row["reference_images"][1]).abs().mean()
                expected = torch.stack([l1, row["clean_image"].mean(), 3 * l1])
                torch.testing.assert_close(scores, expected)
            # The reference is checked on the sender, before any device work.
            for row, error in (
                (
                    rows[0] | {"reference_images": (rows[1]["clean_image"],) * 2},
                    "shapes",
                ),
                (rows[0].without("reference_images"), "not a list"),
            ):
                try:
                    await actor.score(row)
                except (ValueError, TypeError) as caught:
                    assert error in str(caught), caught
                else:
                    raise AssertionError(f"{error} must raise on the caller")
            scorer = [ActorScorer(actor="iqa", weight=0.5)]
            assert component_labels(scorer) == (
                "iqa/lpips",
                "iqa/musiq",
                "iqa/lpips_x3",
            )
            assert component_weights(scorer) == (-1.0, 0.5, -0.5)
            raw, _ = await score_all(scorer, rows[0])
            torch.testing.assert_close(raw, tuple(together[0].tolist()))

    Runtime(actors={"iqa": battery}, entry=_Check(), device="cpu").run()
    print(
        "[green]pyiqa: labels, flipped weights, validation errors, a tuple-valued"
        " reference checked on the sender, batched scores per metric[/green]"
    )
