"""What a training entry reports about a ranked prompt batch and an update."""

from collections.abc import Mapping

from flow_control.fc2.observability import events
from flow_control.fc2.rollouts import BaseRolloutProgram
from flow_control.fc2.runtime import current
from flow_control.utils.logging import get_logger

from .ranking import Ranking

logger = get_logger(__name__)


def report_ranking(
    program: BaseRolloutProgram, ranking: Ranking, step: int, log_step: int
) -> None:
    """Every entry calls this with the same global columns once prompt batch
    `step` is ranked. `log_step` counts the optimizer updates before it."""
    reward = float(ranking.batch.combined.mean())
    events.metrics(log_step, {"rollout/reward_mean": reward})
    if current().world.entries.rank == 0:
        logger.info(
            "batch %d  rows %d  trained %d  reward %.6g",
            step,
            len(ranking.batch.rewards),
            int(ranking.loss_weights.count_nonzero()),
            reward,
        )


def report_update(
    step: int, steps: int, metrics: Mapping[str, float], log_step: int | None = None
) -> None:
    """Every entry calls this with the same global means after an update.

    `step` of `steps` is the entry's progress. A rollout entry counts prompt
    batches there and takes several updates per batch, so it passes the count
    of completed updates as `log_step`.
    """
    at = step if log_step is None else log_step
    events.metrics(at, {f"train/{name}": value for name, value in metrics.items()})
    if current().world.entries.rank == 0:
        update = "" if log_step is None else f"  update {log_step}"
        logger.info(
            "step %d/%d%s  train/loss %.7g", step, steps, update, metrics["loss"]
        )
