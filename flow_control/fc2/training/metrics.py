"""What a training entry reports about a ranked prompt batch and an update."""

from collections.abc import Mapping

from flow_control.fc2.observability import events
from flow_control.fc2.rollouts import BaseRolloutProgram
from flow_control.fc2.runtime import current
from flow_control.utils.logging import get_logger

from .ranking import Ranking

logger = get_logger(__name__)


def report_ranking(program: BaseRolloutProgram, ranking: Ranking, step: int) -> None:
    """Every entry calls this with the same global columns once a prompt batch
    is ranked."""
    reward = float(ranking.batch.combined.mean())
    events.metrics(step, {"rollout/reward_mean": reward})
    if current().world.entries.rank == 0:
        logger.info(
            "batch %d  rows %d  trained %d  reward %.6g",
            step,
            len(ranking.batch.rewards),
            sum(ranking.counts),
            reward,
        )


def report_update(step: int, steps: int, metrics: Mapping[str, float]) -> None:
    """Every entry calls this with the same global means after an update."""
    events.metrics(step, {f"train/{name}": value for name, value in metrics.items()})
    if current().world.entries.rank == 0:
        logger.info("step %d/%d  train/loss %.7g", step, steps, metrics["loss"])
