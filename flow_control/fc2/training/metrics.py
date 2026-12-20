"""What a training entry reports about a ranked prompt batch and an update."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from flow_control.fc2.observability import events
from flow_control.fc2.rewards.profile import reduce_reward_profiles
from flow_control.fc2.rollouts import BaseRolloutProgram
from flow_control.fc2.runtime import current
from flow_control.utils.logging import get_logger

from .ranking import Ranking

logger = get_logger(__name__)


def timing_metrics(
    description: str, elapsed: float, count: float, prefix: str
) -> dict[str, float]:
    """`<prefix>/<slug>_elapsed_s` of a phase and, for a positive duration,
    `<prefix>/<slug>_items_per_s` of the `count` items it handled. A timing is
    a rank's own measurement: report it with `events.metrics(..., local=True)`."""
    slug = re.sub(r"\W+", "_", description.strip().lower()).strip("_")
    metrics = {f"{prefix}/{slug}_elapsed_s": elapsed}
    if elapsed > 0:
        metrics[f"{prefix}/{slug}_items_per_s"] = count / elapsed
    return metrics


def reward_metrics(
    rewards: Tensor,
    raw: Tensor,
    weights: Tensor,
    labels: Sequence[str],
    prefix: str,
    prompt_ids: Tensor | None = None,
) -> dict[str, float]:
    """Statistics of `[N, C]` scored rows: mean and population std of the
    weighted reward, and of each raw and normalized component.

    With `prompt_ids`, also `reward_group_std` and `raw/<label>_group_std`:
    the mean over prompts of the std within each prompt's rows. That is the
    spread group-relative advantages see, where a collapse of diversity shows
    while the std over the batch holds.
    """
    groups = (
        [] if prompt_ids is None else [prompt_ids == g for g in prompt_ids.unique()]
    )

    def group_std(values: Tensor) -> float:
        return float(torch.stack([values[g].std(correction=0) for g in groups]).mean())

    combined = (rewards * weights).sum(-1)
    metrics = {
        f"{prefix}/reward_mean": float(combined.mean()),
        f"{prefix}/reward_std": float(combined.std(correction=0)),
    }
    if groups:
        metrics[f"{prefix}/reward_group_std"] = group_std(combined)
    for i, label in enumerate(labels):
        metrics[f"{prefix}/raw/{label}_mean"] = float(raw[:, i].mean())
        metrics[f"{prefix}/raw/{label}_std"] = float(raw[:, i].std(correction=0))
        if groups:
            metrics[f"{prefix}/raw/{label}_group_std"] = group_std(raw[:, i])
        metrics[f"{prefix}/normalized/{label}_mean"] = float(rewards[:, i].mean())
        metrics[f"{prefix}/normalized/{label}_std"] = float(
            rewards[:, i].std(correction=0)
        )
    return metrics


def _raw(ranking: Ranking) -> Tensor:
    # `rank_rows` always fills the raw columns.
    batch = ranking.batch
    return batch.rewards if batch.raw is None else batch.raw


def report_ranking(
    program: BaseRolloutProgram,
    ranking: Ranking,
    step: int,
    log_step: int,
    timings: Mapping[str, float],
) -> None:
    """Every entry calls this with the same global columns once prompt batch
    `step` is ranked. `log_step` counts the optimizer updates before it.

    `ranking.payloads` are the entries' reward profiles, so every entry
    reduces the same `profile/reward/*`. `timings` are this rank's own
    measurements of the batch.
    """
    batch = ranking.batch
    metrics = {
        **reward_metrics(
            batch.rewards,
            _raw(ranking),
            batch.weights,
            program.labels,
            "rollout",
            batch.prompt_ids,
        ),
        "rollout/adv_abs_mean": float(ranking.advantages.values.abs().mean()),
        "rollout/trained_fraction": float((ranking.loss_weights > 0).float().mean()),
        # From every entry's rows, so an entry that returned none knows it too.
        "rollout/policy_lag": float(step - min(ranking.policy_versions)),
        **reduce_reward_profiles(ranking.payloads),
    }
    events.metrics(log_step, metrics)
    events.metrics(log_step, timings, local=True)
    if current().world.entries.rank == 0:
        logger.info(
            "batch %d  rows %d  trained %d  reward %.6g",
            step,
            len(batch.rewards),
            int(ranking.loss_weights.count_nonzero()),
            metrics["rollout/reward_mean"],
        )


def rollout_records(
    program: BaseRolloutProgram, ranking: Ranking, log_step: int
) -> list[dict[str, Any]]:
    """One record per row of the ranked batch, in entry order: its key, raw
    and normalized components by label, the component weights, the combined
    reward, the advantage and the loss weight."""
    batch = ranking.batch
    labels = program.labels
    weights = batch.weights.tolist()
    columns = zip(
        ranking.keys,
        _raw(ranking).tolist(),
        batch.rewards.tolist(),
        batch.combined.tolist(),
        ranking.advantages.values.tolist(),
        ranking.loss_weights.tolist(),
        strict=True,
    )
    return [
        {
            "step": log_step,
            "key": key,
            "raw": dict(zip(labels, raw, strict=True)),
            "normalized": dict(zip(labels, normalized, strict=True)),
            "weights": weights,
            "combined": combined,
            "advantage": advantage,
            "loss_weight": loss_weight,
        }
        for key, raw, normalized, combined, advantage, loss_weight in columns
    ]


def report_update(
    step: int,
    steps: int,
    metrics: Mapping[str, float],
    log_step: int | None = None,
    timings: Mapping[str, float] | None = None,
) -> None:
    """Every entry calls this with the same global means after an update.

    `step` of `steps` is the entry's progress. A rollout entry counts prompt
    batches there and takes several updates per batch, so it passes the count
    of completed updates as `log_step`. A metric named with a namespace
    (`probe/drift`) keeps it; the others go under `train/`. `timings` are this
    rank's own measurements.
    """
    at = step if log_step is None else log_step
    events.metrics(
        at,
        {
            name if "/" in name else f"train/{name}": value
            for name, value in metrics.items()
        },
    )
    if timings:
        events.metrics(at, timings, local=True)
    if current().world.entries.rank == 0:
        update = "" if log_step is None else f"  update {log_step}"
        logger.info(
            "step %d/%d%s  train/loss %.7g", step, steps, update, metrics["loss"]
        )


if __name__ == "__main__":
    from pathlib import Path
    from types import SimpleNamespace
    from typing import Literal, cast

    from rich import print

    from flow_control.fc2.rewards.profile import RewardProfile
    from flow_control.fc2.rollouts import Advantages, RewardBatch
    from flow_control.fc2.runtime import Entry, Row, Runtime

    assert timing_metrics("Rollout", 2.0, 6, "profile/rollout") == {
        "profile/rollout/rollout_elapsed_s": 2.0,
        "profile/rollout/rollout_items_per_s": 3.0,
    }
    assert timing_metrics(" Validating / 2 ", 0.0, 4, "p") == {
        "p/validating_2_elapsed_s": 0.0
    }

    # Two prompts of three and one rows, two components, one loss weight 0.
    g = torch.Generator().manual_seed(3)
    rewards = torch.rand(4, 2, generator=g)
    raw = 10 * rewards + 1
    weights = torch.tensor([0.75, 0.25])
    ids = torch.tensor([0, 0, 0, 1])
    stats = reward_metrics(rewards, raw, weights, ("a", "b"), "val", ids)
    combined = rewards @ weights
    assert abs(stats["val/reward_mean"] - float(combined.mean())) < 1e-6
    # The one-row prompt has no spread, so the group std halves the first's.
    half = float(combined[:3].std(correction=0)) / 2
    assert abs(stats["val/reward_group_std"] - half) < 1e-6, stats
    assert abs(stats["val/raw/b_std"] - 10 * stats["val/normalized/b_std"]) < 1e-5
    assert "val/reward_group_std" not in reward_metrics(
        rewards, raw, weights, ("a", "b"), "val"
    )

    def advantages(batch: RewardBatch) -> Advantages:
        return Advantages(batch.combined - 0.5, (batch.combined > 0.3).float())

    program = cast(
        BaseRolloutProgram,
        SimpleNamespace(
            labels=("a", "b"),
            weights=(0.75, 0.25),
            advantage_fields=(),
            advantages=advantages,
        ),
    )
    seen: list[tuple[int, dict[str, float], bool]] = []

    class _Seen(events.Sink):
        def metrics(self, step: int, values: Mapping[str, float], local: bool) -> None:
            seen.append((step, dict(values), local))

    class _Check(Entry):
        type: Literal["metrics-check"] = "metrics-check"

        async def main(self) -> None:
            from flow_control.fc2.training.ranking import rank_rows

            rows = [
                Row(
                    key=f"k{i}",
                    prompt_id=int(ids[i]),
                    policy_version=2,
                    reward=tuple(rewards[i].tolist()),
                    reward_raw=tuple(raw[i].tolist()),
                )
                for i in range(4)
            ]
            profile = RewardProfile([0.0, 1.0], [2.0, 4.0])
            ranking = await rank_rows(program, rows, profile.local_payload())
            async with events.recording(_Seen()):
                report_ranking(program, ranking, 3, 7, {"profile/t_s": 1.5})
                report_update(4, 9, {"loss": 0.5, "probe/drift": 0.1}, 8)
            (_, rollout, _), (_, local, is_local), (at, update, _) = seen
            expected = reward_metrics(rewards, raw, weights, ("a", "b"), "rollout", ids)
            assert {k: rollout[k] for k in expected} == expected, rollout
            trained = float((combined > 0.3).float().mean())
            assert rollout["rollout/trained_fraction"] == trained
            assert rollout["rollout/policy_lag"] == 1.0
            assert rollout["profile/reward/count"] == 2.0
            assert rollout["profile/reward/max_in_flight"] == 2.0
            assert is_local and local == {"profile/t_s": 1.5}
            assert at == 8 and update == {"train/loss": 0.5, "probe/drift": 0.1}
            (record,) = rollout_records(program, ranking, 7)[3:]
            assert record["key"] == "k3" and record["step"] == 7
            assert record["raw"] == dict(zip("ab", raw[3].tolist(), strict=True))
            assert record["loss_weight"] == float(combined[3] > 0.3)

    Runtime(device="cpu", entry=_Check()).run()
    print(
        f"[green]{Path(__file__).name}: rollout, timing and update metrics ok[/green]"
    )
