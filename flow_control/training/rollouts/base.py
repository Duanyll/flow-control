"""Rollout programs (``docs/training/rollouts.md``).

A rollout program (``rollout.type``) turns one prompt into its K scored
rollouts. :meth:`BaseRollout.sample` makes every model call of the group and
returns whatever :meth:`BaseRollout.score` needs; ``score`` calls rewards only
and returns the rows the trainer trains on, their ``reward_raw`` / ``reward``
(``[C]`` on :attr:`BaseRollout.labels`, CPU) written by :func:`write`.
:meth:`BaseRollout.advantages` turns the batch's gathered rewards into advantages.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor

from flow_control.rewards.base import Scorers
from flow_control.samplers.node import Row
from flow_control.samplers.trajectory import Trajectory
from flow_control.utils.registry import Registry, RegistryUnion

if TYPE_CHECKING:
    from flow_control.training.rollouts.runner import RewardContext, SampleContext


class BaseRollout[G](BaseModel):
    """A rollout program; ``G`` is what :meth:`sample` hands to :meth:`score`."""

    # Built at first use, so the schema sees the judges and scorers that plugins
    # register after this module is imported.
    model_config = ConfigDict(extra="forbid", defer_build=True)

    type: str
    sampler: Trajectory
    """The policy sampler: ``ctx.rollouts()`` samples with it."""
    reward: Scorers = Field(default_factory=lambda: Scorers([]))
    """Scorers on every policy rollout."""

    @property
    def labels(self) -> list[str]:
        """The reward components the advantage and the logs see."""
        return self.reward.labels

    @property
    def weights(self) -> list[float]:
        """Per-component weights of the advantage; 0 logs a component only."""
        return self.reward.weights

    @property
    def advantage_fields(self) -> set[str]:
        """Row fields :meth:`advantages` reads; the trainer gathers them from every
        rank with ``all_gather_object``, so they hold plain Python values."""
        return set()

    def members_per_prompt(self, k: int) -> int:
        """Rows :meth:`sample` returns per prompt when the trainer asks for ``k``
        rollouts: ``k`` unless the program adds members of its own (anchors sampled
        under another variant, say), which the trainer's epoch arithmetic must count."""
        return k

    def advantages(
        self,
        rewards: Tensor,
        prompt_ids: Tensor,
        weights: Tensor,
        fields: dict[str, list[Any]],
    ) -> "Tensor | Advantages":
        """``[B]`` advantages of the batch, all ranks' rollouts in rank order,
        as a tensor or as :class:`Advantages` when some rows are not to be
        trained on.

        *rewards* ``[B, C]`` are the rows' ``reward`` (normalized, unweighted),
        *prompt_ids* ``[B]`` the prompt of each, *weights* ``[C]`` the trainer's
        ``_reward_weights()`` (:attr:`weights` plus any column a trainer appends),
        ``fields[name]`` the B values of ``row[name]`` for each
        :attr:`advantage_fields` entry. Default: :func:`per_prompt_advantages`
        over the std of the whole batch.
        """
        return per_prompt_advantages(rewards, prompt_ids, weights)

    async def sample(self, ctx: "SampleContext", /) -> G:
        """Every model call of the group."""
        raise NotImplementedError(f"{type(self).__name__} does not implement sample().")

    async def score(self, ctx: "RewardContext", group: G, /) -> list[Row]:
        """Rewards only: the rows to train on, their rewards set by :func:`write`."""
        raise NotImplementedError(f"{type(self).__name__} does not implement score().")


@dataclass(slots=True)
class Advantages:
    """A program's advantages with the rows it excludes from training."""

    values: Tensor
    """``[B]`` the advantage of every row."""
    loss_weights: Tensor | None = None
    """``[B]`` in ``[0, 1]``, the share of its loss each row contributes; None
    for all ones. The trainer writes it to the row as
    :data:`~flow_control.data.LOSS_WEIGHT`. An advantage of 0 is a row the
    objective still trains on (under NFT a pull to the old policy, under SIFR
    the trust region); a weight of 0 is a row it does not: the row is forwarded
    like any other, so every rank keeps equal item counts, and contributes
    nothing."""


def as_advantages(result: "Tensor | Advantages") -> Advantages:
    """What :meth:`BaseRollout.advantages` returned, as :class:`Advantages`."""
    if not isinstance(result, Advantages):
        return Advantages(values=result)
    weights = result.loss_weights
    if weights is not None and weights.shape != result.values.shape:
        raise ValueError(
            "Advantages.loss_weights must hold one value per row; got shape "
            f"{tuple(weights.shape)} for {tuple(result.values.shape)} rows."
        )
    if weights is not None and (weights.min() < 0 or weights.max() > 1):
        raise ValueError(
            "Advantages.loss_weights must lie in [0, 1]; got values in "
            f"[{weights.min().item():.4g}, {weights.max().item():.4g}]."
        )
    return result


# Members register at their definition sites via ``@rollout_registry.register(tag)``.
rollout_registry: Registry[BaseRollout] = Registry("rollout", base=BaseRollout)

Rollout = Annotated[BaseRollout, RegistryUnion(rollout_registry, "type")]


def per_prompt_advantages(
    rewards: Tensor,
    prompt_ids: Tensor,
    weights: Tensor,
    use_global_std: bool = True,
    eps: float = 1e-4,
) -> Tensor:
    """The combined reward centred within each prompt's group, over the std of
    the whole batch (*use_global_std*) or of the group (GRPO)."""
    # Combine components first: [B, C] → [B]
    combined = (rewards * weights).sum(dim=-1)

    advantages = torch.zeros_like(combined)
    unique_ids = prompt_ids.unique()

    global_std = combined.std(correction=0) + eps

    for pid in unique_ids:
        mask = prompt_ids == pid
        group_rewards = combined[mask]
        group_mean = group_rewards.mean()
        if use_global_std:
            advantages[mask] = (group_rewards - group_mean) / global_std
        else:
            group_std = group_rewards.std(correction=0) + eps
            advantages[mask] = (group_rewards - group_mean) / group_std

    return advantages


def global_advantages(
    rewards: Tensor, prompt_ids: Tensor, weights: Tensor, eps: float = 1e-4
) -> Tensor:
    """The combined reward standardised over the whole batch: (r - mean) / (std + eps)."""
    # Combine components first: [B, C] → [B]
    combined = (rewards * weights).sum(dim=-1)

    mean = combined.mean()
    std = combined.std(correction=0) + eps
    return (combined - mean) / std


def gdpo_advantages(
    rewards: Tensor, prompt_ids: Tensor, weights: Tensor, eps: float = 1e-4
) -> Tensor:
    """GDPO: each reward component standardised within its prompt group, then
    combined with the weights and standardised over the batch.

    This prevents a dominant component from overwhelming others when using
    multi-component rewards (several scorers, or one with several components
    such as UnifiedRewardScorer).
    """
    # rewards: [B, C], weights: [C], prompt_ids: [B]
    B, C = rewards.shape
    normalized = torch.zeros_like(rewards)
    unique_ids = prompt_ids.unique()

    for i in range(C):
        for pid in unique_ids:
            mask = prompt_ids == pid
            group = rewards[mask, i]
            mean = group.mean()
            std = group.std(correction=0) + eps
            normalized[mask, i] = (group - mean) / std

    # Weighted combination: [B, C] → [B]
    pre_bn = (normalized * weights).sum(dim=-1)

    # Batch normalization
    mean = pre_bn.mean()
    std = pre_bn.std(correction=0) + eps
    return (pre_bn - mean) / std


def write(rows: list[Row], raw: Tensor, normalized: Tensor) -> None:
    """Set each row's ``reward_raw`` / ``reward`` to its ``[C]`` row of the ``[N, C]``
    *raw* / *normalized*, float on CPU."""
    raw, normalized = raw.detach().float().cpu(), normalized.detach().float().cpu()
    for row, r, n in zip(rows, raw, normalized, strict=True):
        row["reward_raw"], row["reward"] = r, n


@rollout_registry.register("pointwise")
class PointwiseRollout(BaseRollout[list[Row]]):
    """Every rollout scored on its own by :attr:`reward`."""

    type: Literal["pointwise"] = "pointwise"
    advantage: Literal["per_prompt", "global", "gdpo"] = "per_prompt"
    """``per_prompt``: the combined reward centred within the prompt's group
    (:func:`per_prompt_advantages`); ``global``: standardised over the batch
    (:func:`global_advantages`); ``gdpo``: every component standardised within
    its group before the weights combine them (:func:`gdpo_advantages`)."""
    use_global_std: bool = True
    """``per_prompt``: divide by the std of the whole batch; False: by the
    group's own std (GRPO)."""
    eps: float = 1e-4
    """Added to every std the advantage divides by."""

    @model_validator(mode="after")
    def _has_scorers(self) -> Self:
        # Subclasses (round_robin) bring components of their own.
        if type(self) is PointwiseRollout and not self.reward:
            raise ValueError("`pointwise` needs at least one scorer in `reward`.")
        return self

    def advantages(
        self,
        rewards: Tensor,
        prompt_ids: Tensor,
        weights: Tensor,
        fields: dict[str, list[Any]],
    ) -> Tensor:
        if self.advantage == "per_prompt":
            return per_prompt_advantages(
                rewards, prompt_ids, weights, self.use_global_std, self.eps
            )
        if self.advantage == "global":
            return global_advantages(rewards, prompt_ids, weights, self.eps)
        return gdpo_advantages(rewards, prompt_ids, weights, self.eps)

    async def sample(self, ctx: "SampleContext") -> list[Row]:
        return await ctx.rollouts()

    async def score(self, ctx: "RewardContext", rows: list[Row]) -> list[Row]:
        raw = await self.reward.score(ctx, rows)
        write(rows, raw, self.reward.normalize(raw))
        return rows


if __name__ == "__main__":
    from einops import rearrange, repeat
    from rich import print

    g = torch.Generator().manual_seed(42)
    G, K, C = 3, 4, 3  # 3 prompts x 4 rollouts, 3 components
    rewards = torch.randn(G * K, C, generator=g)
    weights = torch.tensor([0.4, 0.3, 0.3])
    prompt_ids = repeat(torch.arange(G), "g -> (g k)", k=K)
    combined = (rewards * weights).sum(-1)
    grouped = rearrange(combined, "(g k) -> g k", k=K)
    centred = rearrange(grouped - grouped.mean(1, keepdim=True), "g k -> (g k)")
    perm = torch.randperm(G * K, generator=g)

    # per_prompt: centred within the group, over the batch std or the group's own.
    adv = per_prompt_advantages(rewards, prompt_ids, weights)
    assert torch.allclose(adv, centred / (combined.std(correction=0) + 1e-4)), adv
    own = per_prompt_advantages(rewards, prompt_ids, weights, use_global_std=False)
    group_std = repeat(grouped.std(1, correction=0), "g -> (g k)", k=K)
    assert torch.allclose(own, centred / (group_std + 1e-4)), own
    # Groups are found by id, not position: shuffling the rows shuffles the advantages.
    shuffled = per_prompt_advantages(rewards[perm], prompt_ids[perm], weights)
    assert torch.allclose(shuffled, adv[perm]), (shuffled, adv[perm])

    # global: standardised over the batch, blind to the prompts.
    adv = global_advantages(rewards, prompt_ids, weights)
    assert abs(adv.mean()) < 1e-6 and abs(adv.std(correction=0) - 1) < 1e-3, adv

    # gdpo: blind to a component's per-group offset and scale (up to eps), unlike
    # per_prompt.
    adv = gdpo_advantages(rewards, prompt_ids, weights, eps=1e-9)
    distorted = rewards.clone()
    offsets = repeat(torch.arange(G) * 7.0, "g -> (g k)", k=K)
    distorted[:, 0] = 100 * rewards[:, 0] + offsets
    assert torch.allclose(
        gdpo_advantages(distorted, prompt_ids, weights, eps=1e-9), adv
    )
    assert not torch.allclose(
        per_prompt_advantages(distorted, prompt_ids, weights, eps=1e-9), adv, atol=1e-2
    )
    # One component: GRPO's group-std advantage, standardised over the batch.
    one = torch.ones(1)
    pre = per_prompt_advantages(rewards[:, :1], prompt_ids, one, use_global_std=False)
    want = (pre - pre.mean()) / (pre.std(correction=0) + 1e-4)
    assert torch.allclose(gdpo_advantages(rewards[:, :1], prompt_ids, one), want)

    # PointwiseRollout picks the estimator and passes its options.
    for option, estimator in (
        ("per_prompt", per_prompt_advantages),
        ("global", global_advantages),
        ("gdpo", gdpo_advantages),
    ):
        program = PointwiseRollout.model_construct(advantage=option, eps=0.5)
        got = program.advantages(rewards, prompt_ids, weights, {})
        assert torch.equal(got, estimator(rewards, prompt_ids, weights, eps=0.5))
    grpo = PointwiseRollout.model_construct(use_global_std=False)
    assert torch.equal(grpo.advantages(rewards, prompt_ids, weights, {}), own)

    # as_advantages: a bare tensor trains every row; weights must fit the rows.
    plain = as_advantages(adv)
    assert plain.values is adv and plain.loss_weights is None
    kept = torch.ones(G * K)
    kept[0] = 0.0
    assert as_advantages(Advantages(adv, kept)).loss_weights is kept
    for bad in (torch.ones(G * K - 1), torch.full((G * K,), 2.0)):
        try:
            as_advantages(Advantages(adv, bad))
        except ValueError as exc:
            print(f"[green]rejected:[/] {exc}")
        else:
            raise AssertionError(f"loss_weights {bad.shape} must be rejected")

    print("[green]rollouts.base self-test passed[/green]")
