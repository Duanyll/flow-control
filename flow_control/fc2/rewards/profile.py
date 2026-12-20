"""When the reward requests of one prompt batch were issued and when they returned."""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RewardProfile:
    """The `RequestRecorder` of one entry's prompt programs of one batch.

    Shows whether the scorers and judges keep up with sampling. Both stamps
    are taken on the loop thread: the submit stamp as a request is issued, the
    done stamp as it returns or raises. One entry per request (each scorer
    call, each judge order), so counts and throughput are requests, not rows.
    """

    submit: list[float] = field(default_factory=list)
    """`perf_counter` at each submission."""
    done: list[float] = field(default_factory=list)
    """`perf_counter` at each return, 0.0 while the request is in flight."""

    def on_submit(self) -> int:
        self.submit.append(time.perf_counter())
        self.done.append(0.0)
        return len(self.submit) - 1

    def on_done(self, index: int) -> None:
        self.done[index] = time.perf_counter()

    def timestamps(self) -> dict[str, list[float]]:
        return {"submit": list(self.submit), "done": list(self.done)}

    def local_payload(self) -> dict[str, Any]:
        """This entry's share of `reduce_reward_profiles`: the latencies, spans
        and peak concurrency of the requests that returned."""
        pairs = [(s, d) for s, d in zip(self.submit, self.done, strict=True) if d > 0]
        if not pairs:
            return {
                "latencies": [],
                "produce_span_s": 0.0,
                "reward_span_s": 0.0,
                "tail_wait_s": 0.0,
                "max_in_flight": 0,
                "count": 0,
            }
        submits = [s for s, _ in pairs]
        dones = [d for _, d in pairs]
        return {
            "latencies": [d - s for s, d in pairs],
            "produce_span_s": max(submits) - min(submits),
            "reward_span_s": max(dones) - min(submits),
            "tail_wait_s": max(0.0, max(dones) - max(submits)),
            "max_in_flight": _max_in_flight(submits, dones),
            "count": len(pairs),
        }


def _max_in_flight(submits: list[float], dones: list[float]) -> int:
    """+1 at each submission, -1 at each return; a return at the same time
    as a submission counts first."""
    events = sorted([(t, 1) for t in submits] + [(t, -1) for t in dones])
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


def _percentile(values: list[float], q: float) -> float:
    """Linearly interpolated percentile, `q` in [0, 100], of a sorted list."""
    if not values:
        return 0.0
    k = (len(values) - 1) * (q / 100)
    low = int(k)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (k - low)


def reduce_reward_profiles(payloads: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """`profile/reward/*` of the entries' `local_payload`s, empty when no
    entry issued a request.

    The latencies pool over the entries, so percentiles are global. Spans and
    peak concurrency take the slowest entry, which gates the reward exchange.
    """
    count = sum(int(p["count"]) for p in payloads)
    if count == 0:
        return {}
    latencies = sorted(float(x) for p in payloads for x in p["latencies"])
    produce = max(float(p["produce_span_s"]) for p in payloads)
    reward = max(float(p["reward_span_s"]) for p in payloads)
    return {
        "profile/reward/count": float(count),
        "profile/reward/produce_span_s": produce,
        "profile/reward/reward_span_s": reward,
        "profile/reward/tail_wait_s": max(float(p["tail_wait_s"]) for p in payloads),
        "profile/reward/overlap_ratio": produce / reward if reward > 0 else 0.0,
        "profile/reward/throughput_per_s": count / reward if reward > 0 else 0.0,
        "profile/reward/max_in_flight": float(
            max(int(p["max_in_flight"]) for p in payloads)
        ),
        "profile/reward/latency_mean_s": sum(latencies) / len(latencies),
        "profile/reward/latency_p50_s": _percentile(latencies, 50),
        "profile/reward/latency_p95_s": _percentile(latencies, 95),
        "profile/reward/latency_max_s": _percentile(latencies, 100),
    }


if __name__ == "__main__":
    import asyncio
    import contextlib

    from rich import print

    from flow_control.fc2.rewards import recorded, reward_requests

    # Submitted at 0, 1, 2 and back at 5, 6, 10: all three in flight at 2, and
    # the last reward arrives 8 s after the last submission.
    profile = RewardProfile([0.0, 1.0, 2.0], [5.0, 6.0, 10.0])
    payload = profile.local_payload()
    assert payload == {
        "latencies": [5.0, 5.0, 8.0],
        "produce_span_s": 2.0,
        "reward_span_s": 10.0,
        "tail_wait_s": 8.0,
        "max_in_flight": 3,
        "count": 3,
    }, payload
    # A return and a submission at the same instant do not overlap.
    assert RewardProfile([0.0, 1.0], [1.0, 2.0]).local_payload()["max_in_flight"] == 1
    # A request still in flight is left out.
    assert RewardProfile([0.0, 1.0], [3.0, 0.0]).local_payload()["count"] == 1

    # Latencies pool over the entries: the p95 is not the mean of the entries'.
    slow = {**payload, "latencies": [1.0, 1.0, 1.0, 1.0, 100.0], "count": 5}
    fast = {
        "latencies": [2.0] * 5,
        "produce_span_s": 3.0,
        "reward_span_s": 4.0,
        "tail_wait_s": 1.0,
        "max_in_flight": 2,
        "count": 5,
    }
    reduced = reduce_reward_profiles([slow, fast])
    assert reduced["profile/reward/count"] == 10
    assert reduced["profile/reward/produce_span_s"] == 3.0
    assert reduced["profile/reward/reward_span_s"] == 10.0
    assert reduced["profile/reward/tail_wait_s"] == 8.0
    assert reduced["profile/reward/max_in_flight"] == 3
    assert reduced["profile/reward/throughput_per_s"] == 1.0
    assert abs(reduced["profile/reward/latency_p95_s"] - 55.9) < 1e-9, reduced
    assert reduce_reward_profiles([]) == {}
    assert reduce_reward_profiles([RewardProfile().local_payload()]) == {}

    async def main() -> RewardProfile:
        """Two requests through `recorded`, one of which raises."""
        profile = RewardProfile()
        reward_requests.set(profile)

        async def fail() -> None:
            raise ValueError("scorer failed")

        await recorded(asyncio.sleep(0.02))
        with contextlib.suppress(ValueError):
            await recorded(fail())
        return profile

    stamped = asyncio.run(main())
    assert all(d >= s > 0 for s, d in zip(stamped.submit, stamped.done, strict=True))
    assert stamped.done[0] - stamped.submit[0] >= 0.02
    assert stamped.local_payload()["count"] == 2
    print("[green]reward profile: payload, pooled reduction, recorded requests[/green]")
