"""HiDream-O1 Dev's full re-noise step."""

from typing import Literal

from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import randn, transition_registry
from .base import GaussianStep, GaussianTransition


@transition_registry.register("flash")
class FlashTransition(GaussianTransition):
    """Jump to the predicted endpoint, then re-noise to sigma_next with fresh
    clipped noise whose scale ramps linearly over the grid."""

    type: Literal["flash"] = "flash"
    eta: float = 1.0
    noise_scale_start: float = 0.9375
    noise_scale_end: float = 0.9375
    noise_clip_std: float = 2.5
    """Clip the noise at this many of its own standard deviations; 0 disables."""

    def distribution(self, point: Row, velocity: Tensor) -> GaussianStep:
        x, velocity = point["noisy_latents"].float(), velocity.float()
        count = point["step_count"]
        frac = point["step_index"] / (count - 1) if count > 1 else 0.0
        scale = (
            self.noise_scale_start
            + (self.noise_scale_end - self.noise_scale_start) * frac
        )
        end = x.new_tensor(point["sigma_next"])
        mean = (1.0 - end) * (x - x.new_tensor(point["sigma"]) * velocity)
        return GaussianStep(mean, end * scale, end * scale)

    def noise(self, point: Row) -> Tensor:
        noise = randn(point)
        if self.noise_clip_std > 0:
            clip = self.noise_clip_std * noise.std()
            noise = noise.clamp(min=-clip, max=clip)
        return noise


if __name__ == "__main__":
    import asyncio

    import torch
    from rich import print

    from flow_control.fc2.samplers.base import begin

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        return torch.zeros_like(row["noisy_latents"])

    # A zero velocity predicts x as the endpoint: the step is (1 - sigma_next) x
    # plus noise of sigma_next times the ramped scale, clipped at 1 std.
    x = torch.randn(1, 256, 4, generator=torch.Generator().manual_seed(0))
    transition = FlashTransition(
        noise_scale_start=0.5, noise_scale_end=0.9, noise_clip_std=1.0
    )
    for index, scale in ((0, 0.5), (2, 0.7), (4, 0.9)):
        point = Row(
            noisy_latents=x,
            sigma=0.8,
            sigma_next=0.4,
            step_index=index,
            step_count=5,
            sampling_seed=7,
        )
        sample = asyncio.run(transition.start(velocity)(begin(point)))
        noise = torch.randn(1, 256, 4, generator=torch.Generator().manual_seed(7))
        clipped = noise.clamp(-noise.std(), noise.std())
        assert not torch.equal(clipped, noise)
        torch.testing.assert_close(sample, 0.6 * x + 0.4 * scale * clipped)
    print("[green]flash: ramped scale and clipped noise ok[/green]")
