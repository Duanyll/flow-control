"""The sampling coroutine bound to a DiT actor by name."""

from functools import partial

from flow_control.fc2.runtime import ActorName, Config, Row, rpc
from flow_control.fc2.samplers import Sampler, begin
from flow_control.fc2.samplers.trajectories.grid import GridSampler

from .dit import DiT, Trajectory


class Sampling(Config):
    """Bind a serializable trajectory to an actor by name at the call site."""

    dit: ActorName[DiT]
    sampler: Sampler = GridSampler()
    variant: str = "default"

    def project(self, row: Row) -> tuple[Row]:
        if "image_size" not in row:
            raise ValueError(
                "Sampling needs image_size=(height, width) in pixels to position the latent tokens"
            )
        # A row that starts inside the schedule says where with its sigma.
        fields = (
            {"image_size", "noisy_latents", "sigma"}
            | self.dit.get().condition_keys
            | self.sampler.extra_inputs
        )
        return (row.pick(*fields),)

    async def run(self, row: Row) -> Row:
        """Run the trajectory on this rank and return the sampler's state.

        The row may carry what cannot leave the rank, such as a `Replay`.
        """
        velocity = partial(self.dit.get().velocity, variant=self.variant)
        advance = self.sampler.start(velocity)
        # The model's scratch space is born here, beside the weights, and every
        # branch of this trajectory shares it. Nothing else outlives the call.
        return await advance(begin(row) | {"trajectory": Trajectory()})

    @rpc(on="dit", inputs="project")
    async def __call__(self, row: Row) -> Row:
        state = await self.run(row)
        return Row(latents=state["noisy_latents"], sigmas=state.get("sigmas", ()))
