"""The sampling coroutine bound to a DiT actor by name."""

from functools import partial

from flow_control.fc2.runtime import ActorName, Config, Row, rpc
from flow_control.fc2.samplers import GridSampler, Sampler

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
        fields = (
            {"image_size", "noisy_latents"}
            | self.dit.get().condition_keys
            | self.sampler.extra_inputs
        )
        return (row.pick(*fields),)

    @rpc(on="dit", inputs="project")
    async def __call__(self, row: Row) -> Row:
        velocity = partial(self.dit.get().velocity, variant=self.variant)
        run = self.sampler.start(velocity)
        # The model's scratch space is born here, beside the weights, and every
        # branch of this trajectory shares it. Nothing else outlives the call.
        return Row(latents=await run(row | {"trajectory": Trajectory()}))
