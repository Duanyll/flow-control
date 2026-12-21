"""The global metrics and preview images of a run on a trackio dashboard.

The `trackio` sink records into one trackio run per run, named by the run id,
on the entry leader. `trackio.init` queries the SQLite store (or a Space) and
each logged image is encoded and written in the calling thread, while the
leader's loop is also the hub that orders every rank's shared work. So the
sink only puts calls on a queue, which one worker thread drains in call order;
`close` waits for it to finish the trackio run. An error on the worker raises
at the next `events.step` or at `close`.
"""

import asyncio
import json
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from queue import SimpleQueue
from typing import TYPE_CHECKING, Literal

from PIL import Image

from flow_control.utils.logging import get_logger
from flow_control.utils.tensor import (
    BlendBackground,
    pil_to_tensor,
    remove_alpha_channel,
    tensor_to_pil,
)

from .events import BaseSink, RunContext, Sink, sink_registry

if TYPE_CHECKING:
    from trackio import Image as TrackioImage
    from trackio.run import Run as TrackioRun

logger = get_logger(__name__)

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
"""Artifacts with these suffixes are images; the sink skips other files."""
IMAGE_SECTION = "validation"
"""An image artifact `<name>` is logged under `validation/<name>`."""


@sink_registry.register("trackio")
class Trackio(BaseSink):
    """The leader's global metrics, each at its step, and its image artifacts
    as `trackio.Image` under `validation/<name>` with their captions. The
    local store is `TRACKIO_DIR` of the environment, which `fc2-launch` sets.
    `flow-control report <project> <run_id>` appends to the run."""

    type: Literal["trackio"] = "trackio"
    project: str | None = None
    """The trackio project. Defaults to the experiment name."""
    space_id: str | None = None
    """Also sync the project to this Hugging Face Space."""
    image_background: BlendBackground | None = None
    """Blend the alpha channel of an image over this background before
    logging it. Unset, the image keeps its alpha channel."""

    def open(self, run: RunContext, rank: int) -> Sink:
        if rank:
            return Sink()
        return _Tracker(self, run)

    def start(self, run: RunContext) -> "TrackioRun":
        """Open, or continue, the trackio run of `run`, with `meta.json` as its
        config. Blocking."""
        import trackio

        meta = json.loads((run.directory / "meta.json").read_text(encoding="utf-8"))
        project = self.project or run.experiment_name
        tracked = trackio.init(
            project=project,
            name=run.run_id,
            config=meta,
            space_id=self.space_id,
            resume="allow",
            auto_log_gpu=True,
        )
        logger.info("Trackio project %s, run %s", project, run.run_id)
        return tracked

    def image(self, path: Path, caption: str | None) -> "TrackioImage":
        """The image file at `path` as trackio logs it. Blocking."""
        import trackio

        if self.image_background is None:
            return trackio.Image(path, caption=caption)  # copied as it is
        with Image.open(path) as image:
            pixels = pil_to_tensor(image)
        blended = remove_alpha_channel(pixels, self.image_background)
        return trackio.Image(tensor_to_pil(blended), caption=caption)


type _Call = Callable[["TrackioRun"], None]


class _Tracker(Sink):
    """The leader's trackio run. Calls run on the worker thread, in order."""

    def __init__(self, config: Trackio, run: RunContext) -> None:
        self.config = config
        self._calls: SimpleQueue[_Call | None] = SimpleQueue()
        self._error: Exception | None = None
        self._worker = threading.Thread(
            target=self._drain, args=(run,), name="trackio", daemon=True
        )
        self._worker.start()

    def _drain(self, run: RunContext) -> None:
        """The worker: start the trackio run, make each call, and finish the
        run at the end of the queue. After a failure it drops the calls left."""
        tracked = None
        try:
            tracked = self.config.start(run)
            while (call := self._calls.get()) is not None:
                call(tracked)
        except Exception as error:
            logger.exception("Trackio stopped recording run %s", run.run_id)
            self._error = error
            while self._calls.get() is not None:
                pass
        finally:
            if tracked is not None:
                tracked.finish()

    def metrics(self, step: int, values: Mapping[str, float], local: bool) -> None:
        if local:  # these arrive again as the means the run folds at exit
            return
        logged = dict(values)
        self._calls.put(lambda tracked: tracked.log(logged, step=step))

    def artifact(self, step: int, name: str, path: Path, caption: str | None) -> None:
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            return
        key = f"{IMAGE_SECTION}/{name}"

        def log(tracked: "TrackioRun") -> None:
            tracked.log({key: self.config.image(path, caption)}, step=step)

        self._calls.put(log)

    def _raise(self) -> None:
        if self._error is not None:
            raise RuntimeError(
                "The trackio sink failed; the error is logged above"
            ) from self._error

    async def step(self, step: int) -> None:
        self._raise()

    async def close(self) -> None:
        self._calls.put(None)
        await asyncio.to_thread(self._worker.join)
        if sys.exception() is None:
            self._raise()


if __name__ == "__main__":
    import os
    import tempfile

    import torch
    from rich import print

    TMP = tempfile.TemporaryDirectory()
    os.environ["TRACKIO_DIR"] = TMP.name  # before anything imports trackio
    # On a network filesystem trackio would write an inbox the dashboard imports.
    os.environ["TRACKIO_STORAGE_MODE"] = "sqlite"

    from trackio.sqlite_storage import SQLiteStorage
    from trackio.utils import MEDIA_DIR

    from flow_control.fc2.observability import events
    from flow_control.fc2.observability.run import Run, current_run, observed
    from flow_control.fc2.runtime import Entry, Runtime

    # Exact in 8 bits, so the PNG of the preview holds the same values.
    generator = torch.Generator().manual_seed(0)
    preview = torch.randint(0, 256, (1, 4, 16, 24), generator=generator) / 255

    class _Check(Entry):
        type: Literal["trackio-check"] = "trackio-check"
        run: Run

        @observed
        async def main(self) -> str:
            context = current_run()
            assert context is not None
            await events.step(1)
            events.metrics(1, {"train/loss": 0.5, "train/lr": 1e-4})
            events.metrics(1, {"profile/seconds": 2.0}, local=True)
            events.metrics(1, {"profile/seconds": 4.0}, local=True)
            await events.step(2)
            events.metrics(2, {"train/loss": 0.25})
            path = context.directory / "base" / "000000.png"
            path.parent.mkdir(parents=True)
            tensor_to_pil(preview).save(path)
            events.artifact(2, "base/r0", path, caption="a red apple")
            events.artifact(2, "meta", context.directory / "meta.json")
            return context.run_id

    def run(**sink: str) -> str:
        declared = Run.model_validate(
            {
                "experiment_name": "smoke",
                "runs_root": TMP.name,
                "sinks": [{"type": "trackio", **sink}],
            }
        )
        return Runtime(device="cpu", entry=_Check(run=declared)).run()

    run_id = run(image_background="checkerboard")
    logs = SQLiteStorage.get_logs("smoke", run_id)
    scalars = sorted(
        (log["step"], key, value)
        for log in logs
        for key, value in log.items()
        if key.startswith(("train/", "profile/"))
    )
    # Global values at their steps, the local ones once as their folded mean.
    assert scalars == [
        (1, "profile/seconds", 3.0),
        (1, "train/loss", 0.5),
        (1, "train/lr", 1e-4),
        (2, "train/loss", 0.25),
    ], scalars
    images = [(log["step"], log[key]) for log in logs for key in log if "/r0" in key]
    ((step, image),) = images
    assert step == 2 and image["caption"] == "a red apple", images
    assert not any("validation/meta" in log for log in logs)
    stored = pil_to_tensor(Image.open(MEDIA_DIR / image["file_path"]))
    blended = tensor_to_pil(remove_alpha_channel(preview, "checkerboard"))
    assert torch.equal(stored, pil_to_tensor(blended.convert("RGBA")))
    print("[green]metrics at their steps, folded means and a blended preview[/green]")

    try:
        run(project="registry-smoke")  # a name trackio reserves
    except RuntimeError as error:
        assert isinstance(error.__cause__, ValueError), error.__cause__
    else:
        raise AssertionError("a failed trackio start went unnoticed")
    print("[green]a failure on the worker thread raises on the loop[/green]")
    TMP.cleanup()
