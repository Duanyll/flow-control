"""Where finished samples go: previews now, records and metrics beside them."""

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

from pydantic import BeforeValidator
from torch import Tensor

from flow_control.fc2.observability import events
from flow_control.fc2.runtime import Config, Row, host
from flow_control.utils.tensor import tensor_to_pil


def _save(path: Path, pixels: Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil(pixels).save(path)


class Report(Config):
    """The output directory of a generation job and what it holds."""

    path: Path
    previews: bool = True
    """Save `<variant>/<index>.png` for every sample."""

    def writer(self, root: Path | None = None, step: int = 0) -> "ReportWriter":
        """This rank's writer. `root` replaces `path`, as for one validation step."""
        return ReportWriter(self, self.path if root is None else root, step)


def _path(value: object) -> object:
    return {"path": value} if isinstance(value, str | Path) else value


ReportPath = Annotated[
    Report, BeforeValidator(_path, json_schema_input_type=str | Report)
]
"""A report, or just its directory."""


class ReportWriter:
    """One per entry rank and output root. Ranks never write the same file."""

    def __init__(self, report: Report, root: Path, step: int) -> None:
        self.report = report
        self.root = root
        self.step = step

    async def write(
        self,
        index: int,
        variant: str,
        row: Row,
        preview: Tensor | None,
        metrics: Mapping[str, Any],
    ) -> None:
        """One finished sample of this rank.

        `row` is what a record keeps and carries `key`. `preview` is the image
        to show for it. `metrics` are its scores.
        """
        if self.report.previews and preview is not None:
            path = self.root / quote(variant, safe="") / f"{index:06d}.png"
            await asyncio.to_thread(_save, path, await host(preview))
            prompt = row.get("prompt")
            events.artifact(
                self.step,
                f"{variant}/{row['key']}",
                path,
                caption=prompt if isinstance(prompt, str) else None,
            )

    async def finish(self, meta: Mapping[str, Any] | None = None) -> None:
        """Every entry calls this once, after its last `write`."""
