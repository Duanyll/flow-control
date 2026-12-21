"""One split of a Hugging Face dataset."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal

from pydantic import ConfigDict, JsonValue

from flow_control.fc2.runtime import Row

from ..readers import BaseSource, Reader, keyed, source_registry


@source_registry.register("huggingface")
class HuggingFaceSource(BaseSource):
    """`datasets.load_dataset(path, **fields)` for one map-style split, read
    row by row. Every field besides `type`, `limit` and `attachment_dir` goes
    to `load_dataset`: usually `split`, and `name` or `data_files`. Rows are
    keyed by a `key` column, else `__key__`, else position."""

    model_config = ConfigDict(extra="allow")
    type: Literal["huggingface"] = "huggingface"
    path: str
    """A Hub repository, a local directory or a builder such as `parquet`."""
    __pydantic_extra__: dict[str, JsonValue]

    def _load(self) -> Any:
        import datasets

        # The overloads key on `split` and `streaming`, known only at run time.
        options: dict[str, Any] = self.__pydantic_extra__
        dataset = datasets.load_dataset(self.path, **options)
        # A DatasetDict (no `split`) also has __len__ and __getitem__.
        if not isinstance(dataset, datasets.Dataset):
            raise ValueError(
                f"load_dataset returned {type(dataset).__name__}, not a map-style "
                "Dataset: pass one `split` and do not stream."
            )
        return dataset

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        dataset = await asyncio.to_thread(self._load)

        async def get(index: int) -> Row:
            return keyed(await asyncio.to_thread(dataset.__getitem__, index), index)

        yield Reader(len(dataset), get)


if __name__ == "__main__":
    from unittest.mock import patch

    import datasets
    from pydantic import TypeAdapter
    from rich import print

    from flow_control.fc2.data.readers import Source

    adapter = TypeAdapter(Source)
    config = {"type": "huggingface", "path": "stub", "split": "train", "limit": 2}
    source = adapter.validate_python(config)
    assert isinstance(source, HuggingFaceSource) and source.model_extra == {
        "split": "train"
    }
    split = datasets.Dataset.from_dict(
        {"prompt": ["a", "b", "c"], "__key__": ["x", "y", "z"], "size": [[1], [2], [3]]}
    )

    async def check() -> None:
        with patch("datasets.load_dataset", return_value=split) as load:
            async with source.open() as reader:
                rows = [await reader.get(i) for i in range(len(reader))]
            load.assert_called_once_with("stub", split="train")
        assert rows == [
            Row(key="x", prompt="a", size=(1,)),
            Row(key="y", prompt="b", size=(2,)),
        ]
        for bad in (
            datasets.DatasetDict({"train": split}),
            split.to_iterable_dataset(),
        ):
            with patch("datasets.load_dataset", return_value=bad):
                try:
                    async with source.read():
                        raise AssertionError(f"{type(bad).__name__} accepted")
                except ValueError as error:
                    print("rejected:", error)

    asyncio.run(check())
    print(
        "[green]huggingface: load_dataset kwargs pass through, one split only[/green]"
    )
