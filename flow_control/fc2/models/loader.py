"""Serializable weight source. Every build returns a fresh model."""

from typing import Any, Protocol, Self

from huggingface_hub import constants
from pydantic import Field

from flow_control.fc2.runtime import Config
from flow_control.utils.types import TorchDType
from flow_control.utils.weight_cache import pretrained_dir


class _Pretrained(Protocol):
    @classmethod
    def from_pretrained(cls, path: str, /, **kwargs: Any) -> Self: ...


class ModelLoader(Config):
    pretrained_model_id: str
    subfolder: str | None = None
    revision: str = "main"
    dtype: TorchDType = Field(default="bfloat16", validate_default=True)

    def build[T: _Pretrained](self, cls: type[T]) -> T:
        """Reuse the on-disk cache only. The actor owns the returned module."""
        local = pretrained_dir(self.pretrained_model_id, self.subfolder, self.revision)
        return cls.from_pretrained(
            local or self.pretrained_model_id,
            subfolder="" if local else self.subfolder or "",
            revision=self.revision,
            dtype=self.dtype,
            local_files_only=constants.HF_HUB_OFFLINE,
        )
