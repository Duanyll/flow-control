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

    def skeleton(self, cls: type[Any]) -> Any:
        """Construct a diffusers model from the same subfolder without reading weights."""
        import torch

        config = cls.load_config(
            self.pretrained_model_id,
            subfolder=self.subfolder,
            revision=self.revision,
            local_files_only=constants.HF_HUB_OFFLINE,
        )
        with torch.device("meta"):
            model = cls.from_config(config)
        # Only the empty skeleton needs a dtype. Keep any protected submodules
        # at construction precision, as the real loader does.
        keep = getattr(cls, "_keep_in_fp32_modules", None) or ()
        torch.nn.Module.to(model, dtype=self.dtype)
        for name, module in model.named_modules():
            if name.split(".")[-1] in keep:
                module.float()
        return model
