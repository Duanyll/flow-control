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
    """Where one module's weights come from. The actor that builds it picks the class."""

    pretrained_model_id: str
    subfolder: str | None = None
    revision: str = "main"
    dtype: TorchDType = Field(default="bfloat16", validate_default=True)

    def build[T: _Pretrained](self, cls: type[T], **kwargs: Any) -> T:
        """Reuse the on-disk cache only. The actor owns the returned module."""
        local = pretrained_dir(self.pretrained_model_id, self.subfolder, self.revision)
        return cls.from_pretrained(
            local or self.pretrained_model_id,
            subfolder="" if local else self.subfolder or "",
            revision=self.revision,
            dtype=self.dtype,
            local_files_only=constants.HF_HUB_OFFLINE,
            **kwargs,
        )

    def companion[T: _Pretrained](
        self, cls: type[T], subfolder: str | None, **kwargs: Any
    ) -> T:
        """A tokenizer or processor of the same repository and revision.

        Its files are small and are read in place.
        """
        return cls.from_pretrained(
            self.pretrained_model_id,
            subfolder=subfolder or "",
            revision=self.revision,
            local_files_only=constants.HF_HUB_OFFLINE,
            **kwargs,
        )

    def skeleton(self, cls: type[Any]) -> Any:
        """Construct the same module on the meta device without reading weights.

        A class with `load_config` is built the diffusers way. Any other class
        is built from its `config_class`, as transformers models are.
        """
        import torch

        location: dict[str, Any] = {
            "revision": self.revision,
            "local_files_only": constants.HF_HUB_OFFLINE,
        }
        with torch.device("meta"):
            if hasattr(cls, "load_config"):
                config = cls.load_config(
                    self.pretrained_model_id, subfolder=self.subfolder, **location
                )
                model = cls.from_config(config)
                keep = getattr(cls, "_keep_in_fp32_modules", None) or ()
            else:
                config = cls.config_class.from_pretrained(
                    self.pretrained_model_id, subfolder=self.subfolder or "", **location
                )
                model = cls(config)
                # Transformers protects a module only for some requested dtypes.
                keep = model._get_dtype_plan(self.dtype)
        # Only the empty skeleton needs a dtype. Keep any protected submodules
        # at construction precision, as the real loader does.
        torch.nn.Module.to(model, dtype=self.dtype)
        for name, module in model.named_modules():
            if name.split(".")[-1] in keep:
                module.float()
        return model


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    import torch
    from rich import print
    from transformers import T5Config, T5EncoderModel

    # A transformers model has no load_config. Its skeleton must carry the
    # state layout and dtypes of a real load, including the fp32 exceptions.
    # A network filesystem keeps a memory-mapped weight file until it is closed.
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        config = T5Config(
            vocab_size=32, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            T5EncoderModel(config).save_pretrained(directory)
        layouts = {}
        # T5 keeps its `wo` projections in fp32 for fp16 and not for bf16.
        for dtype in (torch.bfloat16, torch.float16):
            loader = ModelLoader(pretrained_model_id=directory, dtype=dtype)
            real = loader.build(T5EncoderModel)
            meta = loader.skeleton(T5EncoderModel)
            expected = {k: (v.shape, v.dtype) for k, v in real.state_dict().items()}
            got = {k: (v.shape, v.dtype) for k, v in meta.state_dict().items()}
            assert got == expected, set(got.items()) ^ set(expected.items())
            assert all(p.is_meta for p in meta.parameters())
            layouts[dtype] = {v.dtype for v in real.state_dict().values()}
    assert layouts[torch.bfloat16] == {torch.bfloat16}
    assert layouts[torch.float16] == {torch.float16, torch.float32}
    print("[green]transformers skeleton matches the loaded module's layout[/green]")
