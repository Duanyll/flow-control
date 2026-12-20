"""Serializable weight source. Every build returns a fresh model."""

from typing import Any, Protocol, Self

from huggingface_hub import constants
from pydantic import Field

from flow_control.fc2.runtime import Config
from flow_control.utils.logging import get_logger
from flow_control.utils.types import TorchDType
from flow_control.utils.weight_cache import pretrained_dir

from .loading.fp8 import Convert, dequantized_state, fp8_files

logger = get_logger(__name__)


class _Pretrained(Protocol):
    @classmethod
    def from_pretrained(cls, path: str, /, **kwargs: Any) -> Self: ...


class ModelLoader(Config):
    """Where one module's weights come from. The actor that builds it picks the class."""

    pretrained_model_id: str
    subfolder: str | None = None
    revision: str = "main"
    dtype: TorchDType = Field(default="bfloat16", validate_default=True)
    dequantize: bool = True
    """Load a weight-only fp8 checkpoint (an e4m3 `<name>.weight` beside a
    per-row `<name>.weight_scale`) as a plain `dtype` module. False hands it to
    `from_pretrained`."""

    def build[T: _Pretrained](
        self, cls: type[T], *, convert: Convert | None = None, **kwargs: Any
    ) -> T:
        """Reuse the on-disk cache only. The actor owns the returned module.

        `convert` maps the entries of a dequantized checkpoint to the module's
        state dict, for a release that names its modules otherwise. `kwargs`
        go to `from_pretrained`.
        """
        local = pretrained_dir(self.pretrained_model_id, self.subfolder, self.revision)
        path = local or self.pretrained_model_id
        subfolder = "" if local else self.subfolder or ""
        if self.dequantize and (files := fp8_files(path, subfolder, self.revision)):
            from accelerate import init_empty_weights

            # Parameters wait on meta for the state below. Buffers the
            # constructor computes, such as RoPE tables, stay as built.
            with init_empty_weights():
                model = self._construct(cls)
            source = "/".join(filter(None, (self.pretrained_model_id, self.subfolder)))
            model.load_state_dict(
                dequantized_state(files, self.dtype, convert, source), assign=True
            )
            logger.info(f"Dequantized the fp8 weights of {source} to {self.dtype}")
            return model.eval()
        return cls.from_pretrained(
            path,
            subfolder=subfolder,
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
        """Construct the same module on the meta device without reading weights."""
        import torch

        with torch.device("meta"):
            model = self._construct(cls)
        if hasattr(cls, "load_config"):
            keep = getattr(cls, "_keep_in_fp32_modules", None) or ()
        else:
            # Transformers protects a module only for some requested dtypes.
            keep = model._get_dtype_plan(self.dtype)
        # Only the empty skeleton needs a dtype. Keep any protected submodules
        # at construction precision, as the real loader does.
        torch.nn.Module.to(model, dtype=self.dtype)
        for name, module in model.named_modules():
            if name.split(".")[-1] in keep:
                module.float()
        return model

    def _construct(self, cls: type[Any]) -> Any:
        """`cls` from its configuration, in the caller's device context.

        A class with `load_config` is built the diffusers way. Any other class
        is built from its `config_class`, as transformers models are.
        """
        location: dict[str, Any] = {
            "revision": self.revision,
            "local_files_only": constants.HF_HUB_OFFLINE,
        }
        if hasattr(cls, "load_config"):
            config = cls.load_config(
                self.pretrained_model_id, subfolder=self.subfolder, **location
            )
            return cls.from_config(config)
        config = cls.config_class.from_pretrained(
            self.pretrained_model_id, subfolder=self.subfolder or "", **location
        )
        return cls(config)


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

        # The same weights as a weight-only fp8 release: e4m3 linear weights
        # with per-row scales, under another name than the module's.
        from safetensors.torch import save_file

        state = T5EncoderModel.from_pretrained(directory).state_dict()
        stored = {}
        for key, value in state.items():
            key = key.replace("encoder.", "released.", 1)
            if key.endswith(
                tuple(f".{n}.weight" for n in ("q", "k", "v", "o", "wi", "wo"))
            ):
                scale = value.abs().amax(dim=1) / 448
                stored[key] = (value / scale[:, None]).to(torch.float8_e4m3fn)
                stored[f"{key}_scale"] = scale
            else:
                stored[key] = value.to(torch.bfloat16)
        config.save_pretrained(f"{directory}/fp8")
        save_file(stored, f"{directory}/fp8/model.safetensors")

        def rename(key: str, tensor: torch.Tensor):
            yield key.replace("released.", "encoder.", 1), tensor

        loader = ModelLoader(pretrained_model_id=f"{directory}/fp8", dtype="float32")
        fp8 = loader.build(T5EncoderModel, convert=rename)
        assert not fp8.training and all(p.requires_grad for p in fp8.parameters())
        loaded = fp8.state_dict()
        assert loaded.keys() == state.keys()
        for key, value in loaded.items():
            name = key.replace("encoder.", "released.", 1)
            if f"{name}_scale" in stored:
                expected = stored[name].float() * stored[f"{name}_scale"][:, None]
            else:
                expected = stored[name].float()
            assert value.dtype == torch.float32 and torch.equal(value, expected), key
            # The fp8 grid is coarse: the weights moved, but not far.
            torch.testing.assert_close(value, state[key], rtol=0.07, atol=1e-3)
    print(
        "[green]transformers skeleton layout; fp8 release dequantized and renamed[/green]"
    )
