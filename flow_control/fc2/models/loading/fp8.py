"""Weight-only fp8 checkpoints: an e4m3 `<name>.weight` beside a per-row `<name>.weight_scale`."""

import glob
import os
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack

import torch
from huggingface_hub import constants, snapshot_download
from safetensors import safe_open
from torch import Tensor

SCALE_SUFFIX = ".weight_scale"

type Convert = Callable[[str, Tensor], Iterable[tuple[str, Tensor]]]
"""One dequantized checkpoint entry to the module's state-dict entries: renamed,
split, or none to drop it."""


def fp8_files(path: str, subfolder: str, revision: str) -> list[str]:
    """The safetensors files of a model directory if any holds a scale, else none.

    `path` is a directory or a hub repository. Only the headers are read.
    """
    pattern = os.path.join(subfolder, "*.safetensors")
    root = path
    if not os.path.isdir(root):
        root = snapshot_download(
            root,
            revision=revision,
            allow_patterns=[pattern],
            # `*` also matches `/`: keep a root pattern out of the subfolders.
            ignore_patterns=None if subfolder else ["*/*"],
            local_files_only=constants.HF_HUB_OFFLINE,
        )
    files = sorted(glob.glob(os.path.join(root, pattern)))
    for file in files:
        with safe_open(file, "pt", "cpu") as reader:
            keys = reader.keys()
            if any(key.endswith(SCALE_SUFFIX) for key in keys):
                return files
    return []


def dequantized_state(
    files: Sequence[str], dtype: torch.dtype, convert: Convert | None, source: str
) -> dict[str, Tensor]:
    """The state dict of a weight-only fp8 checkpoint in `dtype`, on the host.

    `w.to(dtype) * scale.to(dtype)[:, None]` is Ideogram 4's official
    `Fp8Linear.forward`, so the numerics match it. Every other floating tensor
    is cast to `dtype`, so no module stays in fp32. `convert` sees each entry
    after dequantization.
    """
    state: dict[str, Tensor] = {}
    with ExitStack() as stack:
        where = {}
        for file in files:
            reader = stack.enter_context(safe_open(file, "pt", "cpu"))
            where.update(dict.fromkeys(reader.keys(), reader))
        for key, reader in where.items():
            if key.endswith(SCALE_SUFFIX):
                continue
            tensor = reader.get_tensor(key)
            if (scale_key := key + "_scale") in where:
                scale = where[scale_key].get_tensor(scale_key)
                if (
                    tensor.dtype != torch.float8_e4m3fn
                    or scale.shape != tensor.shape[:1]
                ):
                    raise ValueError(
                        f"{source}: {key} is {tensor.dtype} with a {tuple(scale.shape)} "
                        "scale; only e4m3 weights with one scale per row are dequantized "
                        "(dequantize: false hands the checkpoint to from_pretrained)."
                    )
                tensor = tensor.to(dtype) * scale.to(dtype)[:, None]
            elif tensor.is_floating_point():
                tensor = tensor.to(dtype)
            state.update(convert(key, tensor) if convert else ((key, tensor),))
    return state


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from rich import print
    from safetensors.torch import save_file

    rng = torch.Generator().manual_seed(0)
    weight = torch.randn(6, 4, generator=rng)
    scale = weight.abs().amax(dim=1) / 448
    stored = (weight / scale[:, None]).to(torch.float8_e4m3fn)
    bias = torch.randn(6, generator=rng).to(torch.bfloat16)
    count = torch.tensor(3)

    def split(key: str, tensor: Tensor) -> Iterable[tuple[str, Tensor]]:
        if key == "fused.weight":
            yield from zip(("a.weight", "b.weight"), tensor.chunk(2), strict=True)
        elif key != "dropped":
            yield key, tensor

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        os.makedirs(f"{directory}/plain")
        save_file({"fused.bias": bias}, f"{directory}/plain/model.safetensors")
        assert fp8_files(directory, "plain", "main") == []
        # Several files: a scale may sit in another file than its weight.
        save_file(
            {"fused.weight": stored, "fused.bias": bias},
            f"{directory}/model-1.safetensors",
        )
        save_file(
            {"fused.weight_scale": scale, "count": count, "dropped": bias},
            f"{directory}/model-2.safetensors",
        )
        files = fp8_files(directory, "", "main")
        assert [os.path.basename(f) for f in files] == [
            "model-1.safetensors",
            "model-2.safetensors",
        ]
        for dtype in (torch.float32, torch.bfloat16):
            state = dequantized_state(files, dtype, split, "toy")
            assert state.keys() == {"a.weight", "b.weight", "fused.bias", "count"}
            expected = stored.to(dtype) * scale.to(dtype)[:, None]
            assert torch.equal(
                torch.cat([state["a.weight"], state["b.weight"]]), expected
            )
            assert (
                state["fused.bias"].dtype == dtype
                and state["count"].dtype == torch.long
            )
        assert dequantized_state(files, torch.float32, None, "toy").keys() == {
            "fused.weight",
            "fused.bias",
            "count",
            "dropped",
        }
        for name, tensors in {
            "dtype": {"w.weight": weight, "w.weight_scale": scale},
            "shape": {"w.weight": stored, "w.weight_scale": scale[:, None]},
        }.items():
            save_file(tensors, f"{directory}/{name}.safetensors")
            try:
                dequantized_state(
                    [f"{directory}/{name}.safetensors"], torch.float32, None, "toy"
                )
            except ValueError as error:
                assert "toy: w.weight is" in str(error), error
            else:
                raise AssertionError(f"a weight with the wrong {name} must be rejected")
    print("[green]fp8 detection, dequantization, conversion and errors ok[/green]")
