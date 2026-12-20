"""OCR reward: how closely the text in the image matches the quoted text of the prompt.

The target is the text between the first pair of double quotes in the prompt.
`rapidocr <https://github.com/RapidAI/RapidOCR>`_ 3.x (PP-OCR on ONNX Runtime,
no PaddlePaddle) reads the image. On CUDA its ONNX Runtime sessions allocate
through PyTorch's caching allocator, so they share the device with the models
beside them.

Requires the ``ocr`` dependency group (``rapidocr``, ``onnxruntime-gpu``).
"""

import ctypes
from contextlib import suppress
from functools import cache
from typing import Any, Literal

import numpy as np
import torch
from pydantic import PrivateAttr
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry
from flow_control.utils.logging import get_logger
from flow_control.utils.tensor import tensor_to_pil

from ..base import RewardModel

logger = get_logger(__name__)


def levenshtein(a: str, b: str) -> int:
    """Edit distance by two-row dynamic programming in `O(len(a) * len(b))`
    time and `O(min(len(a), len(b)))` memory."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a  # the working row spans the shorter string
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    current = [0] * (len(b) + 1)
    for i, ca in enumerate(a, start=1):
        current[0] = i
        for j, cb in enumerate(b, start=1):
            current[j] = min(
                previous[j] + 1,  # deletion
                current[j - 1] + 1,  # insertion
                previous[j - 1] + (ca != cb),  # substitution
            )
        previous, current = current, previous
    return previous[len(b)]


def quoted_target(prompt: str) -> str | None:
    """The text between the first pair of double quotes, lowercased and
    without spaces. None, with a warning, when there is none or it is empty."""
    parts = prompt.split('"')
    if len(parts) < 3:
        logger.warning(
            "Prompt does not contain a double-quoted target; returning 0. Prompt: %r",
            prompt,
        )
        return None
    target = parts[1].replace(" ", "").lower()
    if not target:
        logger.warning(
            "Empty target string parsed from prompt; returning 0. Prompt: %r", prompt
        )
        return None
    return target


def text_match(target: str, texts: list[str]) -> float:
    """`1 - levenshtein / len(target)` in `[0, 1]` between a normalized target
    and the recognized texts joined, lowercased and without spaces. A target
    contained in that text scores 1."""
    recognized = "".join(texts).replace(" ", "").lower()
    distance = 0 if target in recognized else levenshtein(target, recognized)
    # Many unrelated characters cost a full mismatch, not a negative reward.
    return 1.0 - min(distance, len(target)) / len(target)


def _log_callback_exception(message: str) -> None:
    with suppress(Exception):
        logger.exception(message)


class TorchCudaAllocator:
    """`gpu_external_alloc`, `gpu_external_free` and `gpu_external_empty_cache`
    for ONNX Runtime's CUDA provider: ctypes callbacks into PyTorch's caching
    allocator. The lighter ``onnxruntime-gpu`` wheel has no first-party helper
    for these addresses."""

    _Alloc = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t)
    _Free = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    _EmptyCache = ctypes.CFUNCTYPE(None)

    def __init__(self, device: torch.device) -> None:
        self.device = device

        def alloc(size: int) -> int | None:
            try:
                with torch.cuda.device(device):
                    return int(torch.cuda.caching_allocator_alloc(size, device=device))
            except Exception:
                _log_callback_exception(
                    "PyTorch CUDA allocator failed while serving ONNX Runtime."
                )
                return None

        def free(ptr: int | None) -> None:
            if not ptr:
                return
            try:
                torch.cuda.caching_allocator_delete(ptr)
            except Exception:
                _log_callback_exception(
                    "PyTorch CUDA allocator failed to free ONNX Runtime allocation."
                )

        def empty_cache() -> None:
            try:
                torch.cuda.empty_cache()
            except Exception:
                _log_callback_exception(
                    "PyTorch CUDA allocator failed to empty cache for ONNX Runtime."
                )

        self._callbacks = (
            self._Alloc(alloc),
            self._Free(free),
            self._EmptyCache(empty_cache),
        )

    def provider_options(self) -> dict[str, Any]:
        alloc, free, empty_cache = (
            str(ctypes.cast(callback, ctypes.c_void_p).value)
            for callback in self._callbacks
        )
        return {
            "device_id": self.device.index,
            "gpu_external_alloc": alloc,
            "gpu_external_free": free,
            "gpu_external_empty_cache": empty_cache,
        }


@cache
def torch_allocator(device: torch.device) -> TorchCudaAllocator:
    """One per device for the process: a callback must outlive every session
    that calls it."""
    return TorchCudaAllocator(device)


def rapidocr_params(cuda_ep_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """RapidOCR on ONNX Runtime with English detection and recognition, on
    CUDA with `cuda_ep_cfg`, else on the CPU."""
    from rapidocr import EngineType, LangDet, LangRec

    params: dict[str, Any] = {
        # rapidocr 3.x requires Enum instances for these keys.
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.lang_type": LangDet.EN,
        "Cls.engine_type": EngineType.ONNXRUNTIME,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.lang_type": LangRec.EN,
        "EngineConfig.onnxruntime.use_cuda": cuda_ep_cfg is not None,
        # By default ONNX Runtime spawns one intra-op thread per logical CPU
        # and sets affinities, which fails noisily inside Slurm cpusets and
        # contends with data loading.
        "EngineConfig.onnxruntime.intra_op_num_threads": 4,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Global.log_level": "error",
    }
    for key, value in (cuda_ep_cfg or {}).items():
        params[f"EngineConfig.onnxruntime.cuda_ep_cfg.{key}"] = value
    return params


def rapid_ocr(device: torch.device) -> Any:
    """A RapidOCR engine on `device`. It builds its sessions on first use."""
    from rapidocr import RapidOCR

    cuda = torch_allocator(device).provider_options() if device.type == "cuda" else None
    return RapidOCR(params=rapidocr_params(cuda))


@actor_registry.register("ocr")
class OcrReward(RewardModel):
    """`1 - levenshtein(target, recognized) / len(target)` clipped to `[0, 1]`,
    where the target is the text between the first pair of double quotes in
    `prompt` and the recognized text is everything OCR reads in `clean_image`,
    both lowercased and without spaces. A target contained in the recognized
    text scores 1. A prompt without a target, or an OCR failure, scores 0.
    Rows are read one after another."""

    type: Literal["ocr"] = "ocr"

    _engine: Any = PrivateAttr(default=None)

    @property
    def fields(self) -> frozenset[str]:
        return frozenset({"clean_image", "prompt"})

    def wake(self, use: str) -> None:
        if self._engine is None:
            self._engine = rapid_ocr(self.device)

    def sleep(self) -> None:
        self._engine = None  # the sessions free their memory into PyTorch's cache

    def close(self) -> None:
        self._engine = None

    def recognize(self, image: Tensor) -> list[str]:
        """The texts OCR reads in a `[1, C, H, W]` image in `[0, 1]`."""
        result = self._engine(np.array(tensor_to_pil(image).convert("RGB")))
        texts = getattr(result, "txts", None)
        return [] if texts is None else list(texts)

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        return [torch.tensor([self.score_one(row)], device=self.device) for row in rows]

    def score_one(self, row: Row) -> float:
        target = quoted_target(row["prompt"])
        if target is None:
            return 0.0
        try:
            texts = self.recognize(row["clean_image"])
        except Exception:
            logger.exception("OCR backend failed; assigning max penalty.")
            return 0.0
        return text_match(target, texts)


if __name__ == "__main__":
    import asyncio
    import sys
    from enum import Enum
    from types import ModuleType

    from rich import print

    # Take classes from the package path; this file runs as a second copy.
    from flow_control.fc2.rewards.base import ActorScorer, score_all
    from flow_control.fc2.rewards.scorers import ocr
    from flow_control.fc2.runtime import Entry, Runtime, current

    for a, b, distance in (
        ("", "", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("kitten", "sitting", 3),
        ("sitting", "kitten", 3),
        ("helloworld", "helloworlb", 1),
        ("flaw", "lawn", 2),
        ("abc", "abc", 0),
        ("ab", "ba", 2),
    ):
        assert ocr.levenshtein(a, b) == distance, (a, b, ocr.levenshtein(a, b))
    assert ocr.quoted_target('Text "Hello World" here') == "helloworld"
    assert ocr.quoted_target('only "one quote') is None
    assert ocr.quoted_target('empty " " target') is None
    assert ocr.text_match("helloworld", ["xx Hello", "World yy"]) == 1.0
    assert ocr.text_match("helloworld", ["Hello Warld"]) == 0.9
    assert ocr.text_match("abc", ["a completely different and long text"]) == 0.0
    assert ocr.text_match("abc", []) == 0.0

    # The stub stands in for rapidocr, which cannot import where cv2 lacks
    # libGL. It reads canned text by the first pixel's red value.
    canned = {0: ["Hello", "World"], 1: ["Hello Wor1d"], 2: [], 3: None}
    engines: list[dict[str, Any]] = []

    class _Result:
        def __init__(self, txts: list[str] | None) -> None:
            self.txts = None if txts is None else tuple(txts)

    class _RapidOCR:
        def __init__(self, params: dict[str, Any]) -> None:
            engines.append(params)

        def __call__(self, array: np.ndarray) -> _Result:
            assert array.dtype == np.uint8 and array.shape[-1] == 3, array.shape
            if array[0, 0, 0] == 4:
                raise RuntimeError("canned OCR failure")
            return _Result(canned[int(array[0, 0, 0])])

    rapidocr = ModuleType("rapidocr")
    vars(rapidocr).update(
        RapidOCR=_RapidOCR,
        EngineType=Enum("EngineType", "ONNXRUNTIME"),
        LangDet=Enum("LangDet", "EN"),
        LangRec=Enum("LangRec", "EN"),
    )
    sys.modules["rapidocr"] = rapidocr

    def image(code: int) -> Tensor:
        pixels = torch.ones(1, 3, 8, 8)
        pixels[0, 0, 0, 0] = code / 255
        return pixels

    prompt = 'A sign that says "Hello World"'
    cases = [
        (image(0), prompt, 1.0),  # contained in the joined text
        (image(1), prompt, 0.9),  # one wrong letter
        (image(2), prompt, 0.0),  # no text
        (image(3), prompt, 0.0),  # a result without texts
        (image(4), prompt, 0.0),  # the backend raises
        (image(0), "no quotes at all", 0.0),
        (image(0), 'empty "" target', 0.0),
    ]

    class _Check(Entry):
        async def main(self) -> None:
            actor = current().actors["ocr"]
            assert isinstance(actor, ocr.OcrReward)
            scores = await asyncio.gather(
                *(actor.score(Row(clean_image=i, prompt=p)) for i, p, _ in cases)
            )
            expected = torch.tensor([[r] for *_, r in cases])
            torch.testing.assert_close(torch.stack(scores), expected)
            raw, normalized = await score_all(
                [ActorScorer(actor="ocr")], Row(clean_image=image(1), prompt=prompt)
            )
            assert raw == normalized and abs(raw[0] - 0.9) < 1e-6, raw

    Runtime(
        actors={"ocr": ocr.OcrReward(micro_batch_size=4)}, entry=_Check(), device="cpu"
    ).run()
    (params,) = engines
    assert params["EngineConfig.onnxruntime.use_cuda"] is False, params
    print(
        "[green]ocr: Levenshtein table, quoted targets, containment, capped"
        " distance, failures score 0, batched through the actor[/green]"
    )
