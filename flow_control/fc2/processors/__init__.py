"""Task and preset contracts. Implementations register from the modules in `BUILTINS`."""

from .base import (
    BasePreset,
    BaseProcessor,
    Preset,
    Processor,
    preset_registry,
    task_registry,
)

BUILTINS = (
    "encoders.clip_t5",
    "encoders.qwen3",
    "encoders.qwen25vl",
    "encoders.qwen21",
    "encoders.cosmos3",
    "encoders.flux2",
    "encoders.flux3",
    "encoders.ideogram4",
    "encoders.krea2",
    "encoders.sd3",
    "encoders.hidream",
    "vaes.flux1",
    "vaes.flux2",
    "vaes.qwen",
    "vaes.identity",
    "vaes.ideogram4",
    "presets.flux1",
    "presets.qwen",
    "presets.qwen21",
    "presets.cosmos3",
    "presets.flux2",
    "presets.flux2_kv",
    "presets.flux3",
    "presets.ideogram4",
    "presets.longcat",
    "presets.zimage",
    "presets.krea2",
    "presets.sd3",
    "presets.hidream",
    "tasks.t2i",
    "tasks.tiled_t2i",
    "tasks.t2i_control",
    "tasks.inpaint",
    "tasks.tie",
    "tasks.qwen_layered",
)
"""Implementation modules relative to this package, loaded by `register_builtins()`.
Encoders and VAEs come before the presets that bind them."""

__all__ = [
    "BUILTINS",
    "BasePreset",
    "BaseProcessor",
    "Preset",
    "Processor",
    "preset_registry",
    "task_registry",
]
