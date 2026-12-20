"""FC2 model contracts. Families register from the modules listed in `BUILTINS`."""

from .dit import DenseDiT, DiT, Trajectory
from .learning import LearnableMixin, Learning
from .loader import ModelLoader
from .sampling import Sampling
from .slots import LoRAVariant
from .variants import AliasVariant, EmaVariant, FullVariant, VariantsMixin

BUILTINS = (
    "arch.flux1.base",
    "arch.ideogram4",
    "arch.qwen.base",
    "arch.qwen.edit",
    "arch.qwen.layered",
    "arch.cosmos3.base",
)
"""Implementation modules relative to this package, loaded by `register_builtins()`."""

__all__ = [
    "BUILTINS",
    "AliasVariant",
    "DenseDiT",
    "DiT",
    "EmaVariant",
    "FullVariant",
    "LearnableMixin",
    "Learning",
    "LoRAVariant",
    "ModelLoader",
    "Sampling",
    "Trajectory",
    "VariantsMixin",
]
