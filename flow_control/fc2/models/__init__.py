"""FC2 model contracts. Families register from the modules listed in `BUILTINS`."""

from .dit import DenseDiT, DiT, Trajectory
from .learning import AdamW, LearnableMixin, Learning
from .loader import ModelLoader
from .sampling import Sampling
from .slots import LoRAVariant
from .variants import AliasVariant, EmaVariant, FullVariant, VariantsMixin

BUILTINS = (
    "arch.flux1.base",
    "arch.ideogram4",
)
"""Implementation modules relative to this package, loaded by `register_builtins()`."""

__all__ = [
    "BUILTINS",
    "AdamW",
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
