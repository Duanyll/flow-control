"""FC2 model contracts. Families register from the modules listed in `BUILTINS`."""

from .dit import DenseDiT, DiT, Trajectory
from .learning import LearnableMixin, Learning
from .loader import ModelLoader
from .sampling import Sampling
from .slots import LoRAVariant
from .variants import AliasVariant, EmaVariant, FullVariant, VariantsMixin

BUILTINS = (
    "arch.flux1.base",
    "arch.flux1.fill",
    "arch.flux1.kontext",
    "arch.flux1.d_concat",
    "arch.flux1.n_concat",
    "arch.flux2.base",
    "arch.flux2.kv",
    "arch.ideogram4",
    "arch.qwen.base",
    "arch.qwen.edit",
    "arch.qwen.layered",
    "arch.qwen21",
    "arch.cosmos3.base",
    "arch.cosmos3.kv",
    "arch.flux3",
    "arch.longcat.base",
    "arch.longcat.edit",
    "arch.zimage",
    "arch.krea2",
    "arch.sd3",
    "arch.hidream.base",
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
