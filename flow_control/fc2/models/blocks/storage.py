"""Keep frozen weights in a low-precision dtype and upcast each layer for its forward."""

from collections.abc import Iterable

import torch
from torch import nn

from flow_control.utils.upcasting import apply_layerwise_upcasting

from ..slots import ClonedModule, LoRALinear


def store_frozen_weights(
    model: nn.Module,
    storage: torch.dtype,
    compute: torch.dtype,
    keep: Iterable[nn.Module] = (),
) -> None:
    """Hook the frozen convolutions and linears of `model` to rest in `storage`
    and run in `compute`. Call it once every variant is installed.

    Variant weights keep their dtype: every LoRA slot and whole-module clone,
    which are small, and the modules in `keep`, the fp32 EMA copies. So does
    the module a clone stands in for, because `ClonedModule` casts the clone to
    that module's dtype at each call. Trainable parameters are never cast.
    Hooks add no state and change no parameter name.
    """
    exempt = list(keep)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            exempt.extend(module.lora.values())
        elif isinstance(module, ClonedModule):
            exempt.extend((module.base, *module.clones.values()))
    apply_layerwise_upcasting(
        model, storage_dtype=storage, compute_dtype=compute, skip_modules=exempt
    )


if __name__ == "__main__":
    from contextvars import ContextVar

    from rich import print

    from flow_control.fc2.models.slots import LoRASlot, LoRAVariant

    # A frozen wide projection with a LoRA slot, a cloned module and an fp32
    # copy. Gradients must equal those of weights quantized once up front.
    fp8, bf16 = torch.float8_e4m3fn, torch.bfloat16
    active = ContextVar("variant", default="lora")

    def build() -> nn.Sequential:
        torch.manual_seed(0)
        wide, cloned = nn.Linear(4, 8), nn.Linear(8, 8)
        model = nn.Sequential(wide, cloned, nn.Linear(8, 2)).to(bf16)
        model.requires_grad_(False)
        linear = LoRALinear(wide, active)
        slot = LoRASlot(linear, LoRAVariant(rank=2, init="gaussian"))
        nn.init.normal_(slot.B.weight)
        linear.lora["lora"] = slot
        wrapper = ClonedModule(cloned, active)
        wrapper.clones["lora"] = nn.Linear(8, 8).requires_grad_(True)
        model[0], model[1] = linear, wrapper
        model.add_module("copy", nn.Linear(2, 2))
        return model

    def gradients(model: nn.Sequential) -> list[torch.Tensor]:
        x = torch.randn(3, 4, dtype=bf16, generator=torch.Generator().manual_seed(1))
        model[:3](x).float().square().sum().backward()
        return [p.grad for p in model.parameters() if p.grad is not None]

    stored = build()
    store_frozen_weights(stored, fp8, bf16, keep=[stored.get_submodule("copy")])
    dtypes = {name: p.dtype for name, p in stored.named_parameters()}
    assert dtypes["0.weight"] == dtypes["2.weight"] == fp8
    assert dtypes["0.lora.lora.A.weight"] == dtypes["1.base.weight"] == bf16
    assert dtypes["1.clones.lora.weight"] == dtypes["copy.weight"] == torch.float32

    reference = build()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if dtypes[name] == fp8:
                parameter.copy_(parameter.to(fp8).to(bf16))
    # The fused projection saves the upcast base weight for backward, after
    # which the hook has already put the stored one back.
    got, want = gradients(stored), gradients(reference)
    assert len(got) == 4
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert {name: p.dtype for name, p in stored.named_parameters()} == dtypes
    print("[green]low-precision storage: exemptions and gradients ok[/green]")
