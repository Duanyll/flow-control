"""Cosmos3 KV: the text stream runs once per trajectory, then only its keys and values."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Literal, cast

import torch
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_cosmos3 import (
    Cosmos3AttnProcessor,
    Cosmos3PackedMoTAttention,
    _rotate_half,
)
from pydantic import PrivateAttr
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry

from ...loader import ModelLoader
from .base import Cosmos3DiT
from .packing import Cosmos3Pack

type TextKV = dict[int, tuple[Tensor, Tensor]]
"""Per layer, the text stream's keys as the generation stream reads them (after
the key norm and the rotary embedding) and its values."""


class _LayerKV:
    """One slot shared by all weight copies of the same layer.

    Access it directly in the compiled block. Indexing a dict by layer there
    would make Dynamo specialize every graph on the layer number.
    """

    pair: tuple[Tensor, Tensor] | None = None

    def __deepcopy__(self, memo: dict[int, Any]) -> _LayerKV:
        return self


class Cosmos3KVState:
    """What the attention processors of one actor read during one forward.

    The actor arms it around a single transformer call on the device thread.
    Unarmed, the processors compute the upstream attention.

    The handle is the actor's, not a module's: a deep copy of a module (a full
    variant, an EMA copy, a cloned layer) copies its processors, and the
    copies keep reading this handle.
    """

    def __init__(self) -> None:
        self.mode: Literal["extract", "cached"] | None = None
        self.layers: dict[int, _LayerKV] = {}

    @property
    def kv(self) -> TextKV:
        return {
            i: slot.pair for i, slot in self.layers.items() if slot.pair is not None
        }

    def __deepcopy__(self, memo: dict[int, Any]) -> Cosmos3KVState:
        return self

    @contextmanager
    def armed(self, mode: Literal["extract", "cached"], kv: TextKV) -> Generator[None]:
        """`extract` fills `kv` layer by layer, `cached` reads it."""
        self.mode = mode
        try:
            if mode == "cached":
                for index, pair in kv.items():
                    self.layers[index].pair = pair
            yield
            if mode == "extract":
                kv.update(self.kv)
        finally:
            self.mode = None
            for slot in self.layers.values():
                slot.pair = None


class Cosmos3KVAttnProcessor(Cosmos3AttnProcessor):
    """The upstream dual-pathway attention, keeping or replaying the text
    stream's keys and values.

    The body follows `Cosmos3AttnProcessor.__call__` step for step and keeps
    its tensor calls, so that an upstream change stays easy to diff. The
    additions are the branches on `state.mode` around the text pathway.
    """

    def __init__(self, layer: int, state: Cosmos3KVState) -> None:
        self.layer = layer
        self.state = state
        self.slot = state.layers.setdefault(layer, _LayerKV())

    def __call__(
        self,
        attn: Cosmos3PackedMoTAttention,
        und_seq: Tensor,
        gen_seq: Tensor,
        rotary_emb: tuple[Tensor, Tensor, Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        state = self.state
        cos_und, sin_und, cos_gen, sin_gen = rotary_emb

        q_gen = attn.add_q_proj(gen_seq).view(
            -1, attn.num_attention_heads, attn.head_dim
        )
        k_gen = attn.add_k_proj(gen_seq).view(
            -1, attn.num_key_value_heads, attn.head_dim
        )
        v_gen = attn.add_v_proj(gen_seq).view(
            -1, attn.num_key_value_heads, attn.head_dim
        )
        q_gen = attn.norm_added_q(q_gen)
        k_gen = attn.norm_added_k(k_gen)
        cos_gen = cos_gen.unsqueeze(1)
        sin_gen = sin_gen.unsqueeze(1)
        q_gen = q_gen * cos_gen + _rotate_half(q_gen) * sin_gen
        k_gen = k_gen * cos_gen + _rotate_half(k_gen) * sin_gen

        if state.mode == "cached":
            # The text stream is empty: the layer's residual adds, norms and
            # MLP still run, on zero rows.
            assert self.slot.pair is not None
            k_und_for_gen, v_und = self.slot.pair
            und_out = und_seq
        else:
            q_und = attn.to_q(und_seq).view(-1, attn.num_attention_heads, attn.head_dim)
            k_und = attn.to_k(und_seq).view(-1, attn.num_key_value_heads, attn.head_dim)
            v_und = attn.to_v(und_seq).view(-1, attn.num_key_value_heads, attn.head_dim)
            q_und = attn.norm_q(q_und)
            k_und = attn.norm_k(k_und)
            k_und_for_gen = (
                attn.k_norm_und_for_gen(k_und)
                if attn.k_norm_und_for_gen is not None
                else k_und
            )
            cos_und = cos_und.unsqueeze(1)
            sin_und = sin_und.unsqueeze(1)
            q_und = q_und * cos_und + _rotate_half(q_und) * sin_und
            k_und = k_und * cos_und + _rotate_half(k_und) * sin_und
            k_und_for_gen = (
                k_und_for_gen * cos_und + _rotate_half(k_und_for_gen) * sin_und
            )

            # Causal pathway: the text attends to itself.
            causal_out = dispatch_attention_fn(
                q_und.unsqueeze(0),
                k_und.unsqueeze(0),
                v_und.unsqueeze(0),
                is_causal=True,
                enable_gqa=True,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
            und_out = attn.to_out(causal_out.squeeze(0).flatten(-2, -1))
            if state.mode == "extract":
                self.slot.pair = (k_und_for_gen, v_und)

        # Full pathway: the generation stream attends to the text and itself.
        all_k = torch.cat([k_und_for_gen, k_gen], dim=0)
        all_v = torch.cat([v_und, v_gen], dim=0)
        full_out = dispatch_attention_fn(
            q_gen.unsqueeze(0),
            all_k.unsqueeze(0),
            all_v.unsqueeze(0),
            is_causal=False,
            enable_gqa=True,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        gen_out = attn.to_add_out(full_out.squeeze(0).flatten(-2, -1))
        return und_out, gen_out


@actor_registry.register("cosmos3_kv")
class Cosmos3KVDiT(Cosmos3DiT):
    """Cosmos3 with the text stream's keys and values kept across a trajectory.

    The text stream never attends to image tokens and carries no time
    embedding, so in every layer its keys and values depend on the prompt's
    ids and the weights, and on nothing else of the row. Inside a trajectory
    the first forward of a prompt **extracts** them. Every later forward of
    that prompt is **cached**: the transformer receives the image tokens
    alone, the text tower is skipped and the velocity is the same. Cosmos3's
    JSON prompts run to 1.7k to 2.9k ids against some hundreds of image
    tokens, so the text tower is a large part of every step. A forward that
    may keep nothing (grad on, `use_cache` off, no trajectory) is the
    parent's.

    Every mode enters every layer, so an idle shard member forwarding the
    padding row stays aligned with one that replays.

    Under `torch_compile` the layers share the extract and cached graphs for
    each pair of prompt length and image size.
    """

    type: Literal["cosmos3_kv"] = "cosmos3_kv"

    _kv: Cosmos3KVState = PrivateAttr(default_factory=Cosmos3KVState)

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        model = super().build_model(loader, meta)
        for index, layer in enumerate(cast(Any, model).layers):
            layer.self_attn.set_processor(Cosmos3KVAttnProcessor(index, self._kv))
        return model

    def _transformer(
        self, row: Row, sequence: Cosmos3Pack, **vision: Any
    ) -> list[Tensor]:
        # The keys and values come from the prompt's ids alone. They are the
        # anchor, so each branch of CFG keeps its own.
        kept = self.cache(row, row["prompt_embeds"])
        if kept is None:
            return super()._transformer(row, sequence, **vision)
        cached = "kv" in kept
        kv: TextKV = kept["kv"] if cached else {}
        with self._kv.armed("cached" if cached else "extract", kv):
            predictions, _, _ = self.selected_model(
                **sequence.transformer_kwargs(cached=cached),
                **vision,
                return_dict=False,
            )
        kept["kv"] = kv
        return predictions


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from diffusers import Cosmos3OmniTransformer
    from rich import print

    from flow_control.fc2.models.sampling import Sampling
    from flow_control.fc2.models.variants import EmaVariant
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime, op
    from flow_control.fc2.samplers.predictions.cfg import CfgPrediction
    from flow_control.fc2.samplers.predictions.model import ModelPrediction
    from flow_control.fc2.samplers.trajectories.grid import GridSampler
    from flow_control.fc2.samplers.transitions.euler import EulerTransition

    # Each forward: the weights it ran on, its mode and its sequence length.
    forwards: list[tuple[str, str | None, int]] = []

    class _Probe(Cosmos3KVDiT):
        @op
        def watch(self) -> None:
            """Move the EMA copy off the base and log every forward."""
            rng = torch.Generator().manual_seed(3)
            copy = self.weights.full["ema"]
            with torch.no_grad():
                for p in copy.parameters():
                    p.add_(torch.randn(p.shape, generator=rng) * 0.05)
            self.weights_changed()
            models: dict[str, Any] = {"base": self.model, "ema": copy}
            for name, model in models.items():
                model.register_forward_pre_hook(
                    lambda module, args, kwargs, name=name: forwards.append(
                        (name, self._kv.mode, kwargs["sequence_length"])
                    ),
                    with_kwargs=True,
                )
            # The copy has processors of its own, on the actor's handle.
            base, ema = (
                [layer.self_attn.processor for layer in model.layers]
                for model in models.values()
            )
            assert all(a is not b for a, b in zip(base, ema, strict=True))
            assert all(p.state is self._kv for p in (*base, *ema))

    class _Check(Entry):
        policy: ActorName[_Probe] = Binding("policy", _Probe)
        plain: ActorName[_Probe] = Binding("plain", _Probe)

        async def main(self) -> None:
            for binding in (self.policy, self.plain):
                await binding.get().watch()
            rng = torch.Generator().manual_seed(0)
            row = Row(
                image_size=(64, 96),
                noisy_latents=torch.randn(1, 6, 16, generator=rng),
                prompt_embeds=torch.randint(0, 64, (1, 7), generator=rng),
                negative={"prompt_embeds": torch.randint(0, 64, (1, 4), generator=rng)},
            )
            # Positive branch on the base weights, negative on the EMA copy.
            guided = CfgPrediction(scale=2, negative=ModelPrediction(variant="ema"))
            sampler = GridSampler(
                steps=3, transition=EulerTransition(prediction=guided)
            )
            cached = (await Sampling(dit=self.policy, sampler=sampler)(row))["latents"]
            # One forward over [text | image] per branch, then the image alone.
            expected = [("base", "extract", 13), ("ema", "extract", 10)]
            expected += [("base", "cached", 6), ("ema", "cached", 6)] * 2
            assert forwards == expected, forwards
            forwards.clear()
            again = (await Sampling(dit=self.plain, sampler=sampler)(row))["latents"]
            assert forwards == [("base", None, 13), ("ema", None, 10)] * 3, forwards
            torch.testing.assert_close(cached, again, rtol=0, atol=0)

            # Without a trajectory nothing is kept, and the prompt matters.
            actor = self.policy.get()
            point = row | {"sigma": 0.6}
            forwards.clear()
            alone = await actor.velocity(point)
            other = point | {"prompt_embeds": row["prompt_embeds"].flip(1)}
            assert not torch.allclose(await actor.velocity(other), alone)
            assert [mode for _, mode, _ in forwards] == [None, None], forwards

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Cosmos3OmniTransformer(
                head_dim=16,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=2,
                latent_channel=4,
                patch_latent_dim=16,
                vocab_size=64,
                rope_axes_dim=[4, 2, 2],
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        variants = {"ema": EmaVariant(of="base", decay=0.9)}
        Runtime(
            actors={
                "policy": _Probe(loader=loader, variants=variants),
                "plain": _Probe(loader=loader, variants=variants, use_cache=False),
            },
            entry=_Check(),
            device="cpu",
        ).run()
    print(
        "[green]cosmos3 kv: one extract per prompt and weight copy, replays equal ok[/green]"
    )
