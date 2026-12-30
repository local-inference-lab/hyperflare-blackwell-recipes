# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct loading of Inkling 2 vocabulary, whole-head attention and expert intermediate shards."""

from dataclasses import dataclass, replace
from functools import cached_property
import gc
from types import MappingProxyType

import torch

from hyperflare_recipes.components.weights import (
    DirectWeightLoader, quantize_bf16_linear_as, retained_storage_context,
)
from ignition.preparation.persistent import persistent_copy, persistent_zeros

from .attention import AttentionWeights, attention_weights
from .config import ModelConfig, TEXT_PREFIX
from ignition.preparation.rebuild_manifest import weight_container


def scaled_query(query, hidden):
    return persistent_copy(query.float().reshape(-1, hidden) * hidden ** -0.5)


@dataclass(frozen=True)
class ConversionScope:
    """Which target tensor groups an `--online-mxfp8-scope` value converts, and to what.

    The attention group is the fused attention projections and the attention
    output; the head is the target vocabulary head. The token embedding, the
    router, and the routed experts keep the checkpoint's own representation.
    Only MXFP8 attention scopes (`all`, `with-vocabulary-head`) implicitly
    convert the DFlash2 drafter body to MXFP8; `q8*` scopes leave the drafter
    body in checkpoint precision unless `--draft-body-quantization mxfp8` is
    set. Without `--draft-head-quantization`, DSpark and DFlash2 reuse the
    target `weights.head` for proposals (so `with-vocabulary-head` uses MXFP8
    and `q8-head`/`q8-all` use Q8_0), while DSpark's Markov head folds from the
    BF16 checkpoint head unless `--markov-head-quantization` is set.
    """

    attention: str | None
    head: str | None


CONVERSION_SCOPES = MappingProxyType({
    "all": ConversionScope("mxfp8", None),
    "with-vocabulary-head": ConversionScope("mxfp8", "mxfp8"),
    "q8": ConversionScope("q8_0", None),
    "q8-head": ConversionScope(None, "q8_0"),
    # Q8_0 for the attention group and the target head together: each is read
    # once per decoded token, and no single-scope value above converts both.
    "q8-all": ConversionScope("q8_0", "q8_0"),
})


def conversion_scope(name):
    """Return the conversion group `name` selects, or raise for an unknown name."""
    try:
        return CONVERSION_SCOPES[name]
    except KeyError:
        raise ValueError(f"unsupported online conversion scope: {name!r}") from None


def pack_vocabulary_head(codec, head):
    """Convert a rank's BF16 target vocabulary head to the storage `codec` names."""
    if codec == "mxfp8":
        from hyperflare_recipes.components.vocabulary import mxfp8_draft_head
        return mxfp8_draft_head(head)
    return quantize_bf16_linear_as(head, codec=codec)


@weight_container(('attention', 'experts', 'router', 'correction', 'attention_convolution', 'mlp_convolution', 'input_norms', 'mlp_norm', 'attention_query', 'mlp_query', 'controllers', 'message_queries'))
@dataclass(frozen=True)
class LayerWeights:
    attention: AttentionWeights
    experts: object
    router: torch.Tensor
    correction: torch.Tensor
    attention_convolution: torch.Tensor
    mlp_convolution: torch.Tensor
    input_norms: tuple[torch.Tensor, ...]
    mlp_norm: torch.Tensor
    attention_query: torch.Tensor | None
    mlp_query: torch.Tensor
    controllers: object | None = None
    message_queries: torch.Tensor | None = None


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    layers: tuple[LayerWeights, ...]
    embedding: torch.Tensor
    embedding_norm: torch.Tensor
    final_norm: torch.Tensor
    output_query: torch.Tensor
    unembedding: object
    allocated_bytes: int
    draft: object | None = None
    vision: object | None = None
    cross_pass_queries_t: torch.Tensor | None = None
    draft_head: object | None = None
    scale_scratch: tuple[torch.Tensor, ...] = ()

    @property
    def rank(self):
        return self.shard.rank

    @property
    def world(self):
        return self.shard.world_size

    @property
    def head(self):
        return self.unembedding

    @property
    def embed_norm(self):
        return self.embedding_norm

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, drafting=True, vision=True, layers=None,
             draft_head_quantization=None, markov_head_quantization=None,
             speculative_method="dspark", draft_snapshot=None, draft_body_quantization=None,
             online_mxfp8=False, online_mxfp8_scope="all", expert_scale_compression=None):
        before = torch.cuda.memory_allocated(device)
        scope = conversion_scope(online_mxfp8_scope) if online_mxfp8 else ConversionScope(None, None)
        loader_type = InklingWeightLoader
        if "model.llm.embed.weight" in manifest.tensors:
            from .mini_weights import MiniWeightLoader
            loader_type = MiniWeightLoader
        with loader_type(manifest, device, shard=shard, progress=progress, vision=vision,
                         attention_codec=scope.attention,
                         expert_scale_compression=expert_scale_compression) as loader:
            c = loader.config
            count = c.text.layers if layers is None else layers
            if type(count) is not int or not 1 <= count <= c.text.layers:
                raise ValueError("decoder layer count must fit the checkpoint")
            first, last = shard.padded_partition(c.text.vocabulary, alignment=64)
            def queue_vocabulary_rows(name, temporary=False):
                allocate = torch.zeros if temporary else persistent_zeros
                value = allocate((last - first, c.text.hidden), dtype=torch.bfloat16, device=device)
                stop = min(last, c.text.vocabulary)
                loader._copy(value[:stop - first], loader._sources[name][first:stop])
                return value
            embedding = queue_vocabulary_rows(TEXT_PREFIX + ".embed_tokens.weight")
            head = queue_vocabulary_rows("lm_head.weight", temporary=scope.head is not None)
            loader._session.flush()
            loaded = tuple(loader.load_layer(index) for index in range(count))
            scale_scratch = (
                loader.allocated_scale_scratch
                if hasattr(loader, "allocated_scale_scratch")
                else loader.scale_scratch
            )
            if (
                expert_scale_compression is not None
                and c.text.loop is None
                and isinstance(loader, InklingWeightLoader)
                and not scale_scratch
            ):
                raise ValueError(
                    "Inkling 2 --expert-scale-compression csf requires at least one NVFP4 routed expert layer"
                )
            norm, embed_norm, final_query = loader.load_tensors((
                TEXT_PREFIX + ".norm.weight",
                TEXT_PREFIX + ".embed_norm.weight",
                TEXT_PREFIX + ".final_input.query",
            ))
            query = scaled_query(final_query, c.text.hidden)
            tower = None
            if vision:
                import json
                from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
                from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
                from .vision import VisionWeights
                raw = json.loads((manifest.snapshot / "config.json").read_text())
                with torch.device("meta"):
                    module = Inkling2VisionModel(Inkling2VisionConfig.from_dict(
                        raw["vision_config"], **(dict(text_hidden_size=c.text.hidden) if c.text.loop is not None else {})))
                tower = VisionWeights.load(module, loader)
        draft = None
        draft_head = None
        # Convert the target head before the drafter loads. The conversion holds FP32
        # working tensors of the head's size, and the caching allocator keeps the blocks
        # it releases reserved for the rest of the load: that reservation measured
        # 11.5 GiB of the 32 GiB card during a q8-all export, and the drafter's weight
        # read, which allocates through VMM, could not use it. Converting first and
        # returning the released blocks to the driver keeps the load peak inside the
        # card. The drafter still reads the checkpoint BF16 head, which is the input of
        # its proposal-head quantization and of its recurrent output fold, so that head
        # stays alive until the drafter has loaded.
        bf16_head = head
        if scope.head is not None:
            head = pack_vocabulary_head(scope.head, head)
            gc.collect()
            torch.cuda.empty_cache()
        shared = scope.head == "mxfp8" and draft_head_quantization == "mxfp8"
        if drafting:
            if speculative_method == "dflash2":
                from hyperflare_recipes.components.dflash2_weights import DraftWeights as DFlashWeights
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
                from .dflash import load_config as load_dflash_config

                dflash_config = load_dflash_config(draft_snapshot, c.text)
                c = replace(c, draft=dflash_config)
                draft = DFlashWeights.load(
                    draft_snapshot, dflash_config, device, shard,
                    progress=progress,
                    online_mxfp8=(draft_body_quantization == "mxfp8" or scope.attention == "mxfp8"),
                )
                if draft_head_quantization is not None and not shared:
                    draft_head = {"nvfp4": nvfp4_draft_head, "mxfp8": mxfp8_draft_head}[draft_head_quantization](bf16_head)
            else:
                from .dspark_weights import DraftWeights
                draft = DraftWeights.load(manifest.snapshot, c, device, shard, target_head=bf16_head, progress=progress,
                                          draft_head_quantization=None if shared else draft_head_quantization,
                                          markov_head_quantization=markov_head_quantization,
                                          draft_body_quantization=draft_body_quantization)
        del bf16_head
        cross_pass_queries_t = None
        if c.text.loop is not None and count >= c.text.loop.core_end:
            core = range(c.text.loop.core_start, c.text.loop.core_end)
            cross_pass_queries_t = persistent_copy(
                torch.cat([loaded[i].message_queries for i in core], dim=0).t().contiguous()
            )
        return cls(c, shard, loaded, embedding, embed_norm, norm, query, head,
                   torch.cuda.memory_allocated(device) - before, draft, tower, cross_pass_queries_t,
                   draft_head, scale_scratch)


class InklingWeightLoader(DirectWeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, vision=True,
                 attention_codec=None, expert_scale_compression=None):
        super().__init__(manifest, device, progress=progress)
        self.config = ModelConfig.load(manifest.snapshot)
        self.config.validate_shard(shard)
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("Inkling 2 expert scale compression must be None or 'csf'")
        if (
            expert_scale_compression is not None
            and self.config.text.loop is None
            and not any(
                f"{TEXT_PREFIX}.layers.{index}.mlp.experts.0.up_proj.weight_scale_2" in manifest.tensors
                for index in range(self.config.text.layers)
            )
        ):
            raise ValueError(
                "Inkling 2 --expert-scale-compression csf requires at least one NVFP4 routed expert layer"
            )
        self.shard, self.vision = shard, vision
        self.attention_codec = attention_codec
        self.expert_scale_compression = expert_scale_compression

    @property
    def allocated_scale_scratch(self):
        return self.__dict__.get("scale_scratch", ())

    @cached_property
    def scale_scratch(self):
        if self.expert_scale_compression is None or self.config.text.loop is not None:
            return ()
        c = self.config.text
        first, last = self.shard.partition(c.intermediate, alignment=64)
        local = last - first
        w13_rows = (2 * local + 127) // 128 * 128
        w2_cols = (local // 16 + 3) // 4 * 4
        with retained_storage_context():
            return tuple(
                torch.empty(shape, dtype=torch.float8_e4m3fn, device=self.device)
                for shape in ((c.experts, w13_rows, c.hidden // 16), (c.experts, c.hidden, w2_cols))
            )

    @cached_property
    def quantization(self):
        return {name.removesuffix(".weight"): {"quant_algo": "NVFP4", "group_size": 16}
                for name in self.manifest.tensors
                if name.endswith(".weight") and name.removesuffix(".weight") + ".weight_scale_2" in self.manifest.tensors}

    def _selected_names(self):
        return {name for name in super()._selected_names()
                if self.vision or not name.startswith("model.vision_tower.")}

    def load_layer(self, index):
        from .experts import load_experts

        c, s = self.config.text, self.shard
        prefix = f"{TEXT_PREFIX}.layers.{index}"
        a = prefix + ".self_attn"
        q0, q1 = s.partition(c.heads)
        k0, k1 = s.partition(c.kv_heads)
        query_rows = (q0 * c.head_dim, q1 * c.head_dim)
        key_rows = (k0 * c.head_dim, k1 * c.head_dim)
        placed = {}
        for role, name, extent in (("query", "q_proj", query_rows), ("output_gate", "gate_proj", query_rows),
                                   ("key", "k_proj", key_rows), ("value", "v_proj", key_rows),
                                   ("relative_query", "r_proj", (q0 * c.relative_width, q1 * c.relative_width)),
                                   ("sink", "sink_proj", (q0, q1))):
            placed[role] = self.load_linear(a + "." + name, rows=extent, temporary=True)
        placed["output"] = self.load_linear(a + ".o_proj", columns=query_rows,
                                            temporary=self.attention_codec is not None)
        self._require_open()
        for role, name in (("query_clip_scale", "q_l2_clip.scale"),
                           ("relative_clip_scale", "rel_l2_clip.scale")):
            placed[role] = self._queue_tensor(a + "." + name, extent=slice(q0, q1))
        placed["relative_projection"] = self._queue_tensor(a + ".rel_logits_proj.proj")
        if c.local(index):
            for kind in ("key", "value"):
                n = "k" if kind == "key" else "v"
                placed[kind + "_convolution"] = self._queue_tensor(
                    a + f".{n}_sconv.conv1d.weight", extent=slice(*key_rows))
            norms = (self._queue_tensor(prefix + ".input_layernorm.weight"),)
        else:
            for kind in ("key", "value"):
                n = "k" if kind == "key" else "v"
                placed[kind + "_convolution_static"] = self._queue_tensor(
                    a + f".{n}_sconv.static_weight", extent=(slice(None), slice(*key_rows)))
                placed[kind + "_convolution_dynamic"] = self._queue_tensor(
                    a + f".{n}_sconv.weight_proj",
                    extent=slice(k0 * c.convolution_width, k1 * c.convolution_width), temporary=True)
            norms = tuple(self._queue_tensor(prefix + f".{n}_input_layernorm.weight") for n in ("q", "k", "v"))
        raw_attention_query = None if index == 0 else self._queue_tensor(prefix + ".attention_input.query")
        router_raw = self._queue_tensor(prefix + ".mlp.gate.weight", temporary=True)
        correction = self._queue_tensor(prefix + ".mlp.gate.e_score_correction_bias")
        post_attn_conv = self._queue_tensor(prefix + ".post_attention_convolution.conv1d.weight")
        post_mlp_conv = self._queue_tensor(prefix + ".post_mlp_convolution.conv1d.weight")
        post_attn_norm = self._queue_tensor(prefix + ".post_attention_layernorm.weight")
        raw_mlp_query = self._queue_tensor(prefix + ".mlp_input.query")
        self._session.flush()

        attention = attention_weights(placed, local=c.local(index), heads=q1 - q0, kv_heads=k1 - k0,
                                      dim=c.head_dim, width=c.convolution_width,
                                      separate_inputs=c.loop is not None and c.loop.core_start <= index < c.loop.core_end,
                                      projection_codec=self.attention_codec)
        attention_query = None if raw_attention_query is None else scaled_query(raw_attention_query, c.hidden)
        if router_raw.dtype == torch.float32 and bool(torch.equal(router_raw.bfloat16().float(), router_raw)):
            router = persistent_copy(router_raw.bfloat16())
        else:
            router = persistent_copy(router_raw)
        del router_raw
        return LayerWeights(attention,
            load_experts(self, index, shard=s, scale_compression=self.expert_scale_compression),
            router,
            correction,
            post_attn_conv,
            post_mlp_conv, norms,
            post_attn_norm, attention_query,
            scaled_query(raw_mlp_query, c.hidden))
