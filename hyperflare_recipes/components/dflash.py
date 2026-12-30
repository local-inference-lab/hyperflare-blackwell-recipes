# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured full-attention DFlash (DFlashDraftModel) geometry, weights, context projection, and block proposals."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from hyperflare_recipes.components.collectives import PreparedAllReduce, PreparedChunkedAllGather
from hyperflare_recipes.components.dflash2 import (
    PAGE_TOKENS,
    _inverse,
    _norm,
    _projection_activation_mode,
    _rotary,
)
from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry, _matches
from hyperflare_recipes.components.dflash2_preparation import ParallelDraftPreparation
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.grouped_convolution import can_qwen3_rmsnorm, qwen3_rmsnorm
from hyperflare_recipes.components.head_norm_rope import (
    can_qkv_qwen3_norm_rope,
    qkv_qwen3_norm_rope,
    rotary_cos_sin as _rotary_cos_sin,
)
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.paged_batch import rotary_positions
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    GroupedLinearWeights,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_cat
from ignition.preparation.rebuild_manifest import weight_container

if TYPE_CHECKING:
    from b12x.gemm.blockscaled import Weight


def _resolve_block_size(text: dict, options: dict) -> int:
    top_block = text.get("block_size")
    opt_block = options.get("block_size")
    if top_block is not None and opt_block is not None and not _matches(top_block, opt_block):
        raise ValueError("DFlash top-level and dflash_config block_size declarations disagree")
    block_size = top_block if top_block is not None else opt_block
    if type(block_size) is not int or not 2 <= block_size <= 16:
        raise ValueError("DFlash requires an integer block_size in [2, 16]")
    return block_size


@dataclass(frozen=True)
class DFlashConfig:
    """Validated full-attention DFlashDraftModel geometry and its target feature contract.

    Covers Qwen3-architecture full-attention ``DFlashDraftModel`` checkpoints; this is
    distinct from the recipe-local sliding-window/sink ``DFlashConfig`` in
    ``hyperflare_recipes.recipes.mimo_v2.config``.
    """

    text: dict

    @classmethod
    def load(cls, snapshot: str | Path, **kwargs) -> DFlashConfig:
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()), **kwargs)

    @classmethod
    def from_dict(
        cls,
        text: dict,
        *,
        target_hidden: int,
        target_vocabulary: int,
        target_layers: int,
        expected: dict | None = None,
    ) -> DFlashConfig:
        expected = {} if expected is None else expected
        required = dict(
            model_type="qwen3",
            architectures=["DFlashDraftModel"],
            hidden_act="silu",
            dtype="bfloat16",
            attention_bias=False,
            attention_dropout=0.0,
            tie_word_embeddings=False,
        )
        if any(name not in text or not _matches(text[name], value) for name, value in required.items()):
            raise ValueError("unsupported DFlash decoder arithmetic")
        is_causal = text.get("is_causal", False)
        if type(is_causal) is not bool or not _matches(is_causal, expected.get("is_causal", False)):
            raise ValueError("unsupported DFlash decoder causality")
        options = text.get("dflash_config")
        if not isinstance(options, dict):
            raise ValueError("DFlash requires a dflash_config mapping")
        for name, value in expected.items():
            actual = options if name == "dflash_config" else text.get(name)
            matches = (
                all(key in actual and _matches(actual[key], entry) for key, entry in value.items())
                if name == "dflash_config"
                else name in text and _matches(actual, value)
            )
            if not matches:
                raise ValueError(f"DFlash checkpoint disagrees with its declared {name}")
        for name in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
        ):
            if type(text.get(name)) is not int or text[name] <= 0:
                raise ValueError(f"DFlash requires a positive {name}")
        if "max_position_embeddings" in text:
            limit = text["max_position_embeddings"]
            if type(limit) is not int or limit <= 0:
                raise ValueError("DFlash requires a positive max_position_embeddings")
        if text["num_attention_heads"] % text["num_key_value_heads"]:
            raise ValueError("DFlash requires num_key_value_heads to divide num_attention_heads")
        use_sliding_window = text.get("use_sliding_window", False)
        if type(use_sliding_window) is not bool:
            raise ValueError("DFlash use_sliding_window must be a boolean")
        if use_sliding_window:
            raise ValueError("DFlash sliding-window draft is not supported")
        sliding_window = text.get("sliding_window")
        num_layers = text["num_hidden_layers"]
        if sliding_window is not None:
            raise ValueError("DFlash full-attention draft must not set sliding_window")
        if text.get("layer_types") != ["full_attention"] * num_layers:
            raise ValueError("DFlash full-attention draft requires full_attention in every layer")
        rope = text.get("rope_parameters", {})
        if (
            not isinstance(rope, dict)
            or rope.get("rope_type") != "default"
            or float(rope.get("rope_theta", 0)) <= 0
            or float(text.get("rms_norm_eps", 0)) <= 0
        ):
            raise ValueError("DFlash requires default rotary embeddings and positive normalization epsilon")
        num_target_layers = text.get("num_target_layers")
        draft_vocab_size = text.get("draft_vocab_size")
        if (
            text["hidden_size"] != target_hidden
            or type(text.get("vocab_size")) is not int
            or text["vocab_size"] != target_vocabulary
            or (
                draft_vocab_size is not None
                and (type(draft_vocab_size) is not int or draft_vocab_size != target_vocabulary)
            )
            or (
                num_target_layers is not None
                and (type(num_target_layers) is not int or num_target_layers != target_layers)
            )
        ):
            raise ValueError("DFlash draft does not match the target model")
        _resolve_block_size(text, options)
        taps = options.get("target_layer_ids", [])
        if (
            not taps
            or any(type(index) is not int or not 0 <= index < target_layers for index in taps)
            or taps != sorted(set(taps))
        ):
            raise ValueError("DFlash target layers must be distinct ordered decoder indices")
        mask_token_id = options.get("mask_token_id", -1)
        if type(mask_token_id) is not int or not 0 <= mask_token_id < target_vocabulary:
            raise ValueError("DFlash mask token must belong to the target vocabulary")
        for source in (text, options):
            multiplier = source.get("output_multiplier", 1.0)
            if type(multiplier) is bool or multiplier != 1.0:
                raise ValueError("unsupported DFlash output transform")
            softcap = source.get("final_logit_softcapping", None)
            if softcap is not None:
                raise ValueError("unsupported DFlash output transform")
            scale = source.get("input_embedding_scale", 1.0)
            if type(scale) is bool or scale != 1.0:
                raise ValueError("unsupported DFlash input embedding scale")
        return cls(text)

    @property
    def is_causal(self) -> bool:
        return bool(self.text.get("is_causal", False))

    @property
    def is_full_attention(self) -> bool:
        return True

    @property
    def layers(self) -> int:
        return self.text["num_hidden_layers"]

    @property
    def target_layers(self) -> tuple[int, ...]:
        return tuple(self.text["dflash_config"]["target_layer_ids"])

    @property
    def block_size(self) -> int:
        return _resolve_block_size(self.text, self.text["dflash_config"])

    @property
    def max_position_embeddings(self) -> int | None:
        return self.text.get("max_position_embeddings")

    @property
    def noise_token(self) -> int:
        return self.text["dflash_config"]["mask_token_id"]

    @property
    def attention(self) -> DraftAttentionGeometry:
        c = self.text
        return DraftAttentionGeometry(
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["head_dim"],
            c["head_dim"],
            c["head_dim"],
            c["rope_parameters"]["rope_theta"],
            None,
        )

    def validate_context(self, context: int) -> None:
        """Reject a serving context exceeding the draft's declared max_position_embeddings."""
        limit = self.max_position_embeddings
        if limit is not None and context > limit:
            raise ValueError(
                f"context {context:,} exceeds DFlash draft max_position_embeddings {limit:,}"
            )

    def validate_shard(self, shard) -> None:
        self.attention.local(shard)
        shard.partition(self.text["hidden_size"], alignment=64)
        shard.partition(self.text["intermediate_size"], alignment=128)


def draft_page_specs(config: DFlashConfig, shard, *, page_tokens: int = PAGE_TOKENS):
    """Paged FP8 KV storage specs for a full-attention DFlash draft."""
    geometry = config.attention
    _, heads = geometry.local(shard)
    for layer in range(config.layers):
        for name, width in (("key", geometry.key_dim), ("value", geometry.value_dim)):
            yield f"draft{layer}.{name}", (page_tokens * heads * width,)


@weight_container(
    ("qkv", "output", "query_norm", "key_norm", "input_norm", "post_attention_norm", "mlp")
)
@dataclass(frozen=True)
class DFlashLayerWeights:
    qkv: Weight | torch.Tensor
    output: Weight | torch.Tensor
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(("projection", "hidden_norm", "context_kv", "norm", "layers"))
@dataclass(frozen=True)
class DFlashWeights:
    projection: Weight | torch.Tensor
    hidden_norm: torch.Tensor
    context_kv: Weight | torch.Tensor
    norm: torch.Tensor
    layers: tuple[DFlashLayerWeights, ...]

    @classmethod
    def load(cls, snapshot, config: DFlashConfig, device, shard, *, progress=None, online_mxfp8=False):
        config.validate_shard(shard)
        manifest = inspect_indexed_checkpoint(snapshot)
        validate_dflash_metadata(manifest, config)
        c, a = config.text, config.attention
        fc_rows = shard.partition(c["hidden_size"], alignment=64)
        q_range = shard.partition(a.heads * a.key_dim, alignment=a.key_dim)
        first, last = shard.replicated_partition(a.kv_heads)
        kv_range = first * a.key_dim, last * a.key_dim
        intermediate = shard.partition(c["intermediate_size"], alignment=128)
        layers, context_parts = [], []

        def pack(weight):
            return quantize_bf16_linear_as_mxfp8(weight) if online_mxfp8 else weight

        def matrix_extent(rows=None, columns=None):
            return slice(*(rows or (None, None))), slice(*(columns or (None, None)))

        persistent_specs: list[tuple[str, object]] = [
            ("hidden_norm.weight", None),
            ("norm.weight", None),
        ]
        if not online_mxfp8:
            persistent_specs.append(("fc.weight", matrix_extent(rows=fc_rows)))

        layer_temp_plan: list[tuple[tuple[str, object], ...]] = []
        for i in range(config.layers):
            p = f"layers.{i}"
            persistent_specs.extend((
                (p + ".self_attn.q_norm.weight", None),
                (p + ".self_attn.k_norm.weight", None),
                (p + ".input_layernorm.weight", None),
                (p + ".post_attention_layernorm.weight", None),
            ))
            temp_specs: list[tuple[str, object]] = [
                (p + ".self_attn.q_proj.weight", matrix_extent(rows=q_range)),
                (p + ".self_attn.k_proj.weight", matrix_extent(rows=kv_range)),
                (p + ".self_attn.v_proj.weight", matrix_extent(rows=kv_range)),
                (p + ".mlp.gate_proj.weight", matrix_extent(rows=intermediate)),
                (p + ".mlp.up_proj.weight", matrix_extent(rows=intermediate)),
            ]
            o_spec = (p + ".self_attn.o_proj.weight", matrix_extent(columns=q_range))
            down_spec = (p + ".mlp.down_proj.weight", matrix_extent(columns=intermediate))
            if online_mxfp8:
                temp_specs.extend((o_spec, down_spec))
            else:
                persistent_specs.extend((o_spec, down_spec))
            layer_temp_plan.append(tuple(temp_specs))

        concatenate = torch.cat if online_mxfp8 else persistent_cat
        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            pers_names = tuple(name for name, _ in persistent_specs)
            pers_extents = tuple(ext for _, ext in persistent_specs)
            pers = dict(
                zip(
                    pers_names,
                    loader.load_tensors(pers_names, extents=pers_extents, temporary=False),
                    strict=True,
                )
            )
            hidden_norm = pers.pop("hidden_norm.weight")
            norm = pers.pop("norm.weight")
            if online_mxfp8:
                (fc_raw,) = loader.load_tensors(
                    ("fc.weight",),
                    extents=(matrix_extent(rows=fc_rows),),
                    temporary=True,
                )
                projection = pack(fc_raw)
                del fc_raw
            else:
                projection = pers.pop("fc.weight")

            for i, temp_specs in enumerate(layer_temp_plan):
                p = f"layers.{i}"
                temp_names = tuple(name for name, _ in temp_specs)
                temp_extents = tuple(ext for _, ext in temp_specs)
                temps = dict(
                    zip(
                        temp_names,
                        loader.load_tensors(temp_names, extents=temp_extents, temporary=True),
                        strict=True,
                    )
                )
                q_w = temps.pop(p + ".self_attn.q_proj.weight")
                k_w = temps.pop(p + ".self_attn.k_proj.weight")
                v_w = temps.pop(p + ".self_attn.v_proj.weight")
                qkv = concatenate((q_w, k_w, v_w))
                del q_w, k_w, v_w
                context_kv = qkv[q_range[1] - q_range[0]:]
                context_parts.append(context_kv.clone() if online_mxfp8 else context_kv)
                del context_kv
                qkv = pack(qkv)
                o_name = p + ".self_attn.o_proj.weight"
                output = pack(temps.pop(o_name)) if online_mxfp8 else pers.pop(o_name)
                qn = pers.pop(p + ".self_attn.q_norm.weight")
                kn = pers.pop(p + ".self_attn.k_norm.weight")
                inn = pers.pop(p + ".input_layernorm.weight")
                post = pers.pop(p + ".post_attention_layernorm.weight")
                gate_w = temps.pop(p + ".mlp.gate_proj.weight")
                up_w = temps.pop(p + ".mlp.up_proj.weight")
                gate_up = pack(concatenate((gate_w, up_w)))
                del gate_w, up_w
                down_name = p + ".mlp.down_proj.weight"
                down = pack(temps.pop(down_name)) if online_mxfp8 else pers.pop(down_name)
                del temps
                layers.append(DFlashLayerWeights(qkv, output, qn, kn, inn, post, MLPWeights(gate_up, down)))
        context = pack(concatenate(context_parts))
        return cls(projection, hidden_norm, context, norm, tuple(layers))


def validate_dflash_metadata(manifest, config: DFlashConfig) -> None:
    c = config.text
    h, inter = c["hidden_size"], c["intermediate_size"]
    q = c["num_attention_heads"] * c["head_dim"]
    kv = c["num_key_value_heads"] * c["head_dim"]
    head = c["head_dim"]
    expected = {
        "fc.weight": (h, h * len(config.target_layers)),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
    }
    for layer in range(config.layers):
        p = f"layers.{layer}."
        for name, shape in {
            "self_attn.q_proj": (q, h),
            "self_attn.k_proj": (kv, h),
            "self_attn.v_proj": (kv, h),
            "self_attn.o_proj": (h, q),
            "self_attn.q_norm": (head,),
            "self_attn.k_norm": (head,),
            "input_layernorm": (h,),
            "post_attention_layernorm": (h,),
            "mlp.gate_proj": (inter, h),
            "mlp.up_proj": (inter, h),
            "mlp.down_proj": (h, inter),
        }.items():
            expected[p + name + ".weight"] = shape
    if set(manifest.tensors) != set(expected):
        raise ValueError("DFlash checkpoint tensor names disagree with its architecture")
    for name, shape in expected.items():
        tensor = manifest.tensors[name]
        if tensor.shape != shape or tensor.dtype != "BF16":
            raise ValueError(f"{name}: DFlash requires BF16 storage with shape {shape}")


def _cast_kv(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if values.dtype == dtype:
        return values
    if dtype == torch.float8_e4m3fn:
        return values.clamp(-448.0, 448.0).to(dtype)
    raise ValueError(f"unsupported DFlash KV dtype transition: {values.dtype} -> {dtype}")


def stage_paged_tail(
    history: torch.Tensor,
    values: torch.Tensor,
    metadata,
    tail_pages: int,
) -> torch.Tensor:
    """Copy each request's committed partial page and active proposal block into private tail pages."""
    m = metadata
    rows, page_tokens = m.starts.numel(), history.shape[1]
    offsets = torch.arange(tail_pages * page_tokens, device=values.device)[None]
    prefix = m.starts.remainder(page_tokens)[:, None]
    columns = (m.starts // page_tokens).clamp(0, m.page_table.shape[1] - 1)
    requests = torch.arange(rows, device=values.device)
    source_pages = m.page_table[requests, columns].long().clamp_min(0)
    previous = history[source_pages[:, None], offsets.remainder(page_tokens)]
    indices = (m.query_start_loc[:-1, None] + offsets - prefix).clamp(0, values.shape[0] - 1)
    current = _cast_kv(values, history.dtype)[indices]
    valid = (m.lengths[:, None] > 0) & (offsets < prefix + m.lengths[:, None])
    zero = torch.zeros((), dtype=history.dtype, device=values.device)
    return torch.where(
        valid[:, :, None, None],
        torch.where((offsets < prefix)[:, :, None, None], previous, current),
        zero,
    ).view(rows * tail_pages, page_tokens, *values.shape[1:])


class PreparedDFlashContext:
    """Project accepted target features once into each DFlash layer's paged KV cache."""

    def __init__(
        self,
        weights,
        auxiliary: torch.Tensor,
        metadata,
        pool,
        *,
        session,
        name: str,
        workspace,
        runtime,
        coordinator,
        page_tokens: int = PAGE_TOKENS,
        examples=None,
    ):
        del metadata
        c, a = weights.config.draft, weights.config.draft.attention
        self.page_tokens = page_tokens
        tokens, hidden = auxiliary.shape[0], c.text["hidden_size"]
        _, kv_heads = a.local(weights.shard)
        self.kv_heads, self.key_dim, self.value_dim = kv_heads, a.key_dim, a.value_dim
        self.inverse = _inverse(a, auxiliary.device)
        local = declaration_tensor(
            examples,
            "dflash.context.local",
            (tokens, hidden // weights.shard.world_size),
            torch.bfloat16,
            auxiliary.device,
        )
        projected = declaration_tensor(
            examples,
            "dflash.context.projected",
            (tokens, hidden),
            torch.bfloat16,
            auxiliary.device,
        )
        self.project = prepare_projection(
            auxiliary,
            weights.draft.projection,
            local,
            session=session,
            name=name + ".project",
            workspace=workspace,
            activation_mode=_projection_activation_mode(weights.draft.projection),
        ).functional(session=session)
        self.gather = PreparedChunkedAllGather(
            local,
            projected,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".gather",
        )
        self.gather.functional(session=session)
        self.norm = _norm(weights.draft.hidden_norm, c.text["rms_norm_eps"])
        kv_shape = (tokens, c.layers * kv_heads * (a.key_dim + a.value_dim))
        kv = declaration_tensor(examples, "dflash.context.kv", kv_shape, torch.bfloat16, auxiliary.device)
        context_kv = weights.draft.context_kv
        staging = None
        if isinstance(context_kv, GroupedLinearWeights):
            staging = declaration_tensor(
                examples,
                "dflash.context.kv_part",
                (tokens, max(context_kv.widths)),
                kv.dtype,
                auxiliary.device,
            )
        self.project_kv = prepare_projection(
            projected,
            context_kv,
            kv,
            staging=staging,
            session=session,
            name=name + ".kv",
            workspace=workspace,
            activation_mode=_projection_activation_mode(context_kv),
        ).functional(session=session)
        self.layers = []
        for index, layer in enumerate(weights.draft.layers):
            norm = _norm(layer.key_norm, c.text["rms_norm_eps"])
            key = declaration_tensor(
                examples,
                "dflash.context.key",
                (tokens, kv_heads, a.key_dim),
                torch.bfloat16,
                auxiliary.device,
            )
            value = declaration_tensor(
                examples,
                "dflash.context.value",
                (tokens, kv_heads, a.value_dim),
                torch.bfloat16,
                auxiliary.device,
            )
            slots = torch.full((tokens,), -1, dtype=torch.int64, device=auxiliary.device)
            key_cache, value_cache = pool.draft_attention(index, weights.config)
            writer = PreparedPagedKVWriter(
                key,
                value,
                key_cache,
                value_cache,
                slots,
                session=session,
                name=f"{name}.{index}.write",
                caller_owned_placeholders=True,
            ).functional()
            self.layers.append((norm, writer))

    def functional(self):
        return self

    def __call__(self, auxiliary: torch.Tensor, counts: torch.Tensor, metadata) -> None:
        m = metadata
        positions = m.positions
        offset = positions - m.starts[m.requests]
        count = counts[m.requests]
        valid = (positions >= 0) & (offset >= 0) & (offset < count)
        columns = positions.clamp_min(0) // self.page_tokens
        page = m.token_page_table.gather(
            1, columns.clamp(max=m.token_page_table.shape[1] - 1)[:, None]
        ).squeeze(1)
        valid = valid & (page >= 0) & (columns < m.token_page_table.shape[1])
        slots = torch.where(
            valid,
            page.long() * self.page_tokens + positions.remainder(self.page_tokens),
            -1,
        )
        rope = rotary_positions(m)
        gathered = self.gather(self.project(auxiliary))
        if isinstance(self.norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(gathered, self.norm.weight):
            projected = qwen3_rmsnorm(gathered, self.norm.weight, self.norm.variance_epsilon)
        else:
            projected = self.norm(gathered)
        kv = self.project_kv(projected)
        key_shape = (auxiliary.shape[0], self.kv_heads, self.key_dim)
        width = self.kv_heads * self.key_dim
        chunks = kv.view(auxiliary.shape[0], len(self.layers), width + self.kv_heads * self.value_dim)
        for index, (norm, writer) in enumerate(self.layers):
            key = _rotary(norm(chunks[:, index, :width].view(key_shape)), rope, self.inverse)
            value = chunks[:, index, width:].view(auxiliary.shape[0], self.kv_heads, self.value_dim).contiguous()
            writer(key, value, slots)

    def scratch_tensors(self):
        return ()


@dataclass(frozen=True)
class DFlashScratch:
    tokens: int
    hidden_size: int
    local_hidden_size: int
    local_vocabulary_size: int
    vocabulary_size: int
    block_size: int

    @classmethod
    def allocate(cls, config: DFlashConfig, shard, tokens: int, device=None, *, block_size=None) -> DFlashScratch:
        del device
        block_size = config.block_size if block_size is None else block_size
        if tokens <= 0 or tokens % block_size:
            raise ValueError("DFlash scratch requires complete proposal blocks")
        c = config.text
        vocab_width = ((c["vocab_size"] + shard.world_size - 1) // shard.world_size + 63) // 64 * 64
        return cls(
            tokens,
            c["hidden_size"],
            c["hidden_size"] // shard.world_size,
            vocab_width,
            c["vocab_size"],
            block_size,
        )

    def rows(self, tokens: int, samples: int) -> DFlashScratch:
        if not 0 < tokens <= self.tokens or samples != tokens or tokens % self.block_size:
            raise ValueError("DFlash scratch requires complete proposal blocks")
        return type(self)(
            tokens,
            self.hidden_size,
            self.local_hidden_size,
            self.local_vocabulary_size,
            self.vocabulary_size,
            self.block_size,
        )

    @property
    def logit_shape(self) -> tuple[int, int]:
        return self.tokens, self.vocabulary_size

    def scratch_tensors(self):
        return ()


def _dflash_templates(
    config: DFlashConfig,
    shard,
    scratch: DFlashScratch,
    device,
    *,
    page_tokens: int,
    kv_dtype: torch.dtype = torch.float8_e4m3fn,
    examples=None,
):
    attention, text = config.attention, config.text
    tokens, hidden, block = scratch.tokens, scratch.hidden_size, scratch.block_size
    heads, kv_heads = attention.local(shard)
    rows = tokens // block
    tail_pages = (page_tokens - 1 + block + page_tokens - 1) // page_tokens

    def empty(role: str, shape: tuple[int, ...], dtype=torch.bfloat16) -> torch.Tensor:
        return declaration_tensor(examples, "dflash.draft." + role, shape, dtype, device)

    return SimpleNamespace(
        block_size=block,
        tail_pages=tail_pages,
        local_embedding=empty("local_embedding", (tokens, scratch.local_hidden_size)),
        embedding=empty("embedding", (tokens, hidden)),
        normalized=empty("normalized", (tokens, hidden)),
        qkv=empty(
            "qkv",
            (tokens, heads * attention.key_dim + kv_heads * (attention.key_dim + attention.value_dim)),
        ),
        query=empty("query", (tokens, heads, attention.key_dim)),
        key=empty("key", (tokens, kv_heads, attention.key_dim)),
        value=empty("value", (tokens, kv_heads, attention.value_dim)),
        tail_key=empty("tail_key", (rows * tail_pages, page_tokens, kv_heads, attention.key_dim), kv_dtype),
        tail_value=empty("tail_value", (rows * tail_pages, page_tokens, kv_heads, attention.value_dim), kv_dtype),
        attended=empty("attended", (tokens, heads, attention.value_dim)),
        partial=empty("partial", (tokens, hidden)),
        output=empty("output", (tokens, hidden)),
        mlp=SimpleNamespace(
            gate_up=empty("mlp.gate_up", (tokens, 2 * text["intermediate_size"] // shard.world_size)),
            intermediate=empty("mlp.intermediate", (tokens, text["intermediate_size"] // shard.world_size)),
            output=empty("mlp.output", (tokens, hidden)),
        ),
        hidden=empty("hidden", (tokens, hidden)),
        local_logits=empty("local_logits", (tokens, scratch.local_vocabulary_size)),
        gathered_logits=empty("gathered_logits", (tokens, scratch.local_vocabulary_size * shard.world_size)),
    )


class DFlashAttention:
    """Full-attention GQA over paged target context plus a parallel proposal block."""

    def __init__(
        self,
        index: int,
        weights: DFlashLayerWeights,
        source: torch.Tensor,
        config: DFlashConfig,
        model_config,
        scratch,
        metadata,
        pool,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
        page_tokens: int = PAGE_TOKENS,
        inverse=None,
        examples=None,
    ):
        a = config.attention
        self.block_size = scratch.block_size
        self.page_tokens = page_tokens
        self.qkv = prepare_projection(
            source,
            weights.qkv,
            scratch.qkv,
            session=session,
            name=name + ".qkv",
            workspace=workspace,
            activation_mode=_projection_activation_mode(weights.qkv),
        ).functional(session=session)
        self.q_norm = _norm(weights.query_norm, config.text["rms_norm_eps"])
        self.k_norm = _norm(weights.key_norm, config.text["rms_norm_eps"])
        self.inverse = _inverse(a, source.device) if inverse is None else inverse
        rows = metadata.lengths.numel()
        self.key_cache, self.value_cache = pool.draft_attention(index, model_config)
        self.tail_pages = (page_tokens - 1 + self.block_size + page_tokens - 1) // page_tokens
        key_tail_shape = (rows * self.tail_pages, page_tokens, *scratch.key.shape[1:])
        value_tail_shape = (rows * self.tail_pages, page_tokens, *scratch.value.shape[1:])
        if (
            getattr(scratch, "tail_key", None) is not None
            and tuple(scratch.tail_key.shape) == key_tail_shape
            and scratch.tail_key.dtype == self.key_cache.dtype
            and getattr(scratch, "tail_value", None) is not None
            and tuple(scratch.tail_value.shape) == value_tail_shape
            and scratch.tail_value.dtype == self.value_cache.dtype
        ):
            tail_key = scratch.tail_key
            tail_value = scratch.tail_value
        else:
            tail_key = declaration_tensor(
                examples, "dflash.draft.tail_key", key_tail_shape, self.key_cache.dtype, source.device
            )
            tail_value = declaration_tensor(
                examples, "dflash.draft.tail_value", value_tail_shape, self.value_cache.dtype, source.device
            )
        tuning_pages = int(pool.memory_capacity[1].item()) if hasattr(pool, "memory_capacity") else None
        self.attention = PreparedPagedAttention(
            scratch.query,
            self.key_cache,
            self.value_cache,
            metadata.page_table,
            metadata.lengths,
            metadata.query_start_loc,
            scratch.attended,
            mode="verify",
            width=self.block_size,
            window=-1,
            causal=bool(getattr(config, "is_causal", False)),
            tail_key=tail_key,
            tail_value=tail_value,
            tuning_page_count=tuning_pages,
            session=session,
            workspace=workspace,
            name=name + ".attention",
            caller_owned_placeholders=True,
        ).functional(
            session=session,
            page_table=None,
            cache_seqlens=None,
            cu_seqlens_q=None,
            tail_key=None,
            tail_value=None,
        )
        self.output = prepare_projection(
            scratch.attended.flatten(1),
            weights.output,
            scratch.partial,
            session=session,
            name=name + ".output",
            workspace=workspace,
            activation_mode=_projection_activation_mode(weights.output),
        ).functional(session=session)
        self.reduce = PreparedAllReduce(
            scratch.partial,
            scratch.output,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".reduce",
        ).functional(session=session)
        self.query_shape = tuple(scratch.query.shape)
        self.key_shape = tuple(scratch.key.shape)
        self.value_shape = tuple(scratch.value.shape)

    def project(self, source: torch.Tensor, metadata, *, rotary_cos_sin=None):
        m = metadata
        q_heads, key_dim = self.query_shape[1], self.query_shape[2]
        kv_heads, value_dim = self.key_shape[1], self.value_shape[2]
        q_width = q_heads * key_dim
        kv_width = kv_heads * key_dim
        projected = self.qkv(source)
        if (
            isinstance(self.q_norm, Qwen3RMSNorm)
            and isinstance(self.k_norm, Qwen3RMSNorm)
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
            and projected.shape[0] == self.query_shape[0]
            and self.key_shape[2] == key_dim
            and self.value_shape[1] == kv_heads
            and self.inverse.ndim == 1
            and self.inverse.numel() * 2 == key_dim
            and projected.is_cuda
            and projected.dtype == torch.bfloat16
        ):
            cos_sin = rotary_cos_sin
            if cos_sin is None:
                rope_pos = rotary_positions(m)
                if (
                    rope_pos.device == projected.device
                    and self.inverse.device == projected.device
                    and rope_pos.ndim in (1, 2)
                    and rope_pos.shape[0] == projected.shape[0]
                ):
                    cos_sin = _rotary_cos_sin(rope_pos, self.inverse, projected.dtype)
            if cos_sin is not None and can_qkv_qwen3_norm_rope(
                projected,
                self.q_norm.weight,
                self.k_norm.weight,
                cos_sin,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=key_dim,
                value_dim=value_dim,
                eps=self.q_norm.variance_epsilon,
            ):
                query, key, value = qkv_qwen3_norm_rope(
                    projected,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos_sin,
                    q_heads=q_heads,
                    kv_heads=kv_heads,
                    head_dim=key_dim,
                    eps=self.q_norm.variance_epsilon,
                )
                return query, key, value
        q, k, v = projected.split((q_width, kv_width, kv_heads * value_dim), -1)
        rope_pos = rotary_positions(m)
        query = _rotary(self.q_norm(q.view(self.query_shape)), rope_pos, self.inverse)
        key = _rotary(self.k_norm(k.view(self.key_shape)), rope_pos, self.inverse)
        value = v.view(self.value_shape).contiguous()
        return query, key, value

    def __call__(self, source: torch.Tensor, metadata, *, rotary_cos_sin=None) -> torch.Tensor:
        m = metadata
        query, key, value = self.project(source, m, rotary_cos_sin=rotary_cos_sin)
        tail_key = stage_paged_tail(self.key_cache, key, m, self.tail_pages)
        tail_value = stage_paged_tail(self.value_cache, value, m, self.tail_pages)
        lengths = torch.where(m.lengths > 0, m.starts + m.lengths, 0).int()
        attended = self.attention(
            query,
            page_table=m.page_table,
            cache_seqlens=lengths,
            cu_seqlens_q=m.query_start_loc,
            tail_key=tail_key,
            tail_value=tail_value,
        )
        return self.reduce(self.output(attended.flatten(1)))


class PreparedDFlashDraft:
    """Captured parallel block proposal forward for a full-attention DFlashDraftModel."""

    selector = None
    shortlist_output = False
    selector_pre_sliced = False
    logit_slice = None
    logit_pre_sliced = False

    def __init__(
        self,
        weights,
        scratch: DFlashScratch,
        metadata,
        pool,
        *,
        runtime,
        vocabulary_runtime,
        embedding_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        embedding: torch.Tensor,
        head,
        page_tokens: int = PAGE_TOKENS,
        examples=None,
        logit_slice: tuple[int, int] | None = None,
        valid_vocabulary: int | None = None,
        head_activation_mode: str = "a16",
    ):
        rows = metadata.starts.numel()
        if rows <= 0 or scratch.tokens != rows * scratch.block_size:
            raise ValueError("DFlash draft requires complete proposal blocks for every batch row")
        if logit_slice is not None:
            if metadata.sample_indices.numel() != scratch.tokens:
                raise ValueError("draft logit_slice requires sample indices covering every block position")
            if (
                not isinstance(logit_slice, tuple)
                or len(logit_slice) != 2
                or type(logit_slice[0]) is not int
                or type(logit_slice[1]) is not int
            ):
                raise ValueError("draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not 0 <= start < stop <= scratch.block_size:
                raise ValueError(
                    f"draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {scratch.block_size}"
                )
            self.logit_slice = (start, stop)
            self.logit_pre_sliced = True
            output_positions = stop - start
        else:
            output_positions = scratch.block_size
        head_rows = rows * output_positions
        valid_vocab = scratch.vocabulary_size if valid_vocabulary is None else valid_vocabulary
        self.logit_shape = (head_rows, valid_vocab)
        self.logit_dtype = torch.bfloat16
        self.local_logit_dtype = torch.bfloat16
        self.local_logit_shape = (head_rows, scratch.local_vocabulary_size)
        c = weights.config.draft
        kv_dtype = pool.draft_attention(0, weights.config)[0].dtype if weights.draft.layers else torch.float8_e4m3fn
        s = _dflash_templates(
            c,
            weights.shard,
            scratch,
            embedding.device,
            page_tokens=page_tokens,
            kv_dtype=kv_dtype,
            examples=examples,
        )
        self.embedding = PreparedShardedEmbedding(
            embedding,
            metadata.token_ids,
            s.local_embedding,
            s.embedding,
            runtime=embedding_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".embedding",
            num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)
        self.shared_inverse = _inverse(c.attention, embedding.device) if weights.draft.layers else None
        self.layers = []
        for index, layer in enumerate(weights.draft.layers):
            prefix = f"{name}.layer{index}"
            attention = DFlashAttention(
                index,
                layer,
                s.normalized,
                c,
                weights.config,
                s,
                metadata,
                pool,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".attention",
                workspace=workspace,
                page_tokens=page_tokens,
                inverse=self.shared_inverse,
                examples=examples,
            )
            mlp_mode = (
                "a16"
                if _projection_activation_mode(layer.mlp.gate_up) == "a16"
                or _projection_activation_mode(layer.mlp.down) == "a16"
                else "auto"
            )
            mlp = PreparedMLP(
                s.normalized,
                layer.mlp,
                s.mlp.gate_up,
                s.mlp.intermediate,
                s.mlp.output,
                session=session,
                name=prefix + ".mlp",
                workspace=workspace,
                activation_mode=mlp_mode,
            ).functional(session=session)
            reduction = PreparedAllReduce(
                s.mlp.output,
                s.output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".mlp.reduce",
            ).functional(session=session)
            self.layers.append((
                _norm(layer.input_norm, c.text["rms_norm_eps"]),
                attention,
                _norm(layer.post_attention_norm, c.text["rms_norm_eps"]),
                mlp,
                reduction,
            ))
        self.norm = _norm(weights.draft.norm, c.text["rms_norm_eps"])
        head_hidden = s.hidden[:head_rows]
        head_local_logits = s.local_logits[:head_rows]
        head_gathered_logits = s.gathered_logits[:head_rows]
        self.head = PreparedVocabularyProjection(
            head_hidden,
            head,
            head_local_logits,
            head_gathered_logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            activation_mode=head_activation_mode,
            workspace=workspace,
        ).functional(session=session)
        self.block_size = scratch.block_size
        self.hidden_size = scratch.hidden_size
        self.vocabulary_size = valid_vocab

    @property
    def _output_positions(self) -> int:
        return self.block_size if self.logit_slice is None else self.logit_slice[1] - self.logit_slice[0]

    def release_outputs(self):
        return self

    def forward(self, metadata):
        m = metadata
        hidden = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1])
        sample_indices = m.sample_indices
        if self.logit_slice is not None:
            start, stop = self.logit_slice
            sample_indices = sample_indices.view(-1, self.block_size)[:, start:stop].reshape(-1)
        cos_sin = None
        if (
            self.shared_inverse is not None
            and self.shared_inverse.is_cuda
            and self.shared_inverse.ndim == 1
            and hidden.is_cuda
            and hidden.dtype == torch.bfloat16
        ):
            rope_pos = rotary_positions(m)
            if (
                rope_pos.device == self.shared_inverse.device
                and rope_pos.ndim in (1, 2)
                and rope_pos.shape[0] == hidden.shape[0]
            ):
                cos_sin = _rotary_cos_sin(rope_pos, self.shared_inverse, hidden.dtype)
        for input_norm, attention, post_norm, mlp, reduce in self.layers:
            if isinstance(input_norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(hidden, input_norm.weight):
                normalized = qwen3_rmsnorm(hidden, input_norm.weight, input_norm.variance_epsilon)
            else:
                normalized = input_norm(hidden)
            hidden = hidden + attention(normalized, m, rotary_cos_sin=cos_sin)
            if isinstance(post_norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(hidden, post_norm.weight):
                normalized = qwen3_rmsnorm(hidden, post_norm.weight, post_norm.variance_epsilon)
            else:
                normalized = post_norm(hidden)
            hidden = hidden + reduce(mlp(normalized))
        if isinstance(self.norm, Qwen3RMSNorm) and can_qwen3_rmsnorm(
            hidden, self.norm.weight, indices=sample_indices
        ):
            head_hidden = qwen3_rmsnorm(
                hidden, self.norm.weight, self.norm.variance_epsilon, indices=sample_indices
            )
        else:
            head_hidden = self.norm(hidden[sample_indices])
        logits = self.head(head_hidden)
        if logits.shape[-1] != self.vocabulary_size:
            logits = logits[:, : self.vocabulary_size].contiguous()
        return head_hidden, logits

    def __call__(self, metadata):
        head_hidden, logits = self.forward(metadata)
        return logits, None, {"head_hidden": head_hidden.view(-1, self._output_positions, self.hidden_size)}

    def scratch_tensors(self):
        return ()


def configure_dflash_draft(
    *,
    examples,
    weights,
    pool,
    requests,
    decoder,
    embedding,
    head,
    page_tokens,
    block_size,
    coordinator,
    gather_runtime,
    valid_vocabulary,
    head_activation_mode,
    **_unused,
):
    """Build full-attention DFlash forward factories and scratch."""
    forwards = SimpleNamespace(
        decoder=decoder,
        context=partial(
            PreparedDFlashContext,
            runtime=gather_runtime,
            coordinator=coordinator,
            page_tokens=page_tokens,
            examples=examples,
        ),
        draft=partial(
            PreparedDFlashDraft,
            embedding=embedding,
            head=head,
            valid_vocabulary=valid_vocabulary,
            embedding_runtime=gather_runtime,
            page_tokens=page_tokens,
            examples=examples,
            head_activation_mode=head_activation_mode,
        ),
        markov=None,
    )
    draft_scratch = DFlashScratch.allocate(
        weights.config.draft,
        weights.shard,
        requests.capacity * block_size,
        pool.backing.device,
        block_size=block_size,
    )
    return forwards, draft_scratch


class DFlashPreparation(ParallelDraftPreparation):
    """Shared DFlashDraftModel owners for captured target-verification rounds."""

    _label = "DFlash"

    def __init__(self, *args, verification_width: int = 16, **kwargs):
        super().__init__(*args, verification_width=verification_width, **kwargs)

    def _configure_draft(self, **kwargs):
        return configure_dflash_draft(examples=self.examples, **kwargs)
