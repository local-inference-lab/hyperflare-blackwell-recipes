# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry and source ownership for DeepSeek V4.1 Flash."""

import heapq
import json
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt
from pathlib import Path

from hyperflare_recipes.parameters import mxfp8_packed_bytes


@dataclass(frozen=True)
class CacheSource:
    layer: int
    ratio: int

    def records(self, tokens):
        if tokens % self.ratio:
            raise ValueError("cache page tokens must be divisible by the compression ratio")
        return tokens // self.ratio


@dataclass(frozen=True)
class DSparkConfig:
    layers: int
    block_size: int
    noise_token: int
    target_layers: tuple[int, ...]
    markov_rank: int
    experts: int
    top_k: int

    @classmethod
    def from_text(cls, text):
        result = cls(text["num_nextn_predict_layers"], text["dspark_block_size"],
            text["dspark_noise_token_id"], tuple(text["dspark_target_layer_ids"]),
            text["dspark_markov_rank"], text["dspark_n_routed_experts"],
            text["dspark_num_experts_per_tok"])
        if (result.layers != 3 or result.block_size < 1 or result.markov_rank != 256
                or result.experts != 128 or result.top_k != 3
                or not 0 <= result.noise_token < text["vocab_size"]
                or not result.target_layers or tuple(sorted(set(result.target_layers))) != result.target_layers
                or any(not 0 <= i < text["num_hidden_layers"] for i in result.target_layers)):
            raise ValueError("unsupported DeepSeek V4.1 Flash DSpark geometry")
        start = text["num_hidden_layers"]
        if text["compress_ratios"][start:start + result.layers] != [0] * result.layers:
            raise ValueError("DSpark stages require uncompressed sliding-window attention")
        return result


TEXT_GEOMETRY = {
    "hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 64,
    "num_key_value_heads": 1, "head_dim": 512, "qk_rope_head_dim": 64,
    "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8,
    "vocab_size": 129280, "moe_intermediate_size": 2304, "n_routed_experts": 384,
    "n_shared_experts": 1, "num_experts_per_tok": 6, "scoring_func": "sqrtsoftplus",
    "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
    "candidate_topk_blocks": 2048, "candidate_block_size": 8, "hc_mult": 4,
    "sliding_window": 128, "engram_max_ngram_size": 4, "engram_n_heads": 8,
    "engram_head_dim": 256,
}

QUALIFIED_ENCODER_SCHEDULE = {
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "candidate_source_layer_id": 20,
}


def full_attention_encoder_layers(config):
    """Encoder layers without global KV compression or sparse indexing (`pipelined_attn == 'full'`)."""
    stop = config.decoder_start
    if stop is None:
        return ()
    kv_sources = set(config.text["kv_source_layer_ids"])
    index_sources = set(config.text["index_source_layer_ids"])
    return tuple(i for i in range(stop) if i not in kv_sources and i not in index_sources)


def row_shard_attention_encoder_layers(config):
    """Encoder layers prior to `decoder_start` when candidate selection begins at or after the boundary."""
    stop = config.decoder_start
    if stop is None or config.text["candidate_source_layer_id"] < stop:
        return ()
    return tuple(range(stop))


def replicated_attention_layer_bytes(text=TEXT_GEOMETRY) -> int:
    """Per-rank device bytes for one layer's replicated MXFP8 projections and FP32 sinks.

    Accounts for FP8 weight values plus both retained MXFP8 scale layouts (`scale_rows` and
    `scale_mma`, 1 byte per 32 elements each) across `wq_b`, `wo_a`, and `wo_b`, plus the
    FP32 `attn_sink` vector (44,564,480 + 80,216,064 + 256 = 124,780,800 bytes).
    """
    heads_dim = text["num_attention_heads"] * text["head_dim"]
    groups_rank = text["o_groups"] * text["o_lora_rank"]
    group_width = heads_dim // text["o_groups"]
    q_b_bytes = mxfp8_packed_bytes(heads_dim, text["q_lora_rank"])
    wo_a_bytes = mxfp8_packed_bytes(groups_rank, group_width)
    wo_b_bytes = mxfp8_packed_bytes(text["hidden_size"], groups_rank)
    sink_bytes = text["num_attention_heads"] * 4
    return q_b_bytes + wo_a_bytes + wo_b_bytes + sink_bytes


def replicated_attention_bytes(world_size, *, prompt_logprobs=False, mtp_only=False, config=None) -> int:
    """Per-rank device weight bytes replicated beside decode partitions for row-sharded attention."""
    del prompt_logprobs, mtp_only
    if world_size < 2:
        return 0
    if config is None:
        config = ModelConfig({**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE}, {})
    layers = row_shard_attention_encoder_layers(config)
    if not layers:
        return 0
    return len(layers) * replicated_attention_layer_bytes(config.text)


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def _shared_mlp_layer_bytes(text=TEXT_GEOMETRY) -> int:
    """Per-rank device bytes for one layer's full MXFP8 shared MLP (`w1`, `w3`, `w2`)."""
    return 3 * mxfp8_packed_bytes(text["moe_intermediate_size"], text["hidden_size"])


def dp_ep_replicated_weights_bytes(
    world_size: int,
    *,
    speculation: bool = True,
    text=TEXT_GEOMETRY,
) -> int:
    """Additional per-rank weight bytes replicated under DP-Attention + EP-MoE relative to TP."""
    if world_size < 2:
        return 0
    layer_bytes = replicated_attention_layer_bytes(text) + _shared_mlp_layer_bytes(text)
    head_bytes = text["vocab_size"] * text["hidden_size"] * 2
    total_replicated = text["num_hidden_layers"] * layer_bytes + head_bytes
    if speculation:
        draft_layers = 3
        main_proj_bytes = mxfp8_packed_bytes(text["hidden_size"], text["hidden_size"])
        total_replicated += draft_layers * layer_bytes + main_proj_bytes
    return ((world_size - 1) * total_replicated + world_size - 1) // world_size


EP_NUM_BANKS = 2


def _ep_channel_bytes(
    world_size: int,
    *,
    max_local_tokens: int,
    hidden_size: int,
    topk: int,
    dispatch_codec: str,
    combine_codec: str,
    num_banks: int = EP_NUM_BANKS,
) -> int:
    """Persistent per-rank IPC slab and unpacked EP buffer bytes for one `EpAllToAll` runtime."""
    if world_size < 2 or max_local_tokens <= 0:
        return 0
    route_words = _align_up(topk, 4)
    route_bytes = route_words * 4
    if dispatch_codec == "mxfp8":
        d_val = hidden_size
        d_sc = _align_up(hidden_size // 32, 16)
    else:
        d_val = hidden_size * 2
        d_sc = 0
    d_rec = _align_up(d_val + d_sc + route_bytes, 16)
    if combine_codec == "mxfp8":
        c_val = hidden_size
        c_sc = _align_up(hidden_size // 32, 16)
    else:
        c_val = hidden_size * 2
        c_sc = 0
    c_rec = _align_up(c_val + c_sc, 16)
    dispatch_recv = _align_up(world_size * max_local_tokens * d_rec, 256)
    combine_recv = _align_up(world_size * max_local_tokens * c_rec, 256)
    flags_bytes = _align_up(2 * world_size * 8, 256)
    slab_bytes = num_banks * (dispatch_recv + combine_recv + flags_bytes)
    max_ep = world_size * max_local_tokens
    unpacked_bytes = (
        max_ep * (d_val + (hidden_size // 32 if dispatch_codec == "mxfp8" else 0) + topk * 8)
        + world_size * max_local_tokens * route_bytes
        + max_local_tokens * world_size * 4
    )
    return slab_bytes + unpacked_bytes


def dp_ep_collective_bytes(
    world_size: int,
    *,
    max_local_tokens: int,
    draft_max_local_tokens: int = 0,
    dispatch_codec: str = "mxfp8",
    combine_codec: str = "bf16",
    num_banks: int = EP_NUM_BANKS,
    text=TEXT_GEOMETRY,
) -> int:
    """Persistent per-rank device bytes for target (and optional DSpark draft) EP All-to-All runtimes."""
    if world_size < 2:
        return 0
    hidden_size = text["hidden_size"]
    total = _ep_channel_bytes(
        world_size,
        max_local_tokens=max_local_tokens,
        hidden_size=hidden_size,
        topk=text["num_experts_per_tok"],
        dispatch_codec=dispatch_codec,
        combine_codec=combine_codec,
        num_banks=num_banks,
    )
    if draft_max_local_tokens > 0:
        total += _ep_channel_bytes(
            world_size,
            max_local_tokens=draft_max_local_tokens,
            hidden_size=hidden_size,
            topk=3,
            dispatch_codec=dispatch_codec,
            combine_codec=combine_codec,
            num_banks=num_banks,
        )
    return total


QUALIFIED_ENGRAM_LAYER_IDS = (1, 14)

_IPC_SLAB_ALIGNMENT = 256
_IPC_SIGNAL_BYTES_ESTIMATE = 4096
_DMA_FLAG_SLOTS = 256
_DMA_FLAG_STRIDE = 128
_DRAFT_BROADCAST_CANDIDATES = 64


def _padded_partition_width(extent: int, world_size: int, alignment: int = 64) -> int:
    return -(-extent // (world_size * alignment)) * alignment


def _mxfp8_linear_bytes(rows: int, cols: int) -> int:
    """Upper-bound packed MXFP8 linear weight bytes (values, ``scale_rows``, and swizzled ``scale_mma``)."""
    padded_cols = _align_up(cols, 128)
    values = rows * padded_cols
    scale_rows = rows * (padded_cols // 32)
    scale_mma = _align_up(rows, 128) * (padded_cols // 32)
    return values + scale_rows + scale_mma


def narrow_batch_capacities(max_fleet_concurrency: int) -> tuple[int, ...]:
    """Canonical batch buckets covering ``1..=max_fleet_concurrency`` up to its ceiling capacity rung."""
    from ignition.components.capacity import BATCH_CAPACITIES

    if type(max_fleet_concurrency) is not int or not 1 <= max_fleet_concurrency <= 64:
        raise ValueError("max_fleet_concurrency must be an integer in [1, 64]")
    ceiling = next(batch for batch in BATCH_CAPACITIES if batch >= max_fleet_concurrency)
    return tuple(batch for batch in BATCH_CAPACITIES if batch <= ceiling)


def _narrow_verify_lower_bound(batch: int, width: int, upper: int) -> int:
    """Smallest live draft-wave packed token count for ``batch`` concurrent narrow requests.

    Each active request submits at least two rows (``2 * batch``), and multi-step verification
    requires ``packed_tokens - batch >= width - 1`` so a full draft block fits in one verify
    graph. Aligning the lower bound up to four tokens for ``batch >= 4`` avoids unreachable
    ``batch + 1`` rungs and shares SM120 tile-aligned token counts across the narrow catalog.
    """
    if batch == 1:
        return min(upper, 2)
    if batch == 2:
        return min(upper, max(3, min(4, width)))
    raw = max(2 * batch, batch + width - 1)
    aligned = ((raw + 3) // 4) * 4
    if aligned <= upper:
        return aligned
    if raw <= upper:
        return raw
    return min(upper, batch + 1)


def _narrow_aligned_midpoint(lower: int, upper: int, existing_tokens: set[int]) -> int:
    """Choose a geometric midpoint, preferring tile-aligned and already-present token counts."""
    root = isqrt(lower * upper)
    exact = min(
        (value for value in (root, root + 1) if lower < value < upper),
        key=lambda value: (max(Fraction(value, lower), Fraction(upper, value)), value),
    )
    exact_ratio = max(Fraction(exact, lower), Fraction(upper, exact))
    step = 16 if exact >= 40 else (8 if exact >= 16 else (4 if exact >= 10 else 1))
    if step > 1:
        first = ((lower // step) + 1) * step
        aligned = [value for value in range(first, upper, step)]
        if aligned:
            existing_limit = exact_ratio * Fraction(6, 5)
            new_limit = exact_ratio * Fraction(23, 20)
            close = [
                value
                for value in aligned
                if max(Fraction(value, lower), Fraction(upper, value))
                <= (existing_limit if value in existing_tokens else new_limit)
            ]
            if close:
                return min(
                    close,
                    key=lambda value: (
                        0 if value in existing_tokens else 1,
                        max(Fraction(value, lower), Fraction(upper, value)),
                        value,
                    ),
                )
    return exact


def narrow_packed_speculative_shapes(
    max_fleet_concurrency: int,
    width: int,
    token_capacity: int | None = None,
    graph_budget: int | None = 24,
) -> tuple[tuple[int, int], ...]:
    """Compact tile-aligned packed verification shapes for dual-catalog narrow graphs."""
    from ignition.components.capacity import speculative_token_capacity

    batches = narrow_batch_capacities(max_fleet_concurrency)
    if type(width) is not int or not 2 <= width < 1 << 31:
        raise ValueError("narrow packed verification width must be an integer from two")
    capacity = speculative_token_capacity(max(batches), width, token_capacity)
    shapes, intervals = set(), []
    existing_tokens: set[int] = set()
    total = 0

    def interval(batch, lower, upper):
        if upper - lower > 1:
            tier = 0 if (batch >= 4 and lower >= 4 * batch) else (1 if batch >= 4 else 2)
            heapq.heappush(intervals, (-Fraction(upper, lower), tier, -batch, lower, upper))

    for batch in batches:
        upper = min(capacity, batch * width)
        if batch + 1 <= upper:
            lower = _narrow_verify_lower_bound(batch, width, upper)
            shapes.update(((batch, lower), (batch, upper)))
            existing_tokens.update((lower, upper))
            total += upper - lower + 1
            interval(batch, lower, upper)
    narrow_cap = 24 + 4 * max(0, len(batches) - 6)
    resolved_budget = 24 if graph_budget is None else int(graph_budget)
    budget = max(len(shapes), min(resolved_budget, narrow_cap))
    while len(shapes) < min(budget, total) and intervals:
        _, _, neg_batch, lower, upper = heapq.heappop(intervals)
        batch = -neg_batch
        middle = _narrow_aligned_midpoint(lower, upper, existing_tokens)
        shapes.add((batch, middle))
        existing_tokens.add(middle)
        interval(batch, lower, middle)
        interval(batch, middle, upper)
    return tuple(sorted(shapes))


def narrow_prefill_capacities(capacities: tuple[int, ...], chunk_size: int) -> tuple[int, ...]:
    """Power-of-two prefill ladder subset (plus ``chunk_size``) for compact narrow prefills."""
    return tuple(
        cap for cap in capacities if (cap > 0 and (cap & (cap - 1)) == 0) or cap == chunk_size
    )


def narrow_pcie_all_reduce_tokens(
    *,
    narrow_max_batch: int,
    narrow_all_reduce_tokens: int,
    narrow_packed_speculative_shapes: tuple[tuple[int, int], ...],
    narrow_prefill_capacities: tuple[int, ...],
    narrow_packed_prefill_shapes: tuple[tuple[int, int, int], ...],
) -> int:
    """Maximum BF16 token extent required for the narrow PCIe AllReduce channel.

    Narrow graphs with at least 256 tokens use ``PreparedEngram.local_full_projection``
    without Engram AllReduce, so the 5x Engram projection extent applies strictly to shapes
    below 256 tokens.
    """
    engram_tokens = max(
        (
            tokens
            for tokens in (
                narrow_max_batch,
                *(tokens for _, tokens in narrow_packed_speculative_shapes),
                *narrow_prefill_capacities,
                *(packed for _, _, packed in narrow_packed_prefill_shapes),
            )
            if tokens < 256
        ),
        default=0,
    )
    return max(narrow_all_reduce_tokens, 5 * engram_tokens)


def dp_ep_narrow_weights_bytes(
    world_size: int,
    *,
    speculation: bool = True,
    draft_head_quantization: str | None = None,
    text=TEXT_GEOMETRY,
) -> int:
    """Per-rank device bytes for tensor-parallel narrow weight repacks beside wide DP-EP storage.

    Derived from checkpoint geometry matching ``DeepSeekWeightLoader.load_narrow_layer_repacks``
    and ``ModelWeights.load``: per-layer sharded ``wo_a``, ``wo_b``, and shared MLP
    (``w1``, ``w3``, ``w2``) across target and optional 3-layer DSpark draft stacks, sharded
    Engram ``wkv`` projections (defaulting to ``QUALIFIED_ENGRAM_LAYER_IDS`` when omitted from
    ``text``), a zero-padded BF16 target vocabulary head slice only when the 64-aligned partition
    exceeds ``vocab_size`` (world size 8), and quantized narrow draft-head shards when requested.
    Resident routed experts, 128-row-aligned ``q_b`` / ``mtp.0.main_proj``, unpadded head slices,
    and consumed Markov head weights share wide DP-EP storage with zero copy.
    """
    if world_size < 2:
        return 0
    hidden = text["hidden_size"]
    heads_dim = text["num_attention_heads"] * text["head_dim"]
    group_width = heads_dim // text["o_groups"]
    groups_rank = (text["o_groups"] * text["o_lora_rank"]) // world_size
    local_intermediate = text["moe_intermediate_size"] // world_size
    layer_bytes = (
        _mxfp8_linear_bytes(groups_rank, group_width)
        + _mxfp8_linear_bytes(hidden, groups_rank)
        + _mxfp8_linear_bytes(2 * local_intermediate, hidden)
        + _mxfp8_linear_bytes(hidden, local_intermediate)
    )
    engram_layers = len(text.get("engram_layer_ids", QUALIFIED_ENGRAM_LAYER_IDS))
    engram_out_rows = (text["hc_mult"] + 1) * hidden
    engram_full_cols = (text["engram_max_ngram_size"] - 1) * text["engram_n_heads"] * text["engram_head_dim"]
    engram_bytes = engram_layers * _mxfp8_linear_bytes(engram_out_rows, engram_full_cols // world_size)
    vocab = text["vocab_size"]
    local_vocab = _padded_partition_width(vocab, world_size, alignment=64)
    padded_head_bytes = local_vocab * hidden * 2 if local_vocab * world_size > vocab else 0
    total = text["num_hidden_layers"] * layer_bytes + engram_bytes + padded_head_bytes
    if speculation:
        total += 3 * layer_bytes
        if draft_head_quantization == "mxfp8":
            total += _mxfp8_linear_bytes(local_vocab, hidden)
        elif draft_head_quantization == "nvfp4":
            total += local_vocab * (hidden // 2) + _align_up(local_vocab, 128) * (hidden // 16) + 4
    return total


def _packed_broadcast_bytes(field_bytes: tuple[int, ...]) -> int:
    size = 0
    for extent in field_bytes:
        size = _align_up(size, 8) + extent
    return size


def _dcp_all_gather_slab_bytes(world_size: int, max_rows: int, columns: int) -> int:
    total_heads = columns // 64
    output_bytes = _align_up(max_rows * total_heads * 64 * 2, _IPC_SLAB_ALIGNMENT)
    lse_bytes = _align_up(max_rows * total_heads * 4, _IPC_SLAB_ALIGNMENT)
    slot_bytes = _align_up(output_bytes + lse_bytes, _IPC_SLAB_ALIGNMENT)
    local_elements = (total_heads // world_size) * 64
    exchange_words = (
        min(8192 if world_size == 8 else 4096, max_rows * local_elements // 2)
        if world_size in (2, 3, 4) or (world_size == 8 and local_elements <= 16384)
        else 0
    )
    exchange_chunks = (exchange_words + 63) // 64
    slot_bytes += exchange_chunks * world_size * 64 * 8
    counter_bytes = _align_up(exchange_chunks * 4, _IPC_SLAB_ALIGNMENT) if exchange_chunks else 0
    return _align_up(_IPC_SIGNAL_BYTES_ESTIMATE, _IPC_SLAB_ALIGNMENT) + 2 * slot_bytes + counter_bytes


@dataclass(frozen=True)
class NarrowCatalogSizing:
    """Torch-free narrow catalog geometry shared by planning budgets and runtime allocation.

    ``packed_speculative_shapes`` holds the raw full-depth narrow shapes prior to
    split-depth filtering; sibling row bounds (``decode_tokens``,
    ``verification_samples``, ``pcie_all_reduce_tokens``) already reflect the
    trimmed target width under ``speculative_schedule == "split"`` with positive
    ``split_speculative_drafts``.
    """

    batch_capacities: tuple[int, ...]
    max_batch: int
    prefill_capacities: tuple[int, ...]
    packed_prefill_shapes: tuple[tuple[int, int, int], ...]
    packed_speculative_shapes: tuple[tuple[int, int], ...]
    decode_tokens: int
    all_reduce_tokens: int
    pcie_all_reduce_tokens: int
    dma_prefill_max_tokens: int
    verification_samples: int
    max_prefill_samples: int
    max_packed_prefill_tokens: int
    vocab_rows_vp: int
    sample_rows_non_vp: int
    context_rows: int


def narrow_catalog_sizing(
    *,
    max_fleet_concurrency: int,
    prefill_chunk: int,
    prefill_capacities: tuple[int, ...] | None = None,
    packed_prefill: bool = False,
    speculation: bool = True,
    widths: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
    draft_tokens: int = 7,
    draft_block_size: int | None = None,
    token_capacity: int | None = None,
    graph_budget: int | None = None,
    speculative_schedule: str = "fused",
    split_speculative_drafts: int = 0,
) -> NarrowCatalogSizing:
    """Derive all narrow catalog shape and collective row bounds without importing torch."""
    from hyperflare_recipes.components.packed_prefill import packed_prefill_shapes
    from hyperflare_recipes.components.prefill_capacity import aligned_prefill_capacities

    batches = narrow_batch_capacities(max_fleet_concurrency)
    max_batch = max(batches)
    base_prefills = (
        aligned_prefill_capacities(prefill_chunk, alignment=None)
        if prefill_capacities is None
        else tuple(prefill_capacities)
    )
    narrow_prefills = narrow_prefill_capacities(base_prefills, prefill_chunk)
    allowed_prefill = set(narrow_prefills)
    narrow_packed_prefills = tuple(
        shape
        for shape in packed_prefill_shapes(
            enabled=packed_prefill,
            max_active=max_fleet_concurrency,
            request_capacity=max_batch,
            prefill_chunk_size=prefill_chunk,
        )
        if shape[2] in allowed_prefill
    )
    max_width = max(widths) if speculation and widths else 1
    draft_block = (max(1, draft_tokens) if speculation else 1) if draft_block_size is None else int(draft_block_size)
    narrow_spec_shapes = (
        narrow_packed_speculative_shapes(
            max_fleet_concurrency,
            max_width,
            token_capacity,
            graph_budget,
        )
        if speculation and draft_tokens > 0 and max_width > 1
        else ()
    )
    trim_split_target = (
        speculation
        and speculative_schedule == "split"
        and split_speculative_drafts > 0
    )
    emitted_spec_shapes = (
        _split_packed_shapes(narrow_spec_shapes, split_speculative_drafts)
        if trim_split_target
        else narrow_spec_shapes
    )
    target_max_width = (split_speculative_drafts + 1) if trim_split_target else max_width
    decode_tokens = max(
        max_batch,
        max((tokens for _, tokens in emitted_spec_shapes), default=0),
    )
    all_reduce_tokens = max(
        decode_tokens,
        max_batch * draft_block,
        *(cap for cap in narrow_prefills if cap < 512),
    )
    pcie_ar_tokens = narrow_pcie_all_reduce_tokens(
        narrow_max_batch=max_batch,
        narrow_all_reduce_tokens=all_reduce_tokens,
        narrow_packed_speculative_shapes=emitted_spec_shapes,
        narrow_prefill_capacities=narrow_prefills,
        narrow_packed_prefill_shapes=narrow_packed_prefills,
    )
    dma_prefill_max = max((cap for cap in narrow_prefills if cap >= 512), default=0)
    verification_samples = max_batch * target_max_width
    max_prefill_samples = max((batch for batch, _, _ in narrow_packed_prefills), default=1)
    max_packed_prefill_tokens = max((packed for _, _, packed in narrow_packed_prefills), default=0)
    vocab_rows_vp = max(max_prefill_samples, max_batch, 1)
    sample_rows_non_vp = max(verification_samples, max_batch * draft_block, max_prefill_samples)
    context_rows = max(128, decode_tokens, max_packed_prefill_tokens)
    return NarrowCatalogSizing(
        batch_capacities=batches,
        max_batch=max_batch,
        prefill_capacities=narrow_prefills,
        packed_prefill_shapes=narrow_packed_prefills,
        packed_speculative_shapes=narrow_spec_shapes,
        decode_tokens=decode_tokens,
        all_reduce_tokens=all_reduce_tokens,
        pcie_all_reduce_tokens=pcie_ar_tokens,
        dma_prefill_max_tokens=dma_prefill_max,
        verification_samples=verification_samples,
        max_prefill_samples=max_prefill_samples,
        max_packed_prefill_tokens=max_packed_prefill_tokens,
        vocab_rows_vp=vocab_rows_vp,
        sample_rows_non_vp=sample_rows_non_vp,
        context_rows=context_rows,
    )


def dp_ep_narrow_collective_bytes(
    world_size: int,
    *,
    max_fleet_concurrency: int,
    prefill_chunk: int,
    prefill_capacities: tuple[int, ...] | None = None,
    packed_prefill: bool = False,
    speculation: bool = True,
    widths: tuple[int, ...] = (1,),
    draft_tokens: int = 0,
    token_capacity: int | None = None,
    graph_budget: int | None = 24,
    vocabulary_parallel_sampling: bool = True,
    speculative_schedule: str = "fused",
    split_speculative_drafts: int = 0,
    text=TEXT_GEOMETRY,
) -> int:
    """Estimated per-rank PCIe IPC slab bytes for the narrow graph catalog's collective runtimes.

    Mirrors the single-host PCIe channels allocated by ``_narrow_collective_runtimes`` in
    ``bootstrap.py`` (AllReduce, prefill DMA AllReduce, vocabulary / sampling / logprob /
    draft-vocabulary AllGathers, result broadcast, and draft context AllGather) using the default
    b12x PCIe transport slab layouts.
    """
    if world_size < 2 or max_fleet_concurrency <= 0:
        return 0
    hidden = text["hidden_size"]
    sizing = narrow_catalog_sizing(
        max_fleet_concurrency=max_fleet_concurrency,
        prefill_chunk=prefill_chunk,
        prefill_capacities=prefill_capacities,
        packed_prefill=packed_prefill,
        speculation=speculation,
        widths=widths,
        draft_tokens=draft_tokens,
        token_capacity=token_capacity,
        graph_budget=graph_budget,
        speculative_schedule=speculative_schedule,
        split_speculative_drafts=split_speculative_drafts,
    )
    trim_split_target = (
        speculation
        and speculative_schedule == "split"
        and split_speculative_drafts > 0
    )
    max_width = (
        (split_speculative_drafts + 1)
        if trim_split_target
        else (max(widths) if speculation and widths else 1)
    )
    base_shards = world_size if world_size in (4, 8) else 1
    eager_storage_shards = base_shards + 2 * (world_size - 1)
    ar_payload = sizing.pcie_all_reduce_tokens * hidden * 2
    total = _align_up(_IPC_SIGNAL_BYTES_ESTIMATE, _IPC_SLAB_ALIGNMENT) + 2 * _align_up(
        ar_payload * eager_storage_shards, _IPC_SLAB_ALIGNMENT
    )
    if sizing.dma_prefill_max_tokens > 0:
        shard_cap = _align_up(
            (sizing.dma_prefill_max_tokens * hidden * 2 + world_size - 1) // world_size,
            _IPC_SLAB_ALIGNMENT,
        )
        total += _DMA_FLAG_SLOTS * _DMA_FLAG_STRIDE + 2 * (world_size - 1) * shard_cap
    local_vocab = _padded_partition_width(text["vocab_size"], world_size, alignment=64)
    if vocabulary_parallel_sampling:
        total += _dcp_all_gather_slab_bytes(world_size, sizing.vocab_rows_vp, local_vocab * world_size * 2)
        total += _dcp_all_gather_slab_bytes(world_size, sizing.verification_samples, 64 * world_size)
        total += _dcp_all_gather_slab_bytes(world_size, sizing.verification_samples, 512 * world_size)
    else:
        total += _dcp_all_gather_slab_bytes(world_size, sizing.sample_rows_non_vp, local_vocab * world_size * 2)
        if speculation:
            total += _dcp_all_gather_slab_bytes(world_size, sizing.sample_rows_non_vp, local_vocab * world_size)
    if speculation:
        narrow_max_batch = sizing.max_batch
        acceptance_bytes = _packed_broadcast_bytes((
            narrow_max_batch * max_width * 8,
            narrow_max_batch * 4,
            narrow_max_batch * 4,
            narrow_max_batch * 4,
            narrow_max_batch,
            narrow_max_batch * 8,
            narrow_max_batch * (max_width - 1) * 4,
        ))
        broadcast_bytes = acceptance_bytes
        if draft_tokens > 0:
            block_items = narrow_max_batch * draft_tokens
            broadcast_bytes = max(
                broadcast_bytes,
                _packed_broadcast_bytes((
                    block_items * _DRAFT_BROADCAST_CANDIDATES * 8,
                    block_items * _DRAFT_BROADCAST_CANDIDATES * 4,
                    block_items * 8,
                    block_items,
                )),
            )
        result_rows = (broadcast_bytes + 511) // 512
        total += _dcp_all_gather_slab_bytes(world_size, result_rows, 256 * world_size)
        if hidden % (world_size * 64) == 0:
            total += _dcp_all_gather_slab_bytes(world_size, sizing.context_rows, hidden)
    return total


def _split_proposal_storage_bytes(
    max_batch: int,
    max_width: int,
    vocab_shard: int,
    *,
    vocabulary_parallel_sampling: bool = False,
) -> int:
    """Exact per-catalog device bytes allocated by ``SplitProposalStorage.allocate``."""
    if max_batch <= 0 or max_width < 2 or vocab_shard <= 0:
        return 0
    depth = max_width - 1
    total = (
        max_batch * depth * vocab_shard * 4          # probabilities (float32)
        + max_batch * max_width * 8                  # candidates (int64)
        + max_batch * depth * 8                      # drafts (int64)
        + max_batch * depth                          # valid (bool)
        + max_batch * 8                              # before (int64)
        + max_batch                                  # active (bool)
        + max_batch * depth * 4                      # confidence (float32)
        + max_batch * 8                              # slots (int64)
        + max_batch * 8                              # generations (int64)
        + max_batch                                  # submitted (bool)
        + max_batch                                  # source_valid (bool)
        + 4                                          # live_rows (int32[1])
        + 4                                          # proposal_batch (int32[1])
    )
    if vocabulary_parallel_sampling:
        mass_blocks = (vocab_shard + 255) // 256
        total += max_batch * depth * mass_blocks * 4
    return total


def _split_packed_shapes(
    packed_shapes: tuple[tuple[int, int], ...],
    split_draft_tokens: int,
) -> tuple[tuple[int, int], ...]:
    """Filter split verification geometry only for an explicitly shallow draft depth.

    Preserves every batch bucket present in ``packed_shapes``: if filtering
    ``packed <= batch * (split_draft_tokens + 1)`` removes every rung for a
    batch (for example narrow ``batch=4`` starting at 12 or ``batch=6``
    starting at 16 when ``split_draft_tokens == 1``), retain
    ``(batch, batch * (split_draft_tokens + 1))`` so that batch keeps a
    full-wave split verifier.
    """
    if not split_draft_tokens:
        return tuple(packed_shapes)
    width = split_draft_tokens + 1
    filtered = [(batch, packed) for batch, packed in packed_shapes if packed <= batch * width]
    present_batches = {batch for batch, _ in filtered}
    for batch in sorted({b for b, _ in packed_shapes} - present_batches):
        cap = batch * width
        if cap >= batch + 1:
            filtered.append((batch, cap))
    return tuple(sorted(set(filtered)))


def split_speculative_storage_bytes(
    *,
    world_size: int | None,
    max_concurrency: int,
    widths: tuple[int, ...],
    draft_tokens: int,
    split_draft_tokens: int = 0,
    token_capacity: int | None,
    graph_budget: int,
    speculative_schedule: str,
    packed_grammar_mask: bool = False,
    vocabulary_parallel_sampling: bool = False,
    dp_ep: bool = False,
    dp_ep_narrow_max_fleet_concurrency: int = 0,
    narrow_vocabulary_parallel_sampling: bool = False,
    text=TEXT_GEOMETRY,
) -> int:
    """Persistent per-rank device bytes for split proposal bridge storage and shared packed grammar masks.

    Matches ``SplitProposalStorage.allocate`` (one per active wide/narrow catalog) and the shared
    zero-initialized device ``packed_grammar_mask`` tensor allocated in ``bootstrap.py``.
    """
    if speculative_schedule not in ("split", "both") or draft_tokens < 1 or not widths:
        return 0
    configured_width = max(widths)
    if configured_width < 2:
        return 0
    logical_width = split_draft_tokens + 1 if split_draft_tokens else configured_width
    from ignition.components.capacity import packed_speculative_shapes

    vocab = text["vocab_size"]
    effective_world = world_size if (world_size is not None and world_size > 0) else 1
    wide_shapes = _split_packed_shapes(
        packed_speculative_shapes(max_concurrency, configured_width, token_capacity, graph_budget),
        split_draft_tokens,
    )
    wide_max_batch = max((batch for batch, _ in wide_shapes), default=0)
    wide_vp = vocabulary_parallel_sampling and not dp_ep and effective_world > 1
    wide_vocab_shard = (
        _padded_partition_width(vocab, effective_world, alignment=64) if wide_vp else vocab
    )
    total = _split_proposal_storage_bytes(
        wide_max_batch,
        logical_width,
        wide_vocab_shard,
        vocabulary_parallel_sampling=wide_vp,
    ) if wide_shapes or not split_draft_tokens else 0
    narrow_max_batch = 0
    if dp_ep and dp_ep_narrow_max_fleet_concurrency > 0:
        narrow_shapes = _split_packed_shapes(
            narrow_packed_speculative_shapes(
                dp_ep_narrow_max_fleet_concurrency,
                configured_width,
                token_capacity,
                graph_budget,
            ),
            split_draft_tokens,
        )
        narrow_max_batch = max((batch for batch, _ in narrow_shapes), default=0)
        narrow_vp = narrow_vocabulary_parallel_sampling and effective_world > 1
        narrow_vocab_shard = (
            _padded_partition_width(vocab, effective_world, alignment=64)
            if narrow_vp
            else vocab
        )
        if narrow_shapes or not split_draft_tokens:
            total += _split_proposal_storage_bytes(
                narrow_max_batch,
                logical_width,
                narrow_vocab_shard,
                vocabulary_parallel_sampling=narrow_vp,
            )
    if packed_grammar_mask:
        max_split_batch = max(wide_max_batch, narrow_max_batch)
        if max_split_batch > 0:
            mask_words = (vocab + 31) // 32
            total += max_split_batch * logical_width * mask_words * 4
    return total


DFLY2_REPOSITORY = "AngelSlim/DS-V4.1-Flash-DFly2-B6"
DFLY2_REVISION = "d08e55a6897b1974307ea9771038838de5986e66"
DFLY2_DRAFT_DIRECTORY = "dfly2"
DFLY2_ALLOW_PATTERNS = (
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
)


@dataclass(frozen=True)
class DFly2Config:
    layers: int
    block_size: int
    noise_token: int
    target_kv_layers: tuple[int, ...]
    target_index_layers: tuple[int, ...]
    index_topk: int
    experts: int
    top_k: int
    correction_intermediate: int
    mtp_fusion: str
    max_block_slots: int

    @property
    def target_layers(self):
        return self.target_index_layers

    @classmethod
    def load(cls, checkpoint, target_config):
        raw = json.loads((Path(checkpoint) / "config.json").read_text())
        if raw.get("architectures") != ["DFlyDeepseekV41DraftModel"] or "dfly_config" not in raw:
            raise ValueError("DeepSeek V4.1 DFly2 checkpoint requires DFlyDeepseekV41DraftModel with dfly_config")
        dfly = raw["dfly_config"]
        text = raw.get("text_config", target_config.text)
        target_text = target_config.text
        kv_layers = tuple(int(i) for i in dfly["target_kv_layers"])
        index_layers = tuple(int(i) for i in dfly["target_index_layers"])
        hc = dfly.get("hidden_correction") or {}
        ac = dfly.get("attentive_correction") or {}
        rope = dfly.get("rope") or {}
        result = cls(
            layers=len(kv_layers),
            block_size=int(dfly["block_size"]),
            noise_token=int(dfly["mask_token_id"]),
            target_kv_layers=kv_layers,
            target_index_layers=index_layers,
            index_topk=int(dfly.get("index_topk", target_text["index_topk"])),
            experts=128,
            top_k=3,
            correction_intermediate=int(hc.get("intermediate_size", target_text["hidden_size"])),
            mtp_fusion=str(dfly.get("mtp_fusion", "slot0")),
            max_block_slots=int(ac.get("max_block_slots", 16)),
        )
        if (result.layers != 3 or result.block_size != 6 or kv_layers != index_layers
                or result.index_topk != target_text["index_topk"]
                or not 0 <= result.noise_token < target_text["vocab_size"]
                or result.mtp_fusion != "slot0"
                or ac.get("source_layer") != -1 or not ac.get("block_keys")
                or ac.get("block_mode") != "gated" or ac.get("block_kv_in") != "hidden_embed"
                or bool(dfly.get("causal_block", False))
                or float(rope.get("theta", 0.0)) != float(target_text["compress_rope_theta"])
                or any(not 0 <= i < target_config.layers or target_text["compress_ratios"][i] != 1
                       or i not in target_text["index_source_layer_ids"] for i in kv_layers)
                or int(text.get("hidden_size", 0)) != target_text["hidden_size"]):
            raise ValueError("unsupported DeepSeek V4.1 Flash DFly2 geometry")
        return result


@dataclass(frozen=True)
class ModelConfig:
    text: dict
    quantization: dict
    vision: dict | None = None
    draft_override: object | None = None

    @classmethod
    def load(cls, snapshot):
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()))

    @classmethod
    def from_dict(cls, config):
        if (config.get("model_type") != "deepseek_v41"
                or config.get("architectures") != ["DeepseekV41ForCausalLM"]):
            raise ValueError("DeepSeek V4.1 requires DeepseekV41ForCausalLM")
        text, quant = config["text_config"], config["quantization_config"]
        for name, value in TEXT_GEOMETRY.items():
            if text.get(name) != value:
                raise ValueError(f"DeepSeek V4.1 Flash {name} requires {value}, got {text.get(name)}")
        method = quant.get("quant_method")
        if method == "mxfp4_csf" and (type(quant.get("format_version")) is not int
                or quant["format_version"] != 1 or quant.get("weight_scale_encoding") != "csf"):
            raise ValueError("DeepSeek V4.1 MXFP4-CSF requires format version 1 and CSF scale encoding")
        if (method not in ("fp8", "mxfp4_csf") or quant.get("weight_block_size") != [32, 32]
                or quant.get("scale_fmt") != "ue8m0" or quant.get("expert_dtype") != "fp4"
                or quant.get("activation_scheme") != "dynamic"):
            raise ValueError("DeepSeek V4.1 requires block-32 FP8 weights and native or lossless-CSF MXFP4 experts")
        vision = config.get("vision_config")
        if vision is not None:
            for key, expected in {"num_hidden_layers": 32, "hidden_size": 1024,
                    "num_attention_heads": 16, "intermediate_size": 2816, "patch_size": 14,
                    "rope_theta": 10000, "downsample_ratio": 3, "max_image_tokens": 1024,
                    "min_pixels": 295936, "max_wh_ratio": None}.items():
                if vision.get(key) != expected:
                    raise ValueError(f"unsupported DeepSeek V4.1 vision {key}: {vision.get(key)}")
            if config.get("image_token_id") != 129264:
                raise ValueError("DeepSeek V4.1 image placeholder requires token 129264")
        result = cls(text, quant, vision)
        ratios = text["compress_ratios"]
        if len(ratios) < result.layers or any(r not in (0, 1, 2) for r in ratios):
            raise ValueError("unsupported DeepSeek compression schedule")
        for name in ("kv_source_layer_ids", "index_source_layer_ids"):
            ids = text[name]
            if not ids or ids != sorted(set(ids)) or any(not 0 <= i < result.layers for i in ids):
                raise ValueError(f"{name} must be ordered unique backbone layers")
        if not set(text["kv_source_layer_ids"]) <= set(text["index_source_layer_ids"]):
            raise ValueError("KV source layers must produce index keys")
        for layer in range(result.layers):
            source = result.source(layer)
            if ratios[layer] and (source is None or source.ratio != ratios[layer]):
                raise ValueError("shared KV consumers must match their source's compression ratio")
            if layer in text["kv_source_layer_ids"] and not ratios[layer]:
                raise ValueError("KV sources require compressed attention")
        candidate = text["candidate_source_layer_id"]
        if candidate not in text["index_source_layer_ids"]:
            raise ValueError("candidate selection must belong to an index source")
        if any(result.source(i) != result.source(candidate)
               for i in text["index_source_layer_ids"] if i > candidate):
            raise ValueError("candidate consumers must use the candidate source's KV history")
        return result

    @property
    def layers(self):
        return self.text["num_hidden_layers"]

    @property
    def draft(self):
        return self.draft_override if self.draft_override is not None else DSparkConfig.from_text(self.text)

    @property
    def sources(self):
        return tuple(CacheSource(i, self.text["compress_ratios"][i])
                     for i in self.text["kv_source_layer_ids"])

    @property
    def decoder_start(self):
        ratios = self.text["compress_ratios"]
        return next((source.layer for source in self.sources if source.ratio == 1
                     and any(ratio > 1 for ratio in ratios[:source.layer])), None)

    def source(self, layer):
        if not self.text["compress_ratios"][layer]:
            return None
        return next((source for source in reversed(self.sources) if source.layer <= layer), None)

    def index_source(self, layer):
        if self.source(layer) is None:
            return None
        return next((i for i in reversed(self.text["index_source_layer_ids"]) if i <= layer), None)

    def require_planned_attention_schedule(self):
        """Reject checkpoints whose encoder attention schedule differs from the planned charge."""
        qualified = ModelConfig({**TEXT_GEOMETRY, **QUALIFIED_ENCODER_SCHEDULE}, {})
        if (row_shard_attention_encoder_layers(self) != row_shard_attention_encoder_layers(qualified)
                or full_attention_encoder_layers(self) != full_attention_encoder_layers(qualified)):
            raise ValueError("row-sharded attention requires the qualified encoder layer schedule")
