# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Qwen sparse attention with paged KV and selector state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property, partial

import torch
from b12x.attention import paged_kv_write, qsa
from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.preparation import PreparationSession, PreparedCall

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.dense_epilogues import allocate_zeroed_mxfp8_dense_rows
from hyperflare_recipes.components.head_norm_rope import (
    k_head_norm_mrope,
    k_head_norm_mrope_kv_write,
    qk_head_norm_mrope,
    qk_head_norm_mrope_kv_write,
)
from hyperflare_recipes.components.qsa_output_gate import qsa_gate_mask
from hyperflare_recipes.components.sm103_sparse_attention import PARTIAL_ROWS, SPLIT_ROWS, PreparedSparseAttention
from hyperflare_recipes.components.sm121_fp8_sparse_attention import PreparedFp8SparseAttention
from hyperflare_recipes.components.linear import ParallelProjections, QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.fixtures import qsa as qsa_fixtures
from ignition.preparation.scratch import ScratchArena, planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer

from .attention_overlap import ConcurrentAttention, FunctionalQSA
from .qsa_sharded import (
    COMPRESS_RATIO,
    DEFAULT_SCORE_WORKSPACE_BYTES,
    GROUP_BUDGET,
    PreparedShardedQSA,
)
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros


# b12x attends at most this many rows with its split schedule: it splits each row's selected
# positions across programs, which verification rounds (at most batch x width rows) need. Larger
# prefill chunks use the row-per-program Triton kernel; at 128 rows it would leave the GPU nearly idle.
_SPARSE_ATTENTION_MIN_ROWS = 512

# Prefill chunks of at least this width use KV-only / index-K-only weight slices and K-only MRoPE
# under cache_only=True. Speculative verification absorption runs at <= 128 tokens and keeps full
# projections so its BF16 GEMV config remains bit-identical to full MTP execution.
_CACHE_ONLY_KV_MIN_TOKENS = 512


def _slice_linear_weight_rows(weight, row_start: int, row_end: int):
    """Return a zero-copy [row_start:row_end] row slice of a linear weight, or None if unsupported."""
    if row_start < 0 or row_end <= row_start:
        return None
    if isinstance(weight, torch.Tensor):
        if weight.ndim != 2 or row_end > weight.shape[0] or not weight.is_contiguous():
            return None
        sliced = weight[row_start:row_end]
        if sliced.device.type == "cuda" and sliced.data_ptr() % 16:
            return None
        return sliced
    from b12x.gemm import blockscaled
    from b12x.quantization import mxfp8

    if not isinstance(weight, blockscaled.MXFP8LinearWeight):
        return None
    packed = weight.weight
    if (
        packed.values_tiled is not None
        or row_start % 128 != 0
        or row_end % 128 != 0
        or row_end > weight.out_features
        or packed.values.ndim != 2
        or packed.values.shape != (weight.out_features, weight.padded_in_features)
        or not packed.values.is_contiguous()
        or packed.scale_mma.device.type != "cuda"
    ):
        return None
    sub_rows = row_end - row_start
    sub_values = packed.values[row_start:row_end]
    if sub_values.data_ptr() % 16:
        return None
    physical = mxfp8.dense_scale_storage(packed.scale_mma)
    t0, t1 = row_start // 128, row_end // 128
    if t1 > physical.shape[1]:
        return None
    sub_phys = physical[:, t0:t1, :, :, :, :].view(
        1, t1 - t0, physical.shape[2], 32, 4, 4
    )
    sub_scale_mma = mxfp8.dense_scale_view_from_storage(
        sub_phys, sub_rows, weight.padded_in_features
    )
    sub_scale_rows = None
    if packed.scale_rows is not None:
        if (
            packed.scale_rows.ndim != 3
            or packed.scale_rows.shape[0] != 1
            or packed.scale_rows.shape[1] < row_end
            or not packed.scale_rows.is_contiguous()
        ):
            return None
        sub_scale_rows = packed.scale_rows[:, row_start:row_end, :].view(
            1, sub_rows, packed.scale_rows.shape[2]
        )
    return blockscaled.MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(
            values=sub_values,
            scale_rows=sub_scale_rows,
            scale_mma=sub_scale_mma,
            values_tiled=None,
        ),
        in_features=weight.in_features,
        padded_in_features=weight.padded_in_features,
        out_features=sub_rows,
    )


@dataclass(frozen=True)
class RotaryTables:
    cos: torch.Tensor
    sin: torch.Tensor
    axes: torch.Tensor

    @classmethod
    def allocate(cls, config, capacity: int, device: torch.device) -> RotaryTables:
        if capacity <= 0:
            raise ValueError("rotary position capacity must be positive")
        rope = config.rope_parameters
        if (config.head_dim != 256 or rope["partial_rotary_factor"] != .25
                or tuple(rope["mrope_section"]) != (11, 11, 10)
                or rope["rope_theta"] != 10000000):
            raise ValueError("Qwen rotary geometry differs from the checkpoint contract")
        kind, scale = rope.get("rope_type", "default"), None
        if kind == "default":
            inverse = (1.0 / (rope["rope_theta"] ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))).to(device)
        elif kind == "yarn":
            from transformers import PretrainedConfig
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            canonical = PretrainedConfig(
                rope_parameters={key: value for key, value in rope.items() if not key.startswith("mrope_")},
                head_dim=config.head_dim,
                hidden_size=config.head_dim, num_attention_heads=1, max_position_embeddings=rope["original_max_position_embeddings"])
            inverse, scale = ROPE_INIT_FUNCTIONS["yarn"](canonical, device=device)
        else:
            raise ValueError(f"Qwen rotary tables do not implement rope_type {kind!r}")
        frequency = torch.arange(capacity, device=device, dtype=torch.float32)[:, None] * inverse
        axes = persistent_zeros((32,), dtype=torch.int64, device=device)
        axes[1:33:3] = 1
        axes[2:30:3] = 2
        cos = persistent_empty(frequency.shape, dtype=torch.float32, device=device)
        sin = persistent_empty(frequency.shape, dtype=torch.float32, device=device)
        torch.cos(frequency, out=cos)
        torch.sin(frequency, out=sin)
        if scale is not None:
            # YaRN's attention factor multiplies both tables, as the reference rotary embedding applies it.
            cos.mul_(scale)
            sin.mul_(scale)
        return cls(cos, sin, axes)

    def gather(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Negative metadata marks inactive rows; their arithmetic uses position zero.
        rows = positions.clamp_min(0).index_select(1, self.axes)
        columns = torch.arange(32, device=positions.device)
        cos, sin = self.cos[rows, columns], self.sin[rows, columns]
        return torch.cat((cos, cos), -1).bfloat16(), torch.cat((sin, sin), -1).bfloat16()


@dataclass(frozen=True)
class QSAState:
    main_k_cache: torch.Tensor
    main_v_cache: torch.Tensor
    compressed_k_cache: torch.Tensor
    raw_k_ring: torch.Tensor
    raw_logical_positions: torch.Tensor
    raw_rope_positions: torch.Tensor
    raw_interval_start_positions: torch.Tensor

    @classmethod
    def allocate(cls, *, pages: int, slots: int, device: torch.device,
                 page_size: int = 64, draft_tokens: int = 0, kv_heads: int = 2) -> QSAState:
        if pages <= 0 or slots <= 0:
            raise ValueError("QSA page and state capacities must be positive")
        geometry = qsa.cache_requirements(main_page_size=page_size, position_axes=3, kv_heads=kv_heads,
                                         max_speculative_tokens=draft_tokens, kv_dtype=torch.float8_e4m3fn)
        def zeros(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, device=device, dtype=dtype)
        def invalid(shape):
            return torch.full(shape, -1, device=device, dtype=torch.int64)
        return cls(zeros((pages, *geometry.main_k_page_shape), geometry.kv_dtype),
                   zeros((pages, *geometry.main_v_page_shape), geometry.kv_dtype),
                   zeros((pages, *geometry.compressed_page_shape)),
                   zeros((slots, *geometry.raw_k_ring_shape)),
                   invalid((slots, *geometry.raw_logical_positions_shape)),
                   invalid((slots, *geometry.raw_rope_positions_shape)), invalid((slots,)))

    def resize_pages_for_preparation(self, pages: int, *, metadata_mode=None, storage=None, prefix="", backed_pages=None) -> QSAState:
        """Allocate final page pools while retaining fixed raw selector slots.

        No graph referencing the returned page pools may have been handed to
        native execution. Rebind each prepared attention operator and recapture
        its graphs before use. Page contents are empty after this operation.
        """
        if type(pages) is not int or pages <= 0:
            raise ValueError("QSA page capacity must be positive")
        def pages_like(value, name, **options):
            if metadata_mode is not None:
                from ignition.preparation.deferred import deferred_tensor

                return deferred_tensor((pages, *value.shape[1:]), dtype=value.dtype,
                                       device=value.device, mode=metadata_mode)
            if storage is not None:
                return storage.device_allocate(prefix + name, (pages, *value.shape[1:]), value.dtype,
                    group="KV_PAGES", maximum=pages, units=backed_pages, **options)
            return torch.zeros((pages, *value.shape[1:]), dtype=value.dtype, device=value.device)
        return type(self)(pages_like(self.main_k_cache, "key"), pages_like(self.main_v_cache, "value"),
            pages_like(self.compressed_k_cache, "selector", pin_in_device=True), self.raw_k_ring,
            self.raw_logical_positions, self.raw_rope_positions, self.raw_interval_start_positions)


@dataclass(frozen=True)
class QSAMetadata:
    main_block_table: torch.Tensor
    compressed_block_table: torch.Tensor
    raw_state_slot_ids: torch.Tensor
    request_ids: torch.Tensor
    query_positions: torch.Tensor
    rope_positions: torch.Tensor
    sequence_lengths: torch.Tensor
    query_start_loc: torch.Tensor
    num_accepted_tokens: torch.Tensor
    is_prefilling: torch.Tensor
    slot_mapping: torch.Tensor

    @classmethod
    def allocate(cls, *, tokens: int, batch: int, context: int,
                 device: torch.device, page_size: int = 64) -> QSAMetadata:
        if tokens < batch or min(batch, context) <= 0 or context % page_size:
            raise ValueError("QSA requires positive, page-aligned capacity and tokens >= batch")
        def full(shape, value=-1, dtype=torch.int64):
            return torch.full(shape, value, dtype=dtype, device=device)
        return cls(full((batch, context // page_size), dtype=torch.int32),
                   full((batch, context // page_size), dtype=torch.int32), full((batch,)),
                   full((tokens,)), full((tokens,)), full((tokens, 3)),
                   full((batch,), 0, torch.int32), full((batch + 1,), 0, torch.int32),
                   full((batch,), 0, torch.int32), full((batch,), False, torch.bool), full((tokens,)))


@dataclass(frozen=True)
class QSAScratch:
    projected_q: torch.Tensor
    projected_k: torch.Tensor
    projected_v: torch.Tensor
    projected_index: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    attended: torch.Tensor
    selected_positions: torch.Tensor
    gated: torch.Tensor
    output: torch.Tensor
    projected_qkv: torch.Tensor
    # Split attention's FP32 partial rows; every row view keeps them whole.
    partial: torch.Tensor
    partial_lse: torch.Tensor

    @classmethod
    def allocate(
        cls,
        tokens: int,
        device: torch.device,
        *,
        world_size: int = 1,
        output=None,
        q_heads: int = 24,
        kv_heads: int = 2,
        hidden_size: int = 2560,
    ) -> QSAScratch:
        if tokens <= 0:
            raise ValueError("QSA token capacity must be positive")
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, device=device, dtype=dtype)
        local_q, local_kv = q_heads // world_size, max(1, kv_heads // world_size)
        q_width, kv_width = local_q * 512, local_kv * 256
        qkv = zeros(tokens, q_width + 2 * kv_width)
        partial_rows = PARTIAL_ROWS if sm103.is_sm103(device) else 0
        return cls(qkv[:, :q_width], qkv[:, q_width:q_width + kv_width], qkv[:, q_width + kv_width:],
                   zeros(tokens, 640), zeros(tokens, local_q, 256), zeros(tokens, local_kv, 256),
                   zeros(tokens, local_q, 256),
                   zeros(tokens, 2051, dtype=torch.int32).fill_(-1),
                   zeros(tokens, local_q * 256), zeros(tokens, hidden_size) if output is None else output, qkv,
                   zeros(partial_rows, local_q, 256, dtype=torch.float32),
                   zeros(partial_rows, local_q, dtype=torch.float32))

    @cached_property
    def mxfp8_output(self):
        rows, columns = self.gated.shape
        return allocate_zeroed_mxfp8_dense_rows(rows, columns, self.gated.device)

    def rows(self, tokens: int) -> QSAScratch:
        whole = ("partial", "partial_lse")
        return QSAScratch(*(getattr(self, field)[:None if field in whole else tokens]
                            for field in self.__dataclass_fields__))


@dataclass(frozen=True)
class RowGatherStage:
    """Local row-split QSA work completed before the cross-rank group-ID gather."""

    projected_qkv: torch.Tensor
    query: torch.Tensor
    metadata: object
    bindings: dict
    dynamic: dict
    common_constants: list
    send: torch.Tensor


def _can_fuse_output_gate(
    o_proj,
    attended: torch.Tensor,
    projected_qkv: torch.Tensor,
    req_ids: torch.Tensor,
    *,
    tokens: int,
    q_heads: int,
) -> bool:
    unbiased_supported = (
        type(o_proj) is UnquantizedProjection and o_proj.bias is None
    ) or (
        type(o_proj) is QuantizedProjection
        and o_proj.bias is None
        and type(o_proj.weight) is MXFP8LinearWeight
    )
    return (
        unbiased_supported
        and type(q_heads) is int
        and q_heads > 0
        and attended.is_cuda
        and attended.dtype == torch.bfloat16
        and projected_qkv.dtype == torch.bfloat16
        and attended.ndim == 3
        and tuple(attended.shape) == (tokens, q_heads, 256)
        and attended.stride(2) == 1
        and projected_qkv.ndim == 2
        and projected_qkv.shape[0] == tokens
        and projected_qkv.shape[1] >= q_heads * 512
        and projected_qkv.stride(1) == 1
        and req_ids.ndim == 1
        and req_ids.shape[0] == tokens
        and req_ids.dtype in (torch.int32, torch.int64)
        and req_ids.is_contiguous()
        and attended.device == projected_qkv.device == req_ids.device
    )


_SM121_UNSHARDED_SCORE_MIN_TOKENS = 1024
_SM121_SCORE_CHUNK_GROUPS_CAP = 65536
_SM121_SCORE_WORKSPACE_MAX_ROWS = 4096


def _unsharded_score_workspace_bytes(
    tokens: int,
    context: int,
    device: torch.device,
) -> int | None:
    """Return QSA score workspace bytes for an unsharded plan.

    SM103 sizes the workspace to cover the full context. SM121 (GB10, 121.6 GiB
    unified memory) sizes large unsharded prefill chunks (tokens >= 1024) up to
    b12x's 65,536-group per-chunk ceiling bounded at 4,096 rows (~1.008 GiB in
    the shared CUDA graph_pool across serialized prefill variants), reducing
    1M-context QSA selection from 35 chunks to 4 chunks (and <=256k context to
    1 chunk). SM120 keeps b12x's default 128 MiB workspace.
    """
    if sm103.is_sm103(device):
        return max(tokens * (context // COMPRESS_RATIO) * 4, DEFAULT_SCORE_WORKSPACE_BYTES)
    if (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (12, 1)
        and tokens >= _SM121_UNSHARDED_SCORE_MIN_TOKENS
    ):
        full_bytes = tokens * (context // COMPRESS_RATIO) * 4
        cap_bytes = (
            min(tokens, _SM121_SCORE_WORKSPACE_MAX_ROWS)
            * (_SM121_SCORE_CHUNK_GROUPS_CAP + GROUP_BUDGET)
            * 4
        )
        return max(min(full_bytes, cap_bytes), DEFAULT_SCORE_WORKSPACE_BYTES)
    return None


class PreparedAttention:
    """All Python tensor composition executes during warmup and graph capture.

    Metadata begins inactive during construction. The scheduler supplies dense
    request intervals, page mappings, and accepted-token counts before replay.
    It initializes each raw interval anchor to consumed length minus accepted
    count on restore and invalidates raw tags at aligned checkpoints.
    """

    def __init__(self, module: torch.nn.Module, weights: Mapping, source: torch.Tensor,
                 scratch: QSAScratch, state: QSAState, metadata: QSAMetadata,
                 rotary: RotaryTables, *, session: PreparationSession, name: str,
                 draft_tokens: int = 0, workspace: ScratchArena | torch.Tensor | None = None,
                 projection_workspace: ScratchArena | torch.Tensor | None = None,
                 max_cache_pages: int | None = None, cache_only: bool = False,
                 shard=None, qsa_gather_runtime=None, qsa_shard_mode: str | None = None,
                 coordinator=None, input_encoded=None) -> None:
        self.q_heads, self.kv_heads = scratch.query.shape[1], scratch.key.shape[1]
        self.cache_only = cache_only
        self.module, self.scratch, self.state = module, scratch, state
        self.metadata, self.rotary = metadata, rotary
        self.tokens = source.shape[0]
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

        q_norm, k_norm = module.q_norm, module.k_norm
        if (not isinstance(q_norm, (Qwen4ExpTextRMSNorm, torch.nn.RMSNorm))
                or type(q_norm) is not type(k_norm)
                or getattr(q_norm, "group_size", None) is not None
                or getattr(k_norm, "group_size", None) is not None
                or type(q_norm.eps) not in (int, float)
                or not (q_norm.eps >= 0)
                or q_norm.eps != k_norm.eps):
            raise ValueError(
                "QSA fused Q/K RMSNorm requires matching ungrouped Qwen4ExpTextRMSNorm or "
                "torch.nn.RMSNorm modules with nonnegative numeric eps"
            )
        self._qk_norm_zero_centered = isinstance(q_norm, Qwen4ExpTextRMSNorm)
        if source.shape != scratch.output.shape or source.dtype != torch.bfloat16:
            raise ValueError(f"QSA source must match BF16 {tuple(scratch.output.shape)} output")
        if bool((metadata.request_ids != -1).any().item()) or bool((metadata.slot_mapping != -1).any().item()):
            raise ValueError("QSA preparation requires inactive request and cache-write rows")
        batch, table_width = metadata.main_block_table.shape
        page_size = state.main_k_cache.shape[1]
        context = table_width * page_size
        cache_pages = state.main_k_cache.shape[0] if max_cache_pages is None else max_cache_pages
        if type(cache_pages) is not int or cache_pages < state.main_k_cache.shape[0]:
            raise ValueError("planned QSA page capacity must cover the bound page pools")
        self.cache_page_capacity = cache_pages
        use_sharded = (
            not cache_only
            and qsa_gather_runtime is not None
            and qsa_shard_mode is not None
            and shard is not None
            and shard.world_size > 1
        )
        # When selection runs through PreparedShardedQSA or cache_only, self.plan skips
        # unsharded selection and keeps the default 128 MiB score workspace.
        score_workspace = (
            None if use_sharded or cache_only
            else _unsharded_score_workspace_bytes(self.tokens, context, source.device)
        )
        caps = qsa.Caps(device=source.device, max_batch=batch, kv_dtype=state.main_k_cache.dtype,
                        max_raw_state_slots=state.raw_k_ring.shape[0], max_q_rows=self.tokens,
                        max_seq_len=context, num_main_cache_pages=cache_pages,
                        num_compressed_cache_pages=cache_pages,
                        main_page_size=page_size, compressed_page_size=page_size // 4,
                        max_speculative_tokens=draft_tokens, position_axes=3,
                        q_heads=self.q_heads, kv_heads=self.kv_heads,
                        mrope_sections=(11, 11, 10), mrope_interleaved=True,
                        rms_norm_eps=module.config.rms_norm_eps,
                        score_workspace_bytes=score_workspace)
        if rotary.cos.shape[0] < context:
            raise ValueError("rotary table capacity must cover the admitted context")
        self.projections = {}

        q_width = self.q_heads * 512
        kv_width = self.kv_heads * 256
        kv_only_prefill = cache_only and self.tokens >= _CACHE_ONLY_KV_MIN_TOKENS
        self._kv_only_mrope = kv_only_prefill
        self._kv_only_proj = False
        self._index_k_only_proj = False

        qkv_weight = weights["qkv_proj"]
        qkv_output = scratch.projected_qkv
        if (
            kv_only_prefill
            and scratch.projected_qkv.is_contiguous()
            and scratch.projected_qkv.shape == (self.tokens, q_width + 2 * kv_width)
        ):
            sliced_kv = _slice_linear_weight_rows(qkv_weight, q_width, q_width + 2 * kv_width)
            if sliced_kv is not None:
                qkv_weight = sliced_kv
                qkv_output = scratch.projected_qkv.view(-1)[: self.tokens * 2 * kv_width].view(
                    self.tokens, 2 * kv_width
                )
                self._kv_only_proj = True

        index_weight = weights["indexer.index_qk_proj"]
        index_output = scratch.projected_index
        self.index_query = scratch.projected_index[:, :512].view(self.tokens, 4, 128)
        self.index_key = scratch.projected_index[:, 512:]
        if (
            kv_only_prefill
            and scratch.projected_index.is_contiguous()
            and scratch.projected_index.shape == (self.tokens, 640)
        ):
            sliced_index_k = _slice_linear_weight_rows(index_weight, 512, 640)
            if sliced_index_k is not None:
                index_weight = sliced_index_k
                # Partition scratch.projected_index into disjoint contiguous [tokens, 128] and
                # [tokens, 4, 128] buffers so qsa.plan captures the exact runtime strides.
                flat_index = scratch.projected_index.view(-1)
                index_output = flat_index[: self.tokens * 128].view(self.tokens, 128)
                self.index_key = index_output
                self.index_query = flat_index[self.tokens * 128 :].view(self.tokens, 4, 128)
                self._index_k_only_proj = True

        self._input_encoded_keys: frozenset[str] = frozenset()
        if (
            input_encoded is not None
            and not sm103.is_sm103(source.device)
            and isinstance(qkv_weight, MXFP8LinearWeight)
            and isinstance(index_weight, MXFP8LinearWeight)
        ):
            self._input_encoded_keys = frozenset(("qkv_proj", "indexer.index_qk_proj"))
        self.accepts_input_encoded = bool(self._input_encoded_keys)
        self.all_inputs_encoded = len(self._input_encoded_keys) == 2

        def projection(source, weight, output, key, *, encoded=None):
            if isinstance(weight, torch.Tensor):
                return UnquantizedProjection(source, weight, output, session=session, name=f"{name}.{key}")
            preencoded = encoded if encoded is not None else (
                input_encoded if key in self._input_encoded_keys else None
            )
            return QuantizedProjection(source, weight, output, session=session,
                                       name=f"{name}.{key}", activation_mode="auto", workspace=projection_workspace,
                                       encoded=preencoded)

        self.projections["qkv_proj"] = projection(source, qkv_weight, qkv_output, "qkv_proj")
        self.projections["indexer.index_qk_proj"] = projection(
            source, index_weight, index_output, "indexer.index_qk_proj"
        )
        use_sm121_fp8_sparse = (
            not cache_only
            and not use_sharded
            and state.main_k_cache.dtype == torch.float8_e4m3fn
            and state.main_v_cache.dtype == torch.float8_e4m3fn
            and source.device.type == "cuda"
            and torch.cuda.get_device_capability(source.device) == (12, 1)
            and self.tokens > _SPARSE_ATTENTION_MIN_ROWS
        )
        o_proj_encoding = (
            scratch.mxfp8_output
            if (
                use_sm121_fp8_sparse
                and projection_workspace is not None
                and isinstance(weights["o_proj"], MXFP8LinearWeight)
            )
            else None
        )
        if not cache_only:
            self.projections["o_proj"] = projection(
                scratch.gated, weights["o_proj"], scratch.output, "o_proj",
                encoded=o_proj_encoding,
            )
        self.binding_kwargs = {
            **{field: getattr(state, field) for field in state.__dataclass_fields__},
            **{field: getattr(metadata, field) for field in
               ("main_block_table", "compressed_block_table", "raw_state_slot_ids")},
            "index_q_norm_weight": persistent_copy(module.indexer.q_layernorm.weight.detach().float()),
            "index_k_norm_weight": persistent_copy(module.indexer.k_layernorm.weight.detach().float()),
            "rope_cos": rotary.cos, "rope_sin": rotary.sin,
        }
        operands = {**self.binding_kwargs, "request_ids": metadata.request_ids,
                    "rope_positions": metadata.rope_positions, "index_query": self.index_query,
                    "raw_index_key": self.index_key}
        self.plan = qsa.plan(caps, invocation=qsa.invocation_from_tensors(caps, **operands))
        k_descale = weights["k_scale"] if "k_scale" in weights else persistent_copy(torch.ones(1, dtype=torch.float32, device=source.device))
        v_descale = weights["v_scale"] if "v_scale" in weights else persistent_copy(torch.ones(1, dtype=torch.float32, device=source.device))
        self.binding_kwargs.update(output=scratch.attended, selected_positions=scratch.selected_positions,
            k_descale=k_descale, v_descale=v_descale)
        self.workspace = workspace

        def prepare(materialized):
            storage = planned_scratch(materialized.scratch_specs(), workspace)
            binding = materialized.bind_for_preparation(scratch=storage, **self.binding_kwargs)
            return PreparedCall(run=lambda: materialized.run_for_preparation(binding, **self.dynamic()),
                                owners=prime_owners(workspace, storage, binding))

        benchmark_inputs = qsa_fixtures.input_factory(caps, self.binding_kwargs, self.dynamic(),
            storage=getattr(session, "benchmark_storage", None), session=session)
        declare(session, (self.plan.request(name=f"{name}.qsa", prepare_call=prepare,
            benchmark_call=partial(qsa_fixtures.benchmark_call, inputs=benchmark_inputs, workspace=workspace)),))
        def refresh():
            self.workspace = planned_scratch(self.plan.scratch_specs(), workspace)
            self.binding = qsa.bind(self.plan, scratch=self.workspace, **self.binding_kwargs)

        register_finalizer(session, refresh, workspace=workspace)
        self.writer = paged_kv_write.plan(paged_kv_write.Caps(device=source.device,
            num_kv_heads=self.kv_heads, head_dim_k=256, head_dim_v=256, page_size=page_size,
            kv_dtype=state.main_k_cache.dtype))
        value_output = (
            qkv_output[:, kv_width:].view(self.tokens, self.kv_heads, 256)
            if self._kv_only_proj
            else scratch.projected_v.view(self.tokens, self.kv_heads, 256)
        )
        self.write_kwargs = {"key": scratch.key, "value": value_output,
                             "k_cache": state.main_k_cache, "v_cache": state.main_v_cache,
                             "slot_mapping": metadata.slot_mapping,
                             "k_scale": self.binding_kwargs["k_descale"],
                             "v_scale": self.binding_kwargs["v_descale"]}
        declare(session, (self.writer.request(name=f"{name}.kv_write", prepare_call=lambda materialized:
            PreparedCall(run=lambda: materialized.run(**self.write_kwargs))),))
        concurrent = (not cache_only and self.tokens <= 16 and source.is_cuda and isinstance(workspace, ScratchArena)
                      and workspace is projection_workspace
                      and ParallelProjections.supports(
                          self.projections["qkv_proj"], self.projections["indexer.index_qk_proj"]
                      ))
        # SM103 attends QSA's selection with Triton kernels: prefill chunks in one pass and
        # decode-sized rows split across programs. Rows between, and rows whose selection
        # overlaps QKV production, keep b12x's attention. Without stream overlap those rows
        # run the same kernels serially.
        self.sparse = None
        self._qsa_groups_only = False
        self._qsa_topk_offset_bytes = 0
        if (not cache_only and "k_scale" not in weights and "v_scale" not in weights and (use_sharded or not concurrent)
                and sm103.is_sm103(source.device)
                and (self.tokens > _SPARSE_ATTENTION_MIN_ROWS or self.tokens <= SPLIT_ROWS)):
            self.sparse = PreparedSparseAttention(scratch.query, state.main_k_cache, state.main_v_cache,
                scratch.selected_positions, metadata.main_block_table, metadata.request_ids,
                metadata.query_positions, scratch.attended, partial=scratch.partial,
                partial_lse=scratch.partial_lse)
        elif use_sm121_fp8_sparse and not concurrent:
            from hyperflare_recipes.components.sm121_fp8_sparse_attention import _BQ4_GROUP_BUDGET

            gate_example = scratch.projected_qkv[:, :q_width].view(self.tokens, self.q_heads, 512)[..., 256:]
            self._qsa_groups_only = (
                self.tokens >= 2048
                and self.tokens % 4 == 0
                and self.q_heads // self.kv_heads == 8
                and page_size >= 4
                and int(caps.group_budget) == _BQ4_GROUP_BUDGET
                and int(caps.max_q_rows) == self.tokens
            )
            if self._qsa_groups_only:
                from b12x.attention.qsa._contract import _scratch_layout

                qsa_layout = _scratch_layout(caps)[0]
                offset = int(qsa_layout.topk_indices_offset_bytes)
                required = self.tokens * _BQ4_GROUP_BUDGET * torch.int32.itemsize
                total_bytes = int(qsa_layout.total_nbytes)
                topk_nbytes = int(qsa_layout.topk_indices_nbytes)
                if offset < 0 or offset % 16 != 0 or topk_nbytes != required or offset + required > total_bytes:
                    raise ValueError(
                        f"QSA topk_indices scratch slice [{offset}, {offset + required}) "
                        f"must be 16-byte aligned, match exact topk_indices size ({topk_nbytes} == {required}), "
                        f"and fit within layout size ({total_bytes})"
                    )
                self._qsa_topk_offset_bytes = offset
                if not scratch.selected_positions.is_contiguous():
                    raise ValueError("QSA selected_positions scratch must be contiguous for direct-group BQ=4 attention")
                selected_example = scratch.selected_positions.view(-1)[: self.tokens * _BQ4_GROUP_BUDGET].view(
                    self.tokens, _BQ4_GROUP_BUDGET
                )
            else:
                selected_example = scratch.selected_positions
            self.sparse = PreparedFp8SparseAttention(
                scratch.query, state.main_k_cache, state.main_v_cache,
                selected_example, metadata.main_block_table, metadata.request_ids,
                metadata.query_positions, scratch.attended, gate=gate_example,
                k_descale=self.binding_kwargs["k_descale"], v_descale=self.binding_kwargs["v_descale"],
                encoded=o_proj_encoding,
            )
        self.sharded = (
            PreparedShardedQSA(
                self, mode=qsa_shard_mode, rank=shard.rank, world_size=shard.world_size,
                gather_runtime=qsa_gather_runtime, coordinator=coordinator,
                session=session, name=name, workspace=workspace,
            )
            if use_sharded else None
        )
        self.parallel_projections = (
            ParallelProjections(
                self.projections["qkv_proj"], self.projections["indexer.index_qk_proj"],
                session=session, workspace=workspace,
            )
            if (self.sharded is not None and self.sharded.overlap
                and not self.accepts_input_encoded and workspace is projection_workspace
                and ParallelProjections.supports(
                    self.projections["qkv_proj"], self.projections["indexer.index_qk_proj"]
                ))
            else None
        )
        self.concurrent = (ConcurrentAttention(self, session=session, workspace=workspace)
                           if not use_sharded and not self.accepts_input_encoded and concurrent and workspace.overlap
                           else None)

    def dynamic(self) -> dict:
        return {"query": self.scratch.query, "index_query": self.index_query,
                "raw_index_key": self.index_key,
                **{field: getattr(self.metadata, field) for field in
                   ("request_ids", "query_positions", "rope_positions", "sequence_lengths",
                    "query_start_loc", "num_accepted_tokens", "is_prefilling")}}

    def rebind_pages_for_preparation(self, state: QSAState) -> None:
        """Replace only cache page pools before final CUDA graph capture."""
        if state.main_k_cache.shape[0] > self.cache_page_capacity:
            raise ValueError("replacement cache exceeds prepared QSA page capacity")
        for name in ("raw_k_ring", "raw_logical_positions", "raw_rope_positions", "raw_interval_start_positions"):
            if getattr(state, name).data_ptr() != getattr(self.state, name).data_ptr():
                raise ValueError("page rebinding must preserve raw selector state storage")
        for name in ("main_k_cache", "main_v_cache", "compressed_k_cache"):
            before, after = getattr(self.state, name), getattr(state, name)
            if (before.shape[1:] != after.shape[1:] or before.stride() != after.stride()
                    or before.dtype != after.dtype or before.device != after.device):
                raise ValueError("page rebinding must preserve the prepared cache ABI")
            if self.binding_kwargs is None:
                self.constants[name] = after
            else:
                self.binding_kwargs[name] = after
        if self.binding_kwargs is None:
            self.state = state
            return
        self.binding = qsa.bind(self.plan, scratch=self.workspace, **self.binding_kwargs)
        if self.sharded is not None:
            self.sharded.rebind_pages_for_preparation(state)
        self.write_kwargs.update(k_cache=state.main_k_cache, v_cache=state.main_v_cache)
        self.state = state

    def functional(self, *, session):
        self.functional_qsa = None if self.sharded is not None else FunctionalQSA(self)
        for projection in self.projections.values():
            projection.functional(session=session)
        if self.parallel_projections is not None:
            self.parallel_projections.functional(session=session)
        if self.concurrent is not None:
            self.concurrent.functional(session=session)
        if self.sharded is not None:
            self.sharded.functional(session=session)
        if self.sparse is not None:
            self.sparse.functional(session=session)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.workspace_bytes = self.workspace.numel()
        if self._qsa_groups_only:
            from hyperflare_recipes.components.sm121_fp8_sparse_attention import _BQ4_GROUP_BUDGET

            required = self.tokens * _BQ4_GROUP_BUDGET * torch.int32.itemsize
            if self._qsa_topk_offset_bytes + required > self.workspace_bytes:
                raise ValueError(
                    f"QSA topk_indices scratch slice "
                    f"[{self._qsa_topk_offset_bytes}, {self._qsa_topk_offset_bytes + required}) "
                    f"exceeds finalized workspace size {self.workspace_bytes}"
                )
        self.constants = {name: value for name, value in self.binding_kwargs.items()
            if name not in ("main_block_table", "compressed_block_table", "raw_state_slot_ids",
                            "output", "selected_positions")}
        self.scratch = self.metadata = self.index_query = self.index_key = None
        self.binding = self.binding_kwargs = self.write_kwargs = self.workspace = None

    def _prepare_qkv_runtime(self, projected_qkv: torch.Tensor, metadata):
        q_width = self.q_heads * 512
        kv_width = self.kv_heads * 256
        gate = projected_qkv[:, :q_width].view(self.tokens, self.q_heads, 512)[..., 256:]
        value = projected_qkv[:, q_width + kv_width:].view(self.tokens, self.kv_heads, 256)
        query, key = qk_head_norm_mrope(
            projected_qkv,
            self.module.q_norm.weight,
            self.module.k_norm.weight,
            metadata.rope_positions,
            self.rotary.cos,
            self.rotary.sin,
            q_heads=self.q_heads,
            kv_heads=self.kv_heads,
            eps=self.module.q_norm.eps,
            zero_centered=self._qk_norm_zero_centered,
        )
        return query, gate, key, value

    def _can_fuse_mrope_kv_write(
        self, projected: torch.Tensor, metadata, *, need_q_norm: bool = True
    ) -> bool:
        k_cache = self.state.main_k_cache
        v_cache = self.state.main_v_cache
        slots = metadata.slot_mapping
        dev = projected.device
        if (
            not projected.is_cuda
            or projected.ndim != 2
            or projected.stride(1) != 1
            or projected.dtype != torch.bfloat16
            or k_cache.device != dev
            or v_cache.device != dev
            or slots.device != dev
            or self.module.k_norm.weight.device != dev
            or (need_q_norm and self.module.q_norm.weight.device != dev)
            or metadata.rope_positions.device != dev
            or self.rotary.cos.device != dev
            or self.rotary.sin.device != dev
            or self.rotary.cos.ndim != 2
            or self.rotary.cos.shape[0] <= 0
            or self.rotary.sin.shape != self.rotary.cos.shape
            or slots.shape != (self.tokens,)
            or slots.dtype not in (torch.int32, torch.int64)
            or not slots.is_contiguous()
            or k_cache.ndim != 4
            or k_cache.shape[0] <= 0
            or k_cache.shape[1] <= 0
            or v_cache.shape != k_cache.shape
            or k_cache.dtype != v_cache.dtype
            or k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
            or k_cache.shape[2] != self.kv_heads
            or k_cache.shape[3] != 256
            or k_cache.stride(3) != 1
            or v_cache.stride(3) != 1
            or k_cache.stride(2) < 256
            or v_cache.stride(2) < 256
            or k_cache.stride(1) < self.kv_heads * k_cache.stride(2)
            or v_cache.stride(1) < self.kv_heads * v_cache.stride(2)
            or k_cache.stride(0) < k_cache.shape[1] * k_cache.stride(1)
            or v_cache.stride(0) < v_cache.shape[1] * v_cache.stride(1)
        ):
            return False
        if k_cache.dtype == torch.float8_e4m3fn:
            k_scale = self.constants.get("k_descale")
            v_scale = self.constants.get("v_descale")
            if (
                k_scale is None
                or v_scale is None
                or k_scale.device != dev
                or v_scale.device != dev
                or k_scale.numel() != 1
                or v_scale.numel() != 1
                or k_scale.dtype != torch.float32
                or v_scale.dtype != torch.float32
            ):
                return False
        return True

    def _prepare_qkv_and_write_kv_runtime(self, projected_qkv: torch.Tensor, metadata) -> torch.Tensor:
        if self._can_fuse_mrope_kv_write(projected_qkv, metadata, need_q_norm=True):
            return qk_head_norm_mrope_kv_write(
                projected_qkv,
                self.module.q_norm.weight,
                self.module.k_norm.weight,
                metadata.rope_positions,
                self.rotary.cos,
                self.rotary.sin,
                metadata.slot_mapping,
                self.state.main_k_cache,
                self.state.main_v_cache,
                k_scale=self.constants.get("k_descale"),
                v_scale=self.constants.get("v_descale"),
                q_heads=self.q_heads,
                kv_heads=self.kv_heads,
                eps=self.module.q_norm.eps,
                zero_centered=self._qk_norm_zero_centered,
            )
        query, _, key, value = self._prepare_qkv_runtime(projected_qkv, metadata)
        paged_kv_write.run(self.writer, key=key, value=value, k_cache=self.state.main_k_cache,
            v_cache=self.state.main_v_cache, slot_mapping=metadata.slot_mapping,
            k_scale=self.constants.get("k_descale"), v_scale=self.constants.get("v_descale"))
        return query

    def _prepare_kv_only_and_write_kv_runtime(self, projected_kv: torch.Tensor, metadata) -> None:
        if self._can_fuse_mrope_kv_write(projected_kv, metadata, need_q_norm=False):
            k_head_norm_mrope_kv_write(
                projected_kv,
                self.module.k_norm.weight,
                metadata.rope_positions,
                self.rotary.cos,
                self.rotary.sin,
                metadata.slot_mapping,
                self.state.main_k_cache,
                self.state.main_v_cache,
                k_scale=self.constants.get("k_descale"),
                v_scale=self.constants.get("v_descale"),
                kv_heads=self.kv_heads,
                eps=self.module.k_norm.eps,
                zero_centered=self._qk_norm_zero_centered,
            )
            return
        kv_width = self.kv_heads * 256
        key = k_head_norm_mrope(
            projected_kv,
            self.module.k_norm.weight,
            metadata.rope_positions,
            self.rotary.cos,
            self.rotary.sin,
            kv_heads=self.kv_heads,
            eps=self.module.k_norm.eps,
            zero_centered=self._qk_norm_zero_centered,
        )
        value = projected_kv[:, kv_width:].view(self.tokens, self.kv_heads, 256)
        paged_kv_write.run(self.writer, key=key, value=value, k_cache=self.state.main_k_cache,
            v_cache=self.state.main_v_cache, slot_mapping=metadata.slot_mapping,
            k_scale=self.constants.get("k_descale"), v_scale=self.constants.get("v_descale"))

    def _call_input_proj(self, key: str, source: torch.Tensor, input_encoded_bases):
        proj = self.projections[key]
        if input_encoded_bases is not None and key in self._input_encoded_keys:
            return proj(source, encoded_bases=input_encoded_bases)
        return proj(source)

    def pre_gather_runtime(self, source: torch.Tensor, metadata, *, input_encoded_bases=None) -> RowGatherStage:
        """Run local QKV/index projections, KV/compressed cache updates, and row-split selection."""
        if self.cache_only or self.sharded is None or self.sharded.mode != "row":
            raise ValueError("pre_gather_runtime requires non-cache-only row-split QSA")
        projected_index = self._call_input_proj("indexer.index_qk_proj", source, input_encoded_bases)
        projected_qkv = self._call_input_proj("qkv_proj", source, input_encoded_bases)
        query = self._prepare_qkv_and_write_kv_runtime(projected_qkv, metadata)
        attended = torch.empty((self.tokens, self.q_heads, 256), dtype=torch.bfloat16, device=source.device)
        selected = torch.empty((self.tokens, 2051), dtype=torch.int32, device=source.device)
        bindings = {**self.constants, "main_block_table": metadata.main_block_table,
            "compressed_block_table": metadata.compressed_block_table,
            "raw_state_slot_ids": metadata.raw_state_slot_ids, "output": attended,
            "selected_positions": selected}
        dynamic = {"query": query, "index_query": projected_index[:, :512].view(self.tokens, 4, 128),
            "raw_index_key": projected_index[:, 512:], **{name: getattr(metadata, name) for name in
                ("request_ids", "query_positions", "rope_positions", "sequence_lengths", "query_start_loc",
                 "num_accepted_tokens", "is_prefilling")}}
        common_constants, send = self.sharded.select_row_runtime(source, bindings, dynamic, self.workspace_bytes)
        return RowGatherStage(projected_qkv, query, metadata, bindings, dynamic, common_constants, send)

    def gather_row_runtime(self, stage: RowGatherStage, *, gather_dependencies=()) -> torch.Tensor:
        """Complete only the cross-rank row-split group-ID gather."""
        return self.sharded.gather_row_runtime(stage.send, gather_dependencies=gather_dependencies)

    def attend_project_runtime(self, stage: RowGatherStage, gathered: torch.Tensor) -> torch.Tensor:
        """Expand gathered group IDs, run sparse attention, output gate, and output projection."""
        self.sharded.attend_row_runtime(
            stage.bindings, stage.dynamic, stage.common_constants, gathered, self.workspace_bytes,
        )
        attended = stage.bindings["output"]
        if self.sparse is not None:
            attended = self.sparse(self.state.main_k_cache, self.state.main_v_cache, query=stage.query,
                selected=stage.bindings["selected_positions"], block_table=stage.metadata.main_block_table,
                requests=stage.metadata.request_ids, positions=stage.metadata.query_positions)
        return self._project_output_runtime(attended, stage.projected_qkv, stage.metadata)

    def _project_output_runtime(
        self,
        attended: torch.Tensor,
        projected_qkv: torch.Tensor,
        metadata,
    ) -> torch.Tensor:
        o_proj = self.projections["o_proj"]
        req_ids = metadata.request_ids
        if _can_fuse_output_gate(
            o_proj,
            attended,
            projected_qkv,
            req_ids,
            tokens=self.tokens,
            q_heads=self.q_heads,
        ):
            gated = qsa_gate_mask(attended, projected_qkv, req_ids, q_heads=self.q_heads)
            return o_proj(gated)
        q_width = self.q_heads * 512
        gate = projected_qkv[:, :q_width].view(self.tokens, self.q_heads, 512)[..., 256:]
        gated = attended.flatten(1) * torch.sigmoid(gate.reshape(self.tokens, self.q_heads * 256))
        output = o_proj(gated)
        output.masked_fill_((req_ids < 0)[:, None], 0)
        return output

    def post_gather_runtime(self, stage: RowGatherStage, *, gather_dependencies=()) -> torch.Tensor:
        """Complete row-split group gather, sparse attention, gating, and output projection."""
        gathered = self.gather_row_runtime(stage, gather_dependencies=gather_dependencies)
        return self.attend_project_runtime(stage, gathered)

    def __call__(self, source: torch.Tensor, metadata, *, input_encoded_bases=None) -> torch.Tensor | None:
        if self.cache_only:
            projected_index = self._call_input_proj("indexer.index_qk_proj", source, input_encoded_bases)
            projected_qkv = self._call_input_proj("qkv_proj", source, input_encoded_bases)
            if self._kv_only_mrope:
                projected_kv = (
                    projected_qkv if self._kv_only_proj
                    else projected_qkv[:, self.q_heads * 512 :]
                )
                self._prepare_kv_only_and_write_kv_runtime(projected_kv, metadata)
                # Transient query placeholder satisfies b12x cache_only's non-aliasing ABI check;
                # cache_only execution skips query preparation, selection, and attention.
                query = torch.empty((self.tokens, self.q_heads, 256), dtype=source.dtype, device=source.device)
            else:
                query = self._prepare_qkv_and_write_kv_runtime(projected_qkv, metadata)
            if self._index_k_only_proj:
                index_query = torch.empty((self.tokens, 4, 128), dtype=source.dtype, device=source.device)
                raw_index_key = projected_index
            else:
                index_query = projected_index[:, :512].view(self.tokens, 4, 128)
                raw_index_key = projected_index[:, 512:]
            attended = torch.empty((self.tokens, self.q_heads, 256), dtype=source.dtype, device=source.device)
            selected = torch.empty((self.tokens, 2051), dtype=torch.int32, device=source.device)
            bindings = {**self.constants, "main_block_table": metadata.main_block_table,
                "compressed_block_table": metadata.compressed_block_table,
                "raw_state_slot_ids": metadata.raw_state_slot_ids, "output": attended,
                "selected_positions": selected}
            dynamic = {"query": query, "index_query": index_query,
                "raw_index_key": raw_index_key, **{name: getattr(metadata, name) for name in
                    ("request_ids", "query_positions", "rope_positions", "sequence_lengths", "query_start_loc",
                     "num_accepted_tokens", "is_prefilling")}}
            workspace = torch.empty(self.workspace_bytes, dtype=torch.uint8, device=source.device)
            self.functional_qsa(source, bindings, dynamic, workspace)
            return None
        if self.sharded is not None and self.sharded.mode == "row":
            return self.post_gather_runtime(
                self.pre_gather_runtime(source, metadata, input_encoded_bases=input_encoded_bases)
            )
        pending_sharded = None
        if self.sharded is not None and self.sharded.overlap:
            if self.parallel_projections is not None and input_encoded_bases is None:
                projected_qkv, pending_sharded = self.sharded.start_group_selection(
                    source, None, metadata, self.constants, self.workspace_bytes,
                    parallel_projections=self.parallel_projections,
                )
            else:
                projected_index = self._call_input_proj("indexer.index_qk_proj", source, input_encoded_bases)
                _, pending_sharded = self.sharded.start_group_selection(
                    source, projected_index, metadata, self.constants, self.workspace_bytes,
                )
                projected_qkv = self._call_input_proj("qkv_proj", source, input_encoded_bases)
            projection_workspaces = None
        elif self.concurrent is None or input_encoded_bases is not None:
            projected_index = self._call_input_proj("indexer.index_qk_proj", source, input_encoded_bases)
            projected_qkv = self._call_input_proj("qkv_proj", source, input_encoded_bases)
            projection_workspaces = None
        else:
            (projected_qkv, projected_index), projection_workspaces = self.concurrent.project_runtime(source)
        query = self._prepare_qkv_and_write_kv_runtime(projected_qkv, metadata)
        if pending_sharded is not None:
            attended, selected = self.sharded.finish_group_selection(
                pending_sharded, query, metadata, self.workspace_bytes,
            )
        else:
            # Transient output and selected_positions placeholders satisfy qsa.bind's non-aliasing
            # ABI slots in functional_qsa even when self.sparse or _qsa_groups_only bypasses them.
            attended = torch.empty((self.tokens, self.q_heads, 256), dtype=source.dtype, device=source.device)
            selected = torch.empty((self.tokens, 2051), dtype=torch.int32, device=source.device)
            bindings = {**self.constants, "main_block_table": metadata.main_block_table,
                "compressed_block_table": metadata.compressed_block_table,
                "raw_state_slot_ids": metadata.raw_state_slot_ids, "output": attended,
                "selected_positions": selected}
            dynamic = {"query": query, "index_query": projected_index[:, :512].view(self.tokens, 4, 128),
                "raw_index_key": projected_index[:, 512:], **{name: getattr(metadata, name) for name in
                    ("request_ids", "query_positions", "rope_positions", "sequence_lengths", "query_start_loc",
                     "num_accepted_tokens", "is_prefilling")}}
            if self.sharded is not None:
                self.sharded(source, bindings, dynamic, self.workspace_bytes)
            elif self.concurrent is None or projection_workspaces is None:
                workspace = torch.empty(self.workspace_bytes, dtype=torch.uint8, device=source.device)
                self.functional_qsa(source, bindings, dynamic, workspace)
                if self._qsa_groups_only:
                    from hyperflare_recipes.components.sm121_fp8_sparse_attention import _BQ4_GROUP_BUDGET

                    off = self._qsa_topk_offset_bytes
                    required = self.tokens * _BQ4_GROUP_BUDGET * torch.int32.itemsize
                    selected = workspace[off : off + required].view(torch.int32).view(self.tokens, _BQ4_GROUP_BUDGET)
            else:
                self.concurrent.attend_runtime(source, bindings, dynamic, projection_workspaces)
        if self.sparse is not None and (self.sparse.outputs_mxfp8 or self.sparse.fuses_gate):
            gate = projected_qkv[:, : self.q_heads * 512].view(self.tokens, self.q_heads, 512)[..., 256:]
            if self.sparse.outputs_mxfp8:
                o_encoded = self.sparse(
                    self.state.main_k_cache, self.state.main_v_cache, query=query,
                    selected=selected, block_table=metadata.main_block_table,
                    requests=metadata.request_ids, positions=metadata.query_positions,
                    gate=gate, k_descale=self.constants["k_descale"],
                    v_descale=self.constants["v_descale"],
                )
                return self.projections["o_proj"](query, encoded_bases=o_encoded)
            gated = self.sparse(
                self.state.main_k_cache, self.state.main_v_cache, query=query,
                selected=selected, block_table=metadata.main_block_table,
                requests=metadata.request_ids, positions=metadata.query_positions,
                gate=gate, k_descale=self.constants["k_descale"],
                v_descale=self.constants["v_descale"],
            ).flatten(1)
            output = self.projections["o_proj"](gated)
            output.masked_fill_((metadata.request_ids < 0)[:, None], 0)
            return output
        if self.sparse is not None:
            attended = self.sparse(
                self.state.main_k_cache, self.state.main_v_cache, query=query,
                selected=selected, block_table=metadata.main_block_table,
                requests=metadata.request_ids, positions=metadata.query_positions,
            )
        return self._project_output_runtime(attended, projected_qkv, metadata)
