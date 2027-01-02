# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Head-sharded GLM-5.4 absorbed MLA with IndexShare and cycle-1 dual-bank SWA attention."""

from __future__ import annotations

from dataclasses import dataclass
import inspect

import torch
from b12x.attention import sparse_mla
from b12x.attention._shared.mrope import compute_inv_freq, plan_mrope, run_mrope
from b12x.attention.dsa_indexer import glm_unpooled
from b12x.gemm.blockscaled import NVFP4LinearWeight
from b12x.preparation import PreparedCall
from flashinfer.triton.norm import rms_norm

from hyperflare_recipes.components.linear import (
    BatchedQuantizedProjection,
    BatchedUnquantizedProjection,
    prepare_projection,
)
from hyperflare_recipes.components.sparse_mla import PreparedGlmNsaLatentCacheWriter, PreparedSparseMLA
from hyperflare_recipes.components.swa_slot_builder import PreparedSwaSlotBuilder
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare

from .contract import LATENT_RECORD_BYTES, LOOP_SWA_WINDOW, PAGE_RECORDS
from .indexer import (
    INDEX_HEAD_DIM,
    INDEX_K_NORM_EPS,
    INDEX_ROPE_DIM,
    INDEX_TOPK,
    IndexMetadata,
    IndexScratch,
    PreparedGlm54Indexer,
)
from .model import DEFAULT_MROPE_SECTION, DEFAULT_TEXT_ROPE_THETA
from .state import MLAState

HIDDEN_SIZE = 6144
NUM_HEADS = 64
Q_LORA_RANK = 2048
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 192
QK_ROPE_HEAD_DIM = 64
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM
V_HEAD_DIM = 256
ABSORBED_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM
QKV_A_WIDTH = Q_LORA_RANK + KV_LORA_RANK + QK_ROPE_HEAD_DIM
SUPPORTED_LOCAL_HEADS = (8, 16, 32, 64)


@torch.library.custom_op("flare::glm54_bmm_into_absorbed", mutates_args=("absorbed_query",))
def _bmm_into_absorbed(
    q_nope_t: torch.Tensor,
    absorb_weights: torch.Tensor,
    absorbed_query: torch.Tensor,
) -> None:
    torch.bmm(
        q_nope_t,
        absorb_weights,
        out=absorbed_query[:, :, :KV_LORA_RANK].transpose(0, 1),
    )
    absorbed_query[:, :, KV_LORA_RANK:].zero_()


@_bmm_into_absorbed.register_fake
def _fake_bmm_into_absorbed(
    q_nope_t: torch.Tensor,
    absorb_weights: torch.Tensor,
    absorbed_query: torch.Tensor,
) -> None:
    pass


def _run_mrope_supports_q_out_col_offset() -> bool:
    """Return True when b12x run_mrope accepts q_out_col_offset for in-place Q-RoPE writes."""
    try:
        return "q_out_col_offset" in inspect.signature(run_mrope).parameters
    except (TypeError, ValueError):
        return False


def _output_width(weight) -> int:
    """Return output row count of a BF16 tensor or packed projection weight."""
    return int(weight.shape[0]) if isinstance(weight, torch.Tensor) else int(weight.out_features)


def _projection_activation_mode(weight) -> str:
    """Select A16 activations for uncalibrated NVFP4 projections and auto otherwise."""
    parts = getattr(weight, "parts", (weight,))
    for part in parts:
        if isinstance(part, NVFP4LinearWeight) and getattr(part, "activation_global_scale", None) is None:
            return "a16"
    return "auto"


def _validate_blocks_per_page(page_tokens: int) -> int:
    if type(page_tokens) is not int or page_tokens <= 0 or page_tokens % PAGE_RECORDS != 0:
        raise ValueError(f"GLM-5.4 page_tokens must be a positive multiple of {PAGE_RECORDS}, got {page_tokens!r}")
    return page_tokens // PAGE_RECORDS


@dataclass(frozen=True)
class MLAScratch:
    """Caller-owned intermediate and selection buffers for one GLM-5.4 MLA layer."""

    projected_input: torch.Tensor
    query_input: torch.Tensor
    query_residual: torch.Tensor
    latent_input: torch.Tensor
    k_pe_input: torch.Tensor
    latent: torch.Tensor
    k_pe: torch.Tensor
    query: torch.Tensor
    absorbed_query: torch.Tensor
    attended: torch.Tensor
    expanded: torch.Tensor
    output: torch.Tensor
    visible: torch.Tensor
    index: IndexScratch | None
    selected_indices: torch.Tensor
    selected_lengths: torch.Tensor
    swa_selected_indices: torch.Tensor | None = None
    swa_selected_lengths: torch.Tensor | None = None
    dcp_q_all: torch.Tensor | None = None
    dcp_attended_all: torch.Tensor | None = None
    dcp_lse_all: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        heads: int,
        blocks: int,
        mode: str,
        device,
        *,
        page_tokens: int = PAGE_RECORDS,
        loop_swa_window: int = LOOP_SWA_WINDOW,
        has_indexer: bool = True,
        has_swa: bool = True,
        dcp_size: int = 1,
        empty: bool = False,
        buffers=None,
    ) -> MLAScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"GLM-5.4 MLA scratch requires positive token capacity, got {tokens!r}")
        if heads not in SUPPORTED_LOCAL_HEADS:
            raise ValueError(
                f"GLM-5.4 MLA requires TP1/TP2/TP4/TP8 local head count in {SUPPORTED_LOCAL_HEADS}, got {heads!r}"
            )
        if type(blocks) is not int or blocks <= 0:
            raise ValueError(f"GLM-5.4 MLA scratch requires positive block capacity, got {blocks!r}")
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MLA scratch requires mode 'decode' or 'prefill', got {mode!r}")
        if buffers is not None and empty:
            raise ValueError("GLM-5.4 MLA scratch cannot combine GraphBuffers with empty=True")
        _validate_blocks_per_page(page_tokens)

        alloc = torch.empty if empty else torch.zeros

        def buf(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            if buffers is not None:
                return buffers.zeros(shape, dtype)
            return alloc(shape, dtype=dtype, device=device)

        projected = buf(tokens, QKV_A_WIDTH)
        index = (
            IndexScratch.allocate(
                tokens,
                blocks,
                mode,
                device,
                page_tokens=page_tokens,
                dcp_size=dcp_size,
                empty=empty,
                buffers=buffers,
            )
            if has_indexer
            else None
        )
        selected_indices = (
            index.topk_indices if index is not None else buf(tokens, INDEX_TOPK, dtype=torch.int32)
        )
        selected_lengths = (
            index.selected_lengths if index is not None else buf(tokens, dtype=torch.int32)
        )
        swa_width = loop_swa_window // dcp_size if (dcp_size > 1 and mode == "decode") else loop_swa_window
        swa_selected_indices = buf(tokens, swa_width, dtype=torch.int32) if has_swa else None
        swa_selected_lengths = buf(tokens, dtype=torch.int32) if has_swa else None
        dcp_decode = dcp_size > 1 and mode == "decode"
        dcp_q_all = buf(tokens, NUM_HEADS, ABSORBED_HEAD_DIM) if dcp_decode else None
        dcp_attended_all = buf(tokens, NUM_HEADS, KV_LORA_RANK) if dcp_decode else None
        dcp_lse_all = buf(tokens, NUM_HEADS, dtype=torch.float32) if dcp_decode else None
        return cls(
            projected_input=projected,
            query_input=projected[:, :Q_LORA_RANK],
            query_residual=buf(tokens, Q_LORA_RANK),
            latent_input=projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
            k_pe_input=projected[:, Q_LORA_RANK + KV_LORA_RANK :],
            # plan_glm_nsa_cache_writer captures kv_c and k_pe in Plan._materialize
            # for the lifetime of the plan. Keep these two small buffers outside
            # GraphBufferPool so they cannot pin shared BF16 chunks across retire().
            latent=alloc((tokens, KV_LORA_RANK), dtype=torch.bfloat16, device=device),
            k_pe=alloc((tokens, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device),
            query=buf(tokens, heads, QK_HEAD_DIM),
            absorbed_query=buf(tokens, heads, ABSORBED_HEAD_DIM),
            attended=buf(tokens, heads, KV_LORA_RANK),
            expanded=buf(tokens, heads, V_HEAD_DIM),
            output=buf(tokens, HIDDEN_SIZE),
            visible=buf(tokens, dtype=torch.int32),
            index=index,
            selected_indices=selected_indices,
            selected_lengths=selected_lengths,
            swa_selected_indices=swa_selected_indices,
            swa_selected_lengths=swa_selected_lengths,
            dcp_q_all=dcp_q_all,
            dcp_attended_all=dcp_attended_all,
            dcp_lse_all=dcp_lse_all,
        )

    def rows(self, tokens: int, mode: str) -> MLAScratch:
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("GLM-5.4 MLA rows exceed scratch capacity")
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MLA rows require mode 'decode' or 'prefill', got {mode!r}")
        index = None if self.index is None else self.index.rows(tokens, mode)
        return MLAScratch(
            projected_input=self.projected_input[:tokens],
            query_input=self.query_input[:tokens],
            query_residual=self.query_residual[:tokens],
            latent_input=self.latent_input[:tokens],
            k_pe_input=self.k_pe_input[:tokens],
            latent=self.latent[:tokens],
            k_pe=self.k_pe[:tokens],
            query=self.query[:tokens],
            absorbed_query=self.absorbed_query[:tokens],
            attended=self.attended[:tokens],
            expanded=self.expanded[:tokens],
            output=self.output[:tokens],
            visible=self.visible[:tokens],
            index=index,
            selected_indices=index.topk_indices if index is not None else self.selected_indices[:tokens],
            selected_lengths=index.selected_lengths if index is not None else self.selected_lengths[:tokens],
            swa_selected_indices=None if self.swa_selected_indices is None else self.swa_selected_indices[:tokens],
            swa_selected_lengths=None if self.swa_selected_lengths is None else self.swa_selected_lengths[:tokens],
            dcp_q_all=None if self.dcp_q_all is None else self.dcp_q_all[:tokens],
            dcp_attended_all=None if self.dcp_attended_all is None else self.dcp_attended_all[:tokens],
            dcp_lse_all=None if self.dcp_lse_all is None else self.dcp_lse_all[:tokens],
        )


def _validate_cache_tensor(
    cache: torch.Tensor,
    device: torch.device,
    label: str,
    *,
    expected_page_size: int = PAGE_RECORDS,
) -> None:
    if (
        not isinstance(cache, torch.Tensor)
        or cache.dtype != torch.uint8
        or cache.ndim != 3
        or tuple(cache.shape[1:]) != (expected_page_size, LATENT_RECORD_BYTES)
        or cache.device != device
    ):
        raise ValueError(
            f"{label} must be uint8 [blocks, {expected_page_size}, {LATENT_RECORD_BYTES}] on {device}"
        )
    min_block_stride = expected_page_size * LATENT_RECORD_BYTES
    if (
        cache.stride(2) != 1
        or cache.stride(1) != LATENT_RECORD_BYTES
        or cache.stride(0) < min_block_stride
        or cache.stride(0) % 16 != 0
        or cache.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"{label} must have packed 656-byte records and 16-byte-aligned block stride >= {min_block_stride}, "
            f"got strides {tuple(cache.stride())}"
        )


def _declare_mrope_plan(
    *,
    session,
    name: str,
    device: torch.device,
    position_axes: int,
    mrope_section: tuple[int, int, int],
    pos_tensor: torch.Tensor,
    inv_freq: torch.Tensor,
    example_q_rot: torch.Tensor,
    example_k_rot: torch.Tensor | None,
    example_q_out: torch.Tensor,
    example_k_out: torch.Tensor | None,
):
    plan = plan_mrope(
        device=device,
        rope_dim=QK_ROPE_HEAD_DIM,
        position_axes=position_axes,
        mrope_section=mrope_section,
        mrope_interleaved=True,
        dtype=torch.bfloat16,
        position_dtype=pos_tensor.dtype,
    )
    declare(
        session,
        (
            plan.request(
                name=f"{name}.mrope",
                prepare_call=lambda plan_state: PreparedCall(
                    run=lambda: plan_state.run(
                        example_q_rot,
                        example_k_rot,
                        pos_tensor,
                        inv_freq,
                        q_out=example_q_out,
                        k_out=example_k_out,
                    )
                ),
            ),
        ),
    )
    return plan


class PreparedGlm54MLA:
    """Head-sharded absorbed GLM-5.4 MLA for single-bank, IndexShare, and cycle-1 dual-bank execution.

    In single-bank mode (``dual_bank=False``, used by prelude layers 0..25,
    loop cycle 0 layers 26..53, coda layers 54..77, and MTP layer 78), the
    operator writes 656-byte FP8 latent plus BF16 interleaved 3D MRoPE records
    into ``state.cache`` at ``metadata.token_slots``. Full-indexer layers run
    ``PreparedGlm54Indexer`` to select physical top-k slots; shared layers reuse
    the preceding full-indexer layer's ``(prev_topk_indices, prev_selected_lengths)``.

    In dual-bank mode (``dual_bank=True``, used by loop cycle 1 layers 26..53),
    the operator writes cycle 1's latent records into ``state.loop.cache`` at
    ``metadata.swa_token_slots``, skips indexing, and runs single-softmax
    dual-bank ``PreparedSparseMLA`` over cycle 0's ``state.cache`` (indexed by
    cycle 0's top-k slots) concatenated with cycle 1's ``state.loop.cache``
    (indexed by causal SWA=128 slots). Physical loop layers share all projection,
    absorption, expansion, and normalization weights between cycle 0 and cycle 1
    by constructing cycle 1 through ``prepare_cycle1(...)``.

    Output projection returns this rank's partial ``[tokens, 6144]`` contribution
    before the decoder layer's tensor-parallel reduction.
    """

    def __init__(
        self,
        module,
        weights: dict[str, object],
        source: torch.Tensor,
        scratch: MLAScratch,
        state: MLAState,
        metadata: IndexMetadata,
        *,
        mode: str,
        session,
        name: str,
        workspace,
        page_tokens: int = PAGE_RECORDS,
        max_cache_pages: int | None = None,
        dual_bank: bool = False,
        cache_only: bool = False,
        swa_slot_builder: PreparedSwaSlotBuilder | None = None,
        position_axes: int = 3,
        mrope_section: tuple[int, int, int] | None = None,
        rope_theta: float | None = None,
        inv_freq: torch.Tensor | None = None,
        dcp=None,
    ) -> None:
        if mode not in ("decode", "prefill"):
            raise ValueError(f"GLM-5.4 MLA mode must be 'decode' or 'prefill', got {mode!r}")
        if position_axes not in (1, 3):
            raise ValueError(f"GLM-5.4 MLA position_axes must be 1 or 3, got {position_axes!r}")
        if dual_bank and cache_only:
            raise ValueError("GLM-5.4 MLA cannot combine dual_bank=True with cache_only=True")

        dcp_size = 1 if dcp is None else int(dcp.dcp_size)
        if dcp_size > 1:
            unit = PAGE_RECORDS * dcp_size
            if page_tokens % unit != 0:
                raise ValueError(f"GLM-5.4 DCP={dcp_size} requires page_tokens multiple of {unit}, got {page_tokens!r}")
            blocks_per_page = page_tokens // unit
        else:
            blocks_per_page = _validate_blocks_per_page(page_tokens)
        rows, heads = int(scratch.query.shape[0]), int(scratch.query.shape[1])
        device = source.device
        if heads not in SUPPORTED_LOCAL_HEADS:
            raise ValueError(
                f"GLM-5.4 MLA requires local head count in {SUPPORTED_LOCAL_HEADS}, got {heads!r}"
            )
        if (
            source.ndim != 2
            or source.shape != (rows, HIDDEN_SIZE)
            or source.dtype != torch.bfloat16
            or scratch.query.device != device
            or scratch.projected_input.shape != (rows, QKV_A_WIDTH)
            or scratch.query_residual.shape != (rows, Q_LORA_RANK)
            or scratch.latent.shape != (rows, KV_LORA_RANK)
            or scratch.k_pe.shape != (rows, QK_ROPE_HEAD_DIM)
            or scratch.absorbed_query.shape != (rows, heads, ABSORBED_HEAD_DIM)
            or scratch.attended.shape != (rows, heads, KV_LORA_RANK)
            or scratch.expanded.shape != (rows, heads, V_HEAD_DIM)
            or scratch.output.shape != (rows, HIDDEN_SIZE)
        ):
            raise ValueError(
                f"GLM-5.4 MLA requires BF16 [{rows}, {HIDDEN_SIZE}] source and matching scratch on {device}"
            )
        if (
            module.hidden_size,
            module.num_heads,
            module.q_lora_rank,
            module.kv_lora_rank,
            module.qk_nope_head_dim,
            module.qk_rope_head_dim,
            module.qk_head_dim,
            module.v_head_dim,
        ) != (
            HIDDEN_SIZE,
            NUM_HEADS,
            Q_LORA_RANK,
            KV_LORA_RANK,
            QK_NOPE_HEAD_DIM,
            QK_ROPE_HEAD_DIM,
            QK_HEAD_DIM,
            V_HEAD_DIM,
        ):
            raise ValueError("GLM-5.4 MLA module geometry does not match canonical GLM-5.4 dimensions")
        _validate_cache_tensor(state.cache, device, "GLM-5.4 main latent cache")
        extra_page_size = 0
        if dual_bank:
            if state.loop is None:
                raise ValueError("dual-bank GLM-5.4 MLA requires state.loop to be allocated")
            extra_page_size = (
                int(state.loop.window_tokens) if state.loop.ring_capacity > 0 else PAGE_RECORDS
            )
            _validate_cache_tensor(
                state.loop.cache,
                device,
                "GLM-5.4 cycle-1 SWA latent cache",
                expected_page_size=extra_page_size,
            )
            if scratch.swa_selected_indices is None or scratch.swa_selected_lengths is None:
                raise ValueError("dual-bank GLM-5.4 MLA requires scratch SWA selection buffers")

        config = getattr(module, "config", None)
        resolved_section = (
            tuple(mrope_section)
            if mrope_section is not None
            else (tuple(config.mrope_section) if config is not None else DEFAULT_MROPE_SECTION)
        )
        resolved_theta = (
            float(rope_theta)
            if rope_theta is not None
            else (float(config.rope_theta) if config is not None else DEFAULT_TEXT_ROPE_THETA)
        )

        self.module = module
        self.state = state
        self.cache = state.cache
        self.extra_cache: torch.Tensor | None = state.loop.cache if dual_bank else None
        self.scratch: MLAScratch | None = scratch
        self.metadata: IndexMetadata | None = metadata
        self.mode = mode
        self.rows = rows
        self.heads = heads
        self.device = device
        self.page_tokens = page_tokens
        self.blocks_per_page = blocks_per_page
        self.dual_bank = bool(dual_bank)
        self.cache_only = bool(cache_only)
        self._extra_page_size = extra_page_size
        self.position_axes = position_axes
        self.mrope_section = resolved_section
        self.rope_theta = resolved_theta
        self._functional = False
        self._max_cache_pages = max_cache_pages
        self.dcp = dcp
        self.dcp_size = dcp_size

        q_a_norm = weights["q_a_layernorm.weight"]
        kv_a_norm = weights["kv_a_layernorm.weight"]
        if not isinstance(q_a_norm, torch.Tensor) or not isinstance(kv_a_norm, torch.Tensor):
            raise TypeError("q_a_layernorm.weight and kv_a_layernorm.weight must be tensors")
        record_numeric_tensor(q_a_norm)
        record_numeric_tensor(kv_a_norm)
        module.q_a_layernorm.weight = torch.nn.Parameter(q_a_norm, requires_grad=False)
        module.kv_a_layernorm.weight = torch.nn.Parameter(kv_a_norm, requires_grad=False)
        self.q_a_layernorm_weight = q_a_norm
        self.kv_a_layernorm_weight = kv_a_norm
        self.q_a_eps = float(module.q_a_layernorm.variance_epsilon)
        self.kv_a_eps = float(module.kv_a_layernorm.variance_epsilon)

        if inv_freq is None:
            self.inv_freq = persistent_copy(
                compute_inv_freq(QK_ROPE_HEAD_DIM, resolved_theta, device=device)
            )
        else:
            if (
                inv_freq.shape != (QK_ROPE_HEAD_DIM // 2,)
                or inv_freq.dtype != torch.float32
                or inv_freq.device != device
                or not inv_freq.is_contiguous()
            ):
                raise ValueError(
                    f"inv_freq must be contiguous float32 ({QK_ROPE_HEAD_DIM // 2},) on {device}"
                )
            self.inv_freq = inv_freq

        pos_tensor = metadata.mrope_positions if position_axes == 3 else metadata.positions
        self.mrope_plan = _declare_mrope_plan(
            session=session,
            name=name,
            device=device,
            position_axes=position_axes,
            mrope_section=resolved_section,
            pos_tensor=pos_tensor,
            inv_freq=self.inv_freq,
            example_q_rot=scratch.k_pe_input if cache_only else scratch.query[:, :, QK_NOPE_HEAD_DIM:],
            example_k_rot=None if cache_only else scratch.k_pe_input,
            example_q_out=scratch.k_pe if cache_only else scratch.absorbed_query[:, :, KV_LORA_RANK:],
            example_k_out=None if cache_only else scratch.k_pe,
        )
        self._mrope_supports_col_offset = _run_mrope_supports_q_out_col_offset()

        self.projections: dict[str, object] = {}
        qkv_a_weight = weights["qkv_a_proj"]
        if _output_width(qkv_a_weight) != QKV_A_WIDTH:
            raise ValueError(f"GLM-5.4 qkv_a_proj requires output width {QKV_A_WIDTH}, got {_output_width(qkv_a_weight)}")
        self.projections["qkv_a_proj"] = prepare_projection(
            source,
            qkv_a_weight,
            scratch.projected_input,
            session=session,
            name=f"{name}.qkv_a_proj",
            workspace=workspace,
            activation_mode=_projection_activation_mode(qkv_a_weight),
            staging=scratch.output,
        )

        writer_cache = state.loop.cache if dual_bank else state.cache
        writer_slots = metadata.swa_token_slots if dual_bank else metadata.token_slots
        self.writer = PreparedGlmNsaLatentCacheWriter(
            scratch.latent,
            scratch.k_pe,
            writer_cache,
            writer_slots,
            session=session,
            name=f"{name}.cache_write",
        )

        self.indexer: PreparedGlm54Indexer | None = None
        self._absorb_key_projection = None
        self._absorb_key_plan = None
        self._absorb_k_norm_weight: torch.Tensor | None = None
        self._absorb_k_norm_bias: torch.Tensor | None = None
        self._absorb_k_norm_eps: float = INDEX_K_NORM_EPS
        self._absorb_index_cache: torch.Tensor | None = None

        if cache_only:
            self.query_absorption = None
            self.value_expansion = None
            self.absorb_weights = None
            self.expand_weights = None
            self.attention = None
            self.swa_slot_builder = None
            if module.indexer is not None and not module.skip_topk:
                if state.index is None:
                    raise ValueError("cache_only GLM-5.4 full-indexer layer requires state.index")
                k_norm_weight = weights["indexer.k_norm.weight"]
                k_norm_bias = weights["indexer.k_norm.bias"]
                if not isinstance(k_norm_weight, torch.Tensor) or not isinstance(k_norm_bias, torch.Tensor):
                    raise TypeError("indexer.k_norm.weight and indexer.k_norm.bias must be tensors")
                record_numeric_tensor(k_norm_weight)
                record_numeric_tensor(k_norm_bias)
                key_buf = (
                    scratch.index.key
                    if scratch.index is not None
                    else torch.zeros((rows, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=device)
                )
                self._absorb_key_projection = prepare_projection(
                    source,
                    weights["indexer.wk"],
                    key_buf,
                    session=session,
                    name=f"{name}.indexer.wk",
                    workspace=workspace,
                    activation_mode="auto",
                )
                self._absorb_k_norm_weight = k_norm_weight
                self._absorb_k_norm_bias = k_norm_bias
                self._absorb_k_norm_eps = float(getattr(module.indexer.k_norm, "eps", INDEX_K_NORM_EPS))
                self._absorb_index_cache = state.index.cache
                section_arg = resolved_section if position_axes == 3 else None
                self._absorb_key_plan = glm_unpooled.plan_write_keys(
                    device,
                    head_dim=INDEX_HEAD_DIM,
                    rope_dim=INDEX_ROPE_DIM,
                    page_size=PAGE_RECORDS,
                    hadamard=True,
                    apply_mrope=True,
                    position_axes=position_axes,
                    mrope_section=section_arg,
                    power_of_two_scale=True,
                    norm_dtype=k_norm_weight.dtype,
                )
                eps_val = self._absorb_k_norm_eps
                inv_freq_ref = self.inv_freq
                declare(
                    session,
                    (
                        self._absorb_key_plan.request(
                            name=f"{name}.indexer.write_keys",
                            prepare_call=lambda plan_state: PreparedCall(
                                run=lambda: plan_state.write_keys(
                                    key_buf,
                                    k_norm_weight,
                                    k_norm_bias,
                                    state.index.cache,
                                    metadata.token_slots,
                                    position_ids=pos_tensor,
                                    inv_freq=inv_freq_ref,
                                    eps=eps_val,
                                )
                            ),
                        ),
                    ),
                )
            return

        q_b_weight = weights["q_b_proj"]
        o_weight = weights["o_proj"]
        if _output_width(q_b_weight) != heads * QK_HEAD_DIM:
            raise ValueError(
                f"GLM-5.4 q_b_proj requires output width {heads * QK_HEAD_DIM}, got {_output_width(q_b_weight)}"
            )
        if _output_width(o_weight) != HIDDEN_SIZE:
            raise ValueError(f"GLM-5.4 o_proj requires output width {HIDDEN_SIZE}, got {_output_width(o_weight)}")
        self.projections["q_b_proj"] = prepare_projection(
            scratch.query_residual,
            q_b_weight,
            scratch.query.view(rows, heads * QK_HEAD_DIM),
            session=session,
            name=f"{name}.q_b_proj",
            workspace=workspace,
            activation_mode=_projection_activation_mode(q_b_weight),
        )
        self.projections["o_proj"] = prepare_projection(
            scratch.expanded.view(rows, heads * V_HEAD_DIM),
            o_weight,
            scratch.output,
            session=session,
            name=f"{name}.o_proj",
            workspace=workspace,
            activation_mode=_projection_activation_mode(o_weight),
        )

        kv_b = weights["kv_b_proj"]
        kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM
        if isinstance(kv_b, torch.Tensor):
            if kv_b.dtype != torch.bfloat16 or kv_b.device != device:
                raise ValueError("GLM-5.4 absorbed kv_b_proj tensor must be BF16 on the MLA device")
            if kv_b.shape == (heads * kv_head_width, KV_LORA_RANK):
                kv_b = kv_b.view(heads, kv_head_width, KV_LORA_RANK)
            elif kv_b.shape != (heads, kv_head_width, KV_LORA_RANK):
                raise ValueError(
                    f"GLM-5.4 kv_b_proj must have shape ({heads}, {kv_head_width}, {KV_LORA_RANK}), "
                    f"got {tuple(kv_b.shape)}"
                )
            self._kv_b_quantized = False
            self.absorb_weights = kv_b[:, :QK_NOPE_HEAD_DIM, :]
            self.expand_weights = kv_b[:, QK_NOPE_HEAD_DIM:, :]
            self.query_absorption = BatchedUnquantizedProjection(
                scratch.query.reshape(-1)[: heads * rows * QK_NOPE_HEAD_DIM].view(heads, rows, QK_NOPE_HEAD_DIM),
                self.absorb_weights,
                scratch.attended.transpose(0, 1),
                major="n",
                session=session,
                name=f"{name}.absorb_query",
            )
            self.value_expansion = BatchedUnquantizedProjection(
                scratch.attended.transpose(0, 1),
                self.expand_weights,
                scratch.expanded.transpose(0, 1),
                major="k",
                session=session,
                name=f"{name}.expand_value",
            )
        else:
            packed = getattr(kv_b, "weight", None)
            values = getattr(packed, "values", None)
            scale_rows = getattr(packed, "scale_rows", None)
            expected_values_shape = (heads * kv_head_width, KV_LORA_RANK)
            expected_scales_shapes = (
                (heads * kv_head_width, KV_LORA_RANK // 32),
                (1, heads * kv_head_width, KV_LORA_RANK // 32),
            )
            if (
                not isinstance(values, torch.Tensor)
                or not isinstance(scale_rows, torch.Tensor)
                or values.dtype != torch.float8_e4m3fn
                or scale_rows.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                or values.device != device
                or scale_rows.device != device
                or tuple(values.shape) != expected_values_shape
                or tuple(scale_rows.shape) not in expected_scales_shapes
            ):
                raise ValueError(
                    "GLM-5.4 absorbed kv_b_proj must be a BF16 tensor or MXFP8LinearWeight "
                    f"matching ({heads * kv_head_width}, {KV_LORA_RANK}) on {device}"
                )
            vals_3d = values.view(heads, kv_head_width, KV_LORA_RANK)
            scales_e8m0 = (
                scale_rows.view(torch.float8_e8m0fnu)
                if scale_rows.dtype == torch.uint8
                else scale_rows
            ).view(heads, kv_head_width, KV_LORA_RANK // 32)
            self._kv_b_quantized = True
            self.absorb_weights = (vals_3d[:, :QK_NOPE_HEAD_DIM, :], scales_e8m0[:, :QK_NOPE_HEAD_DIM, :])
            self.expand_weights = (vals_3d[:, QK_NOPE_HEAD_DIM:, :], scales_e8m0[:, QK_NOPE_HEAD_DIM:, :])
            self.query_absorption = BatchedQuantizedProjection(
                scratch.query.reshape(-1)[: heads * rows * QK_NOPE_HEAD_DIM].view(heads, rows, QK_NOPE_HEAD_DIM),
                self.absorb_weights,
                scratch.absorbed_query[:, :, :KV_LORA_RANK].transpose(0, 1),
                major="n",
                session=session,
                name=f"{name}.absorb_query",
            )
            self.value_expansion = BatchedQuantizedProjection(
                scratch.attended.transpose(0, 1),
                self.expand_weights,
                scratch.expanded.transpose(0, 1),
                major="k",
                session=session,
                name=f"{name}.expand_value",
            )

        if not dual_bank and module.indexer is not None and not module.skip_topk:
            if state.index is None:
                raise ValueError("GLM-5.4 full-indexer MLA layer requires state.index")
            if scratch.index is None:
                raise ValueError("GLM-5.4 full-indexer MLA layer requires scratch.index")
            self.indexer = PreparedGlm54Indexer(
                module.indexer,
                weights,
                source,
                scratch.query_residual,
                scratch.index,
                state.index,
                metadata,
                mode=mode,
                session=session,
                name=f"{name}.indexer",
                workspace=workspace,
                page_tokens=page_tokens,
                position_axes=position_axes,
                mrope_section=resolved_section,
                rope_theta=resolved_theta,
                inv_freq=self.inv_freq,
                dcp=dcp,
            )

        self.attention, self.swa_slot_builder = self._init_attention(
            scratch=scratch,
            state=state,
            metadata=metadata,
            session=session,
            name=name,
            workspace=workspace,
            dual_bank=dual_bank,
            swa_slot_builder=swa_slot_builder,
            max_cache_pages=max_cache_pages,
        )

    def _init_attention(
        self,
        *,
        scratch: MLAScratch,
        state: MLAState,
        metadata: IndexMetadata,
        session,
        name: str,
        workspace,
        dual_bank: bool,
        swa_slot_builder: PreparedSwaSlotBuilder | None,
        max_cache_pages: int | None,
    ) -> tuple[PreparedSparseMLA, PreparedSwaSlotBuilder | None]:
        dcp_decode = self.dcp is not None and self.mode == "decode"
        dcp_prefill = self.dcp is not None and self.mode == "prefill"
        if dcp_prefill:
            max_kv_rows = max(
                int(state.cache.shape[0]),
                int(self.dcp.max_superpages) * self.dcp_size,
            ) * PAGE_RECORDS
        else:
            max_kv_rows = max(state.cache.shape[0], self.blocks_per_page * (max_cache_pages or 0)) * PAGE_RECORDS
        sparse_mode = "decode" if self.mode == "decode" else "extend"
        attn_heads = NUM_HEADS if dcp_decode else self.heads
        attn_q = scratch.dcp_q_all if dcp_decode else scratch.absorbed_query
        attn_out = scratch.dcp_attended_all if dcp_decode else scratch.attended
        attn_lse = scratch.dcp_lse_all if dcp_decode else None
        assert attn_q is not None and attn_out is not None
        if dcp_decode and self.dcp is not None:
            self.dcp.head_exchange.declare_rows(
                self.rows,
                session=session,
                coordinator=self.dcp.coordinator,
                examples=self.dcp.examples,
                natural_log=False,
            )
        if not dual_bank:
            caps = sparse_mla.Caps(
                device=self.device,
                num_q_heads=attn_heads,
                max_q_rows=self.rows,
                max_width=INDEX_TOPK,
                softmax_scale=self.module.scaling,
                max_batch=self.rows,
                max_kv_rows=max_kv_rows,
                kv_dtype=torch.uint8,
                head_dim=ABSORBED_HEAD_DIM,
                v_head_dim=KV_LORA_RANK,
                page_size=PAGE_RECORDS,
                model_type=sparse_mla.ModelType.GLM_NSA,
                cache_record_bytes=LATENT_RECORD_BYTES,
                has_extra_cache=False,
                return_lse=dcp_decode,
                mode=sparse_mode,
            )
            attention = PreparedSparseMLA(
                attn_q,
                state.cache,
                scratch.selected_indices,
                scratch.visible,
                scratch.selected_lengths,
                attn_out,
                caps=caps,
                session=session,
                name=f"{name}.attention",
                workspace=workspace,
                lse=attn_lse,
            )
            return attention, None

        assert state.loop is not None
        assert scratch.swa_selected_indices is not None and scratch.swa_selected_lengths is not None
        window_tokens = int(state.loop.window_tokens)
        extra_page_size = self._extra_page_size
        max_extra_width = window_tokens // self.dcp_size if dcp_decode else window_tokens
        caps = sparse_mla.Caps(
            device=self.device,
            num_q_heads=attn_heads,
            max_q_rows=self.rows,
            max_width=INDEX_TOPK,
            softmax_scale=self.module.scaling,
            max_batch=self.rows,
            max_kv_rows=max_kv_rows,
            kv_dtype=torch.uint8,
            head_dim=ABSORBED_HEAD_DIM,
            v_head_dim=KV_LORA_RANK,
            page_size=PAGE_RECORDS,
            model_type=sparse_mla.ModelType.GLM_NSA,
            cache_record_bytes=LATENT_RECORD_BYTES,
            has_extra_cache=True,
            max_extra_width=max_extra_width,
            extra_page_size=extra_page_size,
            return_lse=dcp_decode,
            mode=sparse_mode,
        )
        attention = PreparedSparseMLA(
            attn_q,
            state.cache,
            scratch.selected_indices,
            scratch.visible,
            scratch.selected_lengths,
            attn_out,
            caps=caps,
            session=session,
            name=f"{name}.attention",
            workspace=workspace,
            lse=attn_lse,
            extra_cache=state.loop.cache,
            extra_selected=scratch.swa_selected_indices,
            extra_selected_lengths=scratch.swa_selected_lengths,
        )
        builder = (
            None
            if (self.dcp is not None and self.mode == "decode")
            else (
                swa_slot_builder
                if swa_slot_builder is not None
                else PreparedSwaSlotBuilder(
                    page_size=extra_page_size if state.loop.ring_capacity > 0 else self.page_tokens,
                    window_size=window_tokens,
                    max_window=int(scratch.swa_selected_indices.shape[1]),
                    ring_capacity=int(state.loop.ring_capacity),
                    device=self.device,
                    positions_dtype=metadata.positions.dtype,
                    requests_dtype=metadata.requests.dtype,
                    extra_selected_indices=scratch.swa_selected_indices,
                    extra_selected_lengths=scratch.swa_selected_lengths,
                )
            )
        )
        return attention, builder

    def prepare_cycle1(
        self,
        *,
        session,
        name: str,
        workspace,
        scratch: MLAScratch | None = None,
        metadata: IndexMetadata | None = None,
        swa_slot_builder: PreparedSwaSlotBuilder | None = None,
        max_cache_pages: int | None = None,
    ) -> PreparedGlm54MLA:
        """Build a dual-bank cycle-1 view sharing all projection, BMM, norm, and MRoPE state.

        Only the cycle-1 SWA cache writer, dual-bank ``PreparedSparseMLA`` plan,
        and optional ``PreparedSwaSlotBuilder`` are declared; physical layer
        weights and linear plans are reused without duplication.
        """
        if self.dual_bank:
            raise RuntimeError("prepare_cycle1 requires a single-bank cycle-0 PreparedGlm54MLA")
        if self.cache_only:
            raise RuntimeError("prepare_cycle1 is not supported for cache_only PreparedGlm54MLA")
        if self._functional:
            raise RuntimeError("prepare_cycle1 must be called before functional()")
        if self.state.loop is None:
            raise ValueError("prepare_cycle1 requires state.loop to be allocated on this layer")

        cycle1_scratch = self.scratch if scratch is None else scratch
        cycle1_metadata = self.metadata if metadata is None else metadata
        if cycle1_scratch is None or cycle1_metadata is None:
            raise ValueError("prepare_cycle1 requires active scratch and metadata")
        if cycle1_scratch.swa_selected_indices is None or cycle1_scratch.swa_selected_lengths is None:
            raise ValueError("prepare_cycle1 requires scratch SWA selection buffers")
        if int(cycle1_scratch.query.shape[0]) != self.rows or int(cycle1_scratch.query.shape[1]) != self.heads:
            raise ValueError("prepare_cycle1 scratch rows and heads must match cycle 0")

        extra_page_size = (
            int(self.state.loop.window_tokens) if self.state.loop.ring_capacity > 0 else PAGE_RECORDS
        )
        _validate_cache_tensor(
            self.state.loop.cache,
            self.device,
            "GLM-5.4 cycle-1 SWA latent cache",
            expected_page_size=extra_page_size,
        )

        view = object.__new__(PreparedGlm54MLA)
        view.module = self.module
        view.state = self.state
        view.cache = self.state.cache
        view.extra_cache = self.state.loop.cache
        view.scratch = cycle1_scratch
        view.metadata = cycle1_metadata
        view.mode = self.mode
        view.rows = self.rows
        view.heads = self.heads
        view.device = self.device
        view.page_tokens = self.page_tokens
        view.blocks_per_page = self.blocks_per_page
        view.dual_bank = True
        view.cache_only = False
        view._extra_page_size = extra_page_size
        view.position_axes = self.position_axes
        view.mrope_section = self.mrope_section
        view.rope_theta = self.rope_theta
        view._functional = False
        view._max_cache_pages = self._max_cache_pages if max_cache_pages is None else max_cache_pages
        view.dcp = self.dcp
        view.dcp_size = self.dcp_size

        view.q_a_layernorm_weight = self.q_a_layernorm_weight
        view.kv_a_layernorm_weight = self.kv_a_layernorm_weight
        view.q_a_eps = self.q_a_eps
        view.kv_a_eps = self.kv_a_eps
        view.inv_freq = self.inv_freq
        view.mrope_plan = self.mrope_plan
        view._mrope_supports_col_offset = self._mrope_supports_col_offset
        view.projections = self.projections
        view._kv_b_quantized = self._kv_b_quantized
        view.absorb_weights = self.absorb_weights
        view.expand_weights = self.expand_weights
        view.query_absorption = self.query_absorption
        view.value_expansion = self.value_expansion
        view.indexer = None
        view._absorb_key_projection = None
        view._absorb_key_plan = None
        view._absorb_k_norm_weight = None
        view._absorb_k_norm_bias = None
        view._absorb_k_norm_eps = INDEX_K_NORM_EPS
        view._absorb_index_cache = None

        view.writer = PreparedGlmNsaLatentCacheWriter(
            cycle1_scratch.latent,
            cycle1_scratch.k_pe,
            self.state.loop.cache,
            cycle1_metadata.swa_token_slots,
            session=session,
            name=f"{name}.cache_write",
        )
        view.attention, view.swa_slot_builder = view._init_attention(
            scratch=cycle1_scratch,
            state=self.state,
            metadata=cycle1_metadata,
            session=session,
            name=name,
            workspace=workspace,
            dual_bank=True,
            swa_slot_builder=swa_slot_builder,
            max_cache_pages=view._max_cache_pages,
        )
        return view

    def _position_ids(self, metadata: IndexMetadata) -> torch.Tensor:
        return metadata.mrope_positions if self.position_axes == 3 else metadata.positions

    def rebind_cache(self, cache: torch.Tensor) -> None:
        """Bind replacement main-bank latent storage before CUDA graph capture."""
        _validate_cache_tensor(cache, self.device, "replacement main latent cache")
        self.cache = cache
        if not self.dual_bank:
            self.writer.rebind_cache(cache)
        if self.attention is not None:
            self.attention.rebind_cache(cache)

    def rebind_extra_cache(self, extra_cache: torch.Tensor) -> None:
        """Bind replacement cycle-1 SWA latent storage before CUDA graph capture."""
        if not self.dual_bank:
            raise ValueError("rebind_extra_cache requires dual-bank GLM-5.4 MLA")
        _validate_cache_tensor(
            extra_cache,
            self.device,
            "replacement cycle-1 SWA latent cache",
            expected_page_size=self._extra_page_size,
        )
        self.extra_cache = extra_cache
        self.writer.rebind_cache(extra_cache)
        if self.attention is not None:
            self.attention.rebind_extra_cache(extra_cache)

    def rebind_pages(self) -> None:
        """Rebind cache writers, indexer, and sparse attention to ``self.state`` after pool resize."""
        self.rebind_cache(self.state.cache)
        if self.dual_bank:
            if self.state.loop is None:
                raise ValueError("dual-bank GLM-5.4 MLA state is missing loop SWA storage")
            self.rebind_extra_cache(self.state.loop.cache)
        if self.indexer is not None:
            self.indexer.rebind_pages()
        if self._absorb_key_plan is not None and self.state.index is not None:
            self._absorb_index_cache = self.state.index.cache

    def functional(self, *, session) -> PreparedGlm54MLA:
        """Release declaration scratch so forward invocations allocate intermediates locally."""
        if self._functional:
            return self
        for projection in self.projections.values():
            projection.functional(session=session)
        if self.query_absorption is not None:
            self.query_absorption.functional(session=session)
        if self.value_expansion is not None:
            self.value_expansion.functional(session=session)
        self.writer.functional(session=session)
        if self.indexer is not None:
            self.indexer.functional(session=session)
        if self._absorb_key_projection is not None:
            self._absorb_key_projection.functional(session=session)
        if self.attention is not None:
            self.attention.functional(session=session)
        if self.swa_slot_builder is not None:
            self.swa_slot_builder.functional()
        self.scratch = None
        self.metadata = None
        self._functional = True
        return self

    def absorb(self, source: torch.Tensor, metadata: IndexMetadata) -> None:
        """Write latent KV records (with MRoPE) and optional unpooled index keys without attention."""
        rows = int(source.shape[0])
        pos_ids = self._position_ids(metadata)
        slots = metadata.swa_token_slots if self.dual_bank else metadata.token_slots

        if self._functional:
            projected = self.projections["qkv_a_proj"](source)
            latent = torch.empty((rows, KV_LORA_RANK), dtype=torch.bfloat16, device=source.device)
            rms_norm(
                projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
                self.kv_a_layernorm_weight,
                latent,
                self.kv_a_eps,
                round_before_weight=True,
            )
            k_pe = torch.zeros((rows, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=source.device)
            run_mrope(
                self.mrope_plan,
                projected[:, Q_LORA_RANK + KV_LORA_RANK :],
                None,
                pos_ids,
                self.inv_freq,
                q_out=k_pe,
            )
            self.writer(latent, k_pe, slots)
            if self.indexer is not None:
                self.indexer.write_keys(source, metadata)
            elif self._absorb_key_projection is not None and self._absorb_key_plan is not None:
                k_proj = self._absorb_key_projection(source)
                glm_unpooled.write_unpooled_keys(
                    k_proj,
                    self._absorb_k_norm_weight,
                    self._absorb_k_norm_bias,
                    self._absorb_index_cache,
                    metadata.token_slots,
                    position_ids=pos_ids,
                    inv_freq=self.inv_freq,
                    eps=self._absorb_k_norm_eps,
                    plan=self._absorb_key_plan,
                )
            return

        s = self.scratch
        if s is None:
            raise RuntimeError("bound PreparedGlm54MLA requires active MLAScratch")
        projected = self.projections["qkv_a_proj"](source)
        if projected is not s.projected_input:
            s.projected_input.copy_(projected)
        rms_norm(
            s.latent_input,
            self.kv_a_layernorm_weight,
            s.latent,
            self.kv_a_eps,
            round_before_weight=True,
        )
        s.k_pe.zero_()
        run_mrope(
            self.mrope_plan,
            s.k_pe_input,
            None,
            pos_ids,
            self.inv_freq,
            q_out=s.k_pe,
        )
        self.writer(s.latent, s.k_pe, slots)
        if self.indexer is not None:
            self.indexer.write_keys(source, metadata)
        elif self._absorb_key_projection is not None and self._absorb_key_plan is not None:
            k_proj = self._absorb_key_projection(source)
            glm_unpooled.write_unpooled_keys(
                k_proj,
                self._absorb_k_norm_weight,
                self._absorb_k_norm_bias,
                self._absorb_index_cache,
                metadata.token_slots,
                position_ids=pos_ids,
                inv_freq=self.inv_freq,
                eps=self._absorb_k_norm_eps,
                plan=self._absorb_key_plan,
            )

    def __call__(
        self,
        source: torch.Tensor,
        metadata: IndexMetadata,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        prev_selected_lengths: torch.Tensor | None = None,
        swa_selected_indices: torch.Tensor | None = None,
        swa_selected_lengths: torch.Tensor | None = None,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_cache: torch.Tensor | None = None,
        extra_slots: torch.Tensor | None = None,
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
        return_global_topk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(
            source,
            metadata,
            prev_topk_indices=prev_topk_indices,
            prev_selected_lengths=prev_selected_lengths,
            swa_selected_indices=swa_selected_indices,
            swa_selected_lengths=swa_selected_lengths,
            reuse_topk=reuse_topk,
            extra_cache=extra_cache,
            extra_slots=extra_slots,
            linear_latent_cache=linear_latent_cache,
            linear_index_cache=linear_index_cache,
            return_global_topk=return_global_topk,
        )

    def forward(
        self,
        source: torch.Tensor,
        metadata: IndexMetadata,
        *,
        prev_topk_indices: torch.Tensor | None = None,
        prev_selected_lengths: torch.Tensor | None = None,
        swa_selected_indices: torch.Tensor | None = None,
        swa_selected_lengths: torch.Tensor | None = None,
        reuse_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
        extra_cache: torch.Tensor | None = None,
        extra_slots: torch.Tensor | None = None,
        linear_latent_cache: torch.Tensor | None = None,
        linear_index_cache: torch.Tensor | None = None,
        return_global_topk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cache_only:
            raise RuntimeError("cache_only PreparedGlm54MLA only supports absorb()")
        if not self._functional and self.dcp is not None:
            raise RuntimeError(
                "DCP PreparedGlm54MLA requires functional() execution; bound forward() is unsupported"
            )
        if not self._functional and (linear_latent_cache is not None or linear_index_cache is not None):
            raise ValueError(
                "linear_latent_cache and linear_index_cache overrides require functional() execution"
            )
        if self.dcp is not None and self.mode == "prefill":
            if linear_latent_cache is None or (
                self.indexer is not None and linear_index_cache is None
            ):
                raise ValueError(
                    "DCP prefill PreparedGlm54MLA requires reconstructed linear_latent_cache "
                    "(and linear_index_cache when indexed)"
                )
        if not self.dual_bank and (extra_cache is not None or extra_slots is not None):
            raise ValueError("extra_cache and extra_slots require dual-bank GLM-5.4 MLA")
        if (swa_selected_indices is None) != (swa_selected_lengths is None):
            raise ValueError("swa_selected_indices and swa_selected_lengths must both be provided or both be None")
        if reuse_topk is not None:
            if prev_topk_indices is not None or prev_selected_lengths is not None:
                raise ValueError("pass either reuse_topk or prev_topk_indices/prev_selected_lengths, not both")
            prev_topk_indices, prev_selected_lengths = reuse_topk
        if (prev_topk_indices is None) != (prev_selected_lengths is None):
            raise ValueError("prev_topk_indices and prev_selected_lengths must both be provided or both be None")

        rows = int(source.shape[0])
        device = source.device
        pos_ids = self._position_ids(metadata)

        if self._functional:
            projected = self.projections["qkv_a_proj"](source)
            query_residual = torch.empty((rows, Q_LORA_RANK), dtype=torch.bfloat16, device=device)
            rms_norm(
                projected[:, :Q_LORA_RANK],
                self.q_a_layernorm_weight,
                query_residual,
                self.q_a_eps,
                round_before_weight=True,
            )
            latent = torch.empty((rows, KV_LORA_RANK), dtype=torch.bfloat16, device=device)
            rms_norm(
                projected[:, Q_LORA_RANK : Q_LORA_RANK + KV_LORA_RANK],
                self.kv_a_layernorm_weight,
                latent,
                self.kv_a_eps,
                round_before_weight=True,
            )
            query = self.projections["q_b_proj"](query_residual).view(rows, self.heads, QK_HEAD_DIM)
            k_pe = torch.zeros((rows, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device)
            if self._mrope_supports_col_offset:
                # Write absorbed Q-NoPE and rotated Q-RoPE directly into one contiguous
                # [rows, heads, 576] buffer to avoid a separate torch.cat materialization.
                absorbed_query = torch.empty(
                    (rows, self.heads, ABSORBED_HEAD_DIM), dtype=torch.bfloat16, device=device
                )
                if self._kv_b_quantized:
                    self.query_absorption(
                        query[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous(),
                        output=absorbed_query[:, :, :KV_LORA_RANK].transpose(0, 1),
                    )
                    absorbed_query[:, :, KV_LORA_RANK:].zero_()
                else:
                    _bmm_into_absorbed(
                        query[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous(),
                        self.query_absorption.weight,
                        absorbed_query,
                    )
                run_mrope(
                    self.mrope_plan,
                    query[:, :, QK_NOPE_HEAD_DIM:],
                    projected[:, Q_LORA_RANK + KV_LORA_RANK :],
                    pos_ids,
                    self.inv_freq,
                    q_out=absorbed_query,
                    k_out=k_pe,
                    q_out_col_offset=KV_LORA_RANK,
                )
            else:
                q_absorbed_nope = self.query_absorption(
                    query[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous()
                ).transpose(0, 1)
                q_rope = torch.zeros(
                    (rows, self.heads, QK_ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device
                )
                run_mrope(
                    self.mrope_plan,
                    query[:, :, QK_NOPE_HEAD_DIM:],
                    projected[:, Q_LORA_RANK + KV_LORA_RANK :],
                    pos_ids,
                    self.inv_freq,
                    q_out=q_rope,
                    k_out=k_pe,
                )
                absorbed_query = torch.cat((q_absorbed_nope, q_rope), dim=-1)

            resolved_extra_cache = self.extra_cache if extra_cache is None else extra_cache
            if self.dual_bank:
                slots = metadata.swa_token_slots if extra_slots is None else extra_slots
                self.writer(latent, k_pe, slots, cache=resolved_extra_cache)
            else:
                self.writer(latent, k_pe, metadata.token_slots)
                if linear_latent_cache is not None:
                    linear_slots = torch.where(metadata.positions >= 0, metadata.positions, -1)
                    self.writer(latent, k_pe, linear_slots, cache=linear_latent_cache)

            dcp_decode = self.dcp is not None and self.mode == "decode"
            if dcp_decode:
                from .dcp import build_dcp_swa_indices, compute_dcp_local_visible

                visible = compute_dcp_local_visible(
                    metadata.positions,
                    dcp_rank=self.dcp.rank_tensor,
                    dcp_size=self.dcp_size,
                )
                if self.dual_bank:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError("dual-bank GLM-5.4 MLA requires cycle-0 (prev_topk_indices, prev_selected_lengths)")
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    return_topk_indices, return_selected_lengths = topk_indices, selected_lengths
                    if swa_selected_indices is None:
                        assert self.state.loop is not None
                        swa_indices, swa_lengths = build_dcp_swa_indices(
                            metadata.positions,
                            metadata.requests,
                            metadata.state_slots,
                            dcp_rank=self.dcp.rank_tensor,
                            dcp_size=self.dcp_size,
                            window_size=int(self.state.loop.window_tokens),
                            ring_capacity=int(self.state.loop.ring_capacity),
                        )
                    else:
                        swa_indices, swa_lengths = swa_selected_indices, swa_selected_lengths
                elif reuse_topk is not None:
                    from .dcp import dcp_filter_global_topk_op

                    global_topk, global_lengths = reuse_topk
                    out_phys = torch.empty(
                        (rows, int(global_topk.shape[1])), dtype=torch.int32, device=device
                    )
                    out_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
                    dcp_filter_global_topk_op(
                        global_topk,
                        metadata.positions,
                        metadata.requests,
                        metadata.block_table,
                        self.dcp.rank_tensor,
                        out_phys,
                        out_lengths,
                        self.dcp_size,
                    )
                    topk_indices, selected_lengths = out_phys, out_lengths
                    return_topk_indices, return_selected_lengths = global_topk, global_lengths
                    swa_indices = swa_lengths = None
                elif self.indexer is not None:
                    local_ids, local_scores = self.indexer.score_local_dcp(
                        source, query_residual, metadata, dcp_visible=visible
                    )
                    if return_global_topk:
                        (
                            topk_indices,
                            selected_lengths,
                            return_topk_indices,
                            return_selected_lengths,
                        ) = self.indexer.merge_dcp(
                            local_ids, local_scores, metadata, return_global=True
                        )
                    else:
                        topk_indices, selected_lengths = self.indexer.merge_dcp(
                            local_ids, local_scores, metadata
                        )
                        return_topk_indices, return_selected_lengths = topk_indices, selected_lengths
                    swa_indices = swa_lengths = None
                else:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError(
                            "shared-indexer GLM-5.4 MLA requires (prev_topk_indices, prev_selected_lengths)"
                        )
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    return_topk_indices, return_selected_lengths = topk_indices, selected_lengths
                    swa_indices = swa_lengths = None

                assert self.attention is not None and self.value_expansion is not None
                q_all = self.dcp.head_exchange.q_ag(
                    absorbed_query, dependencies=(topk_indices, selected_lengths)
                )
                p_out, p_lse = self.attention(
                    q_all,
                    topk_indices,
                    visible,
                    selected_lengths,
                    cache=self.cache,
                    extra_cache=resolved_extra_cache if self.dual_bank else None,
                    extra_selected=swa_indices if self.dual_bank else None,
                    extra_selected_lengths=swa_lengths if self.dual_bank else None,
                )
                attended = self.dcp.head_exchange.lse_reduce_scatter(
                    p_out, p_lse, natural_log=False
                )
                expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)
                topk_indices, selected_lengths = return_topk_indices, return_selected_lengths
            else:
                if self.dual_bank:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError("dual-bank GLM-5.4 MLA requires cycle-0 (prev_topk_indices, prev_selected_lengths)")
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    if swa_selected_indices is None:
                        assert self.swa_slot_builder is not None
                        swa_indices, swa_lengths = self.swa_slot_builder(
                            metadata.positions,
                            metadata.requests,
                            metadata.swa_block_table,
                        )
                    else:
                        swa_indices, swa_lengths = swa_selected_indices, swa_selected_lengths
                elif self.indexer is not None and reuse_topk is None:
                    topk_indices, selected_lengths = self.indexer(
                        source,
                        query_residual,
                        metadata,
                        linear_index_cache=linear_index_cache,
                        linear_page_table=(
                            None if self.dcp is None else self.dcp.identity_page_table
                        ),
                    )
                    swa_indices = swa_lengths = None
                else:
                    if prev_topk_indices is None or prev_selected_lengths is None:
                        raise ValueError(
                            "shared-indexer GLM-5.4 MLA requires (prev_topk_indices, prev_selected_lengths)"
                        )
                    topk_indices, selected_lengths = prev_topk_indices, prev_selected_lengths
                    swa_indices = swa_lengths = None

                visible = (metadata.positions + 1).clamp_min(0).to(torch.int32)
                resolved_main_cache = self.cache if linear_latent_cache is None else linear_latent_cache
                assert self.attention is not None and self.value_expansion is not None
                if self.attention.output is None and not self.attention.return_lse:
                    expand_target = self.value_expansion if self._kv_b_quantized else self.value_expansion.weight
                    if self.dual_bank:
                        expanded = self.attention.attend_and_expand(
                            absorbed_query,
                            topk_indices,
                            visible,
                            selected_lengths,
                            expand_target,
                            cache=resolved_main_cache,
                            extra_cache=resolved_extra_cache,
                            extra_selected=swa_indices,
                            extra_selected_lengths=swa_lengths,
                        )
                    else:
                        expanded = self.attention.attend_and_expand(
                            absorbed_query,
                            topk_indices,
                            visible,
                            selected_lengths,
                            expand_target,
                            cache=resolved_main_cache,
                        )
                else:
                    if self.dual_bank:
                        attended = self.attention(
                            absorbed_query,
                            topk_indices,
                            visible,
                            selected_lengths,
                            cache=resolved_main_cache,
                            extra_cache=resolved_extra_cache,
                            extra_selected=swa_indices,
                            extra_selected_lengths=swa_lengths,
                        )
                    else:
                        attended = self.attention(
                            absorbed_query,
                            topk_indices,
                            visible,
                            selected_lengths,
                            cache=resolved_main_cache,
                        )
                    expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)

            output = self.projections["o_proj"](expanded.reshape(rows, self.heads * V_HEAD_DIM))
            return output, topk_indices, selected_lengths

        # Bound (non-functional) execution writes into caller-owned MLAScratch.
        if extra_cache is not None:
            raise ValueError("bound PreparedGlm54MLA does not support per-call extra_cache override; call functional()")
        if linear_latent_cache is not None or linear_index_cache is not None:
            raise ValueError(
                "bound PreparedGlm54MLA does not support per-call linear_latent_cache/linear_index_cache overrides; "
                "call functional()"
            )
        s = self.scratch
        if s is None:
            raise RuntimeError("bound PreparedGlm54MLA requires active MLAScratch")
        projected = self.projections["qkv_a_proj"](source)
        if projected is not s.projected_input:
            s.projected_input.copy_(projected)
        rms_norm(
            s.query_input,
            self.q_a_layernorm_weight,
            s.query_residual,
            self.q_a_eps,
            round_before_weight=True,
        )
        rms_norm(
            s.latent_input,
            self.kv_a_layernorm_weight,
            s.latent,
            self.kv_a_eps,
            round_before_weight=True,
        )
        q_flat = self.projections["q_b_proj"](s.query_residual)
        if q_flat.data_ptr() != s.query.data_ptr():
            s.query.view(rows, -1).copy_(q_flat)
        if self._kv_b_quantized:
            self.query_absorption(
                s.query[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous(),
                output=s.absorbed_query[:, :, :KV_LORA_RANK].transpose(0, 1),
            )
            s.absorbed_query[:, :, KV_LORA_RANK:].zero_()
        else:
            q_abs_nope = self.query_absorption(
                s.query[:, :, :QK_NOPE_HEAD_DIM].transpose(0, 1).contiguous()
            ).transpose(0, 1)
            s.absorbed_query[:, :, :KV_LORA_RANK].copy_(q_abs_nope)
            s.absorbed_query[:, :, KV_LORA_RANK:].zero_()
        s.k_pe.zero_()
        run_mrope(
            self.mrope_plan,
            s.query[:, :, QK_NOPE_HEAD_DIM:],
            s.k_pe_input,
            pos_ids,
            self.inv_freq,
            q_out=s.absorbed_query[:, :, KV_LORA_RANK:],
            k_out=s.k_pe,
        )

        if self.dual_bank:
            slots = metadata.swa_token_slots if extra_slots is None else extra_slots
        else:
            slots = metadata.token_slots
        self.writer(s.latent, s.k_pe, slots)

        if self.dual_bank:
            if prev_topk_indices is None or prev_selected_lengths is None:
                raise ValueError("dual-bank GLM-5.4 MLA requires cycle-0 (prev_topk_indices, prev_selected_lengths)")
            if prev_topk_indices is not s.selected_indices:
                s.selected_indices.copy_(prev_topk_indices)
            if prev_selected_lengths is not s.selected_lengths:
                s.selected_lengths.copy_(prev_selected_lengths)
            topk_indices, selected_lengths = s.selected_indices, s.selected_lengths
            if swa_selected_indices is None:
                assert self.swa_slot_builder is not None
                self.swa_slot_builder(
                    metadata.positions,
                    metadata.requests,
                    metadata.swa_block_table,
                    extra_selected_indices=s.swa_selected_indices,
                    extra_selected_lengths=s.swa_selected_lengths,
                )
            else:
                assert s.swa_selected_indices is not None and s.swa_selected_lengths is not None
                if swa_selected_indices is not s.swa_selected_indices:
                    s.swa_selected_indices.copy_(swa_selected_indices)
                if swa_selected_lengths is not s.swa_selected_lengths:
                    s.swa_selected_lengths.copy_(swa_selected_lengths)
        elif self.indexer is not None and reuse_topk is None:
            topk_indices, selected_lengths = self.indexer(source, s.query_residual, metadata, s.index)
            if topk_indices is not s.selected_indices:
                s.selected_indices.copy_(topk_indices)
            if selected_lengths is not s.selected_lengths:
                s.selected_lengths.copy_(selected_lengths)
        else:
            if prev_topk_indices is None or prev_selected_lengths is None:
                raise ValueError("shared-indexer GLM-5.4 MLA requires (prev_topk_indices, prev_selected_lengths)")
            if prev_topk_indices is not s.selected_indices:
                s.selected_indices.copy_(prev_topk_indices)
            if prev_selected_lengths is not s.selected_lengths:
                s.selected_lengths.copy_(prev_selected_lengths)
            topk_indices, selected_lengths = s.selected_indices, s.selected_lengths

        s.visible.copy_((metadata.positions + 1).clamp_min(0).to(torch.int32))
        assert self.attention is not None and self.value_expansion is not None
        attended = self.attention()
        expanded = self.value_expansion(attended.transpose(0, 1)).transpose(0, 1)
        if expanded is not s.expanded:
            s.expanded.copy_(expanded)
        output = self.projections["o_proj"](s.expanded.view(rows, self.heads * V_HEAD_DIM))
        return output, topk_indices, selected_lengths


__all__ = [
    "ABSORBED_HEAD_DIM",
    "HIDDEN_SIZE",
    "KV_LORA_RANK",
    "NUM_HEADS",
    "QK_HEAD_DIM",
    "QK_NOPE_HEAD_DIM",
    "QK_ROPE_HEAD_DIM",
    "QKV_A_WIDTH",
    "Q_LORA_RANK",
    "SUPPORTED_LOCAL_HEADS",
    "V_HEAD_DIM",
    "MLAScratch",
    "PreparedGlm54MLA",
]
