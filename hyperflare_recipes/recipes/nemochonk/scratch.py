# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unified single-allocation scratch arena for NemoChonk SM103 preparation and serving.

Carves all mutually exclusive prefill, vision, decode, and speculative scratch
tensors from one 256-byte-aligned CUDA ``uint8`` buffer while preserving strict
disjointness between concurrently active buffers (wide-residual ping-pong
streams, pre-mixer shortcut inputs, decode/speculative side-stream MoE overlap,
and round-persistent speculative draft probabilities).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from hyperflare_recipes.components.pixtral_vision_sm103 import (
    PixtralVisionConfig,
    PixtralVisionScratch,
    _PixtralStagingBuffers,
)
from hyperflare_recipes.components.sm103_mxfp4_csf_moe_kernel import InlineCsfMoeScratch
from hyperflare_recipes.components.sparse_mqa_sm103 import (
    Sm103NemochonkIndexer,
    mqa_splits_for,
)
from hyperflare_recipes.components.wide_residual import swizzled_mxfp8_scale_shape

from .config import ModelConfig, VISION_PATCH_CAPACITIES
from .decoder import DecoderScratch
from .mtp import MtpScratch

_ARENA_ALIGN = 256


def _align_up(offset: int, align: int = _ARENA_ALIGN) -> int:
    return (offset + align - 1) & ~(align - 1)


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


class ByteArena:
    """Two-pass 256-byte-aligned bump/mark/reset allocator over a flat ``uint8`` tensor."""

    def __init__(self, backing: torch.Tensor | None = None, offset: int = 0) -> None:
        if backing is not None:
            if backing.dtype != torch.uint8 or backing.ndim != 1 or not backing.is_contiguous():
                raise ValueError("ByteArena backing must be a contiguous 1-D uint8 tensor")
        self._backing = backing
        self._offset = _align_up(offset)
        self._high_water = self._offset

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def high_water(self) -> int:
        return self._high_water

    def mark(self) -> int:
        return self._offset

    def reset(self, mark: int) -> None:
        self._offset = _align_up(mark)

    def alloc_bytes(self, nbytes: int) -> torch.Tensor:
        start = _align_up(self._offset)
        size = max(int(nbytes), 0)
        end = _align_up(start + size)
        self._offset = end
        if end > self._high_water:
            self._high_water = end
        if self._backing is None:
            return torch.empty((size,), dtype=torch.uint8, device="meta")
        if start + size > self._backing.numel():
            raise ValueError(
                f"ByteArena overflow: need {start + size} bytes, backing has {self._backing.numel()}"
            )
        return self._backing[start : start + size]

    def alloc(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        elem_size = torch.empty((), dtype=dtype).element_size()
        nbytes = _numel(shape) * elem_size
        raw = self.alloc_bytes(nbytes)
        if self._backing is None:
            return torch.empty(shape, dtype=dtype, device="meta")
        return raw.view(dtype).view(shape)


def _gdp_prefill_workspace_bytes(rows: int, gdp_n_v_heads: int) -> int:
    """Upper-bound cuDNN Frost GDP prefill workspace bytes for ``rows`` tokens."""
    # Measured on GB300 SM103: H_v=40 uses 456 MiB at T=8192, 236 MiB at T=4096, 126 MiB at T=2048.
    # Scaling linearly at 60 KiB/row*(H_v/40) + 32 MiB covers both Nano (H_v=24) and Flash (H_v=40)
    # with comfortable headroom while staying inside the shared prefill arena.
    per_row = int(60 * 1024 * gdp_n_v_heads / 40)
    return _align_up(max(64 * 1024 * 1024, rows * per_row + 32 * 1024 * 1024))


def _max_idx_heads_pad(config: ModelConfig, rows: int, batch_size: int, context: int) -> int:
    heads = [config.dsa_n_heads]
    if config.mtp_dsa_n_heads:
        heads.append(config.mtp_dsa_n_heads)
    pad = 8
    for h in heads:
        for test_n in (1, rows):
            _, h_pad = Sm103NemochonkIndexer.tile_rows_for(batch_size, test_n, h, context)
            pad = max(pad, h_pad)
    return pad


@dataclass
class NemoChonkScratchArena:
    """Single physical CUDA scratch allocation shared across all NemoChonk execution modes."""

    backing: torch.Tensor
    config: ModelConfig
    context: int
    prefill_chunk_size: int
    max_spec_batch: int
    max_spec_width: int
    max_spec_rows: int
    # Shared prefill views
    prefill_scratch: DecoderScratch
    prefill_mtp_scratch: MtpScratch | None
    prefill_embeddings: torch.Tensor
    prefill_sample_hidden: torch.Tensor
    prefill_sample_logits: torch.Tensor
    # Shared vision views (when multimodal enabled)
    vision_scratch: PixtralVisionScratch | None
    vision_staging: _PixtralStagingBuffers | None
    # Shared decode / speculative views (with disjoint main vs side stream for stream_overlap)
    decode_gemm_workspace: torch.Tensor
    decode_side_gemm_workspace: torch.Tensor
    decode_idx_logits: torch.Tensor
    decode_moe_scratch: InlineCsfMoeScratch | None
    # Speculative round-persistent views (live across draft -> target -> verify)
    spec_probabilities: torch.Tensor | None
    spec_target_emb: torch.Tensor
    spec_draft_emb: torch.Tensor
    spec_abs_hidden: torch.Tensor
    spec_previous: torch.Tensor
    spec_final_hidden: torch.Tensor
    spec_draft_h_out: torch.Tensor
    # Compact per-layer GDP verify tuples (live across target_decoder -> verify -> gdp_advance)
    spec_gdp_verify_raw_qkv: torch.Tensor | None
    spec_gdp_verify_decay: torch.Tensor | None
    spec_gdp_verify_beta: torch.Tensor | None
    # Post-decoder logits + sampling workspace region (offset in backing, safe to reuse per shape)
    spec_post_offset: int
    # Internal decode scratch base (used by decode_scratch() / decode_mtp_scratch())
    _decode_main_offset: int
    _decode_side_offset: int
    _mqa_partial_pool: torch.Tensor
    _mqa_partial_lse_pool: torch.Tensor
    _decode_max_idx_heads_pad: int
    _prefill_sf_offset: int
    _prefill_sf_limit: int

    @property
    def nbytes(self) -> int:
        return int(self.backing.numel())

    @classmethod
    def allocate(
        cls,
        config: ModelConfig,
        *,
        device: torch.device,
        context: int,
        prefill_chunk_size: int,
        max_active: int,
        max_spec_width: int,
        max_spec_rows: int,
        mtp: bool,
        use_inline_csf: bool,
        use_fused_finalize: bool,
        vision_config: PixtralVisionConfig | None = None,
        vision_staged: bool = False,
        sampling_workspace_bytes: int = 0,
    ) -> NemoChonkScratchArena:
        """Allocate one 256-byte-aligned CUDA buffer sized for all NemoChonk graph families."""
        from flashinfer.gemm import gemm_base

        def _build(arena: ByteArena):
            dim = config.dim
            inter = config.expert_hidden_dim
            latent = config.expert_latent_dim
            conv_dim = config.conv_dim
            gate_dim = config.gdp_n_v_heads * config.gdp_v_head_dim
            q_dim = config.n_heads * config.head_dim
            mxfp8 = config.has_mxfp8_dense
            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16
            ws_bytes = int(gemm_base.DEFAULT_WORKSPACE_SIZE)

            # ================================================================
            # MODE A: Prefill (rows = prefill_chunk_size, sequential MoE)
            # ================================================================
            arena.reset(0)
            p_rows = prefill_chunk_size

            # Region P: live across blocks (streams_a/b, shortcut_in, prefill_embeddings, gemm ws)
            streams_a = arena.alloc((p_rows, 3 * dim), torch.bfloat16)
            streams_b = arena.alloc((p_rows, 3 * dim), torch.bfloat16)
            mtp_end_check = arena.mark()
            shortcut_in = arena.alloc((p_rows, dim), torch.bfloat16)
            prefill_embeddings = arena.alloc((p_rows, dim), torch.bfloat16)
            p_gemm_ws = arena.alloc_bytes(ws_bytes)
            p_side_gemm_ws = arena.alloc_bytes(ws_bytes)

            # MTP prefill absorb runs AFTER trunk finishes: streams_a + streams_b are dead,
            # while shortcut_in (aliased as final_hidden) and prefill_embeddings stay intact.
            prefill_mtp_scratch: MtpScratch | None = None
            if mtp:
                mtp_arena = ByteArena(arena._backing, offset=0)
                concat_eh = mtp_arena.alloc((p_rows, 2 * dim), torch.bfloat16)
                mtp_x = mtp_arena.alloc((p_rows, dim), torch.bfloat16)
                mtp_h_out = mtp_arena.alloc((p_rows, dim), torch.bfloat16)
                assert mtp_arena.offset <= mtp_end_check, (
                    f"MtpScratch ({mtp_arena.offset} B) exceeds streams_a+streams_b ({mtp_end_check} B)"
                )
                prefill_mtp_scratch = MtpScratch(concat_eh=concat_eh, x=mtp_x, h_out=mtp_h_out)

            # Region U_base: cross-block / block-level buffers that never overlap each other.
            # mix_in aliases ffn_in; mix_out aliases shared_out; routed_out is disjoint from both
            # and from shortcut_in; final_hidden aliases shortcut_in (last block post_step only).
            mix_in = arena.alloc((p_rows, dim), torch.bfloat16)
            mix_in_q = arena.alloc((p_rows, dim), torch.float8_e4m3fn) if mxfp8 else None
            mix_in_sf = (
                arena.alloc(swizzled_mxfp8_scale_shape(p_rows, dim), torch.uint8)
                if mxfp8
                else None
            )
            mix_out = arena.alloc((p_rows, dim), torch.bfloat16)
            routed_out = arena.alloc((p_rows, dim), torch.bfloat16)
            # Reserve a tiny sub-region for smaller prefill buckets' swizzled MXFP8 scale tensors
            # so _slice_prefill_scratch allocates zero extra HBM.
            prefill_sf_offset = arena.mark()
            if mxfp8:
                arena.alloc_bytes(
                    _align_up(_numel(swizzled_mxfp8_scale_shape(p_rows, dim)))
                    + _align_up(_numel(swizzled_mxfp8_scale_shape(p_rows, dim)))
                    + _align_up(_numel(swizzled_mxfp8_scale_shape(p_rows, q_dim)))
                    + _align_up(_numel(swizzled_mxfp8_scale_shape(p_rows, inter)))
                    + _align_up(_numel(swizzled_mxfp8_scale_shape(p_rows, config.hidden_dim)))
                    + _align_up(_numel(swizzled_mxfp8_scale_shape(p_rows, gate_dim)))
                )
            prefill_sf_limit = arena.mark()

            sub_mark = arena.mark()

            # Sub-phase U1: GDP mixer (in_proj + prep q/k/v/beta/log_decay + cuDNN ws + outputs)
            gdp_in_proj = arena.alloc(
                (p_rows, conv_dim + gate_dim + 4 * config.gdp_n_v_heads), torch.bfloat16
            )
            gdp_in_db = (
                arena.alloc((p_rows, 4 * config.gdp_n_v_heads), torch.bfloat16) if mxfp8 else None
            )
            gdp_q = arena.alloc((p_rows, config.gdp_n_qk_heads, 128), torch.bfloat16)
            gdp_k = arena.alloc((p_rows, 3, config.gdp_n_qk_heads, 128), torch.bfloat16)
            gdp_v = arena.alloc((p_rows, 3, config.gdp_n_v_heads, 64), torch.bfloat16)
            gdp_beta_u = arena.alloc((p_rows, 3, config.gdp_n_v_heads), torch.float32)
            gdp_log_decay = (
                arena.alloc((p_rows, config.gdp_n_v_heads), torch.float32)
                if config.gdp_decay_lower_bound is not None
                else None
            )
            gdp_raw_out = arena.alloc((p_rows, config.gdp_n_v_heads, 64), torch.bfloat16)
            gdp_norm_out = arena.alloc((p_rows, gate_dim), torch.bfloat16)
            gdp_norm_out_q = (
                arena.alloc((p_rows, gate_dim), torch.float8_e4m3fn) if mxfp8 else None
            )
            gdp_norm_out_sf = (
                arena.alloc(swizzled_mxfp8_scale_shape(p_rows, gate_dim), torch.uint8)
                if mxfp8
                else None
            )
            gdp_ws_raw = arena.alloc_bytes(_gdp_prefill_workspace_bytes(p_rows, config.gdp_n_v_heads))
            gdp_ws_box: list[torch.Tensor | None] = [gdp_ws_raw if arena._backing is not None else None]

            # Sub-phase U2: Sparse MQA + DSA indexer (mutually exclusive with GDP)
            arena.reset(sub_mark)
            mqa_packed_cols = ((q_dim + 512 + 128 + config.dsa_n_heads + 15) // 16) * 16
            mqa_qkv_packed: torch.Tensor | None = (
                arena.alloc((p_rows, mqa_packed_cols), torch.bfloat16)
                if not mxfp8
                else None
            )
            mqa_qkv = arena.alloc((p_rows, q_dim + 512), torch.bfloat16)
            idx_wk_w = arena.alloc((p_rows, 128 + config.dsa_n_heads), torch.bfloat16)
            mqa_attn_out = arena.alloc((p_rows, config.n_heads, 256), torch.bfloat16)
            mqa_attn_out_q = (
                arena.alloc((p_rows, q_dim), torch.float8_e4m3fn) if mxfp8 else None
            )
            mqa_attn_out_sf = (
                arena.alloc(swizzled_mxfp8_scale_shape(p_rows, q_dim), torch.uint8)
                if mxfp8
                else None
            )
            p_splits = mqa_splits_for(p_rows)
            p_mqa_partial = (
                arena.alloc((p_splits * p_rows, config.n_heads, 256), torch.float32)
                if p_splits > 1
                else None
            )
            p_mqa_partial_lse = (
                arena.alloc((p_splits * p_rows, config.n_heads), torch.float32)
                if p_splits > 1
                else None
            )
            idx_q_in = arena.alloc((p_rows, dim), torch.bfloat16)
            idx_q_in_q = arena.alloc((p_rows, dim), torch.float8_e4m3fn) if mxfp8 else None
            idx_q_in_sf = (
                arena.alloc(swizzled_mxfp8_scale_shape(p_rows, dim), torch.uint8)
                if mxfp8
                else None
            )
            idx_q_proj = arena.alloc((p_rows, config.dsa_n_heads * 128), torch.bfloat16)
            idx_k_norm = arena.alloc((p_rows, 128), torch.bfloat16)
            idx_selected = arena.alloc((p_rows, config.dsa_topk), torch.int32)
            p_idx_heads_pad = _max_idx_heads_pad(config, p_rows, 1, context)
            idx_q_fp8 = arena.alloc((p_rows, p_idx_heads_pad, 128), torch.float8_e4m3fn)
            idx_weights_fp32 = arena.alloc((p_rows, p_idx_heads_pad), torch.float32)
            idx_row_lengths = arena.alloc((p_rows,), torch.int32)
            p_tile_n, _ = Sm103NemochonkIndexer.tile_rows_for(1, p_rows, config.dsa_n_heads, context)
            if mtp and config.mtp_dsa_n_heads:
                mtp_tile_n, _ = Sm103NemochonkIndexer.tile_rows_for(
                    1, p_rows, config.mtp_dsa_n_heads, context
                )
                p_tile_n = max(p_tile_n, mtp_tile_n)
            # Size prefill_idx_logits to hold 512 MiB (Nano) / 1024 MiB (Flash) for 256K-wide
            # Tensor-Core indexer windows (chunk_q=512/1024) while remaining under Sub-phase U5
            # (MoE) peak so zero additional HBM is added to the shared scratch arena.
            if context >= 262144:
                target_rows = 256 if dim >= 6144 else 128
                p_tile_n = max(p_tile_n, max(1, (target_rows * 1048576) // context))
            prefill_idx_logits = arena.alloc((p_tile_n, context), torch.float32)

            # Sub-phase U3: Dense FFN (mutually exclusive with GDP / MQA / MoE)
            arena.reset(sub_mark)
            dense_mid = arena.alloc((p_rows, config.hidden_dim), torch.bfloat16)
            dense_mid_q = arena.alloc((p_rows, config.hidden_dim), torch.float8_e4m3fn) if mxfp8 else None
            dense_mid_sf = (
                arena.alloc(swizzled_mxfp8_scale_shape(p_rows, config.hidden_dim), torch.uint8)
                if mxfp8
                else None
            )

            # Sub-phase U4: Shared Expert (runs before sequential routed MoE in prefill)
            arena.reset(sub_mark)
            shared_mid = arena.alloc((p_rows, inter), torch.bfloat16)
            shared_mid_q = arena.alloc((p_rows, inter), torch.float8_e4m3fn) if mxfp8 else None
            shared_mid_sf = (
                arena.alloc(swizzled_mxfp8_scale_shape(p_rows, inter), torch.uint8)
                if mxfp8
                else None
            )

            # Sub-phase U5: Routed MoE in sequential prefill (disjoint from shortcut_in & shared_out)
            arena.reset(sub_mark)
            moe_packed = arena.alloc((p_rows, latent + config.num_experts), torch.bfloat16)
            moe_q = arena.alloc((p_rows, latent), torch.float8_e4m3fn)
            moe_sf = arena.alloc((p_rows, latent // 32), torch.uint8)
            moe_topk_ids = arena.alloc((p_rows, config.num_experts_per_tok), torch.int32)
            moe_topk_w = arena.alloc((p_rows, config.num_experts_per_tok), torch.float32)
            moe_active_ids = arena.alloc((config.num_experts,), torch.int32)
            moe_active_count = arena.alloc((1,), torch.int32)
            moe_normed = arena.alloc((p_rows, latent), torch.bfloat16)
            prefill_moe_scratch = None
            prefill_use_fused_finalize = (
                False if (use_inline_csf and p_rows >= 1024) else use_fused_finalize
            )
            if use_inline_csf:
                p_moe_bytes = InlineCsfMoeScratch.required_bytes(
                    num_experts=config.num_experts,
                    num_local_experts=config.num_experts,
                    top_k=config.num_experts_per_tok,
                    hidden_size=latent,
                    intermediate_size=inter,
                    max_num_tokens=p_rows,
                    use_fused_finalize=prefill_use_fused_finalize,
                    allocate_output=False,
                )
                p_moe_backing = arena.alloc_bytes(p_moe_bytes)
                if arena._backing is not None:
                    prefill_moe_scratch = InlineCsfMoeScratch(
                        num_experts=config.num_experts,
                        num_local_experts=config.num_experts,
                        top_k=config.num_experts_per_tok,
                        hidden_size=latent,
                        intermediate_size=inter,
                        max_num_tokens=p_rows,
                        clamp_scale=config.clamp_scale,
                        device=device,
                        use_fused_finalize=prefill_use_fused_finalize,
                        backing=p_moe_backing,
                        allocate_output=False,
                    )

            # Sub-phase U6: Post-trunk prefill sampling logits (1 row)
            arena.reset(sub_mark)
            prefill_sample_hidden = arena.alloc((max(1, max_active), dim), torch.bfloat16)
            prefill_sample_logits = arena.alloc((max(1, max_active), config.vocab_size), logits_dtype)

            prefill_scratch = DecoderScratch(
                streams_a=streams_a,
                streams_b=streams_b,
                mix_in=mix_in,
                mix_in_q=mix_in_q,
                mix_in_sf=mix_in_sf,
                shortcut_in=shortcut_in,
                ffn_in=mix_in,
                ffn_in_q=mix_in_q,
                ffn_in_sf=mix_in_sf,
                mix_out=mix_out,
                shared_mid=shared_mid,
                shared_mid_q=shared_mid_q,
                shared_mid_sf=shared_mid_sf,
                shared_out=mix_out,
                dense_mid=dense_mid,
                dense_mid_q=dense_mid_q,
                dense_mid_sf=dense_mid_sf,
                gdp_in_proj=gdp_in_proj,
                gdp_in_db=gdp_in_db,
                gdp_q=gdp_q,
                gdp_k=gdp_k,
                gdp_v=gdp_v,
                gdp_beta_u=gdp_beta_u,
                gdp_raw_out=gdp_raw_out,
                gdp_norm_out=gdp_norm_out,
                gdp_norm_out_q=gdp_norm_out_q,
                gdp_norm_out_sf=gdp_norm_out_sf,
                mqa_qkv=mqa_qkv,
                mqa_attn_out=mqa_attn_out,
                mqa_partial=p_mqa_partial,
                mqa_partial_lse=p_mqa_partial_lse,
                idx_q_in=idx_q_in,
                idx_q_proj=idx_q_proj,
                idx_wk_w=idx_wk_w,
                idx_k_norm=idx_k_norm,
                idx_selected=idx_selected,
                moe_packed=moe_packed,
                moe_q=moe_q,
                moe_sf=moe_sf,
                moe_topk_ids=moe_topk_ids,
                moe_topk_w=moe_topk_w,
                moe_active_ids=moe_active_ids,
                moe_active_count=moe_active_count,
                moe_normed=moe_normed,
                routed_out=routed_out,
                final_hidden=shortcut_in,
                gemm_workspace=p_gemm_ws,
                side_gemm_workspace=p_side_gemm_ws,
                idx_logits=prefill_idx_logits,
                idx_topk_workspace=None,
                moe_scratch=prefill_moe_scratch,
                gdp_prefill_workspace_box=gdp_ws_box,
                gdp_log_decay=gdp_log_decay,
                idx_q_fp8=idx_q_fp8,
                idx_weights_fp32=idx_weights_fp32,
                idx_row_lengths=idx_row_lengths,
                mqa_qkv_packed=mqa_qkv_packed,
                mqa_attn_out_q=mqa_attn_out_q,
                mqa_attn_out_sf=mqa_attn_out_sf,
                idx_q_in_q=idx_q_in_q,
                idx_q_in_sf=idx_q_in_sf,
            )

            # ================================================================
            # MODE B: Pixtral Vision (completely disjoint from Prefill/Decode)
            # ================================================================
            vision_scratch = None
            vision_staging = None
            if vision_config is not None:
                arena.reset(0)
                vision_scratch = PixtralVisionScratch.allocate(
                    max(VISION_PATCH_CAPACITIES),
                    vision_config,
                    device,
                    alloc=arena.alloc,
                )
                if vision_staged:
                    vision_staging = _PixtralStagingBuffers.allocate(
                        vision_config, device, alloc=arena.alloc
                    )

            # ================================================================
            # MODE C: Decode / Speculative (stream_overlap=True: disjoint main vs side)
            # ================================================================
            arena.reset(0)
            d_rows = max(1, max_spec_rows)
            d_batch = max(1, max_active)
            # Round-persistent tensors: survive across draft -> target -> verify -> absorb.
            spec_probabilities = (
                arena.alloc((d_batch, max_spec_width - 1, config.vocab_size), torch.float32)
                if mtp and max_spec_width > 1
                else None
            )
            spec_target_emb = arena.alloc((d_rows, dim), torch.bfloat16)
            spec_draft_emb = arena.alloc((d_batch, dim), torch.bfloat16)
            spec_abs_hidden = arena.alloc((d_rows, dim), torch.bfloat16)
            spec_previous = arena.alloc((d_batch, dim), torch.bfloat16)
            spec_final_hidden = arena.alloc((d_rows, dim), torch.bfloat16)
            spec_draft_h_out = arena.alloc((d_batch, dim), torch.bfloat16)
            num_gdp_layers = sum(1 for spec in config.layers if spec.is_gdp)
            if mtp and max_spec_width > 1 and num_gdp_layers > 0:
                spec_gdp_verify_raw_qkv: torch.Tensor | None = arena.alloc(
                    (num_gdp_layers, d_batch, max_spec_width, conv_dim), torch.bfloat16
                )
                spec_gdp_verify_decay: torch.Tensor | None = arena.alloc(
                    (num_gdp_layers, d_batch, max_spec_width, config.gdp_n_v_heads), torch.bfloat16
                )
                spec_gdp_verify_beta: torch.Tensor | None = arena.alloc(
                    (num_gdp_layers, d_batch, max_spec_width, 3 * config.gdp_n_v_heads),
                    torch.bfloat16,
                )
            else:
                spec_gdp_verify_raw_qkv = None
                spec_gdp_verify_decay = None
                spec_gdp_verify_beta = None
            decode_gemm_ws = arena.alloc_bytes(ws_bytes)
            decode_side_gemm_ws = arena.alloc_bytes(ws_bytes)

            spec_work_mark = arena.mark()

            # Branch S1: Decoder + MTP execution with disjoint Main and Side regions.
            decode_main_offset = arena.mark()
            decode_idx_heads_pad = _max_idx_heads_pad(config, d_rows, d_batch, context)
            # Reserve full main-stream decode scratch capacity for d_rows.
            cls._carve_decode_main(arena, config, d_rows, decode_idx_heads_pad)
            mqa_partial_pool = arena.alloc((256, config.n_heads, 256), torch.float32)
            mqa_partial_lse_pool = arena.alloc((256, config.n_heads), torch.float32)
            decode_idx_logits = arena.alloc((d_rows, context), torch.float32)

            # Side-stream MoE region (strictly disjoint from Main stream above!)
            decode_side_offset = arena.mark()
            cls._carve_decode_side(arena, config, d_rows)
            decode_moe_scratch = None
            if use_inline_csf:
                d_moe_bytes = InlineCsfMoeScratch.required_bytes(
                    num_experts=config.num_experts,
                    num_local_experts=config.num_experts,
                    top_k=config.num_experts_per_tok,
                    hidden_size=latent,
                    intermediate_size=inter,
                    max_num_tokens=d_rows,
                    use_fused_finalize=use_fused_finalize,
                    allocate_output=False,
                )
                d_moe_backing = arena.alloc_bytes(d_moe_bytes)
                if arena._backing is not None:
                    decode_moe_scratch = InlineCsfMoeScratch(
                        num_experts=config.num_experts,
                        num_local_experts=config.num_experts,
                        top_k=config.num_experts_per_tok,
                        hidden_size=latent,
                        intermediate_size=inter,
                        max_num_tokens=d_rows,
                        clamp_scale=config.clamp_scale,
                        device=device,
                        use_fused_finalize=use_fused_finalize,
                        backing=d_moe_backing,
                        allocate_output=False,
                    )

            # Branch S2: Post-decoder LM head + speculative sampling/verification scratch.
            # Runs strictly after target_decoder/draft_mtp finishes (before absorb_mtp starts),
            # while round-persistent buffers (spec_probabilities, spec_final_hidden, spec_draft_h_out,
            # spec_target_emb, spec_previous) live safely before spec_work_mark.
            arena.reset(spec_work_mark)
            spec_post_offset = arena.mark()
            # Reserve worst-case target_logits + draft_logits + sampling workspace bytes.
            arena.alloc((d_rows, config.vocab_size), logits_dtype)
            arena.alloc((d_batch, config.vocab_size), logits_dtype)
            if sampling_workspace_bytes > 0:
                arena.alloc_bytes(sampling_workspace_bytes)

            return (
                prefill_scratch,
                prefill_mtp_scratch,
                prefill_embeddings,
                prefill_sample_hidden,
                prefill_sample_logits,
                vision_scratch,
                vision_staging,
                decode_gemm_ws,
                decode_side_gemm_ws,
                decode_idx_logits,
                decode_moe_scratch,
                spec_probabilities,
                spec_target_emb,
                spec_draft_emb,
                spec_abs_hidden,
                spec_previous,
                spec_final_hidden,
                spec_draft_h_out,
                spec_gdp_verify_raw_qkv,
                spec_gdp_verify_decay,
                spec_gdp_verify_beta,
                spec_post_offset,
                decode_main_offset,
                decode_side_offset,
                mqa_partial_pool,
                mqa_partial_lse_pool,
                decode_idx_heads_pad,
                prefill_sf_offset,
                prefill_sf_limit,
            )

        # Pass 1: dry-run to measure exact high-water byte requirement.
        dry = ByteArena(backing=None)
        _build(dry)
        total_bytes = _align_up(max(dry.high_water, _ARENA_ALIGN))

        # Pass 2: single physical allocation and live tensor view carving.
        backing = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
        live = ByteArena(backing=backing)
        (
            prefill_scratch,
            prefill_mtp_scratch,
            prefill_embeddings,
            prefill_sample_hidden,
            prefill_sample_logits,
            vision_scratch,
            vision_staging,
            decode_gemm_ws,
            decode_side_gemm_ws,
            decode_idx_logits,
            decode_moe_scratch,
            spec_probabilities,
            spec_target_emb,
            spec_draft_emb,
            spec_abs_hidden,
            spec_previous,
            spec_final_hidden,
            spec_draft_h_out,
            spec_gdp_verify_raw_qkv,
            spec_gdp_verify_decay,
            spec_gdp_verify_beta,
            spec_post_offset,
            decode_main_offset,
            decode_side_offset,
            mqa_partial_pool,
            mqa_partial_lse_pool,
            decode_idx_heads_pad,
            prefill_sf_offset,
            prefill_sf_limit,
        ) = _build(live)

        return cls(
            backing=backing,
            config=config,
            context=context,
            prefill_chunk_size=prefill_chunk_size,
            max_spec_batch=max_active,
            max_spec_width=max_spec_width,
            max_spec_rows=max_spec_rows,
            prefill_scratch=prefill_scratch,
            prefill_mtp_scratch=prefill_mtp_scratch,
            prefill_embeddings=prefill_embeddings,
            prefill_sample_hidden=prefill_sample_hidden,
            prefill_sample_logits=prefill_sample_logits,
            vision_scratch=vision_scratch,
            vision_staging=vision_staging,
            decode_gemm_workspace=decode_gemm_ws,
            decode_side_gemm_workspace=decode_side_gemm_ws,
            decode_idx_logits=decode_idx_logits,
            decode_moe_scratch=decode_moe_scratch,
            spec_probabilities=spec_probabilities,
            spec_target_emb=spec_target_emb,
            spec_draft_emb=spec_draft_emb,
            spec_abs_hidden=spec_abs_hidden,
            spec_previous=spec_previous,
            spec_final_hidden=spec_final_hidden,
            spec_draft_h_out=spec_draft_h_out,
            spec_gdp_verify_raw_qkv=spec_gdp_verify_raw_qkv,
            spec_gdp_verify_decay=spec_gdp_verify_decay,
            spec_gdp_verify_beta=spec_gdp_verify_beta,
            spec_post_offset=spec_post_offset,
            _decode_main_offset=decode_main_offset,
            _decode_side_offset=decode_side_offset,
            _mqa_partial_pool=mqa_partial_pool,
            _mqa_partial_lse_pool=mqa_partial_lse_pool,
            _decode_max_idx_heads_pad=decode_idx_heads_pad,
            _prefill_sf_offset=prefill_sf_offset,
            _prefill_sf_limit=prefill_sf_limit,
        )

    @staticmethod
    def _carve_decode_main(
        arena: ByteArena,
        config: ModelConfig,
        rows: int,
        idx_heads_pad: int,
        *,
        decode_batch: int | None = None,
        decode_steps: int = 1,
    ) -> dict[str, torch.Tensor | None]:
        dim = config.dim
        inter = config.expert_hidden_dim
        conv_dim = config.conv_dim
        gate_dim = config.gdp_n_v_heads * config.gdp_v_head_dim
        q_dim = config.n_heads * config.head_dim
        mxfp8 = config.has_mxfp8_dense
        b = rows if decode_batch is None else decode_batch
        s = decode_steps

        out: dict[str, torch.Tensor | None] = {}
        out["streams_a"] = arena.alloc((rows, 3 * dim), torch.bfloat16)
        out["streams_b"] = arena.alloc((rows, 3 * dim), torch.bfloat16)
        out["shortcut_in"] = arena.alloc((rows, dim), torch.bfloat16)
        out["mix_in"] = arena.alloc((rows, dim), torch.bfloat16)
        out["mix_in_q"] = arena.alloc((rows, dim), torch.float8_e4m3fn) if mxfp8 else None
        out["mix_in_sf"] = (
            arena.alloc(swizzled_mxfp8_scale_shape(rows, dim), torch.uint8) if mxfp8 else None
        )
        out["ffn_in"] = arena.alloc((rows, dim), torch.bfloat16)
        out["ffn_in_q"] = arena.alloc((rows, dim), torch.float8_e4m3fn) if mxfp8 else None
        out["ffn_in_sf"] = (
            arena.alloc(swizzled_mxfp8_scale_shape(rows, dim), torch.uint8) if mxfp8 else None
        )
        out["mix_out"] = arena.alloc((rows, dim), torch.bfloat16)
        out["shared_mid"] = arena.alloc((rows, inter), torch.bfloat16)
        out["shared_mid_q"] = arena.alloc((rows, inter), torch.float8_e4m3fn) if mxfp8 else None
        out["shared_mid_sf"] = (
            arena.alloc(swizzled_mxfp8_scale_shape(rows, inter), torch.uint8) if mxfp8 else None
        )
        out["shared_out"] = arena.alloc((rows, dim), torch.bfloat16)
        out["dense_mid"] = arena.alloc((rows, config.hidden_dim), torch.bfloat16)
        out["dense_mid_q"] = (
            arena.alloc((rows, config.hidden_dim), torch.float8_e4m3fn) if mxfp8 else None
        )
        out["dense_mid_sf"] = (
            arena.alloc(swizzled_mxfp8_scale_shape(rows, config.hidden_dim), torch.uint8)
            if mxfp8
            else None
        )
        out["gdp_in_proj"] = arena.alloc(
            (rows, conv_dim + gate_dim + 4 * config.gdp_n_v_heads), torch.bfloat16
        )
        out["gdp_in_db"] = (
            arena.alloc((rows, 4 * config.gdp_n_v_heads), torch.bfloat16) if mxfp8 else None
        )
        out["gdp_q"] = arena.alloc((b, s, config.gdp_n_qk_heads, 128), torch.bfloat16)
        out["gdp_k"] = arena.alloc((b, s, 3, config.gdp_n_qk_heads, 128), torch.bfloat16)
        out["gdp_v"] = arena.alloc((b, s, 3, config.gdp_n_v_heads, 64), torch.bfloat16)
        out["gdp_beta_u"] = arena.alloc((b, s, 3, config.gdp_n_v_heads), torch.bfloat16)
        out["gdp_raw_out"] = arena.alloc((b, s, config.gdp_n_v_heads, 64), torch.bfloat16)
        out["gdp_norm_out"] = arena.alloc((rows, gate_dim), torch.bfloat16)
        out["gdp_norm_out_q"] = (
            arena.alloc((rows, gate_dim), torch.float8_e4m3fn) if mxfp8 else None
        )
        out["gdp_norm_out_sf"] = (
            arena.alloc(swizzled_mxfp8_scale_shape(rows, gate_dim), torch.uint8) if mxfp8 else None
        )
        mqa_packed_cols = ((q_dim + 512 + 128 + config.dsa_n_heads + 15) // 16) * 16
        out["mqa_qkv_packed"] = (
            arena.alloc((rows, mqa_packed_cols), torch.bfloat16)
            if not mxfp8
            else None
        )
        out["mqa_qkv"] = arena.alloc((rows, q_dim + 512), torch.bfloat16)
        out["idx_wk_w"] = arena.alloc((rows, 128 + config.dsa_n_heads), torch.bfloat16)
        out["mqa_attn_out"] = arena.alloc((rows, config.n_heads, 256), torch.bfloat16)
        out["mqa_attn_out_q"] = (
            arena.alloc((rows, q_dim), torch.float8_e4m3fn) if mxfp8 else None
        )
        out["mqa_attn_out_sf"] = (
            arena.alloc(swizzled_mxfp8_scale_shape(rows, q_dim), torch.uint8) if mxfp8 else None
        )
        out["idx_q_in"] = arena.alloc((rows, dim), torch.bfloat16)
        out["idx_q_in_q"] = arena.alloc((rows, dim), torch.float8_e4m3fn) if mxfp8 else None
        out["idx_q_in_sf"] = (
            arena.alloc(swizzled_mxfp8_scale_shape(rows, dim), torch.uint8) if mxfp8 else None
        )
        out["idx_q_proj"] = arena.alloc((rows, config.dsa_n_heads * 128), torch.bfloat16)
        out["idx_k_norm"] = arena.alloc((rows, 128), torch.bfloat16)
        out["idx_selected"] = arena.alloc((rows, config.dsa_topk), torch.int32)
        out["idx_q_fp8"] = arena.alloc((rows, idx_heads_pad, 128), torch.float8_e4m3fn)
        out["idx_weights_fp32"] = arena.alloc((rows, idx_heads_pad), torch.float32)
        out["idx_row_lengths"] = arena.alloc((rows,), torch.int32)
        # MTP scratch (concat_eh + x) lives inside decode_main (disjoint from spec_draft_h_out)
        out["mtp_concat_eh"] = arena.alloc((rows, 2 * dim), torch.bfloat16)
        out["mtp_x"] = arena.alloc((rows, dim), torch.bfloat16)
        return out

    @staticmethod
    def _carve_decode_side(
        arena: ByteArena,
        config: ModelConfig,
        rows: int,
    ) -> dict[str, torch.Tensor]:
        latent = config.expert_latent_dim
        dim = config.dim
        return {
            "moe_packed": arena.alloc((rows, latent + config.num_experts), torch.bfloat16),
            "moe_q": arena.alloc((rows, latent), torch.float8_e4m3fn),
            "moe_sf": arena.alloc((rows, latent // 32), torch.uint8),
            "moe_topk_ids": arena.alloc((rows, config.num_experts_per_tok), torch.int32),
            "moe_topk_w": arena.alloc((rows, config.num_experts_per_tok), torch.float32),
            "moe_active_ids": arena.alloc((config.num_experts,), torch.int32),
            "moe_active_count": arena.alloc((1,), torch.int32),
            "moe_normed": arena.alloc((rows, latent), torch.bfloat16),
            "routed_out": arena.alloc((rows, dim), torch.bfloat16),
        }

    def prefill_scratch_for(self, rows: int, topk_workspace: torch.Tensor | None) -> DecoderScratch:
        """Return a leading ``rows`` view of ``prefill_scratch`` with zero extra GPU allocations."""
        full = self.prefill_scratch
        if rows == full.streams_a.shape[0]:
            if topk_workspace is not None and full.idx_topk_workspace is None:
                full.idx_topk_workspace = topk_workspace
            return full

        cfg = self.config

        def opt_slice(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t[:rows]

        sf_arena = ByteArena(self.backing, offset=self._prefill_sf_offset)

        def opt_sf(t: torch.Tensor | None, width: int) -> torch.Tensor | None:
            if t is None:
                return None
            out = sf_arena.alloc(swizzled_mxfp8_scale_shape(rows, width), torch.uint8)
            assert sf_arena.offset <= self._prefill_sf_limit
            return out

        mix_in_sf = opt_sf(full.mix_in_sf, cfg.dim)
        idx_q_in_sf = opt_sf(full.idx_q_in_sf, cfg.dim)
        mqa_attn_out_sf = opt_sf(full.mqa_attn_out_sf, cfg.n_heads * cfg.head_dim)
        shared_mid_sf = opt_sf(full.shared_mid_sf, cfg.expert_hidden_dim)
        dense_mid_sf = opt_sf(full.dense_mid_sf, cfg.hidden_dim)
        gdp_norm_out_sf = opt_sf(full.gdp_norm_out_sf, cfg.gdp_n_v_heads * cfg.gdp_v_head_dim)

        splits = mqa_splits_for(rows)
        if splits > 1:
            if full.mqa_partial is not None and full.mqa_partial.shape[0] >= splits * rows:
                mqa_partial = full.mqa_partial[: splits * rows]
                mqa_partial_lse = full.mqa_partial_lse[: splits * rows]
            elif self._mqa_partial_pool.shape[0] >= splits * rows:
                mqa_partial = self._mqa_partial_pool[: splits * rows]
                mqa_partial_lse = self._mqa_partial_lse_pool[: splits * rows]
            else:
                mqa_partial = torch.empty(
                    (splits * rows, cfg.n_heads, 256), dtype=torch.float32, device=self.backing.device
                )
                mqa_partial_lse = torch.empty(
                    (splits * rows, cfg.n_heads), dtype=torch.float32, device=self.backing.device
                )
        else:
            mqa_partial = None
            mqa_partial_lse = None
        return DecoderScratch(
            streams_a=full.streams_a[:rows],
            streams_b=full.streams_b[:rows],
            mix_in=full.mix_in[:rows],
            mix_in_q=opt_slice(full.mix_in_q),
            mix_in_sf=mix_in_sf,
            shortcut_in=full.shortcut_in[:rows],
            ffn_in=full.ffn_in[:rows],
            ffn_in_q=opt_slice(full.ffn_in_q),
            ffn_in_sf=mix_in_sf,
            mix_out=full.mix_out[:rows],
            shared_mid=full.shared_mid[:rows],
            shared_mid_q=opt_slice(full.shared_mid_q),
            shared_mid_sf=shared_mid_sf,
            shared_out=full.shared_out[:rows],
            dense_mid=full.dense_mid[:rows],
            dense_mid_q=opt_slice(full.dense_mid_q),
            dense_mid_sf=dense_mid_sf,
            gdp_in_proj=full.gdp_in_proj[:rows],
            gdp_in_db=opt_slice(full.gdp_in_db),
            gdp_q=full.gdp_q[:rows],
            gdp_k=full.gdp_k[:rows],
            gdp_v=full.gdp_v[:rows],
            gdp_beta_u=full.gdp_beta_u[:rows],
            gdp_raw_out=full.gdp_raw_out[:rows],
            gdp_norm_out=full.gdp_norm_out[:rows],
            gdp_norm_out_q=opt_slice(full.gdp_norm_out_q),
            gdp_norm_out_sf=gdp_norm_out_sf,
            mqa_qkv=full.mqa_qkv[:rows],
            mqa_attn_out=full.mqa_attn_out[:rows],
            mqa_partial=mqa_partial,
            mqa_partial_lse=mqa_partial_lse,
            idx_q_in=full.idx_q_in[:rows],
            idx_q_proj=full.idx_q_proj[:rows],
            idx_wk_w=full.idx_wk_w[:rows],
            idx_k_norm=full.idx_k_norm[:rows],
            idx_selected=full.idx_selected[:rows],
            moe_packed=full.moe_packed[:rows],
            moe_q=full.moe_q[:rows],
            moe_sf=full.moe_sf[:rows],
            moe_topk_ids=full.moe_topk_ids[:rows],
            moe_topk_w=full.moe_topk_w[:rows],
            moe_active_ids=full.moe_active_ids,
            moe_active_count=full.moe_active_count,
            moe_normed=full.moe_normed[:rows],
            routed_out=full.routed_out[:rows],
            final_hidden=full.final_hidden[:rows],
            gemm_workspace=full.gemm_workspace,
            side_gemm_workspace=full.side_gemm_workspace,
            idx_logits=full.idx_logits,
            idx_topk_workspace=topk_workspace if topk_workspace is not None else full.idx_topk_workspace,
            moe_scratch=full.moe_scratch,
            gdp_prefill_workspace_box=full.gdp_prefill_workspace_box,
            gdp_log_decay=None if full.gdp_log_decay is None else full.gdp_log_decay[:rows],
            idx_q_fp8=opt_slice(full.idx_q_fp8),
            idx_weights_fp32=opt_slice(full.idx_weights_fp32),
            idx_row_lengths=opt_slice(full.idx_row_lengths),
            mqa_qkv_packed=opt_slice(full.mqa_qkv_packed),
            mqa_attn_out_q=opt_slice(full.mqa_attn_out_q),
            mqa_attn_out_sf=mqa_attn_out_sf,
            idx_q_in_q=opt_slice(full.idx_q_in_q),
            idx_q_in_sf=idx_q_in_sf,
        )

    def decode_scratch_for(
        self,
        batch: int,
        steps: int,
        *,
        topk_workspace: torch.Tensor | None = None,
    ) -> DecoderScratch:
        """Carve a decode/speculative ``DecoderScratch`` with disjoint main vs side streams."""
        rows = batch * steps
        if rows > self.max_spec_rows:
            raise ValueError(f"Decode rows {rows} exceed arena max_spec_rows {self.max_spec_rows}")
        main_arena = ByteArena(self.backing, offset=self._decode_main_offset)
        main = self._carve_decode_main(
            main_arena,
            self.config,
            rows,
            self._decode_max_idx_heads_pad,
            decode_batch=batch,
            decode_steps=steps,
        )
        side_arena = ByteArena(self.backing, offset=self._decode_side_offset)
        side = self._carve_decode_side(side_arena, self.config, rows)
        splits = mqa_splits_for(rows)
        mqa_partial = self._mqa_partial_pool[: splits * rows] if splits > 1 else None
        mqa_partial_lse = self._mqa_partial_lse_pool[: splits * rows] if splits > 1 else None
        return DecoderScratch(
            streams_a=main["streams_a"],
            streams_b=main["streams_b"],
            mix_in=main["mix_in"],
            mix_in_q=main["mix_in_q"],
            mix_in_sf=main["mix_in_sf"],
            shortcut_in=main["shortcut_in"],
            ffn_in=main["ffn_in"],
            ffn_in_q=main["ffn_in_q"],
            ffn_in_sf=main["ffn_in_sf"],
            mix_out=main["mix_out"],
            shared_mid=main["shared_mid"],
            shared_mid_q=main["shared_mid_q"],
            shared_mid_sf=main["shared_mid_sf"],
            shared_out=main["shared_out"],
            dense_mid=main["dense_mid"],
            dense_mid_q=main["dense_mid_q"],
            dense_mid_sf=main["dense_mid_sf"],
            gdp_in_proj=main["gdp_in_proj"],
            gdp_in_db=main["gdp_in_db"],
            gdp_q=main["gdp_q"],
            gdp_k=main["gdp_k"],
            gdp_v=main["gdp_v"],
            gdp_beta_u=main["gdp_beta_u"],
            gdp_raw_out=main["gdp_raw_out"],
            gdp_norm_out=main["gdp_norm_out"],
            gdp_norm_out_q=main["gdp_norm_out_q"],
            gdp_norm_out_sf=main["gdp_norm_out_sf"],
            mqa_qkv=main["mqa_qkv"],
            mqa_attn_out=main["mqa_attn_out"],
            mqa_partial=mqa_partial,
            mqa_partial_lse=mqa_partial_lse,
            idx_q_in=main["idx_q_in"],
            idx_q_proj=main["idx_q_proj"],
            idx_wk_w=main["idx_wk_w"],
            idx_k_norm=main["idx_k_norm"],
            idx_selected=main["idx_selected"],
            moe_packed=side["moe_packed"],
            moe_q=side["moe_q"],
            moe_sf=side["moe_sf"],
            moe_topk_ids=side["moe_topk_ids"],
            moe_topk_w=side["moe_topk_w"],
            moe_active_ids=side["moe_active_ids"],
            moe_active_count=side["moe_active_count"],
            moe_normed=side["moe_normed"],
            routed_out=side["routed_out"],
            final_hidden=self.spec_final_hidden[:rows],
            gemm_workspace=self.decode_gemm_workspace,
            side_gemm_workspace=self.decode_side_gemm_workspace,
            idx_logits=self.decode_idx_logits,
            idx_topk_workspace=topk_workspace,
            moe_scratch=self.decode_moe_scratch,
            gdp_prefill_workspace_box=None,
            gdp_log_decay=None,
            idx_q_fp8=main["idx_q_fp8"],
            idx_weights_fp32=main["idx_weights_fp32"],
            idx_row_lengths=main["idx_row_lengths"],
            mqa_qkv_packed=main["mqa_qkv_packed"],
            mqa_attn_out_q=main["mqa_attn_out_q"],
            mqa_attn_out_sf=main["mqa_attn_out_sf"],
            idx_q_in_q=main["idx_q_in_q"],
            idx_q_in_sf=main["idx_q_in_sf"],
            gdp_verify_raw_qkv=(
                self.spec_gdp_verify_raw_qkv[:, :batch, :steps]
                if steps > 1 and self.spec_gdp_verify_raw_qkv is not None
                else None
            ),
            gdp_verify_decay=(
                self.spec_gdp_verify_decay[:, :batch, :steps]
                if steps > 1 and self.spec_gdp_verify_decay is not None
                else None
            ),
            gdp_verify_beta=(
                self.spec_gdp_verify_beta[:, :batch, :steps]
                if steps > 1 and self.spec_gdp_verify_beta is not None
                else None
            ),
        )

    def decode_mtp_scratch_for(self, rows: int, *, is_draft: bool = False) -> MtpScratch:
        """Carve an ``MtpScratch`` inside the decode main region (disjoint from ``spec_probabilities``)."""
        if rows > self.max_spec_rows:
            raise ValueError(f"MTP rows {rows} exceed arena max_spec_rows {self.max_spec_rows}")
        main_arena = ByteArena(self.backing, offset=self._decode_main_offset)
        main = self._carve_decode_main(
            main_arena,
            self.config,
            rows,
            self._decode_max_idx_heads_pad,
        )
        # Draft steps preserve h_out across draft_head -> proposals -> next draft step, so
        # bind h_out to round-persistent spec_draft_h_out; absorb_mtp never uses h_out.
        h_out = (
            self.spec_draft_h_out[:rows]
            if is_draft and rows <= self.spec_draft_h_out.shape[0]
            else self.spec_final_hidden[:rows]
        )
        return MtpScratch(
            concat_eh=main["mtp_concat_eh"],
            x=main["mtp_x"],
            h_out=h_out,
        )

    def spec_post_arena(self) -> ByteArena:
        """Return a fresh ``ByteArena`` view over the post-decoder speculative logits/sampling region."""
        return ByteArena(self.backing, offset=self.spec_post_offset)
