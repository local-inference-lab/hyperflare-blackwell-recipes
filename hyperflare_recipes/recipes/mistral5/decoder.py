# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Mistral 5 backbone decoder with Shortcut MoE side-stream overlap."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparationSession, get_active_sm_count

from hyperflare_recipes.components import side_streams, sm103_projection
from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    PreparedAllReduce,
    _collective_reserve_sms,
    _dma,
)
from hyperflare_recipes.components.dense_epilogues import (
    SWIGLU_QUANT_MIN_AUTO_ROWS,
    uses_quantized_dense_activation,
)
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.pdl_compile import supports_triton_pdl
from hyperflare_recipes.components.steering import LayerSteeringV2, project_subspace_steering
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.triton import launch_triton, prepare_triton

from .attention import (
    PreparedSparseMQA,
    SparseMQAMetadata,
    SparseMQAScratch,
)
from .config import FusedBlockSpec, Mistral5Config
from .dcp import ContextParallel, ContextShards, supports_dcp_prefill_recon
from .gdp import (
    GDPMetadata,
    GDPMultiLayerRecords,
    GDPScratch,
    MixedGDPPartitions,
    PreparedGDP,
    run_gdp_multi_layer_commit,
)
from .mlp import PreparedUngatedMLP, UngatedMLPScratch, UngatedMLPWeights
from .moe import LatentMoEScratch, PreparedLatentMoE, can_fuse_moe_all_reduce
from .persistent_finish import PreparedMistral5Finish, inspect_mistral5_finish
from .persistent_gdp import PreparedMistral5GdpWoAr, inspect_mistral5_gdp_wo_ar
from .persistent_routed import PreparedMistral5RoutedLocal, inspect_mistral5_routed_local
from .pool import PAGE_TOKENS, Mistral5StatePool
from .weights import BlockWeights, LatentMoEWeights, Mistral5Weights
from .wide_residual import (
    MXFP8Activation,
    PreparedWideWriteDualRead,
    _expand_embedding_kernel,
    _num_warps_for_block,
    allocate_mxfp8_activation,
    should_emit_fused_mxfp8 as _should_emit_fused_mxfp8,
    weight_supports_fused_mxfp8,
)


@triton.jit
def _gather_rows_bf16_kernel(
    src_ptr,
    indices_ptr,
    dst_ptr,
    src_row_stride: tl.constexpr,
    dst_row_stride: tl.constexpr,
    SRC_ROWS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    idx = tl.load(indices_ptr + row).to(tl.int64)
    valid = (idx >= 0) & (idx < SRC_ROWS)
    val = tl.load(src_ptr + idx * src_row_stride + cols, mask=mask & valid, other=0.0)
    tl.store(dst_ptr + row * dst_row_stride + cols, val, mask=mask)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _split_single_seq_gdp_meta_kernel(
    src_slot_ptr,
    src_fresh_u8_ptr,
    src_acc_ptr,
    src_init_ptr,
    src_fin_ptr,
    src_ns_ptr,
    src_nt_ptr,
    src_aw_ptr,
    src_pos0_ptr,
    m0_qsl_ptr,
    m0_slot_ptr,
    m0_fresh_u8_ptr,
    m0_acc_ptr,
    m0_init_ptr,
    m0_fin_ptr,
    m0_ns_ptr,
    m0_nt_ptr,
    m0_aw_ptr,
    m0_s_sp_ptr,
    m0_e_sp_ptr,
    m1_qsl_ptr,
    m1_slot_ptr,
    m1_fresh_u8_ptr,
    m1_acc_ptr,
    m1_init_ptr,
    m1_fin_ptr,
    m1_ns_ptr,
    m1_nt_ptr,
    m1_aw_ptr,
    m1_s_sp_ptr,
    m1_e_sp_ptr,
    HALF: tl.constexpr,
    HAS_ACTIVE_WIDTH: tl.constexpr,
    HAS_RECON_BOUNDS: tl.constexpr,
    SP_TOK: tl.constexpr,
    MAX_SP: tl.constexpr,
):
    """Split single-sequence GDPMetadata (and optional DCP recon superpage bounds) into two causal microbatches."""
    ns = tl.load(src_ns_ptr)
    nt = tl.load(src_nt_ptr)
    slot = tl.load(src_slot_ptr)
    fresh = tl.load(src_fresh_u8_ptr)
    acc = tl.load(src_acc_ptr)
    init_s = tl.load(src_init_ptr)
    fin_s = tl.load(src_fin_ptr)

    live = (ns > 0) & (nt > 0)
    n0 = tl.where(live, tl.minimum(nt, HALF), 0)
    n1 = tl.where(live, tl.maximum(nt - HALF, 0), 0)
    ns0 = tl.where(n0 > 0, 1, 0)
    ns1 = tl.where(n1 > 0, 1, 0)

    tl.store(m0_qsl_ptr, 0)
    tl.store(m0_qsl_ptr + 1, n0)
    tl.store(m0_slot_ptr, tl.where(ns0 > 0, slot, -1))
    tl.store(m0_fresh_u8_ptr, fresh)
    tl.store(m0_acc_ptr, acc)
    tl.store(m0_init_ptr, tl.where(ns0 > 0, init_s, 0))
    tl.store(m0_fin_ptr, tl.where(ns0 > 0, fin_s, 0))
    tl.store(m0_ns_ptr, ns0)
    tl.store(m0_nt_ptr, n0)

    tl.store(m1_qsl_ptr, 0)
    tl.store(m1_qsl_ptr + 1, n1)
    tl.store(m1_slot_ptr, tl.where(ns1 > 0, slot, -1))
    tl.store(m1_fresh_u8_ptr, tl.zeros([], dtype=tl.uint8))
    tl.store(m1_acc_ptr, acc)
    tl.store(m1_init_ptr, tl.where(ns1 > 0, fin_s, 0))
    tl.store(m1_fin_ptr, tl.where(ns1 > 0, fin_s, 0))
    tl.store(m1_ns_ptr, ns1)
    tl.store(m1_nt_ptr, n1)

    if HAS_ACTIVE_WIDTH:
        src_aw = tl.load(src_aw_ptr)
        tl.store(m0_aw_ptr, tl.where(ns0 > 0, tl.maximum(src_aw - n1, 0), 0))
        tl.store(m1_aw_ptr, tl.where(ns1 > 0, src_aw, 0))

    if HAS_RECON_BOUNDS:
        start_pos = tl.maximum(tl.load(src_pos0_ptr).to(tl.int64), 0)
        n0_i64 = n0.to(tl.int64)
        n1_i64 = n1.to(tl.int64)
        e0 = tl.where(ns0 > 0, tl.minimum((start_pos + n0_i64 + SP_TOK - 1) // SP_TOK, MAX_SP), 0).to(tl.int32)
        s1 = tl.where(ns1 > 0, tl.minimum((start_pos + n0_i64) // SP_TOK, MAX_SP), 0).to(tl.int32)
        e1 = tl.where(
            ns1 > 0, tl.minimum((start_pos + n0_i64 + n1_i64 + SP_TOK - 1) // SP_TOK, MAX_SP), 0
        ).to(tl.int32)
        tl.store(m0_s_sp_ptr, tl.zeros([], dtype=tl.int32))
        tl.store(m0_e_sp_ptr, e0)
        tl.store(m1_s_sp_ptr, s1)
        tl.store(m1_e_sp_ptr, e1)


class _OverlaySlabPool:
    """Bump allocator for mutually-exclusive mixer/FFN scratch views inside ``overlay_slab``."""

    def __init__(self, backing: torch.Tensor | None = None):
        self._backing = backing
        self._offset = 0
        self.high_water = 0

    def reset(self, offset: int = 0) -> None:
        self._offset = offset

    def zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        nbytes = 1
        for d in shape:
            nbytes *= int(d)
        nbytes *= dtype.itemsize
        start = ((self._offset + 255) // 256) * 256
        end = start + nbytes
        self._offset = end
        if end > self.high_water:
            self.high_water = end
        if self._backing is None:
            return torch.empty(shape, dtype=dtype, device="meta")
        return self._backing[start:end].view(dtype).view(shape)

    def dedicated_zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if self._backing is None:
            return torch.empty(shape, dtype=dtype, device="meta")
        return torch.zeros(shape, dtype=dtype, device=self._backing.device)


@dataclass(frozen=True)
class DecoderWorkspaces:
    """Main-stream and optional side-stream scratch arenas for ``PreparedMistral5Decoder``."""

    main: ScratchArena
    moe: ScratchArena

    @classmethod
    def create(
        cls,
        device: torch.device | str,
        *,
        stream_overlap: bool = True,
        runtime=None,
        min_reserve_sms: int = 0,
    ) -> DecoderWorkspaces:
        if stream_overlap and runtime is not None and getattr(runtime, "world_size", 1) > 1:
            min_reserve_sms = max(min_reserve_sms, _collective_reserve_sms(runtime))
        main = ScratchArena(device)
        moe = ScratchArena(device, min_reserve_sms=min_reserve_sms) if stream_overlap else main
        return cls(main=main, moe=moe)

    def finalize(self) -> None:
        self.main.finalize()
        if self.moe is not self.main:
            self.moe.finalize()

    def freeze(self) -> None:
        self.main.freeze()
        if self.moe is not self.main:
            self.moe.freeze()

    def release_preparation(self) -> None:
        self.main.release_preparation()
        if self.moe is not self.main:
            self.moe.release_preparation()

    @property
    def total_bytes(self) -> int:
        total = int(self.main.tensor.nbytes)
        if self.moe is not self.main:
            total += int(self.moe.tensor.nbytes)
        return total


@dataclass(frozen=True)
class Mistral5Metadata:
    """Fixed-address device metadata for one Mistral 5 decoder pass."""

    token_ids: torch.Tensor
    gdp: GDPMetadata
    sparse_mqa: SparseMQAMetadata
    logit_row_indices: torch.Tensor | None = None
    steering_scale: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        max_seqs: int,
        max_pages_per_seq: int,
        device: torch.device | str,
        *,
        shared_page_table: bool = False,
        token_page_table: torch.Tensor | None = None,
        checkpoint_export: bool = False,
        use_active_width: bool = False,
        use_local_positions: bool = False,
        use_recon_bounds: bool = False,
        logit_rows: int | None = None,
        steering: bool = False,
    ) -> Mistral5Metadata:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("tokens must be a positive integer")
        if logit_rows is not None and (type(logit_rows) is not int or not 0 < logit_rows <= tokens):
            raise ValueError(f"logit_rows must be an integer in (0, {tokens}], got {logit_rows!r}")
        return cls(
            token_ids=torch.zeros((tokens,), dtype=torch.int32, device=device),
            gdp=GDPMetadata.allocate(max_seqs, device, checkpoint_export=checkpoint_export),
            sparse_mqa=SparseMQAMetadata.allocate(
                tokens,
                max_seqs,
                max_pages_per_seq,
                device,
                shared_page_table=shared_page_table,
                token_page_table=token_page_table,
                use_active_width=use_active_width,
                use_local_positions=use_local_positions,
                use_recon_bounds=use_recon_bounds,
            ),
            logit_row_indices=(
                torch.zeros((logit_rows,), dtype=torch.int64, device=device) if logit_rows is not None else None
            ),
            steering_scale=torch.zeros((tokens, 1), dtype=torch.float32, device=device) if steering else None,
        )

    def clear(self) -> None:
        """Reset metadata buffers to zero live tokens and sequences."""
        self.token_ids.zero_()
        self.gdp.clear()
        self.sparse_mqa.clear()
        if self.logit_row_indices is not None:
            self.logit_row_indices.zero_()
        if self.steering_scale is not None:
            self.steering_scale.zero_()

    def populate_single_sequence(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        start_pos: int = 0,
        state_slot: int = 1,
        page_ids: Sequence[int] | torch.Tensor | None = None,
        fresh: bool | None = None,
        accepted_tokens: int = 1,
        initial_state_slot: int | None = None,
        checkpoint_slot: int | None = None,
        checkpoint_offset: int | None = None,
        shards: ContextShards | None = None,
        use_dcp_recon: bool = False,
        steering_scale: float = 0.0,
    ) -> int:
        """Populate metadata buffers for one live sequence at ``start_pos``."""
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().to(device=self.token_ids.device, dtype=torch.int32).reshape(-1)
        else:
            ids = torch.tensor(list(token_ids), dtype=torch.int32, device=self.token_ids.device)
        count = int(ids.numel())
        cap = int(self.token_ids.numel())
        if count <= 0 or count > cap:
            raise ValueError(f"Sequence token count {count} must lie in [1, {cap}]")
        if start_pos < 0:
            raise ValueError(f"start_pos must be nonnegative, got {start_pos}")
        if state_slot <= 0:
            raise ValueError(f"state_slot must be positive, got {state_slot}")

        self.clear()
        self.token_ids[:count].copy_(ids)

        is_fresh = (start_pos == 0) if fresh is None else bool(fresh)
        init_slot = (0 if is_fresh else state_slot) if initial_state_slot is None else int(initial_state_slot)

        self.gdp.query_start_loc[0] = 0
        self.gdp.query_start_loc[1:] = count
        self.gdp.state_slot_ids[0] = state_slot
        self.gdp.state_is_fresh[0] = is_fresh
        self.gdp.num_accepted_tokens[0] = int(accepted_tokens)
        self.gdp.initial_state_indices[0] = init_slot
        self.gdp.final_state_indices[0] = state_slot
        self.gdp.num_seqs[0] = 1
        self.gdp.num_tokens[0] = count
        if self.gdp.checkpoint_state_indices is not None and checkpoint_slot is not None:
            self.gdp.checkpoint_state_indices[0] = int(checkpoint_slot)
        if self.gdp.checkpoint_offsets is not None and checkpoint_offset is not None:
            self.gdp.checkpoint_offsets[0] = int(checkpoint_offset)

        total_len = start_pos + count
        page_tokens = PAGE_TOKENS if shards is None else shards.page_tokens
        needed_pages = (total_len + page_tokens - 1) // page_tokens
        table_width = int(self.sparse_mqa.page_table.shape[1])
        if needed_pages > table_width:
            raise ValueError(f"Sequence length {total_len} needs {needed_pages} pages, exceeding table width {table_width}")
        if page_ids is None:
            pages_t = torch.arange(needed_pages, dtype=torch.int32, device=self.token_ids.device)
        elif isinstance(page_ids, torch.Tensor):
            pages_t = page_ids.detach().to(device=self.token_ids.device, dtype=torch.int32).reshape(-1)
        else:
            pages_t = torch.tensor(list(page_ids), dtype=torch.int32, device=self.token_ids.device)
        if int(pages_t.numel()) < needed_pages:
            raise ValueError(f"Provided {pages_t.numel()} page IDs, but {needed_pages} are needed")

        self.sparse_mqa.page_table[0, :needed_pages].copy_(pages_t[:needed_pages])
        if not self.sparse_mqa.shared_page_table:
            self.sparse_mqa.token_page_table[:count, :needed_pages].copy_(
                pages_t[:needed_pages].unsqueeze(0).expand(count, -1)
            )
        positions = torch.arange(start_pos, total_len, dtype=torch.int64, device=self.token_ids.device)
        self.sparse_mqa.request_ids[:count].zero_()
        self.sparse_mqa.positions[:count].copy_(positions)
        if shards is None:
            logical_pages = positions // PAGE_TOKENS
            page_offsets = positions % PAGE_TOKENS
            phys_pages = pages_t[logical_pages].to(torch.int64)
            self.sparse_mqa.slots[:count].copy_(phys_pages * PAGE_TOKENS + page_offsets)
            self.sparse_mqa.cache_lengths[:count].copy_((positions + 1).to(torch.int32))
            if self.sparse_mqa.local_positions is not None:
                self.sparse_mqa.local_positions[:count].copy_(positions)
            if self.sparse_mqa.active_width is not None:
                self.sparse_mqa.active_width[0] = total_len
        elif use_dcp_recon:
            self.sparse_mqa.slots[:count].copy_(shards.token_slots(positions, self.sparse_mqa.page_table[:1]))
            self.sparse_mqa.cache_lengths[:count].copy_((positions + 1).to(torch.int32))
            if self.sparse_mqa.local_positions is not None:
                self.sparse_mqa.local_positions[:count].copy_(positions)
            if self.sparse_mqa.active_width is not None:
                self.sparse_mqa.active_width[0] = total_len
            if self.sparse_mqa.recon_start_sp is not None:
                self.sparse_mqa.recon_start_sp[0] = 0
            if self.sparse_mqa.recon_end_sp is not None:
                self.sparse_mqa.recon_end_sp[0] = needed_pages
        else:
            self.sparse_mqa.slots[:count].copy_(shards.token_slots(positions, self.sparse_mqa.page_table[:1]))
            local_lens = shards.local_tokens(positions + 1).to(torch.int32)
            self.sparse_mqa.cache_lengths[:count].copy_(local_lens)
            if self.sparse_mqa.local_positions is not None:
                self.sparse_mqa.local_positions[:count].copy_(local_lens.to(torch.int64) - 1)
            if self.sparse_mqa.active_width is not None:
                total_t = torch.tensor([total_len], dtype=torch.int32, device=self.token_ids.device)
                self.sparse_mqa.active_width.copy_(shards.local_tokens(total_t))
        if self.logit_row_indices is not None:
            self.logit_row_indices.fill_(count - 1)
        if self.steering_scale is not None:
            self.steering_scale[:count].fill_(float(steering_scale))
        return count


@dataclass(frozen=True)
class DecoderScratch:
    """Shared fixed-address activation scratch across all Mistral 5 decoder blocks."""

    embed_out: torch.Tensor
    streams: torch.Tensor
    mixer_in: torch.Tensor
    mixer_mx: MXFP8Activation | None
    shortcut_in: torch.Tensor
    ffn_in: torch.Tensor
    ffn_mx: MXFP8Activation | None
    final_hidden: torch.Tensor
    selected_hidden: torch.Tensor
    local_logits: torch.Tensor | None
    logits: torch.Tensor | None
    gdp: GDPScratch
    sparse_mqa: SparseMQAScratch
    dense_ffn: UngatedMLPScratch
    reduced_dense_ffn: torch.Tensor
    moe: LatentMoEScratch
    overlay_slab: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        config: Mistral5Config,
        device: torch.device | str,
        *,
        world_size: int = 1,
        logit_rows: int | None = None,
        full_logit_rows: int | None = None,
        compute_logits: bool = True,
        context_parallel: bool = False,
        dcp_world: int | None = None,
        remote: bool = False,
        allocate_w2_mx: bool = False,
        allocate_intermediate: bool | None = None,
        gather_logits: bool = True,
        include_mxfp8_gdp_gated: bool = False,
        include_bf16_gdp_gated: bool = True,
        include_mxfp8_indexer_q: bool = False,
        include_bf16_indexer_q: bool = True,
        allocate_mxfp8: bool = True,
        allocate_tiered_scratch: bool = False,
        allocate_tiered_prefill_acc: bool = False,
        dedicated_selected_positions: bool = False,
    ) -> DecoderScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("DecoderScratch token capacity must be a positive integer")
        dim = config.dim
        num_streams = config.wide_residual.num_residuals
        final_hidden = torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device)
        if logit_rows is None:
            eff_logit_rows = tokens
            selected_hidden = final_hidden
        else:
            eff_logit_rows = int(logit_rows)
            selected_hidden = torch.zeros((eff_logit_rows, dim), dtype=torch.bfloat16, device=device)

        local_logits: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        if compute_logits:
            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16
            local_vocab = config.vocab_size // world_size
            local_logits = torch.zeros((eff_logit_rows, local_vocab), dtype=logits_dtype, device=device)
            eff_full_logit_rows = eff_logit_rows if full_logit_rows is None else int(full_logit_rows)
            logits = (
                local_logits
                if world_size == 1 or not gather_logits
                else torch.zeros((eff_full_logit_rows, config.vocab_size), dtype=logits_dtype, device=device)
            )

        class _OverlayPool:
            def __init__(self, backing=None):
                self._backing = backing
                self._offset = 0
                self.high_water = 0

            def reset(self, offset: int = 0) -> None:
                self._offset = offset

            def zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                nbytes = 1
                for d in shape:
                    nbytes *= int(d)
                nbytes *= dtype.itemsize
                start = ((self._offset + 255) // 256) * 256
                end = start + nbytes
                self._offset = end
                if end > self.high_water:
                    self.high_water = end
                if self._backing is None:
                    return torch.empty(shape, dtype=dtype, device="meta")
                return self._backing[start:end].view(dtype).view(shape)

            def dedicated_zeros(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
                if self._backing is None:
                    return torch.empty(shape, dtype=dtype, device="meta")
                return torch.zeros(shape, dtype=dtype, device=self._backing.device)

        ffn_mx = allocate_mxfp8_activation(tokens, dim, device) if allocate_mxfp8 else None
        # Pass 1: measure mutually-exclusive GDP / SparseMQA / DenseFFN overlay size.
        probe = _OverlayPool(None)
        GDPScratch.allocate(
            tokens, dim, config.gdp, device, world_size=world_size, buffers=probe,
            include_mxfp8_gated=include_mxfp8_gdp_gated, include_bf16_gated=include_bf16_gdp_gated,
        )
        probe.reset(0)
        SparseMQAScratch.allocate(
            tokens, config, device, world_size=world_size, has_indexer=True,
            context_parallel=context_parallel, dcp_world=dcp_world, remote=remote, buffers=probe,
            dedicated_selected_positions=dedicated_selected_positions,
            include_mxfp8_indexer_q=include_mxfp8_indexer_q,
            include_bf16_indexer_q=include_bf16_indexer_q,
            indexer_q_mx=ffn_mx if include_mxfp8_indexer_q else None,
        )
        probe.reset(0)
        UngatedMLPScratch.allocate(
            tokens, dim, config.hidden_dim // world_size, device, buffers=probe,
            allocate_w2_mx=allocate_w2_mx, allocate_intermediate=allocate_intermediate,
        )
        slab = torch.zeros((max(256, probe.high_water),), dtype=torch.uint8, device=device)
        pool = _OverlayPool(slab)
        gdp = GDPScratch.allocate(
            tokens, dim, config.gdp, device, world_size=world_size, buffers=pool,
            include_mxfp8_gated=include_mxfp8_gdp_gated, include_bf16_gated=include_bf16_gdp_gated,
        )
        pool.reset(0)
        # Sparse MQA executes strictly before mixer_write_ffn_read populates ffn_mx,
        # and neither the routed MoE nor KV-write side stream touches ffn_mx.
        sparse_mqa = SparseMQAScratch.allocate(
            tokens, config, device, world_size=world_size, has_indexer=True,
            context_parallel=context_parallel, dcp_world=dcp_world, remote=remote, buffers=pool,
            dedicated_selected_positions=dedicated_selected_positions,
            include_mxfp8_indexer_q=include_mxfp8_indexer_q,
            include_bf16_indexer_q=include_bf16_indexer_q,
            indexer_q_mx=ffn_mx if include_mxfp8_indexer_q else None,
        )
        pool.reset(0)
        dense_ffn = UngatedMLPScratch.allocate(
            tokens, dim, config.hidden_dim // world_size, device, buffers=pool,
            allocate_w2_mx=allocate_w2_mx, allocate_intermediate=allocate_intermediate,
        )
        reduced_dense_ffn = (
            dense_ffn.output
            if world_size == 1
            else torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device)
        )
        return cls(
            embed_out=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            streams=torch.zeros((tokens, num_streams, dim), dtype=torch.bfloat16, device=device),
            mixer_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            mixer_mx=allocate_mxfp8_activation(tokens, dim, device) if allocate_mxfp8 else None,
            shortcut_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            ffn_in=torch.zeros((tokens, dim), dtype=torch.bfloat16, device=device),
            ffn_mx=ffn_mx,
            final_hidden=final_hidden,
            selected_hidden=selected_hidden,
            local_logits=local_logits,
            logits=logits,
            gdp=gdp,
            sparse_mqa=sparse_mqa,
            dense_ffn=dense_ffn,
            reduced_dense_ffn=reduced_dense_ffn,
            moe=LatentMoEScratch.allocate(
                tokens,
                dim,
                config.moe,
                device,
                world_size=world_size,
                allocate_w2_mx=allocate_w2_mx,
                allocate_intermediate=allocate_intermediate,
                allocate_tiered_scratch=allocate_tiered_scratch,
                allocate_tiered_prefill_acc=allocate_tiered_prefill_acc,
            ),
            overlay_slab=slab,
        )

    def rows(self, tokens: int, *, logit_rows: int | None = None, gather_logits: bool = True) -> DecoderScratch:
        """Return an offset-zero prefix view of this scratch for a smaller token capacity."""
        if type(tokens) is not int or not 0 < tokens <= self.embed_out.shape[0]:
            raise ValueError("DecoderScratch rows exceed allocated capacity")
        same_sel = self.selected_hidden is self.final_hidden
        final_h = self.final_hidden[:tokens]
        if logit_rows is None:
            if same_sel:
                sel_h = final_h
                eff_logit_rows: int | None = tokens
            else:
                sel_h = self.selected_hidden
                eff_logit_rows = None
        else:
            if type(logit_rows) is not int or not 0 < logit_rows <= self.selected_hidden.shape[0]:
                raise ValueError("DecoderScratch logit_rows exceed allocated capacity")
            sel_h = final_h[:logit_rows] if same_sel else self.selected_hidden[:logit_rows]
            eff_logit_rows = logit_rows

        if eff_logit_rows is None:
            local_logits = self.local_logits
            logits = local_logits if not gather_logits else self.logits
        else:
            local_logits = None if self.local_logits is None else self.local_logits[:eff_logit_rows]
            if self.logits is None:
                logits = None
            elif not gather_logits or self.logits is self.local_logits:
                logits = local_logits
            else:
                if eff_logit_rows > self.logits.shape[0]:
                    raise ValueError("DecoderScratch gathered logit_rows exceed allocated full logit capacity")
                logits = self.logits[:eff_logit_rows]

        return DecoderScratch(
            embed_out=self.embed_out[:tokens],
            streams=self.streams[:tokens],
            mixer_in=self.mixer_in[:tokens],
            mixer_mx=None if self.mixer_mx is None else self.mixer_mx.rows(tokens),
            shortcut_in=self.shortcut_in[:tokens],
            ffn_in=self.ffn_in[:tokens],
            ffn_mx=None if self.ffn_mx is None else self.ffn_mx.rows(tokens),
            final_hidden=final_h,
            selected_hidden=sel_h,
            local_logits=local_logits,
            logits=logits,
            gdp=self.gdp.rows(tokens),
            sparse_mqa=self.sparse_mqa.rows(tokens),
            dense_ffn=self.dense_ffn.rows(tokens),
            reduced_dense_ffn=self.reduced_dense_ffn[:tokens],
            moe=self.moe.rows(tokens),
            overlay_slab=self.overlay_slab,
        )

    def split_two_halves(
        self,
        config: Mistral5Config,
        *,
        world_size: int,
        include_mxfp8_gdp_gated: bool,
        include_bf16_gdp_gated: bool,
        allocate_w2_mx: bool,
        allocate_intermediate: bool | None,
        include_mxfp8_indexer_q: bool = False,
        include_bf16_indexer_q: bool = True,
    ) -> tuple[DecoderScratch, DecoderScratch] | None:
        """Carve two strictly disjoint ``tokens // 2`` scratches inside ``self`` with 0 extra VRAM."""
        tokens = int(self.embed_out.shape[0])
        if tokens % 256 != 0 or self.overlay_slab is None:
            return None
        half = tokens // 2
        dim = config.dim
        device = self.embed_out.device

        probe_idx_mx = (
            self.ffn_mx.slice_rows(0, half)
            if (include_mxfp8_indexer_q and self.ffn_mx is not None)
            else None
        )
        probe = _OverlaySlabPool(None)
        GDPScratch.allocate(
            half, dim, config.gdp, device, world_size=world_size, buffers=probe,
            include_mxfp8_gated=include_mxfp8_gdp_gated, include_bf16_gated=include_bf16_gdp_gated,
        )
        probe.reset(0)
        SparseMQAScratch.allocate(
            half, config, device, world_size=world_size, has_indexer=True,
            context_parallel=False, remote=False, buffers=probe,
            dedicated_selected_positions=False,
            include_mxfp8_indexer_q=include_mxfp8_indexer_q,
            include_bf16_indexer_q=include_bf16_indexer_q,
            indexer_q_mx=probe_idx_mx,
        )
        probe.reset(0)
        UngatedMLPScratch.allocate(
            half, dim, config.hidden_dim // world_size, device, buffers=probe,
            allocate_w2_mx=allocate_w2_mx, allocate_intermediate=allocate_intermediate,
        )
        half_slab_bytes = ((max(256, probe.high_water) + 255) // 256) * 256
        if 2 * half_slab_bytes > int(self.overlay_slab.nbytes):
            return None

        halves: list[DecoderScratch] = []
        for idx, (s, e) in enumerate(((0, half), (half, tokens))):
            slab_i = self.overlay_slab[idx * half_slab_bytes : (idx + 1) * half_slab_bytes]
            pool_i = _OverlaySlabPool(slab_i)
            ffn_mx_i = None if self.ffn_mx is None else self.ffn_mx.slice_rows(s, e)
            gdp_i = GDPScratch.allocate(
                half, dim, config.gdp, device, world_size=world_size, buffers=pool_i,
                include_mxfp8_gated=include_mxfp8_gdp_gated, include_bf16_gated=include_bf16_gdp_gated,
            )
            pool_i.reset(0)
            # Each microbatch's Sparse MQA completes strictly before mixer_write_ffn_read
            # writes ffn_mx_i, so aliasing indexer_q_mx onto ffn_mx_i matches DecoderScratch.allocate.
            mqa_i = SparseMQAScratch.allocate(
                half, config, device, world_size=world_size, has_indexer=True,
                context_parallel=False, remote=False, buffers=pool_i,
                dedicated_selected_positions=False,
                include_mxfp8_indexer_q=include_mxfp8_indexer_q,
                include_bf16_indexer_q=include_bf16_indexer_q,
                indexer_q_mx=ffn_mx_i if include_mxfp8_indexer_q else None,
            )
            pool_i.reset(0)
            dense_i = UngatedMLPScratch.allocate(
                half, dim, config.hidden_dim // world_size, device, buffers=pool_i,
                allocate_w2_mx=allocate_w2_mx, allocate_intermediate=allocate_intermediate,
            )
            halves.append(
                DecoderScratch(
                    embed_out=self.embed_out[s:e],
                    streams=self.streams[s:e],
                    mixer_in=self.mixer_in[s:e],
                    mixer_mx=None if self.mixer_mx is None else self.mixer_mx.slice_rows(s, e),
                    shortcut_in=self.shortcut_in[s:e],
                    ffn_in=self.ffn_in[s:e],
                    ffn_mx=ffn_mx_i,
                    final_hidden=self.final_hidden[s:e],
                    selected_hidden=self.final_hidden[s:e],
                    local_logits=None,
                    logits=None,
                    gdp=gdp_i,
                    sparse_mqa=mqa_i,
                    dense_ffn=dense_i,
                    reduced_dense_ffn=self.reduced_dense_ffn[s:e],
                    moe=self.moe.slice_rows(s, e),
                    overlay_slab=slab_i,
                )
            )
        return halves[0], halves[1]


def decoder_weights_support_fused_w2_mxfp8(
    weights: Mistral5Weights,
    device: torch.device | str,
) -> bool:
    """Return True when every dense FFN and shared-expert w2 in ``weights`` supports fused MXFP8."""
    if torch.device(device).type != "cuda":
        return False
    world_size = int(weights.shard.world_size)
    dense_width = int(weights.config.hidden_dim) // world_size
    shared_width = int(weights.config.moe.shared_intermediate_dim) // world_size
    for block in weights.blocks:
        ffn = block.ffn
        if isinstance(ffn, UngatedMLPWeights):
            if not weight_supports_fused_mxfp8(ffn.w2, device, dense_width):
                return False
        elif isinstance(ffn, LatentMoEWeights):
            if not weight_supports_fused_mxfp8(ffn.shared_experts.w2, device, shared_width):
                return False
    return True


def decoder_gdp_gated_scratch_flags(
    weights: Mistral5Weights,
    min_tokens: int,
    max_tokens: int,
    *,
    activation_mode: str,
    session: PreparationSession | None,
    device: torch.device | str | None,
) -> tuple[bool, bool]:
    """Return ``(include_mxfp8_gdp_gated, include_bf16_gdp_gated)`` for a shared decoder scratch."""
    gdp_blocks = [b for b in getattr(weights, "blocks", ()) if b.spec.is_gdp]
    if not gdp_blocks:
        return False, True
    any_mxfp8 = any(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
    all_mxfp8 = all(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
    include_mxfp8 = any_mxfp8 and _should_emit_fused_mxfp8(
        max_tokens,
        activation_mode=activation_mode,
        session=session,
        device=device,
    )
    all_fused = all_mxfp8 and _should_emit_fused_mxfp8(
        min_tokens,
        activation_mode=activation_mode,
        session=session,
        device=device,
    )
    return include_mxfp8, not all_fused


def decoder_indexer_q_scratch_flags(
    weights: Mistral5Weights,
    min_tokens: int,
    max_tokens: int,
    *,
    activation_mode: str,
    session: PreparationSession | None,
    device: torch.device | str | None,
) -> tuple[bool, bool]:
    """Return ``(include_mxfp8_indexer_q, include_bf16_indexer_q)`` for a shared decoder scratch."""
    mqa_blocks = [
        b for b in getattr(weights, "blocks", ())
        if not b.spec.is_gdp and getattr(b.mixer, "indexer", None) is not None
    ]
    if not mqa_blocks or device is None:
        return False, True
    hidden = int(weights.config.dim)
    any_mxfp8 = any(weight_supports_fused_mxfp8(b.mixer.indexer.wq_b, device, hidden) for b in mqa_blocks)
    all_mxfp8 = all(weight_supports_fused_mxfp8(b.mixer.indexer.wq_b, device, hidden) for b in mqa_blocks)
    include_mxfp8 = any_mxfp8 and _should_emit_fused_mxfp8(
        max_tokens,
        activation_mode=activation_mode,
        session=session,
        device=device,
    )
    all_fused = all_mxfp8 and _should_emit_fused_mxfp8(
        min_tokens,
        activation_mode=activation_mode,
        session=session,
        device=device,
    )
    return include_mxfp8, not all_fused


def _decoder_moe_reserve_sms(
    *,
    stream_overlap: bool,
    mode: str,
    device: torch.device,
    collective_sms: int,
) -> int:
    """Return SMs reserved from overlapped routed MoE for collectives and concurrent mixers."""
    if stream_overlap and mode not in ("prefill", "mixed") and device.type == "cuda":
        sm_count = int(get_active_sm_count(device))
        return max(collective_sms, max(4, sm_count // 4))
    return collective_sms


@dataclass
class _PreparedBlock:
    spec: FusedBlockSpec
    mixer: PreparedGDP | PreparedSparseMQA
    gdp_layer_idx: int | None
    mixer_emit_mxfp8: bool
    mixer_write_ffn_read: PreparedWideWriteDualRead | None
    dense_ffn: PreparedUngatedMLP | None
    dense_ffn_all_reduce: PreparedAllReduce | None
    moe: PreparedLatentMoE | None
    ffn_emit_mxfp8: bool
    routed_task: side_streams.Task | None
    end_write_next_read: PreparedWideWriteDualRead | None
    next_emit_mixer_mxfp8: bool
    next_has_shortcut: bool
    steering: LayerSteeringV2 | None = None
    persistent_gdp: PreparedMistral5GdpWoAr | None = None
    persistent_routed: PreparedMistral5RoutedLocal | None = None
    persistent_finish: PreparedMistral5Finish | None = None
    shared_only_mlp: PreparedUngatedMLP | None = None
    routed_ar_task: side_streams.Task | None = None
    mixer_ar_task: side_streams.Task | None = None
    ffn_ar_task: side_streams.Task | None = None


@dataclass
class _DualMicrobatchPrefill:
    """Causal 2 x (tokens // 2) microbatch ping-pong prefill state for PCIe DMA overlap."""

    half: int
    scratch_0: DecoderScratch
    scratch_1: DecoderScratch
    meta_0: Mistral5Metadata
    meta_1: Mistral5Metadata
    entry_read_0: PreparedWideWriteDualRead
    entry_read_1: PreparedWideWriteDualRead
    blocks_0: tuple[_PreparedBlock, ...]
    blocks_1: tuple[_PreparedBlock, ...]
    split_meta_compiled: object
    split_meta_args: tuple[torch.Tensor, ...]
    split_meta_options: dict[str, object]
    all_dma_tasks: tuple[side_streams.Task, ...]

    def close(self) -> None:
        for task in self.all_dma_tasks:
            task.close()
        for blk in (*self.blocks_0, *self.blocks_1):
            if blk.routed_task is not None:
                blk.routed_task.close()
            if hasattr(blk.mixer, "close"):
                blk.mixer.close()


def _should_fuse_moe_all_reduce(
    *,
    world_size: int,
    stream_overlap: bool,
    mode: str,
    tokens: int,
    latent_dim: int,
    hidden: int,
    runtime,
    scratch: LatentMoEScratch,
) -> bool:
    """Return True when routed and shared MoE outputs should share one fused all-reduce.

    Fusing is always beneficial when ``stream_overlap=False`` (serial execution) or during
    small-batch ``decode``/``verify`` steps where routed experts finish before or close to
    the mixer + shared MLP and two back-to-back collectives waste a round-trip barrier per
    layer. On overlapped ``prefill``/``mixed`` steps, keeping ``shared_all_reduce`` separate
    lets the large shared-output reduction overlap with the concurrent routed MoE side stream.
    """
    if world_size <= 1:
        return False
    if stream_overlap and mode in ("prefill", "mixed"):
        return False
    if scratch.fused_ar_in is None or scratch.fused_ar_out is None:
        return False
    return can_fuse_moe_all_reduce(
        world_size=world_size,
        tokens=tokens,
        latent_dim=latent_dim,
        hidden=hidden,
        runtime=runtime,
    )


def decoder_weights_have_mxfp8_inputs(weights: Mistral5Weights) -> bool:
    """Return True when any decoder mixer or FFN block consumes MXFP8 input projections."""
    for block in weights.blocks:
        if block.spec.is_sparse_mqa:
            if _is_mxfp8_weight(block.mixer.qkv_proj):
                return True
        elif _is_mxfp8_weight(block.mixer.wqkv_gate):
            return True
        if block.spec.is_dense_ffn and block.ffn is not None and _is_mxfp8_weight(block.ffn.w1):
            return True
        if (
            block.spec.is_moe
            and isinstance(block.ffn, LatentMoEWeights)
            and _is_mxfp8_weight(block.ffn.shared_experts.w1)
        ):
            return True
    return False


def decoder_weights_have_tiered_moe(weights: Mistral5Weights) -> bool:
    """Return True when any decoder MoE block uses offloaded tiered MoE scales."""
    return any(
        block.spec.is_moe
        and isinstance(block.ffn, LatentMoEWeights)
        and bool(getattr(block.ffn.experts, "_is_offloaded_layer_scales", False))
        for block in weights.blocks
    )


def decoder_needs_tiered_prefill_acc(
    weights: Mistral5Weights,
    tokens: int,
    *,
    mode: str = "decode",
) -> bool:
    """Return True when offloaded MoE blocks will enter bound tiled prefill for ``tokens``."""
    if not decoder_weights_have_tiered_moe(weights):
        return False
    if mode == "prefill":
        return True
    for block in weights.blocks:
        if (
            block.spec.is_moe
            and isinstance(block.ffn, LatentMoEWeights)
            and bool(getattr(block.ffn.experts, "_is_offloaded_layer_scales", False))
        ):
            rt = getattr(block.ffn.experts, "runtime", None)
            cfg = getattr(rt, "config", None)
            if cfg is not None:
                top_k = weights.config.moe.num_experts_per_tok
                max_decode_tokens = getattr(cfg, "max_decode_tokens", 8)
                return (tokens * top_k > cfg.s_active_decode) or (tokens > max_decode_tokens)
    return tokens > 8


def _is_mxfp8_weight(weight) -> bool:
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    return isinstance(weight, MXFP8LinearWeight)


def _steer_residual_update(
    output: torch.Tensor,
    steering: LayerSteeringV2,
    token_scale: torch.Tensor,
) -> torch.Tensor:
    """Apply schema-v2 subspace steering in place to a single-consumer residual writer scratch buffer.

    Mutates ``output`` in place (contiguous ``[tokens, dim]`` scratch disjoint from
    steering operands) so eager CUDA graph capture allocates zero extra ``graph_pool``
    buffers and rows with ``token_scale == 0.0`` perform a bit-exact zero-copy passthrough.
    """
    return project_subspace_steering(
        output,
        steering.basis,
        steering.strength,
        token_scale,
        read_input=output if steering.read_basis is not None else None,
        read_basis=steering.read_basis,
        inplace=True,
    )


class PreparedMistral5Decoder:
    """Prepared Mistral 5 backbone decoder with Shortcut MoE side-stream overlap.

    Executes:
      ``tok_embeddings`` -> ``expand_embedding`` -> fused wide-residual blocks
      (GDP and Sparse MQA/DSA mixers paired with dense FFNs, mixer-only layers,
      or Shortcut Latent MoEs) -> ``readout_norm`` -> FP32 ``lm_head``.

    When ``stream_overlap=True``, Shortcut MoE blocks launch their routed MoE
    branch on a dedicated non-blocking CUDA side stream (``mistral5-shortcut-moe``)
    backed by an isolated ``moe_workspace`` while the main stream concurrently runs
    the mixer, mixer-to-FFN wide-residual transition, and post-mixer shared expert.
    In TP > 1, the side stream executes the collective-free rank-local routed path
    and joins before the latent-width routed all-reduce on the main stream.
    """

    def __init__(
        self,
        weights: Mistral5Weights,
        pool: Mistral5StatePool,
        metadata: Mistral5Metadata,
        *,
        mode: str,
        session: PreparationSession,
        workspace: ScratchArena,
        moe_workspace: ScratchArena | None = None,
        scratch: DecoderScratch | None = None,
        name: str = "mistral5",
        stream_overlap: bool = True,
        max_width: int = 1,
        checkpoint_export: bool = False,
        gdp_records: GDPMultiLayerRecords | None = None,
        mixed_gdp_partitions: MixedGDPPartitions | None = None,
        compute_logits: bool = True,
        gather_logits: bool = True,
        activation_mode: str = "auto",
        indexer_supertile_k: int = 0,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        context: ContextParallel | None = None,
    ) -> None:
        if mode not in ("prefill", "decode", "verify", "mixed"):
            raise ValueError(
                f"PreparedMistral5Decoder mode must be 'prefill', 'decode', 'verify', or 'mixed', got {mode!r}"
            )
        if (mode == "mixed") != (mixed_gdp_partitions is not None):
            raise ValueError("PreparedMistral5Decoder mode='mixed' requires mixed_gdp_partitions and vice versa")
        if not isinstance(workspace, ScratchArena):
            raise TypeError("PreparedMistral5Decoder requires workspace to be a ScratchArena")
        if stream_overlap:
            if moe_workspace is None or moe_workspace is workspace:
                raise ValueError(
                    "stream_overlap=True requires a dedicated moe_workspace ScratchArena distinct from workspace"
                )
        else:
            moe_workspace = workspace if moe_workspace is None else moe_workspace

        config = weights.config
        self.config = config
        self.weights = weights
        self.pool = pool
        self.metadata = metadata
        self.mode = mode
        self.device = metadata.token_ids.device
        self.tokens = int(metadata.token_ids.numel())
        if weights.steering is not None:
            if metadata.steering_scale is None:
                raise ValueError("steering-enabled Mistral 5 decoder requires metadata.steering_scale")
            if (
                metadata.steering_scale.shape != (self.tokens, 1)
                or metadata.steering_scale.dtype != torch.float32
                or metadata.steering_scale.device != self.device
            ):
                raise ValueError(
                    f"metadata.steering_scale must be FP32 {(self.tokens, 1)} on {self.device}, "
                    f"got {metadata.steering_scale.dtype} {tuple(metadata.steering_scale.shape)} "
                    f"on {metadata.steering_scale.device}"
                )
        self.stream_overlap = bool(stream_overlap)
        self.compute_logits = bool(compute_logits)
        self.gather_logits = bool(gather_logits)
        self.gdp_records = gdp_records
        self.world_size = 1 if runtime is None else int(getattr(runtime, "world_size", 1))
        if self.world_size != weights.shard.world_size:
            raise ValueError(
                f"Decoder runtime world_size={self.world_size} disagrees with weights shard TP={weights.shard.world_size}"
            )
        self.context = context
        all_mqa_have_indexer = all(
            getattr(b.mixer, "indexer", None) is not None
            for b in weights.blocks
            if b.spec.is_sparse_mqa
        )
        use_dcp_recon = supports_dcp_prefill_recon(
            context,
            fp8_kv_cache=bool(getattr(config.dsa, "fp8_kv_cache", False)),
            mode=mode,
            shared_page_table=bool(metadata.sparse_mqa.shared_page_table),
            has_indexer=all_mqa_have_indexer,
        )
        self.use_dcp_recon = use_dcp_recon
        collective_sms = _collective_reserve_sms(runtime) if (self.stream_overlap and self.world_size > 1) else 0
        if self.stream_overlap and context is not None and not use_dcp_recon:
            collective_sms = max(
                collective_sms,
                _collective_reserve_sms(context.heads),
                _collective_reserve_sms(context.candidates),
            )
        if collective_sms > 0 and isinstance(moe_workspace, ScratchArena):
            moe_workspace.require_reserve_sms(collective_sms)
        # During decode/verify, persistent routed MoE is memory-bandwidth-bound while
        # concurrent mixer kernels need SM headroom to avoid CTA starvation & L2 thrashing.
        moe_reserve_sms = (
            collective_sms
            if decoder_weights_have_tiered_moe(weights)
            else _decoder_moe_reserve_sms(
                stream_overlap=self.stream_overlap,
                mode=self.mode,
                device=self.device,
                collective_sms=collective_sms,
            )
        )

        allocate_w2_mx = (
            workspace is not None
            and decoder_weights_support_fused_w2_mxfp8(weights, self.device)
            and uses_quantized_dense_activation(
                self.tokens,
                activation_mode=activation_mode,
                session=session,
                device=self.device,
            )
        )
        any_mxfp8 = decoder_weights_have_mxfp8_inputs(weights)
        has_tiered_moe = decoder_weights_have_tiered_moe(weights)
        logit_rows = None if metadata.logit_row_indices is None else int(metadata.logit_row_indices.numel())
        use_fused_mxfp8 = _should_emit_fused_mxfp8(
            self.tokens,
            activation_mode=activation_mode,
            session=session,
            device=self.device,
        )
        gdp_blocks = [b for b in weights.blocks if b.spec.is_gdp]
        use_mxfp8_gdp_wo = (
            use_fused_mxfp8
            and workspace is not None
            and any(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
        )
        all_gdp_wo_mxfp8 = (
            use_mxfp8_gdp_wo
            and bool(gdp_blocks)
            and all(_is_mxfp8_weight(b.mixer.wo) for b in gdp_blocks)
        )
        if scratch is None and workspace is not None:
            use_mxfp8_idx_q, use_bf16_idx_q = decoder_indexer_q_scratch_flags(
                weights,
                self.tokens,
                self.tokens,
                activation_mode=activation_mode,
                session=session,
                device=self.device,
            )
        else:
            use_mxfp8_idx_q, use_bf16_idx_q = False, True
        self.scratch = (
            DecoderScratch.allocate(
                self.tokens,
                config,
                self.device,
                world_size=self.world_size,
                logit_rows=logit_rows,
                compute_logits=compute_logits,
                context_parallel=(context is not None and not use_dcp_recon),
                dcp_world=1 if (context is None or use_dcp_recon) else context.shards.world,
                remote=False if context is None else context.remote,
                allocate_w2_mx=allocate_w2_mx,
                gather_logits=self.gather_logits,
                include_mxfp8_gdp_gated=use_mxfp8_gdp_wo,
                include_bf16_gdp_gated=not all_gdp_wo_mxfp8,
                include_mxfp8_indexer_q=use_mxfp8_idx_q,
                include_bf16_indexer_q=use_bf16_idx_q,
                allocate_mxfp8=any_mxfp8,
                allocate_tiered_scratch=has_tiered_moe,
                allocate_tiered_prefill_acc=decoder_needs_tiered_prefill_acc(weights, self.tokens, mode=mode),
                dedicated_selected_positions=pool.include_donor_indices,
            )
            if scratch is None
            else scratch
        )
        if pool.include_donor_indices and self.scratch.overlay_slab is not None:
            idx_scratch = self.scratch.sparse_mqa.indexer
            if idx_scratch is not None:
                sel = idx_scratch.selected_positions
                slab = self.scratch.overlay_slab
                if (
                    sel.device.type != "meta"
                    and slab.device.type != "meta"
                    and sel.device == slab.device
                    and sel.numel() > 0
                    and slab.numel() > 0
                ):
                    sel_start = sel.data_ptr()
                    sel_end = sel_start + sel.numel() * sel.element_size()
                    slab_start = slab.data_ptr()
                    slab_end = slab_start + slab.nbytes
                    if sel_start < slab_end and slab_start < sel_end:
                        raise ValueError(
                            "PreparedMistral5Decoder with pool.include_donor_indices=True requires "
                            "DecoderScratch allocated with dedicated_selected_positions=True"
                        )
        if any_mxfp8 and (self.scratch.mixer_mx is None or self.scratch.ffn_mx is None):
            raise ValueError("PreparedMistral5Decoder with MXFP8 weights requires mixer_mx and ffn_mx scratch")

        # Embedding lookup and pre-warmed 3-stream expansion.
        self.embedding = PreparedEmbedding(
            weights.embedding,
            metadata.token_ids,
            self.scratch.embed_out,
            session=session,
            name=f"{name}.embedding",
            num_rows=metadata.gdp.num_tokens,
        )
        use_pdl = supports_triton_pdl(self.device)
        expand_block = triton.next_power_of_2(config.dim)
        self._expand_grid = (self.tokens, 1, 1)
        self._expand_options = dict(
            HIDDEN_SIZE=config.dim,
            NUM_STREAMS=config.wide_residual.num_residuals,
            BLOCK_SIZE=expand_block,
            ENABLE_PDL=use_pdl,
            num_warps=_num_warps_for_block(expand_block, self.tokens),
        )
        if use_pdl:
            self._expand_options["launch_pdl"] = True
        self._expand_compiled = prepare_triton(
            _expand_embedding_kernel,
            (
                self.scratch.embed_out,
                self.scratch.streams,
                int(self.scratch.embed_out.stride(0)),
                int(self.scratch.streams.stride(0)),
                int(self.scratch.streams.stride(1)),
            ),
            self._expand_grid,
            **self._expand_options,
        ).compiled

        self._gather_compiled = None
        if metadata.logit_row_indices is not None:
            gather_block = triton.next_power_of_2(config.dim)
            self._gather_grid = (int(metadata.logit_row_indices.numel()), 1, 1)
            self._gather_options = dict(
                src_row_stride=int(self.scratch.final_hidden.stride(0)),
                dst_row_stride=int(self.scratch.selected_hidden.stride(0)),
                SRC_ROWS=self.tokens,
                HIDDEN=config.dim,
                BLOCK=gather_block,
                ENABLE_PDL=use_pdl,
                num_warps=_num_warps_for_block(gather_block),
            )
            if use_pdl:
                self._gather_options["launch_pdl"] = True
            self._gather_compiled = prepare_triton(
                _gather_rows_bf16_kernel,
                (
                    self.scratch.final_hidden,
                    metadata.logit_row_indices,
                    self.scratch.selected_hidden,
                ),
                self._gather_grid,
                **self._gather_options,
            ).compiled

        def _block_mixer_emit_mxfp8(block_w: BlockWeights) -> bool:
            if not use_fused_mxfp8:
                return False
            if block_w.spec.is_sparse_mqa:
                return _is_mxfp8_weight(block_w.mixer.qkv_proj)
            return _is_mxfp8_weight(block_w.mixer.wqkv_gate)

        def _block_shortcut_read(block_w: BlockWeights) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            if block_w.spec.is_moe and block_w.spec.has_shortcut_moe:
                assert isinstance(block_w.ffn, LatentMoEWeights)
                return block_w.ffn.shortcut_read_logit, block_w.ffn.shortcut_norm
            return None, None

        max_forget = config.wide_residual.max_forget
        eps = config.norm_eps
        num_blocks = len(weights.blocks)
        if num_blocks == 0:
            raise ValueError("Mistral5Weights must contain at least one decoder block")

        first_block = weights.blocks[0]
        first_sc_logit, first_sc_norm = _block_shortcut_read(first_block)
        self._first_emit_mixer_mxfp8 = _block_mixer_emit_mxfp8(first_block)
        self._first_has_shortcut = first_sc_logit is not None
        self.entry_read = PreparedWideWriteDualRead(
            self.scratch.streams,
            first_block.attention_connection.read_logit,
            first_block.attention_norm,
            max_forget=max_forget,
            eps_1=eps,
            store_normed_1=True,
            emit_mxfp8_1=self._first_emit_mixer_mxfp8,
            read_logit_2=first_sc_logit,
            norm_weight_2=first_sc_norm,
            eps_2=eps,
            store_normed_2=True,
            emit_mxfp8_2=False,
            write_scale_rows=False,
        )

        mqa_mode = "prefill" if mode in ("prefill", "mixed") else "decode"
        def _up_proj_cols(ffn) -> int | None:
            up_w = getattr(ffn, "routed_expert_up_proj", None)
            if up_w is None:
                return None
            if isinstance(up_w, torch.Tensor):
                return int(up_w.shape[1])
            weight = getattr(up_w, "weight", None)
            values = None if weight is None else getattr(weight, "values", None)
            return None if values is None else int(values.shape[1])

        moe_blocks = [b for b in weights.blocks if b.spec.is_moe]
        all_moe_k_sharded = bool(moe_blocks) and all(
            (cols := _up_proj_cols(b.ffn)) is not None and cols < config.moe.expert_latent_dim
            for b in moe_blocks
        )
        dual_halves: tuple[DecoderScratch, DecoderScratch] | None = None
        if (
            mode == "prefill"
            and self.stream_overlap
            and self.world_size > 1
            and _dma(runtime)
            and (context is None or use_dcp_recon)
            and (not checkpoint_export)
            and (not has_tiered_moe)
            and (not pool.include_donor_indices)
            and metadata.sparse_mqa.shared_page_table
            and int(metadata.gdp.state_slot_ids.shape[0]) == 1
            and self.tokens >= 2 * DMA_PREFILL_TOKENS
            and (self.tokens % 256 == 0)
            and all_moe_k_sharded
        ):
            idx_scratch = self.scratch.sparse_mqa.indexer
            dual_halves = self.scratch.split_two_halves(
                config,
                world_size=self.world_size,
                include_mxfp8_gdp_gated=(self.scratch.gdp.gated_mx is not None),
                include_bf16_gdp_gated=(self.scratch.gdp.gated is not None),
                allocate_w2_mx=(self.scratch.dense_ffn.w2_mx is not None),
                allocate_intermediate=(self.scratch.dense_ffn.intermediate is not None),
                include_mxfp8_indexer_q=(idx_scratch is not None and idx_scratch.q_mx is not None),
                include_bf16_indexer_q=(idx_scratch is None or idx_scratch.q_normed is not None),
            )

        self._dual_mb: _DualMicrobatchPrefill | None = None
        if dual_halves is not None:
            s0, s1 = dual_halves
            half = self.tokens // 2
            m0_gdp = GDPMetadata.allocate(1, self.device, checkpoint_export=False)
            m1_gdp = GDPMetadata.allocate(1, self.device, checkpoint_export=False)
            has_aw = metadata.sparse_mqa.active_width is not None
            m0_aw = torch.zeros((1,), dtype=torch.int32, device=self.device) if has_aw else None
            m1_aw = torch.zeros((1,), dtype=torch.int32, device=self.device) if has_aw else None
            has_recon_bounds = use_dcp_recon
            m0_s_sp = torch.zeros((1,), dtype=torch.int32, device=self.device) if has_recon_bounds else None
            m0_e_sp = torch.zeros((1,), dtype=torch.int32, device=self.device) if has_recon_bounds else None
            m1_s_sp = torch.zeros((1,), dtype=torch.int32, device=self.device) if has_recon_bounds else None
            m1_e_sp = torch.zeros((1,), dtype=torch.int32, device=self.device) if has_recon_bounds else None
            m0_mqa = SparseMQAMetadata(
                page_table=metadata.sparse_mqa.page_table,
                token_page_table=metadata.sparse_mqa.token_page_table[:half],
                request_ids=metadata.sparse_mqa.request_ids[:half],
                positions=metadata.sparse_mqa.positions[:half],
                slots=metadata.sparse_mqa.slots[:half],
                cache_lengths=metadata.sparse_mqa.cache_lengths[:half],
                active_width=m0_aw,
                local_positions=(
                    None if metadata.sparse_mqa.local_positions is None else metadata.sparse_mqa.local_positions[:half]
                ),
                recon_start_sp=m0_s_sp,
                recon_end_sp=m0_e_sp,
            )
            m1_mqa = SparseMQAMetadata(
                page_table=metadata.sparse_mqa.page_table,
                token_page_table=metadata.sparse_mqa.token_page_table[half:],
                request_ids=metadata.sparse_mqa.request_ids[half:],
                positions=metadata.sparse_mqa.positions[half:],
                slots=metadata.sparse_mqa.slots[half:],
                cache_lengths=metadata.sparse_mqa.cache_lengths[half:],
                active_width=m1_aw,
                local_positions=(
                    None if metadata.sparse_mqa.local_positions is None else metadata.sparse_mqa.local_positions[half:]
                ),
                recon_start_sp=m1_s_sp,
                recon_end_sp=m1_e_sp,
            )
            meta_0 = Mistral5Metadata(
                token_ids=metadata.token_ids[:half],
                gdp=m0_gdp,
                sparse_mqa=m0_mqa,
                logit_row_indices=None,
                steering_scale=None if metadata.steering_scale is None else metadata.steering_scale[:half],
            )
            meta_1 = Mistral5Metadata(
                token_ids=metadata.token_ids[half:],
                gdp=m1_gdp,
                sparse_mqa=m1_mqa,
                logit_row_indices=None,
                steering_scale=None if metadata.steering_scale is None else metadata.steering_scale[half:],
            )
            src_aw_arg = metadata.sparse_mqa.active_width if has_aw else metadata.gdp.num_tokens
            m0_aw_arg = m0_aw if m0_aw is not None else m0_gdp.num_tokens
            m1_aw_arg = m1_aw if m1_aw is not None else m1_gdp.num_tokens
            m0_s_arg = m0_s_sp if m0_s_sp is not None else m0_gdp.num_tokens
            m0_e_arg = m0_e_sp if m0_e_sp is not None else m0_gdp.num_tokens
            m1_s_arg = m1_s_sp if m1_s_sp is not None else m1_gdp.num_tokens
            m1_e_arg = m1_e_sp if m1_e_sp is not None else m1_gdp.num_tokens
            split_meta_args = (
                metadata.gdp.state_slot_ids,
                metadata.gdp.state_is_fresh.view(torch.uint8),
                metadata.gdp.num_accepted_tokens,
                metadata.gdp.initial_state_indices,
                metadata.gdp.final_state_indices,
                metadata.gdp.num_seqs,
                metadata.gdp.num_tokens,
                src_aw_arg,
                metadata.sparse_mqa.positions,
                m0_gdp.query_start_loc,
                m0_gdp.state_slot_ids,
                m0_gdp.state_is_fresh.view(torch.uint8),
                m0_gdp.num_accepted_tokens,
                m0_gdp.initial_state_indices,
                m0_gdp.final_state_indices,
                m0_gdp.num_seqs,
                m0_gdp.num_tokens,
                m0_aw_arg,
                m0_s_arg,
                m0_e_arg,
                m1_gdp.query_start_loc,
                m1_gdp.state_slot_ids,
                m1_gdp.state_is_fresh.view(torch.uint8),
                m1_gdp.num_accepted_tokens,
                m1_gdp.initial_state_indices,
                m1_gdp.final_state_indices,
                m1_gdp.num_seqs,
                m1_gdp.num_tokens,
                m1_aw_arg,
                m1_s_arg,
                m1_e_arg,
            )
            sp_tok = PAGE_TOKENS if not has_recon_bounds else (context.shards.page_tokens if context is not None else PAGE_TOKENS)
            max_sp = int(context.recon_buffer.max_superpages) if (has_recon_bounds and context is not None and context.recon_buffer is not None) else 1
            split_meta_opts = dict(
                HALF=half,
                HAS_ACTIVE_WIDTH=has_aw,
                HAS_RECON_BOUNDS=has_recon_bounds,
                SP_TOK=sp_tok,
                MAX_SP=max_sp,
                num_warps=1,
            )
            split_meta_compiled = prepare_triton(
                _split_single_seq_gdp_meta_kernel,
                split_meta_args,
                (1, 1, 1),
                **split_meta_opts,
            ).compiled

            entry_read_0 = PreparedWideWriteDualRead(
                s0.streams,
                first_block.attention_connection.read_logit,
                first_block.attention_norm,
                max_forget=max_forget,
                eps_1=eps,
                store_normed_1=True,
                emit_mxfp8_1=self._first_emit_mixer_mxfp8,
                read_logit_2=first_sc_logit,
                norm_weight_2=first_sc_norm,
                eps_2=eps,
                store_normed_2=True,
                emit_mxfp8_2=False,
                write_scale_rows=False,
            )
            entry_read_1 = PreparedWideWriteDualRead(
                s1.streams,
                first_block.attention_connection.read_logit,
                first_block.attention_norm,
                max_forget=max_forget,
                eps_1=eps,
                store_normed_1=True,
                emit_mxfp8_1=self._first_emit_mixer_mxfp8,
                read_logit_2=first_sc_logit,
                norm_weight_2=first_sc_norm,
                eps_2=eps,
                store_normed_2=True,
                emit_mxfp8_2=False,
                write_scale_rows=False,
            )
            all_dma_tasks: list[side_streams.Task] = []

            def _reg_dma_ar(ar_op: PreparedAllReduce) -> side_streams.Task:
                def _run_ar(inputs, outputs, _op=ar_op):
                    _op(inputs[0], outputs[0])
                t = side_streams.register(_run_ar, "mistral5-prefill-dma", self.device, high_priority=True)
                all_dma_tasks.append(t)
                return t

            def _build_mb_blocks(
                mb_tag: str,
                mb_scratch: DecoderScratch,
                mb_meta: Mistral5Metadata,
            ) -> tuple[list[_PreparedBlock], list[int]]:
                mb_mixer_mx_rows = (
                    None
                    if (not use_fused_mxfp8 or mb_scratch.mixer_mx is None)
                    else mb_scratch.mixer_mx.as_mxfp8_rows()
                )
                mb_ffn_mx_rows = (
                    None
                    if (not use_fused_mxfp8 or mb_scratch.ffn_mx is None)
                    else mb_scratch.ffn_mx.as_mxfp8_rows()
                )
                mb_blocks: list[_PreparedBlock] = []
                mb_gdp_indices: list[int] = []
                mb_gdp_cnt = 0
                for idx, block_w in enumerate(weights.blocks):
                    spec = block_w.spec
                    b_prefix = f"{name}.{mb_tag}.block{idx}"
                    mixer_emit_mxfp8 = _block_mixer_emit_mxfp8(block_w)
                    block_steering = None if weights.steering is None else weights.steering.layers.get(spec.block_idx)
                    if idx + 1 < num_blocks:
                        next_w = weights.blocks[idx + 1]
                        next_read_logit_1 = next_w.attention_connection.read_logit
                        next_norm_1 = next_w.attention_norm
                        next_emit_mxfp8 = _block_mixer_emit_mxfp8(next_w)
                        next_sc_logit, next_sc_norm = _block_shortcut_read(next_w)
                    else:
                        next_read_logit_1 = weights.readout_logit
                        next_norm_1 = weights.norm
                        next_emit_mxfp8 = False
                        next_sc_logit, next_sc_norm = None, None
                    ffn_emit_mxfp8 = False
                    if spec.has_ffn:
                        if spec.is_dense_ffn:
                            assert block_w.ffn is not None
                            ffn_emit_mxfp8 = use_fused_mxfp8 and _is_mxfp8_weight(block_w.ffn.w1)
                        else:
                            assert isinstance(block_w.ffn, LatentMoEWeights)
                            ffn_emit_mxfp8 = use_fused_mxfp8 and _is_mxfp8_weight(block_w.ffn.shared_experts.w1)
                    if spec.is_gdp:
                        g_idx: int | None = mb_gdp_cnt
                        mb_gdp_cnt += 1
                        mb_gdp_indices.append(spec.block_idx)
                        mx: PreparedGDP | PreparedSparseMQA = PreparedGDP(
                            block_w.mixer,
                            config.gdp,
                            mb_scratch.mixer_in,
                            mb_scratch.gdp,
                            pool.gdp(spec.block_idx),
                            mb_meta.gdp,
                            mode="prefill",
                            session=session,
                            name=f"{b_prefix}.gdp",
                            norm_eps=eps,
                            max_width=max_width,
                            checkpoint_export=False,
                            workspace=workspace,
                            encoded=mb_mixer_mx_rows if mixer_emit_mxfp8 else None,
                            activation_mode=activation_mode,
                            runtime=runtime,
                            coordinator=coordinator,
                        )
                    else:
                        g_idx = None
                        mx = PreparedSparseMQA(
                            block_w.mixer,
                            config,
                            mb_scratch.mixer_in,
                            mb_scratch.sparse_mqa,
                            pool.sparse_mqa(spec.block_idx),
                            mb_meta.sparse_mqa,
                            mode="prefill",
                            session=session,
                            name=f"{b_prefix}.sparse_mqa",
                            workspace=workspace,
                            dsa=config.dsa,
                            encoded=mb_mixer_mx_rows if mixer_emit_mxfp8 else None,
                            activation_mode=activation_mode,
                            indexer_supertile_k=indexer_supertile_k,
                            runtime=runtime,
                            coordinator=coordinator,
                            context=context if use_dcp_recon else None,
                            stream_overlap=self.stream_overlap,
                        )
                    assert mx.all_reduce is not None
                    mixer_ar_task = _reg_dma_ar(mx.all_reduce)

                    mwr: PreparedWideWriteDualRead | None = None
                    df: PreparedUngatedMLP | None = None
                    df_ar: PreparedAllReduce | None = None
                    ml: PreparedLatentMoE | None = None
                    routed_ar_t: side_streams.Task | None = None
                    ffn_ar_t: side_streams.Task | None = None
                    if spec.has_ffn:
                        assert block_w.ffn_norm is not None and block_w.ffn_connection is not None
                        mwr = PreparedWideWriteDualRead(
                            mb_scratch.streams,
                            block_w.ffn_connection.read_logit,
                            block_w.ffn_norm,
                            update=mb_scratch.gdp.reduced_output if spec.is_gdp else mb_scratch.sparse_mqa.reduced_output,
                            write_logit=block_w.attention_connection.write_logit,
                            retention_logit=block_w.attention_connection.retention_logit,
                            max_forget=max_forget,
                            eps_1=eps,
                            store_normed_1=not ffn_emit_mxfp8,
                            emit_mxfp8_1=ffn_emit_mxfp8,
                            write_scale_rows=False,
                        )
                        if spec.is_dense_ffn:
                            assert block_w.ffn is not None
                            df = PreparedUngatedMLP(
                                mb_scratch.ffn_in,
                                block_w.ffn.w1,
                                block_w.ffn.w2,
                                mb_scratch.dense_ffn.projected,
                                mb_scratch.dense_ffn.intermediate,
                                mb_scratch.dense_ffn.output,
                                session=session,
                                name=f"{b_prefix}.dense_ffn",
                                workspace=workspace,
                                clamp_scale=config.squared_relu_tanh_clamp_scale,
                                activation_mode=activation_mode,
                                encoded=mb_ffn_mx_rows if ffn_emit_mxfp8 else None,
                                w2_mx=mb_scratch.dense_ffn.w2_mx,
                            )
                            df_ar = PreparedAllReduce(
                                mb_scratch.dense_ffn.output,
                                mb_scratch.reduced_dense_ffn,
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=f"{b_prefix}.dense_ffn.all_reduce",
                            )
                            ffn_ar_t = _reg_dma_ar(df_ar)
                        else:
                            assert isinstance(block_w.ffn, LatentMoEWeights)
                            ml = PreparedLatentMoE(
                                block_w.ffn,
                                config.moe,
                                mb_scratch.shortcut_in,
                                mb_scratch.ffn_in,
                                mb_scratch.moe,
                                session=session,
                                name=f"{b_prefix}.moe",
                                routed_workspace=workspace,
                                shared_workspace=workspace,
                                clamp_scale=config.squared_relu_tanh_clamp_scale,
                                norm_eps=eps,
                                num_valid_tokens=mb_meta.gdp.num_tokens,
                                shared_encoded=mb_ffn_mx_rows if ffn_emit_mxfp8 else None,
                                activation_mode=activation_mode,
                                reserve_sms=moe_reserve_sms,
                                runtime=runtime,
                                coordinator=coordinator,
                                shard=weights.shard,
                            )
                            assert ml.routed_all_reduce is not None and ml.shared_all_reduce is not None
                            routed_ar_t = _reg_dma_ar(ml.routed_all_reduce)
                            ffn_ar_t = _reg_dma_ar(ml.shared_all_reduce)
                    if spec.is_moe:
                        assert block_w.ffn_connection is not None
                        e_conn = block_w.ffn_connection
                        e_upd = mb_scratch.moe.reduced_shared_output
                    elif spec.is_dense_ffn:
                        assert block_w.ffn_connection is not None
                        e_conn = block_w.ffn_connection
                        e_upd = mb_scratch.reduced_dense_ffn
                    else:
                        e_conn = block_w.attention_connection
                        e_upd = mb_scratch.gdp.reduced_output if spec.is_gdp else mb_scratch.sparse_mqa.reduced_output
                    end_wr = PreparedWideWriteDualRead(
                        mb_scratch.streams,
                        next_read_logit_1,
                        next_norm_1,
                        update=e_upd,
                        extra_update=None,
                        write_logit=e_conn.write_logit,
                        retention_logit=e_conn.retention_logit,
                        max_forget=max_forget,
                        eps_1=eps,
                        store_normed_1=True,
                        emit_mxfp8_1=next_emit_mxfp8,
                        read_logit_2=next_sc_logit,
                        norm_weight_2=next_sc_norm,
                        eps_2=eps,
                        store_normed_2=True,
                        emit_mxfp8_2=False,
                        write_scale_rows=False,
                        store_streams=True,
                    )
                    mb_blocks.append(
                        _PreparedBlock(
                            spec=spec,
                            mixer=mx,
                            gdp_layer_idx=g_idx,
                            mixer_emit_mxfp8=mixer_emit_mxfp8,
                            mixer_write_ffn_read=mwr,
                            dense_ffn=df,
                            dense_ffn_all_reduce=df_ar,
                            moe=ml,
                            ffn_emit_mxfp8=ffn_emit_mxfp8,
                            routed_task=None,
                            end_write_next_read=end_wr,
                            next_emit_mixer_mxfp8=next_emit_mxfp8,
                            next_has_shortcut=next_sc_logit is not None,
                            steering=block_steering,
                            routed_ar_task=routed_ar_t,
                            mixer_ar_task=mixer_ar_task,
                            ffn_ar_task=ffn_ar_t,
                        )
                    )
                return mb_blocks, mb_gdp_indices

            blocks_0, gdp_block_indices = _build_mb_blocks("mb0", s0, meta_0)
            blocks_1, _ = _build_mb_blocks("mb1", s1, meta_1)
            self._dual_mb = _DualMicrobatchPrefill(
                half=half,
                scratch_0=s0,
                scratch_1=s1,
                meta_0=meta_0,
                meta_1=meta_1,
                entry_read_0=entry_read_0,
                entry_read_1=entry_read_1,
                blocks_0=tuple(blocks_0),
                blocks_1=tuple(blocks_1),
                split_meta_compiled=split_meta_compiled,
                split_meta_args=split_meta_args,
                split_meta_options=split_meta_opts,
                all_dma_tasks=tuple(all_dma_tasks),
            )
            prepared_blocks = blocks_0
            gdp_verify_plan = None
        else:
            mixer_mx_rows = (
                None
                if (not use_fused_mxfp8 or self.scratch.mixer_mx is None)
                else self.scratch.mixer_mx.as_mxfp8_rows()
            )
            ffn_mx_rows = (
                None
                if (not use_fused_mxfp8 or self.scratch.ffn_mx is None)
                else self.scratch.ffn_mx.as_mxfp8_rows()
            )

            prepared_blocks = []
            gdp_block_indices = []
            gdp_verify_plan = None
            gdp_counter = 0
            local_sync_pool: dict[tuple, torch.Tensor] = {}

            for idx, block_w in enumerate(weights.blocks):
                spec = block_w.spec
                block_prefix = f"{name}.block{idx}"
                mixer_emit_mxfp8 = _block_mixer_emit_mxfp8(block_w)
                block_steering = None if weights.steering is None else weights.steering.layers.get(spec.block_idx)

                # Determine next block's read targets up front so persistent_gdp (GDP-only) and
                # persistent_finish (MoE) can fuse end-of-block WideRes directly.
                if idx + 1 < num_blocks:
                    next_w = weights.blocks[idx + 1]
                    next_read_logit_1 = next_w.attention_connection.read_logit
                    next_norm_1 = next_w.attention_norm
                    next_emit_mxfp8 = _block_mixer_emit_mxfp8(next_w)
                    next_sc_logit, next_sc_norm = _block_shortcut_read(next_w)
                else:
                    next_read_logit_1 = weights.readout_logit
                    next_norm_1 = weights.norm
                    next_emit_mxfp8 = False
                    next_sc_logit, next_sc_norm = None, None

                ffn_emit_mxfp8 = False
                if spec.has_ffn:
                    if spec.is_dense_ffn:
                        assert block_w.ffn is not None
                        ffn_emit_mxfp8 = use_fused_mxfp8 and _is_mxfp8_weight(block_w.ffn.w1)
                    else:
                        assert isinstance(block_w.ffn, LatentMoEWeights)
                        ffn_emit_mxfp8 = use_fused_mxfp8 and _is_mxfp8_weight(block_w.ffn.shared_experts.w1)

                persistent_gdp: PreparedMistral5GdpWoAr | None = None
                if spec.is_gdp:
                    gdp_layer_idx = gdp_counter
                    gdp_counter += 1
                    gdp_block_indices.append(spec.block_idx)
                    layer_rec = None if gdp_records is None else gdp_records.layer(gdp_layer_idx)
                    gdp_uses_mx_gated = (
                        use_mxfp8_gdp_wo
                        and _is_mxfp8_weight(block_w.mixer.wo)
                        and self.scratch.gdp.gated_mx is not None
                    )
                    gdp_insp = inspect_mistral5_gdp_wo_ar(
                        block_w.mixer,
                        tokens=self.tokens,
                        mode=mode,
                        shard=weights.shard,
                        runtime=runtime,
                        device=self.device,
                        input_is_mxfp8=gdp_uses_mx_gated,
                        store_streams=True,
                        has_read2=False if spec.has_ffn else (next_sc_logit is not None),
                        emit_next_mxfp8=ffn_emit_mxfp8 if spec.has_ffn else next_emit_mxfp8,
                        max_forget=max_forget,
                        norm_eps=eps,
                        steering=block_steering,
                    )
                    mixer: PreparedGDP | PreparedSparseMQA = PreparedGDP(
                        block_w.mixer,
                        config.gdp,
                        self.scratch.mixer_in,
                        self.scratch.gdp,
                        pool.gdp(spec.block_idx),
                        metadata.gdp,
                        mode=mode,
                        session=session,
                        name=f"{block_prefix}.gdp",
                        norm_eps=eps,
                        max_width=max_width,
                        checkpoint_export=checkpoint_export,
                        records=layer_rec,
                        mixed_partitions=mixed_gdp_partitions,
                        workspace=workspace,
                        encoded=mixer_mx_rows if mixer_emit_mxfp8 else None,
                        activation_mode=activation_mode,
                        runtime=runtime,
                        coordinator=coordinator,
                        skip_proj_out=gdp_insp is not None,
                    )
                    if gdp_insp is not None:
                        gdp_spec, wo_w_vals, wo_s_store = gdp_insp
                        assert gdp_spec.input_is_mxfp8 == mixer._use_gated_mx
                        if spec.has_ffn:
                            assert block_w.ffn_connection is not None and block_w.ffn_norm is not None
                            p_r1_logit, p_n1_w = block_w.ffn_connection.read_logit, block_w.ffn_norm
                            p_r2_logit, p_n2_w = None, None
                        else:
                            p_r1_logit, p_n1_w = next_read_logit_1, next_norm_1
                            p_r2_logit, p_n2_w = next_sc_logit, next_sc_norm
                        persistent_gdp = PreparedMistral5GdpWoAr(
                            gdp_spec,
                            wo_w=wo_w_vals,
                            wo_s=wo_s_store,
                            write_logit=block_w.attention_connection.write_logit,
                            retention_logit=block_w.attention_connection.retention_logit,
                            read_logit1=p_r1_logit,
                            norm_w1=p_n1_w,
                            read_logit2=p_r2_logit,
                            norm_w2=p_n2_w,
                            runtime=runtime,
                            session=session,
                            workspace=workspace,
                            name=f"{block_prefix}.gdp_wo_ar",
                            local_sync_pool=local_sync_pool,
                        )
                    if (
                        (
                            mode == "verify"
                            or (mode == "mixed" and mixed_gdp_partitions is not None and mixed_gdp_partitions.decode_mode == "verify")
                        )
                        and gdp_verify_plan is None
                    ):
                        gdp_verify_plan = mixer.recurrent_plan
                else:
                    gdp_layer_idx = None
                    mixer = PreparedSparseMQA(
                        block_w.mixer,
                        config,
                        self.scratch.mixer_in,
                        self.scratch.sparse_mqa,
                        pool.sparse_mqa(spec.block_idx),
                        metadata.sparse_mqa,
                        mode=mqa_mode,
                        session=session,
                        name=f"{block_prefix}.sparse_mqa",
                        workspace=workspace,
                        dsa=config.dsa,
                        encoded=mixer_mx_rows if mixer_emit_mxfp8 else None,
                        activation_mode=activation_mode,
                        indexer_supertile_k=indexer_supertile_k,
                        runtime=runtime,
                        coordinator=coordinator,
                        context=context,
                        stream_overlap=self.stream_overlap,
                    )

                mixer_write_ffn_read: PreparedWideWriteDualRead | None = None
                dense_ffn: PreparedUngatedMLP | None = None
                dense_ffn_all_reduce: PreparedAllReduce | None = None
                moe_layer: PreparedLatentMoE | None = None
                routed_task: side_streams.Task | None = None
                routed_ar_task: side_streams.Task | None = None
                persistent_routed: PreparedMistral5RoutedLocal | None = None
                persistent_finish: PreparedMistral5Finish | None = None
                shared_only_mlp: PreparedUngatedMLP | None = None

                if spec.has_ffn:
                    assert block_w.ffn_norm is not None and block_w.ffn_connection is not None
                    if persistent_gdp is None:
                        mixer_write_ffn_read = PreparedWideWriteDualRead(
                            self.scratch.streams,
                            block_w.ffn_connection.read_logit,
                            block_w.ffn_norm,
                            update=self.scratch.gdp.reduced_output if spec.is_gdp else self.scratch.sparse_mqa.reduced_output,
                            write_logit=block_w.attention_connection.write_logit,
                            retention_logit=block_w.attention_connection.retention_logit,
                            max_forget=max_forget,
                            eps_1=eps,
                            store_normed_1=not ffn_emit_mxfp8,
                            emit_mxfp8_1=ffn_emit_mxfp8,
                            write_scale_rows=False,
                        )
                    if spec.is_dense_ffn:
                        assert block_w.ffn is not None
                        dense_ffn = PreparedUngatedMLP(
                            self.scratch.ffn_in,
                            block_w.ffn.w1,
                            block_w.ffn.w2,
                            self.scratch.dense_ffn.projected,
                            self.scratch.dense_ffn.intermediate,
                            self.scratch.dense_ffn.output,
                            session=session,
                            name=f"{block_prefix}.dense_ffn",
                            workspace=workspace,
                            clamp_scale=config.squared_relu_tanh_clamp_scale,
                            activation_mode=activation_mode,
                            encoded=ffn_mx_rows if ffn_emit_mxfp8 else None,
                            w2_mx=self.scratch.dense_ffn.w2_mx,
                        )
                        if self.world_size > 1:
                            dense_ffn_all_reduce = PreparedAllReduce(
                                self.scratch.dense_ffn.output,
                                self.scratch.reduced_dense_ffn,
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=f"{block_prefix}.dense_ffn.all_reduce",
                            )
                    else:
                        assert isinstance(block_w.ffn, LatentMoEWeights)
                        routed_insp = inspect_mistral5_routed_local(
                            block_w.ffn,
                            config.moe,
                            tokens=self.tokens,
                            mode=mode,
                            device=self.device,
                            bias_in_logit_space=(config.moe.router_bias_space == "logit"),
                            ascending_tie_break=True,
                            clamp_scale=config.squared_relu_tanh_clamp_scale,
                            reserve_sms=moe_reserve_sms if self.stream_overlap else 0,
                        )
                        finish_insp = inspect_mistral5_finish(
                            block_w.ffn,
                            config.moe,
                            tokens=self.tokens,
                            mode=mode,
                            shard=weights.shard,
                            runtime=runtime,
                            device=self.device,
                            store_streams=True,
                            has_read2=(next_sc_logit is not None),
                            emit_next_mxfp8=next_emit_mxfp8,
                            allow_fuse_shared=True,
                            clamp_scale=config.squared_relu_tanh_clamp_scale,
                            max_forget=max_forget,
                            norm_eps=eps,
                            steering=block_steering,
                        )
                        if routed_insp is not None and finish_insp is not None:
                            r_spec, r_tensors = routed_insp
                            f_spec, f_tensors = finish_insp
                            persistent_routed = PreparedMistral5RoutedLocal(
                                r_spec,
                                r_tensors,
                                session=session,
                                workspace=moe_workspace,
                                name=f"{block_prefix}.routed_local",
                                reserve_sms=moe_reserve_sms if self.stream_overlap else 0,
                                local_sync_pool=local_sync_pool,
                            )
                            persistent_finish = PreparedMistral5Finish(
                                f_spec,
                                f_tensors,
                                write_logit=block_w.ffn_connection.write_logit,
                                retention_logit=block_w.ffn_connection.retention_logit,
                                read_logit1=next_read_logit_1,
                                norm_w1=next_norm_1,
                                read_logit2=next_sc_logit,
                                norm_w2=next_sc_norm,
                                runtime=runtime,
                                session=session,
                                workspace=workspace,
                                name=f"{block_prefix}.finish",
                                local_sync_pool=local_sync_pool,
                            )
                            if not persistent_finish.fuse_shared:
                                shared_only_mlp = PreparedUngatedMLP(
                                    self.scratch.ffn_in,
                                    block_w.ffn.shared_experts.w1,
                                    block_w.ffn.shared_experts.w2,
                                    self.scratch.moe.shared.projected,
                                    self.scratch.moe.shared.intermediate,
                                    self.scratch.moe.shared.output,
                                    session=session,
                                    name=f"{block_prefix}.shared",
                                    workspace=workspace,
                                    clamp_scale=config.squared_relu_tanh_clamp_scale,
                                    activation_mode=activation_mode,
                                    encoded=ffn_mx_rows if ffn_emit_mxfp8 else None,
                                    w2_mx=self.scratch.moe.shared.w2_mx,
                                )
                            if self.stream_overlap:
                                if isinstance(moe_workspace, ScratchArena):
                                    if isinstance(mixer, PreparedSparseMQA):
                                        for plan, rt in mixer.collective_plans():
                                            moe_workspace.register_parallel(
                                                plan,
                                                persistent_routed.plan,
                                                reserve_sms=_collective_reserve_sms(rt),
                                            )
                                    elif persistent_gdp is not None:
                                        gdp_sms = _collective_reserve_sms(runtime) if self.world_size > 1 else 0
                                        moe_workspace.register_parallel(
                                            persistent_gdp.plan,
                                            persistent_routed.plan,
                                            reserve_sms=gdp_sms,
                                        )
                                    elif mixer.all_reduce is not None and not mixer.all_reduce.single:
                                        moe_workspace.register_parallel(
                                            mixer.all_reduce.plan,
                                            persistent_routed.plan,
                                            reserve_sms=_collective_reserve_sms(mixer.all_reduce.runtime),
                                        )
                                    if shared_only_mlp is not None:
                                        for sh_member in (
                                            getattr(shared_only_mlp, "proj_w1", None),
                                            getattr(shared_only_mlp, "proj_w2", None),
                                        ):
                                            sh_plan = None if sh_member is None else getattr(sh_member, "plan", None)
                                            if sh_plan is not None:
                                                moe_workspace.register_parallel(
                                                    sh_plan,
                                                    persistent_routed.plan,
                                                    reserve_sms=0,
                                                )
                                pr_ref = persistent_routed
                                def _run_side_p(inputs, outputs, _pr=pr_ref):
                                    _pr.run_eager(
                                        shortcut_in=inputs[0],
                                        valid_or_pos=inputs[1],
                                        out_latent=outputs[0],
                                    )
                                routed_task = side_streams.register(
                                    _run_side_p,
                                    "mistral5-shortcut-moe",
                                    self.device,
                                    low_priority=True,
                                )
                        else:
                            fuse_moe_ar = _should_fuse_moe_all_reduce(
                                world_size=self.world_size,
                                stream_overlap=self.stream_overlap,
                                mode=self.mode,
                                tokens=self.tokens,
                                latent_dim=config.moe.expert_latent_dim,
                                hidden=config.dim,
                                runtime=runtime,
                                scratch=self.scratch.moe,
                            )
                            moe_layer = PreparedLatentMoE(
                                block_w.ffn,
                                config.moe,
                                self.scratch.shortcut_in,
                                self.scratch.ffn_in,
                                self.scratch.moe,
                                session=session,
                                name=f"{block_prefix}.moe",
                                routed_workspace=moe_workspace,
                                shared_workspace=workspace,
                                clamp_scale=config.squared_relu_tanh_clamp_scale,
                                norm_eps=eps,
                                num_valid_tokens=metadata.gdp.num_tokens,
                                shared_encoded=ffn_mx_rows if ffn_emit_mxfp8 else None,
                                activation_mode=activation_mode,
                                reserve_sms=moe_reserve_sms,
                                runtime=runtime,
                                coordinator=coordinator,
                                fuse_all_reduce=fuse_moe_ar,
                                shard=weights.shard,
                            )
                            if self.stream_overlap:
                                if isinstance(moe_workspace, ScratchArena):
                                    if isinstance(mixer, PreparedSparseMQA):
                                        for plan, rt in mixer.collective_plans():
                                            moe_workspace.register_parallel(
                                                plan,
                                                moe_layer.experts.plan,
                                                reserve_sms=_collective_reserve_sms(rt),
                                            )
                                    elif persistent_gdp is not None:
                                        gdp_sms = _collective_reserve_sms(runtime) if self.world_size > 1 else 0
                                        moe_workspace.register_parallel(
                                            persistent_gdp.plan,
                                            moe_layer.experts.plan,
                                            reserve_sms=gdp_sms,
                                        )
                                    elif mixer.all_reduce is not None and not mixer.all_reduce.single:
                                        moe_workspace.register_parallel(
                                            mixer.all_reduce.plan,
                                            moe_layer.experts.plan,
                                            reserve_sms=_collective_reserve_sms(mixer.all_reduce.runtime),
                                        )
                                    if moe_layer.shared_all_reduce is not None and not moe_layer.shared_all_reduce.single:
                                        moe_workspace.register_parallel(
                                            moe_layer.shared_all_reduce.plan,
                                            moe_layer.experts.plan,
                                            reserve_sms=_collective_reserve_sms(moe_layer.shared_all_reduce.runtime),
                                        )
                                layer_ref = moe_layer
                                if layer_ref.has_routed_collective:
                                    def _run_side(inputs, outputs, _layer=layer_ref):
                                        _layer.run_routed_local(inputs[0], output=outputs[0])
                                else:
                                    def _run_side(inputs, outputs, _layer=layer_ref):
                                        _layer.run_routed(inputs[0], output=outputs[0])
                                low_prio_side = (
                                    mode == "prefill"
                                    and not has_tiered_moe
                                    and self.device.type == "cuda"
                                )
                                routed_task = (
                                    side_streams.register(
                                        _run_side,
                                        "mistral5-shortcut-moe",
                                        self.device,
                                        low_priority=True,
                                    )
                                    if low_prio_side
                                    else side_streams.register(
                                        _run_side,
                                        "mistral5-shortcut-moe",
                                        self.device,
                                    )
                                )
                                if (
                                    mode == "prefill"
                                    and (not has_tiered_moe)
                                    and _dma(runtime)
                                    and getattr(moe_layer, "k_sharded_up", False)
                                    and moe_layer.routed_all_reduce is not None
                                ):
                                    rar_op = moe_layer.routed_all_reduce
                                    def _run_rar(inputs, outputs, _op=rar_op):
                                        _op(inputs[0], outputs[0])
                                    routed_ar_task = side_streams.register(
                                        _run_rar,
                                        "mistral5-prefill-dma",
                                        self.device,
                                        high_priority=True,
                                    )

                # End-of-block wide-residual write fused with next block's read (or final readout_norm).
                end_write_next_read: PreparedWideWriteDualRead | None = None
                fused_end = (persistent_finish is not None) or (not spec.has_ffn and persistent_gdp is not None)
                if not fused_end:
                    if spec.is_moe:
                        assert block_w.ffn_connection is not None and moe_layer is not None
                        end_conn = block_w.ffn_connection
                        if getattr(moe_layer, "k_sharded_up", False):
                            end_update = self.scratch.moe.reduced_shared_output
                            end_extra = None
                        else:
                            end_update = self.scratch.moe.routed_output
                            end_extra = self.scratch.moe.reduced_shared_output
                    elif spec.is_dense_ffn:
                        assert block_w.ffn_connection is not None
                        end_conn = block_w.ffn_connection
                        end_update = self.scratch.reduced_dense_ffn
                        end_extra = None
                    else:
                        end_conn = block_w.attention_connection
                        end_update = self.scratch.gdp.reduced_output if spec.is_gdp else self.scratch.sparse_mqa.reduced_output
                        end_extra = None

                    end_write_next_read = PreparedWideWriteDualRead(
                        self.scratch.streams,
                        next_read_logit_1,
                        next_norm_1,
                        update=end_update,
                        extra_update=end_extra,
                        write_logit=end_conn.write_logit,
                        retention_logit=end_conn.retention_logit,
                        max_forget=max_forget,
                        eps_1=eps,
                        store_normed_1=True,
                        emit_mxfp8_1=next_emit_mxfp8,
                        read_logit_2=next_sc_logit,
                        norm_weight_2=next_sc_norm,
                        eps_2=eps,
                        store_normed_2=True,
                        emit_mxfp8_2=False,
                        write_scale_rows=False,
                        store_streams=True,
                    )
                prepared_blocks.append(
                    _PreparedBlock(
                        spec=spec,
                        mixer=mixer,
                        gdp_layer_idx=gdp_layer_idx,
                        mixer_emit_mxfp8=mixer_emit_mxfp8,
                        mixer_write_ffn_read=mixer_write_ffn_read,
                        dense_ffn=dense_ffn,
                        dense_ffn_all_reduce=dense_ffn_all_reduce,
                        moe=moe_layer,
                        ffn_emit_mxfp8=ffn_emit_mxfp8,
                        routed_task=routed_task,
                        end_write_next_read=end_write_next_read,
                        next_emit_mixer_mxfp8=next_emit_mxfp8,
                        next_has_shortcut=next_sc_logit is not None,
                        steering=block_steering,
                        persistent_gdp=persistent_gdp,
                        persistent_routed=persistent_routed,
                        persistent_finish=persistent_finish,
                        shared_only_mlp=shared_only_mlp,
                        routed_ar_task=routed_ar_task,
                    )
                )

        self.blocks: tuple[_PreparedBlock, ...] = tuple(prepared_blocks)
        self.gdp_block_indices = tuple(gdp_block_indices)
        self.gdp_verify_plan = gdp_verify_plan
        if gdp_block_indices:
            self.gdp_state_base_addrs, self.gdp_state_slot_strides = pool.gdp_recurrent_address_tables(
                block_indices=gdp_block_indices,
                device=self.device,
            )
        else:
            self.gdp_state_base_addrs = torch.empty((0,), dtype=torch.int64, device=self.device)
            self.gdp_state_slot_strides = torch.empty((0,), dtype=torch.int64, device=self.device)
        self._gdp_commit_scratch = torch.empty((1,), dtype=torch.uint8, device=self.device)

        self.lm_head: PreparedVocabularyProjection | None = None
        if compute_logits:
            assert self.scratch.local_logits is not None and self.scratch.logits is not None
            gather = self.world_size > 1 and self.gather_logits
            vocab_rt = runtime if vocabulary_runtime is None else vocabulary_runtime
            if gather and (
                vocab_rt is None or not (hasattr(vocab_rt, "max_batch_size") or hasattr(vocab_rt, "max_gather_bytes"))
            ):
                raise ValueError(
                    "PreparedMistral5Decoder(compute_logits=True, gather_logits=True) with world_size > 1 requires "
                    "an all-gather vocabulary_runtime (with max_batch_size or max_gather_bytes)"
                )
            self.lm_head = PreparedVocabularyProjection(
                self.scratch.selected_hidden,
                weights.lm_head,
                self.scratch.local_logits,
                self.scratch.logits,
                runtime=vocab_rt if gather else None,
                session=session,
                coordinator=coordinator,
                name=f"{name}.lm_head",
                gather=gather,
            )

    def capture_context(
        self,
        metadata,
        draft_config,
        *,
        compact_prefill: bool = False,
        examples=None,
    ) -> None:
        """Configure target hidden-state capture for DFlash2 context injection."""
        from hyperflare_recipes.components.dflash2 import PreparedContextCapture
        from ignition.preparation.examples import declaration_tensor

        from .draft_config import resolve_dflash2_taps

        block_taps, final_tap = resolve_dflash2_taps(
            self.config.hybrid_layer_pattern,
            draft_config.target_layers,
        )
        self._dflash_block_taps = block_taps
        self._dflash_final_tap = final_tap
        self.context_capture = PreparedContextCapture(
            metadata,
            self.config.dim * len(draft_config.target_layers),
            draft_config.attention.window,
            compact_prefill=compact_prefill,
        )
        if examples is not None:
            self.auxiliary = declaration_tensor(
                examples,
                "dflash.decoder.auxiliary",
                self.context_capture.shape,
                torch.bfloat16,
                self.context_capture.device,
            )
        else:
            self.auxiliary = torch.empty(
                self.context_capture.shape,
                dtype=torch.bfloat16,
                device=self.context_capture.device,
            )

    def commit_gdp_speculation(
        self,
        *,
        source_state_indices: torch.Tensor,
        accepted_lens: torch.Tensor,
        num_seqs: torch.Tensor,
        records: GDPMultiLayerRecords | None = None,
        final_state_indices: torch.Tensor | None = None,
        boundary_state_indices: torch.Tensor | None = None,
        boundary_lens: torch.Tensor | None = None,
    ) -> None:
        """Commit accepted speculative verification steps across all GDP layers in one launch."""
        if self.gdp_verify_plan is None:
            raise RuntimeError("commit_gdp_speculation requires a decoder prepared for speculative verification")
        rec = self.gdp_records if records is None else records
        if rec is None:
            raise ValueError("commit_gdp_speculation requires GDPMultiLayerRecords")
        run_gdp_multi_layer_commit(
            self.gdp_verify_plan,
            pool=self.pool,
            records=rec,
            source_state_indices=source_state_indices,
            accepted_lens=accepted_lens,
            num_seqs=num_seqs,
            state_base_addrs=self.gdp_state_base_addrs,
            state_slot_strides=self.gdp_state_slot_strides,
            final_state_indices=final_state_indices,
            boundary_state_indices=boundary_state_indices,
            boundary_lens=boundary_lens,
            scratch=self._gdp_commit_scratch,
        )

    def _run_dual_mb_backbone(self, dm: _DualMicrobatchPrefill) -> torch.Tensor:
        """Execute causal 2 x half microbatch ping-pong overlapping all DMA ARs behind SM compute."""
        s0, s1 = dm.scratch_0, dm.scratch_1
        launch_triton(
            _split_single_seq_gdp_meta_kernel,
            dm.split_meta_compiled,
            dm.split_meta_args,
            (1, 1, 1),
            **dm.split_meta_options,
        )
        _, (min0, mmx0), sec0 = dm.entry_read_0(
            s0.streams,
            out_1=s0.mixer_in,
            mxfp8_out_1=s0.mixer_mx if self._first_emit_mixer_mxfp8 else None,
            out_2=s0.shortcut_in if self._first_has_shortcut else None,
        )
        _, (min1, mmx1), sec1 = dm.entry_read_1(
            s1.streams,
            out_1=s1.mixer_in,
            mxfp8_out_1=s1.mixer_mx if self._first_emit_mixer_mxfp8 else None,
            out_2=s1.shortcut_in if self._first_has_shortcut else None,
        )
        assert min0 is not None and min1 is not None
        sc0 = None if sec0 is None else sec0[0]
        sc1 = None if sec1 is None else sec1[0]
        scale0 = dm.meta_0.steering_scale
        scale1 = dm.meta_1.steering_scale
        last_idx = len(dm.blocks_0) - 1

        # Pending MB1 final AR56 + end_write_next_read from the previous block (cross-block pipelining!).
        pending_mb1: tuple[side_streams.Task, torch.Tensor, torch.Tensor, _PreparedBlock, torch.Tensor] | None = None

        def _finish_mb1_end(
            dep: torch.Tensor,
            pend: tuple[side_streams.Task, torch.Tensor, torch.Tensor, _PreparedBlock, torch.Tensor],
        ) -> tuple[torch.Tensor, MXFP8Activation | None, torch.Tensor | None]:
            p_task, p_src, p_dst, p_blk, p_out1_dst = pend
            p_task.join(dep, [p_src], [p_dst])
            upd = p_dst
            if p_blk.steering is not None:
                assert scale1 is not None
                upd = _steer_residual_update(upd, p_blk.steering, scale1)
            assert p_blk.end_write_next_read is not None
            _, (n_in, n_mx), n_sec = p_blk.end_write_next_read(
                s1.streams,
                upd,
                extra_update=None,
                out_streams=s1.streams,
                out_1=p_out1_dst,
                mxfp8_out_1=s1.mixer_mx if p_blk.next_emit_mixer_mxfp8 else None,
                out_2=s1.shortcut_in if p_blk.next_has_shortcut else None,
            )
            assert n_in is not None
            return n_in, n_mx, (None if n_sec is None else n_sec[0])

        for idx, (b0, b1) in enumerate(zip(dm.blocks_0, dm.blocks_1, strict=True)):
            spec = b0.spec
            out1_0 = s0.final_hidden if idx == last_idx else s0.mixer_in
            out1_1 = s1.final_hidden if idx == last_idx else s1.mixer_in

            # 1. MB0 Mixer SM runs on compute_stream while prev block's MB1 AR56 flies on dma_stream!
            mloc0 = b0.mixer.run_local(min0, encoded_bases=None if mmx0 is None else mmx0.bases)
            mred0 = s0.gdp.reduced_output if spec.is_gdp else s0.sparse_mqa.reduced_output
            assert b0.mixer_ar_task is not None and b1.mixer_ar_task is not None
            # Queue MB0 Mixer AR56 right behind prev MB1 AR56 on dma_stream (0 PCIe gap!).
            b0.mixer_ar_task.launch(mloc0, [mloc0], [mred0])

            # 2. Drain prev block's MB1 AR56 + end_wr, then run MB1 Mixer SM overlapped with MB0 Mixer AR56!
            if pending_mb1 is not None:
                min1, mmx1, sc1 = _finish_mb1_end(mloc0, pending_mb1)
                pending_mb1 = None
            mloc1 = b1.mixer.run_local(min1, encoded_bases=None if mmx1 is None else mmx1.bases)
            mred1 = s1.gdp.reduced_output if spec.is_gdp else s1.sparse_mqa.reduced_output
            # Queue MB1 Mixer AR56 right behind MB0 Mixer AR56, then join ONLY MB0 Mixer AR56!
            b1.mixer_ar_task.launch(mloc1, [mloc1], [mred1])
            b0.mixer_ar_task.join(mloc1, [mloc0], [mred0])

            mout0 = mred0
            if b0.steering is not None:
                assert scale0 is not None
                mout0 = _steer_residual_update(mout0, b0.steering, scale0)

            if not spec.has_ffn:
                # GDP-only: finish MB0 end_wr now and pipeline MB1 Mixer AR56 into next block!
                assert b0.end_write_next_read is not None
                _, (min0, mmx0), nsec0 = b0.end_write_next_read(
                    s0.streams,
                    mout0,
                    extra_update=None,
                    out_streams=s0.streams,
                    out_1=out1_0,
                    mxfp8_out_1=s0.mixer_mx if b0.next_emit_mixer_mxfp8 else None,
                    out_2=s0.shortcut_in if b0.next_has_shortcut else None,
                )
                assert min0 is not None
                sc0 = None if nsec0 is None else nsec0[0]
                pending_mb1 = (b1.mixer_ar_task, mloc1, mred1, b1, out1_1)
                continue

            if spec.is_dense_ffn:
                assert (
                    b0.mixer_write_ffn_read is not None
                    and b1.mixer_write_ffn_read is not None
                    and b0.dense_ffn is not None
                    and b1.dense_ffn is not None
                    and b0.ffn_ar_task is not None
                    and b1.ffn_ar_task is not None
                    and b0.end_write_next_read is not None
                )
                # MB0 mwr + dense_ffn overlapped with MB1 Mixer AR56!
                _, (fin0, fmx0), _ = b0.mixer_write_ffn_read(
                    s0.streams, mout0, out_streams=s0.streams,
                    out_1=None if b0.ffn_emit_mxfp8 else s0.ffn_in,
                    mxfp8_out_1=s0.ffn_mx if b0.ffn_emit_mxfp8 else None,
                )
                fsrc0 = s0.ffn_in if b0.ffn_emit_mxfp8 else fin0
                assert fsrc0 is not None
                dloc0 = b0.dense_ffn(fsrc0, encoded_bases=None if fmx0 is None else fmx0.bases)
                b0.ffn_ar_task.launch(dloc0, [dloc0], [s0.reduced_dense_ffn])
                b1.mixer_ar_task.join(dloc0, [mloc1], [mred1])

                # MB1 mwr + dense_ffn overlapped with MB0 Dense AR56!
                mout1 = mred1
                if b1.steering is not None:
                    assert scale1 is not None
                    mout1 = _steer_residual_update(mout1, b1.steering, scale1)
                _, (fin1, fmx1), _ = b1.mixer_write_ffn_read(
                    s1.streams, mout1, out_streams=s1.streams,
                    out_1=None if b1.ffn_emit_mxfp8 else s1.ffn_in,
                    mxfp8_out_1=s1.ffn_mx if b1.ffn_emit_mxfp8 else None,
                )
                fsrc1 = s1.ffn_in if b1.ffn_emit_mxfp8 else fin1
                assert fsrc1 is not None
                dloc1 = b1.dense_ffn(fsrc1, encoded_bases=None if fmx1 is None else fmx1.bases)
                b1.ffn_ar_task.launch(dloc1, [dloc1], [s1.reduced_dense_ffn])
                b0.ffn_ar_task.join(dloc1, [dloc0], [s0.reduced_dense_ffn])

                dupd0 = s0.reduced_dense_ffn
                if b0.steering is not None:
                    assert scale0 is not None
                    dupd0 = _steer_residual_update(dupd0, b0.steering, scale0)
                _, (min0, mmx0), nsec0 = b0.end_write_next_read(
                    s0.streams, dupd0, extra_update=None, out_streams=s0.streams,
                    out_1=out1_0,
                    mxfp8_out_1=s0.mixer_mx if b0.next_emit_mixer_mxfp8 else None,
                    out_2=s0.shortcut_in if b0.next_has_shortcut else None,
                )
                assert min0 is not None
                sc0 = None if nsec0 is None else nsec0[0]
                pending_mb1 = (b1.ffn_ar_task, dloc1, s1.reduced_dense_ffn, b1, out1_1)
                continue

            # Shortcut Latent MoE (k_sharded_up=True): 100% of AR56 + AR15 overlapped with 0 SM contention!
            assert (
                sc0 is not None
                and sc1 is not None
                and b0.moe is not None
                and b1.moe is not None
                and b0.mixer_write_ffn_read is not None
                and b1.mixer_write_ffn_read is not None
                and b0.routed_ar_task is not None
                and b1.routed_ar_task is not None
                and b0.ffn_ar_task is not None
                and b1.ffn_ar_task is not None
                and b0.end_write_next_read is not None
            )
            # MB0 routed_local + mwr overlapped with MB1 Mixer AR56!
            # Launch AR15 immediately after rlat0 (before mwr) so AR15 hides behind mwr + shared_local!
            rlat0 = b0.moe.run_routed_local(sc0)
            b0.routed_ar_task.launch(rlat0, [rlat0], [s0.moe.reduced_expert_out])
            _, (fin0, fmx0), _ = b0.mixer_write_ffn_read(
                s0.streams, mout0, out_streams=s0.streams,
                out_1=None if b0.ffn_emit_mxfp8 else s0.ffn_in,
                mxfp8_out_1=s0.ffn_mx if b0.ffn_emit_mxfp8 else None,
            )
            fsrc0 = s0.ffn_in if b0.ffn_emit_mxfp8 else fin0
            assert fsrc0 is not None
            shloc0 = b0.moe.run_shared_local(fsrc0, encoded_bases=None if fmx0 is None else fmx0.bases)
            b1.mixer_ar_task.join(shloc0, [mloc1], [mred1])
            b0.routed_ar_task.join(shloc0, [rlat0], [s0.moe.reduced_expert_out])
            comb0 = b0.moe.run_norm_and_addmm(s0.moe.reduced_expert_out, shloc0)
            b0.ffn_ar_task.launch(comb0, [comb0], [s0.moe.reduced_shared_output])

            # MB1 routed_local + mwr overlapped with MB0 FFN AR56!
            mout1 = mred1
            if b1.steering is not None:
                assert scale1 is not None
                mout1 = _steer_residual_update(mout1, b1.steering, scale1)
            rlat1 = b1.moe.run_routed_local(sc1)
            b1.routed_ar_task.launch(rlat1, [rlat1], [s1.moe.reduced_expert_out])
            _, (fin1, fmx1), _ = b1.mixer_write_ffn_read(
                s1.streams, mout1, out_streams=s1.streams,
                out_1=None if b1.ffn_emit_mxfp8 else s1.ffn_in,
                mxfp8_out_1=s1.ffn_mx if b1.ffn_emit_mxfp8 else None,
            )
            fsrc1 = s1.ffn_in if b1.ffn_emit_mxfp8 else fin1
            assert fsrc1 is not None
            shloc1 = b1.moe.run_shared_local(fsrc1, encoded_bases=None if fmx1 is None else fmx1.bases)
            b0.ffn_ar_task.join(shloc1, [comb0], [s0.moe.reduced_shared_output])
            b1.routed_ar_task.join(shloc1, [rlat1], [s1.moe.reduced_expert_out])
            comb1 = b1.moe.run_norm_and_addmm(s1.moe.reduced_expert_out, shloc1)
            b1.ffn_ar_task.launch(comb1, [comb1], [s1.moe.reduced_shared_output])

            # Finish MB0 end_wr now and pipeline MB1 FFN AR56 into next block!
            eupd0 = s0.moe.reduced_shared_output
            if b0.steering is not None:
                assert scale0 is not None
                eupd0 = _steer_residual_update(eupd0, b0.steering, scale0)
            _, (min0, mmx0), nsec0 = b0.end_write_next_read(
                s0.streams, eupd0, extra_update=None, out_streams=s0.streams,
                out_1=out1_0,
                mxfp8_out_1=s0.mixer_mx if b0.next_emit_mixer_mxfp8 else None,
                out_2=s0.shortcut_in if b0.next_has_shortcut else None,
            )
            assert min0 is not None
            sc0 = None if nsec0 is None else nsec0[0]
            pending_mb1 = (b1.ffn_ar_task, comb1, s1.moe.reduced_shared_output, b1, out1_1)

        if pending_mb1 is not None:
            _finish_mb1_end(s0.final_hidden, pending_mb1)
        return self.scratch.final_hidden

    def forward_embeddings(
        self,
        embeddings: torch.Tensor,
        *,
        metadata: Mistral5Metadata | None = None,
        gdp_records: GDPMultiLayerRecords | None = None,
        compute_logits: bool | None = None,
        capture_metadata=None,
        return_auxiliary: bool = False,
    ):
        """Run the decoder backbone starting from continuous ``[tokens, dim]`` BF16 embeddings.

        When ``metadata.logit_row_indices`` is present, last-token hidden rows are always
        gathered into ``scratch.selected_hidden`` before ``compute_logits`` decides whether
        to run ``lm_head``, preserving continuation ``last_hidden`` state on non-terminal
        prefill chunks.
        """
        if metadata is not None and metadata is not self.metadata:
            raise ValueError("Bound PreparedMistral5Decoder uses the Mistral5Metadata bound at preparation")
        meta = self.metadata
        if gdp_records is not None and gdp_records is not self.gdp_records:
            raise ValueError("Bound PreparedMistral5Decoder uses the GDPMultiLayerRecords bound at preparation")
        scratch = self.scratch
        launch_triton(
            _expand_embedding_kernel,
            self._expand_compiled,
            (
                embeddings,
                scratch.streams,
                int(embeddings.stride(0)),
                int(scratch.streams.stride(0)),
                int(scratch.streams.stride(1)),
            ),
            self._expand_grid,
            **self._expand_options,
        )

        capture = None
        dual_mb = getattr(self, "_dual_mb", None)
        if dual_mb is not None:
            final_hidden = self._run_dual_mb_backbone(dual_mb)
        else:
            streams = scratch.streams
            _, (mixer_in, mixer_mx), second = self.entry_read(
                streams,
                out_1=scratch.mixer_in,
                mxfp8_out_1=scratch.mixer_mx if self._first_emit_mixer_mxfp8 else None,
                out_2=scratch.shortcut_in if self._first_has_shortcut else None,
            )
            assert mixer_in is not None
            shortcut_in = None if second is None else second[0]
            last_idx = len(self.blocks) - 1
            token_scale = meta.steering_scale
            is_prefill_mode = getattr(self, "mode", None) == "prefill"
            context_capture = getattr(self, "context_capture", None)
            capture = (
                context_capture.begin(capture_metadata)
                if (context_capture is not None and capture_metadata is not None)
                else None
            )

            for idx, block in enumerate(self.blocks):
                if capture is not None and idx in self._dflash_block_taps:
                    self.context_capture(capture, mixer_in, self._dflash_block_taps[idx] * self.config.dim)
                spec = block.spec
                out_1_dst = scratch.final_hidden if idx == last_idx else scratch.mixer_in
                side_outputs: list[torch.Tensor] | None = None
                side_inputs: list[torch.Tensor] | None = None
                defer_routed_to_ar = False

                if spec.is_moe:
                    assert shortcut_in is not None
                    if block.persistent_routed is not None:
                        if block.routed_task is not None:
                            side_inputs = [shortcut_in, meta.gdp.num_tokens]
                            side_outputs = [scratch.moe.expert_out]
                            block.routed_task.launch(streams, side_inputs, side_outputs)
                        else:
                            routed_local = block.persistent_routed(
                                shortcut_in=shortcut_in,
                                valid_or_pos=meta.gdp.num_tokens,
                                out_latent=scratch.moe.expert_out,
                            )
                    else:
                        assert block.moe is not None
                        defer_routed_to_ar = (
                            is_prefill_mode
                            and block.routed_task is not None
                            and block.persistent_gdp is None
                            and (not getattr(block.moe, "_is_tiered_experts", False))
                            and getattr(block.mixer, "all_reduce", None) is not None
                        )
                        if block.routed_task is not None:
                            side_inputs = [shortcut_in, meta.gdp.num_tokens]
                            side_outputs = [
                                scratch.moe.expert_out if block.moe.has_routed_collective else scratch.moe.routed_output
                            ]
                            if not defer_routed_to_ar:
                                block.routed_task.launch(streams, side_inputs, side_outputs)
                        elif getattr(block.moe, "k_sharded_up", False) or getattr(block.moe, "has_fused_collective", False):
                            routed_local = block.moe.run_routed_local(shortcut_in)
                        else:
                            routed_out = block.moe.run_routed(shortcut_in)

                if block.persistent_gdp is not None:
                    assert isinstance(block.mixer, PreparedGDP)
                    gated_v, gated_sf = block.mixer.run_gated(
                        mixer_in,
                        encoded_bases=None if mixer_mx is None else mixer_mx.bases,
                    )
                    if not spec.has_ffn:
                        # GDP-only block: fuse wo + AR56 + end-of-block WideRes directly!
                        next_mx_dst = scratch.mixer_mx if block.next_emit_mixer_mxfp8 else None
                        next_sc_dst = scratch.shortcut_in if block.next_has_shortcut else None
                        block.persistent_gdp(
                            gated=gated_v,
                            gated_sf=gated_sf,
                            num_tokens=meta.gdp.num_tokens,
                            wo_local_out=scratch.gdp.output,
                            streams=streams,
                            out1=out_1_dst,
                            out2=next_sc_dst,
                            mxfp8_out1=next_mx_dst,
                        )
                        mixer_in = out_1_dst
                        mixer_mx = next_mx_dst
                        shortcut_in = next_sc_dst
                        continue
                    ffn_mx = scratch.ffn_mx if block.ffn_emit_mxfp8 else None
                    block.persistent_gdp(
                        gated=gated_v,
                        gated_sf=gated_sf,
                        num_tokens=meta.gdp.num_tokens,
                        wo_local_out=scratch.gdp.output,
                        streams=streams,
                        out1=scratch.ffn_in,
                        mxfp8_out1=ffn_mx,
                    )
                    ffn_source = scratch.ffn_in
                else:
                    if defer_routed_to_ar:
                        assert block.routed_task is not None and side_inputs is not None and side_outputs is not None
                        mixer_local = block.mixer.run_local(
                            mixer_in,
                            encoded_bases=None if mixer_mx is None else mixer_mx.bases,
                        )
                        # Launch low-priority routed MoE right before copy-engine mixer AR56 (0 SM collision!).
                        block.routed_task.launch(mixer_local, side_inputs, side_outputs)
                        mixer_out = block.mixer.run_all_reduce(mixer_local)
                    elif spec.is_gdp:
                        assert isinstance(block.mixer, PreparedGDP)
                        mixer_out = block.mixer(
                            mixer_in,
                            encoded_bases=None if mixer_mx is None else mixer_mx.bases,
                        )
                    else:
                        assert isinstance(block.mixer, PreparedSparseMQA)
                        mixer_out = block.mixer(
                            mixer_in,
                            encoded_bases=None if mixer_mx is None else mixer_mx.bases,
                        )

                    if block.steering is not None:
                        assert token_scale is not None
                        mixer_out = _steer_residual_update(mixer_out, block.steering, token_scale)

                    if not spec.has_ffn:
                        assert block.end_write_next_read is not None
                        streams, (next_in, next_mx), next_second = block.end_write_next_read(
                            streams,
                            mixer_out,
                            extra_update=None,
                            out_streams=streams,
                            out_1=out_1_dst,
                            mxfp8_out_1=scratch.mixer_mx if block.next_emit_mixer_mxfp8 else None,
                            out_2=scratch.shortcut_in if block.next_has_shortcut else None,
                        )
                        assert next_in is not None
                        mixer_in = next_in
                        mixer_mx = next_mx
                        shortcut_in = None if next_second is None else next_second[0]
                        continue

                    # P0: if routed_local ran during mixer AR56 and routed_ar_task is available,
                    # join routed_local and launch AR15 on high-priority DMA stream overlapped with mwr + shared_local!
                    routed_ar_in_flight = False
                    routed_ar_src: torch.Tensor | None = None
                    if (
                        defer_routed_to_ar
                        and block.routed_ar_task is not None
                        and side_inputs is not None
                        and side_outputs is not None
                    ):
                        assert block.routed_task is not None
                        block.routed_task.join(mixer_out, side_inputs, side_outputs)
                        routed_ar_src = side_outputs[0]
                        block.routed_ar_task.launch(
                            routed_ar_src, [routed_ar_src], [scratch.moe.reduced_expert_out]
                        )
                        routed_ar_in_flight = True

                    assert block.mixer_write_ffn_read is not None
                    streams, (ffn_in, ffn_mx), _ = block.mixer_write_ffn_read(
                        streams,
                        mixer_out,
                        out_streams=streams,
                        out_1=None if block.ffn_emit_mxfp8 else scratch.ffn_in,
                        mxfp8_out_1=scratch.ffn_mx if block.ffn_emit_mxfp8 else None,
                    )
                    if block.ffn_emit_mxfp8:
                        assert ffn_mx is not None
                        ffn_source = scratch.ffn_in
                    else:
                        assert ffn_in is not None
                        ffn_source = ffn_in

                if spec.is_dense_ffn:
                    assert block.dense_ffn is not None and block.end_write_next_read is not None
                    local_ffn = block.dense_ffn(
                        ffn_source,
                        encoded_bases=None if ffn_mx is None else ffn_mx.bases,
                    )
                    end_update = (
                        local_ffn if block.dense_ffn_all_reduce is None else block.dense_ffn_all_reduce(local_ffn)
                    )
                    if block.steering is not None:
                        assert token_scale is not None
                        end_update = _steer_residual_update(end_update, block.steering, token_scale)
                    streams, (next_in, next_mx), next_second = block.end_write_next_read(
                        streams,
                        end_update,
                        extra_update=None,
                        out_streams=streams,
                        out_1=out_1_dst,
                        mxfp8_out_1=scratch.mixer_mx if block.next_emit_mixer_mxfp8 else None,
                        out_2=scratch.shortcut_in if block.next_has_shortcut else None,
                    )
                    assert next_in is not None
                    mixer_in = next_in
                    mixer_mx = next_mx
                    shortcut_in = None if next_second is None else next_second[0]
                elif block.persistent_finish is not None:
                    if block.persistent_finish.fuse_shared:
                        if block.routed_task is not None:
                            assert side_inputs is not None and side_outputs is not None
                            block.routed_task.join(ffn_source, side_inputs, side_outputs)
                            local_latent = side_outputs[0]
                        else:
                            local_latent = routed_local
                        shared_local = None
                    else:
                        assert block.shared_only_mlp is not None
                        shared_local = block.shared_only_mlp(
                            ffn_source,
                            encoded_bases=None if ffn_mx is None else ffn_mx.bases,
                        )
                        if block.routed_task is not None:
                            assert side_inputs is not None and side_outputs is not None
                            block.routed_task.join(shared_local, side_inputs, side_outputs)
                            local_latent = side_outputs[0]
                        else:
                            local_latent = routed_local
                    next_mx_dst = scratch.mixer_mx if block.next_emit_mixer_mxfp8 else None
                    next_sc_dst = scratch.shortcut_in if block.next_has_shortcut else None
                    block.persistent_finish(
                        local_latent=local_latent,
                        shared_local=shared_local,
                        ffn_in=ffn_source if block.persistent_finish.fuse_shared else None,
                        valid_or_pos=meta.gdp.num_tokens,
                        streams_or_resid=streams,
                        out1=out_1_dst,
                        out2=next_sc_dst,
                        mxfp8_out1=next_mx_dst,
                    )
                    mixer_in = out_1_dst
                    mixer_mx = next_mx_dst
                    shortcut_in = next_sc_dst
                else:
                    assert block.moe is not None and block.end_write_next_read is not None
                    if getattr(block.moe, "k_sharded_up", False):
                        shared_local = block.moe.run_shared_local(
                            ffn_source,
                            encoded_bases=None if ffn_mx is None else ffn_mx.bases,
                        )
                        if block.persistent_gdp is None and routed_ar_in_flight:
                            assert block.routed_ar_task is not None and routed_ar_src is not None
                            block.routed_ar_task.join(
                                shared_local, [routed_ar_src], [scratch.moe.reduced_expert_out]
                            )
                            combined = block.moe.run_norm_and_addmm(
                                scratch.moe.reduced_expert_out, shared_local
                            )
                            assert block.moe.shared_all_reduce is not None
                            end_update = block.moe.shared_all_reduce(combined)
                        else:
                            if block.routed_task is not None:
                                assert side_inputs is not None and side_outputs is not None
                                block.routed_task.join(shared_local, side_inputs, side_outputs)
                                local_latent = side_outputs[0]
                            else:
                                local_latent = routed_local
                            end_update = block.moe.finish_routed_and_combine(local_latent, shared_local)
                        end_extra = None
                    elif getattr(block.moe, "has_fused_collective", False):
                        local_shared = block.moe.run_shared_local(
                            ffn_source,
                            encoded_bases=None if ffn_mx is None else ffn_mx.bases,
                        )
                        if block.routed_task is not None:
                            assert side_inputs is not None and side_outputs is not None
                            block.routed_task.join(local_shared, side_inputs, side_outputs)
                            local_routed = side_outputs[0]
                        else:
                            local_routed = routed_local
                        routed_out, shared_out = block.moe.finish_fused(local_routed, local_shared)
                        end_update = routed_out
                        end_extra = shared_out
                    else:
                        shared_out = block.moe.run_shared(
                            ffn_source,
                            encoded_bases=None if ffn_mx is None else ffn_mx.bases,
                        )
                        if block.routed_task is not None:
                            assert side_inputs is not None and side_outputs is not None
                            block.routed_task.join(shared_out, side_inputs, side_outputs)
                            if block.moe.has_routed_collective:
                                routed_out = block.moe.finish_routed(side_outputs[0])
                            else:
                                routed_out = side_outputs[0]
                        end_update = routed_out
                        end_extra = shared_out
                    if block.steering is not None:
                        assert token_scale is not None
                        end_update = _steer_residual_update(end_update, block.steering, token_scale)
                        if end_extra is not None:
                            end_extra = _steer_residual_update(end_extra, block.steering, token_scale)
                    streams, (next_in, next_mx), next_second = block.end_write_next_read(
                        streams,
                        end_update,
                        extra_update=end_extra,
                        out_streams=streams,
                        out_1=out_1_dst,
                        mxfp8_out_1=scratch.mixer_mx if block.next_emit_mixer_mxfp8 else None,
                        out_2=scratch.shortcut_in if block.next_has_shortcut else None,
                    )
                    assert next_in is not None
                    mixer_in = next_in
                    mixer_mx = next_mx
                    shortcut_in = None if next_second is None else next_second[0]

            final_hidden = mixer_in
        auxiliary = None
        if capture is not None:
            if self._dflash_final_tap is not None:
                self.context_capture(capture, final_hidden, self._dflash_final_tap * self.config.dim)
            auxiliary = capture[0]
        if meta.logit_row_indices is not None:
            assert self._gather_compiled is not None
            launch_triton(
                _gather_rows_bf16_kernel,
                self._gather_compiled,
                (final_hidden, meta.logit_row_indices, scratch.selected_hidden),
                self._gather_grid,
                **self._gather_options,
            )
        emit_logits = (self.lm_head is not None) if compute_logits is None else bool(compute_logits)
        if not emit_logits:
            if return_auxiliary:
                return None, final_hidden, auxiliary
            return None, final_hidden
        if self.lm_head is None:
            raise ValueError("PreparedMistral5Decoder cannot compute logits without an lm_head projection")
        if meta.logit_row_indices is not None:
            logits = self.lm_head(scratch.selected_hidden)
        else:
            logits = self.lm_head(final_hidden)
        if return_auxiliary:
            return logits, final_hidden, auxiliary
        return logits, final_hidden

    def close(self) -> None:
        """Deregister side-stream closures so deleted decoders release pinned MoE, MQA, and DCP tasks."""
        dual_mb = getattr(self, "_dual_mb", None)
        if dual_mb is not None:
            dual_mb.close()
            self._dual_mb = None
            return
        for block in self.blocks:
            if getattr(block, "routed_task", None) is not None:
                block.routed_task.close()
            if getattr(block, "routed_ar_task", None) is not None:
                block.routed_ar_task.close()
            if hasattr(block.mixer, "close"):
                block.mixer.close()

    def __call__(
        self,
        token_ids: torch.Tensor | None = None,
        *,
        metadata: Mistral5Metadata | None = None,
        gdp_records: GDPMultiLayerRecords | None = None,
        compute_logits: bool | None = None,
        capture_metadata=None,
        return_auxiliary: bool = False,
    ):
        """Run embedding lookup followed by the decoder backbone and optional FP32 ``lm_head``."""
        if metadata is not None and metadata is not self.metadata:
            raise ValueError("Bound PreparedMistral5Decoder uses the Mistral5Metadata bound at preparation")
        meta = self.metadata
        if token_ids is not None and token_ids is not meta.token_ids:
            meta.token_ids.copy_(token_ids)
        embed_out = self.embedding()
        return self.forward_embeddings(
            embed_out,
            metadata=meta,
            gdp_records=gdp_records,
            compute_logits=compute_logits,
            capture_metadata=capture_metadata,
            return_auxiliary=return_auxiliary,
        )


__all__ = [
    "DecoderScratch",
    "DecoderWorkspaces",
    "Mistral5Metadata",
    "PreparedMistral5Decoder",
]
