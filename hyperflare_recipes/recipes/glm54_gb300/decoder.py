# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103 GLM-5.4 106-effective-layer LoopLM decoder with inline 4-bit CSF MoE & native FP8 KV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hyperflare_recipes.components.sm103_cutedsl_moe import (
    CuteDslPrefillStager,
    PreparedSm103CuteDslMoE,
    allocate_cutedsl_moe_scratch,
)
from hyperflare_recipes.components.sm103_shadow_lookahead import (
    PreparedShadowLookahead,
    SHADOW_LOOKAHEAD_WS_BYTES,
    ShadowLookaheadConfig,
)

from .config import Glm54Config
from .linear import run_linear_into
from .mla import (
    Glm54MlaScratch,
    PreparedGlm54MlaEngine,
    _c1_prefill_build_indices_kernel,
    glm54_rms_norm_into,
)
from .pool import ContinuationPool
from .sm103_ops import (
    glm54_loop_damp_blend,
    glm54_loop_damp_gate,
)
from .weights import Glm54LayerWeights, Glm54ModelWeights, Glm54SwiGluWeights


@triton.jit
def _fused_silu_mul_kernel(
    GateUpPtr,
    OutPtr,
    NUM_TOKENS,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused ``silu(gate) * up`` over contiguous ``[M, 2 * INTER]`` -> ``[M, INTER]``."""
    tok = tl.program_id(0)
    blk = tl.program_id(1)
    if tok >= NUM_TOKENS:
        return
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < INTER
    row_base = tok.to(tl.int64) * (2 * INTER)
    g = tl.load(GateUpPtr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GateUpPtr + row_base + INTER + cols, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(OutPtr + tok.to(tl.int64) * INTER + cols, y.to(tl.bfloat16), mask=mask)


def glm54_silu_mul_into(gate_up: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m = int(gate_up.shape[0])
    inter = int(out.shape[1])
    block = 512
    _fused_silu_mul_kernel[(m, triton.cdiv(inter, block))](
        gate_up, out, m, INTER=inter, BLOCK=block, num_warps=4
    )
    return out


@triton.jit
def _copy_compact_tap_kernel(
    SrcPtr,
    SrcIdxPtr,
    LiveMaskPtr,
    DstPtr,
    OUT_ROWS,
    HIDDEN: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    DST_COL_OFF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather selected hidden rows into one tap slice of ``dflash_aux`` (zeroed for inactive rows)."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    if row >= OUT_ROWS:
        return
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    live = tl.load(LiveMaskPtr + row) != 0
    src_row = tl.load(SrcIdxPtr + row).to(tl.int64)
    val = tl.load(SrcPtr + src_row * HIDDEN + cols, mask=mask & live, other=0.0)
    tl.store(DstPtr + row.to(tl.int64) * DST_STRIDE + DST_COL_OFF + cols, val, mask=mask)


def _capture_dflash_tap(
    tensor: torch.Tensor,
    dflash_aux: torch.Tensor,
    tap_slot: int,
    src_indices: torch.Tensor | None,
    live_mask: torch.Tensor | None,
) -> None:
    hidden = int(tensor.shape[1])
    col_off = int(tap_slot) * hidden
    if src_indices is None:
        dflash_aux[:, col_off : col_off + hidden].copy_(tensor)
        return
    assert live_mask is not None
    out_rows = int(src_indices.shape[0])
    block = 512
    _copy_compact_tap_kernel[(out_rows, triton.cdiv(hidden, block))](
        tensor,
        src_indices,
        live_mask,
        dflash_aux,
        out_rows,
        HIDDEN=hidden,
        DST_STRIDE=int(dflash_aux.stride(0)),
        DST_COL_OFF=col_off,
        BLOCK=block,
        num_warps=4,
    )


@dataclass(frozen=True)
class Glm54DecoderScratch:
    """Zero-allocation decoder scratch shared across all 106 effective layers for one capacity ``M``."""

    num_tokens: int
    hidden: torch.Tensor  # [M, 6144] bf16
    normed: torch.Tensor  # [M, 6144] bf16
    branch_out: torch.Tensor  # [M, 6144] bf16
    cycle_input: torch.Tensor  # [M, 6144] bf16
    damp_beta: torch.Tensor  # [M] fp32
    # Dense L0..2 SwiGLU scratch (inter = 12288)
    dense_gu: torch.Tensor  # [M, 24576] bf16
    dense_act: torch.Tensor  # [M, 12288] bf16
    # Shared expert scratch (inter = 2048) + separate MXFP8 quant scratch for concurrent side-stream overlap
    shared_gu: torch.Tensor  # [M, 4096] bf16
    shared_act: torch.Tensor  # [M, 2048] bf16
    shared_out: torch.Tensor  # [M, 6144] bf16
    side_act_q: torch.Tensor
    side_act_sf: torch.Tensor
    side_out_pad: torch.Tensor
    side_gemm_ws: torch.Tensor
    # Pre-MLA shadow lookahead scratch (reused across all dynamic prelude/coda layers)
    shadow_normed: torch.Tensor  # [M, 6144] bf16
    shadow_logits: torch.Tensor  # [M, 256] bf16
    shadow_positions: torch.Tensor  # [M] int64 (-1 for inactive tokens)
    router_logits_fp32: torch.Tensor  # [M, 256] fp32 (prefill / non-fused router fallback)
    shadow_ws: torch.Tensor  # [40 MiB] uint8 cuBLASLt workspace
    # MLA + CuteDSL inline-CSF MoE scratch
    mla: Glm54MlaScratch
    moe_shared_scratch: dict[str, torch.Tensor]

    @classmethod
    def allocate(
        cls,
        num_tokens: int,
        max_seq_len: int,
        config: Glm54Config,
        device: torch.device,
        *,
        batch_size: int = 1,
        is_prefill: bool = False,
        gemm_workspace: torch.Tensor | None = None,
        side_gemm_workspace: torch.Tensor | None = None,
        idx_gvr2_ws: torch.Tensor | None = None,
        idx_logits: torch.Tensor | None = None,
        mla_scratch: Glm54MlaScratch | None = None,
        moe_shared_scratch: dict[str, torch.Tensor] | None = None,
        allocate_cold: bool = True,
        moe_quant_format: str = "nvfp4_static",
    ) -> Glm54DecoderScratch:
        from flashinfer.gemm import gemm_base
        from .linear import swizzled_mxfp8_scale_bytes

        m = int(num_tokens)
        h = config.hidden_size
        mla = (
            mla_scratch.slice(m, config, batch_size=batch_size, is_prefill=is_prefill, idx_logits=idx_logits)
            if mla_scratch is not None
            else Glm54MlaScratch.allocate(
                m,
                max_seq_len,
                config,
                device,
                batch_size=batch_size,
                is_prefill=is_prefill,
                gemm_workspace=gemm_workspace,
                idx_gvr2_ws=idx_gvr2_ws,
                idx_logits=idx_logits,
            )
        )
        if side_gemm_workspace is None:
            side_gemm_workspace = torch.empty(
                (max(gemm_base.DEFAULT_WORKSPACE_SIZE, SHADOW_LOOKAHEAD_WS_BYTES),),
                dtype=torch.uint8,
                device=device,
            )

        moe_scratch = (
            moe_shared_scratch
            if moe_shared_scratch is not None
            else allocate_cutedsl_moe_scratch(
                max_tokens=m,
                num_experts=config.n_routed_experts,
                max_hbm_slots=config.n_routed_experts,
                hidden_size=h,
                intermediate_size=config.moe_intermediate_size,
                top_k=config.num_experts_per_tok,
                device=device,
                quant_format=moe_quant_format,
                allocate_cold=allocate_cold,
                allocate_shared_out=False,
            )
        )
        normed = torch.empty((m, h), dtype=torch.bfloat16, device=device)
        # Dense MLP (L0..2) executes strictly after MLA finishes, so dense_gu and dense_act safely
        # alias MLA's disjoint slab_a (q_abs) and slab_c (q_b_out).
        dense_gu_elems = m * 2 * config.intermediate_size
        dense_act_elems = m * config.intermediate_size
        dense_gu = (
            mla.q_abs.reshape(-1)[:dense_gu_elems].view(m, 2 * config.intermediate_size)
            if mla.q_abs.numel() >= dense_gu_elems
            else torch.empty((m, 2 * config.intermediate_size), dtype=torch.bfloat16, device=device)
        )
        dense_act = (
            mla.q_b_out.reshape(-1)[:dense_act_elems].view(m, config.intermediate_size)
            if mla.q_b_out.numel() >= dense_act_elems
            else torch.empty((m, config.intermediate_size), dtype=torch.bfloat16, device=device)
        )
        # Shadow lookahead runs only during decode/verify (never in prefill).
        shadow_normed = normed if is_prefill else torch.empty((m, h), dtype=torch.bfloat16, device=device)
        side_sf_bytes = swizzled_mxfp8_scale_bytes(m, h)
        return cls(
            num_tokens=m,
            hidden=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            normed=normed,
            branch_out=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            cycle_input=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            damp_beta=torch.empty((m,), dtype=torch.float32, device=device),
            dense_gu=dense_gu,
            dense_act=dense_act,
            shared_gu=torch.empty((m, 2 * config.moe_intermediate_size), dtype=torch.bfloat16, device=device),
            shared_act=torch.empty((m, config.moe_intermediate_size), dtype=torch.bfloat16, device=device),
            shared_out=torch.empty((m, h), dtype=torch.bfloat16, device=device),
            side_act_q=torch.empty((m * h,), dtype=torch.uint8, device=device),
            side_act_sf=torch.empty((side_sf_bytes,), dtype=torch.uint8, device=device),
            side_out_pad=torch.empty((m * max(h, 2 * config.moe_intermediate_size),), dtype=torch.bfloat16, device=device),
            side_gemm_ws=side_gemm_workspace,
            shadow_normed=shadow_normed,
            shadow_logits=torch.empty((m, config.n_routed_experts), dtype=torch.bfloat16, device=device),
            shadow_positions=torch.empty((m,), dtype=torch.int64, device=device),
            router_logits_fp32=torch.empty((m, config.n_routed_experts), dtype=torch.float32, device=device),
            shadow_ws=side_gemm_workspace,
            mla=mla,
            moe_shared_scratch=moe_scratch,
        )

    def slice(
        self,
        num_tokens: int,
        config: Glm54Config,
        *,
        batch_size: int = 1,
        is_prefill: bool = False,
    ) -> Glm54DecoderScratch:
        """Return a zero-copy capacity-``num_tokens`` view sharing backing buffers across graph buckets."""
        m = int(num_tokens)
        if m <= 0 or m > self.num_tokens:
            raise ValueError(f"Requested decoder slice num_tokens={m} exceeds allocated capacity {self.num_tokens}")
        return Glm54DecoderScratch(
            num_tokens=m,
            hidden=self.hidden[:m],
            normed=self.normed[:m],
            branch_out=self.branch_out[:m],
            cycle_input=self.cycle_input[:m],
            damp_beta=self.damp_beta[:m],
            dense_gu=self.dense_gu[:m],
            dense_act=self.dense_act[:m],
            shared_gu=self.shared_gu[:m],
            shared_act=self.shared_act[:m],
            shared_out=self.shared_out[:m],
            side_act_q=self.side_act_q,
            side_act_sf=self.side_act_sf,
            side_out_pad=self.side_out_pad,
            side_gemm_ws=self.side_gemm_ws,
            shadow_normed=self.shadow_normed[:m],
            shadow_logits=self.shadow_logits[:m],
            shadow_positions=self.shadow_positions[:m],
            router_logits_fp32=self.router_logits_fp32[:m],
            shadow_ws=self.shadow_ws,
            mla=self.mla.slice(m, config, batch_size=batch_size, is_prefill=is_prefill),
            moe_shared_scratch=self.moe_shared_scratch,
        )


def run_swiglu_into(
    x: torch.Tensor,
    weights: Glm54SwiGluWeights,
    gu_buf: torch.Tensor,
    act_buf: torch.Tensor,
    out: torch.Tensor,
    *,
    act_q: torch.Tensor,
    act_sf: torch.Tensor,
    out_pad_buf: torch.Tensor,
    workspace: torch.Tensor,
) -> torch.Tensor:
    run_linear_into(
        x, weights.gate_up, gu_buf,
        act_q=act_q, act_sf=act_sf, out_pad_buf=out_pad_buf, workspace=workspace,
    )
    glm54_silu_mul_into(gu_buf, act_buf)
    run_linear_into(
        act_buf, weights.down, out,
        act_q=act_q, act_sf=act_sf, out_pad_buf=out_pad_buf, workspace=workspace,
    )
    return out


class PreparedGlm54Decoder:
    """SM103 GLM-5.4 LoopLM decoder executing Prelude(26) -> Loop(28 x 2) -> Coda(24) = 106 layers."""

    def __init__(
        self,
        weights: Glm54ModelWeights,
        scratch: Glm54DecoderScratch,
        *,
        kernel_cache: Path,
        is_prefill: bool = False,
        queue_header: torch.Tensor | None = None,
        shared_stream: torch.cuda.Stream | None = None,
        prefill_stager: CuteDslPrefillStager | None = None,
        compute_sms: int | None = None,
        shadow_heads: dict[int, PreparedShadowLookahead] | None = None,
        shadow_next_heads: dict[int, tuple[PreparedShadowLookahead, torch.Tensor]] | None = None,
        mla_workspace: torch.Tensor | None = None,
        indexer_schedule_reuse: bool = False,
    ) -> None:
        self.weights = weights
        self.config = weights.config
        self.scratch = scratch
        self.device = weights.final_norm.device
        self.is_prefill = bool(is_prefill)
        self.indexer_schedule_reuse = bool(indexer_schedule_reuse)
        self.prefill_stager = prefill_stager

        self.mla = PreparedGlm54MlaEngine(
            self.config,
            scratch.num_tokens,
            self.device,
            inv_freq=weights.inv_freq,
            mrope_axes=weights.mrope_axes,
            hadamard_128=weights.hadamard_128,
            is_prefill=is_prefill,
            workspace_buffer=mla_workspace,
            prefill_scratch=scratch.mla if is_prefill else None,
        )

        # Single shared inline-4-bit-CSF CuteDSL MoE engine reused across all 75 routed layers!
        dyn_layers = [l for l in weights.layers if l.experts is not None and not l.experts.is_full_hbm]
        has_dynamic = bool(dyn_layers)
        has_global_pool = any(l.experts.is_global_pool for l in dyn_layers if l.experts is not None)
        runner_hbm_slots = (
            self.config.n_routed_experts
            if (not has_dynamic or has_global_pool)
            else max(l.experts.hbm_slots for l in dyn_layers if l.experts is not None)
        )
        # For prefill chunks (M >= 512):
        #  - Full-HBM looped layers use wide M-tile (512, 128) at M >= 1024 for peak tensor-core utilization.
        #  - When 2-buffer streaming 3-way TMA staging is active on global-pool dynamic layers
        #    (M >= 512, keeping M = 256 on direct C2C so short sparse tails avoid copying unrouted experts),
        #    both the HBM subset (unified tier) and staged cold slices read HBM3e and use (512, 128) at M >= 1024.
        #  - Without a 2-buffer stager, dual-tier Grace C2C layers use route_tile=256 ((256, 256)) at M >= 1024
        #    to halve multi-tile re-reads of uncached Grace HOST_NUMA weights.
        self._use_streaming_stage = bool(
            self.is_prefill
            and prefill_stager is not None
            and prefill_stager.num_buffers == 2
            and queue_header is not None
            and has_global_pool
            and scratch.num_tokens >= 512
            and all(prefill_stager.supports_layer(l.experts) for l in dyn_layers if l.experts is not None)
        )
        hbm_tactic = None
        unified_tactic = None
        if scratch.num_tokens >= 1024:
            hbm_tactic = (128, ((512, 128), (2, 1), False), ((512, 128), (2, 1), False), (None, None), False)
            unified_tactic = (
                hbm_tactic
                if self._use_streaming_stage
                else (256, ((256, 256), (2, 1), False), ((256, 256), (2, 1), False), (None, None), False)
            )
        self._cold_out_alias: torch.Tensor | None = None
        if self._use_streaming_stage:
            cold_elems = scratch.num_tokens * self.config.hidden_size
            if scratch.mla.q_abs.numel() >= cold_elems:
                self._cold_out_alias = scratch.mla.q_abs.reshape(-1)[:cold_elems].view(
                    scratch.num_tokens, self.config.hidden_size
                )
            else:
                self._cold_out_alias = torch.empty(
                    (scratch.num_tokens, self.config.hidden_size), dtype=torch.bfloat16, device=self.device
                )
        self.moe = PreparedSm103CuteDslMoE(
            num_tokens=scratch.num_tokens,
            num_experts=self.config.n_routed_experts,
            hbm_slots=runner_hbm_slots,
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.moe_intermediate_size,
            top_k=self.config.num_experts_per_tok,
            scaling_factor=self.config.routed_scaling_factor,
            quant_format=weights.parallax.moe_quant_format,
            kernel_cache=kernel_cache,
            device=self.device,
            hbm_tactic=hbm_tactic,
            unified_tactic=unified_tactic,
            queue_header=queue_header,
            full_hbm_only=not has_dynamic,
            global_pool=has_global_pool,
            shared_scratch=scratch.moe_shared_scratch,
            shared_stream=shared_stream,
            compute_sms=compute_sms,
            situ_beta=None,
            situ_linear_beta=None,
        )

        # Pre-MLA (L -> L) and post-MLA (L -> L+1) shadow lookahead publishers for dynamic
        # prelude/coda MoE layers (decode/verify M <= 64). Both run on shared_stream (idle during
        # MLA and after shared_mlp during MoE) so urgent TMA prefetches overlap compute cleanly.
        self.shadow_stream = self.moe.shared_stream
        self._ev_shadow_start = torch.cuda.Event()
        self._ev_shadow_done = torch.cuda.Event()
        self._shadow_heads: dict[int, PreparedShadowLookahead] = {}
        self._shadow_next_heads: dict[int, tuple[PreparedShadowLookahead, torch.Tensor]] = {}
        p = weights.parallax
        if queue_header is not None and p.shadow_lookahead and not self.is_prefill and scratch.num_tokens <= 64:
            if shadow_heads is not None:
                self._shadow_heads = shadow_heads
            else:
                for layer in dyn_layers:
                    if layer.experts is None or layer.router is None or layer.correction is None:
                        continue
                    sw = layer.shadow_weight if layer.shadow_weight is not None else layer.router
                    sb = layer.shadow_logit_bias
                    self._shadow_heads[layer.layer_idx] = PreparedShadowLookahead(
                        sw,
                        config=ShadowLookaheadConfig(
                            target_layer_idx=layer.experts.effective_mover_layer_idx,
                            num_host_experts=layer.experts.num_host_experts,
                            top_k=p.shadow_top_k,
                            max_prefetch=p.shadow_max_prefetch,
                            router_kind="sigmoid_bias",
                            shadow_admit=p.shadow_admit,
                        ),
                        kernel_cache=kernel_cache,
                        logit_bias=sb,
                        correction_bias=layer.correction,
                    )
            if p.shadow_next_lookahead:
                if shadow_next_heads is not None:
                    self._shadow_next_heads = shadow_next_heads
                else:
                    dyn_by_idx = {l.layer_idx: l for l in dyn_layers}
                    for layer in dyn_layers:
                        nxt = dyn_by_idx.get(layer.layer_idx + 1)
                        if (
                            nxt is None
                            or layer.shadow_next_weight is None
                            or nxt.experts is None
                            or nxt.experts.host_tier is None
                            or nxt.correction is None
                        ):
                            continue
                        # Stay within Prelude or within Coda (do not cross the loop boundary).
                        if (layer.layer_idx < self.config.loop_start) != (nxt.layer_idx < self.config.loop_start):
                            continue
                        head = PreparedShadowLookahead(
                            layer.shadow_next_weight,
                            config=ShadowLookaheadConfig(
                                target_layer_idx=nxt.experts.effective_mover_layer_idx,
                                num_host_experts=nxt.experts.num_host_experts,
                                top_k=p.shadow_top_k,
                                max_prefetch=p.shadow_max_prefetch,
                                router_kind="sigmoid_bias",
                                shadow_admit=p.shadow_admit,
                            ),
                            kernel_cache=kernel_cache,
                            logit_bias=layer.shadow_next_logit_bias,
                            correction_bias=nxt.correction,
                        )
                        self._shadow_next_heads[layer.layer_idx] = (head, nxt.experts.host_tier.live_slot_map)

        # Map each looped layer offset (0..27) to its IndexShare bank index (0..6) in scratch.mla.loop_topk_bank
        loop_bank_idx: dict[int, int] = {}
        cur_bank = -1
        for idx in self.config.loop_layer_indices:
            if self.config.is_full_indexer(idx):
                cur_bank += 1
            loop_bank_idx[idx] = max(cur_bank, 0)
        self._loop_bank_idx = loop_bank_idx

    def run_single_layer(
        self,
        layer: Glm54LayerWeights,
        hidden: torch.Tensor,
        *,
        positions: torch.Tensor,
        seq_positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        state_slots: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_cache: torch.Tensor,
        index_cache: torch.Tensor | None = None,
        cycle1_ring: torch.Tensor | None = None,
        cycle1_ring_row_stride: int = 256,
        topk_buf: torch.Tensor | None = None,
        run_indexer: bool = True,
        is_cycle1: bool = False,
        num_live_tokens: torch.Tensor | None = None,
        compute_idx_schedule: bool = True,
        reuse_phys_indices: bool = False,
        build_c1_prefill_indices: bool = True,
        stage_buf_idx: int = 0,
        streaming_slot: int | None = None,
        streaming_buf0: int = 0,
        streaming_next_layer=None,
        moe_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute one GLM-5.4 decoder layer in-place on ``hidden [M, 6144]``."""
        s = self.scratch
        c = self.config
        if moe_positions is None:
            if seq_positions.dtype == torch.int64:
                moe_positions = seq_positions
            else:
                s.shadow_positions.copy_(seq_positions)
                moe_positions = s.shadow_positions

        # 0. Pre-MLA shadow lookahead on shadow_stream (overlapped with MLA for dynamic prelude/coda layers)
        shadow_head = self._shadow_heads.get(layer.layer_idx)
        shadow_launched = False
        if (
            shadow_head is not None
            and not is_cycle1
            and layer.experts is not None
            and layer.experts.host_tier is not None
            and self.moe.queue_header is not None
        ):
            main_stream = torch.cuda.current_stream(self.device)
            self._ev_shadow_start.record(main_stream)
            self.shadow_stream.wait_event(self._ev_shadow_start)
            with torch.cuda.stream(self.shadow_stream):
                glm54_rms_norm_into(hidden, layer.post_attn_norm, s.shadow_normed, eps=c.rms_norm_eps)
                shadow_head.run(
                    s.shadow_normed,
                    target_live_slot_map=layer.experts.host_tier.live_slot_map,
                    queue_header=self.moe.queue_header,
                    positions=moe_positions,
                    out_logits=s.shadow_logits,
                    workspace_buffer=s.shadow_ws,
                )
                self._ev_shadow_done.record(self.shadow_stream)
            shadow_launched = True

        # 0b. Pre-MLA FIFO enqueue of Slice 1 for 3-way streaming TMA prefill so the 8-SM mover
        # transitions S0 -> S1 during MLA with zero idle C2C gap.
        if (
            streaming_slot is not None
            and self.prefill_stager is not None
            and self.moe.queue_header is not None
            and layer.experts is not None
            and not layer.experts.is_full_hbm
        ):
            self.prefill_stager.start_balanced_slice(
                self.moe.queue_header,
                layer.experts,
                slot=streaming_slot,
                slice_idx=1,
                buf_idx=streaming_buf0 ^ 1,
            )

        # 1. Input RMSNorm + MLA + residual add
        glm54_rms_norm_into(hidden, layer.input_norm, s.normed, eps=c.rms_norm_eps)
        self.mla.run_layer(
            s.normed,
            layer.attention,
            s.mla,
            positions=positions,
            seq_positions=seq_positions,
            slot_mapping=slot_mapping,
            block_table=block_table,
            requests=requests,
            state_slots=state_slots,
            seq_lens=seq_lens,
            kv_cache=kv_cache,
            index_cache=index_cache,
            cycle1_ring=cycle1_ring,
            cycle1_ring_row_stride=cycle1_ring_row_stride,
            topk_buf=topk_buf,
            run_indexer=run_indexer,
            is_cycle1=is_cycle1,
            num_live_tokens=num_live_tokens,
            compute_idx_schedule=compute_idx_schedule,
            reuse_phys_indices=reuse_phys_indices,
            build_c1_prefill_indices=build_c1_prefill_indices,
            out=s.branch_out,
        )
        if shadow_launched:
            torch.cuda.current_stream(self.device).wait_event(self._ev_shadow_done)
        hidden.add_(s.branch_out)

        # 2. Post-attention RMSNorm + Dense MLP (L0..2) or Inline-4-bit-CSF MoE + Shared Expert (L3..77)
        glm54_rms_norm_into(hidden, layer.post_attn_norm, s.normed, eps=c.rms_norm_eps)
        if layer.dense_mlp is not None:
            run_swiglu_into(
                s.normed,
                layer.dense_mlp,
                s.dense_gu,
                s.dense_act,
                s.branch_out,
                act_q=s.mla.mxfp8_act_q,
                act_sf=s.mla.mxfp8_act_sf,
                out_pad_buf=s.mla.mxfp8_out_pad,
                workspace=s.mla.gemm_workspace,
            )
        else:
            assert layer.experts is not None and layer.router is not None and layer.correction is not None
            shared_mlp = layer.shared_mlp
            next_shadow = None if is_cycle1 else self._shadow_next_heads.get(layer.layer_idx)

            def _shared_fn(x_in: torch.Tensor) -> torch.Tensor:
                assert shared_mlp is not None
                out_sh = run_swiglu_into(
                    x_in,
                    shared_mlp,
                    s.shared_gu,
                    s.shared_act,
                    s.shared_out,
                    act_q=s.side_act_q,
                    act_sf=s.side_act_sf,
                    out_pad_buf=s.side_out_pad,
                    workspace=s.side_gemm_ws,
                )
                if next_shadow is not None and self.moe.queue_header is not None:
                    next_head, next_live_map = next_shadow
                    next_head.run(
                        x_in,
                        target_live_slot_map=next_live_map,
                        queue_header=self.moe.queue_header,
                        positions=moe_positions,
                        out_logits=s.shadow_logits,
                        workspace_buffer=s.shadow_ws,
                    )
                return out_sh

            router_logits = None
            if not self.moe.supports_fused_bf16_router(layer.router):
                torch.matmul(s.normed, layer.router.T, out=s.shadow_logits)
                s.router_logits_fp32.copy_(s.shadow_logits)
                router_logits = s.router_logits_fp32
            if streaming_slot is not None and self.prefill_stager is not None and self._cold_out_alias is not None:
                self.moe.forward_layer_streaming_3way(
                    s.normed,
                    router_logits,
                    layer.correction,
                    layer.experts,
                    _shared_fn if shared_mlp is not None else None,
                    s.branch_out,
                    prefill_stager=self.prefill_stager,
                    slot=streaming_slot,
                    buf0=streaming_buf0,
                    cold_out=self._cold_out_alias,
                    next_layer=streaming_next_layer,
                    use_dekker=self.moe.queue_header is not None,
                    positions=moe_positions,
                    router_weight=layer.router,
                )
            else:
                use_stage = (
                    self.is_prefill
                    and self.prefill_stager is not None
                    and not layer.experts.is_full_hbm
                    and not layer.experts.is_global_pool
                    and s.num_tokens >= 128
                )
                self.moe.forward_layer(
                    s.normed,
                    router_logits,
                    layer.correction,
                    layer.experts,
                    _shared_fn if shared_mlp is not None else None,
                    s.branch_out,
                    use_dekker=not layer.experts.is_full_hbm and self.moe.queue_header is not None,
                    prefill_stager=self.prefill_stager if use_stage else None,
                    stage_buf_idx=stage_buf_idx,
                    selective_stage=use_stage,
                    positions=moe_positions,
                    router_weight=layer.router,
                )
        hidden.add_(s.branch_out)
        return hidden

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        pool: ContinuationPool,
        *,
        positions: torch.Tensor,
        seq_positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        state_slots: torch.Tensor,
        seq_lens: torch.Tensor,
        num_live_tokens: torch.Tensor | None = None,
        out_hidden: torch.Tensor | None = None,
        apply_final_norm: bool = True,
        dflash_aux: torch.Tensor | None = None,
        dflash_tap_ids: tuple[int, ...] = (),
        dflash_src_indices: torch.Tensor | None = None,
        dflash_live_mask: torch.Tensor | None = None,
        dflash_final_norm_tap: bool = True,
    ) -> torch.Tensor:
        """Run full 106-effective-layer GLM-5.4 LoopLM forward into ``out_hidden [M, 6144]``."""
        c = self.config
        s = self.scratch
        w = self.weights
        layer_by_idx = {l.layer_idx: l for l in w.layers}
        hidden = s.hidden
        hidden.copy_(inputs_embeds)
        if seq_positions.dtype == torch.int64:
            moe_positions = seq_positions
        else:
            s.shadow_positions.copy_(seq_positions)
            moe_positions = s.shadow_positions

        tap_slots: dict[int, int] = (
            {int(tid): slot for slot, tid in enumerate(dflash_tap_ids)}
            if (dflash_aux is not None and dflash_tap_ids)
            else {}
        )

        def _maybe_tap(visit: int, tensor: torch.Tensor) -> None:
            slot = tap_slots.get(visit)
            if slot is not None:
                assert dflash_aux is not None
                _capture_dflash_tap(tensor, dflash_aux, slot, dflash_src_indices, dflash_live_mask)

        # Pre-compute dynamic layer schedules for 3-way streaming FIFO TMA prefill across Prelude and Coda.
        prelude_dyn_schedule: dict[int, tuple[int, int, object | None]] = {}
        coda_dyn_schedule: dict[int, tuple[int, int, object | None]] = {}
        first_prelude_dyn_exp = None
        first_coda_dyn_exp = None
        if self._use_streaming_stage and self.prefill_stager is not None and self.moe.queue_header is not None:
            pre_dyn = [
                layer_by_idx[i]
                for i in range(c.loop_prelude_layers)
                if i in layer_by_idx
                and layer_by_idx[i].experts is not None
                and not layer_by_idx[i].experts.is_full_hbm
            ]
            for k, l_obj in enumerate(pre_dyn):
                nxt = pre_dyn[k + 1].experts if (k + 1 < len(pre_dyn)) else None
                prelude_dyn_schedule[l_obj.layer_idx] = (k & 1, k & 1, nxt)
            if pre_dyn:
                first_prelude_dyn_exp = pre_dyn[0].experts

            cd_dyn = [
                layer_by_idx[i]
                for i in range(c.loop_end, c.num_hidden_layers)
                if i in layer_by_idx
                and layer_by_idx[i].experts is not None
                and not layer_by_idx[i].experts.is_full_hbm
            ]
            for k, l_obj in enumerate(cd_dyn):
                nxt = cd_dyn[k + 1].experts if (k + 1 < len(cd_dyn)) else None
                coda_dyn_schedule[l_obj.layer_idx] = (k & 1, k & 1, nxt)
            if cd_dyn:
                first_coda_dyn_exp = cd_dyn[0].experts

        # --- Stage 1: Prelude (L0 .. L25, effective visits 0 .. 25) ---
        if first_prelude_dyn_exp is not None and self.prefill_stager is not None and self.moe.queue_header is not None:
            # Stage first dynamic prelude layer's Slice 0 during dense L0..L2 (zero wait on L3).
            self.prefill_stager.prepare_balanced_slices(first_prelude_dyn_exp, slot=0)
            self.prefill_stager.start_balanced_slice(
                self.moe.queue_header, first_prelude_dyn_exp, slot=0, slice_idx=0, buf_idx=0
            )
        idx_schedule_built = False
        phys_valid = False
        for idx in range(c.loop_prelude_layers):
            _maybe_tap(idx, hidden)
            layer = layer_by_idx.get(idx)
            if layer is None:
                continue
            is_full_idx = c.is_full_indexer(idx)
            idx_cache = pool.index_cache(idx) if is_full_idx else None
            sched_entry = prelude_dyn_schedule.get(idx)
            reuse_phys = phys_valid and (not is_full_idx)
            self.run_single_layer(
                layer,
                hidden,
                positions=positions,
                seq_positions=seq_positions,
                slot_mapping=slot_mapping,
                block_table=block_table,
                requests=requests,
                state_slots=state_slots,
                seq_lens=seq_lens,
                kv_cache=pool.mla_kv_cache(idx),
                index_cache=idx_cache,
                topk_buf=s.mla.cur_topk,
                run_indexer=is_full_idx,
                is_cycle1=False,
                num_live_tokens=num_live_tokens,
                compute_idx_schedule=(not idx_schedule_built) or not getattr(self, "indexer_schedule_reuse", False),
                reuse_phys_indices=reuse_phys,
                stage_buf_idx=idx,
                streaming_slot=None if sched_entry is None else sched_entry[0],
                streaming_buf0=0 if sched_entry is None else sched_entry[1],
                streaming_next_layer=None if sched_entry is None else sched_entry[2],
                moe_positions=moe_positions,
            )
            if is_full_idx:
                idx_schedule_built = True
            phys_valid = True

        # --- Stage 2: Loop Cycle 0 (L26 .. L53, effective visits 26 .. 53) with loop_region_gate_1_0 ---
        has_loop = any(idx in layer_by_idx for idx in range(c.loop_start, c.loop_end))
        last_c0_topk = s.mla.cur_topk
        coda_primed = False
        if has_loop:
            s.cycle_input.copy_(hidden)
            glm54_loop_damp_gate(s.cycle_input, w.loop_damp_weights[0], w.loop_damp_biases[0], s.damp_beta)
            last_c0_bank = -1
            for idx in range(c.loop_start, c.loop_end):
                _maybe_tap(idx, hidden)
                layer = layer_by_idx.get(idx)
                if layer is None:
                    continue
                bank_i = self._loop_bank_idx[idx]
                bank_buf = s.mla.loop_topk_bank[bank_i]
                is_full_idx = c.is_full_indexer(idx)
                idx_cache = pool.index_cache(idx) if is_full_idx else None
                reuse_phys = phys_valid and (not is_full_idx) and (bank_i == last_c0_bank)
                self.run_single_layer(
                    layer,
                    hidden,
                    positions=positions,
                    seq_positions=seq_positions,
                    slot_mapping=slot_mapping,
                    block_table=block_table,
                    requests=requests,
                    state_slots=state_slots,
                    seq_lens=seq_lens,
                    kv_cache=pool.mla_kv_cache(idx),
                    index_cache=idx_cache,
                    topk_buf=bank_buf,
                    run_indexer=is_full_idx,
                    is_cycle1=False,
                    num_live_tokens=num_live_tokens,
                    compute_idx_schedule=(not idx_schedule_built) or not getattr(self, "indexer_schedule_reuse", False),
                    reuse_phys_indices=reuse_phys,
                    stage_buf_idx=idx,
                    moe_positions=moe_positions,
                )
                if is_full_idx:
                    idx_schedule_built = True
                phys_valid = True
                last_c0_bank = bank_i
                last_c0_topk = bank_buf
            glm54_loop_damp_blend(s.cycle_input, hidden, s.damp_beta)

            # --- Stage 3: Loop Cycle 1 (L26 .. L53, effective visits 54 .. 81) ---
            s.cycle_input.copy_(hidden)
            glm54_loop_damp_gate(s.cycle_input, w.loop_damp_weights[1], w.loop_damp_biases[1], s.damp_beta)
            c1_indices_built = False
            if self.is_prefill and s.mla.c1_prefill_slab is not None:
                _c1_prefill_build_indices_kernel[(s.num_tokens,)](
                    state_slots,
                    seq_positions,
                    s.mla.c1_write_slots,
                    s.mla.c1_extra_indices,
                    s.mla.c1_extra_lengths,
                    s.num_tokens,
                    SWA_WINDOW=c.loop_swa_window,
                    num_warps=4,
                )
                c1_indices_built = True
            loop_present = [i for i in range(c.loop_start, c.loop_end) if i in layer_by_idx]
            last_loop_idx = loop_present[-1] if loop_present else -1
            last_c1_bank = -1
            for idx in range(c.loop_start, c.loop_end):
                _maybe_tap(idx + c.loop_layers, hidden)
                layer = layer_by_idx.get(idx)
                if layer is None:
                    continue
                if (
                    idx == last_loop_idx
                    and first_coda_dyn_exp is not None
                    and self.prefill_stager is not None
                    and self.moe.queue_header is not None
                ):
                    # Stage first dynamic coda layer's Slice 0 during final Cycle-1 full-HBM layer (zero wait on L54).
                    self.prefill_stager.prepare_balanced_slices(first_coda_dyn_exp, slot=0)
                    self.prefill_stager.start_balanced_slice(
                        self.moe.queue_header, first_coda_dyn_exp, slot=0, slice_idx=0, buf_idx=0
                    )
                    coda_primed = True
                bank_i = self._loop_bank_idx[idx]
                bank_buf = s.mla.loop_topk_bank[bank_i]
                reuse_phys = phys_valid and (bank_i == last_c1_bank)
                self.run_single_layer(
                    layer,
                    hidden,
                    positions=positions,
                    seq_positions=seq_positions,
                    slot_mapping=slot_mapping,
                    block_table=block_table,
                    requests=requests,
                    state_slots=state_slots,
                    seq_lens=seq_lens,
                    kv_cache=pool.mla_kv_cache(idx),
                    index_cache=None,
                    cycle1_ring=pool.cycle1_ring(idx),
                    cycle1_ring_row_stride=pool.ring_row_tokens,
                    topk_buf=bank_buf,
                    run_indexer=False,
                    is_cycle1=True,
                    num_live_tokens=num_live_tokens,
                    compute_idx_schedule=False,
                    reuse_phys_indices=reuse_phys,
                    build_c1_prefill_indices=not c1_indices_built,
                    stage_buf_idx=idx,
                    moe_positions=moe_positions,
                )
                phys_valid = True
                last_c1_bank = bank_i
            glm54_loop_damp_blend(s.cycle_input, hidden, s.damp_beta)

        # --- Stage 4: Coda (L54 .. L77, effective visits 82 .. 105) ---
        if has_loop:
            s.mla.cur_topk.copy_(last_c0_topk)
        if (
            not coda_primed
            and first_coda_dyn_exp is not None
            and self.prefill_stager is not None
            and self.moe.queue_header is not None
        ):
            self.prefill_stager.prepare_balanced_slices(first_coda_dyn_exp, slot=0)
            self.prefill_stager.start_balanced_slice(
                self.moe.queue_header, first_coda_dyn_exp, slot=0, slice_idx=0, buf_idx=0
            )
        phys_valid = False
        for idx in range(c.loop_end, c.num_hidden_layers):
            _maybe_tap(idx + c.loop_layers, hidden)
            layer = layer_by_idx.get(idx)
            if layer is None:
                continue
            is_full_idx = c.is_full_indexer(idx)
            idx_cache = pool.index_cache(idx) if is_full_idx else None
            sched_entry = coda_dyn_schedule.get(idx)
            reuse_phys = phys_valid and (not is_full_idx)
            self.run_single_layer(
                layer,
                hidden,
                positions=positions,
                seq_positions=seq_positions,
                slot_mapping=slot_mapping,
                block_table=block_table,
                requests=requests,
                state_slots=state_slots,
                seq_lens=seq_lens,
                kv_cache=pool.mla_kv_cache(idx),
                index_cache=idx_cache,
                topk_buf=s.mla.cur_topk,
                run_indexer=is_full_idx,
                is_cycle1=False,
                num_live_tokens=num_live_tokens,
                compute_idx_schedule=(not idx_schedule_built) or not getattr(self, "indexer_schedule_reuse", False),
                reuse_phys_indices=reuse_phys,
                stage_buf_idx=idx,
                streaming_slot=None if sched_entry is None else sched_entry[0],
                streaming_buf0=0 if sched_entry is None else sched_entry[1],
                streaming_next_layer=None if sched_entry is None else sched_entry[2],
                moe_positions=moe_positions,
            )
            if is_full_idx:
                idx_schedule_built = True
            phys_valid = True

        dst = s.normed if out_hidden is None else out_hidden
        if apply_final_norm:
            glm54_rms_norm_into(hidden, w.final_norm, dst, eps=c.rms_norm_eps)
        else:
            dst.copy_(hidden)
        _maybe_tap(c.effective_num_hidden_layers, dst if dflash_final_norm_tap else hidden)
        return dst
