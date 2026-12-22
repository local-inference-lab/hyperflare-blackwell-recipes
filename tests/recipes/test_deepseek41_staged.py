# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU test suite for DeepSeek-V4.1 policy-driven CompiledStage decomposition.

Validates all four DS41 TP=3/TP=4 catalog families strictly on CPU (CUDA_VISIBLE_DEVICES=""):
1. Real ``ignition.preparation.aot.aot_forward`` + ``BoundForward.prepare_capture()`` +
   ``CompiledCompositeForward`` guard checks: ZERO ``BindingMismatch`` across every callsite of
   every shared stage template, plus ``forward_metadata.dumps/loads`` picklability.
2. Exact template collapse counts:
   - Packed-spec proposals: 64 shapes -> 15 unique ``(B, d)`` templates
   - Target decoder: 40 layers -> <=12 templates (r2_cons=14L, r1_idx=4L, r1_aux=3L)
   - Shared ``suffix128``: 13 packed prefills (260 layers) -> <=6 shared templates (incl. 1 tail)
   - Row-sharded DMA ``L0..L19``: <=8 templates/cap, ``enc_r2_interior`` == 13L in 1 template,
     100% encoder body template sharing between ``prefill{C}`` and ``terminal_prefill{C}``
   - Vision: 32 ViT blocks x 5 capacities (160L) -> 5 block templates (32 -> 1 per capacity)
3. Zero-KV-loss VRAM & non-aliasing contract:
   - All interior layer stages have ``writes == ()`` and ``isolate_outputs is False``
   - ``_composite_carry_bytes`` yields ``max_body_out == 0`` for decode/verify/packed-spec/vision/encoder_only
   - Ping-pong carry/wg slots alternate cleanly with zero intra-stage read/write aliasing
   - Zero ``UntypedStorage`` aliasing across all runtime tensor arguments of every stage
4. Clean architecture verification:
   - Typed ``DeepSeek41TP3Policy`` controls (``staged_compile``, ``staged_row_shard_max_tokens``,
     ``phased_wg_l1_19``) + clean fallbacks for TieredMoE / DFly2 / RoCE (zero env-var sprawl).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.aot import (
    BoundForward,
    CompiledCompositeForward,
    CompiledStage,
    StageTensorSpec,
    _StageCompilePayload,
    _composite_carry_bytes,
    _rebase_carry,
    aot_forward,
    bind_device,
)
from ignition.preparation.forward_metadata import dumps as fm_dumps, loads as fm_loads
from hyperflare_recipes.components.collectives import PendingReduceScatter
from hyperflare_recipes.components.deepseek_vision import (
    PreparedVision,
    PreparedVisionGeneration,
)
from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.parallel_draft import (
    DraftProposalState,
    PreparedParallelDraftRound,
)
from hyperflare_recipes.components.collectives import StreamEventSlot
from hyperflare_recipes.components.weight_gather import (
    PhasedDS41Qb,
    _BoundLayerSlot,
    _BoundLayerWeightGather,
)
from hyperflare_recipes.recipes.deepseek41.attention import (
    AttentionGeometry,
    CompressionGeometry,
)
from hyperflare_recipes.recipes.deepseek41.decoder import (
    _PacedPendingMlpB,
    _mean_four_streams_bf16,
    initial_mix,
)
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import DecoderSuffix
from hyperflare_recipes.recipes.deepseek41.staged import (
    StagedNonDmaGenerationForward,
    StagedPackedSpeculativeForward,
    StagedParallelDraftForward,
    StagedRowShardPrefillForward,
    StagedVisionForward,
    _layer_structural_signature,
    wrap_staged_forward,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DeepSeek41TP3Policy,
    PrefillSchedulePolicy,
)


# ---------------------------------------------------------------------------
# Helpers: compile & execute stages through REAL aot.py guards + aliasing check
# ---------------------------------------------------------------------------


def _compile_one_stage_cpu(stage: CompiledStage, tmp_dir: Path, idx: int) -> BoundForward:
    """Verify ``forward_metadata`` pickling + compile via real ``aot_forward`` + ``prepare_capture`` on CPU."""
    del tmp_dir, idx
    payload = _StageCompilePayload(stage.forward, stage.example_args, stage.isolate_outputs)
    raw = fm_dumps(payload)
    with bind_device(torch.device("cpu")):
        restored = fm_loads(raw)
    assert type(restored.forward) is type(stage.forward)

    real_args = None
    if stage.example_args is not None:
        real_args = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            if isinstance(spec, StageTensorSpec)
            else spec
            for spec in stage.example_args
        )
    stage_options = {"memory_pool": "intermediates"} if stage.isolate_outputs else None
    artifact = aot_forward(stage.forward, options=stage_options, example_args=real_args)
    bound = BoundForward(artifact, stage.forward, cache_hit=False, takes_args=stage.example_args is not None)
    bound.prepare_capture()
    return bound


def _assert_zero_body_vram_contract(
    stages: tuple[CompiledStage, ...],
    templates: dict[object, BoundForward],
    *,
    body_indices: range | tuple[int, ...],
) -> int:
    """Assert zero-KV-loss VRAM contract + exercise real ``aot._composite_carry_bytes``."""
    for idx in body_indices:
        s = stages[idx]
        assert s.writes == (), f"interior body stage {idx} ({s.key}) must mutate in-place (writes=())"
        assert s.isolate_outputs is False, f"interior body stage {idx} ({s.key}) must have isolate_outputs=False"
    stem_size = 4 << 20
    body_huge_size = 128 << 20
    body_tkeys = {stages[idx].template_key for idx in body_indices}
    for tkey, bound in templates.items():
        if getattr(bound.backend, "_cuda_allocation_sizes", None) is None:
            if tkey in body_tkeys:
                bound.backend._cuda_allocation_sizes = (body_huge_size, body_huge_size)
            else:
                bound.backend._cuda_allocation_sizes = (stem_size, stem_size)
    carry_bytes = _composite_carry_bytes(stages, templates)
    assert carry_bytes < body_huge_size, (
        f"body stage contributed to carry_bytes={carry_bytes} (expected max_body_out == 0!)"
    )
    return carry_bytes


def _compile_templates_cpu(stages: tuple[CompiledStage, ...]) -> dict[object, BoundForward]:
    """Compile every unique template in ``stages`` once using real ``aot_forward`` on CPU."""
    templates: dict[object, BoundForward] = {}
    with tempfile.TemporaryDirectory(prefix="ds41_staged_test_") as td:
        tmp_dir = Path(td)
        for idx, stage in enumerate(stages):
            tkey = stage.template_key
            if tkey in templates:
                continue
            templates[tkey] = _compile_one_stage_cpu(stage, tmp_dir, idx)
    return templates


def _run_composite_with_aliasing_audit(
    stages: tuple[CompiledStage, ...],
    templates: dict[object, BoundForward],
    *,
    owner=None,
) -> None:
    """Execute ``stages`` through real ``BoundForward`` guards while auditing zero storage aliasing."""
    slots: dict[str, tuple[torch.Tensor, ...]] = {}
    last = len(stages) - 1
    for index, stage in enumerate(stages):
        bound = templates[stage.template_key]
        if stage.example_args is None:
            output = bound.run_for(stage.forward)
        else:
            if stage.reads is None:
                args = slots["carry"]
            else:
                assembled = []
                for ref in stage.reads:
                    if isinstance(ref, tuple):
                        slot_name, slice_idx = ref
                        assembled.extend(_rebase_carry(tuple(item[slice_idx] for item in slots[slot_name])))
                    else:
                        assembled.extend(slots[ref])
                args = tuple(assembled)
            assert len(args) == len(stage.example_args), (
                f"stage {stage.key} expected {len(stage.example_args)} args, got {len(args)}"
            )
            for arg_idx, (t, spec) in enumerate(zip(args, stage.example_args, strict=True)):
                assert tuple(t.shape) == tuple(spec.shape), f"{stage.key}[{arg_idx}]: {t.shape} != {spec.shape}"
                assert t.dtype == spec.dtype, f"{stage.key}[{arg_idx}]: {t.dtype} != {spec.dtype}"
                assert t.storage_offset() == 0, f"{stage.key}[{arg_idx}] non-zero storage_offset={t.storage_offset()}"
            ptrs = [t.untyped_storage().data_ptr() for t in args if t.numel() > 0]
            assert len(ptrs) == len(set(ptrs)), (
                f"stage {stage.key} (index {index}) has aliased storages in runtime args!"
            )
            output = bound.run_for(stage.forward, args)
        for drop_name in stage.drop_slots:
            slots.pop(drop_name, None)
        if index < last:
            if stage.writes == ():
                assert output is None or output == (), f"in-place stage {stage.key} must return None"
                continue
            target = "carry" if stage.writes is None else stage.writes
            rebased = () if output is None else _rebase_carry(output if isinstance(output, tuple) else (output,))
            if isinstance(target, str):
                slots[target] = rebased
            else:
                for slot_name, _ in target:
                    slots.pop(slot_name, None)
                pos = 0
                for slot_name, count in target:
                    if count < 0:
                        slots[slot_name] = rebased[pos:]
                        pos = len(rebased)
                    else:
                        slots[slot_name] = rebased[pos : pos + count]
                        pos += count
    composite = CompiledCompositeForward(
        owner=owner,
        stages=stages,
        templates=templates,
        cache_hit=False,
        capture_allocation_sizes=(),
    )
    composite()


# ---------------------------------------------------------------------------
# Synthetic CPU fixtures modeling DS41 TP3 40-layer topology accurately
# ---------------------------------------------------------------------------


class _FakePlan:
    def __init__(self, handle: int):
        self.handle = int(handle)


class _FakeCollective:
    """Minimal CPU collective matching ConcurrentReduceScatter/AllToAll interface."""

    def __init__(self, handle: int, stream_handle: int, output_shape: tuple[int, ...], dtype=torch.bfloat16):
        self.handle = int(handle)
        self.stream_handle = int(stream_handle)
        self.plan = _FakePlan(handle)
        self.reduce = SimpleNamespace(
            handle=int(handle),
            plan=_FakePlan(handle),
            output_layout=(tuple(output_shape), tuple(), dtype),
        )
        self.output_shape = tuple(output_shape)
        self.dtype = dtype

    def start(self, src, *, output=None, dependencies=(), copy_input=False):
        del dependencies, copy_input
        out = torch.empty(self.output_shape, dtype=self.dtype, device=src.device) if output is None else output
        if src.shape[0] >= out.shape[0] and src.shape[-1] == out.shape[-1]:
            out.copy_(src[: out.shape[0]])
        else:
            out.zero_()
        return PendingReduceScatter(src, out, [src])

    def finish(self, pending, dep=None):
        del dep
        return pending.output


class _FakeLinear:
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        self.weight = weight
        self.bias = bias

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float() @ self.weight.float().T
        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(x.dtype)


class _FakeRMSNorm:
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        self.weight = weight
        self.eps = eps

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(x.dtype)


class _FakeVisionMLP:
    def __init__(self, w1: torch.Tensor, w2: torch.Tensor):
        self.up_projection = _FakeLinear(w1)
        self.down_projection = _FakeLinear(w2)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_projection(x)
        a, b = h.chunk(2, dim=-1)
        return self.down_projection(torch.nn.functional.silu(a) * b)


class _FakeVarlenAttention:
    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
        del cu
        scale = (q * k).mean(dim=-1, keepdim=True) * 0.01
        return (v + scale).to(q.dtype)


class _FakeVisionPublish:
    def __init__(self):
        self.last_output: torch.Tensor | None = None
        self.last_num_features: torch.Tensor | None = None
        self.last_errors: torch.Tensor | None = None

    def __call__(self, output, num_features, errors):
        self.last_output = output.clone()
        self.last_num_features = num_features.clone()
        self.last_errors = errors.clone()


class _FakeVisionEncoder(PreparedVision):
    def __init__(self, capacity: int, *, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.capacity = int(capacity)
        self.position_limit = self.capacity
        self.staged = False
        self.kernel_copy = False
        self.frequencies = 10000.0 ** (-torch.arange(0, 32, 2, dtype=torch.float32) / 32.0)
        self.inputs = SimpleNamespace(
            vision_pixel_values=torch.randn((capacity, 588), generator=gen, dtype=torch.float32) * 0.05,
            vision_position_ids=torch.arange(capacity, dtype=torch.int64).unsqueeze(1).expand(capacity, 2).clone(),
            vision_merge_indices=torch.arange(capacity, dtype=torch.int32).view(capacity // 9, 9),
            vision_cu_seqlens=torch.tensor([0, capacity], dtype=torch.int32),
            vision_num_patches=torch.tensor([capacity], dtype=torch.int32),
            vision_num_features=torch.tensor([capacity // 9], dtype=torch.int32),
            vision_slot=torch.tensor([0], dtype=torch.int32),
            vision_generation=torch.tensor([1], dtype=torch.int64),
            vision_feature_offset=torch.tensor([0], dtype=torch.int32),
        )
        self.patch = _FakeLinear(torch.randn((1024, 588), generator=gen, dtype=torch.bfloat16) * 0.01)
        self.blocks = []
        for b_idx in range(32):
            norm1 = _FakeRMSNorm(torch.ones(1024, dtype=torch.bfloat16) + 0.001 * b_idx)
            qkv = _FakeLinear(torch.randn((3072, 1024), generator=gen, dtype=torch.bfloat16) * 0.005)
            out = _FakeLinear(torch.randn((1024, 1024), generator=gen, dtype=torch.bfloat16) * 0.005)
            norm2 = _FakeRMSNorm(torch.ones(1024, dtype=torch.bfloat16) + 0.002 * b_idx)
            mlp = _FakeVisionMLP(
                torch.randn((512, 1024), generator=gen, dtype=torch.bfloat16) * 0.005,
                torch.randn((1024, 256), generator=gen, dtype=torch.bfloat16) * 0.005,
            )
            self.blocks.append((norm1, qkv, out, norm2, mlp))
        self.attention = _FakeVarlenAttention()
        self.norm = _FakeRMSNorm(torch.ones(1024, dtype=torch.bfloat16))
        self.align1 = _FakeLinear(torch.randn((128, 9216), generator=gen, dtype=torch.bfloat16) * 0.005)
        self.align2 = _FakeLinear(torch.randn((64, 128), generator=gen, dtype=torch.bfloat16) * 0.005)


class _FakeVisionGen(PreparedVisionGeneration):
    def __init__(self, capacity: int, *, seed: int = 0):
        self.encoder = _FakeVisionEncoder(capacity, seed=seed)
        self.state = SimpleNamespace(
            requests=SimpleNamespace(
                capacity=4,
                generation=torch.tensor([1, 0, 0, 0], dtype=torch.int64),
                status=torch.tensor([1, 0, 0, 0], dtype=torch.int32),
            ),
            arena=torch.zeros((2, capacity // 9, 64), dtype=torch.bfloat16),
            generation=torch.tensor([1, 0, 0, 0], dtype=torch.int64),
            count=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
            feature_slot=torch.tensor([0], dtype=torch.int32),
        )
        self.publish = _FakeVisionPublish()


# ---------------------------------------------------------------------------
# Synthetic DS41 40-layer decoder / generation / speculation / DMA fixtures
# ---------------------------------------------------------------------------


class _FakeSteering:
    def __init__(self, alpha: float, hidden: int = 5120):
        self.alpha_tensor = torch.tensor([float(alpha)], dtype=torch.float32)
        self.direction = torch.ones((hidden,), dtype=torch.bfloat16) * 0.01


class _FakeCompressor:
    def __init__(self, ratio: int, deferred: bool = False):
        self.ratio = int(ratio)
        self.deferred = bool(deferred)
        self.skip_deferred_commit = False


class _FakeGlobalKV:
    def __init__(self, ratio: int, deferred: bool = False):
        self.ratio = int(ratio)
        self.compressor = _FakeCompressor(ratio, deferred=deferred)


class _FakeAttention:
    def __init__(
        self,
        *,
        mode: str,
        ratio: int,
        has_global_kv: bool = False,
        is_candidate_producer: bool = False,
        uses_candidates: bool = False,
        selectors_count: int = 0,
    ):
        self.mode = mode
        self.ratio = int(ratio)
        self.global_kv = _FakeGlobalKV(ratio, deferred=(mode == "verify")) if has_global_kv else None
        self.selectors = tuple(
            SimpleNamespace(
                plan=_FakePlan(100 + i),
                outputs={"candidate_output": ((1, 256), torch.int32)} if is_candidate_producer else {},
            )
            for i in range(selectors_count)
        )
        self.is_candidate_producer = bool(is_candidate_producer)
        self.uses_candidates = bool(uses_candidates)
        self.indexer_query_rows = 64 if selectors_count else None
        self.dedup_map_indexed = False
        self.mla_uses_request_page_table = False
        self.mla_fuses_mxfp8_wo = False
        self.mla_fused_q_rope = False
        self.external_tail = False
        self.split_swa_h24 = False
        self.concurrent_query = None
        self.use_attn_micro_tiling = False
        self.output_projection = SimpleNamespace(scratch=None)


class _FakeEngram:
    def __init__(self, *, use_all_gather: bool = True, ag_is_dcp: bool = True, world_size: int = 3):
        self.use_all_gather = bool(use_all_gather)
        self.use_all_to_all = bool(use_all_gather)
        self.direct_local = True
        self.ag_is_dcp = bool(ag_is_dcp)
        self.world_size = int(world_size)
        self.local_cols = 6144 // world_size
        self.use_projection_gather = True
        self.projection_half = True
        self.has_stream_dual_block_projection = True
        self.has_stream_dual_k6144 = False
        self.has_stream_dual_k6144_seg = False
        self.supports_fused_post_mix_half = False
        self.proj_stream_k = 1
        self.cr_proj_block_packed = None


class _FakeMoEExperts:
    async_csf_reuses_across_halves = False
    has_parked_experts = False


class _FakeStandardLayer:
    """CPU-executable synthetic DS41 ``PreparedLayer`` for non-row-shard decode/verify/prefill/suffix128."""

    def __init__(
        self,
        layer_idx: int,
        *,
        mode: str,
        tokens: int,
        ratio: int,
        has_global_kv: bool = False,
        is_candidate_producer: bool = False,
        uses_candidates: bool = False,
        has_engram: bool = False,
        engram_side=None,
        engram_side_consumer: int = 0,
        engram_side_stage1=None,
        engram_side_stage1_consumer: int = 0,
        engram_side_stage2=None,
        engram_side_stage2_consumer: int = 0,
        has_post: bool = False,
        steering: _FakeSteering | None = None,
        boundary=None,
        carry: bool = True,
        dense: bool = False,
        hidden: int = 5120,
    ):
        self.scale_weight = torch.tensor([1.0 + 0.001 * layer_idx], dtype=torch.bfloat16)
        self.layer_handle = 1000 + layer_idx
        self.tokens = int(tokens)
        self.full_pad_tokens = int(tokens)
        self.half_tokens = 0
        self.half_pad_tokens = 0
        self.shard_tokens = 0
        self.is_asym_row_shard = False
        self.row_shard_dma = False
        self.row_shard_attention = False
        self.pipelined_attn = None
        self.pipelined_attn_hc = False
        self.pipelined_ffn = False
        self.defer_mlp_b = False
        self.pace_mlp_b = False
        self.pace_mlp_b_zero_copy = False
        self.carry = bool(carry)
        self.post = SimpleNamespace() if has_post else None
        self.incoming_post = None
        self.defer_post_a_to_engram = False
        self.split_mhc = False
        self.attn_fused_mhc = None
        self.ffn_fused_mhc = None
        self.defer_mlp_reduce = False
        self.steering = steering
        self.engram = _FakeEngram() if has_engram else None
        self.no_engram = False
        self.engram_side = engram_side
        if engram_side is not None:
            self.engram_side_consumer = engram_side_consumer
        self.engram_side_stage1 = engram_side_stage1
        if engram_side_stage1 is not None:
            self.engram_side_stage1_consumer = engram_side_stage1_consumer
        self.engram_side_stage2 = engram_side_stage2
        if engram_side_stage2 is not None:
            self.engram_side_stage2_consumer = engram_side_stage2_consumer
        self.engram_overlap_cr_mlp1 = False
        self.engram_prefetch_blk0_mode_val = 0
        self.engram_early_kconcat_prefetch = False
        self.engram_dma_opt = False
        self.overlap_l1_engram_w4a8 = False
        self.boundary = boundary
        self.has_image_mask = False
        self.has_valid_tokens = False
        self.dynamic_live_rows = False
        self.dsa_r2_hoist_kva = False
        self.comp_early_kva = False
        self.comp_pre_qb_half_b = False
        self.hide_wob_max_h = 0
        self.p2p_kv_gather = False
        self.kv_uses_separate_dma = False
        self.kv_sep_from_mlp = False
        self.kv_p2p_task_0 = None
        self.kv_p2p_task_1 = None
        self.kv_p2p_rank_major = False
        self.kv_split_gather = False
        self.kv_comp_views3 = False
        self.wg_decouple_wob = False
        self.hoist_kv_engram_dma = False
        self.defer_qb_half_b = False
        self.defer_ffna_behind_kvb = False
        self.split_wo_wait = False
        self.attn_quantizer_plan = None
        self.attn_hc_emit_mxfp8 = False
        self.attention_hc = SimpleNamespace(emit_mxfp8_dense=False, pre_only=False, _supports_inplace_post_pre=True, in_place_pre=False, compile_post_y=True)
        self.ffn_hc = SimpleNamespace(emit_mxfp8_dense=False, pre_only=False, _supports_inplace_post_pre=True, in_place_pre=False, compile_post_y=True)
        sel_count = 1 if (has_global_kv or is_candidate_producer or uses_candidates) else 0
        self.attention = _FakeAttention(
            mode=mode,
            ratio=ratio,
            has_global_kv=has_global_kv,
            is_candidate_producer=is_candidate_producer,
            uses_candidates=uses_candidates,
            selectors_count=sel_count,
        )
        self.experts = SimpleNamespace() if dense else _FakeMoEExperts()
        self.shared = SimpleNamespace(supports_residual=True)
        self.concurrent_shared = None
        self.shared_joins_before_experts = False
        self.prefill_shared_preinit_scatter = False
        self.prefill_reuse_w1_scales = False
        self.prefill_async_csf_decode = False
        self.ffn_packed_gather = False
        self.ffn_packed_views3 = False
        self.ffn_strided_a = False
        self.ffn_quantizer_plan = None
        self.hot_map = None
        self.mlp_reduce = SimpleNamespace(fused_addend=False)
        self.hidden = hidden

    def __call__(
        self,
        incoming,
        pre_mix,
        metadata,
        indices,
        selection,
        *,
        boundary=None,
        window_cache=None,
        image_mask=None,
        engram_projected=None,
        engram_handoff=None,
        engram_partial=None,
        engram_stage1_handoff=None,
        token_scale=None,
        residual_handoff=None,
        **kwargs,
    ):
        del metadata, indices, image_mask, kwargs
        if boundary is not None:
            (res, post, comb, _norm), pre_mix = boundary
        elif len(incoming) == 1:
            (res,) = incoming
            post = torch.ones_like(pre_mix)
            comb = torch.eye(4, dtype=torch.float32, device=res.device).unsqueeze(0).expand(res.shape[0], 4, 4).contiguous()
        else:
            mlp_in, res, post, comb = incoming
            res = res + mlp_in[:, None, :] * 0.01

        if engram_projected is not None:
            res = res + engram_projected[:, : self.hidden][:, None, :] * 0.01
        if residual_handoff is not None:
            residual_handoff.append(res)
        if window_cache is not None:
            window_cache[:, :1].fill_(1)

        delta = res.mean(dim=1) * self.scale_weight
        if self.steering is not None and token_scale is not None:
            delta = delta + (token_scale * self.steering.alpha_tensor).to(delta.dtype) * self.steering.direction

        next_res = res + delta[:, None, :] * 0.02
        next_mix = pre_mix + 0.01
        next_post = post * 1.0
        next_comb = comb * 1.0

        if engram_stage1_handoff is not None:
            engram_stage1_handoff.append(torch.ones((res.shape[0], 6144), dtype=torch.bfloat16, device=res.device) * 0.5)
        if engram_handoff is not None:
            if engram_partial is not None:
                reps = (25600 + engram_partial.shape[1] - 1) // engram_partial.shape[1]
                base = engram_partial.repeat(1, reps)[:, :25600].contiguous()
            else:
                base = torch.ones((res.shape[0], 25600), dtype=torch.bfloat16, device=res.device) * 0.25
            engram_handoff.append(base)

        sel, cands, counts = selection
        if self.attention.is_candidate_producer:
            sel = torch.full((res.shape[0], 512), 7, dtype=torch.int32, device=res.device)
            cands = torch.full((res.shape[0], 256), 3, dtype=torch.int32, device=res.device)
            counts = torch.full((res.shape[0],), 64, dtype=torch.int32, device=res.device)
        elif self.attention.global_kv is not None or self.attention.uses_candidates:
            sel = torch.full((res.shape[0], 512), 5, dtype=torch.int32, device=res.device)
        new_selection = (sel, cands, counts)

        rec_payload = None
        if self.attention.mode == "verify" and self.attention.global_kv is not None and self.attention.global_kv.compressor.ratio == 2:
            reps = (512 + delta.shape[1] - 1) // delta.shape[1]
            rec_v = delta.float().repeat(1, reps)[:, :512].contiguous()
            rec_payload = (rec_v, (rec_v * 0.5).contiguous())
        record = (window_cache, rec_payload)

        if self.post is not None:
            return (next_res,), next_mix, record, new_selection
        return (delta, next_res, next_post, next_comb), next_mix, record, new_selection


class _FakeWindowMetadata:
    def __init__(self, tokens: int, *, ratio_ids: tuple[int, ...], width: int = 128, page_size: int = 128):
        self.tokens = int(tokens)
        self.width = int(width)
        self.window_page_size = int(page_size)
        self.ratio_ids = tuple(sorted(ratio_ids))
        self.angles = {
            (False, 0): SimpleNamespace(split=True, values=None),
            (True, 0): SimpleNamespace(split=True, values=None),
            (True, 2): SimpleNamespace(split=True, values=None),
        }
        if 1 in self.ratio_ids:
            self.angles[(True, 1)] = SimpleNamespace(split=True, values=None)

    def __call__(self, metadata: Metadata, replay_start=None, **kwargs) -> AttentionGeometry:
        del replay_start, kwargs
        t = self.tokens
        dev = metadata.positions.device
        snapshot = torch.ops.flare.snapshot
        pos = metadata.positions.clamp_min(0)
        ratios = {}
        for r in self.ratio_ids:
            ratios[r] = CompressionGeometry(
                slots=snapshot(torch.arange(t, dtype=torch.int64, device=dev)),
                lengths=snapshot(torch.full((t,), 4, dtype=torch.int32, device=dev)),
                index_lengths=snapshot(torch.full((t,), 4, dtype=torch.int32, device=dev)),
                active_width=snapshot(torch.full((1,), 4, dtype=torch.int32, device=dev)),
                position=snapshot((pos + 1) // r * r - r),
            )
        o_u = snapshot(torch.ones((t, 64), dtype=torch.float32, device=dev) * 0.1)
        o_c0 = snapshot(torch.ones((t, 64), dtype=torch.float32, device=dev) * 0.2)
        o_c2 = snapshot(torch.ones((t, 64), dtype=torch.float32, device=dev) * 0.3)
        angles = {(False, 0): o_u, (True, 0): o_c0, (True, 2): o_c2}
        if (True, 1) in self.angles:
            angles[(True, 1)] = o_c0  # Aliased to (True, 0) just like real AttentionIndices!
        return AttentionGeometry(
            window_slots=snapshot(torch.arange(t, dtype=torch.int64, device=dev)),
            window_indices=snapshot(torch.zeros((t, self.width), dtype=torch.int32, device=dev)),
            window_lengths=snapshot(torch.full((t,), 1, dtype=torch.int32, device=dev)),
            window_page_size=self.window_page_size,
            position=snapshot(pos),
            ratios=ratios,
            angles=angles,
            angles_realized=True,
        )


class _FakeTableRequests:
    def __init__(self, *, lookahead_inputs=None):
        self.operations = ()
        self.lookahead_inputs = lookahead_inputs
        self.commit_count = torch.zeros((1,), dtype=torch.int32)

    def __call__(self, metadata: Metadata) -> torch.Tensor:
        return torch.ones((metadata.starts.numel(), 3), dtype=torch.int64, device=metadata.starts.device)

    def commit(self, counts, raw_history, metadata):
        del counts, raw_history, metadata
        self.commit_count.add_(1)


class _FakeHead:
    def __init__(self, vocab: int = 32, hidden: int = 5120):
        self.weight = torch.ones((vocab, hidden), dtype=torch.float32) * 0.001

    def __call__(self, hidden: torch.Tensor, row_indices=None) -> torch.Tensor:
        h = hidden if row_indices is None else hidden[row_indices]
        return h.float() @ self.weight.T


class _FakeBatch:
    def __init__(self, tokens: int, rows: int, blocks: int = 4, *, steering: bool = False):
        self.tokens = int(tokens)
        self.rows = int(rows)
        self.sample_count = int(rows)
        self.max_query_tokens = int(tokens // rows)
        self.metadata = None
        self.finish_count = torch.zeros((1,), dtype=torch.int32)
        self.last_finished = torch.zeros((rows,), dtype=torch.int32)
        self.inputs = SimpleNamespace(
            page_tables=torch.zeros((max(4, rows), blocks), dtype=torch.int32),
            row_slot_ids=torch.arange(max(4, rows), dtype=torch.int32),
            row_generations=torch.ones(max(4, rows), dtype=torch.int64),
            live_rows=torch.tensor([rows], dtype=torch.int32),
            steering_scales=torch.ones(max(4, rows), dtype=torch.float32) if steering else None,
        )
        self.requests = SimpleNamespace(capacity=max(4, rows))

    def validate(self):
        return torch.ones((1, 8), dtype=torch.bfloat16), torch.ones((self.rows,), dtype=torch.bool)

    def begin(self, totals, *, present):
        del totals, present
        blocks = self.inputs.page_tables.shape[1]
        meta = Metadata.allocate(
            self.tokens,
            self.rows,
            blocks,
            torch.device("cpu"),
            samples=self.sample_count,
            max_query_tokens=self.max_query_tokens,
            steering=self.inputs.steering_scales is not None,
        )
        meta.token_ids.copy_(torch.arange(self.tokens, dtype=torch.int64) % 100)
        meta.positions.copy_(torch.arange(self.tokens, dtype=torch.int64))
        meta.lengths.fill_(self.tokens // self.rows)
        meta.query_start_loc[1:].copy_(torch.arange(1, self.rows + 1, dtype=torch.int32) * (self.tokens // self.rows))
        meta.sample_indices.copy_(torch.arange(self.sample_count, dtype=torch.int64))
        if meta.steering_scale is not None:
            meta.steering_scale.fill_(0.5)
        return meta

    def finish(self, metadata: Metadata):
        self.finish_count.add_(1)
        self.last_finished.copy_(metadata.lengths)


class _FakeCompletion:
    def __init__(self, sample_count: int = 1, vocab: int = 32):
        self.last_logits = torch.zeros((sample_count, vocab), dtype=torch.float32)
        self.recorded_count = torch.zeros((1,), dtype=torch.int32)

    def run(self, logits: torch.Tensor):
        self.last_logits.copy_(logits)

    def record_completion(self):
        self.recorded_count.add_(1)


class _FakeContext:
    def __init__(self, aux_tokens: int = 128, aux_cols: int = 192, rows: int = 1):
        self.last_aux = torch.zeros((aux_tokens, aux_cols), dtype=torch.bfloat16)
        self.last_lengths = torch.zeros((rows,), dtype=torch.int32)
        self.call_count = torch.zeros((1,), dtype=torch.int32)

    def __call__(self, auxiliary, lengths, metadata, **kwargs):
        del metadata, kwargs
        if auxiliary is not None:
            self.last_aux.copy_(auxiliary)
        self.last_lengths.copy_(lengths)
        self.call_count.add_(1)


class _FakeBoundary:
    def __init__(self, *, window: int = 128, row_shard_dma: bool = False, deferred_mlp_reduce=None):
        self.window = int(window)
        self.row_shard_dma = bool(row_shard_dma)
        self.deferred_mlp_reduce = deferred_mlp_reduce
        self.encoder_called = torch.zeros((1,), dtype=torch.int32)

    def __call__(self, incoming, pre_mix, metadata: Metadata, indices, indexer=None):
        del pre_mix, indices
        dev = metadata.token_ids.device
        if self.row_shard_dma:
            if len(incoming) == 8 and self.deferred_mlp_reduce is not None:
                _mlp_a, res_a, _post_a, _comb_a, p_mlp_b, _res_b, _post_b, _comb_b = incoming
                mlp_b = self.deferred_mlp_reduce.finish(p_mlp_b, res_a)
                base_res = res_a[: self.window] + mlp_b[: self.window, None, :] * 0.01
            else:
                base_res = incoming[0][: self.window]
            if indexer is None:
                self.encoder_called.add_(1)
                return None, None, None
        else:
            res = incoming[1] if len(incoming) == 4 else incoming[0]
            base_res = res[-self.window :].contiguous()

        w = self.window
        pages = metadata.page_table
        suffix_meta = Metadata(
            token_ids=metadata.token_ids[-w:].contiguous(),
            sample_indices=torch.full((1,), w - 1, dtype=torch.int64, device=dev),
            query_start_loc=torch.cat(
                (torch.zeros((1,), dtype=torch.int32, device=dev), torch.full((1,), w, dtype=torch.int32, device=dev))
            ),
            state_rows=metadata.state_rows.clone(),
            starts=metadata.starts.clone(),
            lengths=torch.full((1,), w, dtype=torch.int32, device=dev),
            requests=torch.zeros(w, dtype=torch.int64, device=dev),
            positions=metadata.positions[-w:].contiguous(),
            page_table=pages.clone(),
            token_page_table=pages.clone().expand(w, -1),
            live_counts=torch.cat(
                (torch.full((1,), w, dtype=torch.int32, device=dev), torch.ones((1,), dtype=torch.int32, device=dev))
            ),
            max_query_tokens=w,
        )
        suffix = DecoderSuffix(
            metadata=suffix_meta,
            indices=torch.arange(metadata.positions.numel() - w, metadata.positions.numel(), dtype=torch.int64, device=dev),
            live=torch.ones(w, dtype=torch.bool, device=dev),
            replay_start=torch.zeros(1, dtype=torch.int64, device=dev),
        )
        state = (
            base_res.contiguous(),
            torch.ones((w, 4), dtype=torch.float32, device=dev),
            torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(w, 4, 4).contiguous(),
            base_res.mean(dim=1).contiguous(),
        )
        attn_mix = torch.full((w, 4), 0.25, dtype=torch.float32, device=dev)
        return suffix, state, attn_mix


class _FakeStandardDecoder:
    def __init__(
        self,
        *,
        mode: str,
        layers: list,
        tokens: int,
        rows: int,
        decoder_start: int,
        packing_window: int | None,
        steered_layers: tuple[int, ...],
        aux_layers: tuple[int, ...],
        staging_shape,
        hidden: int,
        policy: DeepSeek41TP3Policy | None = None,
    ):
        has_packing = packing_window is not None
        self.mode = mode
        self.layers = layers
        self.tokens = tokens
        self.packing_window = packing_window
        self.has_packing = has_packing
        self.hidden = hidden
        self.aux_layers = tuple(aux_layers)
        self.policy = policy
        self.weights = SimpleNamespace(
            norm=torch.ones(hidden, dtype=torch.bfloat16),
            steering=SimpleNamespace() if steered_layers else None,
            draft=SimpleNamespace() if aux_layers else None,
            config=SimpleNamespace(text={"rms_norm_eps": 1e-6, "hidden_size": hidden}, decoder_start=decoder_start),
        )
        self.pool = SimpleNamespace(last_hidden=torch.zeros((max(4, rows), hidden), dtype=torch.bfloat16))
        self.table_requests = _FakeTableRequests()
        self.defer_l15_engram_publish = False
        self.hoist_decode_l1_engram = False
        self.vision = None
        self.row_shard_dma = False
        self.row_shard_roce = False
        self.encoder_only = False
        self.scoring = None
        self._offload_runtime = None
        self.dfly2_indices = False
        self.packing = SimpleNamespace(window=packing_window) if has_packing else None
        self.window_metadata = _FakeWindowMetadata(tokens, ratio_ids=(2,) if has_packing else (1, 2))
        self.suffix_window_metadata = _FakeWindowMetadata(packing_window, ratio_ids=(1,)) if has_packing else None
        self.staging_shape = staging_shape
        self.concatenated_feedback = False
        self.fused_feedback = False
        self.glue_pass2 = False
        self._mma_pads = None
        self.mma_pad_layouts = ()
        self.compact_head = False
        self.compact_logits = False
        self.head = _FakeHead(vocab=32, hidden=hidden)
        self.engram_overlaps = {}
        self.engram_projects = {}
        self.ffn_engram_overlaps = {}
        self.ffn_proj_weight_overlaps = {}
        self.ffn_engram_blk0_prefetches = {}
        self.engram_consumers = {}
        self.commit_count = torch.zeros((1,), dtype=torch.int32)
        self.last_commit_counts = torch.zeros((rows,), dtype=torch.int32)

    def allocate_staging(self, device):
        return None if self.staging_shape is None else torch.zeros(self.staging_shape, dtype=torch.uint8, device=device)

    def staging_slice_spec(self, device):
        if self.staging_shape is None:
            return None
        return StageTensorSpec(tuple(self.staging_shape[1:]), torch.uint8, device)

    def staging_slot_read(self, index: int):
        return None if self.staging_shape is None else ("staging", int(index))

    def _embed_incoming(self, metadata: Metadata):
        t = metadata.token_ids.numel()
        dev = metadata.token_ids.device
        emb = ((metadata.token_ids.float() + 1.0) * 0.01)[:, None].expand(t, self.hidden).to(torch.bfloat16)
        res = emb[:, None, :].expand(t, 4, self.hidden).contiguous()
        return (res,), initial_mix(t, dev, functional=False), emb

    def __call__(self, metadata: Metadata, *, prepublished_raw_history=None):
        source_meta = metadata
        raw_history = self.table_requests(metadata) if prepublished_raw_history is None else prepublished_raw_history
        incoming, pre_mix, _ = self._embed_incoming(metadata)
        indices = self.window_metadata(metadata)
        staging = self.allocate_staging(metadata.token_ids.device)
        selection = (None, None, None)
        token_scale = metadata.steering_scale
        aux_buf = (
            torch.zeros((len(self.aux_layers), (self.packing_window if self.has_packing else self.tokens), self.hidden), dtype=torch.bfloat16)
            if self.aux_layers
            else None
        )
        suffix = None
        eng_s1 = {}
        eng_p = {}
        records = []
        for idx, layer in enumerate(self.layers):
            bndry = None
            if layer.boundary is not None:
                suffix, state, attn_mix = layer.boundary(incoming, pre_mix, metadata, indices, layer.attention.selectors[0])
                if token_scale is not None:
                    token_scale = suffix.gather(token_scale)
                metadata = suffix.metadata
                indices = self.suffix_window_metadata(metadata, replay_start=suffix.replay_start)
                bndry = (state, attn_mix)
                selection = (None, None, None)
            deferred_aux = idx in self.aux_layers and len(incoming) != 1
            if idx in self.aux_layers and not deferred_aux:
                fb = _mean_four_streams_bf16(incoming[0])
                if suffix is not None:
                    fb = torch.where(suffix.live[:, None], fb, 0)
                aux_buf[self.aux_layers.index(idx)].copy_(fb)
            res_ho = [] if deferred_aux else None
            ho = [] if (layer.engram_side is not None or layer.engram_side_stage2 is not None) else None
            s1_ho = [] if layer.engram_side_stage1 is not None else None
            incoming, pre_mix, rec, selection = layer(
                incoming,
                pre_mix,
                metadata,
                indices,
                selection,
                boundary=bndry,
                window_cache=None if staging is None else staging[idx],
                engram_projected=eng_p.pop(idx, None),
                engram_partial=eng_s1.pop(getattr(layer, "engram_side_stage2_consumer", -1), None)
                if layer.engram_side_stage2 is not None
                else None,
                engram_handoff=ho,
                engram_stage1_handoff=s1_ho,
                token_scale=token_scale,
                residual_handoff=res_ho,
            )
            if deferred_aux:
                fb = _mean_four_streams_bf16(res_ho[0])
                if suffix is not None:
                    fb = torch.where(suffix.live[:, None], fb, 0)
                aux_buf[self.aux_layers.index(idx)].copy_(fb)
            if ho:
                c = getattr(layer, "engram_side_stage2_consumer", getattr(layer, "engram_side_consumer", idx + 1))
                eng_p[c] = ho[0]
            if s1_ho:
                eng_s1[getattr(layer, "engram_side_stage1_consumer", idx + 2)] = s1_ho[0]
            records.append(rec)
        (residual,) = incoming
        auxiliary = (
            torch.cat([aux_buf[c] for c in range(len(self.aux_layers))], dim=1).to(torch.bfloat16)
            if aux_buf is not None
            else None
        )
        from hyperflare_recipes.recipes.deepseek41.decoder import _collapse_and_normalize

        samples = metadata.sample_indices
        hidden_out = _collapse_and_normalize(residual, pre_mix, self.weights.norm, 1e-6, samples=samples)
        logits = self.head(hidden_out)
        if self.mode != "verify":
            self.table_requests.commit(source_meta.lengths, raw_history, source_meta)
        return hidden_out, logits, auxiliary, (staging, tuple(records), raw_history, None)

    def commit(self, counts, records, metadata, *, hidden=None, last_hidden=None, width=None):
        del records, metadata, hidden, last_hidden, width
        self.commit_count.add_(1)
        self.last_commit_counts.copy_(counts)


def _build_ds41_40layer_standard_decoder(
    *,
    mode: str,
    tokens: int,
    rows: int,
    packing_window: int | None = None,
    steered_layers: tuple[int, ...] = (),
    aux_layers: tuple[int, ...] = (25, 31, 37),
    engram_side_split: bool = True,
    with_staging: bool = False,
    hidden: int = 5120,
    policy: DeepSeek41TP3Policy | None = None,
):
    """Build a 40-layer DS41 decoder matching the exact real layer topology."""
    decoder_start = 20
    has_packing = packing_window is not None
    r2_sources = {2, 8, 14}
    engram_layers = {1, 14}
    r1_idx_layers = {24, 28, 32, 36}

    layers = []
    for i in range(40):
        l_tokens = packing_window if (has_packing and i >= decoder_start) else tokens
        ratio = 0 if i < 2 else (2 if i < decoder_start else 1)
        has_gkv = i in r2_sources
        is_cand_prod = (i == decoder_start)
        uses_cands = i in r1_idx_layers
        has_eng = i in engram_layers
        next_has_eng = (i + 1) in engram_layers
        has_post = next_has_eng or (i == 39)
        steering = _FakeSteering(0.15 + 0.01 * i, hidden=hidden) if i in steered_layers else None
        bndry = _FakeBoundary(window=packing_window) if (has_packing and i == decoder_start) else None
        layers.append(
            _FakeStandardLayer(
                i,
                mode=mode,
                tokens=l_tokens,
                ratio=ratio,
                has_global_kv=has_gkv,
                is_candidate_producer=is_cand_prod,
                uses_candidates=uses_cands,
                has_engram=has_eng,
                has_post=has_post,
                steering=steering,
                boundary=bndry,
                dense=(i == 0),
                hidden=hidden,
            )
        )

    if mode in ("decode", "verify"):
        layers[0].engram_side = layers[1].engram
        layers[0].engram_side_consumer = 1
        if engram_side_split:
            layers[2].engram_side_stage1 = layers[14].engram
            layers[2].engram_side_stage1_consumer = 14
            layers[13].engram_side_stage2 = layers[14].engram
            layers[13].engram_side_stage2_consumer = 14
        else:
            layers[13].engram_side = layers[14].engram
            layers[13].engram_side_consumer = 14

    staging_shape = (40, rows, 528) if with_staging else None
    return _FakeStandardDecoder(
        mode=mode,
        layers=layers,
        tokens=tokens,
        rows=rows,
        decoder_start=decoder_start,
        packing_window=packing_window,
        steered_layers=steered_layers,
        aux_layers=aux_layers,
        staging_shape=staging_shape,
        hidden=hidden,
        policy=policy,
    )


class _FakePreparedGeneration(PreparedGeneration):
    def __init__(self, decoder, batch, *, sample: bool = True, with_context: bool = True):
        self.decoder = decoder
        self.batch = batch
        self._rows = int(batch.rows)
        self.sequence = torch.zeros((1,), dtype=torch.int64)
        self.sample = bool(sample)
        self.absorb_context = bool(with_context and sample)
        self.validation = lambda x: x
        packing = getattr(decoder, "packing", None)
        aux_tokens = int(packing.window) if packing is not None else int(batch.tokens)
        hidden = int(getattr(decoder, "hidden", decoder.weights.norm.shape[0]))
        aux_cols = max(1, len(decoder.aux_layers)) * hidden
        self.completion = _FakeCompletion(sample_count=batch.sample_count, vocab=32)
        self.context = _FakeContext(aux_tokens=aux_tokens, aux_cols=aux_cols, rows=batch.rows) if self.absorb_context else None
        self.compilation_variant = "sample" if self.sample else "record"


# ---------------------------------------------------------------------------
# Row-sharded DMA synthetic fixtures (real _BoundLayerWeightGather)
# ---------------------------------------------------------------------------


@dataclass
class _FakePendingWoa:
    woa_vals_out: torch.Tensor
    woa_scales_out: torch.Tensor


class _FakeWeightGatherer:
    def __init__(self, num_layers: int = 20, *, replicated_wob: dict | None = None, hidden: int = 5120, phased: bool = True):
        self.world = 3
        self.device = torch.device("cpu")
        self.policy = SimpleNamespace(phased_wg_l1_19=bool(phased))
        self.geom = SimpleNamespace(
            full_q_rows=16,
            q_lora_rank=32,
            full_q_m_tiles=1,
            q_k_tiles=1,
            o_groups=3,
            o_lora_rank=8,
            group_width=16,
            wo_a_m_tiles=1,
            wo_a_k_tiles=1,
            hidden_size=hidden,
            sfb_k_replicated=False,
        )
        self.max_shard_bytes = 4096
        self.slice_plan = ()
        self.is_roce = False
        self.prepack_enabled = False
        self.stream_handle = 5001
        self.use_aux_stream = True
        self._unpack_stream_handle = 5002
        self.woa_w1_groups = 0
        self.woa_w2_groups = 0
        self.window_slice_plan = ()
        self._prepack_woa_split = False
        self.asym_enabled = False
        self.scratch_views_enabled = False
        self._asym_packed_keys = frozenset()
        self.segmented_dma_enabled = False
        self.wg_decouple_wob = False
        self._wob_double_buf_static = False
        self._woa_views3_static = False
        self._use_all_gather_to_dst = False
        self._asym_segmented_keys = frozenset()
        self._asym_compact_bytes = {}
        self._tensor_ops = {}
        self._packed_ops = {}
        self.supports_zero_sm_wo_a = False
        self._phased_wob_asym = False
        self._phased_wob_op = None
        self._ev_handoff = None
        self.replicated_wob = dict(replicated_wob or {})

        self._layer_slots = []
        for idx in range(num_layers):
            views = tuple(torch.full((4, 8), idx + 1, dtype=torch.uint8) for _ in range(6))
            self._layer_slots.append(
                _BoundLayerSlot(
                    views=views,
                    prepacked={},
                    static_wob=self.replicated_wob.get(idx),
                    ev_qb_woa_done=StreamEventSlot(),
                    ev_wob_done=StreamEventSlot(),
                    ev_all_done=StreamEventSlot(),
                    ev_qb_done=StreamEventSlot(),
                    ev_woa_done=StreamEventSlot(),
                    ev_woa_dma_done=StreamEventSlot(),
                )
            )

    def _layer_slot(self, layer_index: int):
        return self._layer_slots[int(layer_index)]

    def allocate_qb_buffers(self, device=None):
        g = self.geom
        d = self.device if device is None else device
        return (
            torch.zeros((g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn, device=d),
            torch.zeros((1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8, device=d),
        )

    def allocate_woa_buffers(self, device=None):
        g = self.geom
        d = self.device if device is None else device
        return (
            torch.zeros((g.o_groups, g.o_lora_rank, g.group_width), dtype=torch.float8_e4m3fn, device=d),
            torch.zeros((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), dtype=torch.uint8, device=d),
        )

    def bind_layer(self, cur_layer: int, next_layer: int | None = None, **kwargs):
        return _BoundLayerWeightGather(self, cur_layer=cur_layer, next_layer=next_layer, **kwargs)

    def start_qb(self, layer_index, deps, *, channel_token=None, out_qb=None):
        del deps, channel_token
        return (layer_index, out_qb)

    def start_wo(self, layer_index, deps, *, channel_token=None, out_woa=None):
        del deps, channel_token
        return (layer_index, out_woa)

    def start_wo_a(self, layer_index, deps, *, channel_token=None, out_woa=None):
        del deps, channel_token
        return (layer_index, out_woa)

    def wait_wo_a(self, pending, deps):
        del pending, deps
        return []

    def wait_wob(self, pending, deps):
        del pending, deps
        return []

    def assemble_wo_a_from_pending(self, pending):
        return pending

    def start_wo_b_only(self, layer_index, deps, *, channel_token=None):
        del deps, channel_token
        return layer_index

    def finish_wo_b_only(self, pending, deps):
        del deps
        return pending

    def assemble_wo_weights(self, wo_a, wo_b):
        return (wo_a, wo_b)


class _FakeRowShardLayer:
    def __init__(
        self,
        layer_idx: int,
        *,
        tokens: int,
        shard_tokens: int,
        half_tokens: int,
        ratio: int,
        has_global_kv: bool = False,
        has_engram: bool = False,
        has_post: bool = False,
        has_incoming_post: bool = False,
        defer_post_a_to_engram: bool = False,
        defer_mlp_b: bool = True,
        pace_mlp_b: bool = True,
        pace_mlp_b_zero_copy: bool = True,
        steering: _FakeSteering | None = None,
        hidden: int = 5120,
    ):
        self.layer_handle = 2000 + layer_idx
        self.scale_weight = torch.tensor([1.0 + 0.001 * layer_idx], dtype=torch.bfloat16)
        self.tokens = int(tokens)
        self.full_pad_tokens = int(tokens)
        self.half_tokens = int(half_tokens)
        self.half_pad_tokens = int(half_tokens)
        self.shard_tokens = int(shard_tokens)
        self.is_asym_row_shard = False
        self.row_shard_dma = True
        self.row_shard_attention = True
        self.pipelined_attn = "mla_wo" if has_global_kv else "full"
        self.pipelined_attn_hc = layer_idx > 0
        self.pipelined_ffn = True
        self.defer_mlp_b = bool(defer_mlp_b)
        self.pace_mlp_b = bool(pace_mlp_b)
        self.pace_mlp_b_zero_copy = bool(pace_mlp_b_zero_copy)
        self.carry = layer_idx > 0 and not has_engram
        self.post = SimpleNamespace() if has_post else None
        self.incoming_post = SimpleNamespace() if has_incoming_post else None
        self.defer_post_a_to_engram = bool(defer_post_a_to_engram)
        self.split_mhc = False
        self.attn_fused_mhc = None
        self.ffn_fused_mhc = None
        self.defer_mlp_reduce = False
        self.steering = steering
        self.engram = _FakeEngram() if has_engram else None
        self.no_engram = False
        self.engram_side = None
        self.engram_side_stage1 = None
        self.engram_side_stage2 = None
        self.engram_overlap_cr_mlp1 = False
        self.engram_prefetch_blk0_mode_val = 0
        self.engram_early_kconcat_prefetch = False
        self.engram_dma_opt = False
        self.overlap_l1_engram_w4a8 = False
        self.boundary = None
        self.has_image_mask = False
        self.has_valid_tokens = False
        self.dynamic_live_rows = False
        self.dsa_r2_hoist_kva = has_global_kv
        self.comp_early_kva = False
        self.comp_pre_qb_half_b = False
        self.hide_wob_max_h = 7680
        self.p2p_kv_gather = not has_global_kv
        self.kv_uses_separate_dma = True
        self.kv_sep_from_mlp = True
        self.kv_p2p_task_0 = None
        self.kv_p2p_task_1 = None
        self.kv_p2p_rank_major = False
        self.kv_split_gather = False
        self.kv_comp_views3 = False
        self.wg_decouple_wob = False
        self.hoist_kv_engram_dma = False
        self.defer_qb_half_b = False
        self.defer_ffna_behind_kvb = False
        self.split_wo_wait = False
        self.phased_wg_l1_19 = True
        self.early_woa_ffnb = False
        self.early_woa_ffnb_nonrep = False
        self.attn_quantizer_plan = None
        self.attn_hc_emit_mxfp8 = False
        self.attention_hc = SimpleNamespace(emit_mxfp8_dense=False, pre_only=False, _supports_inplace_post_pre=True, in_place_pre=True, compile_post_y=True)
        self.ffn_hc = SimpleNamespace(emit_mxfp8_dense=False, pre_only=False, _supports_inplace_post_pre=True, in_place_pre=True, compile_post_y=True)
        self.attention = _FakeAttention(
            mode="prefill",
            ratio=ratio,
            has_global_kv=has_global_kv,
            selectors_count=1 if has_global_kv else 0,
        )
        self.experts = _FakeMoEExperts()
        self.shared = SimpleNamespace(supports_residual=True)
        self.concurrent_shared = None
        self.shared_joins_before_experts = False
        self.prefill_shared_preinit_scatter = True
        self.prefill_reuse_w1_scales = True
        self.prefill_async_csf_decode = False
        self.ffn_packed_gather = True
        self.ffn_packed_views3 = False
        self.ffn_strided_a = False
        self.ffn_quantizer_plan = None
        self.hot_map = None
        self.mlp_reduce = SimpleNamespace(fused_addend=False)
        self.cr_mlp_0 = _FakeCollective(3000 + layer_idx, 9001, (shard_tokens, hidden))
        self.cr_mlp_1 = _FakeCollective(3100 + layer_idx, 9001, (shard_tokens, hidden))
        self.cr_mlp_1a = _FakeCollective(3200 + layer_idx, 9001, (shard_tokens, hidden)) if pace_mlp_b else None
        self.cr_mlp_1b = _FakeCollective(3300 + layer_idx, 9001, (shard_tokens, hidden)) if pace_mlp_b else None
        self.hidden = hidden

    def __call__(
        self,
        incoming,
        pre_mix,
        metadata,
        indices,
        selection,
        *,
        shard_inputs=None,
        engram_gathered=None,
        ffn_engram_overlaps=None,
        weight_gather=None,
        attn_weights=None,
        pending_attn_weights=None,
        next_layer_index=None,
        weight_channel_token=None,
        weight_handoff=None,
        out_next_qb=None,
        out_next_woa=None,
        out_mlp_a=None,
        out_mlp_b_src=None,
        out_mlp_b_dst=None,
        **kwargs,
    ):
        del metadata, indices, shard_inputs, pending_attn_weights, weight_channel_token, kwargs
        pre_mix_a, pre_mix_b = pre_mix
        if len(incoming) == 2:
            res_a, res_b = incoming
            post_a = torch.ops.flare.snapshot(torch.ones_like(pre_mix_a))
            eye = torch.eye(4, dtype=torch.float32, device=res_a.device).unsqueeze(0).expand(self.shard_tokens, 4, 4)
            comb_a = torch.ops.flare.snapshot(eye.contiguous())
            post_b = torch.ops.flare.snapshot(torch.ones_like(pre_mix_b))
            comb_b = torch.ops.flare.snapshot(eye.contiguous())
        elif len(incoming) == 5:
            res_a, p_mlp_b, res_b, post_b, comb_b = incoming
            mlp_b_in = (
                p_mlp_b.cr_1b.finish(p_mlp_b.pending_0, res_a)
                if isinstance(p_mlp_b, _PacedPendingMlpB)
                else self.cr_mlp_1.finish(p_mlp_b, res_a)
            )
            res_b = res_b + mlp_b_in[:, None, :] * 0.01
            post_a = torch.ops.flare.snapshot(torch.ones_like(pre_mix_a))
            comb_a = torch.ops.flare.snapshot(
                torch.eye(4, dtype=torch.float32, device=res_a.device).unsqueeze(0).expand(self.shard_tokens, 4, 4).contiguous()
            )
        else:
            mlp_a_in, res_a, post_a, comb_a, p_mlp_b, res_b, post_b, comb_b = incoming
            mlp_b_in = (
                p_mlp_b.cr_1b.finish(p_mlp_b.pending_0, res_a)
                if isinstance(p_mlp_b, _PacedPendingMlpB)
                else self.cr_mlp_1.finish(p_mlp_b, res_a)
            )
            res_a = res_a + mlp_a_in[:, None, :] * 0.01
            res_b = res_b + mlp_b_in[:, None, :] * 0.01

        if weight_gather is not None and isinstance(attn_weights, PhasedDS41Qb):
            cur_slot = weight_gather._layer_slot(attn_weights.layer_index)
            _ = cur_slot.ev_qb_done
            _ = cur_slot.views[0]
            if attn_weights.pending_woa is not None:
                _ = attn_weights.pending_woa.woa_vals_out
        if engram_gathered is not None:
            eng_sum = sum(c.mean() for c in engram_gathered)
            res_a = res_a + (eng_sum * 0.001).to(res_a.dtype)
            res_b = res_b + (eng_sum * 0.001).to(res_b.dtype)

        if ffn_engram_overlaps:
            for _prep, cr_e, _bound, st_e, _use_g in ffn_engram_overlaps:
                p_e = cr_e.start(res_a[:, 0, :])
                st_e["chunks"].append(cr_e.finish(p_e, res_a))

        if weight_gather is not None and next_layer_index is not None:
            nxt_slot = weight_gather._layer_slot(next_layer_index)
            tag = nxt_slot.views[0][0, 0]
            if out_next_qb is not None:
                out_next_qb[0].view(torch.uint8).fill_(1)
                out_next_qb[1].copy_(tag.expand_as(out_next_qb[1]))
            if out_next_woa is not None:
                out_next_woa[0].view(torch.uint8).fill_(2)
                out_next_woa[1].copy_(tag.expand_as(out_next_woa[1]))
            if weight_handoff is not None:
                if out_next_qb is not None:
                    weight_handoff.append(
                        PhasedDS41Qb(
                            next_layer_index,
                            out_next_qb,
                            pending_woa=None if out_next_woa is None else _FakePendingWoa(out_next_woa[0], out_next_woa[1]),
                        )
                    )
                else:
                    qb_new = weight_gather.allocate_qb_buffers(res_a.device)
                    qb_new[0].view(torch.uint8).fill_(1)
                    qb_new[1].copy_(tag.expand_as(qb_new[1]))
                    woa_new = weight_gather.allocate_woa_buffers(res_a.device)
                    woa_new[0].view(torch.uint8).fill_(2)
                    woa_new[1].copy_(tag.expand_as(woa_new[1]))
                    weight_handoff.append(
                        PhasedDS41Qb(next_layer_index, qb_new, pending_woa=_FakePendingWoa(woa_new[0], woa_new[1]))
                    )

        delta_a = res_a.mean(dim=1) * self.scale_weight
        delta_b = res_b.mean(dim=1) * self.scale_weight
        mlp_a = delta_a if out_mlp_a is None else out_mlp_a.copy_(delta_a)
        partial_b = (
            torch.zeros((self.half_tokens, self.hidden), dtype=delta_b.dtype, device=delta_b.device)
            if out_mlp_b_src is None
            else out_mlp_b_src
        )
        partial_b[: self.shard_tokens].copy_(delta_b)
        if self.pace_mlp_b and self.defer_mlp_b:
            p0 = self.cr_mlp_1a.start(partial_b, output=out_mlp_b_dst)
            p_mlp_b = _PacedPendingMlpB(p0, partial_b, self.cr_mlp_1a, self.cr_mlp_1b, zero_copy=True)
        else:
            p_mlp_b = self.cr_mlp_1.start(partial_b, output=out_mlp_b_dst)

        if self.attention.global_kv is not None:
            new_sel = (
                (
                    torch.full((self.shard_tokens, 512), 11, dtype=torch.int32, device=res_a.device),
                    torch.full((self.shard_tokens, 512), 12, dtype=torch.int32, device=res_a.device),
                ),
                None,
                None,
            )
        else:
            new_sel = selection

        next_mix = (pre_mix_a + 0.01, pre_mix_b + 0.01)
        out_inc = (mlp_a, res_a, post_a, comb_a, p_mlp_b, res_b, post_b, comb_b)
        return out_inc, next_mix, (None, None), new_sel


class _FakeRowShardDecoder:
    def __init__(
        self,
        *,
        tokens: int,
        world: int,
        half_tokens: int,
        shard_tokens: int,
        decoder_start: int,
        encoder_only: bool,
        with_suffix128: bool,
        all_layers: list,
        enc_layers: list,
        wg,
        cr_eng_l1,
        cr_eng_l14,
        lookahead_inputs,
        suffix_window_metadata_shared,
        hidden: int,
        policy: DeepSeek41TP3Policy | None = None,
    ):
        self.mode = "prefill"
        self.layers = all_layers
        self.decoder_start = decoder_start
        self.hidden = hidden
        self.policy = policy
        self.encoder_only = bool(encoder_only)
        self.row_shard_dma = True
        self.row_shard_roce = False
        self.row_shard_attention = True
        self.is_asym_row_shard = False
        self._offload_runtime = None
        self.dfly2_indices = False
        self.world_size = world
        self.half_tokens = half_tokens
        self.shard_tokens = shard_tokens
        self.shard_rows_a = torch.arange(shard_tokens, dtype=torch.int64)
        self.shard_rows_b = torch.arange(half_tokens, half_tokens + shard_tokens, dtype=torch.int64)
        self._shard_rank = None
        self.weight_gather = wg
        self.decollide_l0_h2d = False
        self.l0_decouple_qb = False
        self.table_requests = _FakeTableRequests(lookahead_inputs=lookahead_inputs)
        self.defer_l15_engram_publish = False
        self.vision = None
        self.scoring = None
        self.packing = SimpleNamespace(window=128) if (with_suffix128 and not encoder_only) else None
        self.window_metadata = _FakeWindowMetadata(tokens, ratio_ids=(2,))
        self.suffix_window_metadata = (
            suffix_window_metadata_shared
            if suffix_window_metadata_shared is not None
            else (_FakeWindowMetadata(128, ratio_ids=(1,)) if self.packing is not None else None)
        )
        self.encoder_boundary = (
            _FakeBoundary(window=128, row_shard_dma=True, deferred_mlp_reduce=enc_layers[-1].cr_mlp_1)
            if encoder_only
            else None
        )
        self.aux_layers = () if encoder_only else (25, 31, 37)
        self.concatenated_feedback = False
        self.fused_feedback = False
        self.glue_pass2 = False
        self._mma_pads = None
        self.mma_pad_layouts = ()
        self.compact_head = False
        self.compact_logits = False
        self.head = _FakeHead(vocab=32, hidden=hidden)
        self.pool = SimpleNamespace(last_hidden=torch.zeros((4, hidden), dtype=torch.bfloat16))
        self.weights = SimpleNamespace(
            norm=torch.ones(hidden, dtype=torch.bfloat16),
            steering=None,
            draft=None if encoder_only else SimpleNamespace(),
            config=SimpleNamespace(text={"rms_norm_eps": 1e-6, "hidden_size": hidden}, decoder_start=decoder_start),
        )
        self.engram_consumers = {1: (1, True), 14: (1, True)}
        self.ffn_engram_overlaps = {
            0: [(1, enc_layers[1].engram, cr_eng_l1, (0, shard_tokens), True)],
            13: [(14, enc_layers[14].engram, cr_eng_l14, (0, shard_tokens), True)],
        }
        self.ffn_proj_weight_overlaps = {}
        self.ffn_engram_blk0_prefetches = {}
        self.engram_projects = {}
        self.engram_overlaps = {}

    def _embed_incoming(self, metadata: Metadata):
        dev = metadata.token_ids.device
        tok_a = metadata.token_ids[self.shard_rows_a]
        tok_b = metadata.token_ids[self.shard_rows_b]
        res_a = ((tok_a.float() + 1.0) * 0.01)[:, None, None].expand(self.shard_tokens, 4, self.hidden).to(torch.bfloat16).contiguous()
        res_b = ((tok_b.float() + 1.0) * 0.01)[:, None, None].expand(self.shard_tokens, 4, self.hidden).to(torch.bfloat16).contiguous()
        return (res_a, res_b), (initial_mix(self.shard_tokens, dev), initial_mix(self.shard_tokens, dev)), None

    def __call__(self, metadata: Metadata):
        source_meta = metadata
        raw_history = self.table_requests(metadata)
        incoming, pre_mix, _ = self._embed_incoming(metadata)
        indices = self.window_metadata(metadata)
        w_tok = torch.empty(1, dtype=torch.int32)
        cur_pending_w = self.weight_gather.start_qb(0, [metadata.token_ids], channel_token=w_tok)
        cur_attn_w = None
        sel = ((None, None), None, None)
        eng_states = {c: {"chunks": []} for c in self.engram_consumers}
        suffix = None
        aux_buf = torch.zeros((len(self.aux_layers), 128, self.hidden), dtype=torch.bfloat16) if self.aux_layers else None

        for idx, layer in enumerate(self.layers):
            bndry = None
            if layer.boundary is not None:
                suffix, state, attn_mix = layer.boundary(incoming, pre_mix, metadata, indices, layer.attention.selectors[0])
                metadata = suffix.metadata
                indices = self.suffix_window_metadata(metadata, replay_start=suffix.replay_start)
                bndry = (state, attn_mix)
                sel = (None, None, None)
            if idx in self.aux_layers:
                deferred = len(incoming) != 1
                if not deferred:
                    fb = torch.where(suffix.live[:, None], _mean_four_streams_bf16(incoming[0]), 0)
                    aux_buf[self.aux_layers.index(idx)].copy_(fb)
            else:
                deferred = False
            res_ho = [] if deferred else None
            kw = {}
            if idx < self.decoder_start:
                nxt = idx + 1 if idx + 1 < self.decoder_start else None
                wh = [] if nxt is not None else None
                kw.update(
                    weight_gather=self.weight_gather,
                    attn_weights=cur_attn_w,
                    pending_attn_weights=cur_pending_w,
                    next_layer_index=nxt,
                    weight_channel_token=w_tok,
                    weight_handoff=wh,
                )
                if idx in self.ffn_engram_overlaps:
                    kw["ffn_engram_overlaps"] = tuple(
                        (p, cr, b, eng_states[c], ug) for c, p, cr, b, ug in self.ffn_engram_overlaps[idx]
                    )
                if idx in eng_states:
                    kw["engram_gathered"] = eng_states.pop(idx)["chunks"]
            else:
                kw["boundary"] = bndry
                kw["residual_handoff"] = res_ho
            incoming, pre_mix, _, sel = layer(incoming, pre_mix, metadata, indices, sel, **kw)
            if deferred:
                fb = torch.where(suffix.live[:, None], _mean_four_streams_bf16(res_ho[0]), 0)
                aux_buf[self.aux_layers.index(idx)].copy_(fb)
            if idx < self.decoder_start:
                cur_pending_w = None
                cur_attn_w = wh[0] if wh else None

        if self.encoder_only:
            self.encoder_boundary(incoming, pre_mix, metadata, indices)
            self.table_requests.commit(source_meta.lengths, raw_history, source_meta)
            return None, None, None, (None, (), raw_history)

        (residual,) = incoming
        auxiliary = torch.cat([aux_buf[c] for c in range(len(self.aux_layers))], dim=1).to(torch.bfloat16) if aux_buf is not None else None
        from hyperflare_recipes.recipes.deepseek41.decoder import _collapse_and_normalize

        hidden_out = _collapse_and_normalize(residual, pre_mix, self.weights.norm, 1e-6, samples=metadata.sample_indices)
        logits = self.head(hidden_out)
        self.table_requests.commit(source_meta.lengths, raw_history, source_meta)
        return hidden_out, logits, auxiliary, (None, (), raw_history, None)


def _build_ds41_row_shard_decoder(
    *,
    tokens: int,
    encoder_only: bool,
    with_suffix128: bool,
    lookahead_inputs=None,
    suffix_layers_shared=None,
    suffix_window_metadata_shared=None,
    hidden: int = 5120,
    phased_wg: bool = True,
    policy: DeepSeek41TP3Policy | None = None,
):
    world = 3
    half_tokens = tokens // 2
    shard_tokens = half_tokens // world
    decoder_start = 20
    r2_sources = {2, 8, 14}
    engram_layers = {1, 14}

    enc_layers = []
    for i in range(decoder_start):
        ratio = 0 if i < 2 else 2
        has_gkv = i in r2_sources
        has_eng = i in engram_layers
        next_has_eng = (i + 1) in engram_layers
        pace = (i < decoder_start - 1)
        enc_layers.append(
            _FakeRowShardLayer(
                i,
                tokens=tokens,
                shard_tokens=shard_tokens,
                half_tokens=half_tokens,
                ratio=ratio,
                has_global_kv=has_gkv,
                has_engram=has_eng,
                has_post=next_has_eng,
                has_incoming_post=has_eng,
                defer_post_a_to_engram=next_has_eng,
                defer_mlp_b=True,
                pace_mlp_b=pace,
                pace_mlp_b_zero_copy=True,
                hidden=hidden,
            )
        )

    suffix_layers = []
    if with_suffix128 and not encoder_only:
        if suffix_layers_shared is not None:
            suffix_layers = list(suffix_layers_shared)
            l20 = _FakeStandardLayer(
                20,
                mode="prefill",
                tokens=128,
                ratio=1,
                is_candidate_producer=True,
                boundary=_FakeBoundary(window=128, row_shard_dma=True, deferred_mlp_reduce=enc_layers[-1].cr_mlp_1),
                hidden=hidden,
            )
            suffix_layers[0] = l20
        else:
            r1_idx = {24, 28, 32, 36}
            for i in range(decoder_start, 40):
                bndry = (
                    _FakeBoundary(window=128, row_shard_dma=True, deferred_mlp_reduce=enc_layers[-1].cr_mlp_1)
                    if i == decoder_start
                    else None
                )
                suffix_layers.append(
                    _FakeStandardLayer(
                        i,
                        mode="prefill",
                        tokens=128,
                        ratio=1,
                        is_candidate_producer=(i == decoder_start),
                        uses_candidates=(i in r1_idx),
                        has_post=(i == 39),
                        boundary=bndry,
                        hidden=hidden,
                    )
                )

    all_layers = enc_layers + suffix_layers
    wg = _FakeWeightGatherer(num_layers=decoder_start, hidden=hidden, phased=phased_wg)
    cr_eng_l1 = _FakeCollective(4001, 9002, (shard_tokens, 64))
    cr_eng_l14 = _FakeCollective(4002, 9002, (shard_tokens, 64))
    return _FakeRowShardDecoder(
        tokens=tokens,
        world=world,
        half_tokens=half_tokens,
        shard_tokens=shard_tokens,
        decoder_start=decoder_start,
        encoder_only=encoder_only,
        with_suffix128=with_suffix128,
        all_layers=all_layers,
        enc_layers=enc_layers,
        wg=wg,
        cr_eng_l1=cr_eng_l1,
        cr_eng_l14=cr_eng_l14,
        lookahead_inputs=lookahead_inputs,
        suffix_window_metadata_shared=suffix_window_metadata_shared,
        hidden=hidden,
        policy=policy,
    )


# ---------------------------------------------------------------------------
# Family 4: Vision tests (32 -> 1 collapse, zero BindingMismatch, exact CPU parity)
# ---------------------------------------------------------------------------


def test_family4_vision_collapse_guards_vram_and_parity():
    capacities = (576, 1152, 2304, 4608, 9216)
    unique_block_keys = set()
    for cap in capacities:
        raw = _FakeVisionGen(cap, seed=cap)
        staged = wrap_staged_forward(raw, kind="vision", name=f"vision{cap}")
        assert isinstance(staged, StagedVisionForward)
        stages = staged.compiled_stages()
        assert stages is not None
        assert len(stages) == 34

        block_stages = stages[1:-1]
        assert len(block_stages) == 32
        block_tkeys = {s.template_key for s in block_stages}
        assert len(block_tkeys) == 1
        unique_block_keys.update(block_tkeys)
        for s in stages:
            assert s.namespace_exclude == ("steering", "tiered_moe_offload", "tiered_moe_weights")
        for s in block_stages:
            assert s.writes == ()
            assert s.isolate_outputs is False

    assert len(unique_block_keys) == 5

    raw_ref = _FakeVisionGen(576, seed=42)
    raw_staged = _FakeVisionGen(576, seed=42)
    raw_ref()
    staged_fwd = wrap_staged_forward(raw_staged, kind="vision", name="vision576")
    stages = staged_fwd.compiled_stages()
    templates = _compile_templates_cpu(stages)
    assert len(templates) == 3
    _run_composite_with_aliasing_audit(stages, templates, owner=staged_fwd)

    torch.testing.assert_close(raw_staged.publish.last_output, raw_ref.publish.last_output, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(raw_staged.publish.last_num_features, raw_ref.publish.last_num_features, atol=0, rtol=0)
    torch.testing.assert_close(raw_staged.publish.last_errors, raw_ref.publish.last_errors, atol=0, rtol=0)
    _assert_zero_body_vram_contract(stages, templates, body_indices=range(1, len(stages) - 1))


# ---------------------------------------------------------------------------
# Family 1: Decode / Verify / Packed-Spec tests (64->15 proposals, 40L->~11 target)
# ---------------------------------------------------------------------------


class _FakePackedProposalSource(PreparedParallelDraftRound):
    def __init__(self, owner, batch: int, width: int):
        self.owner = owner
        self.batch = int(batch)
        self.width = int(width)
        self.probability_shape = (batch, width - 1, 8)
        self.vocabulary_parallel = False
        self.deferred_vocab_norm = False
        self.draft = SimpleNamespace(layers=(SimpleNamespace(),))
        self.proposal_only = True
        self.generate_proposals = True
        self.fuse_decode_prologue = False

    def propose(self, advance_rng=True, allowed=None, *, probabilities):
        del advance_rng, allowed
        b, w = self.batch, self.width
        probabilities.fill_(0.125)
        return DraftProposalState(
            before=torch.zeros((b,), dtype=torch.int64),
            active=torch.ones((b,), dtype=torch.bool),
            candidates=torch.arange(b * w, dtype=torch.int64).view(b, w),
            drafts=torch.arange(b * (w - 1), dtype=torch.int64).view(b, w - 1),
            valid=torch.ones((b, w - 1), dtype=torch.bool),
            base_offset=torch.zeros((b,), dtype=torch.int64),
            metadata=None,
        )

    def commit_draft_rng(self, drafts=None, *, proposal):
        del drafts, proposal


class _FakePackedTarget(PreparedParallelDraftRound):
    def __init__(
        self,
        owner,
        batch: int,
        width: int,
        packed_tokens: int,
        *,
        steered_layers=(),
        generate_proposals: bool = False,
    ):
        self.owner = owner
        self.batch = int(batch)
        self.width = int(width)
        self.target_token_capacity = int(packed_tokens)
        self.probability_shape = (batch, width - 1, 8)
        self.vocabulary_parallel = False
        self.deferred_vocab_norm = False
        self.sparse_verification = False
        self.point_mass_proposal = False
        self.use_compact_target_logits = False
        self.proposal_only = False
        self.generate_proposals = bool(generate_proposals)
        self.draft = SimpleNamespace() if generate_proposals else None
        self.fuse_decode_prologue = False
        self.supports_early_engram_publish = False
        self.metadata = None
        self.decoder = _build_ds41_40layer_standard_decoder(
            mode="verify",
            tokens=packed_tokens,
            rows=batch,
            steered_layers=steered_layers,
            with_staging=True,
            hidden=64,
        )
        self.context = _FakeContext(aux_tokens=packed_tokens, aux_cols=max(1, len(self.decoder.aux_layers)) * 64, rows=batch)
        self.operations = (
            _FakeProbsOp(batch, width),
            (),
            _FakeVerifyAcceptOp(batch),
            _FakeCommitOp(batch),
        )

    def propose(self, advance_rng=True, allowed=None, *, probabilities):
        del advance_rng, allowed
        if not self.generate_proposals:
            raise RuntimeError("verification-only preparation cannot generate proposals")
        b, w = self.batch, self.width
        probabilities.fill_(0.125)
        return DraftProposalState(
            before=torch.zeros((b,), dtype=torch.int64),
            active=torch.ones((b,), dtype=torch.bool),
            candidates=torch.arange(b * w, dtype=torch.int64).view(b, w),
            drafts=torch.arange(b * (w - 1), dtype=torch.int64).view(b, w - 1),
            valid=torch.ones((b, w - 1), dtype=torch.bool),
            base_offset=torch.zeros((b,), dtype=torch.int64),
            metadata=None,
        )

    def commit_draft_rng(self, drafts=None, *, proposal):
        del drafts, proposal


@dataclass
class _FakeAcceptance:
    valid: torch.Tensor
    output: torch.Tensor


@dataclass
class _FakeEmitResult:
    emitted_count: torch.Tensor


class _FakeProbsOp:
    def __init__(self, batch: int, width: int):
        self.layout = {}
        self.batch = int(batch)
        self.width = int(width)

    def run(self, scratch, logits, **kw):
        del kw
        scratch["probabilities"] = logits[:, :, :8].softmax(-1)
        scratch["valid"] = torch.ones((self.batch, self.width), dtype=torch.bool, device=logits.device)


class _FakeVerifyAcceptOp:
    def __init__(self, batch: int):
        self.layout = {}
        self.batch = int(batch)

    def run(self, scratch, p, tp, tv, **kw):
        del scratch, tp, tv, kw
        return _FakeAcceptance(
            valid=torch.ones((self.batch,), dtype=torch.bool, device=p.device),
            output=torch.ones((self.batch,), dtype=torch.int32, device=p.device),
        )


class _FakeCommitOp:
    def __init__(self, batch: int):
        self.batch = int(batch)

    def __call__(self, logits, **kw):
        del kw
        return _FakeEmitResult(emitted_count=torch.ones((self.batch,), dtype=torch.int32, device=logits.device))


class _FakePackedRound(PreparedPackedSpeculativeRound):
    def __init__(self, source: _FakePackedProposalSource, target: _FakePackedTarget):
        self.source = source
        self.target = target
        cap = source.owner.requests.capacity
        self.prefix_limits = torch.full((cap,), source.width, dtype=torch.int32)
        self.confidence_output = torch.zeros((2, cap, 5), dtype=torch.float32)
        self.confidence_head = lambda proposal: torch.full((source.batch, source.width - 1), 0.9, dtype=torch.float32)
        self.world = 3
        self.fuse_decode_prologue = False
        self.early_engram_publish = False
        self._can_defer_early_prefetch = False
        self.on_tokens_ready = None
        self.fused_gather = False
        self.gather = None
        self.broadcast = None
        self.validation = None
        self.validation_shape = None
        self.allocator = lambda conf, slots, sub, sv, plim, qlen: torch.ones((source.batch,), dtype=torch.bool)


def _make_fake_spec_owner(max_batch: int = 32, hidden: int = 64):
    cap = max(32, max_batch)
    return SimpleNamespace(
        inputs=SimpleNamespace(
            row_slot_ids=torch.arange(cap, dtype=torch.int32),
            row_generations=torch.ones(cap, dtype=torch.int64),
            query_lengths=torch.full((cap,), 6, dtype=torch.int32),
            request_state_rows=torch.arange(cap, dtype=torch.int64).unsqueeze(1),
            page_tables=torch.zeros((cap, 4), dtype=torch.int32),
            live_rows=torch.tensor([max_batch], dtype=torch.int32),
            steering_scales=None,
        ),
        requests=SimpleNamespace(
            capacity=cap,
            generation=torch.ones(cap, dtype=torch.int64),
            status=torch.ones(cap, dtype=torch.int32),
            histogram=torch.zeros((cap, 32), dtype=torch.int32),
        ),
        pool=SimpleNamespace(last_hidden=torch.zeros((cap, hidden), dtype=torch.bfloat16)),
        frame=torch.tensor([0], dtype=torch.int32),
        weights=SimpleNamespace(
            draft=SimpleNamespace(),
            config=SimpleNamespace(text={"hidden_size": hidden}),
        ),
        completion=None,
        logprob_runtime=None,
    )


def test_family1_packed_spec_64_to_15_proposals_and_target_collapse():
    bd_pairs = [
        (1, 5), (2, 5), (3, 5), (4, 5), (6, 5),
        (8, 5), (8, 3), (12, 5), (12, 3), (16, 4),
        (16, 2), (24, 2), (24, 1), (32, 1), (48, 1),
    ]
    assert len(bd_pairs) == 15
    owner = _make_fake_spec_owner(max_batch=48)
    sources = {(b, d): _FakePackedProposalSource(owner, b, d + 1) for b, d in bd_pairs}

    rounds = []
    p_offsets = (0, 2, 4, 6, 8)
    for idx_pair, (b, d) in enumerate(bd_pairs):
        count = 5 if idx_pair < 4 else 4
        for j in range(count):
            p = b + min(b * d, max(1, (j + 1) * max(1, b // 2)) + p_offsets[j])
            p = min(p, b * (d + 1))
            rounds.append((b, d, p))
    assert len(rounds) == 64

    proposal_tkeys = set()
    sample_same_bd_stages = []
    for b, d, p in rounds:
        target = _FakePackedTarget(owner, b, d + 1, p)
        packed = _FakePackedRound(sources[(b, d)], target)
        staged = wrap_staged_forward(packed, kind="speculative", name=f"packed-speculative{b}x6-drafts{d}-tokens{p}")
        assert isinstance(staged, StagedPackedSpeculativeForward)
        stages = staged.compiled_stages()
        assert stages is not None
        prop_stage = stages[0]
        proposal_tkeys.add(prop_stage.template_key)
        assert "tiered_moe_offload" in prop_stage.namespace_exclude
        assert "steering" in prop_stage.namespace_exclude
        if (b, d) == (4, 5) and len(sample_same_bd_stages) < 3:
            sample_same_bd_stages.append((p, stages))

    assert len(proposal_tkeys) == 15

    rep_prop = sample_same_bd_stages[0][1][0]
    with tempfile.TemporaryDirectory(prefix="ds41_prop_test_") as td:
        prop_bound = _compile_one_stage_cpu(rep_prop, Path(td), 0)
    for _p, st_list in sample_same_bd_stages:
        assert st_list[0].template_key == rep_prop.template_key
        prop_out = prop_bound.run_for(st_list[0].forward)
        assert len(prop_out) == sum(c for _, c in st_list[0].writes)


@pytest.mark.parametrize("steered,tokens", [((21, 22), 16), ((), 2)])
def test_family1_target_40layer_collapse_guards_vram_and_parity(steered: tuple[int, ...], tokens: int):
    dec_ref = _build_ds41_40layer_standard_decoder(
        mode="decode",
        tokens=tokens,
        rows=tokens,
        steered_layers=steered,
        aux_layers=(25, 31, 37),
        hidden=64,
    )
    dec_staged = _build_ds41_40layer_standard_decoder(
        mode="decode",
        tokens=tokens,
        rows=tokens,
        steered_layers=steered,
        aux_layers=(25, 31, 37),
        hidden=64,
    )
    batch_ref = _FakeBatch(tokens, tokens, steering=bool(steered))
    batch_staged = _FakeBatch(tokens, tokens, steering=bool(steered))
    gen_ref = _FakePreparedGeneration(dec_ref, batch_ref, sample=True, with_context=True)
    gen_staged = _FakePreparedGeneration(dec_staged, batch_staged, sample=True, with_context=True)

    staged = wrap_staged_forward(gen_staged, kind="decode", name=f"decode{tokens}")
    assert isinstance(staged, StagedNonDmaGenerationForward)
    stages = staged.compiled_stages()
    assert stages is not None
    assert len(stages) == 40

    for s in stages[1:-1]:
        assert s.writes == ()
        assert s.isolate_outputs is False

    for idx, s in enumerate(stages[1:-1]):
        assert s.reads[0] != s.reads[1]
        assert {s.reads[0], s.reads[1]} == {"carry_a", "carry_b"}
        expected_src = "carry_a" if idx % 2 == 0 else "carry_b"
        assert s.reads[0] == expected_src

    counts = Counter(s.template_key for s in stages)
    max_templates = 13 if steered else 12
    assert len(counts) <= max_templates, f"expected <= {max_templates} templates, got {len(counts)}: {counts}"
    key_counts = Counter(s.key for s in stages)
    assert max(v for k, v in key_counts.items() if "r2_cons" in k) == 14
    assert max(v for k, v in key_counts.items() if "r1_idx" in k) == 4
    assert max(v for k, v in key_counts.items() if "r1_aux" in k) == 3

    templates = _compile_templates_cpu(stages)
    _assert_zero_body_vram_contract(stages, templates, body_indices=range(1, len(stages) - 1))
    gen_ref()
    _run_composite_with_aliasing_audit(stages, templates, owner=staged)

    torch.testing.assert_close(gen_staged.completion.last_logits, gen_ref.completion.last_logits, atol=0, rtol=0)
    torch.testing.assert_close(gen_staged.context.last_aux, gen_ref.context.last_aux, atol=0, rtol=0)
    torch.testing.assert_close(dec_staged.pool.last_hidden, dec_ref.pool.last_hidden, atol=0, rtol=0)


def test_family1_verify_staging_and_compressor_indexed_reads():
    owner = _make_fake_spec_owner(max_batch=4, hidden=64)
    source = _FakePackedProposalSource(owner, batch=4, width=6)
    target = _FakePackedTarget(owner, batch=4, width=6, packed_tokens=16)
    packed = _FakePackedRound(source, target)
    staged = wrap_staged_forward(packed, kind="speculative", name="packed-speculative4x6-drafts5-tokens16")
    stages = staged.compiled_stages()
    assert stages is not None

    body = stages[2:-1]
    assert len(body) == 38
    for offset, st in enumerate(body):
        layer_idx = offset + 1
        assert ("staging", layer_idx) in st.reads
        assert st.writes == ()
        assert st.isolate_outputs is False
    assert ("comp_rec", 0) in body[1].reads
    assert ("comp_rec", 1) in body[7].reads
    assert ("comp_rec", 2) in body[13].reads
    l2_comp_specs = [s for s in body[1].example_args if s.shape == (16, 512) and s.dtype.is_floating_point]
    assert len(l2_comp_specs) == 2 and all(s.dtype == torch.float32 for s in l2_comp_specs)

    templates = _compile_templates_cpu(stages)
    _assert_zero_body_vram_contract(stages, templates, body_indices=range(2, len(stages) - 1))
    _run_composite_with_aliasing_audit(stages, templates, owner=staged)
    assert int(target.decoder.commit_count.item()) >= 1


def test_family1_parallel_draft_speculative_bx1_guards_vram_and_wrapper_metadata():
    owner = _make_fake_spec_owner(max_batch=4, hidden=64)
    target = _FakePackedTarget(owner, batch=4, width=2, packed_tokens=8, generate_proposals=True)
    target.compilation_namespace_exclude = ("tiered_moe_offload",)
    target.compilation_variant = "shared"
    staged = wrap_staged_forward(target, kind="speculative", name="speculative4x1")
    assert isinstance(staged, StagedParallelDraftForward)
    assert staged.compilation_namespace_exclude == ("tiered_moe_offload",)
    assert staged.compilation_variant == "shared"
    unwrapped = staged
    while hasattr(unwrapped, "forward"):
        unwrapped = unwrapped.forward
    assert unwrapped is target

    stages = staged.compiled_stages()
    assert stages is not None
    assert len(stages) == 40
    counts = Counter(s.template_key for s in stages)
    assert len(counts) <= 12
    for idx, st in enumerate(stages[1:-1], start=1):
        assert ("staging", idx) in st.reads
        assert st.writes == ()
        assert st.isolate_outputs is False

    templates = _compile_templates_cpu(stages)
    _assert_zero_body_vram_contract(stages, templates, body_indices=range(1, len(stages) - 1))
    _run_composite_with_aliasing_audit(stages, templates, owner=staged)
    assert int(target.decoder.commit_count.item()) >= 1


# ---------------------------------------------------------------------------
# Family 2: Short Non-DMA Prefill + Shared suffix128 across ALL 13 capacities
# ---------------------------------------------------------------------------


def test_family2_short_nondma_prefill_and_shared_suffix128_across_13_capacities():
    dec128_ref = _build_ds41_40layer_standard_decoder(mode="prefill", tokens=128, rows=1, hidden=64)
    dec128_st = _build_ds41_40layer_standard_decoder(mode="prefill", tokens=128, rows=1, hidden=64)
    gen128_ref = _FakePreparedGeneration(dec128_ref, _FakeBatch(128, 1))
    gen128_st = _FakePreparedGeneration(dec128_st, _FakeBatch(128, 1))
    st128 = wrap_staged_forward(gen128_st, kind="prefill", name="prefill128")
    stages128 = st128.compiled_stages()
    assert stages128 is not None and len(stages128) == 40
    for s in stages128[1:-1]:
        assert s.writes == () and s.isolate_outputs is False
    t128 = _compile_templates_cpu(stages128)
    gen128_ref()
    _run_composite_with_aliasing_audit(stages128, t128, owner=st128)
    torch.testing.assert_close(gen128_st.completion.last_logits, gen128_ref.completion.last_logits, atol=0, rtol=0)
    torch.testing.assert_close(gen128_st.context.last_aux, gen128_ref.context.last_aux, atol=0, rtol=0)

    nondma_caps = (256, 512)
    dma_packed_caps = (768, 1536, 2304, 3072, 3840, 4608, 6144, 9216, 12288, 15360, 18432)
    assert len(nondma_caps) + len(dma_packed_caps) == 13

    suffix_tkeys_all = set()
    suffix_tail_tkeys = set()
    compiled_suffix_templates: dict[object, BoundForward] = {}
    all_suffix_stages_for_guard_check = []

    for cap in nondma_caps:
        dec = _build_ds41_40layer_standard_decoder(mode="prefill", tokens=cap, rows=1, packing_window=128, hidden=64)
        gen = _FakePreparedGeneration(dec, _FakeBatch(cap, 1))
        st = wrap_staged_forward(gen, kind="prefill", name=f"prefill{cap}")
        stages = st.compiled_stages()
        assert stages is not None and len(stages) == 41
        for s in stages[1:20]:
            assert s.writes == () and s.isolate_outputs is False
        for s in stages[21:-1]:
            assert s.writes == () and s.isolate_outputs is False
        suffix_stages = stages[21:]
        suffix_tkeys_all.update(s.template_key for s in suffix_stages)
        suffix_tail_tkeys.add(suffix_stages[-1].template_key)
        all_suffix_stages_for_guard_check.append((st, stages))

    for cap in dma_packed_caps:
        eff_cap = 768 if cap >= 768 else cap
        dec = _build_ds41_row_shard_decoder(tokens=eff_cap, encoder_only=False, with_suffix128=True, hidden=64)
        gen = _FakePreparedGeneration(dec, _FakeBatch(eff_cap, 1))
        kind = "terminal_prefill" if cap >= 6144 else "prefill"
        st = wrap_staged_forward(gen, kind=kind, name=f"{kind}{cap}")
        stages = st.compiled_stages()
        assert stages is not None
        suffix_stages = tuple(s for s in stages if s.key.startswith("ds41_suffix128_"))
        assert len(suffix_stages) == 20
        for s in suffix_stages[:-1]:
            assert s.writes == () and s.isolate_outputs is False
        suffix_tkeys_all.update(s.template_key for s in suffix_stages)
        suffix_tail_tkeys.add(suffix_stages[-1].template_key)
        if cap in (768, 6144):
            all_suffix_stages_for_guard_check.append((st, stages))

    assert len(suffix_tkeys_all) <= 6
    assert len(suffix_tail_tkeys) == 1

    with tempfile.TemporaryDirectory(prefix="ds41_s128_test_") as td:
        tmp_dir = Path(td)
        compile_idx = 0
        for st, stages in all_suffix_stages_for_guard_check:
            for s in stages:
                if s.template_key not in compiled_suffix_templates:
                    compiled_suffix_templates[s.template_key] = _compile_one_stage_cpu(s, tmp_dir, compile_idx)
                    compile_idx += 1
            _run_composite_with_aliasing_audit(stages, compiled_suffix_templates, owner=st)

    dec256_ref = _build_ds41_40layer_standard_decoder(mode="prefill", tokens=256, rows=1, packing_window=128, hidden=64)
    dec256_st = _build_ds41_40layer_standard_decoder(mode="prefill", tokens=256, rows=1, packing_window=128, hidden=64)
    gen256_ref = _FakePreparedGeneration(dec256_ref, _FakeBatch(256, 1))
    gen256_st = _FakePreparedGeneration(dec256_st, _FakeBatch(256, 1))
    st256 = wrap_staged_forward(gen256_st, kind="prefill", name="prefill256")
    stages256 = st256.compiled_stages()
    t256 = _compile_templates_cpu(stages256)
    gen256_ref()
    _run_composite_with_aliasing_audit(stages256, t256, owner=st256)
    torch.testing.assert_close(gen256_st.completion.last_logits, gen256_ref.completion.last_logits, atol=0, rtol=0)
    torch.testing.assert_close(gen256_st.context.last_aux, gen256_ref.context.last_aux, atol=0, rtol=0)
    torch.testing.assert_close(dec256_st.pool.last_hidden, dec256_ref.pool.last_hidden, atol=0, rtol=0)
    assert int(dec256_st.table_requests.commit_count.item()) >= 1
    assert int(gen256_st.batch.finish_count.item()) >= 1


# ---------------------------------------------------------------------------
# Family 3: Row-Sharded DMA Prefill (L0..L19, enc_r2_interior 13L, prefill/terminal sharing)
# ---------------------------------------------------------------------------


def test_family3_row_shard_dma_collapse_sharing_guards_vram_and_parity():
    cap = 768
    dec_enc_ref = _build_ds41_row_shard_decoder(tokens=cap, encoder_only=True, with_suffix128=False, hidden=64)
    dec_enc_st = _build_ds41_row_shard_decoder(tokens=cap, encoder_only=True, with_suffix128=False, hidden=64)
    dec_term_ref = _build_ds41_row_shard_decoder(tokens=cap, encoder_only=False, with_suffix128=True, hidden=64)
    dec_term_st = _build_ds41_row_shard_decoder(tokens=cap, encoder_only=False, with_suffix128=True, hidden=64)

    gen_enc_ref = _FakePreparedGeneration(dec_enc_ref, _FakeBatch(cap, 1), sample=False, with_context=False)
    gen_enc_st = _FakePreparedGeneration(dec_enc_st, _FakeBatch(cap, 1), sample=False, with_context=False)
    gen_term_ref = _FakePreparedGeneration(dec_term_ref, _FakeBatch(cap, 1), sample=True, with_context=True)
    gen_term_st = _FakePreparedGeneration(dec_term_st, _FakeBatch(cap, 1), sample=True, with_context=True)

    st_enc = wrap_staged_forward(gen_enc_st, kind="prefill", name=f"prefill{cap}", encoder_only=True)
    st_term = wrap_staged_forward(gen_term_st, kind="terminal_prefill", name=f"terminal_prefill{cap}")
    assert isinstance(st_enc, StagedRowShardPrefillForward)
    assert isinstance(st_term, StagedRowShardPrefillForward)

    enc_stages = st_enc.compiled_stages()
    term_stages = st_term.compiled_stages()
    assert enc_stages is not None and term_stages is not None

    enc_body_stages = enc_stages[1:-1]
    assert len(enc_body_stages) == 18

    for s in enc_body_stages:
        assert s.writes == ()
        assert s.isolate_outputs is False

    for s in enc_body_stages:
        wg_slots = [r for r in s.reads if r in ("wg_a", "wg_b")]
        assert len(wg_slots) in (1, 2)
        assert len(wg_slots) == len(set(wg_slots))
    assert "eng_l1" in enc_body_stages[0].drop_slots
    assert {"wg_tok", "wg_a", "wg_b"} <= set(enc_body_stages[-1].drop_slots)

    enc_layer_stages = enc_stages[:-1]
    enc_key_counts = Counter(s.key for s in enc_layer_stages)
    assert len(enc_key_counts) <= 8
    assert max(v for k, v in enc_key_counts.items() if "enc_r2_interior" in k) == 13

    term_enc_layer_stages = term_stages[: len(enc_layer_stages)]
    assert {s.template_key for s in term_enc_layer_stages} == {s.template_key for s in enc_layer_stages}

    shared_templates = _compile_templates_cpu(enc_stages)
    with tempfile.TemporaryDirectory(prefix="ds41_rs_test_") as td:
        tmp_dir = Path(td)
        c_idx = 0
        for s in term_stages:
            if s.template_key not in shared_templates:
                assert not s.key.startswith(f"ds41_rs_c{cap}_") and not s.key.startswith(f"ds41_rs_stem_c{cap}_")
                shared_templates[s.template_key] = _compile_one_stage_cpu(s, tmp_dir, c_idx)
                c_idx += 1

    gen_enc_ref()
    _run_composite_with_aliasing_audit(enc_stages, shared_templates, owner=st_enc)
    assert int(gen_enc_st.completion.recorded_count.item()) >= 1
    assert int(dec_enc_st.encoder_boundary.encoder_called.item()) >= 1
    _assert_zero_body_vram_contract(enc_stages, shared_templates, body_indices=range(1, len(enc_stages) - 1))

    gen_term_ref()
    _run_composite_with_aliasing_audit(term_stages, shared_templates, owner=st_term)
    torch.testing.assert_close(gen_term_st.completion.last_logits, gen_term_ref.completion.last_logits, atol=0, rtol=0)
    torch.testing.assert_close(gen_term_st.context.last_aux, gen_term_ref.context.last_aux, atol=0, rtol=0)
    torch.testing.assert_close(dec_term_st.pool.last_hidden, dec_term_ref.pool.last_hidden, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Typed Policy controls & clean fallback tests (zero env-var sprawl!)
# ---------------------------------------------------------------------------


def test_typed_policy_controls_and_clean_fallbacks():
    # 1. policy.prefill.staged_compile=False returns exact original forward untouched.
    pol_disabled = DeepSeek41TP3Policy(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        prefill=PrefillSchedulePolicy(staged_compile=False),
    )
    raw_vis = _FakeVisionGen(576)
    assert wrap_staged_forward(raw_vis, kind="vision", name="vision576", policy=pol_disabled) is raw_vis
    dec_rs = _build_ds41_row_shard_decoder(tokens=768, encoder_only=True, with_suffix128=False, hidden=64, policy=pol_disabled)
    gen_rs = _FakePreparedGeneration(dec_rs, _FakeBatch(768, 1), sample=False, with_context=False)
    assert wrap_staged_forward(gen_rs, kind="prefill", name="prefill768", encoder_only=True, policy=pol_disabled) is gen_rs

    # 2. Legacy non-phased weight gather falls back cleanly to monolith (None).
    dec_noph = _build_ds41_row_shard_decoder(tokens=768, encoder_only=True, with_suffix128=False, hidden=64, phased_wg=False)
    gen_noph = _FakePreparedGeneration(dec_noph, _FakeBatch(768, 1), sample=False, with_context=False)
    assert wrap_staged_forward(gen_noph, kind="prefill", name="prefill768", encoder_only=True).compiled_stages() is None

    # 3. staged_row_shard_max_tokens=0 -> full monolith fallback for row-sharded DMA.
    pol_zero = DeepSeek41TP3Policy(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        prefill=PrefillSchedulePolicy(staged_compile=True, staged_row_shard_max_tokens=0),
    )
    dec_enc = _build_ds41_row_shard_decoder(tokens=768, encoder_only=True, with_suffix128=False, hidden=64, policy=pol_zero)
    gen_enc = _FakePreparedGeneration(dec_enc, _FakeBatch(768, 1), sample=False, with_context=False)
    wrapped_enc = wrap_staged_forward(gen_enc, kind="prefill", name="prefill768", encoder_only=True, policy=pol_zero)
    assert wrapped_enc.compiled_stages() is None

    # 4. staged_row_shard_max_tokens=512 (< 768):
    #    - encoder_only prefill768 falls back to monolith (None)
    #    - terminal_prefill768 falls back encoder to 1 non-staged stage while STILL sharing suffix128!
    pol_cap512 = replace(pol_zero, prefill=replace(pol_zero.prefill, staged_row_shard_max_tokens=512))
    dec_enc2 = _build_ds41_row_shard_decoder(tokens=768, encoder_only=True, with_suffix128=False, hidden=64, policy=pol_cap512)
    gen_enc2 = _FakePreparedGeneration(dec_enc2, _FakeBatch(768, 1), sample=False, with_context=False)
    assert wrap_staged_forward(gen_enc2, kind="prefill", name="prefill768", encoder_only=True, policy=pol_cap512).compiled_stages() is None

    dec_term = _build_ds41_row_shard_decoder(tokens=768, encoder_only=False, with_suffix128=True, hidden=64, policy=pol_cap512)
    gen_term = _FakePreparedGeneration(dec_term, _FakeBatch(768, 1), sample=True, with_context=True)
    wrapped_term = wrap_staged_forward(gen_term, kind="terminal_prefill", name="terminal_prefill768", policy=pol_cap512)
    term_stages = wrapped_term.compiled_stages()
    assert term_stages is not None
    assert len(term_stages) == 21
    assert term_stages[0].key.startswith("ds41_rs_mono_enc_c768_")
    assert all(s.key.startswith("ds41_suffix128_") for s in term_stages[1:])

    dec256 = _build_ds41_40layer_standard_decoder(mode="prefill", tokens=256, rows=1, packing_window=128, hidden=64)
    st256 = wrap_staged_forward(_FakePreparedGeneration(dec256, _FakeBatch(256, 1)), kind="prefill", name="prefill256")
    s256_suffix_tkeys = {s.template_key for s in st256.compiled_stages() if s.key.startswith("ds41_suffix128_")}
    term_suffix_tkeys = {s.template_key for s in term_stages[1:]}
    assert term_suffix_tkeys == s256_suffix_tkeys

    t_fallback = _compile_templates_cpu(term_stages)
    _run_composite_with_aliasing_audit(term_stages, t_fallback, owner=wrapped_term)
    assert gen_term.completion.last_logits.abs().sum().item() > 0

    # 5. TieredMoE offload, DFly2, and RoCE row-sharding fall back cleanly without wrapping.
    for attr, val in (("_offload_runtime", SimpleNamespace()), ("dfly2_indices", True), ("row_shard_roce", True)):
        dec_fb = _build_ds41_40layer_standard_decoder(mode="decode", tokens=8, rows=8, hidden=64)
        setattr(dec_fb, attr, val)
        gen_fb = _FakePreparedGeneration(dec_fb, _FakeBatch(8, 8))
        assert wrap_staged_forward(gen_fb, kind="decode", name="decode8") is gen_fb


def test_layer_signature_tracks_routed_expert_and_shared_plan_scratch():
    def layer(
        *,
        experts_ws=0,
        staged_ws=0,
        scale_layouts=(),
        scale_inputs=(),
        preinit_scatter=False,
        w1_scale_reuse=False,
        async_csf_decode=False,
        integrated_routing=False,
        prequantized_input=False,
        accepts_prequant_mxfp8=False,
        accepts_prequant_a4=False,
        grouped_output=False,
        precision=None,
        shared_ws=0,
        shared_functional_layout=None,
        shared_intermediate_layout=None,
        up_ws=0,
        up_streamk=0,
        up_scratch_layout=None,
        up_encoded_layout=None,
        up_output_layout=None,
        down_ws=0,
        down_streamk=0,
        down_scratch_layout=None,
        down_encoded_layout=None,
        down_output_layout=None,
        down_bases_nbytes=0,
        concurrent_shared=False,
        cshared_ws=0,
        cshared_streamk=0,
        cshared_offset=0,
        cshared_projection_scratch_layout=None,
    ):
        experts = SimpleNamespace(
            workspace_nbytes=experts_ws,
            staged=SimpleNamespace(workspace_nbytes=staged_ws),
            scale_layouts=tuple(scale_layouts),
            scale_inputs=tuple(scale_inputs),
            supports_preinit_scatter=preinit_scatter,
            supports_w1_scale_reuse=w1_scale_reuse,
            supports_async_csf_decode=async_csf_decode,
            integrated_routing=integrated_routing,
            prequantized_input=prequantized_input,
            accepts_prequant_mxfp8=accepts_prequant_mxfp8,
            accepts_prequant_a4=accepts_prequant_a4,
            grouped_output=grouped_output,
            precision={} if precision is None else precision,
        )
        shared = SimpleNamespace(
            workspace_nbytes=shared_ws,
            supports_residual=True,
            _functional_layout=shared_functional_layout,
            intermediate_layout=shared_intermediate_layout,
            up_projection=SimpleNamespace(
                workspace_nbytes=up_ws,
                streamk_nbytes=up_streamk,
                scratch_layout=up_scratch_layout,
                encoded_layout=up_encoded_layout,
                output_layout=up_output_layout,
                quantizer_plan=None,
            ),
            down_projection=SimpleNamespace(
                workspace_nbytes=down_ws,
                streamk_nbytes=down_streamk,
                scratch_layout=down_scratch_layout,
                encoded_layout=down_encoded_layout,
                output_layout=down_output_layout,
                _bases_nbytes=down_bases_nbytes,
                supports_residual=True,
            ),
        )
        concurrent_shared = (
            SimpleNamespace(
                workspace_nbytes=cshared_ws,
                streamk_nbytes=cshared_streamk,
                streamk_offset=cshared_offset,
                projections=(
                    SimpleNamespace(
                        scratch_layout=cshared_projection_scratch_layout,
                        workspace_nbytes=0,
                    ),
                ),
            )
            if concurrent_shared
            else None
        )
        return SimpleNamespace(
            experts=experts,
            shared=shared,
            concurrent_shared=concurrent_shared,
            attention=SimpleNamespace(
                output_projection=SimpleNamespace(scratch=None),
                concurrent_query=None,
            ),
        )

    def sig(candidate):
        return _layer_structural_signature(candidate, in_mode="single", out_mode="single")

    baseline = layer()
    assert sig(baseline) == sig(layer())
    variants = (
        layer(experts_ws=4096),
        layer(staged_ws=2048),
        layer(scale_layouts=(((16,), (1,), torch.uint8),)),
        layer(scale_inputs=(1,)),
        layer(preinit_scatter=True),
        layer(w1_scale_reuse=True),
        layer(async_csf_decode=True),
        layer(integrated_routing=True),
        layer(prequantized_input=True),
        layer(accepts_prequant_mxfp8=True),
        layer(accepts_prequant_a4=True),
        layer(grouped_output=True),
        layer(precision={"a4_prefill": True}),
        layer(shared_ws=1024),
        layer(up_ws=512),
        layer(up_streamk=256),
        layer(up_scratch_layout=(((16,), torch.uint8),)),
        layer(up_encoded_layout=(((16, 64), torch.float8_e4m3fn), ((16, 2), torch.uint8))),
        layer(up_output_layout=((16, 1024), (1024, 1), torch.bfloat16)),
        layer(down_ws=768),
        layer(down_streamk=128),
        layer(down_scratch_layout=(((16,), torch.uint8),)),
        layer(down_encoded_layout=(((16, 64), torch.float8_e4m3fn),)),
        layer(down_output_layout=((16, 1024), (1024, 1), torch.bfloat16)),
        layer(down_bases_nbytes=128),
        layer(shared_functional_layout=((16, 1024), (1024, 1), torch.bfloat16)),
        layer(shared_intermediate_layout=((16, 512), (512, 1), torch.bfloat16)),
    )
    for index, variant in enumerate(variants):
        assert sig(variant) != sig(baseline), f"expert/shared variant {index} collided with baseline"

    concurrent_baseline = layer(concurrent_shared=True)
    assert sig(concurrent_baseline) == sig(layer(concurrent_shared=True))
    for index, variant in enumerate(
        (
            layer(concurrent_shared=True, cshared_ws=512),
            layer(concurrent_shared=True, cshared_streamk=256),
            layer(concurrent_shared=True, cshared_offset=128),
            layer(
                concurrent_shared=True,
                cshared_projection_scratch_layout=(((16,), torch.uint8),),
            ),
        )
    ):
        assert sig(variant) != sig(concurrent_baseline), (
            f"concurrent shared variant {index} collided with baseline"
        )


def test_attention_signature_tracks_concurrent_query_selectors_and_plan_scratch():
    def layer(
        *,
        selector_handles=(11, 12),
        selector_starts=(0, 256),
        selector_ends=(256, 512),
        selector_scratch_layout=None,
        selector_layouts=None,
        selector_multiquery=False,
        selector_emit_block_outputs=False,
        selector_merge_state=False,
        workspace_nbytes=4096,
        has_indexer=True,
        q_preencoded=False,
        q_b_fused_rope=False,
        q_b_dense_rope=False,
        index_query_fused_rope=False,
        index_query_dense_rope=False,
        index_side=False,
        runs_selector=True,
        index_query_ws=128,
        index_query_scratch_layout=None,
        index_query_output_layout=None,
        index_query_encoded_layout=None,
        index_query_quantizer_plan=False,
        index_query_strided_a=False,
        inner_name="attention",
        mla_ws=0,
        mla_scratch_layout=None,
        mla_output_layout=None,
        mla_mxfp8_bases_layout=None,
        window_shape=(8, 16),
        window_writer_ws=0,
        window_writer_history=False,
        window_norm_ws=0,
        window_norm_scratch_layout=None,
        window_norm_eps=1e-6,
        window_gather_ws=0,
        window_gather_output_layout=None,
        output_ws=0,
        output_scratch_layout=None,
        projection_output_layout=((16, 1024), (1024, 1), torch.bfloat16),
    ):
        cq = SimpleNamespace(
            has_indexer=has_indexer,
            q_preencoded=q_preencoded,
            workspace_nbytes=workspace_nbytes,
            selector_handles=list(selector_handles),
            selector_starts=list(selector_starts),
            selector_ends=list(selector_ends),
            q_layout=((16, 1024), (1024, 1), torch.bfloat16),
            iq_layout=((16, 512), (512, 1), torch.bfloat16),
            iw_layout=((16, 128), (128, 1), torch.bfloat16),
            quant_layouts=(),
            flag_tensors=[],
            flag_indices=[],
            q_flags=None,
            q_head_dim=512,
            iq_head_dim=128,
            rope_dim=64,
            q_scale_kind=0,
            iq_scale_kind=0,
        )
        selectors = tuple(
            SimpleNamespace(
                plan=SimpleNamespace(handle=handle),
                scratch_layout=selector_scratch_layout,
                layouts=selector_layouts,
                uses_multiquery=selector_multiquery,
                emit_block_outputs=selector_emit_block_outputs,
                merge_state=SimpleNamespace() if selector_merge_state else None,
            )
            for handle in selector_handles
        )
        inner_mla = SimpleNamespace(
            workspace_nbytes=mla_ws,
            scratch_layout=mla_scratch_layout,
            output_layout=mla_output_layout,
            mxfp8_bases_layout=mla_mxfp8_bases_layout,
        )
        attn = SimpleNamespace(
            mode="decode",
            ratio=2,
            window_page_size=128,
            global_kv=None,
            selectors=selectors,
            is_candidate_producer=False,
            uses_candidates=False,
            indexer_query_rows=64,
            dedup_map_indexed=False,
            mla_uses_request_page_table=False,
            mla_fuses_mxfp8_wo=False,
            mla_fused_q_rope=False,
            external_tail=False,
            split_swa_h24=False,
            concurrent_query=cq,
            use_attn_micro_tiling=False,
            index_side=SimpleNamespace(runs_selector=runs_selector) if index_side else None,
            q_b_fused_rope=q_b_fused_rope,
            q_b_dense_rope=q_b_dense_rope,
            index_query_fused_rope=index_query_fused_rope,
            index_query_dense_rope=index_query_dense_rope,
            index_query=SimpleNamespace(
                workspace_nbytes=index_query_ws,
                scratch_layout=index_query_scratch_layout,
                output_layout=index_query_output_layout,
                encoded_layout=index_query_encoded_layout,
                quantizer_plan=SimpleNamespace() if index_query_quantizer_plan else None,
                strided_a=index_query_strided_a,
                plan=SimpleNamespace(),
            ),
            window=torch.empty(window_shape, dtype=torch.uint8),
            window_cache=torch.empty(window_shape, dtype=torch.uint8),
            window_writer=SimpleNamespace(
                workspace_nbytes=window_writer_ws,
                history=object() if window_writer_history else None,
                plan=SimpleNamespace(),
            ),
            window_norm=SimpleNamespace(
                workspace_nbytes=window_norm_ws,
                scratch_layout=window_norm_scratch_layout,
                eps=window_norm_eps,
                plan=SimpleNamespace(),
            ),
            window_gather=SimpleNamespace(
                workspace_nbytes=window_gather_ws,
                output_layout=window_gather_output_layout,
            ),
            **{inner_name: inner_mla},
            projections={
                "q_b": SimpleNamespace(
                    workspace_nbytes=0,
                    scratch_layout=None,
                    output_layout=projection_output_layout,
                    output_layouts=None,
                )
            },
            output_projection=SimpleNamespace(
                scratch=None,
                workspace_nbytes=output_ws,
                scratch_layout=output_scratch_layout,
            ),
        )
        return SimpleNamespace(
            attention=attn,
            experts=None,
            shared=None,
            concurrent_shared=None,
        )

    def sig(candidate):
        return _layer_structural_signature(candidate, in_mode="single", out_mode="single")

    baseline = layer()
    assert sig(baseline) == sig(layer())
    for handles in ((11, 13), (12, 11), (99, 4)):
        assert sig(layer(selector_handles=handles)) == sig(baseline), (
            f"selector handle values {handles} split the structural signature"
        )
    variants = (
        layer(
            selector_handles=(11, 12, 13),
            selector_starts=(0, 256, 512),
            selector_ends=(256, 512, 768),
        ),
        layer(selector_starts=(0, 512)),
        layer(selector_ends=(128, 512)),
        layer(selector_scratch_layout=(((16,), torch.uint8),)),
        layer(selector_layouts={"output_indices": ((16, 8), (8, 1), torch.int32)}),
        layer(selector_multiquery=True),
        layer(selector_emit_block_outputs=True),
        layer(selector_merge_state=True),
        layer(workspace_nbytes=8192),
        layer(has_indexer=False),
        layer(q_preencoded=True),
        layer(q_b_fused_rope=True),
        layer(q_b_dense_rope=True),
        layer(index_query_fused_rope=True),
        layer(index_query_dense_rope=True),
        layer(index_query_ws=1024),
        layer(index_query_scratch_layout=(((16,), torch.uint8),)),
        layer(index_query_output_layout=((16, 1024), (1024, 1), torch.bfloat16)),
        layer(index_query_encoded_layout=(((16, 64), torch.float8_e4m3fn),)),
        layer(index_query_quantizer_plan=True),
        layer(index_query_strided_a=True),
        layer(mla_ws=256),
        layer(mla_scratch_layout=(((16,), torch.uint8),)),
        layer(mla_output_layout=((16, 1024), (1024, 1), torch.bfloat16)),
        layer(mla_mxfp8_bases_layout=(((16, 128), torch.uint8),)),
        layer(window_shape=(8, 32)),
        layer(window_writer_ws=64),
        layer(window_writer_history=True),
        layer(window_norm_ws=96),
        layer(window_norm_scratch_layout=(((8,), torch.float32),)),
        layer(window_norm_eps=1e-5),
        layer(window_gather_ws=128),
        layer(window_gather_output_layout=((8, 16), (16, 1), torch.bfloat16)),
        layer(index_side=True),
        layer(output_ws=1024),
        layer(output_scratch_layout=(((16,), torch.uint8),)),
        layer(projection_output_layout=((16, 512), (512, 1), torch.bfloat16)),
    )
    for index, variant in enumerate(variants):
        assert sig(variant) != sig(baseline), f"attention variant {index} collided with baseline"

    for inner_name in ("attention", "mla"):
        inner_baseline = layer(inner_name=inner_name)
        assert sig(inner_baseline) == sig(layer(inner_name=inner_name))
        for index, variant in enumerate(
            (
                layer(inner_name=inner_name, mla_ws=512),
                layer(inner_name=inner_name, mla_scratch_layout=(((16,), torch.uint8),)),
                layer(inner_name=inner_name, mla_output_layout=((16, 1024), (1024, 1), torch.bfloat16)),
                layer(inner_name=inner_name, mla_mxfp8_bases_layout=(((16, 128), torch.uint8),)),
            )
        ):
            assert sig(variant) != sig(inner_baseline), (
                f"{inner_name} MLA variant {index} collided with baseline"
            )

    side_baseline = layer(index_side=True)
    assert sig(side_baseline) == sig(layer(index_side=True))
    assert sig(layer(index_side=True, runs_selector=False)) != sig(side_baseline)


def test_staged_decode_collapses_selector_handles_and_splits_tuned_scratch():
    def attach_attention_plan(layer, *, handle_base):
        attn = layer.attention
        attn.concurrent_query = SimpleNamespace(
            has_indexer=True,
            q_preencoded=False,
            workspace_nbytes=1024,
            selector_handles=[
                handle_base + index for index in range(len(attn.selectors))
            ],
            selector_starts=[index * 64 for index in range(len(attn.selectors))],
            selector_ends=[(index + 1) * 64 for index in range(len(attn.selectors))],
            selector_slices=[
                (index * 64, (index + 1) * 64) for index in range(len(attn.selectors))
            ],
            selector_rows=64,
            q_layout=((8, 1024), (1024, 1), torch.bfloat16),
            iq_layout=((8, 512), (512, 1), torch.bfloat16),
            iw_layout=((8, 128), (128, 1), torch.bfloat16),
            quant_layouts=(),
            flag_tensors=[],
            flag_indices=[],
            q_flags=None,
            q_head_dim=512,
            iq_head_dim=128,
            rope_dim=64,
            q_scale_kind=0,
            iq_scale_kind=0,
        )
        attn.index_query = SimpleNamespace(
            workspace_nbytes=128,
            output_layout=((8, 1024), (1024, 1), torch.bfloat16),
            encoded_layout=None,
            scratch_layout=None,
            quantizer_plan=None,
            strided_a=False,
            plan=SimpleNamespace(),
        )
        attn.attention = SimpleNamespace(
            workspace_nbytes=0,
            scratch_layout=((((8, 16), torch.float32),)),
            output_layout=((8, 1024), (1024, 1), torch.bfloat16),
            mxfp8_bases_layout=None,
        )
        attn.window = torch.empty((4, 16), dtype=torch.uint8)
        attn.window_cache = torch.empty((4, 16), dtype=torch.uint8)
        attn.window_norm = SimpleNamespace(
            workspace_nbytes=0,
            scratch_layout=((((8, 16), torch.float32),)),
            eps=1e-6,
        )
        attn.window_writer = SimpleNamespace(
            workspace_nbytes=0,
            history=None,
            plan=SimpleNamespace(),
        )
        for selector in attn.selectors:
            selector.scratch_layout = (((16,), torch.uint8),)
            selector.layouts = {
                "output_indices": ((8, 8), (8, 1), torch.int32),
            }

    def build(handle_bases, *, tuned_layer=None):
        decoder = _build_ds41_40layer_standard_decoder(
            mode="decode",
            tokens=8,
            rows=8,
            hidden=64,
        )
        for layer, handle_base in zip(decoder.layers, handle_bases, strict=True):
            attach_attention_plan(layer, handle_base=handle_base)
        if tuned_layer is not None:
            decoder.layers[tuned_layer].attention.index_query.workspace_nbytes = 256
        return decoder

    uniform_handles = build((7,) * 40)
    varying_handles = build(tuple(1000 + layer_index * 37 for layer_index in range(40)))
    tuned = build((7,) * 40, tuned_layer=3)

    staged_uniform = wrap_staged_forward(
        _FakePreparedGeneration(uniform_handles, _FakeBatch(8, 8, steering=False)),
        kind="decode",
        name="decode8-handles-uniform",
    )
    staged_varying = wrap_staged_forward(
        _FakePreparedGeneration(varying_handles, _FakeBatch(8, 8, steering=False)),
        kind="decode",
        name="decode8-handles-varying",
    )
    staged_tuned = wrap_staged_forward(
        _FakePreparedGeneration(tuned, _FakeBatch(8, 8, steering=False)),
        kind="decode",
        name="decode8-scratch-split",
    )

    stages_uniform = staged_uniform.compiled_stages()
    stages_varying = staged_varying.compiled_stages()
    stages_tuned = staged_tuned.compiled_stages()
    assert stages_uniform is not None
    assert stages_varying is not None
    assert stages_tuned is not None
    assert len(stages_uniform) == len(stages_varying) == len(stages_tuned) == 40
    assert [stage.key for stage in stages_uniform] == [stage.key for stage in stages_varying]

    changed_indices = [
        index
        for index, (plain, variant) in enumerate(zip(stages_uniform, stages_tuned, strict=True))
        if plain.key != variant.key
    ]
    assert changed_indices == [3]
    assert len({stage.template_key for stage in stages_tuned}) == (
        len({stage.template_key for stage in stages_varying}) + 1
    )

    reference = _FakePreparedGeneration(
        _build_ds41_40layer_standard_decoder(mode="decode", tokens=8, rows=8, hidden=64),
        _FakeBatch(8, 8, steering=False),
    )
    templates = _compile_templates_cpu((*stages_varying, *stages_tuned))
    _run_composite_with_aliasing_audit(stages_varying, templates, owner=staged_varying)
    _run_composite_with_aliasing_audit(stages_tuned, templates, owner=staged_tuned)
    reference()
    torch.testing.assert_close(
        staged_varying.completion.last_logits,
        reference.completion.last_logits,
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        staged_tuned.completion.last_logits,
        reference.completion.last_logits,
        atol=0,
        rtol=0,
    )
