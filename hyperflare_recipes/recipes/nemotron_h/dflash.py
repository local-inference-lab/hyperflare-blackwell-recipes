# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""LiLiCorr context injection and bidirectional draft blocks."""

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.grouped_convolution import PreparedGroupedConvolution
from hyperflare_recipes.components.head_norm_rope import (
    can_context_kv_qwen3_norm_rope_scatter,
    can_qkv_qwen3_norm_rope,
    context_kv_qwen3_norm_rope_scatter,
    qkv_qwen3_norm_rope,
    rotary_cos_sin as _rotary_cos_sin,
)
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.mlp import PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.projection_overlap import ConcurrentProjectionChain
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.shortlist_topk import can_shortlist_topk, shortlist_topk_logprobs
from hyperflare_recipes.components.speculation import SpeculativeRngState
from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.weights import GroupedLinearWeights, MLPWeights
from ignition.components.state import save_hidden
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.window_staging import PreparedWindowStaging
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.scratch import ScratchArena

from .config import PAGE_TOKENS
from .decoder import PreparedDecoder, Scratch
from .lilicorr import PreparedLatticeSelector
from .overlap_tuning import (
    DRAFT_MLP_OVERLAP_RACE_MAX_TOKENS,
    OVERLAP_SCHEDULE_OVERLAPPED,
    OVERLAP_SCHEDULE_SERIAL,
    OVERLAP_SCHEDULES,
    ProjectionOverlapTrial,
    child_plans_digest,
    collect_projection_plans,
    default_draft_mlp_overlap_schedule,
    make_bf16_input_patterns,
    make_projection_overlap_key,
    mark_projection_overlap_functional,
    register_projection_overlap_target,
    session_autotune_enabled,
    weight_format_signature,
)


_DEQUANT_FC_MIN_TOKENS = 1024
_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


@triton.jit
def _dequant_nvfp4_swizzled_kernel(
    val_ptr, scale_ptr, gs_ptr, out_ptr, lut_ptr,
    N, K,
    BLOCK_N: tl.constexpr, BLOCK_K_B: tl.constexpr,
):
    pid_n, pid_k = tl.program_id(0), tl.program_id(1)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    cols_b = pid_k * BLOCK_K_B + tl.arange(0, BLOCK_K_B)
    mask = (rows[:, None] < N) & (cols_b[None, :] < (K // 2))
    packed = tl.load(val_ptr + rows[:, None] * (K // 2) + cols_b[None, :], mask=mask, other=0)
    lo = tl.load(lut_ptr + (packed & 0x0F).to(tl.int32))
    hi = tl.load(lut_ptr + ((packed >> 4) & 0x0F).to(tl.int32))
    c = cols_b // 8
    sc_off = (
        (((rows[:, None] // 128) * (K // 64) + (c[None, :] // 4)) * 32 + (rows[:, None] % 32)) * 4
        + ((rows[:, None] % 128) // 32)
    ) * 4 + (c[None, :] % 4)
    sc = tl.load(scale_ptr + sc_off, mask=mask, other=0.0).to(tl.float32)
    factor = sc * tl.load(gs_ptr)
    out = tl.interleave((lo * factor).to(tl.bfloat16), (hi * factor).to(tl.bfloat16))
    out_cols = pid_k * (BLOCK_K_B * 2) + tl.arange(0, BLOCK_K_B * 2)
    out_mask = (rows[:, None] < N) & (out_cols[None, :] < K)
    tl.store(out_ptr + rows[:, None] * K + out_cols[None, :], out, mask=out_mask)


@torch.library.custom_op("flare::dequant_nvfp4_swizzled", mutates_args=("out",))
def _dequant_nvfp4_swizzled(
    values: torch.Tensor, scale_mma: torch.Tensor, global_scale: torch.Tensor,
    lut: torch.Tensor, out: torch.Tensor,
) -> None:
    n, half_k = values.shape
    k = half_k * 2
    scale_flat = scale_mma.permute(2, 4, 0, 1, 3, 5).reshape(-1)
    grid = (triton.cdiv(n, 16), triton.cdiv(half_k, 128))
    _dequant_nvfp4_swizzled_kernel[grid](
        values, scale_flat, global_scale, out, lut, n, k,
        BLOCK_N=16, BLOCK_K_B=128, num_warps=4,
    )


@_dequant_nvfp4_swizzled.register_fake
def _fake_dequant_nvfp4_swizzled(values, scale_mma, global_scale, lut, out):
    pass


def _norm(source, weight, epsilon):
    values = source.float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + epsilon) * weight.float()).to(source.dtype)


def _weight_out_features(weight):
    if isinstance(weight, GroupedLinearWeights):
        return sum(weight.widths)
    return weight.shape[0] if isinstance(weight, torch.Tensor) else weight.out_features


def _draft_projection(source, weight, output, *, session, name, workspace, examples=None, example_role=None):
    if isinstance(weight, GroupedLinearWeights):
        staging = declaration_tensor(
            examples,
            (example_role or name) + ".staging",
            (output.shape[0], max(weight.widths)),
            output.dtype,
            output.device,
        )
        return prepare_projection(source, weight, output, session=session, name=name, workspace=workspace,
                                  activation_mode="auto", staging=staging)
    if isinstance(weight, torch.Tensor):
        return UnquantizedProjection(source, weight, output, session=session, name=name)
    return QuantizedProjection(source, weight, output, session=session, name=name, workspace=workspace,
                               activation_mode="auto", examples=examples, example_role=example_role)


class Rotary:
    def __init__(self, config, device, *, inverse=None):
        c = config.text
        self.inverse = (
            persistent_copy(1 / c["rope_theta"] ** (torch.arange(0, c["head_dim"], 2,
                dtype=torch.float32, device=device) / c["head_dim"]))
            if inverse is None
            else inverse
        )

    def __call__(self, values, positions):
        angles = positions.clamp_min(0).float()[:, None] * self.inverse[None]
        cosine, sine = angles.cos().to(values.dtype).float()[:, None], angles.sin().to(values.dtype).float()[:, None]
        left, right = values.float().chunk(2, -1)
        return torch.cat((left * cosine - right * sine, right * cosine + left * sine), -1).to(values.dtype)


class PreparedContext:
    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace,
                 compact_prefill=False, examples=None,
                 markov_state=None, requests=None, row_slots=None, sample_prefill=True):
        self.session = session
        self.markov_state = markov_state
        self.requests = requests
        self.row_slots = row_slots
        self.sample_prefill = bool(sample_prefill)
        self.anchor = pool.reserved_region("draft_anchor")
        c, draft = weights.config.draft, weights.draft
        tokens, hidden = auxiliary.shape[0], weights.config.hidden
        self.window, self.epsilon = c.text["sliding_window"], c.text["rms_norm_eps"]
        compact = compact_prefill and metadata.starts.numel() == 1 and metadata.positions.numel() > self.window
        if compact and tokens != self.window:
            raise ValueError("compact prefill context requires one retained window of auxiliary rows")
        self.compact = compact
        projected = declaration_tensor(examples, "nemotron.context.projected", (tokens, hidden), torch.bfloat16, auxiliary.device)
        normalized = declaration_tensor(examples, "nemotron.context.normalized", (tokens, hidden), torch.bfloat16, auxiliary.device)
        from b12x.gemm.blockscaled import NVFP4LinearWeight

        proj_w = draft.projection
        self.dequant_fc = (
            tokens >= _DEQUANT_FC_MIN_TOKENS
            and isinstance(proj_w, NVFP4LinearWeight)
            and proj_w.activation_global_scale is None
            and proj_w.global_scale_kind == "multiplier"
            and proj_w.in_features == proj_w.padded_in_features
            and proj_w.out_features % 128 == 0
            and proj_w.in_features % 64 == 0
            and proj_w.scale_mma.ndim == 6
            and proj_w.scale_mma.permute(2, 4, 0, 1, 3, 5).is_contiguous()
        )
        if self.dequant_fc:
            self.project = None
            self.fc_weight = proj_w
            self.fp4_lut = persistent_copy(torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=auxiliary.device))
            for tensor in (proj_w.values, proj_w.scale_mma, proj_w.global_scale, self.fp4_lut):
                record_numeric_tensor(tensor)
        else:
            self.fc_weight = self.fp4_lut = None
            self.project = _draft_projection(auxiliary, draft.projection, projected,
                session=session, name=name + ".project", workspace=workspace,
                examples=examples, example_role="nemotron.context.project")
        self.norm = PreparedRMSNorm(projected, draft.hidden_norm, normalized,
            eps=self.epsilon, session=session, name=name + ".norm")
        kv = declaration_tensor(examples, "nemotron.context.kv", (tokens, _weight_out_features(draft.context_kv)),
                                torch.bfloat16, auxiliary.device)
        self.project_kv = _draft_projection(normalized, draft.context_kv, kv,
            session=session, name=name + ".kv", workspace=workspace,
            examples=examples, example_role="nemotron.context.kv")
        self.kv_heads = c.local_kv_heads(getattr(weights, "shard", None))
        self.head_dim = c.text["head_dim"]
        shape = (tokens, self.kv_heads, self.head_dim)
        self.key_shape = shape
        key, value = (declaration_tensor(examples, "nemotron.context." + kind, shape, torch.bfloat16, auxiliary.device)
                      for kind in ("key", "value"))
        self.rotary = Rotary(c, auxiliary.device)
        self.caches = []
        self.stages = []
        for index, layer in enumerate(draft.layers):
            key_cache, value_cache = pool.reserved_region(f"draft{index}.key"), pool.reserved_region(f"draft{index}.value")
            writer = PreparedPagedKVWriter(key, value, key_cache, value_cache,
                torch.empty((tokens,), dtype=torch.int64, device=auxiliary.device),
                session=session, name=f"{name}.{index}.write", caller_owned_placeholders=True)
            self.caches.append((key_cache, value_cache))
            self.stages.append((layer["k_norm"], writer))
        self._fused_scatter = self._prepare_fused_scatter(pool)

    def _prepare_fused_scatter(self, pool):
        if not self.stages:
            return None
        base = getattr(pool, "reserved_backing", None)
        if base is None:
            base = getattr(pool, "backing", None)
        if (not isinstance(base, torch.Tensor) or not base.is_cuda or base.dtype != torch.uint8
                or base.ndim != 2 or base.shape[0] <= 0 or base.shape[1] <= 0
                or base.stride(0) <= 0 or base.stride(1) != 1):
            return None
        base_ptr, storage_ptr = base.data_ptr(), base.untyped_storage().data_ptr()
        expected_shape = (base.shape[0], self.window, self.kv_heads, self.head_dim)
        tok_stride = head_stride = None
        k_weights_list, offset_pairs = [], []
        for (norm_weight, _), (k_cache, v_cache) in zip(self.stages, self.caches, strict=True):
            if (not isinstance(norm_weight, torch.Tensor) or not norm_weight.is_cuda
                    or norm_weight.device != base.device or norm_weight.dtype != torch.bfloat16
                    or norm_weight.shape != (self.head_dim,) or not norm_weight.is_contiguous()):
                return None
            pair = []
            for cache in (k_cache, v_cache):
                if (not cache.is_cuda or cache.device != base.device or cache.dtype != torch.float8_e4m3fn
                        or cache.shape != expected_shape or cache.stride(0) != base.stride(0)
                        or cache.stride(3) != 1 or cache.stride(1) < 0 or cache.stride(2) < 0
                        or cache.untyped_storage().data_ptr() != storage_ptr):
                    return None
                if tok_stride is None:
                    tok_stride, head_stride = cache.stride(1), cache.stride(2)
                elif (cache.stride(1), cache.stride(2)) != (tok_stride, head_stride):
                    return None
                ring_span = (self.window - 1) * tok_stride + (self.kv_heads - 1) * head_stride + self.head_dim
                offset = cache.data_ptr() - base_ptr
                if offset < 0 or offset + ring_span > base.shape[1]:
                    return None
                pair.append(offset)
            k_weights_list.append(norm_weight)
            offset_pairs.append(pair)
        k_weights = persistent_copy(torch.stack(k_weights_list, dim=0).contiguous())
        kv_offsets = persistent_copy(torch.tensor(offset_pairs, dtype=torch.int64, device=base.device))
        return base, k_weights, kv_offsets, tok_stride, head_stride

    def _try_fused_kv_scatter(self, kv, positions, slots) -> bool:
        fused = getattr(self, "_fused_scatter", None)
        if (fused is None or not kv.is_cuda or kv.dtype != torch.bfloat16
                or self.rotary.inverse.ndim != 1 or self.rotary.inverse.numel() * 2 != self.head_dim
                or positions.device != kv.device or self.rotary.inverse.device != kv.device
                or positions.ndim not in (1, 2) or positions.shape[0] != kv.shape[0]):
            return False
        cache_base, k_weights, kv_offsets, tok_stride, head_stride = fused
        if not can_context_kv_qwen3_norm_rope_scatter(
            kv, k_weights, None, slots, cache_base, kv_offsets,
            kv_heads=self.kv_heads, head_dim=self.head_dim, window=self.window,
            cache_tok_stride=tok_stride, cache_head_stride=head_stride,
            value_dim=self.head_dim, eps=self.epsilon,
        ):
            return False
        cos_sin = _rotary_cos_sin(positions, self.rotary.inverse, kv.dtype)
        context_kv_qwen3_norm_rope_scatter(
            kv, k_weights, cos_sin, slots, cache_base, kv_offsets,
            kv_heads=self.kv_heads, head_dim=self.head_dim, window=self.window,
            cache_tok_stride=tok_stride, cache_head_stride=head_stride, eps=self.epsilon,
        )
        return True

    def functional(self):
        if self.project is not None:
            self.project.functional(session=self.session)
        self.norm = self.norm.functional()
        self.project_kv.functional(session=self.session)
        self.stages = tuple((weight, writer.functional(k_cache=None, v_cache=None))
                            for weight, writer in self.stages)
        return self

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        if not self.compact:
            positions = m.positions
            offset, count = positions - m.starts[m.requests], counts[m.requests]
            live = (positions >= 0) & (offset >= 0) & (offset < count) & (offset >= (count - self.window).clamp_min(0))
            slots = torch.where(live, m.state_rows[m.requests] * self.window + positions.remainder(self.window), -1)
        else:
            count = counts[0].long()
            kept = count.clamp(max=self.window)
            offsets = torch.arange(auxiliary.shape[0], device=auxiliary.device)
            indices = (m.query_start_loc[0] + count - kept + offsets).clamp(0, m.positions.numel() - 1)
            positions = m.positions[indices]
            live = (offsets < kept) & (positions >= 0)
            slots = torch.where(live, m.state_rows[0] * self.window + positions.remainder(self.window), -1)
        if self.dequant_fc:
            w = self.fc_weight
            bf16_w = torch.empty((w.out_features, w.in_features), dtype=torch.bfloat16, device=auxiliary.device)
            _dequant_nvfp4_swizzled(w.values, w.scale_mma, w.global_scale, self.fp4_lut, bf16_w)
            projected = torch.mm(auxiliary, bf16_w.t())
        else:
            projected = self.project(auxiliary)
        normalized = self.norm(projected)
        kv = self.project_kv(normalized)
        if not self._try_fused_kv_scatter(kv, positions, slots):
            _, groups, dim = self.key_shape
            chunks = kv.view(kv.shape[0], len(self.stages), 2, groups, dim)
            for index, (norm, writer) in enumerate(self.stages):
                key = self.rotary(_norm(chunks[:, index, 0], norm, self.epsilon), positions)
                value = chunks[:, index, 1].contiguous()
                key_cache, value_cache = self.caches[index]
                writer(key, value, slots, k_cache=key_cache, v_cache=value_cache)
        if not self.compact:
            last = (m.query_start_loc[:-1] + counts - 1).long().clamp(0, normalized.shape[0] - 1)
            save_hidden(normalized[last], self.anchor, m.state_rows, counts > 0)
        else:
            last = (kept - 1).clamp(0, normalized.shape[0] - 1).view(1)
            save_hidden(normalized[last], self.anchor, m.state_rows[:1], counts[:1] > 0)
        if self.markov_state is not None:
            self.markov_state.absorb_prefill(
                m.token_ids, m.starts, m.lengths, m.query_start_loc,
                self.row_slots, self.requests.generation, self.requests.pending_token,
                sample=self.sample_prefill,
            )
        return normalized


class DraftAttention:
    def __init__(self, weights, source, metadata, pool, config, index, *, session, name, workspace,
                 shard=None, runtime=None, coordinator=None, examples=None, inverse=None):
        self.weights = weights
        c, tokens = config.text, source.shape[0]
        self.window, self.epsilon = c["sliding_window"], c["rms_norm_eps"]
        qh, kh, dim = config.local_attention_heads(shard), config.local_kv_heads(shard), c["head_dim"]
        projected = declaration_tensor(examples, "nemotron.draft.attention.projected",
            (tokens, (qh + 2 * kh) * dim), torch.bfloat16, source.device)
        self.project = _draft_projection(source, weights["qkv"], projected, session=session, name=name + ".qkv",
            workspace=workspace, examples=examples, example_role="nemotron.draft.attention.qkv")
        output = declaration_tensor(examples, "nemotron.draft.attention.output", source.shape, torch.bfloat16, source.device)
        partial = (declaration_tensor(examples, "nemotron.draft.attention.partial", source.shape, torch.bfloat16, source.device)
                   if runtime is not None else output)
        self.output = _draft_projection(
            declaration_tensor(examples, "nemotron.draft.attention.attended_input", (tokens, qh * dim), torch.bfloat16, source.device),
            weights["output"], partial, session=session, name=name + ".output",
            workspace=workspace, examples=examples, example_role="nemotron.draft.attention.output")
        self.reduce = None if runtime is None else PreparedAllReduce(
            partial, output, runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduce")
        self.rotary = Rotary(config, source.device, inverse=inverse)
        self.history = tuple(pool.reserved_region(f"draft{index}.{field}") for field in ("key", "value"))
        rows, pages = metadata.lengths.numel(), (self.window + config.block_size + PAGE_TOKENS - 1) // PAGE_TOKENS
        key_example = declaration_tensor(examples, "nemotron.draft.attention.key", (tokens, kh, dim), torch.bfloat16, source.device)
        value_example = declaration_tensor(examples, "nemotron.draft.attention.value", (tokens, kh, dim), torch.bfloat16, source.device)
        staged = tuple(declaration_tensor(examples, "nemotron.draft.attention.staged_" + kind,
            (rows * pages, PAGE_TOKENS, kh, dim), history.dtype, source.device)
            for kind, history in zip(("key", "value"), self.history, strict=True))
        self.staging = PreparedWindowStaging(self.history[0], self.history[1], key_example, value_example,
            staged[0], staged[1], metadata, zero_pad=False, session=session, name=name + ".staging")
        self.pages = persistent_copy(
            torch.arange(rows * pages, device=source.device, dtype=torch.int32).view(rows, pages)
        )
        query = declaration_tensor(examples, "nemotron.draft.attention.query", (tokens, qh, dim), torch.bfloat16, source.device)
        attended = declaration_tensor(examples, "nemotron.draft.attention.attended", (tokens, qh, dim), torch.bfloat16, source.device)
        self.attention = PreparedPagedAttention(query, *staged,
            self.pages,
            torch.empty((rows,), dtype=torch.int32, device=source.device),
            metadata.query_start_loc, attended, sink=weights["sink"], mode="verify", width=config.block_size,
            window=self.window - 1, causal=False, session=session, workspace=workspace, name=name + ".attention",
            caller_owned_placeholders=True)
        self.window_pages, self.rows, self.qh, self.kh, self.dim = pages, rows, qh, kh, dim

    def functional(self, *, session):
        self.project.functional(session=session)
        self.output.functional(session=session)
        if self.reduce is not None:
            self.reduce.functional(session=session)
        self.staging.functional(session=session)
        self.attention = self.attention.functional(session=session, k_cache=None, v_cache=None,
            cache_seqlens=None, cu_seqlens_q=None)
        return self

    def __call__(self, source, metadata, *, rotary_cos_sin=None):
        m = metadata
        projected = self.project(source)
        cos_sin = rotary_cos_sin
        if (cos_sin is None and projected.is_cuda and projected.dtype == torch.bfloat16
                and self.rotary.inverse.ndim == 1 and self.rotary.inverse.numel() * 2 == self.dim
                and m.positions.device == projected.device):
            cos_sin = _rotary_cos_sin(m.positions, self.rotary.inverse, projected.dtype)
        if cos_sin is not None and can_qkv_qwen3_norm_rope(
            projected, self.weights["q_norm"], self.weights["k_norm"], cos_sin,
            q_heads=self.qh, kv_heads=self.kh, head_dim=self.dim, value_dim=self.dim, eps=self.epsilon,
        ):
            query, key, value = qkv_qwen3_norm_rope(
                projected, self.weights["q_norm"], self.weights["k_norm"], cos_sin,
                q_heads=self.qh, kv_heads=self.kh, head_dim=self.dim, eps=self.epsilon,
            )
        else:
            query_width, key_width = self.qh * self.dim, self.kh * self.dim
            q, k, v = projected.split((query_width, key_width, key_width), -1)
            query = self.rotary(_norm(q.view(-1, self.qh, self.dim), self.weights["q_norm"], self.epsilon), m.positions)
            key = self.rotary(_norm(k.view(-1, self.kh, self.dim), self.weights["k_norm"], self.epsilon), m.positions)
            value = v.view(-1, self.kh, self.dim).contiguous()
        staged_key, staged_value = self.staging(key, value, metadata=m)
        lengths = torch.where(m.lengths > 0, m.starts.clamp(max=self.window).int() + m.lengths, 0)
        attended = self.attention(query, k_cache=staged_key, v_cache=staged_value,
            cache_seqlens=lengths, cu_seqlens_q=m.query_start_loc)
        output = self.output(attended.flatten(1))
        return output if self.reduce is None else self.reduce(output)


class _DraftMLPOverlapForward:
    def __init__(self, mlp, source_buf, output_buf, schedule):
        self.mlp = mlp
        self.source_buf = source_buf
        self.output_buf = output_buf
        self.schedule = schedule

    def __call__(self):
        self.output_buf.copy_(self.mlp._run_overlap_schedule(self.source_buf, schedule=self.schedule))


class DraftMLP:
    def __init__(self, weights, source, *, session, name, workspace, runtime=None, coordinator=None, examples=None):
        output = declaration_tensor(examples, "nemotron.draft.mlp.output", source.shape, torch.bfloat16, source.device)
        partial_out = (declaration_tensor(examples, "nemotron.draft.mlp.partial", source.shape, torch.bfloat16, source.device)
                       if runtime is not None else output)
        self.reduce = None if runtime is None else PreparedAllReduce(
            partial_out, output, runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduce")
        self._tokens = int(source.shape[0])
        self._hidden = int(source.shape[1])
        self._intermediate = 0
        self._device = source.device
        self._overlap_owner = None
        self._overlap_handle = None
        self._overlap_workspace = None
        self.concurrent_up = None
        self.overlap_schedule = OVERLAP_SCHEDULE_SERIAL
        if isinstance(weights, MLPWeights):
            width = _weight_out_features(weights.gate_up) // 2
            gate_up = declaration_tensor(examples, "nemotron.draft.mlp.gate_up",
                (source.shape[0], 2 * width), torch.bfloat16, source.device)
            intermediate = declaration_tensor(examples, "nemotron.draft.mlp.intermediate",
                (source.shape[0], width), torch.bfloat16, source.device)
            self.fused = PreparedMLP(source, weights, gate_up, intermediate, partial_out,
                session=session, name=name, workspace=workspace)
            self.gate = self.up = self.down = None
        else:
            gate, up, down = weights
            shape = (source.shape[0], _weight_out_features(gate))
            self._intermediate = int(shape[1])
            self.fused = None
            self.gate, self.up = (_draft_projection(source, weight,
                declaration_tensor(examples, "nemotron.draft.mlp" + suffix, shape, torch.bfloat16, source.device),
                session=session, name=name + suffix, workspace=workspace,
                examples=examples, example_role="nemotron.draft.mlp" + suffix)
                for weight, suffix in ((gate, ".gate"), (up, ".up")))
            self.down = _draft_projection(declaration_tensor(examples, "nemotron.draft.mlp.intermediate", shape, torch.bfloat16, source.device), down,
                partial_out, session=session, name=name + ".down", workspace=workspace,
                examples=examples, example_role="nemotron.draft.mlp.down")
            default_schedule = default_draft_mlp_overlap_schedule(source.shape[0], source.device)
            autotune_overlap = session_autotune_enabled(session)
            base_eligible = (
                isinstance(workspace, ScratchArena)
                and workspace.overlap
                and isinstance(self.up, (QuantizedProjection, UnquantizedProjection))
                and self.up.bias is None
                and getattr(self.gate, "plan", None) is not None
            )
            race_overlap = (
                base_eligible
                and autotune_overlap
                and self._tokens <= DRAFT_MLP_OVERLAP_RACE_MAX_TOKENS
            )
            static_overlap = (
                base_eligible
                and not race_overlap
                and default_schedule == OVERLAP_SCHEDULE_OVERLAPPED
            )
            if race_overlap or static_overlap:
                overlap_owner = ConcurrentProjectionChain(
                    (self.up,), parallel_plans=(self.gate.plan,), session=session, workspace=workspace,
                )
                if race_overlap:
                    self._overlap_owner = overlap_owner
                    self._overlap_workspace = workspace
                    self.overlap_schedule = default_schedule
                    self.concurrent_up = (
                        overlap_owner if default_schedule == OVERLAP_SCHEDULE_OVERLAPPED else None
                    )
                    overlap_key = make_projection_overlap_key(
                        kind="draft_mlp_up",
                        rows=self._tokens,
                        hidden=self._hidden,
                        device=source.device,
                        signature={
                            "recipe": "nemotron_h",
                            "cls": "DraftMLP",
                            "intermediate": self._intermediate,
                            "world_size": (
                                int(len(coordinator.ranks))
                                if (coordinator is not None and hasattr(coordinator, "ranks"))
                                else (
                                    int(getattr(runtime, "world_size", 1))
                                    if runtime is not None
                                    else 1
                                )
                            ),
                            "gate_format": weight_format_signature(gate),
                            "up_format": weight_format_signature(up),
                        },
                    )
                    estimated_trial_bytes = (
                        self._tokens * self._hidden * 5 + self._tokens * self._intermediate
                    ) * 2
                    self._overlap_handle = register_projection_overlap_target(
                        session,
                        key=overlap_key,
                        default_schedule=default_schedule,
                        make_trial=self._build_overlap_trial,
                        apply_schedule=self.apply_overlap_schedule,
                        plan_signature=self._overlap_plan_digest,
                        numerics="bf16-draft-mlp-up-overlap-v1",
                        estimated_trial_bytes=estimated_trial_bytes,
                        workspace=workspace,
                        coordinator=coordinator,
                    )
                else:
                    self.concurrent_up = overlap_owner
                    self.overlap_schedule = OVERLAP_SCHEDULE_OVERLAPPED

    def functional(self, *, session):
        if self.fused is not None:
            self.fused.functional(session=session)
        else:
            overlap = self._overlap_owner if self._overlap_owner is not None else self.concurrent_up
            if overlap is not None:
                overlap.functional(session=session)
            else:
                self.up.functional(session=session)
            self.gate.functional(session=session)
            self.down.functional(session=session)
        if self.reduce is not None:
            self.reduce.functional(session=session)
        if self._overlap_handle is not None:
            mark_projection_overlap_functional(
                session, self._overlap_handle, workspace=self._overlap_workspace
            )
        return self

    def apply_overlap_schedule(self, schedule: str) -> None:
        """Bind the selected up-projection schedule and release preparation-only references."""
        if schedule not in OVERLAP_SCHEDULES:
            raise ValueError(f"unsupported DraftMLP overlap schedule: {schedule!r}")
        owner = self._overlap_owner if self._overlap_owner is not None else self.concurrent_up
        if schedule == OVERLAP_SCHEDULE_OVERLAPPED:
            if owner is None:
                raise ValueError("cannot enable DraftMLP overlap without a prepared ConcurrentProjectionChain")
            self.concurrent_up = owner
        else:
            self.concurrent_up = None
        self.overlap_schedule = schedule
        self._overlap_owner = None
        self._overlap_handle = None
        self._overlap_workspace = None

    def _overlap_plans(self) -> tuple[tuple[str, object], ...]:
        return collect_projection_plans(("gate", self.gate), ("up", self.up))

    def _overlap_plan_digest(self) -> str:
        return child_plans_digest(self._overlap_plans())

    def _run_overlap_schedule(self, source, *, schedule: str):
        if schedule == OVERLAP_SCHEDULE_SERIAL:
            pending = None
            overlap = None
        elif schedule == OVERLAP_SCHEDULE_OVERLAPPED:
            overlap = self._overlap_owner if self._overlap_owner is not None else self.concurrent_up
            if overlap is None:
                raise ValueError("cannot run overlapped DraftMLP schedule without an active overlap owner")
            pending = overlap.start(source)
        else:
            raise ValueError(f"unsupported DraftMLP overlap schedule: {schedule!r}")
        gate = self.gate(source)
        up = self.up(source) if pending is None else overlap.finish(pending, gate)
        return (F.silu(gate.float()) * up.float()).bfloat16()

    def _build_overlap_trial(self) -> ProjectionOverlapTrial:
        source_buf, bench_patterns, holdout_patterns = make_bf16_input_patterns(
            self._tokens, self._hidden, self._device
        )
        output_buf = torch.empty((self._tokens, self._intermediate), dtype=torch.bfloat16, device=self._device)
        bench_producers = tuple(partial(source_buf.copy_, pattern) for pattern in bench_patterns)
        holdout_producers = tuple(partial(source_buf.copy_, pattern) for pattern in holdout_patterns)

        def build_candidate_forward(schedule: str):
            return _DraftMLPOverlapForward(self, source_buf, output_buf, schedule)

        resident_bytes = (
            source_buf.nbytes
            + output_buf.nbytes
            + sum(t.nbytes for t in bench_patterns)
            + sum(t.nbytes for t in holdout_patterns)
        )
        return ProjectionOverlapTrial(
            build_candidate_forward=build_candidate_forward,
            plans=self._overlap_plans(),
            output_tensor=output_buf,
            produce_inputs=bench_producers,
            holdout_producers=holdout_producers,
            resident_bytes=resident_bytes,
            signature_kind="decode",
            numerics="bf16-draft-mlp-up-overlap-v1",
        )

    def __call__(self, source):
        if self.fused is not None:
            output = self.fused(source)
        else:
            pending = self.concurrent_up.start(source) if self.concurrent_up is not None else None
            gate = self.gate(source)
            up = self.up(source) if pending is None else self.concurrent_up.finish(pending, gate)
            output = self.down((F.silu(gate.float()) * up.float()).bfloat16())
        return output if self.reduce is None else self.reduce(output)


class PreparedDraft:
    logit_slice = None
    logit_pre_sliced = False
    selector_pre_sliced = False
    shortlist_output = False

    def __init__(self, weights, scratch, metadata, pool, *, vocabulary_runtime, coordinator,
                 session, name, workspace, runtime=None, examples=None,
                 logit_slice: tuple[int, int] | None = None):
        self.weights = weights
        c, s = weights.config.draft, scratch
        self.session = session
        rows = metadata.starts.numel()
        if logit_slice is not None:
            if (not isinstance(logit_slice, tuple) or len(logit_slice) != 2
                    or type(logit_slice[0]) is not int or type(logit_slice[1]) is not int):
                raise ValueError("draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not 0 <= start < stop <= c.block_size:
                raise ValueError(f"draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {c.block_size}")
            self.logit_slice = (start, stop)
            self.logit_pre_sliced = True
            self.selector_pre_sliced = True
            output_positions = stop - start
        else:
            output_positions = c.block_size
        head_rows = rows * output_positions
        shard = getattr(weights, "shard", None)
        self.world_size = 1 if shard is None else shard.world_size
        self.shortlist_output = logit_slice is not None
        self.logit_shape = (head_rows, weights.config.vocabulary)
        self.logit_dtype = torch.float32
        self.local_logit_shape = (head_rows, s.local_logits.shape[-1])
        self.local_logit_dtype = torch.bfloat16 if self.shortlist_output else s.local_logits.dtype
        self.hidden_shape = tuple(s.hidden.shape)
        self.output_positions = output_positions
        self._examples = scratch, metadata
        self.embedding = PreparedEmbedding(weights.embedding, metadata.token_ids, s.activations,
            num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding")
        self.shared_inverse = persistent_copy(
            1 / c.text["rope_theta"] ** (
                torch.arange(0, c.text["head_dim"], 2, dtype=torch.float32, device=s.hidden.device)
                / c.text["head_dim"]
            )
        )
        self.layers, previous = [], None
        for index, w in enumerate(weights.draft.layers):
            prefix = f"{name}.layer{index}"
            norm = PreparedRMSNorm(s.activations, w["input_norm"], s.normalized,
                eps=c.text["rms_norm_eps"], residual=previous, session=session, name=prefix + ".norm")
            convs = []
            for kind in ("attention_conv", "mlp_conv"):
                coefficients = 2 * c.text["dflash_config"]["conv_kernel_size"] * weights.config.hidden // c.text["dflash_config"]["conv_group_size"]
                convs.append(PreparedGroupedConvolution(s.normalized, w[kind], block_size=c.block_size,
                    group_size=c.text["dflash_config"]["conv_group_size"], session=session, name=prefix + "." + kind,
                    workspace=workspace,
                    buffers={key: declaration_tensor(examples, "nemotron.draft." + kind + "." + key,
                        (s.activations.shape[0], width), torch.bfloat16, s.activations.device)
                        for key, width in (("coefficients", coefficients), ("before", weights.config.hidden), ("after", weights.config.hidden))}))
            attention = DraftAttention(w, s.normalized, metadata, pool, c, index,
                shard=shard, runtime=runtime, coordinator=coordinator,
                session=session, name=prefix + ".attention", workspace=workspace, examples=examples,
                inverse=self.shared_inverse)
            post = PreparedRMSNorm(s.activations, w["post_norm"], s.normalized,
                eps=c.text["rms_norm_eps"], residual=s.normalized, session=session, name=prefix + ".post_norm")
            mlp = DraftMLP(w["mlp"], s.normalized, runtime=runtime, coordinator=coordinator,
                session=session, name=prefix + ".mlp", workspace=workspace, examples=examples)
            self.layers.append((norm, convs[0], attention, post, convs[1], mlp))
            previous = s.normalized
        self.norm = PreparedRMSNorm(s.activations, weights.draft.norm, s.normalized,
            eps=c.text["rms_norm_eps"], residual=previous, session=session, name=name + ".norm")
        head_weight = weights.draft.head if weights.draft.head is not None else weights.head
        head_hidden = s.hidden[:head_rows]
        if self.shortlist_output:
            head_local_logits = declaration_tensor(examples, "nemotron.draft.head.local_logits",
                (head_rows, s.local_logits.shape[-1]), torch.bfloat16, s.hidden.device)
            if self.world_size == 1:
                self.head = PreparedVocabularyProjection(head_hidden, head_weight, head_local_logits, head_local_logits,
                    runtime=None, coordinator=coordinator, session=session, name=name + ".head",
                    activation_mode="auto", workspace=workspace, gather=False)
                selector_logits = head_local_logits
            else:
                head_gathered_logits = declaration_tensor(examples, "nemotron.draft.head.logits",
                    (head_rows, weights.config.vocabulary), torch.bfloat16, s.hidden.device)
                self.head = PreparedVocabularyProjection(head_hidden, head_weight, head_local_logits, head_gathered_logits,
                    runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head",
                    activation_mode="auto", workspace=workspace, gather=True)
                selector_logits = head_gathered_logits
            self.vocab_offset = persistent_copy(torch.zeros((1,), dtype=torch.int32, device=s.hidden.device))
        else:
            self.head = PreparedVocabularyProjection(head_hidden, head_weight, s.local_logits[:head_rows], s.logits[:head_rows],
                runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head",
                activation_mode="auto", workspace=workspace)
            selector_logits = s.logits[:head_rows]
            self.vocab_offset = None
        self.saved_anchor = pool.reserved_region("draft_anchor")
        if c.is_litetree:
            self.selector = None
        else:
            self.selector = PreparedLatticeSelector(weights.draft.lattice, c, weights.embedding,
                head_hidden.view(rows, output_positions, weights.config.hidden), selector_logits,
                declaration_tensor(examples, "nemotron.draft.selector.anchor",
                    (metadata.lengths.numel(), weights.config.hidden), torch.bfloat16, s.hidden.device),
                session=session, name=name + ".selector", workspace=workspace, examples=examples,
                pre_sliced=self.selector_pre_sliced)

    def release_outputs(self):
        scratch, _ = self._examples
        self.embedding.functional(session=self.session, dynamic_inputs=True)
        self.layers = tuple((norm.functional(), conv.functional(session=self.session),
            attention.functional(session=self.session), post.functional(), mlp_conv.functional(session=self.session),
            mlp.functional(session=self.session))
            for norm, conv, attention, post, mlp_conv, mlp in self.layers)
        self.norm = self.norm.functional()
        self.head.functional(session=self.session)
        if self.selector is not None:
            self.selector.functional(session=self.session)
        self._examples = None
        return self

    def _forward_backbone(self, metadata):
        m = metadata
        residual, output = self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1]), None
        rotary_cos_sin = _rotary_cos_sin(m.positions, self.shared_inverse, torch.bfloat16)
        for norm, conv, attention, post, mlp_conv, mlp in self.layers:
            normalized = norm(residual, output)
            before, coefficients = conv.prepare(normalized)
            output = conv.finish(attention(before, m, rotary_cos_sin=rotary_cos_sin), coefficients)
            normalized = post(residual, output)
            before, coefficients = mlp_conv.prepare(normalized)
            output = mlp_conv.finish(mlp(before), coefficients)
        hidden = self.norm(residual, output)[m.sample_indices]
        c = self.weights.config.draft
        batch = m.starts.numel()
        if self.logit_slice is not None:
            start, stop = self.logit_slice
            head_hidden = hidden.view(batch, c.block_size, self.weights.config.hidden)[:, start:stop].reshape(
                batch * self.output_positions, self.weights.config.hidden
            )
        else:
            head_hidden = hidden
        logits = self.head(head_hidden)
        return hidden, head_hidden, logits, batch

    def forward_litetree(self, metadata):
        _, head_hidden, logits, _ = self._forward_backbone(metadata)
        return head_hidden, logits

    def _forward_with_shortlists(self, metadata):
        m = metadata
        hidden, head_hidden, logits, batch = self._forward_backbone(m)
        anchor = self.saved_anchor[m.state_rows]
        anchor_valid = (m.starts > 0) & (m.lengths > 0)
        if (self.shortlist_output and self.vocab_offset is not None and logits.dtype == torch.bfloat16
                and can_shortlist_topk(
                    logits, self.vocab_offset, top_k=self.selector.top_k,
                    vocabulary_size=self.weights.config.vocabulary, world_size=1,
                )):
            unary, ids, logp = shortlist_topk_logprobs(
                logits, self.vocab_offset, top_k=self.selector.top_k,
                vocabulary_size=self.weights.config.vocabulary,
                padded=logits.shape[-1] != self.weights.config.vocabulary,
            )
            unary = unary.view(batch, self.output_positions, self.selector.top_k)
            ids = ids.view(batch, self.output_positions, self.selector.top_k)
            logp = logp.view(batch, self.output_positions, self.selector.top_k)
            selector_features = self.selector.prepare_from_shortlist(
                head_hidden.view(batch, self.output_positions, self.weights.config.hidden),
                unary, ids, logp, anchor, anchor_valid,
            )
        else:
            selector_features = self.selector.prepare_with_shortlists(
                head_hidden.view(batch, self.output_positions, self.weights.config.hidden),
                logits.view(batch, self.output_positions, self.weights.config.vocabulary),
                anchor, anchor_valid,
            )
        return hidden, logits, selector_features

    def forward(self, metadata):
        hidden, logits, (scores, _, _) = self._forward_with_shortlists(metadata)
        return hidden, logits, scores

    def __call__(self, metadata):
        _, logits, selector_features = self._forward_with_shortlists(metadata)
        if self.shortlist_output:
            _, unary, ids = selector_features
            return (unary, ids), selector_features
        return logits, selector_features


@dataclass(frozen=True)
class DraftForwards:
    decoder: object
    context: object
    draft: object
    markov: object = None


class SpeculativePreparation:
    def __init__(self, weights, pool, requests, inputs, *, completion, frame, sequence,
                 session, workspace, coordinator, runtime=None, vocabulary_runtime=None,
                 result_runtime=None, examples=None):
        self.examples = examples
        self.page_tokens = PAGE_TOKENS
        self.weights, self.tables, self.pool = weights, None, pool
        self.requests, self.inputs, self.scratch = requests, inputs, None
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspace
        self.collectives = dict(runtime=runtime, vocabulary_runtime=vocabulary_runtime, coordinator=coordinator)
        self.result_runtime = result_runtime
        self.block_proposal_broadcast = True
        self.markov_runtime = None
        self.forwards = DraftForwards(self.decoder, self.context, self.draft)
        self.rng = SpeculativeRngState.allocate(pool.backing.device, capacity=requests.capacity)
        self.generation, self.offset = torch.zeros_like(requests.generation), torch.zeros_like(requests.generation)
        self.block_size, self.logit_offset = weights.config.draft.block_size, 1
        self.draft_scratch = None
        if weights.config.draft.is_litetree:
            from .litetree import LiteTreeMarkovState

            self.markov_state = LiteTreeMarkovState(
                requests.capacity,
                weights.config.vocabulary,
                pool.backing.device,
                entries=weights.config.draft.litetree_bigram_entries_per_token,
            )
        else:
            self.markov_state = None

    def begin(self, batch, width, target_token_capacity):
        shard = self.weights.shard
        logit_rows = target_token_capacity if self.weights.config.draft.is_litetree else batch * width
        self.scratch = Scratch.allocate(target_token_capacity, logit_rows, self.weights.config,
            self.pool.backing.device, shard=shard, examples=self.examples)
        self.draft_scratch = Scratch.allocate(batch * self.block_size, batch * self.block_size,
            self.weights.config, self.pool.backing.device, shard=shard, examples=self.examples, role="nemotron.draft")

    def release_examples(self):
        self.scratch = self.draft_scratch = None
        self.forwards = self.examples = None

    def decoder(self, weights, tables, scratch, metadata, pool, *, runtime, **kwargs):
        return PreparedDecoder(weights, scratch, metadata, pool, runtime=runtime, examples=self.examples, **kwargs)

    def context(self, *args, **kwargs):
        return PreparedContext(*args, examples=self.examples, **kwargs)

    def draft(self, *args, logit_slice=None, **kwargs):
        return PreparedDraft(*args, examples=self.examples, logit_slice=logit_slice, **kwargs)
