# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU GB300 SM103 + Grace Parallax bootstrap for Inkling-2-Small (FP8 KV + DSpark)."""

from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import torch

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.sampling_grammar import SAMPLING_GRAMMAR_INPUTS
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.sm103_expert_mover import (
    SM103ExpertMoverRuntime,
    attach_worker_metrics_to_export_manifest,
    query_green_context_compute_sms,
)
from hyperflare_recipes.components.sm103_nvfp4_csf_kernel import prepare as prepare_csf_kernels
from hyperflare_recipes.components.sm103_nvfp4_csf_moe import (
    Nvfp4CsfPrefillStager,
    Nvfp4CsfSharedScaleScratch,
    PreparedTrtllmTierRunner,
    _tuning_l2_flush_buffer,
    grace_cold_tma_ctas,
)
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from hyperflare_recipes.recipes.inkling2.config import ModelConfig
from hyperflare_recipes.recipes.inkling2.decoder import Scratch
from hyperflare_recipes.recipes.inkling2.frontend import (
    IMAGE_TOKEN_ID,
    SAMPLING_DEFAULTS,
    prepare as prepare_frontend,
    runtime_assets,
)
from ignition.components.capacity import (
    batch_capacities,
    image_capacity,
    parallel_speculative_shapes,
    prefill_capacities,
    request_capacity,
    serving_modes,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .contract import prepare as prepare_contract
from .decoder import VALID_PREFILL_STAGE_MODES, PreparedParallaxDecoder, allocate_parallax_scratch
from .vision import (
    FEATURES,
    PATCH_CAPACITIES,
    PreparedSm103Vision,
    PreparedSm103VisionGeneration,
    VisionInputs,
)
from .pool import (
    ContinuationPool,
    PAGE_TOKENS,
    RankGeometry,
    continuation_layout,
    page_specs,
)
from .sm103_blocks import Sm103SpeculativePreparation
from .weights import Inkling2ParallaxConfig, load_inkling2_parallax_weights


class _Softcapped:
    def __init__(self, projection, softcap: float, out_dtype: torch.dtype):
        self.projection, self.softcap, self.out_dtype = projection, float(softcap), out_dtype

    def __call__(self, source):
        raw = self.projection(source).float()
        return (self.softcap * torch.tanh(raw / self.softcap)).to(self.out_dtype)


class InklingSm103Resume(PreparedResume):
    def __init__(self, weights, *args, **kwargs):
        out_dtype = torch.float32 if isinstance(weights.head, torch.Tensor) else torch.bfloat16
        super().__init__(weights, *args, logits_dtype=out_dtype, **kwargs)
        self.projection = _Softcapped(self.projection, weights.config.text.softcap, out_dtype)

BATCH_INPUT_FIELDS = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "query_lengths",
    "token_ids",
    "page_tables",
    "sample_enabled",
)
FORWARD_INPUT_FIELDS = (*BATCH_INPUT_FIELDS, *SAMPLING_GRAMMAR_INPUTS)
ROW_INPUT_FIELDS = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
RESUME_INPUT_FIELDS = (*ROW_INPUT_FIELDS, *SAMPLING_GRAMMAR_INPUTS)
ADMISSION_INPUT_FIELDS = (
    "admission_count",
    "admission_slots",
    "admission_generations",
    "admission_seed_bits",
    "admission_parameters",
    "admission_top_k",
    "admission_max_new_tokens",
    "admission_eos_token_ids",
    "admission_eos_count",
    "admission_histogram",
    "admission_grammar_mask",
    "admission_grammar_enabled",
)
STATE_COMMAND_INPUT_FIELDS = (
    "state_source_slots",
    "state_destination_slots",
    "state_request_slots",
    "state_operation",
    "state_expected_consumed",
    "state_num_ops",
)


def terminal_prefill_capacities(
    capacities: tuple[int, ...],
    *,
    draft_window: int | None = 1024,
    has_terminal_op: bool | None = None,
) -> tuple[int, ...]:
    """Select prefill capacities above the SWA draft window that split into prefill and terminal_prefill.

    When drafting is enabled, ``draft_window`` is 1024 so capacities ``<= 1024`` remain plain ``prefill``
    graphs and Helios's ``terminal_prefill_window`` equals 1024 (matching DSpark's SWA window).
    """
    if has_terminal_op is None:
        has_terminal_op = hasattr(contract_proto, "TERMINAL_PREFILL")
    if not has_terminal_op:
        return ()
    window = 256 if draft_window is None else max(256, int(draft_window))
    if not any(cap <= window for cap in capacities):
        return ()
    return tuple(cap for cap in capacities if cap > window)


@dataclass(frozen=True)
class ParallaxPreparationConfig(BasePreparationConfig):
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None
    context: int = 1048576
    prefill_chunk_size: int = 24576
    max_active: int = 16
    decoder_layers: int | None = None
    hbm_active_slots: int = 230
    spare_slots: int = 2
    full_hbm_layers: tuple[int, ...] = ()
    pre_expanded_hbm_scales: bool = True
    pre_expanded_host_scales: bool = True
    mxfp8_attention: bool = True
    mxfp8_lm_head: bool = True
    host_embed_tokens: bool = True
    max_enqueues: int = 1
    worker_sm_count: int = 8
    prefill_stage_mode: str = "selective"
    prefill_stage_min_cold: int = 8
    prefill_stage_min_tokens: int = 128
    selective_stage_min_tokens: int = 128
    vision_enabled: bool = True
    image_concurrency: int = 4
    drafting: bool = True
    draft_head_quantization: str | None = "mxfp8"
    markov_head_quantization: str | None = "nvfp4"
    speculative_widths: tuple[int, ...] = (1, 2, 4, 8)
    speculative_token_capacity: int | None = 128
    speculative_graph_budget: int = 32
    autotune_moe: bool = True
    benchmark_selection: object | None = None

    def __post_init__(self) -> None:
        super_post = getattr(super(), "__post_init__", None)
        if callable(super_post):
            super_post()
        if self.prefill_stage_mode not in VALID_PREFILL_STAGE_MODES:
            raise ValueError(
                f"unsupported prefill_stage_mode={self.prefill_stage_mode!r}; "
                f"expected one of {VALID_PREFILL_STAGE_MODES}"
            )
        if self.vision_enabled:
            image_capacity(self.max_active, min(self.image_concurrency, request_capacity(self.max_active)))

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w, _ in self.speculative_round_shapes), default=1)

    @property
    def vision(self) -> bool:
        return bool(self.vision_enabled)

    @property
    def parallax(self) -> Inkling2ParallaxConfig:
        return Inkling2ParallaxConfig(
            hbm_active_slots=self.hbm_active_slots,
            spare_slots=self.spare_slots,
            full_hbm_layers=tuple(int(i) for i in self.full_hbm_layers),
            pre_expanded_hbm_scales=self.pre_expanded_hbm_scales,
            pre_expanded_host_scales=self.pre_expanded_host_scales,
            mxfp8_attention=self.mxfp8_attention,
            mxfp8_lm_head=self.mxfp8_lm_head,
            host_embed_tokens=self.host_embed_tokens,
            worker_sm_count=self.worker_sm_count,
            max_enqueues=self.max_enqueues,
        )

    @property
    def packed_speculative_round_shapes(self) -> tuple[tuple[int, int, int, int], ...]:
        """Return ``(batch, width, drafts, packed_tokens)`` speculative shapes.

        Uses depth-matched GPU-allocated Simpson rounds (``drafts = min(w - 1, packed - batch)``)
        with single-token ``B=1`` granularity (``2..w_max``) and ``M <= 16`` packed budgets
        (at ``max_active=16``) so every decode/verify round fits in a single ``tile_m=16`` HBM
        MoE tile and ``B >= 16`` uses width-1 decode without speculative overhead.
        """
        if not self.drafting:
            return ()
        batches = batch_capacities(self.max_active)
        if self.speculative_fixed_width is not None or self.benchmark_selection is not None:
            return tuple((b, w, max(0, w - 1), p) for b, w, p in self.speculative_round_shapes)
        w_max = max(self.speculative_widths)
        shapes: list[tuple[int, int, int, int]] = [(b, 1, 0, b) for b in batches]
        if w_max <= 1:
            return tuple(shapes)
        cap = self.speculative_token_capacity or max(request_capacity(self.max_active), w_max)
        # Keep speculative packed rounds within M <= 16 (one tile_m=16 HBM MoE tile);
        # B >= 16 stays on width-1 decode where crossing M=16 adds more latency than drafts yield.
        w4 = min(w_max, 4)
        packed_by_batch: dict[int, tuple[tuple[int, int], ...]] = {
            1: tuple((p, p) for p in range(2, min(cap, w_max) + 1)),
            2: tuple((min(w_max, p - 1), p) for p in (4, 6, 8, 12, 16) if 2 < p <= min(cap, 2 * w_max)),
            4: tuple((w4, p) for p in (8, 12, 16) if 4 < p <= min(cap, 4 * w4)),
            8: tuple((w4, p) for p in (12, 16) if 8 < p <= min(cap, 8 * w4)),
        }
        seen = set(shapes)
        for b in batches:
            for w, p in packed_by_batch.get(b, ()):
                drafts = min(w - 1, p - b)
                if drafts >= 1 and w >= drafts + 1:
                    entry = (b, w, drafts, p)
                    if entry not in seen:
                        shapes.append(entry)
                        seen.add(entry)
        return tuple(shapes)

    @property
    def speculative_round_shapes(self):
        if self.benchmark_selection is not None:
            return self.benchmark_selection.speculative_round_shapes
        if not self.drafting:
            return ()
        if self.speculative_fixed_width is not None:
            return tuple(
                parallel_speculative_shapes(
                    self.max_active,
                    self.speculative_widths,
                    self.speculative_token_capacity,
                    self.speculative_graph_budget or 32,
                    fixed_width=self.speculative_fixed_width,
                )
            )
        return tuple((b, w, p) for b, w, _, p in self.packed_speculative_round_shapes)

    @property
    def draft_tokens(self) -> int:
        return max(self.speculative_widths) - 1 if self.drafting else 0

    @property
    def decode_tokens(self) -> int:
        return max((p for _, _, p in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def decode_samples(self) -> int:
        return max((b * w for b, w, _ in self.speculative_round_shapes), default=request_capacity(self.max_active))


PreparationConfig = ParallaxPreparationConfig


def create_parallax_prefill_stager(
    config: ParallaxPreparationConfig,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    max_csf_row_bytes: int,
    device: torch.device,
    stager_cls=Nvfp4CsfPrefillStager,
) -> Nvfp4CsfPrefillStager | None:
    """Allocate the prefill cold-expert TMA staging pool according to ``config.prefill_stage_mode``."""
    if config.prefill_stage_mode == "off":
        return None
    parallax = config.parallax
    max_staged_rows = min(
        num_experts,
        num_experts - parallax.hbm_active_slots + max(4, parallax.spare_slots + 2),
    )
    num_buffers = 1 if config.prefill_stage_mode == "selective" else 2
    return stager_cls(
        num_host_experts=num_experts,
        max_staged_rows=max_staged_rows,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        max_csf_row_bytes=max_csf_row_bytes,
        kernel_cache=config.kernel_cache,
        device=device,
        num_buffers=num_buffers,
        gate_alpha_val=4.0,
        gate_beta_val=25.0,
    )


def build_parallax_graph_signatures(
    config: ParallaxPreparationConfig,
    *,
    draft_window: int | None = 1024,
    has_terminal_op: bool | None = None,
) -> dict[str, GraphSignature]:
    """Construct the exact Helios GraphSignature catalog for ``config`` on CPU."""
    prefills = prefill_capacities(config.prefill_chunk_size)
    batches = batch_capacities(config.max_active)
    effective_window = draft_window if config.drafting else None
    terminal_caps = set(
        terminal_prefill_capacities(prefills, draft_window=effective_window, has_terminal_op=has_terminal_op)
    )
    signatures: dict[str, GraphSignature] = {}
    for enabled in serving_modes(config.drafting, config.mtp_only):
        suffix = "-no-mtp" if config.drafting and not enabled else ""
        for mode, sizes in (("prefill", reversed(prefills)), ("decode", () if enabled else reversed(batches))):
            for cap in sizes:
                rows = 1 if mode == "prefill" else cap
                kinds = (
                    ("terminal_prefill", "prefill")
                    if (mode == "prefill" and cap in terminal_caps)
                    else (mode,)
                )
                for kind in kinds:
                    name = f"{kind}{cap}" + (suffix if mode == "prefill" else "")
                    signatures[name] = GraphSignature(
                        kind,
                        rows,
                        cap if mode == "prefill" else 1,
                        FORWARD_INPUT_FIELDS,
                        speculation_enabled=enabled,
                        packed_token_capacity=0,
                    )
    if config.drafting:
        use_gpu_packed = config.speculative_fixed_width is None and config.benchmark_selection is None and config.draft_tokens > 0
        packed_inputs = tuple(f for f in FORWARD_INPUT_FIELDS if f != "query_lengths") + ("speculative_prefix_limits",)
        for batch, w, drafts, packed in sorted(
            config.packed_speculative_round_shapes, key=lambda x: (x[3], x[0], x[2]), reverse=True
        ):
            if use_gpu_packed and drafts > 0:
                name = f"packed-speculative{batch}x{w}-drafts{drafts}-tokens{packed}"
                signatures[name] = GraphSignature(
                    "speculative",
                    batch,
                    w,
                    packed_inputs,
                    speculation_enabled=True,
                    packed_token_capacity=packed,
                    draft_tokens=drafts,
                    confidence_width=drafts,
                )
            else:
                name = f"speculative{batch}x{w}" if (use_gpu_packed and w == 1) else f"speculative{batch}x{w}-tokens{packed}"
                signatures[name] = GraphSignature(
                    "speculative",
                    batch,
                    w,
                    FORWARD_INPUT_FIELDS,
                    speculation_enabled=True,
                    packed_token_capacity=packed,
                    draft_tokens=0 if w == 1 else drafts,
                )
    for enabled in serving_modes(config.drafting, config.mtp_only):
        suffix = "-no-mtp" if config.drafting and not enabled else ""
        for cap in reversed(batches):
            signatures[f"resume{cap}{suffix}"] = GraphSignature(
                "resume", cap, 1, RESUME_INPUT_FIELDS, speculation_enabled=enabled
            )
            for mode in ("init", "restore", "snapshot"):
                base_fields = (
                    ROW_INPUT_FIELDS
                    if mode == "snapshot"
                    else ("request_state_rows", *ADMISSION_INPUT_FIELDS)
                )
                signatures[f"{mode}{cap}{suffix}"] = GraphSignature(
                    mode,
                    cap,
                    1,
                    (*base_fields, "page_tables", *STATE_COMMAND_INPUT_FIELDS),
                    speculation_enabled=enabled,
                )
    return signatures


def _autotune_parallax_moe_tactics(
    config: ParallaxPreparationConfig,
    weights,
    scale_scratch: Nvfp4CsfSharedScaleScratch,
    *,
    device: torch.device,
    prefill_stager: Nvfp4CsfPrefillStager | None,
    progress=None,
):
    """Autotune HBM, Grace Cold (decode/verify), and Staged HBM (prefill) SiTU trtllm-gen tactics."""
    text = weights.config.text
    prefills = set(prefill_capacities(config.prefill_chunk_size))
    decodes: set[int] = set(batch_capacities(config.max_active))
    if config.drafting:
        decodes.update(p for _, _, p in config.speculative_round_shapes)
    all_tokens = sorted(prefills | decodes)

    dyn_layer = next((l.experts for l in weights.layers if not l.experts.is_full_hbm), None)
    full_layer = next((l.experts for l in weights.layers if l.experts.is_full_hbm), None)
    ext = prepare_csf_kernels(config.kernel_cache)
    rows13, cols13 = 2 * text.intermediate, text.hidden // 16
    rows2, cols2 = text.hidden, text.intermediate // 16
    dummy_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
    dummy_idx = torch.zeros((1,), dtype=torch.int32, device=device)

    hbm_w13_scale_tune = hbm_w2_scale_tune = None
    hbm_o1 = hbm_o1g = hbm_o2 = None
    if dyn_layer is not None:
        if dyn_layer.w13_scale_hbm is not None and dyn_layer.w2_scale_hbm is not None:
            hbm_w13_scale_tune = dyn_layer.w13_scale_hbm
            hbm_w2_scale_tune = dyn_layer.w2_scale_hbm
        else:
            assert dyn_layer.csf_hbm is not None and scale_scratch.hbm_w13_scale is not None and scale_scratch.hbm_w2_scale is not None
            ext.launch_expand_nvfp4_csf_rows(
                dyn_layer.csf_hbm, dyn_layer.csf_row_bytes,
                scale_scratch.hbm_w13_scale, rows13, cols13,
                scale_scratch.hbm_w2_scale, rows2, cols2,
                dummy_cnt, dummy_idx, dummy_idx, dyn_layer.hbm_slots, True,
            )
            hbm_w13_scale_tune = scale_scratch.hbm_w13_scale
            hbm_w2_scale_tune = scale_scratch.hbm_w2_scale
        assert dyn_layer.host_tier is not None and dyn_layer.host_tier.csf_device is not None
        cold_expand_rows = min(int(text.experts), int(scale_scratch.cold_w13_scale.shape[0]))
        ext.launch_expand_nvfp4_csf_rows(
            dyn_layer.host_tier.csf_device, dyn_layer.csf_row_bytes,
            scale_scratch.cold_w13_scale, rows13, cols13,
            scale_scratch.cold_w2_scale, rows2, cols2,
            dummy_cnt, dummy_idx, dummy_idx, cold_expand_rows, True,
        )
        hbm_o1 = dyn_layer.scalars_hbm[:, 0].contiguous()
        hbm_o1g = dyn_layer.scalars_hbm[:, 1].contiguous()
        hbm_o2 = dyn_layer.scalars_hbm[:, 2].contiguous()
    torch.cuda.synchronize(device)

    l2_flush = _tuning_l2_flush_buffer(device, None)

    cache_dir = Path(config.kernel_cache)
    hbm_cache = cache_dir / "inkling2_parallax_hbm_situ_tactics.json"
    full_hbm_cache = cache_dir / "inkling2_parallax_full_hbm_situ_tactics.json"
    cold_cache = cache_dir / "inkling2_parallax_cold_situ_tactics.json"
    staged_cache = cache_dir / "inkling2_parallax_staged_situ_tactics.json"

    hbm_tactics: dict[int, tuple[int, int]] = {}
    full_hbm_tactics: dict[int, tuple[int, int]] = {}
    cold_host_tactics: dict[int, tuple[int, int]] = {}
    cold_staged_tactics: dict[int, tuple[int, int]] = {}

    for m in all_tokens:
        if m >= 1024:
            gc.collect()
            torch.cuda.empty_cache()
        if full_layer is not None:
            ft, fus = PreparedTrtllmTierRunner.autotune_tactic(
                num_tokens=m, num_local_experts=full_layer.hbm_slots,
                hidden_size=text.hidden, intermediate_size=text.intermediate,
                top_k=text.experts_per_token,
                w13=full_layer.w13_hbm, w13_scale=full_layer.w13_scale_hbm,
                w2=full_layer.w2_hbm, w2_scale=full_layer.w2_scale_hbm,
                output1_scale=full_layer.cold_o1, output1_gate_scale=full_layer.cold_o1g,
                output2_scale=full_layer.cold_o2,
                gate_alpha=full_layer.gate_alpha_hbm, gate_beta=full_layer.gate_beta_hbm,
                device=device, activation="situ",
                finalists=6, iters=6, warmup=2, l2_flush_buf=l2_flush, tactic_cache=full_hbm_cache,
            )
            full_hbm_tactics[m] = ft
        if dyn_layer is None:
            if progress is not None and full_layer is not None:
                progress(f"  M={m:4d}: FullHBM384={fus:6.1f}us {ft}")
            continue
        hbm_top_k: list[tuple[float, tuple[int, int]]] = []
        tactic, us = PreparedTrtllmTierRunner.autotune_tactic(
            num_tokens=m, num_local_experts=dyn_layer.hbm_slots,
            hidden_size=text.hidden, intermediate_size=text.intermediate,
            top_k=text.experts_per_token,
            w13=dyn_layer.w13_hbm, w13_scale=hbm_w13_scale_tune,
            w2=dyn_layer.w2_hbm, w2_scale=hbm_w2_scale_tune,
            output1_scale=hbm_o1, output1_gate_scale=hbm_o1g, output2_scale=hbm_o2,
            gate_alpha=dyn_layer.gate_alpha_hbm, gate_beta=dyn_layer.gate_beta_hbm,
            device=device, activation="situ",
            finalists=10 if m <= 128 else 6, iters=6, warmup=2, l2_flush_buf=l2_flush, tactic_cache=hbm_cache,
            top_k_out=hbm_top_k if m <= 128 else None,
        )
        hbm_tactics[m] = tactic
        if config.prefill_stage_mode == "selective":
            min_stage_tok = config.selective_stage_min_tokens if m in decodes else config.prefill_stage_min_tokens
            use_staged_prefill = prefill_stager is not None and m >= min_stage_tok
        else:
            use_staged_prefill = (
                prefill_stager is not None
                and config.prefill_stage_min_cold > 0
                and m not in decodes
                and m >= config.prefill_stage_min_tokens
            )
        if not use_staged_prefill:
            if m <= 4:
                active_cold = 1
            elif m <= 16:
                active_cold = 2
            else:
                miss_frac = max(0.03, min(0.25, (1.0 - config.hbm_active_slots / max(1, text.experts)) * 0.12))
                active_cold = max(1, min(text.experts, int(round(m * text.experts_per_token * miss_frac))))
            cold_s13_tune = (
                dyn_layer.host_tier.w13_scale_device
                if getattr(dyn_layer.host_tier, "w13_scale_device", None) is not None
                else scale_scratch.cold_w13_scale
            )
            cold_s2_tune = (
                dyn_layer.host_tier.w2_scale_device
                if getattr(dyn_layer.host_tier, "w2_scale_device", None) is not None
                else scale_scratch.cold_w2_scale
            )
            use_fused_grace_tma = (
                m <= 128
                and getattr(dyn_layer.host_tier, "w13_scale_device", None) is not None
                and getattr(dyn_layer.host_tier, "w2_scale_device", None) is not None
                and text.hidden == 4608
                and text.intermediate == 2304
                and text.experts_per_token == 8
                and hasattr(ext, "launch_grace_cold_situ_tma")
            )
            if use_fused_grace_tma:
                ext.configure_grace_cold_situ_tma()
                hbm_candidates = [t_cand for _, t_cand in hbm_top_k[:6]] if hbm_top_k else [tactic]
                if tactic not in hbm_candidates:
                    hbm_candidates.insert(0, tactic)
                h_xfp4 = torch.zeros((m, text.hidden // 2), dtype=torch.uint8, device=device)
                h_xsf = torch.full((m, text.hidden // 16), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
                gen_h = torch.Generator(device="cpu").manual_seed(0)
                lp_h = -1.1 * torch.arange(1, dyn_layer.hbm_slots + 1, dtype=torch.float64).log()
                u_h = torch.rand((m, dyn_layer.hbm_slots), dtype=torch.float64, generator=gen_h)
                g_h = -(-u_h.clamp_min(torch.finfo(torch.float64).tiny).log()).log()
                h_ids = (lp_h + g_h).topk(text.experts_per_token, dim=1).indices.to(device=device, dtype=torch.int32)
                h_wts = torch.full((m, text.experts_per_token), 1.0 / text.experts_per_token, dtype=torch.float32, device=device)
                h_out = torch.empty((m, text.hidden), dtype=torch.bfloat16, device=device)

                c_xbf16 = torch.zeros((m, text.hidden), dtype=torch.bfloat16, device=device)
                c_ids_cpu = torch.full((m, text.experts_per_token), text.experts, dtype=torch.int32)
                c_wts_cpu = torch.zeros((m, text.experts_per_token), dtype=torch.float32)
                for idx_c in range(active_cold):
                    c_ids_cpu[idx_c % m, (idx_c // m) % text.experts_per_token] = idx_c
                    c_wts_cpu[idx_c % m, (idx_c // m) % text.experts_per_token] = 1.0 / text.experts_per_token
                c_ids = c_ids_cpu.to(device=device)
                c_wts = c_wts_cpu.to(device=device)
                c_cnt = torch.tensor([active_cold], dtype=torch.int32, device=device)
                c_src = torch.arange(active_cold, dtype=torch.int32, device=device)
                c_mid = torch.empty((1024, text.intermediate), dtype=torch.bfloat16, device=device)
                c_ridx = torch.empty((1024,), dtype=torch.int32, device=device)
                c_rwt = torch.empty((1024,), dtype=torch.float32, device=device)
                c_roff = torch.zeros((text.experts + 1,), dtype=torch.int32, device=device)
                c_out = torch.empty((m, text.hidden), dtype=torch.bfloat16, device=device)
                c_ctas = grace_cold_tma_ctas(m)

                conc_stream = torch.cuda.Stream(device=device, priority=-1)
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                best_pair_hbm = tactic
                best_pair_us = float("inf")
                for h_cand in hbm_candidates:
                    conc_hbm_runner = None
                    graph = None
                    try:
                        conc_hbm_runner = PreparedTrtllmTierRunner(
                            num_tokens=m, num_local_experts=dyn_layer.hbm_slots,
                            hidden_size=text.hidden, intermediate_size=text.intermediate,
                            top_k=text.experts_per_token, device=device, tactic=h_cand,
                            template_weights=(dyn_layer.w13_hbm, hbm_w13_scale_tune, dyn_layer.w2_hbm, hbm_w2_scale_tune, dyn_layer.gate_alpha_hbm),
                            activation="situ",
                        )
                        conc_hbm_runner.run(
                            h_xfp4, h_xsf, h_ids, h_wts, dyn_layer.w13_hbm, hbm_w13_scale_tune,
                            dyn_layer.w2_hbm, hbm_w2_scale_tune, hbm_o1, hbm_o1g, hbm_o2,
                            dyn_layer.gate_alpha_hbm, h_out, gate_beta=dyn_layer.gate_beta_hbm,
                        )
                        ext.launch_grace_cold_situ_tma(
                            c_xbf16, c_ids, c_wts, c_cnt, c_src,
                            dyn_layer.host_tier.w13_device, cold_s13_tune,
                            dyn_layer.host_tier.w2_device, cold_s2_tune,
                            dyn_layer.cold_o1, dyn_layer.cold_o1g, dyn_layer.cold_o2,
                            dyn_layer.input_global_scale, c_mid, c_ridx, c_rwt, c_roff, c_out, c_ctas,
                        )
                        torch.cuda.synchronize(device)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            main_s = torch.cuda.current_stream(device)
                            conc_stream.wait_stream(main_s)
                            with torch.cuda.stream(conc_stream):
                                ext.launch_grace_cold_situ_tma(
                                    c_xbf16, c_ids, c_wts, c_cnt, c_src,
                                    dyn_layer.host_tier.w13_device, cold_s13_tune,
                                    dyn_layer.host_tier.w2_device, cold_s2_tune,
                                    dyn_layer.cold_o1, dyn_layer.cold_o1g, dyn_layer.cold_o2,
                                    dyn_layer.input_global_scale, c_mid, c_ridx, c_rwt, c_roff, c_out, c_ctas,
                                )
                            conc_hbm_runner.run(
                                h_xfp4, h_xsf, h_ids, h_wts, dyn_layer.w13_hbm, hbm_w13_scale_tune,
                                dyn_layer.w2_hbm, hbm_w2_scale_tune, hbm_o1, hbm_o1g, hbm_o2,
                                dyn_layer.gate_alpha_hbm, h_out, gate_beta=dyn_layer.gate_beta_hbm,
                            )
                            main_s.wait_stream(conc_stream)
                        times = []
                        for it in range(8):
                            l2_flush.zero_()
                            ev_s.record()
                            graph.replay()
                            ev_e.record()
                            ev_e.synchronize()
                            if it >= 2:
                                times.append(ev_s.elapsed_time(ev_e) * 1000.0)
                        times.sort()
                        cand_us = times[len(times) // 2]
                        if cand_us < best_pair_us:
                            best_pair_us = cand_us
                            best_pair_hbm = h_cand
                    except RuntimeError:
                        pass
                    finally:
                        if graph is not None:
                            graph.reset()
                        del conc_hbm_runner
                hbm_tactics[m] = best_pair_hbm
                tactic = best_pair_hbm
                if progress is not None:
                    f_str = f" | Full384={fus:6.1f}us {ft}" if full_layer is not None else ""
                    progress(f"  M={m:4d}: HBM={us:6.1f}us {tactic} | GraceColdTMA({active_cold}e,conc)={best_pair_us:6.1f}us ({c_ctas}cta){f_str}")
            else:
                # For M > 16 (or fallback without fused TMA), evaluate concurrent trtllm-gen GraceCold.
                hbm_candidates = (
                    [t_cand for _, t_cand in hbm_top_k[:4]]
                    if (m <= 16 and hbm_top_k)
                    else [tactic]
                )
                if tactic not in hbm_candidates:
                    hbm_candidates.insert(0, tactic)
                best_pair_hbm = tactic
                best_pair_cold = None
                best_pair_us = float("inf")
                if m <= 64:
                    h_xfp4 = torch.zeros((m, text.hidden // 2), dtype=torch.uint8, device=device)
                    h_xsf = torch.full((m, text.hidden // 16), 0x38, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
                    gen_h = torch.Generator(device="cpu").manual_seed(0)
                    lp_h = -1.1 * torch.arange(1, dyn_layer.hbm_slots + 1, dtype=torch.float64).log()
                    u_h = torch.rand((m, dyn_layer.hbm_slots), dtype=torch.float64, generator=gen_h)
                    g_h = -(-u_h.clamp_min(torch.finfo(torch.float64).tiny).log()).log()
                    h_ids = (lp_h + g_h).topk(text.experts_per_token, dim=1).indices.to(device=device, dtype=torch.int32)
                    h_wts = torch.full((m, text.experts_per_token), 1.0 / text.experts_per_token, dtype=torch.float32, device=device)
                    h_out = torch.empty((m, text.hidden), dtype=torch.bfloat16, device=device)
                    conc_hbm_args = (
                        (h_xfp4, h_xsf, h_ids, h_wts, dyn_layer.w13_hbm, hbm_w13_scale_tune,
                         dyn_layer.w2_hbm, hbm_w2_scale_tune, hbm_o1, hbm_o1g, hbm_o2,
                         dyn_layer.gate_alpha_hbm, h_out),
                        {"gate_beta": dyn_layer.gate_beta_hbm},
                    )
                else:
                    conc_hbm_args = None
                for h_cand in hbm_candidates:
                    conc_hbm_runner = None
                    if m <= 64:
                        conc_hbm_runner = PreparedTrtllmTierRunner(
                            num_tokens=m, num_local_experts=dyn_layer.hbm_slots,
                            hidden_size=text.hidden, intermediate_size=text.intermediate,
                            top_k=text.experts_per_token, device=device, tactic=h_cand,
                            template_weights=(dyn_layer.w13_hbm, hbm_w13_scale_tune, dyn_layer.w2_hbm, hbm_w2_scale_tune, dyn_layer.gate_alpha_hbm),
                            activation="situ",
                        )
                    ct_cand, cus_cand = PreparedTrtllmTierRunner.autotune_tactic(
                        num_tokens=m, num_local_experts=text.experts,
                        hidden_size=text.hidden, intermediate_size=text.intermediate,
                        top_k=text.experts_per_token,
                        w13=dyn_layer.host_tier.w13_device, w13_scale=cold_s13_tune,
                        w2=dyn_layer.host_tier.w2_device, w2_scale=cold_s2_tune,
                        output1_scale=dyn_layer.cold_o1, output1_gate_scale=dyn_layer.cold_o1g, output2_scale=dyn_layer.cold_o2,
                        gate_alpha=dyn_layer.gate_alpha_cold, gate_beta=dyn_layer.gate_beta_cold,
                        device=device, activation="situ",
                        finalists=16 if m <= 16 else 8, iters=5, warmup=2, l2_flush_buf=l2_flush, tactic_cache=cold_cache,
                        active_cold_experts=active_cold,
                        concurrent_hbm_runner=conc_hbm_runner,
                        concurrent_hbm_args=conc_hbm_args,
                    )
                    del conc_hbm_runner
                    if cus_cand < best_pair_us:
                        best_pair_us = cus_cand
                        best_pair_hbm = h_cand
                        best_pair_cold = ct_cand
                del conc_hbm_args
                hbm_tactics[m] = best_pair_hbm
                tactic = best_pair_hbm
                ct, cus = best_pair_cold, best_pair_us
                cold_host_tactics[m] = ct
                if progress is not None:
                    f_str = f" | Full384={fus:6.1f}us {ft}" if full_layer is not None else ""
                    progress(f"  M={m:4d}: HBM={us:6.1f}us {tactic} | GraceCold({active_cold}e,conc)={cus:6.1f}us {ct}{f_str}")
        else:
            sc_n = prefill_stager.max_staged_rows
            prefill_stager.w13[0].copy_(dyn_layer.host_tier.w13_device[:sc_n])
            prefill_stager.w2[0].copy_(dyn_layer.host_tier.w2_device[:sc_n])
            st, sus = PreparedTrtllmTierRunner.autotune_tactic(
                num_tokens=m, num_local_experts=sc_n,
                hidden_size=text.hidden, intermediate_size=text.intermediate,
                top_k=text.experts_per_token,
                w13=prefill_stager.w13[0], w13_scale=scale_scratch.cold_w13_scale[:sc_n],
                w2=prefill_stager.w2[0], w2_scale=scale_scratch.cold_w2_scale[:sc_n],
                output1_scale=dyn_layer.cold_o1[:sc_n], output1_gate_scale=dyn_layer.cold_o1g[:sc_n], output2_scale=dyn_layer.cold_o2[:sc_n],
                gate_alpha=prefill_stager.gate_alpha_cold, gate_beta=prefill_stager.gate_beta_cold,
                device=device, activation="situ",
                finalists=6, iters=6, warmup=2, l2_flush_buf=l2_flush, tactic_cache=staged_cache,
                sparse_token_frac=0.12 if m >= 1024 else None,
            )
            cold_staged_tactics[m] = st
            if progress is not None:
                f_str = f" | Full384={fus:6.1f}us {ft}" if full_layer is not None else ""
                progress(f"  M={m:4d}: HBM={us:6.1f}us {tactic} | StagedCold({sc_n}e)={sus:6.1f}us {st}{f_str}")

    del l2_flush
    torch.cuda.empty_cache()
    return hbm_tactics, full_hbm_tactics, cold_host_tactics, cold_staged_tactics


_CALIBRATION_CORPUS = (
    "Distributed systems coordinate state replication through consensus protocols such as Raft and Paxos, "
    "separating leader election from replicated log commitment and snapshotting.\n"
    "def merge_k_sorted(lists: list[list[int]]) -> list[int]:\n"
    "    import heapq\n"
    "    heap = [(xs[0], i, 0) for i, xs in enumerate(lists) if xs]\n"
    "    heapq.heapify(heap)\n"
    "    out: list[int] = []\n"
    "    while heap:\n"
    "        val, li, idx = heapq.heappop(heap)\n"
    "        out.append(val)\n"
    "        if idx + 1 < len(lists[li]):\n"
    "            heapq.heappush(heap, (lists[li][idx + 1], li, idx + 1))\n"
    "    return out\n"
    "class LRUCache:\n"
    "    def __init__(self, capacity: int):\n"
    "        from collections import OrderedDict\n"
    "        self.cap = capacity\n"
    "        self.data: OrderedDict[str, bytes] = OrderedDict()\n"
    "    def get(self, key: str) -> bytes | None:\n"
    "        if key not in self.data:\n"
    "            return None\n"
    "        self.data.move_to_end(key)\n"
    "        return self.data[key]\n"
    "    def put(self, key: str, value: bytes) -> None:\n"
    "        self.data[key] = value\n"
    "        self.data.move_to_end(key)\n"
    "        if len(self.data) > self.cap:\n"
    "            self.data.popitem(last=False)\n"
    "Theorem: Let A in R^{n x n} be symmetric positive definite with eigenvalues 0 < lambda_min <= lambda_max. "
    "Conjugate gradients converges in O(sqrt(kappa(A)) log(1/epsilon)) iterations where kappa = lambda_max / lambda_min.\n"
    "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Tetris</title>"
    "<style>body{margin:0;background:#111;color:#eee;font-family:monospace;display:flex;justify-content:center}"
    "canvas{border:2px solid #444;background:#000}</style></head>"
    "<body><canvas id='game' width='300' height='600'></canvas><script>\n"
    "const canvas=document.getElementById('game');const ctx=canvas.getContext('2d');\n"
    "const COLS=10,ROWS=20,SZ=30;const board=Array.from({length:ROWS},()=>Array(COLS).fill(0));\n"
    "const SHAPES=[[[1,1,1,1]],[[1,1],[1,1]],[[0,1,0],[1,1,1]],[[1,0,0],[1,1,1]],[[0,0,1],[1,1,1]]];\n"
    "function collide(piece,ox,oy){for(let y=0;y<piece.length;y++)for(let x=0;x<piece[y].length;x++){"
    "if(!piece[y][x])continue;const nx=ox+x,ny=oy+y;if(nx<0||nx>=COLS||ny>=ROWS||(ny>=0&&board[ny][nx]))return true;}return false;}\n"
    "function rotate(m){return m[0].map((_,i)=>m.map(r=>r[i]).reverse());}\n"
    "function drawCell(x,y,c){ctx.fillStyle=c;ctx.fillRect(x*SZ,y*SZ,SZ-1,SZ-1);}\n"
    "requestAnimationFrame(function loop(ts){ctx.clearRect(0,0,canvas.width,canvas.height);requestAnimationFrame(loop);});\n"
    "</script></body></html>\n"
    "pub struct RingBuffer<T, const N: usize> { buf: [Option<T>; N], head: usize, tail: usize }\n"
    "impl<T, const N: usize> RingBuffer<T, N> {\n"
    "    pub fn push(&mut self, item: T) -> Result<(), T> {\n"
    "        let next = (self.tail + 1) % N;\n"
    "        if next == self.head { return Err(item); }\n"
    "        self.buf[self.tail] = Some(item); self.tail = next; Ok(())\n"
    "    }\n"
    "    pub fn pop(&mut self) -> Option<T> {\n"
    "        if self.head == self.tail { return None; }\n"
    "        let out = self.buf[self.head].take(); self.head = (self.head + 1) % N; out\n"
    "    }\n"
    "}\n"
    "template <typename T> struct AtomicQueue {\n"
    "    std::atomic<uint64_t> head{0}, tail{0};\n"
    "    bool try_push(const T& v, T* ring, uint64_t mask) {\n"
    "        uint64_t t = tail.load(std::memory_order_relaxed);\n"
    "        if (t - head.load(std::memory_order_acquire) > mask) return false;\n"
    "        ring[t & mask] = v; tail.store(t + 1, std::memory_order_release); return true;\n"
    "    }\n"
    "};\n"
    "interface HttpResponse<T> { status: number; headers: Record<string, string>; body: T; }\n"
    "async function retryFetch<T>(url: string, attempts = 3): Promise<HttpResponse<T>> {\n"
    "    for (let i = 0; i < attempts; i++) {\n"
    "        const res = await fetch(url);\n"
    "        if (res.ok) return { status: res.status, headers: Object.fromEntries(res.headers), body: await res.json() };\n"
    "    }\n"
    "    throw new Error(`Failed after ${attempts} attempts`);\n"
    "}\n"
    "SELECT d.department_name, COUNT(e.id) AS headcount, AVG(e.salary) AS avg_salary "
    "FROM employees e JOIN departments d ON e.dept_id = d.id GROUP BY d.department_name HAVING COUNT(e.id) > 5;\n"
)


def _calibrate_initial_hbm_residency(
    weights,
    scale_scratch: Nvfp4CsfSharedScaleScratch,
    *,
    snapshot: Path,
    config: ParallaxPreparationConfig,
    compute_sms: int,
    device: torch.device,
    progress=None,
) -> None:
    """Run one 2048-token multi-domain forward pass to populate each layer's top-routed HBM experts."""
    text = weights.config.text
    parallax = config.parallax
    tok_path = snapshot / "tokenizer.json"
    if parallax.hbm_active_slots >= text.experts or not tok_path.is_file() or not weights.layers:
        return

    from tokenizers import Tokenizer

    tok_obj = Tokenizer.from_file(str(tok_path))
    cal_tokens = 2048
    ids_raw = tok_obj.encode(_CALIBRATION_CORPUS * 16).ids
    while len(ids_raw) < cal_tokens:
        ids_raw = ids_raw + ids_raw
    token_ids = torch.tensor(ids_raw[:cal_tokens], dtype=torch.int64, device=device)

    cal_pages = (cal_tokens // PAGE_TOKENS) + 4
    geom = RankGeometry.of(text)
    cal_pool = ContinuationPool.allocate(text, geom, 2, cal_pages, device, draft=None)
    page_table = torch.arange(cal_pages, dtype=torch.int32, device=device).view(1, cal_pages)
    cal_meta = Metadata.pack(
        torch.tensor([0], dtype=torch.int64, device=device),
        torch.tensor([cal_tokens], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int64, device=device),
        page_table,
        token_ids.view(1, cal_tokens),
        torch.tensor([1], dtype=torch.int32, device=device),
        token_capacity=cal_tokens,
        sample_count=1,
        max_query_tokens=cal_tokens,
    )
    router_dtype = (
        torch.float32
        if any(layer.router.dtype == torch.float32 for layer in weights.layers)
        else torch.bfloat16
    )
    cal_scratch = allocate_parallax_scratch(
        max_tokens=cal_tokens,
        max_requests=1,
        max_query_tokens=cal_tokens,
        text=text,
        parallax=parallax,
        device=device,
        draft=None,
        decode_tokens=cal_tokens,
        decode_width=1,
        compute_sms=compute_sms,
        router_dtype=router_dtype,
    )
    kcache = config.kernel_cache or (Path.home() / ".cache" / "flare" / "kernels-sm103")
    cal_session = RecordedPreparationSession(
        compile_workers=4,
        autotune_effort="off",
        tuning_replica=None,
        native_dense_activations=False,
        lock_gpu_clocks=False,
        device=device,
        checkpoint="parallax-residency-calibration",
        workload_schema="inkling2-parallax-sm103",
        numerical_policy="nvfp4-csf-checkpoint",
        coordinator=None,
    )
    cal_hbm_tactics = (
        {cal_tokens: (128, 60)}
        if (text.hidden == 4608 and text.intermediate == 2304)
        else None
    )
    cal_cold_tactics = (
        {cal_tokens: (16, 444)}
        if (text.experts == 384 and text.hidden == 4608 and text.intermediate == 2304)
        else None
    )
    with cal_session:
        cal_arena = ScratchArena(device)
        cal_session.register_scratch(cal_arena)
        cal_dec = PreparedParallaxDecoder(
            replace(weights, draft=None),
            None,
            None,
            cal_meta,
            cal_pool,
            mode="prefill",
            session=cal_session,
            workspace=cal_arena,
            name="calib_prefill",
            scale_scratch=scale_scratch,
            kernel_cache=kcache,
            queue_header=None,
            prefill_stager=None,
            prefill_stage_mode="off",
            hbm_tactics=cal_hbm_tactics,
            cold_host_tactics=cal_cold_tactics,
            shared_scratch=cal_scratch,
            compute_sms=compute_sms,
            skip_head=True,
        )
        if cal_session._recorded_requests:
            cal_session.tune(show_progress=False)

        from flashinfer.norm import rmsnorm as fi_rmsnorm
        from hyperflare_recipes.recipes.inkling2.decoder import ResidualState
        from hyperflare_recipes.recipes.inkling2.vocabulary import embedding_rows

        embedded = embedding_rows(weights.embedding, cal_meta.token_ids, cal_dec.first_token)
        hidden = fi_rmsnorm(embedded, weights.embedding_norm, eps=text.eps)
        hidden = torch.where((cal_meta.positions >= 0)[:, None], hidden, 0)
        state = ResidualState((), hidden)
        global_lengths = torch.where(cal_meta.lengths > 0, cal_meta.starts + cal_meta.lengths, 0).int()

        hit_before_sum = 0.0
        hit_after_sum = 0.0
        for idx, (layer_mod, layer_w) in enumerate(zip(cal_dec.layers, weights.layers, strict=True)):
            state, _ = layer_mod(
                state,
                cal_meta,
                global_lengths=global_lengths,
                local_decode_ring=None,
                num_layers=len(cal_dec.layers),
                use_dekker=False,
                prefill_stager=None,
                prefill_stage_min_cold=0,
                selective_stage=False,
                use_urgent_prefetch=False,
            )
            r_logits = layer_mod.router_logits_buf.float()
            corr = layer_w.correction.float()
            scores = torch.sigmoid(r_logits) + corr
            top_ids = scores.topk(text.experts_per_token, dim=-1).indices.reshape(-1)
            counts = torch.bincount(top_ids, minlength=text.experts).float()

            exp = layer_w.experts
            if exp.is_full_hbm:
                hit_before_sum += 1.0
                hit_after_sum += 1.0
                continue
            assert exp.host_tier is not None
            old_hot_mask = exp.host_tier.live_slot_map >= 0
            hit_before_sum += float(counts[old_hot_mask].sum().item()) / float(top_ids.numel())

            rank_score = counts + (corr - corr.min()) * 0.1
            hot_experts = tuple(
                sorted(int(i) for i in torch.topk(rank_score, parallax.hbm_active_slots).indices.tolist())
            )
            slot_map = [-1] * text.experts
            slot_owner = [-1] * parallax.hbm_slots
            for slot_i, exp_i in enumerate(hot_experts):
                slot_map[exp_i] = slot_i
                slot_owner[slot_i] = exp_i
            exp.host_tier.live_slot_map.copy_(torch.tensor(slot_map, dtype=torch.int32, device=device))
            exp.host_tier.slot_owner.copy_(torch.tensor(slot_owner, dtype=torch.int32, device=device))
            hot_idx = torch.tensor(list(hot_experts), dtype=torch.long)
            exp.w13_hbm[: len(hot_experts)].copy_(exp.host_tier.w13_host[hot_idx], non_blocking=True)
            exp.w2_hbm[: len(hot_experts)].copy_(exp.host_tier.w2_host[hot_idx], non_blocking=True)
            exp.scalars_hbm[: len(hot_experts)].copy_(exp.host_tier.scalars_host[hot_idx], non_blocking=True)
            if exp.w13_scale_hbm is not None and exp.w2_scale_hbm is not None:
                csf_ext = prepare_csf_kernels(kcache)
                assert exp.host_tier.csf_device is not None
                hot_src = torch.tensor(list(hot_experts), dtype=torch.int32, device=device)
                hot_dst = torch.arange(len(hot_experts), dtype=torch.int32, device=device)
                hot_cnt = torch.tensor([len(hot_experts)], dtype=torch.int32, device=device)
                csf_ext.launch_expand_nvfp4_csf_rows(
                    exp.host_tier.csf_device,
                    exp.csf_row_bytes,
                    exp.w13_scale_hbm,
                    2 * text.intermediate,
                    text.hidden // 16,
                    exp.w2_scale_hbm,
                    text.hidden,
                    text.intermediate // 16,
                    hot_cnt,
                    hot_src,
                    hot_dst,
                    len(hot_experts),
                    False,
                )
            else:
                assert exp.host_tier.csf_host is not None and exp.csf_hbm is not None
                exp.csf_hbm[: len(hot_experts)].copy_(exp.host_tier.csf_host[hot_idx], non_blocking=True)

            new_hot_mask = exp.host_tier.live_slot_map >= 0
            hit_after_sum += float(counts[new_hot_mask].sum().item()) / float(top_ids.numel())

        torch.cuda.synchronize(device)
        n_l = len(weights.layers)
        if progress is not None:
            progress(
                f"Calibrated HBM residency across {n_l} layers ({cal_tokens} multi-domain tokens): "
                f"mean hit rate {hit_before_sum / n_l * 100:.2f}% -> {hit_after_sum / n_l * 100:.2f}%"
            )

    del cal_dec, cal_scratch, cal_meta, cal_pool
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
@with_autotune_effort
def prepare_single_gpu(snapshot, config: ParallaxPreparationConfig, *, progress=None, core_storage):
    """Prepare single-GPU GB300 SM103 + Grace Parallax core for Inkling-2-Small."""
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("Inkling-2 Parallax requires an SM103 GPU (GB300/B300)")

    parallax = config.parallax
    worker_sms, compute_sms = query_green_context_compute_sms(config.devices[0], parallax.worker_sm_count)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        headers = [entry.header_sha256 for entry in manifest.shards]
        model = ModelConfig.load(snapshot)
        if model.quantization.get("quant_algo") != "NVFP4":
            raise ValueError("Inkling-2 Parallax requires an NVFP4 checkpoint")
        text = (model.text if config.decoder_layers is None else model.text.prefix(config.decoder_layers)).cache_config
        num_layers = text.layers

    if progress is not None:
        progress(
            f"Inkling-2-Small Pure 1-GPU Parallax: GB300 HBM={parallax.hbm_active_slots}+{parallax.spare_slots} "
            f"slots / {text.experts} experts | stage={config.prefill_stage_mode} | "
            f"GreenCtx SMs: {worker_sms} mover + {compute_sms} compute"
        )

    with phase(progress, "Load GB300 HBM + Grace HOST_NUMA weights & DSpark"):
        weights = load_inkling2_parallax_weights(
            snapshot,
            device,
            parallax=parallax,
            storage=core_storage,
            drafting=config.drafting,
            vision=config.vision,
            decoder_layers=config.decoder_layers,
            draft_head_quantization=config.draft_head_quantization,
            markov_head_quantization=config.markov_head_quantization,
            kernel_cache=config.kernel_cache,
            progress=progress,
        )

    pre_expanded_hbm = any(layer.experts.w13_scale_hbm is not None for layer in weights.layers)
    pre_expanded_host = all(
        (layer.experts.is_full_hbm or getattr(layer.experts.host_tier, "w13_scale_device", None) is not None)
        for layer in weights.layers
    )
    if pre_expanded_host and config.prefill_stage_mode != "off":
        cold_scratch_rows = min(
            text.experts,
            text.experts - parallax.hbm_active_slots + max(4, parallax.spare_slots + 2),
        )
    else:
        cold_scratch_rows = text.experts
    scale_scratch = Nvfp4CsfSharedScaleScratch.allocate(
        text.experts,
        parallax.hbm_slots,
        text.hidden,
        text.intermediate,
        device,
        num_host_experts=cold_scratch_rows,
        pre_expanded_hbm=pre_expanded_hbm,
    )
    with phase(progress, "Calibrate multi-domain HBM expert residency"), core_storage.transient():
        _calibrate_initial_hbm_residency(
            weights,
            scale_scratch,
            snapshot=snapshot,
            config=config,
            compute_sms=compute_sms,
            device=device,
            progress=progress,
        )

    with phase(progress, "Attach SM103 8-SM persistent expert mover + TinyLFU predictor"):
        mover_layers = [
            (layer.experts.host_tier, layer.experts.hbm_mover_planes)
            for layer in weights.layers
            if not layer.experts.is_full_hbm
        ]
        mover = SM103ExpertMoverRuntime(
            mover_layers,
            storage=core_storage,
            kernel_cache=config.kernel_cache,
            worker_sm_count=parallax.worker_sm_count,
            queue_capacity=parallax.queue_capacity,
        )
        mover.attach_predictors(parallax.predictor_config())

    max_csf_row_bytes = max((layer.experts.csf_row_bytes for layer in weights.layers if not layer.experts.is_full_hbm), default=0)
    prefill_stager = (
        create_parallax_prefill_stager(
            config,
            num_experts=text.experts,
            hidden_size=text.hidden,
            intermediate_size=text.intermediate,
            max_csf_row_bytes=max_csf_row_bytes,
            device=device,
        )
        if max_csf_row_bytes > 0
        else None
    )

    hbm_tactics, full_hbm_tactics, cold_host_tactics, cold_staged_tactics = {}, {}, {}, {}
    if config.autotune_moe:
        with phase(progress, "Autotune SM103 Parallax SiTU MoE tactics"), core_storage.transient():
            hbm_tactics, full_hbm_tactics, cold_host_tactics, cold_staged_tactics = _autotune_parallax_moe_tactics(
                config, weights, scale_scratch, device=device, prefill_stager=prefill_stager, progress=progress
            )

    weights_bytes = weights.allocated_bytes
    shard = TensorParallelShard(0, 1)
    geometry = RankGeometry.of(text)
    draft = model.draft if config.drafting else None
    layout = continuation_layout(text, geometry, draft)
    p_bytes = sum(shape[0] for _, shape in page_specs(text, geometry, draft))
    snapshots = max(1, layout.snapshot_capacity(config.snapshot_budget_bytes))
    slots = request_capacity(config.max_active)
    blocks = config.context // PAGE_TOKENS
    tokens = max(config.prefill_chunk_size, config.decode_tokens)
    state_rows = slots + snapshots
    pages = -(-config.prefill_chunk_size // PAGE_TOKENS) + 2 * slots
    total_memory = torch.cuda.mem_get_info(device)[1]
    vocabulary = text.valid_vocabulary

    with phase(progress, "Allocate SM103 FP8 KV state & shared scratch"):
        max_rows = max(state_rows + 1, (16 << 30) // layout.row_bytes)
        max_pages = (
            pages
            if p_bytes == 0
            else max(pages, min(96 << 30, max(32 << 30, total_memory - weights_bytes)) // p_bytes)
        )
        pool = ContinuationPool.allocate(
            text, geometry, state_rows + 1, pages, device, storage=core_storage,
            maximum_pages=max_pages, maximum_rows=max_rows,
            backed_slots=1 + slots, draft=draft,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        width = max((w for _, w, _ in config.speculative_round_shapes), default=1)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + width), device=device)
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)

        identity_payload = {
            "text": model.text.__dict__ | {"local_layers": sorted(model.text.local_layers)},
            "headers": headers,
            "world_size": 1,
            "decoder_layers": num_layers,
            "hbm_active_slots": parallax.hbm_active_slots,
            "full_hbm_layers": list(parallax.full_hbm_layers),
            "mxfp8_attention": parallax.mxfp8_attention,
            "mxfp8_lm_head": parallax.mxfp8_lm_head,
            "host_embed_tokens": parallax.host_embed_tokens,
            "contract": "inkling2.parallax-sm103-fp8kv.v2",
        }
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True, default=str).encode()).hexdigest()

        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            tuning_replica=config.tuning_replica,
            device=device,
            checkpoint=identity,
            workload_schema="inkling2-parallax-sm103",
            numerical_policy="nvfp4-csf-checkpoint",
            coordinator=None,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
            autotune_effort=config.autotune_effort,
        )
        session.__enter__()
        register_benchmark_state(
            session, pool.reserved_backing, storage=pool.reserved_backing, restore=pool.clear_for_preparation
        )
        arena = ScratchArena(device)
        session.register_scratch(arena)

        router_dtype = (
            torch.float32
            if any(layer.router.dtype == torch.float32 for layer in weights.layers)
            else torch.bfloat16
        )
        shared_scratch = allocate_parallax_scratch(
            max_tokens=tokens,
            max_requests=slots,
            max_query_tokens=max(config.prefill_chunk_size, width),
            text=text,
            parallax=parallax,
            device=device,
            draft=draft,
            decode_tokens=config.decode_tokens,
            decode_width=width,
            compute_sms=compute_sms,
            router_dtype=router_dtype,
        )
        shared_moe_cold_stream = torch.cuda.Stream(device=device, priority=-1)
        vision_inputs = vision_prefill = vision_state = None
        patches: tuple[int, ...] = ()
        if config.vision and weights.vision is not None:
            patches = PATCH_CAPACITIES
            img_slots = image_capacity(slots, min(config.image_concurrency, slots))
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=IMAGE_TOKEN_ID,
                features=FEATURES,
                hidden=text.hidden,
                image_slots=img_slots,
            )
        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **({} if vision_inputs is None else vision_inputs.buffers()),
            **({} if vision_prefill is None else vision_prefill.buffers()),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask, sampling_grammar_enabled=requests.grammar_enabled,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        buffers[mover.control_buffer_name] = mover.control_region.device_view
        for name, tensor in pool.pages.items():
            buffers[f"cache.{name}"] = tensor

    forwards: dict[str, Any] = {}
    signatures: dict[str, GraphSignature] = {}
    prefills = prefill_capacities(config.prefill_chunk_size)
    batches = batch_capacities(config.max_active)
    terminal_caps = set(
        terminal_prefill_capacities(
            prefills,
            draft_window=model.draft.window if config.drafting else None,
        )
    )
    examples: dict = {}
    prefill_storage = Scratch.allocate(model, shard, config.prefill_chunk_size, 1, device)
    decode_storage = Scratch.allocate(model, shard, config.decode_tokens, config.decode_samples, device)

    decoder_extra = dict(
        scale_scratch=scale_scratch,
        kernel_cache=config.kernel_cache,
        queue_header=mover.queue_header,
        prefill_stager=prefill_stager,
        prefill_stage_mode=config.prefill_stage_mode,
        prefill_stage_min_cold=config.prefill_stage_min_cold,
        prefill_stage_min_tokens=config.prefill_stage_min_tokens,
        selective_stage_min_tokens=config.selective_stage_min_tokens,
        hbm_tactics=hbm_tactics,
        full_hbm_tactics=full_hbm_tactics,
        cold_host_tactics=cold_host_tactics,
        cold_staged_tactics=cold_staged_tactics,
        shared_scratch=shared_scratch,
        moe_cold_stream=shared_moe_cold_stream,
        compute_sms=compute_sms,
        vision_state=vision_state,
        examples=examples,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
    )
    speculation = None
    if config.drafting:
        speculation = Sm103SpeculativePreparation(
            weights, pool, requests, inputs, decode_storage,
            decoder=PreparedParallaxDecoder, completion=completion, frame=frame, sequence=sequence,
            session=session, workspace=arena, collectives=decoder_extra, draft_tokens=config.draft_tokens,
        )

    with phase(progress, "Construct SM103 Parallax graph catalog"):
        def add(name, forward, kind, rows, toks, fields, enabled=None, packed=0, draft_tokens=None, confidence_width=0):
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind, rows, toks, tuple(fields), speculation_enabled=enabled,
                packed_token_capacity=packed, draft_tokens=draft_tokens, confidence_width=confidence_width,
            )

        forward_inputs = (*inputs.buffers(), *SAMPLING_GRAMMAR_INPUTS)
        for enabled in serving_modes(config.drafting, config.mtp_only):
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            for mode, sizes in (("prefill", reversed(prefills)), ("decode", () if enabled else reversed(batches))):
                for cap in sizes:
                    rows = 1 if mode == "prefill" else cap
                    kinds = (
                        ("terminal_prefill", "prefill")
                        if (mode == "prefill" and cap in terminal_caps)
                        else (mode,)
                    )
                    for kind in kinds:
                        is_non_terminal = kind == "prefill" and cap in terminal_caps
                        name = f"{kind}{cap}" + (suffix if mode == "prefill" else "")
                        m = Metadata.allocate(cap, rows, blocks, device, max_query_tokens=cap if mode == "prefill" else 1)
                        storage = prefill_storage if mode == "prefill" else decode_storage
                        decoder = PreparedParallaxDecoder(
                            mode_weights, None, storage.rows(cap, rows), m, pool,
                            mode=mode, session=session, workspace=arena, name=name,
                            skip_head=is_non_terminal, **decoder_extra,
                        )
                        batch = PreparedBatch(
                            inputs,
                            requests,
                            m,
                            mode=mode,
                            shard=shard,
                            pool=pool,
                            page_tokens=PAGE_TOKENS,
                            validate_prefill=(
                                vision_state.validate_prefill
                                if mode == "prefill" and vision_state is not None
                                else None
                            ),
                        )
                        ctx_factory = (
                            (
                                partial(speculation.forwards.context, global_only=True)
                                if is_non_terminal
                                else speculation.forwards.context
                            )
                            if enabled
                            else None
                        )
                        forward = PreparedGeneration(
                            decoder, batch, completion, frame, sequence, runtime=None, coordinator=None,
                            session=session, name=name + ".generation", workspace=arena,
                            context_factory=ctx_factory,
                            sample=not is_non_terminal,
                            absorb_context=enabled,
                        )
                        fields = (
                            *forward_inputs,
                            *(vision_prefill.buffers() if mode == "prefill" and vision_prefill is not None else ()),
                        )
                        add(name, forward, kind, rows, cap if mode == "prefill" else 1, fields, enabled)

        proposal_confidence = None
        if speculation is not None:
            use_gpu_packed = (
                config.speculative_fixed_width is None
                and config.benchmark_selection is None
                and config.draft_tokens > 0
            )
            if use_gpu_packed:
                from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound

                proposal_confidence = core_storage.host_allocate(
                    "proposal_confidence", (2, slots, config.draft_tokens), torch.float32
                )
                buffers["proposal_confidence"] = proposal_confidence.device_view
                prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)
                buffers["speculative_prefix_limits"] = prefix_limits
                packed_inputs = tuple(f for f in forward_inputs if f != "query_lengths") + (
                    "speculative_prefix_limits",
                )
                proposals: dict[tuple[int, int], PreparedParallelDraftRound] = {}
                for batch, w, drafts, packed in sorted(
                    config.packed_speculative_round_shapes, key=lambda x: (x[3], x[0], x[2]), reverse=True
                ):
                    if drafts == 0:
                        name = f"speculative{batch}x1"
                        forward = PreparedParallelDraftRound(
                            speculation, batch, 1, name, target_token_capacity=packed
                        )
                        forward.prepare()
                        add(name, forward, "speculative", batch, 1, forward_inputs, True, packed, draft_tokens=0)
                        continue
                    prop_key = (batch, drafts)
                    if prop_key not in proposals:
                        prop_name = f"proposal{batch}x{drafts + 1}"
                        source = PreparedParallelDraftRound(
                            speculation, batch, drafts + 1, prop_name, proposal_only=True
                        )
                        source.prepare()
                        proposals[prop_key] = source
                    target_name = f"verification{batch}x{w}-tokens{packed}"
                    target = PreparedParallelDraftRound(
                        speculation, batch, w, target_name, generate_proposals=False, target_token_capacity=packed
                    )
                    target.prepare()
                    name = f"packed-speculative{batch}x{w}-drafts{drafts}-tokens{packed}"
                    forward = PreparedPackedSpeculativeRound(
                        proposals[prop_key], target, prefix_limits, proposal_confidence.device_view, name=name
                    )
                    add(
                        name, forward, "speculative", batch, w, packed_inputs, True, packed,
                        draft_tokens=drafts, confidence_width=drafts,
                    )
            else:
                for batch, w, packed in sorted(
                    config.speculative_round_shapes, key=lambda x: (x[2], x[0]), reverse=True
                ):
                    name = f"speculative{batch}x{w}-tokens{packed}"
                    forward = PreparedParallelDraftRound(speculation, batch, w, name, target_token_capacity=packed)
                    forward.prepare()
                    add(name, forward, "speculative", batch, w, forward_inputs, True, packed)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in serving_modes(config.drafting, config.mtp_only):
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            for cap in reversed(batches):
                name = f"resume{cap}" + suffix
                forward = InklingSm103Resume(
                    weights, requests, pool, inputs, completion, frame, sequence, rows=cap,
                    runtime=None, vocabulary_runtime=None, coordinator=None,
                    session=session, name=name, workspace=arena,
                )
                add(name, forward, "resume", cap, 1, (*row_inputs, *SAMPLING_GRAMMAR_INPUTS), enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{cap}" + suffix
                    forward = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=None, coordinator=None, session=session, name=name, capacity=cap,
                        admission_buffers=admission, draft_state=enabled, page_tokens=PAGE_TOKENS,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, cap, 1, (*fields, "page_tables", *commands.buffers()), enabled)

        for cap in reversed(patches):
            name = f"vision{cap}"
            encoder = PreparedSm103Vision(cap, weights.vision, device=device)
            forward = PreparedSm103VisionGeneration(
                encoder, vision_inputs, vision_state, completion, frame, sequence
            )
            add(name, forward, "vision", 1, cap, (*vision_inputs.buffers(), "vision_feature_slot"))

    if speculation is not None:
        speculation.release_examples()
    examples.clear()
    prefill_storage = decode_storage = None
    gc.collect()
    torch.cuda.empty_cache()

    with phase(progress, "Prepare and tune SM103 kernels") as stage, core_storage.transient():
        free_b, total_b = torch.cuda.mem_get_info(device)
        if progress is not None:
            progress(f"GB300 free before session.tune: {free_b / (1 << 30):.2f} / {total_b / (1 << 30):.2f} GiB")
        tuning = session.tune(show_progress=progress is not None, console=stage.console)

    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id
    arena.release_preparation()

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=None,
        coordinator=None,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=pool.clear_for_preparation,
        warmup_storage=core_storage,
        compile_kinds=(),
    )
    persistent_workers = (
        mover.capture_worker_graph(
            name="sm103_expert_mover",
            retain_graphs=config.retain_graphs,
            stream=stream,
        ),
    )

    session.freeze()
    pool.clear_for_preparation()
    sequence.zero_()
    frame.zero_()
    if prefill_stager is not None:
        prefill_stager.reset_state()
    mover.reset_runtime_state()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()

    has_vision = vision_state is not None
    server_config = dict(
        identity=identity,
        model_id="Inkling-2-Small-NVFP4-CSF",
        max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=prepare_frontend(snapshot, vision=has_vision),
        assets=runtime_assets(snapshot),
        sampling_defaults=SAMPLING_DEFAULTS.as_dict(),
        model_contract=prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=vocabulary,
            image_slots=vision_state.arena.shape[0] if has_vision else 0,
            vision=has_vision,
            drafting=config.drafting,
        ),
    )
    if config.drafting:
        server_config.update(
            speculative_widths=tuple(sorted({w for _, w, _ in config.speculative_round_shapes})),
            speculative_token_capacity=config.decode_tokens,
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0,
        world_size=1,
        device=config.devices[0],
        decoder_layers=len(weights.layers),
        weights_bytes=weights_bytes,
        mapped_host_bytes=sum(r.extent for r in core_storage.host_regions if not r.closed),
        offloaded_bytes=sum(r.extent for r in core_storage.host_regions if not r.closed),
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages,
        page_bytes=p_bytes,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * p_bytes,
        kv_dtype="float8_e4m3fn",
        operator_scratch_bytes=arena.nbytes,
        graph_buffer_bytes=0,
        private_buffer_bytes=0,
        graphs=len(graphs),
        prefill_capacities=prefills,
        free_device_bytes=free,
        total_device_bytes=total,
        allocated_tensor_bytes=torch.cuda.memory_allocated(device),
        reserved_tensor_bytes=torch.cuda.memory_reserved(device),
        headroom_bytes=config.headroom_bytes,
        worker_sm_count=worker_sms,
        compute_sm_count=compute_sms,
        hbm_active_slots=parallax.hbm_active_slots,
        spare_slots=parallax.spare_slots,
        prefill_stage_mode=config.prefill_stage_mode,
        tuning=tuning,
        compiled_decoder=False,
    )
    components = (
        "embedding",
        "embedding_norm",
        "final_norm",
        "output_query",
        "unembedding",
        "draft",
        *(("vision",) if weights.vision is not None else ()),
    )
    rebuild_weights = declare_weights(weights, components=components)
    prepared = PreparedModel(
        rebuild_weights=rebuild_weights,
        device=config.devices[0],
        graphs=graphs,
        buffers=buffers,
        signatures={name: signatures[name] for name in graphs},
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        completion_token_capacity=config.completion_token_capacity,
        session=session,
        server_config=server_config,
        memory_report=memory,
        forwards={name: compiled.get(name, forwards[name]) for name in graphs},
        export_zero_ranges=completion.zero_ranges(),
        persistent_workers=persistent_workers,
        resources=(
            weights, mover, scale_scratch, prefill_stager, shared_moe_cold_stream,
            pool, requests, inputs, admission, commands, completion,
            forwards, arena, session, compiled, stream, graph_pool, speculation,
            vision_state, shared_scratch, proposal_confidence,
        ),
        close_resources=(),
    )
    if proposal_confidence is not None:
        prepared.proposal_confidence = proposal_confidence.host_view
    wired = attach_worker_metrics_to_export_manifest(
        prepared,
        core_storage,
        control_buffer_name=mover.control_buffer_name,
        metrics_offset=SM103ExpertMoverRuntime.METRICS_OFFSET,
        metrics_count=SM103ExpertMoverRuntime.METRICS_COUNT,
    )
    if wired is not None and progress is not None:
        alloc_name, off = wired
        progress(f"PersistentWorker metrics attached: {alloc_name}+{off} ({SM103ExpertMoverRuntime.METRICS_COUNT} x u64)")
    return prepared
