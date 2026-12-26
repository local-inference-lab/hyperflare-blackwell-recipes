# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoint, parameters, serving range, and memory costs of the Qwen 3.8 recipe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from hashlib import file_digest
import json
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
    SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    MixedPrefillParameters,
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    mxfp8_packed_bytes,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .checkpoint_schema import ARCHITECTURE, MODEL_ID, PLE_PREFIX, REVISION, TEXT_GEOMETRY
from .draft_config import draft_spec
from .geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY, geometry_for_config

# Twelve target sparse-attention layers each store one page; learned drafts add the draft layer's.
_TARGET_PAGE_LAYERS = 12
# Rough estimates of what a rank holds beyond stored weights, state rows, and
# pages: prepared weight layouts, replicated tensors, operator scratch, graphs, and
# the CUDA context. They serve every speculation setting.
# Conservative 40% estimate of NVFP4 routed-expert block-scale bytes saved by CSF; loading measures actual CSF size.
_CSF_ESTIMATED_SCALE_SAVING_NUM = 2
_CSF_ESTIMATED_SCALE_SAVING_DEN = 5

_GRAPH_BYTES = {1: 7168 << 20, 2: 8000 << 20, 4: 8576 << 20}
# TP1 reserve reflects measured SM120 Qwen4-35B capture pool (~710 MiB); TP2/TP4 retain conservative defaults.
_GRAPH_BYTES_QWEN4_35B = {1: 2560 << 20, 2: 5632 << 20, 4: 6144 << 20}
_MOE_DECODE_A16_INTERMEDIATE_WIDTH = 640
# Fixed VisionInputs upload buffers (16,384 patches), per-slot 16,384-vector BF16 feature arenas,
# and replicated model.visual.* tower weights per rank.
_VISION_INPUT_BYTES = 101_711_900
_VISION_FEATURES = 16_384
_VISION_TOWER_BYTES_QWEN38 = 326_652_352
_VISION_TOWER_BYTES_QWEN4_35B = 325_324_224


def _costs(state_row_bytes, page_layer_bytes, graph_bytes, *, speculating, target_layers=_TARGET_PAGE_LAYERS,
           vision_width=QWEN38_GEOMETRY.vision_out_hidden_size,
           vision_tower_bytes=_VISION_TOWER_BYTES_QWEN38, world_size=1):
    layers = target_layers + int(speculating)
    slot_bytes = _VISION_FEATURES * vision_width * 2
    base_graph_bytes = graph_bytes - (_VISION_INPUT_BYTES + 4 * slot_bytes)
    # Checkpoint.device_bytes // world_size covers one shard of model.visual.*;
    # add the replicated remainder here so TP>1 vision plans budget the full per-rank vision tower.
    replicated_tower_remainder = vision_tower_bytes - (vision_tower_bytes // world_size)
    return RankCosts(
        state_row_bytes,
        layers * page_layer_bytes,
        base_graph_bytes,
        vision_bytes=_VISION_INPUT_BYTES + replicated_tower_remainder,
        vision_slot_bytes=slot_bytes,
    )


def tether_nvfp4_head(method, quantization):
    return method == "tether" and quantization == "nvfp4"


def _geometry_for_context(context: ParameterContext):
    if ((context.checkpoint is not None and context.checkpoint.architecture == QWEN4_35B_GEOMETRY.architecture)
            or (context.recipe is not None and context.recipe.name == QWEN4_35B_GEOMETRY.name)):
        return QWEN4_35B_GEOMETRY
    return QWEN38_GEOMETRY


def _target_head_mxfp8_savings(geometry) -> int:
    bf16_bytes = geometry.vocab_size * geometry.hidden_size * 2
    return bf16_bytes - mxfp8_packed_bytes(geometry.vocab_size, geometry.hidden_size)


def _nvfp4_draft_head_bytes(geometry, world_size: int) -> int:
    """Per-rank persistent NVFP4 draft head bytes (4-bit values, 128-padded swizzled E4M3 scales, FP32 gain)."""
    local_rows = geometry.vocab_size // world_size
    padded_rows = (local_rows + 127) // 128 * 128
    return local_rows * (geometry.hidden_size // 2) + padded_rows * (geometry.hidden_size // 16) + 4


@dataclass(frozen=True)
class Qwen38Checkpoint(Checkpoint):
    """Qwen3.8 checkpoint carrying the checkpoint configuration's validated rotary parameters."""

    rope_parameters: Mapping[str, object] | None = None
    bf16_mtp_experts: bool = False
    mixed_routed_expert_formats: bool = False
    mxfp8_lm_head: bool = False
    fp8_ple: bool = False


@dataclass(frozen=True)
class _RectangularOffloadSpeculation(SpeculationParameters):
    @property
    def widths(self) -> tuple[int, ...]:
        # The rectangular Qwen catalog retains every prefix width that fits the token cap.
        return tuple(range(1, self.draft_tokens + 2))


@dataclass(frozen=True)
class _QwenOffloadParameters(TieredMoeOffloadParameters):
    def adjust_resolved(self, root, context):
        resolved = super().adjust_resolved(root, context)
        spec = resolved.speculation
        if (not self.enabled or (context.command == "export" and not self.offload_only)
                or spec is None or not spec.packed_verification or not spec.draft_tokens
                or spec.graph_budget is not None
                or not 1 <= resolved.max_concurrency <= resolved.max_concurrency_limit):
            return resolved
        # Planning fills an omitted packed budget from the resident declaration. Pass the
        # selected deployment catalog instead, including the canonical budget at larger batches.
        if resolved.packed_verification:
            spec = replace(spec, graph_budget=spec.effective_graph_budget(resolved.max_concurrency))
        else:
            spec = _RectangularOffloadSpeculation(**({f.name: getattr(spec, f.name) for f in fields(spec) if f.init} | {"packed_verification": False}))
        return replace(resolved, speculation=spec)


@dataclass(frozen=True)
class Qwen38Parameters(RecipeParameters):
    """Preparation parameters for Qwen3.8 Flash Next."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        requires_speculation=True,
        default_scope="draft",
        supported_scopes=("all", "draft"),
        inherit_draft_body_scopes=("all", "draft"),
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("mxfp8", "nvfp4"),
    )
    tiered_moe_offload: TieredMoeOffloadParameters = _QwenOffloadParameters(
        offloaded_expert_bytes=67_947_724_800,
        default_predictor_model="qwen38",
    )
    force_moe_decode_a16: bool = param(
        False,
        flag="--force-moe-decode-a16",
        group="advanced options",
        boolean_optional=True,
        scope=ParameterScope.DEPLOYMENT,
        help="use W4A16 target routed experts for decode and verification, with calibrated A4 prefill;"
             " requires SM120/121 and separate prefill graphs",
        status_label=lambda v: "MoE decode A16 / prefill A4" if v else None,
    )
    moe_prefill_activation: str | None = param(
        None,
        flag="--moe-prefill-activation",
        choices=("a4", "a4-2term", "a16"),
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="a4 when --force-moe-decode-a16",
        help="routed-expert activation precision during prefill when --force-moe-decode-a16 is enabled"
             " (a4 = single-term NVFP4, a4-2term = two-term residual NVFP4, a16 = BF16 W4A16)",
        status_label=lambda v: f"MoE prefill {v}" if v else None,
    )
    force_dense_a16: bool = param(
        False,
        flag="--force-dense-a16",
        group="advanced options",
        boolean_optional=True,
        scope=ParameterScope.DEPLOYMENT,
        help="keep BF16 activations (W8A16) for dense MXFP8 attention, shared-expert, and target head"
             " projections across all row counts; requires SM120/121",
        status_label=lambda v: "dense MXFP8 A16" if v else None,
    )
    shard_hyperconnections: bool = param(
        False,
        flag="--shard-hyperconnections",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="replicated",
        help="shard hyperconnection bottlenecks across TP ranks with BF16 gate-logit reduction",
        status_label=lambda v: "BF16 sharded hyperconnections" if v else None,
    )
    mtp_expert_quantization: str | None = param(
        None,
        flag="--mtp-expert-quantization",
        choices=("nvfp4",),
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        manifest_key="mtp_expert_quantization",
        requires_speculation=True,
        default_label="checkpoint precision",
        help="quantize fused BF16 MTP routed experts online to NVFP4 W4A16",
        status_label=lambda v: f"MTP experts {v.upper()}" if v else None,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a safetensors steering sidecar (v1 rank 2 or v2 rank 1..3); v2 accepts scalar or vector"
             " strength in [0, 2] and optional post_o_proj read_basis, not pre_o_proj; scaled per request by"
             " core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    target_head_quantization: str | None = param(
        None,
        flag="--target-head-quantization",
        group="advanced options",
        choices=("mxfp8",),
        manifest_key="target_head_quantization",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="checkpoint precision",
        help="store the target vocabulary head as MXFP8 while loading instead of BF16",
        status_label=lambda v: f"target head {v.upper()}" if v else None,
    )

    @property
    def packed_verification(self) -> bool:
        spec = self.speculation
        return bool(spec and spec.packed_verification and not (
            self.tiered_moe_offload.enabled and self.max_concurrency <= 4 and spec.graph_budget is None
        ))

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        spec = self.speculation
        if spec is None:
            return ()
        from ignition.components.capacity import parallel_speculative_shapes, speculative_shapes

        slots = self.max_concurrency
        capacity = spec.effective_token_capacity(slots)
        if self.packed_verification:
            return parallel_speculative_shapes(
                slots, spec.widths, capacity, spec.effective_graph_budget(slots), fixed_width=spec.fixed_width,
            )
        return tuple((b, w, b * w) for b, w in speculative_shapes(slots, spec.widths, capacity))

    @property
    def separate_token_capacity(self) -> int:
        """Largest standalone prefill, decode or verification graph, excluding mixed graphs."""
        if self.speculation is None:
            from ignition.components.capacity import request_capacity

            return max(self.prefill_chunk, request_capacity(self.max_concurrency))
        return max(self.prefill_chunk, max(p for _, _, p in self.speculative_round_shapes))

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        geometry = _geometry_for_context(context)
        if (context.checkpoint is not None and context.checkpoint.context is not None
                and context.checkpoint.context > geometry.max_position_embeddings
                and any(gpu.capability == (10, 3) for gpu in context.gpus)):
            raise UsageError("a rope-scaled context is not measured on SM103")
        draft_limit = draft_spec(geometry).expected.get("max_position_embeddings")
        if (self.speculation is not None and self.speculation.method == "dflash2"
                and draft_limit is not None
                and context.checkpoint is not None and context.checkpoint.context is not None
                and context.checkpoint.context > draft_limit):
            raise UsageError(
                f"context {context.checkpoint.context:,} exceeds DFlash2 draft "
                f"max_position_embeddings {draft_limit:,}"
            )
        if self.expert_scale_compression.encoding is not None:
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--expert-scale-compression requires SM120/121 GPUs")
        if (
            self.tiered_moe_offload.uses_shared_extents
            and isinstance(context.checkpoint, Qwen38Checkpoint)
            and context.checkpoint.mixed_routed_expert_formats
        ):
            raise UsageError(
                "--enable-offload / --offload-only requires uniform routed-expert quantization across decoder layers"
            )
        if self.force_moe_decode_a16:
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--force-moe-decode-a16 requires SM120/121 packed NVFP4 experts")
            if context.world_size is not None and (geometry.moe_intermediate_size // context.world_size) % 64:
                raise UsageError(
                    "--force-moe-decode-a16 requires rank-local expert intermediate width divisible by 64"
                )
            if self.mixed_prefill is not None and self.mixed_prefill.enabled:
                raise UsageError(
                    "--force-moe-decode-a16 cannot accompany --mixed-prefill: combined rows share one expert precision"
                )
        if self.moe_prefill_activation is not None and not self.force_moe_decode_a16:
            raise UsageError("--moe-prefill-activation requires --force-moe-decode-a16")
        if self.force_dense_a16:
            if self.native_dense_activations.enabled:
                raise UsageError("--force-dense-a16 cannot accompany --native-dense-activations")
            if any(gpu.capability not in ((12, 0), (12, 1)) for gpu in context.gpus):
                raise UsageError("--force-dense-a16 requires SM120/121 GPUs")
        if self.shard_hyperconnections and context.world_size is not None and context.world_size < 2:
            raise UsageError("--shard-hyperconnections requires tensor parallelism")
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            if self.shard_hyperconnections:
                raise UsageError("--steering-sidecar cannot accompany --shard-hyperconnections")
        if (
            self.online_mxfp8.enabled
            or self.draft_quantization.draft_head_quantization is not None
        ) and (self.speculation is None or self.speculation.method not in ("dflash2", "tether")):
            raise UsageError("Flash Next online MXFP8 and draft head conversion require --speculative-method dflash2 or tether")
        if (
            self.draft_quantization.draft_head_quantization == "mxfp8"
            and isinstance(context.checkpoint, Qwen38Checkpoint)
            and context.checkpoint.mxfp8_lm_head
        ):
            raise UsageError(
                "--draft-head-quantization mxfp8 requires BF16 checkpoint vocabulary weights; "
                "this checkpoint's lm_head is already MXFP8"
            )
        if (
            self.target_head_quantization is not None
            and isinstance(context.checkpoint, Qwen38Checkpoint)
            and context.checkpoint.mxfp8_lm_head
        ):
            raise UsageError(
                "--target-head-quantization requires BF16 checkpoint vocabulary weights; "
                "this checkpoint's lm_head is already MXFP8"
            )
        if self.mtp_expert_quantization is not None and (
            self.speculation is None or (self.speculation.method or "mtp") != "mtp"
        ):
            raise UsageError("--mtp-expert-quantization requires --speculative-method mtp")

    def manifest_parameters(self, context: ParameterContext):
        entries = super().manifest_parameters(context)
        if self.steering_sidecar is not None:
            # Weight reuse compares target parameters independently of the forward cache.
            path = Path(self.steering_sidecar).expanduser()
            try:
                with path.open("rb") as sidecar:
                    digest = file_digest(sidecar, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --steering-sidecar file {path}: {exc}") from exc
            entries.append(("qwen38.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        return entries

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        checkpoint = context.checkpoint
        g = _geometry_for_context(context)
        if context.world_size is not None and context.world_size > 1:
            # The base estimate shards all weights, but each decoder loads the full BF16 token embedding.
            embedding_bytes = g.vocab_size * g.hidden_size * 2
            shard_bytes = embedding_bytes // context.world_size
            weights_bytes += embedding_bytes - shard_bytes
            if self.speculation is not None and self.speculation.method in ("dflash2", "tether"):
                # Parallel draft methods retain a contiguous copy of this rank's columns even with zero draft tokens.
                weights_bytes += shard_bytes
        if (
            self.expert_scale_compression.encoding is not None
            and self.tiered_moe_offload.enabled
            and (self.tiered_moe_offload.offload_only or getattr(context, "command", None) != "export")
            and context.world_size
        ):
            # Resident CSF scales stay in VRAM while only 2-tensor FP4 payloads offload.
            weights_bytes += g.routed_expert_scale_bytes // context.world_size
        if (
            self.mtp_expert_quantization == "nvfp4"
            and isinstance(checkpoint, Qwen38Checkpoint)
            and checkpoint.bf16_mtp_experts
            and context.world_size
        ):
            bf16_bytes = g.num_experts * 3 * g.hidden_size * g.moe_intermediate_size * 2
            nvfp4_bytes = g.num_experts * 3 * g.hidden_size * g.moe_intermediate_size * 9 // 16
            weights_bytes = max(1, weights_bytes - (bf16_bytes - nvfp4_bytes) // context.world_size)
        if g.num_experts % 16 == 0:
            # Permanent 15-row BF16 router_and_gate alignment pad per layer and rank
            # (3,686,400 B for Qwen3.8; 2,457,600 B for Qwen4-35B), always loaded
            # independently of --online-mxfp8.
            weights_bytes += g.num_hidden_layers * 15 * g.hidden_size * 2
        if (
            self.draft_quantization.draft_head_quantization == "nvfp4"
            and self.speculation is not None
            and self.speculation.method in ("dflash2", "tether")
            and self.speculation.draft_tokens > 0
            and context.world_size
        ):
            weights_bytes += _nvfp4_draft_head_bytes(g, context.world_size)
        if (
            (
                self.target_head_quantization == "mxfp8"
                or (self.online_mxfp8.enabled and self.online_mxfp8.effective_scope == "all")
            )
            and not (isinstance(checkpoint, Qwen38Checkpoint) and checkpoint.mxfp8_lm_head)
            and context.world_size
        ):
            # BF16 -> MXFP8 savings (2 B -> 17/16 B, saving 15/16 B/elem) on sharded lm_head.
            # Under --online-mxfp8 --online-mxfp8-scope all, projections that may already be
            # pre-quantized in checkpoints (in_proj_ba, indexer.index_qk_proj, shared_expert)
            # are not subtracted here so pre-quantized checkpoints are never underestimated.
            weights_bytes = max(1, weights_bytes - _target_head_mxfp8_savings(g) // context.world_size)
        if (
            context.world_size
            and self.vision is not None
            and self.vision.effective_image_concurrency(self.max_concurrency) == 0
        ):
            vision_tower = (
                _VISION_TOWER_BYTES_QWEN4_35B
                if g is QWEN4_35B_GEOMETRY
                else _VISION_TOWER_BYTES_QWEN38
            )
            weights_bytes = max(1, weights_bytes - vision_tower // context.world_size)
        return weights_bytes

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        if (
            _geometry_for_context(context) is QWEN4_35B_GEOMETRY
            and context.world_size == 1
            and context.gpus
            and min(gpu.total_bytes for gpu in context.gpus) <= (36 << 30)
        ):
            headroom_bytes = min(headroom_bytes, 384 << 20)
        return super().adjust_headroom_bytes(headroom_bytes, context)

    def to_dict(self, context: ParameterContext | None = None) -> dict:
        result = super().to_dict(context)
        checkpoint = None if context is None else context.checkpoint
        if isinstance(checkpoint, Qwen38Checkpoint) and checkpoint.rope_parameters is not None:
            result["rope_parameters"] = dict(checkpoint.rope_parameters)
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False, core_storage=None,
            ranks=None):
    """Prepare the plan's catalog and speculation settings on process-local GPUs 0 through N-1.

    With `ranks`, rank zero's multi-host rendezvous, each rank uses its own host's GPU 0.
    Preparation backs a bounded KV working set; Helios sizes the serving cache.
    """
    from .bootstrap import PreparationConfig, prepare_model, prepare_rank

    geometry = (
        QWEN4_35B_GEOMETRY
        if plan.checkpoint.architecture == QWEN4_35B_GEOMETRY.architecture
        else QWEN38_GEOMETRY
    )
    speculation = plan.speculation
    draft_snapshot = None
    if speculation is not None and speculation.method == "dflash2":
        from huggingface_hub import snapshot_download
        spec = draft_spec(geometry)
        draft_repo, draft_rev = spec.repository, spec.revision
        draft_snapshot = Path(snapshot_download(
            draft_repo, revision=draft_rev, cache_dir=plan.hub_cache,
            allow_patterns=("config.json", "model.safetensors"),
        ))
    elif speculation is not None and speculation.method == "tether":
        draft_snapshot = Path(plan.parameters.draft_checkpoint).expanduser().resolve(strict=True)
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        resolved_offload = TieredMoeAttachment.resolve_parameters(
            plan.parameters.tiered_moe_offload,
            model_tag=geometry.name,
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        draft_snapshot=draft_snapshot,
        geometry=geometry,
    )
    if plan.world_size == 1:
        storage = {} if core_storage is None else {"core_storage": core_storage}
        return prepare_model(snapshot, config, progress=progress, compile_decoder=compile_forwards,
                             **storage)
    from ignition.preparation.rank_group import prepare_group

    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def _csf_estimated_scale_saving(geometry) -> int:
    return (
        geometry.routed_expert_scale_bytes
        * _CSF_ESTIMATED_SCALE_SAVING_NUM
        // _CSF_ESTIMATED_SCALE_SAVING_DEN
    )


def _csf_estimated_device_bytes(device_bytes: int, geometry) -> int:
    return max(1, device_bytes - _csf_estimated_scale_saving(geometry))


def inspect_replacement(metadata, replacement):
    """Serve the context and true device weight footprint of a replacement Qwen checkpoint."""
    from .checkpoint import (
        CheckpointError,
        is_compressed_tensors_quantization,
        qwen38_quantized_layers,
        serving_context,
    )

    raw = json.loads((metadata / "config.json").read_text())
    text = raw.get("text_config")
    if not isinstance(text, dict) or "rope_parameters" not in text:
        return None  # Preparation validates the whole configuration.
    geometry = geometry_for_config(raw) if "architectures" in raw or "model_type" in raw else QWEN38_GEOMETRY
    try:
        context = serving_context(text, geometry=geometry)
    except CheckpointError as error:
        raise UsageError(str(error)) from error
    original = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    values = dict(original)
    if context != geometry.max_position_embeddings:
        values["context"] = context
    # Host-RAM FP8 PLE tables inflate total checkpoint file size without consuming GPU VRAM,
    # and non-CSF NVFP4 checkpoints need no scale expansion buffer.
    has_qcfg = isinstance(raw.get("quantization_config"), dict)
    qcfg = raw.get("quantization_config") or {}
    is_compressed = is_compressed_tensors_quantization(raw)
    if is_compressed:
        try:
            qlayers = qwen38_quantized_layers(raw, geometry)
        except ValueError as error:
            raise UsageError(str(error)) from error
    else:
        qlayers = qcfg.get("quantized_layers") or {}
    ple_fp8 = qlayers.get(f"{PLE_PREFIX}.ngram_embedding", {}).get("quant_algo") == "FP8"
    layer_experts = tuple(
        qlayers.get(f"model.language_model.layers.{layer}.mlp.experts") or {}
        for layer in range(geometry.num_hidden_layers)
    )
    all_nvfp4 = all(entry.get("quant_algo") in ("NVFP4", "W4A16_NVFP4") for entry in layer_experts)
    is_csf = all(
        entry.get("quant_algo") in ("NVFP4", "W4A16_NVFP4")
        and entry.get("weight_scale_encoding") in ("csf", "csf_32x2_v1")
        for entry in layer_experts
    )
    all_plain_nvfp4 = all_nvfp4 and all(
        entry.get("weight_scale_encoding") not in ("csf", "csf_32x2_v1")
        for entry in layer_experts
    )
    mixed_routed_expert_formats = len({
        (entry.get("quant_algo"), entry.get("weight_scale_encoding") in ("csf", "csf_32x2_v1"))
        for entry in layer_experts
        if entry
    }) > 1
    bf16_mtp_experts = (
        (geometry is QWEN4_35B_GEOMETRY or is_compressed)
        and bool(qlayers)
        and "mtp.layers.0.mlp.experts" not in qlayers
    )
    lm_head_entry = qlayers.get("lm_head")
    mxfp8_lm_head = isinstance(lm_head_entry, Mapping) and lm_head_entry.get("quant_algo") == "MXFP8"
    if has_qcfg or geometry is QWEN4_35B_GEOMETRY:
        if ple_fp8 or not is_csf or mxfp8_lm_head or geometry is QWEN4_35B_GEOMETRY:
            ple_bytes = geometry.ple_fp8_bytes if ple_fp8 else geometry.ple_table_bytes
            values["device_bytes"] = max(1, replacement.stored_bytes - ple_bytes)
        if mxfp8_lm_head:
            # MXFP8 linear weights retain a second MMA-swizzled UE8M0 scale plane in VRAM.
            values["device_bytes"] += geometry.vocab_size * (geometry.hidden_size // 32)
        if is_csf:
            if values["expansion_bytes"] == 0:
                values["expansion_bytes"] = _csf_estimated_scale_saving(geometry)
            values["scale_compressed_device_bytes"] = MappingProxyType({
                "csf": max(1, values["device_bytes"] - values["expansion_bytes"]),
            })
        else:
            values["expansion_bytes"] = 0
            if all_plain_nvfp4:
                values["scale_compressed_device_bytes"] = MappingProxyType({
                    "csf": _csf_estimated_device_bytes(values["device_bytes"], geometry),
                })
            else:
                values["scale_compressed_device_bytes"] = MappingProxyType({})
    if (
        values == original
        and not bf16_mtp_experts
        and not mixed_routed_expert_formats
        and not mxfp8_lm_head
        and not ple_fp8
    ):
        return None
    return Qwen38Checkpoint(
        **values,
        rope_parameters=MappingProxyType(dict(text["rope_parameters"])),
        bf16_mtp_experts=bf16_mtp_experts,
        mixed_routed_expert_formats=mixed_routed_expert_formats,
        mxfp8_lm_head=mxfp8_lm_head,
        fp8_ple=ple_fp8,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="qwen38",
    served_model_name="Qwen3.8-Flash-Next",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    # Thinking defaults; bounds span thinking/instruct presets: https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20,
        ranges={"temperature": SamplingRange(.7, 1.), "top_p": SamplingRange(.8, .95),
                "presence_penalty": SamplingRange(0., 2.)},
    ),
    checkpoints=(
        Checkpoint(
            alias="qwen3.8-flash", repository=MODEL_ID, revision=REVISION, architecture=ARCHITECTURE,
            stored_bytes=102_329_644_144,
            # Decoder, vision, and draft tensors; PLE rows are delivered through compact inputs.
            device_bytes=73_529_505_900,
            # The MTP module's tensors.
            draft_bytes=1_596_720_640,
            # Routed-expert block scales expand at load from 4,156,604,564 CSF bytes to
            # 48 layers x 512 experts x 307,200 bytes.
            expansion_bytes=3_393_142_636,
            # Keeping CSF scales compressed avoids the load-time scale expansion.
            scale_compressed_device_bytes={"csf": 73_529_505_900 - 3_393_142_636},
        ),
    ),
    context=262144,
    page_tokens=64,
    parameters=Qwen38Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
            method="mtp",
            supported_methods=("mtp", "dflash2"),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    ),
    verification_rows=0,
    ranks=MappingProxyType({
        1: _costs(122_014_720, 69_632, _GRAPH_BYTES[1], speculating=True, world_size=1),
        2: _costs(61_246_464, 36_864, _GRAPH_BYTES[2], speculating=True, world_size=2),
        4: _costs(31_091_712, 36_864, _GRAPH_BYTES[4], speculating=True, world_size=4),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(116_505_344, 69_632, _GRAPH_BYTES[1], speculating=False, world_size=1),
        2: _costs(58_383_104, 36_864, _GRAPH_BYTES[2], speculating=False, world_size=2),
        4: _costs(29_518_592, 36_864, _GRAPH_BYTES[4], speculating=False, world_size=4),
    }),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(MappingProxyType({
            1: _costs(142_821_120, 69_632, _GRAPH_BYTES[1] + (1 << 30), speculating=False, world_size=1),
            2: _costs(71_632_640, 36_864, _GRAPH_BYTES[2] + (1 << 30), speculating=False, world_size=2),
            4: _costs(36_235_008, 36_864, _GRAPH_BYTES[4] + (1 << 30), speculating=False, world_size=4),
        }), draft_bytes=draft_spec(QWEN38_GEOMETRY).weight_bytes, label="DFlash2", mixed_prefill=False),
    }),
    max_images=4,
    image_bytes=32 << 20,
)


@dataclass(frozen=True)
class Qwen4Parameters(Qwen38Parameters):
    """Tether reads full, unsharded target KV and recurrent state on Qwen4."""

    draft_checkpoint: str | None = param(
        None, flag="--draft-checkpoint", metavar="PATH", value_type=str,
        group="advanced options", scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True, help="local Qwen4 Tether checkpoint directory (set proposal count with --mtp-draft-tokens)",
    )
    draft_projection_quantization: str | None = param(
        None, flag="--draft-projection-quantization", choices=("nvfp4",),
        group="advanced options", scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True, help="pack Tether backbone projections as NVFP4 during preparation",
    )
    tether_ple: bool = param(
        False, flag="--tether-ple", group="advanced options", scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True, help="read the target n-gram embeddings for the pending Tether token",
    )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        size = super().adjust_weights_bytes(weights_bytes, context)
        if self.speculation is None or self.speculation.method != "tether":
            return size
        g = QWEN4_35B_GEOMETRY
        if self.tether_ple:
            # Helios validates every table against the largest packed graph,
            # even when the draft lookup needs only one row per request.
            fp8 = isinstance(context.checkpoint, Qwen38Checkpoint) and context.checkpoint.fp8_ple
            size += g.ple_staging_bytes(self.separate_token_capacity, fp8=fp8)
        return size

    def filter_world_sizes(self, world_sizes, context):
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.speculation is not None and self.speculation.method == "tether":
            return tuple(n for n in sizes if n == 1)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.speculation is None or self.speculation.method != "tether":
            if self.draft_checkpoint is not None or self.draft_projection_quantization or self.tether_ple:
                raise UsageError("Tether draft options require --speculative-method tether")
            return
        from hyperflare_recipes.components.tether_geometry import TetherConfig

        try:
            TetherConfig.validate_world_size(context.world_size)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc
        if not self.draft_checkpoint:
            raise UsageError("Tether requires --draft-checkpoint PATH")
        directory = Path(self.draft_checkpoint).expanduser()
        from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

        if not has_draft_checkpoint_files(directory):
            raise UsageError("Tether requires config.json and model.safetensors in --draft-checkpoint")
        if self.online_mxfp8.enabled and self.draft_projection_quantization:
            raise UsageError("choose one Tether projection format with --online-mxfp8 or --draft-projection-quantization")


QWEN4_35B_RECIPE = Recipe(
    name="qwen4_35b",
    served_model_name="Qwen4-35B-A3B",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    # Thinking mode: https://huggingface.co/Qwen/Qwen4-35B-A3B#api-usage
    # (temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0;
    # non-thinking mode recommends temperature=0.7, top_p=0.80, presence_penalty=1.5).
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=20,
        ranges={"temperature": SamplingRange(.7, 1.), "top_p": SamplingRange(.8, .95),
                "presence_penalty": SamplingRange(0., 1.5)},
    ),
    checkpoints=(
        # stored_bytes - device_bytes equals the offloaded PLE table (19.1 GiB FP8 or 10.7 GiB NVFP4);
        # draft_bytes reflects fused 3D BF16 MTP routed experts + non-expert MTP weights.
        Qwen38Checkpoint(
            alias="qwen4-35b-a3b",
            repository="local-inference-lab/Qwen4-35B-A3B-NVFP4",
            revision="42496ec4a707b56858943534cf3cd5b5aab93f15",
            architecture=QWEN4_35B_GEOMETRY.architecture,
            stored_bytes=45_621_909_066,
            device_bytes=25_141_450_314,
            draft_bytes=1_717_249_536,
            expansion_bytes=0,
            scale_compressed_device_bytes={
                "csf": _csf_estimated_device_bytes(25_141_450_314, QWEN4_35B_GEOMETRY),
            },
            bf16_mtp_experts=True,
            fp8_ple=True,
        ),
        Qwen38Checkpoint(
            alias="qwen4-35b-a3b-mxfp8",
            repository="eidonix/Qwen4-35B-A3B-MXFP8",
            revision="f1feaf4809b74ff9cb0e1db87f6946a115f4b3d5",
            architecture=QWEN4_35B_GEOMETRY.architecture,
            stored_bytes=60_740_793_778,
            device_bytes=40_260_335_026,
            draft_bytes=1_717_249_536,
            expansion_bytes=0,
            bf16_mtp_experts=True,
            fp8_ple=True,
        ),
        Qwen38Checkpoint(
            alias="qwen4-35b-a3b-hybrid",
            repository="eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid",
            revision="4590c68c1b492faeb5385458e517aa9746225192",
            architecture=QWEN4_35B_GEOMETRY.architecture,
            stored_bytes=41_216_665_708,
            device_bytes=29_696_407_660,
            draft_bytes=1_717_249_536,
            expansion_bytes=0,
            bf16_mtp_experts=True,
            mixed_routed_expert_formats=True,
        ),
    ),
    context=QWEN4_35B_GEOMETRY.max_position_embeddings,
    page_tokens=64,
    parameters=Qwen4Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
            method="mtp",
            supported_methods=("mtp", "dflash2", "tether"),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
        tiered_moe_offload=_QwenOffloadParameters(
            offloaded_expert_bytes=18_119_393_280,
        ),
    ),
    verification_rows=0,
    ranks=MappingProxyType({
        1: _costs(69_005_312, 69_632, _GRAPH_BYTES_QWEN4_35B[1], speculating=True, target_layers=10,
                  vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                  vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=1),
        2: _costs(34_697_216, 36_864, _GRAPH_BYTES_QWEN4_35B[2], speculating=True, target_layers=10,
                  vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                  vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=2),
        4: _costs(17_739_776, 36_864, _GRAPH_BYTES_QWEN4_35B[4], speculating=True, target_layers=10,
                  vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                  vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=4),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(65_255_680, 69_632, _GRAPH_BYTES_QWEN4_35B[1], speculating=False, target_layers=10,
                  vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                  vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=1),
        2: _costs(32_733_440, 36_864, _GRAPH_BYTES_QWEN4_35B[2], speculating=False, target_layers=10,
                  vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                  vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=2),
        4: _costs(16_636_160, 36_864, _GRAPH_BYTES_QWEN4_35B[4], speculating=False, target_layers=10,
                  vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                  vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=4),
    }),
    speculative_methods=MappingProxyType({
        # Ignition requires a cost row for every recipe TP size. Tether admits only TP1.
        "tether": SpeculativeMethod(MappingProxyType({
            n: _costs(row, page, _GRAPH_BYTES_QWEN4_35B[n] + (1 << 30), speculating=False, target_layers=10,
                      vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                      vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=n)
            for n, row, page in ((1, 68_860_672, 69_632), (2, 34_618_112, 36_864), (4, 17_660_672, 36_864))
        }), draft_bytes=1_040_874_144, label="Tether", mixed_prefill=False),
        "dflash2": SpeculativeMethod(MappingProxyType({
            1: _costs(74_087_168, 69_632, _GRAPH_BYTES_QWEN4_35B[1] + (1 << 30), speculating=False, target_layers=10,
                      vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                      vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=1),
            2: _costs(37_223_168, 36_864, _GRAPH_BYTES_QWEN4_35B[2] + (1 << 30), speculating=False, target_layers=10,
                      vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                      vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=2),
            4: _costs(20_265_728, 36_864, _GRAPH_BYTES_QWEN4_35B[4] + (1 << 30), speculating=False, target_layers=10,
                      vision_width=QWEN4_35B_GEOMETRY.vision_out_hidden_size,
                      vision_tower_bytes=_VISION_TOWER_BYTES_QWEN4_35B, world_size=4),
        }), draft_bytes=draft_spec(QWEN4_35B_GEOMETRY).weight_bytes, label="DFlash2", mixed_prefill=False),
    }),
    max_images=4,
    image_bytes=32 << 20,
)
