# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoint, parameters, serving range, and memory costs of the GLM 5.3 recipe."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from typing import Any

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
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.components.trellismx_release import (
    expected_per_expert_sidecars,
    require_trellismx_mtp_support,
    trellismx_files_present,
    validate_manifest_files_inventory,
    validate_per_expert_trellismx_manifest,
)
from .trellismx import (
    MTP_LAYER,
    ROUTED_LAYERS,
    TRELLISMX_OVERLAY,
    TRELLISMX_PER_EXPERT_OVERLAY,
)
from hyperflare_recipes.parameters import (
    ContextParallelParameters,
    DraftQuantizationParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .draft_config import WEIGHT_BYTES as DFLASH2_WEIGHT_BYTES

# Each sparse-attention layer stores four latent blocks and one index block per
# 256-token page on every rank. The target has eleven such layers; learned drafts
# add the draft layer's.
_PAGE_LAYER_BYTES = 4 * 64 * 528 + 64 * 132
_TARGET_PAGE_LAYERS = 11
# Rough estimate of what a rank holds beyond stored weights, state rows, and
# pages: operator scratch, graphs, collectives, and the CUDA context. It serves
# every rank count and speculation setting.
_GRAPH_BYTES = 6656 << 20
_VOCAB_SIZE = 154_880
_HIDDEN_SIZE = 4_096


def _nvfp4_draft_head_bytes(world_size: int) -> int:
    """Per-rank persistent NVFP4 vocabulary head bytes (4-bit values, 128-padded swizzled E4M3 scales, FP32 gain)."""
    local_rows = -(-_VOCAB_SIZE // world_size)
    local_rows = (local_rows + 63) // 64 * 64
    padded_rows = (local_rows + 127) // 128 * 128
    return local_rows * (_HIDDEN_SIZE // 2) + padded_rows * (_HIDDEN_SIZE // 16) + 4


def _costs(state_row_bytes, graph_bytes, *, ranks, speculating):
    layers = _TARGET_PAGE_LAYERS + int(speculating)
    # Decode context parallelism shards each page's latent records over the ranks.
    return RankCosts(state_row_bytes, layers * _PAGE_LAYER_BYTES, graph_bytes,
                     page_tokens=256 * ranks)


# Plain dicts so Checkpoint.ranks / plain_ranks pickle cleanly for multi-host peer ranks;
# RECIPE wraps these tables in MappingProxyType below.
_RANKS = {
    # DGX Station can hold GLM on one GPU; TP1 must remain a supported rank count.
    # One rank holds every head: twice TP2's recurrent rows less the replicated part.
    1: _costs(161_267_200, _GRAPH_BYTES, ranks=1, speculating=True),
    2: _costs(81_608_192, _GRAPH_BYTES, ranks=2, speculating=True),
    4: _costs(41_778_688, _GRAPH_BYTES, ranks=4, speculating=True),
}
_PLAIN_RANKS = {
    1: _costs(149_230_592, _GRAPH_BYTES, ranks=1, speculating=False),
    2: _costs(75_420_672, _GRAPH_BYTES, ranks=2, speculating=False),
    4: _costs(38_515_712, _GRAPH_BYTES, ranks=4, speculating=False),
}


@dataclass(frozen=True)
class Glm53Parameters(RecipeParameters):
    """Preparation parameters for GLM-5.3 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    context_parallel: ContextParallelParameters = ContextParallelParameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_head_help_extra="adds ~340 MiB / world_size per rank on MXFP8-head checkpoints (~170 MiB/rank at TP2)",
    )
    tiered_moe_offload: TieredMoeOffloadParameters = TieredMoeOffloadParameters(
        offloaded_expert_bytes=171_231_969_280,
        min_staging_limit=8,
        default_predictor_model="glm53",
    )
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible prefill branch outputs into one contiguous row shard per rank,"
             " run row-local residual mixing on that shard, and gather normalized branch inputs back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    row_shard_attention: bool = param(
        False,
        flag="--row-shard-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="also run eligible prefill attention layers on each rank's row shard by gathering"
             " sharded attention weights on the fly with sequence-parallel KDA/MLA; requires --row-shard-prefill",
        status_label=lambda v: "row-sharded attention" if v else None,
    )
    draft_projection_quantization: str | None = param(
        None,
        flag="--draft-projection-quantization",
        choices=("nvfp4",),
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        manifest_key="speculation.draft_projection_quantization",
        dict_key="draft_projection_quantization",
        requires_speculation=True,
        default_label="checkpoint precision",
        help="quantize MTP draft-only eh_proj and layer-45 attention o_proj to NVFP4 while keeping target"
             " verification exact (replaces source draft weights; ~61 MiB/rank less resident weight memory at TP2)",
        status_label=lambda v: f"draft projections {v.upper()}" if v else None,
        in_dict=False,
    )
    vocabulary_parallel_sampling: bool = param(
        False,
        flag="--vocabulary-parallel-sampling",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.vocabulary_parallel_sampling",
        requires_speculation=True,
        default_label="full-vocabulary sampling",
        help="prepare vocabulary-sharded MTP proposals and filtered block rejection sampling on single-host SM120 TP2/TP4",
        status_label=lambda v: "vocabulary-parallel block sampling" if v else None,
        in_dict=False,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a steering safetensors sidecar; v2 supports rank 1..3 orthonormal directions, scalar or vector"
             " strength, optional post_o_proj read_basis or required pre_o_proj read_basis (not qualified for serving),"
             " with per-request scaling by core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    vocabulary_parallel_world_sizes: tuple[int, ...] = (2, 4)
    row_shard_prefill_world_sizes: tuple[int, ...] = (2, 4)

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if self.draft_projection_quantization not in (None, "nvfp4"):
            raise ValueError("draft_projection_quantization must be None or 'nvfp4'")
        if type(self.vocabulary_parallel_sampling) is not bool:
            raise TypeError("vocabulary_parallel_sampling must be a boolean")
        if self.steering_sidecar is not None and (
            not isinstance(self.steering_sidecar, str) or not self.steering_sidecar.strip()
        ):
            raise ValueError("steering_sidecar must be None or a non-empty path string")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.vocabulary_parallel_sampling:
            sizes = tuple(size for size in sizes if size in self.vocabulary_parallel_world_sizes)
        if self.row_shard_prefill:
            sizes = tuple(size for size in sizes if size in self.row_shard_prefill_world_sizes)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.draft_quantization.draft_head_quantization == "mxfp8":
            if self.speculation is None or self.speculation.method != "dflash2":
                raise UsageError("--draft-head-quantization mxfp8 requires --speculative-method dflash2")
        if self.draft_projection_quantization is not None:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("draft projection quantization requires positive learned draft depth")
            if self.speculation.method not in (None, "mtp"):
                raise UsageError("--draft-projection-quantization requires MTP speculation")
        if self.vocabulary_parallel_sampling:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("vocabulary-parallel sampling requires positive learned draft depth")
            if self.speculation.method not in (None, "mtp"):
                raise UsageError("--vocabulary-parallel-sampling requires MTP speculation")
            if context.world_size is not None and context.world_size not in self.vocabulary_parallel_world_sizes:
                supported = " or ".join(map(str, self.vocabulary_parallel_world_sizes))
                raise UsageError(
                    f"--vocabulary-parallel-sampling is not supported at TP{context.world_size} for {context.alias};"
                    f" select {supported} GPUs"
                )
            if context.gpus and not all(gpu.capability == (12, 0) for gpu in context.gpus):
                raise UsageError("--vocabulary-parallel-sampling on GLM-5.3 currently requires SM120 GPUs")
            hosts = {getattr(gpu, "host", None) for gpu in context.gpus if getattr(gpu, "host", None) is not None}
            if len(hosts) > 1:
                raise UsageError("--vocabulary-parallel-sampling on GLM-5.3 currently requires a single host")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise UsageError("--row-shard-attention requires --row-shard-prefill")
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
        if self.row_shard_prefill:
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                if context.world_size not in self.row_shard_prefill_world_sizes:
                    supported = ", ".join(map(str, self.row_shard_prefill_world_sizes))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if context.world_size is not None and context.world_size > 1:
            # The base estimate divides one BF16 token embedding across ranks, but each rank loads it whole.
            embedding_bytes = _VOCAB_SIZE * _HIDDEN_SIZE * 2
            weights_bytes += embedding_bytes - embedding_bytes // context.world_size
        if (
            self.draft_quantization.draft_head_quantization == "nvfp4"
            and self.speculation is not None
            and self.speculation.draft_tokens > 0
            and context.checkpoint is not None
            and context.checkpoint.expansion_bytes == 0
            and context.world_size is not None
        ):
            weights_bytes += _nvfp4_draft_head_bytes(context.world_size)
        return weights_bytes

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.draft_projection_quantization"]
        if self.speculation is None or not self.vocabulary_parallel_sampling:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        return entries

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        args = super().reproduction_args(context)
        if self.speculation is None or self.speculation.draft_tokens < 1:
            filtered: list[str] = []
            skip_next = False
            for arg in args:
                if skip_next:
                    skip_next = False
                    continue
                if arg == "--draft-projection-quantization":
                    skip_next = True
                    continue
                if arg == "--vocabulary-parallel-sampling":
                    continue
                filtered.append(arg)
            return filtered
        return args

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        if (
            self.speculation is not None
            and self.draft_projection_quantization is not None
            and isinstance(result.get("speculation"), dict)
        ):
            result["speculation"] = {
                **result["speculation"],
                "draft_projection_quantization": self.draft_projection_quantization,
            }
        if (
            self.speculation is not None
            and self.vocabulary_parallel_sampling
            and isinstance(result.get("speculation"), dict)
        ):
            result["speculation"] = {
                **result["speculation"],
                "vocabulary_parallel_sampling": True,
            }
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    """Prepare the plan's catalog and speculation settings on process-local GPUs 0 through N-1.

    With `ranks`, rank zero's multi-host rendezvous, each rank uses its own host's GPU 0.
    KV pages fill the free memory measured after graph capture, not the plan's estimate.
    """
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank
    from .frontend import chat_template_asset

    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        resolved_offload = TieredMoeAttachment.resolve_parameters(
            plan.parameters.tiered_moe_offload,
            model_tag="glm53",
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    speculation = plan.speculation
    method = None if speculation is None else (speculation.method or "mtp")
    draft_snapshot = None
    if method == "dflash2":
        from .draft_config import resolve_draft_snapshot

        draft_snapshot = resolve_draft_snapshot(snapshot, cache_dir=plan.hub_cache)
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        # SM103 runs routed experts through trtllm-gen with NVFP4 activations at every size.
        expert_activation="a4" if any(gpu.capability == (10, 3) for gpu in plan.gpus) else "a16",
        # Expanded scales take 2 x 288 x 4096 x 2048 / 16 bytes per routed layer over the ranks: about
        # 4.9 GB per rank at TP4 and 9.7 GB at TP2. On SM121 (GB10), keeping inline CSF scales avoids
        # the 4.9 GB footprint and speeds up higher-concurrency decode (C>=8), trading ~1 ms at 1x4/2x4
        # and ~1-2% prefill throughput.
        expand_expert_scales=(
            (plan.world_size >= 4 and not any(gpu.capability == (12, 1) for gpu in plan.gpus))
            or plan.parameters.tiered_moe_offload.uses_shared_extents
        ),
        online_mxfp8=plan.parameters.online_mxfp8.enabled,
        draft_snapshot=draft_snapshot,
    )
    # A refusal or a failed template download is reported here, before any rank starts, so that its guidance
    # reaches the command line at every rank count; a rank that fails during preparation prints a traceback.
    overlay = getattr(plan.checkpoint, "overlay", None)
    if method == "mtp":
        require_trellismx_mtp_support(
            overlay is not TRELLISMX_PER_EXPERT_OVERLAY,
            plan.checkpoint.alias,
            mtp_layer=MTP_LAYER,
        )
    from ignition.preparation.checkpoint import checkpoint_assets_root

    resolved_snapshot = Path(snapshot).resolve()
    assets_root = checkpoint_assets_root(resolved_snapshot, overlay)
    if (method == "mtp" and overlay is None
            and any(gpu.capability == (10, 3) for gpu in plan.gpus)):
        from ignition.preparation.quantization import quantized_layers
        from .weights import require_draft_experts_supported

        require_draft_experts_supported(
            quantized_layers(json.loads((assets_root / "config.json").read_text())), sm103=True,
        )
    config = replace(config, chat_template=chat_template_asset(assets_root, cache_dir=plan.hub_cache))
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


@dataclass(frozen=True)
class _TrellisMxV2Bytes:
    carrier: int = 19_339_524_984
    sidecars: int = 91_966_908_114

    @property
    def total(self) -> int:
        return self.carrier + self.sidecars


_TRELLISMX_V2_BYTES = _TrellisMxV2Bytes()

# Four-rate per-expert ({k2,p25,k3,k4}) CSF TrellisMX 2.375 bpw QEC release:
# 18.01 GiB root-level BF16 carrier (19,339,524,984 payload bytes, including all
# 347 BF16 vision tensors) plus 85.651 GiB (91,966,908,114 bytes) across 168 lossless
# CSF TP4 sidecars for layers 3..44 (no MTP layer 45 sidecar) = 111,306,433,098 bytes.
# TP2 merges contiguous TP4 sidecar pairs ((0,1) -> rank 0, (2,3) -> rank 1) losslessly.
_TRELLISMX_PER_EXPERT_CHECKPOINT = Checkpoint(
    alias="glm-5.3-flash-trellismx-2375-qec",
    repository="brandonmusic/GLM-5.3-Flash-TrellisMX-2.375bpw-QEC",
    revision="a3f64a5c24c76af785f260829051df1400c8d5b4",
    architecture="Glm5NextForConditionalGeneration",
    stored_bytes=_TRELLISMX_V2_BYTES.total,
    device_bytes=_TRELLISMX_V2_BYTES.total,
    expansion_bytes=17_826_328_030,
    draft_bytes=0,
    ranks={2: _RANKS[2], 4: _RANKS[4]},
    plain_ranks={2: _PLAIN_RANKS[2], 4: _PLAIN_RANKS[4]},
    overlay=TRELLISMX_PER_EXPERT_OVERLAY,
)


def inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Account for v2 per-expert TrellisMX sidecar bytes and local-directory completeness."""
    if getattr(replacement, "overlay", None) is not TRELLISMX_PER_EXPERT_OVERLAY:
        return None
    from ignition.preparation.checkpoint import read_overlay_manifest

    manifest = read_overlay_manifest(metadata, TRELLISMX_PER_EXPERT_OVERLAY)
    if manifest is None:
        return None
    try:
        validate_per_expert_trellismx_manifest(manifest)
    except ValueError as error:
        raise UsageError(f"{metadata}: {error}") from error
    sidecar_bytes = int(manifest["total_sidecar_bytes"])
    if Path(replacement.repository).is_absolute() and not trellismx_files_present(
        metadata, expected_total_bytes=sidecar_bytes, layers=ROUTED_LAYERS
    ):
        raise UsageError(
            f"{metadata} lacks the complete 168-file per-expert TrellisMX sidecar set matching manifest total_sidecar_bytes"
        )
    if "files" in manifest:
        try:
            listed_bytes = validate_manifest_files_inventory(
                manifest, expected_per_expert_sidecars(ROUTED_LAYERS)
            )
        except ValueError as error:
            raise UsageError(f"{metadata}: {error}") from error
        if listed_bytes != sidecar_bytes:
            raise UsageError(
                f"{metadata} manifest files sum to {listed_bytes} bytes, disagreeing with total_sidecar_bytes {sidecar_bytes}"
            )
        # Core overlay resolution already summed carrier shards plus manifest["files"] into replacement.stored_bytes.
        total_stored = replacement.stored_bytes
    else:
        total_stored = replacement.stored_bytes + sidecar_bytes
    qualified = _TRELLISMX_PER_EXPERT_CHECKPOINT
    scale = total_stored / _TRELLISMX_V2_BYTES.total
    sidecar_scale = sidecar_bytes / _TRELLISMX_V2_BYTES.sidecars
    return replace(
        replacement,
        stored_bytes=total_stored,
        device_bytes=round(qualified.device_bytes * scale),
        scale_compressed_device_bytes={
            encoding: round(size * scale)
            for encoding, size in qualified.scale_compressed_device_bytes.items()
        },
        mapped_host_bytes=round(qualified.mapped_host_bytes * scale),
        expansion_bytes=round(qualified.expansion_bytes * sidecar_scale),
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


_OVERLAY_CHECKPOINTS = (
    # The TrellisMX release overlays its routed experts on the pinned carrier: the
    # carrier's 19_339_670_136 payload bytes plus 165_721_576_928 bytes of sidecars,
    # one per layer and rank of a TP4 partition, so only TP4 can load it.
    Checkpoint(
        alias="glm-5.3-flash-trellismx", repository="brandonmusic/glm-5.3-flash-tr3-fp8",
        revision="80cbe535eabbeddfbd567e376a09ac559bcbac75", architecture="Glm5NextForConditionalGeneration",
        stored_bytes=185_061_247_064, device_bytes=185_061_247_064, expansion_bytes=10_046_638_288,
        # Layer 45's four sidecars, as prepared, plus its 25 non-expert tensors.
        draft_bytes=4_457_303_696,
        ranks={4: _RANKS[4]},
        plain_ranks={4: _PLAIN_RANKS[4]},
        overlay=TRELLISMX_OVERLAY,
    ),
    _TRELLISMX_PER_EXPERT_CHECKPOINT,
)


RECIPE = Recipe(
    name="glm53",
    served_model_name="GLM-5.3-Flash",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    # Bounds span HLE, BabyVision, and coding presets: https://huggingface.co/zai-org/GLM-5.3-Flash#footnotes.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=.95, top_k=-1,
        ranges={"temperature": SamplingRange(.95, 1.), "top_p": SamplingRange(.95, 1.)},
    ),
    checkpoints=(
        Checkpoint(
            alias="glm-5.3-flash", repository="nvidia/GLM-5.3-Flash-FP4-Local",
            revision="76348ddb2be2e35e39ecfc00e75dc07703f4f3d5", architecture="Glm5NextForConditionalGeneration",
            stored_bytes=177_421_592_008,
            # Language model, draft layer, output head, and replicated vision tower.
            device_bytes=177_421_592_008,
            # Decoder layer 45, the MTP module.
            draft_bytes=4_301_658_112,
        ),
        Checkpoint(
            alias="glm-5.3-flash-nvfp4", repository="local-inference-lab/GLM-5.3-Flash-NVFP4",
            revision="378ca54585c46542bad1f3cb3ed0d73ae51cdb62", architecture="Glm5NextForConditionalGeneration",
            stored_bytes=198_042_331_512, device_bytes=198_042_331_512,
            draft_bytes=7_843_920_512,
            # The draft layer proposes with an NVFP4 copy of the BF16 vocabulary head, made at load: for the
            # 154,880 x 4096 head, 4-bit values, one E4M3 scale per 16 values with each TP4 shard's rows padded
            # to 128 for the swizzle, and an FP32 gain per shard, summed over four shards. Weights estimates add
            # it without speculation too, which overstates them by 89 MB per rank at TP4 with --no-mtp.
            expansion_bytes=356_909_072,
        ),
        *_OVERLAY_CHECKPOINTS,
    ),
    context=1048576,
    page_tokens=256,
    parameters=Glm53Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            method="mtp",
            supported_methods=("mtp", "dflash2"),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    # b12x retains activation scales for A4 prefill launches in W4A16 expert paths when set.
    b12x_environment=MappingProxyType({"B12X_W4A16_A4_PREFILL": "1"}),
    ranks=MappingProxyType(_RANKS),
    plain_ranks=MappingProxyType(_PLAIN_RANKS),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(MappingProxyType({
            # DFlash2 keeps the 11 target MLA KV layers (no layer-45 draft KV pool) and adds
            # five 2048-token BF16 draft KV rings plus speculative KDA/index history per state row.
            1: _costs(202_916_864, _GRAPH_BYTES + (512 << 20), ranks=1, speculating=False),
            2: _costs(102_286_336, _GRAPH_BYTES + (512 << 20), ranks=2, speculating=False),
            4: _costs(51_971_072, _GRAPH_BYTES + (512 << 20), ranks=4, speculating=False),
        }), draft_bytes=DFLASH2_WEIGHT_BYTES, label="DFlash2", mixed_prefill=False),
    }),
)
