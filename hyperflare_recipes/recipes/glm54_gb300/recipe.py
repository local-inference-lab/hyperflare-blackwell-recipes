# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU GB300 SM103 + Grace Parallax recipe definition for GLM-5.4-NVFP4.

Memory budget (native FP8 D576 MLA KV cache, zero FP4 KV cache, inline 4-bit CSF):
  - Vision tower (24L BF16, images + video intact, shared scratch): 1.22 GiB 2D weights in Grace HOST RAM
  - Non-routed MXFP8 dense/MLA + BF16 lm_head/kv_b/indexers + Grace host embed_tokens: 19.73 GiB
  - Inferact GLM-5.4-DFlash2 drafter (5L Qwen3 SM103 MXFP8, block=8): ~2.15 GiB
  - CUDA graphs, shared scratch (prefill_chunk=8192, max_concurrency=4), 1-slot vision arena: ~4.3 GiB
  - Routed MoE experts in 4-bit inline CSF (11,136 / 19,200 slots): ~208.6 GiB
      * All 28 looped layers (L26..53): 7,168 experts (100% full-HBM, 0% miss rate)
      * 47 prelude/coda MoE layers: 3,968 dynamic HBM slots across two balanced
        1,984-slot global pools + Grace HOST_NUMA canonical backup
  - Streaming 2x86-slot prefill TMA staging buffers (zeroed on export): ~3.21 GiB
  - Remaining HBM3e + Grace host RAM: full 1,048,576-token FP8 KV + 21L IndexShare
    pool (~207,000 pure-VRAM tokens for 100% HBM residency through 128K context)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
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

from hyperflare_recipes.parameters import NativeDenseActivationsParameters

from .config import (
    CYCLE1_RING_TOKENS,
    Glm54Config,
    INDEX_RECORD_BYTES,
    KV_ROW_BYTES,
    PAGE_TOKENS,
)

# Per 64-token logical page: 78 MLA latent planes (36,864 B) + 21 full-indexer planes (8,448 B)
# = 3,052,800 B (~2.91 MiB/page = 47,700 B/token = 46.58 GiB / 1M tokens).
_PLAIN_PAGE_BYTES = 78 * PAGE_TOKENS * KV_ROW_BYTES + 21 * PAGE_TOKENS * INDEX_RECORD_BYTES
_DRAFT_PAGE_BYTES = _PLAIN_PAGE_BYTES + PAGE_TOKENS * (KV_ROW_BYTES + INDEX_RECORD_BYTES)
# Per continuation row: 28 Cycle-1 SWA rings (256 x 576 B) + partial pages + last_hidden + consumed_tokens.
_C1_RING_ROW_BYTES = 28 * CYCLE1_RING_TOKENS * KV_ROW_BYTES
_DFLASH_RING_ROW_BYTES = 5 * 2 * 2048 * 12 * 64  # 15 MiB FP8 DFlash2 context rings
_PLAIN_STATE_ROW = _C1_RING_ROW_BYTES + _PLAIN_PAGE_BYTES + 6144 * 2 + 8
_DFLASH_STATE_ROW = _PLAIN_STATE_ROW + _DFLASH_RING_ROW_BYTES
_GRAPH_BYTES = 6000 << 20


@dataclass(frozen=True)
class Glm54Parameters(RecipeParameters):
    """Single-GPU GB300 SM103 Parallax preparation parameters for GLM-5.4."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    total_hbm_expert_slots: int = param(
        11_136,
        flag="--hbm-expert-slots",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="total HBM3e routed-expert slots across the 75 MoE layers (7,168 pin all 28 looped layers full-HBM; 3,968 form two 32-slot-aligned global elastic pools across prelude and coda)",
    )
    global_pool: bool = param(
        True,
        flag="--global-pool",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="share balanced global elastic HBM expert pools across dynamic prelude/coda MoE layers with 32-slot / 2 MiB VMM band alignment",
    )
    shadow_lookahead: bool = param(
        True,
        flag="--shadow-lookahead",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        boolean_optional=True,
        help="enable pre-MLA single-GEMV shadow lookahead prefetching cold experts into the global HBM pools during MLA",
    )
    mxfp8_dense: bool = param(
        True,
        flag="--mxfp8-dense",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="quantize MLA qkv_a/q_b/o_proj, MTP eh_proj, and DFlash2 projections to SM103 MXFP8 at load time",
    )
    mxfp8_shared_dense: bool = param(
        True,
        flag="--mxfp8-shared-dense",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        boolean_optional=True,
        help="quantize dense L0..2 and shared experts to SM103 MXFP8 at load time; --no-mxfp8-shared-dense keeps them BF16",
    )
    mxfp8_lm_head: bool = param(
        False,
        flag="--mxfp8-lm-head",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        boolean_optional=True,
        help="quantize lm_head to SM103 MXFP8 at load time; default keeps final vocabulary logits on the BF16 head",
    )
    moe_quant_format: str = param(
        "nvfp4_static",
        flag="--moe-quant-format",
        choices=("nvfp4_static", "nvfp4"),
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="routed MoE activation quantization: ModelOpt static NVFP4 or dynamic per-token NVFP4 4-over-6",
    )
    indexer_schedule_reuse: bool = param(
        False,
        flag="--indexer-schedule-reuse",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        boolean_optional=True,
        help="reuse the invariant decode/verify full-indexer schedule across the 21 full-indexer layers",
    )
    prefill_stager_rows: int = param(
        86,
        flag="--prefill-stager-rows",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="per-buffer row capacity for the 2-buffer 3-way streaming TMA prefill stager (86 covers up to 258 cold experts across 3 balanced slices; 0 disables staging)",
    )
    host_embed_tokens: bool = param(
        True,
        flag="--host-embed-tokens",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="place BF16 embed_tokens (1.77 GiB) in mapped Grace HOST_NUMA memory",
    )
    host_vision: bool = param(
        True,
        flag="--host-vision",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="place 24L BF16 vision tower 2D weights (1.22 GiB) in mapped Grace HOST_NUMA memory",
    )
    calibrate: bool = param(
        True,
        flag="--calibrate",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="run 8192-token multi-domain offline calibration to optimize global HBM residency, seed TinyLFU priors, and fit 1-layer and 2-layer residual-ridge shadow lookahead heads",
    )
    draft_snapshot: str | None = param(
        None,
        flag="--draft-snapshot",
        group="speculative decoding",
        metavar="PATH",
        value_type=str,
        scope=ParameterScope.COMBINE,
        default_label="required for DFlash2",
        help="local Inferact/GLM-5.4-DFlash2 snapshot directory; required when DFlash2 speculation is enabled",
        status_label=lambda v: f"draft snapshot ({Path(v).name})" if v else None,
    )

    def __post_init__(self) -> None:
        if self.draft_snapshot is not None and (
            not isinstance(self.draft_snapshot, str) or not self.draft_snapshot.strip()
        ):
            raise ValueError("draft_snapshot must be None or a non-empty path string")

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.draft_snapshot is not None:
            draft_path = Path(self.draft_snapshot).expanduser()
            if not draft_path.is_dir():
                raise UsageError(f"--draft-snapshot directory does not exist: {draft_path}")


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards: bool = False,
    kernel_cache,
    progress,
    retain_graphs: bool = False,
    core_storage=None,
    ranks=None,
):
    """Prepare single-GPU GB300 SM103 + Grace Parallax graphs for GLM-5.4."""
    from ignition.components.capacity import sparse_speculative_widths
    from ignition.preparation.bootstrap import common_preparation_kwargs

    from . import bootstrap

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("GLM-5.4 SM103 Parallax recipe requires single-GPU (world_size=1) preparation")
    plan_gpus = getattr(plan, "gpus", None)
    devices = (int(plan_gpus[0].index),) if plan_gpus else (0,)
    spec = getattr(plan, "speculation", None)
    drafting = spec is not None
    spec_method = getattr(spec, "method", None) or "dflash2"
    draft_tokens = int(getattr(spec, "draft_tokens", 7 if spec_method == "dflash2" else 3)) if drafting else 0
    default_widths = (1, 2, 4, 8) if (spec_method == "dflash2" and draft_tokens >= 7) else sparse_speculative_widths(draft_tokens)
    spec_widths = getattr(spec, "widths", None) or default_widths
    params = getattr(plan, "parameters", RECIPE.parameters)
    draft_snapshot = getattr(params, "draft_snapshot", None)
    if draft_snapshot is None:
        draft_snapshot = getattr(plan, "draft_snapshot", None)
    draft_path = Path(draft_snapshot).expanduser().resolve() if draft_snapshot is not None else None
    if draft_path is not None and not draft_path.is_dir():
        raise UsageError(f"--draft-snapshot directory does not exist: {draft_path}")
    config = bootstrap.PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=False,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=devices,
        drafting=drafting,
        speculative_method=spec_method,
        draft_snapshot=draft_path,
        vision_enabled=not bool(getattr(plan, "language_model_only", False)),
        speculative_widths=tuple(int(w) for w in spec_widths) if drafting else (1,),
        speculative_token_capacity=getattr(spec, "token_capacity", 16) if drafting else None,
        layer_indices=getattr(plan, "layer_indices", None),
    )
    if drafting and spec_method == "dflash2" and draft_path is None:
        raise UsageError("--speculative-method dflash2 requires --draft-snapshot PATH")
    return bootstrap.prepare_single_gpu(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="glm54_gb300",
    served_model_name="GLM-5.4-NVFP4",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1),
    checkpoints=(
        Checkpoint(
            alias="glm-5.4-nvfp4-gb300",
            repository="RadixArk/GLM-5.4-NVFP4",
            revision="846b0582a7c70ddbfc435c6f4a974833139c2c97",
            architecture="GlmLoopForConditionalGeneration",
            stored_bytes=412_000_000_000,
            # Resident GPU HBM footprint with inline 4-bit CSF (11,136 slots) + 2x86 prefill stager + MXFP8 dense + Grace host Vision + DFlash2.
            device_bytes=245_000_000_000,
            draft_bytes=2_250_000_000,
        ),
    ),
    context=1_048_576,
    page_tokens=PAGE_TOKENS,
    parameters=Glm54Parameters(
        max_concurrency=4,
        max_concurrency_limit=4,
        prefill_chunk=8192,
        autotune_effort="off",
        compiled_forwards=False,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=16,
            method="dflash2",
            supported_methods=("dflash2", "mtp"),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=256,
    image_bytes=64 << 20,
    ranks=MappingProxyType({1: RankCosts(_DFLASH_STATE_ROW, _PLAIN_PAGE_BYTES, _GRAPH_BYTES, page_tokens=PAGE_TOKENS)}),
    plain_ranks=MappingProxyType(
        {1: RankCosts(_PLAIN_STATE_ROW, _PLAIN_PAGE_BYTES, _GRAPH_BYTES, page_tokens=PAGE_TOKENS)}
    ),
)
