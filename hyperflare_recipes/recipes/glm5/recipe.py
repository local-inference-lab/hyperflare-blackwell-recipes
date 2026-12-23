# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, CLI parameters, and SM103 Parallax memory costs for GLM-5 / GLM-5.3."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
)

# Keep declaration imports lightweight: config.py and dflash.py import torch-backed components.
ARCHITECTURE = "GlmMoeDsaForCausalLM"
MODEL_TYPE = "glm_moe_dsa"
PAGE_TOKENS = 64
MLA_RECORD_BYTES = 656
INDEX_RECORD_BYTES = 132
DEFAULT_DFLASH2_PATH = "incoai/GLM-5.3-DFlash2"

# Exact NVFP4 expert footprint for GlmMoeDsa (hidden_size=6144, moe_intermediate_size=2048):
# w13 (12 MiB) + w13_scale (1.5 MiB) + w2 (6 MiB) + w2_scale (0.75 MiB) = 21,233,664 bytes (20.25 MiB).
_HIDDEN_SIZE = 6144
_MOE_INTERMEDIATE_SIZE = 2048
_EXPERT_NVFP4_BYTES = 21_233_664
# Rank-0 non-routed target HBM weights (3 dense MLPs + 75 shared experts
# + 78 MLA layers with BF16 absorbed kv_b_proj + 21 full DSA indexers + shared lm_head;
# embed_tokens is relocated to Grace MappedHost [-1.77 GiB] and lm_head quantizes to MXFP8 [-0.86 GiB]):
# ~32.7 GiB in raw BF16, ~18.27 GiB with online_mxfp8.
_RANK0_TARGET_BASE_BF16_BYTES = 35_140_000_000
_RANK0_TARGET_BASE_MXFP8_BYTES = 19_620_000_000
_RANK0_TARGET_BASE_HBM_BYTES = _RANK0_TARGET_BASE_BF16_BYTES
# Rank-0 L=78 MTP non-routed HBM weights (eh_proj + MLA + shared expert).
_RANK0_MTP_BASE_HBM_BYTES = 296_484_864
# Rank-0 DFlash2 (incoai/GLM-5.3-DFlash2) HBM weights: BF16 (~4.58 GiB) vs online MXFP8 (~2.42 GiB).
_DFLASH2_BF16_HBM_BYTES = 4_922_000_000
_DFLASH2_MXFP8_HBM_BYTES = 2_600_000_000
# DFlash2 continuation rings: 6 layers * (key + value) * (2048 * 8 * 128 FP8 bytes = 2 MiB) = 24 MiB/row.
_DFLASH2_RING_PLANES = 12
_DFLASH2_RING_PLANE_BYTES = 2048 * 8 * 128
# Estimated Rank-0 operator scratch, CUDA context, and captured graph pool.
# Single-GPU TP1 Parallax uses eager CUDA graph capture (compile_decoder=False), reclaiming ~8-10 GiB pool0 scratch.
_PARALLAX_GRAPH_BYTES = 3584 << 20
# Decode MoE scratch: MegaMoE shares one 46 MiB runtime arena, whereas --no-mega-moe allocates
# per-shape TRT-LLM decode/verify runners (hbm + cold_direct) whose metadata buffers and graph state
# exceed the MegaMoE arena by ~210 MiB, capping default 134/122 legacy MTP on a 256 GiB GB300 at C=15.
_MEGA_MOE_SCRATCH_BYTES = 46 << 20
_FALLBACK_TRTLLM_DECODE_SCRATCH_BYTES = 256 << 20
# Depth-matched packed DFlash2 token capacity default for TP1 Parallax (M <= 16 saturates 374 GB/s C2C).
PARALLAX_SPECULATIVE_TOKEN_CAPACITY = 16

_TARGET_LAYERS = 78
_FULL_INDEXER_TARGET_LAYERS = 21
_TARGET_MOE_LAYERS = tuple(range(3, 78))
_MTP_LAYER = 78

_MLA_PAGE_BYTES = PAGE_TOKENS * MLA_RECORD_BYTES      # 41,984 B
_INDEX_PAGE_BYTES = PAGE_TOKENS * INDEX_RECORD_BYTES  # 8,448 B


def _align256(n: int) -> int:
    return (n + 255) // 256 * 256


def _exact_page_bytes(*, mtp: bool, index_share_mtp: bool, dflash2: bool = False) -> int:
    legacy_mtp = bool(mtp and not dflash2)
    mla_count = _TARGET_LAYERS + (1 if legacy_mtp else 0)
    idx_count = _FULL_INDEXER_TARGET_LAYERS + (1 if (legacy_mtp and not index_share_mtp) else 0)
    return mla_count * _MLA_PAGE_BYTES + idx_count * _INDEX_PAGE_BYTES


def _exact_state_row_bytes(*, mtp: bool, index_share_mtp: bool, dflash2: bool = False) -> int:
    """Exact byte width of one ContinuationPool row matching StateLayout.from_specs (256B aligned)."""
    offset = 0
    for _ in range(_TARGET_LAYERS):
        offset = _align256(offset) + _MLA_PAGE_BYTES
    for _ in range(_FULL_INDEXER_TARGET_LAYERS):
        offset = _align256(offset) + _INDEX_PAGE_BYTES
    if dflash2:
        for _ in range(_DFLASH2_RING_PLANES):
            offset = _align256(offset) + _DFLASH2_RING_PLANE_BYTES
    elif mtp:
        offset = _align256(offset) + 2 * _MLA_PAGE_BYTES
        if not index_share_mtp:
            offset = _align256(offset) + 2 * _INDEX_PAGE_BYTES
        else:
            offset = _align256(offset) + 2048 * 4  # draft_topk_positions int32[2048]
            offset = _align256(offset) + 4         # draft_topk_lengths int32[1]
    offset = _align256(offset) + 6144 * 2          # last_hidden bfloat16[6144]
    offset = _align256(offset) + 8                 # consumed_tokens int64[1]
    return _align256(offset)


def _costs(*, mtp: bool, index_share_mtp: bool = True, dflash2: bool = False) -> RankCosts:
    return RankCosts(
        state_row_bytes=_exact_state_row_bytes(mtp=mtp, index_share_mtp=index_share_mtp, dflash2=dflash2),
        page_bytes=_exact_page_bytes(mtp=mtp, index_share_mtp=index_share_mtp, dflash2=dflash2),
        graph_bytes=_PARALLAX_GRAPH_BYTES,
        page_tokens=PAGE_TOKENS,
    )


@dataclass(frozen=True)
class Glm5Parameters(RecipeParameters):
    """Preparation parameters for single-GPU SM103 GB300 + Grace C2C Parallax serving of GlmMoeDsa."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    tier_placement_json: str | None = param(
        None,
        flag="--tier-placement-json",
        group="capacity and compression",
        metavar="JSON_OR_PATH",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="134 HBM / 122 Grace for MTP, 130 HBM / 126 Grace for DFlash2 (dynamic mover)",
        help="JSON object or file path partitioning 256 routed experts per MoE layer across"
             " Tier 1 (GB300 HBM) and Tier 3 (Grace LPDDR5X C2C) with optional dynamic_mover config",
        status_label=lambda v: "custom MoE placement" if v else "TP1 Parallax (134 HBM / 122 Grace)",
    )
    mega_moe: bool = param(
        True,
        negated_flag="--no-mega-moe",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="enabled",
        help="disable the fused SM103 NVFP4 MegaMoE decode kernel and fall back to TRT-LLM tier runners",
        status_label=lambda v: None if v else "MegaMoE disabled",
    )
    mega_lane_clusters: int = param(
        4,
        flag="--mega-lane-clusters",
        group="advanced options",
        metavar="N",
        value_type=int,
        scope=ParameterScope.DEPLOYMENT,
        default_label="4",
        help="number of 2-CTA SM103 MegaMoE clusters dedicated to the Grace C2C TMA lane",
        status_label=lambda v: f"MegaMoE lane clusters {v}" if v != 4 else None,
    )
    mega_steal: bool = param(
        False,
        flag="--mega-steal",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="allow idle HBM SM103 MegaMoE clusters to steal remaining Grace C2C tiles",
        status_label=lambda v: "MegaMoE work-stealing" if v else None,
    )
    draft_checkpoint: str | None = param(
        None,
        flag="--draft-checkpoint",
        group="speculative decoding",
        metavar="PATH",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        default_label=DEFAULT_DFLASH2_PATH,
        help="local directory containing a DFlash2 draft checkpoint (e.g. incoai/GLM-5.3-DFlash2);"
             " used with --speculative-method dflash2",
        status_label=lambda v: f"draft {Path(v).name}" if v else None,
    )
    no_mtp_index_share: bool = param(
        False,
        flag="--no-mtp-index-share",
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        default_label="share target top-k",
        help="allocate a dedicated L=78 FP8 DSA index cache (54,728 B/tok) instead of reusing"
             " the target's top-k positions (54,596 B/tok)",
        status_label=lambda v: "dedicated MTP indexer" if v else None,
    )

    @property
    def mtp_enabled(self) -> bool:
        return bool(self.speculation is not None and self.speculation.draft_tokens > 0)

    @property
    def is_dflash2(self) -> bool:
        return bool(self.mtp_enabled and self.speculation is not None and self.speculation.method == "dflash2")

    @property
    def is_legacy_mtp(self) -> bool:
        return bool(self.mtp_enabled and not self.is_dflash2)

    @property
    def index_share_for_mtp_iteration(self) -> bool:
        return not self.no_mtp_index_share

    def resolved_draft_path(self) -> Path | None:
        if not self.is_dflash2:
            return None
        raw = self.draft_checkpoint or DEFAULT_DFLASH2_PATH
        return Path(raw).expanduser().resolve()


    def _cli_speculation_view(self) -> Glm5Parameters:
        """Expose packed-verification CLI flags (`--speculative-graph-budget`) when `dflash2` is supported."""
        spec = self.speculation
        if spec is not None and not spec.packed_verification and "dflash2" in spec.supported_methods:
            budget = spec.graph_budget if spec.graph_budget is not None else (64 if spec.draft_tokens >= 1 else None)
            return replace(
                self,
                speculation=replace(spec, packed_verification=True, graph_budget=budget),
            )
        return self

    def add_arguments(self, parser, context: ParameterContext, *, include_multi_host: bool = True) -> None:
        super(Glm5Parameters, self._cli_speculation_view()).add_arguments(
            parser, context, include_multi_host=include_multi_host
        )

    def option_arities(self, context: ParameterContext, *, include_multi_host: bool = True):
        return super(Glm5Parameters, self._cli_speculation_view()).option_arities(
            context, include_multi_host=include_multi_host
        )

    def explicit_speculation_flags(self, args: Any, context: ParameterContext) -> list[str]:
        return super(Glm5Parameters, self._cli_speculation_view()).explicit_speculation_flags(args, context)

    def status_parts(self, context: ParameterContext) -> list[str]:
        parts = super().status_parts(context)
        if self.tier_placement_json is None and self.is_dflash2:
            parts = [
                "TP1 Parallax (130 HBM / 126 Grace)" if part == "TP1 Parallax (134 HBM / 122 Grace)" else part
                for part in parts
            ]
        return parts

    def resolve(self, args: Any, configuration: Any, alias: str, context: ParameterContext) -> Glm5Parameters:
        no_mtp = bool(getattr(args, "no_mtp", False))
        base = self
        if not no_mtp and self.speculation is not None:
            requested_method = getattr(args, "speculative_method", None)
            effective_method = self.speculation.method if requested_method is None else requested_method
            if effective_method == "dflash2":
                base = self._cli_speculation_view()
        resolved = super(Glm5Parameters, base).resolve(args, configuration, alias, context)
        # Normalize `--mtp-draft-tokens 0` to clean target-only mode for incremental bring-up.
        if resolved.speculation is not None and resolved.speculation.draft_tokens == 0:
            resolved = resolved.without_speculation()
        elif resolved.speculation is not None and resolved.speculation.method == "dflash2":
            # TP1 Parallax uses packed verification for DFlash2 and defaults to depth-matched M <= 16
            # (explicit --speculative-token-capacity still overrides).
            if (
                getattr(args, "speculative_token_capacity", None) is None
                and resolved.speculation.token_capacity is not None
                and resolved.speculation.token_capacity > PARALLAX_SPECULATIVE_TOKEN_CAPACITY
            ):
                resolved = replace(
                    resolved,
                    speculation=replace(resolved.speculation, token_capacity=PARALLAX_SPECULATIVE_TOKEN_CAPACITY),
                )
        return resolved

    def _resolved_placement(self):
        from hyperflare_recipes.components.three_tier_moe import (
            DEFAULT_TP1_PARALLAX_COUNTS,
            DEFAULT_TP1_PARALLAX_DFLASH2_COUNTS,
            DEFAULT_TP1_PARALLAX_MOVER,
            resolve_tier_placement,
        )

        moe_layers = (*_TARGET_MOE_LAYERS, _MTP_LAYER) if self.is_legacy_mtp else _TARGET_MOE_LAYERS
        default_counts = (
            DEFAULT_TP1_PARALLAX_DFLASH2_COUNTS if self.is_dflash2 else DEFAULT_TP1_PARALLAX_COUNTS
        )
        return resolve_tier_placement(
            self.tier_placement_json,
            moe_layer_indices=moe_layers,
            num_experts=256,
            default_counts=default_counts,
            default_dynamic_mover=DEFAULT_TP1_PARALLAX_MOVER,
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.roce_ring or self.roce_chain or self.multi_host:
            raise UsageError("GLM-5 SM103 Parallax is a single-host architecture; multi-host RoCE is not supported")
        if context.world_size is not None and context.world_size != 1:
            raise UsageError("GLM-5 SM103 Parallax supports single-GPU TP1 (world_size=1) only")
        if not 1 <= self.mega_lane_clusters <= 32:
            raise UsageError("--mega-lane-clusters must be between 1 and 32")
        if self.is_legacy_mtp and self.speculation is not None and self.speculation.draft_tokens > 3:
            raise UsageError(
                "legacy L=78 MTP supports at most 3 draft tokens; use --speculative-method dflash2 for deeper blocks"
            )
        if self.draft_checkpoint is not None and not self.is_dflash2:
            raise UsageError("--draft-checkpoint requires --speculative-method dflash2 with positive draft depth")
        if self.is_dflash2:
            draft_path = self.resolved_draft_path()
            if draft_path is None or not (draft_path / "config.json").is_file():
                raise UsageError(
                    f"--speculative-method dflash2 requires a valid draft checkpoint directory with config.json"
                    f" (checked {draft_path})"
                )
        try:
            placement = self._resolved_placement()
        except Exception as error:
            raise UsageError(f"invalid --tier-placement-json: {error}") from error
        if placement.max_tier2_experts > 0:
            raise UsageError(
                "single-GPU GLM-5 Parallax requires 0 Tier-2 experts in --tier-placement-json"
            )
        if any(len(layer.tier1_hbm) == 0 for layer in placement.layers.values()):
            raise UsageError(
                "GLM-5 SM103 Parallax requires at least 1 Tier-1 HBM expert per MoE layer in --tier-placement-json"
            )

    def _estimate_hbm_bytes(
        self,
        placement,
        *,
        online_mxfp8: bool,
        is_dflash2: bool,
        is_legacy_mtp: bool,
        mega_moe: bool,
    ) -> int:
        from hyperflare_recipes.components.three_tier_moe import (
            PARALLAX_BODY_ARENA_BYTES,
            parallax_prefill_stager_bytes,
            parallax_prefill_stager_rows,
        )

        base_hbm = _RANK0_TARGET_BASE_MXFP8_BYTES if online_mxfp8 else _RANK0_TARGET_BASE_BF16_BYTES
        if is_dflash2:
            base_hbm += _DFLASH2_MXFP8_HBM_BYTES if online_mxfp8 else _DFLASH2_BF16_HBM_BYTES
        elif is_legacy_mtp:
            base_hbm += _RANK0_MTP_BASE_HBM_BYTES
        spare_experts = (
            len(placement.layers) * placement.dynamic_mover.spare_slots
            if placement.dynamic_mover.enabled
            else 0
        )
        tier1_hbm = (placement.total_tier1_experts + spare_experts) * _EXPERT_NVFP4_BYTES
        stager_rows = parallax_prefill_stager_rows(
            placement.max_tier3_experts,
            placement.max_host_experts,
            spare_slots=placement.dynamic_mover.spare_slots if placement.dynamic_mover.enabled else 0,
        )
        decode_moe_scratch = (
            (_MEGA_MOE_SCRATCH_BYTES if mega_moe else _FALLBACK_TRTLLM_DECODE_SCRATCH_BYTES)
            if placement.dynamic_mover.enabled
            else 0
        )
        # 1-buffer selective TMA stager + 128 MiB shared FlashInfer body_arena + decode MoE scratch.
        stager_hbm = (
            parallax_prefill_stager_bytes(
                stager_rows,
                hidden_size=_HIDDEN_SIZE,
                intermediate_size=_MOE_INTERMEDIATE_SIZE,
            )
            + PARALLAX_BODY_ARENA_BYTES
            + decode_moe_scratch
        )
        return base_hbm + tier1_hbm + stager_hbm

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        del context
        from hyperflare_recipes.components.three_tier_moe import (
            DEFAULT_TP1_PARALLAX_COUNTS,
            DEFAULT_TP1_PARALLAX_MOVER,
            resolve_tier_placement,
        )

        placement = self._resolved_placement()
        baseline_layers = (*_TARGET_MOE_LAYERS, _MTP_LAYER) if self.mtp_enabled else _TARGET_MOE_LAYERS
        baseline_placement = resolve_tier_placement(
            None,
            moe_layer_indices=baseline_layers,
            num_experts=256,
            default_counts=DEFAULT_TP1_PARALLAX_COUNTS,
            default_dynamic_mover=DEFAULT_TP1_PARALLAX_MOVER,
        )
        baseline_hbm = self._estimate_hbm_bytes(
            baseline_placement,
            online_mxfp8=False,
            is_dflash2=False,
            is_legacy_mtp=self.mtp_enabled,
            mega_moe=True,
        )
        target_hbm = self._estimate_hbm_bytes(
            placement,
            online_mxfp8=self.online_mxfp8.enabled,
            is_dflash2=self.is_dflash2,
            is_legacy_mtp=self.is_legacy_mtp,
            mega_moe=self.mega_moe,
        )
        return max(0, int(weights_bytes) + (target_hbm - baseline_hbm))

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        del costs, context
        return _costs(
            mtp=self.mtp_enabled,
            index_share_mtp=self.index_share_for_mtp_iteration,
            dflash2=self.is_dflash2,
        )


def inspect_replacement(metadata_dir: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate arbitrary local or Hub GlmMoeDsa NVFP4 checkpoints (e.g. GLM-5.3-NVFP4)."""
    config_path = Path(metadata_dir) / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if raw.get("model_type") != MODEL_TYPE or raw.get("architectures") != [ARCHITECTURE]:
        return None
    max_pos = int(raw.get("max_position_embeddings", replacement.context or 202752))
    aligned_ctx = max(256, (max_pos // 256) * 256)
    return replace(replacement, context=aligned_ctx)


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    del compile_forwards
    from .bootstrap import PreparationConfig, prepare_rank
    from .frontend import chat_template_asset

    if ranks is not None or plan.world_size != 1:
        raise UsageError("GLM-5 SM103 Parallax supports single-GPU TP1 (world_size=1) only")

    resolved_snapshot = Path(snapshot).resolve()
    draft_snapshot = plan.parameters.resolved_draft_path()
    # Single-GPU TP1 GB300 Parallax runs eager CUDA graph capture (compile_decoder=False), reclaiming ~8-10 GiB HBM.
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=False,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=(0,),
        minimum_pages=plan.minimum_pages,
        draft_snapshot=draft_snapshot,
    )
    config = replace(config, chat_template=chat_template_asset(resolved_snapshot, cache_dir=plan.hub_cache))
    return prepare_rank(resolved_snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="glm5",
    served_model_name="GLM-5.3",
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    mapped_host_name="Grace LPDDR5X C2C",
    # Defaults and evaluation preset bounds (HLE, SWE-bench, Terminal-Bench 2.0, Claude Code, CyberGym):
    # https://huggingface.co/zai-org/GLM-5
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        ranges={"temperature": SamplingRange(0.7, 1.0), "top_p": SamplingRange(0.95, 1.0)},
    ),
    checkpoints=(
        Checkpoint(
            alias="glm-5.3-nvfp4",
            repository="AxionML/GLM-5.3-NVFP4",
            revision="db7d7d4f8803dc8599d4e97574bb43f8a7f8a333",
            architecture=ARCHITECTURE,
            # Exact sum of the 47 safetensors shards at revision db7d7d4f8803dc8599d4e97574bb43f8a7f8a333.
            stored_bytes=464_823_042_096,
            # Default TP1 Parallax HBM footprint (134 HBM + 1 spare expert/layer across 75+1 MoE layers + stager/arena).
            device_bytes=256_151_771_392,
            # Non-HBM initially cold Grace C2C experts (122/layer) + Grace-relocated embed_tokens.
            mapped_host_bytes=198_781_698_048,
            # L=78 MTP HBM share (non-routed MTP weights + 135 HBM slots).
            draft_bytes=3_163_029_504,
            served_model_name="GLM-5.3",
        ),
    ),
    context=202752,
    page_tokens=PAGE_TOKENS,
    parameters=Glm5Parameters(
        max_concurrency=16,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=2,
            max_draft_tokens=15,
            token_capacity=64,
            packed_verification=False,
            graph_budget=None,
            method="mtp",
            supported_methods=("mtp", "dflash2"),
        ),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    ranks=MappingProxyType({
        1: _costs(mtp=True, index_share_mtp=True),
    }),
    plain_ranks=MappingProxyType({
        1: _costs(mtp=False),
    }),
)
