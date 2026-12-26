# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch-free FLARE recipe declaration for inclusionAI/Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    RecipeParameters,
    ParameterContext,
    PromptLogprobsParameters,
    SpeculationParameters,
    VisionParameters,
)

from hyperflare_recipes.parameters import HybridContextParallelParameters

# Exact architecture geometry verified against inclusionAI/Ling-3.3-flash config.json
# (revision dc830a57e4d00d675978946b7a48f33115a6af6c).
_HIDDEN_SIZE = 4096
_VOCAB_SIZE = 157_184
_HEADS = 64
_HEAD_DIM = 128
_KDA_LAYERS = 63
_MLA_LAYERS = 9
_CONV_HISTORY = 3
_PAGE_RECORDS = 256
_INDEX_POOLS_PER_PAGE = 64

# Each CSA Sparse MLA layer stores 256 packed 656-byte GLM_NSA records
# (512 FP8 E4M3 latent + 16 B inline FP32 scales + 128 B BF16 RoPE)
# and 64 C4-pooled FP8 index records (132 B each) per logical rank page.
_LATENT_RECORD_BYTES = 656
_DSPARK_SWA_RECORD_BYTES = 576 * 2
_INDEX_RECORD_BYTES = 132
_PAGE_LAYER_BYTES = (
    _PAGE_RECORDS * _LATENT_RECORD_BYTES + _INDEX_POOLS_PER_PAGE * _INDEX_RECORD_BYTES
)
_TARGET_PAGE_BYTES = _MLA_LAYERS * _PAGE_LAYER_BYTES  # 1,587,456 B (~1.51 MiB)

# Exact total_size from inclusionAI/Ling-3.3-flash model.safetensors.index.json.
_STORED_BYTES = 566_654_500_960

# Per-rank replicated weights not sharded across TP ranks:
#   - model.word_embeddings.weight (BF16, lm_head is vocabulary-sharded)
#   - 9 CSA indexers (BF16)
#   - 9 MLA q_a_proj (FP8) + kv_a_proj_with_mqa (FP8, padded 576->640)
#   - model.visual + linear_proj (BF16, ~450 MiB when vision enabled)
_EMBEDDING_BYTES = _VOCAB_SIZE * _HIDDEN_SIZE * 2
_INDEXER_LAYER_BYTES = 2 * (
    4096 * 1536 + 128 * 4096 + 128 * 4096 + 32 * 4096 + 4 * 128 + 2 * 128
)
_MLA_QA_KVA_LAYER_BYTES = 1536 * 4096 + 640 * 4096
_VISION_BYTES = 472_000_000
_REPLICATED_TEXT_BYTES = _EMBEDDING_BYTES + _MLA_LAYERS * (
    _INDEXER_LAYER_BYTES + _MLA_QA_KVA_LAYER_BYTES
)

# Companion inclusionAI/Ling-3.3-flash-dspark draft model (3 BF16 SWA=2048 MLA + 128-expert MoE layers).
DSPARK_REPOSITORY = "inclusionAI/Ling-3.3-flash-dspark"
DSPARK_REVISION = "209b980dcb8f20f130dabf04f279fdb4ecfe6f0c"
DSPARK_STORED_BYTES = 12_857_353_806
_DSPARK_SWA_WINDOW = 2048
_DSPARK_LAYERS = 3
_DSPARK_STATE_BYTES = (
    _DSPARK_LAYERS * _DSPARK_SWA_WINDOW * _DSPARK_SWA_RECORD_BYTES
    + _DSPARK_LAYERS * _HIDDEN_SIZE * 2
)

# Planning allowance for graph storage, collectives, scratch, and CUDA context per rank.
_GRAPH_BYTES = 4096 << 20

_SUPPORTED_WORLD_SIZES = (1, 2, 4, 8, 16)
_SUPPORTED_DCP_SIZES = (1, 2, 4, 8, 16)
SUPPORTED_WORLD_SIZES = _SUPPORTED_WORLD_SIZES
SUPPORTED_DCP_SIZES = _SUPPORTED_DCP_SIZES


def _align256(nbytes: int) -> int:
    return (nbytes + 255) & ~255


def continuation_row_bytes(world_size: int, *, speculating: bool = False) -> int:
    """Per-request continuation state bytes on one rank in ``state_pool`` (exact 256B-aligned ``StateLayout`` match)."""
    local_heads = _HEADS // world_size
    local_width = local_heads * _HEAD_DIM
    kda_conv = _align256(3 * local_width * _CONV_HISTORY * 2)
    kda_rec = _align256(local_heads * _HEAD_DIM * _HEAD_DIM * 4)
    mla_latent_page = _align256(_PAGE_RECORDS * _LATENT_RECORD_BYTES)
    mla_index_page = _align256(64 * 132)
    csa_tail_kv = _align256(2 * 4 * 128 * 2)
    csa_tail_pos = _align256(4 * 3 * 8)
    total = (
        _KDA_LAYERS * (kda_conv + kda_rec)
        + _MLA_LAYERS * (mla_latent_page + mla_index_page + csa_tail_kv + csa_tail_pos)
        + _align256(_HIDDEN_SIZE * 2)
        + _align256(8)
        + _align256(8)
    )
    if speculating:
        total += (
            _align256(3 * 2048 * 576 * 2)
            + _align256(3 * _HIDDEN_SIZE * 2)
            + _align256(4)
        )
    return total


def _rank_costs(world_size: int, *, speculating: bool = False) -> RankCosts:
    return RankCosts(
        state_row_bytes=continuation_row_bytes(world_size, speculating=speculating),
        page_bytes=_TARGET_PAGE_BYTES,
        graph_bytes=_GRAPH_BYTES,
        page_tokens=_PAGE_RECORDS,
    )


@dataclass(frozen=True)
class Ling33Parameters(RecipeParameters):
    """Preparation parameters for Ling-3.3-flash (supports general DCP = 1/2/4/8/16 and DSpark)."""

    context_parallel: HybridContextParallelParameters = HybridContextParallelParameters(
        enabled=False,
        allow_disable=True,
        supported_sizes=_SUPPORTED_DCP_SIZES,
        hybrid_topologies=(
            (2, 1),
            (4, 1),
            (4, 2),
            (8, 1),
            (8, 2),
            (8, 4),
            (16, 1),
            (16, 2),
            (16, 4),
            (16, 8),
        ),
    )

    def effective_dcp_size(self, world_size: int) -> int:
        """Resolved DCP degree (1 when disabled; otherwise validated divisor of world_size and 64)."""
        if not self.context_parallel.enabled:
            return 1
        dcp = self.context_parallel.effective_size(world_size)
        if (
            dcp not in _SUPPORTED_DCP_SIZES
            or world_size % dcp != 0
            or _HEADS % dcp != 0
        ):
            raise UsageError(
                f"Ling-3.3-flash --dcp-size={dcp} must be in {_SUPPORTED_DCP_SIZES} "
                f"and divide both world_size={world_size} and num_attention_heads={_HEADS}"
            )
        return dcp

    def adjust_rank_costs(
        self, costs: RankCosts, context: ParameterContext
    ) -> RankCosts:
        if context.world_size is None:
            return costs
        dcp = self.effective_dcp_size(context.world_size)
        return replace(costs, page_tokens=_PAGE_RECORDS * dcp)

    def adjust_weights_bytes(
        self, weights_bytes: int, context: ParameterContext
    ) -> int:
        if context.world_size is None or context.world_size <= 1:
            return weights_bytes
        replicated = _REPLICATED_TEXT_BYTES + (
            0
            if (self.vision is not None and self.vision.language_model_only)
            else _VISION_BYTES
        )
        return (
            weights_bytes
            + ((context.world_size - 1) * replicated) // context.world_size
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if context.world_size is not None:
            if context.world_size not in _SUPPORTED_WORLD_SIZES:
                raise UsageError(
                    f"Ling-3.3-flash requires world_size in {_SUPPORTED_WORLD_SIZES}, "
                    f"got {context.world_size}"
                )
            self.effective_dcp_size(context.world_size)
        if self.speculation is not None:
            if self.speculation.method not in (None, "dspark"):
                raise UsageError(
                    f"Ling-3.3-flash supports --speculative-method dspark, got {self.speculation.method!r}"
                )


def _checkpoint() -> Checkpoint:
    return Checkpoint(
        alias="ling-3.3-flash",
        repository="inclusionAI/Ling-3.3-flash",
        revision="dc830a57e4d00d675978946b7a48f33115a6af6c",
        architecture="BailingMoeV3VLForConditionalGeneration",
        stored_bytes=_STORED_BYTES,
        device_bytes=_STORED_BYTES + DSPARK_STORED_BYTES,
        draft_bytes=DSPARK_STORED_BYTES,
    )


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
    """Prepare Ling-3.3-flash text/multimodal serving graphs across 1..16 GPUs."""
    from ignition.preparation.bootstrap import common_preparation_kwargs
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare_rank
    from .frontend import chat_template_asset

    prep_kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    config = PreparationConfig(
        **prep_kwargs,
        devices=(
            tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size
        ),
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        chat_template=chat_template_asset(
            Path(snapshot).resolve(), cache_dir=plan.hub_cache
        ),
        dspark_snapshot=getattr(plan, "draft_snapshot", None),
    )
    if plan.world_size == 1:
        return prepare_rank(
            snapshot,
            config,
            rank=0,
            group=None,
            progress=progress,
            core_storage=core_storage,
        )
    return prepare_group(
        snapshot,
        config,
        prepare_rank=prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
    )


def usage(prepared):
    """Report realized KV pages and free device bytes per rank from ``PreparedModel.memory_report``."""
    report = prepared.memory_report
    return tuple(
        RankUsage(rank["pages"], rank["free_device_bytes"])
        for rank in report.get("ranks", (report,))
    )


_PLAIN_RANKS = MappingProxyType(
    {w: _rank_costs(w, speculating=False) for w in _SUPPORTED_WORLD_SIZES}
)
_SPEC_RANKS = MappingProxyType(
    {w: _rank_costs(w, speculating=True) for w in _SUPPORTED_WORLD_SIZES}
)

RECIPE = Recipe(
    name="ling33",
    served_model_name="Ling-3.3-flash",
    prepare=prepare,
    usage=usage,
    # Verified against inclusionAI/Ling-3.3-flash README.md model card.
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20),
    checkpoints=(_checkpoint(),),
    context=1_048_576,
    page_tokens=_PAGE_RECORDS,
    parameters=Ling33Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        # block_size = 5 consists of 1 anchor token + 4 draft tokens.
        speculation=SpeculationParameters(
            draft_tokens=4,
            max_draft_tokens=4,
            token_capacity=128,
            packed_verification=True,
            supported_methods=("dspark",),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    speculative_methods=MappingProxyType(
        {
            "dspark": SpeculativeMethod(
                _SPEC_RANKS,
                draft_bytes=DSPARK_STORED_BYTES,
                label="DSpark",
                mixed_prefill=False,
            ),
        }
    ),
    ranks=_SPEC_RANKS,
    plain_ranks=_PLAIN_RANKS,
)
