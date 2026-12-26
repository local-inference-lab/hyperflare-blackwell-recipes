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
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    param,
)

from hyperflare_recipes.parameters import (
    HybridContextParallelParameters,
    NativeDenseActivationsParameters,
)

from .config import (
    INDEX_POOLS_PER_PAGE as _INDEX_POOLS_PER_PAGE,
    INDEX_RECORD_BYTES as _INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES as _LATENT_RECORD_BYTES,
    PAGE_RECORDS as _PAGE_RECORDS,
)

# Exact architecture geometry verified against inclusionAI/Ling-3.3-flash config.json
# (revision dc830a57e4d00d675978946b7a48f33115a6af6c).
_HIDDEN_SIZE = 4096
_VOCAB_SIZE = 157_184
_HEADS = 64
_HEAD_DIM = 128
_KDA_LAYERS = 63
_MLA_LAYERS = 9
_MOE_LAYERS = 68  # 72 layers minus first_k_dense_replace (4)
_NUM_EXPERTS = 512
_CONV_HISTORY = 3
_PAGE_LAYER_BYTES = (
    _PAGE_RECORDS * _LATENT_RECORD_BYTES + _INDEX_POOLS_PER_PAGE * _INDEX_RECORD_BYTES
)
_TARGET_PAGE_BYTES = _MLA_LAYERS * _PAGE_LAYER_BYTES  # 1,587,456 B (~1.51 MiB)

# Exact total_size from inclusionAI/Ling-3.3-flash model.safetensors.index.json.
_STORED_BYTES = 566_654_500_960

# Per-rank replicated weights not sharded across TP ranks:
#   - model.word_embeddings.weight (BF16; lm_head is vocabulary-sharded)
#   - 9 CSA indexers (BF16)
#   - 9 MLA q_a_proj (FP8) + kv_a_proj_with_mqa (FP8, padded 576->640)
#   - 68 MoE routers: gate.weight stored BF16 [512, 4096] and promoted to FP32 at
#     load time (router_dtype="fp32"), plus gate.expert_bias stored/loaded FP32 [512]
_EMBEDDING_BYTES = _VOCAB_SIZE * _HIDDEN_SIZE * 2
_INDEXER_LAYER_BYTES = 2 * (
    4096 * 1536 + 128 * 4096 + 128 * 4096 + 32 * 4096 + 4 * 128 + 2 * 128
)
_MLA_QA_KVA_LAYER_BYTES = 1536 * 4096 + 640 * 4096
_ROUTER_STORED_BYTES = _MOE_LAYERS * (
    _NUM_EXPERTS * _HIDDEN_SIZE * 2 + _NUM_EXPERTS * 4
)
_ROUTER_DEVICE_BYTES = _MOE_LAYERS * (
    _NUM_EXPERTS * _HIDDEN_SIZE * 4 + _NUM_EXPERTS * 4
)
_ROUTER_PROMOTION_BYTES = _ROUTER_DEVICE_BYTES - _ROUTER_STORED_BYTES
_REPLICATED_STORED_BYTES = (
    _EMBEDDING_BYTES
    + _MLA_LAYERS * (_INDEXER_LAYER_BYTES + _MLA_QA_KVA_LAYER_BYTES)
    + _ROUTER_STORED_BYTES
)
_REPLICATED_TEXT_BYTES = (
    _EMBEDDING_BYTES
    + _MLA_LAYERS * (_INDEXER_LAYER_BYTES + _MLA_QA_KVA_LAYER_BYTES)
    + _ROUTER_DEVICE_BYTES
)

# Planning allowance for graph storage, collectives, scratch, and CUDA context per rank.
_GRAPH_BYTES = 4096 << 20

# Feasible multi-GPU topologies for 540 GiB Block-FP8 text weights.
_SUPPORTED_WORLD_SIZES = (4, 8, 16)
_SUPPORTED_DCP_SIZES = (1, 2, 4, 8, 16)
_SUPPORTED_CAPABILITIES = ((12, 0), (12, 1))
SUPPORTED_WORLD_SIZES = _SUPPORTED_WORLD_SIZES
SUPPORTED_DCP_SIZES = _SUPPORTED_DCP_SIZES
SUPPORTED_CAPABILITIES = _SUPPORTED_CAPABILITIES


def _align256(nbytes: int) -> int:
    return (nbytes + 255) & ~255


def continuation_row_bytes(world_size: int) -> int:
    """Per-request continuation state bytes on one rank in ``state_pool`` (exact 256B-aligned ``StateLayout`` match)."""
    local_heads = _HEADS // world_size
    local_width = local_heads * _HEAD_DIM
    kda_conv = _align256(3 * local_width * _CONV_HISTORY * 2)
    kda_rec = _align256(local_heads * _HEAD_DIM * _HEAD_DIM * 4)
    mla_latent_page = _align256(_PAGE_RECORDS * _LATENT_RECORD_BYTES)
    mla_index_page = _align256(_INDEX_POOLS_PER_PAGE * _INDEX_RECORD_BYTES)
    csa_tail_kv = _align256(2 * 4 * 128 * 2)
    csa_tail_pos = _align256(4 * 3 * 8)
    return (
        _KDA_LAYERS * (kda_conv + kda_rec)
        + _MLA_LAYERS * (mla_latent_page + mla_index_page + csa_tail_kv + csa_tail_pos)
        + _align256(_HIDDEN_SIZE * 2)
        + _align256(8)
    )


def _rank_costs(world_size: int) -> RankCosts:
    return RankCosts(
        state_row_bytes=continuation_row_bytes(world_size),
        page_bytes=_TARGET_PAGE_BYTES,
        graph_bytes=_GRAPH_BYTES,
        page_tokens=_PAGE_RECORDS,
    )


@dataclass(frozen=True)
class Ling33ContextParallelParameters(HybridContextParallelParameters):
    """Hybrid DCP for Ling-3.3-flash: defaults to DCP=1, enables KV sharding when --dcp-size > 1."""

    allow_disable: bool = True
    size: int | None = param(
        1,
        flag="--dcp-size",
        group="advanced options",
        metavar="N",
        value_type=int,
        choices_attr="supported_sizes",
        manifest_key="context_parallel_size",
        dict_key="context_parallel_size",
        scope=ParameterScope.DEPLOYMENT,
        default_label="1 (replicated KV)",
        help="decode context-parallel ranks per group (1 keeps KV pages replicated)",
    )
    supported_sizes: tuple[int, ...] = _SUPPORTED_DCP_SIZES
    hybrid_topologies: tuple[tuple[int, int], ...] = (
        (4, 1),
        (4, 2),
        (8, 1),
        (8, 2),
        (8, 4),
        (16, 1),
        (16, 2),
        (16, 4),
        (16, 8),
    )
    graph_credits: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = ()

    def effective_size(self, world_size: int | None) -> int:
        if not self.enabled:
            return 1
        return 1 if self.size is None else self.size

    def _effective_enabled(self, context: ParameterContext | None) -> bool:
        if not super()._effective_enabled(context):
            return False
        world = None if context is None else context.world_size
        return self.effective_size(world) > 1

    def validate(self, context: ParameterContext) -> None:
        if not self.enabled and self.size is not None and self.size > 1:
            raise UsageError(
                f"--no-context-parallel cannot be combined with --dcp-size {self.size}"
            )
        super().validate(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if not self.enabled:
            return ["--no-context-parallel"]
        if self.size is not None and self.size > 1:
            return ["--dcp-size", str(self.size)]
        return []


@dataclass(frozen=True)
class Ling33Parameters(RecipeParameters):
    """Preparation parameters for Ling-3.3-flash (supports general DCP = 1/2/4/8/16)."""

    context_parallel: Ling33ContextParallelParameters = (
        Ling33ContextParallelParameters()
    )
    native_dense_activations: NativeDenseActivationsParameters = (
        NativeDenseActivationsParameters()
    )

    def effective_dcp_size(self, world_size: int) -> int:
        """Resolved DCP degree (1 when disabled; otherwise validated divisor of world_size and 64)."""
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
        return super().adjust_rank_costs(costs, context)

    def adjust_weights_bytes(
        self, weights_bytes: int, context: ParameterContext
    ) -> int:
        if context.world_size is None or context.world_size <= 1:
            return weights_bytes + _ROUTER_PROMOTION_BYTES
        return (
            weights_bytes
            + _REPLICATED_TEXT_BYTES
            - _REPLICATED_STORED_BYTES // context.world_size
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
            raise UsageError(
                "Ling-3.3-flash speculative decoding is not supported yet; omit speculation flags"
            )
        unsupported = sorted(
            {
                gpu.capability
                for gpu in context.gpus
                if gpu.capability is not None
                and gpu.capability not in _SUPPORTED_CAPABILITIES
            }
        )
        if unsupported:
            caps = ", ".join(f"sm_{maj}{min_}" for maj, min_ in unsupported)
            raise UsageError(
                "Ling-3.3-flash requires SM120/SM121 (Blackwell) GPUs for native "
                f"Block-FP8 MoE kernels; unsupported compute capability: {caps}"
            )


def _checkpoint() -> Checkpoint:
    return Checkpoint(
        alias="ling-3.3-flash",
        repository="inclusionAI/Ling-3.3-flash",
        revision="dc830a57e4d00d675978946b7a48f33115a6af6c",
        architecture="BailingMoeV3VLForConditionalGeneration",
        stored_bytes=_STORED_BYTES,
        device_bytes=_STORED_BYTES,
        draft_bytes=0,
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
    """Prepare Ling-3.3-flash text serving graphs across 4, 8, or 16 GPUs."""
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
    )
    config = replace(
        config,
        chat_template=chat_template_asset(
            Path(snapshot).resolve(), cache_dir=plan.hub_cache
        ),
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
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    """Report realized KV pages and free device bytes per rank from ``PreparedModel.memory_report``."""
    report = prepared.memory_report
    return tuple(
        RankUsage(rank["pages"], rank["free_device_bytes"])
        for rank in report.get("ranks", (report,))
    )


_PLAIN_RANKS = MappingProxyType({w: _rank_costs(w) for w in _SUPPORTED_WORLD_SIZES})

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
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=0,
    image_bytes=0,
    speculative_methods=MappingProxyType({}),
    ranks=_PLAIN_RANKS,
    plain_ranks=_PLAIN_RANKS,
)
