# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo checkpoint declarations and Pure-TP preparation entry points."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import ParameterScope, PromptLogprobsParameters, RecipeParameters, SpeculationParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertParallelParameters,
    ExpertScaleCompressionParameters,
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
)

DSPARK_WEIGHT_BYTES = 6_476_228_114
# Measured lossless CSF (csf_32x2_v1 / compact 1-bit) scale savings on Ergo MXFP4 TP8:
# 63 MoE layers x ~50.88 MB/layer/rank x 8 ranks = ~25.64 GB (~23.88 GiB) cluster-wide;
# conservatively advertise 24 GB (~22.35 GiB) savings for capacity planning.
ERGO_MXFP4_CSF_SAVED_BYTES = 24_000_000_000

# Amazon-FMR/Ergo's Hugging Face model card and AWS Bedrock model card publish no
# sampling parameters or ranges. Defaults follow Amazon-FMR/Ergo
# generation_config.json (revision 5700ec7df58ec686f71aff5705e640c03aa530f9) and
# the SGLang Ergo cookbook (https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo);
# unspecified filters are disabled and penalties are neutral.
SAMPLING_DEFAULTS = SamplingDefaults(temperature=1.0, top_p=0.99, top_k=-1)


@dataclass(frozen=True)
class ErgoParameters(RecipeParameters):
    """Preparation parameters for Amazon-FMR/Ergo checkpoints."""

    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        nvfp4_global_page_bytes=((4, 1_048_576), (8, 524_288), (16, 524_288)),
    )
    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_parallel: ExpertParallelParameters = ExpertParallelParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters()
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("mxfp8", "nvfp4"),
        draft_body_choices=("mxfp8",),
        draft_body_methods=(None,),
        markov_head_choices=("fp8",),
    )
    mxfp8_projections: bool = param(
        False,
        flag="--mxfp8-projections",
        manifest_key="mxfp8_projections",
        dict_key="mxfp8_projections",
        scope=ParameterScope.TARGET_WEIGHT,
        group="advanced options",
        help="quantize BF16 attention, shared-expert, and dense-MLP linear weights to MXFP8 at load time",
        status_label=lambda v: "MXFP8 dense projections" if v else None,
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
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank
    from .dspark_config import DRAFT_DIRECTORY, DSPARK_ALLOW_PATTERNS, DSPARK_REPOSITORY, DSPARK_REVISION

    draft_checkpoint = None
    draft_is_embedded = False
    if plan.speculation is not None:
        from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

        local_draft = Path(snapshot) / DRAFT_DIRECTORY
        if has_draft_checkpoint_files(local_draft, allow_sharded=True):
            draft_checkpoint = str(local_draft)
            draft_is_embedded = True
        else:
            from huggingface_hub import snapshot_download

            draft_checkpoint = snapshot_download(
                DSPARK_REPOSITORY,
                revision=DSPARK_REVISION,
                cache_dir=plan.hub_cache,
                allow_patterns=DSPARK_ALLOW_PATTERNS,
            )

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        draft_checkpoint=draft_checkpoint,
        draft_is_embedded=draft_is_embedded,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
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
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


# FP8 E4M3 hybrid KV rank costs:
# - 48 sliding layers (512 tokens, local KV heads, head_dim=128, K+V FP8)
# - 16 global layers (128-token pages, local KV heads, head_dim=128, K+V FP8)
#   plus one partial page per slot, 16 KiB last_hidden, and 8 B consumed_tokens, page-aligned.
_ERGO_PLAIN_RANKS = MappingProxyType({
    4: RankCosts(13_664_256, 1_048_576, 3 << 30),
    8: RankCosts(6_848_512, 524_288, 3 << 30),
    16: RankCosts(6_848_512, 524_288, 3 << 30),
})

# With Amazon-FMR/Ergo-dspark: adds 5 BF16 paged layers (128 tokens, local KV heads, head_dim=128, K+V BF16)
# to each physical KV page and its partial-page slot in continuation rows (+655,360 B at TP4, +327,680 B at TP8/16).
_ERGO_DSPARK_RANKS = MappingProxyType({
    4: RankCosts(14_319_616, 1_703_936, 3 << 30),
    8: RankCosts(7_176_192, 851_968, 3 << 30),
    16: RankCosts(7_176_192, 851_968, 3 << 30),
})


RECIPE = Recipe(
    name="ergo",
    served_model_name="Amazon-Ergo",
    sampling_defaults=SAMPLING_DEFAULTS,
    prepare=prepare,
    usage=usage,
    checkpoints=(
        Checkpoint(
            alias="ergo",
            repository="Amazon-FMR/Ergo",
            revision="5700ec7df58ec686f71aff5705e640c03aa530f9",
            architecture="ErgoForCausalLM",
            stored_bytes=625_993_710_592,
            device_bytes=625_993_710_592 + DSPARK_WEIGHT_BYTES,
            scale_compressed_device_bytes={
                "csf": 625_993_710_592 - ERGO_MXFP4_CSF_SAVED_BYTES + DSPARK_WEIGHT_BYTES,
            },
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES,
        ),
        Checkpoint(
            alias="ergo-mxfp8",
            repository="Amazon-FMR/Ergo-mxfp8",
            revision="badd2eca7a6b08fac13d11766c3b207084f7737c",
            architecture="ErgoForCausalLM",
            stored_bytes=1_171_460_423_680,
            device_bytes=1_171_460_423_680 + DSPARK_WEIGHT_BYTES,
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES,
        ),
    ),
    context=1048576,
    page_tokens=128,
    verification_rows=0,
    parameters=ErgoParameters(
        max_concurrency=8,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=8,
            max_draft_tokens=8,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
        ),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    ranks=_ERGO_DSPARK_RANKS,
    plain_ranks=_ERGO_PLAIN_RANKS,
)
