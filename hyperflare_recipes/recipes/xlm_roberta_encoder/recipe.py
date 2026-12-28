# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 Flare recipe declarations for BGE-M3 (embedder) and BGE-Reranker-v2-M3 (cross-encoder)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import OnlineMXFP8Parameters

from .config import MAX_BATCH, matches_xlmr_encoder_config

# Lossless BF16 weights (~1.14 GiB) + shared activation scratch (~0.45 GiB);
# opt-in --online-mxfp8 packs all 96 transformer projections into SM120 MXFP8 (~1.29 GiB total).
_DEVICE_BYTES_BF16 = 1_800_000_000
_DEVICE_BYTES_MXFP8_FP8ATTN = 1_500_000_000
_DEVICE_BYTES_MXFP8_BF16ATTN = 1_550_000_000
_STORED_BYTES = 2_300_000_000
_RECIPE_SUPPORTS_MATCHES_CONFIG = any(f.name == "matches_config" for f in fields(Recipe))


@dataclass(frozen=True)
class XlmrEncoderParameters(RecipeParameters):
    """Preparation parameters for stateless XLM-RoBERTa-Large encoder and reranker cores."""

    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        supported_scopes=("mxfp8-fp8attn", "mxfp8"),
        default_scope="mxfp8-fp8attn",
    )

    def validate(self, context: ParameterContext) -> None:
        if self.speculation is not None:
            raise UsageError(f"{context.alias}: speculative decoding is not supported")
        super().validate(context)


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
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("XLM-RoBERTa-Large encoder preparation supports one local GPU (TP=1)")
    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(0, prepared.memory_report["free_device_bytes"]),)


def _match_embed(config_json: dict) -> bool:
    if not matches_xlmr_encoder_config(config_json):
        return False
    archs = config_json.get("architectures") or []
    return not any("SequenceClassification" in str(a) for a in archs)


def _match_rerank(config_json: dict) -> bool:
    if not matches_xlmr_encoder_config(config_json):
        return False
    archs = config_json.get("architectures") or []
    return any("SequenceClassification" in str(a) for a in archs)


_STATELESS_COSTS = MappingProxyType({
    1: RankCosts(0, 0, 1 << 30),
})
_DEFAULT_SAMPLING = SamplingDefaults(
    temperature=1.0,
    top_p=1.0,
    top_k=1,
    min_p=0.0,
    repetition_penalty=1.0,
    presence_penalty=0.0,
    frequency_penalty=0.0,
)


EMBED_RECIPE = Recipe(
    name="bge_m3",
    served_model_name="BAAI/bge-m3",
    sampling_defaults=_DEFAULT_SAMPLING,
    prepare=prepare,
    usage=usage,
    **({"matches_config": _match_embed} if _RECIPE_SUPPORTS_MATCHES_CONFIG else {}),
    checkpoints=(
        Checkpoint(
            alias="bge-m3",
            repository="BAAI/bge-m3",
            revision="5617a9f61b028005a4858fdac845db406aefb181",
            architecture="XLMRobertaModel",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES_BF16,
            expansion_bytes=512 << 20,
        ),
    ),
    context=8192,
    page_tokens=0,
    parameters=XlmrEncoderParameters(
        max_concurrency=MAX_BATCH,
        max_concurrency_limit=MAX_BATCH,
        prefill_chunk=0,
    ),
    verification_rows=0,
    ranks=_STATELESS_COSTS,
    plain_ranks=_STATELESS_COSTS,
)

RERANK_RECIPE = Recipe(
    name="bge_reranker_v2_m3",
    served_model_name="BAAI/bge-reranker-v2-m3",
    sampling_defaults=_DEFAULT_SAMPLING,
    prepare=prepare,
    usage=usage,
    **({"matches_config": _match_rerank} if _RECIPE_SUPPORTS_MATCHES_CONFIG else {}),
    checkpoints=(
        Checkpoint(
            alias="bge-reranker-v2-m3",
            repository="BAAI/bge-reranker-v2-m3",
            revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
            architecture="XLMRobertaForSequenceClassification",
            stored_bytes=_STORED_BYTES,
            device_bytes=_DEVICE_BYTES_BF16,
            expansion_bytes=512 << 20,
        ),
    ),
    context=8192,
    page_tokens=0,
    parameters=XlmrEncoderParameters(
        max_concurrency=MAX_BATCH,
        max_concurrency_limit=MAX_BATCH,
        prefill_chunk=0,
    ),
    verification_rows=0,
    ranks=_STATELESS_COSTS,
    plain_ranks=_STATELESS_COSTS,
)
