# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""SM120 multimodal FLARE recipe declarations for Nemotron-3.5 Embed & Rerank (1B / 8B NVFP4)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import partial
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs
from hyperflare_recipes.parameters import NativeDenseActivationsParameters

from .config import MAX_BATCH, MAX_SEQ_LEN, matches_nemotron_retrieval_config

_RECIPE_SUPPORTS_MATCHES_CONFIG = any(f.name == "matches_config" for f in fields(Recipe))


@dataclass(frozen=True)
class NemotronRetrievalParameters(RecipeParameters):
    """Preparation parameters for multimodal Nemotron-3.5 Embed & Rerank cores."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()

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
        raise ValueError("Nemotron-3.5 retrieval preparation supports one local GPU (TP=1)")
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


def _match_nemotron_retrieval(
    config_json: dict,
    *,
    mode: str,
    max_hidden: int | None = None,
    min_hidden: int | None = None,
) -> bool:
    if not matches_nemotron_retrieval_config(config_json):
        return False
    archs = [str(a) for a in (config_json.get("architectures") or ())]
    is_rerank = any("SequenceClassification" in a for a in archs)
    if (mode == "rerank") != is_rerank:
        return False
    h = int((config_json.get("text_config") or {}).get("hidden_size", 0))
    if h <= 0:
        return False
    if max_hidden is not None and h > max_hidden:
        return False
    if min_hidden is not None and h < min_hidden:
        return False
    return True


def _matcher(mode: str, max_hidden: int | None = None, min_hidden: int | None = None):
    return partial(_match_nemotron_retrieval, mode=mode, max_hidden=max_hidden, min_hidden=min_hidden)


_STATELESS_COSTS_1B = MappingProxyType({1: RankCosts(0, 0, 2 << 30)})
_STATELESS_COSTS_8B = MappingProxyType({1: RankCosts(0, 0, 4 << 30)})
_DEFAULT_SAMPLING = SamplingDefaults(
    temperature=1.0,
    top_p=1.0,
    top_k=1,
    min_p=0.0,
    repetition_penalty=1.0,
    presence_penalty=0.0,
    frequency_penalty=0.0,
)
_PARAMS = NemotronRetrievalParameters(
    max_concurrency=MAX_BATCH,
    max_concurrency_limit=MAX_BATCH,
    prefill_chunk=0,
)


EMBED_1B_RECIPE = Recipe(
    name="nemotron_3_5_embed_1b",
    served_model_name="nvidia/Nemotron-3.5-Embed-1B-NVFP4",
    sampling_defaults=_DEFAULT_SAMPLING,
    prepare=prepare,
    usage=usage,
    **({"matches_config": _matcher("embed", max_hidden=2048)} if _RECIPE_SUPPORTS_MATCHES_CONFIG else {}),
    checkpoints=(
        Checkpoint(
            alias="nemotron-3.5-embed-1b-nvfp4",
            repository="nvidia/Nemotron-3.5-Embed-1B-NVFP4",
            revision="568022c49584f4b9b596f43070ec9b1f5e7480e5",
            architecture="Mistral3Model",
            stored_bytes=1_267_625_944,
            device_bytes=1_267_625_944,
            expansion_bytes=1_800_000_000,
        ),
    ),
    context=MAX_SEQ_LEN,
    page_tokens=0,
    parameters=_PARAMS,
    verification_rows=0,
    ranks=_STATELESS_COSTS_1B,
    plain_ranks=_STATELESS_COSTS_1B,
)

RERANK_1B_RECIPE = Recipe(
    name="nemotron_3_5_rerank_1b",
    served_model_name="nvidia/Nemotron-3.5-Rerank-1B-NVFP4",
    sampling_defaults=_DEFAULT_SAMPLING,
    prepare=prepare,
    usage=usage,
    **({"matches_config": _matcher("rerank", max_hidden=2048)} if _RECIPE_SUPPORTS_MATCHES_CONFIG else {}),
    checkpoints=(
        Checkpoint(
            alias="nemotron-3.5-rerank-1b-nvfp4",
            repository="nvidia/Nemotron-3.5-Rerank-1B-NVFP4",
            revision="0f4b9b908e6ea0ae6669e9158672f899ef9fb307",
            architecture="Mistral3ForSequenceClassification",
            stored_bytes=1_393_458_208,
            device_bytes=1_393_458_208,
            expansion_bytes=1_800_000_000,
        ),
    ),
    context=MAX_SEQ_LEN,
    page_tokens=0,
    parameters=_PARAMS,
    verification_rows=0,
    ranks=_STATELESS_COSTS_1B,
    plain_ranks=_STATELESS_COSTS_1B,
)

EMBED_8B_RECIPE = Recipe(
    name="nemotron_3_5_embed_8b",
    served_model_name="nvidia/Nemotron-3.5-Embed-8B-NVFP4",
    sampling_defaults=_DEFAULT_SAMPLING,
    prepare=prepare,
    usage=usage,
    **({"matches_config": _matcher("embed", min_hidden=4096)} if _RECIPE_SUPPORTS_MATCHES_CONFIG else {}),
    checkpoints=(
        Checkpoint(
            alias="nemotron-3.5-embed-8b-nvfp4",
            repository="nvidia/Nemotron-3.5-Embed-8B-NVFP4",
            revision="4b87b4556ec5320fe8fec698c2f56c8dbd3c2040",
            architecture="Mistral3Model",
            stored_bytes=5_493_755_280,
            device_bytes=5_493_755_280,
            expansion_bytes=3_500_000_000,
        ),
    ),
    context=MAX_SEQ_LEN,
    page_tokens=0,
    parameters=_PARAMS,
    verification_rows=0,
    ranks=_STATELESS_COSTS_8B,
    plain_ranks=_STATELESS_COSTS_8B,
)

RERANK_8B_RECIPE = Recipe(
    name="nemotron_3_5_rerank_8b",
    served_model_name="nvidia/Nemotron-3.5-Rerank-8B-NVFP4",
    sampling_defaults=_DEFAULT_SAMPLING,
    prepare=prepare,
    usage=usage,
    **({"matches_config": _matcher("rerank", min_hidden=4096)} if _RECIPE_SUPPORTS_MATCHES_CONFIG else {}),
    checkpoints=(
        Checkpoint(
            alias="nemotron-3.5-rerank-8b-nvfp4",
            repository="nvidia/Nemotron-3.5-Rerank-8B-NVFP4",
            revision="b96668bf1022b52a9ea357ea118104c6327bb72d",
            architecture="Mistral3ForSequenceClassification",
            stored_bytes=5_493_790_560,
            device_bytes=5_493_790_560,
            expansion_bytes=3_500_000_000,
        ),
    ),
    context=MAX_SEQ_LEN,
    page_tokens=0,
    parameters=_PARAMS,
    verification_rows=0,
    ranks=_STATELESS_COSTS_8B,
    plain_ranks=_STATELESS_COSTS_8B,
)
