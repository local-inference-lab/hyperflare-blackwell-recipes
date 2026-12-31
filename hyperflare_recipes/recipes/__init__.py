# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Official model recipes and their checkpoint catalog."""

from pathlib import Path

from ignition.declaration import Checkpoint, Recipe
from ignition.registry import (  # noqa: F401
    ResolvedModel,
    _csf_container,
    _csf_stored_bytes,
    _hub_metadata,
    _replacement,
    _snapshot_cached,
    _stored_bytes,
    aliases as _aliases,
    resolve as _resolve,
    snapshot_directory,
)


def recipes() -> tuple[Recipe, ...]:
    from .deepseek4.recipe import RECIPE as deepseek4
    from .deepseek41.recipe import RECIPE as deepseek41
    from .ergo.recipe import RECIPE as ergo
    from .ergo_parallax.recipe import RECIPE as ergo_parallax
    from .gemma4.recipe import RECIPE as gemma4
    from .glm53.recipe import RECIPE as glm53
    from .glm54.recipe import RECIPE as glm54
    from .ling33.recipe import RECIPE as ling33
    from .qwen38.recipe import QWEN4_35B_RECIPE as qwen4_35b, RECIPE as qwen38
    from .qwen38_dense.recipe import (
        QWEN35_08B_RECIPE as qwen35_08b,
        QWEN35_9B_RECIPE as qwen35_9b,
        QWEN35_DENSE_RECIPE as qwen35_dense,
        RECIPE as qwen38_dense,
    )
    from .mimo_v2.recipe import RECIPE as mimo_v2
    from .kimi3.recipe import RECIPE as kimi3
    from .kimi31.recipe import RECIPE as kimi31
    from .step5.recipe import RECIPE as step5
    from .nemotron_h.recipe import RECIPE as nemotron_h
    from .minimax_m3.recipe import RECIPE as minimax_m3
    from .muse_glimmer.recipe import RECIPE as muse_glimmer
    from .muse_spark.recipe import RECIPE as muse_spark
    from .inkling2.recipe import RECIPE as inkling2
    from .inkling2.recipe import MINI_RECIPE as inkling2_mini
    from .inkling2_parallax.recipe import RECIPE as inkling2_parallax
    from .mistral5.recipe import RECIPE as mistral5
    from .dots_ocr.recipe import RECIPE as dots_ocr
    from .ovis_ocr3.recipe import RECIPE as ovis_ocr3
    from .nemotron_parse.recipe import RECIPE as nemotron_parse
    from .voxtral.recipe import RECIPE as voxtral
    from .nemotron_retrieval.recipe import (
        EMBED_1B_RECIPE as nemotron_embed_1b,
        EMBED_8B_RECIPE as nemotron_embed_8b,
        RERANK_1B_RECIPE as nemotron_rerank_1b,
        RERANK_8B_RECIPE as nemotron_rerank_8b,
    )

    return (qwen38, qwen38_dense, glm53, deepseek41, deepseek4, mimo_v2, kimi3, kimi31, step5,
            nemotron_h, minimax_m3, gemma4, muse_glimmer, muse_spark, inkling2_mini,
            inkling2, inkling2_parallax, ergo, qwen4_35b, ergo_parallax, mistral5, qwen35_dense, qwen35_9b, qwen35_08b,
            dots_ocr, ovis_ocr3, nemotron_parse, glm54, ling33, voxtral,
            nemotron_embed_1b, nemotron_rerank_1b, nemotron_embed_8b, nemotron_rerank_8b)


def aliases() -> tuple[str, ...]:
    return _aliases(recipes())


def resolve(model: str, hub_cache: Path | None = None) -> ResolvedModel:
    return _resolve(model, hub_cache, recipes=recipes())
