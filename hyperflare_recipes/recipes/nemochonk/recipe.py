# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualified checkpoints, parameters, serving ranges, and memory costs for NemoChonk (Mistral 5)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.parameters import (
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    StreamOverlapParameters,
)

# Exact 256-byte-aligned continuation state row and 64-token page costs verified from pool.py:
# - Nano (32 GDP H=24, 8 Sparse MQA + 1 MTP): plain row 28,754,176 B / page 337,920 B;
#   MTP row 28,902,144 B / page 411,904 B.
# - Flash (40 GDP H=40, 12 Sparse MQA + 1 MTP): plain row 59,705,600 B / page 506,880 B;
#   MTP row 59,853,568 B / page 580,864 B.
_NANO_GRAPH_BYTES = 4096 << 20
_FLASH_GRAPH_BYTES = 6144 << 20
# Vision tower + upload/scratch VRAM and per-slot feature arena costs:
# - Nano keeps 3.34 GB BF16 Pixtral weights on GPU (+~180 MB scratch/uploads); slot = 12100*3072*2 B.
# - Flash stages 3.39 GB Pixtral weights from Grace host RAM (~300 MB GPU staging/scratch); slot = 12100*5632*2 B.
_NANO_VISION_BYTES = 3_520_000_000
_NANO_VISION_SLOT_BYTES = 12100 * 3072 * 2
_FLASH_VISION_BYTES = 300_000_000
_FLASH_VISION_SLOT_BYTES = 12100 * 5632 * 2


@dataclass(frozen=True)
class NemoChonkParameters(RecipeParameters):
    """Preparation parameters for NemoChonk Nano (95B-A7B) and Flash (422B-A24B)."""

    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(
        encoding="csf",
        implicit_default=True,
    )
    embedding_storage: str = param(
        "auto",
        flag="--embedding-table-storage",
        choices=("auto", "device", "ram"),
        group="memory options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="auto (ram for Flash, device for Nano)",
        help="place tok_embeddings on GPU device memory or Grace mapped-host RAM (saves 2.75 GiB on Flash)",
        status_label=lambda v: f"embeddings {v}" if v != "auto" else None,
    )
    vision_storage: str = param(
        "auto",
        flag="--vision-storage",
        choices=("auto", "device", "ram"),
        group="memory options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="auto (ram for Flash, device for Nano)",
        help="place Pixtral vision weights on GPU device memory or Grace mapped-host RAM (saves 3.16 GiB on Flash)",
        status_label=lambda v: f"vision {v}" if v != "auto" else None,
    )
    dense_quantization: str = param(
        "mxfp8-gdp",
        flag="--dense-quantization",
        choices=("checkpoint", "mxfp8", "mxfp8-gdp"),
        group="quantization options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="mxfp8-gdp",
        help=(
            "dense projection precision: mxfp8-gdp (default; quantize MQA, Dense FFN, Shared, MTP, "
            "and GDP q/k/v/gate input and wo output projections to MXFP8 while keeping decay/beta BF16), "
            "mxfp8 (quantize MQA, Dense FFN, Shared, and MTP dense projections to MXFP8), or "
            "checkpoint (native BF16 on Flash, MXFP8 on Nano)"
        ),
        status_label=lambda v: f"dense {v}" if v != "mxfp8-gdp" else None,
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
    """Prepare a single-GPU SM103 NemoChonk model package."""
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.world_size != 1:
        raise ValueError("NemoChonk SM103 preparation currently supports single-GPU (TP1) ranks")
    if ranks is not None:
        raise ValueError("Single-rank NemoChonk preparation does not use multi-host rendezvous")

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=(0,),
    )
    return prepare_rank(
        snapshot, config, rank=0, progress=progress, core_storage=core_storage
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(
        RankUsage(rank["pages"], rank["free_device_bytes"])
        for rank in report.get("ranks", (report,))
    )


_NANO_CHECKPOINT = Checkpoint(
    alias="nemochonk-nano-95b",
    repository="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    revision="main",
    architecture="MistralLarge5ForCausalLM",
    served_model_name="NemoChonk-Nano-95B-A7B-Preview",
    stored_bytes=63_290_582_542,
    # Text + MTP with MXFP8 dense + GDP projections and 6.00x lossless 1-bit CSF scales:
    # measured ~55.6 GB device weights on GB300; resident Pixtral vision (+3.34 GB) is via RankCosts.vision_bytes.
    device_bytes=58_546_000_000,
    draft_bytes=1_878_470_656,
    scale_compressed_device_bytes={"csf": 55_600_000_000},
    ranks={
        1: RankCosts(
            28_838_656,
            380_160,
            _NANO_GRAPH_BYTES,
            vision_bytes=_NANO_VISION_BYTES,
            vision_slot_bytes=_NANO_VISION_SLOT_BYTES,
        )
    },
    plain_ranks={
        1: RankCosts(
            28_754_176,
            337_920,
            _NANO_GRAPH_BYTES,
            vision_bytes=_NANO_VISION_BYTES,
            vision_slot_bytes=_NANO_VISION_SLOT_BYTES,
        )
    },
)

_FLASH_CHECKPOINT = Checkpoint(
    alias="nemochonk-flash-422b",
    repository="mistralai/NemoChonk-Flash-422B-A24B-Preview",
    revision="main",
    architecture="MistralLarge5ForCausalLM",
    served_model_name="NemoChonk-Flash-422B-A24B-Preview",
    stored_bytes=258_266_030_870,
    # Text + MTP raw BF16+MXFP4 = 254.86 GB; with 5.29x lossless CSF (-10.57 GB),
    # default mxfp8-gdp dense+GDP quantization (-12.4 GB), Grace mapped-host tok_embeddings (-2.95 GB),
    # and Grace mapped-host vision weights (3.39 GB in host RAM, ~0.30 GB GPU staging/scratch),
    # device weights stay ~228.5 GB (~212.8 GiB, ~218.1 GiB total GPU loaded).
    device_bytes=254_863_154_774,
    draft_bytes=6_521_661_952,
    scale_compressed_device_bytes={"csf": 230_000_000_000},
    ranks={
        1: RankCosts(
            59_790_080,
            549_120,
            _FLASH_GRAPH_BYTES,
            vision_bytes=_FLASH_VISION_BYTES,
            vision_slot_bytes=_FLASH_VISION_SLOT_BYTES,
        )
    },
    plain_ranks={
        1: RankCosts(
            59_705_600,
            506_880,
            _FLASH_GRAPH_BYTES,
            vision_bytes=_FLASH_VISION_BYTES,
            vision_slot_bytes=_FLASH_VISION_SLOT_BYTES,
        )
    },
)


def _match_nemochonk_metadata(metadata: Path) -> Checkpoint | None:
    """Identify NemoChonk Nano or Flash checkpoints from Mistral ``params.json`` structure."""
    params_path = metadata / "params.json"
    if not params_path.is_file():
        return None
    try:
        raw = json.loads(params_path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    if not all(key in raw for key in ("hybrid_layer_pattern", "dsa", "gdp", "moe", "mtp", "residual")):
        return None
    residual = raw.get("residual")
    if not isinstance(residual, dict) or not isinstance(residual.get("wide_residual"), dict):
        return None
    dim = raw.get("dim")
    return _FLASH_CHECKPOINT if isinstance(dim, int) and dim >= 4096 else _NANO_CHECKPOINT


RECIPE = Recipe(
    name="nemochonk",
    served_model_name="NemoChonk-Nano-95B-A7B-Preview",
    prepare=prepare,
    usage=usage,
    # Verified against both Nano and Flash model cards (README.md: "Recommended sampling:
    # temperature=1.0, top_p=1.0 and min_p=0.005").
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.005,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(_NANO_CHECKPOINT, _FLASH_CHECKPOINT),
    context=1048576,
    page_tokens=64,
    verification_rows=0,
    parameters=NemoChonkParameters(
        max_concurrency=64,
        max_concurrency_limit=64,
        prefill_chunk=8192,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=256,
            packed_verification=False,
            graph_budget=64,
        ),
        prompt_logprobs=PromptLogprobsParameters(),
        vision=VisionParameters(),
    ),
    benchmark_world_sizes=(1,),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                28_838_656,
                380_160,
                _NANO_GRAPH_BYTES,
                vision_bytes=_NANO_VISION_BYTES,
                vision_slot_bytes=_NANO_VISION_SLOT_BYTES,
            )
        }
    ),
    plain_ranks=MappingProxyType(
        {
            1: RankCosts(
                28_754_176,
                337_920,
                _NANO_GRAPH_BYTES,
                vision_bytes=_NANO_VISION_BYTES,
                vision_slot_bytes=_NANO_VISION_SLOT_BYTES,
            )
        }
    ),
)
