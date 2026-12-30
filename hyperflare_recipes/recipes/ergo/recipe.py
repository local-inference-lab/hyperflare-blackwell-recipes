# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo checkpoint declarations and Pure-TP preparation entry points."""

from dataclasses import dataclass, replace
from hashlib import file_digest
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
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
)

DSPARK_WEIGHT_BYTES = 6_476_228_114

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
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a safetensors sidecar for attention and shared-expert outputs, scaled per request by "
             "core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    draft_checkpoint: str | None = param(
        None,
        flag="--draft-checkpoint",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        help="path to a local DSpark draft checkpoint directory (BF16 or EXL3)",
        status_label=lambda v: f"draft ({Path(v).name})" if v else None,
    )

    def __post_init__(self):
        if self.steering_sidecar is not None and (
            not isinstance(self.steering_sidecar, str) or not self.steering_sidecar.strip()
        ):
            raise ValueError("steering_sidecar must be None or a non-empty path string")
        if self.draft_checkpoint is not None and (
            not isinstance(self.draft_checkpoint, str) or not self.draft_checkpoint.strip()
        ):
            raise ValueError("draft_checkpoint must be None or a non-empty path string")

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.steering_sidecar is not None and not Path(self.steering_sidecar).expanduser().is_file():
            raise UsageError(f"--steering-sidecar file does not exist: {self.steering_sidecar}")
        if self.draft_checkpoint is not None:
            if self.speculation is None:
                raise UsageError("--draft-checkpoint requires enabled speculation")
            from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

            draft_dir = Path(self.draft_checkpoint).expanduser()
            if not has_draft_checkpoint_files(draft_dir, allow_sharded=True):
                raise UsageError(f"--draft-checkpoint is missing config.json or safetensors in: {draft_dir}")

    def manifest_parameters(self, context: ParameterContext):
        entries = super().manifest_parameters(context)
        if self.steering_sidecar is not None:
            path = Path(self.steering_sidecar).expanduser()
            try:
                with path.open("rb") as sidecar:
                    digest = file_digest(sidecar, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --steering-sidecar file {path}: {exc}") from exc
            entries.append(("ergo.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        return entries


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
    draft_allow_hub_fallback = True
    if plan.speculation is not None:
        from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

        override = getattr(plan.parameters, "draft_checkpoint", None)
        local_draft = Path(snapshot) / DRAFT_DIRECTORY
        if override is not None:
            draft_checkpoint = str(Path(override).expanduser().resolve())
            draft_is_embedded = False
            draft_allow_hub_fallback = False
        elif has_draft_checkpoint_files(local_draft, allow_sharded=True):
            draft_checkpoint = str(local_draft)
            draft_is_embedded = True
            draft_allow_hub_fallback = False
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
        draft_allow_hub_fallback=draft_allow_hub_fallback,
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


def _ergoq2_shard_names(snapshot: Path) -> tuple[str, ...] | None:
    from .exl3 import ergoq2_shard_names

    return ergoq2_shard_names(snapshot)


def _inspect_exl3_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    from .exl3 import estimate_ergo_exl3_bytes, load_ergo_exl3_config_dict

    raw = load_ergo_exl3_config_dict(metadata)
    if raw is None:
        return None
    estimate = estimate_ergo_exl3_bytes(raw, snapshot=metadata, draft_bytes=DSPARK_WEIGHT_BYTES)
    return replace(
        replacement,
        device_bytes=estimate.device_bytes,
        draft_bytes=DSPARK_WEIGHT_BYTES,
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
    inspect_replacement=_inspect_exl3_replacement,
    shard_names=_ergoq2_shard_names,
)
