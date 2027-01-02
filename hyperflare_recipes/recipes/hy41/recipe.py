# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash (Tencent, mixed EXL3 MUL1) single-GPU recipe declaration."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
    SamplingRange,
    SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    VisionParameters,
    RecipeParameters,
    SpeculationParameters,
    explicit_flags_from_args,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters

from .config import (
    DFLY_TARGET_INDEX_TOPK,
    ModelConfig,
    PAGE_TOKENS,
    page_bytes,
    state_row_bytes,
)

# DFly2.1 draft shard (91 BF16 tensors, 1.59 GiB), shard 132 of the BF16 base
# repository tencent/Hy4.1-flash; excluded from the target checkpoint bytes.
DFLY_SHARD_BYTES = 1_704_241_544
DFLY_WEIGHT_BYTES = 1_704_230_480
DFLY_SHARD_REPOSITORY = "tencent/Hy4.1-flash"
DFLY_SHARD_REVISION = "e08355106a4203e212bc512c809912a28d2509ff"
DFLY_SHARD_FILE = "model-00132-of-00132.safetensors"
DFLY_SHARD_ALLOW_PATTERNS = ("config.json", DFLY_SHARD_FILE)


def _resolve_dfly_shard(snapshot, plan):
    """Resolve the DFly2.1 draft shard from the snapshot or the pinned Hub revision.

    Mirrors deepseek41/recipe.py::_resolve_dfly2_checkpoint: a local shard inside
    the snapshot wins, otherwise ``snapshot_download`` resolves the pinned
    (repository, revision) through ``plan.hub_cache`` (cache-aware). hy41 is
    single-rank, so the shared remote-peer dispatch in
    components/draft_snapshot.py::resolve_draft_snapshot does not apply.
    """
    snapshot = Path(snapshot)
    for local in (snapshot / DFLY_SHARD_FILE, snapshot / "dfly2" / DFLY_SHARD_FILE):
        if local.is_file():
            return str(local)
    from huggingface_hub import snapshot_download

    downloaded = Path(
        snapshot_download(
            DFLY_SHARD_REPOSITORY,
            revision=DFLY_SHARD_REVISION,
            cache_dir=getattr(plan, "hub_cache", None),
            allow_patterns=list(DFLY_SHARD_ALLOW_PATTERNS),
        )
    )
    shard = downloaded / DFLY_SHARD_FILE
    if not shard.is_file():
        raise UsageError(
            f"DFly2.1 draft shard {DFLY_SHARD_FILE} not found in {DFLY_SHARD_REPOSITORY}@"
            f"{DFLY_SHARD_REVISION} (downloaded {downloaded})"
        )
    return str(shard)

# DFly2.1 draft parameters: 5 dense-MLP layers, rank-128 logit correction over
# 7 slots, fuse012 anchor fusion, mask token 120009, target KV layers
# 25/29/33/37/41 (published `dfly_*` fields).
DFLY2_SPECULATION = SpeculationParameters(
    draft_tokens=5,
    max_draft_tokens=7,
    token_capacity=48,
    method="dfly2",
    supported_methods=("dfly2",),
)

ALIAS = "hy4.1-flash-exl3"
SERVED_MODEL_NAME = "Hy4.1-flash"
REPOSITORY = "Xylolabs/Hy4.1-flash-EXL3-4.0bpw"
REVISION = "73c54b9c6972c4c6e07e035775b00ab3e4722913"
# Checkpoint top-level `architectures` entry. The text_config architecture
# (`HYV4FlashForCausalLM`) lives in config.py as ARCHITECTURE.
CHECKPOINT_ARCHITECTURE = "HYV4FlashForConditionalGeneration"
CONTEXT = 1048576
GRAPH_BYTES = 4 << 30
# All 12 model shards plus the 33.0 GiB external Engram table file.
STORED_BYTES = 114_737_452_773
# Resident weights with the vision tower omitted: 74.29 GB routed experts,
# 0.58 GB retained routed MUL1 scales and FP16 intermediate rotations,
# 7.89 GB dense backbone + lm_head, 0.19 GB Engram head projections.
DEVICE_BYTES = 83_340_557_620
ENGRAM_TABLE_BYTES = 33_000_320_800


@dataclass(frozen=True)
class Hy41Checkpoint(Checkpoint):
    """Hy4.1-flash EXL3 checkpoint with its measured resident-byte breakdown."""

    exl3_estimate: object | None = None


@dataclass(frozen=True)
class Hy41Parameters(RecipeParameters):
    """Preparation parameters for Hy4.1-flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    dense_format: str = param(
        "mxfp8",
        flag="--dense-format",
        group="advanced options",
        choices=("mxfp8", "nvfp4", "mxfp4"),
        manifest_key="dense_format",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="mxfp8",
        help="packing for EXL3 dense projections at load time: mxfp8 keeps the serving default,"
             " nvfp4 uses E2M1 values with swizzled E4M3 K/16 scales and one global scale,"
             " mxfp4 uses E2M1 values with swizzled E8M0 K/32 scales; opt-in formats need a"
             " fidelity gate before promotion",
        status_label=lambda v: f"dense {v.upper()}" if v != "mxfp8" else None,
    )
    shared_expert_overlap: bool = param(
        False,
        flag="--shared-expert-overlap",
        group="advanced options",
        manifest_key="shared_expert_overlap",
        dict_key="shared_expert_overlap",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="at decode batch rows <= 256, run the shared expert MLP on the auxiliary stream "
             "concurrently with the router and routed experts (requires stream-overlap arena); "
             "opt-in until measured against the serial graph",
        status_label=lambda v: "shared-expert overlap" if v else None,
    )
    swa_kv_quantization: str = param(
        "none",
        flag="--swa-kv-quantization",
        group="advanced options",
        choices=("none", "mxfp8"),
        manifest_key="swa_kv_quantization",
        dict_key="swa_kv_quantization",
        scope=ParameterScope.DEPLOYMENT,
        default_label="none",
        help="EXPERIMENTAL/UNGATED: pack the 30 sliding-window kv_b_proj matrices as MXFP8 "
             "(E4M3 + E8M0 K/32 scales) instead of BF16 (saves ~394 MiB, ~0.3-0.6 ms decode); "
             "lossy and has no KLD measurement yet — gate on KLD before promoting",
        status_label=lambda v: f"SWA kv_b {v}" if v != "none" else None,
    )
    host_embedding: bool = param(
        False,
        flag="--host-embedding",
        group="advanced options",
        manifest_key="host_embedding",
        dict_key="host_embedding",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="park the BF16 embed_tokens table in device-visible mapped host memory "
             "instead of VRAM (saves ~708 MiB); rows are gathered by a host-table kernel",
        status_label=lambda v: "host embedding" if v else None,
    )
    catalog_only: bool = param(
        False,
        flag="--catalog-only",
        scope=ParameterScope.NONE,
        default_label="off",
        help="run preparation on CPU only: validate checkpoint and tensor names, register "
             "the 42-layer capture catalog, report missing GPU kernels, and stop before "
             "CUDA allocation; no core is exported",
    )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        # An unnamed recipe draft is the DFly2.1 shard; its bytes are not part of
        # the target checkpoint. A named `dfly2` method declares them via
        # `speculative_methods` instead (avoid double counting).
        if (self.speculation is not None and self.speculation.draft_tokens > 0
                and self.speculation.method is None):
            weights_bytes += DFLY_WEIGHT_BYTES
        return weights_bytes

    def validate(self, context: ParameterContext) -> None:
        from .config import DENSE_FORMATS

        if self.dense_format not in DENSE_FORMATS:
            raise UsageError(
                f"--dense-format {self.dense_format}: supported values for {context.alias} are "
                f"{', '.join(DENSE_FORMATS)}")
        specification = self.speculation
        if specification is not None:
            if specification.method not in (None, "dfly2"):
                raise UsageError(
                    f"--speculative-method {specification.method}: Hy4.1-flash prepares only the DFly2.1 draft"
                )
            if specification.max_draft_tokens is not None and specification.max_draft_tokens > 7:
                raise UsageError("Hy4.1-flash DFly2.1 supports at most seven draft tokens")
            if specification.draft_tokens < 0 or specification.draft_tokens > 7:
                raise UsageError("--mtp-draft-tokens must be 0 through 7 for Hy4.1-flash DFly2.1")
            if specification.draft_tokens > 1 and specification.token_capacity is not None:
                if specification.token_capacity < specification.draft_tokens + 1:
                    raise UsageError("--speculative-token-capacity must cover the maximum verification width")
        super().validate(context)
        if self.swa_kv_quantization not in ("none", None):
            from .byte_levers import MXFP8_SWA_KV_SM_CAPABILITIES, mxfp8_bmm_kernel_available

            gpus = getattr(context, "gpus", None) or ()
            caps = [tuple(g.capability) for g in gpus if hasattr(g, "capability")]
            if caps and (any(c not in MXFP8_SWA_KV_SM_CAPABILITIES for c in caps)
                         or not mxfp8_bmm_kernel_available()):
                raise UsageError(
                    f"--swa-kv-quantization {self.swa_kv_quantization} requires the SM120/121 "
                    f"MXFP8 BMM kernel (supported: {MXFP8_SWA_KV_SM_CAPABILITIES})"
                )
        if self.vision is not None and not self.vision.language_model_only:
            from .vision import engine_supports_row_newline

            if not engine_supports_row_newline():
                if (self.vision.image_concurrency is not None
                        or "--image-concurrency" in context.explicit_flags):
                    raise UsageError(
                        f"{context.alias}: the engine does not declare the row_newline image "
                        "profile (NVIDIA/hyperflare-inference#1698); omit --image-concurrency "
                        "or pass --language-model-only"
                    )

    def _for_context(self, context: ParameterContext | None) -> "Hy41Parameters":
        """Normalise the vision group for an engine lacking the row_newline profile."""
        if self.vision is None or self.vision.language_model_only:
            return self
        from .vision import engine_supports_row_newline

        if engine_supports_row_newline():
            return self
        return replace(
            self,
            vision=replace(self.vision, language_model_only=True, image_concurrency=None),
        )

    def resolve(self, args: Any, configuration: Any, alias: str,
                context: ParameterContext) -> "Hy41Parameters":
        resolved = super().resolve(args, configuration, alias, context)
        if resolved.vision is None or resolved.vision.language_model_only:
            return resolved
        from .vision import engine_supports_row_newline

        if engine_supports_row_newline():
            return resolved
        explicit = explicit_flags_from_args(args)
        if resolved.vision.image_concurrency is not None or "--image-concurrency" in explicit:
            raise UsageError(
                f"{alias}: the engine does not declare the row_newline image profile "
                "(NVIDIA/hyperflare-inference#1698); omit --image-concurrency or pass "
                "--language-model-only"
            )
        return replace(
            resolved,
            vision=replace(resolved.vision, language_model_only=True, image_concurrency=None),
        )



def inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Validate an EXL3 Hy4.1-flash checkpoint and return measured byte budgets."""
    import json

    from .exl3 import estimate_exl3_checkpoint_bytes, is_exl3_quantization

    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if not is_exl3_quantization(raw.get("quantization_config")):
        return None
    ModelConfig.from_dict(raw)
    estimate = estimate_exl3_checkpoint_bytes(metadata, raw, include_vision=False)
    base = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)
            if item.name not in ("device_bytes", "draft_bytes", "mapped_host_bytes",
                                 "expansion_bytes", "context", "scale_compressed_device_bytes")}
    return Hy41Checkpoint(
        **base,
        device_bytes=int(estimate.device_bytes_no_vision),
        draft_bytes=0,
        mapped_host_bytes=0,
        expansion_bytes=0,
        context=CONTEXT,
        exl3_estimate=estimate,
    )


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    """Prepare one single-GPU Hy4.1-flash core (text-only, Engram table in host RAM)."""
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.world_size != 1 or ranks is not None:
        raise UsageError("Hy4.1-flash preparation supports one local GPU")
    # Programmatic callers bypass resolve(); normalise the vision group here so the
    # engine gate (and the byte budget it affects) matches the CLI path.
    if isinstance(plan.parameters, Hy41Parameters):
        plan = replace(plan, parameters=plan.parameters._for_context(plan.parameter_context))
    draft_checkpoint = None
    if (plan.speculation is not None and plan.speculation.draft_tokens > 0
            and plan.speculation.method in (None, "dfly2")):
        draft_checkpoint = _resolve_dfly_shard(snapshot, plan)
    if getattr(plan.parameters, "catalog_only", False):
        from .bootstrap import prepare_catalog

        if ranks is not None or core_storage is not None:
            raise UsageError("--catalog-only runs without GPU storage or peer ranks")
        config = PreparationConfig(
            **common_preparation_kwargs(
                plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
            ),
            devices=(0,),
            draft_checkpoint=draft_checkpoint,
        )
        return prepare_catalog(snapshot, config, progress=progress)
    config = PreparationConfig(
        **common_preparation_kwargs(
            plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
        ),
        devices=(0,),
        draft_checkpoint=draft_checkpoint,
    )
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"])
                 for rank in report.get("ranks", (report,)))


# The vision layout appends an int64 rotary_offset region to every continuation
# row and realigns; the pool allocates it whenever vision is enabled (default),
# so the image row is the one the planner must price (RankCosts.with_image_slots).
_PLAIN_ROW = state_row_bytes(vision=False)
_IMAGE_ROW = state_row_bytes(vision=True)
_RANKS = MappingProxyType({
    1: RankCosts(
        _PLAIN_ROW,
        page_bytes(),
        GRAPH_BYTES,
        image_state_row_bytes=_IMAGE_ROW,
    ),
})
# DFly2.1 stores the target indexer's per-anchor-layer top-2048 selections in
# the continuation row: 5 layers x 2048 int32 = 40,960 B (aligned to 256).
_DFLY_STATE_ROW_BYTES = state_row_bytes(vision=False, dfly=True)
_DFLY_RANKS = MappingProxyType({
    1: RankCosts(
        _DFLY_STATE_ROW_BYTES,
        page_bytes(),
        GRAPH_BYTES,
        image_state_row_bytes=state_row_bytes(vision=True, dfly=True),
    ),
})


RECIPE = Recipe(
    name="hy41",
    served_model_name=SERVED_MODEL_NAME,
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    speculative_methods=MappingProxyType({
        "dfly2": SpeculativeMethod(
            _DFLY_RANKS,
            draft_bytes=DFLY_WEIGHT_BYTES,
            label="DFly2.1",
        ),
    }),
    # Model card (Xylolabs/Hy4.1-flash-EXL3-4.0bpw) recommends temperature=0.9, top_p=1.0,
    # with no narrower bounds; expose the usable sampling envelope instead of clamping
    # every request to the defaults.
    sampling_defaults=SamplingDefaults(
        temperature=0.9, top_p=1., top_k=-1,
        ranges={"temperature": SamplingRange(0.01, 2.), "top_p": SamplingRange(0.01, 1.)},
    ),
    checkpoints=(
        Hy41Checkpoint(
            alias=ALIAS,
            repository=REPOSITORY,
            revision=REVISION,
            architecture=CHECKPOINT_ARCHITECTURE,
            stored_bytes=STORED_BYTES,
            device_bytes=DEVICE_BYTES,
        ),
    ),
    context=CONTEXT,
    page_tokens=PAGE_TOKENS,
    parameters=Hy41Parameters(
        max_concurrency=4,
        max_concurrency_limit=64,
        prefill_chunk=2048,
        # DFly2.1 draft declared by default (like every sibling recipe) so the
        # speculation CLI flags exist (--mtp-draft-tokens / --speculative-method /
        # --no-mtp).  `--no-mtp` exports the target-only catalog.
        speculation=DFLY2_SPECULATION,
        prompt_logprobs=PromptLogprobsParameters(),
        # Helios GraphOperation.VISION group (like every sibling): gives
        # --image-concurrency N / --language-model-only and the image slots.
        vision=VisionParameters(separable_encoder=True),
    ),
    ranks=_RANKS,
    plain_ranks=_RANKS,
)
