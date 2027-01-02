# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse Glimmer 1.5 30B NVFP4 multimodal generation with DFlash2 on SM120 and SM121."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    KvCacheDtypeParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
)
from .config import (
    ModelConfig,
    PAGE_TOKENS,
    PREFIX,
    VISION_FEATURES,
    VISION_MAX_IMAGES,
    VISION_WIDTH,
)

# The planner adds the BF16 embedding expansion to the packed text weights.
_TEXT_BYTES = 15_670_316_280
# Replicated 50-layer MXFP8/W4A16_NVFP4 vision tower plus BF16 adapter, projection, and upload inputs.
_VISION_BYTES = 1_731_113_616
_VISION_UPLOAD_BYTES = 78 << 20
_VISION_RANK_BYTES = _VISION_BYTES + _VISION_UPLOAD_BYTES
# W4A16 assistant and five independently calibrated context KV projections (with TP-sharded BF16 convs).
_DRAFT_BYTES = 1_870_207_632 + 5 * (2048 * 6656 * 9 // 16 + 4)
# Ten DFlash-2 conv projections ([1664, 6656]): TP-sharded BF16 vs opt-in replicated NVFP4.
_BF16_CONV_BYTES = 10 * 1664 * 6656 * 2
_REPLICATED_NVFP4_CONV_BYTES = 10 * (1664 * 6656 * 9 // 16 + 4)
# Extra bytes when an unquantized BF16 assistant retains BF16 dense projections (including context KV copies).
_DRAFT_DENSE_ELEMS = 6656 * (6656 * 5) + 5 * (
    4096 * 6656 + 4 * 1024 * 6656 + 6656 * 4096 + 3 * 19968 * 6656
)
_BF16_DRAFT_DENSE_DELTA = _DRAFT_DENSE_ELEMS * (32 - 9) // 16
_EMBEDDING_EXPANSION = 202048 * 6656 * (32 - 9) // 16 - 4
# Exact byte deltas when switching projections from W4A16_NVFP4 (18/32 B/elem) to checkpoint-native
# MXFP8 (34/32 B/elem, retaining scale_rows and scale_mma), online MXFP8 (33/32 B/elem with
# retain_scale_rows=False), per-tensor FP8 (33/32 B/elem for E4M3 values + unit scale_mma plus
# row-pad and unit block_scale overhead), or BF16 (64/32 B/elem).
_HEAD_ELEMS = 202048 * 6656
_TENSOR_FP8_HEAD_EXTRA_BYTES = (
    ((((202048 + 127) // 128) * 128) - 202048) * (6656 // 32)
    + ((202048 + 127) // 128) * (6656 // 128) * 4
)
_VISION_FC1_LAYER_ELEMS = 8960 * 1536
_BF16_TO_MXFP8_HEAD_SAVINGS = _HEAD_ELEMS * (64 - 33) // 32
# One image slot stores VISION_FEATURES x VISION_WIDTH BF16 embeddings in the VisionState arena.
_IMAGE_SLOT_BYTES = VISION_FEATURES * VISION_WIDTH * 2


def _draft_head_bytes(fmt: str, world_size: int) -> int:
    """Per-rank persistent bytes for a quantized Muse-Glimmer draft proposal head."""
    local_rows = ((202048 + world_size - 1) // world_size + 63) // 64 * 64
    padded_rows = (local_rows + 127) // 128 * 128
    if fmt == "nvfp4":
        return local_rows * (6656 // 2) + padded_rows * (6656 // 16) + 4
    if fmt == "mxfp8":
        return local_rows * 6656 + local_rows * (6656 // 32) + padded_rows * (6656 // 32)
    raise ValueError(f"unsupported Muse-Glimmer draft head format: {fmt!r}")


@dataclass(frozen=True)
class MuseGlimmerCheckpoint(Checkpoint):
    bf16_lm_head: bool = False
    lm_head_format: str = "w4a16_nvfp4"
    bf16_draft: bool = False
    online_quantized_device_bytes: MappingProxyType = MappingProxyType({})

# FP8 default costs (13 global KV layers x 128 tokens x local KV heads x 128 dim x 2 planes x 1 B).
_FP8_RANKS = MappingProxyType({
    1: RankCosts(60 << 20, 851_968, 4 << 30, vision_bytes=_VISION_RANK_BYTES, vision_slot_bytes=_IMAGE_SLOT_BYTES),
    2: RankCosts(30 << 20, 425_984, 5 << 30, vision_bytes=_VISION_RANK_BYTES, vision_slot_bytes=_IMAGE_SLOT_BYTES),
})
_FP8_PLAIN_RANKS = MappingProxyType({
    1: RankCosts(40 << 20, 851_968, 4 << 30, vision_bytes=_VISION_RANK_BYTES, vision_slot_bytes=_IMAGE_SLOT_BYTES),
    2: RankCosts(20 << 20, 425_984, 5 << 30, vision_bytes=_VISION_RANK_BYTES, vision_slot_bytes=_IMAGE_SLOT_BYTES),
})
_FP8_TEXT_ONLY_RANKS = MappingProxyType({
    world: replace(costs, vision_bytes=0, vision_slot_bytes=0)
    for world, costs in _FP8_RANKS.items()
})
_FP8_TEXT_ONLY_PLAIN_RANKS = MappingProxyType({
    world: replace(costs, vision_bytes=0, vision_slot_bytes=0)
    for world, costs in _FP8_PLAIN_RANKS.items()
})
_FP8_TO_BF16_COSTS = {
    (60 << 20, 851_968): (100 << 20, 1_703_936),
    (30 << 20, 425_984): (50 << 20, 851_968),
    (40 << 20, 851_968): (80 << 20, 1_703_936),
    (20 << 20, 425_984): (40 << 20, 851_968),
}


def _has_integrated_gpu(context: ParameterContext) -> bool:
    return any(
        bool(getattr(gpu, "integrated", False))
        for gpu in (getattr(context, "gpus", ()) or ())
    )


def _glimmer_bf16_rank_costs(costs: Any, context: ParameterContext) -> tuple[int, int]:
    """Map declared FP8 rank costs to BF16 target KV costs while keeping draft KV FP8."""
    mapped = _FP8_TO_BF16_COSTS.get((costs.state_row_bytes, costs.page_bytes))
    if mapped is not None:
        return mapped
    if (
        type(costs.state_row_bytes) is not int
        or type(costs.page_bytes) is not int
        or costs.state_row_bytes <= 0
        or costs.page_bytes <= 0
    ):
        raise UsageError(
            f"--kv-cache-dtype bf16 requires positive FP8 rank costs for {context.alias}"
        )
    return costs.state_row_bytes * 2, costs.page_bytes * 2


@dataclass(frozen=True)
class MuseGlimmerParameters(RecipeParameters):
    kv_cache_dtype: KvCacheDtypeParameters = KvCacheDtypeParameters(
        dtype="fp8",
        supported_dtypes=("fp8", "bf16"),
        bf16_rank_costs_fn=_glimmer_bf16_rank_costs,
    )
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(inherit_dflash2_draft_body=False)
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("nvfp4",),
        draft_body_methods=("dflash2",),
        default_method="dflash2",
        draft_head_help_extra=(
            " (adds ~721 MiB / world_size persistent VRAM for nvfp4 or ~1.3 GiB / world_size for mxfp8)"
        ),
    )
    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    vision: VisionParameters = VisionParameters(separable_encoder=True)
    host_vision: bool = param(
        False,
        flag="--host-vision",
        group="advanced options",
        manifest_key="host_vision",
        dict_key="host_vision",
        scope=ParameterScope.DEPLOYMENT,
        default_label="GPU vision weights",
        help="keep the BF16 vision tower, adapter, and projection in mapped host memory"
             " (~3.6 GiB) and stage each layer into transient VRAM during execution to free"
             " VRAM for KV cache; the default keeps native quantized vision weights on the GPU",
        status_label=lambda v: "host-mapped vision" if v else None,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help=(
            "path to a Flare Schema-v2 safetensors steering sidecar (rank 1..3 orthonormal directions,"
            " scalar or vector strength in [0, 2], optional post_o_proj read_basis; pre_o_proj is not"
            " implemented) applied to Muse-Glimmer post-MLP block residual outputs and scaled per"
            " request by core_parameters.steering_scale in [0, 1]"
        ),
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    _pinned_steering_digests: dict[str, str] | None = field(
        default=None,
        repr=False,
        compare=False,
        hash=False,
    )

    def _host_maps_vision(self) -> bool:
        return self.host_vision and self.vision is not None and not self.vision.language_model_only

    def __post_init__(self) -> None:
        if self.steering_sidecar is None:
            object.__setattr__(self, "_pinned_steering_digests", None)
        else:
            if not isinstance(self.steering_sidecar, str) or not self.steering_sidecar.strip():
                raise ValueError("steering_sidecar must be None or a non-empty path string")
            if self._pinned_steering_digests is None:
                object.__setattr__(self, "_pinned_steering_digests", {})

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.host_vision and (self.vision is None or self.vision.language_model_only):
            raise UsageError("--host-vision requires the vision encoder and cannot be combined with --language-model-only")
        if self._host_maps_vision() and _has_integrated_gpu(context):
            raise UsageError(
                "--host-vision requires discrete GPU memory; unified-memory GPUs do not gain capacity "
                "when vision weights expand to host-mapped BF16"
            )
        if self.online_mxfp8.enabled and not getattr(context.checkpoint, "bf16_lm_head", False):
            raise UsageError(
                "--online-mxfp8 requires a Muse-Glimmer checkpoint with an unquantized BF16 lm_head"
            )
        draft_head_fmt = self.draft_quantization.draft_head_quantization
        if draft_head_fmt is not None:
            head_fmt = getattr(
                context.checkpoint,
                "lm_head_format",
                "bf16" if getattr(context.checkpoint, "bf16_lm_head", False) else "w4a16_nvfp4",
            )
            if draft_head_fmt == "nvfp4" and head_fmt == "w4a16_nvfp4":
                raise UsageError(
                    "--draft-head-quantization nvfp4 is redundant because this checkpoint's lm_head is already W4A16_NVFP4"
                )
            if draft_head_fmt == "mxfp8":
                if head_fmt != "bf16":
                    raise UsageError(
                        "--draft-head-quantization mxfp8 requires a Muse-Glimmer checkpoint with an unquantized BF16 lm_head"
                    )
                if self.online_mxfp8.enabled:
                    raise UsageError(
                        "--draft-head-quantization mxfp8 is redundant with --online-mxfp8 on a BF16 lm_head"
                    )
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        if self._host_maps_vision():
            if _has_integrated_gpu(context):
                raise UsageError(
                    "--host-vision requires discrete GPU memory; unified-memory GPUs do not gain capacity "
                    "when vision weights expand to host-mapped BF16"
                )
            if getattr(costs, "vision_bytes", 0) > 0:
                costs = replace(costs, vision_bytes=_VISION_UPLOAD_BYTES)
        return super().adjust_rank_costs(costs, context)

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self.speculation is None or not context.world_size:
            return weights_bytes
        world = max(1, context.world_size)
        draft_head_fmt = self.draft_quantization.draft_head_quantization
        if draft_head_fmt is not None and self.speculation.draft_tokens > 0:
            weights_bytes += _draft_head_bytes(draft_head_fmt, world)
        if self.draft_quantization.draft_body_quantization == "nvfp4":
            delta = _REPLICATED_NVFP4_CONV_BYTES - _BF16_CONV_BYTES // world
            if getattr(context.checkpoint, "bf16_draft", False):
                delta -= _BF16_DRAFT_DENSE_DELTA // world
            weights_bytes = max(0, weights_bytes + delta)
        return weights_bytes

    def pinned_steering_sidecar_sha256(self) -> str | None:
        """Return and pin the SHA-256 hex digest of --steering-sidecar for this plan."""
        if self.steering_sidecar is None:
            return None
        key = self.steering_sidecar
        digests = self._pinned_steering_digests
        if digests is None:
            digests = {}
            object.__setattr__(self, "_pinned_steering_digests", digests)
        digest = digests.get(key)
        if digest is None:
            path = Path(self.steering_sidecar).expanduser()
            try:
                with path.open("rb") as sidecar:
                    digest = hashlib.file_digest(sidecar, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --steering-sidecar file {path}: {exc}") from exc
            digests[key] = digest
        return digest

    def manifest_parameters(self, context: ParameterContext):
        entries = list(super().manifest_parameters(context))
        digest = self.pinned_steering_sidecar_sha256()
        if digest is not None:
            entries.append(("muse_glimmer.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        return entries


def _estimated_device_bytes(cfg: ModelConfig) -> tuple[int, int, int, bool, str]:
    quant = cfg.quantization
    embed_bf16 = (PREFIX + ".embed_tokens") not in quant
    expansion_bytes = 0 if embed_bf16 else _EMBEDDING_EXPANSION
    text_bytes = _TEXT_BYTES + (_EMBEDDING_EXPANSION if embed_bf16 else 0)
    head_entry = quant.get("lm_head")
    bf16_lm_head = head_entry is None
    if bf16_lm_head:
        lm_head_format = "bf16"
        text_bytes += _HEAD_ELEMS * (64 - 18) // 32
    elif head_entry.get("quant_algo") == "MXFP8":
        lm_head_format = "mxfp8"
        text_bytes += _HEAD_ELEMS * (34 - 18) // 32
    elif head_entry.get("quant_algo") == "FP8":
        lm_head_format = "fp8"
        text_bytes += _HEAD_ELEMS * (33 - 18) // 32 + _TENSOR_FP8_HEAD_EXTRA_BYTES
    else:
        lm_head_format = "w4a16_nvfp4"
    for layer in range(cfg.layers):
        base = f"{PREFIX}.layers.{layer}.self_attn"
        if quant[f"{base}.q_proj"].get("quant_algo") == "MXFP8":
            text_bytes += (32 * 128 * 2 + 2 * 128 * 2) * 6656 * (34 - 18) // 32
        if quant[f"{base}.o_proj"].get("quant_algo") == "MXFP8":
            text_bytes += (32 * 128) * 6656 * (34 - 18) // 32
    vision_delta = 0
    if cfg.vision is not None:
        for layer in range(cfg.vision["num_hidden_layers"]):
            fc1 = quant.get(f"model.vision_tower.layers.{layer}.mlp.fc1")
            if fc1 is not None and fc1.get("quant_algo") == "MXFP8":
                vision_delta += _VISION_FC1_LAYER_ELEMS * (34 - 18) // 32
    return text_bytes + _DRAFT_BYTES, expansion_bytes, vision_delta, bf16_lm_head, lm_head_format


def _ranks_with_vision_delta(ranks, delta: int):
    if delta == 0:
        return ranks
    return MappingProxyType({
        world: replace(costs, vision_bytes=costs.vision_bytes + delta)
        for world, costs in ranks.items()
    })


def inspect_replacement(metadata, replacement):
    raw = json.loads((metadata / "config.json").read_text())
    if not isinstance(raw.get("text_config"), dict):
        return None
    try:
        cfg = ModelConfig.from_dict(raw)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    has_vision = cfg.vision is not None
    device_bytes, expansion_bytes, vision_delta, bf16_lm_head, lm_head_format = _estimated_device_bytes(cfg)
    assistant_config = metadata / "assistant" / "config.json"
    bf16_draft = False
    if assistant_config.is_file():
        assistant_raw = json.loads(assistant_config.read_text())
        bf16_draft = assistant_raw.get("quantization_config") is None
    draft_bytes = _DRAFT_BYTES + (_BF16_DRAFT_DENSE_DELTA if bf16_draft else 0)
    if bf16_draft:
        device_bytes += _BF16_DRAFT_DENSE_DELTA
    ranks = _ranks_with_vision_delta(_FP8_RANKS, vision_delta) if has_vision else _FP8_TEXT_ONLY_RANKS
    plain_ranks = _ranks_with_vision_delta(_FP8_PLAIN_RANKS, vision_delta) if has_vision else _FP8_TEXT_ONLY_PLAIN_RANKS
    base = {f.name: getattr(replacement, f.name) for f in fields(Checkpoint)}
    base.update(
        draft_bytes=draft_bytes,
        device_bytes=device_bytes,
        expansion_bytes=expansion_bytes,
        ranks=ranks,
        plain_ranks=plain_ranks,
        online_quantized_device_bytes=(
            MappingProxyType({"all": device_bytes - _BF16_TO_MXFP8_HEAD_SAVINGS})
            if bf16_lm_head
            else MappingProxyType({})
        ),
    )
    return MuseGlimmerCheckpoint(**base, bf16_lm_head=bf16_lm_head, lm_head_format=lm_head_format, bf16_draft=bf16_draft)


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
    from .bootstrap import PreparationConfig, prepare as prepare_single, prepare_rank

    if ranks is None:
        if plan.world_size not in (1, 2):
            raise ValueError("Glimmer requires one or two GPUs on one host")
    elif plan.world_size != 2:
        raise ValueError("Glimmer requires two hosts with one GPU each")
    draft_snapshot = None
    draft_is_embedded = False
    if plan.speculation is not None:
        from hyperflare_recipes.components.draft_snapshot import (
            SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            has_draft_checkpoint_files,
        )
        from .draft_config import REPOSITORY, REVISION

        local_assistant = Path(snapshot) / "assistant"
        if has_draft_checkpoint_files(local_assistant, allow_sharded=True):
            draft_snapshot = local_assistant
            draft_is_embedded = True
        else:
            from huggingface_hub import snapshot_download

            draft_snapshot = Path(
                snapshot_download(
                    REPOSITORY,
                    revision=REVISION,
                    cache_dir=plan.hub_cache,
                    allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
                )
            )
    if isinstance(plan.parameters, MuseGlimmerParameters):
        plan.parameters.pinned_steering_sidecar_sha256()
    config = PreparationConfig(
        draft_snapshot=draft_snapshot,
        draft_is_embedded=draft_is_embedded,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
    )
    if plan.world_size == 1:
        return prepare_single(snapshot, config, progress=progress, core_storage=core_storage)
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


RECIPE = Recipe(
    name="muse_glimmer",
    served_model_name="Muse-Glimmer-1.5-30B-NVFP4",
    # https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4#best-practices
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64),
    prepare=prepare,
    usage=usage,
    inspect_replacement=inspect_replacement,
    max_images=VISION_MAX_IMAGES,
    image_bytes=_IMAGE_SLOT_BYTES,
    checkpoints=(
        Checkpoint(
            alias="muse-glimmer-1.5-30b-nvfp4",
            repository="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            revision="10be8b0abc62ea899ac715f7d9ad29517b203604",
            architecture="MuseGlimmerForConditionalGeneration",
            stored_bytes=17_401_429_896,
            draft_bytes=_DRAFT_BYTES,
            device_bytes=_TEXT_BYTES + _DRAFT_BYTES,
            expansion_bytes=_EMBEDDING_EXPANSION,
        ),
    ),
    context=1_048_576,
    page_tokens=PAGE_TOKENS,
    verification_rows=0,
    parameters=MuseGlimmerParameters(
        max_concurrency=4,
        max_concurrency_limit=32,
        prefill_chunk=2048,
        speculation=SpeculationParameters(
            method="dflash2",
            supported_methods=("dflash2",),
            draft_tokens=7,
            max_draft_tokens=15,
            packed_verification=True,
            token_capacity=64,
            graph_budget=16,
        ),
    ),
    ranks=_FP8_RANKS,
    plain_ranks=_FP8_PLAIN_RANKS,
)
