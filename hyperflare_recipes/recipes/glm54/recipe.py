# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint declaration, parameters, serving range, and memory costs of the GLM-5.4 recipe."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    NativeDenseActivationsParameters,
    OnlineMXFP8Parameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
    mxfp8_linear_bytes,
)

# GLM-5.4 text and vision geometry constants kept free of PyTorch imports.
_VOCAB_SIZE = 154_880
_HIDDEN_SIZE = 6_144
_NUM_LAYERS = 78
_NUM_DENSE_LAYERS = 3
_NUM_MOE_LAYERS = 75
_NUM_LOOP_LAYERS = 28
_NUM_EXPERTS = 256
_DENSE_INTERMEDIATE_SIZE = 12_288
_MOE_INTERMEDIATE_SIZE = 2_048
_Q_LORA_RANK = 2_048
_KV_LORA_RANK = 512
_QK_NOPE_HEAD_DIM = 192
_QK_ROPE_HEAD_DIM = 64
_QK_HEAD_DIM = 256
_V_HEAD_DIM = 256
_NUM_ATTENTION_HEADS = 64
_INDEX_N_HEADS = 32
_INDEX_HEAD_DIM = 128
_NUM_FULL_INDEXERS = 21

# Paged KV and continuation state geometry (64 local records per rank per page).
_PAGE_RECORDS = 64
_DCP_DEGREE = 4
_DCP_PAGE_TOKENS = _PAGE_RECORDS * _DCP_DEGREE
_LATENT_RECORD_BYTES = 656
_INDEX_RECORD_BYTES = 132
_LATENT_PAGE_BYTES = _PAGE_RECORDS * _LATENT_RECORD_BYTES
_INDEX_PAGE_BYTES = _PAGE_RECORDS * _INDEX_RECORD_BYTES
_TARGET_PAGE_BYTES = _NUM_LAYERS * _LATENT_PAGE_BYTES + _NUM_FULL_INDEXERS * _INDEX_PAGE_BYTES  # 3,452,160
_MTP_PAGE_BYTES = _TARGET_PAGE_BYTES + _LATENT_PAGE_BYTES + _INDEX_PAGE_BYTES  # 3,502,592
_LOOP_SWA_PAGE_BYTES = _NUM_LOOP_LAYERS * _LATENT_PAGE_BYTES  # 1,175,552

# Exact continuation row byte counts from continuation_layout() in default ring-SWA mode
# (replicated 64-token pages; each loop layer holds a full 128-record ring in state_pool).
_PLAIN_STATE_ROW_BYTES = 5_816_064
_MTP_STATE_ROW_BYTES = 5_917_184

# Fixed VisionInputs upload buffers (32,768 patches) and per-slot 8,192-vector BF16 feature arenas.
_VISION_INPUT_BYTES = 32_768 * 1_176 * 4 + 32_768 * 2 * 8 + 24
_VISION_SLOT_BYTES = 8_192 * _HIDDEN_SIZE * 2  # 100,663,296 (96 MiB)
# Operator scratch, CUDA graphs, collectives, and CUDA context excluding vision upload/slot storage.
_BASE_GRAPH_BYTES = 6_144 << 20
_DCP_IPC_RUNTIME_BYTES = 64 << 20

# Exact stored byte groups for RadixArk/GLM-5.4-NVFP4 (466,107,107,332 B total).
_STORED_BYTES = 466_107_107_332
_EMBED_BYTES = _VOCAB_SIZE * _HIDDEN_SIZE * 2  # 1,903,165,440 (1.77 GiB)
_LM_HEAD_BYTES = _VOCAB_SIZE * _HIDDEN_SIZE * 2
_TARGET_EXPERT_WEIGHT_BYTES = (
    _NUM_MOE_LAYERS * _NUM_EXPERTS * 3 * _HIDDEN_SIZE * _MOE_INTERMEDIATE_SIZE // 2
)  # 362,387,865,600
_TARGET_EXPERT_SCALE_BYTES = (
    _NUM_MOE_LAYERS * _NUM_EXPERTS * 3 * _HIDDEN_SIZE * _MOE_INTERMEDIATE_SIZE // 16
)  # 45,298,483,200
_OFFLOADED_EXPERT_BYTES = _TARGET_EXPERT_WEIGHT_BYTES + _TARGET_EXPERT_SCALE_BYTES  # 407,686,348,800

_TARGET_REPLICATED_MXFP8_BF16_BYTES = (
    _NUM_LAYERS * (_Q_LORA_RANK + _KV_LORA_RANK + _QK_ROPE_HEAD_DIM) * _HIDDEN_SIZE * 2
)  # 2,515,009,536
_TARGET_SHARDED_MXFP8_BF16_BYTES = (
    _NUM_LAYERS
    * (
        _NUM_ATTENTION_HEADS * _QK_HEAD_DIM * _Q_LORA_RANK
        + _HIDDEN_SIZE * _NUM_ATTENTION_HEADS * _V_HEAD_DIM
    )
    * 2
    + _NUM_DENSE_LAYERS * 3 * _HIDDEN_SIZE * _DENSE_INTERMEDIATE_SIZE * 2
    + _NUM_MOE_LAYERS * 3 * _HIDDEN_SIZE * _MOE_INTERMEDIATE_SIZE * 2
)  # 27,959,230,464
_TARGET_INDEXER_BYTES = _NUM_FULL_INDEXERS * (
    (
        _INDEX_HEAD_DIM * _HIDDEN_SIZE
        + _INDEX_N_HEADS * _INDEX_HEAD_DIM * _Q_LORA_RANK
        + _INDEX_N_HEADS * _HIDDEN_SIZE
    )
    * 2
    + 2 * _INDEX_HEAD_DIM * 2
)  # 393,619,968
_TARGET_ROUTER_NORM_BYTES = (
    _NUM_MOE_LAYERS * (_NUM_EXPERTS * _HIDDEN_SIZE * 2 + _NUM_EXPERTS * 4)
    + _NUM_LAYERS * (2 * _HIDDEN_SIZE + _Q_LORA_RANK + _KV_LORA_RANK) * 2
    + _HIDDEN_SIZE * 2
)  # 238,334,976
_LOOP_GATE_BYTES = 2 * (_HIDDEN_SIZE * 2 + 2)  # 24,580
_TARGET_EXPERT_SCALAR_BYTES = _NUM_MOE_LAYERS * _NUM_EXPERTS * 3 * 2 * 4  # 460,800
_TARGET_REPLICATED_FIXED_BYTES = (
    _TARGET_INDEXER_BYTES + _TARGET_ROUTER_NORM_BYTES + _LOOP_GATE_BYTES + _TARGET_EXPERT_SCALAR_BYTES
)  # 632,440,324

# Replicated 24-layer vision encoder weights retained in checkpoint BF16 (1,311,815,680 B = 1.22 GiB).
_VISION_TOTAL_BYTES = 1_311_815_680

# Exact MTP layer-78 BF16 checkpoint bytes (19,905,841,664 B total).
_MTP_EXPERT_BF16_BYTES = _NUM_EXPERTS * 3 * _HIDDEN_SIZE * _MOE_INTERMEDIATE_SIZE * 2  # 19,327,352,832
_MTP_REPLICATED_PROJ_BF16_BYTES = (
    _HIDDEN_SIZE * (2 * _HIDDEN_SIZE) + (_Q_LORA_RANK + _KV_LORA_RANK + _QK_ROPE_HEAD_DIM) * _HIDDEN_SIZE
) * 2  # 183,238,656
_MTP_SHARDED_PROJ_BF16_BYTES = (
    _NUM_ATTENTION_HEADS * _QK_HEAD_DIM * _Q_LORA_RANK
    + _HIDDEN_SIZE * _NUM_ATTENTION_HEADS * _V_HEAD_DIM
    + 3 * _HIDDEN_SIZE * _MOE_INTERMEDIATE_SIZE
) * 2  # 343,932,928
_MTP_KV_B_BYTES = _NUM_ATTENTION_HEADS * (_QK_NOPE_HEAD_DIM + _V_HEAD_DIM) * _KV_LORA_RANK * 2  # 29,360,128
_MTP_REPLICATED_FIXED_BYTES = 21_957_120
_DRAFT_BYTES = (
    _MTP_EXPERT_BF16_BYTES
    + _MTP_REPLICATED_PROJ_BF16_BYTES
    + _MTP_SHARDED_PROJ_BF16_BYTES
    + _MTP_KV_B_BYTES
    + _MTP_REPLICATED_FIXED_BYTES
)  # 19,905,841,664

# Exact stored byte groups for official zai-org/GLM-5.4 (780,221,386,756 B total).
# All decoder linear projections, absorbed kv_b_proj, full-indexer wk/wq_b, shared experts,
# and routed experts (layers 3..78) are native MXFP8 (E4M3 + UE8M0 [1, 32] weight_scale_inv);
# embed_tokens, lm_head, MTP eh_proj, indexer weights_proj/k_norm, routers, norms, loop gates,
# and the 24-layer vision tower remain BF16 (e_score_correction_bias is FP32).
_MXFP8_STORED_BYTES = 780_221_386_756
_MXFP8_TARGET_EXPERT_WEIGHT_BYTES = (
    _NUM_MOE_LAYERS * _NUM_EXPERTS * 3 * _HIDDEN_SIZE * _MOE_INTERMEDIATE_SIZE
)  # 724,775,731,200
_MXFP8_TARGET_EXPERT_SCALE_BYTES = _MXFP8_TARGET_EXPERT_WEIGHT_BYTES // 32  # 22,649,241,600
_MXFP8_TARGET_EXPERT_BYTES = _MXFP8_TARGET_EXPERT_WEIGHT_BYTES + _MXFP8_TARGET_EXPERT_SCALE_BYTES  # 747,424,972,800
_QKV_A_ROWS = _Q_LORA_RANK + _KV_LORA_RANK + _QK_ROPE_HEAD_DIM  # 2624
_MXFP8_TARGET_REPLICATED_PROJ_BYTES = (
    _NUM_LAYERS * _QKV_A_ROWS * _HIDDEN_SIZE * 33 // 32
)  # 1,296,801,792
_MXFP8_TARGET_INDEXER_BYTES = _NUM_FULL_INDEXERS * (
    (_INDEX_HEAD_DIM * _HIDDEN_SIZE + _INDEX_N_HEADS * _INDEX_HEAD_DIM * _Q_LORA_RANK) * 33 // 32
    + _INDEX_N_HEADS * _HIDDEN_SIZE * 2
    + 2 * _INDEX_HEAD_DIM * 2
)  # 206,965,248
_MXFP8_TARGET_REPLICATED_BYTES = (
    _MXFP8_TARGET_REPLICATED_PROJ_BYTES
    + _MXFP8_TARGET_INDEXER_BYTES
    + _TARGET_ROUTER_NORM_BYTES
    + _LOOP_GATE_BYTES
)  # 1,742,126,596
_MXFP8_TARGET_REPLICATED_LOADED_BYTES = (
    _NUM_LAYERS * mxfp8_linear_bytes(_QKV_A_ROWS, _HIDDEN_SIZE, retain_scale_rows=False)
    + _NUM_FULL_INDEXERS * (
        mxfp8_linear_bytes(_INDEX_HEAD_DIM, _HIDDEN_SIZE, retain_scale_rows=False)
        + mxfp8_linear_bytes(_INDEX_N_HEADS * _INDEX_HEAD_DIM, _Q_LORA_RANK, retain_scale_rows=False)
        + _INDEX_N_HEADS * _HIDDEN_SIZE * 2
        + 2 * _INDEX_HEAD_DIM * 2
    )
    + _TARGET_ROUTER_NORM_BYTES
    + _LOOP_GATE_BYTES
)  # 1,743,085,060 (+958,464 B for 128-row scale_mma padding on qkv_a_proj)
_TARGET_KV_B_BF16_BYTES = _NUM_LAYERS * _MTP_KV_B_BYTES  # 2,290,089,984
_MXFP8_MTP_KV_B_BYTES = (
    _NUM_ATTENTION_HEADS * (_QK_NOPE_HEAD_DIM + _V_HEAD_DIM) * _KV_LORA_RANK * 33 // 32
)  # 15,138,816
_MXFP8_TARGET_KV_B_BYTES = _NUM_LAYERS * _MXFP8_MTP_KV_B_BYTES  # 1,180,827,648
_MXFP8_MTP_EXPERT_BYTES = _NUM_EXPERTS * 3 * _HIDDEN_SIZE * _MOE_INTERMEDIATE_SIZE * 33 // 32  # 9,965,666,304
_MXFP8_MTP_EH_PROJ_BF16_BYTES = _HIDDEN_SIZE * (2 * _HIDDEN_SIZE) * 2  # 150,994,944
_MXFP8_MTP_REPLICATED_FIXED_BYTES = (
    _QKV_A_ROWS * _HIDDEN_SIZE * 33 // 32
    + (_INDEX_HEAD_DIM * _HIDDEN_SIZE + _INDEX_N_HEADS * _INDEX_HEAD_DIM * _Q_LORA_RANK) * 33 // 32
    + _INDEX_N_HEADS * _HIDDEN_SIZE * 2
    + 2 * _INDEX_HEAD_DIM * 2
    + _NUM_EXPERTS * _HIDDEN_SIZE * 2
    + _NUM_EXPERTS * 4
    + (5 * _HIDDEN_SIZE + _Q_LORA_RANK + _KV_LORA_RANK) * 2
)  # 29,694,464
_MXFP8_MTP_REPLICATED_LOADED_BYTES = (
    mxfp8_linear_bytes(_QKV_A_ROWS, _HIDDEN_SIZE, retain_scale_rows=False)
    + mxfp8_linear_bytes(_INDEX_HEAD_DIM, _HIDDEN_SIZE, retain_scale_rows=False)
    + mxfp8_linear_bytes(_INDEX_N_HEADS * _INDEX_HEAD_DIM, _Q_LORA_RANK, retain_scale_rows=False)
    + _INDEX_N_HEADS * _HIDDEN_SIZE * 2
    + 2 * _INDEX_HEAD_DIM * 2
    + _NUM_EXPERTS * _HIDDEN_SIZE * 2
    + _NUM_EXPERTS * 4
    + (5 * _HIDDEN_SIZE + _Q_LORA_RANK + _KV_LORA_RANK) * 2
)  # 29,706,752 (+12,288 B for 128-row scale_mma padding on MTP qkv_a_proj)
_MXFP8_MTP_SHARDED_PROJ_BYTES = (
    _NUM_ATTENTION_HEADS * _QK_HEAD_DIM * _Q_LORA_RANK
    + _HIDDEN_SIZE * _NUM_ATTENTION_HEADS * _V_HEAD_DIM
    + 3 * _HIDDEN_SIZE * _MOE_INTERMEDIATE_SIZE
) * 33 // 32  # 177,340,416
_MXFP8_DRAFT_BYTES = (
    _MXFP8_MTP_EXPERT_BYTES
    + _MXFP8_MTP_EH_PROJ_BF16_BYTES
    + _MXFP8_MTP_REPLICATED_FIXED_BYTES
    + _MXFP8_MTP_SHARDED_PROJ_BYTES
    + _MXFP8_MTP_KV_B_BYTES
)  # 10,338,834,944

# Estimated lossless CSF savings on NVFP4 E4M3 routed-expert block scales (loading measures exact CSF size).
_CSF_SCALE_SAVING_NUM = 42
_CSF_SCALE_SAVING_DEN = 100

_DEFAULT_DRAFT_EXPERT_QUANTIZATION = "nvfp4_w4a16"
_DEFAULT_DRAFT_PROJECTION_QUANTIZATION = "nvfp4"
_DEFAULT_DRAFT_HEAD_QUANTIZATION = "nvfp4"


@dataclass(frozen=True)
class Glm54Checkpoint(Checkpoint):
    """GLM-5.4 checkpoint metadata distinguishing native MXFP8 from NVFP4 checkpoints."""

    native_mxfp8: bool = False


def _is_native_mxfp8_checkpoint(checkpoint: Checkpoint | None) -> bool:
    return bool(getattr(checkpoint, "native_mxfp8", False))


def inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Detect and validate native MXFP8 GLM-5.4 checkpoints resolved from local directories or unpinned repos."""
    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    quant = raw.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != "mxfp8":
        return None
    from ignition.preparation.quantization import quantized_layers

    try:
        quantized_layers(raw)
    except ValueError as error:
        raise UsageError(str(error)) from error
    original = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    if (
        not (metadata / "model.safetensors.index.json").is_file()
        and not (metadata / "model.safetensors").is_file()
    ):
        original["stored_bytes"] = _MXFP8_STORED_BYTES
        original["device_bytes"] = _MXFP8_STORED_BYTES
    original["draft_bytes"] = _MXFP8_DRAFT_BYTES
    return Glm54Checkpoint(**original, native_mxfp8=True)


def _mxfp8_sharded_linear_delta(world_size: int, *, speculating: bool) -> int:
    """Difference between resident packed MXFP8 bytes (retain_scale_rows=False) and stored 33/32 bytes for sharded linears."""
    local_heads = _NUM_ATTENTION_HEADS // world_size
    local_dense = _DENSE_INTERMEDIATE_SIZE // world_size
    local_moe = _MOE_INTERMEDIATE_SIZE // world_size
    groups = (
        (_NUM_LAYERS + (1 if speculating else 0), local_heads * _QK_HEAD_DIM, _Q_LORA_RANK),
        (_NUM_LAYERS + (1 if speculating else 0), _HIDDEN_SIZE, local_heads * _V_HEAD_DIM),
        (_NUM_DENSE_LAYERS, 2 * local_dense, _HIDDEN_SIZE),
        (_NUM_DENSE_LAYERS, _HIDDEN_SIZE, local_dense),
        (_NUM_MOE_LAYERS + (1 if speculating else 0), 2 * local_moe, _HIDDEN_SIZE),
        (_NUM_MOE_LAYERS + (1 if speculating else 0), _HIDDEN_SIZE, local_moe),
    )
    delta = 0
    for count, rows, cols in groups:
        stored = rows * cols * 33 // 32
        delta += count * (mxfp8_linear_bytes(rows, cols, retain_scale_rows=False) - stored)
    return delta


def _padded_local_vocab_rows(world_size: int) -> int:
    """64-row-aligned vocabulary rows per rank matching Glm54WeightLoader.load_lm_head."""
    local_rows = -(-_VOCAB_SIZE // world_size)
    return (local_rows + 63) // 64 * 64


def _nvfp4_draft_head_bytes(world_size: int) -> int:
    """Per-rank persistent NVFP4 draft head bytes (4-bit values, 128-padded E4M3 scales, FP32 gain)."""
    local_rows = _padded_local_vocab_rows(world_size)
    padded_rows = (local_rows + 127) // 128 * 128
    return local_rows * (_HIDDEN_SIZE // 2) + padded_rows * (_HIDDEN_SIZE // 16) + 4


def _expert_scale_scratch_bytes(world_size: int) -> int:
    """Shared 1-layer NVFP4 CSF scale-expansion workspace per rank (144 MiB at TP4, 72 MiB at TP8)."""
    local = _MOE_INTERMEDIATE_SIZE // world_size
    w13_rows = (2 * local + 127) // 128 * 128
    w2_cols = (local // 16 + 3) // 4 * 4
    return _NUM_EXPERTS * w13_rows * (_HIDDEN_SIZE // 16) + _NUM_EXPERTS * _HIDDEN_SIZE * w2_cols


def _mxfp8_bytes(bf16_bytes: int) -> int:
    """Device bytes after quantize_bf16_linear_as_mxfp8(..., retain_scale_rows=False) (33/32 B/elem)."""
    return bf16_bytes * 33 // 64


def _converted_bf16_bytes(bf16_bytes: int, mode: str | None) -> int:
    if mode == "mxfp8":
        return _mxfp8_bytes(bf16_bytes)
    if mode == "nvfp4":
        return bf16_bytes * 9 // 32
    return bf16_bytes


def _costs(*, speculating: bool) -> RankCosts:
    return RankCosts(
        _MTP_STATE_ROW_BYTES if speculating else _PLAIN_STATE_ROW_BYTES,
        _MTP_PAGE_BYTES if speculating else _TARGET_PAGE_BYTES,
        _BASE_GRAPH_BYTES,
        page_tokens=_PAGE_RECORDS,
        vision_bytes=_VISION_INPUT_BYTES,
        vision_slot_bytes=_VISION_SLOT_BYTES,
    )


@dataclass(frozen=True)
class _Glm54OnlineMXFP8Parameters(OnlineMXFP8Parameters):
    """Load-time MXFP8 conversion enabled by default for GLM-5.4 BF16 projections."""

    enabled: bool = param(
        True,
        flag="--online-mxfp8",
        boolean_optional=True,
        manifest_key="online_mxfp8",
        dict_key="online_mxfp8",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="enabled",
        help="quantize eligible BF16 text linear projections to MXFP8 while loading"
             " (pass --no-online-mxfp8 to retain checkpoint BF16 weights)",
    )

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        defaults_group = self._matching_defaults(context)
        default_enabled = True if defaults_group is None else defaults_group.enabled
        if self.enabled == default_enabled:
            return []
        return ["--online-mxfp8"] if self.enabled else ["--no-online-mxfp8"]

    def status_parts(self, context: ParameterContext) -> list[str]:
        return ["online MXFP8"] if self.enabled else ["BF16 projections"]


@dataclass(frozen=True)
class _Glm54DraftQuantizationParameters(DraftQuantizationParameters):
    """GLM-5.4 draft proposal head quantization defaulting to NVFP4 when drafting."""

    draft_head_quantization: str | None = param(
        _DEFAULT_DRAFT_HEAD_QUANTIZATION,
        flag="--draft-head-quantization",
        choices_attr="draft_head_choices",
        enabled_attr="draft_head_choices",
        scope=ParameterScope.DRAFT_WEIGHT,
        requires_speculation=True,
        default_label=_DEFAULT_DRAFT_HEAD_QUANTIZATION,
        help="prepare a quantized vocabulary head for learned draft proposals;"
             " target verification retains its precision",
        help_extra=lambda g, _: g.draft_head_help_extra,
    )
    draft_head_choices: tuple[str, ...] = ("nvfp4", "mxfp8", "bf16")
    draft_head_help_extra: str | None = (
        "nvfp4 adds ~128 MiB/rank at TP4 (~64 MiB/rank at TP8); bf16 shares the target head"
    )

    def reset_speculation_fields(self) -> _Glm54DraftQuantizationParameters:
        return replace(self, draft_head_quantization=None)

    def validate(self, context: ParameterContext) -> None:
        alias = context.alias
        root = context.root
        spec = None if root is None else root.speculation
        value = self.draft_head_quantization
        if value is None:
            return
        if value not in self.draft_head_choices:
            raise UsageError(f"--draft-head-quantization {value}: {alias} does not prepare this proposal head format")
        if spec is None or spec.draft_tokens < 1:
            if "--draft-head-quantization" in context.explicit_flags:
                raise UsageError("draft head quantization requires positive learned draft depth")
            return

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        if context.root is None or context.root.speculation is None or context.root.speculation.draft_tokens < 1:
            return []
        return super().manifest_parameters(context)

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        if context.root is None or context.root.speculation is None or context.root.speculation.draft_tokens < 1:
            return []
        return super().reproduction_args(context)

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        if (
            context is not None
            and context.root is not None
            and (context.root.speculation is None or context.root.speculation.draft_tokens < 1)
        ):
            return {}
        return super().to_dict(context)

    def status_parts(self, context: ParameterContext) -> list[str]:
        if context.root is None or context.root.speculation is None or context.root.speculation.draft_tokens < 1:
            return []
        return super().status_parts(context)


@dataclass(frozen=True)
class Glm54Parameters(RecipeParameters):
    """Preparation parameters for GLM-5.4 (`GlmLoopForConditionalGeneration`)."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    online_mxfp8: OnlineMXFP8Parameters = _Glm54OnlineMXFP8Parameters()
    draft_quantization: DraftQuantizationParameters = _Glm54DraftQuantizationParameters()
    tiered_moe_offload: TieredMoeOffloadParameters = TieredMoeOffloadParameters(
        offloaded_expert_bytes=_OFFLOADED_EXPERT_BYTES,
    )
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    compress_expert_scales: bool = param(
        True,
        flag="--compress-expert-scales",
        boolean_optional=True,
        group="capacity and compression",
        scope=ParameterScope.TARGET_WEIGHT,
        default_label="enabled",
        help="losslessly CSF-encode NVFP4 routed-expert block scales at load time (~42% smaller scale storage;"
             " pass --no-compress-expert-scales to retain raw E4M3 scales)",
        status_label=lambda v: None if v else "uncompressed expert scales",
    )
    draft_expert_quantization: str | None = param(
        _DEFAULT_DRAFT_EXPERT_QUANTIZATION,
        flag="--draft-expert-quantization",
        choices=("nvfp4_w4a16", "bf16"),
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        manifest_key="speculation.draft_expert_quantization",
        dict_key="draft_expert_quantization",
        requires_speculation=True,
        default_label=_DEFAULT_DRAFT_EXPERT_QUANTIZATION,
        help="quantize BF16 MTP layer-78 routed experts at load time to NVFP4 W4A16 with CSF scales"
             " (saves ~13.2 GiB total / ~3.29 GiB per rank at TP4 vs BF16)",
        in_dict=False,
    )
    draft_projection_quantization: str | None = param(
        _DEFAULT_DRAFT_PROJECTION_QUANTIZATION,
        flag="--draft-projection-quantization",
        choices=("nvfp4", "mxfp8", "bf16"),
        group="advanced options",
        scope=ParameterScope.DRAFT_WEIGHT,
        manifest_key="speculation.draft_projection_quantization",
        dict_key="draft_projection_quantization",
        requires_speculation=True,
        default_label=_DEFAULT_DRAFT_PROJECTION_QUANTIZATION,
        help="quantize eligible BF16 MTP layer-78 linear projections (eh_proj, MLA qkv_a/q_b/o_proj,"
             " and shared experts) at load time",
        in_dict=False,
    )
    host_embedding: bool = param(
        False,
        flag="--host-embedding",
        group="capacity and compression",
        scope=ParameterScope.DEPLOYMENT,
        manifest_key="host_embedding",
        dict_key="host_embedding",
        default_label="device",
        help="place BF16 embed_tokens in device-visible mapped host memory to save 1.77 GiB per rank",
        status_label=lambda v: "host embedding" if v else None,
    )
    paged_swa: bool = param(
        False,
        flag="--paged-swa",
        group="capacity and compression",
        scope=ParameterScope.DEPLOYMENT,
        manifest_key="paged_swa",
        dict_key="paged_swa",
        default_label="fixed 128-token ring",
        help="store cycle-1 SWA=128 loop-layer caches in paged KV pools instead of fixed per-request rings",
        status_label=lambda v: "paged cycle-1 SWA" if v else None,
    )
    dcp: bool = param(
        False,
        flag="--dcp",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        manifest_key="dcp",
        dict_key="dcp",
        default_label="off",
        help="enable interleaved TP=4 decode context parallelism (DCP=4; 256-token superpages, 4x VRAM KV capacity)",
        status_label=lambda v: "DCP=4" if v else None,
    )

    def __post_init__(self):
        if type(self.compress_expert_scales) is not bool:
            raise TypeError("compress_expert_scales must be a boolean")
        if self.draft_expert_quantization not in (None, "nvfp4_w4a16", "bf16"):
            raise ValueError("draft_expert_quantization must be None, 'nvfp4_w4a16', or 'bf16'")
        if self.draft_projection_quantization not in (None, "nvfp4", "mxfp8", "bf16"):
            raise ValueError("draft_projection_quantization must be None, 'nvfp4', 'mxfp8', or 'bf16'")
        if type(self.host_embedding) is not bool:
            raise TypeError("host_embedding must be a boolean")
        if type(self.paged_swa) is not bool:
            raise TypeError("paged_swa must be a boolean")
        if type(self.dcp) is not bool:
            raise TypeError("dcp must be a boolean")

    def filter_world_sizes(
        self, sizes: tuple[int, ...], context: ParameterContext
    ) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(sizes, context)
        if self.dcp:
            sizes = tuple(size for size in sizes if size == _DCP_DEGREE)
        return sizes

    def without_speculation(self) -> Glm54Parameters:
        return replace(
            super().without_speculation(),
            draft_quantization=self.draft_quantization.reset_speculation_fields(),
            draft_expert_quantization=None,
            draft_projection_quantization=None,
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        spec = self.speculation
        if spec is None or spec.draft_tokens < 1:
            if "--draft-expert-quantization" in context.explicit_flags:
                raise UsageError("draft expert quantization requires positive learned draft depth")
            if "--draft-projection-quantization" in context.explicit_flags:
                raise UsageError("draft projection quantization requires positive learned draft depth")
        if _is_native_mxfp8_checkpoint(context.checkpoint):
            if "--draft-expert-quantization" in context.explicit_flags:
                raise UsageError(
                    f"{context.alias}: --draft-expert-quantization is not supported for native MXFP8 checkpoints"
                )
            if self.tiered_moe_offload.enabled:
                raise UsageError(
                    f"{context.alias}: tiered MoE offloading is not yet supported for MXFP8 routed experts"
                )
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError(f"{context.alias}: MXFP8 routed experts require SM120/SM121 GPUs")
        if (
            "--compress-expert-scales" in context.explicit_flags
            and self.compress_expert_scales
            and any(gpu.capability == (10, 3) for gpu in context.gpus)
        ):
            raise UsageError("--compress-expert-scales requires SM120/SM121 GPUs")
        if self.dcp:
            from .dcp_topology import dcp_topology_error

            error = dcp_topology_error(
                world_size=context.world_size,
                multi_host=self.multi_host,
                paged_swa=self.paged_swa,
                gpus=context.gpus,
            )
            if error is not None:
                raise UsageError(error)

    def adjust_page_tokens(self, page_tokens: int, context: ParameterContext) -> int:
        base = super().adjust_page_tokens(page_tokens, context)
        if not self.dcp:
            return base
        return _DCP_PAGE_TOKENS

    def adjust_context(self, context_tokens: int, context: ParameterContext) -> int:
        base = super().adjust_context(context_tokens, context)
        if not self.dcp:
            return base
        if base < _DCP_PAGE_TOKENS:
            raise UsageError(
                f"context ({base}) must be at least one DCP superpage ({_DCP_PAGE_TOKENS} tokens)"
            )
        return (base // _DCP_PAGE_TOKENS) * _DCP_PAGE_TOKENS

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        costs = super().adjust_rank_costs(costs, context)
        if self.dcp:
            # Budget DCP prefill linear reconstruction slabs (latent + raw/repacked index)
            # plus PCIe IPC collective runtime scratch scaled by configured context superpages.
            defaults = context.defaults
            ctx_tokens = (
                getattr(defaults, "context", None)
                or (None if context.recipe is None else getattr(context.recipe, "context", None))
                or 1_048_576
            )
            max_superpages = max(1, int(ctx_tokens) // _DCP_PAGE_TOKENS)
            dcp_slab_bytes = max_superpages * _DCP_DEGREE * (
                _LATENT_PAGE_BYTES + 2 * _INDEX_PAGE_BYTES
            )
            costs = replace(
                costs,
                graph_bytes=costs.graph_bytes + dcp_slab_bytes + _DCP_IPC_RUNTIME_BYTES,
            )
        if self.paged_swa:
            # Paged SWA moves the 28 cycle-1 banks into KV_PAGES and keeps one partial
            # 64-record page per loop layer in state_pool instead of a 128-record ring.
            return replace(
                costs,
                state_row_bytes=costs.state_row_bytes - _LOOP_SWA_PAGE_BYTES,
                page_bytes=costs.page_bytes + _LOOP_SWA_PAGE_BYTES,
            )
        return costs

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        world_size = context.world_size
        if world_size is None or world_size < 1:
            return weights_bytes

        speculating = self.speculation is not None
        draft_active = speculating and self.speculation.draft_tokens > 0
        online_mxfp8 = self.online_mxfp8.enabled
        language_model_only = bool(
            self.vision is not None and self.vision.effective_image_concurrency(self.max_concurrency) == 0
        )

        # Base estimation divides every checkpoint tensor by world_size; adjust for replicated tensors,
        # load-time MXFP8/NVFP4/CSF conversions, optional mapped host embedding, and separable vision.
        if self.host_embedding:
            weights_bytes -= _EMBED_BYTES // world_size
        else:
            weights_bytes += _EMBED_BYTES - _EMBED_BYTES // world_size

        lm_bf16 = _padded_local_vocab_rows(world_size) * _HIDDEN_SIZE * 2
        lm_loaded = _mxfp8_bytes(lm_bf16) if online_mxfp8 else lm_bf16
        weights_bytes += lm_loaded - _LM_HEAD_BYTES // world_size

        if language_model_only:
            weights_bytes -= _VISION_TOTAL_BYTES // world_size
        else:
            weights_bytes += _VISION_TOTAL_BYTES - _VISION_TOTAL_BYTES // world_size

        if _is_native_mxfp8_checkpoint(context.checkpoint):
            if online_mxfp8:
                lm_exact = mxfp8_linear_bytes(
                    _padded_local_vocab_rows(world_size), _HIDDEN_SIZE, retain_scale_rows=False
                )
                weights_bytes += lm_exact - lm_loaded
            weights_bytes += _MXFP8_TARGET_REPLICATED_LOADED_BYTES - _MXFP8_TARGET_REPLICATED_BYTES // world_size
            weights_bytes += _mxfp8_sharded_linear_delta(world_size, speculating=speculating)
            # Absorbed MLA kv_b_proj expands bit-exactly from MXFP8 to BF16 at load time.
            weights_bytes += (_TARGET_KV_B_BF16_BYTES - _MXFP8_TARGET_KV_B_BYTES) // world_size
            if speculating:
                draft_proj = self.draft_projection_quantization
                draft_head = self.draft_quantization.draft_head_quantization
                weights_bytes += _MXFP8_MTP_REPLICATED_LOADED_BYTES - _MXFP8_MTP_REPLICATED_FIXED_BYTES // world_size
                weights_bytes += (
                    _converted_bf16_bytes(_MXFP8_MTP_EH_PROJ_BF16_BYTES, draft_proj)
                    - _MXFP8_MTP_EH_PROJ_BF16_BYTES // world_size
                )
                weights_bytes += (_MTP_KV_B_BYTES - _MXFP8_MTP_KV_B_BYTES) // world_size
                if draft_active:
                    if draft_head == "nvfp4":
                        weights_bytes += _nvfp4_draft_head_bytes(world_size)
                    elif draft_head == "mxfp8" and not online_mxfp8:
                        weights_bytes += mxfp8_linear_bytes(
                            _padded_local_vocab_rows(world_size), _HIDDEN_SIZE, retain_scale_rows=True
                        )
            return max(1, weights_bytes)

        is_sm103 = bool(context.gpus) and any(gpu.capability == (10, 3) for gpu in context.gpus)
        offload_active = self.tiered_moe_offload.enabled and (
            self.tiered_moe_offload.offload_only or getattr(context, "command", None) != "export"
        )
        target_csf = (
            self.compress_expert_scales
            and not offload_active
            and not self.tiered_moe_offload.uses_shared_extents
            and not is_sm103
        )
        mtp_csf = self.compress_expert_scales and not is_sm103

        weights_bytes += _TARGET_REPLICATED_FIXED_BYTES - _TARGET_REPLICATED_FIXED_BYTES // world_size

        replicated_mxfp8_loaded = (
            _mxfp8_bytes(_TARGET_REPLICATED_MXFP8_BF16_BYTES)
            if online_mxfp8
            else _TARGET_REPLICATED_MXFP8_BF16_BYTES
        )
        weights_bytes += replicated_mxfp8_loaded - _TARGET_REPLICATED_MXFP8_BF16_BYTES // world_size

        if online_mxfp8:
            sharded_bf16 = _TARGET_SHARDED_MXFP8_BF16_BYTES // world_size
            weights_bytes += _mxfp8_bytes(sharded_bf16) - sharded_bf16

        scratch_added = False
        if target_csf:
            weights_bytes -= (_TARGET_EXPERT_SCALE_BYTES * _CSF_SCALE_SAVING_NUM // _CSF_SCALE_SAVING_DEN) // world_size
            weights_bytes += _expert_scale_scratch_bytes(world_size)
            scratch_added = True

        if speculating:
            draft_proj = self.draft_projection_quantization
            draft_exp = self.draft_expert_quantization
            draft_head = self.draft_quantization.draft_head_quantization

            weights_bytes += _MTP_REPLICATED_FIXED_BYTES - _MTP_REPLICATED_FIXED_BYTES // world_size
            weights_bytes += (
                _converted_bf16_bytes(_MTP_REPLICATED_PROJ_BF16_BYTES, draft_proj)
                - _MTP_REPLICATED_PROJ_BF16_BYTES // world_size
            )
            mtp_sharded_bf16 = _MTP_SHARDED_PROJ_BF16_BYTES // world_size
            weights_bytes += _converted_bf16_bytes(mtp_sharded_bf16, draft_proj) - mtp_sharded_bf16

            if draft_exp == "nvfp4_w4a16":
                nvfp4_w = _MTP_EXPERT_BF16_BYTES // 4
                nvfp4_s = _MTP_EXPERT_BF16_BYTES // 32
                if mtp_csf:
                    nvfp4_s -= nvfp4_s * _CSF_SCALE_SAVING_NUM // _CSF_SCALE_SAVING_DEN
                    if not scratch_added:
                        weights_bytes += _expert_scale_scratch_bytes(world_size)
                        scratch_added = True
                weights_bytes += (nvfp4_w + nvfp4_s) // world_size - _MTP_EXPERT_BF16_BYTES // world_size

            if draft_active:
                if draft_head == "nvfp4":
                    weights_bytes += _nvfp4_draft_head_bytes(world_size)
                elif draft_head == "mxfp8" and not online_mxfp8:
                    weights_bytes += _mxfp8_bytes(lm_bf16)

        return max(1, weights_bytes)

    def capacity_relief_options(self, attempt, context: ParameterContext) -> list[str]:
        options = super().capacity_relief_options(attempt, context)
        if not self.host_embedding and attempt(replace(self, host_embedding=True)) is not None:
            options.append("--host-embedding")
        if (
            not _is_native_mxfp8_checkpoint(context.checkpoint)
            and not self.tiered_moe_offload.enabled
            and TieredMoeOffloadParameters.supports_gpus(context.gpus)
        ):
            offload_candidate = replace(
                self,
                tiered_moe_offload=replace(self.tiered_moe_offload, enabled=True, offload_only=True),
            )
            if attempt(offload_candidate) is not None:
                options.append("--enable-offload --offload-only")
        return options

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        if self.speculation is None or self.speculation.draft_tokens < 1:
            entries = [
                item
                for item in entries
                if item[0]
                not in (
                    "speculation.draft_expert_quantization",
                    "speculation.draft_projection_quantization",
                )
            ]
        elif _is_native_mxfp8_checkpoint(context.checkpoint):
            entries = [item for item in entries if item[0] != "speculation.draft_expert_quantization"]
        return entries

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        args = super().reproduction_args(context)
        omitted: set[str] = set()
        if self.speculation is None or self.speculation.draft_tokens < 1:
            omitted.update(("--draft-expert-quantization", "--draft-projection-quantization"))
        elif _is_native_mxfp8_checkpoint(context.checkpoint):
            omitted.add("--draft-expert-quantization")
        if omitted:
            filtered: list[str] = []
            skip_next = False
            for arg in args:
                if skip_next:
                    skip_next = False
                    continue
                if arg in omitted:
                    skip_next = True
                    continue
                filtered.append(arg)
            return filtered
        return args

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        if (
            self.speculation is not None
            and self.speculation.draft_tokens > 0
            and isinstance(result.get("speculation"), dict)
        ):
            native_mxfp8 = context is not None and _is_native_mxfp8_checkpoint(context.checkpoint)
            spec_updates: dict[str, Any] = {}
            if self.draft_expert_quantization is not None and not native_mxfp8:
                spec_updates["draft_expert_quantization"] = self.draft_expert_quantization
            if self.draft_projection_quantization is not None:
                spec_updates["draft_projection_quantization"] = self.draft_projection_quantization
            if spec_updates:
                result["speculation"] = {**result["speculation"], **spec_updates}
        return result

    def status_parts(self, context: ParameterContext) -> list[str]:
        parts = super().status_parts(context)
        if self.speculation is not None and self.speculation.draft_tokens > 0:
            native_mxfp8 = _is_native_mxfp8_checkpoint(context.checkpoint)
            if self.draft_expert_quantization is not None and not native_mxfp8:
                parts.append(f"draft experts {self.draft_expert_quantization}")
            if self.draft_projection_quantization is not None:
                label = "draft eh_proj" if native_mxfp8 else "draft projections"
                parts.append(f"{label} {self.draft_projection_quantization.upper()}")
        return parts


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
    """Prepare the plan's catalog and speculation settings on process-local GPUs 0 through N-1.

    With ``ranks``, rank zero's multi-host rendezvous, each rank uses its own host's GPU 0.
    KV pages fill the free memory measured after graph capture, not the plan's estimate.
    """
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank
    from .frontend import chat_template_asset

    prep_kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
    )
    if (
        _is_native_mxfp8_checkpoint(plan.checkpoint)
        and prep_kwargs["parameters"].draft_expert_quantization is not None
    ):
        prep_kwargs["parameters"] = replace(
            prep_kwargs["parameters"], draft_expert_quantization=None
        )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        resolved_offload = TieredMoeAttachment.resolve_parameters(
            plan.parameters.tiered_moe_offload,
            model_tag="glm54",
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(
            prep_kwargs["parameters"], tiered_moe_offload=resolved_offload
        )
    is_sm103 = any(gpu.capability == (10, 3) for gpu in plan.gpus)
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        expert_activation="a4" if is_sm103 else "a16",
        expand_expert_scales=(
            (not plan.parameters.compress_expert_scales)
            or plan.parameters.tiered_moe_offload.uses_shared_extents
            or is_sm103
        ),
    )
    config = replace(
        config,
        chat_template=chat_template_asset(Path(snapshot).resolve(), cache_dir=plan.hub_cache),
    )
    if plan.world_size == 1:
        return prepare_rank(
            snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage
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
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="glm54",
    served_model_name="GLM-5.4",
    prepare=prepare,
    usage=usage,
    # Model-card defaults from RadixArk/GLM-5.4-NVFP4 (zai-org/GLM-5.4).
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=-1),
    checkpoints=(
        Glm54Checkpoint(
            alias="glm-5.4-nvfp4",
            repository="RadixArk/GLM-5.4-NVFP4",
            revision="846b0582a7c70ddbfc435c6f4a974833139c2c97",
            architecture="GlmLoopForConditionalGeneration",
            stored_bytes=_STORED_BYTES,
            device_bytes=_STORED_BYTES,
            draft_bytes=_DRAFT_BYTES,
            native_mxfp8=False,
        ),
        Glm54Checkpoint(
            alias="glm-5.4",
            repository="zai-org/GLM-5.4",
            revision="e123c583d8cea643b7fec941d9b4b925a4ca4c2b",
            architecture="GlmLoopForConditionalGeneration",
            stored_bytes=_MXFP8_STORED_BYTES,
            device_bytes=_MXFP8_STORED_BYTES,
            draft_bytes=_MXFP8_DRAFT_BYTES,
            native_mxfp8=True,
        ),
    ),
    inspect_replacement=inspect_replacement,
    context=1_048_576,
    page_tokens=_PAGE_RECORDS,
    parameters=Glm54Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=7, token_capacity=128),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    # b12x retains activation scales for A4 prefill launches in W4A16 expert paths when set.
    b12x_environment=MappingProxyType({"B12X_W4A16_A4_PREFILL": "1"}),
    ranks=MappingProxyType({
        4: _costs(speculating=True),
        8: _costs(speculating=True),
    }),
    plain_ranks=MappingProxyType({
        4: _costs(speculating=False),
        8: _costs(speculating=False),
    }),
)
