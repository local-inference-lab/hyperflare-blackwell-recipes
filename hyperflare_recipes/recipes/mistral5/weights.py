# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming safetensors weight loader and shard planner for Mistral 5."""

from __future__ import annotations

import gc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol

import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import SteeringSidecarV2
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    _aligned_range,
    _mxfp4_source_reuse,
    prepare_experts_weights,
    quantize_bf16_linear_as_mxfp8,
    retained_storage_context,
    transient_storage_context,
)
from ignition.preparation.checkpoint import (
    CheckpointError,
    IndexedCheckpoint,
    _parse_json,
    _read_header,
    parse_safetensors_index,
)
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from hyperflare_recipes.components.lcm_partitions import (
    annotate_mxfp8_dim0,
    annotate_mxfp8_dim1,
    annotate_tree,
    is_mxfp8_linear,
    is_valid_scale_mma,
    partition_2d,
    partition_prefix_with_replicated_tail,
    partition_segments_contiguous_bytes,
)
from ignition.preparation.rebuild_manifest import (
    Opaque,
    Replicated,
    annotate_partition,
    declare_container_fields,
    partition_dim0,
    partition_dim1,
    weight_container,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor

declare_container_fields(
    "b12x.decode._mistral5_compact.Mistral5CompactMoEWeights",
    (
        "w1_rp",
        "w1_csf_storage",
        "expert_n128_off",
        "expert_k_live",
        "expert_k_off",
        "w2_t",
        "w2_s_row",
        "alpha1",
        "alpha2",
    ),
)

from .config import DSAConfig, FusedBlockSpec, Mistral5Config
from .localspark import (
    LOCALSPARK_HEAD_DIM,
    LOCALSPARK_NUM_HEADS,
    LOCALSPARK_RANK,
    GlobalKVTapWeights,
)
from .mlp import UngatedMLPWeights

if TYPE_CHECKING:
    from b12x.decode import Mistral5CompactMoEWeights
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.moe.fused_moe import PreparedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        OffloadedLayerScales,
        TieredExpertExtentPacker,
    )

_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.",
)


@dataclass(frozen=True)
class Mistral5Checkpoint(IndexedCheckpoint):
    """Indexed safetensors checkpoint metadata paired with parsed ``Mistral5Config``."""

    config: Mistral5Config
    index_filename: str | None = "consolidated.safetensors.index.json"

    @property
    def index_path(self) -> Path | None:
        if self.index_filename is not None:
            candidate = self.snapshot / self.index_filename
            if candidate.is_file():
                return candidate
        return super().index_path


def inspect_mistral5_checkpoint(snapshot: str | Path) -> Mistral5Checkpoint:
    """Inspect a consolidated Mistral 5 safetensors snapshot without initializing CUDA."""
    snapshot_path = Path(snapshot).expanduser().absolute()
    config = Mistral5Config.load(snapshot_path)

    for index_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        index_path = snapshot_path / index_name
        if index_path.is_file():
            index = _parse_json(index_path.read_bytes(), index_name)
            declared, shard_names = parse_safetensors_index(
                index,
                index_name,
                require_shards=True,
                require_positive_total_size=False,
                require_tensor_names=True,
                shard_label="indexed shard",
            )
            weight_map = index["weight_map"]
            tensors = {}
            shards = []
            for shard in shard_names:
                record, entries = _read_header(snapshot_path / shard, shard)
                for name in entries:
                    if name in tensors:
                        raise CheckpointError(f"duplicate tensor across shards: {name}")
                    if weight_map.get(name) != shard:
                        raise CheckpointError(f"index/shard mismatch for {name}: found in {shard}")
                tensors.update(entries)
                shards.append(record)
            missing = weight_map.keys() - tensors.keys()
            if missing:
                raise CheckpointError(f"indexed tensor missing from shards: {min(missing)}")
            total = sum(tensor.nbytes for tensor in tensors.values())
            if declared is not None and declared < total:
                raise CheckpointError(f"{index_name}: total_size {declared} is smaller than payload bytes {total}")
            return Mistral5Checkpoint(
                snapshot=snapshot_path,
                tensors=MappingProxyType(tensors),
                shards=tuple(shards),
                config=config,
                index_filename=index_name,
            )

    for single_name in ("consolidated.safetensors", "model.safetensors"):
        single_path = snapshot_path / single_name
        if single_path.is_file():
            shard, tensors = _read_header(single_path, single_name)
            return Mistral5Checkpoint(
                snapshot=snapshot_path,
                tensors=MappingProxyType(tensors),
                shards=(shard,),
                config=config,
                index_filename=None,
            )

    raise CheckpointError(f"{snapshot_path}: missing consolidated or model safetensors index")


def validate_checkpoint_inventory(
    manifest: Mistral5Checkpoint,
    *,
    include_mtp: bool = True,
    include_vision: bool = True,
) -> dict[str, int]:
    """Verify every checkpoint tensor matches the expected name, dtype, and shape schema."""
    expected = manifest.config.expected_checkpoint_tensors(
        include_mtp=include_mtp, include_vision=include_vision
    )
    actual: dict[str, tuple[str, tuple[int, ...]]] = {}
    for name, meta in manifest.tensors.items():
        if not include_mtp and name.startswith("mtp_"):
            continue
        if not include_vision and name.startswith(_VISION_PREFIXES):
            continue
        actual[name] = (meta.dtype, meta.shape)

    quant = manifest.config.quantization
    block_in = quant.block_size_in if quant is not None else 32
    optional_fp8_scale_suffixes = (
        ".attention.wq.qscale_weight",
        ".attention.wk.qscale_weight",
        ".attention.wv.qscale_weight",
        ".attention.wo_gate.qscale_weight",
        ".attention.wo.qscale_weight",
        ".routed_expert_down_proj.qscale_weight",
        ".routed_expert_up_proj.qscale_weight",
    )
    marker_only_scale_suffixes = (
        ".attention.w_decay.qscale_weight",
        ".attention.w_beta.qscale_weight",
    )
    extra_candidates = actual.keys() - expected.keys()
    unexpected_extra: list[str] = []
    accepted_extra_scales: set[str] = set()
    accepted_marker_scales: set[str] = set()
    for name in sorted(extra_candidates):
        if quant is not None and name.startswith(("layers.", "mtp_layers.")):
            is_fp8_scale = name.endswith(optional_fp8_scale_suffixes)
            is_marker_scale = name.endswith(marker_only_scale_suffixes)
            if is_fp8_scale or is_marker_scale:
                base_name = name[: -len(".qscale_weight")] + ".weight"
                base_spec = expected.get(base_name)
                if base_spec is not None and len(base_spec[1]) == 2 and base_spec[1][1] % block_in == 0:
                    exp_scale = ("F32", (base_spec[1][0], base_spec[1][1] // block_in))
                    if actual[name] == exp_scale:
                        if is_fp8_scale:
                            accepted_extra_scales.add(name)
                        else:
                            accepted_marker_scales.add(name)
                        continue
        unexpected_extra.append(name)

    missing = sorted(expected.keys() - actual.keys())
    if unexpected_extra or missing:
        raise CheckpointError(
            f"Mistral 5 checkpoint tensor mismatch: extra={len(unexpected_extra)} ({unexpected_extra[:5]}), "
            f"missing={len(missing)} ({missing[:5]})"
        )
    mismatched: list[str] = []
    for name, exp_spec in expected.items():
        got_spec = actual[name]
        if got_spec == exp_spec:
            continue
        if (
            exp_spec[0] == "BF16"
            and got_spec == ("F8_E4M3", exp_spec[1])
            and name.endswith(".weight")
        ):
            scale_name = name[: -len(".weight")] + ".qscale_weight"
            if scale_name in expected or scale_name in accepted_extra_scales:
                continue
        mismatched.append(f"{name}: expected {exp_spec}, got {got_spec}")
        if len(mismatched) >= 5:
            break
    if mismatched:
        raise CheckpointError("Mistral 5 tensor dtype/shape mismatch: " + "; ".join(mismatched))

    return {
        "total": len(actual),
        "backbone": len(manifest.config.expected_backbone_tensors()),
        "mtp": len(manifest.config.expected_mtp_tensors()) if include_mtp else 0,
        "vision": len(manifest.config.expected_vision_tensors()) if include_vision else 0,
    }


def mxfp8_scale_exponents(scale: torch.Tensor, *, validate: bool = True) -> torch.Tensor:
    """Convert power-of-two FP32 ``qscale_weight`` values to UE8M0 uint8 exponents."""
    if scale.dtype != torch.float32:
        raise ValueError(f"Expected float32 qscale_weight, got {scale.dtype}")
    scale_f32 = scale.contiguous()
    bits = scale_f32.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    if validate:
        bad_mantissa = ((bits & 0x807FFFFF) != 0).any()
        bad_exp = ((exp < 1) | (exp > 254)).any()
        is_bad_mantissa, is_bad_exp = torch.stack((bad_mantissa, bad_exp)).tolist()
        if is_bad_mantissa:
            raise ValueError("MXFP8 qscale_weight values must be positive powers of two")
        if is_bad_exp:
            raise ValueError("MXFP8 qscale_weight exponent lies outside normal E8M0 range [1, 254]")
    return exp.to(torch.uint8)


def _pack_mxfp8_weight(
    qweight_src: torch.Tensor,
    e8m0_src: torch.Tensor,
    *,
    allocate=None,
    retain_scale_rows: bool = True,
) -> MXFP8LinearWeight:
    from b12x.gemm.blockscaled import pack_weight

    rows, cols = (int(d) for d in qweight_src.shape)
    # b12x pack_weight(recipe="mxfp8", k_alignment=128) borrows contiguous inputs only when
    # cols is 128-aligned (and scale_rows only when retain_scale_rows=True); otherwise it
    # allocates fresh storage via ``allocate`` and discards the input buffers.
    k_aligned = cols % 128 == 0
    if allocate is not None and k_aligned:
        qweight = allocate((rows, cols), dtype=torch.float8_e4m3fn, device=qweight_src.device)
        qweight.copy_(qweight_src)
    else:
        qweight = qweight_src.contiguous()
    if allocate is not None and retain_scale_rows and k_aligned:
        e8m0 = allocate((rows, cols // 32), dtype=torch.uint8, device=e8m0_src.device)
        e8m0.copy_(e8m0_src)
    else:
        e8m0 = e8m0_src.contiguous()

    packed = pack_weight(
        qweight,
        e8m0,
        recipe="mxfp8",
        allocate=allocate,
        retain_scale_rows=retain_scale_rows,
    )
    for plane in (packed.weight.values, packed.weight.scale_rows, packed.weight.scale_mma):
        if plane is not None:
            record_numeric_tensor(plane)
    return packed


def quantize_bf16_with_qscale_to_mxfp8(
    weight: torch.Tensor,
    qscale: torch.Tensor,
    *,
    allocate=None,
    retain_scale_rows: bool = True,
    validate_scales: bool = True,
) -> MXFP8LinearWeight:
    """Quantize a BF16 weight matrix with its FP32 UE8M0 ``qscale_weight`` into ``MXFP8LinearWeight``."""
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError(f"Expected 2D CUDA BF16 weight, got {weight.dtype} {tuple(weight.shape)} on {weight.device}")
    if qscale.ndim != 2 or qscale.dtype != torch.float32 or qscale.device != weight.device:
        raise ValueError("Expected 2D CUDA float32 qscale_weight on the weight device")
    rows, cols = (int(d) for d in weight.shape)
    if cols % 32 != 0 or tuple(qscale.shape) != (rows, cols // 32):
        raise ValueError(
            f"Incompatible weight shape {tuple(weight.shape)} and qscale_weight shape {tuple(qscale.shape)}"
        )

    e8m0_src = mxfp8_scale_exponents(qscale, validate=validate_scales)
    scaled = (weight.view(rows, cols // 32, 32).float() / qscale.unsqueeze(-1)).reshape(rows, cols)
    finfo = torch.finfo(torch.float8_e4m3fn)
    quantized = scaled.clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
    return _pack_mxfp8_weight(
        quantized,
        e8m0_src,
        allocate=allocate,
        retain_scale_rows=retain_scale_rows,
    )


def pack_prequantized_mxfp8_with_qscale(
    weight: torch.Tensor,
    qscale: torch.Tensor,
    *,
    allocate=None,
    retain_scale_rows: bool = True,
    validate_scales: bool = True,
) -> MXFP8LinearWeight:
    """Pack a pre-quantized ``float8_e4m3fn`` weight + FP32 UE8M0 ``qscale_weight`` into ``MXFP8LinearWeight``."""
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn or not weight.is_cuda:
        raise ValueError(
            f"Expected 2D CUDA float8_e4m3fn weight, got {weight.dtype} {tuple(weight.shape)} on {weight.device}"
        )
    if qscale.ndim != 2 or qscale.dtype != torch.float32 or qscale.device != weight.device:
        raise ValueError("Expected 2D CUDA float32 qscale_weight on the weight device")
    rows, cols = (int(d) for d in weight.shape)
    if cols % 32 != 0 or tuple(qscale.shape) != (rows, cols // 32):
        raise ValueError(
            f"Incompatible weight shape {tuple(weight.shape)} and qscale_weight shape {tuple(qscale.shape)}"
        )

    if validate_scales and bool(((weight.view(torch.uint8) & 0x7F) == 0x7F).any()):
        raise ValueError("pre-quantized float8_e4m3fn weight contains non-finite values")
    e8m0_src = mxfp8_scale_exponents(qscale, validate=validate_scales)
    return _pack_mxfp8_weight(
        weight,
        e8m0_src,
        allocate=allocate,
        retain_scale_rows=retain_scale_rows,
    )


@weight_container(("read_logit", "write_logit", "retention_logit"))
@dataclass(frozen=True)
class WideResidualWeights:
    """FP32 static logits for one wide-residual branch connection."""

    read_logit: torch.Tensor
    write_logit: torch.Tensor
    retention_logit: torch.Tensor


@weight_container(("wqkv_gate", "w_decay_beta", "wo", "conv1d", "A_log", "dt_bias", "o_norm"))
@dataclass(frozen=True)
class GDPWeights:
    """Rank-local weights for one Gated DeltaProduct linear-attention mixer."""

    wqkv_gate: MXFP8LinearWeight | torch.Tensor
    w_decay_beta: torch.Tensor
    wo: MXFP8LinearWeight | torch.Tensor
    conv1d: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    o_norm: torch.Tensor
    q_dim: int
    k_dim: int
    v_dim: int
    output_dim: int
    local_heads: int


@weight_container(("q_input_norm_weight", "q_input_norm_bias", "wq_b", "wk_weights_proj", "k_norm_weight", "k_norm_bias"))
@dataclass(frozen=True)
class DSAIndexerWeights:
    """Replicated weights for one DSA lightning indexer."""

    q_input_norm_weight: torch.Tensor
    q_input_norm_bias: torch.Tensor
    wq_b: MXFP8LinearWeight | torch.Tensor
    wk_weights_proj: torch.Tensor
    k_norm_weight: torch.Tensor
    k_norm_bias: torch.Tensor
    head_dim: int
    n_heads: int


@weight_container(("qkv_proj", "wo", "indexer"))
@dataclass(frozen=True)
class SparseMQAWeights:
    """Rank-local weights for one Sparse MQA attention mixer with optional DSA indexer."""

    qkv_proj: MXFP8LinearWeight | torch.Tensor
    wo: MXFP8LinearWeight | torch.Tensor
    indexer: DSAIndexerWeights | None
    q_size: int
    kv_size: int
    local_q_heads: int


@weight_container(("w1_weight", "w1_scale", "w2_weight", "w2_scale"))
@dataclass(frozen=True)
class RoutedMXFP4Weights:
    """Rank-local logical packed MXFP4 routed expert weights prior to b12x repacking."""

    w1_weight: torch.Tensor
    w1_scale: torch.Tensor
    w2_weight: torch.Tensor
    w2_scale: torch.Tensor


@weight_container((
    "shortcut_read_logit",
    "shortcut_norm",
    "gate",
    "router_biases",
    "routed_expert_down_proj",
    "routed_expert_norm",
    "routed_expert_up_proj",
    "experts",
    "shared_experts",
))
@dataclass(frozen=True)
class LatentMoEWeights:
    """Rank-local weights for one shortcut latent MoE block."""

    shortcut_read_logit: torch.Tensor | None
    shortcut_norm: torch.Tensor | None
    gate: torch.Tensor
    router_biases: torch.Tensor | None
    routed_expert_down_proj: MXFP8LinearWeight | torch.Tensor
    routed_expert_norm: torch.Tensor
    routed_expert_up_proj: MXFP8LinearWeight | torch.Tensor
    experts: PreparedExperts | RoutedMXFP4Weights | OffloadedLayerScales | Mistral5CompactMoEWeights
    shared_experts: UngatedMLPWeights


@weight_container(("attention_norm", "attention_connection", "mixer", "ffn_norm", "ffn_connection", "ffn"))
@dataclass(frozen=True)
class BlockWeights:
    """Complete rank-local weights for one fused Mistral 5 decoder block."""

    spec: FusedBlockSpec
    attention_norm: torch.Tensor
    attention_connection: WideResidualWeights
    mixer: GDPWeights | SparseMQAWeights
    ffn_norm: torch.Tensor | None
    ffn_connection: WideResidualWeights | None
    ffn: UngatedMLPWeights | LatentMoEWeights | None


@weight_container((
    "norm_e",
    "norm_h",
    "linear",
    "norm",
    "attention_norm",
    "attention",
    "ffn_norm",
    "ffn",
    "draft_head",
    "global_kv_tap",
))
@dataclass(frozen=True)
class MTPWeights:
    """Complete rank-local weights for the 1-layer Mistral 5 MTP speculative drafter."""

    norm_e: torch.Tensor | None
    norm_h: torch.Tensor | None
    linear: MXFP8LinearWeight | torch.Tensor
    norm: torch.Tensor
    attention_norm: torch.Tensor
    attention: SparseMQAWeights
    ffn_norm: torch.Tensor
    ffn: LatentMoEWeights | UngatedMLPWeights
    # Optional quantized proposal vocabulary head; None reuses target BF16 lm_head.
    draft_head: object | None = None
    # Optional LocalSpark GlobalKVTap 7-tensor read-only cross-attention bridge.
    global_kv_tap: GlobalKVTapWeights | None = None


def _quantize_draft_head(
    lm_head: torch.Tensor,
    fmt: str | None,
    *,
    norm_weight: torch.Tensor | None = None,
) -> object | None:
    """Quantize a rank-local BF16 vocabulary head shard for MTP draft proposals."""
    if fmt is None:
        return None
    from hyperflare_recipes.components.vocabulary import (
        mxfp8_draft_head,
        norm_channel_importance,
        nvfp4_draft_head,
    )

    if fmt == "nvfp4":
        importance = None if norm_weight is None else norm_channel_importance(norm_weight)
        return nvfp4_draft_head(lm_head, channel_importance=importance)
    if fmt == "mxfp8":
        return mxfp8_draft_head(lm_head)
    raise ValueError(f"draft_head_quantization must be None, 'nvfp4', or 'mxfp8', got {fmt!r}")


class HostWeightRegion(Protocol):
    """Mapped host-memory allocation exposing paired CPU and CUDA views."""

    host_view: torch.Tensor
    device_view: torch.Tensor
    nbytes: int


HostWeightAllocator = Callable[[str, tuple[int, ...], torch.dtype], HostWeightRegion]


@dataclass(frozen=True)
class Mistral5Weights:
    """Complete rank-local text + MTP weights loaded onto one CUDA device."""

    config: Mistral5Config
    shard: TensorParallelShard
    embedding: torch.Tensor
    readout_logit: torch.Tensor
    norm: torch.Tensor
    lm_head: torch.Tensor | object
    blocks: tuple[BlockWeights, ...]
    mtp: MTPWeights | None
    allocated_bytes: int
    steering: SteeringSidecarV2 | None = None
    mapped_host_bytes: int = 0
    expert_scale_scratch: tuple[torch.Tensor, torch.Tensor] | None = None
    draft_head: torch.Tensor | object | None = None

    @classmethod
    def load(
        cls,
        manifest: Mistral5Checkpoint,
        device: torch.device | str,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        include_mtp: bool = True,
        prepare_b12x_moe: bool = True,
        draft_head_quantization: str | None = None,
        gdp_quantization: str | None = None,
        dense_quantization: str | None = None,
        lm_head_quantization: str | None = None,
        expert_scale_compression: str | None = None,
        moe_w2_compact: str | None = None,
        k_shard_up_proj: bool | None = None,
        steering_sidecar: str | Path | None = None,
        tiered_packer: TieredExpertExtentPacker | None = None,
        host_allocator: HostWeightAllocator | None = None,
        mtp_overlay: str | Path | None = None,
        load_mtp_indexer: bool = True,
        load_draft_head: bool = False,
        core_storage=None,
        group: torch.distributed.ProcessGroup | None = None,
        lcm_shards: int | None = None,
        progress=None,
    ) -> Mistral5Weights:
        if draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError(
                f"draft_head_quantization must be None, 'nvfp4', or 'mxfp8', got {draft_head_quantization!r}"
            )
        if gdp_quantization not in (None, "mxfp8"):
            raise ValueError(f"gdp_quantization must be None or 'mxfp8', got {gdp_quantization!r}")
        if dense_quantization not in (None, "mxfp8"):
            raise ValueError(f"dense_quantization must be None or 'mxfp8', got {dense_quantization!r}")
        if lm_head_quantization not in (None, "bf12"):
            raise ValueError(
                f"lm_head_quantization must be None or 'bf12', got {lm_head_quantization!r}"
            )
        if expert_scale_compression not in (None, "csf"):
            raise ValueError(
                f"expert_scale_compression must be None or 'csf', got {expert_scale_compression!r}"
            )
        if moe_w2_compact not in (None, "auto", "e4m1", "e3m1"):
            raise ValueError(
                f"moe_w2_compact must be None, 'auto', 'e4m1', or 'e3m1', got {moe_w2_compact!r}"
            )
        if expert_scale_compression is not None and not prepare_b12x_moe:
            raise ValueError("expert_scale_compression requires prepare_b12x_moe=True")
        if expert_scale_compression is not None and tiered_packer is not None:
            raise ValueError("expert_scale_compression is not supported with tiered_packer")
        if moe_w2_compact is not None and not prepare_b12x_moe:
            raise ValueError("moe_w2_compact requires prepare_b12x_moe=True")
        if moe_w2_compact is not None and tiered_packer is not None:
            raise ValueError("moe_w2_compact cannot be combined with tiered_packer")
        if moe_w2_compact is not None:
            dev = torch.device(device)
            if dev.type != "cuda" or torch.cuda.get_device_capability(dev) not in ((12, 0), (12, 1)):
                raise ValueError(
                    f"moe_w2_compact={moe_w2_compact!r} requires an SM120/SM121 CUDA device, got {dev!r}"
                )
        if k_shard_up_proj is True and steering_sidecar is not None:
            raise ValueError("k_shard_up_proj=True is not supported with steering_sidecar")
        use_k_shard_up = (
            (shard.world_size > 1 and steering_sidecar is None)
            if k_shard_up_proj is None
            else bool(k_shard_up_proj)
        )
        load_mtp = bool(include_mtp and manifest.config.mtp is not None)
        standalone_draft_head = bool(load_draft_head and not load_mtp and draft_head_quantization is not None)
        if draft_head_quantization is not None and not load_mtp and not standalone_draft_head:
            raise ValueError(
                "draft_head_quantization requires include_mtp=True (with an MTP-enabled config) "
                "or load_draft_head=True"
            )
        before = allocated_tensor_bytes(device)
        loader_kwargs: dict[str, Any] = {}
        if expert_scale_compression is not None:
            loader_kwargs["expert_scale_compression"] = expert_scale_compression
        if dense_quantization is not None:
            loader_kwargs["dense_quantization"] = dense_quantization
        if moe_w2_compact is not None:
            loader_kwargs["moe_w2_compact"] = moe_w2_compact
        if group is not None and shard.world_size > 1:
            loader_kwargs["group"] = group
        with Mistral5WeightLoader(
            manifest,
            device,
            shard=shard,
            include_mtp=include_mtp,
            host_allocator=host_allocator,
            mtp_overlay=mtp_overlay,
            load_mtp_indexer=load_mtp_indexer,
            progress=progress,
            **loader_kwargs,
        ) as loader:
            draft_head: object | None = None
            with transient_storage_context(core_storage):
                embedding = loader.load_embeddings()
                readout_logit, norm = loader.load_readout()
                if lm_head_quantization == "bf12":
                    from hyperflare_recipes.components.bf12_csr import pack_bf12_csr_head

                    raw_lm_head = loader.load_lm_head(temporary=True)
                    if load_mtp and draft_head_quantization is not None:
                        mtp_norm = loader.load_tensor("mtp_norm.weight", temporary=True)
                        draft_head = _quantize_draft_head(
                            raw_lm_head,
                            draft_head_quantization,
                            norm_weight=mtp_norm,
                        )
                        del mtp_norm
                    elif standalone_draft_head:
                        draft_head = _quantize_draft_head(
                            raw_lm_head,
                            draft_head_quantization,
                            norm_weight=None,
                        )
                    lm_head: torch.Tensor | object = pack_bf12_csr_head(
                        raw_lm_head, group=group if shard.world_size > 1 else None
                    )
                    del raw_lm_head
                else:
                    lm_head = loader.load_lm_head()
                    if standalone_draft_head:
                        draft_head = _quantize_draft_head(
                            lm_head,
                            draft_head_quantization,
                            norm_weight=None,
                        )
            if lm_head_quantization == "bf12" and torch.device(device).type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
            # Group 4 MoE blocks per transient scope to bound repacking scratch without per-block MemPool churn.
            block_groups: list[list[FusedBlockSpec]] = []
            current_group: list[FusedBlockSpec] = []
            moe_in_group = 0
            for block in manifest.config.blocks:
                current_group.append(block)
                if block.is_moe:
                    moe_in_group += 1
                    if moe_in_group >= 4:
                        block_groups.append(current_group)
                        current_group = []
                        moe_in_group = 0
            if current_group:
                block_groups.append(current_group)
            loaded_blocks: list[BlockWeights] = []
            moe_layer_idx = 0
            for block_group in block_groups:
                with transient_storage_context(core_storage):
                    for block in block_group:
                        block_kwargs: dict[str, Any] = dict(
                            prepare_b12x=prepare_b12x_moe,
                            gdp_quantization=gdp_quantization,
                            tiered_packer=tiered_packer if block.is_moe else None,
                            moe_layer_idx=moe_layer_idx if block.is_moe else None,
                        )
                        if use_k_shard_up and block.is_moe:
                            block_kwargs["k_shard_up_proj"] = True
                        loaded_blocks.append(
                            loader.load_block(block.block_idx, **block_kwargs)
                        )
                        if block.is_moe:
                            moe_layer_idx += 1
            blocks = tuple(loaded_blocks)
            if load_mtp:
                with transient_storage_context(core_storage):
                    mtp_kwargs: dict[str, Any] = dict(
                        prepare_b12x=prepare_b12x_moe,
                        tiered_packer=tiered_packer if (manifest.config.mtp is not None and manifest.config.mtp.is_moe) else None,
                        moe_layer_idx=moe_layer_idx if (tiered_packer is not None and manifest.config.mtp is not None and manifest.config.mtp.is_moe) else None,
                        load_indexer=load_mtp_indexer,
                    )
                    if use_k_shard_up and manifest.config.mtp is not None and manifest.config.mtp.is_moe:
                        mtp_kwargs["k_shard_up_proj"] = True
                    mtp = loader.load_mtp(0, **mtp_kwargs)
                    if draft_head_quantization is not None:
                        mtp = replace(
                            mtp,
                            draft_head=(
                                draft_head
                                if draft_head is not None
                                else _quantize_draft_head(
                                    lm_head,
                                    draft_head_quantization,
                                    norm_weight=mtp.norm,
                                )
                            ),
                        )
            else:
                mtp = None
        steering = (
            SteeringSidecarV2.load(
                steering_sidecar,
                torch.device(device),
                hidden_size=manifest.config.dim,
                layer_count=len(manifest.config.blocks),
                label="Mistral 5",
            )
            if steering_sidecar is not None
            else None
        )
        loaded = cls(
            config=manifest.config,
            shard=shard,
            embedding=embedding,
            readout_logit=readout_logit,
            norm=norm,
            lm_head=lm_head,
            blocks=blocks,
            mtp=mtp,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            steering=steering,
            mapped_host_bytes=loader.mapped_host_bytes,
            expert_scale_scratch=getattr(loader, "_expert_scale_scratch", None),
            draft_head=draft_head if standalone_draft_head else None,
        )
        if lcm_shards is not None:
            annotate_mistral5_weights(loaded, lcm_shards=lcm_shards)
        return loaded


def planned_shard_shapes(
    config: Mistral5Config,
    shard: TensorParallelShard,
    *,
    block_idx: int | None = None,
) -> dict[str, tuple[int, ...]]:
    """Return expected rank-local tensor shapes for dry-checking TP1/TP2/TP4 sharding."""
    config.validate_shard(shard)
    world = shard.world_size
    gdp = config.gdp
    dsa = config.dsa
    moe = config.moe

    gdp_heads = gdp.n_v_heads // world
    gdp_q = gdp_heads * gdp.qk_head_dim
    gdp_k = gdp_heads * gdp.num_householder * gdp.qk_head_dim
    gdp_v = gdp_heads * gdp.num_householder * gdp.v_head_dim
    gdp_o = gdp_heads * gdp.v_head_dim

    q_local = (config.n_heads // world) * config.head_dim
    kv_rep = config.n_kv_heads * config.head_dim
    dense_inter = config.hidden_dim // world
    shared_inter = moe.shared_intermediate_dim // world
    expert_inter = config.local_expert_intermediate_for_block(block_idx, shard)

    return {
        "embedding": (config.vocab_size, config.dim),
        "lm_head": (config.vocab_size // world, config.dim),
        "norm": (config.dim,),
        "readout_logit": (config.wide_residual.num_residuals,),
        "gdp.wqkv_gate": (gdp_q + gdp_k + gdp_v + gdp_o, config.dim),
        "gdp.w_decay_beta": (gdp_heads * (1 + gdp.num_householder), config.dim),
        "gdp.wo": (config.dim, gdp_o),
        "gdp.conv1d": (gdp_q + gdp_k + gdp_v, gdp.conv_kernel_size),
        "gdp.A_log": (gdp_heads,),
        "gdp.dt_bias": (gdp_heads,),
        "gdp.o_norm": (gdp_o,),
        "sparse_mqa.qkv_proj": (q_local + 2 * kv_rep, config.dim),
        "sparse_mqa.wo": (config.dim, q_local),
        "dsa.wq_b": (dsa.n_heads * dsa.head_dim, config.dim),
        "dsa.wk_weights_proj": (dsa.head_dim + dsa.n_heads, config.dim),
        "dense_ffn.w1": (dense_inter, config.dim),
        "dense_ffn.w2": (config.dim, dense_inter),
        "moe.gate": (moe.num_experts, config.dim),
        "moe.router_biases": (moe.num_experts,),
        "moe.routed_expert_down_proj": (moe.expert_latent_dim, config.dim),
        "moe.routed_expert_norm": (moe.expert_latent_dim,),
        "moe.routed_expert_up_proj": (config.dim, moe.expert_latent_dim),
        "moe.experts.w1_weight": (moe.num_experts, expert_inter, moe.expert_latent_dim // 2),
        "moe.experts.w1_scale": (moe.num_experts, expert_inter, moe.expert_latent_dim // 32),
        "moe.experts.w2_weight": (moe.num_experts, moe.expert_latent_dim, expert_inter // 2),
        "moe.experts.w2_scale": (moe.num_experts, moe.expert_latent_dim, expert_inter // 32),
        "moe.shared_experts.w1": (shared_inter, config.dim),
        "moe.shared_experts.w2": (config.dim, shared_inter),
        "mtp.linear": (config.dim, (2 * config.dim) // world),
    }


_ALLOWED_EXTRA_MTP_OVERLAY_KEYS: frozenset[str] = frozenset(
    (
        "mtp_layers.0.global_kv_tap.in_norm.weight",
        "mtp_layers.0.global_kv_tap.q_down.weight",
        "mtp_layers.0.global_kv_tap.q_norm.weight",
        "mtp_layers.0.global_kv_tap.q_up.weight",
        "mtp_layers.0.global_kv_tap.attn_sink",
        "mtp_layers.0.global_kv_tap.o_down.weight",
        "mtp_layers.0.global_kv_tap.o_up.weight",
    )
)


class Mistral5WeightLoader(DirectWeightLoader):
    """Streaming safetensors loader for Mistral 5 supporting TP1, TP2, and TP4.

    Converts BF16 + FP32 UE8M0 ``qscale_weight`` linear projections directly to
    b12x ``MXFP8LinearWeight`` on GPU during streaming loads, shards GDP by
    heads, replicates Sparse MQA KV/DSA weights while sharding Q/O, and shards
    packed MXFP4 routed experts along ``expert_hidden_dim / tp`` for
    ``b12x.moe.fused_moe`` W4A8 execution.
    """

    def __init__(
        self,
        manifest: Mistral5Checkpoint,
        device: torch.device | str,
        *,
        shard: TensorParallelShard = TensorParallelShard(0, 1),
        prefixes: Sequence[str] | None = None,
        include_mtp: bool = True,
        include_vision: bool = False,
        validate_scales: bool = True,
        expert_scale_compression: str | None = None,
        dense_quantization: str | None = None,
        moe_w2_compact: str | None = None,
        group: torch.distributed.ProcessGroup | None = None,
        host_allocator: HostWeightAllocator | None = None,
        mtp_overlay: str | Path | None = None,
        load_mtp_indexer: bool = True,
        progress=None,
    ) -> None:
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)
        self.config = manifest.config
        self.shard = shard
        self.config.validate_shard(shard)
        self.include_mtp = bool(include_mtp)
        self.include_vision = bool(include_vision)
        self.validate_scales = bool(validate_scales)
        if expert_scale_compression not in (None, "csf"):
            raise ValueError(
                f"expert_scale_compression must be None or 'csf', got {expert_scale_compression!r}"
            )
        if dense_quantization not in (None, "mxfp8"):
            raise ValueError(f"dense_quantization must be None or 'mxfp8', got {dense_quantization!r}")
        if moe_w2_compact not in (None, "auto", "e4m1", "e3m1"):
            raise ValueError(
                f"moe_w2_compact must be None, 'auto', 'e4m1', or 'e3m1', got {moe_w2_compact!r}"
            )
        self.expert_scale_compression: str | None = expert_scale_compression
        self.dense_quantization: str | None = dense_quantization
        self.moe_w2_compact: str | None = moe_w2_compact
        self.group = group
        self._expert_scale_scratch: tuple[torch.Tensor, torch.Tensor] | None = None
        self.host_allocator: HostWeightAllocator | None = host_allocator
        self.mapped_host_bytes: int = 0
        if mtp_overlay is not None and not self.include_mtp:
            raise ValueError("mtp_overlay requires include_mtp=True")
        self.mtp_overlay = None if mtp_overlay is None else Path(mtp_overlay).expanduser().resolve()
        self.load_mtp_indexer = bool(load_mtp_indexer)
        self._overlay_keys: set[str] = set()
        self._overlay_storage_ptrs: set[int] = set()
        self._overlay_copied_bytes: int = 0

    def __enter__(self):
        super().__enter__()
        self._overlay_keys.clear()
        self._overlay_storage_ptrs.clear()
        self._overlay_copied_bytes = 0
        if self.mtp_overlay is not None:
            try:
                from safetensors import safe_open

                with safe_open(str(self.mtp_overlay), framework="pt", device="cpu") as handle:
                    overlay_keys = set(handle.keys())
                    non_mtp = sorted(k for k in overlay_keys if not k.startswith("mtp_"))
                    if non_mtp:
                        raise ValueError(
                            f"MTP overlay {self.mtp_overlay} contains non-MTP keys: {non_mtp[:5]}"
                        )
                    unknown = sorted(
                        k
                        for k in overlay_keys
                        if k not in self._sources and k not in _ALLOWED_EXTRA_MTP_OVERLAY_KEYS
                    )
                    if unknown:
                        raise ValueError(
                            f"MTP overlay {self.mtp_overlay} contains unrecognized MTP keys: {unknown[:5]}"
                        )
                    scale_suffixes = (".qscale_weight", ".weight_scale")
                    for k in sorted(overlay_keys):
                        if k.endswith(".weight"):
                            prefix = k[: -len(".weight")]
                            for suf in scale_suffixes:
                                scale_key = f"{prefix}{suf}"
                                if scale_key in self._sources and scale_key not in overlay_keys:
                                    raise ValueError(
                                        f"MTP overlay {self.mtp_overlay} overrides {k!r} without matching "
                                        f"{scale_key!r}; checkpoint block scales would be stale"
                                    )
                        else:
                            for suf in scale_suffixes:
                                if k.endswith(suf):
                                    weight_key = f"{k[: -len(suf)]}.weight"
                                    if weight_key in self._sources and weight_key not in overlay_keys:
                                        raise ValueError(
                                            f"MTP overlay {self.mtp_overlay} overrides {k!r} without matching "
                                            f"{weight_key!r}; checkpoint weights and block scales would be mismatched"
                                        )
                    for k in sorted(overlay_keys):
                        if not self.load_mtp_indexer and ".attention.indexer." in k:
                            continue
                        tensor = handle.get_tensor(k)
                        if k in self._sources:
                            base_src = self._sources[k]
                            if tuple(tensor.shape) != tuple(base_src.shape):
                                raise ValueError(
                                    f"MTP overlay {self.mtp_overlay} key {k!r} has shape {tuple(tensor.shape)}, "
                                    f"expected checkpoint shape {tuple(base_src.shape)}"
                                )
                            if tensor.dtype != base_src.dtype:
                                raise ValueError(
                                    f"MTP overlay {self.mtp_overlay} key {k!r} has dtype {tensor.dtype}, "
                                    f"expected checkpoint dtype {base_src.dtype}"
                                )
                        tensor = tensor.contiguous()
                        self._sources[k] = tensor
                        self._overlay_keys.add(k)
                        self._overlay_storage_ptrs.add(tensor.untyped_storage().data_ptr())
            except BaseException:
                self._overlay_keys.clear()
                self._overlay_storage_ptrs.clear()
                self._overlay_copied_bytes = 0
                super().__exit__(*sys.exc_info())
                raise
        return self

    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            self._overlay_keys.clear()
            self._overlay_storage_ptrs.clear()
            self._overlay_copied_bytes = 0

    def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
        self._require_open()
        source = self._sources[name]
        if extent is not None:
            source = source[extent]
        empty = torch.empty if temporary else persistent_empty
        target = empty(source.shape, dtype=source.dtype if dtype is None else dtype, device=self.device)
        self._copy(target, source)
        if name not in self._overlay_keys:
            from ignition.preparation import provenance

            provenance.record(
                target,
                tensor_name=name,
                ranges=provenance.ranges_of(extent, self._sources[name].shape),
                packing=str(target.dtype).removeprefix("torch."),
            )
        return target

    def _copy(self, destination, source, *, numeric=True):
        if (
            self._overlay_keys
            and isinstance(source, torch.Tensor)
            and source.device.type == "cpu"
            and source.untyped_storage().data_ptr() in self._overlay_storage_ptrs
        ):
            if tuple(source.shape) != tuple(destination.shape):
                raise ValueError(
                    f"Weight copy shape mismatch: source {tuple(source.shape)} != "
                    f"destination {tuple(destination.shape)}"
                )
            src_cpu = source if source.dtype == destination.dtype else source.to(dtype=destination.dtype)
            destination.copy_(src_cpu)
            if numeric:
                record_numeric_tensor(destination)
            self._overlay_copied_bytes += destination.numel() * destination.element_size()
            if self._display is not None:
                self._display.update(self._session.payload_bytes + self._overlay_copied_bytes)
            return
        super()._copy(destination, source, numeric=numeric)
        if self._display is not None and self._overlay_copied_bytes:
            self._display.update(self._session.payload_bytes + self._overlay_copied_bytes)

    @property
    def quantization(self) -> Mapping[str, Any]:
        return {}

    def _selected_names(self) -> set[str]:
        selected: set[str] = set()
        for name in self.manifest.tensors:
            if not self.include_mtp and name.startswith("mtp_"):
                continue
            if not self.include_vision and name.startswith(_VISION_PREFIXES):
                continue
            if self.prefixes is not None and not name.startswith(self.prefixes):
                continue
            selected.add(name)
        return selected

    def _has_qscale(self, prefix: str) -> bool:
        return f"{prefix}.qscale_weight" in self._sources

    def load_bf16_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        return self.load_bf16_linear_group((prefix,), row_ranges=(rows,), column_range=columns, temporary=temporary)

    def load_bf16_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> torch.Tensor:
        self._require_open()
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        if not prefixes or len(prefixes) != len(ranges):
            raise ValueError("BF16 linear group requires matching prefixes and row_ranges")
        slices = []
        for prefix, row_range in zip(prefixes, ranges, strict=True):
            source = self._sources[f"{prefix}.weight"]
            if source.ndim != 2 or source.dtype != torch.bfloat16:
                raise ValueError(f"{prefix}.weight: expected 2D BF16 matrix, got {source.dtype} {tuple(source.shape)}")
            r0, r1 = _aligned_range(row_range, source.shape[0], 1)
            c0, c1 = _aligned_range(column_range, source.shape[1], 1)
            slices.append(source[r0:r1, c0:c1])
        cols = slices[0].shape[1]
        if any(s.shape[1] != cols for s in slices):
            raise ValueError("Fused BF16 linear group projections must share input width")
        total_rows = sum(s.shape[0] for s in slices)
        alloc = torch.empty if temporary else persistent_empty
        out = alloc((total_rows, cols), dtype=torch.bfloat16, device=self.device)
        offset = 0
        for s in slices:
            stop = offset + s.shape[0]
            self._copy(out[offset:stop], s)
            offset = stop
        self._session.flush()
        return out

    def load_mxfp8_linear(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> MXFP8LinearWeight | torch.Tensor:
        return self.load_mxfp8_linear_group(
            (prefix,),
            row_ranges=(rows,),
            column_range=columns,
            temporary=temporary,
        )

    def load_mxfp8_linear_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        temporary: bool = False,
    ) -> MXFP8LinearWeight | torch.Tensor:
        """Load BF16 or FP8_E4M3 + FP32 ``qscale_weight`` slices and pack into one ``MXFP8LinearWeight``.

        When a projection has no checkpoint ``qscale_weight`` tensor, falls back to BF16 unless
        ``self.dense_quantization == "mxfp8"``, in which case 128-aligned per-rank slices are
        quantized via ``quantize_bf16_linear_as_mxfp8``.
        """
        self._require_open()
        prefixes = tuple(prefixes)
        ranges = (None,) * len(prefixes) if row_ranges is None else tuple(row_ranges)
        if not prefixes or len(prefixes) != len(ranges):
            raise ValueError("MXFP8 linear group requires matching prefixes and row_ranges")
        has_scales = [self._has_qscale(p) for p in prefixes]
        if not any(has_scales):
            if self.dense_quantization != "mxfp8":
                return self.load_bf16_linear_group(
                    prefixes, row_ranges=ranges, column_range=column_range, temporary=temporary
                )
            total_rows = 0
            cols: int | None = None
            for prefix, row_range in zip(prefixes, ranges, strict=True):
                source = self._sources[f"{prefix}.weight"]
                if source.ndim != 2 or source.dtype != torch.bfloat16:
                    raise ValueError(
                        f"{prefix}.weight: expected 2D BF16 matrix, got {source.dtype} {tuple(source.shape)}"
                    )
                r0, r1 = _aligned_range(row_range, source.shape[0], 1)
                c0, c1 = _aligned_range(column_range, source.shape[1], 1)
                total_rows += r1 - r0
                width = c1 - c0
                if cols is None:
                    cols = width
                elif width != cols:
                    raise ValueError("Fused MXFP8 linear group projections must share input width")
            assert cols is not None
            if total_rows % 128 != 0 or cols % 128 != 0:
                raise ValueError(
                    "Dense MXFP8 quantization requires 128-aligned per-rank dimensions "
                    f"for {prefixes}: got {(total_rows, cols)} at TP{self.shard.world_size}"
                )
            bf16_weight = self.load_bf16_linear_group(
                prefixes, row_ranges=ranges, column_range=column_range, temporary=True
            )
            alloc = None if temporary else persistent_empty
            packed = quantize_bf16_linear_as_mxfp8(bf16_weight, allocate=alloc, rows_per_chunk=1024)
            del bf16_weight
            return packed
        if not all(has_scales):
            raise ValueError(f"Mixed qscale_weight presence in linear group: {prefixes}")

        w_slices = []
        s_slices = []
        src_dtype: torch.dtype | None = None
        for prefix, row_range in zip(prefixes, ranges, strict=True):
            w_src = self._sources[f"{prefix}.weight"]
            s_src = self._sources[f"{prefix}.qscale_weight"]
            if w_src.ndim != 2 or w_src.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
                raise ValueError(
                    f"{prefix}.weight: expected 2D BF16 or FP8_E4M3 matrix, got {w_src.dtype} {tuple(w_src.shape)}"
                )
            if src_dtype is None:
                src_dtype = w_src.dtype
            elif w_src.dtype != src_dtype:
                raise ValueError(
                    f"Mixed source dtypes in MXFP8 linear group {prefixes}: {src_dtype} vs {w_src.dtype}"
                )
            n, k = (int(d) for d in w_src.shape)
            if k % 32 != 0 or s_src.ndim != 2 or s_src.dtype != torch.float32 or tuple(s_src.shape) != (n, k // 32):
                raise ValueError(f"{prefix}.qscale_weight: expected FP32 {(n, k // 32)}, got {s_src.dtype} {tuple(s_src.shape)}")
            r0, r1 = _aligned_range(row_range, n, 1)
            c0, c1 = _aligned_range(column_range, k, 32)
            w_slices.append(w_src[r0:r1, c0:c1])
            s_slices.append(s_src[r0:r1, c0 // 32 : c1 // 32])

        cols = w_slices[0].shape[1]
        if any(w.shape[1] != cols for w in w_slices):
            raise ValueError("Fused MXFP8 linear group projections must share input width")
        total_rows = sum(w.shape[0] for w in w_slices)
        assert src_dtype is not None

        # Stage source + FP32 scale inputs temporarily on GPU, then pack into persistent MXFP8 storage.
        w_stage = torch.empty((total_rows, cols), dtype=src_dtype, device=self.device)
        scale_stage = torch.empty((total_rows, cols // 32), dtype=torch.float32, device=self.device)
        offset = 0
        for w_part, s_part in zip(w_slices, s_slices, strict=True):
            stop = offset + w_part.shape[0]
            self._copy(w_stage[offset:stop], w_part, numeric=False)
            self._copy(scale_stage[offset:stop], s_part, numeric=False)
            offset = stop
        self._session.flush()
        allocate = None if temporary else persistent_empty
        if src_dtype == torch.float8_e4m3fn:
            return pack_prequantized_mxfp8_with_qscale(
                w_stage,
                scale_stage,
                allocate=allocate,
                retain_scale_rows=False,
                validate_scales=self.validate_scales,
            )
        return quantize_bf16_with_qscale_to_mxfp8(
            w_stage,
            scale_stage,
            allocate=allocate,
            retain_scale_rows=False,
            validate_scales=self.validate_scales,
        )

    def _load_fp32_vector(self, name: str, *, extent=None, temporary: bool = False) -> torch.Tensor:
        raw = self.load_tensor(name, extent=extent, temporary=True)
        vec = raw.float().contiguous()
        if temporary:
            return vec
        out = persistent_copy(vec)
        record_numeric_tensor(out)
        return out

    def load_wide_residual(
        self,
        prefix: str,
        branch: Literal["attention", "ffn"],
        *,
        temporary: bool = False,
    ) -> WideResidualWeights:
        conn = f"{prefix}.{branch}_connection"
        return WideResidualWeights(
            read_logit=self._load_fp32_vector(f"{conn}.reader.read_logit", temporary=temporary),
            write_logit=self._load_fp32_vector(f"{conn}.writer.write_logit", temporary=temporary),
            retention_logit=self._load_fp32_vector(
                f"{conn}.writer.discount.retention_logit", temporary=temporary
            ),
        )

    def load_embeddings(self, *, temporary: bool = False) -> torch.Tensor:
        if self.host_allocator is not None and not temporary:
            from ignition.preparation import provenance

            name = "tok_embeddings.weight"
            entry = self.manifest.tensors[name]
            shard_path = self.manifest.snapshot / entry.shard
            if shard_path.is_file():
                from safetensors import safe_open

                with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                    cpu_tensor = handle.get_tensor(name)
                region = self.host_allocator(name, tuple(cpu_tensor.shape), cpu_tensor.dtype)
                region.host_view.copy_(cpu_tensor)
                del cpu_tensor
                dest = region.device_view
                record_numeric_tensor(dest)
            else:
                self._require_open()
                source = self._sources[name]
                region = self.host_allocator(name, tuple(source.shape), source.dtype)
                dest = region.device_view
                self._copy(dest, source)
                self._session.flush()
            provenance.record(
                dest,
                tensor_name=name,
                ranges=provenance.ranges_of(None, tuple(dest.shape)),
                packing=str(dest.dtype).removeprefix("torch."),
            )
            self.mapped_host_bytes += int(region.nbytes)
            return dest
        return self.load_tensor("tok_embeddings.weight", temporary=temporary)

    def load_readout(self, *, temporary: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        read_logit = self._load_fp32_vector("wide_residual_readout.read_logit", temporary=temporary)
        norm = self.load_tensor("norm.weight", temporary=temporary)
        return read_logit, norm

    def load_lm_head(self, *, temporary: bool = False) -> torch.Tensor:
        rows = self.shard.partition(self.config.vocab_size)
        return self.load_bf16_linear("output", rows=rows, temporary=temporary)

    def load_gdp(
        self,
        prefix: str,
        *,
        quantize_mxfp8: bool = False,
        temporary: bool = False,
    ) -> GDPWeights:
        """Load head-sharded weights for one Gated DeltaProduct layer.

        When ``quantize_mxfp8=True``, dynamically quantizes ``wqkv_gate`` and ``wo`` to
        packed MXFP8 while keeping ``w_decay_beta``, ``conv1d``, ``A_log``, ``dt_bias``,
        and ``o_norm`` in native BF16/FP32. Requires 128-aligned rank-local dimensions.
        """
        gdp = self.config.gdp
        attn = f"{prefix}.attention"
        head_range = self.shard.partition(gdp.n_v_heads)
        local_heads = head_range[1] - head_range[0]

        q_range = self.shard.partition(gdp.q_dim, alignment=gdp.qk_head_dim)
        k_range = self.shard.partition(gdp.k_dim, alignment=gdp.num_householder * gdp.qk_head_dim)
        v_range = self.shard.partition(gdp.v_dim, alignment=gdp.num_householder * gdp.v_head_dim)
        o_range = self.shard.partition(gdp.output_dim, alignment=gdp.v_head_dim)
        beta_range = self.shard.partition(gdp.beta_dim, alignment=gdp.num_householder)

        local_qkv_rows = (
            (q_range[1] - q_range[0])
            + (k_range[1] - k_range[0])
            + (v_range[1] - v_range[0])
            + (o_range[1] - o_range[0])
        )
        local_o_cols = o_range[1] - o_range[0]
        gdp_qscale_flags = [self._has_qscale(f"{attn}.{k}") for k in ("wq", "wk", "wv", "wo_gate", "wo")]
        has_gdp_qscale = any(gdp_qscale_flags)
        if has_gdp_qscale and not all(gdp_qscale_flags):
            raise ValueError(
                f"{attn}: mixed qscale_weight presence across GDP wq/wk/wv/wo_gate/wo projections"
            )
        if (quantize_mxfp8 or has_gdp_qscale) and (
            self.config.dim % 128 != 0 or local_qkv_rows % 128 != 0 or local_o_cols % 128 != 0
        ):
            raise ValueError(
                "GDP MXFP8 quantization requires 128-aligned per-rank dimensions "
                f"(dim={self.config.dim}, wqkv_gate_rows={local_qkv_rows}, wo_cols={local_o_cols} "
                f"at TP{self.shard.world_size})"
            )

        if has_gdp_qscale:
            wqkv_gate: MXFP8LinearWeight | torch.Tensor = self.load_mxfp8_linear_group(
                (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv", f"{attn}.wo_gate"),
                row_ranges=(q_range, k_range, v_range, o_range),
                temporary=temporary,
            )
        elif quantize_mxfp8:
            alloc = None if temporary else persistent_empty
            wqkv_bf16 = self.load_bf16_linear_group(
                (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv", f"{attn}.wo_gate"),
                row_ranges=(q_range, k_range, v_range, o_range),
                temporary=True,
            )
            wqkv_gate = quantize_bf16_linear_as_mxfp8(
                wqkv_bf16, allocate=alloc, rows_per_chunk=1024, retain_scale_rows=False
            )
            del wqkv_bf16
        else:
            wqkv_gate = self.load_bf16_linear_group(
                (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv", f"{attn}.wo_gate"),
                row_ranges=(q_range, k_range, v_range, o_range),
                temporary=temporary,
            )
        w_decay_beta = self.load_bf16_linear_group(
            (f"{attn}.w_decay", f"{attn}.w_beta"),
            row_ranges=(head_range, beta_range),
            temporary=temporary,
        )
        if has_gdp_qscale:
            wo: MXFP8LinearWeight | torch.Tensor = self.load_mxfp8_linear(
                f"{attn}.wo", columns=o_range, temporary=temporary
            )
        elif quantize_mxfp8:
            alloc = None if temporary else persistent_empty
            wo_bf16 = self.load_bf16_linear(f"{attn}.wo", columns=o_range, temporary=True)
            wo = quantize_bf16_linear_as_mxfp8(
                wo_bf16, allocate=alloc, rows_per_chunk=1024, retain_scale_rows=False
            )
            del wo_bf16
        else:
            wo = self.load_bf16_linear(f"{attn}.wo", columns=o_range, temporary=temporary)
        conv1d = self.load_bf16_linear_group(
            (f"{attn}.q_conv1d", f"{attn}.k_conv1d", f"{attn}.v_conv1d"),
            row_ranges=(q_range, k_range, v_range),
            temporary=temporary,
        )
        a_log = self._load_fp32_vector(f"{attn}.decay.A_log", extent=slice(*head_range), temporary=temporary)
        dt_bias = self._load_fp32_vector(f"{attn}.decay.dt_bias", extent=slice(*head_range), temporary=temporary)
        o_norm = self.load_tensor(f"{attn}.o_norm.weight", extent=slice(*o_range), temporary=temporary)
        return GDPWeights(
            wqkv_gate=wqkv_gate,
            w_decay_beta=w_decay_beta,
            wo=wo,
            conv1d=conv1d,
            A_log=a_log,
            dt_bias=dt_bias,
            o_norm=o_norm,
            q_dim=q_range[1] - q_range[0],
            k_dim=k_range[1] - k_range[0],
            v_dim=v_range[1] - v_range[0],
            output_dim=o_range[1] - o_range[0],
            local_heads=local_heads,
        )

    def load_dsa_indexer(
        self,
        prefix: str,
        *,
        dsa: DSAConfig,
        temporary: bool = False,
    ) -> DSAIndexerWeights:
        """Load replicated DSA lightning indexer weights."""
        idx = f"{prefix}.attention.indexer"
        q_norm_w, q_norm_b, k_norm_w, k_norm_b = self.load_tensors(
            (
                f"{idx}.q_input_norm.weight",
                f"{idx}.q_input_norm.bias",
                f"{idx}.k_norm.weight",
                f"{idx}.k_norm.bias",
            ),
            temporary=temporary,
        )
        wq_b = self.load_mxfp8_linear(f"{idx}.wq_b", temporary=temporary)
        wk_weights_proj = self.load_bf16_linear_group(
            (f"{idx}.wk", f"{idx}.weights_proj"), temporary=temporary
        )
        return DSAIndexerWeights(
            q_input_norm_weight=q_norm_w,
            q_input_norm_bias=q_norm_b,
            wq_b=wq_b,
            wk_weights_proj=wk_weights_proj,
            k_norm_weight=k_norm_w,
            k_norm_bias=k_norm_b,
            head_dim=dsa.head_dim,
            n_heads=dsa.n_heads,
        )

    def load_sparse_mqa(
        self,
        prefix: str,
        *,
        has_indexer: bool,
        dsa: DSAConfig,
        temporary: bool = False,
    ) -> SparseMQAWeights:
        """Load Sparse MQA weights (Q/O sharded by ``n_heads / tp``, single KV head and DSA replicated)."""
        attn = f"{prefix}.attention"
        head_dim = self.config.head_dim
        q_range = self.shard.partition(self.config.n_heads * head_dim, alignment=head_dim)
        kv_size = self.config.n_kv_heads * head_dim
        kv_range = (0, kv_size)
        qkv_proj = self.load_mxfp8_linear_group(
            (f"{attn}.wq", f"{attn}.wk", f"{attn}.wv"),
            row_ranges=(q_range, kv_range, kv_range),
            temporary=temporary,
        )
        wo = self.load_mxfp8_linear(f"{attn}.wo", columns=q_range, temporary=temporary)
        indexer = self.load_dsa_indexer(prefix, dsa=dsa, temporary=temporary) if has_indexer else None
        q_size = q_range[1] - q_range[0]
        return SparseMQAWeights(
            qkv_proj=qkv_proj,
            wo=wo,
            indexer=indexer,
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=q_size // head_dim,
        )

    def load_dense_ffn(
        self,
        prefix: str,
        *,
        subpath: str = "ffn.ffn",
        intermediate_size: int | None = None,
        temporary: bool = False,
    ) -> UngatedMLPWeights:
        """Load rank-local MXFP8 or BF16 weights for a dense FFN or shared expert."""
        inter = self.config.hidden_dim if intermediate_size is None else intermediate_size
        inter_range = self.shard.partition(inter, alignment=32)
        base = f"{prefix}.{subpath}"
        w1 = self.load_mxfp8_linear(f"{base}.w1", rows=inter_range, temporary=temporary)
        w2 = self.load_mxfp8_linear(f"{base}.w2", columns=inter_range, temporary=temporary)
        return UngatedMLPWeights(w1=w1, w2=w2)

    @staticmethod
    def _aligned_csf_scale_scratch_dims(local: int, latent: int) -> tuple[int, int, int, int]:
        return (
            (local + 127) // 128 * 128,
            ((latent // 32) + 3) // 4 * 4,
            (latent + 127) // 128 * 128,
            ((local // 32) + 3) // 4 * 4,
        )

    def _get_expert_scale_scratch(
        self, count: int, latent: int, local: int, *, temporary: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate (once) and slice shared caller-owned MXFP4 CSF expansion buffers."""
        w1_need_rows, w1_need_cols, w2_need_rows, w2_need_cols = (
            self._aligned_csf_scale_scratch_dims(local, latent)
        )
        w1_shape = (count, w1_need_rows, w1_need_cols)
        w2_shape = (count, w2_need_rows, w2_need_cols)
        if temporary:
            return (
                torch.empty(w1_shape, dtype=torch.uint8, device=self.device),
                torch.empty(w2_shape, dtype=torch.uint8, device=self.device),
            )
        if self._expert_scale_scratch is None:
            moe_cfg = self.config.moe
            max_experts = moe_cfg.num_experts
            first, last = self.shard.partition(moe_cfg.expert_hidden_dim, alignment=128)
            max_local = last - first
            max_w1_rows, _, _, max_w2_cols = self._aligned_csf_scale_scratch_dims(
                max_local, latent
            )
            # Allocate shared mutable expansion scratch inside retained_storage_context()
            # so it lives outside both strict CoreStorage.transient() and
            # PersistentTensorArena (no export_zero_ranges slab aliasing, safe for
            # disposable-replay sentinel poisoning).
            with retained_storage_context():
                self._expert_scale_scratch = (
                    torch.empty(
                        (max_experts, max_w1_rows, w1_need_cols),
                        dtype=torch.uint8,
                        device=self.device,
                    ),
                    torch.empty(
                        (max_experts, w2_need_rows, max_w2_cols),
                        dtype=torch.uint8,
                        device=self.device,
                    ),
                )
        w1_buf, w2_buf = self._expert_scale_scratch
        w1_need = count * w1_need_rows * w1_need_cols
        w2_need = count * w2_need_rows * w2_need_cols
        if w1_need > w1_buf.numel() or w2_need > w2_buf.numel():
            raise ValueError(
                f"expert_scale_scratch too small for (count={count}, latent={latent}, local={local})"
            )
        return (
            w1_buf.reshape(-1)[:w1_need].view(w1_shape),
            w2_buf.reshape(-1)[:w2_need].view(w2_shape),
        )

    def load_routed_experts(
        self,
        prefix: str,
        *,
        expert_ids: Sequence[int] | None = None,
        expert_hidden_dim: int | None = None,
        prepare_b12x: bool = True,
        scale_compression: str | None = None,
        moe_w2_compact: str | None = None,
        temporary: bool = False,
    ) -> PreparedExperts | RoutedMXFP4Weights | Mistral5CompactMoEWeights:
        """Load packed MXFP4 routed experts sharded along ``expert_hidden_dim / tp``."""
        self._require_open()
        effective_compression = (
            self.expert_scale_compression if scale_compression is None else scale_compression
        )
        effective_compact = (
            getattr(self, "moe_w2_compact", None)
            if moe_w2_compact is None
            else moe_w2_compact
        )
        if effective_compact not in (None, "auto", "e4m1", "e3m1"):
            raise ValueError(
                f"moe_w2_compact must be None, 'auto', 'e4m1', or 'e3m1', got {effective_compact!r}"
            )
        if effective_compression is not None and not prepare_b12x:
            raise ValueError("expert_scale_compression requires prepare_b12x=True")
        if effective_compact is not None and not prepare_b12x:
            raise ValueError("moe_w2_compact requires prepare_b12x=True")
        use_compact = bool(prepare_b12x and effective_compact is not None)
        use_csf = bool(prepare_b12x and not use_compact and effective_compression == "csf")
        if use_compact:
            from hyperflare_recipes.components.sm103 import is_sm103

            if is_sm103(self.device):
                raise ValueError("SM103 FP4 experts do not support compact W2 packing (--moe-w2-compact)")
            if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device) not in (
                (12, 0),
                (12, 1),
            ):
                raise ValueError(
                    "--moe-w2-compact requires SM120 or SM121 GPUs, "
                    f"got SM{torch.cuda.get_device_capability(self.device)}"
                )
        if use_csf:
            from hyperflare_recipes.components.sm103 import is_sm103

            if is_sm103(self.device):
                raise ValueError("SM103 FP4 experts do not support load-time scale compression")
        moe_cfg = self.config.moe
        ids = tuple(range(moe_cfg.num_experts)) if expert_ids is None else tuple(expert_ids)
        if not ids:
            raise ValueError("expert_ids must be nonempty")
        count = len(ids)
        latent = moe_cfg.expert_latent_dim
        inter = moe_cfg.expert_hidden_dim if expert_hidden_dim is None else expert_hidden_dim
        first, last, valid = self.config.partition_routed_experts(
            None, self.shard, expert_hidden_dim=inter
        )
        local = last - first

        # Validate per-expert source shape and dtype for all experts even when valid == 0 on this rank.
        for expert in ids:
            ep = f"{prefix}.experts.{expert}"
            w1_src = self._sources[f"{ep}.w1.weight"]
            s1_src = self._sources[f"{ep}.w1.weight_scale"]
            w2_src = self._sources[f"{ep}.w2.weight"]
            s2_src = self._sources[f"{ep}.w2.weight_scale"]
            if (
                w1_src.dtype != torch.uint8 or tuple(w1_src.shape) != (inter, latent // 2)
                or s1_src.dtype != torch.uint8 or tuple(s1_src.shape) != (inter, latent // 32)
                or w2_src.dtype != torch.uint8 or tuple(w2_src.shape) != (latent, inter // 2)
                or s2_src.dtype != torch.uint8 or tuple(s2_src.shape) != (latent, inter // 32)
            ):
                raise ValueError(f"{ep}: unexpected MXFP4 expert geometry or dtype")

        # b12x W4A8 preparation repacks logical FP4 weights and UE8M0 scales in place only when
        # their logical dimensions match b12x's packed W4A8 shapes (and scales are not
        # CSF-compressed); unaligned or CSF-compressed matrices allocate fresh storage via
        # ``allocate`` and discard the inputs, so stage those transiently.
        reuse_w1, reuse_s1 = (
            _mxfp4_source_reuse(local, latent, activation_mode="a8", packing=None, n64_repack=False)
            if prepare_b12x
            else (True, True)
        )
        reuse_w2, reuse_s2 = (
            _mxfp4_source_reuse(latent, local, activation_mode="a8", packing=None, n64_repack=False)
            if prepare_b12x
            else (True, True)
        )
        w1 = (torch.empty if (temporary or use_compact or not reuse_w1) else persistent_empty)(
            (count, local, latent // 2), dtype=torch.uint8, device=self.device
        )
        s1 = (torch.empty if (temporary or use_csf or use_compact or not reuse_s1) else persistent_empty)(
            (count, local, latent // 32), dtype=torch.uint8, device=self.device
        )
        w2 = (torch.empty if (temporary or use_compact or not reuse_w2) else persistent_empty)(
            (count, latent, local // 2), dtype=torch.uint8, device=self.device
        )
        s2 = (torch.empty if (temporary or use_csf or use_compact or not reuse_s2) else persistent_empty)(
            (count, latent, local // 32), dtype=torch.uint8, device=self.device
        )
        if valid < local:
            w1[:, valid:, :].zero_()
            s1[:, valid:, :].fill_(127)
            w2[:, :, valid // 2 :].zero_()
            s2[:, :, valid // 32 :].fill_(127)

        flush_stride = 64
        if valid > 0:
            for idx, expert in enumerate(ids):
                ep = f"{prefix}.experts.{expert}"
                w1_src = self._sources[f"{ep}.w1.weight"]
                s1_src = self._sources[f"{ep}.w1.weight_scale"]
                w2_src = self._sources[f"{ep}.w2.weight"]
                s2_src = self._sources[f"{ep}.w2.weight_scale"]
                self._copy(w1[idx, :valid], w1_src[first : first + valid], numeric=not prepare_b12x)
                self._copy(s1[idx, :valid], s1_src[first : first + valid], numeric=not prepare_b12x)
                self._copy(
                    w2[idx, :, : valid // 2],
                    w2_src[:, first // 2 : (first + valid) // 2],
                    numeric=not prepare_b12x,
                )
                self._copy(
                    s2[idx, :, : valid // 32],
                    s2_src[:, first // 32 : (first + valid) // 32],
                    numeric=not prepare_b12x,
                )
                if (idx + 1) % flush_stride == 0:
                    self._session.flush()
            self._session.flush()

        if not prepare_b12x:
            return RoutedMXFP4Weights(w1_weight=w1, w1_scale=s1, w2_weight=w2, w2_scale=s2)

        if use_compact:
            from b12x.decode import pack_mistral5_compact_moe

            ones = torch.ones((count,), dtype=torch.float32, device=self.device)
            compact = pack_mistral5_compact_moe(
                w1,
                s1,
                w2,
                s2,
                ones,
                ones,
                w2_format=effective_compact,
                allocate=None if temporary else persistent_empty,
                group=self.group,
            )
            del w1, s1, w2, s2, ones
            for t in (
                compact.w1_rp,
                compact.w1_csf_storage,
                compact.expert_n128_off,
                compact.expert_k_live,
                compact.expert_k_off,
                compact.w2_t,
                compact.w2_s_row,
                compact.alpha1,
                compact.alpha2,
            ):
                record_numeric_tensor(t)
            return compact

        from b12x.moe import fused_moe as moe

        clamp_scale = self.config.squared_relu_tanh_clamp_scale
        activation = (
            moe.ActivationSpec(
                mode="a8",
                nonlinearity="clamped_relu2",
                io_dtype=torch.bfloat16,
                relu2_clamp_scale=clamp_scale,
            )
            if clamp_scale is not None
            else moe.ActivationSpec(mode="a8", nonlinearity="relu2", io_dtype=torch.bfloat16)
        )
        plan_kwargs: dict[str, Any] = {}
        prepare_kwargs: dict[str, Any] = {}
        if use_csf:
            plan_kwargs["constraints"] = moe.WeightPlanConstraints(scale_compression="csf")
            prepare_kwargs["scale_scratch"] = self._get_expert_scale_scratch(
                count, latent, local, temporary=temporary
            )
        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=activation,
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=latent, intermediate_size=local),
            **plan_kwargs,
        )
        ones = (
            torch.ones((count,), dtype=torch.float32, device=self.device)
            if temporary
            else persistent_empty((count,), dtype=torch.float32, device=self.device).fill_(1.0)
        )
        record_numeric_tensor(ones)
        packed = moe.PackedWeights(
            w13=w1,
            w2=w2,
            w13_block_scales=s1,
            w2_block_scales=s2,
            w13_global_scales=ones,
            w2_global_scales=ones,
        )
        return prepare_experts_weights(
            plan=plan,
            weights=packed,
            allocate=None if temporary else persistent_empty,
            **prepare_kwargs,
        )

    def load_latent_moe(
        self,
        prefix: str,
        *,
        with_wide_residual: bool,
        with_shortcut: bool,
        expert_ids: Sequence[int] | None = None,
        expert_hidden_dim: int | None = None,
        prepare_b12x: bool = True,
        k_shard_up_proj: bool = False,
        tiered_packer: TieredExpertExtentPacker | None = None,
        moe_layer_idx: int | None = None,
        temporary: bool = False,
    ) -> LatentMoEWeights:
        """Load one shortcut latent MoE layer (router, latent projs, MXFP4 experts, shared expert)."""
        shortcut_read_logit = (
            self._load_fp32_vector(f"{prefix}.shortcut_moe_reader.read_logit", temporary=temporary)
            if (with_wide_residual and with_shortcut)
            else None
        )
        shortcut_norm = (
            self.load_tensor(f"{prefix}.shortcut_moe_pre_norm.weight", temporary=temporary)
            if with_shortcut
            else None
        )
        if tiered_packer is not None and self.expert_scale_compression is not None:
            raise ValueError("expert_scale_compression is not supported with tiered_packer")
        if tiered_packer is not None and self.moe_w2_compact is not None:
            raise ValueError("moe_w2_compact is not supported with tiered_packer")
        gate = self.load_bf16_linear(f"{prefix}.gate", temporary=temporary)
        router_biases = (
            self.load_tensor(f"{prefix}.router_biases", temporary=temporary)
            if self.config.moe.use_load_balancing_bias
            else None
        )
        down_proj = self.load_mxfp8_linear(f"{prefix}.routed_expert_down_proj", temporary=temporary)
        latent_norm = self.load_tensor(f"{prefix}.routed_expert_norm.weight", temporary=temporary)
        if k_shard_up_proj and self.shard.world_size > 1:
            up_cols = self.shard.partition(self.config.moe.expert_latent_dim, alignment=32)
            up_proj = self.load_mxfp8_linear(
                f"{prefix}.routed_expert_up_proj", columns=up_cols, temporary=temporary
            )
        else:
            up_proj = self.load_mxfp8_linear(f"{prefix}.routed_expert_up_proj", temporary=temporary)
        shared = self.load_dense_ffn(
            prefix,
            subpath="shared_experts",
            intermediate_size=self.config.moe.shared_intermediate_dim,
            temporary=temporary,
        )
        if tiered_packer is not None:
            if moe_layer_idx is None:
                raise ValueError("tiered_packer requires moe_layer_idx")
            if not prepare_b12x:
                raise ValueError("tiered_packer requires prepare_b12x=True")
            experts: PreparedExperts | RoutedMXFP4Weights | OffloadedLayerScales | Mistral5CompactMoEWeights = tiered_packer.load_or_ingest(
                moe_layer_idx,
                lambda: self.load_routed_experts(
                    prefix,
                    expert_ids=expert_ids,
                    expert_hidden_dim=expert_hidden_dim,
                    prepare_b12x=True,
                    scale_compression=None,
                    temporary=True,
                ),
                device=self.device,
            )
        else:
            experts = self.load_routed_experts(
                prefix,
                expert_ids=expert_ids,
                expert_hidden_dim=expert_hidden_dim,
                prepare_b12x=prepare_b12x,
                temporary=temporary,
            )
        return LatentMoEWeights(
            shortcut_read_logit=shortcut_read_logit,
            shortcut_norm=shortcut_norm,
            gate=gate,
            router_biases=router_biases,
            routed_expert_down_proj=down_proj,
            routed_expert_norm=latent_norm,
            routed_expert_up_proj=up_proj,
            experts=experts,
            shared_experts=shared,
        )

    def load_block(
        self,
        block_idx: int,
        *,
        expert_ids: Sequence[int] | None = None,
        prepare_b12x: bool = True,
        gdp_quantization: str | None = None,
        k_shard_up_proj: bool = False,
        tiered_packer: TieredExpertExtentPacker | None = None,
        moe_layer_idx: int | None = None,
        temporary: bool = False,
    ) -> BlockWeights:
        """Load one complete fused decoder block (mixer + optional dense FFN or shortcut MoE)."""
        if gdp_quantization not in (None, "mxfp8"):
            raise ValueError(f"gdp_quantization must be None or 'mxfp8', got {gdp_quantization!r}")
        spec = self.config.blocks[block_idx]
        mp = spec.mixer_prefix
        attention_norm = self.load_tensor(f"{mp}.attention_norm.weight", temporary=temporary)
        attention_conn = self.load_wide_residual(mp, "attention", temporary=temporary)
        if spec.is_gdp:
            mixer: GDPWeights | SparseMQAWeights = self.load_gdp(
                mp,
                quantize_mxfp8=(gdp_quantization == "mxfp8"),
                temporary=temporary,
            )
        else:
            mixer = self.load_sparse_mqa(
                mp, has_indexer=spec.has_indexer, dsa=self.config.dsa, temporary=temporary
            )

        ffn_norm: torch.Tensor | None = None
        ffn_conn: WideResidualWeights | None = None
        ffn: UngatedMLPWeights | LatentMoEWeights | None = None
        if spec.has_ffn:
            fp = spec.ffn_prefix
            assert fp is not None
            ffn_norm = self.load_tensor(f"{fp}.ffn_norm.weight", temporary=temporary)
            ffn_conn = self.load_wide_residual(fp, "ffn", temporary=temporary)
            if spec.is_dense_ffn:
                ffn = self.load_dense_ffn(fp, subpath="ffn.ffn", temporary=temporary)
            else:
                ffn = self.load_latent_moe(
                    fp,
                    with_wide_residual=True,
                    with_shortcut=spec.has_shortcut_moe,
                    expert_ids=expert_ids,
                    expert_hidden_dim=self.config.expert_hidden_dim_for_block(block_idx),
                    prepare_b12x=prepare_b12x,
                    k_shard_up_proj=k_shard_up_proj,
                    tiered_packer=tiered_packer,
                    moe_layer_idx=moe_layer_idx,
                    temporary=temporary,
                )
        return BlockWeights(
            spec=spec,
            attention_norm=attention_norm,
            attention_connection=attention_conn,
            mixer=mixer,
            ffn_norm=ffn_norm,
            ffn_connection=ffn_conn,
            ffn=ffn,
        )

    def load_global_kv_tap(
        self,
        prefix: str = "mtp_layers.0.global_kv_tap",
        *,
        temporary: bool = False,
    ) -> GlobalKVTapWeights | None:
        """Load optional replicated 7-tensor LocalSpark GlobalKVTap weights when present."""
        dim = self.config.dim
        q_dim = LOCALSPARK_NUM_HEADS * LOCALSPARK_HEAD_DIM
        expected_shapes = {
            f"{prefix}.in_norm.weight": (dim,),
            f"{prefix}.q_down.weight": (LOCALSPARK_RANK, dim),
            f"{prefix}.q_norm.weight": (LOCALSPARK_RANK,),
            f"{prefix}.q_up.weight": (q_dim, LOCALSPARK_RANK),
            f"{prefix}.attn_sink": (LOCALSPARK_NUM_HEADS,),
            f"{prefix}.o_down.weight": (LOCALSPARK_RANK, q_dim),
            f"{prefix}.o_up.weight": (dim, LOCALSPARK_RANK),
        }
        prefixed_keys = sorted(k for k in self._sources if k.startswith(f"{prefix}."))
        if not prefixed_keys:
            return None
        unexpected = [k for k in prefixed_keys if k not in expected_shapes]
        if unexpected:
            raise ValueError(f"Unexpected GlobalKVTap keys under {prefix!r}: {unexpected}")
        missing = [k for k in expected_shapes if k not in self._sources]
        if missing:
            raise ValueError(f"Incomplete GlobalKVTap tensor set under {prefix!r}; missing: {missing}")
        for key, exp_shape in expected_shapes.items():
            src = self._sources[key]
            actual_shape = tuple(src.shape)
            if actual_shape != exp_shape:
                raise ValueError(f"{key}: expected shape {exp_shape}, got {actual_shape}")
            if not src.is_floating_point():
                raise ValueError(f"{key}: expected floating-point tensor, got {src.dtype}")

        return GlobalKVTapWeights(
            in_norm=self.load_tensor(f"{prefix}.in_norm.weight", dtype=torch.float32, temporary=temporary),
            q_down=self.load_tensor(f"{prefix}.q_down.weight", dtype=torch.bfloat16, temporary=temporary),
            q_norm=self.load_tensor(f"{prefix}.q_norm.weight", dtype=torch.float32, temporary=temporary),
            q_up=self.load_tensor(f"{prefix}.q_up.weight", dtype=torch.bfloat16, temporary=temporary),
            attn_sink=self.load_tensor(f"{prefix}.attn_sink", dtype=torch.float32, temporary=temporary),
            o_down=self.load_tensor(f"{prefix}.o_down.weight", dtype=torch.bfloat16, temporary=temporary),
            o_up=self.load_tensor(f"{prefix}.o_up.weight", dtype=torch.bfloat16, temporary=temporary),
        )

    def load_mtp(
        self,
        layer_idx: int = 0,
        *,
        expert_ids: Sequence[int] | None = None,
        prepare_b12x: bool = True,
        k_shard_up_proj: bool = False,
        tiered_packer: TieredExpertExtentPacker | None = None,
        moe_layer_idx: int | None = None,
        draft_head: object | None = None,
        load_indexer: bool = True,
        temporary: bool = False,
    ) -> MTPWeights:
        """Load the 1-layer Mistral 5 MTP drafter weights."""
        if self.config.mtp is None:
            raise ValueError("Mistral 5 config does not declare an MTP drafter")
        mtp = self.config.mtp
        if not 0 <= layer_idx < mtp.n_layers:
            raise ValueError(f"MTP layer_idx {layer_idx} out of range [0, {mtp.n_layers})")
        norm_e = (
            self.load_tensor("mtp_norm_e.weight", temporary=temporary)
            if mtp.norm_strategy == "megatron"
            else None
        )
        norm_h = (
            self.load_tensor("mtp_norm_h.weight", temporary=temporary)
            if mtp.norm_strategy == "megatron"
            else None
        )
        col_range = self.shard.partition(2 * self.config.dim, alignment=32)
        linear = self.load_mxfp8_linear("mtp_linear", columns=col_range, temporary=temporary)
        norm = self.load_tensor("mtp_norm.weight", temporary=temporary)

        lp = f"mtp_layers.{layer_idx}"
        mtp_dsa = mtp.dsa if mtp.dsa is not None else self.config.dsa
        attention_norm = self.load_tensor(f"{lp}.attention_norm.weight", temporary=temporary)
        attention = self.load_sparse_mqa(lp, has_indexer=load_indexer, dsa=mtp_dsa, temporary=temporary)
        ffn_norm = self.load_tensor(f"{lp}.ffn_norm.weight", temporary=temporary)
        if mtp.is_moe:
            ffn: LatentMoEWeights | UngatedMLPWeights = self.load_latent_moe(
                lp,
                with_wide_residual=False,
                with_shortcut=mtp.shortcut_moe,
                expert_ids=expert_ids,
                prepare_b12x=prepare_b12x,
                k_shard_up_proj=k_shard_up_proj,
                tiered_packer=tiered_packer,
                moe_layer_idx=moe_layer_idx,
                temporary=temporary,
            )
        else:
            ffn = self.load_dense_ffn(lp, subpath="ffn.ffn", temporary=temporary)
        global_kv_tap = self.load_global_kv_tap(f"{lp}.global_kv_tap", temporary=temporary)
        return MTPWeights(
            norm_e=norm_e,
            norm_h=norm_h,
            linear=linear,
            norm=norm,
            attention_norm=attention_norm,
            attention=attention,
            ffn_norm=ffn_norm,
            ffn=ffn,
            draft_head=draft_head,
            global_kv_tap=global_kv_tap,
        )


def _annotate_linear_dim0(
    linear: object,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    unpadded: bool,
    full_m: int,
) -> None:
    if isinstance(linear, torch.Tensor):
        count = len(shard_indices)
        if unpadded and linear.is_contiguous() and full_m % lcm_shards == 0 and linear.shape[0] % count == 0:
            annotate_partition(linear, partition_dim0(linear, lcm_shards, shard_indices))
        else:
            annotate_partition(linear, Opaque())
    elif is_mxfp8_linear(linear):
        annotate_mxfp8_dim0(
            linear, lcm_shards, shard_indices, unpadded=unpadded, full_m=full_m, validate_scale_mma=True,
        )
    else:
        annotate_tree(linear, Opaque())


def _annotate_linear_dim1(
    linear: object,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    unpadded: bool,
    full_k: int,
    expected_k: int,
) -> None:
    if isinstance(linear, torch.Tensor):
        count = len(shard_indices)
        if (
            unpadded
            and linear.is_contiguous()
            and linear.ndim >= 2
            and full_k % lcm_shards == 0
            and int(linear.shape[1]) == expected_k
            and expected_k % count == 0
        ):
            annotate_partition(linear, partition_dim1(linear, lcm_shards, shard_indices))
        else:
            annotate_partition(linear, Opaque())
    elif is_mxfp8_linear(linear):
        annotate_mxfp8_dim1(
            linear,
            lcm_shards,
            shard_indices,
            unpadded=unpadded,
            full_k=full_k,
            expected_k=expected_k,
            k_alignment=128,
            validate_scale_mma=True,
        )
    else:
        annotate_tree(linear, Opaque())


def _annotate_linear_segments_dim0(
    linear: object,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    unpadded: bool,
    full_segments: tuple[int, ...],
    local_segments: tuple[int, ...],
) -> None:
    count = len(shard_indices)
    segs_div = (
        unpadded
        and all(seg > 0 and seg % lcm_shards == 0 for seg in full_segments)
        and all(seg > 0 and seg % count == 0 for seg in local_segments)
    )
    local_total = sum(local_segments)
    if isinstance(linear, torch.Tensor):
        if segs_div and linear.is_contiguous() and int(linear.shape[0]) == local_total:
            annotate_partition(
                linear,
                partition_segments_contiguous_bytes(
                    linear, lcm_shards, shard_indices, segment_units=local_segments,
                ),
            )
        else:
            annotate_partition(linear, Opaque())
        return
    if not is_mxfp8_linear(linear):
        annotate_tree(linear, Opaque())
        return
    rows = getattr(linear, "weight", linear)
    values = rows.values
    scale_rows = rows.scale_rows
    scale_mma = rows.scale_mma
    values_tiled = getattr(rows, "values_tiled", None)
    if segs_div and values.is_contiguous() and int(values.shape[0]) == local_total:
        annotate_partition(
            values,
            partition_segments_contiguous_bytes(
                values, lcm_shards, shard_indices, segment_units=local_segments,
            ),
        )
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        if (
            segs_div
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % local_total == 0
        ):
            annotate_partition(
                scale_rows,
                partition_segments_contiguous_bytes(
                    scale_rows, lcm_shards, shard_indices, segment_units=local_segments,
                ),
            )
        else:
            annotate_partition(scale_rows, Opaque())
    k_tiles = (int(values.shape[1]) + 127) // 128
    mma_ok = (
        segs_div
        and all(seg % (lcm_shards * 128) == 0 for seg in full_segments)
        and all(seg % (count * 128) == 0 for seg in local_segments)
        and is_valid_scale_mma(scale_mma, expected_m_tiles=local_total // 128, expected_k_tiles=k_tiles)
    )
    if mma_ok:
        tile_segments = tuple(seg // 128 for seg in local_segments)
        annotate_partition(
            scale_mma,
            partition_segments_contiguous_bytes(
                scale_mma, lcm_shards, shard_indices, segment_units=tile_segments,
            ),
        )
    else:
        annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


def _annotate_linear_prefix_with_replicated_tail(
    linear: object,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    unpadded: bool,
    full_sharded_rows: int,
    local_sharded_rows: int,
    tail_rows: int,
) -> None:
    count = len(shard_indices)
    prefix_ok = (
        unpadded
        and full_sharded_rows > 0
        and tail_rows > 0
        and full_sharded_rows % lcm_shards == 0
        and local_sharded_rows % count == 0
    )
    local_total = local_sharded_rows + tail_rows
    if isinstance(linear, torch.Tensor):
        if prefix_ok and linear.is_contiguous() and int(linear.shape[0]) == local_total:
            annotate_partition(
                linear,
                partition_prefix_with_replicated_tail(
                    linear,
                    lcm_shards,
                    shard_indices,
                    sharded_units=local_sharded_rows,
                    tail_units=tail_rows,
                ),
            )
        else:
            annotate_partition(linear, Opaque())
        return
    if not is_mxfp8_linear(linear):
        annotate_tree(linear, Opaque())
        return
    rows = getattr(linear, "weight", linear)
    values = rows.values
    scale_rows = rows.scale_rows
    scale_mma = rows.scale_mma
    values_tiled = getattr(rows, "values_tiled", None)
    if prefix_ok and values.is_contiguous() and int(values.shape[0]) == local_total:
        annotate_partition(
            values,
            partition_prefix_with_replicated_tail(
                values,
                lcm_shards,
                shard_indices,
                sharded_units=local_sharded_rows,
                tail_units=tail_rows,
            ),
        )
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        if (
            prefix_ok
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % local_total == 0
        ):
            annotate_partition(
                scale_rows,
                partition_prefix_with_replicated_tail(
                    scale_rows,
                    lcm_shards,
                    shard_indices,
                    sharded_units=local_sharded_rows,
                    tail_units=tail_rows,
                ),
            )
        else:
            annotate_partition(scale_rows, Opaque())
    k_tiles = (int(values.shape[1]) + 127) // 128
    mma_ok = (
        prefix_ok
        and full_sharded_rows % (lcm_shards * 128) == 0
        and local_sharded_rows % (count * 128) == 0
        and tail_rows % 128 == 0
        and is_valid_scale_mma(scale_mma, expected_m_tiles=local_total // 128, expected_k_tiles=k_tiles)
    )
    if mma_ok:
        annotate_partition(
            scale_mma,
            partition_prefix_with_replicated_tail(
                scale_mma,
                lcm_shards,
                shard_indices,
                sharded_units=local_sharded_rows // 128,
                tail_units=tail_rows // 128,
            ),
        )
    else:
        annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


def _annotate_routed_experts(
    experts: object,
    *,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    latent_dim: int,
    full_intermediate: int,
    local_intermediate: int,
    shares_resident_slabs: bool = False,
) -> None:
    """Attach LCM partition descriptors to routed MXFP4 experts (W4A8 QMMA, logical, or offloaded scales)."""
    replicated = Replicated()
    opaque = Opaque()
    count = len(shard_indices)

    if getattr(experts, "_is_offloaded_layer_scales", False):
        annotate_tree(experts, opaque)
        for attr in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"):
            tensor = getattr(experts, attr, None)
            if isinstance(tensor, torch.Tensor):
                annotate_partition(tensor, replicated)
        return

    if isinstance(experts, RoutedMXFP4Weights):
        if shares_resident_slabs:
            annotate_tree(experts, opaque)
            return
        num_experts = int(experts.w1_weight.shape[0])
        can_split = (
            num_experts > 0
            and full_intermediate % (lcm_shards * 128) == 0
            and local_intermediate % (count * 128) == 0
            and latent_dim % 32 == 0
        )
        if (
            can_split
            and experts.w1_weight.is_contiguous()
            and tuple(experts.w1_weight.shape) == (num_experts, local_intermediate, latent_dim // 2)
        ):
            annotate_partition(
                experts.w1_weight,
                partition_2d(experts.w1_weight, lcm_shards, shard_indices, outer_rows=num_experts),
            )
        else:
            annotate_partition(experts.w1_weight, opaque)
        if (
            can_split
            and experts.w1_scale.is_contiguous()
            and tuple(experts.w1_scale.shape) == (num_experts, local_intermediate, latent_dim // 32)
        ):
            annotate_partition(
                experts.w1_scale,
                partition_2d(experts.w1_scale, lcm_shards, shard_indices, outer_rows=num_experts),
            )
        else:
            annotate_partition(experts.w1_scale, opaque)
        if (
            can_split
            and experts.w2_weight.is_contiguous()
            and tuple(experts.w2_weight.shape) == (num_experts, latent_dim, local_intermediate // 2)
        ):
            annotate_partition(
                experts.w2_weight,
                partition_2d(experts.w2_weight, lcm_shards, shard_indices, outer_rows=num_experts * latent_dim),
            )
        else:
            annotate_partition(experts.w2_weight, opaque)
        if (
            can_split
            and experts.w2_scale.is_contiguous()
            and tuple(experts.w2_scale.shape) == (num_experts, latent_dim, local_intermediate // 32)
        ):
            annotate_partition(
                experts.w2_scale,
                partition_2d(experts.w2_scale, lcm_shards, shard_indices, outer_rows=num_experts * latent_dim),
            )
        else:
            annotate_partition(experts.w2_scale, opaque)
        return

    annotate_tree(experts, opaque)
    impl = getattr(experts, "_impl", None)
    if impl is None:
        return
    for attr in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"):
        tensor = getattr(impl, attr, None)
        if isinstance(tensor, torch.Tensor):
            annotate_partition(tensor, replicated)
    is_csf = (
        getattr(impl, "nvfp4_csf", None) is not None
        or bool(getattr(experts, "has_csf_blocks", False))
    )
    if shares_resident_slabs or is_csf:
        # Resident slab sharing and CSF scale compression own packed routed-expert buffers via
        # export_zero_ranges / strided_initializers / shared scale_scratch; keep them Opaque to
        # prevent dual ownership with LCM atoms.
        return

    rep = getattr(impl, "representation", None)
    rep_layout = None if rep is None else getattr(rep, "layout", None)
    rep_layout_val = getattr(rep_layout, "value", rep_layout)
    rep_val = None if rep is None else getattr(rep, "value", None)
    if (
        getattr(rep, "quant_mode", None) != "w4a8_mx"
        or rep_layout_val != "qmma_repacked"
        or bool(getattr(rep_val, "n64_repack", False))
    ):
        return

    w1_fp4 = getattr(impl, "w1_fp4", None)
    w1_bs = getattr(impl, "w1_blockscale", None)
    w2_fp4 = getattr(impl, "w2_fp4", None)
    w2_bs = getattr(impl, "w2_blockscale", None)
    if not all(isinstance(t, torch.Tensor) for t in (w1_fp4, w1_bs, w2_fp4, w2_bs)):
        return

    num_experts = int(w1_fp4.shape[0])
    if num_experts <= 0 or int(w2_fp4.shape[0]) != num_experts:
        return

    # Ungated W4A8 QMMA packs w1 as [E, n_tiles, k_tiles, ...] (N256/K128 tiles).
    # Each 256-row n_tile is independent in both standard and canonical_presplit layouts, so
    # splitting along n_tiles within each expert matches TP=1 vs TP>1 byte-for-byte.
    if (
        full_intermediate % (lcm_shards * 256) == 0
        and local_intermediate % (count * 256) == 0
        and latent_dim % 128 == 0
    ):
        w1_n_tiles = local_intermediate // 256
        w1_k_tiles = latent_dim // 128
        if (
            w1_fp4.dtype == torch.int32
            and w1_fp4.is_contiguous()
            and tuple(w1_fp4.shape) == (num_experts, w1_n_tiles, w1_k_tiles, 4, 8, 32, 4)
        ):
            annotate_partition(w1_fp4, partition_2d(w1_fp4, lcm_shards, shard_indices, outer_rows=num_experts))
        if (
            w1_bs.dtype == torch.int32
            and w1_bs.is_contiguous()
            and tuple(w1_bs.shape) == (num_experts, w1_n_tiles, w1_k_tiles, 32, 8)
        ):
            annotate_partition(w1_bs, partition_2d(w1_bs, lcm_shards, shard_indices, outer_rows=num_experts))

    # W4A8 QMMA packs w2 as [E, latent // 256, local_inter // 128, ...].
    # Splitting along k_tiles within each (expert, n_tile) matches TP=1 vs TP>1 byte-for-byte.
    if (
        latent_dim % 256 == 0
        and full_intermediate % (lcm_shards * 128) == 0
        and local_intermediate % (count * 128) == 0
    ):
        w2_n_tiles = latent_dim // 256
        w2_k_tiles = local_intermediate // 128
        outer_rows = num_experts * w2_n_tiles
        if (
            w2_fp4.dtype == torch.int32
            and w2_fp4.is_contiguous()
            and tuple(w2_fp4.shape) == (num_experts, w2_n_tiles, w2_k_tiles, 4, 8, 32, 4)
        ):
            annotate_partition(w2_fp4, partition_2d(w2_fp4, lcm_shards, shard_indices, outer_rows=outer_rows))
        if (
            w2_bs.dtype == torch.int32
            and w2_bs.is_contiguous()
            and tuple(w2_bs.shape) == (num_experts, w2_n_tiles, w2_k_tiles, 32, 8)
        ):
            annotate_partition(w2_bs, partition_2d(w2_bs, lcm_shards, shard_indices, outer_rows=outer_rows))


def annotate_mistral5_weights(
    weights: Mistral5Weights,
    *,
    lcm_shards: int | None,
    vision: object | None = None,
    shares_resident_slabs: bool = False,
) -> None:
    """Attach generic LCM shard partition descriptors to every declared Mistral 5 weight tensor."""
    if lcm_shards is None or lcm_shards <= 1 or lcm_shards % weights.shard.world_size != 0:
        return
    shard = weights.shard
    cfg = weights.config
    world = shard.world_size
    atoms_per_rank = lcm_shards // world
    my_shards = tuple(range(shard.rank * atoms_per_rank, (shard.rank + 1) * atoms_per_rank))
    replicated = Replicated()
    opaque = Opaque()

    annotate_partition(weights.embedding, replicated)
    annotate_partition(weights.readout_logit, replicated)
    annotate_partition(weights.norm, replicated)

    vocab_size = cfg.vocab_size
    unpadded_vocab = vocab_size % lcm_shards == 0
    if isinstance(weights.lm_head, torch.Tensor):
        lm_ok = unpadded_vocab and int(weights.lm_head.shape[0]) * world == vocab_size
        _annotate_linear_dim0(weights.lm_head, lcm_shards, my_shards, unpadded=lm_ok, full_m=vocab_size)
    elif is_mxfp8_linear(weights.lm_head):
        lm_ok = unpadded_vocab and int(weights.lm_head.weight.values.shape[0]) * world == vocab_size
        annotate_mxfp8_dim0(
            weights.lm_head, lcm_shards, my_shards, unpadded=lm_ok, full_m=vocab_size, validate_scale_mma=True,
        )
    else:
        # BF12+CSR and other non-sliceable vocabulary heads stay Opaque.
        annotate_tree(weights.lm_head, opaque)

    def _annotate_gdp(mixer: GDPWeights) -> None:
        gdp = cfg.gdp
        gdp_ok = gdp.n_v_heads % lcm_shards == 0 and mixer.local_heads * world == gdp.n_v_heads
        full_qkv_segs = (gdp.q_dim, gdp.k_dim, gdp.v_dim, gdp.output_dim)
        local_qkv_segs = (mixer.q_dim, mixer.k_dim, mixer.v_dim, mixer.output_dim)
        _annotate_linear_segments_dim0(
            mixer.wqkv_gate,
            lcm_shards,
            my_shards,
            unpadded=gdp_ok,
            full_segments=full_qkv_segs,
            local_segments=local_qkv_segs,
        )
        _annotate_linear_segments_dim0(
            mixer.w_decay_beta,
            lcm_shards,
            my_shards,
            unpadded=gdp_ok,
            full_segments=(gdp.n_v_heads, gdp.beta_dim),
            local_segments=(mixer.local_heads, mixer.local_heads * gdp.num_householder),
        )
        _annotate_linear_dim1(
            mixer.wo,
            lcm_shards,
            my_shards,
            unpadded=gdp_ok,
            full_k=gdp.output_dim,
            expected_k=mixer.output_dim,
        )
        _annotate_linear_segments_dim0(
            mixer.conv1d,
            lcm_shards,
            my_shards,
            unpadded=gdp_ok,
            full_segments=(gdp.q_dim, gdp.k_dim, gdp.v_dim),
            local_segments=(mixer.q_dim, mixer.k_dim, mixer.v_dim),
        )
        for vec, full_len in (
            (mixer.A_log, gdp.n_v_heads),
            (mixer.dt_bias, gdp.n_v_heads),
            (mixer.o_norm, gdp.output_dim),
        ):
            if (
                gdp_ok
                and vec.is_contiguous()
                and int(vec.shape[0]) * world == full_len
                and int(vec.shape[0]) % len(my_shards) == 0
            ):
                annotate_partition(vec, partition_dim0(vec, lcm_shards, my_shards))
            else:
                annotate_partition(vec, opaque)

    def _annotate_sparse_mqa(mixer: SparseMQAWeights) -> None:
        q_full = cfg.n_heads * cfg.head_dim
        kv_tail = 2 * mixer.kv_size
        q_ok = (
            cfg.n_heads % lcm_shards == 0
            and mixer.local_q_heads * world == cfg.n_heads
            and mixer.q_size == mixer.local_q_heads * cfg.head_dim
        )
        _annotate_linear_prefix_with_replicated_tail(
            mixer.qkv_proj,
            lcm_shards,
            my_shards,
            unpadded=q_ok,
            full_sharded_rows=q_full,
            local_sharded_rows=mixer.q_size,
            tail_rows=kv_tail,
        )
        _annotate_linear_dim1(
            mixer.wo,
            lcm_shards,
            my_shards,
            unpadded=q_ok,
            full_k=q_full,
            expected_k=mixer.q_size,
        )
        if mixer.indexer is not None:
            annotate_tree(mixer.indexer, replicated)

    def _annotate_ungated_mlp(mlp: UngatedMLPWeights, *, full_inter: int) -> None:
        local_inter = full_inter // world
        inter_ok = full_inter % (lcm_shards * 32) == 0 and local_inter * world == full_inter
        _annotate_linear_dim0(mlp.w1, lcm_shards, my_shards, unpadded=inter_ok, full_m=full_inter)
        _annotate_linear_dim1(
            mlp.w2, lcm_shards, my_shards, unpadded=inter_ok, full_k=full_inter, expected_k=local_inter,
        )

    def _annotate_latent_moe(moe_weights: LatentMoEWeights) -> None:
        if moe_weights.shortcut_read_logit is not None:
            annotate_partition(moe_weights.shortcut_read_logit, replicated)
        if moe_weights.shortcut_norm is not None:
            annotate_partition(moe_weights.shortcut_norm, replicated)
        annotate_partition(moe_weights.gate, replicated)
        if moe_weights.router_biases is not None:
            annotate_partition(moe_weights.router_biases, replicated)
        annotate_tree(moe_weights.routed_expert_down_proj, replicated)
        annotate_partition(moe_weights.routed_expert_norm, replicated)
        up_w = moe_weights.routed_expert_up_proj
        up_cols = (
            int(up_w.shape[1])
            if isinstance(up_w, torch.Tensor)
            else int(getattr(up_w, "in_features", up_w.weight.values.shape[1]))
        )
        if weights.steering is None and up_cols * world == cfg.moe.expert_latent_dim:
            lat_ok = cfg.moe.expert_latent_dim % (lcm_shards * 32) == 0
            _annotate_linear_dim1(
                up_w,
                lcm_shards,
                my_shards,
                unpadded=lat_ok,
                full_k=cfg.moe.expert_latent_dim,
                expected_k=up_cols,
            )
        elif up_cols == cfg.moe.expert_latent_dim:
            annotate_tree(up_w, replicated)
        else:
            annotate_tree(up_w, opaque)
        _annotate_ungated_mlp(moe_weights.shared_experts, full_inter=cfg.moe.shared_intermediate_dim)
        _annotate_routed_experts(
            moe_weights.experts,
            lcm_shards=lcm_shards,
            shard_indices=my_shards,
            latent_dim=cfg.moe.expert_latent_dim,
            full_intermediate=cfg.moe.expert_hidden_dim,
            local_intermediate=cfg.moe.expert_hidden_dim // world,
            shares_resident_slabs=shares_resident_slabs,
        )

    for block in weights.blocks:
        annotate_partition(block.attention_norm, replicated)
        annotate_tree(block.attention_connection, replicated)
        if isinstance(block.mixer, GDPWeights):
            _annotate_gdp(block.mixer)
        elif isinstance(block.mixer, SparseMQAWeights):
            _annotate_sparse_mqa(block.mixer)
        else:
            annotate_tree(block.mixer, opaque)
        if block.ffn_norm is not None:
            annotate_partition(block.ffn_norm, replicated)
        if block.ffn_connection is not None:
            annotate_tree(block.ffn_connection, replicated)
        if isinstance(block.ffn, LatentMoEWeights):
            _annotate_latent_moe(block.ffn)
        elif isinstance(block.ffn, UngatedMLPWeights):
            _annotate_ungated_mlp(block.ffn, full_inter=cfg.hidden_dim)
        elif block.ffn is not None:
            annotate_tree(block.ffn, opaque)

    def _annotate_draft_head(draft_head) -> None:
        # MXFP8 draft heads use row-local 32-element scales; NVFP4 draft heads derive a
        # shard-local global_scale from the rank's vocabulary slice and stay Opaque.
        if is_mxfp8_linear(draft_head):
            draft_ok = unpadded_vocab and int(draft_head.weight.values.shape[0]) * world == vocab_size
            annotate_mxfp8_dim0(
                draft_head, lcm_shards, my_shards, unpadded=draft_ok, full_m=vocab_size, validate_scale_mma=True,
            )
        else:
            annotate_tree(draft_head, opaque)

    if weights.mtp is not None:
        mtp = weights.mtp
        if mtp.norm_e is not None:
            annotate_partition(mtp.norm_e, replicated)
        if mtp.norm_h is not None:
            annotate_partition(mtp.norm_h, replicated)
        full_mtp_k = 2 * cfg.dim
        mtp_k_ok = full_mtp_k % (lcm_shards * 32) == 0
        _annotate_linear_dim1(
            mtp.linear,
            lcm_shards,
            my_shards,
            unpadded=mtp_k_ok,
            full_k=full_mtp_k,
            expected_k=full_mtp_k // world,
        )
        annotate_partition(mtp.norm, replicated)
        annotate_partition(mtp.attention_norm, replicated)
        _annotate_sparse_mqa(mtp.attention)
        annotate_partition(mtp.ffn_norm, replicated)
        if isinstance(mtp.ffn, LatentMoEWeights):
            _annotate_latent_moe(mtp.ffn)
        else:
            _annotate_ungated_mlp(mtp.ffn, full_inter=cfg.hidden_dim)
        if mtp.draft_head is not None:
            _annotate_draft_head(mtp.draft_head)
        if mtp.global_kv_tap is not None:
            annotate_tree(mtp.global_kv_tap, replicated)

    if weights.draft_head is not None:
        _annotate_draft_head(weights.draft_head)

    if weights.steering is not None:
        annotate_tree(weights.steering, replicated)

    if vision is not None:
        from .vision import annotate_pixtral_vision_weights

        annotate_pixtral_vision_weights(vision, lcm_shards=lcm_shards)
