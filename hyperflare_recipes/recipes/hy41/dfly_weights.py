# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DFly2.1 draft weight layout loader for Hy4.1-flash.

The published Hy4.1 EXL3 checkpoint carries the ``dfly_*`` config fields but no
draft tensors. The 1.59 GiB companion shard
(``Hy4.1-flash-dfly-shard/model-00132-of-00132.safetensors``) holds all 91
``model.dfly_layers.*`` BF16 tensors: the 5-layer dense-MLP draft body (15
tensors per layer), ``mtp_fusion`` (6), ``logit_correction`` (7),
``confidence_head`` (2), and ``final_norm`` (1). This module owns the exact
name/shape table and a fail-closed loader over that shard so the rest of the
recipe (``dfly.py`` reference, capture plan, bootstrap) never re-declares tensor
geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from ignition.preparation.rebuild_manifest import weight_container

from .config import (
    DFLY_HEADS,
    DFLY_INTERMEDIATE_SIZE,
    DFLY_LOGIT_CORRECTION_RANK,
    DFLY_LOGIT_CORRECTION_SLOTS,
    DFLY_MASK_TOKEN_ID,
    DFLY_NUM_LAYERS,
    DFLY_TARGET_INDEX_TOPK,
    DFLY_TARGET_KV_LAYERS,
    TEXT_GEOMETRY,
    DFlyConfig,
)

__all__ = [
    "DFLY_SHARD_FILE",
    "DFlyConfidenceHeadWeights",
    "DFlyLayerWeights",
    "DFlyLogitCorrectionWeights",
    "DFlyMTPFusionWeights",
    "DFlyWeights",
    "expected_dfly_shapes",
    "load_dfly_weights",
    "validate_dfly_manifest",
]

DFLY_SHARD_FILE = "model-00132-of-00132.safetensors"

_HIDDEN = int(TEXT_GEOMETRY["hidden_size"])
_VOCAB = int(TEXT_GEOMETRY["vocab_size"])
_Q_LORA_RANK = int(TEXT_GEOMETRY["q_lora_rank"])
_KV_LORA_RANK = int(TEXT_GEOMETRY["kv_lora_rank"])
_QK_NOPE = int(TEXT_GEOMETRY["qk_nope_head_dim"])
_QK_ROPE = int(TEXT_GEOMETRY["qk_rope_head_dim"])
_V_DIM = int(TEXT_GEOMETRY["v_head_dim"])
_RECORD_WIDTH = _KV_LORA_RANK + _QK_ROPE  # 576: latent noPE + RoPE key
_Q_HEADS = _QK_NOPE + _QK_ROPE  # 256 per head
_DFLY_LOGIT_INTER = 2 * 3072  # gate_proj/up_proj rows (lc_intermediate 3072 x 2)


def expected_dfly_shapes(config: DFlyConfig | None = None) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return the exact ``{tensor_name: (shape, dtype)}`` map of the DFly2.1 shard."""
    layers = DFLY_NUM_LAYERS if config is None else config.layers
    inter = DFLY_INTERMEDIATE_SIZE if config is None else config.intermediate_size
    heads = DFLY_HEADS if config is None else config.heads
    lc_rank = DFLY_LOGIT_CORRECTION_RANK if config is None or config.logit_correction_rank is None else config.logit_correction_rank
    lc_slots = DFLY_LOGIT_CORRECTION_SLOTS if config is None or config.logit_correction_num_slots is None else config.logit_correction_num_slots
    bf16 = torch.bfloat16

    table: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

    def add(name: str, shape: tuple[int, ...]) -> None:
        table[f"model.dfly_layers.{name}"] = (tuple(shape), bf16)

    for i in range(layers):
        dp = str(i)
        add(f"{dp}.input_layernorm.weight", (_HIDDEN,))
        add(f"{dp}.post_attention_layernorm.weight", (_HIDDEN,))
        add(f"{dp}.mlp.gate_proj.weight", (inter, _HIDDEN))
        add(f"{dp}.mlp.up_proj.weight", (inter, _HIDDEN))
        add(f"{dp}.mlp.down_proj.weight", (_HIDDEN, inter))
        sa = f"{dp}.self_attn"
        add(f"{sa}.q_a_layernorm.weight", (_Q_LORA_RANK,))
        add(f"{sa}.q_a_proj.weight", (_Q_LORA_RANK, _HIDDEN))
        add(f"{sa}.q_b_proj.weight", (heads * _Q_HEADS, _Q_LORA_RANK))
        add(f"{sa}.kv_a_layernorm.weight", (_KV_LORA_RANK,))
        add(f"{sa}.kv_a_proj_with_mqa.weight", (_RECORD_WIDTH, _HIDDEN))
        add(f"{sa}.kv_b_proj.weight", (heads * (_QK_NOPE + _V_DIM), _KV_LORA_RANK))
        add(f"{sa}.linear_gate.weight", (heads * _V_DIM, _HIDDEN))
        add(f"{sa}.o_proj.weight", (_HIDDEN, heads * _V_DIM))
        add(f"{sa}.post_proj_norm.weight", (_HIDDEN,))
        add(f"{sa}.learnable_sink_param", (heads,))

    add("mtp_fusion.eh_proj.weight", (_HIDDEN, 2 * _HIDDEN))
    add("mtp_fusion.enorm.weight", (_HIDDEN,))
    add("mtp_fusion.hnorm.weight", (_HIDDEN,))
    add("mtp_fusion.gate", (_HIDDEN,))
    add("mtp_fusion.gate1", (_HIDDEN,))
    add("mtp_fusion.gate2", (_HIDDEN,))

    add("logit_correction.down_proj.weight", (lc_rank, 3072))
    add("logit_correction.embed_norm.weight", (_HIDDEN,))
    add("logit_correction.gate_proj.weight", (3072, _DFLY_LOGIT_INTER))
    add("logit_correction.hidden_norm.weight", (_HIDDEN,))
    add("logit_correction.out_proj.weight", (_VOCAB, lc_rank))
    add("logit_correction.slot_scale", (lc_slots,))
    add("logit_correction.up_proj.weight", (3072, _DFLY_LOGIT_INTER))

    add("confidence_head.proj.bias", (1,))
    add("confidence_head.proj.weight", (1, _HIDDEN + lc_rank))

    add("final_norm.weight", (_HIDDEN,))
    return table


# ``kv_b_proj``, ``mlp_gate`` and ``mlp_up`` stay as dataclass fields (the CPU
# oracle in dfly.py reads them) but are not declared: the fused ``kv_b_halves``
# and ``mlp_gate_up`` tensors on DFlyDraftWeights are what the captured graphs
# read, and declaring both would double-count the same bytes in the manifest.
@weight_container((
    "input_norm", "post_attn_norm", "q_a_norm", "kv_a_norm", "post_proj_norm", "sink",
    "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "linear_gate", "o_proj", "mlp_down",
))
@dataclass(frozen=True)
class DFlyLayerWeights:
    """One dense-MLP DFly2 draft layer (absorbed 32-head MLA + SwiGLU MLP)."""

    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    q_a_norm: torch.Tensor
    kv_a_norm: torch.Tensor
    post_proj_norm: torch.Tensor
    sink: torch.Tensor
    q_a_proj: torch.Tensor
    q_b_proj: torch.Tensor
    kv_a_proj_with_mqa: torch.Tensor
    kv_b_proj: torch.Tensor
    linear_gate: torch.Tensor
    o_proj: torch.Tensor
    mlp_gate: torch.Tensor
    mlp_up: torch.Tensor
    mlp_down: torch.Tensor


@weight_container(("enorm", "hnorm", "eh_proj", "gate", "gate1", "gate2"))
@dataclass(frozen=True)
class DFlyMTPFusionWeights:
    """Anchor-embedding + target-hidden fusion (fuse012 over slots 0..2)."""

    enorm: torch.Tensor
    hnorm: torch.Tensor
    eh_proj: torch.Tensor
    gate: torch.Tensor
    gate1: torch.Tensor
    gate2: torch.Tensor


# ``gate_proj``/``up_proj`` stay as fields for the reference; the declared
# fused ``correction_gate_up`` on DFlyDraftWeights covers those bytes.
@weight_container(("hidden_norm", "embed_norm", "down_proj", "out_proj", "slot_scale"))
@dataclass(frozen=True)
class DFlyLogitCorrectionWeights:
    """Low-rank DFly2.1 logit correction conditioned on the previous token."""

    hidden_norm: torch.Tensor
    embed_norm: torch.Tensor
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor
    out_proj: torch.Tensor
    slot_scale: torch.Tensor


@weight_container(("weight", "bias"))
@dataclass(frozen=True)
class DFlyConfidenceHeadWeights:
    """Confidence head over ``[slot_hidden ; lc_low]`` (not used by drafting itself)."""

    weight: torch.Tensor
    bias: torch.Tensor


@weight_container(("layers", "mtp_fusion", "logit_correction", "confidence_head", "final_norm"))
@dataclass(frozen=True)
class DFlyWeights:
    """All 91 DFly2.1 draft tensors plus the validated draft config."""

    config: DFlyConfig
    layers: tuple[DFlyLayerWeights, ...]
    mtp_fusion: DFlyMTPFusionWeights
    logit_correction: DFlyLogitCorrectionWeights
    confidence_head: DFlyConfidenceHeadWeights
    final_norm: torch.Tensor


_SAFETENSORS_DTYPE_NAMES = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.uint8: "U8",
}


def _open_shard(path: Path):
    from safetensors import safe_open

    return safe_open(str(path), framework="pt", device="cpu")


def validate_dfly_manifest(handle, config: DFlyConfig | None = None) -> list[str]:
    """Return human-readable mismatches between the opened shard and the expected table."""
    expected = expected_dfly_shapes(config)
    problems: list[str] = []
    present = set(handle.keys())
    for name, (shape, dtype) in expected.items():
        if name not in present:
            problems.append(f"{name}: missing from shard")
            continue
        slice_ = handle.get_slice(name)
        actual_shape = tuple(slice_.get_shape())
        if actual_shape != shape:
            problems.append(f"{name}: expected {shape}, shard has {actual_shape}")
        actual_dtype = slice_.get_dtype()
        expected_dtype = _SAFETENSORS_DTYPE_NAMES[dtype]
        if actual_dtype != expected_dtype:
            problems.append(f"{name}: expected dtype {expected_dtype}, shard has {actual_dtype}")
    for extra in sorted(present - set(expected)):
        problems.append(f"{extra}: unexpected tensor in shard")
    return problems


def _load_tensor(handle, name: str, override: dict[str, torch.Tensor] | None, device, dtype=None):
    if override is not None and name in override:
        tensor = override[name]
    else:
        tensor = handle.get_tensor(name)
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    if str(device) != "cpu":
        tensor = tensor.to(device)
    return tensor.contiguous()


def load_dfly_weights(shard: Path | str | None = None, *, config: DFlyConfig | None = None,
                      device: torch.device | str = "cpu",
                      tensors: dict[str, torch.Tensor] | None = None) -> DFlyWeights:
    """Load and validate the 91 DFly2.1 tensors from the companion shard.

    ``shard`` is required and may be either the snapshot directory or the
    ``.safetensors`` file (the recipe embeds no host path).
    ``tensors`` lets CPU tests substitute in-memory tensors with the same names
    (small synthetic weights) without reading the 1.59 GiB file.
    """
    from .config import DFlyConfig as _DFlyConfig

    if config is None:
        config = _DFlyConfig(
            layers=DFLY_NUM_LAYERS,
            intermediate_size=DFLY_INTERMEDIATE_SIZE,
            mask_token_id=DFLY_MASK_TOKEN_ID,
            target_kv_layers=DFLY_TARGET_KV_LAYERS,
            target_index_layers=DFLY_TARGET_KV_LAYERS,
            target_index_topk=DFLY_TARGET_INDEX_TOPK,
        )
    if tensors is not None:
        expected = expected_dfly_shapes(config)
        for name, (shape, _dtype) in expected.items():
            if name not in tensors:
                raise ValueError(f"DFly2 synthetic shard is missing {name}")
            if tuple(tensors[name].shape) != shape:
                raise ValueError(f"DFly2 synthetic tensor {name} has shape {tuple(tensors[name].shape)}, expected {shape}")
        def get(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
            return _load_tensor(None, name, tensors, device, dtype=dtype)
    else:
        if shard is None:
            raise ValueError(
                f"DFly2 shard path is required (pass the snapshot directory or the "
                f"{DFLY_SHARD_FILE} file); this recipe does not embed a host-specific path")
        path = Path(shard)
        if path.is_dir():
            path = path / DFLY_SHARD_FILE
        if not path.is_file():
            raise FileNotFoundError(f"DFly2 shard not found: {path}")
        with _open_shard(path) as handle:
            problems = validate_dfly_manifest(handle, config)
            if problems:
                raise ValueError("DFly2 shard does not match the expected geometry: " + "; ".join(problems))
            def get(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
                return _load_tensor(handle, name, None, device, dtype=dtype)

            # Keep the safe_open context alive while loading all tensors.
            return _assemble_weights(config, get)
    return _assemble_weights(config, get)


def _assemble_weights(config: DFlyConfig, get) -> DFlyWeights:
    dp = "model.dfly_layers"
    layers = tuple(
        DFlyLayerWeights(
            input_norm=get(f"{dp}.{i}.input_layernorm.weight"),
            post_attn_norm=get(f"{dp}.{i}.post_attention_layernorm.weight"),
            q_a_norm=get(f"{dp}.{i}.self_attn.q_a_layernorm.weight"),
            kv_a_norm=get(f"{dp}.{i}.self_attn.kv_a_layernorm.weight"),
            post_proj_norm=get(f"{dp}.{i}.self_attn.post_proj_norm.weight"),
            sink=get(f"{dp}.{i}.self_attn.learnable_sink_param"),
            q_a_proj=get(f"{dp}.{i}.self_attn.q_a_proj.weight"),
            q_b_proj=get(f"{dp}.{i}.self_attn.q_b_proj.weight"),
            kv_a_proj_with_mqa=get(f"{dp}.{i}.self_attn.kv_a_proj_with_mqa.weight"),
            kv_b_proj=get(f"{dp}.{i}.self_attn.kv_b_proj.weight"),
            linear_gate=get(f"{dp}.{i}.self_attn.linear_gate.weight"),
            o_proj=get(f"{dp}.{i}.self_attn.o_proj.weight"),
            mlp_gate=get(f"{dp}.{i}.mlp.gate_proj.weight"),
            mlp_up=get(f"{dp}.{i}.mlp.up_proj.weight"),
            mlp_down=get(f"{dp}.{i}.mlp.down_proj.weight"),
        )
        for i in range(config.layers)
    )
    mtp = DFlyMTPFusionWeights(
        enorm=get(f"{dp}.mtp_fusion.enorm.weight"),
        hnorm=get(f"{dp}.mtp_fusion.hnorm.weight"),
        eh_proj=get(f"{dp}.mtp_fusion.eh_proj.weight"),
        gate=get(f"{dp}.mtp_fusion.gate"),
        gate1=get(f"{dp}.mtp_fusion.gate1"),
        gate2=get(f"{dp}.mtp_fusion.gate2"),
    )
    lc = DFlyLogitCorrectionWeights(
        hidden_norm=get(f"{dp}.logit_correction.hidden_norm.weight"),
        embed_norm=get(f"{dp}.logit_correction.embed_norm.weight"),
        gate_proj=get(f"{dp}.logit_correction.gate_proj.weight"),
        up_proj=get(f"{dp}.logit_correction.up_proj.weight"),
        down_proj=get(f"{dp}.logit_correction.down_proj.weight"),
        out_proj=get(f"{dp}.logit_correction.out_proj.weight"),
        slot_scale=get(f"{dp}.logit_correction.slot_scale"),
    )
    conf = DFlyConfidenceHeadWeights(
        weight=get(f"{dp}.confidence_head.proj.weight"),
        bias=get(f"{dp}.confidence_head.proj.bias"),
    )
    return DFlyWeights(
        config=config,
        layers=layers,
        mtp_fusion=mtp,
        logit_correction=lc,
        confidence_head=conf,
        final_norm=get(f"{dp}.final_norm.weight"),
    )


def load_dfly_manifest(path: Path | str | None = None) -> dict[str, tuple[tuple[int, ...], str]]:
    """Read just the shard header (name -> (shape, dtype string)) for CPU-only checks."""
    from safetensors import safe_open

    if path is None:
        raise ValueError(f"DFly2 shard path is required (expected {DFLY_SHARD_FILE})")
    path = Path(path)
    if path.is_dir():
        path = path / DFLY_SHARD_FILE
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return {name: (tuple(handle.get_slice(name).get_shape()), str(handle.get_slice(name).get_dtype()))
                for name in handle.keys()}
