# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local checkpoint loading for Amazon-FMR/Ergo-dspark BF16 draft weights."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.checkpoint import IndexedCheckpoint, _read_header, inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .dspark_config import DSparkConfig


class _SingleFileCheckpoint(IndexedCheckpoint):
    @property
    def index_path(self):
        return None


def _inspect_draft_checkpoint(snapshot: Path) -> IndexedCheckpoint:
    snapshot = Path(snapshot)
    if (snapshot / "model.safetensors.index.json").is_file():
        return inspect_indexed_checkpoint(snapshot)
    single = snapshot / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"Ergo DSpark checkpoint requires model.safetensors in {snapshot}")
    shard, tensors = _read_header(single, "model.safetensors")
    return _SingleFileCheckpoint(snapshot, tensors, (shard,))


def _validate_checkpoint(manifest: IndexedCheckpoint, config: DSparkConfig) -> None:
    hidden = config.hidden
    q_width = config.heads * config.head_dim
    kv_width = config.kv_heads * config.head_dim
    expected: dict[str, tuple[int, ...]] = {
        "fc.weight": (hidden, len(config.auxiliary_layers) * hidden),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
        "markov_head.markov_w1.weight": (config.text["vocab_size"], config.markov_rank),
        "markov_head.markov_w2.weight": (config.text["vocab_size"], config.markov_rank),
    }
    if config.enable_confidence_head:
        conf_in = hidden + (config.markov_rank if config.confidence_head_with_markov else 0)
        expected["confidence_head.proj.weight"] = (1, conf_in)
        expected["confidence_head.proj.bias"] = (1,)
    for index in range(config.layers):
        prefix = f"layers.{index}"
        expected[f"{prefix}.self_attn.q_proj.weight"] = (q_width, hidden)
        expected[f"{prefix}.self_attn.k_proj.weight"] = (kv_width, hidden)
        expected[f"{prefix}.self_attn.v_proj.weight"] = (kv_width, hidden)
        expected[f"{prefix}.self_attn.o_proj.weight"] = (hidden, q_width)
        expected[f"{prefix}.self_attn.q_norm.weight"] = (config.head_dim,)
        expected[f"{prefix}.self_attn.k_norm.weight"] = (config.head_dim,)
        expected[f"{prefix}.input_layernorm.weight"] = (hidden,)
        expected[f"{prefix}.post_attention_layernorm.weight"] = (hidden,)
        expected[f"{prefix}.mlp.gate_proj.weight"] = (config.intermediate, hidden)
        expected[f"{prefix}.mlp.up_proj.weight"] = (config.intermediate, hidden)
        expected[f"{prefix}.mlp.down_proj.weight"] = (hidden, config.intermediate)

    missing = expected.keys() - manifest.tensors.keys()
    extra = manifest.tensors.keys() - expected.keys()
    if missing or extra:
        raise ValueError(
            f"Ergo DSpark tensor coverage differs from its configuration: "
            f"missing={sorted(missing)}, unexpected={sorted(extra)}"
        )
    for name, shape in expected.items():
        tensor = manifest.tensors[name]
        if tensor.dtype != "BF16" or tuple(tensor.shape) != shape:
            raise ValueError(
                f"Ergo DSpark {name} requires BF16 shape {shape}, found {tensor.dtype} {tuple(tensor.shape)}"
            )


def _draft_kv_v_scale(hidden: int, hidden_norm: torch.Tensor, input_norm: torch.Tensor, v_proj: torch.Tensor) -> float:
    """Power-of-2 static FP8 E4M3 V-cache scale derived from layer norm and v_proj weight RMS.

    Amazon-FMR/Ergo-dspark stores unnormalized high-magnitude v_proj weights (RMS up to ~24,
    producing V activations up to ~80,000), while K is bounded by k_norm. Targeting scaled
    V RMS <= 14 leaves ~32x headroom to FP8 E4M3 max (448) without underflowing subnormals.
    """
    h_rms = float(hidden_norm.float().pow(2).mean().sqrt().item())
    i_rms = float(input_norm.float().pow(2).mean().sqrt().item())
    v_rms = float(v_proj.float().pow(2).mean().sqrt().item())
    est_rms = math.sqrt(hidden) * max(h_rms, i_rms) * v_rms
    if est_rms <= 14.0:
        return 1.0
    return float(2 ** math.ceil(math.log2(est_rms / 14.0)))


@weight_container(("qkv", "output", "query_norm", "key_norm", "input_norm", "post_attention_norm", "mlp"))
@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: torch.Tensor
    output: torch.Tensor
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container((
    "projection",
    "hidden_norm",
    "context_kv",
    "norm",
    "markov_embedding",
    "markov_head",
    "confidence_head",
    "confidence_bias",
    "layers",
))
@dataclass(frozen=True)
class DraftWeights:
    """Rank-local Ergo DSpark weights sharing target embedding and vocabulary head."""

    projection: tuple[torch.Tensor, ...]
    hidden_norm: torch.Tensor
    context_kv: torch.Tensor
    norm: torch.Tensor
    markov_embedding: torch.Tensor
    markov_head: torch.Tensor
    confidence_head: torch.Tensor | None
    confidence_bias: torch.Tensor | None
    layers: tuple[DraftLayerWeights, ...]
    kv_v_scales: tuple[float, ...] = ()

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        config,
        device,
        shard,
        *,
        progress=None,
    ) -> DraftWeights:
        d = config.draft
        if d is None:
            raise ValueError("Ergo ModelConfig has no attached DSparkConfig")
        d.validate_shard(shard)
        manifest = _inspect_draft_checkpoint(Path(snapshot))
        _validate_checkpoint(manifest, d)

        hidden = config.hidden
        local_q, local_kv = d.local_heads(shard)
        q_start = shard.rank * local_q * d.head_dim
        q_rows = (q_start, q_start + local_q * d.head_dim)
        kv_h0, kv_h1 = d.kv_head_range(shard)
        kv_rows = (kv_h0 * d.head_dim, kv_h1 * d.head_dim)
        hidden_rows = shard.partition(hidden, alignment=64)
        intermediate = shard.partition(d.intermediate, alignment=32)

        layers: list[DraftLayerWeights] = []
        context_rows: list[torch.Tensor] = []
        kv_v_scales: list[float] = []
        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            def matrix(name: str, rows=None, columns=None, *, temporary: bool = False) -> torch.Tensor:
                value = loader.load_tensor(
                    name + ".weight",
                    extent=(slice(*(rows or (None, None))), slice(*(columns or (None, None)))),
                    temporary=temporary,
                )
                if value.dtype != torch.bfloat16 or value.ndim != 2:
                    raise ValueError(f"Ergo DSpark requires BF16 matrix {name}")
                return value

            # Slice fc.weight per auxiliary tap so PreparedDecoder accumulates each tap
            # immediately into [tokens, local_hidden] instead of retaining all 5 [tokens, hidden] taps.
            projection = tuple(
                matrix("fc", rows=hidden_rows, columns=(slot * hidden, (slot + 1) * hidden))
                for slot in range(len(d.auxiliary_layers))
            )
            hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
            for vec in (hidden_norm, norm):
                record_numeric_tensor(vec)

            for index in range(d.layers):
                prefix = f"layers.{index}"
                q = matrix(f"{prefix}.self_attn.q_proj", rows=q_rows, temporary=True)
                k = matrix(f"{prefix}.self_attn.k_proj", rows=kv_rows, temporary=True)
                v = matrix(f"{prefix}.self_attn.v_proj", rows=kv_rows, temporary=True)
                qkv = persistent_cat((q, k, v))
                context_rows.extend((k, v))
                output = matrix(f"{prefix}.self_attn.o_proj", columns=q_rows)
                query_norm, key_norm, input_norm, post_norm = loader.load_tensors((
                    f"{prefix}.self_attn.q_norm.weight",
                    f"{prefix}.self_attn.k_norm.weight",
                    f"{prefix}.input_layernorm.weight",
                    f"{prefix}.post_attention_layernorm.weight",
                ))
                for vec in (query_norm, key_norm, input_norm, post_norm):
                    record_numeric_tensor(vec)
                kv_v_scales.append(_draft_kv_v_scale(hidden, hidden_norm, input_norm, v))
                gate = matrix(f"{prefix}.mlp.gate_proj", rows=intermediate, temporary=True)
                up = matrix(f"{prefix}.mlp.up_proj", rows=intermediate, temporary=True)
                gate_up = persistent_cat((gate, up))
                down = matrix(f"{prefix}.mlp.down_proj", columns=intermediate)
                layers.append(
                    DraftLayerWeights(
                        qkv=qkv,
                        output=output,
                        query_norm=query_norm,
                        key_norm=key_norm,
                        input_norm=input_norm,
                        post_attention_norm=post_norm,
                        mlp=MLPWeights(gate_up, down),
                    )
                )
            context_kv = persistent_cat(context_rows)
            context_rows.clear()

            markov_embedding = matrix("markov_head.markov_w1")
            markov_head = matrix("markov_head.markov_w2")

            confidence_head = confidence_bias = None
            if d.enable_confidence_head:
                confidence_head = matrix("confidence_head.proj")
                confidence_bias = loader.load_tensor("confidence_head.proj.bias")
                record_numeric_tensor(confidence_head)
                record_numeric_tensor(confidence_bias)

        return cls(
            projection=projection,
            hidden_norm=hidden_norm,
            context_kv=context_kv,
            norm=norm,
            markov_embedding=markov_embedding,
            markov_head=markov_head,
            confidence_head=confidence_head,
            confidence_bias=confidence_bias,
            layers=tuple(layers),
            kv_v_scales=tuple(kv_v_scales),
        )
