# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local checkpoint loading for Amazon-FMR/Ergo-dspark BF16 draft weights."""

from __future__ import annotations

from dataclasses import dataclass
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
    "draft_head",
))
@dataclass(frozen=True)
class DraftWeights:
    """Rank-local Ergo DSpark weights sharing target embedding and vocabulary head."""

    projection: tuple[object, ...]
    hidden_norm: torch.Tensor
    context_kv: object
    norm: torch.Tensor
    markov_embedding: torch.Tensor
    markov_head: object
    confidence_head: torch.Tensor | None
    confidence_bias: torch.Tensor | None
    layers: tuple[DraftLayerWeights, ...]
    draft_head: object | None = None

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        config,
        device,
        shard,
        *,
        progress=None,
        target_head: torch.Tensor | None = None,
        draft_body_quantization: str | None = None,
        draft_head_quantization: str | None = None,
        markov_head_quantization: str | None = None,
    ) -> DraftWeights:
        d = config.draft
        if d is None:
            raise ValueError("Ergo ModelConfig has no attached DSparkConfig")
        d.validate_shard(shard)
        manifest = _inspect_draft_checkpoint(Path(snapshot))
        _validate_checkpoint(manifest, d)

        if draft_body_quantization not in (None, "mxfp8"):
            raise ValueError(f"unsupported Ergo DSpark draft_body_quantization: {draft_body_quantization!r}")
        if draft_head_quantization not in (None, "mxfp8", "nvfp4"):
            raise ValueError(f"unsupported Ergo DSpark draft_head_quantization: {draft_head_quantization!r}")
        if markov_head_quantization not in (None, "fp8"):
            raise ValueError(f"unsupported Ergo DSpark markov_head_quantization: {markov_head_quantization!r}")

        body_mxfp8 = draft_body_quantization == "mxfp8"
        if body_mxfp8:
            from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

            def stored(weight: torch.Tensor):
                return quantize_bf16_linear_as_mxfp8(weight, retain_scale_rows=False)
        else:
            def stored(weight: torch.Tensor):
                return weight
        cat = torch.cat if body_mxfp8 else persistent_cat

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
                stored(
                    matrix("fc", rows=hidden_rows, columns=(slot * hidden, (slot + 1) * hidden), temporary=body_mxfp8)
                )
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
                qkv = stored(cat((q, k, v)))
                context_rows.extend((k, v))
                output = stored(matrix(f"{prefix}.self_attn.o_proj", columns=q_rows, temporary=body_mxfp8))
                query_norm, key_norm, input_norm, post_norm = loader.load_tensors((
                    f"{prefix}.self_attn.q_norm.weight",
                    f"{prefix}.self_attn.k_norm.weight",
                    f"{prefix}.input_layernorm.weight",
                    f"{prefix}.post_attention_layernorm.weight",
                ))
                for vec in (query_norm, key_norm, input_norm, post_norm):
                    record_numeric_tensor(vec)
                gate = matrix(f"{prefix}.mlp.gate_proj", rows=intermediate, temporary=True)
                up = matrix(f"{prefix}.mlp.up_proj", rows=intermediate, temporary=True)
                gate_up = stored(cat((gate, up)))
                down = stored(matrix(f"{prefix}.mlp.down_proj", columns=intermediate, temporary=body_mxfp8))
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
            context_kv = stored(cat(context_rows))
            context_rows.clear()

            # Keep markov_embedding BF16 for PreparedDraftConfidence; quantize bandwidth-heavy markov_head.
            markov_embedding = matrix("markov_head.markov_w1")
            fp8_markov = markov_head_quantization == "fp8"
            markov_head = matrix("markov_head.markov_w2", temporary=fp8_markov)
            if fp8_markov:
                from hyperflare_recipes.components.markov_sampling import fp8_markov_head

                markov_head = fp8_markov_head(markov_head)

            draft_head = None
            if draft_head_quantization is not None:
                if target_head is None:
                    raise ValueError("Ergo DSpark quantized draft_head requires target_head")
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

                draft_head = {"mxfp8": mxfp8_draft_head, "nvfp4": nvfp4_draft_head}[draft_head_quantization](
                    target_head
                )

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
            draft_head=draft_head,
        )
