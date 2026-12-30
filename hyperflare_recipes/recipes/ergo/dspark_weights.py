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


@weight_container(("gate", "up", "down"))
@dataclass(frozen=True)
class SplitMLPWeights:
    gate: object
    up: object
    down: object


def _validate_exl3_draft_checkpoint(manifest: IndexedCheckpoint, config: DSparkConfig) -> None:
    bits = config.exl3_bits
    assert bits is not None
    hidden = config.hidden
    q_width = config.heads * config.head_dim
    kv_width = config.kv_heads * config.head_dim
    qkv_width = q_width + 2 * kv_width
    draft_vocab = config.draft_vocab_size

    def expect_exl3(prefix: str, in_features: int, out_features: int, cls_bits: int | float) -> None:
        from hyperflare_recipes.components.exl3_mul1 import EXL3_DENSE_BITS, _exl3_half_bits

        tile_words = 8 * _exl3_half_bits(cls_bits, allowed=EXL3_DENSE_BITS)
        expected[f"{prefix}.trellis"] = ("I16", (in_features // 16, out_features // 16, tile_words))
        expected[f"{prefix}.suh"] = ("F16", (in_features,))
        expected[f"{prefix}.svh"] = ("F16", (out_features,))
        expected[f"{prefix}.mul1"] = ("I32", ())

    expected: dict[str, tuple[str, tuple[int, ...]]] = {
        "hidden_norm.weight": ("BF16", (hidden,)),
        "norm.weight": ("BF16", (hidden,)),
        "markov_head.markov_w1.weight": ("BF16", (config.text["vocab_size"], config.markov_rank)),
        "markov_head.markov_w2.weight": ("BF16", (draft_vocab, config.markov_rank)),
    }
    expect_exl3("fc", len(config.auxiliary_layers) * hidden, hidden, bits["fc"])
    if config.enable_confidence_head:
        conf_in = hidden + (config.markov_rank if config.confidence_head_with_markov else 0)
        expected["confidence_head.proj.weight"] = ("BF16", (1, conf_in))
        expected["confidence_head.proj.bias"] = ("BF16", (1,))
    if "head" in bits:
        expect_exl3("draft_head", hidden, draft_vocab, bits["head"])
    if config.has_pruned_vocab:
        expected["d2t"] = ("I32", (draft_vocab,))
    for index in range(config.layers):
        prefix = f"layers.{index}"
        expect_exl3(f"{prefix}.self_attn.qkv_proj", hidden, qkv_width, bits["qkv"])
        expect_exl3(f"{prefix}.self_attn.o_proj", q_width, hidden, bits["o"])
        expected[f"{prefix}.self_attn.q_norm.weight"] = ("BF16", (config.head_dim,))
        expected[f"{prefix}.self_attn.k_norm.weight"] = ("BF16", (config.head_dim,))
        expected[f"{prefix}.input_layernorm.weight"] = ("BF16", (hidden,))
        expected[f"{prefix}.post_attention_layernorm.weight"] = ("BF16", (hidden,))
        expect_exl3(f"{prefix}.mlp.gate_proj", hidden, config.intermediate, bits["gate"])
        expect_exl3(f"{prefix}.mlp.up_proj", hidden, config.intermediate, bits["up"])
        expect_exl3(f"{prefix}.mlp.down_proj", config.intermediate, hidden, bits["down"])

    missing = expected.keys() - manifest.tensors.keys()
    extra = manifest.tensors.keys() - expected.keys()
    if missing or extra:
        raise ValueError(
            f"Ergo EXL3 DSpark tensor coverage differs from its configuration: "
            f"missing={sorted(missing)}, unexpected={sorted(extra)}"
        )
    for name, (dtype, shape) in expected.items():
        tensor = manifest.tensors[name]
        if tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(
                f"Ergo EXL3 DSpark {name} requires {dtype} shape {shape}, found {tensor.dtype} {tuple(tensor.shape)}"
            )


@weight_container(("qkv", "output", "query_norm", "key_norm", "input_norm", "post_attention_norm", "mlp"))
@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: object
    output: object
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights | SplitMLPWeights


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
    "d2t",
))
@dataclass(frozen=True)
class DraftWeights:
    """Rank-local Ergo DSpark weights sharing target embedding and optional draft vocabulary head."""

    projection: tuple[object, ...]
    hidden_norm: torch.Tensor
    context_kv: torch.Tensor | tuple[object, ...]
    norm: torch.Tensor
    markov_embedding: torch.Tensor
    markov_head: torch.Tensor
    confidence_head: torch.Tensor | None
    confidence_bias: torch.Tensor | None
    layers: tuple[DraftLayerWeights, ...]
    draft_head: object | None = None
    d2t: torch.Tensor | None = None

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
        if d.exl3_bits is not None:
            return cls._load_exl3(manifest, config, device, shard, progress=progress)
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

        if torch.cuda.get_device_properties(device).is_integrated:
            from ignition.preparation.host_memory import release_page_cache

            release_page_cache(manifest.shard_paths)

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
        )

    @classmethod
    def _load_exl3(
        cls,
        manifest: IndexedCheckpoint,
        config,
        device,
        shard,
        *,
        progress=None,
    ) -> DraftWeights:
        from ignition.preparation.persistent import persistent_copy
        from .exl3 import (
            _load_wqkv_shared_inputs,
            load_ergo_exl3_kv_from_wqkv,
            load_ergo_exl3_linear,
            load_ergo_exl3_wqkv,
        )

        d = config.draft
        bits = d.exl3_bits
        assert bits is not None
        _validate_exl3_draft_checkpoint(manifest, d)

        hidden = config.hidden
        q_total = d.heads * d.head_dim
        kv_total = d.kv_heads * d.head_dim
        local_q, _ = d.local_heads(shard)
        q_start = shard.rank * local_q * d.head_dim
        q_rows = (q_start, q_start + local_q * d.head_dim)
        kv_h0, kv_h1 = d.kv_head_range(shard)
        hidden_rows = shard.partition(hidden, alignment=128)
        intermediate = shard.partition(d.intermediate, alignment=128)

        layers: list[DraftLayerWeights] = []
        context_kv_layers: list[object] = []
        draft_head = None
        d2t = None
        with DirectWeightLoader(manifest, device, progress=progress, progress_label="Load draft weights") as loader:
            def bf16_matrix(name: str, *, temporary: bool = False) -> torch.Tensor:
                value = loader.load_tensor(name + ".weight", temporary=temporary)
                if value.dtype != torch.bfloat16 or value.ndim != 2:
                    raise ValueError(f"Ergo EXL3 DSpark requires BF16 matrix {name}")
                return value

            projection = tuple(
                load_ergo_exl3_linear(
                    loader,
                    "fc",
                    bits=bits["fc"],
                    in_features=len(d.auxiliary_layers) * hidden,
                    out_features=hidden,
                    in_slice=(slot * hidden, (slot + 1) * hidden),
                    out_slice=hidden_rows,
                )
                for slot in range(len(d.auxiliary_layers))
            )
            hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
            for vec in (hidden_norm, norm):
                record_numeric_tensor(vec)

            for index in range(d.layers):
                prefix = f"layers.{index}"
                qkv_prefix = f"{prefix}.self_attn.qkv_proj"
                qkv_tile_words, qkv_suh = _load_wqkv_shared_inputs(
                    loader,
                    qkv_prefix,
                    bits=bits["qkv"],
                    hidden=hidden,
                    total_n=q_total + 2 * kv_total,
                )
                qkv = load_ergo_exl3_wqkv(
                    loader,
                    qkv_prefix,
                    bits=bits["qkv"],
                    hidden=hidden,
                    q_total=q_total,
                    kv_total=kv_total,
                    q0=shard.rank * local_q,
                    q1=(shard.rank + 1) * local_q,
                    k0=kv_h0,
                    k1=kv_h1,
                    dim=d.head_dim,
                    validated_tile_words=qkv_tile_words,
                    suh=qkv_suh,
                )
                context_kv_layers.append(
                    load_ergo_exl3_kv_from_wqkv(
                        loader,
                        qkv_prefix,
                        bits=bits["qkv"],
                        hidden=hidden,
                        q_total=q_total,
                        kv_total=kv_total,
                        k0=kv_h0,
                        k1=kv_h1,
                        dim=d.head_dim,
                        validated_tile_words=qkv_tile_words,
                        suh=qkv_suh,
                    )
                )
                output = load_ergo_exl3_linear(
                    loader,
                    f"{prefix}.self_attn.o_proj",
                    bits=bits["o"],
                    in_features=q_total,
                    out_features=hidden,
                    in_slice=q_rows,
                )
                query_norm, key_norm, input_norm, post_norm = loader.load_tensors((
                    f"{prefix}.self_attn.q_norm.weight",
                    f"{prefix}.self_attn.k_norm.weight",
                    f"{prefix}.input_layernorm.weight",
                    f"{prefix}.post_attention_layernorm.weight",
                ))
                for vec in (query_norm, key_norm, input_norm, post_norm):
                    record_numeric_tensor(vec)
                gate = load_ergo_exl3_linear(
                    loader,
                    f"{prefix}.mlp.gate_proj",
                    bits=bits["gate"],
                    in_features=hidden,
                    out_features=d.intermediate,
                    out_slice=intermediate,
                )
                up = load_ergo_exl3_linear(
                    loader,
                    f"{prefix}.mlp.up_proj",
                    bits=bits["up"],
                    in_features=hidden,
                    out_features=d.intermediate,
                    out_slice=intermediate,
                )
                down = load_ergo_exl3_linear(
                    loader,
                    f"{prefix}.mlp.down_proj",
                    bits=bits["down"],
                    in_features=d.intermediate,
                    out_features=hidden,
                    in_slice=intermediate,
                )
                layers.append(
                    DraftLayerWeights(
                        qkv=qkv,
                        output=output,
                        query_norm=query_norm,
                        key_norm=key_norm,
                        input_norm=input_norm,
                        post_attention_norm=post_norm,
                        mlp=SplitMLPWeights(gate=gate, up=up, down=down),
                    )
                )

            if "head" in bits:
                head_slice = shard.partition(d.draft_vocab_size, alignment=128)
                draft_head = load_ergo_exl3_linear(
                    loader,
                    "draft_head",
                    bits=bits["head"],
                    in_features=hidden,
                    out_features=d.draft_vocab_size,
                    out_slice=head_slice,
                )

            markov_embedding = bf16_matrix("markov_head.markov_w1")
            if d.has_pruned_vocab:
                d2t_raw = loader.load_tensor("d2t", temporary=True)
                if d2t_raw.dtype != torch.int32 or tuple(d2t_raw.shape) != (d.draft_vocab_size,):
                    raise ValueError(f"Ergo EXL3 DSpark d2t must be int32[{d.draft_vocab_size}]")
                d2t_min = int(d2t_raw.min().item())
                d2t_max = int(d2t_raw.max().item())
                if d2t_min < 0 or d2t_max >= d.text["vocab_size"]:
                    raise ValueError(f"Ergo EXL3 DSpark d2t out of range: [{d2t_min}, {d2t_max}]")
                if not bool((d2t_raw[1:] > d2t_raw[:-1]).all().item()):
                    raise ValueError("Ergo EXL3 DSpark d2t must be strictly increasing")
                d2t = persistent_copy(d2t_raw.to(torch.int64))
                record_numeric_tensor(d2t)
                raw_w2 = bf16_matrix("markov_head.markov_w2", temporary=True)
                markov_head = persistent_zeros((d.text["vocab_size"], d.markov_rank), dtype=torch.bfloat16, device=device)
                markov_head.index_copy_(0, d2t, raw_w2)
                record_numeric_tensor(markov_head)
            else:
                markov_head = bf16_matrix("markov_head.markov_w2")

            confidence_head = confidence_bias = None
            if d.enable_confidence_head:
                confidence_head = bf16_matrix("confidence_head.proj")
                confidence_bias = loader.load_tensor("confidence_head.proj.bias")
                record_numeric_tensor(confidence_head)
                record_numeric_tensor(confidence_bias)

        if torch.cuda.get_device_properties(device).is_integrated:
            from ignition.preparation.host_memory import release_page_cache

            release_page_cache(manifest.shard_paths)

        return cls(
            projection=projection,
            hidden_norm=hidden_norm,
            context_kv=tuple(context_kv_layers),
            norm=norm,
            markov_embedding=markov_embedding,
            markov_head=markov_head,
            confidence_head=confidence_head,
            confidence_bias=confidence_bias,
            layers=tuple(layers),
            draft_head=draft_head,
            d2t=d2t,
        )
