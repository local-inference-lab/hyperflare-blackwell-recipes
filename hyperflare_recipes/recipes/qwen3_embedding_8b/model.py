# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed causal attention and last-token pooling for Qwen3-Embedding-8B."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_recipes.components.weights import DirectWeightLoader

from .kernels import add_norm, qk_rope, swiglu_
from .recipe import CONTEXT, EPS, HEAD_DIM, HEADS, HIDDEN, INTERMEDIATE, KV_HEADS, LAYERS, VOCAB


@weight_container(("input_norm", "qkv", "q_norm", "k_norm", "out", "post_norm", "gate_up", "down"))
@dataclass(frozen=True)
class Block:
    input_norm: torch.Tensor
    qkv: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    out: torch.Tensor
    post_norm: torch.Tensor
    gate_up: torch.Tensor
    down: torch.Tensor


@weight_container(("embed", "norm", "layers"))
@dataclass(frozen=True)
class Weights:
    embed: torch.Tensor
    norm: torch.Tensor
    layers: tuple[Block, ...]


def load_weights(manifest, device, progress):
    expected = {"embed_tokens.weight": (VOCAB, HIDDEN), "norm.weight": (HIDDEN,)}
    for i in range(LAYERS):
        prefix = f"layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            expected[prefix + name + ".weight"] = (HIDDEN,)
        for name in ("q_norm", "k_norm"):
            expected[prefix + "self_attn." + name + ".weight"] = (HEAD_DIM,)
        for name, heads in (("q", HEADS), ("k", KV_HEADS), ("v", KV_HEADS)):
            expected[prefix + f"self_attn.{name}_proj.weight"] = (heads * HEAD_DIM, HIDDEN)
        expected[prefix + "self_attn.o_proj.weight"] = (HIDDEN, HEADS * HEAD_DIM)
        for name in ("gate", "up"):
            expected[prefix + f"mlp.{name}_proj.weight"] = (INTERMEDIATE, HIDDEN)
        expected[prefix + "mlp.down_proj.weight"] = (HIDDEN, INTERMEDIATE)
    if manifest.tensors.keys() != expected.keys():
        raise ValueError("Qwen3-Embedding-8B requires the bare encoder tensor set")
    for name, shape in expected.items():
        tensor = manifest.tensors[name]
        if tensor.dtype != "BF16" or tensor.shape != shape:
            raise ValueError(f"{name} requires BF16 {shape}, got {tensor.dtype} {tensor.shape}")

    # Write each projection straight into its slice of the packed destination.
    with DirectWeightLoader(manifest, device, progress=progress) as loader:
        embed, norm = loader.load_tensors(("embed_tokens.weight", "norm.weight"))
        layers = []
        for i in range(LAYERS):
            prefix = f"layers.{i}."
            attn, mlp = prefix + "self_attn.", prefix + "mlp."
            layers.append(Block(
                loader.load_tensor(prefix + "input_layernorm.weight"),
                loader.load_linear_group([attn + name for name in ("q_proj", "k_proj", "v_proj")]),
                loader.load_tensor(attn + "q_norm.weight"),
                loader.load_tensor(attn + "k_norm.weight"),
                loader.load_tensor(attn + "o_proj.weight"),
                loader.load_tensor(prefix + "post_attention_layernorm.weight"),
                loader.load_linear_group([mlp + name for name in ("gate_proj", "up_proj")]),
                loader.load_tensor(mlp + "down_proj.weight"),
            ))
    return Weights(embed, norm, tuple(layers))


def rotary_tables(snapshot, device):
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    rotary = Qwen3RotaryEmbedding(Qwen3Config.from_pretrained(snapshot, local_files_only=True))
    tables = rotary(torch.empty((), dtype=torch.bfloat16), torch.arange(CONTEXT)[None])
    stored = tuple(persistent_empty((CONTEXT, HEAD_DIM), torch.bfloat16, device).copy_(table[0])
                   for table in tables)
    for table in stored:
        record_numeric_tensor(table)
    return stored


def layout(lengths, capacity):
    ends = lengths.cumsum(0, dtype=torch.int32)
    # Empty lanes have equal offsets. Split padding into independent runs of at
    # most 1024 tokens to bound the attention work when a graph is underfilled.
    tail = torch.arange(0, capacity, 1024, dtype=torch.int32, device=ends.device).flip(0)
    offsets = torch.cat((ends.new_zeros(1), ends, torch.maximum(ends[-1:], capacity - tail)))
    return offsets, (ends - 1).clamp_min(0)


def complete(buf):
    # ENCODE packs request slots in lane order. Only the selected frame is writable.
    lengths = buf["query_lengths"]
    active = lengths > 0
    records = torch.zeros_like(buf["completion_records"][0])
    records[:, 0] = buf["row_generations"] * active
    records[:, 1] = buf["submission_sequence"] * active
    records[:, 2] = lengths
    records[:, 4] = -1
    records[:, 5] = active.int() * 2  # terminal completion without a generated token
    records[:, 12:14] = -1
    records[:, 15] = 1
    records[:, 16] = -1
    buf["completion_records"].index_copy_(0, buf["frame_index"].long(), records.unsqueeze(0))


def encode(weights, tables, buf, capacity):
    cos, sin = (table.index_select(0, buf["positions"][:capacity]) for table in tables)
    offsets, last = layout(buf["query_lengths"], capacity)
    x = F.embedding(buf["token_ids"][:capacity], weights.embed)
    heads = (HEADS, KV_HEADS, KV_HEADS)
    delta = None
    for layer in weights.layers:
        h = add_norm(x, delta, layer.input_norm, EPS)
        del delta
        qkv = F.linear(h, layer.qkv).view(capacity, -1, HEAD_DIM)
        del h
        qk_rope(qkv, layer.q_norm, layer.k_norm, cos, sin, EPS, heads)
        a = varlen_attn(*qkv.split(heads, dim=1), offsets, offsets, capacity, capacity,
                        window_size=(-1, 0), enable_gqa=True).flatten(1)
        del qkv
        # No operation after the final attention mixes tokens.
        if layer is weights.layers[-1]:
            x = x.index_select(0, last)
            a = a.index_select(0, last)
        h = add_norm(x, F.linear(a, layer.out), layer.post_norm, EPS)
        del a
        gate_up = F.linear(h, layer.gate_up)
        del h
        delta = F.linear(swiglu_(gate_up), layer.down)
        del gate_up
    result = F.normalize(add_norm(x, delta, weights.norm, EPS).float(), dim=-1)
    buf["embeddings"].copy_(result)
    complete(buf)
