# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax M3 DSpark context projection, noncausal blocks, and Markov logits."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
    MiniMaxM3VLDecoderLayer,
    MiniMaxM3VLRMSNorm,
)

from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedAllReduce, PreparedChunkedAllGather
from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_zeros, persistent_copy
from ignition.preparation.tuning import register_finalizer

from .config import ModelConfig
from .decoder import projection
from .weights import MiniMaxWeightLoader
from ignition.preparation.rebuild_manifest import weight_container

PREFIX = "language_model.model.dspark"
FP8 = torch.float8_e4m3fn


def _draft_directory(snapshot):
    """Prefer the embedded draft even when the target directory is itself named dspark."""
    root = Path(snapshot)
    embedded = root / "dspark"
    return embedded if root.name != "dspark" or embedded.is_dir() else root


@dataclass(frozen=True)
class DraftConfig:
    text: dict
    quantization: dict
    auxiliary_layers: tuple[int, ...]

    @classmethod
    def load(cls, snapshot, target_config):
        path = _draft_directory(snapshot)
        c = json.loads((path / "config.json").read_text())
        t = dict(c["text_config"])
        if c.get("architectures") != ["DSparkMiniMaxDraftModel"]:
            raise ValueError("draft checkpoint must declare DSparkMiniMaxDraftModel")
        expected = {"hidden_size": target_config.hidden, "num_attention_heads": 64,
            "num_key_value_heads": 4, "head_dim": 128, "rotary_dim": 64,
            "hidden_act": "swigluoai", "use_gemma_norm": True, "use_qk_norm": True,
            "qk_norm_type": "per_head", "dspark_block_size": 7, "dspark_markov_rank": 256,
            "dspark_markov_head_type": "vanilla", "dspark_aux_gemm_precision": "bf16",
            "dspark_use_dense_ffn": True, "dspark_hybrid_context_fusion": False,
            "num_hidden_layers": 5, "sliding_window": 4096,
            "enable_confidence_head": True, "confidence_head_with_markov": True,
            "tie_word_embeddings": False, "attention_output_gate": False}
        if any(t.get(k) != v for k, v in expected.items()):
            raise ValueError("unsupported MiniMax M3 DSpark geometry or numerical contract")
        if t.get("moe_layer_freq") != [0] * t["num_hidden_layers"]:
            raise ValueError("MiniMax M3 DSpark layers must use dense FFNs")
        if t.get("layer_types") != ["sliding_attention"] * t["num_hidden_layers"]:
            raise ValueError("MiniMax M3 DSpark layers require sliding attention")
        d = t.get("dflash_config", {})
        if t.get("is_causal", False) or d.get("causal", False) or d.get("block_size") != 7:
            raise ValueError("MiniMax M3 DSpark requires a noncausal seven-position block")
        taps = tuple(t["dspark_target_layer_ids"])
        if (taps != target_config.target_layers or len(taps) != 5
                or any(not 0 <= layer < target_config.layers for layer in taps)):
            raise ValueError("DSpark target taps must match the target's retained layer outputs")
        if t["vocab_size"] != target_config.vocabulary:
            raise ValueError("DSpark and target must share their complete vocabulary")
        quantization = dict(c["quantization_config"])
        if (quantization.get("quant_method") != "mxfp8"
                or quantization.get("weight_block_size") != [1, 32]
                or quantization.get("activation_scheme") != "dynamic"
                or not isinstance(quantization.get("ignored_layers"), list)):
            raise ValueError("MiniMax M3 DSpark requires declared dynamic MXFP8 projection storage")
        return cls(t, quantization, taps)

    projection_format = ModelConfig.projection_format
    canonical_config = ModelConfig.canonical_config
    rotary_frequencies = ModelConfig.rotary_frequencies

    @property
    def hidden(self): return self.text["hidden_size"]
    @property
    def layers(self): return self.text["num_hidden_layers"]
    @property
    def heads(self): return self.text["num_attention_heads"]
    @property
    def kv_heads(self): return self.text["num_key_value_heads"]
    @property
    def head_dim(self): return self.text["head_dim"]
    @property
    def window(self): return self.text["sliding_window"]
    @property
    def block_size(self): return self.text["dspark_block_size"]
    @property
    def noise_token(self): return self.text["dspark_noise_token_id"]
    @property
    def markov_rank(self): return self.text["dspark_markov_rank"]

    def validate_shard(self, shard):
        if shard.world_size != 4:
            raise ValueError("MiniMax M3 DSpark requires tensor parallelism of four")
        shard.partition(self.text["dspark_ffn_hidden_size"], alignment=32)


class _DraftLoader(MiniMaxWeightLoader):
    __init__ = DirectWeightLoader.__init__
    _selected_names = DirectWeightLoader._selected_names


@weight_container(('qkv', 'output', 'query_norm', 'key_norm', 'input_norm', 'post_attention_norm', 'mlp'))
@dataclass(frozen=True)
class DraftLayerWeights:
    qkv: object
    output: object
    query_norm: torch.Tensor
    key_norm: torch.Tensor
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    mlp: MLPWeights


@weight_container(('projection', 'hidden_norm', 'context_kv', 'norm', 'embedding', 'head', 'markov_embedding', 'markov_head', 'confidence_head', 'confidence_bias', 'layers'))
@dataclass(frozen=True)
class DraftWeights:
    projection: torch.Tensor
    hidden_norm: torch.Tensor
    context_kv: object
    norm: torch.Tensor
    embedding: torch.Tensor
    head: torch.Tensor
    markov_embedding: torch.Tensor
    markov_head: torch.Tensor
    confidence_head: torch.Tensor
    confidence_bias: torch.Tensor
    layers: tuple[DraftLayerWeights, ...]

    @classmethod
    def load(cls, manifest, device, *, shard, target_embedding, target_head, config=None,
             progress=None, target_config=None):
        path = _draft_directory(getattr(manifest, "snapshot", manifest))
        manifest = inspect_indexed_checkpoint(path)
        d = config if isinstance(config, DraftConfig) else config.draft if config is not None else DraftConfig.load(path, target_config)
        d.validate_shard(shard)
        hidden, dim = d.hidden, d.head_dim
        qr = tuple(x * dim for x in shard.partition(d.heads))
        kr = tuple(x * dim for x in shard.partition(d.kv_heads))
        intermediate = shard.partition(d.text["dspark_ffn_hidden_size"], alignment=32)
        with _DraftLoader(manifest, device, prefixes=(PREFIX + ".",), progress=progress,
                          progress_label="Load draft weights") as loader:
            loader.config, loader.shard = d, shard
            projection = loader.load_linear(PREFIX + ".fc", rows=shard.partition(hidden, alignment=64))
            if not isinstance(projection, torch.Tensor) or projection.shape[1] != hidden * len(d.auxiliary_layers):
                raise ValueError("DSpark context combination must preserve its BF16 concatenated feature matrix")
            def check_norm(name, width):
                value = loader._sources[name]
                if value.shape != (width,) or value.dtype != torch.bfloat16:
                    raise ValueError(f"{name}: expected a {width}-element BF16 normalization parameter")

            norm_specs = [
                (PREFIX + ".hidden_norm.weight", hidden),
                (PREFIX + ".final_norm.weight", hidden),
            ]
            for index in range(d.layers):
                p = f"{PREFIX}.layers.{index}.decoder_layer"
                a = p + ".self_attn"
                norm_specs.extend((
                    (a + ".q_norm.weight", dim),
                    (a + ".k_norm.weight", dim),
                    (p + ".input_layernorm.weight", hidden),
                    (p + ".post_attention_layernorm.weight", hidden),
                ))
            for name, width in norm_specs:
                check_norm(name, width)

            markov_w1_name = PREFIX + ".markov_head.markov_w1.weight"
            markov_w2_name = PREFIX + ".markov_head.markov_w2.weight"
            conf_w_name = PREFIX + ".confidence_head.proj.weight"
            conf_b_name = PREFIX + ".confidence_head.proj.bias"
            markov_emb_src = loader._sources[markov_w1_name]
            source = loader._sources[markov_w2_name]
            conf_src = loader._sources[conf_w_name]
            bias_source = loader._sources[conf_b_name]
            if (markov_emb_src.shape != (d.text["vocab_size"], d.markov_rank)
                    or markov_emb_src.dtype != torch.bfloat16 or source.dtype != torch.bfloat16
                    or conf_src.shape != (1, hidden + d.markov_rank)
                    or conf_src.dtype not in (torch.bfloat16, torch.float32)
                    or bias_source.shape != (1,) or bias_source.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError("DSpark requires BF16 Markov weights and a biased confidence projection")

            loader._require_open()
            loaded_norms = iter(loader._queue_tensor(name) for name, _ in norm_specs)
            hidden_norm = next(loaded_norms)
            norm = next(loaded_norms)
            layer_norms = tuple(
                (next(loaded_norms), next(loaded_norms), next(loaded_norms), next(loaded_norms))
                for _ in range(d.layers)
            )
            markov_embedding = loader._queue_tensor(markov_w1_name)
            width = target_head.shape[0]
            first, last = shard.rank * width, min((shard.rank + 1) * width, d.text["vocab_size"])
            markov_head = persistent_zeros((width, d.markov_rank), dtype=torch.bfloat16, device=device)
            loader._copy(markov_head[:last - first], source[first:last])
            confidence = loader._queue_tensor(conf_w_name)
            bias = loader._queue_tensor(conf_b_name, dtype=torch.float32)
            loader._session.flush()

            layers, context_prefixes, context_ranges = [], [], []
            for index in range(d.layers):
                p = f"{PREFIX}.layers.{index}.decoder_layer"
                a = p + ".self_attn"
                qkv = loader.load_linear_group(tuple(a + "." + role + "_proj" for role in ("q", "k", "v")),
                                               row_ranges=(qr, kr, kr))
                context_prefixes.extend((a + ".k_proj", a + ".v_proj"))
                context_ranges.extend((kr, kr))
                output = loader.load_linear(a + ".o_proj", columns=qr)
                mlp = MLPWeights(loader.load_linear_group((p + ".mlp.gate_proj", p + ".mlp.up_proj"),
                                                        row_ranges=(intermediate, intermediate)),
                                 loader.load_linear(p + ".mlp.down_proj", columns=intermediate))
                q_norm, k_norm, input_norm, post_norm = layer_norms[index]
                layers.append(DraftLayerWeights(qkv, output, q_norm, k_norm, input_norm, post_norm, mlp))
            context = loader.load_linear_group(tuple(context_prefixes), row_ranges=tuple(context_ranges))
        return cls(projection, hidden_norm, context, norm, target_embedding, target_head,
                   markov_embedding, markov_head, confidence, bias, tuple(layers))


def continuation_specs(config, shard):
    d = config.draft if hasattr(config, "draft") else config
    for index in range(d.layers):
        for role in ("key", "value"):
            yield f"draft{index}.{role}", (d.window, d.kv_heads // shard.world_size, d.head_dim), FP8


def canonical_norm(weight, eps):
    with torch.device("meta"):
        norm = MiniMaxM3VLRMSNorm(weight.numel(), eps)
    norm.weight = torch.nn.Parameter(weight, requires_grad=False)
    return norm.eval()


def norm_rope(values, weight, positions, inverse, eps, output, *, fp8=False, round_normalized=False):
    x = values.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + weight.float())
    if round_normalized:
        x = x.to(torch.bfloat16).float()
    angle = positions.clamp_min(0).float()[:, None] * inverse[None]
    cos, sin = angle.cos().to(torch.bfloat16).float()[:, None], angle.sin().to(torch.bfloat16).float()[:, None]
    a, b = x[..., :32], x[..., 32:64]
    result = torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., 64:]), -1)
    if fp8:
        result = result.to(torch.bfloat16).clamp(-448, 448).to(FP8).to(torch.bfloat16)
    output.copy_(result)


class PreparedContext:
    """Write only accepted target positions into each draft layer's context ring."""

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace,
                 runtime, coordinator):
        self.metadata, self.pool = metadata, pool
        d, draft = weights.config.draft, weights.draft
        tokens, hidden = auxiliary.shape[0], weights.config.hidden
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=auxiliary.device)
        self.window, self.eps = d.window, d.text["rms_norm_eps"]
        self.local = zeros((tokens, hidden // weights.shard.world_size), torch.bfloat16)
        self.projected = zeros((tokens, hidden), torch.bfloat16)
        self.normalized = zeros((tokens, hidden), torch.bfloat16)
        self.kv = zeros((tokens, d.layers * 2 * (d.kv_heads // weights.shard.world_size) * d.head_dim), torch.bfloat16)
        self.key = zeros((tokens, d.kv_heads // weights.shard.world_size, d.head_dim), torch.bfloat16)
        self.value = zeros(self.key.shape, torch.bfloat16)
        self.slots = zeros((tokens,), torch.int64).fill_(-1)
        self.project = projection(auxiliary.flatten(1), draft.projection, self.local, session=session,
                                  name=name + ".combine", workspace=workspace)
        self.gather = PreparedChunkedAllGather(self.local, self.projected, runtime=runtime,
            coordinator=coordinator, session=session, name=name + ".combine_gather").functional(session=session)
        self.hidden_norm = canonical_norm(draft.hidden_norm, self.eps)
        self.project_kv = projection(self.normalized, draft.context_kv, self.kv, session=session,
                                     name=name + ".all_layer_kv", workspace=workspace)
        self.inverse = persistent_copy(d.rotary_frequencies(auxiliary.device))
        self.key_shape = tuple(self.key.shape)
        self.stages = tuple((layer.key_norm, PreparedPagedKVWriter(self.key, self.value,
            pool.reserved_region(f"draft{index}.key"), pool.reserved_region(f"draft{index}.value"),
            self.slots, session=session, name=f"{name}.layer{index}.write").functional()) for index, layer in enumerate(draft.layers))

    def __call__(self, auxiliary, counts, metadata):
        offset, count = metadata.positions - metadata.starts[metadata.requests], counts[metadata.requests]
        live = (metadata.positions >= 0) & (offset < count) & (offset >= (count - self.window).clamp_min(0))
        slots = torch.where(live, metadata.state_rows[metadata.requests] * self.window + metadata.positions % self.window, -1)
        projected = self.gather(self.project(auxiliary.flatten(1)))
        normalized = self.hidden_norm(projected)
        kv = self.project_kv(normalized)
        chunks = kv.view(kv.shape[0], len(self.stages), 2, *self.key_shape[1:])
        for index, (weight, writer) in enumerate(self.stages):
            key = torch.empty(self.key_shape, dtype=torch.bfloat16, device=kv.device)
            norm_rope(chunks[:, index, 0], weight, metadata.positions, self.inverse, self.eps, key,
                      round_normalized=True)
            value = chunks[:, index, 1].contiguous()
            writer(key, value, slots)

    def functional(self, *, session=None):
        self.release_outputs()
        return self

    def release_outputs(self):
        self.metadata = self.local = self.projected = self.normalized = self.kv = self.key = self.value = self.slots = None

    def scratch_tensors(self):
        return ()


@dataclass(frozen=True)
class DraftScratch:
    local_embedding: torch.Tensor
    embedding: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    partial: torch.Tensor
    output: torch.Tensor
    window_key: torch.Tensor
    window_value: torch.Tensor
    mlp: MLPScratch
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, samples, device):
        d, hidden = config.draft, config.hidden
        if samples != tokens or tokens % d.block_size:
            raise ValueError("DSpark scratch requires one sample per complete block position")
        heads, kv = d.heads // shard.world_size, d.kv_heads // shard.world_size
        def z(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)
        pages = tokens // d.block_size * (-(-(d.window + d.block_size) // 128))
        return cls(z((tokens, hidden // shard.world_size)), z((tokens, hidden)),
            z((tokens, (heads + 2 * kv) * d.head_dim)), z((tokens, heads, d.head_dim)),
            z((tokens, kv, d.head_dim)), z((tokens, kv, d.head_dim)), z((tokens, heads, d.head_dim)),
            z((tokens, hidden)), z((tokens, hidden)), z((pages, 128, kv, d.head_dim), FP8),
            z((pages, 128, kv, d.head_dim), FP8), MLPScratch.allocate(tokens, hidden,
                d.text["dspark_ffn_hidden_size"] // shard.world_size, device),
            z((tokens, hidden)), z((tokens, config.vocabulary_partition(shard)[2])), z((tokens, config.vocabulary)))

    def rows(self, tokens, samples):
        if samples != tokens or not 0 < tokens <= self.embedding.shape[0]:
            raise ValueError("DSpark requires matched draft token and sample rows")
        return type(self)(*(getattr(self, name) if name.startswith("window_") else
            self.mlp.rows(tokens) if name == "mlp" else getattr(self, name)[:tokens]
            for name in self.__dataclass_fields__))

    def scratch_tensors(self):
        return (self,)


def stage_window(history, values, shape, metadata, window):
    rows = metadata.lengths.numel()
    capacity = shape[0] * shape[1] // rows
    offsets = torch.arange(capacity, device=values.device)[None]
    prefix = metadata.starts.clamp(min=0, max=window)[:, None]
    positions = metadata.starts[:, None] - prefix + offsets
    previous = history[metadata.state_rows.clamp_min(0)[:, None], positions.remainder(window)]
    indices = (metadata.query_start_loc[:-1, None] + offsets - prefix).clamp(0, values.shape[0] - 1)
    current = values[indices]
    valid = (metadata.lengths[:, None] > 0) & (offsets < prefix + metadata.lengths[:, None])
    result = torch.where(offsets[:, :, None, None] < prefix[:, :, None, None], previous.float(), current.float())
    return torch.where(valid[:, :, None, None], result, 0).clamp(-448, 448).to(FP8).reshape(shape)


class _Attention(torch.nn.Module):
    def __init__(self, index, weights, config, shard, scratch, metadata, pool, *, block,
                 runtime, coordinator, session, name, workspace):
        super().__init__()
        self.s, self.m, self.d = scratch, metadata, config.draft
        self.weights, self.eps = weights, self.d.text["rms_norm_eps"]
        self.input = projection(scratch.embedding, weights.qkv, scratch.qkv, session=session, name=name + ".qkv", workspace=workspace)
        self.inverse = persistent_copy(self.d.rotary_frequencies(scratch.embedding.device))
        self.key_cache, self.value_cache = (pool.reserved_region(f"draft{index}.{role}") for role in ("key", "value"))
        rows, pages = metadata.lengths.numel(), -(-(self.d.window + block) // 128)
        self.key, self.value = scratch.window_key[:rows * pages], scratch.window_value[:rows * pages]
        self.pages = persistent_copy(torch.arange(rows * pages, dtype=torch.int32,
                                  device=scratch.embedding.device).view(rows, pages))
        self.query_shape, self.key_shape = tuple(scratch.query.shape), tuple(scratch.key.shape)
        self.window_shape = tuple(self.key.shape)
        self.lengths = torch.zeros_like(metadata.lengths)
        self.attention = PreparedPagedAttention(scratch.query, self.key, self.value, self.pages, self.lengths,
            metadata.query_start_loc, scratch.attended, mode="verify", width=block, window=self.d.window - 1,
            causal=False, session=session, workspace=workspace, name=name + ".attention").functional(session=session, k_cache=None, v_cache=None, cache_seqlens=None, cu_seqlens_q=None)
        self.output = projection(scratch.attended.flatten(1), weights.output, scratch.partial,
                                 session=session, name=name + ".output", workspace=workspace)
        self.reduce = PreparedAllReduce(scratch.partial, scratch.output, runtime=runtime, coordinator=coordinator,
                                       session=session, name=name + ".reduce").functional(session=session)

    def forward(self, hidden_states, *, metadata, **kwargs):
        q_width, k_width = self.query_shape[1] * self.d.head_dim, self.key_shape[1] * self.d.head_dim
        q, k, v = self.input(hidden_states).split((q_width, k_width, k_width), -1)
        query = torch.empty(self.query_shape, dtype=torch.bfloat16, device=hidden_states.device)
        key = torch.empty(self.key_shape, dtype=torch.bfloat16, device=hidden_states.device)
        norm_rope(q.view(self.query_shape), self.weights.query_norm, metadata.positions, self.inverse, self.eps, query, fp8=True)
        norm_rope(k.view(self.key_shape), self.weights.key_norm, metadata.positions, self.inverse, self.eps, key)
        value = v.view(self.key_shape).contiguous()
        window_key = stage_window(self.key_cache, key, self.window_shape, metadata, self.d.window)
        window_value = stage_window(self.value_cache, value, self.window_shape, metadata, self.d.window)
        lengths = torch.where(metadata.lengths > 0, metadata.starts.clamp(max=self.d.window).int() + metadata.lengths, 0)
        attended = self.attention(query, k_cache=window_key, v_cache=window_value,
                                  cache_seqlens=lengths, cu_seqlens_q=metadata.query_start_loc)
        return self.reduce(self.output(attended.flatten(1))), None


class _MLP(torch.nn.Module):
    def __init__(self, weights, config, scratch, *, runtime, coordinator, session, name, workspace):
        super().__init__()
        s, c = scratch.mlp, config.draft.text
        self.mlp = PreparedMLP(scratch.embedding, weights, s.gate_up, s.intermediate, s.output,
            session=session, name=name, workspace=workspace, swiglu_limit=c["swiglu_limit"],
            swiglu_alpha=c["swiglu_alpha"], swiglu_beta=c.get("swiglu_beta", 1.), round_silu=False,
            activation_mode="auto").functional(session=session)
        self.reduce = PreparedAllReduce(s.output, scratch.output, runtime=runtime, coordinator=coordinator,
                                       session=session, name=name + ".reduce").functional(session=session)

    def forward(self, hidden_states):
        return self.reduce(self.mlp(hidden_states))


class RoundCombinedLogitsSelector:
    """Position-invariant selector that rounds combined draft + Markov logits to BF16."""

    def apply(self, logits, predecessor, position, selector_features=None):
        del predecessor, position, selector_features
        return logits.to(torch.bfloat16).to(logits.dtype)


round_combined_logits = RoundCombinedLogitsSelector()


class PreparedDraft:
    logit_pre_sliced = False
    selector_pre_sliced = False
    head_hidden_pre_sliced = False

    def __init__(self, weights, scratch, metadata, pool, *, block, runtime, vocabulary_runtime,
                 embedding_runtime, coordinator, session, name, workspace,
                 logit_slice=None, backbone=None):
        self.weights, self.scratch, self.metadata = weights, scratch, metadata
        d, draft = weights.config.draft, weights.draft
        if block != d.block_size:
            raise ValueError("MiniMax M3 DSpark requires all seven query positions")
        self.block = block
        self.device = scratch.hidden.device
        self._pool_id = id(pool)
        self._session_id = id(session)
        self.head_hidden_shape = tuple(scratch.hidden.shape)
        if backbone is not None:
            if (not isinstance(backbone, PreparedDraft)
                    or getattr(backbone, "head_hidden_shape", None) != self.head_hidden_shape
                    or getattr(backbone, "weights", None) is not weights
                    or getattr(backbone, "block", None) != block
                    or getattr(backbone, "device", None) != self.device
                    or getattr(backbone, "_pool_id", None) != self._pool_id
                    or getattr(backbone, "_session_id", None) != self._session_id):
                raise ValueError("draft backbone geometry must match caller scratch, weights, pool, and session")
            self.embedding = backbone.embedding
            self.layers = backbone.layers
            self.norm = backbone.norm
        else:
            self.embedding = PreparedShardedEmbedding(draft.embedding, metadata.token_ids, scratch.local_embedding,
                scratch.embedding, runtime=embedding_runtime, coordinator=coordinator, session=session,
                name=name + ".embedding", num_rows=metadata.live_counts[:1]).functional(session=session, dynamic_inputs=True)
            layers = []
            for index, layer_weights in enumerate(draft.layers):
                layer = MiniMaxM3VLDecoderLayer.__new__(MiniMaxM3VLDecoderLayer)
                torch.nn.Module.__init__(layer)
                layer.self_attn = _Attention(index, layer_weights, weights.config, weights.shard, scratch,
                    metadata, pool, block=block, runtime=runtime, coordinator=coordinator, session=session,
                    name=f"{name}.layer{index}.attention", workspace=workspace)
                layer.mlp = _MLP(layer_weights.mlp, weights.config, scratch, runtime=runtime, coordinator=coordinator,
                    session=session, name=f"{name}.layer{index}.mlp", workspace=workspace)
                layer.input_layernorm = canonical_norm(layer_weights.input_norm, d.text["rms_norm_eps"])
                layer.post_attention_layernorm = canonical_norm(layer_weights.post_attention_norm, d.text["rms_norm_eps"])
                layers.append(layer.eval())
            self.layers = tuple(layers)
            self.norm = canonical_norm(draft.norm, d.text["rms_norm_eps"])
        if logit_slice is not None:
            rows = metadata.starts.numel()
            if (rows <= 0 or metadata.positions.numel() != rows * block
                    or metadata.sample_indices.numel() != rows * block
                    or scratch.hidden.shape[0] != rows * block):
                raise ValueError(
                    "draft logit_slice requires metadata positions, sample_indices, and scratch rows matching batch * block"
                )
            if (not isinstance(logit_slice, tuple) or len(logit_slice) != 2
                    or type(logit_slice[0]) is not int or type(logit_slice[1]) is not int):
                raise ValueError("draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not (0 <= start < stop <= block):
                raise ValueError(f"draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {block}")
            head_rows = rows * (stop - start)
            self.logit_slice = (start, stop)
            self.logit_pre_sliced = True
            self.selector_pre_sliced = True
            self.head_hidden_pre_sliced = True
            head_in = scratch.hidden[:head_rows]
            head_local = scratch.local_logits[:head_rows]
            head_out = scratch.logits[:head_rows]
        else:
            self.logit_slice = None
            self.logit_pre_sliced = False
            self.selector_pre_sliced = False
            self.head_hidden_pre_sliced = False
            head_in = scratch.hidden
            head_local = scratch.local_logits
            head_out = scratch.logits
        self.head_hidden = head_in
        self.logit_shape, self.logit_dtype = tuple(head_out.shape), head_out.dtype
        self.local_logit_shape, self.local_logit_dtype = tuple(head_local.shape), head_local.dtype
        self.selector = round_combined_logits
        self.head = PreparedVocabularyProjection(head_in, draft.head, head_local, head_out,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head", workspace=workspace).functional(session=session)
        register_finalizer(session, self.release_outputs)

    def __call__(self, metadata):
        hidden = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        for layer in self.layers:
            hidden = layer(hidden, metadata=metadata)
        batch = metadata.starts.numel()
        indices = metadata.sample_indices
        if self.logit_slice is not None:
            start, stop = self.logit_slice
            indices = indices.view(batch, self.block)[:, start:stop].reshape(-1)
        sampled = hidden[indices]
        normalized = self.norm(sampled)
        features = {"head_hidden": normalized.view(batch, -1, normalized.shape[-1])}
        return self.head(normalized), None, features

    def release_outputs(self):
        self.scratch = self.metadata = self.head_hidden = None
        for layer in self.layers:
            layer.self_attn.s = layer.self_attn.m = layer.self_attn.key = layer.self_attn.value = layer.self_attn.lengths = None


class PreparedMarkov:
    """BF16 Markov projections and the reference's BF16 vocabulary bias."""

    def __init__(self, weights, tokens, *, runtime, coordinator, session, name):
        rows, d = tokens.numel(), weights.config.draft
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=tokens.device)
        self.vocabulary = weights.config.vocabulary
        self.embedding = zeros((rows, d.markov_rank), torch.bfloat16)
        self.local = zeros((rows, weights.draft.markov_head.shape[0]), torch.bfloat16)
        padded = self.local.shape[1] * weights.shard.world_size
        self.gathered = zeros((rows, padded), torch.bfloat16)
        self.logits = zeros((rows, weights.config.vocabulary), torch.bfloat16)
        self.embed = PreparedEmbedding(weights.draft.markov_embedding, tokens, self.embedding,
                                      session=session, name=name + ".embed").functional(session=session, dynamic_inputs=True)
        self.projection = UnquantizedProjection(self.embedding, weights.draft.markov_head, self.local,
                                                session=session, name=name + ".head").functional(session=session)
        self.gather = PreparedAllGather(self.local, self.gathered,
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".gather").functional(session=session)

    def __call__(self, tokens):
        return self.gather(self.projection(self.embed(token_ids=tokens)))[:, :self.vocabulary].contiguous()

    def release_outputs(self):
        self.embedding = self.local = self.gathered = self.logits = None
