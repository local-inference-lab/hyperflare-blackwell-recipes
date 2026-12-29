# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiMo attention consumes packed request metadata from each forward invocation."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mimo_v2.attention import PreparedAttention
from hyperflare_recipes.recipes.mimo_v2.config import ModelConfig
from hyperflare_recipes.components.paged_batch import Metadata


def config():
    """A two-layer Flash geometry: one global-attention layer, one sliding-window layer."""
    return ModelConfig.from_dict({
        "model_type": "mimo_v2", "architectures": ["MiMoV2ForCausalLM"],
        "attention_projection_layout": "fused_qkv", "attention_bias": False,
        "hidden_size": 128, "hidden_act": "silu", "num_hidden_layers": 2,
        "hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 1],
        "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 192,
        "v_head_dim": 128, "swa_num_attention_heads": 64, "swa_num_key_value_heads": 8,
        "swa_head_dim": 192, "swa_v_head_dim": 128, "partial_rotary_factor": .334,
        "rope_theta": 10000000, "swa_rope_theta": 10000, "sliding_window_size": 128,
        "add_swa_attention_sink_bias": True, "n_shared_experts": None,
        "scoring_func": "sigmoid", "topk_method": "noaux_tc", "n_group": 1, "topk_group": 1,
        "quantization_config": {"quant_method": "fp8", "store_dtype": "mxfp4",
            "weight_block_size": [128, 128], "mxfp4_block_size": 32,
            "activation_scheme": "dynamic", "fmt": "e4m3",
            "ignored_layers": ["model.layers.0.self_attn.o_proj"]},
    }, checkpoint_ranks=4)


class RecordingKernel:
    """Stand-in for the prepared paged attention that records its invocation operands."""

    def __init__(self, *arguments, **options):
        self.arguments, self.options = arguments, options

    def functional(self, *, session, **operands):
        self.unbound = operands
        return self

    def __call__(self, q, **operands):
        self.invocations = (*getattr(self, "invocations", ()), operands)
        # The prepared kernel's output: [tokens, local heads, value_dim], read
        # from the kernel-output declaration example rather than the query's
        # key width.
        heads, head_dim = self.arguments[0].shape[1], self.arguments[6].shape[2]
        return torch.zeros((q.shape[0], heads, head_dim))


class RecordingWriter:
    def __init__(self, key, value, key_cache, value_cache, slots, *, session, name):
        self.slots = slots

    def functional(self):
        return self

    def __call__(self, key, value, slots):
        self.invocations = getattr(self, "invocations", 0) + 1
        self.last = (key, value, slots)


class FakeProjection:
    """A fixed-width projection whose rows are its recorded output shape."""

    def __init__(self, width):
        self.width = width

    def __call__(self, hidden):
        return torch.zeros((hidden.shape[0], self.width))


class FakeReduction:
    def __init__(self, source, output):
        self.output = output

    def __call__(self, value):
        return self.output


def metadata(tokens=8, rows=2, blocks=4, max_query_tokens=8):
    return Metadata.allocate(tokens, rows, blocks, "cpu", max_query_tokens=max_query_tokens)


class FakePool:
    def __init__(self, layer_shapes):
        self.cache_views = {layer: {kind: torch.zeros(shape, dtype=torch.float8_e4m3fn)
                                    for kind, shape in shapes.items()} for layer, shapes in layer_shapes.items()}
        self.memory_capacity = torch.tensor((8, 16), dtype=torch.int64)

    def cache(self, layer, kind):
        return self.cache_views[layer][kind]


@pytest.fixture()
def attention(monkeypatch):
    """A prepared global-attention layer over faked b12x operators."""
    import hyperflare_recipes.recipes.mimo_v2.attention as module

    from hyperflare_recipes.recipes.mimo_v2.attention import AttentionScratch

    monkeypatch.setattr(module, "BlockFP8Projection",
        lambda source, weight, *, session, name: FakeProjection(weight.shape[0]))
    monkeypatch.setattr(module, "UnquantizedProjection",
        lambda source, weight, output, *, session, name: FakeProjection(output.shape[-1]))
    monkeypatch.setattr(module, "PreparedAllReduce",
        lambda source, output, *, runtime, coordinator, session, name: FakeReduction(source, output))
    monkeypatch.setattr(module, "PreparedPagedAttention", RecordingKernel)
    monkeypatch.setattr(module, "PreparedPagedKVWriter", RecordingWriter)

    c = config()
    shard = TensorParallelShard(0, 2)
    scratch = AttentionScratch.allocate(c, shard, 8, "cpu", requests=2)
    pool = FakePool({0: {"key": (2, 128, 2, 192), "value": (2, 128, 2, 128)}})
    weights = SimpleNamespace(qkv=torch.zeros((3712, 128)), output=torch.zeros((128, 128)), sink=None)
    # The projection covers every fused-QKV chunk's padded rows on this rank.
    padded = sum(chunk.padded_rows for chunk in c.qkv_chunks(0, shard))
    monkeypatch.setattr(module, "BlockFP8Projection",
        lambda source, weight, *, session, name: FakeProjection(padded))
    layer = PreparedAttention(0, weights, c, shard, torch.zeros((8, 128)), scratch, metadata(), pool,
        mode="decode", runtime=SimpleNamespace(), coordinator=None, session=None,
        name="test", workspace=None, reduce_output=True)
    return layer


def test_forward_supplies_per_call_page_table_and_offsets(attention):
    """The kernel receives each invocation's page table and packed query offsets."""
    first, second = metadata(), metadata()
    first.page_table.copy_(torch.arange(8).reshape(2, 4))
    first.query_start_loc.copy_(torch.tensor((0, 5, 8), dtype=torch.int32))
    second.page_table.copy_(torch.arange(8, 16).reshape(2, 4))
    second.query_start_loc.copy_(torch.tensor((0, 3, 8), dtype=torch.int32))
    hidden = torch.zeros((8, 128))
    attention.forward(hidden, first)
    attention.forward(hidden, second)
    kernel = attention.attention
    assert kernel.unbound == {"cache_seqlens": None, "page_table": None, "cu_seqlens_q": None}
    assert kernel.invocations[0]["page_table"].data_ptr() == first.page_table.data_ptr()
    assert kernel.invocations[0]["cu_seqlens_q"].data_ptr() == first.query_start_loc.data_ptr()
    assert kernel.invocations[1]["page_table"].data_ptr() == second.page_table.data_ptr()
    assert kernel.invocations[1]["cu_seqlens_q"].data_ptr() == second.query_start_loc.data_ptr()


def test_forward_rewrites_slots_and_lengths_from_the_call_metadata(attention):
    """Cache-write slots and sequence lengths follow each invocation's positions and spans."""
    m = metadata()
    m.positions.copy_(torch.tensor((0, 1, 2, 3, 4, 5, 6, 7)))
    m.token_page_table.copy_(torch.arange(32).reshape(8, 4) % 16)
    # One live position sits on an absent page: its slot stays absent rather
    # than deriving a negative page address.
    m.token_page_table[2, 0] = -1
    m.starts.copy_(torch.tensor((0, 6)))
    m.lengths.copy_(torch.tensor((6, 2)))
    hidden = torch.zeros((8, 128))
    attention.forward(hidden, m)
    # Live tokens map to their token page and page offset; absent positions and
    # absent pages keep absent slots.
    rows = torch.arange(m.positions.numel())
    columns = (m.positions.clamp_min(0) // 128).clamp(max=m.token_page_table.shape[1] - 1)
    pages = m.token_page_table[rows, columns]
    expected = torch.where((m.positions >= 0) & (pages >= 0),
        pages.long() * 128 + m.positions.remainder(128), -1)
    slots, lengths = attention.writer.last[2], attention.attention.invocations[0]["cache_seqlens"]
    assert torch.equal(slots, expected)
    assert slots[2].item() == -1
    assert torch.equal(lengths, (m.starts + m.lengths).int())


def test_commit_computes_slots_from_per_call_metadata(monkeypatch):
    """Verification commits accept their invocation's metadata, not construction state."""
    import hyperflare_recipes.recipes.mimo_v2.attention as module

    from hyperflare_recipes.recipes.mimo_v2.attention import AttentionScratch

    c = config()
    shard = TensorParallelShard(0, 2)
    scratch = AttentionScratch.allocate(c, shard, 8, "cpu", requests=2)
    pool = FakePool({0: {"key": (2, 128, 2, 192), "value": (2, 128, 2, 128)},
                     1: {"key": (2, 128, 8, 192), "value": (2, 128, 8, 128)}})
    weights = SimpleNamespace(qkv=torch.zeros((3712, 128)), output=torch.zeros((128, 128)), sink=None)
    padded = sum(chunk.padded_rows for chunk in c.qkv_chunks(0, shard))
    monkeypatch.setattr(module, "BlockFP8Projection",
        lambda source, weight, *, session, name: FakeProjection(padded))
    monkeypatch.setattr(module, "UnquantizedProjection",
        lambda source, weight, output, *, session, name: FakeProjection(output.shape[-1]))
    monkeypatch.setattr(module, "PreparedAllReduce",
        lambda source, output, *, runtime, coordinator, session, name: FakeReduction(source, output))
    monkeypatch.setattr(module, "PreparedPagedAttention", RecordingKernel)
    monkeypatch.setattr(module, "PreparedPagedKVWriter", RecordingWriter)
    # The sliding-window geometry drives the commit slot math.
    layer = PreparedAttention(1, weights, c, shard, torch.zeros((8, 128)), scratch, metadata(max_query_tokens=4),
        pool, mode="verify", runtime=SimpleNamespace(), coordinator=None, session=None,
        name="test", workspace=None, reduce_output=True)
    m = metadata(max_query_tokens=4)
    m.positions.copy_(torch.tensor((10, 11, 12, 13, 14, 15, -1, -1)))
    m.starts.copy_(torch.tensor((8, 12)))
    m.lengths.copy_(torch.tensor((4, 2)))
    m.state_rows.copy_(torch.tensor((1, 2)))
    m.requests.copy_(torch.tensor((0, 1, 1, 1, 1, 1, 0, 0)))
    counts = torch.tensor((2, 4))
    # Verification records the forward's projected bfloat16 rows; the commit
    # writer's priming ran against bfloat16 declaration examples.
    record_key = torch.zeros((8, layer.kv_heads, layer.geometry.key_dim))
    record_value = torch.zeros((8, layer.kv_heads, layer.geometry.value_dim))
    layer.commit(counts, (record_key, record_value), m)
    # A committed position is inside its request's accepted count and maps to the
    # circular row's window slot; everything else stays absent.
    offset = m.positions - m.starts[m.requests]
    window = c.attention(1).window
    expected = torch.where((m.positions >= 0) & (offset < counts[m.requests]),
        m.state_rows[m.requests] * window + m.positions.remainder(window), -1)
    assert torch.equal(layer.commit_writer.last[2], expected)
    assert layer.commit_writer.invocations == 1
