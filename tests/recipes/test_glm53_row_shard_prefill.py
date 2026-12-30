# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for GLM prefill row ownership, 2-microbatch pipelining, and row-shard MLA."""

from types import SimpleNamespace

import pytest
import torch
from b12x.comm import pcie

from hyperflare_recipes.components.mhc import MHCScratch
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.recurrent import DeltaMetadata
from hyperflare_recipes.recipes.glm53 import dcp, recipe, stack


class DmaRuntime:
    def __init__(self, *, scatter=True, gather=True, surfaces=True):
        self.world_size = 4
        self.max_bytes = 64 << 20
        if surfaces:
            self.should_reduce_scatter = lambda source: scatter
            self.should_all_gather = lambda source: gather


class FakeArena:
    def __init__(self, overlap=True):
        self.overlap = overlap


def _branch(full):
    return SimpleNamespace(
        output=torch.empty_like(full),
        index=SimpleNamespace(page_table=torch.empty(1, 1)),
        rows=lambda n: SimpleNamespace(output=full[:n]),
    )


def prepare(monkeypatch, tokens, runtime, *, enabled=True, mode="prefill", rank=0, world=4,
            feedback=None, scoring=None, vision=None, workspace=None, row_shard_attention=False):
    monkeypatch.setattr(pcie, "DmaAllReduce", DmaRuntime)
    if workspace is not None:
        monkeypatch.setattr(stack, "ScratchArena", FakeArena)
    full = torch.empty((tokens, 4096), dtype=torch.bfloat16)
    hc = MHCScratch.allocate(tokens, 4096, "cpu")
    branch = _branch(full)
    scratch = stack.DecoderScratch(embedding=full, residual=torch.empty_like(hc.residual),
        selected_residual=hc.residual[:1], hidden=full[:1], local_logits=None, logits=None,
        attention_hc=hc, mlp_hc=MHCScratch.allocate(tokens, 4096, "cpu"), kda=branch, mla=branch,
        dense=branch, moe=branch, attention_output=torch.empty_like(full), mlp_output=torch.empty_like(full))
    module = SimpleNamespace(block_type="linear_attention")
    language = SimpleNamespace(layers=[module] * 45, embed_tokens=SimpleNamespace(weight=None),
        hc_head=lambda value: value[:, :, 0], norm=SimpleNamespace(weight=None, variance_epsilon=1e-6))
    weights = SimpleNamespace(tree=SimpleNamespace(model=SimpleNamespace(language_model=language)),
        layers=[SimpleNamespace(attention=None, mlp=None, residual=None)] * 45, head=None,
        shard=TensorParallelShard(rank, world), replicated_attention=None)
    recurrent = DeltaMetadata.allocate(1, torch.device("cpu"))
    recurrent.num_seqs.fill_(1)
    recurrent.num_tokens.fill_(tokens)
    recurrent.query_start_loc[1] = tokens
    metadata = SimpleNamespace(token_ids=torch.arange(tokens), sample_indices=torch.zeros(1, dtype=torch.int64),
        recurrent=recurrent, indexed=None)
    monkeypatch.setattr(stack, "PreparedEmbedding", lambda *a, **kw:
        lambda *, token_ids, num_rows: token_ids[:, None].clone())
    monkeypatch.setattr(stack, "PreparedVocabularyProjection", lambda *a, **kw: lambda hidden: hidden)

    class Layer:
        def __init__(self, module, attn, mlp, weights, source, output, scratch, *args,
                     gathered_input, carry, pipelined=False, **kw):
            self.module, self.gathered_input, self.pipelined = module, gathered_input, pipelined
            if pipelined:
                half = tokens // 2
                rows = half // world
                assert source.shape == ((rows, 4, 4096) if carry is None else (rows, 4096))
                assert output.shape == (rows, 4, 4096)
                assert gathered_input.shape == (half, 4096)
                assert scratch.attention.output.shape == scratch.mlp.output.shape == (half, 4096)
            else:
                rows = tokens if gathered_input is None else tokens // world
                assert source.shape == ((rows, 4, 4096) if carry is None else (rows, 4096))
                assert output.shape == (rows, 4, 4096)
                for local in (scratch.attention_hc, scratch.mlp_hc):
                    assert local.normalized.shape == (rows, 4096)
                    if gathered_input is not None:
                        assert gathered_input.shape == (tokens, 4096)
                        assert gathered_input.untyped_storage().data_ptr() != local.normalized.untyped_storage().data_ptr()
                assert scratch.attention.output.shape == scratch.mlp.output.shape == (tokens, 4096)

        def __call__(self, value, metadata, carry, **kwargs):
            return value, carry

        def forward_pipelined(self, incoming, metadata, **kwargs):
            return incoming, None

    monkeypatch.setattr(stack, "PreparedGlmLayer", Layer)
    return stack.PreparedDecoder(weights, scratch, SimpleNamespace(layers=[None] * 45), metadata,
        mode=mode, runtime=runtime, vocabulary_runtime=None, coordinator=None, session=None,
        workspace=workspace, name="text", row_shard_prefill=enabled,
        row_shard_attention=row_shard_attention, feedback=feedback, scoring=scoring, vision=vision)


@pytest.mark.parametrize("tokens,runtime,options", [
    (1024, DmaRuntime(), {"enabled": False}), (1024, object(), {}), (1024, DmaRuntime(surfaces=False), {}),
    (512, DmaRuntime(), {}), (1025, DmaRuntime(), {}), (1, DmaRuntime(), {}), (1028, DmaRuntime(), {}),
    (1024, DmaRuntime(), {"scoring": SimpleNamespace(prepare=lambda *a, **kw: None)}),
    (1024, DmaRuntime(scatter=False), {}), (1024, DmaRuntime(gather=False), {}),
    (1024, DmaRuntime(), {"mode": "decode"}), (1024, DmaRuntime(), {"world": 3}),
])
def test_ineligible_decoder_keeps_full_rows(monkeypatch, tokens, runtime, options):
    decoder = prepare(monkeypatch, tokens, runtime, **options)
    assert decoder.shard_rows is decoder.final_gather is None
    assert not decoder.pipelined
    assert all(layer.gathered_input is None for layer in decoder.layers)


@pytest.mark.parametrize("output", ["sample", "feedback"])
def test_global_sample_after_local_head_and_norm(monkeypatch, output):
    tokens, length = 1024, 773
    rows = tokens // 4
    labels = torch.arange(tokens)[:, None]
    labels[length:] = 0
    expected = labels * 2
    expected[length - 1] += 2
    peers = expected.split(rows)

    def inject(metadata, embedded):
        assert embedded.shape == (tokens, 1)
        embedded[length - 1] += 1

    vision = SimpleNamespace(inject=inject)

    def norm(source, weight, target, eps, **kwargs):
        assert source.shape == (rows, 1)
        target.copy_(source * 2)

    class Gather(stack.PreparedGatherShards):
        def __init__(self, source, destination, *, runtime, name, **kwargs):
            assert name == "text.final_gather"
            assert source.shape == (rows, 4096) and destination.shape == (tokens, 4096)
            self.rank = runtime.rank

        def __call__(self, local, dependencies=()):
            assert torch.equal(local, peers[self.rank])
            return torch.cat((*peers[:self.rank], local, *peers[self.rank + 1:]))

    monkeypatch.setattr(stack, "rms_norm", norm)
    monkeypatch.setattr(stack, "PreparedGatherShards", Gather)
    for rank in range(4):
        runtime = DmaRuntime()
        runtime.rank = rank
        decoder = prepare(monkeypatch, tokens, runtime, rank=rank,
            feedback=True if output == "feedback" else None, vision=vision)
        assert not decoder.pipelined
        assert torch.equal(decoder.shard_rows, torch.arange(rank * rows, (rank + 1) * rows))
        metadata = decoder.metadata
        metadata.token_ids.copy_(labels[:, 0])
        metadata.recurrent.num_tokens.fill_(length)
        metadata.sample_indices.fill_(length - 1)
        hidden, logits, auxiliary, _ = decoder(metadata)
        assert torch.equal(hidden, expected[length - 1:length]) and torch.equal(logits, hidden)
        if output == "sample":
            assert auxiliary is None
        else:
            assert torch.equal(auxiliary, expected)


@pytest.mark.parametrize("tokens,workspace,expected_pipelined", [
    (1024, FakeArena(overlap=True), False),
    (2048, FakeArena(overlap=False), False),
    (2048, None, False),
    (2048, FakeArena(overlap=True), True),
    (4096, FakeArena(overlap=True), True),
    (8192, FakeArena(overlap=True), True),
])
def test_pipelined_eligibility(monkeypatch, tokens, workspace, expected_pipelined):
    class DummyGather(stack.PreparedGatherShards):
        def __init__(self, *a, **kw):
            self.name = kw.get("name")

    monkeypatch.setattr(stack, "PreparedGatherShards", DummyGather)
    decoder = prepare(monkeypatch, tokens, DmaRuntime(), workspace=workspace)
    assert decoder.pipelined is expected_pipelined
    if expected_pipelined:
        assert decoder.half_tokens == tokens // 2
        assert decoder.final_gather_a is not None and decoder.final_gather_b is not None
        assert all(layer.pipelined for layer in decoder.layers)


@pytest.mark.parametrize("output", ["sample", "feedback"])
def test_pipelined_global_sample_reconstruction(monkeypatch, output):
    tokens, length = 2048, 1773
    half = tokens // 2
    rows = half // 4
    labels = torch.arange(tokens)[:, None]
    labels[length:] = 0
    expected = labels * 2
    expected[length - 1] += 2
    peers_a = expected[:half].split(rows)
    peers_b = expected[half:].split(rows)

    def inject(metadata, embedded):
        assert embedded.shape == (tokens, 1)
        embedded[length - 1] += 1

    vision = SimpleNamespace(inject=inject)

    def norm(source, weight, target, eps, **kwargs):
        assert source.shape == (rows, 1)
        target.copy_(source * 2)

    class Gather(stack.PreparedGatherShards):
        def __init__(self, source, destination, *, runtime, name, **kwargs):
            assert name in ("text.final_gather.0", "text.final_gather.1")
            assert source.shape == (rows, 4096) and destination.shape == (half, 4096)
            self.rank = runtime.rank
            self.peers = peers_a if name.endswith(".0") else peers_b

        def __call__(self, local, dependencies=()):
            assert torch.equal(local, self.peers[self.rank])
            return torch.cat((*self.peers[:self.rank], local, *self.peers[self.rank + 1:]))

    monkeypatch.setattr(stack, "rms_norm", norm)
    monkeypatch.setattr(stack, "PreparedGatherShards", Gather)
    for rank in range(4):
        runtime = DmaRuntime()
        runtime.rank = rank
        decoder = prepare(monkeypatch, tokens, runtime, rank=rank, workspace=FakeArena(overlap=True),
            feedback=True if output == "feedback" else None, vision=vision)
        assert decoder.pipelined
        assert torch.equal(decoder.shard_rows_a, torch.arange(rank * rows, (rank + 1) * rows))
        assert torch.equal(decoder.shard_rows_b, torch.arange(half + rank * rows, half + (rank + 1) * rows))
        metadata = decoder.metadata
        metadata.token_ids.copy_(labels[:, 0])
        metadata.recurrent.num_tokens.fill_(length)
        metadata.sample_indices.fill_(length - 1)
        hidden, logits, auxiliary, _ = decoder(metadata)
        assert torch.equal(hidden, expected[length - 1:length]) and torch.equal(logits, hidden)
        if output == "sample":
            assert auxiliary is None
        else:
            assert torch.equal(auxiliary, expected)


@pytest.mark.parametrize("live,fresh,ckpt,exp_a,exp_b", [
    (8192, True, 0, (1, 4096, True, 0, 7, 7, 0, 0), (1, 4096, False, 7, 7, 7, 0, 0)),
    (8192, False, 2048, (1, 4096, False, 7, 7, 7, 2048, 9), (1, 4096, False, 7, 7, 7, 0, 0)),
    (8192, False, 4096, (1, 4096, False, 7, 7, 7, 4096, 9), (1, 4096, False, 7, 7, 7, 0, 0)),
    (8192, False, 6144, (1, 4096, False, 7, 7, 7, 0, 0), (1, 4096, False, 7, 7, 7, 2048, 9)),
    (3000, True, 1024, (1, 3000, True, 0, 7, 7, 1024, 9), (0, 0, False, 0, 0, -1, 0, 0)),
    (5000, False, 4500, (1, 4096, False, 7, 7, 7, 0, 0), (1, 904, False, 7, 7, 7, 404, 9)),
    (0, False, 0, (0, 0, False, 7, 7, -1, 0, 0), (0, 0, False, 0, 0, -1, 0, 0)),
])
def test_split_recurrent_metadata(live, fresh, ckpt, exp_a, exp_b):
    m = DeltaMetadata.allocate(1, torch.device("cpu"))
    m.num_seqs.fill_(1 if live > 0 else 0)
    m.num_tokens.fill_(live)
    m.query_start_loc[1] = live
    m.convolution_slots.fill_(7)
    m.fresh.fill_(fresh)
    m.initial_state_indices.fill_(0 if fresh else 7)
    m.final_state_indices.fill_(7)
    m.checkpoint_offsets.fill_(ckpt)
    m.checkpoint_state_indices.fill_(9 if ckpt else 0)
    a, b = stack._split_recurrent_metadata(m, 4096)
    for half_meta, (seqs, toks, fr, init_s, fin_s, conv_s, c_off, c_slot) in ((a, exp_a), (b, exp_b)):
        assert half_meta.num_seqs.item() == seqs
        assert half_meta.num_tokens.item() == toks
        assert half_meta.query_start_loc.tolist() == [0, toks]
        assert bool(half_meta.fresh.item()) is fr
        assert half_meta.initial_state_indices.item() == init_s
        assert half_meta.final_state_indices.item() == fin_s
        assert half_meta.convolution_slots.item() == conv_s
        assert half_meta.checkpoint_offsets.item() == c_off
        assert half_meta.checkpoint_state_indices.item() == c_slot


def test_zero_replicated_attention_and_pool_gather_counts():
    assert not hasattr(recipe, "replicated_attention_bytes")
    assert stack.ROW_SHARD_ATTENTION_MIN_TOKENS == 4096
    assert stack.ROW_SHARD_ATTENTION_MIN_TOKENS_ROCE_BF16 == 8192
    assert stack.ROW_SHARD_ATTENTION_MIN_TOKENS_PCIE == 12288
    for end_val in (0, 1, 3, 4, 7, 16, 17, 1023, 131072):
        counts = dcp.pool_gather_counts(torch.tensor([end_val], dtype=torch.int64), 4, 8192)
        assert counts.shape == (4,) and counts.dtype == torch.int64
        assert (counts % 16 == 0).all()
        assert (counts <= 8192 * 132).all()
        total_pools = end_val // 4
        for r in range(4):
            owned = total_pools // 4 + min(max(total_pools % 4 - r, 0), 1)
            assert counts[r].item() >= owned * 132


def test_contiguous_shard_reconstruction_and_deinterleave():
    tokens = 2048
    world = 4
    rows = tokens // (2 * world)
    expected = torch.arange(tokens, dtype=torch.int64)[:, None].expand(-1, 4)
    a_parts = [expected[r * 2 * rows : r * 2 * rows + rows] for r in range(world)]
    b_parts = [expected[r * 2 * rows + rows : (r + 1) * 2 * rows] for r in range(world)]
    norm_a = torch.cat(a_parts, dim=0)
    norm_b = torch.cat(b_parts, dim=0)
    reconstructed = torch.stack(
        (norm_a.view(world, rows, -1), norm_b.view(world, rows, -1)), dim=1
    ).reshape(tokens, -1)
    assert torch.equal(reconstructed, expected)





def test_quarter_mlp_prefill_threshold():
    assert stack.QUARTER_MLP_PREFILL_TOKENS == 10240
    assert stack.QUARTER_MLP_ROCE_MAX_HALF_TOKENS == 8192
    for tok in (10240, 12288, 14336, 16384):
        assert tok >= stack.QUARTER_MLP_PREFILL_TOKENS
        assert tok % (4 * 128 * 4) == 0
    for tok in (2048, 4096, 6144, 8192):
        assert tok < stack.QUARTER_MLP_PREFILL_TOKENS


def test_glm53_parameters_gate_row_shard_prefill_and_attention():
    from dataclasses import replace

    from hyperflare_recipes.recipes.glm53.bootstrap import PreparationConfig
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from ignition.planning import Gpu

    sm120 = tuple(
        Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 90 << 30, (12, 0))
        for i in range(4)
    )
    assert recipe.RECIPE.parameters.row_shard_prefill_world_sizes == (2, 4)
    assert PreparationConfig().row_shard_prefill is False
    assert PreparationConfig().row_shard_attention is False

    enabled = replace(recipe.RECIPE.parameters, row_shard_prefill=True, row_shard_attention=True)
    cfg = PreparationConfig(parameters=enabled, devices=(0, 1, 2, 3))
    assert cfg.row_shard_prefill is True and cfg.row_shard_attention is True

    ctx_tp4 = ParameterContext(recipe=recipe.RECIPE, checkpoint=recipe.RECIPE.checkpoints[1], gpus=sm120, world_size=4)
    enabled.validate(ctx_tp4)
    assert enabled.filter_world_sizes((1, 2, 4), ctx_tp4) == (2, 4)

    ctx_tp2 = ParameterContext(recipe=recipe.RECIPE, checkpoint=recipe.RECIPE.checkpoints[1], gpus=sm120[:2], world_size=2)
    enabled.validate(ctx_tp2)
    for ctx in (ctx_tp2, ctx_tp4):
        assert recipe.RECIPE.weights_bytes(ctx.checkpoint, ctx.world_size, enabled) == recipe.RECIPE.weights_bytes(
            ctx.checkpoint, ctx.world_size,
        )

    ctx_tp1 = ParameterContext(recipe=recipe.RECIPE, checkpoint=recipe.RECIPE.checkpoints[1], gpus=sm120[:1], world_size=1)
    with pytest.raises(UsageError, match="requires tensor parallelism"):
        enabled.validate(ctx_tp1)

    attn_only = replace(recipe.RECIPE.parameters, row_shard_prefill=False, row_shard_attention=True)
    with pytest.raises(UsageError, match="--row-shard-attention requires --row-shard-prefill"):
        attn_only.validate(ctx_tp4)
    with pytest.raises(ValueError, match="row_shard_attention requires row_shard_prefill"):
        PreparationConfig(parameters=attn_only, devices=(0, 1, 2, 3))


def test_roce_serial_row_shard_eligibility_and_reconstruction(monkeypatch):
    class FakeRoceRuntime:
        def __init__(self, *, pipe_bytes=64 << 20):
            self.world_size = 4
            self.pipe_bytes = pipe_bytes
            self.rank = 0
            self.should_reduce_scatter = lambda source: True
            self.should_gather_shards = lambda source: True

    monkeypatch.setattr(stack, "_roce", lambda rt: isinstance(rt, FakeRoceRuntime))
    monkeypatch.setattr(stack, "row_shard_surfaces", lambda rt: isinstance(rt, FakeRoceRuntime))
    monkeypatch.setattr(stack.PreparedReduceScatter, "fits",
                        staticmethod(lambda rt, src, dst: isinstance(rt, FakeRoceRuntime)))
    monkeypatch.setattr(stack.PreparedGatherShards, "fits",
                        staticmethod(lambda rt, src, dst: isinstance(rt, FakeRoceRuntime)))

    class DummyGather(stack.PreparedGatherShards):
        def __init__(self, source, destination, *, runtime, name, **kwargs):
            assert name == "text.final_gather"
            assert source.shape[0] * 4 == destination.shape[0]
            self.name = name

    monkeypatch.setattr(stack, "PreparedGatherShards", DummyGather)
    decoder = prepare(monkeypatch, 4096, FakeRoceRuntime(), workspace=FakeArena(overlap=True))
    assert not decoder.pipelined
    assert decoder.shard_rows is not None and decoder.shard_rows.numel() == 1024
    assert decoder.final_gather is not None
    assert all(not layer.pipelined and layer.gathered_input is not None for layer in decoder.layers)


def test_roce_pipelined_row_shard_eligibility_8k_and_16k(monkeypatch):
    class FakeRoceRuntime:
        def __init__(self, *, pipe_bytes=128 << 20):
            self.world_size = 4
            self.pipe_bytes = pipe_bytes
            self.rank = 0
            self.should_reduce_scatter = lambda source: True
            self.should_gather_shards = lambda source: True

    monkeypatch.setattr(stack, "_roce", lambda rt: isinstance(rt, FakeRoceRuntime))
    monkeypatch.setattr(stack, "row_shard_surfaces", lambda rt: isinstance(rt, FakeRoceRuntime))
    monkeypatch.setattr(stack.PreparedReduceScatter, "fits",
                        staticmethod(lambda rt, src, dst: isinstance(rt, FakeRoceRuntime)))
    monkeypatch.setattr(stack.PreparedGatherShards, "fits",
                        staticmethod(lambda rt, src, dst: isinstance(rt, FakeRoceRuntime)))

    class DummyGather(stack.PreparedGatherShards):
        def __init__(self, source, destination, *, runtime, name, **kwargs):
            self.name = name

    monkeypatch.setattr(stack, "PreparedGatherShards", DummyGather)
    for tokens in (8192, 16384):
        decoder = prepare(monkeypatch, tokens, FakeRoceRuntime(), workspace=FakeArena(overlap=True))
        assert decoder.pipelined
        assert decoder.half_tokens == tokens // 2
        assert not decoder.mlp_quarters
        assert all(layer.pipelined for layer in decoder.layers)


def test_tp2_roce_and_dma_row_shard_eligibility(monkeypatch):
    class FakeRoceTP2:
        def __init__(self):
            self.world_size = 2
            self.pipe_bytes = 64 << 20
            self.rank = 0
            self.should_reduce_scatter = lambda source: True
            self.should_gather_shards = lambda source: True

    monkeypatch.setattr(stack, "_roce", lambda rt: isinstance(rt, FakeRoceTP2))
    monkeypatch.setattr(stack, "row_shard_surfaces", lambda rt: isinstance(rt, FakeRoceTP2))
    monkeypatch.setattr(stack.PreparedReduceScatter, "fits",
                        staticmethod(lambda rt, src, dst: isinstance(rt, FakeRoceTP2)))
    monkeypatch.setattr(stack.PreparedGatherShards, "fits",
                        staticmethod(lambda rt, src, dst: isinstance(rt, FakeRoceTP2)))

    class DummyGather(stack.PreparedGatherShards):
        def __init__(self, source, destination, *, runtime, name, **kwargs):
            assert source.shape[0] * 2 == destination.shape[0]
            self.name = name

    monkeypatch.setattr(stack, "PreparedGatherShards", DummyGather)
    decoder = prepare(monkeypatch, 4096, FakeRoceTP2(), world=2, workspace=FakeArena(overlap=True))
    assert not decoder.pipelined
    assert decoder.shard_rows is not None and decoder.shard_rows.numel() == 2048
    assert decoder.final_gather is not None


def test_mla_prepare_query_shard_writes_directly_into_absorbed_buffer():
    from hyperflare_recipes.recipes.glm53.mla import PreparedGlmMLA

    mla = object.__new__(PreparedGlmMLA)
    mla.row_shard_slice = 4
    received_outputs = []

    def fake_q_b_proj(src, *, weight=None):
        del weight
        return src[:, :1].expand(src.shape[0], 64 * 256).contiguous()

    def fake_absorb(query_t, output=None, *, weight=None):
        del weight
        assert query_t.shape == (64, 4, 256)
        assert output is not None
        assert output.shape == (64, 4, 512)
        assert output.stride() == (512, 64 * 512, 1)
        received_outputs.append(output)
        output.copy_(query_t[:, :, :1].expand(64, 4, 512) * 2)
        return output

    mla.projections = {"q_b_proj": fake_q_b_proj}
    mla.query_absorption = fake_absorb

    query_res = torch.arange(8, dtype=torch.bfloat16)[:, None].expand(8, 1536).contiguous()
    absorbed = mla.prepare_query_shard(query_res)
    assert absorbed.shape == (8, 64, 512) and absorbed.is_contiguous()
    assert len(received_outputs) == 2
    base_ptr = absorbed.untyped_storage().data_ptr()
    assert all(out.untyped_storage().data_ptr() == base_ptr for out in received_outputs)
    assert received_outputs[0].storage_offset() == 0
    assert received_outputs[1].storage_offset() == 4 * 64 * 512
    expected = (torch.arange(8, dtype=torch.bfloat16) * 2)[:, None, None].expand(8, 64, 512)
    assert torch.equal(absorbed, expected)


def test_quantized_projection_accepts_caller_output_slice_and_validates_layout(monkeypatch):
    from hyperflare_recipes.components import linear

    proj = object.__new__(linear.QuantizedProjection)
    proj.output = None
    proj.output_layout = ((4, 8), (8, 1), torch.bfloat16)
    proj.workspace = None
    proj.workspace_nbytes = 16
    proj.encoded = None
    proj.encoded_layout = None
    proj.sm103 = False
    proj.bias = None
    proj.weight = "default_weight"
    proj.plan = "plan"

    calls = []

    def fake_mm(source, weight, *, out, plan, workspace):
        calls.append((weight, out, workspace.numel()))
        out.copy_(source[:, :8] + 1)
        return out

    monkeypatch.setattr(linear.blockscaled, "mm", fake_mm)

    seg = torch.zeros((8, 8), dtype=torch.bfloat16)
    seg_a, seg_b = seg[:4], seg[4:]
    src_a = torch.full((4, 16), 2.0, dtype=torch.bfloat16)
    src_b = torch.full((4, 16), 5.0, dtype=torch.bfloat16)

    out_a = proj(src_a, output=seg_a)
    out_b = proj(src_b, output=seg_b, weight="runtime_weight")
    assert out_a is seg_a and out_b is seg_b
    assert torch.equal(seg[:4], torch.full((4, 8), 3.0, dtype=torch.bfloat16))
    assert torch.equal(seg[4:], torch.full((4, 8), 6.0, dtype=torch.bfloat16))
    assert calls[0][0] == "default_weight" and calls[1][0] == "runtime_weight"
    assert calls[0][2] == 16 and calls[1][2] == 16

    with pytest.raises(ValueError, match="prepared shape, strides, dtype, and device"):
        proj(src_a, output=torch.empty((4, 10), dtype=torch.bfloat16)[:, :8])
    with pytest.raises(ValueError, match="prepared shape, strides, dtype, and device"):
        proj(src_a, output=torch.empty((4, 8), dtype=torch.float32))


def test_quantized_projection_bias_overlap_guard_and_fake_tensor_mode(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from hyperflare_recipes.components import linear

    proj = object.__new__(linear.QuantizedProjection)
    proj.output = None
    proj.output_layout = ((1, 8), (8, 1), torch.bfloat16)
    proj.workspace = None
    proj.workspace_nbytes = 16
    proj.encoded = None
    proj.encoded_layout = None
    proj.sm103 = False
    proj.weight = "default_weight"
    proj.plan = "plan"

    def fake_mm(source, weight, *, out, plan, workspace):
        del weight, plan, workspace
        out.copy_(source[:, :8])
        return out

    monkeypatch.setattr(linear.blockscaled, "mm", fake_mm)

    bias = torch.full((8,), 2.0, dtype=torch.bfloat16)
    proj.bias = bias
    src = torch.full((1, 16), 3.0, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="projection output must not overlap bias"):
        proj(src, output=bias.view(1, 8))

    out = torch.zeros((1, 8), dtype=torch.bfloat16)
    res = proj(src, output=out)
    assert res is out
    assert torch.equal(out, torch.full((1, 8), 5.0, dtype=torch.bfloat16))

    with FakeTensorMode():
        fake_bias = torch.empty((8,), dtype=torch.bfloat16)
        fake_out = torch.empty((1, 8), dtype=torch.bfloat16)
        fake_src = torch.empty((1, 16), dtype=torch.bfloat16)
        proj.bias = fake_bias
        traced_out = proj(fake_src, output=fake_out)
        assert traced_out is fake_out

    proj.bias = bias
    gm = make_fx(lambda x, o: proj(x, output=o), tracing_mode="fake", _allow_non_fake_inputs=True)(src, out)
    assert gm is not None


def test_grouped_projection_direct_functional_write_avoids_copy():
    from hyperflare_recipes.components import linear

    class FakeDirectUnquantized(linear.UnquantizedProjection):
        def __init__(self, output_layout):
            self.output_layout = output_layout
            self.received = []

        def __call__(self, source, output=None, *, weight=None):
            assert output is not None
            self.received.append((output, weight))
            output.fill_(7.0)
            return output

    class FakeStagedQuantized(linear.QuantizedProjection):
        def __init__(self):
            # Contiguous staging layout differs from strided group slice (stride (6, 1)),
            # forcing PreparedProjectionGroup to copy from a contiguous temporary.
            self.output_layout = ((4, 4), (4, 1), torch.bfloat16)

        def __call__(self, source, output=None, *, encoded_bases=None, weight=None):
            del encoded_bases, weight
            assert output is None
            return torch.full((source.shape[0], 4), 3.0, dtype=source.dtype)

    group = object.__new__(linear.PreparedProjectionGroup)
    group.output = None
    group.output_layout = ((4, 6), (6, 1), torch.bfloat16)
    group.widths = (4, 2)
    direct_proj = FakeDirectUnquantized(((4, 2), (6, 1), torch.bfloat16))
    group.projections = [FakeStagedQuantized(), direct_proj]

    result = group(torch.zeros((4, 8), dtype=torch.bfloat16))
    assert result.shape == (4, 6)
    assert len(direct_proj.received) == 1
    assert direct_proj.received[0][0].untyped_storage().data_ptr() == result.untyped_storage().data_ptr()
    assert direct_proj.received[0][1] is None
    assert torch.equal(result[:, :4], torch.full((4, 4), 3.0, dtype=torch.bfloat16))
    assert torch.equal(result[:, 4:], torch.full((4, 2), 7.0, dtype=torch.bfloat16))


def test_kda_split_mxfp8_zero_copy_segment_and_stride_contract(monkeypatch):
    from hyperflare_recipes.components import linear
    from hyperflare_recipes.components.weights import GroupedLinearWeights
    from hyperflare_recipes.recipes.glm53 import kda as kda_module

    class FakeQuantized(linear.QuantizedProjection):
        def __init__(self, fill):
            self.fill = fill
            self.seen_weights = []

        def __call__(self, source, output=None, *, encoded_bases=None, weight=None):
            del encoded_bases
            self.seen_weights.append(weight)
            assert output is not None
            output.fill_(self.fill)
            return output

    class FakeUnquantized(linear.UnquantizedProjection):
        def __init__(self, width, fills):
            self.width = width
            self.fills = iter(fills) if isinstance(fills, (tuple, list)) else None
            self.fill = None if self.fills is not None else fills
            self.bound_output = None
            self.seen_weights = []

        def __call__(self, source, output=None, *, weight=None):
            self.seen_weights.append(weight)
            value = next(self.fills) if self.fills is not None else self.fill
            if output is not None:
                output.fill_(value)
                return output
            if self.bound_output is None:
                self.bound_output = torch.empty(
                    (source.shape[0], self.width), dtype=source.dtype, device=source.device
                )
            self.bound_output.fill_(value)
            return self.bound_output

    op = object.__new__(kda_module.PreparedGlmKDA)
    op._split_input_proj = True
    op.world = 2
    op.tokens = 4
    op.seg_tokens = 8
    op.rank_index = torch.tensor([0], dtype=torch.int64)
    op.segment_eye = torch.eye(128, dtype=torch.float32).unsqueeze(0)
    op.conv_plan = SimpleNamespace(scratch_specs=lambda: (SimpleNamespace(nbytes=16),))
    op.recurrent_plan = SimpleNamespace(scratch_specs=lambda: (SimpleNamespace(nbytes=16),))
    op.weights = {
        "conv1d.weight": torch.zeros((24576, 4), dtype=torch.bfloat16),
        "A_log": torch.zeros((64,), dtype=torch.float32),
        "dt_bias": torch.zeros((64 * 128,), dtype=torch.float32),
    }
    qkv_proj = FakeQuantized(1.5)
    bf_proj = FakeUnquantized(192, (2.5, 4.5))
    fb_proj = FakeQuantized(3.5)
    op.projections = {"qkv_proj": qkv_proj, "beta_forget_proj": bf_proj, "f_b_proj": fb_proj}

    assert op.zero_copy_segment is True
    assert op.segment_projected_width == 24576

    seg_proj = torch.empty((8, 24576), dtype=torch.bfloat16)
    seg_raw_g = torch.empty((8, 8192), dtype=torch.bfloat16)
    seg_proj_a, seg_proj_b = seg_proj[:4], seg_proj[4:]
    seg_raw_g_a, seg_raw_g_b = seg_raw_g[:4], seg_raw_g[4:]
    src = torch.zeros((4, 4096), dtype=torch.bfloat16)
    rt_w = SimpleNamespace(
        input_proj=GroupedLinearWeights(parts=("w_qkv", "w_bf"), widths=(24576, 192)),
        f_b_proj="w_fb",
        conv1d=op.weights["conv1d.weight"],
        A_log=op.weights["A_log"],
        dt_bias=op.weights["dt_bias"],
    )

    qkv_a, beta_a, fin_a = op.project_input_shard(src, out=seg_proj_a, weights=rt_w)
    qkv_b, beta_b, fin_b = op.project_input_shard(src, out=seg_proj_b, weights=rt_w)
    raw_g_a = op.project_forget_shard(fin_a, out=seg_raw_g_a, weights=rt_w)
    raw_g_b = op.project_forget_shard(fin_b, out=seg_raw_g_b, weights=rt_w)

    assert qkv_a is seg_proj_a and qkv_b is seg_proj_b
    assert raw_g_a is seg_raw_g_a and raw_g_b is seg_raw_g_b
    assert beta_a.shape == (4, 64) and beta_a.is_contiguous()
    assert beta_b.shape == (4, 64) and beta_b.is_contiguous()
    assert fin_a.shape == (4, 128) and fin_a.is_contiguous()
    assert torch.equal(beta_a, torch.full((4, 64), 2.5, dtype=torch.bfloat16))
    assert torch.equal(beta_b, torch.full((4, 64), 4.5, dtype=torch.bfloat16))
    assert qkv_proj.seen_weights == ["w_qkv", "w_qkv"]
    assert bf_proj.seen_weights == ["w_bf", "w_bf"]
    assert fb_proj.seen_weights == ["w_fb", "w_fb"]

    observed = {}

    def fake_short_conv(plan, *, x, out, **kwargs):
        del plan, kwargs
        observed["conv_x"] = x
        out.zero_()

    def fake_summarize(plan, *, raw_g, raw_beta, pool, output, **kwargs):
        del plan, kwargs
        observed["raw_g"] = raw_g
        observed["raw_beta"] = raw_beta
        pool[2].zero_()
        pool[3].zero_()
        output.zero_()

    monkeypatch.setattr(kda_module, "run_short_conv", fake_short_conv)
    monkeypatch.setattr(kda_module.kda_prefill, "segment_summarize", fake_summarize)

    meta = DeltaMetadata.allocate(1, torch.device("cpu"))
    meta.num_seqs.fill_(1)
    meta.num_tokens.fill_(16)
    halo_full = torch.zeros((2, 3, 24576 + 12288), dtype=torch.bfloat16)
    op.summarize_segment(
        qkv_a, qkv_b, raw_g_a, raw_g_b, beta_a, beta_b, halo_full, meta,
        seg_projected=seg_proj, seg_raw_g=seg_raw_g, weights=rt_w,
    )
    assert observed["conv_x"] is seg_proj
    assert observed["conv_x"].stride() == (24576, 1)
    assert observed["raw_g"].untyped_storage().data_ptr() == seg_raw_g.untyped_storage().data_ptr()
    assert observed["raw_beta"].shape == (8, 64)
    assert torch.equal(observed["raw_beta"][:4], torch.full((4, 64), 2.5, dtype=torch.bfloat16))
    assert torch.equal(observed["raw_beta"][4:], torch.full((4, 64), 4.5, dtype=torch.bfloat16))
    with pytest.raises(NotImplementedError, match="project_input_shard"):
        op(src, meta)

    # Fused BF16 path retains 24768-wide zero-copy segment layout.
    bf16_op = object.__new__(kda_module.PreparedGlmKDA)
    bf16_op._split_input_proj = False
    bf16_op.projections = {
        "input_proj": FakeUnquantized(24768, 1.0),
        "f_b_proj": FakeUnquantized(8192, 1.0),
    }
    assert bf16_op.zero_copy_segment is True
    assert bf16_op.segment_projected_width == 24768
def test_cp1_row_shard_scratch_allocation_and_bounds():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.glm53 import decoder as decoder_module
    from hyperflare_recipes.recipes.glm53.indexer import IndexScratch
    from hyperflare_recipes.recipes.glm53.mla import MLAScratch

    idx_sc = IndexScratch.allocate_row_shard(4096, 1024, 64, torch.device("cpu"), context_ranks=1)
    assert idx_sc.global_cache is None
    assert idx_sc.pool_records is None
    assert idx_sc.pool_counts is None
    assert idx_sc.page_table.shape == (1, 64)
    assert idx_sc.query.shape == (1024, 4096)
    assert idx_sc.normalized_key.shape == (4096, 128)

    mla_sc = MLAScratch.allocate_row_shard(
        4096, 1024, 64, torch.device("cpu"),
        context_ranks=1, remote=False, gather_context=False, shared_slab=None,
    )
    assert mla_sc.slab.shape == (0, 528)
    assert mla_sc.records.shape == (0, 0)
    assert mla_sc.record_counts.shape == (0,)
    assert mla_sc.output.shape == (1024, 4096)
    sliced = mla_sc.rows_row_shard(2048, 512)
    assert sliced.output.shape == (512, 4096)
    assert sliced.latent.shape == (2048, 512)
    with pytest.raises(ValueError, match="exceed scratch capacity"):
        mla_sc.rows_row_shard(4096, 2048)

    shard = TensorParallelShard(0, 4)
    ex_half = stack.RowShardExchangeScratch.allocate(
        16384, shard, torch.device("cpu"), blocks=64, context=None, single_segment=False,
    )
    assert ex_half.cache_sh.shape == (2048, 768)
    assert ex_half.cache_full.shape == (8192, 768)
    assert ex_half.mla_scratch is not None and ex_half.mla_scratch.output.shape == (2048, 4096)

    ex_full = stack.RowShardExchangeScratch.allocate(
        16384, shard, torch.device("cpu"), blocks=64, context=None, single_segment=True,
    )
    assert ex_full.cache_sh.shape == (4096, 768)
    assert ex_full.cache_full.shape == (16384, 768)
    assert ex_full.mla_scratch is not None and ex_full.mla_scratch.output.shape == (4096, 4096)

    layer = object.__new__(decoder_module.PreparedGlmLayer)
    with pytest.raises(ValueError, match="smaller than required"):
        layer._init_row_shard_mla(
            None, None, None, None, None, None, None,
            mode="prefill", collective={}, session=None, name="l0", workspace=None,
            max_cache_pages=None, context=None, shard_rows=4096, full_tokens=16384,
            row_shard_buffers=ex_half, pipelined=False, runtime_weights=False,
        )


def test_cp1_indexer_select_shard_rebind_and_select_shard_into_guard(monkeypatch):
    from hyperflare_recipes.recipes.glm53 import indexer as indexer_module

    idx = object.__new__(indexer_module.PreparedGlmIndexer)
    idx.context = None
    idx.row_shard = True
    idx.row_shard_dcp = False
    idx.logical = False
    idx.query_plan = object()
    idx.expand_plan = object()
    idx.expand_options = {"pool_size": 4, "block_size": 256, "block_stride_rows": 256, "num_cache_blocks": 8}

    rebound_caches = []
    selector_calls = []

    class FakeSelector:
        def rebind_cache(self, cache):
            rebound_caches.append(cache)

        def __call__(self, q_fp8, weights, page_table, pool_lengths, active_width, *, cache):
            selector_calls.append((tuple(q_fp8.shape), tuple(page_table.shape), tuple(cache.shape)))
            return torch.full((q_fp8.shape[0], 512), 7, dtype=torch.int32)

    idx.selectors = (FakeSelector(),)
    idx.state = SimpleNamespace(cache=torch.zeros((12, 256, 132), dtype=torch.uint8))
    idx.rebind_pages()
    assert len(rebound_caches) == 1 and rebound_caches[0].shape[0] == 12
    assert idx.expand_options["num_cache_blocks"] == 12

    expand_calls = []
    monkeypatch.setattr(
        indexer_module.glm_pool, "quantize_queries",
        lambda q, q_fp8, scales, w, plan=None: (q_fp8.zero_(), scales.zero_()),
    )
    monkeypatch.setattr(
        indexer_module.sparse_mla, "expand_pooled_topk_to_physical_slots",
        lambda pools, pos, req, bt, phys, sel_len, **kw: (
            expand_calls.append((tuple(pools.shape), tuple(req.shape), tuple(bt.shape), kw["num_cache_blocks"])),
            phys.fill_(3),
            sel_len.fill_(16),
        ),
    )

    rows = 16
    idxq = torch.zeros((rows, 4096), dtype=torch.bfloat16)
    win = torch.zeros((rows, 32), dtype=torch.bfloat16)
    pos = torch.arange(rows, dtype=torch.int32)
    meta = SimpleNamespace(
        block_table=torch.arange(6, dtype=torch.int32).unsqueeze(0),
        requests=torch.zeros(64, dtype=torch.int32),
    )

    with pytest.raises(ValueError, match="requires metadata"):
        idx.select_shard(idxq, win, pos, idx.state.cache, metadata=None)

    phys, sel_len = idx.select_shard(idxq, win, pos, idx.state.cache, metadata=meta)
    assert selector_calls == [((rows, 32, 128), (rows, 6), (12, 256 * 132))]
    assert expand_calls == [((rows, 512), (rows,), (1, 6), 12)]
    assert torch.equal(phys, torch.full((rows, 2051), 3, dtype=torch.int32))
    assert torch.equal(sel_len, torch.full((rows,), 16, dtype=torch.int32))

    with pytest.raises(ValueError, match="context-parallel"):
        idx.select_shard_into(idxq, win, pos, pos, idx.state.cache, None, None, None, phys, sel_len, ())


def test_cp1_mla_pipelined_forwards_metadata_and_avoids_snapshot_on_lower_storage():
    from torch.fx.experimental.proxy_tensor import make_fx
    from ignition.preparation.compilation import _lower_storage
    from hyperflare_recipes.recipes.glm53 import decoder as decoder_module
    from hyperflare_recipes.recipes.glm53 import mla as mla_module

    # 1. Verify write_and_gather_pools / gather_slab / write_and_gather_context return (local_cache, None).
    mla = object.__new__(mla_module.PreparedGlmMLA)
    mla.context = None
    local_kv = torch.zeros((4, 64, 528), dtype=torch.uint8)
    local_idx = torch.zeros((4, 256, 132), dtype=torch.uint8)
    mla.cache = local_kv
    wrote = []
    mla.writer = lambda latent, slots: wrote.append(("kv", tuple(latent.shape)))
    mla.indexer = SimpleNamespace(
        cache=local_idx,
        update_cache=lambda k, g, meta: wrote.append(("idx", tuple(k.shape), tuple(g.shape))),
    )
    meta = SimpleNamespace(
        token_slots=torch.arange(16, dtype=torch.int32),
        positions=torch.arange(16, dtype=torch.int32),
    )
    payload = torch.zeros((16, 768), dtype=torch.bfloat16)
    g_idx, end = mla.write_and_gather_pools(payload, meta)
    assert g_idx is local_idx and end is None
    assert mla.gather_slab(meta, end) is local_kv
    assert mla.write_and_gather_context(payload, meta) == (local_idx, local_kv)
    assert wrote[:2] == [("kv", (16, 512)), ("idx", (16, 128), (16, 128))]

    # 2. Verify _forward_pipelined_row_shard_mla forwards metadata=metadata and skips order_barrier when end is None.
    layer = object.__new__(decoder_module.PreparedGlmLayer)
    layer.contiguous_shards = True
    layer.has_carry = False
    layer.half_tokens = 8
    layer.shard_tokens = 2
    layer.mlp_quarters = False
    layer.next_row_shard_attention = False
    layer.defer_post = False
    layer.steering = None
    layer.attention_hc = lambda src: (src, src, src, src)
    layer.mlp_hc = lambda att, res, post, comb: (res, post, comb, att)
    layer._sync_gather = lambda gather, sh, tok, dependencies=(): torch.cat([sh] * 4, dim=0)

    seen_metadata = []
    seen_cache_all = []

    class FakePipelinedAttn:
        def project_shard(self, x):
            r = x.shape[0]
            return (torch.zeros((r, 1536), dtype=torch.bfloat16),
                    torch.zeros((r, 4096), dtype=torch.bfloat16),
                    torch.zeros((r, 32), dtype=torch.bfloat16),
                    torch.ones((r, 768), dtype=torch.bfloat16))

        def prepare_query_shard(self, q, weights=None):
            return torch.zeros((q.shape[0], 64, 576), dtype=torch.bfloat16)

        def start_query_shard(self, q, dependencies=(), weights=None):
            return None

        def finish_query_shard(self, p, q, dep, weights=None):
            return self.prepare_query_shard(q, weights=weights)

        def write_and_gather_pools(self, cache_all, metadata):
            seen_cache_all.append(tuple(cache_all.shape))
            return local_idx, None

        def start_select_shards(self, *args, **kwargs):
            return None

        def gather_slab(self, metadata, end):
            assert end is None
            return local_kv

        def finish_select_shards(self, p, ia, wa, pa, ib, wb, pb, g_idx, slab, *, metadata=None):
            seen_metadata.append(metadata)
            assert metadata is not None
            r = ia.shape[0]
            return ((torch.zeros((r, 2051), dtype=torch.int32), torch.zeros(r, dtype=torch.int32)),
                    (torch.zeros((r, 2051), dtype=torch.int32), torch.zeros(r, dtype=torch.int32)))

        def attend_prepared_shard(self, ab, phys, sel, pos, slab, weights=None, token_scale=None):
            return torch.zeros((ab.shape[0], 4096), dtype=torch.bfloat16)

    layer.attention = FakePipelinedAttn()
    layer.cr_cache_gather_a = SimpleNamespace(
        start=lambda sh, tok, dependencies=(): sh,
        finish=lambda p, dep: torch.cat([p] * 4, dim=0),
    )
    layer.cache_gather_b = object()
    layer.cr_mlp_gather_a = SimpleNamespace(
        start=lambda sh, tok, dependencies=(): sh,
        finish=lambda p, dep: torch.cat([p] * 4, dim=0),
    )
    layer.mlp_gather_b = object()
    layer._finish_pipelined_ffn = lambda ffn_a, ffn_b_sh, carries_a, carries_b, **kw: ((ffn_a[:2], ffn_b_sh), None, None)

    src_a = torch.zeros((2, 4096), dtype=torch.bfloat16)
    src_b = torch.zeros((2, 4096), dtype=torch.bfloat16)
    pos_a = torch.arange(2, dtype=torch.int32)
    pos_b = torch.arange(2, 4, dtype=torch.int32)
    ch_tok = torch.zeros(1, dtype=torch.int32)
    out, pend = layer._forward_pipelined_row_shard_mla(
        (src_a, src_b), meta, pos_a=pos_a, pos_b=pos_b, pending_mlp_b=None, channel_token=ch_tok,
    )
    assert seen_metadata == [meta]
    assert seen_cache_all == [(16, 768)]
    assert len(out) == 2 and pend is None

    # 3. Trace real _forward_pipelined_row_shard_mla + real PreparedGlmMLA.write_and_gather_pools under
    # make_fx + _lower_storage while reading metadata.positions before and after; zero flare::snapshot allowed.
    positions_buf = torch.arange(16, dtype=torch.int32)
    shard_rows_a = torch.arange(2, dtype=torch.int64)
    shard_rows_b = torch.arange(2, 4, dtype=torch.int64)
    meta_traced = SimpleNamespace(
        token_slots=torch.arange(16, dtype=torch.int32),
        positions=positions_buf,
    )
    layer.attention.write_and_gather_pools = mla.write_and_gather_pools
    layer.attention.gather_slab = mla.gather_slab

    def traced_step():
        pa = torch.index_select(meta_traced.positions, 0, shard_rows_a)
        pb = torch.index_select(meta_traced.positions, 0, shard_rows_b)
        (out_a, out_b), _ = layer._forward_pipelined_row_shard_mla(
            (src_a, src_b), meta_traced, pos_a=pa, pos_b=pb, pending_mlp_b=None, channel_token=ch_tok,
        )
        return out_a, out_b, meta_traced.positions[:2] + pa + pb

    module = make_fx(traced_step, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True)()
    _lower_storage(module)
    lowered_ops = [
        node.target._schema.name
        for node in module.graph.nodes
        if node.op == "call_function" and isinstance(node.target, torch._ops.OpOverload)
    ]
    assert "flare::snapshot" not in lowered_ops


def test_bootstrap_pcie_cp1_single_segment_and_dma_downsize():
    from hyperflare_recipes.recipes.glm53 import bootstrap

    def cfg(*, stream_overlap=True, prompt_logprobs=False, context_parallel=False,
            row_shard_attention=True, prefill_chunk_size=32768,
            prefill_capacities=(4096, 8192, 16384, 32768)):
        return SimpleNamespace(
            stream_overlap=stream_overlap,
            prompt_logprobs=prompt_logprobs,
            context_parallel=context_parallel,
            row_shard_attention=row_shard_attention,
            prefill_chunk_size=prefill_chunk_size,
            prefill_capacities=prefill_capacities,
        )

    # Single-host PCIe CP=1 with stream_overlap=True and 2*128*W-aligned chunks uses half-sized exchange buffers.
    assert bootstrap._row_shard_exchange_single_segment(cfg(), 4, spans_hosts=False) is False
    # Multi-host RoCE, --no-stream-overlap, prompt_logprobs, or 128*W-only chunks (e.g. 12800 at TP4) require full-segment.
    assert bootstrap._row_shard_exchange_single_segment(cfg(), 4, spans_hosts=True) is True
    assert bootstrap._row_shard_exchange_single_segment(cfg(stream_overlap=False), 4, spans_hosts=False) is True
    assert bootstrap._row_shard_exchange_single_segment(cfg(prompt_logprobs=True), 4, spans_hosts=False) is True
    assert bootstrap._row_shard_exchange_single_segment(
        cfg(prefill_chunk_size=12800, prefill_capacities=(4096, 8192, 12800)), 4, spans_hosts=False,
    ) is True

    # Single-host PCIe CP=1 quarter-MLP downsizes DmaAllReduce to 8192 tokens on 32K TP4 chunks.
    assert bootstrap._pcie_prefill_dma_tokens(cfg(context_parallel=False), 4) == 8192
    assert bootstrap._pcie_prefill_dma_tokens(cfg(context_parallel=True), 4) == 8192
    assert bootstrap._pcie_prefill_dma_tokens(cfg(context_parallel=False, stream_overlap=False), 4) == 32768


def test_roce_quarter_mlp_eligibility_matches_mlp_quarters_when_pipe_fits_quarter_only(monkeypatch):
    class FakeRoceRuntime:
        def __init__(self, *, pipe_bytes):
            self.world_size = 4
            self.pipe_bytes = pipe_bytes
            self.rank = 0
            self.should_reduce_scatter = lambda source: source.numel() * source.element_size() <= self.pipe_bytes
            self.should_gather_shards = lambda source: source.numel() * source.element_size() * self.world_size <= self.pipe_bytes

    def _fits_rs(rt, src, dst):
        del dst
        return isinstance(rt, FakeRoceRuntime) and src.numel() * src.element_size() <= rt.pipe_bytes

    def _fits_ag(rt, src, dst):
        return isinstance(rt, FakeRoceRuntime) and dst.numel() * dst.element_size() <= rt.pipe_bytes

    monkeypatch.setattr(stack, "_roce", lambda rt: isinstance(rt, FakeRoceRuntime))
    monkeypatch.setattr(stack, "row_shard_surfaces", lambda rt: isinstance(rt, FakeRoceRuntime))
    monkeypatch.setattr(stack.PreparedReduceScatter, "fits", staticmethod(_fits_rs))
    monkeypatch.setattr(stack.PreparedGatherShards, "fits", staticmethod(_fits_ag))
    monkeypatch.setattr(stack, "_row_shard_capacity_bytes", lambda rt: rt.pipe_bytes)
    monkeypatch.setattr(stack, "MLAScratch", SimpleNamespace(
        allocate_row_shard=lambda *args, **kwargs: SimpleNamespace(rows_row_shard=lambda *a: None),
    ))
    monkeypatch.setattr(stack, "RowShardExchangeScratch", SimpleNamespace(
        allocate=lambda *args, **kwargs: SimpleNamespace(
            scan_sh=torch.zeros((1, 1), dtype=torch.bfloat16),
            scan_full=torch.zeros((4, 1), dtype=torch.bfloat16),
            mla_scratch=None,
            kda_scratch=SimpleNamespace(rows=lambda n: None),
            kda_rank_index=None,
            kda_segment_eye=None,
            kda_segment_pool=None,
            kda_local_conv=None,
        ),
    ))

    class DummyGather(stack.PreparedGatherShards):
        def __init__(self, source, destination, *, runtime, name, **kwargs):
            self.name = name

    monkeypatch.setattr(stack, "PreparedGatherShards", DummyGather)
    monkeypatch.setattr(stack, "ScratchArena", FakeArena)
    monkeypatch.setattr(stack, "PreparedEmbedding", lambda *a, **kw: lambda **k: k["token_ids"][:, None].clone())
    monkeypatch.setattr(stack, "PreparedVocabularyProjection", lambda *a, **kw: lambda h: h)
    monkeypatch.setattr(stack, "PreparedGlmLayer", lambda *a, **kw: SimpleNamespace(
        pipelined=kw.get("pipelined", False), attention=None, mlp_hc=None, mlp=None,
    ))
    monkeypatch.setattr(stack, "AttentionWeightGatherer", lambda *a, **kw: SimpleNamespace(
        layer_is_gathered=lambda i: False,
        layer_replicated=lambda i: None,
        register_parallel=lambda *a, **kw: None,
    ))
    monkeypatch.setattr(stack, "full_mla_template", lambda *a, **kw: {})
    monkeypatch.setattr(stack, "full_kda_template", lambda *a, **kw: {})

    def _build_decoder(tokens, pipe_bytes):
        full = torch.empty((tokens, 4096), dtype=torch.bfloat16)
        hc = MHCScratch.allocate(tokens, 4096, "cpu")
        branch = SimpleNamespace(
            output=torch.empty_like(full),
            index=SimpleNamespace(page_table=torch.empty(1, 1)),
            slab=torch.empty((0, 528), dtype=torch.uint8),
            rows=lambda n: SimpleNamespace(output=full[:n]),
        )
        scratch = stack.DecoderScratch(
            embedding=full, residual=torch.empty_like(hc.residual),
            selected_residual=hc.residual[:1], hidden=full[:1], local_logits=None, logits=None,
            attention_hc=hc, mlp_hc=MHCScratch.allocate(tokens, 4096, "cpu"), kda=branch, mla=branch,
            dense=branch, moe=branch, attention_output=torch.empty_like(full), mlp_output=torch.empty_like(full),
        )
        layers = [SimpleNamespace(block_type="indexed_attention")] + [SimpleNamespace(block_type="linear_attention")] * 44
        language = SimpleNamespace(
            layers=layers, embed_tokens=SimpleNamespace(weight=None),
            hc_head=lambda v: v[:, :, 0], norm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
        )
        weights = SimpleNamespace(
            tree=SimpleNamespace(model=SimpleNamespace(language_model=language)),
            layers=[SimpleNamespace(attention={"input_proj": object()}, mlp=None, residual=None)] * 45,
            head=None, shard=TensorParallelShard(0, 4),
            replicated_attention={i: SimpleNamespace() for i in range(45)},
        )
        recurrent = DeltaMetadata.allocate(1, torch.device("cpu"))
        recurrent.num_seqs.fill_(1)
        recurrent.num_tokens.fill_(tokens)
        recurrent.query_start_loc[1] = tokens
        metadata = SimpleNamespace(
            token_ids=torch.arange(tokens), sample_indices=torch.zeros(1, dtype=torch.int64),
            recurrent=recurrent, indexed=None,
        )
        context = SimpleNamespace(records=object(), remote=True, shards=SimpleNamespace(world=4))
        rt = FakeRoceRuntime(pipe_bytes=pipe_bytes)
        return stack.PreparedDecoder(
            weights, scratch, SimpleNamespace(layers=[None] * 45), metadata,
            mode="prefill", runtime=rt, vocabulary_runtime=None, coordinator=None, session=None,
            workspace=FakeArena(overlap=True), name="text", context=context,
            row_shard_prefill=True, row_shard_attention=True, boundary_runtime=rt,
        )

    # 16384 with 32 MiB pipe_bytes fits quarter (4096) but not half (8192); because RoCE keeps
    # half <= 8192 out of quarter-MLP, quarter_mlp_eligible must also be False so pipelining
    # falls back cleanly rather than enabling pipelined=True with mlp_quarters=False.
    dec_16k = _build_decoder(16384, 32 << 20)
    assert not dec_16k.pipelined
    assert not dec_16k.mlp_quarters

    dec_12k = _build_decoder(12288, 24 << 20)
    assert not dec_12k.pipelined
    assert not dec_12k.mlp_quarters

    # 32768 (half=16384 > 8192) with 64 MiB pipe_bytes fits quarter (8192 = 64 MiB) and enables quarter-MLP.
    dec_32k = _build_decoder(32768, 64 << 20)
    assert dec_32k.pipelined
    assert dec_32k.mlp_quarters


def test_forward_pipelined_row_shard_mla_matches_real_finish_select_shards_signature():
    import inspect
    from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer
    from hyperflare_recipes.recipes.glm53.mla import PreparedGlmMLA

    real_sig = inspect.signature(PreparedGlmMLA.finish_select_shards)
    bound_calls = []

    class _RealSigMLA:
        def project_shard(self, src, *, weights=None):
            n = src.shape[0]
            return (
                torch.zeros((n, 1536), dtype=torch.bfloat16),
                torch.zeros((n, 32, 128), dtype=torch.bfloat16),
                torch.zeros((n, 32), dtype=torch.bfloat16),
                torch.zeros((n, 768), dtype=torch.bfloat16),
            )

        def prepare_query_shard(self, qres, *, weights=None):
            return torch.zeros((qres.shape[0], 64, 512), dtype=torch.bfloat16)

        def start_query_shard(self, *args, **kwargs):
            return None

        def finish_query_shard(self, pending, qres, dep, *, weights=None):
            return torch.zeros((qres.shape[0], 64, 512), dtype=torch.bfloat16)

        def write_and_gather_pools(self, cache_all, metadata):
            return torch.zeros((4, 64, 132), dtype=torch.uint8), torch.tensor([8], dtype=torch.int64)

        def start_select_shards(self, *args, **kwargs):
            return None

        def gather_slab(self, metadata, end):
            return torch.zeros((8, 528), dtype=torch.uint8)

        def finish_select_shards(self, *args, **kwargs):
            # Enforce exact runtime compatibility with PreparedGlmMLA.finish_select_shards.
            bound = real_sig.bind(self, *args, **kwargs)
            bound_calls.append(bound.arguments)
            n = bound.arguments["pos_a"].shape[0]
            return (
                (torch.zeros((n, 2051), dtype=torch.int32), torch.zeros(n, dtype=torch.int32)),
                (torch.zeros((n, 2051), dtype=torch.int32), torch.zeros(n, dtype=torch.int32)),
            )

        def attend_prepared_shard(self, absorbed, phys, sel, pos, slab, *, weights=None, token_scale=None):
            return torch.zeros((absorbed.shape[0], 4096), dtype=torch.bfloat16)

    class _StubAsync:
        def start(self, src, tok, *, dependencies=(), addend=None):
            return (src, torch.cat([src, src], dim=0))

        def finish(self, pending, dep):
            return pending[-1]

    layer = object.__new__(PreparedGlmLayer)
    layer.attention = _RealSigMLA()
    layer.attention_hc = lambda x: (x, x, x, x)
    layer.mlp_hc = lambda att, *c: (att, att, att, att)
    layer.cr_cache_gather_a = _StubAsync()
    layer.cache_gather_b = SimpleNamespace()
    layer._sync_gather = lambda op, src, tok, dependencies=(): torch.cat([src, src], dim=0)
    layer.cr_mlp_gather_a = _StubAsync()
    layer.has_carry = False
    layer.mlp_quarters = False
    layer.contiguous_shards = False
    layer.half_tokens = 4
    layer.shard_tokens = 2
    layer.steering = None
    layer._finish_pipelined_ffn = lambda *args, **kwargs: (("out_a", "out_b"), None, None)

    src_a = torch.zeros((2, 4096), dtype=torch.bfloat16)
    src_b = torch.zeros((2, 4096), dtype=torch.bfloat16)
    pos_a = torch.arange(2, dtype=torch.int64)
    pos_b = torch.arange(2, 4, dtype=torch.int64)
    meta = SimpleNamespace(positions=torch.arange(4, dtype=torch.int64))
    out, pend = layer._forward_pipelined_row_shard_mla(
        (src_a, src_b), meta, pos_a=pos_a, pos_b=pos_b,
        pending_mlp_b=None, channel_token=torch.zeros(1, dtype=torch.int32),
    )
    assert out == ("out_a", "out_b") and pend is None
    assert len(bound_calls) == 1


@pytest.mark.parametrize(
    ("sequence", "contiguous_shards"),
    [
        pytest.param(
            # Matches CP=1 + --row-shard-prefill --row-shard-attention on RoCE:
            # row-sharded KDA -> row-sharded KDA -> head-parallel MLA -> row-sharded KDA.
            [
                ("linear_attention", True),
                ("linear_attention", True),
                ("indexed_attention", False),
                ("linear_attention", True),
            ],
            True,
            id="kda-head-parallel-mla-kda",
        ),
        pytest.param(
            # Symmetric case: head-parallel KDA prefetching a row-sharded MLA layer
            # with pre-allocated split o_buffers carried from start_input_all to start_phase2b.
            [
                ("linear_attention", False),
                ("indexed_attention", True),
                ("linear_attention", False),
            ],
            False,
            id="head-parallel-kda-rs-mla",
        ),
    ],
)
def test_call_pipelined_prefetches_weights_across_head_parallel_transition(sequence, contiguous_shards):
    from hyperflare_recipes.recipes.glm53.decoder import PreparedGlmLayer

    tokens = 16
    half = tokens // 2
    world = 2
    rows = half // world
    hidden = 8

    class _StubAsync:
        def __init__(self, name, *, gather_to_half=True):
            self.name = name
            self.gather_to_half = gather_to_half
            self.start_deps = []

        def start(self, src, tok, *, dependencies=(), addend=None):
            del tok, addend
            self.start_deps.append(tuple(dependencies))
            if self.gather_to_half:
                out = torch.cat([src, src], dim=0)
            else:
                out = src[:rows].clone()
            return (src, out)

        def finish(self, pending, dep):
            del dep
            return pending[-1]

    class _StubWeightGather:
        def __init__(self):
            self.events = []

        def gather_sync(self, layer_index, *, channel_token=None):
            assert channel_token is not None
            self.events.append(("gather_sync", layer_index))
            return SimpleNamespace(layer_index=layer_index, o_proj=f"o_{layer_index}")

        def start_input_all(self, layer_index, dependencies, *, channel_token=None):
            assert channel_token is not None and len(dependencies) >= 1
            self.events.append(("start_input_all", layer_index))
            buf = torch.full((1,), float(layer_index))
            # Populate o_buffers when target is indexed_attention to exercise split-o dependency threading.
            o_bufs = (torch.full((1,), float(layer_index + 100)),) if sequence[layer_index][0] == "indexed_attention" else ()
            return SimpleNamespace(layer_index=layer_index, buffers=(buf,), o_buffers=o_bufs, has_o=False)

        def start_phase2b(self, pending2a, dependencies, *, channel_token=None):
            assert channel_token is not None and len(dependencies) >= 1
            self.events.append(("start_phase2b", pending2a.layer_index))
            return SimpleNamespace(
                layer_index=pending2a.layer_index,
                buffers=pending2a.buffers,
                o_buffers=(*pending2a.o_buffers, torch.full((1,), float(pending2a.layer_index + 200))),
                has_o=True,
            )

        def finish_input(self, pending, dependencies=()):
            assert len(dependencies) >= 1
            self.events.append(("finish_input", pending.layer_index))
            return SimpleNamespace(layer_index=pending.layer_index, o_proj=None)

        def attach_o(self, weights, pending, dependencies=()):
            assert pending is not None and pending.has_o
            assert weights.layer_index == pending.layer_index
            self.events.append(("attach_o", pending.layer_index))
            return SimpleNamespace(layer_index=weights.layer_index, o_proj=f"o_{pending.layer_index}")

    observed_rs = []

    class _RowShardLayer:
        def __init__(self, idx, block_type, *, has_carry, is_last):
            self.idx = idx
            self.module = SimpleNamespace(block_type=block_type)
            self.row_shard_kda = block_type == "linear_attention"
            self.row_shard_mla = block_type == "indexed_attention"
            self.has_carry = has_carry
            self.is_last = is_last

        def forward_pipelined(self, incoming, metadata, *, pending_mlp_b=None, attn_weights=None,
                              weight_gather=None, next_layer_index=None, pending_cur_o=None,
                              channel_token=None, **kwargs):
            del metadata, kwargs
            assert attn_weights is not None, f"layer {self.idx} received None attn_weights"
            assert attn_weights.layer_index == self.idx, (
                f"layer {self.idx} received stale weights from layer {attn_weights.layer_index}"
            )
            if self.idx > 0:
                assert pending_cur_o is not None and pending_cur_o.layer_index == self.idx
                attn_weights = weight_gather.attach_o(attn_weights, pending_cur_o, dependencies=(incoming[0],))
            assert attn_weights.o_proj == f"o_{self.idx}"
            observed_rs.append((self.idx, attn_weights.layer_index, attn_weights.o_proj, next_layer_index))

            if self.has_carry:
                mlp_a, ra, pa, ca, rb, pb, cb = incoming
                prev_cr, p_prev_b = pending_mlp_b
                mlp_b = prev_cr.finish(p_prev_b, mlp_a)
                out_a, out_b = mlp_a, mlp_b
            else:
                src_a, src_b = incoming
                out_a = src_a[:, 0, :]
                out_b = src_b[:, 0, :]

            p_next = None
            if next_layer_index is not None:
                p2a = weight_gather.start_input_all(next_layer_index, [out_a], channel_token=channel_token)
                p_next = weight_gather.start_phase2b(p2a, [out_b], channel_token=channel_token)

            if self.is_last:
                return (out_a[:, None, :].expand(-1, 4, -1).contiguous(),
                        out_b[:, None, :].expand(-1, 4, -1).contiguous()), None, p_next
            carry = (out_a, out_a, out_a, out_b, out_b, out_b)
            cr = _StubAsync(f"layer{self.idx}.mlp_reduce_b", gather_to_half=False)
            pend = cr.start(torch.cat([out_b, out_b], dim=0), channel_token)
            return (out_a, *carry), (cr, pend), p_next

    def _make_head_parallel_layer(idx, block_type, *, has_carry, is_last):
        layer = object.__new__(PreparedGlmLayer)
        layer.module = SimpleNamespace(block_type=block_type)
        layer.row_shard_kda = False
        layer.row_shard_mla = False
        layer.has_carry = has_carry
        layer.mlp_quarters = False
        layer.contiguous_shards = contiguous_shards
        layer.half_tokens = half
        layer.shard_tokens = rows
        layer.steering = None
        if has_carry:
            layer.attention_hc = lambda mlp, r, p, c: (r, p, c, mlp)
        else:
            layer.attention_hc = lambda src: (src[:, 0, :], src[:, 0, :], src[:, 0, :], src[:, 0, :])
        layer.mlp_hc = lambda att, r, p, c: (r, p, c, att)
        layer.attention = (
            (lambda x, meta, *, records=None, token_scale=None: x.clone())
            if block_type == "linear_attention"
            else (lambda x, meta, *, token_scale=None: x.clone())
        )
        layer.mlp = lambda x, *, num_valid_tokens=None: x.clone()
        layer.mlp_reduce_a = SimpleNamespace(fused_addend=False)
        layer.cr_attention_gather_a = _StubAsync(f"l{idx}.ag_a", gather_to_half=True)
        layer.cr_attention_gather_b = _StubAsync(f"l{idx}.ag_b", gather_to_half=True)
        layer.attention_gather_b = SimpleNamespace()
        layer._sync_gather = lambda op, src, tok, dependencies=(): torch.cat([src, src], dim=0)
        layer.cr_attention_reduce_a = _StubAsync(f"l{idx}.ar_a", gather_to_half=False)
        layer.cr_attention_reduce_b = _StubAsync(f"l{idx}.ar_b", gather_to_half=False)
        layer.cr_mlp_gather_a = _StubAsync(f"l{idx}.mg_a", gather_to_half=True)
        layer.cr_mlp_gather_b = _StubAsync(f"l{idx}.mg_b", gather_to_half=True)
        layer.cr_mlp_reduce_a = _StubAsync(f"l{idx}.mr_a", gather_to_half=False)
        layer.cr_mlp_reduce_b = _StubAsync(f"l{idx}.mr_b", gather_to_half=False)
        layer.post = (
            (lambda mlp, r, p, c: mlp[:, None, :].expand(-1, 4, -1).contiguous())
            if is_last else None
        )
        return layer

    layers = []
    for idx, (block_type, is_rs) in enumerate(sequence):
        is_last = idx == len(sequence) - 1
        if is_rs:
            layers.append(_RowShardLayer(idx, block_type, has_carry=idx > 0, is_last=is_last))
        else:
            layers.append(_make_head_parallel_layer(idx, block_type, has_carry=idx > 0, is_last=is_last))

    wg = _StubWeightGather()
    decoder = object.__new__(stack.PreparedDecoder)
    decoder.device = torch.device("cpu")
    decoder.layers = layers
    decoder.weight_gather = wg
    decoder.mlp_quarters = False
    decoder.half_tokens = half
    decoder.shard_rows_a = torch.arange(0, rows)
    decoder.shard_rows_b = torch.arange(rows, 2 * rows) if contiguous_shards else torch.arange(half, half + rows)
    decoder.contiguous_shards = contiguous_shards
    decoder.need_final_norm = False

    recurrent = DeltaMetadata.allocate(1, torch.device("cpu"))
    recurrent.num_seqs.fill_(1)
    recurrent.num_tokens.fill_(tokens)
    recurrent.query_start_loc[1] = tokens
    indexed = SimpleNamespace(positions=torch.arange(tokens, dtype=torch.int64))
    metadata = SimpleNamespace(recurrent=recurrent, indexed=indexed)
    embedded = torch.randn((tokens, hidden), dtype=torch.bfloat16)

    out = decoder._call_pipelined(SimpleNamespace(), embedded, metadata)
    assert out == (None, None, None, None)

    rs_indices = [idx for idx, (_, is_rs) in enumerate(sequence) if is_rs]
    assert [row[0] for row in observed_rs] == rs_indices
    assert [row[1] for row in observed_rs] == rs_indices
    assert [row[2] for row in observed_rs] == [f"o_{i}" for i in rs_indices]

    # Verify the head-parallel layer that precedes a row-sharded layer prefetched its weights
    # and threaded p_w2a buffers/o_buffers into cr_mlp_gather_a dependencies.
    for idx, (_, is_rs) in enumerate(sequence):
        if not is_rs and idx + 1 < len(sequence) and sequence[idx + 1][1]:
            hp_layer = layers[idx]
            assert ("start_input_all", idx + 1) in wg.events
            assert ("start_phase2b", idx + 1) in wg.events
            assert len(hp_layer.cr_mlp_gather_a.start_deps) == 1
            deps = hp_layer.cr_mlp_gather_a.start_deps[0]
            # att_b + p_w2a.buffers (+ p_w2a.o_buffers when target is MLA)
            expected_min_deps = 3 if sequence[idx + 1][0] == "indexed_attention" else 2
            assert len(deps) >= expected_min_deps


def test_call_pipelined_fails_closed_instead_of_reusing_stale_weights():
    tokens = 16
    half = tokens // 2
    rows = half // 2

    class _StubWeightGather:
        def gather_sync(self, layer_index, *, channel_token=None):
            del channel_token
            return SimpleNamespace(layer_index=layer_index, o_proj=f"o_{layer_index}")

    class _RsLayer:
        def __init__(self, idx):
            self.idx = idx
            self.module = SimpleNamespace(block_type="linear_attention")
            self.row_shard_kda = True
            self.row_shard_mla = False

        def forward_pipelined(self, incoming, metadata, *, attn_weights=None, **kwargs):
            del metadata, kwargs
            assert attn_weights is not None and attn_weights.layer_index == self.idx
            return incoming, None, None

    class _BrokenTwoTupleLayer:
        module = SimpleNamespace(block_type="indexed_attention")
        row_shard_kda = False
        row_shard_mla = False

        def forward_pipelined(self, incoming, metadata, **kwargs):
            del metadata, kwargs
            return incoming, None

    decoder = object.__new__(stack.PreparedDecoder)
    decoder.device = torch.device("cpu")
    decoder.layers = [_RsLayer(0), _BrokenTwoTupleLayer(), _RsLayer(2)]
    decoder.weight_gather = _StubWeightGather()
    decoder.mlp_quarters = False
    decoder.half_tokens = half
    decoder.shard_rows_a = torch.arange(0, rows)
    decoder.shard_rows_b = torch.arange(rows, 2 * rows)
    decoder.contiguous_shards = True
    decoder.need_final_norm = False

    recurrent = DeltaMetadata.allocate(1, torch.device("cpu"))
    recurrent.num_seqs.fill_(1)
    recurrent.num_tokens.fill_(tokens)
    recurrent.query_start_loc[1] = tokens
    metadata = SimpleNamespace(recurrent=recurrent, indexed=SimpleNamespace(positions=torch.arange(tokens)))
    embedded = torch.randn((tokens, 8), dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="missing prefetched attention weights for row-sharded pipelined layer 2"):
        decoder._call_pipelined(SimpleNamespace(), embedded, metadata)


def test_glm53_dflash2_supports_draft_head_quantization(monkeypatch):
    """_convert_dflash_draft_head dispatches mxfp8/nvfp4/projection converters and validates inputs."""
    import hyperflare_recipes.components.vocabulary as vocab_mod
    from hyperflare_recipes.recipes.glm53.bootstrap import _convert_dflash_draft_head

    bf16_head = torch.zeros((64, 128), dtype=torch.bfloat16)
    fp16_head = torch.zeros((64, 128), dtype=torch.float16)
    quantized_head = SimpleNamespace(kind="quantized")

    # Alignment and dtype validation on the real draft-head converters rejects bad layouts on CPU.
    with pytest.raises(ValueError, match="64-aligned rows and 128-aligned columns"):
        vocab_mod.mxfp8_draft_head(torch.zeros((65, 128), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="64-aligned rows and 128-aligned columns"):
        vocab_mod.nvfp4_draft_head(torch.zeros((65, 128), dtype=torch.bfloat16))

    calls = []
    monkeypatch.setattr(vocab_mod, "mxfp8_draft_head", lambda w: calls.append(("mxfp8", w)) or ("mxfp8_out", w))
    monkeypatch.setattr(vocab_mod, "nvfp4_draft_head", lambda w: calls.append(("nvfp4", w)) or ("nvfp4_out", w))
    monkeypatch.setattr(
        vocab_mod,
        "nvfp4_draft_projection",
        lambda w: calls.append(("nvfp4_proj", w)) or ("nvfp4_proj_out", w),
    )

    assert _convert_dflash_draft_head(bf16_head, None) is None
    assert _convert_dflash_draft_head(bf16_head, "mxfp8") == ("mxfp8_out", bf16_head)
    assert _convert_dflash_draft_head(bf16_head, "nvfp4") == ("nvfp4_out", bf16_head)
    assert _convert_dflash_draft_head(quantized_head, "nvfp4") == ("nvfp4_proj_out", quantized_head)
    assert calls == [("mxfp8", bf16_head), ("nvfp4", bf16_head), ("nvfp4_proj", quantized_head)]

    with pytest.raises(ValueError, match="MXFP8 draft head conversion requires BF16"):
        _convert_dflash_draft_head(fp16_head, "mxfp8")
    with pytest.raises(ValueError, match="MXFP8 draft head conversion requires BF16"):
        _convert_dflash_draft_head(quantized_head, "mxfp8")
    with pytest.raises(ValueError, match="unsupported draft head quantization"):
        _convert_dflash_draft_head(bf16_head, "fp8")
