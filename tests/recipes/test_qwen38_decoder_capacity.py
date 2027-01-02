# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder capacity and public b12x workspace planning without CUDA execution."""

from contextlib import nullcontext
from dataclasses import fields, is_dataclass, replace

import pytest
import torch

from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch
from ignition.preparation.scratch import ScratchArena
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState


@pytest.mark.parametrize("tokens", [3072, 4096, 8192])
def test_large_input_capacity_preserves_inactive_metadata(tokens):
    inputs = DecoderInputs.allocate("cpu", context=262144, tokens=tokens)
    assert inputs.token_ids.shape == (tokens,)
    assert inputs.prefill_positions.shape == (tokens, 3)
    assert inputs.vision_token_indices.shape == (tokens,)
    assert inputs.page_tables.shape == (4, 4096)
    assert torch.all(inputs.token_ids == 248044)
    assert torch.all(inputs.prefill_positions == 0)
    assert torch.all(inputs.vision_token_indices == -1)
    assert torch.all(inputs.page_tables == -1)
    assert torch.all(inputs.row_slot_ids == -1)
    assert inputs.live_rows.item() == 0
    assert torch.all(inputs.query_lengths == 0)
    assert torch.all(inputs.sample_enabled == 0)


def tensors(value):
    for field in fields(value):
        member = getattr(value, field.name)
        if is_dataclass(member):
            yield from tensors(member)
        elif member is not None:
            yield member


@pytest.mark.parametrize("lowrank", [320, 160, 80])
def test_mixer_and_layer_temporaries_preserve_live_residual_and_output(lowrank):
    scratch = DecoderScratch.allocate(128, "cpu", sample_rows=4, hyperconnection_lowrank=lowrank)
    hc = scratch.hyperconnection
    assert scratch.gdn.output.data_ptr() == scratch.qsa.output.data_ptr() == scratch.moe.output.data_ptr()
    live = (scratch.residual, hc.block_input, hc.down_and_injection, scratch.gdn.output)
    for index, tensor in enumerate(live, 1):
        tensor.fill_(index)
    for transient in (hc.normalized, hc.bottleneck, hc.gate_workspace,
                      scratch.gdn.projected_qkvz, scratch.gdn.convolved_qkv, scratch.gdn.gated,
                      scratch.qsa.projected_qkv, scratch.qsa.attended, scratch.moe.routed_output,
                      *((hc.gate_logits,) if hc.gate_logits is not None else ())):
        transient.fill_(-37)
        for index, tensor in enumerate(live, 1):
            assert tensor.eq(index).all()


@pytest.mark.parametrize("tokens", [3072, 4096, 8192])
def test_large_scratch_shapes_and_smaller_views_share_storage(tokens):
    scratch = DecoderScratch.allocate(tokens, "meta")
    assert scratch.residual.shape == (tokens, 10240)
    assert scratch.gdn.projected_qkv.shape == (tokens, 10240)
    assert scratch.qsa.selected_positions.shape == (tokens, 2051)
    assert scratch.ple.key.shape == (tokens, 10240)
    assert scratch.moe.router.ids.shape == (tokens, 10)
    assert scratch.moe.router.selected_logits.shape == (tokens, 10)
    assert scratch.sample_hidden.shape == (4, 2560)
    assert scratch.logits.shape == (4, 248320)
    for rows, sequences in ((tokens, 1), (512, 1), (16, 1), (4, 4), (1, 1)):
        view = scratch.rows(rows, sequences)
        assert view.embedding.shape == (rows, 2560)
        assert view.logits.shape == (sequences, 248320)
        for original, sliced in zip(tensors(scratch), tensors(view), strict=True):
            assert sliced._base is (original if original._base is None else original._base)
            assert sliced.storage_offset() == original.storage_offset()
            assert sliced.stride() == original.stride()
            assert sliced.dtype == original.dtype
    with pytest.raises(ValueError, match="capacity"):
        scratch.rows(tokens + 1, 1)


@pytest.mark.parametrize("tokens", [0, -1, True, 4096.0])
def test_invalid_capacities_reject_before_allocating(tokens):
    with pytest.raises(ValueError, match="capacity"):
        DecoderScratch.allocate(tokens, "meta")
    with pytest.raises(ValueError, match="capacities"):
        DecoderInputs.allocate("cpu", context=262144, tokens=tokens)


@pytest.mark.parametrize("field", ["token_ids", "prefill_positions", "vision_token_indices"])
def test_state_rejects_input_buffer_shorter_than_graph_before_preparation(field):
    inputs = DecoderInputs.allocate("cpu", context=262144, tokens=4096)
    inputs = replace(inputs, **{field: getattr(inputs, field)[:3072]})
    with pytest.raises(ValueError, match="input buffers"):
        PreparedDecoderState(inputs, None, None, tokens=4096, rows=1, mode="prefill")


@pytest.fixture
def metadata_device(monkeypatch):
    from b12x.preparation import device
    from b12x.preparation.types import DeviceIdentity

    detected = device.DetectedDevice(ordinal=0, identity=DeviceIdentity(
        vendor="nvidia", compute_capability=(12, 0), sm_count=170,
        product_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition"))
    monkeypatch.setattr(device, "detect_device", lambda *args: detected)
    monkeypatch.setattr(torch.cuda, "device", lambda *args: nullcontext())

    def forbidden(*args, **kwargs):
        pytest.fail("metadata-only workspace planning must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)


@pytest.mark.parametrize("tokens", [512, 3072, 4096, 8192, 16384])
def test_one_arena_follows_actual_public_plan_extents(metadata_device, tokens):
    from b12x.gemm import blockscaled
    from b12x.preparation import FrozenMapping
    from b12x.sequence import gdn_prefill

    recurrence = gdn_prefill.plan(gdn_prefill.Caps(device="cuda:0", max_tokens=tokens,
        max_seqs=1, max_state_slots=46, key_heads=16, value_heads=48,
        checkpoint_export=True, null_state_index=0, recurrence_policy="sequential_k1"),
        invocation=FrozenMapping({"a_log_dtype": "float32", "dt_bias_dtype": "bfloat16",
                                  "state_indices_dtype": "int64"}))
    plans = [recurrence]
    for input_width, output_width in ((2560, 48), (2560, 512), (2560, 640),
            (2560, 1280), (2560, 6144), (2560, 10240), (2560, 12288),
            (2560, 96), (2560, 13312), (2560, 16384),
            (6144, 2560), (640, 2560)):
        query = blockscaled.BlockscaledQuery(recipe="mxfp8", num_tokens=tokens,
            in_features=input_width, padded_in_features=input_width, out_features=output_width,
            activation_mode="quantized", output_mode="provided", workspace_form="provided",
            workspace_nbytes=None)
        plans.append(blockscaled.plan(query))
    required = [plan.memory_requirements().scratch_nbytes for plan in plans]
    arena = ScratchArena("meta")
    for nbytes in required:
        arena.reserve(nbytes)
    assert arena.nbytes == (max(required) + 255) // 256 * 256
    assert arena.nbytes < sum((n + 255) // 256 * 256 for n in required)
    if tokens >= 3072:
        assert required[0] > 64 << 20
    arena.freeze()
    for nbytes in required:
        assert arena.reserve(nbytes) is arena.tensor


@pytest.mark.parametrize("world", (2, 4))
def test_rank_scratch_keeps_residuals_replicated_and_projects_local_heads(world):
    scratch = DecoderScratch.allocate(128, "meta", sample_rows=8, world_size=world)
    view = scratch.rows(7, 2)
    assert view.residual.shape == (7, 10240)
    assert view.hidden.shape == (7, 2560)
    assert view.gdn.recurrence.shape == (7, 6144 // world)
    assert view.qsa.query.shape == (7, 24 // world, 256)
    assert view.qsa.key.shape == (7, 1, 256)
    assert view.logits.shape == (2, 248320)
    assert view.local_logits.shape == (2, 248320 // world)
    assert view.moe.shared.intermediate.shape == (7, 640 // world)


@pytest.mark.parametrize("reserve_sms", [0, 2])
def test_qwen38_moe_forwards_reserve_sms(monkeypatch, reserve_sms):
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38 import moe as qmoe

    captured = {}

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.plan = object()

    class _StubExperts(_StubOp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["reserve_sms"] = kwargs.get("reserve_sms")

    monkeypatch.setattr(qmoe, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(qmoe, "PreparedRouter", _StubOp)
    monkeypatch.setattr(qmoe, "PreparedSharedExpert", _StubOp)
    monkeypatch.setattr(qmoe, "PreparedRoutedExperts", _StubExperts)

    source = torch.empty((2048, 2560), dtype=torch.bfloat16, device="meta")
    scratch = qmoe.QwenMoeScratch.allocate(2048, "meta", intermediate=320)
    weights = SimpleNamespace(
        router=torch.empty((512, 2560), dtype=torch.bfloat16, device="meta"),
        experts=SimpleNamespace(num_experts=512, hidden_size=2560, intermediate_size=320),
        shared=SimpleNamespace(),
        experts_a4_prefill=False,
    )
    qmoe.PreparedQwenMoe(
        source, weights, session=None, name="test.moe", scratch=scratch, prefill=True,
        reserve_sms=reserve_sms,
    )
    assert captured["reserve_sms"] == reserve_sms


def test_qwen38_moe_shard_source_geometry_and_validation(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38 import moe as qmoe

    captured = {}

    class _StubRouterProj:
        def __init__(self, inp, weight, out, **kwargs):
            self.plan = object()
            captured["router_proj_rows"] = (inp.shape[0], out.shape[0])

    class _StubRouter:
        def __init__(self, logits, scratch, **kwargs):
            self.plan = object()
            captured["router_rows"] = (logits.shape[0], scratch.ids.shape[0])
            captured["router_num_valid_tokens"] = kwargs.get("num_valid_tokens")

    class _StubShared:
        def __init__(self, src, weights, **kwargs):
            self.plan = object()
            captured["shared_rows"] = src.shape[0]
            captured["gate_source_rows"] = None if kwargs.get("gate_source") is None else kwargs["gate_source"].shape[0]

    class _StubExperts:
        def __init__(self, src, *args, **kwargs):
            self.plan = object()
            captured["experts_rows"] = src.shape[0]

    monkeypatch.setattr(qmoe, "UnquantizedProjection", _StubRouterProj)
    monkeypatch.setattr(qmoe, "PreparedRouter", _StubRouter)
    monkeypatch.setattr(qmoe, "PreparedSharedExpert", _StubShared)
    monkeypatch.setattr(qmoe, "PreparedRoutedExperts", _StubExperts)

    source = torch.empty((2048, 2560), dtype=torch.bfloat16, device="meta")
    shard_source = torch.empty((1024, 2560), dtype=torch.bfloat16, device="meta")
    scratch = qmoe.QwenMoeScratch.allocate(2048, "meta", intermediate=320)
    weights = SimpleNamespace(
        router=torch.empty((512, 2560), dtype=torch.bfloat16, device="meta"),
        experts=SimpleNamespace(num_experts=512, hidden_size=2560, intermediate_size=320),
        shared=SimpleNamespace(),
        experts_a4_prefill=False,
    )
    qmoe.PreparedQwenMoe(
        source, weights, session=None, name="test.moe", scratch=scratch, prefill=True,
        shard_source=shard_source,
    )
    assert captured == {
        "router_proj_rows": (1024, 1024),
        "router_rows": (1024, 1024),
        "router_num_valid_tokens": None,
        "shared_rows": 2048,
        "gate_source_rows": 1024,
        "experts_rows": 2048,
    }

    shard_valid = torch.empty((1,), dtype=torch.int32, device="meta")
    qmoe.PreparedQwenMoe(
        source, weights, session=None, name="test.moe", scratch=scratch, prefill=True,
        shard_source=shard_source, num_valid_tokens=shard_valid,
    )
    assert captured["router_num_valid_tokens"] is shard_valid
    with pytest.raises(ValueError, match="shard source"):
        qmoe.PreparedQwenMoe(
            source, weights, session=None, name="test.moe", scratch=scratch, prefill=True,
            shard_source=torch.empty((4096, 2560), dtype=torch.bfloat16, device="meta"),
        )


def test_row_shard_functional_rejects_unfitted_post_init_residual_output(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.components import collectives
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder

    class _Noop:
        def functional(self, **kwargs):
            return self

    decoder = object.__new__(PreparedDecoder)
    decoder._functional_requested = False
    decoder.state = _Noop()
    decoder.embedding = _Noop()
    decoder.embedding_injection = None
    decoder.layers = []
    decoder.reductions = ()
    decoder.pipelined_reductions = ()
    decoder._tail_reductions = ()
    decoder.ple = _Noop()
    decoder.final_mixer = None
    decoder.row_shard_dma = True
    decoder.residual_output = torch.empty((4096, 10240), dtype=torch.bfloat16, device="meta")
    decoder.final_res_gather_a = None
    decoder.final_res_gather_b = None
    decoder._single_row_residual = True
    decoder.shard_tokens = 1024
    decoder.half_tokens = 2048
    decoder._runtime = object()
    decoder._coordinator = None
    decoder._name = "test_dec"
    decoder.scratch = SimpleNamespace(residual=torch.empty((4096, 10240), dtype=torch.bfloat16, device="meta"))

    fits_calls = []
    monkeypatch.setattr(
        collectives.PreparedChunkedGatherShards,
        "fits",
        staticmethod(lambda rt, src, dst: fits_calls.append((rt, tuple(src.shape), tuple(dst.shape))) or False),
    )

    with pytest.raises(ValueError, match="PreparedChunkedGatherShards does not fit"):
        decoder.functional(session=None)
    assert fits_calls == [(decoder._runtime, (1024, 10240), (2048, 10240))]
    assert decoder._single_row_residual is True
    assert decoder.final_res_gather_a is None and decoder.final_res_gather_b is None


@pytest.mark.parametrize(
    "hidden_size,num_experts,top_k,intermediate,expected_packed_cols",
    [(2560, 512, 10, 320, 2624), (2048, 256, 8, 256, 2112)],
)
def test_qwen_geometry_ffn_shard_packing_and_moe_shard_source(
    monkeypatch, hidden_size, num_experts, top_k, intermediate, expected_packed_cols,
):
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.qwen38 import moe as qmoe
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.plan = object()

    monkeypatch.setattr(qmoe, "UnquantizedProjection", _StubOp)
    monkeypatch.setattr(qmoe, "PreparedRouter", _StubOp)
    monkeypatch.setattr(qmoe, "PreparedSharedExpert", _StubOp)
    monkeypatch.setattr(qmoe, "PreparedRoutedExperts", _StubOp)

    source = torch.empty((16, hidden_size), dtype=torch.bfloat16, device="meta")
    shard_source = torch.empty((8, hidden_size), dtype=torch.bfloat16, device="meta")
    scratch = qmoe.QwenMoeScratch.allocate(
        16, "meta", intermediate=intermediate, hidden_size=hidden_size, num_experts=num_experts, top_k=top_k,
    )
    weights = SimpleNamespace(
        router=torch.empty((num_experts, hidden_size), dtype=torch.bfloat16, device="meta"),
        experts=SimpleNamespace(num_experts=num_experts, hidden_size=hidden_size, intermediate_size=intermediate),
        shared=SimpleNamespace(),
        experts_a4_prefill=False,
    )
    prepared = qmoe.PreparedQwenMoe(
        source, weights, session=None, name="test.moe", scratch=scratch, prefill=True,
        shard_source=shard_source,
    )
    assert (prepared.hidden_size, prepared.top_k) == (hidden_size, top_k)

    # Verify _prepare_ffn_shard and _run_ffn_gathered round-trip exact payloads for both geometries.
    mixed_shard = torch.randn((4, hidden_size), dtype=torch.bfloat16)
    expected_ids = torch.randint(0, num_experts, (4, top_k), dtype=torch.int32)
    expected_weights = torch.randn((4, top_k), dtype=torch.float32)
    expected_gate = torch.randn((4, 1), dtype=torch.bfloat16)
    unpacked = {}

    class _StubMoe:
        def __init__(self):
            self.hidden_size = hidden_size
            self.top_k = top_k

        def route_shard_runtime(self, x):
            assert x is mixed_shard
            return expected_ids, expected_weights, expected_gate

        def run_gathered_runtime(self, mixed_full, route_ids, route_weights, gate_full):
            unpacked["mixed"] = mixed_full
            unpacked["ids"] = route_ids
            unpacked["weights"] = route_weights
            unpacked["gate"] = gate_full
            return mixed_full

    stub_moe = _StubMoe()
    packed = PreparedDecoder._prepare_ffn_shard(stub_moe, mixed_shard)
    assert packed.shape == (4, expected_packed_cols)
    assert packed.shape[1] % 32 == 0
    PreparedDecoder._run_ffn_gathered(stub_moe, packed)
    assert torch.equal(unpacked["mixed"], mixed_shard)
    assert torch.equal(unpacked["ids"], expected_ids)
    assert torch.equal(unpacked["weights"], expected_weights)
    assert torch.equal(unpacked["gate"], expected_gate)


def test_prepared_gdn_finish_sequence_runtime_uses_geometry_widths_when_partitioned():
    from types import SimpleNamespace
    from hyperflare_recipes.components.gated_delta import PreparedGDN

    gdn = object.__new__(PreparedGDN)
    gdn._has_partitions = True
    gdn.conv_dim, gdn.v_dim, gdn.qkvz_dim, gdn.ba_dim = 8192, 4096, 12288, 64
    seen = {}

    class _Seq:
        def _functional_sequence(self, part_projected, part_z, part_a, part_b, *, records=None, metadata=None):
            seen["shapes"] = (
                tuple(part_projected.shape), tuple(part_z.shape),
                tuple(part_a.shape), tuple(part_b.shape),
            )
            return torch.zeros((part_projected.shape[0], 4096), dtype=torch.bfloat16), None

    part = SimpleNamespace(mode="prefill", metadata=object(), gather=lambda x: x)
    gdn.partitions = SimpleNamespace(parts=(part,), combine=lambda outs: outs[0])
    gdn.sequences_by_role = (_Seq(),)
    gdn.projections = {"out_proj": lambda gated: gated}

    projected = torch.zeros((4, 8192), dtype=torch.bfloat16)
    z = torch.zeros((4, 4096), dtype=torch.bfloat16)
    a = torch.zeros((4, 32), dtype=torch.bfloat16)
    b = torch.zeros((4, 32), dtype=torch.bfloat16)
    ba = torch.cat((b, a), dim=-1)
    out = gdn.finish_sequence_runtime(projected, z, a, b, ba=ba)
    assert out.shape == (4, 4096)
    assert seen["shapes"] == ((4, 8192), (4, 4096), (4, 32), (4, 32))


@pytest.mark.parametrize(
    "flag,match",
    [
        ("last_layer_cache_only", "cache-only final layer"),
        ("last_layer_single_row_tail", "single-row final layer"),
    ],
)
def test_functional_rejects_post_init_residual_output_on_pruned_last_layer(flag, match):
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder

    decoder = object.__new__(PreparedDecoder)
    decoder._functional_requested = False
    decoder.residual_output = torch.empty((64, 10240), dtype=torch.bfloat16, device="meta")
    decoder.last_layer_cache_only = flag == "last_layer_cache_only"
    decoder.last_layer_single_row_tail = flag == "last_layer_single_row_tail"

    with pytest.raises(ValueError, match=match):
        decoder.functional(session=None)
    assert decoder._functional_requested is False


def test_context_capture_reduce_rejects_compressed_or_unfitted_dma_and_falls_back(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.components import collectives
    from hyperflare_recipes.recipes.qwen38.decoder import (
        PreparedDecoder,
        _allreduce_accepts,
        _chunked_allreduce_accepts,
    )

    class _FakeRuntime:
        def __init__(self, *, wire_mode="bf16", min_bytes=0, max_bytes=1 << 30):
            self.wire_mode = wire_mode
            self.min_bytes = min_bytes
            self.max_bytes = max_bytes

        def should_allreduce(self, tensor):
            nbytes = tensor.numel() * tensor.element_size()
            return self.min_bytes <= nbytes <= self.max_bytes

    # Compressed wire mode is rejected for lossless reductions and context capture.
    compressed = _FakeRuntime(wire_mode="fp8-ring")
    lossless = _FakeRuntime(wire_mode="bf16")
    row = torch.empty((1, 10240), dtype=torch.bfloat16, device="meta")
    assert _allreduce_accepts(compressed, row) is False
    assert _allreduce_accepts(lossless, row) is True
    assert _chunked_allreduce_accepts(compressed, torch.empty((16, 2560), dtype=torch.bfloat16, device="meta")) is False

    # Trailing remainder chunk below min_bytes must reject the DMA runtime even when the first chunk fits.
    from b12x.comm import pcie

    class _FakeDma(_FakeRuntime):
        pass

    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDma)
    row_bytes = 2560 * 2
    dma_bad_tail = _FakeDma(wire_mode="bf16", min_bytes=4 * row_bytes, max_bytes=8 * row_bytes)
    # 9 rows split as 8 + 1 -> 1-row remainder < 4 rows min_bytes.
    ctx_9 = torch.empty((9, 2560), dtype=torch.bfloat16, device="meta")
    assert dma_bad_tail.should_allreduce(ctx_9[:8]) is True
    assert _chunked_allreduce_accepts(dma_bad_tail, ctx_9) is False

    class _Noop:
        def functional(self, **kwargs):
            return self

    selected = []

    class _StubChunked:
        def __init__(self, src, dst, *, runtime, **kwargs):
            selected.append(runtime)

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(collectives, "PreparedChunkedAllReduce", _StubChunked)

    def make_decoder(rt, barrier_rt):
        dec = object.__new__(PreparedDecoder)
        dec._functional_requested = False
        dec.residual_output = None
        dec.last_layer_cache_only = False
        dec.last_layer_single_row_tail = False
        dec.state = _Noop()
        dec.embedding = _Noop()
        dec.embedding_injection = None
        dec.layers = []
        dec.reductions = ()
        dec.pipelined_reductions = ()
        dec._tail_reductions = ()
        dec.ple = _Noop()
        dec.final_mixer = None
        dec.lm_head = None
        dec.sampler = None
        dec.row_shard_dma = True
        dec.final_hidden_gather_a = dec.final_hidden_gather_b = None
        dec.final_res_gather_a = dec.final_res_gather_b = None
        dec.final_row_reduce = None
        dec._single_row_final_mixer = False
        dec._single_row_residual = False
        dec.context_layers = (1, 2, 3)
        dec.capture_mixed_input = False
        dec.context_capture = SimpleNamespace(shape=(3, 2560 * 3), device=torch.device("meta"), functional=lambda: None)
        dec._runtime = rt
        dec._barrier_runtime = barrier_rt
        dec._coordinator = None
        dec._name = "test_ctx"
        return dec

    # Compressed DMA falls back to lossless barrier_runtime.
    make_decoder(compressed, lossless).functional(session=None)
    assert selected == [lossless]

    # DMA with unfitted remainder chunk also falls back to lossless barrier_runtime.
    selected.clear()
    make_decoder(dma_bad_tail, lossless).functional(session=None)
    assert selected == [lossless]

    # When neither runtime can run a lossless chunked all-reduce, raise explicitly.
    with pytest.raises(ValueError, match="eligible lossless reduction runtime"):
        make_decoder(compressed, None).functional(session=None)


@pytest.mark.parametrize("cap,expect_replicated", [((12, 0), True), ((12, 1), False), ((10, 3), False)])
def test_qwen_replicated_row_shard_weights_gated_to_sm120(monkeypatch, cap, expect_replicated):
    from types import SimpleNamespace
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.moe import QwenMoeWeights, SharedExpertWeights
    from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cap)

    replicated_calls = []
    monkeypatch.setattr(
        SharedExpertWeights,
        "load",
        classmethod(lambda cls, loader, layer, *, gate=None: SimpleNamespace(gate="gate_w" if gate is None else gate)),
    )
    monkeypatch.setattr(
        SharedExpertWeights,
        "load_replicated",
        classmethod(
            lambda cls, loader, layer, *, gate=None: (
                replicated_calls.append((layer, gate)) or SimpleNamespace(replicated=True, gate=gate)
            )
        ),
    )
    fake_loader = SimpleNamespace(
        device=torch.device("cuda", 0),
        shard=TensorParallelShard(0, 2),
        force_moe_decode_a16=True,
        quantization={
            f"model.language_model.layers.{layer}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
            for layer in (0, 1)
        },
        load_tensor=lambda name, *, temporary=False: f"tensor:{name}",
        load_experts=lambda layer, scale_scratch=None: f"experts:{layer}",
    )
    moe_w = QwenMoeWeights.load(fake_loader, 1)
    assert (moe_w.shared_replicated is not None) is expect_replicated
    assert len(replicated_calls) == int(expect_replicated)

    # Layer 0 never loads replicated shared_expert even on SM120.
    moe_w0 = QwenMoeWeights.load(fake_loader, 0)
    assert moe_w0.shared_replicated is None

    gdn_loader = object.__new__(QwenWeightLoader)
    gdn_loader.geometry = QWEN38_GEOMETRY
    gdn_loader.shard = TensorParallelShard(0, 2)
    gdn_loader.device = torch.device("cuda", 0)
    gdn_loader.load_linear_group = lambda names, row_ranges=None: ("group", names, row_ranges)
    gdn_loader.load_linear = lambda name, columns=None: ("linear", name, columns)
    gdn_loader.linear_format = lambda name: "bfloat16"
    gdn_projs = gdn_loader.load_gdn_projections("model.language_model.layers.1.linear_attn")
    assert ("in_proj_ba_replicated" in gdn_projs) is expect_replicated


def test_qwen_replicated_row_shard_fail_closed_gates(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN38_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.moe import PreparedQwenMoe, QwenMoeWeights, SharedExpertWeights
    from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    monkeypatch.setattr(
        SharedExpertWeights,
        "load",
        classmethod(lambda cls, loader, layer, *, gate=None: SimpleNamespace(gate="gate_w" if gate is None else gate)),
    )
    replicated_calls = []
    monkeypatch.setattr(
        SharedExpertWeights,
        "load_replicated",
        classmethod(
            lambda cls, loader, layer, *, gate=None: (
                replicated_calls.append(layer) or SimpleNamespace(replicated=True, gate=gate)
            )
        ),
    )

    def make_moe_loader(*, device=torch.device("cuda", 0), world=2, a16=True):
        return SimpleNamespace(
            geometry=QWEN38_GEOMETRY,
            device=device,
            shard=TensorParallelShard(0, world),
            force_moe_decode_a16=a16,
            quantization={
                f"model.language_model.layers.{layer}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
                for layer in (0, 1)
            },
            load_tensor=lambda name, *, temporary=False: f"tensor:{name}",
            load_experts=lambda layer, scale_scratch=None: f"experts:{layer}",
        )

    # Tiered MoE offload disables shared_replicated even on SM120.
    tiered = SimpleNamespace(load_or_ingest=lambda layer, fn, device=None: f"tiered:{layer}")
    assert QwenMoeWeights.load(make_moe_loader(), 1, tiered_packer=tiered).shared_replicated is None
    # force_moe_decode_a16=False disables shared_replicated.
    assert QwenMoeWeights.load(make_moe_loader(a16=False), 1).shared_replicated is None
    # TP1 disables shared_replicated.
    assert QwenMoeWeights.load(make_moe_loader(world=1), 1).shared_replicated is None
    # CPU device disables shared_replicated.
    assert QwenMoeWeights.load(make_moe_loader(device=torch.device("cpu")), 1).shared_replicated is None
    # Explicit include_replicated_shared=False disables shared_replicated.
    assert QwenMoeWeights.load(make_moe_loader(), 1, include_replicated_shared=False).shared_replicated is None
    assert replicated_calls == []

    # SharedExpertWeights.load_replicated rejects invalid layer indices.
    monkeypatch.undo()
    bound_loader = make_moe_loader()
    for bad_layer in (-1, QWEN38_GEOMETRY.num_hidden_layers, True):
        with pytest.raises(ValueError, match="decoder layer"):
            SharedExpertWeights.load_replicated(bound_loader, bad_layer)

    # PreparedQwenMoe.local_shared_runtime raises RuntimeError when local_shared is None.
    stub_moe = object.__new__(PreparedQwenMoe)
    stub_moe.local_shared = None
    with pytest.raises(RuntimeError, match="local_shared_runtime"):
        stub_moe.local_shared_runtime(torch.zeros((4, 2560), dtype=torch.bfloat16))

    # load_gdn_projections fail-closed gates: TP1, CPU, non-BF16 ba_formats, include_replicated_ba=False.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))

    def make_gdn_loader(*, device=torch.device("cuda", 0), world=2, ba_fmt="bfloat16"):
        ldr = object.__new__(QwenWeightLoader)
        ldr.geometry = QWEN38_GEOMETRY
        ldr.shard = TensorParallelShard(0, world)
        ldr.device = device
        ldr.load_linear_group = lambda names, row_ranges=None: ("group", names, row_ranges)
        ldr.load_linear = lambda name, columns=None: ("linear", name, columns)
        ldr.linear_format = lambda name: ba_fmt
        return ldr

    prefix = "model.language_model.layers.1.linear_attn"
    assert "in_proj_ba_replicated" not in make_gdn_loader(world=1).load_gdn_projections(prefix)
    assert "in_proj_ba_replicated" not in make_gdn_loader(device=torch.device("cpu")).load_gdn_projections(prefix)
    assert "in_proj_ba_replicated" not in make_gdn_loader(ba_fmt="mxfp8").load_gdn_projections(prefix)
    assert "in_proj_ba_replicated" not in make_gdn_loader().load_gdn_projections(prefix, include_replicated_ba=False)
    assert "in_proj_ba_replicated" in make_gdn_loader().load_gdn_projections(prefix, include_replicated_ba=True)


def test_ba_col_offset_i32_host_validation():
    from hyperflare_recipes.recipes.qwen38.decoder import _ba_col_offset_i32

    assert _ba_col_offset_i32(0, 2, 96) == 0
    assert _ba_col_offset_i32(1, 2, 96) == 24
    assert _ba_col_offset_i32(0, 2, 64) == 0
    assert _ba_col_offset_i32(1, 2, 64) == 16
    assert _ba_col_offset_i32(3, 4, 64) == 24

    for args in (
        (-1, 2, 96),
        (2, 2, 96),
        (0, 2, 94),
        (0, 3, 94),
        (0, 0, 96),
        (0, 2, 0),
        (True, 2, 96),
    ):
        with pytest.raises(ValueError):
            _ba_col_offset_i32(*args)


def test_row_shard_mixed_input_context_capture_plumbing(monkeypatch):
    from types import SimpleNamespace

    from hyperflare_recipes.components import dflash2, row_shard_pack
    from hyperflare_recipes.recipes.qwen38.decoder import PreparedDecoder, _RowShardAttPack

    enabled: list[int] = []

    def _make_hc(idx: int, *, emit_bf16: bool = True):
        def _enable():
            enabled.append(idx)

        def _mix(res_sh, norm_sh):
            return res_sh + 1, torch.full((res_sh.shape[0], 4), float(idx), dtype=torch.bfloat16)

        def _mix_packed(res_sh, norm_sh, *, pack_bf16_cols: int):
            bf16 = (res_sh + 2) if emit_bf16 else None
            packed = torch.full((res_sh.shape[0], pack_bf16_cols), float(idx), dtype=torch.bfloat16)
            inj = torch.full((res_sh.shape[0], 4), float(idx), dtype=torch.bfloat16)
            return bf16, inj, packed

        return SimpleNamespace(
            enable_bf16_with_mxfp8=_enable,
            mix_runtime=_mix,
            mix_runtime_mxfp8_packed=_mix_packed,
        )

    def _make_attn():
        return SimpleNamespace(project_ba_shard_runtime=lambda x: x[:, :2] * 3)

    dec = object.__new__(PreparedDecoder)
    dec.geometry = SimpleNamespace(hidden_size=4, dflash_capture_mixed_input=True)
    dec.last_layer_cache_only = False
    dec.last_layer_single_row_tail = False
    dec.row_shard_dma = True
    dec.row_shard_att_pack = [
        _RowShardAttPack(mode="bf16", pack_cols=0),
        _RowShardAttPack(mode="mxfp8", pack_cols=6),
        _RowShardAttPack(mode="mxfp8_ba", pack_cols=8),
        _RowShardAttPack(mode="mxfp8", pack_cols=6),
        _RowShardAttPack(mode="bf16", pack_cols=0),
    ]
    dec.layers = [
        (_make_hc(0), _make_attn(), None, None),
        (_make_hc(1, emit_bf16=True), _make_attn(), None, None),
        (_make_hc(2, emit_bf16=True), _make_attn(), None, None),
        (_make_hc(3, emit_bf16=False), _make_attn(), None, None),
        (_make_hc(4), _make_attn(), None, None),
    ]

    # Final-layer tap validation fails before enabling BF16 emission on earlier tapped layers.
    bad_draft = SimpleNamespace(target_layers=(0, 4), attention=SimpleNamespace(window=16))
    with pytest.raises(ValueError, match="following decoder layer"):
        dec.capture_context(None, bad_draft)
    assert enabled == []

    class _StubContextCapture:
        def __init__(self, metadata, width, window, *, compact_prefill=False):
            self.shape = (4, width)
            self.device = torch.device("cpu")

    monkeypatch.setattr(dflash2, "PreparedContextCapture", _StubContextCapture)
    draft = SimpleNamespace(target_layers=(0, 1, 3), attention=SimpleNamespace(window=16))
    dec.capture_context(None, draft)
    # Only tap 0 -> layer 1 has mode == "mxfp8"; tap 1 -> layer 2 is "mxfp8_ba", tap 3 -> layer 4 is "bf16",
    # and untapped layer 3 ("mxfp8") remains untouched.
    assert enabled == [1]

    monkeypatch.setattr(
        row_shard_pack, "write_extra_into_packed_mxfp8", lambda packed, extra, *, hidden: packed + 10
    )
    res_sh = torch.arange(8, dtype=torch.bfloat16).view(2, 4)
    send_bf16, _, ctx_bf16 = dec._mix_att_shard(0, res_sh, None)
    assert send_bf16 is ctx_bf16 and torch.equal(ctx_bf16, res_sh + 1)

    send_mxfp8, _, ctx_mxfp8 = dec._mix_att_shard(1, res_sh, None)
    assert send_mxfp8.shape == (2, 6) and torch.equal(ctx_mxfp8, res_sh + 2)

    send_ba, _, ctx_ba = dec._mix_att_shard(2, res_sh, None)
    assert send_ba.shape == (2, 8) and torch.all(send_ba == 12) and torch.equal(ctx_ba, res_sh + 2)

    send_untapped, _, ctx_untapped = dec._mix_att_shard(3, res_sh, None)
    assert send_untapped.shape == (2, 6) and ctx_untapped is None

    dec.shard_tokens = 2
    dec.half_tokens = 2
    dec.shard_rows_a = torch.tensor([0, 1], dtype=torch.int64)
    dec.shard_rows_b = torch.tensor([2, 3], dtype=torch.int64)
    slots: dict[int, torch.Tensor] = {}
    dec._capture_mixed_att_shard((None, None, None), slots, 0, res_sh + 2, res_sh + 5)
    assert torch.equal(slots[0], torch.cat((res_sh + 2, res_sh + 5), dim=0))
    dec._capture_mixed_att_shard((None, None, None), slots, 2, None, None)
    assert 2 not in slots
    with pytest.raises(RuntimeError, match="BF16 mixed output"):
        dec._capture_mixed_att_shard((None, None, None), slots, 0, None, res_sh)
    dec.capture_mixed_input = False
    dec._capture_mixed_att_shard((None, None, None), slots, 0, None, None)
