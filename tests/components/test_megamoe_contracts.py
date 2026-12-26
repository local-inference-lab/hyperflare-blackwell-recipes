# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract checks for MegaMoE placement, weight layouts, staging and validation."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.delivered_fp8_projection import DeliveredFP8Projection
from hyperflare_recipes.components.expert_placement import ExpertPlacement, PrefillExpertStaging
from hyperflare_recipes.components.megamoe import (
    CONTRACT as MEGAMOE_CONTRACT,
    MegaMoeGeometry,
    MegaMoeQuery,
    PreparedMegaMoe,
    _max_prefill_sparse_bounds,
    _stage_constants,
    _tiered_block_m,
    _validate_inputs,
    _validate_weights,
)
from hyperflare_recipes.components.megamoe_kernel.inputs import prepare_megamoe_inputs
from hyperflare_recipes.components.megamoe_staging import (
    CONTRACT as STAGE_CONTRACT,
    StageQuery,
)
from hyperflare_recipes.components.megamoe_tiers import MegaMoeHostTier, MegaMoeLayerLayout
from hyperflare_recipes.components.megamoe_weights import (
    MegaMoeWeights,
    allocate_mxfp4_weights,
    mxfp4_weight_layouts,
)


def test_prefill_expert_staging_validation_and_serialization():
    default = PrefillExpertStaging()
    assert default.to_dict() == {"min_rows": 1024, "min_cold_experts": 8}
    custom = PrefillExpertStaging(min_rows=256, min_cold_experts=4)
    assert custom.to_dict() == {"min_rows": 256, "min_cold_experts": 4}
    for kwargs in (
        {"min_rows": 0},
        {"min_rows": -1},
        {"min_cold_experts": 0},
        {"min_rows": True},
        {"min_cold_experts": 2.0},
    ):
        with pytest.raises(ValueError, match="positive integers"):
            PrefillExpertStaging(**kwargs)


def test_expert_placement_coverage_copies_and_rejections():
    disjoint = ExpertPlacement(experts=4, host=(0, 1), hbm=(2, 3))
    assert disjoint.physical_rows == 4
    assert disjoint.to_dict() == {"experts": 4, "host": [0, 1], "hbm": [2, 3]}

    cached = ExpertPlacement(experts=4, host=(0, 1), hbm=(2, 3, 0))
    assert cached.physical_rows == 5
    assert cached.to_dict() == {"experts": 4, "host": [0, 1], "hbm": [2, 3, 0]}

    hbm_only = ExpertPlacement(experts=2, host=(), hbm=(1, 0))
    assert hbm_only.physical_rows == 2

    for args in (
        (0, (), ()),
        (True, (), (0,)),
        (4, [0, 1], (2, 3)),
        (4, (0, 1), [2, 3]),
        (4, (0, 1, 2, 3), ()),
        (4, (0, 0), (1, 2, 3)),
        (4, (0, 1), (2, 3, 3)),
        (4, (0, 1), (2,)),
        (4, (0, 1), (2, 4)),
        (4, (0, 1), (2, True)),
    ):
        with pytest.raises(ValueError, match="complete canonical coverage"):
            ExpertPlacement(*args)


def test_megamoe_geometry_and_query_encoding():
    geometry = MegaMoeGeometry(experts=8, capacity=256, top_k=6, hidden=5120, intermediate=2304, shared_experts=1)
    assert geometry.shared_experts == 1
    assert MegaMoeGeometry(experts=4, capacity=16, top_k=4, hidden=128, intermediate=128, shared_experts=0).top_k == 4

    for args in (
        (0, 16, 1, 128, 128, 0),
        (4, 0, 1, 128, 128, 0),
        (4, 16, 5, 128, 128, 0),
        (4, 16, 2, 192, 128, 0),
        (4, 16, 2, 128, 64, 0),
        (4, 16, 2, 128, 128, 3),
        (4, 16, True, 128, 128, 0),
    ):
        with pytest.raises(ValueError, match="128-aligned widths"):
            MegaMoeGeometry(*args)

    assert MegaMoeGeometry(4, 16, 2, 128, 128, 2).shared_experts == 2
    assert MegaMoeGeometry(4, 16, 2, 8192, 4096, 0, activation="relu2", l1_only_sparse=True).l1_only_sparse is True
    for bad_hidden, bad_inter in ((128, 4096), (8192, 128), (128, 128)):
        with pytest.raises(ValueError, match="hidden=8192, intermediate=4096, and top_k <= 8"):
            MegaMoeGeometry(4, 16, 2, bad_hidden, bad_inter, 0, activation="relu2", l1_only_sparse=True)
    with pytest.raises(ValueError, match="top_k <= 8"):
        MegaMoeGeometry(16, 16, 9, 8192, 4096, 0, activation="relu2", l1_only_sparse=True)

    query = MegaMoeQuery(
        rows=64,
        experts=8,
        capacity=256,
        top_k=6,
        hidden=5120,
        intermediate=2304,
        shared_experts=1,
        x_sf_stride=[1, 256],
        shared_sf_stride=[1, 256],
        shared_block_m=64,
        clamp=10.0,
        host_rows=4,
        host_lane_clusters=4,
    )
    assert query.x_sf_stride == (1, 256)
    assert query.shared_sf_stride == (1, 256)
    encoded = MEGAMOE_CONTRACT.encode_query(query)
    assert MegaMoeQuery(**dict(encoded)) == query
    constants = _stage_constants(query)
    assert constants[-6:] == (8, 128, 32, 8, 64, True)


def test_stage_query_validation_and_encoding():
    query = StageQuery(rows=4, words=[1024, 64, 512, 32], min_cold=2)
    assert query.words == (1024, 64, 512, 32)
    encoded = STAGE_CONTRACT.encode_query(query)
    assert StageQuery(**dict(encoded)) == query
    two_plane = StageQuery(rows=4, words=(1024, 0, 512, 0), min_cold=2)
    assert two_plane.words == (1024, 0, 512, 0)

    assert StageQuery(rows=4, words=(1024, 0, 512, 0), min_cold=1).words == (1024, 0, 512, 0)

    for args in (
        (0, (1, 1, 1, 1), 1),
        (True, (1, 1, 1, 1), 1),
        (4, (1, 1, 1), 1),
        (4, (0, 0, 0, 0), 1),
        (4, (1, -1, 1, 1), 1),
        (4, (1, True, 1, 1), 1),
        (4, (1, 1, 1, 1), 0),
        (4, (1, 1, 1, 1), 5),
        (4, (1, 1, 1, 1), True),
    ):
        with pytest.raises(ValueError, match=r"four nonnegative row extents \(at least one positive\)"):
            StageQuery(*args)


def test_mxfp4_weight_layouts_and_weight_validation():
    layouts = mxfp4_weight_layouts(count=4, hidden=256, intermediate=128)
    assert layouts == (
        ((4, 256, 128), torch.int8, (256 * 128, 128, 1)),
        ((4, 256, 2), torch.int32, (256 * 2, 1, 256)),
        ((4, 256, 64), torch.int8, (256 * 64, 64, 1)),
        ((4, 256, 1), torch.int32, (256 * 1, 1, 256)),
    )
    for args in ((0, 128, 128), (2, 192, 128), (2, 128, 64), (True, 128, 128)):
        with pytest.raises(ValueError, match="positive rows and 128-aligned widths"):
            mxfp4_weight_layouts(*args)

    geometry = MegaMoeGeometry(experts=4, capacity=16, top_k=2, hidden=256, intermediate=128, shared_experts=1)
    routed = allocate_mxfp4_weights(4, 256, 128, device="cpu")
    _validate_weights(routed, geometry, shared=False)

    # Row-major scales must be rejected because DeepGEMM expects MN-major UTCCP strides.
    bad_scales = MegaMoeWeights(
        (routed.gate_up[0], torch.empty_like(routed.gate_up[1], memory_format=torch.contiguous_format)),
        routed.down,
    )
    with pytest.raises(ValueError, match="MN-major UTCCP scales"):
        _validate_weights(bad_scales, geometry, shared=False)

    shared = MegaMoeWeights(
        (torch.empty((256, 256), dtype=torch.float8_e4m3fn),
         torch.empty_strided((256, 2), (1, 256), dtype=torch.int32)),
        (torch.empty((256, 128), dtype=torch.float8_e4m3fn),
         torch.empty_strided((256, 1), (1, 256), dtype=torch.int32)),
    )
    _validate_weights(shared, geometry, shared=True)

    source = torch.zeros((8, 256), dtype=torch.bfloat16)
    ids = torch.zeros((8, 2), dtype=torch.int32)
    probabilities = torch.full((8, 2), 0.5, dtype=torch.float32)
    padding = torch.zeros(8, dtype=torch.bool)
    _validate_inputs(source, ids, probabilities, padding, geometry, torch.device("cpu"), 8)
    with pytest.raises(ValueError, match="prepared contiguous"):
        _validate_inputs(source.float(), ids, probabilities, padding, geometry, torch.device("cpu"), 8)
    with pytest.raises(ValueError, match="prepared contiguous"):
        _validate_inputs(source, ids.long(), probabilities, padding, geometry, torch.device("cpu"), 8)


def test_host_tier_copy_weights_and_layer_layout_validation():
    tier = object.__new__(MegaMoeHostTier)
    tier.rows = 4
    layouts = mxfp4_weight_layouts(4, 256, 128)
    tier.host_views = [torch.zeros(shape, dtype=dtype).as_strided(shape, stride)
                       for shape, dtype, stride in layouts]

    batch = allocate_mxfp4_weights(2, 256, 128, device="cpu")
    for idx, tensor in enumerate((*batch.gate_up, *batch.down), start=1):
        tensor.fill_(idx)
    tier.copy_weights(batch, start=1)
    for idx, dst in enumerate(tier.host_views, start=1):
        assert torch.all(dst[0] == 0)
        assert torch.all(dst[1:3] == idx)
        assert torch.all(dst[3] == 0)

    with pytest.raises(ValueError, match="exceeds the allocated expert rows"):
        tier.copy_weights(batch, start=3)
    with pytest.raises(ValueError, match="exceeds the allocated expert rows"):
        tier.copy_weights(batch, start=-1)
    with pytest.raises(ValueError, match="exceeds the allocated expert rows"):
        tier.copy_weights(batch, start=True)

    bad_stride = MegaMoeWeights(
        (batch.gate_up[0], torch.empty_like(batch.gate_up[1], memory_format=torch.contiguous_format)),
        batch.down,
    )
    with pytest.raises(ValueError, match="prepared physical layout"):
        tier.copy_weights(bad_stride, start=0)

    workspace = SimpleNamespace(
        geometry=MegaMoeGeometry(experts=4, capacity=16, top_k=2, hidden=256, intermediate=128, shared_experts=0),
        buffer=torch.zeros(1, dtype=torch.int8),
    )
    loader = SimpleNamespace(device=torch.device("cpu"))
    prefixes = ("experts.0", "experts.1")
    for host, hbm, shared_prefix, prefix_override in (
        ((0, 0), (1, 0), None, prefixes),
        ((0, 1), (1, 2), None, prefixes),
        ((0, 1), (), None, prefixes),
        ((0, 1), (1, 0), "shared", prefixes),
        ((0, 1), (1, 0), None, ("experts.0", "experts.0")),
    ):
        layout = MegaMoeLayerLayout(workspace, host, hbm, storage=None)
        with pytest.raises(ValueError, match="cover canonical experts"):
            layout.load(loader, prefix_override, shared_prefix=shared_prefix, block_size=(32, 32), name="invalid")

    relu2_workspace = SimpleNamespace(
        geometry=MegaMoeGeometry(experts=2, capacity=16, top_k=1, hidden=128, intermediate=128, shared_experts=0, activation="relu2"),
        buffer=torch.empty(0, dtype=torch.int8),
    )
    relu2_layout = MegaMoeLayerLayout(relu2_workspace, (0,), (1,), storage=None)
    with pytest.raises(ValueError, match="only supports gated SwiGLU"):
        relu2_layout.load(loader, prefixes, shared_prefix=None, block_size=(32, 32), name="relu2")


def test_prepare_megamoe_inputs_cpu_validation():
    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2), dtype=torch.float32)
    x_fp8 = torch.empty((4, 128), dtype=torch.float8_e4m3fn)
    x_sf = torch.empty((4, 1), dtype=torch.int32)
    ids_out = torch.empty((4, 2), dtype=torch.int64)
    weights_out = torch.empty((4, 2), dtype=torch.float32)

    with pytest.raises(ValueError, match="BF16 activation matrix"):
        prepare_megamoe_inputs(x.float(), weights, ids, x_fp8, x_sf, ids_out, weights_out)
    with pytest.raises(ValueError, match="multiple of 128"):
        prepare_megamoe_inputs(torch.zeros((4, 64), dtype=torch.bfloat16), weights, ids, x_fp8, x_sf, ids_out, weights_out)
    with pytest.raises(ValueError, match="one nonempty top-k row"):
        prepare_megamoe_inputs(x, weights, ids[:3], x_fp8, x_sf, ids_out, weights_out)
    with pytest.raises(ValueError, match="same shape"):
        prepare_megamoe_inputs(x, weights[:, :1], ids, x_fp8, x_sf, ids_out, weights_out)
    with pytest.raises(ValueError, match="int32/int64 IDs and FP32 weights"):
        prepare_megamoe_inputs(x, weights.bfloat16(), ids, x_fp8, x_sf, ids_out, weights_out)
    with pytest.raises(ValueError, match="x_sf requires"):
        prepare_megamoe_inputs(x, weights, ids, x_fp8, x_sf.float(), ids_out, weights_out)
    with pytest.raises(ValueError, match="boolean vector"):
        prepare_megamoe_inputs(x, weights, ids, x_fp8, x_sf, ids_out, weights_out,
                               is_padding=torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="packed int32 storage"):
        prepare_megamoe_inputs(x, weights, ids, x_fp8, x_sf, ids_out, weights_out,
                               shared_x_sf=torch.empty((128, 1), dtype=torch.float32), shared_block_m=64)
    with pytest.raises(ValueError, match="share one CUDA device"):
        prepare_megamoe_inputs(x, weights, ids, x_fp8, x_sf, ids_out, weights_out)


def test_delivered_fp8_projection_rejects_invalid_weights():
    ready = SimpleNamespace(cuda_event=0)
    timings = SimpleNamespace(timestamps=torch.zeros((1, 3), dtype=torch.int64))
    weight = torch.zeros((64, 128), dtype=torch.float8_e4m3fn)
    scales = torch.zeros((64, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="reference-packed FP8 weights"):
        DeliveredFP8Projection((weight, scales), ready=ready, timings=timings, interval=0)


def test_megamoe_prefill_sparse_bounds_cover_all_row_counts():
    experts, top_k = 256, 8
    for capacity in (512, 1024, 4096):
        max_blocks, max_rows = _max_prefill_sparse_bounds(experts, capacity, top_k)
        for t in range(33, capacity + 1):
            bm = _tiered_block_m(experts, t, top_k)
            blocks = experts + (t * top_k + bm - 1) // bm
            assert max_blocks >= blocks
            assert max_rows >= blocks * bm

    calls = []

    class FakeLibrary:
        def get_block_m_for_mega_moe(self, ranks, num_experts, cap, num_tokens, num_topk, mma_type):
            calls.append((ranks, num_experts, cap, num_tokens, num_topk, mma_type))
            return 64

    blocks, rows = _max_prefill_sparse_bounds(256, 64, 8, library=FakeLibrary())
    assert len(calls) == 64
    assert calls[0] == (1, 256, 64, 1, 8, "fp8xfp4")
    assert blocks == 256 + (64 * 8 + 63) // 64
    assert rows == blocks * 64


def test_ergo_split_down_custom_op_mutates_args():
    import hyperflare_recipes.components.ergo_split_down  # noqa: F401

    decode_mutated = {
        arg.name for arg in torch.ops.flare.ergo_sparse_down_decode.default._schema.arguments
        if arg.alias_info is not None and arg.alias_info.is_write
    }
    assert {"sparse_act_cnt", "sparse_num_blocks", "v_buf", "slot_out", "y_out"} <= decode_mutated

    prefill_mutated = {
        arg.name for arg in torch.ops.flare.ergo_prefill_down.default._schema.arguments
        if arg.alias_info is not None and arg.alias_info.is_write
    }
    assert {"sparse_num_blocks", "slot_out", "sum_sq_buf", "y_out", "v_buf"} <= prefill_mutated


def test_megamoe_shared_experts_two_and_staged_l1_only_sparse_guards():
    g = MegaMoeGeometry(experts=4, capacity=64, top_k=2, hidden=128, intermediate=128, shared_experts=2, activation="relu2")
    inter = g.intermediate * g.shared_experts
    gate_up = (
        torch.zeros((inter, g.hidden), dtype=torch.float8_e4m3fn),
        torch.empty((g.hidden // 128, inter), dtype=torch.int32).transpose(0, 1),
    )
    down = (
        torch.zeros((g.hidden, inter), dtype=torch.float8_e4m3fn),
        torch.empty((inter // 128, g.hidden), dtype=torch.int32).transpose(0, 1),
    )
    _validate_weights(MegaMoeWeights(gate_up, down), g, shared=True)

    wrong_gate_up = (
        torch.zeros((g.intermediate, g.hidden), dtype=torch.float8_e4m3fn),
        torch.empty((g.hidden // 128, g.intermediate), dtype=torch.int32).transpose(0, 1),
    )
    with pytest.raises(ValueError, match="packed values and MN-major UTCCP scales"):
        _validate_weights(MegaMoeWeights(wrong_gate_up, down), g, shared=True)

    g_sparse = MegaMoeGeometry(
        experts=4, capacity=64, top_k=2, hidden=8192, intermediate=4096, shared_experts=0, activation="relu2", l1_only_sparse=True
    )
    dummy = PreparedMegaMoe.__new__(PreparedMegaMoe)
    dummy.workspace = SimpleNamespace(geometry=g_sparse, buffer=torch.empty(0, dtype=torch.int8))
    dummy.plan = SimpleNamespace(
        query=MegaMoeQuery(
            rows=4, experts=4, capacity=64, top_k=2, hidden=8192, intermediate=4096, shared_experts=0,
            x_sf_stride=(1, 64), shared_sf_stride=(0, 0), shared_block_m=1, clamp=0.0,
            host_rows=2, host_lane_clusters=2, activation="relu2", l1_only_sparse=True,
        )
    )
    dummy.matrices = []
    dummy.control = None
    dummy.host_tier = object()
    dummy.encoded_inputs = lambda: (None, None, None, None, None, 1)
    x = torch.zeros((4, 8192), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    probs = torch.ones((4, 2), dtype=torch.float32)
    pad = torch.zeros((4,), dtype=torch.bool)
    with pytest.raises(ValueError, match="not supported with l1_only_sparse"):
        dummy(x, ids, probs, pad, staged=(object(), object()))
    with pytest.raises(ValueError, match="not supported with l1_only_sparse"):
        dummy.encoded(x, inputs=(None, None), staged=(object(), object()))


def test_megamoe_sparse_decode_block_m_boundary_and_prefill_bounds():
    import random

    from hyperflare_recipes.components.ergo_split_down import (
        DECODE_MAX_BLOCK_M,
        SPARSE_NUM_TILES,
        run_sparse_down_decode,
    )

    assert SPARSE_NUM_TILES == 32

    # With 4 experts, 32 tokens, top_k=8 -> expected=64 -> block_m=64 > 16 even though t <= 32.
    bm = _tiered_block_m(4, 32, 8)
    assert bm > DECODE_MAX_BLOCK_M
    max_blocks, max_rows = _max_prefill_sparse_bounds(4, 32, 8)
    expected_blocks = 4 + (32 * 8 + bm - 1) // bm
    assert max_blocks >= expected_blocks
    assert max_rows >= expected_blocks * bm

    # Direct wrapper must reject invalid block_m, legacy 1D/wrong-dtype sparse_act_cnt, and float32 v_buf
    # before touching CUDA kernels.
    empty = torch.empty((1,), dtype=torch.uint8)
    valid_cnt = torch.zeros((1, SPARSE_NUM_TILES), dtype=torch.int32)
    valid_val = torch.empty((1, 4096, DECODE_MAX_BLOCK_M), dtype=torch.bfloat16)
    valid_v_buf = torch.zeros((1, DECODE_MAX_BLOCK_M, 8192), dtype=torch.int64)
    base_kwargs = dict(
        w_hbm=empty,
        w_host=empty,
        down_slot_map=empty,
        s_base=empty,
        s_delta=empty,
        sparse_act_idx=empty,
        sparse_act_cnt=valid_cnt,
        sparse_act_val=valid_val,
        sparse_meta=empty,
        sparse_num_blocks=empty,
        post_norm_w=empty,
        topk_idx=empty,
        topk_weights=empty,
        v_buf=valid_v_buf,
        slot_out=empty,
        shared_out=None,
        y_out=empty,
    )
    with pytest.raises(ValueError, match="producer block_m in \\[1, 16\\]"):
        run_sparse_down_decode(**base_kwargs, block_m=32)
    with pytest.raises(ValueError, match="sparse_act_cnt shape \\[max_blocks, 32\\] int32"):
        run_sparse_down_decode(**{**base_kwargs, "sparse_act_cnt": torch.zeros((1,), dtype=torch.int32)})
    with pytest.raises(ValueError, match="sparse_act_cnt shape \\[max_blocks, 32\\] int32"):
        run_sparse_down_decode(**{**base_kwargs, "sparse_act_cnt": torch.zeros((1, 32), dtype=torch.int64)})
    with pytest.raises(ValueError, match="v_buf shape \\[max_blocks, 16, 8192\\] int64"):
        run_sparse_down_decode(**{**base_kwargs, "v_buf": torch.zeros((1, 16, 8192), dtype=torch.float32)})

    # Prefill reuses the same int64 accumulator as a contiguous float32 view.
    prefill_view = valid_v_buf.view(torch.float32)
    assert prefill_view.dtype == torch.float32
    assert prefill_view.is_contiguous()
    assert prefill_view.numel() == valid_v_buf.numel() * 2

    # Q31.32 32-tile fixed-point accumulation with NaN sentinel stays order-independent and overflow-free.
    int64_max = (1 << 63) - 1
    tile_clamp = 1 << 51
    max_finite_sum = SPARSE_NUM_TILES * tile_clamp
    nan_step = 1 << 57
    assert nan_step - (SPARSE_NUM_TILES - 1) * tile_clamp > max_finite_sum
    assert SPARSE_NUM_TILES * nan_step <= int64_max

    def encode_q31_32(val: float) -> int:
        if val != val:
            return nan_step
        scaled = val * float(1 << 32)
        if scaled >= float(tile_clamp):
            return tile_clamp
        if scaled <= -float(tile_clamp):
            return -tile_clamp
        return round(scaled)

    rng = random.Random(0)
    tiles = [encode_q31_32(rng.uniform(-1e6, 1e6)) for _ in range(SPARSE_NUM_TILES)]
    ref_sum = sum(tiles)
    assert -max_finite_sum <= ref_sum <= max_finite_sum
    for _ in range(16):
        perm = list(tiles)
        rng.shuffle(perm)
        assert sum(perm) == ref_sum

    for nan_count in range(1, SPARSE_NUM_TILES + 1):
        worst_low = nan_count * nan_step - (SPARSE_NUM_TILES - nan_count) * tile_clamp
        worst_high = nan_count * nan_step + (SPARSE_NUM_TILES - nan_count) * tile_clamp
        assert max_finite_sum < worst_low <= worst_high <= int64_max
