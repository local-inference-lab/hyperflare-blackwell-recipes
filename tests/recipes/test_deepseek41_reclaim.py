# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Storage, dispatch bounds and projection checks for DSpark on SM120."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from ignition.cli import parse_args, preparation
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import UsageError

from hyperflare_recipes.components.draft_int2 import Int2Projection, PreparedInt2Experts, pack_int2
from hyperflare_recipes.components.tiered_moe.packer import SizeClassLayout
from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41.recipe import draft_expert_savings, int2_draft_bytes
from hyperflare_recipes.recipes.deepseek41.trellismx import compact_expert_scales, decode_row_base_csf_plane


def _dequant(p):
    codes = torch.stack([(p.values >> i) & 3 for i in (0, 2, 4, 6)], -1).flatten(-2)
    levels = torch.stack((p.groups & 15, p.groups >> 4), -1).flatten(-2)
    sparse = torch.tensor([-1., 0., 0., 1.], device=codes.device)[codes.long()]
    q = torch.where(p.steps[..., None] < 0, sparse, 2 * codes.float() - 3)
    return q * levels.repeat_interleave(32, -1) * p.steps.abs()[..., None]


def test_int2_code_order_signs_and_zero_blocks():
    # E2M1 low nibble first: -3, -1, 1, 3, with the last block entirely zero.
    w = torch.tensor([[0xad, 0x52] * 24 + [0] * 16], dtype=torch.uint8)
    s = torch.tensor([[127, 125, 124, 123]], dtype=torch.uint8)
    p = Int2Projection(*pack_int2(w, s))
    assert torch.equal(p.values[:, :24], torch.full_like(p.values[:, :24], 0xe4))
    assert p.groups.tolist() == [[0x4f, 0x02]]
    ref = torch.tensor([-3., -1., 1., 3.]).repeat(4, 8) * torch.tensor([15., 4., 2., 0.])[:, None]
    assert torch.equal(_dequant(p).reshape(4, 32), ref * (1 / 15))
    w.zero_()
    w[0, 0] = 0xf7
    p = Int2Projection(*pack_int2(w, s))
    expected = torch.zeros(1, 128)
    expected[0, :2] = torch.tensor([6., -6.])
    assert torch.equal(_dequant(p), expected)
    with pytest.raises(ValueError, match="non-finite"):
        pack_int2(w, s.fill_(255))


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("gate_up", [True, False])
def test_proposal_gemv_sm120_compiles(world, gate_up):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from hyperflare_recipes.components.draft_int2 import _routed_down_reduce, _routed_gate_up

    h, i = 5120, 2304 // world
    if gate_up:
        fn = _routed_gate_up
        types = ["*bf16", "*u8", "*u8", "*fp32", "*i32", "*i32", "*fp32"]
        constants = dict(E=128, TOP_K=3, N=i, K=h, LIMIT=10.0, M=16, BP=32)
    else:
        fn = _routed_down_reduce
        types = ["*fp32", "*u8", "*u8", "*fp32", "*i32", "*bf16", "*i32", "*bf16"]
        constants = dict(E=128, TOP_K=3, N=h, K=i, M=16, BP=32)
    sig = dict(zip(fn.arg_names, types + ["constexpr"] * len(constants), strict=True))
    kernel = triton_compile(
        ASTSource(fn=fn, signature=sig, constexprs=constants),
        target=GPUTarget("cuda", 120, 32), options={"num_warps": 4},
    )
    assert kernel.asm["cubin"]


def _parameters(world):
    alias = "deepseek-v4.1-flash-1214"
    model = resolve(alias)
    flags = ["--enable-offload", "--offload-only", "--offload-predictor", "none",
             "--draft-quantization", "int2"]
    args = parse_args(["export", alias, *flags], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    ctx = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint, command="export",
                           world_size=world, root=params, defaults=model.recipe.parameters)
    params.validate(ctx)
    return params, ctx


def test_tp2_compact_int2():
    base, ctx = _parameters(2)
    ids = tuple(tuple(range(128 - n, 128)) for n in (100, 64, 36))
    params = replace(
        base, tensor_parallel=2, offload_draft_rcut=3,
        draft_resident_profile=json.dumps(dict(enumerate(ids))),
        tiered_moe_offload=replace(base.tiered_moe_offload, cross_layer_slabs=True),
    )
    ctx = replace(ctx, root=params, lcm_shards=2)
    params.validate(ctx)
    assert 2 in params.filter_world_sizes((1, 2, 3), ctx)
    values = {k: v for k, _, v in params.manifest_parameters(ctx)}
    restored = ctx.defaults.from_manifest(values)
    restored.validate(replace(ctx, root=restored))
    assert restored.draft_expert_ids == ids and restored.offload_draft_rcut == 3
    policy = restored.resolve_policy(ctx, trellismx=True)
    assert not policy.memory.tiered_draft_experts and not policy.memory.draft_expert_host_layers
    original = ctx.recipe.base_weights_bytes(ctx.checkpoint, 2, params.speculation)
    full = replace(params, draft_resident_profile=None, offload_draft_rcut=0)
    before = full.adjust_weights_bytes(original, replace(ctx, root=full))
    stored = sum(int2_draft_bytes(2, 200))
    assert stored == 200 * (3 * 5120 * 1152 * 17 // 64 + 4 * (2 * 1152 + 5120))
    assert before - params.adjust_weights_bytes(original, ctx) == sum(int2_draft_bytes(2)) - stored
    for invalid in (replace(params, draft_resident_profile=None),
                    replace(params, tiered_moe_offload=base.tiered_moe_offload)):
        with pytest.raises(UsageError):
            invalid.validate(replace(ctx, root=invalid))


@pytest.mark.parametrize("world", [1, 2])
def test_reclaim_export(world, tmp_path):
    params, ctx = _parameters(world)
    entries = params.manifest_parameters(ctx)
    assert ("draft_expert_quantization", ParameterScope.DRAFT_WEIGHT, "int2") in entries
    saved = {k: v for k, _, v in entries}
    rebuilt = ctx.defaults.from_manifest(saved)
    assert rebuilt.draft_expert_quantization == "int2"
    baseline = replace(params, draft_expert_quantization=None)
    original = ctx.recipe.base_weights_bytes(ctx.checkpoint, world, params.speculation)
    before = baseline.adjust_weights_bytes(original, replace(ctx, root=baseline))
    saved = sum(draft_expert_savings(0, world)) - sum(int2_draft_bytes(world))
    assert before - params.adjust_weights_bytes(original, ctx) == saved
    for flag in ("--draft-quantization",):
        assert flag in params.reproduction_args(ctx)
        assert flag not in ctx.defaults.reproduction_args(ctx)
    staging = params.offload_staging(trellismx=True)
    config = TieredMoeAttachment.configure(
        params.tiered_moe_offload, model_tag="deepseek41", num_layers=40, num_experts=384,
        hidden_size=5120, intermediate_size=2304 // world, top_k=6, kernel_cache=tmp_path,
        external_experts=True, world_size=world, **staging,
    ).config
    assert config.s_active_max == 128
    assert config.prefill_wave_cap == 64
    for conflict in (dict(speculation=None),):
        with pytest.raises(UsageError):
            replace(params, **conflict).validate(ctx)


@pytest.mark.parametrize("world", [1, 2])
def test_flash_1214_storage(world):
    values, scales = draft_expert_savings(0, world)
    assert (values * world, scales * world) == (6480 << 20, 405 << 20)
    packed, packed_scales = int2_draft_bytes(world)
    assert packed * world == 3240 << 20
    local = 2304 // world
    expected = 3 * 128 * (2 * local * (5120 // 64 + 4) + 5120 * (local // 64 + 4))
    assert packed_scales == expected
    sizes = tuple(n // world for n in (8847360, 11059200, 13271040, 17694720))
    layout = SizeClassLayout(sizes, max(sizes), 176664084480 // world)
    bypass = (128 - 96) * layout.max_slab_bytes
    assert bypass * world == 540 << 20
    assert world * (values + scales - packed - packed_scales + bypass) >= 3584 << 20


@pytest.mark.parametrize("world", [1, 2])
def test_inline_target_scales(world):
    # Include non-byte-aligned W2 rows and isolated outliers in both sections.
    local = 2304 // world
    dense = {}
    for p, rows, columns in (("w13", 2 * local, 160), ("w2", 5120, local // 32)):
        v = (119 + torch.arange(rows * columns) % 2).to(torch.uint8)
        v[::257] = 124
        dense[p + "_scale_ue8m0"] = v.view(1, rows, columns)
    geometry = dict(experts=1, hidden=5120, local=local)
    packed, meta = compact_expert_scales(dense, {}, **geometry)
    for p in ("w13", "w2"):
        name = p + "_scale_ue8m0"
        assert name not in packed
        ref = dense[name]
        assert meta["sha256_" + name] == hashlib.sha256(ref.numpy()).hexdigest()
        args = [packed[p + "_scale_csf_" + k] for k in ("base", "bitplane", "exceptions", "exc_index")]
        assert torch.equal(decode_row_base_csf_plane(*args, shape=ref.shape), ref)
    packed["w2_scale_csf_exceptions"][0] -= 1
    with pytest.raises(ValueError, match="digest"):
        compact_expert_scales(packed, meta, **geometry)
    dense["w13_scale_ue8m0"][0, 0, 0] = 248
    with pytest.raises(ValueError, match="lossless"):
        compact_expert_scales(dense, {}, **geometry)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned SM120")
@pytest.mark.parametrize("world,rank", [(1, 0), (2, 0), (2, 1)])
def test_int2_checkpoint_graph(world, rank):
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    root = os.environ.get("FLARE_DS41_SNAPSHOT")
    if not root:
        pytest.skip("requires FLARE_DS41_SNAPSHOT")
    shard = TensorParallelShard(rank, world)
    prefixes = [f"mtp.2.ffn.experts.{i}" for i in (0, 53, 127)]
    interval = shard.partition(2304, alignment=32)
    with DeepSeekWeightLoader(inspect_indexed_checkpoint(Path(root)), "cuda:0", shard=shard, prefixes=("mtp.2.",),
                              dspark=True, draft_quantization="int2") as loader:
        experts = loader.load_experts(prefixes, interval, draft=True, layer=2)
    x = torch.sin(torch.arange(3 * 5120, device="cuda").float()).view(3, -1).bfloat16()
    ids = torch.tensor([[0, 1, 2], [1, 1, -1], [3, 0, 1]], dtype=torch.int32, device=x.device)
    weights = torch.tensor([[.25, .5, .25], [.25, .75, 0], [1, 1, 1]], device=x.device)
    live = torch.tensor([2], device=x.device, dtype=torch.int32)
    op = PreparedInt2Experts(x, experts, ids, weights, x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(x, ids, weights, num_valid_tokens=live)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = op(x, ids, weights, num_valid_tokens=live)
    torch.cuda.current_stream().wait_stream(stream)
    up_weights = _dequant(experts.gate_up).double()
    down_weights = _dequant(experts.down).double()
    ref = torch.zeros_like(x, dtype=torch.float64)
    for row in range(2):
        for j, idx in enumerate(ids[row].tolist()):
            if idx < 0:
                continue
            gate, up = (up_weights[idx] @ x[row].double()).chunk(2)
            hidden = torch.nn.functional.silu(gate.clamp_max(10)) * up.clamp(-10, 10)
            ref[row] += (down_weights[idx] @ hidden) * weights[row, j]
    for n in (2, 0, 1, 2):
        out.fill_(float("nan"))
        live.fill_(n)
        graph.replay()
        torch.testing.assert_close(out[:n].double(), ref[:n], rtol=0.008, atol=2e-5)
        assert torch.equal(out[n:], torch.zeros_like(out[n:]))
