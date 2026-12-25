# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused multi-layer context K norm, NeoX RoPE, and single-backing FP8 ring scatter."""

import os
from types import SimpleNamespace

import pytest
import torch

cuda = pytest.mark.skipif(os.getenv("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned CUDA device")


def _build_backed_rings(rows, num_layers, window, kv_heads, head_dim, device, *, sentinel=0xA5, dtype=torch.float8_e4m3fn):
    """Allocate a strided uint8 backing with sentinel guards around every layer's K/V ring."""
    elem_bytes = 2 if dtype == torch.bfloat16 else 1
    ring_bytes = window * kv_heads * head_dim * elem_bytes
    pad = 256
    stride_per_ring = ring_bytes + pad
    row_bytes = pad + num_layers * 2 * stride_per_ring
    backing = torch.full((rows, row_bytes), sentinel, dtype=torch.uint8, device=device)
    k_rings, v_rings, offsets = [], [], []
    for layer in range(num_layers):
        k_off = pad + (layer * 2) * stride_per_ring
        v_off = pad + (layer * 2 + 1) * stride_per_ring
        k_rings.append(backing[:, k_off:k_off + ring_bytes].view(dtype).view(rows, window, kv_heads, head_dim))
        v_rings.append(backing[:, v_off:v_off + ring_bytes].view(dtype).view(rows, window, kv_heads, head_dim))
        offsets.append((k_off, v_off))
    kv_offsets = torch.tensor(offsets, dtype=torch.int64, device=device)
    return backing, k_rings, v_rings, kv_offsets


def _b12x_write(key, value, k_cache, v_cache, slots):
    from b12x.attention import paged_kv_write

    plan = paged_kv_write.plan(paged_kv_write.Caps(
        device=key.device, num_kv_heads=key.shape[1], head_dim_k=key.shape[2], head_dim_v=value.shape[2],
        page_size=k_cache.shape[1], kv_dtype=k_cache.dtype,
    ))
    unit = torch.ones((1,), dtype=torch.float32, device=key.device)
    paged_kv_write.run(plan, key=key, value=value, k_cache=k_cache, v_cache=v_cache,
                       slot_mapping=slots, k_scale=unit, v_scale=unit)


@cuda
@torch.no_grad()
def test_context_kv_scatter_exhaustive_65536_bf16_fp8_matches_b12x():
    """All 65,536 BF16 bit patterns convert to FP8 identically to b12x paged_kv_write."""
    from hyperflare_recipes.components.head_norm_rope import context_kv_qwen3_norm_rope_scatter

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    head_dim, kv_heads, window = 64, 4, 256
    tokens = 65536 // (kv_heads * head_dim)
    all_bf16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16).view(torch.bfloat16)
    vals = all_bf16.view(tokens, kv_heads, head_dim)
    kv = torch.cat((vals.flatten(1), vals.flatten(1)), dim=-1).contiguous()
    k_weights = torch.ones((1, head_dim), dtype=torch.bfloat16, device=device)
    cos_sin = torch.zeros((tokens, head_dim), dtype=torch.bfloat16, device=device)
    cos_sin[:, :head_dim // 2] = 1.0
    slots = torch.arange(tokens, dtype=torch.int64, device=device)

    backing, k_rings, v_rings, kv_offsets = _build_backed_rings(1, 1, window, kv_heads, head_dim, device)
    ref_k = torch.full_like(k_rings[0].view(torch.uint8), 0xA5).view(torch.float8_e4m3fn)
    ref_v = torch.full_like(v_rings[0].view(torch.uint8), 0xA5).view(torch.float8_e4m3fn)
    _b12x_write(vals, vals, ref_k, ref_v, slots)
    context_kv_qwen3_norm_rope_scatter(
        kv, k_weights, cos_sin, slots, backing, kv_offsets,
        kv_heads=kv_heads, head_dim=head_dim, window=window,
        cache_tok_stride=k_rings[0].stride(1), cache_head_stride=k_rings[0].stride(2), eps=1e-6,
    )
    assert torch.equal(v_rings[0].view(torch.uint8), ref_v.view(torch.uint8))


@cuda
@torch.no_grad()
@pytest.mark.parametrize(
    "num_layers,tokens,kv_heads,head_dim,window,rope_2d",
    [
        (1, 8, 4, 64, 32, False),
        (5, 64, 8, 128, 256, False),
        (5, 32, 8, 128, 64, True),
        (10, 16, 4, 128, 64, False),
        (2, 16, 2, 256, 32, False),
        (3, 12, 4, 96, 32, False),
    ],
)
def test_context_kv_scatter_multilayer_parity_and_poisoned_ring_guards(
    num_layers, tokens, kv_heads, head_dim, window, rope_2d,
):
    """Multi-layer scatter (including L=10 > 8) matches reference and preserves sentinel/inactive/OOB bytes."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    from hyperflare_recipes.components.dflash2 import _rotary
    from hyperflare_recipes.components.head_norm_rope import context_kv_qwen3_norm_rope_scatter, rotary_cos_sin

    torch.cuda.set_device(0)
    torch.manual_seed(7100 + num_layers * 31 + head_dim)
    device = torch.device("cuda:0")
    rows, eps = 3, 1e-6
    slot_capacity = rows * window
    kv = (torch.randn((tokens, num_layers * 2 * kv_heads * head_dim), dtype=torch.bfloat16, device=device) * 0.7).contiguous()
    k_weights = (torch.randn((num_layers, head_dim), dtype=torch.bfloat16, device=device) * 1.4 + 0.5).contiguous()
    inverse = 1.0 / (10000000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    base_pos = torch.arange(tokens, dtype=torch.int64, device=device) + (262100 if rope_2d else 5)
    positions = torch.stack((base_pos, base_pos + 11, base_pos + 29), dim=1) if rope_2d else base_pos
    cos_sin = rotary_cos_sin(positions, inverse, torch.bfloat16)

    # Mix valid slots across rows, negative slots, and out-of-range slots >= slot_capacity.
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    slots[0] = -1
    slots[1] = slot_capacity
    slots[2] = slot_capacity + 17
    if tokens > 4:
        slots[3] = window + 3
        slots[4] = 2 * window + window - 1
    if tokens > 6:
        slots[-1] = -99

    backing, k_rings, v_rings, kv_offsets = _build_backed_rings(rows, num_layers, window, kv_heads, head_dim, device)
    ref_backing, ref_k, ref_v, _ = _build_backed_rings(rows, num_layers, window, kv_heads, head_dim, device)

    chunks = kv.view(tokens, num_layers, 2 * kv_heads * head_dim)
    width = kv_heads * head_dim
    for layer in range(num_layers):
        norm = Qwen3RMSNorm(head_dim, eps=eps).to(device=device, dtype=torch.bfloat16)
        norm.weight.data.copy_(k_weights[layer])
        k = _rotary(norm(chunks[:, layer, :width].view(tokens, kv_heads, head_dim)), positions, inverse)
        v = chunks[:, layer, width:].view(tokens, kv_heads, head_dim).contiguous()
        _b12x_write(k, v, ref_k[layer], ref_v[layer], slots)

    context_kv_qwen3_norm_rope_scatter(
        kv, k_weights, cos_sin, slots, backing, kv_offsets,
        kv_heads=kv_heads, head_dim=head_dim, window=window,
        cache_tok_stride=k_rings[0].stride(1), cache_head_stride=k_rings[0].stride(2), eps=eps,
    )

    valid_mask = (slots >= 0) & (slots < slot_capacity)
    valid_slots = {int(s) for s in slots[valid_mask].tolist()}
    for layer in range(num_layers):
        assert torch.equal(v_rings[layer].view(torch.uint8), ref_v[layer].view(torch.uint8))
        k_flat = k_rings[layer].reshape(slot_capacity, kv_heads, head_dim)
        rk_flat = ref_k[layer].reshape(slot_capacity, kv_heads, head_dim)
        v_flat = v_rings[layer].reshape(slot_capacity, kv_heads, head_dim)
        for s in range(slot_capacity):
            if s in valid_slots:
                diff = (k_flat[s].float() - rk_flat[s].float()).norm()
                denom = rk_flat[s].float().norm().clamp_min(1e-6)
                assert diff / denom < 5e-3
            else:
                assert bool((k_flat[s].view(torch.uint8) == 0xA5).all())
                assert bool((v_flat[s].view(torch.uint8) == 0xA5).all())
    # Guard bytes outside ring slices must remain untouched 0xA5.
    guard_mask = torch.ones_like(backing, dtype=torch.bool)
    ring_bytes = window * kv_heads * head_dim
    for k_off, v_off in kv_offsets.tolist():
        guard_mask[:, k_off:k_off + ring_bytes] = False
        guard_mask[:, v_off:v_off + ring_bytes] = False
    assert bool((backing[guard_mask] == 0xA5).all())


@cuda
@torch.no_grad()
def test_context_kv_scatter_zero_spills_mutation_and_validation():
    """Kernel compiles with zero spills, mutates only CacheBase, and rejects malformed operands."""
    from hyperflare_recipes.components.head_norm_rope import (
        _context_kv_qwen3_norm_rope_scatter,
        _context_kv_scatter_config,
        can_context_kv_qwen3_norm_rope_scatter,
        context_kv_qwen3_norm_rope_scatter,
    )
    from tests.components._triton_test_support import triton_mutated_tensors

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    checked_mut = False
    for num_layers, kv_heads, head_dim, window in ((5, 8, 128, 2048), (10, 4, 128, 64), (2, 4, 64, 32), (2, 4, 96, 32), (2, 2, 256, 32)):
        tokens = 16
        backing, k_rings, _, kv_offsets = _build_backed_rings(2, num_layers, window, kv_heads, head_dim, device)
        kv = torch.empty((tokens, num_layers * 2 * kv_heads * head_dim), dtype=torch.bfloat16, device=device)
        k_weights = torch.empty((num_layers, head_dim), dtype=torch.bfloat16, device=device)
        cos_sin = torch.empty((tokens, head_dim), dtype=torch.bfloat16, device=device)
        slots = torch.zeros((tokens,), dtype=torch.int64, device=device)
        half = head_dim // 2
        half_block, h_per_cta, num_warps = _context_kv_scatter_config(kv_heads, head_dim)
        args = (
            kv, k_weights, cos_sin, slots, backing, kv_offsets,
            kv.stride(0), cos_sin.stride(0),
            backing.stride(0), k_rings[0].stride(1), k_rings[0].stride(2), backing.shape[0] * window,
            window, kv_heads, head_dim, half, half_block, 1e-6, h_per_cta, False,
        )
        grid = (tokens, num_layers * (kv_heads // h_per_cta))
        compiled = _context_kv_qwen3_norm_rope_scatter[grid](*args, num_warps=num_warps, enable_fp_fusion=False)
        assert compiled.n_spills == 0, f"spills={compiled.n_spills} for {(num_layers, kv_heads, head_dim)}"
        if not checked_mut and (num_layers, kv_heads, head_dim) == (5, 8, 128):
            assert triton_mutated_tensors(_context_kv_qwen3_norm_rope_scatter, args) == {"CacheBase"}
            checked_mut = True
    assert checked_mut

    # BF16 ring scatter parity and guard bytes check.
    bf_backing, bf_k, bf_v, bf_offsets = _build_backed_rings(2, 2, 16, 4, 64, device, dtype=torch.bfloat16)
    bf_kv = torch.randn((6, 2 * 2 * 4 * 64), dtype=torch.bfloat16, device=device)
    bf_kw = torch.randn((2, 64), dtype=torch.bfloat16, device=device) + 1.0
    bf_cs = torch.zeros((6, 64), dtype=torch.bfloat16, device=device)
    bf_cs[:, :32] = 1.0
    bf_slots = torch.tensor([-1, 0, 5, 16 + 3, 32, 2], dtype=torch.int64, device=device)
    assert can_context_kv_qwen3_norm_rope_scatter(
        bf_kv, bf_kw, bf_cs, bf_slots, bf_backing, bf_offsets,
        kv_heads=4, head_dim=64, window=16,
        cache_tok_stride=bf_k[0].stride(1), cache_head_stride=bf_k[0].stride(2),
        eps=1e-6, cache_dtype=torch.bfloat16,
    )
    assert not can_context_kv_qwen3_norm_rope_scatter(
        bf_kv, bf_kw, bf_cs, bf_slots, bf_backing, bf_offsets,
        kv_heads=4, head_dim=64, window=16,
        cache_tok_stride=bf_k[0].stride(1), cache_head_stride=bf_k[0].stride(2),
        eps=1e-6, cache_dtype=torch.float16,
    )
    context_kv_qwen3_norm_rope_scatter(
        bf_kv, bf_kw, bf_cs, bf_slots, bf_backing, bf_offsets,
        kv_heads=4, head_dim=64, window=16,
        cache_tok_stride=bf_k[0].stride(1), cache_head_stride=bf_k[0].stride(2),
        eps=1e-6, cache_dtype=torch.bfloat16,
    )
    bf_chunks = bf_kv.view(6, 2, 2 * 4 * 64)
    for layer in range(2):
        v_src = bf_chunks[:, layer, 4 * 64:].view(6, 4, 64)
        for tok_i, slot_i in ((1, 0), (2, 5), (3, 19), (5, 2)):
            row_i, off_i = divmod(slot_i, 16)
            assert torch.equal(bf_v[layer][row_i, off_i], v_src[tok_i])
        # Untouched slot stays sentinel 0xA5.
        assert bool((bf_v[layer][0, 1].view(torch.uint8) == 0xA5).all())

    # Validation guard checks.
    backing, k_rings, _, kv_offsets = _build_backed_rings(2, 2, 16, 4, 64, device)
    kv = torch.zeros((4, 2 * 2 * 4 * 64), dtype=torch.bfloat16, device=device)
    kw = torch.ones((2, 64), dtype=torch.bfloat16, device=device)
    cs = torch.zeros((4, 64), dtype=torch.bfloat16, device=device)
    slots = torch.zeros((4,), dtype=torch.int64, device=device)
    kw_args = dict(kv_heads=4, head_dim=64, window=16, cache_tok_stride=k_rings[0].stride(1), cache_head_stride=k_rings[0].stride(2), eps=1e-6)
    assert can_context_kv_qwen3_norm_rope_scatter(kv, kw, cs, slots, backing, kv_offsets, **kw_args)
    assert not can_context_kv_qwen3_norm_rope_scatter(kv, kw, cs, slots, backing.view(torch.float8_e4m3fn), kv_offsets, **kw_args)
    assert not can_context_kv_qwen3_norm_rope_scatter(kv, kw, cs, slots, backing, kv_offsets.int(), **kw_args)
    assert not can_context_kv_qwen3_norm_rope_scatter(kv, kw, cs, slots, backing, kv_offsets, **{**kw_args, "value_dim": 32})
    assert not can_context_kv_qwen3_norm_rope_scatter(kv, kw, cs, slots, backing, kv_offsets, **{**kw_args, "head_dim": 63})
    with pytest.raises(ValueError):
        context_kv_qwen3_norm_rope_scatter(kv, kw, None, slots, backing, kv_offsets, **kw_args)


def _make_prepared_context_fixture(device, *, compact_prefill=False, seed=8300):
    """Build a real HybridStatePool and PreparedContext on GPU 0."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components.dflash2 import PreparedContext
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool

    torch.manual_seed(seed)
    layers, kv_heads, head_dim, hidden, aux_cols, window = 5, 8, 128, 256, 128, 64
    draft_cfg = SimpleNamespace(
        layers=layers,
        text={"hidden_size": hidden, "rms_norm_eps": 1e-6},
        attention=DraftAttentionGeometry(32, kv_heads, head_dim, head_dim, head_dim, 10000000.0, window),
    )
    pool = HybridStatePool.allocate(4, device, speculative_tokens=7, world_size=1, draft_config=draft_cfg)
    pool.backing.fill_(0xA5)

    if compact_prefill:
        batch, meta_tokens, aux_tokens = 1, window + 32, window
        metadata = Metadata.allocate(meta_tokens, batch, 1, device)
        metadata.set(
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.tensor([window + 12], dtype=torch.int32, device=device),
            torch.tensor([2], dtype=torch.int64, device=device),
            torch.zeros((1, 1), dtype=torch.int32, device=device),
            torch.arange(meta_tokens, dtype=torch.int64, device=device).reshape(1, meta_tokens),
            torch.ones(1, dtype=torch.int32, device=device),
        )
        counts = torch.tensor([window + 12], dtype=torch.int32, device=device)
    else:
        batch, block = 3, 8
        aux_tokens = batch * block
        metadata = Metadata.allocate(aux_tokens, batch, 1, device)
        metadata.set(
            torch.tensor([0, 10, 70], dtype=torch.int64, device=device),
            torch.tensor([0, block, block], dtype=torch.int32, device=device),
            torch.tensor([1, 2, 3], dtype=torch.int64, device=device),
            torch.zeros((batch, 1), dtype=torch.int32, device=device),
            torch.arange(aux_tokens, dtype=torch.int64, device=device).reshape(batch, block),
            torch.tensor([2], dtype=torch.int32, device=device),
        )
        counts = torch.tensor([0, 5, 8], dtype=torch.int32, device=device)

    aux = (torch.randn((aux_tokens, aux_cols), dtype=torch.bfloat16, device=device) * 0.3).contiguous()
    weights = SimpleNamespace(
        config=SimpleNamespace(draft=draft_cfg),
        shard=TensorParallelShard(0, 1),
        draft=SimpleNamespace(
            projection=torch.randn((hidden, aux_cols), dtype=torch.bfloat16, device=device) * 0.05,
            hidden_norm=(torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.4 + 1.0).contiguous(),
            context_kv=torch.randn((layers * 2 * kv_heads * head_dim, hidden), dtype=torch.bfloat16, device=device) * 0.05,
            layers=[
                SimpleNamespace(key_norm=(torch.randn((head_dim,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0).contiguous())
                for _ in range(layers)
            ],
        ),
    )
    with PreparationSession(device=device, autotune=False) as session:
        arena = ScratchArena(device)
        ctx = PreparedContext(
            weights, aux, metadata, pool, session=session, name="ctx",
            workspace=arena, runtime=None, coordinator=None, compact_prefill=compact_prefill,
        )
        arena.finalize()
    return ctx, pool, aux, counts, metadata


@cuda
@torch.no_grad()
@pytest.mark.parametrize("compact_prefill", [False, True])
def test_prepared_context_hybrid_pool_graph_zero_clone_and_fallback(compact_prefill):
    """PreparedContext uses fused single-backing scatter with zero backing clone, graph parity, and safe fallback."""
    from ignition.preparation.compilation import compile_forward
    from tests.components._triton_test_support import assert_cuda_graph_zero_alloc_replay

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    ctx, pool, aux, counts, metadata = _make_prepared_context_fixture(
        device, compact_prefill=compact_prefill, seed=8400 + int(compact_prefill),
    )
    assert ctx._fused_scatter is not None

    # Capture unfused reference by disabling _fused_scatter.
    saved_fused = ctx._fused_scatter
    ctx._fused_scatter = None
    ctx(aux, counts, metadata)
    ref_backing = pool.backing.clone()

    # Run compiled fused path + post-scatter read of reserved_region to confirm zero backing clone.
    ctx._fused_scatter = saved_fused
    pool.backing.fill_(0xA5)
    probe = torch.empty((1, ctx.kv_heads, ctx.key_dim), dtype=torch.bfloat16, device=device)
    draft0_key = pool.reserved_region("draft0.key")

    def step():
        ctx(aux, counts, metadata)
        probe.copy_(draft0_key[2, 0].bfloat16())

    compiled = compile_forward(step)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)
    compiled()
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated(device) - base_mem
    assert peak_delta < pool.backing.nbytes // 2, f"unexpected backing clone: peak_delta={peak_delta}, backing={pool.backing.nbytes}"

    # Verify non-draft bytes stayed 0xA5 and all draft rings match unfused reference.
    draft_mask = torch.zeros_like(pool.backing, dtype=torch.bool)
    for layer in range(len(ctx.layers)):
        for kind in ("key", "value"):
            reg = pool.layout.region(f"draft{layer}.{kind}")
            draft_mask[:, reg.offset:reg.offset + reg.nbytes] = True
            actual = pool.reserved_region(f"draft{layer}.{kind}")
            expected = ref_backing[:, reg.offset:reg.offset + reg.nbytes].view(torch.float8_e4m3fn).view_as(actual)
            if kind == "value":
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            else:
                written = expected.view(torch.uint8) != 0xA5
                assert torch.equal(actual.view(torch.uint8) != 0xA5, written)
                diff = (actual.float()[written] - expected.float()[written]).norm()
                denom = expected.float()[written].norm().clamp_min(1e-6)
                assert diff / denom < 5e-3
    assert bool((pool.backing[~draft_mask] == 0xA5).all())

    assert_cuda_graph_zero_alloc_replay(
        compiled,
        outputs=(pool.backing, probe),
        reset=lambda: (pool.backing.fill_(0xA5), probe.zero_()),
        check_determinism=True,
    )

    if not compact_prefill:
        # Fallback #1: non-Qwen3RMSNorm on layer 0 must not crash reading variance_epsilon.
        orig_layer0 = ctx.layers[0]
        ctx.layers[0] = (lambda x: x, orig_layer0[1])
        assert ctx._prepare_fused_scatter(pool) is None
        pool.backing.fill_(0xA5)
        ctx(aux, counts, metadata)
        assert not bool((pool.reserved_region("draft0.key").view(torch.uint8) == 0xA5).all())
        ctx.layers[0] = orig_layer0

        # Fallback #2: replacing a writer invokes the custom writer cleanly.
        calls = []
        orig_norm, orig_writer = ctx.layers[1]
        ctx.layers[1] = (orig_norm, lambda k, v, s: calls.append((k.shape, v.shape, s.shape)))
        ctx(aux, counts, metadata)
        assert len(calls) == 1
        ctx.layers[1] = (orig_norm, orig_writer)


class _ContextAOTRunner:
    def __init__(self, ctx, aux, counts, metadata):
        self.ctx, self.aux, self.counts, self.metadata = ctx, aux, counts, metadata

    def __call__(self):
        self.ctx(self.aux, self.counts, self.metadata)


@cuda
@torch.no_grad()
def test_prepared_context_tp_aot_guards_match_across_ranks():
    """PreparedContext with fused single-backing scatter shares AOT guards across distinct rank objects."""
    from tests.components._triton_test_support import compile_and_check_aot_guards

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    ranks = []
    for seed in (8500, 8501):
        ctx, _, aux, counts, meta = _make_prepared_context_fixture(device, seed=seed)
        assert ctx._fused_scatter is not None
        # Use linear projections so single-process b12x plan handle IDs do not mask scatter guard checks.
        wp, wkv = ctx.project.weight, ctx.project_kv.weight
        ctx.project = lambda x, w=wp: torch.nn.functional.linear(x, w)
        ctx.project_kv = lambda x, w=wkv: torch.nn.functional.linear(x, w)
        ranks.append(_ContextAOTRunner(ctx, aux, counts, meta))
    compile_and_check_aot_guards(ranks[0], ranks[1])
