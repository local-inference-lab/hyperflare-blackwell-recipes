# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare both captured resident-first passes with independently masked P8 calls."""

import hashlib
import os
from types import SimpleNamespace

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from safetensors import safe_open

from b12x.moe._shared.p8.rates import PAIR_MIX_INCREMENT, PAIR_MIX_MULTIPLIER
from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource, compile_p8_programs
from hyperflare_recipes.components.tiered_moe.experts import PreparedTieredRoutedExperts
from hyperflare_recipes.components.tiered_moe.ops import _op_fork_direct_prefetch, _op_join_predict
from hyperflare_recipes.components.tiered_moe.packer import pack_trellismx_lcm_atoms
from hyperflare_recipes.recipes.deepseek41.trellismx import ds41_inline_csf_options
from tests.components import test_tiered_moe_offload_cuda as harness
from tests.recipes.test_deepseek41_trellismx import _write_synthetic_sidecar_dir

kernel_cache_dir = harness.kernel_cache_dir
kernel_mod = harness.kernel_mod

EXPERTS = 16
WIDTH = 512
TOP_K = 6


def _packed_layer(tmp_path):
    directory, _ = _write_synthetic_sidecar_dir(
        tmp_path, tp_size=1, num_layers=1, experts=EXPERTS, hidden=WIDTH, local_inter=WIDTH,
    )
    with safe_open(directory / "layer-000-rank-0.safetensors", framework="pt") as f:
        metadata = f.metadata()
        tensors = {name: f.get_tensor(name) for name in f.keys()}
    metadata.update(
        law="procedural-npk", alphabet="e4m3", compander_scale="2.0", scale="ue8m0-k32",
        pair_mix_multiplier=str(PAIR_MIX_MULTIPLIER), pair_mix_increment=str(PAIR_MIX_INCREMENT),
        rate_assignment_sha256=hashlib.sha256(tensors["expert_rate_u8"].numpy()).hexdigest(),
        experts_k2="4", experts_p25="4", experts_k3="4", experts_k4="4",
        slice_begin="0", slice_end=str(WIDTH),
    )
    # Keep random codewords in range even at the exception positions in the scale planes.
    tensors["w13_scale_csf_exceptions"].fill_(123)
    for name in ("gate_up_suh_fp16", "down_svh_fp16", "intermediate_scales_fp16"):
        tensors[name].fill_(1)
    shards, layout = pack_trellismx_lcm_atoms(tensors, metadata, lcm_shards=2)
    raw, canonical = [], []
    for rate, slot in zip(tensors["expert_rate_u8"].tolist(), tensors["expert_slot_u16"].tolist()):
        name = metadata["rate_set"].split(",")[rate]
        offset, size, _ = layout[name]
        start = offset + slot * size
        raw.append(torch.cat([shards[i][start:start + size] for i in range(2)]))
        # The reference uses the original projections, independent of the atom packer and unpacker.
        gate_up = tensors[f"w13_trellis_{name}"][:, slot]
        down = tensors[f"w2_trellis_{name}"][slot]
        canonical.append(torch.cat((gate_up.flatten(), down.flatten())).view(torch.uint8))
    scales = {k: v for k, v in tensors.items() if not k.startswith(("w13_trellis_", "w2_trellis_"))}
    return P8TensorSource(scales, metadata), P8TensorSource(tensors, metadata), raw, canonical


def _run_replays(kernel_cache_dir, stream, layer, buffers):
    source, full_source, raw, canonical = layer
    control, pool, _, _, _, offsets, ram_offsets, state, canon, active = buffers
    device = pool.device
    options = dict(
        device=device, tp_rank=0, layer=0, topk=TOP_K, hidden=WIDTH, intermediate=WIDTH,
        world_size=1, options=ds41_inline_csf_options(),
    )
    p8 = P8NativeTPMoE(source, **options, external_stream_pool=pool)
    reference = P8NativeTPMoE(full_source, **options)
    capacity = 16
    assert p8.program_spec == reference.program_spec
    programs = compile_p8_programs(p8.program_spec, capacity, device.index)
    for runtime in (p8, reference):
        runtime.install_compiled_programs(programs, capacity)

    # Pre-complete the transfers, but leave their cookies for the real wait to retire.
    # The other layer has no misses: the auxiliary router scores without issuing I/O.
    harness._VarRateHostTransferWorker(
        control=control, device_pool=pool, device_completions=state[1],
        disk_extents=raw * 2, host_pool_bytes=0,
    )
    stride = max(t.numel() for t in raw)
    index = torch.arange(2 * EXPERTS, device=device, dtype=torch.int32)
    offsets.copy_(index.long() * stride)
    state[2][:3] = state[2].new_tensor([2, EXPERTS, stride])
    # The directory has a 16-word header and (VRAM base, capacity, RAM base, capacity) per layer.
    state[2][16:24] = state[2].new_tensor([0, EXPERTS, 0, 0, EXPERTS, EXPERTS, 0, 0])
    state[3].copy_(index)
    state[13].copy_(index % EXPERTS)
    rt = SimpleNamespace(
        config=SimpleNamespace(num_experts=EXPERTS, resident_first=True), vram_slot_needs_unpack=canon[5],
        cache_dir=str(kernel_cache_dir),
        _state_reads=[*state[:2], *state[3:], *canon], dir_meta=state[2],
        active_count=active[0], _active_reads=active[1:], vram_slot_byte_off=offsets,
        expert_rate_all=index % 4, rate_bytes=offsets.new_tensor([t.numel() for t in raw[:4]]),
        feat_scratch=torch.zeros(1, dtype=torch.bfloat16, device=device),
    )
    for rows in (1, 8, capacity):
        for concurrent in (False, True):
            _check_capture(stream, rows, rt, p8, reference, raw, canonical, buffers, concurrent)


def _check_capture(stream, rows, rt, p8, reference, raw, canonical, buffers, concurrent):
    _, pool, _, _, _, offsets, ram_offsets, state, canon, active = buffers
    device = pool.device
    stride = max(t.numel() for t in raw)
    x = torch.randn((rows, WIDTH), generator=torch.Generator().manual_seed(8)).to(device, torch.bfloat16)
    ids = torch.full((rows, TOP_K), -1, dtype=torch.int32, device=device)
    weights = torch.zeros_like(ids, dtype=torch.float32)
    router = x[:1].expand(EXPERTS, -1).contiguous()
    logits = torch.empty(2 * 8 * EXPERTS, device=device)
    auxiliary = torch.cuda.Stream(device=device)
    unpack = torch.empty((4, stride), dtype=torch.uint8, device=device)
    arena_bytes = p8.scratch_specs(device, rows)[0].nbytes
    arenas = [torch.empty(arena_bytes, dtype=torch.uint8, device=device) for _ in range(3)]
    partials = [torch.empty_like(x), torch.empty_like(x)]
    w13, w2 = p8.w13_expert_base_upload, p8.w2_expert_base
    from hyperflare_recipes.components.tiered_moe.experts import _WaitBranch

    op = SimpleNamespace(
        wait_branch=_WaitBranch(device) if concurrent else None,
        runtime=rt, _is_functional=True, _layer_handle=0,
        _layer_w13_base_upload=w13, _layer_w2_base=w2,
    )

    def captured_call():
        calls = iter(zip(partials, arenas))

        def staged(source, route_ids, scores, **kwargs):
            out, arena = next(calls)
            return p8(source, scores, route_ids, out, scratch=arena)

        op.staged = staged
        _op_fork_direct_prefetch(
            rt.dir_meta, rt._state_reads, rt.feat_scratch, [logits], x, None, ids,
            router, None, None, None, 1, 4, -1, 0, 1, 0, 8, auxiliary.cuda_stream, rt.cache_dir,
            0, 0, 0, offsets, ram_offsets, rt.expert_rate_all, rt.rate_bytes, 4,
        )
        result = PreparedTieredRoutedExperts._run_p8(
            op, x, ids, weights, (pool, unpack, ram_offsets, 2, WIDTH, 0), None, None,
        )
        _op_join_predict(rt.dir_meta, rt.feat_scratch, x, ids, weights, None, result, auxiliary.cuda_stream)
        return result

    def expected(mask):
        out = torch.full_like(x, float("nan"))
        return reference(
            x, weights.masked_fill(~mask, 0), ids.masked_fill(~mask, -1), out, scratch=arenas[2].zero_(),
        )

    captured_call()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = captured_call()

    routes = torch.arange(ids.numel(), dtype=torch.int32, device=device).view_as(ids) % EXPERTS
    routes[0, 2:4] = routes[0, :2].clone()
    scores = torch.arange(1, ids.numel() + 1, device=device).view_as(ids).float() / 128
    for case in ("empty", "hits", "misses", "mixed", "padded", "empty"):
        ids.copy_(routes)
        if case == "empty":
            ids.fill_(-1)
        elif case == "padded":
            if rows > 1:
                ids[-2:].fill_(-1)
            ids[0, -1] = -1
        valid = ids >= 0
        weights.copy_(scores.masked_fill(~valid, 0))
        chosen = ids[valid].unique()
        count = chosen.numel()
        active[0].fill_(count)
        active[1][:count].copy_(chosen)
        active[2][:count].copy_(chosen)
        active[3].fill_(-1)
        active[4].fill_(101)
        active[5].fill_(1)
        state[1].fill_(101)
        canon[5].zero_()
        early = valid.clone()
        for i, e in enumerate(chosen.tolist()):
            pending = case == "misses" or (case in ("mixed", "padded") and e % 3 == 0)
            needs_unpack = case in ("misses", "mixed", "padded") and e % 3 == 1
            if pending:
                active[3][i] = e
                state[3][e] = -1
                state[5][e] = e
                state[16][e] = e
            if pending or needs_unpack:
                early &= ids != e
            canon[5][e] = int(needs_unpack)
            slab = raw[e] if needs_unpack else canonical[e]
            pool[e * stride:e * stride + slab.numel()].copy_(slab)

        w13.zero_()
        w2.zero_()
        for scratch in (unpack, *arenas):
            scratch.fill_(255)
        for out in (*partials, result, logits):
            out.fill_(float("nan"))
        stream.synchronize()
        allocations = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        stream.synchronize()
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocations
        assert logits[:EXPERTS].isfinite().all(), case
        assert not canon[5].any() and (state[5] < 0).all(), case
        for e in chosen.tolist():
            want = canonical[e]
            assert torch.equal(pool[e * stride:e * stride + want.numel()].cpu(), want), (case, e)

        for out, mask in zip(partials, (early, valid & ~early)):
            assert out.isfinite().all(), case
            assert torch.equal(out.ne(0).any(dim=1), mask.any(dim=1)), case
            assert torch.equal(out, expected(mask)), case
        assert torch.equal(result, partials[0] + partials[1]), case
        unsplit = expected(valid)
        error = (result.float() - unsplit.float()).abs()
        scale = sum(out.float().norm() for out in (*partials, unsplit))
        relative_l2 = error.norm() / unsplit.float().norm().clamp_min(1e-20)
        print(f"rows={rows} concurrent={concurrent} {case}: max_abs={error.max().item():.6g}, relative_l2={relative_l2.item():.6g}")
        # Each partial and their sum round to BF16; cancellation can make a per-value relative error large.
        assert error.norm() <= torch.finfo(torch.bfloat16).eps * scale, case
        if case in ("empty", "hits", "misses"):
            assert torch.equal(result, unsplit), case


def test_resident_p8_replay(tmp_path, kernel_mod, kernel_cache_dir):
    layer = _packed_layer(tmp_path)
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        buffers = harness._alloc_varrate_harness(
            device=device, L=2, E=EXPERTS, num_rates=4, s_active=16 * TOP_K,
            device_pool_bytes=2 * EXPERTS * max(t.numel() for t in layer[2]),
        )
        try:
            _run_replays(kernel_cache_dir, stream, layer, buffers)
        finally:
            stream.synchronize()
            buffers[0].close()
