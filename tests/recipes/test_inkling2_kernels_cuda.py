# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU numerical reference tests for Inkling 2 Triton ring, residual, and loop kernels."""

import os

import pytest
import torch
import triton

from ignition.preparation.triton import launch_triton, prepare_triton
from hyperflare_recipes.recipes.inkling2.attention import (
    _clip_k_norm_v_save_fp8_call,
    _retain_kv_kernel,
    _stage_kv_kernel,
    batched_retain_kv_fp8,
)
from hyperflare_recipes.recipes.inkling2.loop import (
    GateWeights,
    PreparedCrossPassRouter,
    PreparedMessageGate,
    PreparedSharedQKVNormCat,
)
from hyperflare_recipes.recipes.inkling2.pool import KV_DTYPE, PAGE_TOKENS
from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires assigned CUDA device",
)


def _reference_stage(rings, values, state_rows, starts, lengths, query_start_loc, *, window, pages):
    rows, capacity = starts.numel(), pages * PAGE_TOKENS
    ring = rings[state_rows.long()].view(KV_DTYPE).view(rows, -1, *values.shape[1:])
    first = (starts - window + 1).clamp_min(0)
    positions = first[:, None] + torch.arange(capacity, device=values.device)
    previous = ring[torch.arange(rows, device=values.device)[:, None], positions.remainder(ring.shape[1])].to(values.dtype)
    index = (query_start_loc[:-1, None] + positions - starts[:, None]).clamp(0, values.shape[0] - 1)
    staged = torch.where((positions < starts[:, None])[:, :, None, None], previous, values[index])
    out_lengths = torch.where(lengths > 0, starts - first + lengths, 0).int()
    valid = (lengths[:, None] > 0) & (positions < (starts + lengths)[:, None])
    staged = torch.where(valid[:, :, None, None], staged, 0)
    return staged.clamp(-448, 448).to(KV_DTYPE).view(rows * pages, PAGE_TOKENS, *values.shape[1:]), out_lengths


def _reference_retain(rings, values, state_rows, starts, counts, query_start_loc):
    out = rings.clone()
    rows = starts.numel()
    ring = out[state_rows.long()].view(KV_DTYPE).view(rows, -1, *values.shape[1:])
    capacity = ring.shape[1]
    first = starts + counts - capacity
    positions = first[:, None] + (torch.arange(capacity, device=values.device) - first[:, None]).remainder(capacity)
    indices = (query_start_loc[:-1, None] + positions - starts[:, None]).clamp(0, values.shape[0] - 1)
    current = values[indices].clamp(-448, 448)
    keep = ((positions < starts[:, None]) | (positions < 0))[:, :, None, None]
    retained = torch.where(keep, ring.to(values.dtype), current).to(KV_DTYPE)
    retained_u8 = retained.view(torch.uint8).view(rows, -1)
    for b in range(rows):
        if int(counts[b].item()) > 0:
            out[int(state_rows[b].item())].copy_(retained_u8[b])
    return out


@torch.no_grad()
@pytest.mark.parametrize("kv_heads", [8, 2])
@pytest.mark.parametrize("mode", ["prefill_short", "prefill_wrap", "verify_mixed"])
def test_fused_kv_ring_stage_and_retain_match_reference(kv_heads, mode):
    device = torch.device("cuda:0")
    torch.manual_seed(17)
    window, ring_len = 1024, 1024 + PAGE_TOKENS
    dim = 128
    row_elems = kv_heads * dim
    state_slots = 6
    key_rings = (torch.randn(state_slots, ring_len, kv_heads, dim, device=device) * 4.0).clamp(-448, 448).to(KV_DTYPE)
    val_rings = (torch.randn(state_slots, ring_len, kv_heads, dim, device=device) * 4.0).clamp(-448, 448).to(KV_DTYPE)
    key_rings_u8 = key_rings.view(torch.uint8).view(state_slots, -1).contiguous()
    val_rings_u8 = val_rings.view(torch.uint8).view(state_slots, -1).contiguous()

    if mode == "prefill_short":
        requests, max_q, tokens = 1, 512, 512
        state_rows = torch.tensor([2], dtype=torch.int32, device=device)
        starts = torch.tensor([0], dtype=torch.int32, device=device)
        lengths = torch.tensor([317], dtype=torch.int32, device=device)
        counts = lengths.clone()
        qstart = torch.tensor([0, 317], dtype=torch.int32, device=device)
    elif mode == "prefill_wrap":
        requests, max_q, tokens = 1, 2048, 2048
        state_rows = torch.tensor([4], dtype=torch.int32, device=device)
        starts = torch.tensor([1537], dtype=torch.int32, device=device)
        lengths = torch.tensor([1400], dtype=torch.int32, device=device)
        counts = lengths.clone()
        qstart = torch.tensor([0, 1400], dtype=torch.int32, device=device)
    else:
        requests, max_q, tokens = 4, 8, 32
        state_rows = torch.tensor([5, 1, 3, 0], dtype=torch.int32, device=device)
        # Includes start=0, wrap-around start, tail start, and an inactive row (length=0).
        starts = torch.tensor([0, 1021, 2300, 1500], dtype=torch.int32, device=device)
        lengths = torch.tensor([5, 8, 3, 0], dtype=torch.int32, device=device)
        counts = torch.tensor([3, 8, 1, 0], dtype=torch.int32, device=device)
        qstart = torch.tensor([0, 5, 13, 16, 16], dtype=torch.int32, device=device)

    keys = (torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16) * 20.0)
    vals = (torch.randn(tokens, kv_heads, dim, device=device, dtype=torch.bfloat16) * 20.0)
    # Include saturation values beyond +-448 to verify clamping matches reference.
    keys[0, 0, 0] = 600.0
    vals[0, 0, 1] = -600.0

    staged_pages = -(-(window - 1 + max_q) // PAGE_TOKENS)
    cap = staged_pages * PAGE_TOKENS
    out_k = torch.empty((requests * staged_pages, PAGE_TOKENS, kv_heads, dim), dtype=KV_DTYPE, device=device)
    out_v = torch.empty_like(out_k)
    out_len = torch.empty((requests,), dtype=torch.int32, device=device)
    row_stride = key_rings_u8.stride(0)
    stage_opts = dict(
        RING_LEN=ring_len, RING_ROW_STRIDE=row_stride, WINDOW=window, CAPACITY=cap,
        ROW_ELEMS=row_elems, MAX_TOKENS=tokens, BLOCK_E=triton.next_power_of_2(row_elems), num_warps=4,
    )
    stage_args = (key_rings_u8.view(KV_DTYPE), val_rings_u8.view(KV_DTYPE), keys, vals,
                  state_rows, starts, lengths, qstart, out_k, out_v, out_len)
    stage_compiled = prepare_triton(_stage_kv_kernel, stage_args, (requests, cap, 1), **stage_opts).compiled
    launch_triton(_stage_kv_kernel, stage_compiled, stage_args, (requests, cap, 1), **stage_opts)

    ref_k, ref_len = _reference_stage(key_rings_u8, keys, state_rows, starts, lengths, qstart,
                                      window=window, pages=staged_pages)
    ref_v, _ = _reference_stage(val_rings_u8, vals, state_rows, starts, lengths, qstart,
                                window=window, pages=staged_pages)
    assert torch.equal(out_len, ref_len)
    assert torch.equal(out_k.view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(out_v.view(torch.uint8), ref_v.view(torch.uint8))

    ref_retained_k = _reference_retain(key_rings_u8, keys, state_rows, starts, counts, qstart)
    ref_retained_v = _reference_retain(val_rings_u8, vals, state_rows, starts, counts, qstart)
    retain_w = min(max_q, ring_len)
    retain_opts = dict(
        RING_LEN=ring_len, RING_ROW_STRIDE=row_stride, ROW_ELEMS=row_elems, MAX_TOKENS=tokens,
        BLOCK_E=triton.next_power_of_2(row_elems), num_warps=4,
    )
    retain_args = (key_rings_u8.view(KV_DTYPE), val_rings_u8.view(KV_DTYPE), keys, vals,
                   state_rows, starts, counts, qstart)
    retain_compiled = prepare_triton(_retain_kv_kernel, retain_args, (requests, retain_w, 1), **retain_opts).compiled
    launch_triton(_retain_kv_kernel, retain_compiled, retain_args, (requests, retain_w, 1), **retain_opts)
    assert torch.equal(key_rings_u8, ref_retained_k)
    assert torch.equal(val_rings_u8, ref_retained_v)


@torch.no_grad()
@pytest.mark.parametrize("hidden", [2304, 4608])
@pytest.mark.parametrize("sources,streams,addend", [(1, 1, False), (4, 3, False), (7, 1, True), (9, 3, True)])
@pytest.mark.parametrize("tokens", [1, 17, 512])
def test_fused_mixture_norm_matches_pytorch_reference(hidden, sources, streams, addend, tokens):
    device = torch.device("cuda:0")
    torch.manual_seed(29)
    eps = 1e-6
    inputs = tuple(torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16) for _ in range(sources))
    add = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16) if addend else None
    queries = torch.randn(streams, hidden, device=device, dtype=torch.float32) * (hidden ** -0.5)
    norms = tuple(torch.randn(hidden, device=device, dtype=torch.bfloat16) for _ in range(streams))

    op = PreparedResidualMix(inputs[0], queries, norms, sources=sources, eps=eps,
                             session=None, name="ref", addend=addend)
    actual_mix = op.mix(inputs, addend=add)
    actual_out = op(inputs, addend=add)

    # Pure-PyTorch FP32 reference.
    vals = [x.float() for x in inputs]
    if addend:
        vals[-1] = vals[-1] + add.float()
    normed = [v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) for v in vals]
    stacked = torch.stack(normed, dim=1)  # [T, S, H]
    for s in range(streams):
        scores = torch.einsum("tsh,h->ts", stacked, queries[s])
        probs = torch.softmax(scores, dim=-1)
        ref_mix = torch.einsum("ts,tsh->th", probs, stacked)
        ref_norm = ref_mix * torch.rsqrt(ref_mix.square().mean(-1, keepdim=True) + eps)
        ref_out = (ref_norm * norms[s].float()).to(torch.bfloat16)
        assert (actual_mix[s] - ref_mix).abs().max().item() <= 1e-4
        torch.testing.assert_close(actual_out[s], ref_out, rtol=1e-2, atol=1e-2)
        rel_l2 = (actual_out[s].float() - ref_out.float()).norm() / ref_out.float().norm()
        assert rel_l2.item() <= 1e-4
        cos = torch.nn.functional.cosine_similarity(actual_out[s].float().flatten(), ref_out.float().flatten(), dim=0)
        assert cos.item() >= 0.99999


def _reference_controller(dest, s0, s1, query, down, gain, forget, norm, eps):
    """Exact two-source attention-residual message + vLLM Inkling2MessageController reference."""
    n0 = s0.float() * torch.rsqrt(s0.float().square().mean(-1, keepdim=True) + eps)
    n1 = s1.float() * torch.rsqrt(s1.float().square().mean(-1, keepdim=True) + eps)
    scores = torch.stack((n0 @ query, n1 @ query), dim=-1)
    probs = torch.softmax(scores, dim=-1)
    message = probs[:, :1] * n0 + probs[:, 1:] * n1

    pair = torch.stack((dest, message), dim=1)
    pair = pair * torch.rsqrt(pair.square().mean(-1, keepdim=True) + 1e-6)
    hidden = torch.nn.functional.linear(pair.to(torch.bfloat16).flatten(1), down)
    f = torch.nn.functional.linear(hidden, forget).float()
    g = torch.nn.functional.linear(hidden, gain).float()
    blend = (1.0 - torch.tanh(f)) * dest + torch.tanh(g) * message
    normalized = blend * torch.rsqrt(blend.square().mean(-1, keepdim=True) + eps)
    return (normalized * norm.float()).to(torch.bfloat16)


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 8, 64, 512])
def test_cross_pass_router_and_fused_message_gates_match_reference(tokens):
    device = torch.device("cuda:0")
    torch.manual_seed(43)
    hidden, rank, eps = 2304, 64, 1e-6
    num_streams = 4

    s0 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    s1 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    queries = torch.randn(num_streams, hidden, device=device, dtype=torch.float32) * (hidden ** -0.5)
    dests = [torch.randn(tokens, hidden, device=device, dtype=torch.float32) for _ in range(num_streams)]
    shared_dest = dests[0]
    shared_norm = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    norms = [torch.randn(hidden, device=device, dtype=torch.bfloat16) for _ in range(num_streams)]

    raw_weights = []
    gates = []
    for idx in range(num_streams):
        down = (torch.randn(rank, 2 * hidden, device=device) * 0.02).to(torch.bfloat16)
        gain = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        forget = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        raw_weights.append((down, gain, forget))
        gw = GateWeights(
            down=down,
            forget_gain=torch.cat((forget, gain), dim=0).contiguous(),
            forget_t=forget.t().contiguous(),
            gain_t=gain.t().contiguous(),
        )
        gates.append(PreparedMessageGate(
            gw, norms[idx], stream_idx=idx, num_streams=num_streams,
            tokens=tokens, hidden=hidden, eps=eps,
        ))

    router = PreparedCrossPassRouter(queries, tokens=tokens, hidden=hidden, eps=eps)
    n0, n1, probs = router(s0, s1)

    # Independent per-stream path (global loop layers and MLP controller; exercises decode and tiled prefill paths).
    for idx in range(num_streams):
        actual = gates[idx](dests[idx], n0, n1, probs)
        ref = _reference_controller(dests[idx], s0, s1, queries[idx], *raw_weights[idx], norms[idx], eps)
        cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), ref.float().flatten(), dim=0)
        rel_l2 = (actual.float() - ref.float()).norm() / ref.float().norm()
        assert cos.item() >= 0.9999, f"tokens={tokens} stream={idx} cos={cos.item()}"
        assert rel_l2.item() <= 1.5e-2, f"tokens={tokens} stream={idx} rel_l2={rel_l2.item()}"

    # Shared-hidden Q/K/V path (sliding loop layers; exercises fused decode, fused prefill, and fallback paths).
    qkv_weights = tuple(
        GateWeights(
            down=raw_weights[idx][0],
            forget_gain=torch.cat((raw_weights[idx][2], raw_weights[idx][1]), dim=0).contiguous(),
            forget_t=raw_weights[idx][2].t().contiguous(),
            gain_t=raw_weights[idx][1].t().contiguous(),
        )
        for idx in range(3)
    )
    shared_gates = [
        PreparedMessageGate(
            qkv_weights[idx],
            shared_norm, stream_idx=idx, num_streams=num_streams,
            tokens=tokens, hidden=hidden, eps=eps,
        )
        for idx in range(3)
    ]
    qkv_cat = PreparedSharedQKVNormCat(shared_norm, base_stream=0, num_streams=num_streams,
                                       tokens=tokens, hidden=hidden, eps=eps, device=device,
                                       gates=qkv_weights)
    if qkv_cat.use_fused_decode:
        outs = qkv_cat.forward_fused(shared_dest, n0, n1, probs)
    elif qkv_cat.use_fused_prefill:
        outs = qkv_cat.apply_fused_prefill(shared_dest, n0, n1, probs)
    else:
        cat_q, cat_k, cat_v = qkv_cat(shared_dest, n0, n1, probs)
        if qkv_cat.use_fused_mix:
            outs = qkv_cat.mix_qkv(shared_dest, n0, n1, probs,
                                   shared_gates[0].compute_fg(cat_q),
                                   shared_gates[1].compute_fg(cat_k),
                                   shared_gates[2].compute_fg(cat_v))
        else:
            outs = (
                shared_gates[0].apply_with_cat(shared_dest, cat_q, n0, n1, probs),
                shared_gates[1].apply_with_cat(shared_dest, cat_k, n0, n1, probs),
                shared_gates[2].apply_with_cat(shared_dest, cat_v, n0, n1, probs),
            )
    for idx in range(3):
        ref = _reference_controller(shared_dest, s0, s1, queries[idx], *raw_weights[idx], shared_norm, eps)
        cos = torch.nn.functional.cosine_similarity(outs[idx].float().flatten(), ref.float().flatten(), dim=0)
        rel_l2 = (outs[idx].float() - ref.float()).norm() / ref.float().norm()
        assert cos.item() >= 0.9999, f"shared tokens={tokens} stream={idx} cos={cos.item()}"
        assert rel_l2.item() <= 1.5e-2, f"shared tokens={tokens} stream={idx} rel_l2={rel_l2.item()}"

    # Shared-hidden fallback without gates (exercises _norm_cat_qkv_shared_hidden, mix_qkv, and apply_with_cat).
    qkv_cat_fallback = PreparedSharedQKVNormCat(shared_norm, base_stream=0, num_streams=num_streams,
                                                tokens=tokens, hidden=hidden, eps=eps, device=device)
    cat_q, cat_k, cat_v = qkv_cat_fallback(shared_dest, n0, n1, probs)
    if qkv_cat_fallback.use_fused_mix:
        outs_fb = qkv_cat_fallback.mix_qkv(shared_dest, n0, n1, probs,
                                           shared_gates[0].compute_fg(cat_q),
                                           shared_gates[1].compute_fg(cat_k),
                                           shared_gates[2].compute_fg(cat_v))
    else:
        outs_fb = (
            shared_gates[0].apply_with_cat(shared_dest, cat_q, n0, n1, probs),
            shared_gates[1].apply_with_cat(shared_dest, cat_k, n0, n1, probs),
            shared_gates[2].apply_with_cat(shared_dest, cat_v, n0, n1, probs),
        )
    for idx in range(3):
        ref = _reference_controller(shared_dest, s0, s1, queries[idx], *raw_weights[idx], shared_norm, eps)
        cos = torch.nn.functional.cosine_similarity(outs_fb[idx].float().flatten(), ref.float().flatten(), dim=0)
        rel_l2 = (outs_fb[idx].float() - ref.float()).norm() / ref.float().norm()
        assert cos.item() >= 0.9999, f"shared fallback tokens={tokens} stream={idx} cos={cos.item()}"
        assert rel_l2.item() <= 1.5e-2, f"shared fallback tokens={tokens} stream={idx} rel_l2={rel_l2.item()}"


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 2, 4, 7, 8, 16, 32, 64])
@pytest.mark.parametrize(("hidden", "rank", "base_stream"), [(2304, 64, 0), (2304, 64, 4), (160, 16, 0)])
def test_loop_tc_splitk_qkv_and_single_stream_match_reference(tokens, hidden, rank, base_stream):
    """Tensor-Core Split-K QKV and single-stream decode gates match FP32 reference, torch.compile, and compile_forward."""
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda:0")
    torch.manual_seed(600 + tokens + hidden + rank + base_stream)
    eps = 1e-6
    num_streams = 8

    s0 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    s1 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    queries = torch.randn(num_streams, hidden, device=device, dtype=torch.float32) * (hidden ** -0.5)
    dest = torch.randn(tokens, hidden, device=device, dtype=torch.float32)
    norm_w = torch.randn(hidden, device=device, dtype=torch.bfloat16)

    raw_weights = []
    gws = []
    for _ in range(4):
        down = (torch.randn(rank, 2 * hidden, device=device) * 0.02).to(torch.bfloat16)
        gain = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        forget = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        raw_weights.append((down, gain, forget))
        gws.append(GateWeights(
            down=down,
            forget_gain=torch.cat((forget, gain), dim=0).contiguous(),
            forget_t=forget.t().contiguous(),
            gain_t=gain.t().contiguous(),
        ))

    router = PreparedCrossPassRouter(queries, tokens=tokens, hidden=hidden, eps=eps)
    n0, n1, probs = router(s0, s1)

    qkv = PreparedSharedQKVNormCat(
        norm_w, base_stream=base_stream, num_streams=num_streams,
        tokens=tokens, hidden=hidden, eps=eps, device=device, gates=tuple(gws[:3]),
    )
    assert qkv.use_fused_decode
    outs = qkv.forward_fused(dest, n0, n1, probs)
    for s in range(3):
        ref = _reference_controller(dest, s0, s1, queries[base_stream + s], *raw_weights[s], norm_w, eps)
        cos = torch.nn.functional.cosine_similarity(outs[s].float().flatten(), ref.float().flatten(), dim=0)
        rel_l2 = (outs[s].float() - ref.float()).norm() / ref.float().norm()
        assert cos.item() >= 0.9999, f"qkv T={tokens} H={hidden} R={rank} s={s} cos={cos.item()}"
        assert rel_l2.item() <= 1.5e-2, f"qkv T={tokens} H={hidden} R={rank} s={s} rel_l2={rel_l2.item()}"

    single_gate = PreparedMessageGate(
        gws[3], norm_w, stream_idx=base_stream + 3, num_streams=num_streams,
        tokens=tokens, hidden=hidden, eps=eps,
    )
    assert single_gate.use_single_tc == (2 <= tokens <= 7)
    out_single = single_gate(dest, n0, n1, probs)
    ref_single = _reference_controller(dest, s0, s1, queries[base_stream + 3], *raw_weights[3], norm_w, eps)
    cos = torch.nn.functional.cosine_similarity(out_single.float().flatten(), ref_single.float().flatten(), dim=0)
    rel_l2 = (out_single.float() - ref_single.float()).norm() / ref_single.float().norm()
    assert cos.item() >= 0.9999, f"single T={tokens} H={hidden} R={rank} cos={cos.item()}"
    assert rel_l2.item() <= 1.5e-2, f"single T={tokens} H={hidden} R={rank} rel_l2={rel_l2.item()}"

    if tokens in (4, 64) and hidden == 2304 and base_stream == 0:
        compiled_qkv = torch.compile(qkv.forward_fused, fullgraph=True)
        c_outs = compiled_qkv(dest, n0, n1, probs)
        for s in range(3):
            assert torch.equal(c_outs[s], outs[s])
        aot_qkv = compile_forward(lambda: qkv.forward_fused(dest, n0, n1, probs))
        a_outs = aot_qkv()
        for s in range(3):
            assert torch.equal(a_outs[s], outs[s])
        if single_gate.use_single_tc:
            compiled_single = torch.compile(single_gate, fullgraph=True)
            assert torch.equal(compiled_single(dest, n0, n1, probs), out_single)
            aot_single = compile_forward(lambda: single_gate(dest, n0, n1, probs))
            assert torch.equal(aot_single(), out_single)


@torch.no_grad()
def test_loop_non_power_of_two_rank_falls_back_cleanly():
    """Non-power-of-two gate rank falls back to F.linear + Triton mix without Tensor-Core Split-K."""
    device = torch.device("cuda:0")
    torch.manual_seed(707)
    tokens, hidden, rank, eps, num_streams = 4, 256, 24, 1e-6, 4
    s0 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    s1 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    queries = torch.randn(num_streams, hidden, device=device, dtype=torch.float32) * (hidden ** -0.5)
    dest = torch.randn(tokens, hidden, device=device, dtype=torch.float32)
    norm_w = torch.randn(hidden, device=device, dtype=torch.bfloat16)

    gws, raws = [], []
    for _ in range(3):
        down = (torch.randn(rank, 2 * hidden, device=device) * 0.02).to(torch.bfloat16)
        gain = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        forget = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        raws.append((down, gain, forget))
        gws.append(GateWeights(
            down=down,
            forget_gain=torch.cat((forget, gain), dim=0).contiguous(),
            forget_t=forget.t().contiguous(),
            gain_t=gain.t().contiguous(),
        ))
    router = PreparedCrossPassRouter(queries, tokens=tokens, hidden=hidden, eps=eps)
    n0, n1, probs = router(s0, s1)

    qkv = PreparedSharedQKVNormCat(
        norm_w, base_stream=0, num_streams=num_streams,
        tokens=tokens, hidden=hidden, eps=eps, device=device, gates=tuple(gws),
    )
    assert not qkv.use_fused_decode
    assert qkv.use_fused_mix
    gates_fb = [PreparedMessageGate(gws[i], norm_w, stream_idx=i, num_streams=num_streams,
                                    tokens=tokens, hidden=hidden, eps=eps) for i in range(3)]
    for g in gates_fb:
        assert not g.use_single_tc
    cq, ck, cv = qkv(dest, n0, n1, probs)
    outs_fb = qkv.mix_qkv(dest, n0, n1, probs,
                          gates_fb[0].compute_fg(cq), gates_fb[1].compute_fg(ck), gates_fb[2].compute_fg(cv))
    for i in range(3):
        ref = _reference_controller(dest, s0, s1, queries[i], *raws[i], norm_w, eps)
        assert torch.nn.functional.cosine_similarity(outs_fb[i].float().flatten(), ref.float().flatten(), dim=0).item() >= 0.9999
    got = gates_fb[0](dest, n0, n1, probs)
    ref0 = _reference_controller(dest, s0, s1, queries[0], *raws[0], norm_w, eps)
    assert torch.nn.functional.cosine_similarity(got.float().flatten(), ref0.float().flatten(), dim=0).item() >= 0.9999

    # Verify GateWeights @weight_container registration and non-specialized stream_idx=1 path.
    from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS
    assert f"{GateWeights.__module__}.{GateWeights.__qualname__}" in CONTAINER_FIELDS
    assert not any("_norm_cat_qkv_packed" in k for k in CONTAINER_FIELDS)


@torch.no_grad()
@pytest.mark.parametrize("counts_list", [[0, 0, 0, 0], [1, 0, 3, 8], [8, 2, 16, 4], [20, 0, 17, 4]])
def test_fused_clip_norm_and_batched_retain_kv_fp8_matches_reference(counts_list):
    """_clip_k_norm_v_save_fp8_call + batched_retain_kv_fp8 matches l2_clip + RMSNorm + _retain_kv_kernel."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.inkling2.arithmetic import l2_clip

    device = torch.device("cuda:0")
    torch.manual_seed(512 + sum(counts_list))
    n_local, slots, ring, tokens, kv_heads, dim = 4, 6, 16, 24, 8, 128
    row_elems = kv_heads * dim
    row_bytes = n_local * 2 * ring * row_elems + 256
    backing_ref = torch.randint(0, 255, (slots, row_bytes), dtype=torch.uint8, device=device).view(KV_DTYPE)
    backing_got = backing_ref.clone()
    k_offs = [2 * i * ring * row_elems for i in range(n_local)]
    v_offs = [(2 * i + 1) * ring * row_elems for i in range(n_local)]
    k_offs_t = torch.tensor(k_offs, dtype=torch.int64, device=device)
    v_offs_t = torch.tensor(v_offs, dtype=torch.int64, device=device)

    starts = torch.tensor([0, 5, 14, 29], dtype=torch.int32, device=device)
    qstarts = torch.tensor([0, 4, 8, 16], dtype=torch.int32, device=device)
    state_rows = torch.tensor([4, -1, 0, 2], dtype=torch.int32, device=device)
    counts = torch.tensor(counts_list, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(state_rows=state_rows, starts=starts, query_start_loc=qstarts)

    k_slab = torch.empty((n_local, tokens, row_elems), dtype=KV_DTYPE, device=device)
    v_slab = torch.empty((n_local, tokens, row_elems), dtype=KV_DTYPE, device=device)
    clip_thresh, eps = 10.0, 1e-6

    for l in range(n_local):
        k_in = torch.randn((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device) * 4.0
        v_in = torch.randn((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device) * 4.0
        k_got, v_got = _clip_k_norm_v_save_fp8_call(k_in, v_in, k_slab, v_slab, l, clip_thresh, eps)

        k_ref = l2_clip(k_in, clip_thresh)
        v_f = v_in.float()
        v_ref = (v_f * torch.rsqrt(v_f.square().mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)
        # FP32 reduction order in Triton vs PyTorch can differ by at most 1 BF16 ULP at rounding midpoints.
        assert torch.allclose(k_got.float(), k_ref.float(), rtol=1e-2, atol=1e-2)
        assert (k_got.view(torch.int16).int() - k_ref.view(torch.int16).int()).abs().max().item() <= 1
        assert torch.allclose(v_got.float(), v_ref.float(), rtol=1e-2, atol=1e-2)
        assert (v_got.view(torch.int16).int() - v_ref.view(torch.int16).int()).abs().max().item() <= 1

        k_ring_ref = backing_ref[:, k_offs[l]:k_offs[l] + ring * row_elems]
        v_ring_ref = backing_ref[:, v_offs[l]:v_offs[l] + ring * row_elems]
        # Invoke _retain_kv_kernel per layer on active rows (state_rows >= 0) as the exact reference.
        active = state_rows >= 0
        active_counts = torch.where(active, counts, torch.zeros_like(counts))
        active_srows = torch.where(active, state_rows, torch.zeros_like(state_rows))
        retain_w = min(16, ring)
        _retain_kv_kernel[(4, retain_w)](
            k_ring_ref, v_ring_ref, k_got.reshape(tokens, row_elems), v_got.reshape(tokens, row_elems),
            active_srows, starts, active_counts, qstarts,
            RING_LEN=ring, RING_ROW_STRIDE=row_bytes, ROW_ELEMS=row_elems, MAX_TOKENS=tokens,
            BLOCK_E=triton.next_power_of_2(row_elems), num_warps=4,
        )

    batched_retain_kv_fp8(
        k_slab, v_slab, backing_got, k_offs_t, v_offs_t, counts, metadata,
        ring_len=ring, ring_row_stride=row_bytes, retain_w=min(16, ring),
    )
    torch.cuda.synchronize()
    assert torch.equal(backing_got.view(torch.uint8), backing_ref.view(torch.uint8))


@torch.no_grad()
def test_batched_verify_dual_dtype_reserved_backing_aot_and_cudagraph():
    """aot_forward (StorageBackend) + CUDA-graph replay over dual-dtype reserved_backing matches eager."""
    from types import SimpleNamespace
    from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution, batched_commit_inplace
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda:0")
    torch.manual_seed(919)
    n_layers, n_local, slots, ring, tokens, kv_heads, dim = 2, 2, 6, 8, 16, 4, 128
    kv_ch = kv_heads * dim
    row_bytes = n_layers * 2 * 3 * kv_ch * 2 + n_local * 2 * ring * kv_ch + 256
    backing_init = torch.randint(0, 120, (slots, row_bytes), dtype=torch.uint8, device=device)
    backing_init.view(torch.bfloat16)[:, :n_layers * 2 * 3 * kv_ch].copy_(
        torch.randn((slots, n_layers * 2 * 3 * kv_ch), dtype=torch.bfloat16, device=device)
    )
    backing_eager = backing_init.clone()
    backing_aot = backing_init.clone()

    off = 0
    kv_offs, lk_offs, lv_offs = [], [], []
    for _ in range(n_layers):
        kv_offs.append(off // 2); off += 3 * kv_ch * 2
        kv_offs.append(off // 2); off += 3 * kv_ch * 2
    for _ in range(n_local):
        lk_offs.append(off); off += ring * kv_ch
        lv_offs.append(off); off += ring * kv_ch
    kv_offs_t = torch.tensor(kv_offs, dtype=torch.int64, device=device)
    lk_offs_t = torch.tensor(lk_offs, dtype=torch.int64, device=device)
    lv_offs_t = torch.tensor(lv_offs, dtype=torch.int64, device=device)

    starts = torch.tensor([0, 6, 12], dtype=torch.int32, device=device)
    lengths = torch.tensor([4, 10, 2], dtype=torch.int32, device=device)
    qstarts = torch.tensor([0, 4, 14, 16], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 3, 5], dtype=torch.int32, device=device)
    requests = torch.empty((tokens,), dtype=torch.int32, device=device)
    positions = torch.empty((tokens,), dtype=torch.int32, device=device)
    for r in range(3):
        s, l, q = int(starts[r]), int(lengths[r]), int(qstarts[r])
        requests[q:q + l] = r
        positions[q:q + l] = torch.arange(s, s + l, dtype=torch.int32, device=device)
    meta = SimpleNamespace(
        requests=requests, positions=positions, query_start_loc=qstarts,
        state_rows=state_rows, starts=starts, lengths=lengths,
    )
    # Includes count=0 and count > ring (10 > 8).
    counts = torch.tensor([0, 10, 2], dtype=torch.int32, device=device)

    weights_k = [torch.randn((kv_ch, 1, 4), dtype=torch.float32, device=device) for _ in range(n_layers)]
    weights_v = [torch.randn((kv_ch, 1, 4), dtype=torch.float32, device=device) for _ in range(n_layers)]
    raw_ks = [torch.randn((tokens, kv_ch), dtype=torch.bfloat16, device=device) for _ in range(n_layers)]
    raw_vs = [torch.randn((tokens, kv_ch), dtype=torch.bfloat16, device=device) for _ in range(n_layers)]

    def make_step(backing):
        b_bf16 = backing.view(torch.bfloat16)
        convs = []
        for i in range(n_layers):
            hk = b_bf16[:, kv_offs[2 * i]:kv_offs[2 * i] + 3 * kv_ch].view(slots, 3, kv_ch)
            hv = b_bf16[:, kv_offs[2 * i + 1]:kv_offs[2 * i + 1] + 3 * kv_ch].view(slots, 3, kv_ch)
            convs.append((PreparedCausalConvolution(weights_k[i], hk), PreparedCausalConvolution(weights_v[i], hv)))

        def step(cnts):
            kv_raw = torch.empty((2 * n_layers, tokens, kv_ch), dtype=torch.bfloat16, device=device)
            lk_fp8 = torch.empty((n_local, tokens, kv_ch), dtype=KV_DTYPE, device=device)
            lv_fp8 = torch.empty((n_local, tokens, kv_ch), dtype=KV_DTYPE, device=device)
            outs = []
            for i in range(n_layers):
                kc, vc = convs[i]
                k = kc.forward_save_raw(raw_ks[i], meta, kv_raw, 2 * i)
                v = vc.forward_save_raw(raw_vs[i], meta, kv_raw, 2 * i + 1)
                k, v = _clip_k_norm_v_save_fp8_call(
                    k.view(tokens, kv_heads, dim), v.view(tokens, kv_heads, dim),
                    lk_fp8, lv_fp8, i, 10.0, 1e-6,
                )
                outs.append(k)
            batched_commit_inplace(kv_raw, backing.view(torch.bfloat16), kv_offs_t, meta, cnts,
                                   row_stride_elems=row_bytes // 2)
            batched_retain_kv_fp8(lk_fp8, lv_fp8, backing.view(KV_DTYPE), lk_offs_t, lv_offs_t, cnts, meta,
                                  ring_len=ring, ring_row_stride=row_bytes, retain_w=min(10, ring))
            return outs[-1]

        return step

    eager_fn = make_step(backing_eager)
    aot_fn = make_step(backing_aot)
    out_eager = eager_fn(counts)

    compiled = compile_forward(lambda: aot_fn(counts))
    # Warmup compile_forward (StorageBackend._lower_storage) before CUDA graph capture.
    backing_aot.copy_(backing_init)
    _ = compiled()
    torch.cuda.synchronize()
    backing_aot.copy_(backing_init)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_aot = compiled()
    backing_aot.copy_(backing_init)
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_aot, out_eager)
    assert torch.equal(backing_aot, backing_eager)



@pytest.mark.parametrize("compact_logits", [False, True])
@torch.no_grad()
def test_decoder_verify_batch_commit_wiring_cuda(compact_logits):
    """PreparedDecoder + PreparedLayer + PreparedAttention batched verify/commit matches per-layer fallback on CUDA."""
    from types import SimpleNamespace
    from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution
    from hyperflare_recipes.recipes.inkling2.attention import (
        Columns, LayerCache, PreparedAttention, PreparedRingWindow, VerifyBatchSlabs,
    )
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedDecoder, PreparedLayer
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry

    device = torch.device("cuda:0")
    torch.manual_seed(20261206)
    heads, kv_heads, dim, hidden = 4, 2, 128, 256
    window, tokens, slots, pages = 128, 12, 5, 4
    local_ids = frozenset({0, 2})
    text = SimpleNamespace(
        layers=3,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=dim,
        hidden=hidden,
        window=window,
        convolution_width=4,
        local=lambda layer: layer in local_ids,
        global_layers=(1,),
        log_scaling_floor=16.0,
        log_scaling_alpha=0.1,
        qk_clip=10.0,
        relative_clip=10.0,
        eps=1e-6,
        residual_block=2,
        valid_vocabulary=32,
    )
    geometry = RankGeometry.of(text, 1)
    pool_batched = ContinuationPool.allocate(text, geometry, slots, pages, device)
    pool_batched.reserved_backing.copy_(
        torch.randint(0, 120, pool_batched.reserved_backing.shape, dtype=torch.uint8, device=device)
    )
    for cl in range(text.layers):
        for name in ("key_convolution", "value_convolution", "attention_convolution", "mlp_convolution"):
            h = pool_batched.history(cl, name)
            h.copy_(torch.randn_like(h))
    pool_fallback = ContinuationPool.allocate(text, geometry, slots, pages, device)
    pool_fallback.reserved_backing.copy_(pool_batched.reserved_backing)

    starts = torch.tensor([0, 7, 130], dtype=torch.int32, device=device)
    lengths = torch.tensor([4, 5, 3], dtype=torch.int32, device=device)
    qstarts = torch.tensor([0, 4, 9, 12], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 3, 4], dtype=torch.int32, device=device)
    requests = torch.empty((tokens,), dtype=torch.int32, device=device)
    positions = torch.empty((tokens,), dtype=torch.int32, device=device)
    for r in range(3):
        s, l, q = int(starts[r]), int(lengths[r]), int(qstarts[r])
        requests[q:q + l] = r
        positions[q:q + l] = torch.arange(s, s + l, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        token_ids=torch.arange(tokens, dtype=torch.int64, device=device) % 32,
        requests=requests,
        positions=positions,
        query_start_loc=qstarts,
        state_rows=state_rows,
        starts=starts,
        lengths=lengths,
        max_query_tokens=8,
        live_counts=torch.tensor([tokens], dtype=torch.int32, device=device),
        sample_indices=torch.tensor([0, 4, 9], dtype=torch.int64, device=device),
    )
    counts = torch.tensor([0, 4, 3], dtype=torch.int32, device=device)

    embed_w = torch.randn((32, hidden), dtype=torch.bfloat16, device=device)
    layer_specs = []
    for i in range(text.layers):
        is_local = text.local(i)
        cols = Columns.of(is_local, heads, kv_heads, dim, 4)
        proj_ws = tuple(
            torch.randn((w_out, hidden), dtype=torch.bfloat16, device=device) * 0.05
            for w_out in cols.widths()
        )
        kv_ch = kv_heads * dim
        layer_specs.append(SimpleNamespace(
            cols=cols,
            proj_ws=proj_ws,
            q_scale=torch.ones((heads, 1), dtype=torch.float32, device=device),
            r_scale=torch.ones((heads, 1), dtype=torch.float32, device=device),
            k_conv_w=torch.randn((kv_ch, 1, 4) if is_local else (4, kv_ch), dtype=torch.float32, device=device) * 0.1,
            v_conv_w=torch.randn((kv_ch, 1, 4) if is_local else (4, kv_ch), dtype=torch.float32, device=device) * 0.1,
            a_conv_w=torch.randn((hidden, 1, 4), dtype=torch.float32, device=device) * 0.1,
            m_conv_w=torch.randn((hidden, 1, 4), dtype=torch.float32, device=device) * 0.1,
            out_w=torch.randn((hidden, heads * dim), dtype=torch.bfloat16, device=device) * 0.05,
            mlp_w=torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device) * 0.05,
        ))

    def build_decoder(pool, *, batched):
        dec = object.__new__(PreparedDecoder)
        dec.weights = SimpleNamespace(
            embedding=embed_w,
            draft=None,
            config=SimpleNamespace(text=text, draft=None),
        )
        dec.pool = pool
        dec.mode = "verify"
        dec.vision_state = None
        dec.vocabulary_parallel = True
        dec.sample = True
        dec.need_output = True
        dec.rows = None
        dec.compact_logits = compact_logits
        dec.first_token = torch.zeros((1,), dtype=torch.int64, device=device)
        dec.reduction_dtype = torch.float32
        dec.reduce = lambda x: x
        dec.embedding_norm = lambda x: x
        dec.output_mix = lambda xs: (xs[-1],)
        dec.logits = lambda h: h[:, :text.valid_vocabulary].float()
        dec.gather = None
        dec.layers = []
        for i, spec in enumerate(layer_specs):
            is_local = text.local(i)
            cache = LayerCache.of(pool, i)
            attn = object.__new__(PreparedAttention)
            torch.nn.Module.__init__(attn)
            attn.layer = i
            attn.mode = "verify"
            attn.text = text
            attn.cache = cache
            attn.local = is_local
            attn.heads, attn.kv_heads, attn.dim = heads, kv_heads, dim
            attn.window, attn.ring = window, geometry.ring
            attn.columns = spec.cols
            attn.weights = SimpleNamespace(
                query_clip_scale=spec.q_scale,
                relative_clip_scale=spec.r_scale,
            )
            attn.projections = tuple(
                (lambda src, w=w: torch.nn.functional.linear(src, w)) for w in spec.proj_ws
            )
            attn.key_convolution = PreparedCausalConvolution(
                spec.k_conv_w, cache.key_history, dynamic_heads=0 if is_local else kv_heads
            )
            attn.value_convolution = PreparedCausalConvolution(
                spec.v_conv_w, cache.value_history, dynamic_heads=0 if is_local else kv_heads
            )
            attn.value_norm = lambda v: (
                v.float() * torch.rsqrt(v.float().square().mean(dim=-1, keepdim=True) + text.eps)
            ).to(torch.bfloat16)
            attn._verify = lambda v, _m: v["query"]
            attn.gate = lambda x, g: x.view(g.shape[0], -1) * torch.sigmoid(g.float()).to(torch.bfloat16)
            attn.output_projection = lambda x, w=spec.out_w: torch.nn.functional.linear(x, w).float()
            attn._ring_window = (
                PreparedRingWindow(
                    cache.key_rings,
                    cache.value_rings,
                    torch.empty((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device),
                    torch.empty((tokens, kv_heads, dim), dtype=torch.bfloat16, device=device),
                    metadata,
                    ring=geometry.ring,
                    window=window,
                    tokens=tokens,
                    counts=counts,
                    mode="verify",
                )
                if is_local else None
            )

            layer = object.__new__(PreparedLayer)
            torch.nn.Module.__init__(layer)
            layer.layer = i
            layer.cache_layer = i
            layer.text = text
            layer.mode = "verify"
            layer.reduction = lambda x: x
            layer.rows = None
            layer.reduction_dtype = torch.float32
            layer.router_dtype = torch.float32
            layer.attention = attn
            layer.input_mix = None
            layer.input_norms = (lambda x: x,)
            layer.mlp_mix = lambda xs, addend=None: (xs[-1] if addend is None else (xs[-1].float() + addend.float()).to(torch.bfloat16),)
            layer.router_projection = lambda x: x
            layer.router = lambda x, num_valid_tokens=None: SimpleNamespace(ids=None, weights=None)
            layer.experts = lambda x, ids, ws, w=spec.mlp_w: torch.nn.functional.linear(x, w).float()
            layer.attention_convolution = PreparedCausalConvolution(spec.a_conv_w, pool.history(i, "attention_convolution"))
            layer.mlp_convolution = PreparedCausalConvolution(spec.m_conv_w, pool.history(i, "mlp_convolution"))
            dec.layers.append(layer)

        examples = {}
        dec._verify_batch = (
            dec._init_batched_verify_commit(pool, text, metadata, tokens, device, examples)
            if batched else None
        )
        return dec

    dec_batched = build_decoder(pool_batched, batched=True)
    dec_fallback = build_decoder(pool_fallback, batched=False)
    assert dec_batched._verify_batch is not None
    assert dec_batched._verify_batch.local_indices == (0, -1, 1)

    h_batched, logits_batched, _, records_batched = dec_batched(metadata)
    h_fallback, logits_fallback, _, records_fallback = dec_fallback(metadata)
    assert isinstance(records_batched, VerifyBatchSlabs)
    assert isinstance(records_fallback, tuple) and len(records_fallback) == text.layers

    dec_batched.commit(counts, records_batched, metadata)
    dec_fallback.commit(counts, records_fallback, metadata)
    torch.cuda.synchronize()

    expected_rows = tokens if compact_logits else metadata.sample_indices.numel()
    assert h_batched.shape == (expected_rows, hidden)
    assert logits_batched.shape == (expected_rows, text.valid_vocabulary)
    assert torch.equal(h_batched, h_fallback)
    assert torch.equal(logits_batched, logits_fallback)
    for cl in range(text.layers):
        for name in ("key_convolution", "value_convolution", "attention_convolution", "mlp_convolution"):
            assert torch.equal(pool_batched.history(cl, name), pool_fallback.history(cl, name))
    # Local FP8 rings: Triton vs PyTorch K-clip/V-norm can differ by <= 1 BF16 ULP -> <= 1 FP8 ULP (12.5%); count=0 row is bit-exact.
    for cl in (0, 2):
        for kind in ("key", "value"):
            r_b = pool_batched.ring_rows(cl, kind).view(KV_DTYPE)
            r_f = pool_fallback.ring_rows(cl, kind).view(KV_DTYPE)
            assert torch.equal(r_b[1].view(torch.uint8), r_f[1].view(torch.uint8))
            assert torch.allclose(r_b.float(), r_f.float(), rtol=0.15, atol=1e-2)


def _prepared_kernel(kernel, arguments, grid, **options):
    return prepare_triton(kernel, arguments, grid, **options).compiled


def _nan_like(tensor):
    return torch.full_like(tensor, float("nan"))


def _one_bfloat16_step(reference):
    return reference.abs().clamp_min(1e-3) * 2 ** -8


def _bfloat16_steps(actual, expected):
    """Largest BF16 representation distance between two tensors, in units of one BF16 step."""
    assert actual.shape == expected.shape
    return ((actual.float() - expected.float()).abs() / _one_bfloat16_step(expected)).max().item()


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 6])
def test_role_grid_of_the_single_stream_norm_cat_writes_the_prepared_bytes(tokens):
    """The role grid of the single-stream norm-cat writes every prepared byte, and only those.

    A visit spreads its destination row and its cross-pass message over one program
    each instead of one program for both. Role 0 must write the destination half the
    one-program launch writes, both roles together must cover every byte of the
    prepared rows, and the message half must be the normalized message.
    """
    from hyperflare_recipes.recipes.inkling2.loop import NORM_CAT_ROLES, _norm_cat_from_cross_pass

    device = torch.device("cuda:0")
    torch.manual_seed(1000 + tokens)
    hidden, num_streams, stream_idx = 256, 4, 2
    destination = torch.randn(tokens, hidden, dtype=torch.float32, device=device) * 0.1
    n0 = (torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.1)
    n1 = (torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.1)
    probs = torch.sigmoid(torch.randn(tokens, num_streams, dtype=torch.float32, device=device))
    options = dict(
        STREAM_IDX=stream_idx, NUM_STREAMS=num_streams, HIDDEN=hidden, EPS=1e-6,
        BLOCK=triton.next_power_of_2(hidden), num_warps=8, enable_fp_fusion=False,
    )

    single_cat = _nan_like(torch.empty((tokens, 2 * hidden), dtype=torch.bfloat16, device=device))
    arguments = (destination, n0, n1, probs, single_cat)
    compiled = _prepared_kernel(_norm_cat_from_cross_pass, arguments, (tokens, 1, 1), **options)
    launch_triton(_norm_cat_from_cross_pass, compiled, arguments, (tokens, 1, 1), **options)
    torch.cuda.synchronize()
    assert not torch.isnan(single_cat[:, :hidden]).any()
    assert torch.isnan(single_cat[:, hidden:]).all()

    cat = _nan_like(single_cat)
    arguments = (destination, n0, n1, probs, cat)
    grid = (tokens, NORM_CAT_ROLES, 1)
    compiled = _prepared_kernel(_norm_cat_from_cross_pass, arguments, grid, **options)
    launch_triton(_norm_cat_from_cross_pass, compiled, arguments, grid, **options)
    torch.cuda.synchronize()
    assert not torch.isnan(cat).any()
    assert torch.equal(cat[:, :hidden], single_cat[:, :hidden])
    p1 = probs[:, stream_idx].double()
    message = (1.0 - p1)[:, None] * n0.double() + p1[:, None] * n1.double()
    inverse = torch.rsqrt((message * message).sum(dim=1, keepdim=True) / hidden + 1e-6)
    expected = (message * inverse).to(torch.bfloat16)
    assert _bfloat16_steps(cat[:, hidden:], expected) <= 1.0


@torch.no_grad()
@pytest.mark.parametrize("tokens", [1, 6])
def test_role_grid_of_the_packed_qkv_norm_cat_writes_every_stream(tokens):
    """The packed Q/K/V norm-cat spreads its three controller streams over three programs.

    A one-program launch packs Q only, the role grid packs every stream and leaves
    the Q bytes of the one-program launch unchanged, and each stream carries the
    normalized destination row and its normalized message.
    """
    from hyperflare_recipes.recipes.inkling2.loop import (
        NORM_CAT_QKV_PACKED_ROLES, _norm_cat_qkv_packed)

    device = torch.device("cuda:0")
    torch.manual_seed(1100 + tokens)
    hidden, num_streams, base_stream = 256, 4, 1
    destination = torch.randn(tokens, hidden, dtype=torch.float32, device=device) * 0.1
    n0 = (torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.1)
    n1 = (torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.1)
    probs = torch.sigmoid(torch.randn(tokens, num_streams, dtype=torch.float32, device=device))
    options = dict(
        NUM_STREAMS=num_streams, T=tokens, HIDDEN=hidden, EPS=1e-6,
        BLOCK=triton.next_power_of_2(hidden), num_warps=8, enable_fp_fusion=False,
    )

    packed = _nan_like(torch.empty((3, tokens, 2 * hidden), dtype=torch.bfloat16, device=device))
    arguments = (destination, n0, n1, probs, packed, base_stream)
    compiled = _prepared_kernel(_norm_cat_qkv_packed, arguments, (tokens, 1, 1), **options)
    launch_triton(_norm_cat_qkv_packed, compiled, arguments, (tokens, 1, 1), **options)
    torch.cuda.synchronize()
    assert not torch.isnan(packed[0]).any()
    assert torch.isnan(packed[1]).all() and torch.isnan(packed[2]).all()

    packed = _nan_like(packed)
    arguments = (destination, n0, n1, probs, packed, base_stream)
    grid = (tokens, NORM_CAT_QKV_PACKED_ROLES, 1)
    compiled = _prepared_kernel(_norm_cat_qkv_packed, arguments, grid, **options)
    launch_triton(_norm_cat_qkv_packed, compiled, arguments, grid, **options)
    torch.cuda.synchronize()
    assert not torch.isnan(packed).any()
    expected_destination = (destination.double() * torch.rsqrt(
        destination.double().square().sum(1, keepdim=True) / hidden + 1e-6)).to(torch.bfloat16)
    for stream in range(3):
        assert torch.equal(packed[stream, :, :hidden], expected_destination)
        p1 = probs[:, base_stream + stream].double()
        message = (1.0 - p1)[:, None] * n0.double() + p1[:, None] * n1.double()
        inverse = torch.rsqrt((message * message).sum(dim=1, keepdim=True) / hidden + 1e-6)
        expected = (message * inverse).to(torch.bfloat16)
        assert _bfloat16_steps(packed[stream, :, hidden:], expected) <= 1.0


@pytest.fixture
def _fp32_projection_reduction():
    """Accumulate the reference projections in FP32, the accumulation of the compiled graph."""
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    yield
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def _gate_weights(device, hidden, rank, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    down = (torch.randn(rank, 2 * hidden, dtype=torch.bfloat16, device=device,
                        generator=generator) * 0.02)
    gain = (torch.randn(hidden, rank, dtype=torch.bfloat16, device=device,
                        generator=generator) * 0.02)
    forget = (torch.randn(hidden, rank, dtype=torch.bfloat16, device=device,
                          generator=generator) * 0.02)
    return GateWeights(
        down=down,
        forget_gain=torch.cat((forget, gain), dim=0).contiguous(),
        forget_t=forget.t().contiguous(),
        gain_t=gain.t().contiguous(),
    )


@torch.no_grad()
@pytest.mark.usefixtures("_fp32_projection_reduction")
def test_decode_rank_projection_reproduces_the_linear_pair():
    """The two decode rank-projection launches write the row the `F.linear` pair writes.

    A one-row visit streams both gate weights once and reduces inside the program,
    so the projection stops scaling with the split-K plan of the compiled graph.
    The row it stores must be the row the pair stores, which rounds the rank row and
    the forget/gain row to BF16 at the same two points, and it must stay within one
    BF16 step of a float64 reference of the pair.
    """
    from hyperflare_recipes.recipes.inkling2.loop import RANK_PROJECTION_MAX_TOKENS

    device = torch.device("cuda:0")
    hidden, rank, num_streams, tokens = 512, 32, 4, RANK_PROJECTION_MAX_TOKENS
    weights = _gate_weights(device, hidden, rank, 1400)
    norm = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    gate = PreparedMessageGate(weights, norm, stream_idx=0, num_streams=num_streams,
                               tokens=tokens, hidden=hidden, eps=1e-6)
    assert gate._decode_projection
    generator = torch.Generator(device=device).manual_seed(1401)
    cat = torch.randn(tokens, 2 * hidden, dtype=torch.bfloat16, device=device,
                      generator=generator) * 0.1

    projected = gate.project_rank(cat)
    reference = torch.nn.functional.linear(torch.nn.functional.linear(cat, gate.down_w), gate.fg_w)
    torch.cuda.synchronize()
    assert torch.equal(projected, reference)
    assert tuple(gate._rank_grid) == (rank, tokens, 1)
    assert gate._gate_projection_grid[0] * 32 == 2 * hidden
    rank_row = (cat.double() @ gate.down_w.double().t()).to(torch.bfloat16)
    expected = (rank_row.double() @ gate.fg_w.double().t()).to(torch.bfloat16)
    assert _bfloat16_steps(projected, expected) <= 1.0


@torch.no_grad()
@pytest.mark.usefixtures("_fp32_projection_reduction")
def test_wide_visit_keeps_the_linear_pair():
    """A visit above the decode row counts keeps the prepared `F.linear` pair."""
    from hyperflare_recipes.recipes.inkling2.loop import RANK_PROJECTION_MAX_TOKENS

    device = torch.device("cuda:0")
    hidden, rank, num_streams = 256, 16, 4
    tokens = RANK_PROJECTION_MAX_TOKENS + 1
    weights = _gate_weights(device, hidden, rank, 1500)
    norm = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    gate = PreparedMessageGate(weights, norm, stream_idx=0, num_streams=num_streams,
                               tokens=tokens, hidden=hidden, eps=1e-6)
    assert not gate._decode_projection
    generator = torch.Generator(device=device).manual_seed(1501)
    cat = torch.randn(tokens, 2 * hidden, dtype=torch.bfloat16, device=device,
                      generator=generator) * 0.1
    projected = gate.project_rank(cat)
    reference = torch.nn.functional.linear(torch.nn.functional.linear(cat, gate.down_w), gate.fg_w)
    torch.cuda.synchronize()
    assert torch.equal(projected, reference)
    assert torch.equal(gate.compute_fg(cat), reference)


@torch.no_grad()
@pytest.mark.usefixtures("_fp32_projection_reduction")
def test_decode_projection_matches_the_visit_of_the_unchanged_path():
    """The whole decode gate visit keeps the bytes of the chain that runs the `F.linear` pair."""
    device = torch.device("cuda:0")
    hidden, rank, num_streams, tokens = 512, 32, 4, 1
    torch.manual_seed(1600)
    weights = _gate_weights(device, hidden, rank, 1600)
    norm = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    gate = PreparedMessageGate(weights, norm, stream_idx=0, num_streams=num_streams,
                               tokens=tokens, hidden=hidden, eps=1e-6)
    destination = torch.randn(tokens, hidden, dtype=torch.float32, device=device) * 0.1
    n0 = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.1
    n1 = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.1
    probs = torch.sigmoid(torch.randn(tokens, num_streams, dtype=torch.float32, device=device))
    generator = torch.Generator(device=device).manual_seed(1601)
    cat = torch.randn(tokens, 2 * hidden, dtype=torch.bfloat16, device=device,
                      generator=generator) * 0.1
    with_decode = gate.apply_with_cat(destination, cat, n0, n1, probs)
    gate._decode_projection = False
    without_decode = gate.apply_with_cat(destination, cat, n0, n1, probs)
    torch.cuda.synchronize()
    assert torch.equal(with_decode, without_decode)


@torch.no_grad()
@pytest.mark.parametrize("tokens", [512, 2048])
def test_prefill_message_gate_is_bit_deterministic(tokens):
    """Zero-intermediate prefill message gates (single and shared-QKV) must be bit-deterministic."""
    device = torch.device("cuda:0")
    torch.manual_seed(71)
    hidden, rank, eps = 2304, 64, 1e-6
    s0 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    s1 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    queries = torch.randn(4, hidden, device=device, dtype=torch.float32) * (hidden ** -0.5)
    dest = torch.randn(tokens, hidden, device=device, dtype=torch.float32)
    norm = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    qkv_weights = []
    for _ in range(3):
        down = (torch.randn(rank, 2 * hidden, device=device) * 0.02).to(torch.bfloat16)
        gain = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        forget = (torch.randn(hidden, rank, device=device) * 0.02).to(torch.bfloat16)
        qkv_weights.append(GateWeights(
            down=down,
            forget_gain=torch.cat((forget, gain), dim=0).contiguous(),
            forget_t=forget.t().contiguous(),
            gain_t=gain.t().contiguous(),
        ))
    gate = PreparedMessageGate(qkv_weights[0], norm, stream_idx=0, num_streams=4, tokens=tokens, hidden=hidden, eps=eps)
    qkv_cat = PreparedSharedQKVNormCat(
        norm, base_stream=0, num_streams=4, tokens=tokens, hidden=hidden, eps=eps, device=device,
        gates=tuple(qkv_weights),
    )
    router = PreparedCrossPassRouter(queries, tokens=tokens, hidden=hidden, eps=eps)
    n0, n1, probs = router(s0, s1)
    first = gate(dest, n0, n1, probs)
    first_qkv = qkv_cat.apply_fused_prefill(dest, n0, n1, probs)
    for _ in range(5):
        assert torch.equal(first, gate(dest, n0, n1, probs))
        again_qkv = qkv_cat.apply_fused_prefill(dest, n0, n1, probs)
        for a, b in zip(first_qkv, again_qkv, strict=True):
            assert torch.equal(a, b)
