# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and CPU unit tests for SM121 FP8 BQ=4 sparse attention and GDN L2-ring prefill."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch


def _require_sm121():
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 required")
    return device


def _ref_sparse_gqa(
    query,
    k_cache,
    v_cache,
    selected,
    block_table,
    requests,
    positions,
    gate,
    k_scale,
    v_scale,
    page_size,
    *,
    direct_groups: bool = True,
):
    rows, q_heads, dim = query.shape
    kv_heads = k_cache.shape[2]
    group = q_heads // kv_heads
    table_width = block_table.shape[1]
    out = torch.zeros((rows, q_heads, dim), dtype=torch.bfloat16, device=query.device)
    scale = 1.0 / math.sqrt(dim)
    for r in range(rows):
        req = int(requests[r].item())
        if req < 0:
            continue
        pos = int(positions[r].item())
        if direct_groups:
            n_groups = (pos + 1) // 4
            tail_start = n_groups * 4
            tok_list = []
            if n_groups <= 512:
                if tail_start > 0:
                    tok_list.append(torch.arange(tail_start, device=query.device, dtype=torch.int32))
            else:
                g_ids = selected[r]
                g_ids = g_ids[(g_ids >= 0) & (g_ids < n_groups)]
                if g_ids.numel() > 0:
                    base = (g_ids[:, None] * 4 + torch.arange(4, device=query.device)[None, :]).reshape(-1)
                    tok_list.append(base[base < tail_start])
            if tail_start <= pos:
                tok_list.append(torch.arange(tail_start, pos + 1, device=query.device, dtype=torch.int32))
            if not tok_list:
                continue
            toks = torch.unique(torch.cat(tok_list), sorted=True)
        else:
            sel = selected[r]
            toks = sel[(sel >= 0) & (sel <= pos)]
            if toks.numel() == 0:
                continue
        page_idx = (toks // page_size).long()
        valid = page_idx < table_width
        toks = toks[valid]
        page_idx = page_idx[valid]
        if toks.numel() == 0:
            continue
        pages = block_table[req, page_idx]
        mapped = pages >= 0
        toks = toks[mapped]
        pages = pages[mapped]
        if toks.numel() == 0:
            continue
        offs = (toks % page_size).long()
        k_tok = k_cache[pages, offs].float() * float(k_scale.item())
        v_tok = v_cache[pages, offs].float() * float(v_scale.item())
        for h in range(kv_heads):
            q_h = query[r, h * group : (h + 1) * group].float()
            logits = (q_h @ k_tok[:, h, :].T) * scale
            probs = torch.softmax(logits, dim=-1)
            att = probs @ v_tok[:, h, :]
            g_h = torch.sigmoid(gate[r, h * group : (h + 1) * group].float())
            out[r, h * group : (h + 1) * group] = (att * g_h).to(torch.bfloat16)
    return out


@pytest.mark.parametrize("rows", [512, 2048])
def test_sm121_fp8_sparse_attention_matches_fp32_reference(rows: int):
    device = _require_sm121()
    from b12x.quantization import mxfp8

    from hyperflare_recipes.components.sm121_fp8_sparse_attention import PreparedFp8SparseAttention

    torch.manual_seed(123 + rows)
    q_heads, kv_heads, dim = 16, 2, 256
    page_size = 64
    pages_per_req = 64  # covers up to 4096 positions per request
    num_pages = 3 * pages_per_req

    query = torch.randn((rows, q_heads, dim), dtype=torch.bfloat16, device=device) * 0.5
    gate = torch.randn((rows, q_heads, dim), dtype=torch.bfloat16, device=device) * 0.5
    k_raw = torch.randn((num_pages, page_size, kv_heads, dim), dtype=torch.float32, device=device) * 0.5
    v_raw = torch.randn((num_pages, page_size, kv_heads, dim), dtype=torch.float32, device=device) * 0.5
    k_cache = k_raw.to(torch.float8_e4m3fn)
    v_cache = v_raw.to(torch.float8_e4m3fn)
    # Non-unit descales exercise K/V descaling arithmetic end-to-end.
    k_descale = torch.tensor([1.25], dtype=torch.float32, device=device)
    v_descale = torch.tensor([0.75], dtype=torch.float32, device=device)

    # Request 0: dense causal (pos 0..split-1, BlockMode=1, plus boundary at split-1 -> BlockMode=2)
    # Request 1: sparse top-512 (pos 2200..2200+len1-1, boundary at split -> BlockMode=2, rest BlockMode=0)
    # Request 2: all-unmapped page (-1 in block_table) verifying zero NaNs
    # Trailing rows: inactive (req_id=-1, BlockMode=2 -> exact zeroing)
    # Production QSAMetadata uses int64 for request_ids and query_positions.
    live_rows = rows - 16
    unmapped_end = rows - 12
    split = rows // 2 + 3
    requests = torch.full((rows,), -1, dtype=torch.int64, device=device)
    positions = torch.zeros((rows,), dtype=torch.int64, device=device)
    requests[:split] = 0
    positions[:split] = torch.arange(split, dtype=torch.int64, device=device)
    requests[split:live_rows] = 1
    positions[split:live_rows] = 2200 + torch.arange(live_rows - split, dtype=torch.int64, device=device)
    requests[live_rows:unmapped_end] = 2
    positions[live_rows:unmapped_end] = torch.arange(unmapped_end - live_rows, dtype=torch.int64, device=device)

    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(3, pages_per_req)
    block_table[2, :] = -1

    use_direct = rows >= 2048
    if use_direct:
        # Poison dense rows with sentinel garbage (999999) to prove Mode 1 and Mode 2
        # never read Selected when ((q_pos + 1) // 4) <= 512.
        selected = torch.full((rows, 512), 999999, dtype=torch.int32, device=device)
        for r in range(unmapped_end):
            pos = int(positions[r].item())
            max_g = (pos + 1) // 4
            if max_g > 512:
                base_g = torch.linspace(0, max_g - 1, 512, device=device).long().to(torch.int32)
                selected[r] = base_g
        # Inject an out-of-range tail group ID on a sparse boundary row to prove pos < tail_base filtering.
        selected[split, 511] = (int(positions[split].item()) + 1) // 4
    else:
        selected = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
        for r in range(unmapped_end):
            pos = int(positions[r].item())
            cnt = min(pos + 1, 64)
            selected[r, :cnt] = torch.arange(pos + 1 - cnt, pos + 1, dtype=torch.int32, device=device)

    shapes = mxfp8.dense_rows_storage_shapes(rows, q_heads * dim)
    # Poison bound MXFP8 output buffers with non-zero bytes and non-127 scales to verify
    # inactive/unmapped rows are actively zeroed by the kernel rather than preserved.
    enc_vals = torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device)
    enc_vals.view(torch.uint8).fill_(0x3C)
    enc_sr = torch.full(shapes[1], 131, dtype=torch.uint8, device=device)
    enc_sm = torch.full(shapes[2], 131, dtype=torch.uint8, device=device)
    enc_example = mxfp8.dense_rows_from_bases(enc_vals, enc_sr, enc_sm)
    out_buf = torch.full_like(query, 3.0)
    sparse = PreparedFp8SparseAttention(
        query, k_cache, v_cache, selected, block_table, requests, positions, out_buf,
        gate=gate, k_descale=k_descale, v_descale=v_descale, encoded=enc_example,
    )
    assert sparse.outputs_mxfp8
    assert sparse.use_bq4 == use_direct

    o_vals, o_sr, o_sm = sparse(k_cache, v_cache)
    torch.cuda.synchronize(device)

    vals_f = o_vals.float().view(rows, q_heads * dim // 32, 32)
    scales_f = torch.exp2(o_sr.float() - 127.0).unsqueeze(-1)
    got_f = (vals_f * scales_f).view(rows, q_heads, dim)
    assert torch.isfinite(got_f).all()
    torch.testing.assert_close(
        got_f[live_rows:], torch.zeros_like(got_f[live_rows:]), atol=0.0, rtol=0.0
    )

    # Exercise the functional() path used by PreparedAttention in production.
    sparse.functional(session=None)
    fo_vals, fo_sr, fo_sm = sparse(
        k_cache, v_cache, query=query, selected=selected, block_table=block_table,
        requests=requests, positions=positions, gate=gate, k_descale=k_descale, v_descale=v_descale,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(fo_vals.view(torch.uint8), o_vals.view(torch.uint8), atol=0.0, rtol=0.0)
    torch.testing.assert_close(fo_sr, o_sr, atol=0.0, rtol=0.0)
    torch.testing.assert_close(fo_sm, o_sm, atol=0.0, rtol=0.0)

    sparse_bf16 = PreparedFp8SparseAttention(
        query, k_cache, v_cache, selected, block_table, requests, positions, out_buf,
        gate=gate, k_descale=k_descale, v_descale=v_descale, encoded=None,
    )
    got_bf16 = sparse_bf16(k_cache, v_cache)
    torch.cuda.synchronize(device)
    assert torch.isfinite(got_bf16).all()
    torch.testing.assert_close(
        got_bf16[live_rows:], torch.zeros_like(got_bf16[live_rows:]), atol=0.0, rtol=0.0
    )

    sparse_bf16.functional(session=None)
    fgot_bf16 = sparse_bf16(
        k_cache, v_cache, query=query, selected=selected, block_table=block_table,
        requests=requests, positions=positions, gate=gate, k_descale=k_descale, v_descale=v_descale,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(fgot_bf16, got_bf16, atol=0.0, rtol=0.0)

    ref_mx = mxfp8.quantize_mxfp8_rows_torch(got_bf16.flatten(1))
    torch.testing.assert_close(o_vals.view(torch.uint8), ref_mx.values.view(torch.uint8), atol=0.0, rtol=0.0)
    torch.testing.assert_close(o_sr, ref_mx.scale_rows.view(torch.uint8), atol=0.0, rtol=0.0)
    torch.testing.assert_close(o_sm.permute(3, 4, 1, 5, 2, 0), ref_mx.scale_mma.view(torch.uint8), atol=0.0, rtol=0.0)

    sample_rows = [0, 1, 3, 4, 15, split - 2, split - 1, split, split + 1, split + 8, live_rows - 1, live_rows]
    ref = _ref_sparse_gqa(
        query[sample_rows], k_cache, v_cache, selected[sample_rows], block_table,
        requests[sample_rows], positions[sample_rows], gate[sample_rows], k_descale, v_descale,
        page_size, direct_groups=use_direct,
    ).float()
    for idx, r in enumerate(sample_rows):
        if r >= live_rows:
            torch.testing.assert_close(got_bf16[r].float(), ref[idx], atol=0.0, rtol=0.0)
            continue
        cos = torch.nn.functional.cosine_similarity(
            got_bf16[r].float().flatten(), ref[idx].flatten(), dim=0
        ).item()
        assert cos > 0.996, f"row={r} pos={positions[r].item()} req={requests[r].item()} cosine={cos}"


def test_sm121_fp8_sparse_bq4_mixed_dense_sparse_boundary_2048_2051():
    """Verify BQ=4 routes the mixed dense/sparse block p0=2048..p3=2051 to Mode 2 without OOB reads."""
    device = _require_sm121()
    from b12x.quantization import mxfp8

    from hyperflare_recipes.components.sm121_fp8_sparse_attention import PreparedFp8SparseAttention

    torch.manual_seed(2051)
    rows, q_heads, kv_heads, dim = 2048, 16, 2, 256
    page_size = 64
    pages_per_req = 64  # covers up to 4096 positions
    num_pages = pages_per_req

    query = torch.randn((rows, q_heads, dim), dtype=torch.bfloat16, device=device) * 0.5
    gate = torch.randn((rows, q_heads, dim), dtype=torch.bfloat16, device=device) * 0.5
    k_cache = (torch.randn((num_pages, page_size, kv_heads, dim), dtype=torch.float32, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    v_cache = (torch.randn((num_pages, page_size, kv_heads, dim), dtype=torch.float32, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    k_descale = torch.tensor([1.1], dtype=torch.float32, device=device)
    v_descale = torch.tensor([0.9], dtype=torch.float32, device=device)

    # Align a contiguous request starting at pos=1024 so block 256 (rows 1024..1027) spans
    # p0=2048, p1=2049, p2=2050 (dense: n_groups == 512) and p3=2051 (sparse: n_groups == 513).
    requests = torch.zeros((rows,), dtype=torch.int64, device=device)
    positions = 1024 + torch.arange(rows, dtype=torch.int64, device=device)
    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(1, pages_per_req)

    # Poison every dense Selected row with values that overflow int32 gid * 4 / uint32 gid << 2
    # (0x2000_0000 -> -2^31 after * 4; 0x7FFF_FFFF -> wraps in gid << 2).
    selected = torch.full((rows, 512), 0x2000_0000, dtype=torch.int32, device=device)
    selected[:, 1::2] = 0x7FFF_FFFF
    for r in range(rows):
        pos = int(positions[r].item())
        n_groups = (pos + 1) // 4
        if n_groups > 512:
            selected[r] = torch.linspace(0, n_groups - 1, 512, device=device).long().to(torch.int32)
    # Also inject overflow poison in one slot of sparse row p=2051 (row 1027) and p=2052 (row 1028)
    # to confirm both Mode 2 and Mode 0 filter gid >= n_groups before shifting or indexing BlockTable.
    selected[1027, 511] = 0x2000_0000
    selected[1028, 511] = 0x7FFF_FFFF

    shapes = mxfp8.dense_rows_storage_shapes(rows, q_heads * dim)
    enc_example = mxfp8.dense_rows_from_bases(
        torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device),
        torch.empty(shapes[1], dtype=torch.uint8, device=device),
        torch.empty(shapes[2], dtype=torch.uint8, device=device),
    )
    out_buf = torch.empty_like(query)
    sparse = PreparedFp8SparseAttention(
        query, k_cache, v_cache, selected, block_table, requests, positions, out_buf,
        gate=gate, k_descale=k_descale, v_descale=v_descale, encoded=enc_example,
    )
    assert sparse.use_bq4 and sparse.outputs_mxfp8
    o_vals, o_sr, _ = sparse(k_cache, v_cache)
    torch.cuda.synchronize(device)

    got_f = (o_vals.float().view(rows, q_heads * dim // 32, 32) * torch.exp2(o_sr.float() - 127.0).unsqueeze(-1)).view(
        rows, q_heads, dim
    )
    assert torch.isfinite(got_f).all()

    # Check Mode 1 block (2044..2047), mixed boundary Mode 2 block (2048..2051), and Mode 0 block (2052..2055).
    check_rows = list(range(1020, 1032))
    ref = _ref_sparse_gqa(
        query[check_rows], k_cache, v_cache, selected[check_rows], block_table,
        requests[check_rows], positions[check_rows], gate[check_rows], k_descale, v_descale,
        page_size, direct_groups=True,
    ).float()
    for idx, r in enumerate(check_rows):
        cos = torch.nn.functional.cosine_similarity(
            got_f[r].flatten(), ref[idx].flatten(), dim=0
        ).item()
        assert cos > 0.994, f"row={r} pos={positions[r].item()} cosine={cos}"


def test_gdn_l2_ring_matches_linear_prefill_bit_exact():
    device = _require_sm121()
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.quantization import mxfp8
    from b12x.sequence import gdn_prefill, short_conv
    from b12x.testing.delta_prefill_cases import PrefillCase, make_inputs

    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from hyperflare_recipes.components.gdn_l2_ring import (
        PreparedGdnL2Ring,
        _gdn_prefill_l2_ring_op,
    )

    torch.manual_seed(9)
    key_heads, value_heads, head_dim = 16, 32, 128
    conv_dim = (2 * key_heads + value_heads) * head_dim
    tokens = 2048
    max_seqs = 2
    state_slots = 12
    conv_len = 4

    # num_tokens = 1912 < tokens = 2048 exercises _zero_inactive_mxfp8_tail_kernel.
    case = PrefillCase(recipe="gdn", key_heads=key_heads, value_heads=value_heads, lengths=(512, 1400))
    vals = make_inputs(case, device=device)
    args = dict(vals)
    a_live, b_live = args.pop("raw_g"), args.pop("raw_beta")
    args["a"] = torch.zeros((tokens, value_heads), dtype=a_live.dtype, device=device)
    args["b"] = torch.zeros((tokens, value_heads), dtype=b_live.dtype, device=device)
    args["a"][: a_live.shape[0]] = a_live
    args["b"][: b_live.shape[0]] = b_live

    projected = torch.randn((tokens, conv_dim), dtype=torch.bfloat16, device=device) * 0.25
    z = torch.randn((tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.25
    conv_weight = torch.randn((conv_dim, conv_len), dtype=torch.bfloat16, device=device) * 0.1
    norm_weight = torch.randn((head_dim,), dtype=torch.float32, device=device) * 0.2 + 1.0

    # Mix fresh=True (seq 0) and fresh=False with non-zero conv_state (seq 1) to exercise history taps.
    conv_slots = torch.arange(max_seqs, dtype=torch.int64, device=device)
    fresh = torch.tensor([True, False], dtype=torch.bool, device=device)
    accepted = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
    conv_state_init = torch.randn((state_slots, conv_dim, conv_len - 1), dtype=torch.bfloat16, device=device) * 0.2
    conv_state_lin = conv_state_init.clone()
    conv_state_ring = conv_state_init.clone()

    convolved = torch.empty_like(projected)
    conv_caps = short_conv.Caps(
        device=device,
        mode="prefill",
        channels=conv_dim,
        kernel_size=conv_len,
        max_tokens=tokens,
        max_seqs=max_seqs,
        max_state_slots=state_slots,
    )
    conv_args = {
        "x": projected, "conv_weight": conv_weight, "query_start_loc": args["cu_seqlens"],
        "state_slot_ids": conv_slots, "state_is_fresh": fresh, "num_accepted_tokens": accepted,
        "conv_state": conv_state_lin, "out": convolved, "num_seqs": args["num_seqs"],
        "num_tokens": args["num_tokens"],
    }
    conv_plan = short_conv.plan(conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args))

    rec_state_lin = args["recurrent_state"].clone()
    rec_state_ring = args["recurrent_state"].clone()
    out_lin = torch.empty((tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device)

    rec_caps = gdn_prefill.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=int(args["cu_seqlens"].numel() - 1),
        max_state_slots=int(args["recurrent_state"].shape[0]),
        key_heads=key_heads,
        value_heads=value_heads,
        head_dim=head_dim,
        model_dtype=torch.bfloat16,
        state_dtype=args["recurrent_state"].dtype,
        intermediate_dtype=torch.bfloat16,
        qk_l2norm=True,
        checkpoint_export=True,
        null_state_index=0,
    )
    lin_rec_args = dict(
        args,
        q=convolved[:, : key_heads * head_dim].view(tokens, key_heads, head_dim),
        k=convolved[:, key_heads * head_dim : 2 * key_heads * head_dim].view(tokens, key_heads, head_dim),
        v=convolved[:, 2 * key_heads * head_dim :].view(tokens, value_heads, head_dim),
        recurrent_state=rec_state_lin,
        output=out_lin,
    )
    rec_plan = gdn_prefill.plan(rec_caps, invocation=gdn_prefill.invocation_from_tensors(**lin_rec_args))
    saved = {}

    def prep_conv(st):
        specs = conv_plan.scratch_specs()
        sc = {sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=device) for sp in specs}
        b = st.bind(plan=conv_plan, **conv_args, scratch=tuple(sc.values()))
        saved["conv_b"] = b
        return PreparedCall(run=lambda: st.run(b), owners=(*sc.values(), b))

    def prep_rec(st):
        (spec,) = st.layout.scratch_specs()
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        b = st.bind(scratch=sc, **lin_rec_args)
        saved["rec_b"] = b
        return PreparedCall(run=lambda: st.run(b), owners=(sc, b))

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        session.prepare((
            conv_plan.request(name="conv", prepare_call=prep_conv),
            rec_plan.request(name="rec", prepare_call=prep_rec),
        ))
        conv_state_lin.copy_(conv_state_init)
        rec_state_lin.copy_(args["recurrent_state"])
        conv_plan.prepared.state.run(saved["conv_b"])
        rec_plan.prepared.state.run(saved["rec_b"])

        shapes = mxfp8.dense_rows_storage_shapes(tokens, value_heads * head_dim)
        enc_lin = (
            torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device),
            torch.empty(shapes[1], dtype=torch.uint8, device=device),
            torch.empty(shapes[2], dtype=torch.uint8, device=device),
        )
        out_norm = PreparedGatedRMSNorm(
            out_lin, z, norm_weight, None, args["num_tokens"],
            eps=1e-6, round_normalized=True, activation="silu",
            encoded=mxfp8.dense_rows_from_bases(*enc_lin),
        )
        out_norm()

        # Exercise the default window_tiles=None path (preserving tuned base.window_tiles).
        ring = PreparedGdnL2Ring(
            recurrent_plan=rec_plan,
            conv_plan=conv_plan,
            key_heads=key_heads,
            value_heads=value_heads,
            tokens=tokens,
            max_seqs=int(args["cu_seqlens"].numel() - 1),
            conv_state=conv_state_ring,
            gate_row_stride=z.view(tokens, -1).stride(0),
            norm_eps=1e-6,
            round_normalized=True,
            bf16_weight=False,
            silu_gate=True,
            norm_before_gate=True,
            weight_per_head=False,
            scale=head_dim ** -0.5,
            eps=1e-6,
            device=device,
        )
        ws_warm = torch.empty((ring.workspace_nbytes,), dtype=torch.uint8, device=device)
        ws_run = torch.empty((ring.workspace_nbytes,), dtype=torch.uint8, device=device)
        gathered = torch.empty(
            (int(args["cu_seqlens"].numel() - 1), ring.channels, ring.conv_state_length),
            dtype=torch.bfloat16,
            device=device,
        )
        enc_ring = (
            torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device),
            torch.empty(shapes[1], dtype=torch.uint8, device=device),
            torch.empty(shapes[2], dtype=torch.uint8, device=device),
        )
        ring.prewarm(
            projected=projected, z=z, a=args["a"], b=args["b"],
            conv_weight=conv_weight, A_log=args["A_log"], dt_bias=args["dt_bias"],
            norm_weight=norm_weight, query_start_loc=args["cu_seqlens"],
            convolution_slots=conv_slots, fresh=fresh, accepted_tokens=accepted,
            initial_state_indices=args["initial_state_indices"],
            final_state_indices=args["final_state_indices"],
            checkpoint_state_indices=args["checkpoint_state_indices"],
            checkpoint_offsets=args["checkpoint_offsets"],
            num_seqs=args["num_seqs"], num_tokens=args["num_tokens"],
            conv_state=conv_state_ring, recurrent_state=rec_state_ring,
            workspace=ws_warm, gathered_conv=gathered,
            out_values=enc_ring[0], out_scale_rows=enc_ring[1], out_scale_mma=enc_ring[2],
        )
        del ws_warm
        session.freeze()

        conv_state_ring.copy_(conv_state_init)
        rec_state_ring.copy_(args["recurrent_state"])
        conv_ring = torch.empty(ring.conv_ring_shape, dtype=torch.bfloat16, device=device)
        o_ring = torch.empty(ring.o_ring_shape, dtype=torch.bfloat16, device=device)

        def run_op():
            _gdn_prefill_l2_ring_op(
                projected, z, args["a"], args["b"], conv_weight, args["A_log"], args["dt_bias"],
                norm_weight, args["cu_seqlens"], conv_slots, fresh, accepted,
                args["initial_state_indices"], args["final_state_indices"],
                args["checkpoint_state_indices"], args["checkpoint_offsets"],
                args["num_seqs"], args["num_tokens"], conv_state_ring, rec_state_ring,
                ws_run, gathered, conv_ring, o_ring, enc_ring[0], enc_ring[1], enc_ring[2],
                ring.handle,
            )

        run_op()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(rec_state_ring, rec_state_lin, atol=0.0, rtol=0.0)
        torch.testing.assert_close(conv_state_ring, conv_state_lin, atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_ring[0].view(torch.uint8), enc_lin[0].view(torch.uint8), atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_ring[1], enc_lin[1], atol=0.0, rtol=0.0)
        torch.testing.assert_close(enc_ring[2], enc_lin[2], atol=0.0, rtol=0.0)

        # Verify CUDA-graph capture and replay under session.freeze() is bit-exact.
        conv_state_ring.copy_(conv_state_init)
        rec_state_ring.copy_(args["recurrent_state"])
        enc_ring[0].view(torch.uint8).fill_(0x3C)
        enc_ring[1].fill_(131)
        enc_ring[2].fill_(131)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_op()
        conv_state_ring.copy_(conv_state_init)
        rec_state_ring.copy_(args["recurrent_state"])
        enc_ring[0].view(torch.uint8).fill_(0x3C)
        enc_ring[1].fill_(131)
        enc_ring[2].fill_(131)
        graph.replay()
        torch.cuda.synchronize(device)

    torch.testing.assert_close(rec_state_ring, rec_state_lin, atol=0.0, rtol=0.0)
    torch.testing.assert_close(conv_state_ring, conv_state_lin, atol=0.0, rtol=0.0)
    torch.testing.assert_close(enc_ring[0].view(torch.uint8), enc_lin[0].view(torch.uint8), atol=0.0, rtol=0.0)
    torch.testing.assert_close(enc_ring[1], enc_lin[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(enc_ring[2], enc_lin[2], atol=0.0, rtol=0.0)


def test_functional_qsa_only_forwards_groups_only_when_enabled(monkeypatch):
    from hyperflare_recipes.components.sm103_sparse_attention import PreparedSparseAttention
    from hyperflare_recipes.recipes.qwen38 import attention_overlap

    seen_kwargs = []

    def fake_bind(plan, *, scratch, **bindings):
        return ("bound", plan, scratch, bindings)

    def fake_run(binding, **kwargs):
        seen_kwargs.append(kwargs)

    monkeypatch.setattr(attention_overlap.qsa, "bind", fake_bind)
    monkeypatch.setattr(attention_overlap.qsa, "run", fake_run)

    for groups_only in (False, True):
        attn = SimpleNamespace(
            plan="plan",
            binding_kwargs={"k_descale": "k"},
            cache_only=False,
            sparse=object(),
            _qsa_groups_only=groups_only,
        )
        fqsa = attention_overlap.FunctionalQSA(attn)
        reads = ["k"] + list(range(len(attention_overlap._DYNAMIC_FIELDS)))
        writes = list(range(len(attention_overlap._MUTABLE_BINDING_FIELDS)))
        fqsa.run(reads, writes, "ws")

    assert "groups_only" not in seen_kwargs[0]
    assert seen_kwargs[1]["groups_only"] is True
    assert PreparedSparseAttention.fuses_gate is False
    assert PreparedSparseAttention.outputs_mxfp8 is False


def test_prepared_gdn_l2_ring_uses_tuned_window_tiles_and_checks_ring_slots(monkeypatch):
    import importlib

    from hyperflare_recipes.components import gdn_l2_ring

    contract = importlib.import_module("b12x.sequence._shared.delta_prefill.contract")
    seen_window_tiles = []

    class FakeLayout:
        def __init__(self, *, window_tiles, workspace_windows):
            self.caps = SimpleNamespace(tiles_capacity=128, max_seqs=2, heads=32)
            self.v_split = 1
            self.k_split = 1
            self.stages = 2
            self.window_tiles = window_tiles
            self.workspace_windows = workspace_windows
            self.max_windows = -(-128 // window_tiles)
            self.max_sequence_tiles = 128

        def scratch_specs(self):
            return (SimpleNamespace(nbytes=4096),)

    def fake_materialize(_caps, **kwargs):
        seen_window_tiles.append((kwargs["window_tiles"], kwargs["workspace_windows"]))
        return FakeLayout(
            window_tiles=kwargs["window_tiles"],
            workspace_windows=kwargs["workspace_windows"],
        )

    base_box = {"layout": FakeLayout(window_tiles=24, workspace_windows=2)}
    monkeypatch.setattr(
        gdn_l2_ring,
        "require_prepared",
        lambda _plan, _id: SimpleNamespace(algorithm="sequential", layout=base_box["layout"]),
    )
    monkeypatch.setattr(contract, "materialize_layout", fake_materialize)
    monkeypatch.setattr(gdn_l2_ring.dp_kernels, "_side_resources", lambda _dev, _w: "res")

    conv_plan = SimpleNamespace(
        query=SimpleNamespace(state_length=3, kernel_size=4, state_capacity=8, max_speculative_tokens=0)
    )
    conv_state = torch.zeros((8, 8192, 3), dtype=torch.bfloat16)
    rec_state = torch.zeros((8, 32, 128, 128), dtype=torch.float32)

    common = dict(
        recurrent_plan=object(),
        conv_plan=conv_plan,
        key_heads=16,
        value_heads=32,
        tokens=2048,
        max_seqs=2,
        conv_state=conv_state,
        gate_row_stride=4096,
        norm_eps=1e-6,
        round_normalized=True,
        bf16_weight=False,
        silu_gate=True,
        norm_before_gate=True,
        weight_per_head=False,
        scale=128**-0.5,
        eps=1e-6,
        device=torch.device("cpu"),
    )

    # Matching (workspace_windows=2, max_windows>1) reuses tuned base directly without materialize_layout.
    ring = gdn_l2_ring.PreparedGdnL2Ring(**common)
    assert seen_window_tiles == []
    assert ring.layout is base_box["layout"]
    assert ring.window_tiles == 24
    assert ring.ring_slots == 2
    assert ring.conv_ring_shape == (2 * 24 * 16, 8192)
    assert ring.o_ring_shape == (2 * 24 * 16, 4096)

    # Single-window plan (workspace_windows=1, max_windows=1) reuses base with 1 ring slot.
    single_layout = FakeLayout(window_tiles=128, workspace_windows=1)
    base_box["layout"] = single_layout
    ring_single = gdn_l2_ring.PreparedGdnL2Ring(**common)
    assert seen_window_tiles == []
    assert ring_single.layout is single_layout
    assert ring_single.ring_slots == 1
    assert ring_single.conv_ring_shape == (128 * 16, 8192)

    # Mismatched (workspace_windows=1, max_windows>1) must re-materialize to workspace_windows=2
    # so odd windows never collide with b12x's (window & 1) ring indexing.
    base_box["layout"] = FakeLayout(window_tiles=24, workspace_windows=1)
    ring_fixed = gdn_l2_ring.PreparedGdnL2Ring(**common)
    assert seen_window_tiles == [(24, 2)]
    assert ring_fixed.layout.workspace_windows == 2
    assert ring_fixed.ring_slots == 2

    # Layouts exceeding 2 workspace windows are capped to 2 via materialize_layout.
    base_box["layout"] = FakeLayout(window_tiles=24, workspace_windows=3)
    ring_capped = gdn_l2_ring.PreparedGdnL2Ring(**common)
    assert seen_window_tiles == [(24, 2), (24, 2)]
    assert ring_capped.layout.workspace_windows == 2

    # Reject any layout whose workspace_windows still disagrees with max_windows after materialization.
    monkeypatch.setattr(
        contract,
        "materialize_layout",
        lambda _caps, **kwargs: FakeLayout(window_tiles=kwargs["window_tiles"], workspace_windows=3),
    )
    with pytest.raises(ValueError, match="workspace_windows == 2"):
        gdn_l2_ring.PreparedGdnL2Ring(**common)


def test_prepared_attention_sm121_wiring_and_no_encoding_leak(monkeypatch):
    import sys
    import types

    from hyperflare_recipes.components import dense_epilogues
    from hyperflare_recipes.recipes.qwen38 import attention as attn_mod
    from hyperflare_recipes.recipes.qwen38.staged import _attn_structural_tag

    class FakeMXFP8Weight:
        pass

    class FakeNorm(torch.nn.RMSNorm):
        pass

    class FakeProj:
        def __init__(self, source, weight, output, *, encoded=None, **kwargs):
            self.encoded = encoded
            self.kwargs = kwargs

        def functional(self, *, session):
            self.encoded = None
            return self

    class FakeSparse:
        fuses_gate = True

        def __init__(self, *args, encoded=None, **kwargs):
            self.encoded = encoded
            self.outputs_mxfp8 = encoded is not None
            self.use_bq4 = True

        def functional(self, *, session):
            self.encoded = None
            return self

    class FakePlan:
        def request(self, **kwargs):
            return kwargs

        def scratch_specs(self):
            return ()

    # Stub b12x / transformers / tuning hooks so PreparedAttention runs on CPU.
    qwen_mod = types.ModuleType("transformers.models.qwen4_exp.modeling_qwen4_exp")
    qwen_mod.Qwen4ExpTextRMSNorm = FakeNorm
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_exp.modeling_qwen4_exp", qwen_mod)

    qsa_contract = types.ModuleType("b12x.attention.qsa._contract")
    exact_topk_bytes = 2048 * 512 * 4
    layout_box = {"offset": 256, "total_nbytes": 16 << 20, "topk_indices_nbytes": exact_topk_bytes}
    qsa_contract._scratch_layout = lambda _caps: (
        SimpleNamespace(
            topk_indices_offset_bytes=layout_box["offset"],
            topk_indices_nbytes=layout_box["topk_indices_nbytes"],
            total_nbytes=layout_box["total_nbytes"],
        ),
    )
    monkeypatch.setitem(sys.modules, "b12x.attention.qsa._contract", qsa_contract)

    alloc_calls = []

    def fake_zeroed_mxfp8(rows, columns, device, *, buffers=None):
        token = SimpleNamespace(rows=rows, columns=columns, device=device)
        alloc_calls.append(token)
        return token

    monkeypatch.setattr(attn_mod, "allocate_zeroed_mxfp8_dense_rows", fake_zeroed_mxfp8)
    monkeypatch.setattr(dense_epilogues, "allocate_zeroed_mxfp8_dense_rows", fake_zeroed_mxfp8)
    monkeypatch.setattr(attn_mod, "MXFP8LinearWeight", FakeMXFP8Weight)
    monkeypatch.setattr(attn_mod, "QuantizedProjection", FakeProj)
    monkeypatch.setattr(attn_mod, "PreparedFp8SparseAttention", FakeSparse)
    monkeypatch.setattr(attn_mod, "declare", lambda _session, _reqs: None)
    monkeypatch.setattr(attn_mod, "register_finalizer", lambda _session, _fn, **_kw: None)
    monkeypatch.setattr(attn_mod, "persistent_copy", lambda t: t)
    monkeypatch.setattr(attn_mod.sm103, "is_sm103", lambda _d: False)
    monkeypatch.setattr(attn_mod.qsa, "Caps", lambda **kw: SimpleNamespace(group_budget=512, **kw))
    monkeypatch.setattr(attn_mod.qsa, "invocation_from_tensors", lambda *a, **kw: None)
    monkeypatch.setattr(attn_mod.qsa, "plan", lambda *a, **kw: FakePlan())
    monkeypatch.setattr(attn_mod.paged_kv_write, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(attn_mod.paged_kv_write, "plan", lambda *a, **kw: FakePlan())
    monkeypatch.setattr(attn_mod.qsa_fixtures, "input_factory", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 1))

    tokens, q_heads, kv_heads, hidden = 2048, 16, 2, 128
    cpu = torch.device("cpu")
    scratch = attn_mod.QSAScratch.allocate(tokens, cpu, q_heads=q_heads, kv_heads=kv_heads, hidden_size=hidden)
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)

    # Mark source.device.type as "cuda" via a lightweight wrapper on device comparison.
    class FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="cuda")

    source_cuda = source.as_subclass(FakeCudaTensor)
    state = attn_mod.QSAState(
        main_k_cache=torch.zeros((2, 64, kv_heads, 256), dtype=torch.float8_e4m3fn),
        main_v_cache=torch.zeros((2, 64, kv_heads, 256), dtype=torch.float8_e4m3fn),
        compressed_k_cache=torch.zeros((2, 16, 1, 128), dtype=torch.bfloat16),
        raw_k_ring=torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        raw_logical_positions=torch.zeros((2, 4), dtype=torch.int32),
        raw_rope_positions=torch.zeros((2, 4, 3), dtype=torch.int32),
        raw_interval_start_positions=torch.zeros((2,), dtype=torch.int32),
    )
    metadata = attn_mod.QSAMetadata.allocate(tokens=tokens, batch=2, context=128, page_size=64, device=cpu)
    rotary = SimpleNamespace(cos=torch.zeros((128, 128)), sin=torch.zeros((128, 128)))
    module = SimpleNamespace(
        q_norm=FakeNorm(256, eps=1e-6),
        k_norm=FakeNorm(256, eps=1e-6),
        indexer=SimpleNamespace(
            q_layernorm=SimpleNamespace(weight=torch.ones(128)),
            k_layernorm=SimpleNamespace(weight=torch.ones(128)),
        ),
        config=SimpleNamespace(rms_norm_eps=1e-6),
    )
    weights = {
        "qkv_proj": FakeMXFP8Weight(),
        "indexer.index_qk_proj": FakeMXFP8Weight(),
        "o_proj": FakeMXFP8Weight(),
        "k_scale": torch.ones(1, dtype=torch.float32),
        "v_scale": torch.ones(1, dtype=torch.float32),
    }

    # Two layers sharing one QSAScratch allocate only one shared mxfp8_output example.
    layer0 = attn_mod.PreparedAttention(
        module, weights, source_cuda, scratch, state, metadata, rotary,
        session=None, name="l0", projection_workspace=object(),
    )
    layer1 = attn_mod.PreparedAttention(
        module, weights, source_cuda, scratch, state, metadata, rotary,
        session=None, name="l1", projection_workspace=object(),
    )
    assert len(alloc_calls) == 1
    assert layer0.projections["o_proj"].encoded is alloc_calls[0]
    assert layer1.projections["o_proj"].encoded is alloc_calls[0]
    assert layer0.sparse.encoded is alloc_calls[0]
    assert not hasattr(layer0, "o_proj_encoding")
    assert layer0._qsa_groups_only is True
    assert layer0._qsa_topk_offset_bytes == 256

    # Undersized finalized workspace must fail fast in _finalize_functional().
    layer0.workspace = torch.empty(16, dtype=torch.uint8)
    layer0.functional(session=None)
    with pytest.raises(ValueError, match="finalized workspace size"):
        layer0._finalize_functional()

    layer0.workspace = torch.empty(256 + exact_topk_bytes, dtype=torch.uint8)
    layer0._finalize_functional()
    assert layer0.scratch is None
    assert layer0.projections["o_proj"].encoded is None
    assert layer0.sparse.encoded is None

    # projection_workspace=None must skip MXFP8 pre-encoding instead of failing in QuantizedProjection.
    layer_no_ws = attn_mod.PreparedAttention(
        module, weights, source_cuda, scratch, state, metadata, rotary,
        session=None, name="l_nows", projection_workspace=None,
    )
    assert layer_no_ws.projections["o_proj"].encoded is None
    assert layer_no_ws.sparse.outputs_mxfp8 is False

    # _attn_structural_tag distinguishes SM121 sparse flags.
    assert _attn_structural_tag(layer0, is_qsa=True) != _attn_structural_tag(layer_no_ws, is_qsa=True)

    # Unaligned offset (% 16 != 0) must be rejected.
    layout_box["offset"] = 4
    with pytest.raises(ValueError, match="16-byte aligned"):
        attn_mod.PreparedAttention(
            module, weights, source_cuda, scratch, state, metadata, rotary,
            session=None, name="l_bad_align", projection_workspace=object(),
        )

    # Undersized total_nbytes must be rejected.
    layout_box["offset"] = 256
    layout_box["total_nbytes"] = 512
    with pytest.raises(ValueError, match="layout size"):
        attn_mod.PreparedAttention(
            module, weights, source_cuda, scratch, state, metadata, rotary,
            session=None, name="l_bad_size", projection_workspace=object(),
        )

    # Undersized or padded (oversized) topk_indices_nbytes must be rejected.
    layout_box["total_nbytes"] = 16 << 20
    layout_box["topk_indices_nbytes"] = 512
    with pytest.raises(ValueError, match="topk_indices"):
        attn_mod.PreparedAttention(
            module, weights, source_cuda, scratch, state, metadata, rotary,
            session=None, name="l_bad_topk", projection_workspace=object(),
        )
    layout_box["topk_indices_nbytes"] = exact_topk_bytes + 64
    with pytest.raises(ValueError, match="topk_indices"):
        attn_mod.PreparedAttention(
            module, weights, source_cuda, scratch, state, metadata, rotary,
            session=None, name="l_padded_topk", projection_workspace=object(),
        )

    # Missing topk_indices_nbytes must fail loudly instead of silently bypassing the size check.
    qsa_contract._scratch_layout = lambda _caps: (
        SimpleNamespace(topk_indices_offset_bytes=256, total_nbytes=16 << 20),
    )
    with pytest.raises(AttributeError):
        attn_mod.PreparedAttention(
            module, weights, source_cuda, scratch, state, metadata, rotary,
            session=None, name="l_missing_topk", projection_workspace=object(),
        )


def test_prepared_gdn_l2_ring_wiring_and_structural_tag(monkeypatch):
    from hyperflare_recipes.components import gated_delta, gdn_l2_ring
    from hyperflare_recipes.recipes.qwen38.staged import _attn_structural_tag

    seen_prewarm = []
    seen_op = []

    class FakeRing:
        workspace_nbytes = 64
        channels = 8192
        conv_state_length = 3
        window_tiles = 24
        ring_slots = 2
        conv_ring_shape = (64, 8192)
        o_ring_shape = (64, 4096)
        handle = 77

        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def prewarm(self, **kwargs):
            seen_prewarm.append(kwargs)

    monkeypatch.setattr(gdn_l2_ring, "PreparedGdnL2Ring", FakeRing)
    monkeypatch.setattr(gdn_l2_ring, "_gdn_prefill_l2_ring_op", lambda *args: seen_op.append(args))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 1))
    import b12x.preparation as b12x_prep
    import b12x.quantization.mxfp8 as b12x_mxfp8

    monkeypatch.setattr(b12x_prep, "require_prepared", lambda _p, _id: SimpleNamespace(algorithm="sequential"))
    monkeypatch.setattr(b12x_mxfp8, "dense_scale_storage", lambda t: t)

    gdn = object.__new__(gated_delta.PreparedGDN)
    gdn.partitions = None
    gdn.recovered = None
    gdn.chunked = None
    gdn.mode = "prefill"
    gdn.tokens = 2048
    gdn.sequences = 2
    gdn.key_heads = 16
    gdn.value_heads = 32
    gdn.device = SimpleNamespace(type="cuda")
    gdn.conv_plan = object()
    gdn.recurrent_plan = object()
    gdn.conv_binding = None
    gdn.recurrent_binding = SimpleNamespace(scratch=torch.empty((16,), dtype=torch.uint8))
    gdn.encoding_layout = (((2048, 4096), torch.float8_e4m3fn), ((2048, 128), torch.uint8), ((2048, 128), torch.uint8))
    gdn.output_encoding = SimpleNamespace(
        values=torch.empty((2048, 4096), dtype=torch.float8_e4m3fn),
        scale_rows=torch.empty((2048, 128), dtype=torch.uint8),
        scale_mma=torch.empty((2048, 128), dtype=torch.uint8),
    )
    gdn.scratch = SimpleNamespace(
        projected_qkv=torch.empty((2048, 8192), dtype=torch.bfloat16),
        z=torch.empty((2048, 4096), dtype=torch.bfloat16),
        a=torch.empty((2048, 32), dtype=torch.bfloat16),
        b=torch.empty((2048, 32), dtype=torch.bfloat16),
    )
    gdn.state = SimpleNamespace(
        convolution=torch.empty((4, 8192, 3), dtype=torch.bfloat16),
        recurrent=torch.empty((4, 32, 128, 128), dtype=torch.float32),
    )
    gdn.conv_weight = torch.empty((8192, 4), dtype=torch.bfloat16)
    gdn.module = SimpleNamespace(
        A_log=torch.zeros(32),
        dt_bias=torch.zeros(32),
        norm=SimpleNamespace(variance_epsilon=1e-6, weight=torch.ones(128), activation="silu"),
    )
    meta = SimpleNamespace(
        query_start_loc=torch.zeros(3, dtype=torch.int32),
        convolution_slots=torch.zeros(2, dtype=torch.int64),
        fresh=torch.ones(2, dtype=torch.bool),
        accepted_tokens=torch.zeros(2, dtype=torch.int32),
        initial_state_indices=torch.zeros(2, dtype=torch.int64),
        final_state_indices=torch.zeros(2, dtype=torch.int64),
        checkpoint_state_indices=torch.zeros(2, dtype=torch.int64),
        checkpoint_offsets=torch.zeros(2, dtype=torch.int32),
        num_seqs=torch.tensor([2], dtype=torch.int32),
        num_tokens=torch.tensor([2048], dtype=torch.int32),
    )
    gdn.metadata = meta
    gdn.fused_qkvzba = True
    gdn.fused_qkvz = False
    gdn.parallel_projections = None

    # Use CPU tensors when _finalize_functional allocates ws_warm/gathered_warm.
    orig_empty = torch.empty
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *a, **kw: orig_empty(*a, **{**kw, "device": torch.device("cpu")}),
    )

    gdn._finalize_functional()
    assert isinstance(gdn.l2_ring, FakeRing)
    assert len(seen_prewarm) == 1
    assert gdn.output_encoding is None
    assert gdn.scratch is None

    # Structural tag must distinguish l2_ring vs standard prefill AND distinct window_tiles shapes.
    tag_with_ring = _attn_structural_tag(gdn, is_qsa=False)
    gdn_no_ring = SimpleNamespace(**{k: getattr(gdn, k) for k in (
        "mode", "recovered", "chunked", "conv_plan", "encoding_layout",
        "fused_qkvzba", "fused_qkvz", "parallel_projections",
    )}, l2_ring=None)
    gdn_other_tiles = SimpleNamespace(**{k: getattr(gdn, k) for k in (
        "mode", "recovered", "chunked", "conv_plan", "encoding_layout",
        "fused_qkvzba", "fused_qkvz", "parallel_projections",
    )}, l2_ring=SimpleNamespace(window_tiles=16, ring_slots=2))
    assert tag_with_ring != _attn_structural_tag(gdn_no_ring, is_qsa=False)
    assert tag_with_ring != _attn_structural_tag(gdn_other_tiles, is_qsa=False)

    # _functional_sequence dispatches to _gdn_prefill_l2_ring_op with handle 77 and keeps slot 0 BF16.
    proj_in = orig_empty((2048, 8192), dtype=torch.bfloat16)
    out, encoded = gdn._functional_sequence(
        proj_in,
        orig_empty((2048, 4096), dtype=torch.bfloat16),
        orig_empty((2048, 32), dtype=torch.bfloat16),
        orig_empty((2048, 32), dtype=torch.bfloat16),
        metadata=meta,
    )
    assert len(seen_op) == 1
    assert seen_op[0][-1] == 77
    assert out is proj_in


def test_prepared_gdn_l2_ring_getstate_strips_non_picklable_handles():
    """PreparedGdnL2Ring must pickle cleanly for AOT CompilePool workers by stripping retained handles."""
    import pickle
    from hyperflare_recipes.components.gdn_l2_ring import PreparedGdnL2Ring

    class _Unpicklable:
        def __reduce__(self):
            raise TypeError("non-picklable handle")

    ring = object.__new__(PreparedGdnL2Ring)
    ring.layout = _Unpicklable()
    ring.caps = _Unpicklable()
    ring.resources = _Unpicklable()
    ring.programs = _Unpicklable()
    ring._prep_hist_compiled = _Unpicklable()
    ring._upd_state_compiled = _Unpicklable()
    ring._conv_compiled = _Unpicklable()
    ring._norm_compiled = _Unpicklable()
    ring._tail_zero_compiled = _Unpicklable()
    ring.workspace_nbytes = 1048576
    ring.channels = 8192
    ring.conv_state_length = 4
    ring.conv_ring_shape = (1024, 8192)
    ring.o_ring_shape = (1024, 4096)
    ring.window_tiles = 32
    ring.ring_slots = 2
    ring.device = torch.device("cuda", 0)
    ring.handle = 99

    restored = pickle.loads(pickle.dumps(ring))
    for attr in (
        "layout",
        "caps",
        "resources",
        "programs",
        "_prep_hist_compiled",
        "_upd_state_compiled",
        "_conv_compiled",
        "_norm_compiled",
        "_tail_zero_compiled",
    ):
        assert getattr(restored, attr) is None
    assert restored.workspace_nbytes == 1048576
    assert restored.channels == 8192
    assert restored.conv_state_length == 4
    assert restored.conv_ring_shape == (1024, 8192)
    assert restored.o_ring_shape == (1024, 4096)
    assert restored.window_tiles == 32
    assert restored.ring_slots == 2
    assert restored.device == torch.device("cuda", 0)
    assert restored.handle == 99


def test_prepared_fp8_sparse_attention_validates_operands_and_restricts_bq4_to_direct_groups(monkeypatch):
    """PreparedFp8SparseAttention keeps 2051-wide selections off BQ=4 and validates operand shapes/dtypes/contiguity."""
    from hyperflare_recipes.components import sm121_fp8_sparse_attention as mod

    monkeypatch.setattr(mod, "warmup_triton", lambda *a, **kw: None)

    rows, q_heads, kv_heads, dim, page_size = 2048, 16, 2, 256, 64
    base = dict(
        query=torch.empty((rows, q_heads, dim), dtype=torch.bfloat16, device="meta"),
        key_cache=torch.empty((4, page_size, kv_heads, dim), dtype=torch.float8_e4m3fn, device="meta"),
        value_cache=torch.empty((4, page_size, kv_heads, dim), dtype=torch.float8_e4m3fn, device="meta"),
        selected=torch.empty((rows, 2051), dtype=torch.int32, device="meta"),
        block_table=torch.empty((2, 4), dtype=torch.int32, device="meta"),
        requests=torch.empty((rows,), dtype=torch.int32, device="meta"),
        positions=torch.empty((rows,), dtype=torch.int32, device="meta"),
        output=torch.empty((rows, q_heads, dim), dtype=torch.bfloat16, device="meta"),
        gate=torch.empty((rows, q_heads, dim), dtype=torch.bfloat16, device="meta"),
        k_descale=torch.empty((1,), dtype=torch.float32, device="meta"),
        v_descale=torch.empty((1,), dtype=torch.float32, device="meta"),
    )

    # 2051-wide position tensors must never activate BQ=4 even when rows >= 2048 and group == 8.
    per_row = mod.PreparedFp8SparseAttention(**base)
    assert per_row.direct_groups is False
    assert per_row.use_bq4 is False

    # 512-wide direct-group tensors activate BQ=4 cleanly.
    bq4 = mod.PreparedFp8SparseAttention(**{**base, "selected": torch.empty((rows, 512), dtype=torch.int32, device="meta")})
    assert bq4.direct_groups is True
    assert bq4.use_bq4 is True
    assert "DIRECT_GROUPS" not in bq4._bq4_sort_options

    # Every malformed operand shape, dtype, contiguity, or descale numel must raise ValueError.
    bad_overrides = [
        {"selected": torch.empty((rows,), dtype=torch.int32, device="meta")},
        {"selected": torch.empty((rows - 1, 512), dtype=torch.int32, device="meta")},
        {"block_table": torch.empty((2,), dtype=torch.int32, device="meta")},
        {"requests": torch.empty((rows - 1,), dtype=torch.int32, device="meta")},
        {"positions": torch.empty((rows, 1), dtype=torch.int32, device="meta")},
        {"requests": torch.empty((rows,), dtype=torch.float32, device="meta")},
        {"positions": torch.empty((rows,), dtype=torch.float32, device="meta")},
        {"requests": torch.empty((rows * 2,), dtype=torch.int32, device="meta")[::2]},
        {"positions": torch.empty((rows * 2,), dtype=torch.int32, device="meta")[::2]},
        {"k_descale": torch.empty((2,), dtype=torch.float32, device="meta")},
        {"v_descale": torch.empty((0,), dtype=torch.float32, device="meta")},
    ]
    for override in bad_overrides:
        with pytest.raises(ValueError):
            mod.PreparedFp8SparseAttention(**{**base, **override})


def _make_mxfp8_weight(out_f: int, in_f: int, device: torch.device, seed: int, scale: float = 0.02):
    from b12x.gemm.blockscaled import pack_weight

    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn((out_f, in_f), generator=gen) * scale
    return pack_weight(
        w.to(torch.float8_e4m3fn).to(device),
        torch.full((out_f, in_f // 32), 127, dtype=torch.uint8, device=device),
        recipe="mxfp8",
    )


@torch.no_grad()
def test_prepared_attention_sm121_cuda_integration(monkeypatch):
    """End-to-end SM121 CUDA test of PreparedAttention across dense (Mode 1), boundary (Mode 2), and sparse (Mode 0)."""
    device = _require_sm121()
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.recipes.qwen38.attention import (
        PreparedAttention,
        QSAMetadata,
        QSAScratch,
        QSAState,
        RotaryTables,
    )

    torch.manual_seed(421)
    # live_tokens = 3072 spans Mode 1 (0..2047), mixed Mode 2 boundary (2048..2051),
    # Mode 0 sparse top-512 selection (2052..3071), and inactive tail (3072..4095).
    tokens, q_heads, kv_heads, hidden = 4096, 16, 2, 2048
    page_size, context, batch, pages = 64, 4096, 1, 64
    live_tokens = 3072

    config = SimpleNamespace(
        head_dim=256,
        rms_norm_eps=1e-6,
        rope_parameters={
            "partial_rotary_factor": 0.25,
            "mrope_section": (11, 11, 10),
            "rope_theta": 10000000,
            "rope_type": "default",
        },
    )
    module = SimpleNamespace(
        q_norm=torch.nn.RMSNorm(256, eps=1e-6, device=device),
        k_norm=torch.nn.RMSNorm(256, eps=1e-6, device=device),
        indexer=SimpleNamespace(
            q_layernorm=SimpleNamespace(weight=torch.ones(128, dtype=torch.float32, device=device)),
            k_layernorm=SimpleNamespace(weight=torch.ones(128, dtype=torch.float32, device=device)),
        ),
        config=config,
    )
    weights = {
        "qkv_proj": _make_mxfp8_weight(q_heads * 512 + kv_heads * 512, hidden, device, 101),
        "indexer.index_qk_proj": _make_mxfp8_weight(640, hidden, device, 102),
        "o_proj": _make_mxfp8_weight(hidden, q_heads * 256, device, 103),
        "k_scale": torch.tensor([1.0], dtype=torch.float32, device=device),
        "v_scale": torch.tensor([1.0], dtype=torch.float32, device=device),
    }

    source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    rotary = RotaryTables.allocate(config, context, device)
    scratch_mx = QSAScratch.allocate(tokens, device, q_heads=q_heads, kv_heads=kv_heads, hidden_size=hidden)
    scratch_ref = QSAScratch.allocate(tokens, device, q_heads=q_heads, kv_heads=kv_heads, hidden_size=hidden)
    state_mx = QSAState.allocate(pages=pages, slots=batch, device=device, page_size=page_size, kv_heads=kv_heads)
    state_ref = QSAState.allocate(pages=pages, slots=batch, device=device, page_size=page_size, kv_heads=kv_heads)
    meta_mx = QSAMetadata.allocate(tokens=tokens, batch=batch, context=context, device=device, page_size=page_size)
    meta_ref = QSAMetadata.allocate(tokens=tokens, batch=batch, context=context, device=device, page_size=page_size)

    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        attn_mx = PreparedAttention(
            module, weights, source, scratch_mx, state_mx, meta_mx, rotary,
            session=session, name="sm121_qsa_mx", workspace=arena, projection_workspace=arena,
        )
        # Prepare a baseline PreparedAttention with standard b12x QSA attention (non-groups_only, sparse=None)
        # without altering torch.cuda.get_device_capability so b12x prepares real SM121 kernels.
        from hyperflare_recipes.recipes.qwen38 import attention as attn_mod

        with monkeypatch.context() as mp:
            mp.setattr(attn_mod, "_SPARSE_ATTENTION_MIN_ROWS", tokens)
            attn_ref = PreparedAttention(
                module, weights, source, scratch_ref, state_ref, meta_ref, rotary,
                session=session, name="sm121_qsa_ref", workspace=arena, projection_workspace=arena,
            )
        assert attn_mx._qsa_groups_only is True
        assert attn_mx.sparse is not None and attn_mx.sparse.outputs_mxfp8 is True
        assert attn_ref._qsa_groups_only is False and attn_ref.sparse is None
        arena.finalize()
        attn_mx.functional(session=session)
        attn_ref.functional(session=session)
        arena.freeze()
        session.freeze()

        for meta in (meta_mx, meta_ref):
            meta.main_block_table[0, :pages] = torch.arange(pages, dtype=torch.int32, device=device)
            meta.compressed_block_table[0, :pages] = torch.arange(pages, dtype=torch.int32, device=device)
            meta.raw_state_slot_ids[0] = 0
            pos = torch.arange(live_tokens, dtype=torch.int64, device=device)
            meta.request_ids[:live_tokens] = 0
            meta.request_ids[live_tokens:] = -1
            meta.query_positions[:live_tokens] = pos
            meta.query_positions[live_tokens:] = 0
            meta.rope_positions[:live_tokens] = pos[:, None].expand(-1, 3)
            meta.rope_positions[live_tokens:] = 0
            meta.sequence_lengths[0] = live_tokens
            meta.query_start_loc[0] = 0
            meta.query_start_loc[1] = live_tokens
            meta.num_accepted_tokens[0] = 0
            meta.is_prefilling[0] = True
            meta.slot_mapping[:live_tokens] = pos
            meta.slot_mapping[live_tokens:] = -1

        out_mx = attn_mx(source, meta_mx)
        out_ref = attn_ref(source, meta_ref)
        torch.cuda.synchronize(device)

    assert torch.isfinite(out_mx).all() and torch.isfinite(out_ref).all()
    torch.testing.assert_close(out_mx[live_tokens:], torch.zeros_like(out_mx[live_tokens:]), atol=0.0, rtol=0.0)
    # Check dense (Mode 1), mixed boundary (Mode 2: 2048..2051), and sparse (Mode 0: 2052..3071) slices.
    for label, sl in (("dense", slice(0, 2048)), ("boundary", slice(2048, 2052)), ("sparse", slice(2052, live_tokens))):
        cos = torch.nn.functional.cosine_similarity(
            out_mx[sl].float().flatten(), out_ref[sl].float().flatten(), dim=0
        ).item()
        assert cos > 0.99, f"PreparedAttention {label} MXFP8 groups_only vs standard QSA cosine={cos}"


@torch.no_grad()
def test_prepared_gdn_l2_ring_sm121_cuda_integration(monkeypatch):
    """End-to-end SM121 CUDA test of PreparedGDN with l2_ring, sharded head counts, and speculative conv_state."""
    device = _require_sm121()
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components.gated_delta import (
        DeltaMetadata,
        GDNScratch,
        GDNState,
        PreparedGDN,
    )

    torch.manual_seed(422)
    tokens, key_heads, value_heads, hidden = 2048, 8, 16, 2048
    speculative_tokens = 3
    conv_dim = (2 * key_heads + value_heads) * 128
    v_dim = value_heads * 128
    qkvz_dim = conv_dim + v_dim
    ba_dim = 2 * value_heads
    live_tokens = 1912

    module = SimpleNamespace(
        activation="silu",
        hidden_size=hidden,
        num_k_heads=key_heads,
        num_v_heads=value_heads,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        conv_dim=conv_dim,
        A_log=torch.randn((value_heads,), dtype=torch.float32, device=device) * 0.2 - 1.0,
        dt_bias=torch.randn((value_heads,), dtype=torch.bfloat16, device=device) * 0.1,
        conv1d=SimpleNamespace(
            weight=(torch.randn((conv_dim, 1, 4), device=device) * 0.1).bfloat16(),
            bias=None,
        ),
        norm=SimpleNamespace(
            activation="silu",
            variance_epsilon=1e-6,
            weight=torch.ones((128,), dtype=torch.float32, device=device),
        ),
    )
    projs = {
        "in_proj_qkvz": _make_mxfp8_weight(qkvz_dim, hidden, device, 201),
        "in_proj_ba": (torch.randn((ba_dim, hidden), device=device) * 0.02).bfloat16(),
        "out_proj": _make_mxfp8_weight(hidden, v_dim, device, 202),
    }

    source = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.25
    conv_init = torch.randn((4, conv_dim, 3 + speculative_tokens), dtype=torch.bfloat16, device=device) * 0.1
    rec_init = torch.randn((4, value_heads, 128, 128), dtype=torch.float32, device=device) * 0.1
    state_ring = GDNState.allocate(
        4, device, speculative_tokens=speculative_tokens, key_heads=key_heads, value_heads=value_heads,
    )
    state_ref = GDNState.allocate(
        4, device, speculative_tokens=speculative_tokens, key_heads=key_heads, value_heads=value_heads,
    )
    scratch_ring = GDNScratch.allocate(tokens, device, hidden_size=hidden, key_heads=key_heads, value_heads=value_heads)
    scratch_ref = GDNScratch.allocate(tokens, device, hidden_size=hidden, key_heads=key_heads, value_heads=value_heads)
    # Keep metadata counts at zero during PreparedGDN.__init__ (required by preparation validation).
    meta = DeltaMetadata.allocate(2, device)

    arena = ScratchArena(device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        gdn_ring = PreparedGDN(
            module, projs, source, scratch_ring, state_ring, meta,
            mode="prefill", session=session, name="sm121_gdn_ring",
            workspace=arena, projection_workspace=arena,
        )
        gdn_ref = PreparedGDN(
            module, projs, source, scratch_ref, state_ref, meta,
            mode="prefill", session=session, name="sm121_gdn_ref",
            workspace=arena, projection_workspace=arena,
        )
        # Wrap gdn_ref._finalize_functional BEFORE functional() registers it with the session.
        orig_finalize_ref = gdn_ref._finalize_functional

        def _finalize_ref_without_ring():
            with monkeypatch.context() as mp:
                mp.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
                orig_finalize_ref()

        gdn_ref._finalize_functional = _finalize_ref_without_ring
        arena.finalize()
        gdn_ring.functional(session=session)
        gdn_ref.functional(session=session)
        arena.freeze()
        session.freeze()

        assert gdn_ring.l2_ring is not None
        assert gdn_ref.l2_ring is None
        meta.query_start_loc.copy_(torch.tensor([0, 512, live_tokens], dtype=torch.int32, device=device))
        meta.convolution_slots.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        meta.fresh.copy_(torch.tensor([True, False], dtype=torch.bool, device=device))
        meta.accepted_tokens.zero_()
        meta.state_indices[:, 0].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        meta.initial_state_indices.copy_(torch.tensor([0, 2], dtype=torch.int64, device=device))
        meta.final_state_indices.copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
        meta.num_seqs.fill_(2)
        meta.num_tokens.fill_(live_tokens)

        state_ring.convolution.copy_(conv_init)
        state_ring.recurrent.copy_(rec_init)
        state_ref.convolution.copy_(conv_init)
        state_ref.recurrent.copy_(rec_init)
        out_ring = gdn_ring(source, metadata=meta)
        out_ref = gdn_ref(source, metadata=meta)
        torch.cuda.synchronize(device)

    torch.testing.assert_close(state_ring.recurrent, state_ref.recurrent, atol=0.0, rtol=0.0)
    torch.testing.assert_close(state_ring.convolution, state_ref.convolution, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_ring, out_ref, atol=0.0, rtol=0.0)
