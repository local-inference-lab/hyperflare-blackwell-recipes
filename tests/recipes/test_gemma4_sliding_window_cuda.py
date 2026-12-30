# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, rollback, frozen-KV Assistant, and RankCosts tests for Gemma 4 circular sliding KV."""

from dataclasses import replace
import math
import os

import pytest
import torch

from hyperflare_recipes.components.mixed_batch import combine_mixed_metadata, mixed_token_capacity
from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.window_attention import PreparedWindowAttention, commit_circular_kv
from hyperflare_recipes.components.window_staging import PreparedWindowStaging
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from hyperflare_recipes.recipes.gemma4.attention import PreparedAttention, attention_descales
from hyperflare_recipes.recipes.gemma4.config import PAGE_TOKENS, ModelConfig
from hyperflare_recipes.recipes.gemma4.decoder import PreparedDecoder
from hyperflare_recipes.recipes.gemma4.pool import ContinuationPool
from tests.recipes.test_gemma4 import _e2b_raw

CUDA = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned GPU")


def _ref_sliding_unit_scale(q, k_full, v_full, positions, window):
    """Exact FP32 unit-scale causal sliding-window reference over contiguous history [0..pos]."""
    heads, groups = q.shape[1], k_full.shape[1]
    gqa = heads // groups
    out = torch.zeros_like(q, dtype=torch.float32)
    for i in range(q.shape[0]):
        pos = int(positions[i])
        if pos < 0:
            continue
        lo = max(0, pos - window + 1)
        ks = k_full[lo : pos + 1].float()
        vs = v_full[lo : pos + 1].float()
        for h in range(heads):
            g = h // gqa
            logits = q[i, h].float() @ ks[:, g].T  # unit attention scaling (1.0)
            out[i, h] = logits.softmax(-1) @ vs[:, g]
    return out


def _pack_rows(starts, lengths, states, width, *, capacity=None):
    device = torch.device("cuda:0")
    batch = len(starts)
    return Metadata.pack(
        torch.tensor(starts, dtype=torch.int64, device=device),
        torch.tensor(lengths, dtype=torch.int32, device=device),
        torch.tensor(states, dtype=torch.int64, device=device),
        torch.zeros((batch, 8), dtype=torch.int32, device=device),
        torch.zeros((batch, width), dtype=torch.int64, device=device),
        torch.tensor([batch], dtype=torch.int32, device=device),
        token_capacity=batch * width if capacity is None else capacity,
        sample_count=batch,
        max_query_tokens=width,
    )


def _assert_sliding_output(actual, query, history, candidates, metadata):
    """Unroll each ring in absolute position order, independent of the staging page table."""
    window = history[0].shape[1]
    starts = metadata.starts.tolist()
    states = metadata.state_rows.tolist()
    offsets = metadata.query_start_loc.tolist()
    for row, (start, state) in enumerate(zip(starts, states, strict=True)):
        begin, end = offsets[row : row + 2]
        if begin == end:
            continue
        prefix = torch.arange(max(0, start - window), start, device=query.device) % window
        key, value = (
            torch.cat((ring[state].float()[prefix], current[begin:end].float()))
            for ring, current in zip(history, candidates, strict=True)
        )
        positions = range(prefix.numel(), prefix.numel() + end - begin)
        ref = _ref_sliding_unit_scale(query[begin:end], key, value, positions, window)
        atol, rtol = (0.01, 0.01) if history[0].dtype == torch.bfloat16 else (0.02, 0.03)
        torch.testing.assert_close(actual[begin:end].float(), ref, atol=atol, rtol=rtol)
    assert not actual[offsets[-1] :].any()


def _replay_sliding_pair(cases, kv_dtype, *, window=512):
    """Run a donor and its shared consumer on changing request layouts in one capture."""
    final, committed = cases[-1]
    width = final.mixed_decode_width
    mode = "prefill" if width is None else "extend"
    device = final.starts.device
    tokens, batch = final.token_ids.numel(), final.lengths.numel()
    metadata = Metadata.allocate(
        tokens, batch, 8, device, max_query_tokens=final.max_query_tokens, mixed_decode_width=width
    )
    sliding_counts = torch.empty_like(metadata.lengths) if width is not None and width > 1 else None
    heads, groups, dim = 4, 2, 256
    raw = _e2b_raw()
    raw["text_config"].update(
        hidden_size=heads * dim,
        num_attention_heads=heads,
        num_key_value_heads=groups,
        num_hidden_layers=4,
        num_kv_shared_layers=2,
        layer_types=["sliding_attention", "full_attention"] * 2,
        sliding_window=window,
    )
    config = ModelConfig.from_dict(raw)
    pool = ContinuationPool.for_model(config, batch + 1, 1, device, kv_dtype=kv_dtype)
    history = pool.attention(0, config)
    initial = tuple(
        torch.randn(ring.shape, device=device) * scale for ring, scale in zip(history, (0.1, 0.2), strict=True)
    )
    starts, states = final.starts.tolist(), final.state_rows.tolist()
    offsets = final.query_start_loc.tolist()
    for row, count in enumerate(committed):
        if count and count < offsets[row + 1] - offsets[row]:
            # The oldest visible entry at follow-up decode aliases the second rejected candidate.
            slot = (starts[row] + count + 1) % window
            initial[0][states[row], slot, :, 0] = 12
            initial[1][states[row], slot] = 2
    initial = tuple(t.to(kv_dtype) for t in initial)

    # Signed unit inputs make RMS normalization exact at BF16 precision. Rotate Q by
    # half a head so that the queries are not copies of the keys they attend to.
    source = torch.randint(2, (tokens, config.hidden), device=device).bfloat16().mul_(2).sub_(1)
    identity = torch.eye(config.hidden, device=device).bfloat16()
    weights = dict(
        q_norm=torch.full((dim,), 0.25, dtype=source.dtype, device=device),
        k_norm=torch.full((dim,), 0.1, dtype=source.dtype, device=device),
        q_proj=identity.roll(dim // 2, 0),
        k_proj=identity[: groups * dim],
        v_proj=identity[groups * dim :],
        o_proj=identity,
    )
    cos = torch.ones((tokens, dim), device=device, dtype=source.dtype)
    sin = torch.zeros_like(cos)
    unit, descale, _ = attention_descales(config, device)
    outputs = (torch.empty_like(source), torch.empty_like(source))
    query = source.roll(dim // 2, 1).view(tokens, heads, dim) * weights["q_norm"]
    key, value = source.view(tokens, heads, dim).split(groups, dim=1)
    candidates = ((key * weights["k_norm"]).to(kv_dtype), value.to(kv_dtype))
    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint=f"gemma4-{mode}-{kv_dtype}", workload_schema="gemma4", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        examples = {}
        donor, consumer = (
            PreparedAttention(
                layer,
                weights,
                config,
                source,
                metadata,
                pool,
                mode=mode,
                session=session,
                name=f"layer{layer}",
                workspace=arena,
                examples=examples,
                cache_metadata=None,
                unit_scale=unit,
                k_descale=descale,
            )
            for layer in (0, 2)
        )
        assert consumer.staging is None
        if width is not None:
            pages = 67 if width == 1 else 21
            assert donor.staging.page_shapes == ((pages, PAGE_TOKENS, groups, dim),) * 2
            assert donor.attention.tuning_page_count == consumer.attention.tuning_page_count == pages
        session.tune()
        examples.clear()
        arena.release_preparation()

        def forward():
            shared = []
            deferred = [] if sliding_counts is not None else None
            args = dict(metadata=metadata, cache_metadata=None, sliding_donor=shared, deferred_sliding=deferred)
            outputs[0].copy_(donor(source, cos, sin, **args))
            outputs[1].copy_(consumer(-source, cos, sin, **args))
            if deferred is not None:
                assert len(deferred) == 1
                PreparedDecoder.commit_sliding(deferred, metadata, sliding_counts)

        def reset(case, accepted):
            for name in ("starts", "state_rows", "lengths", "query_start_loc"):
                getattr(metadata, name).copy_(getattr(case, name))
            if width is not None:
                metadata.mixed_prompt_row.copy_(case.mixed_prompt_row)
            if sliding_counts is not None:
                sliding_counts.copy_(torch.tensor(accepted, device=device, dtype=torch.int32))
            for ring, seed in zip(history, initial, strict=True):
                ring.copy_(seed)
            for output in outputs:
                output.fill_(float("nan"))

        reset(*cases[0])
        compiled = compile_forward(forward)
        compiled()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        try:
            for case, accepted in cases:
                reset(case, accepted)
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
                for output, q in zip(outputs, (query, -query), strict=True):
                    _assert_sliding_output(output.view_as(q), q, initial, candidates, case)

                expected = tuple(seed.clone() for seed in initial)
                offsets = case.query_start_loc.tolist()
                states = case.state_rows.tolist()
                for ring, ref, current in zip(history, expected, candidates, strict=True):
                    for row, count in enumerate(accepted):
                        keep = min(count, window)
                        slots = (case.starts[row] + torch.arange(count - keep, count, device=device)) % window
                        end = offsets[row] + count
                        ref[states[row]].view(torch.uint8)[slots] = current[end - keep : end].view(torch.uint8)
                    # Rejected candidates must leave even the oldest visible history byte intact.
                    assert torch.equal(ring.view(torch.uint8), ref.view(torch.uint8))
        finally:
            graph.reset()
    return history, expected


@CUDA
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"])
@torch.no_grad()
def test_packed_sliding_prefill_multi_request_wraparound_and_inactive_parity(kv_dtype):
    torch.manual_seed(707)
    lengths = [128, 91, 113, 0]
    metadata = _pack_rows([691, 479, 0, 539], lengths, [3, 1, 4, 2], 128, capacity=384)
    _replay_sliding_pair([(metadata, lengths)], kv_dtype)


def _mixed_sliding_cases(width, prefill):
    device = torch.device("cuda:0")
    starts = [1023, 447, 715, 641] if width == 4 else [2047, 1022, 1040, 0]
    states = [3, 1, 4, 2]
    cases = []
    for role in (0, 2, 3, -1, 1):
        row = max(0, role)
        length = 0 if role < 0 else (prefill if role == 0 else 223)
        prompt = _pack_rows([starts[row]], [length], [states[row]], prefill)
        lengths = [width] * 4
        accepted = [2, 4, 1, 3] if width == 4 else [1] * 4
        if length:
            lengths[row] = 0
            accepted[row] = length
        if role == 1:
            lengths[3] = accepted[3] = 0
        decode = _pack_rows(starts, lengths, states, width)
        combined, _ = combine_mixed_metadata(
            prompt, decode, prompt_row=torch.tensor([row], device=device),
            tokens=mixed_token_capacity(4, width, prefill), width=width,
            live_rows=torch.tensor([3 if role == 1 else 4], dtype=torch.int32, device=device),
        )
        cases.append((combined, accepted))
    return cases


@CUDA
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"])
@torch.no_grad()
def test_mixed_extend_sliding_inline_commit_prompt_rotation_and_decode_only(kv_dtype):
    torch.manual_seed(809)
    _replay_sliding_pair(_mixed_sliding_cases(1, 4096), kv_dtype, window=1024)


@CUDA
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"])
@torch.no_grad()
def test_mixed_extend_sliding_deferred_commit_rollback_and_followup_decode_parity(kv_dtype):
    torch.manual_seed(808)
    device = torch.device("cuda:0")
    batch = 4
    cases = _mixed_sliding_cases(4, 256)
    assert cases[-1][0].query_start_loc.tolist() == [0, 4, 227, 231, 231]
    history, expected = _replay_sliding_pair(cases, kv_dtype)

    # Aim the first and third requests at the oldest entry that survived rejection.
    followup = _pack_rows([1025, 670, 716, 641], [1, 1, 1, 0], [3, 1, 4, 2], 1)
    query = torch.zeros((batch, 4, 256), dtype=torch.bfloat16, device=device)
    query[:, :, 0] = 1
    key = (torch.randn(batch, 2, 256, device=device) * 0.1).bfloat16()
    value = (torch.randn(batch, 2, 256, device=device) * 0.2).bfloat16()
    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint=f"gemma4-followup-{kv_dtype}", workload_schema="gemma4", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        attention = PreparedWindowAttention(
            query,
            key,
            value,
            *history,
            followup,
            torch.empty_like(query),
            softmax_scale=1.0,
            session=session,
            workspace=arena,
            name="followup",
        ).functional(session=session)
        session.tune()
        arena.release_preparation()
        actual = attention(query, key, value, followup)
        torch.cuda.synchronize()
    _assert_sliding_output(actual, query, expected, (key, value), followup)
    assert (actual[[0, 2]] > 1.9).all()


@CUDA
@torch.no_grad()
def test_batched_commit_circular_kv_decode_verify_rollback_and_fp8_clamp():
    torch.manual_seed(101)
    device = torch.device("cuda:0")
    window, groups, dim, batch, width = 1024, 16, 256, 4, 6
    tokens = batch * width

    # Allocate non-contiguous continuation-style history with stride(0) > window * groups * dim.
    row_pad = 4096
    backing_k = torch.full((batch + 2, window * groups * dim + row_pad), 7.0, device=device, dtype=torch.float8_e4m3fn)
    backing_v = torch.full((batch + 2, window * groups * dim + row_pad), -3.0, device=device, dtype=torch.float8_e4m3fn)
    hk = backing_k[:, : window * groups * dim].view(batch + 2, window, groups, dim)
    hv = backing_v[:, : window * groups * dim].view(batch + 2, window, groups, dim)
    orig_k, orig_v = hk.clone(), hv.clone()

    starts = torch.tensor([0, 510, 1020, 1030], dtype=torch.int64, device=device)
    lengths = torch.tensor([width, 0, width, width], dtype=torch.int32, device=device)
    counts = torch.tensor([6, 0, 4, 2], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)

    m = Metadata.allocate(tokens, batch, 1, device, samples=tokens)
    m.set(starts, lengths, state_rows, m.page_table,
          torch.zeros(batch, width, dtype=torch.int64, device=device), torch.tensor([batch], device=device))

    key = (torch.randn(tokens, groups, dim, device=device) * 10.0).bfloat16()
    val = (torch.randn(tokens, groups, dim, device=device) * 10.0).bfloat16()
    # Inject >448 outliers to confirm FP8 saturation clamp prevents NaN.
    key[0, 0, 0] = 1000.0
    val[0, 0, 1] = -900.0

    commit_fn = compile_forward(lambda: commit_circular_kv(key, val, hk, hv, m, counts))
    commit_fn()
    torch.cuda.synchronize()

    assert not torch.isnan(hk.float()).any()
    assert not torch.isnan(hv.float()).any()
    assert float(hk[1, 0, 0, 0]) == 448.0
    assert float(hv[1, 0, 0, 1]) == -448.0

    for b in range(batch):
        row = int(state_rows[b])
        st = int(starts[b])
        cnt = int(counts[b])
        begin = int(m.query_start_loc[b])
        for d in range(cnt):
            slot = (st + d) % window
            ek = key[begin + d].clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            ev = val[begin + d].clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            torch.testing.assert_close(hk[row, slot].float(), ek.float(), atol=0, rtol=0)
            torch.testing.assert_close(hv[row, slot].float(), ev.float(), atol=0, rtol=0)
        # Rejected draft slots must remain untouched (preserving history from 1024 tokens ago).
        for d in range(cnt, width):
            slot = (st + d) % window
            torch.testing.assert_close(hk[row, slot].float(), orig_k[row, slot].float(), atol=0, rtol=0)
            torch.testing.assert_close(hv[row, slot].float(), orig_v[row, slot].float(), atol=0, rtol=0)
    # Row 0 (null) and inactive row 2 must be completely untouched.
    torch.testing.assert_close(hk[0].float(), orig_k[0].float(), atol=0, rtol=0)
    torch.testing.assert_close(hk[2].float(), orig_k[2].float(), atol=0, rtol=0)


@CUDA
@torch.no_grad()
def test_prefill_staging_and_decode_verify_wraparound_parity():
    torch.manual_seed(202)
    device = torch.device("cuda:0")
    heads, groups, dim, window = 32, 16, 256, 1024
    chunk1, chunk2 = 1200, 320  # chunk1 wraps ring (1200 > 1024); chunk2 continues across wrap
    total_prefill = chunk1 + chunk2

    k_all = (torch.randn(total_prefill + 8, groups, dim, device=device) * 0.1).bfloat16()
    v_all = (torch.randn(total_prefill + 8, groups, dim, device=device) * 0.2).bfloat16()
    q_all = (torch.randn(total_prefill + 8, heads, dim, device=device) * 0.1).bfloat16()
    # FP8-quantized history for exact reference comparison of historical positions.
    k_fp8 = k_all.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).bfloat16()
    v_fp8 = v_all.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).bfloat16()

    hk = torch.full((3, window, groups, dim), float("nan"), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    hv = torch.full_like(hk, 0)

    k_descale = torch.tensor([math.sqrt(dim)], dtype=torch.float32, device=device)
    v_descale = torch.ones(1, dtype=torch.float32, device=device)

    # Chunk 1 prefill (start=0, len=1200) -> commit -> Chunk 2 prefill (start=1200, len=320) -> commit
    for start, length in ((0, chunk1), (chunk1, chunk2)):
        pages = (length + window + PAGE_TOKENS - 1) // PAGE_TOKENS
        staged_k = torch.empty((pages, PAGE_TOKENS, groups, dim), dtype=torch.float8_e4m3fn, device=device)
        staged_v = torch.empty((pages, PAGE_TOKENS, groups, dim), dtype=torch.float8_e4m3fn, device=device)
        staged_pages = torch.arange(pages, dtype=torch.int32, device=device).view(1, -1)
        m = Metadata.allocate(length, 1, 16, device, samples=length)
        m.set(torch.tensor([start], dtype=torch.int64, device=device),
              torch.tensor([length], dtype=torch.int32, device=device),
              torch.tensor([1], dtype=torch.int64, device=device),
              m.page_table, torch.zeros(1, length, dtype=torch.int64, device=device),
              torch.tensor([1], dtype=torch.int32, device=device))
        staged_lengths = torch.tensor([min(start, window) + length], dtype=torch.int32, device=device)
        out = torch.empty((length, heads, dim), dtype=torch.bfloat16, device=device)
        q_c, k_c, v_c = q_all[start : start + length].contiguous(), k_all[start : start + length].contiguous(), v_all[start : start + length].contiguous()
        arena = ScratchArena(device)
        with RecordedPreparationSession(device=device, checkpoint=f"g4-pf-{start}", workload_schema="g4-pf", numerical_policy="default") as session:
            session.register_scratch(arena)
            st_op = PreparedWindowStaging(hk, hv, k_c, v_c, staged_k, staged_v, m, session=session, name="stage").functional(session=session)
            at_op = PreparedPagedAttention(
                q_c, staged_k, staged_v, staged_pages, staged_lengths, m.query_start_loc, out,
                mode="prefill", window=window - 1, width=1, k_descale=k_descale, v_descale=v_descale,
                session=session, workspace=arena, name="attn", tuning_page_count=pages,
            ).functional(session=session, k_cache=None, v_cache=None, page_table=None, cache_seqlens=None, cu_seqlens_q=None)
            session.tune()
            arena.release_preparation()
            sk, sv = st_op(k_c, v_c, metadata=m)
            actual = at_op(q_c, k_cache=sk, v_cache=sv, page_table=staged_pages, cache_seqlens=staged_lengths, cu_seqlens_q=m.query_start_loc)
            commit_circular_kv(k_c, v_c, hk, hv, m, m.lengths)
            torch.cuda.synchronize()
            # Check selected rows across chunk against exact FP32 reference.
            ref = _ref_sliding_unit_scale(q_c, k_fp8, v_fp8, m.positions, window)
            torch.testing.assert_close(actual.float(), ref, atol=0.02, rtol=0.03)

    # Now test Assistant frozen-KV draft read at before=total_prefill (1520, wrapped!)
    # sliding_m = replace(m, starts=before), positions = before - 1 -> 100% history reads.
    before = torch.tensor([total_prefill, 0], dtype=torch.int64, device=device)
    active = torch.tensor([True, False], dtype=torch.bool, device=device)
    m_asst = Metadata.pack(
        (before - 1).clamp_min(0), active.int(),
        torch.tensor([1, 2], dtype=torch.int64, device=device),
        torch.full((2, 16), -1, dtype=torch.int32, device=device),
        torch.zeros((2, 1), dtype=torch.int64, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        token_capacity=2, sample_count=2,
    )
    sliding_m = replace(m_asst, starts=before)
    q_asst = torch.cat((q_all[total_prefill : total_prefill + 1], torch.randn(1, heads, dim, device=device, dtype=torch.bfloat16)), dim=0)
    # Poison dummy candidate tensors with huge values to prove frozen-KV NEVER reads candidates!
    poison = torch.full((2, groups, dim), 100.0, dtype=torch.bfloat16, device=device)
    out_asst = torch.empty_like(q_asst)
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="g4-asst", workload_schema="g4-asst", numerical_policy="default") as session:
        session.register_scratch(arena)
        op_asst = PreparedWindowAttention(
            q_asst, poison, poison, hk, hv, sliding_m, out_asst, softmax_scale=1.0,
            session=session, workspace=arena, name="asst_win",
        ).functional(session=session)
        session.tune()
        arena.release_preparation()
        actual_asst = op_asst(q_asst, poison, poison, sliding_m)
        torch.cuda.synchronize()
        ref_asst = _ref_sliding_unit_scale(q_asst[:1], k_fp8, v_fp8, torch.tensor([total_prefill - 1], device=device), window)
        torch.testing.assert_close(actual_asst[:1].float(), ref_asst, atol=0.02, rtol=0.03)
        assert not actual_asst[1].any()

    # Now test verify width=6 with rollback at accepted=2, then follow-up decode at start=total_prefill+2!
    w = 6
    m_ver = Metadata.allocate(w, 1, 16, device, samples=w)
    m_ver.set(torch.tensor([total_prefill], dtype=torch.int64, device=device),
              torch.tensor([w], dtype=torch.int32, device=device),
              torch.tensor([1], dtype=torch.int64, device=device),
              m_ver.page_table, torch.zeros(1, w, dtype=torch.int64, device=device),
              torch.tensor([1], dtype=torch.int32, device=device))
    q_ver = q_all[total_prefill : total_prefill + w].contiguous()
    k_ver = k_all[total_prefill : total_prefill + w].contiguous()
    v_ver = v_all[total_prefill : total_prefill + w].contiguous()
    out_ver = torch.empty_like(q_ver)
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="g4-ver", workload_schema="g4-ver", numerical_policy="default") as session:
        session.register_scratch(arena)
        op_ver = PreparedWindowAttention(
            q_ver, k_ver, v_ver, hk, hv, m_ver, out_ver, softmax_scale=1.0,
            session=session, workspace=arena, name="ver_win",
        ).functional(session=session)
        session.tune()
        arena.release_preparation()
        actual_ver = op_ver(q_ver, k_ver, v_ver, m_ver)
        # Accept only 2 tokens (rejecting tokens 2..5).
        commit_circular_kv(k_ver, v_ver, hk, hv, m_ver, torch.tensor([2], dtype=torch.int32, device=device))
        torch.cuda.synchronize()
        # Verify mixed FP8 history (< total_prefill) + BF16 candidate (>= total_prefill) parity.
        k_mix = torch.cat((k_fp8[:total_prefill], k_ver), dim=0)
        v_mix = torch.cat((v_fp8[:total_prefill], v_ver), dim=0)
        ref_ver = _ref_sliding_unit_scale(q_ver, k_mix, v_mix, m_ver.positions, window)
        torch.testing.assert_close(actual_ver.float(), ref_ver, atol=0.02, rtol=0.03)

    # Follow-up decode at total_prefill + 2 must see preserved history at (total_prefill+2..5) - 1024!
    pos_next = total_prefill + 2
    m_dec = Metadata.allocate(1, 1, 16, device, samples=1)
    m_dec.set(torch.tensor([pos_next], dtype=torch.int64, device=device),
              torch.tensor([1], dtype=torch.int32, device=device),
              torch.tensor([1], dtype=torch.int64, device=device),
              m_dec.page_table, torch.zeros(1, 1, dtype=torch.int64, device=device),
              torch.tensor([1], dtype=torch.int32, device=device))
    q_dec = q_all[pos_next : pos_next + 1].contiguous()
    k_dec = k_all[pos_next : pos_next + 1].contiguous()
    v_dec = v_all[pos_next : pos_next + 1].contiguous()
    out_dec = torch.empty_like(q_dec)
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="g4-dec", workload_schema="g4-dec", numerical_policy="default") as session:
        session.register_scratch(arena)
        op_dec = PreparedWindowAttention(
            q_dec, k_dec, v_dec, hk, hv, m_dec, out_dec, softmax_scale=1.0,
            session=session, workspace=arena, name="dec_win",
        ).functional(session=session)
        session.tune()
        arena.release_preparation()
        actual_dec = op_dec(q_dec, k_dec, v_dec, m_dec)
        torch.cuda.synchronize()
        k_mix2 = torch.cat((k_fp8[:pos_next], k_dec), dim=0)
        v_mix2 = torch.cat((v_fp8[:pos_next], v_dec), dim=0)
        ref_dec = _ref_sliding_unit_scale(q_dec, k_mix2, v_mix2, m_dec.positions, window)
        torch.testing.assert_close(actual_dec.float(), ref_dec, atol=0.02, rtol=0.03)


@CUDA
@torch.no_grad()
def test_kv_shared_donor_sliding_layer_parity_across_wraparound():
    """Verify E4B-style KV-shared sliding layers reusing donor history + current K/V across wraparound."""
    torch.manual_seed(303)
    device = torch.device("cuda:0")
    heads, groups, dim, window, batch, width = 8, 2, 256, 512, 2, 4
    tokens = batch * width
    hk = (torch.randn(batch + 1, window, groups, dim, device=device) * 0.1).bfloat16().to(torch.float8_e4m3fn)
    hv = (torch.randn(batch + 1, window, groups, dim, device=device) * 0.2).bfloat16().to(torch.float8_e4m3fn)
    q_donor = (torch.randn(tokens, heads, dim, device=device) * 0.1).bfloat16()
    q_shared = (torch.randn(tokens, heads, dim, device=device) * 0.1).bfloat16()
    k_donor = (torch.randn(tokens, groups, dim, device=device) * 0.1).bfloat16()
    v_donor = (torch.randn(tokens, groups, dim, device=device) * 0.2).bfloat16()
    m = Metadata.allocate(tokens, batch, 4, device, samples=tokens)
    starts = torch.tensor([600, 510], dtype=torch.int64, device=device)
    m.set(starts, torch.full((batch,), width, dtype=torch.int32, device=device),
          torch.arange(1, batch + 1, dtype=torch.int64, device=device), m.page_table,
          torch.zeros(batch, width, dtype=torch.int64, device=device), torch.tensor([batch], dtype=torch.int32, device=device))
    out_d, out_s = torch.empty_like(q_donor), torch.empty_like(q_shared)
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="g4-shared", workload_schema="g4-shared", numerical_policy="default") as session:
        session.register_scratch(arena)
        op_d = PreparedWindowAttention(q_donor, k_donor, v_donor, hk, hv, m, out_d, softmax_scale=1.0,
                                       session=session, workspace=arena, name="donor").functional(session=session)
        op_s = PreparedWindowAttention(q_shared, k_donor, v_donor, hk, hv, m, out_s, softmax_scale=1.0,
                                       session=session, workspace=arena, name="shared").functional(session=session)
        session.tune()
        arena.release_preparation()
        # Donor runs first (without committing yet, as in verify mode), shared layer consumes donor (k_donor, v_donor).
        actual_d = op_d(q_donor, k_donor, v_donor, m)
        actual_s = op_s(q_shared, k_donor, v_donor, m)
        torch.cuda.synchronize()
        gqa = heads // groups
        for row in range(batch):
            st = int(starts[row])
            for col in range(width):
                tok = row * width + col
                pos = int(m.positions[tok])
                positions = torch.arange(max(0, pos - window + 1), pos + 1, device=device)
                old = positions < st
                ks = torch.cat((hk[row + 1, positions[old] % window].float(), k_donor[row * width + (positions[~old] - st)].float()), dim=0)
                vs = torch.cat((hv[row + 1, positions[old] % window].float(), v_donor[row * width + (positions[~old] - st)].float()), dim=0)
                for q_t, act in ((q_donor, actual_d), (q_shared, actual_s)):
                    for h in range(heads):
                        g = h // gqa
                        exp = (q_t[tok, h].float() @ ks[:, g].T).softmax(-1) @ vs[:, g]
                        torch.testing.assert_close(act[tok, h].float(), exp, atol=0.02, rtol=0.03)


def test_commit_circular_kv_rejects_non_contiguous_history_layout():
    from types import SimpleNamespace

    k = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    m = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        lengths=torch.tensor([2], dtype=torch.int32),
        state_rows=torch.tensor([1], dtype=torch.int64),
    )
    bad_slot_stride = torch.zeros((2, 2, 8, 4), dtype=torch.float8_e4m3fn).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        commit_circular_kv(k, v, bad_slot_stride, torch.zeros_like(bad_slot_stride).contiguous(), m)

    bad_last_stride = torch.zeros((2, 4, 2, 8), dtype=torch.float8_e4m3fn)[:, :, :, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        commit_circular_kv(k, v, bad_last_stride, bad_last_stride.clone(), m)

    bad_head_stride = torch.zeros((2, 4, 4, 4), dtype=torch.float8_e4m3fn)[:, :, ::2, :]
    with pytest.raises(ValueError, match="contiguous"):
        commit_circular_kv(k, v, bad_head_stride, bad_head_stride.clone(), m)


@CUDA
def test_commit_circular_kv_handles_zero_token_candidates():
    device = torch.device("cuda:0")
    k = torch.zeros((0, 2, 4), dtype=torch.bfloat16, device=device)
    v = torch.zeros_like(k)
    hk = torch.full((2, 4, 2, 4), 5.0, dtype=torch.float8_e4m3fn, device=device)
    hv = torch.full_like(hk, -3.0)
    orig_k, orig_v = hk.clone(), hv.clone()
    m = Metadata.allocate(1, 1, 1, device)
    m.set(
        torch.zeros(1, dtype=torch.int64, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int64, device=device),
        m.page_table,
        torch.zeros(1, 1, dtype=torch.int64, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
    )
    commit_circular_kv(k, v, hk, hv, m)
    torch.cuda.synchronize()
    torch.testing.assert_close(hk.float(), orig_k.float(), atol=0, rtol=0)
    torch.testing.assert_close(hv.float(), orig_v.float(), atol=0, rtol=0)


@CUDA
def test_window_staging_bf16_rejects_invalid_geometry():
    device = torch.device("cuda:0")
    k = torch.zeros((2, 2, 4), dtype=torch.bfloat16, device=device)
    v = torch.zeros_like(k)
    hk = torch.zeros((2, 8, 2, 4), dtype=torch.bfloat16, device=device)
    hv = torch.zeros_like(hk)
    out_k = torch.zeros((1, 16, 2, 4), dtype=torch.bfloat16, device=device)
    out_v = torch.zeros_like(out_k)
    m = Metadata.allocate(2, 1, 1, device, samples=2)
    with pytest.raises(ValueError, match="first_position"):
        PreparedWindowStaging(hk, hv, k, v, out_k, out_v, m, first_position=-1, session=None, name="neg_first")
    bad_out_k = torch.zeros((1, 16, 2, 8), dtype=torch.bfloat16, device=device)[:, :, :, ::2]
    with pytest.raises(ValueError):
        PreparedWindowStaging(hk, hv, k, v, bad_out_k, out_v, m, session=None, name="strided_bf16")


@CUDA
@torch.no_grad()
def test_bf16_sliding_prefill_staging_and_decode_verify_wraparound_parity():
    """Verify full BF16 sliding-window path: PreparedWindowStaging(bfloat16) + scaled BF16 prefill + commit + decode."""
    torch.manual_seed(404)
    device = torch.device("cuda:0")
    heads, groups, dim, window = 8, 2, 256, 1024
    total_prefill = 1520
    chunks = [(0, 600), (600, 600), (1200, 320)]
    total_tokens = total_prefill + 10

    q_all = (torch.randn(total_tokens, heads, dim, device=device) * 0.1).bfloat16()
    k_all = (torch.randn(total_tokens, groups, dim, device=device) * 0.1).bfloat16()
    v_all = (torch.randn(total_tokens, groups, dim, device=device) * 0.2).bfloat16()
    # Values > 448 verify BF16 staging and circular commit do NOT clamp to FP8 range.
    k_all[1200, 0, 0] = 600.0

    hk = torch.zeros((3, window, groups, dim), dtype=torch.bfloat16, device=device)
    hv = torch.zeros((3, window, groups, dim), dtype=torch.bfloat16, device=device)

    for start, length in chunks:
        pages = (length + window + PAGE_TOKENS - 1) // PAGE_TOKENS
        staged_k = torch.empty((pages, PAGE_TOKENS, groups, dim), dtype=torch.bfloat16, device=device)
        staged_v = torch.empty((pages, PAGE_TOKENS, groups, dim), dtype=torch.bfloat16, device=device)
        staged_pages = torch.arange(pages, dtype=torch.int32, device=device).view(1, -1)
        m = Metadata.allocate(length, 1, 16, device, samples=length)
        m.set(
            torch.tensor([start], dtype=torch.int64, device=device),
            torch.tensor([length], dtype=torch.int32, device=device),
            torch.tensor([1], dtype=torch.int64, device=device),
            m.page_table,
            torch.zeros(1, length, dtype=torch.int64, device=device),
            torch.tensor([1], dtype=torch.int32, device=device),
        )
        staged_lengths = torch.tensor([min(start, window) + length], dtype=torch.int32, device=device)
        out = torch.empty((length, heads, dim), dtype=torch.bfloat16, device=device)
        q_c = q_all[start : start + length].contiguous()
        k_c = k_all[start : start + length].contiguous()
        v_c = v_all[start : start + length].contiguous()
        q_scaled = (q_c * math.sqrt(dim)).contiguous()
        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device, checkpoint=f"g4-bf16-pf-{start}", workload_schema="g4-bf16-pf", numerical_policy="default"
        ) as session:
            session.register_scratch(arena)
            st_op = PreparedWindowStaging(
                hk, hv, k_c, v_c, staged_k, staged_v, m,
                session=session, name="stage_bf16",
            ).functional(session=session)
            at_op = PreparedPagedAttention(
                q_scaled, staged_k, staged_v, staged_pages, staged_lengths, m.query_start_loc, out,
                mode="prefill", window=window - 1, width=1, k_descale=None, v_descale=None,
                session=session, workspace=arena, name="attn_bf16", tuning_page_count=pages,
            ).functional(session=session, k_cache=None, v_cache=None, page_table=None, cache_seqlens=None, cu_seqlens_q=None)
            session.tune()
            arena.release_preparation()
            sk, sv = st_op(k_c, v_c, metadata=m)
            actual = at_op(q_scaled, k_cache=sk, v_cache=sv, page_table=staged_pages, cache_seqlens=staged_lengths, cu_seqlens_q=m.query_start_loc)
            commit_circular_kv(k_c, v_c, hk, hv, m, m.lengths)
            torch.cuda.synchronize()
            ref = _ref_sliding_unit_scale(q_c, k_all, v_all, m.positions, window)
            torch.testing.assert_close(actual.float(), ref, atol=1e-2, rtol=1e-2)

    assert float(hk[1, 1200 % window, 0, 0]) == 600.0

    # Verify BF16 circular history decode after wraparound via PreparedWindowAttention(softmax_scale=1.0).
    pos_next = total_prefill
    m_dec = Metadata.allocate(1, 1, 16, device, samples=1)
    m_dec.set(
        torch.tensor([pos_next], dtype=torch.int64, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int64, device=device),
        m_dec.page_table,
        torch.zeros(1, 1, dtype=torch.int64, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
    )
    q_dec = q_all[pos_next : pos_next + 1].contiguous()
    k_dec = k_all[pos_next : pos_next + 1].contiguous()
    v_dec = v_all[pos_next : pos_next + 1].contiguous()
    out_dec = torch.empty_like(q_dec)
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint="g4-bf16-dec", workload_schema="g4-bf16-dec", numerical_policy="default") as session:
        session.register_scratch(arena)
        op_dec = PreparedWindowAttention(
            q_dec, k_dec, v_dec, hk, hv, m_dec, out_dec, softmax_scale=1.0,
            session=session, workspace=arena, name="dec_win_bf16",
        ).functional(session=session)
        session.tune()
        arena.release_preparation()
        actual_dec = op_dec(q_dec, k_dec, v_dec, m_dec)
        torch.cuda.synchronize()
        ref_dec = _ref_sliding_unit_scale(q_dec, k_all, v_all, m_dec.positions, window)
        torch.testing.assert_close(actual_dec.float(), ref_dec, atol=1e-2, rtol=1e-2)


@CUDA
@pytest.mark.parametrize("width", [256, 6])
@torch.no_grad()
def test_bf16_global_prefill_and_kv_write_parity(width):
    """Verify BF16 global 512-dim K + split 256+256 V paged KV write across prefill and verify width=6."""
    from hyperflare_recipes.components.paged_attention import PreparedPagedKVWriter

    torch.manual_seed(505 + width)
    device = torch.device("cuda:0")
    heads, groups, dim, half_dim = 16, 4, 512, 256
    ctx = 128 if width == 6 else 0
    total = ctx + width
    k_all = (torch.randn(total, groups, dim, device=device) * 0.1).bfloat16()
    v_all = (torch.randn(total, groups, dim, device=device) * 0.2).bfloat16()
    q = (torch.randn(width, heads, dim, device=device) * 0.1).bfloat16()

    k_cache = torch.zeros((4, PAGE_TOKENS, groups, dim), dtype=torch.bfloat16, device=device)
    v_lo_cache = torch.zeros((4, PAGE_TOKENS, groups, half_dim), dtype=torch.bfloat16, device=device)
    v_hi_cache = torch.zeros((4, PAGE_TOKENS, groups, half_dim), dtype=torch.bfloat16, device=device)
    if ctx:
        k_cache[0] = k_all[:ctx]
        v_lo_cache[0] = v_all[:ctx, :, :half_dim]
        v_hi_cache[0] = v_all[:ctx, :, half_dim:]
    k_new, v_new = k_all[ctx:].contiguous(), v_all[ctx:].contiguous()
    v_lo, v_hi = v_new[:, :, :half_dim].contiguous(), v_new[:, :, half_dim:].contiguous()

    slots = torch.arange(ctx, total, dtype=torch.int64, device=device)
    page_table = torch.arange(4, dtype=torch.int32, device=device).view(1, 4)
    lengths = torch.tensor([total], dtype=torch.int32, device=device)
    cu = torch.tensor([0, width], dtype=torch.int32, device=device)
    q_cap = max(width, (32 // (heads // groups)) + 1)
    q_full = torch.zeros((q_cap, heads, dim), dtype=torch.bfloat16, device=device)
    q_full[:width].copy_(q * math.sqrt(dim))
    out_lo = torch.empty((q_cap, heads, half_dim), dtype=torch.bfloat16, device=device)
    out_hi = torch.empty((q_cap, heads, half_dim), dtype=torch.bfloat16, device=device)

    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint=f"g4-bf16-global-{width}", workload_schema="g4-bf16-global", numerical_policy="default") as session:
        session.register_scratch(arena)
        w_v = PreparedPagedKVWriter(v_lo, v_hi, v_lo_cache, v_hi_cache, slots, session=session, name="wv", caller_owned_placeholders=True).functional()
        w_k = PreparedPagedKVWriter(k_new, v_hi, k_cache, v_hi_cache, slots, session=session, name="wk", caller_owned_placeholders=True).functional()
        a_lo = PreparedPagedAttention(q_full, k_cache, v_lo_cache, page_table, lengths, cu, out_lo, mode="prefill", window=-1, width=1, session=session, workspace=arena, name="alo", caller_owned_placeholders=True, tuning_page_count=4).functional(session=session, page_table=None, cache_seqlens=None, cu_seqlens_q=None)
        a_hi = PreparedPagedAttention(q_full, k_cache, v_hi_cache, page_table, lengths, cu, out_hi, mode="prefill", window=-1, width=1, session=session, workspace=arena, name="ahi", caller_owned_placeholders=True, tuning_page_count=4).functional(session=session, page_table=None, cache_seqlens=None, cu_seqlens_q=None)
        session.tune()
        arena.release_preparation()
        w_v(v_lo, v_hi, slots)
        w_k(k_new, v_hi, slots)
        actual = torch.cat(
            (
                a_lo(q_full, page_table=page_table, cache_seqlens=lengths, cu_seqlens_q=cu)[:width],
                a_hi(q_full, page_table=page_table, cache_seqlens=lengths, cu_seqlens_q=cu)[:width],
            ),
            dim=-1,
        )
        torch.cuda.synchronize()

    qf = q.float().transpose(0, 1)
    kf = k_all.float().transpose(0, 1).repeat_interleave(heads // groups, dim=0)
    vf = v_all.float().transpose(0, 1).repeat_interleave(heads // groups, dim=0)
    q_pos = torch.arange(width, device=device)[:, None] + ctx
    k_pos = torch.arange(total, device=device)[None, :]
    scores = (qf @ kf.transpose(-2, -1)).masked_fill(k_pos > q_pos, float("-inf"))
    ref = (torch.softmax(scores, dim=-1) @ vf).transpose(0, 1)
    torch.testing.assert_close(actual.float(), ref, atol=1e-2, rtol=1e-2)


@CUDA
@pytest.mark.parametrize("width", [1, 6])
@torch.no_grad()
def test_bf16_global_wide_decode_and_verify_parity(width):
    """Verify BF16 global 512-dim K + split 256+256 V via PreparedWidePagedDecode(softmax_scale=1.0)."""
    from hyperflare_recipes.components.paged_attention import PreparedPagedKVWriter
    from hyperflare_recipes.components.wide_paged_decode import PreparedWidePagedDecode

    torch.manual_seed(606 + width)
    device = torch.device("cuda:0")
    heads, groups, dim, half_dim = 32, 4, 512, 256
    ctx = 128
    total = ctx + width
    k_all = (torch.randn(total, groups, dim, device=device) * 0.1).bfloat16()
    v_all = (torch.randn(total, groups, dim, device=device) * 0.2).bfloat16()
    q = (torch.randn(width, heads, dim, device=device) * 0.1).bfloat16()

    k_cache = torch.zeros((4, PAGE_TOKENS, groups, dim), dtype=torch.bfloat16, device=device)
    v_lo_cache = torch.zeros((4, PAGE_TOKENS, groups, half_dim), dtype=torch.bfloat16, device=device)
    v_hi_cache = torch.zeros((4, PAGE_TOKENS, groups, half_dim), dtype=torch.bfloat16, device=device)
    k_cache[0] = k_all[:ctx]
    v_lo_cache[0] = v_all[:ctx, :, :half_dim]
    v_hi_cache[0] = v_all[:ctx, :, half_dim:]
    k_new, v_new = k_all[ctx:].contiguous(), v_all[ctx:].contiguous()
    v_lo, v_hi = v_new[:, :, :half_dim].contiguous(), v_new[:, :, half_dim:].contiguous()

    slots = torch.arange(ctx, total, dtype=torch.int64, device=device)
    page_table = torch.arange(4, dtype=torch.int32, device=device).view(1, 4)
    lengths = torch.tensor([total], dtype=torch.int32, device=device)
    cu = torch.tensor([0, width], dtype=torch.int32, device=device)
    out = torch.empty((width, heads, dim), dtype=torch.bfloat16, device=device)

    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint=f"g4-bf16-wide-{width}", workload_schema="g4-bf16-wide", numerical_policy="default") as session:
        session.register_scratch(arena)
        w_v = PreparedPagedKVWriter(v_lo, v_hi, v_lo_cache, v_hi_cache, slots, session=session, name="wv", caller_owned_placeholders=True).functional()
        w_k = PreparedPagedKVWriter(k_new, v_hi, k_cache, v_hi_cache, slots, session=session, name="wk", caller_owned_placeholders=True).functional()
        op = PreparedWidePagedDecode(
            q,
            k_cache,
            v_lo_cache,
            v_hi_cache,
            page_table,
            lengths,
            cu,
            out,
            width=width,
            k_descale=None,
            v_descale=None,
            softmax_scale=1.0,
            session=session,
            workspace=arena,
            name="wide",
            tuning_page_count=4,
        ).functional(session=session, page_table=None, cache_seqlens=None, cu_seqlens_q=None)
        session.tune()
        arena.release_preparation()
        w_v(v_lo, v_hi, slots)
        w_k(k_new, v_hi, slots)
        actual = op(q, page_table=page_table, cache_seqlens=lengths, cu_seqlens_q=cu)
        torch.cuda.synchronize()

    qf = q.float().transpose(0, 1)
    kf = k_all.float().transpose(0, 1).repeat_interleave(heads // groups, dim=0)
    vf = v_all.float().transpose(0, 1).repeat_interleave(heads // groups, dim=0)
    q_pos = torch.arange(width, device=device)[:, None] + ctx
    k_pos = torch.arange(total, device=device)[None, :]
    scores = (qf @ kf.transpose(-2, -1)).masked_fill(k_pos > q_pos, float("-inf"))
    ref = (torch.softmax(scores, dim=-1) @ vf).transpose(0, 1)
    torch.testing.assert_close(actual.float(), ref, atol=1e-2, rtol=1e-2)
