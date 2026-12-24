# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, mutation, AOT guard, and graph-capture checks for fused speculative commit."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import FINISHED, RUNNING, DeviceRequestState, RequestAdmission
from ignition.preparation.aot import StorageBackend
from ignition.preparation.compilation import compile_forward
from tests.components._triton_test_support import (
    assert_cuda_graph_zero_alloc_replay,
    compile_and_check_aot_guards,
    traced_mutated_tensors,
)
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeStateCommit,
    SpeculativeAcceptance,
    SpeculativeRngState,
    _fused_speculative_commit_kernel,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


class _NoLogprobs:
    def prepare(self):
        pass

    def functional(self, *, session=None, dynamic_inputs=False):
        return self

    def __call__(self):
        pass

    def run(self, logits, *, slots=None, generations=None, live_rows=None, sample_indices=None):
        pass


def _make_case(
    *, batch, capacity, width, token_capacity=None, verification_width=None, vocab=64,
    with_history=True, with_rng=True, with_records=True, with_limits=False,
    seed=0, setup_fn=None,
):
    g = torch.Generator().manual_seed(seed)
    tc = width if token_capacity is None else token_capacity
    vw = width if verification_width is None else verification_width
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    for s in range(capacity):
        eos_n = int(torch.randint(0, 4, (1,), generator=g).item())
        eos = tuple(int(x) for x in torch.randint(0, vocab, (eos_n,), generator=g).tolist())
        max_new = int(torch.randint(1, 20, (1,), generator=g).item())
        admission = RequestAdmission(
            generation=10 + s,
            seed=100 + s,
            max_new_tokens=max_new,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            eos_token_ids=eos,
        )
        state.admit(s, admission, [1, 2, 3], consumed_tokens=2)
        state.consumed_tokens[s] = 3 + s
        state.generated_tokens[s] = int(torch.randint(0, 5, (1,), generator=g).item())
        state.pending_token[s] = int(torch.randint(0, vocab, (1,), generator=g).item())
        state.rng_counter[s] = 5 + s
    if with_history:
        state.ple_history = torch.randint(0, vocab, (capacity, 2), dtype=torch.int64, generator=g)

    slots = torch.randint(-1, capacity + 1, (batch,), dtype=torch.int32, generator=g)
    gens = torch.tensor(
        [state.generation[int(sl)] if 0 <= int(sl) < capacity else 0 for sl in slots],
        dtype=torch.int64,
    )
    live = torch.tensor([min(batch, max(1, batch - 1))], dtype=torch.int32)
    inputs = torch.randint(0, vocab, (batch, width), dtype=torch.int64, generator=g)
    for r, sl in enumerate(slots.tolist()):
        if 0 <= sl < capacity:
            inputs[r, 0] = state.pending_token[sl]

    acc = SpeculativeAcceptance.allocate(batch, width, "cpu")
    for r in range(batch):
        prop = int(torch.randint(1, width + 1, (1,), generator=g).item())
        acc.proposed_count[r] = prop
        acc.accepted_drafts[r] = prop - 1
        acc.offered_drafts[r] = width - 1
        acc.valid[r] = True
        acc.rng_increment[r] = 4 if with_rng else 0
        if prop > 1:
            acc.token_ids[r, :prop - 1] = inputs[r, 1:prop]
        acc.token_ids[r, prop - 1] = int(torch.randint(0, vocab, (1,), generator=g).item())
        if width > 1:
            acc.survival[r] = torch.rand(width - 1, generator=g)

    limits = torch.randint(1, width + 1, (batch,), dtype=torch.int32, generator=g) if with_limits else None
    rng = SpeculativeRngState.allocate("cpu", capacity=capacity) if with_rng else None
    if rng is not None:
        rng.generation.copy_(state.generation)
        rng.target_offset.copy_(torch.randint(0, 50, (capacity,), dtype=torch.int64, generator=g))

    frame = torch.tensor([seed % 2], dtype=torch.int32) if with_records else None
    seq = torch.tensor([100 + seed], dtype=torch.int64) if with_records else None
    comp = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + tc), device="cpu") if with_records else None
    if comp is not None:
        comp.records.fill_(-77)
        if comp.speculative_survival is not None:
            comp.speculative_survival.fill_(-9.0)
    if setup_fn is not None:
        setup_fn(state, slots, gens, live, inputs, acc, limits, rng)
    return state, slots, gens, live, inputs, acc, limits, rng, comp, frame, seq, tc, vw


def _assert_cuda_matches_cpu(*, functional=False, draft_context_lag=1, **kwargs):
    st_c, sl_c, gn_c, lv_c, inp_c, acc_c, lim_c, rng_c, comp_c, fr_c, sq_c, tc, vw = _make_case(**kwargs)
    st_g = DeviceRequestState(**{f: (None if getattr(st_c, f) is None else getattr(st_c, f).cuda().clone()) for f in st_c.__dataclass_fields__})
    if hasattr(st_c, "ple_history"):
        st_g.ple_history = st_c.ple_history.cuda().clone()
    sl_g = sl_c.cuda()
    gn_g = gn_c.cuda()
    lv_g = lv_c.cuda()
    inp_g = inp_c.cuda()
    acc_g = SpeculativeAcceptance(**{f: getattr(acc_c, f).cuda().clone() for f in acc_c.__dataclass_fields__})
    lim_g = None if lim_c is None else lim_c.cuda()
    rng_g = (
        None if rng_c is None
        else SpeculativeRngState(rng_c.generation.cuda().clone(), rng_c.target_offset.cuda().clone())
    )
    fr_g = None if fr_c is None else fr_c.cuda()
    sq_g = None if sq_c is None else sq_c.cuda()
    comp_g = None
    if comp_c is not None:
        comp_g = CompletionOutputs.allocate((2, st_c.capacity, VECTOR_TOKENS_FIELD + tc), device="cuda")
        comp_g.records.copy_(comp_c.records.cuda())
        if comp_c.speculative_survival is not None:
            comp_g.speculative_survival.copy_(comp_c.speculative_survival.cuda())

    def make_commit(st, acc, inp, sl, gn, lv, comp, fr, sq, rng, lim):
        return PreparedSpeculativeStateCommit(
            st, acc, inp, sl, gn, lv, comp, fr, sq,
            logprobs=_NoLogprobs() if comp is not None else None,
            rng=rng,
            draft_context_lag=draft_context_lag,
            token_limits=lim,
            verification_width=vw,
        )

    c_cpu = make_commit(st_c, acc_c, inp_c, sl_c, gn_c, lv_c, comp_c, fr_c, sq_c, rng_c, lim_c)
    c_gpu = make_commit(st_g, acc_g, inp_g, sl_g, gn_g, lv_g, comp_g, fr_g, sq_g, rng_g, lim_g)
    if functional:
        c_cpu.functional()
        c_gpu.functional()
        o_cpu = c_cpu(acceptance=acc_c, inputs=inp_c, token_limits=lim_c)
        o_gpu = c_gpu(acceptance=acc_g, inputs=inp_g, token_limits=lim_g)
    else:
        o_cpu = c_cpu()
        o_gpu = c_gpu()
    torch.cuda.synchronize()

    for name in c_cpu._output_names:
        assert torch.equal(getattr(o_cpu, name), getattr(o_gpu, name).cpu()), name
    for name in ("consumed_tokens", "generated_tokens", "pending_token", "status", "error_code", "rng_counter", "histogram"):
        assert torch.equal(getattr(st_c, name), getattr(st_g, name).cpu()), name
    if hasattr(st_c, "ple_history"):
        assert torch.equal(st_c.ple_history, st_g.ple_history.cpu())
    if rng_c is not None:
        assert torch.equal(rng_c.generation, rng_g.generation.cpu())
        assert torch.equal(rng_c.target_offset, rng_g.target_offset.cpu())
    if comp_c is not None:
        assert torch.equal(comp_c.records, comp_g.records.cpu())
        if comp_c.speculative_survival is not None:
            a = comp_c.speculative_survival
            b = comp_g.speculative_survival.cpu()
            assert torch.equal(torch.isnan(a), torch.isnan(b))
            assert torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))


@pytest.mark.parametrize("cfg", [
    dict(batch=1, capacity=1, width=1, with_history=False, with_rng=False, with_records=False),
    dict(batch=1, capacity=8, width=1, token_capacity=8, with_history=True, with_rng=True, with_records=True),
    dict(batch=1, capacity=8, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True),
    dict(batch=4, capacity=8, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
    dict(batch=8, capacity=8, width=8, with_history=True, with_rng=True, with_records=True, draft_context_lag=None),
    dict(batch=6, capacity=8, width=6, token_capacity=8, verification_width=8, with_history=True, with_rng=True, with_records=True),
    dict(batch=6, capacity=4, width=6, token_capacity=8, verification_width=8, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
    dict(batch=16, capacity=12, width=4, token_capacity=8, verification_width=6, with_history=False, with_rng=False, with_records=True),
    dict(batch=32, capacity=32, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
    dict(batch=64, capacity=64, width=16, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
    dict(batch=8, capacity=4, width=4, with_history=True, with_rng=True, with_records=True, draft_context_lag=0),
    dict(batch=1, capacity=8, width=32, token_capacity=32, with_history=True, with_rng=True, with_records=True),
    dict(batch=128, capacity=256, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
    dict(batch=256, capacity=256, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
    dict(batch=256, capacity=256, width=1, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=False),
    dict(batch=256, capacity=512, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True, functional=True),
])
def test_fused_speculative_commit_matches_pytorch_across_shapes(cfg):
    _assert_cuda_matches_cpu(seed=17, **cfg)


@pytest.mark.parametrize("functional", [False, True])
def test_fused_speculative_commit_edge_cases(functional):
    # Cross-warp pre-commit snapshot: inactive rows read slot 0 while row 0 commits repeated tokens and NaN survival.
    def setup_cross_warp(st, sl, gn, lv, inp, acc, lim, rng):
        sl.zero_()
        gn.fill_(st.generation[0])
        lv[0] = 1
        st.max_new_tokens[0] = 100
        st.eos_count[0] = 0
        inp[0] = torch.tensor([st.pending_token[0], 5, 5, 5, 5, 5, 5, 5])
        acc.token_ids[0].fill_(5)
        acc.proposed_count[0] = 8
        acc.accepted_drafts[0] = 7
        acc.offered_drafts[0] = 7
        acc.valid[0] = True
        acc.survival[0, 5] = float("nan")

    _assert_cuda_matches_cpu(batch=64, capacity=64, width=8, functional=functional, setup_fn=setup_cross_warp, seed=31)

    # Duplicates, invalid distribution/framing, remaining==0 -> FINISHED, EOS at last column, RNG epoch reset.
    def setup_errors(st, sl, gn, lv, inp, acc, lim, rng):
        sl[:] = torch.tensor([0, 1, 0, 2, 3, 4, 5, 6], dtype=torch.int32)
        gn[:] = torch.tensor([st.generation[int(s)] for s in sl])
        lv[0] = 8
        acc.valid[1] = False
        acc.proposed_count[1] = 0
        acc.accepted_drafts[1] = 0
        acc.token_ids[1] = -1
        acc.valid[3] = True
        acc.proposed_count[3] = 3
        acc.accepted_drafts[3] = 1
        st.generated_tokens[3] = st.max_new_tokens[3]
        st.status[3] = RUNNING
        st.status[4] = FINISHED
        st.max_new_tokens[5] = 100
        st.eos_count[5] = 1
        st.eos_token_ids[5, 0] = 19
        inp[6] = torch.tensor([st.pending_token[5], 11, 12, 13])
        acc.token_ids[6] = torch.tensor([11, 12, 13, 19])
        acc.proposed_count[6] = 4
        acc.accepted_drafts[6] = 3
        acc.offered_drafts[6] = 3
        rng.generation[6] = st.generation[6] - 1
        rng.target_offset[6] = 999
        st.max_new_tokens[6] = 100
        st.eos_count[6] = -2
        inp[7] = torch.tensor([st.pending_token[6], 21, 22, 23])
        acc.token_ids[7] = torch.tensor([21, 22, 23, 24])
        acc.proposed_count[7] = 1
        acc.accepted_drafts[7] = 0
        acc.rng_increment[7] = 12

    _assert_cuda_matches_cpu(batch=8, capacity=8, width=4, functional=functional, setup_fn=setup_errors, seed=37)

    for bad_live in (-1, 0, 5):
        _assert_cuda_matches_cpu(
            batch=4, capacity=4, width=4, functional=functional,
            setup_fn=lambda st, sl, gn, lv, inp, acc, lim, rng, v=bad_live: lv.fill_(v),
            seed=41 + bad_live,
        )

    # Non-power-of-two batch/capacity error and boundary edge cases without history or RNG.
    def setup_non_pow2_errors(st, sl, gn, lv, inp, acc, lim, rng):
        sl[:] = torch.tensor([0, 1, 0, 2, 3, -1], dtype=torch.int32)
        gn[:] = torch.tensor([st.generation[int(s)] if 0 <= int(s) < st.capacity else 0 for s in sl])
        lv[0] = 6
        acc.valid[1] = False
        acc.proposed_count[1] = 0
        acc.accepted_drafts[1] = 0
        acc.token_ids[1] = -1
        st.generated_tokens[2] = st.max_new_tokens[2]
        st.status[2] = RUNNING
        st.max_new_tokens[3] = 100
        st.eos_count[3] = 1
        st.eos_token_ids[3, 0] = 23
        inp[4] = torch.tensor([st.pending_token[3], 11, 12, 13])
        acc.token_ids[4] = torch.tensor([11, 12, 13, 23])
        acc.proposed_count[4] = 4
        acc.accepted_drafts[4] = 3
        acc.offered_drafts[4] = 3

    _assert_cuda_matches_cpu(
        batch=6, capacity=4, width=4, token_capacity=8, verification_width=6,
        with_history=False, with_rng=False, with_records=True, with_limits=True,
        functional=functional, setup_fn=setup_non_pow2_errors, seed=53,
    )
    _assert_cuda_matches_cpu(
        batch=16, capacity=12, width=4, token_capacity=8, verification_width=6,
        with_history=False, with_rng=False, with_records=True,
        functional=functional,
        setup_fn=lambda st, sl, gn, lv, inp, acc, lim, rng: lv.fill_(17),
        seed=59,
    )


@pytest.mark.parametrize("with_optionals", [False, True])
def test_fused_speculative_commit_mutation_visibility(monkeypatch, with_optionals):
    # Force Triton kernel dispatch so this test inspects Triton mutation visibility even on SM103 hosts.
    monkeypatch.setattr("hyperflare_recipes.components.sm103_inkling2_seams_kernel.loaded_if_ready", lambda device: None)
    st = DeviceRequestState.allocate("cuda", vocab_size=248320, capacity=8)
    if with_optionals:
        st.ple_history = torch.zeros((8, 2), dtype=torch.int64, device="cuda")
    slots = torch.zeros(8, dtype=torch.int32, device="cuda")
    gens = torch.zeros(8, dtype=torch.int64, device="cuda")
    live = torch.zeros(1, dtype=torch.int32, device="cuda")
    inputs = torch.zeros((8, 8), dtype=torch.int64, device="cuda")
    acc = SpeculativeAcceptance.allocate(8, 8, "cuda")
    comp = CompletionOutputs.allocate((2, 8, 24), device="cuda") if with_optionals else None
    rng = SpeculativeRngState.allocate("cuda", capacity=8) if with_optionals else None
    lims = torch.ones(8, dtype=torch.int32, device="cuda") if with_optionals else None
    frame = torch.zeros(1, dtype=torch.int32, device="cuda") if with_optionals else None
    seq = torch.zeros(1, dtype=torch.int64, device="cuda") if with_optionals else None
    commit = PreparedSpeculativeStateCommit(
        st, acc, inputs, slots, gens, live, comp, frame, seq,
        logprobs=_NoLogprobs() if with_optionals else None,
        rng=rng,
        token_limits=lims,
    )
    traced_writes = traced_mutated_tensors(lambda: commit().emitted_count)
    assert len(traced_writes) == 1
    writes = traced_writes[0]
    expected = {
        "RStatus", "RError", "RGenerated", "RPending", "RRngCounter", "RHistogram",
        "OutEmittedIds", "OutCommittedInputIds", "OutEmittedCount", "OutAcceptedCount",
        "OutAcceptedDrafts", "OutCommitColumn", "OutConsumedBefore", "OutGeneratedBefore", "OutHistoryBefore",
    }
    if with_optionals:
        # Under make_fx tracing with ple_history, pool views are staged so RConsumed and History stay read-only.
        expected.update(("OutConsumedAfter", "OutHistoryAfter", "RngGen", "RngOff", "Records", "Survival"))
    else:
        expected.add("RConsumed")
    assert writes == expected

    commit()
    torch.cuda.synchronize()
    compiled_kernels = [
        compiled
        for entry in _fused_speculative_commit_kernel.device_caches.values()
        for compiled in entry[0].values()
    ]
    assert compiled_kernels and all(compiled.n_spills == 0 for compiled in compiled_kernels)


def _run_commit_aot(holder):
    out = holder.commit(acceptance=holder.acc, inputs=holder.inputs, token_limits=holder.limits)
    return out.emitted_count, out.emitted_ids


def _run_commit_with_pool_read(holder):
    out = holder.commit(acceptance=holder.acc, inputs=holder.inputs, token_limits=holder.limits)
    pool_checksum = holder.consumed[:4].sum() + holder.history[:4].sum()
    return out.emitted_count, pool_checksum


def _build_pooled_rank(seed, *, consumed, history, backing):
    st = DeviceRequestState.allocate("cuda", vocab_size=248320, capacity=8, consumed_tokens=consumed)
    st.ple_history = history
    for s in range(8):
        admission = RequestAdmission(
            generation=7, seed=seed + s, max_new_tokens=100, temperature=1.0, top_k=0, top_p=1.0,
        )
        st.admit(s, admission, [1, 2], consumed_tokens=2)
        st.pending_token[s] = 3
        st.generated_tokens[s] = 1
    history.copy_(torch.tensor([[1, 2]] * 8, device="cuda"))
    slots = torch.arange(4, dtype=torch.int32, device="cuda")
    gens = torch.full((4,), 7, dtype=torch.int64, device="cuda")
    live = torch.tensor([4], dtype=torch.int32, device="cuda")
    inputs = torch.arange(3, 11, dtype=torch.int64, device="cuda").expand(4, -1).contiguous()
    acc = SpeculativeAcceptance.allocate(4, 8, "cuda")
    acc.token_ids.copy_(inputs + 1)
    acc.proposed_count.fill_(8)
    acc.accepted_drafts.fill_(7)
    acc.offered_drafts.fill_(7)
    acc.valid.fill_(True)
    acc.rng_increment.fill_(12)
    acc.survival.fill_(0.75)
    limits = torch.full((4,), 8, dtype=torch.int32, device="cuda")
    comp = CompletionOutputs.allocate((2, 8, 24), device="cuda")
    rng = SpeculativeRngState.allocate("cuda", capacity=8)
    rng.generation.fill_(7)
    commit = PreparedSpeculativeStateCommit(
        st, acc, inputs, slots, gens, live, comp,
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        torch.tensor([1], dtype=torch.int64, device="cuda"),
        logprobs=_NoLogprobs(),
        rng=rng,
        token_limits=limits,
    ).functional()
    return SimpleNamespace(
        backing=backing, consumed=consumed, history=history, state=st,
        acc=acc, inputs=inputs, limits=limits, comp=comp, rng=rng, commit=commit,
    )


def _snapshot_and_restore(rank):
    saved_state = {f: (None if getattr(rank.state, f) is None else getattr(rank.state, f).clone()) for f in rank.state.__dataclass_fields__}
    saved_hist = rank.state.ple_history.clone()
    saved_rng = (rank.rng.generation.clone(), rank.rng.target_offset.clone())

    def restore():
        for f, v in saved_state.items():
            if v is not None:
                getattr(rank.state, f).copy_(v)
        rank.state.ple_history.copy_(saved_hist)
        rank.rng.generation.copy_(saved_rng[0])
        rank.rng.target_offset.copy_(saved_rng[1])
        rank.comp.records.zero_()
        rank.comp.speculative_survival.fill_(-1.0)

    return restore


@torch.no_grad()
def test_fused_speculative_commit_pool_compile_aot_and_cuda_graph():
    from hyperflare_recipes.recipes.qwen38.state import HybridStatePool

    def build_hybrid_rank(seed):
        pool = HybridStatePool.allocate(16, "cuda", speculative_tokens=7)
        rank = _build_pooled_rank(
            seed,
            consumed=pool.consumed_tokens[1:9, 0],
            history=pool.ple_history[1:9],
            backing=pool.backing,
        )
        rank.pool = pool
        return rank

    # 1. compile_forward with shared HybridStatePool backing (zero pool copies) + CUDAGraph 0-alloc replay.
    r0 = build_hybrid_rank(101)
    restore = _snapshot_and_restore(r0)
    compiled = compile_forward(lambda: _run_commit_with_pool_read(r0))
    restore()
    torch.cuda.synchronize()
    alloc0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    emitted_cf, checksum_cf = compiled()
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - alloc0 < r0.backing.nbytes // 16
    assert emitted_cf.cpu().tolist() == [8] * 4
    assert checksum_cf.item() == 4 * (10 + 9 + 10)
    assert r0.state.consumed_tokens[:4].cpu().tolist() == [10] * 4
    assert r0.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4
    assert r0.comp.records[0, :4, 8].cpu().tolist() == [8] * 4

    restore()
    assert_cuda_graph_zero_alloc_replay(compiled, reset=restore)
    assert r0.state.consumed_tokens[:4].cpu().tolist() == [10] * 4
    assert r0.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4
    assert r0.comp.records[0, :4, 8].cpu().tolist() == [8] * 4

    # 2. StorageBackend and GraphModule aot_compile TP guard sharing across distinct rank objects.
    r2 = build_hybrid_rank(303)
    r3 = build_hybrid_rank(404)
    aot_gm = compile_and_check_aot_guards(r2, r3, fn=_run_commit_aot)
    c2, _ = aot_gm(r2)
    c3, _ = aot_gm(r3)
    assert c2.cpu().tolist() == [8] * 4 and c3.cpu().tolist() == [8] * 4
    assert r2.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4
    assert r3.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4

    r4 = build_hybrid_rank(505)
    restore4 = _snapshot_and_restore(r4)
    aot_sb = torch.compile(
        _run_commit_with_pool_read, backend=StorageBackend, fullgraph=True, dynamic=False,
    ).aot_compile(((r4,), {}))
    restore4()
    torch.cuda.synchronize()
    alloc4 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    c4, sum4 = aot_sb(r4)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - alloc4 < r4.backing.nbytes // 16
    assert c4.cpu().tolist() == [8] * 4 and sum4.item() == 4 * (10 + 9 + 10)


@torch.no_grad()
def test_fused_speculative_commit_torch_compile_shared_pool_no_clone():
    # Plain Inductor torch.compile with strided shared-backing views and a post-commit read of the same backing.
    backing = torch.zeros((10, 4_000_000), dtype=torch.int64, device="cuda")
    rank = _build_pooled_rank(
        707, consumed=backing[1:9, 0], history=backing[1:9, 1:3], backing=backing,
    )
    restore = _snapshot_and_restore(rank)

    @torch.compile(fullgraph=True)
    def run_inductor(acc_tok, acc_p, acc_a, acc_o, acc_v, acc_i, acc_s, inps, lm):
        acc = SpeculativeAcceptance(acc_tok, acc_p, acc_a, acc_o, acc_v, acc_i, acc_s)
        out = rank.commit(acceptance=acc, inputs=inps, token_limits=lm)
        return out.emitted_count, backing[1:5, 0].sum() + backing[1:5, 1:3].sum()

    run_inductor(*vars(rank.acc).values(), rank.inputs, rank.limits)
    restore()
    torch.cuda.synchronize()
    alloc0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    emitted, checksum = run_inductor(*vars(rank.acc).values(), rank.inputs, rank.limits)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - alloc0
    assert peak_delta < backing.nbytes // 16, f"Inductor cloned pooled backing: {peak_delta / 1e6:.2f} MB"
    assert emitted.cpu().tolist() == [8] * 4
    assert checksum.item() == 4 * (10 + 9 + 10)
    assert rank.state.consumed_tokens[:4].cpu().tolist() == [10] * 4
    assert rank.state.ple_history[:4].cpu().tolist() == [[9, 10]] * 4
    assert rank.state.rng_counter[:4].to(torch.int64).cpu().tolist() == [8] * 4
    assert rank.comp.records[0, :4, 8].cpu().tolist() == [8] * 4

    # Contiguous standalone state (no ple_history) must also compile fullgraph without graph breaks.
    standalone = DeviceRequestState.allocate("cuda", vocab_size=248320, capacity=8)
    for s in range(4):
        admission = RequestAdmission(
            generation=7, seed=800 + s, max_new_tokens=100, temperature=1.0, top_k=0, top_p=1.0,
        )
        standalone.admit(s, admission, [1, 2], consumed_tokens=2)
        standalone.pending_token[s] = 3
        standalone.generated_tokens[s] = 1
    standalone_acc = SpeculativeAcceptance(
        **{f: getattr(rank.acc, f).clone() for f in rank.acc.__dataclass_fields__}
    )
    standalone_acc.rng_increment.zero_()
    standalone_commit = PreparedSpeculativeStateCommit(
        standalone, standalone_acc, rank.inputs, rank.commit.slots, rank.commit.generations, rank.commit.live,
        None, None, None, token_limits=rank.limits,
    )
    assert not standalone_commit._pool_backed_state

    @torch.compile(fullgraph=True)
    def run_standalone():
        return standalone_commit().emitted_count

    standalone_emitted = run_standalone()
    torch.cuda.synchronize()
    assert standalone_emitted.cpu().tolist() == [8] * 4
    assert standalone.consumed_tokens[:4].cpu().tolist() == [10] * 4


@torch.no_grad()
def test_fused_speculative_commit_dynamic_inputs_no_survival_and_fallback():
    from dataclasses import replace

    # 1. functional(dynamic_inputs=True) passing runtime slots, generations, live_rows, and token_limits.
    st_c, sl_c, gn_c, lv_c, inp_c, acc_c, lim_c, rng_c, comp_c, fr_c, sq_c, tc, vw = _make_case(
        batch=4, capacity=8, width=8, with_history=True, with_rng=True, with_records=True, with_limits=True, seed=91,
    )
    st_g = DeviceRequestState(**{f: (None if getattr(st_c, f) is None else getattr(st_c, f).cuda().clone()) for f in st_c.__dataclass_fields__})
    st_g.ple_history = st_c.ple_history.cuda().clone()
    acc_g = SpeculativeAcceptance(**{f: getattr(acc_c, f).cuda().clone() for f in acc_c.__dataclass_fields__})
    rng_g = SpeculativeRngState(rng_c.generation.cuda().clone(), rng_c.target_offset.cuda().clone())
    comp_g = CompletionOutputs.allocate((2, st_c.capacity, VECTOR_TOKENS_FIELD + tc), device="cuda")
    comp_g.records.copy_(comp_c.records.cuda())
    comp_g.speculative_survival.copy_(comp_c.speculative_survival.cuda())

    c_cpu = PreparedSpeculativeStateCommit(
        st_c, acc_c, inp_c, sl_c, gn_c, lv_c, comp_c, fr_c, sq_c,
        logprobs=_NoLogprobs(), rng=rng_c, token_limits=lim_c, verification_width=vw,
    ).functional(dynamic_inputs=True)
    c_gpu = PreparedSpeculativeStateCommit(
        st_g, acc_g, inp_c.cuda(), sl_c.cuda(), gn_c.cuda(), lv_c.cuda(),
        comp_g, fr_c.cuda(), sq_c.cuda(),
        logprobs=_NoLogprobs(), rng=rng_g, token_limits=lim_c.cuda(), verification_width=vw,
    ).functional(dynamic_inputs=True)
    assert c_gpu.slots is None and c_gpu.generations is None and c_gpu.live is None and c_gpu.token_limits is None

    # Supply distinct runtime metadata (different slot permutation and live count) to both CPU and GPU.
    dyn_slots = torch.tensor([7, 5, 3, 1], dtype=torch.int32)
    dyn_gens = torch.tensor([st_c.generation[int(s)] for s in dyn_slots], dtype=torch.int64)
    dyn_live = torch.tensor([3], dtype=torch.int32)
    dyn_limits = torch.tensor([8, 4, 6, 2], dtype=torch.int32)
    dyn_inputs = inp_c.clone()
    for r, sl in enumerate(dyn_slots.tolist()):
        dyn_inputs[r, 0] = st_c.pending_token[sl]
    o_cpu = c_cpu(
        acceptance=acc_c, inputs=dyn_inputs, slots=dyn_slots,
        generations=dyn_gens, live_rows=dyn_live, token_limits=dyn_limits,
    )
    o_gpu = c_gpu(
        acceptance=acc_g, inputs=dyn_inputs.cuda(), slots=dyn_slots.cuda(),
        generations=dyn_gens.cuda(), live_rows=dyn_live.cuda(), token_limits=dyn_limits.cuda(),
    )
    torch.cuda.synchronize()
    for name in c_cpu._output_names:
        assert torch.equal(getattr(o_cpu, name), getattr(o_gpu, name).cpu()), name
    assert torch.equal(st_c.consumed_tokens, st_g.consumed_tokens.cpu())
    assert torch.equal(st_c.ple_history, st_g.ple_history.cpu())
    assert torch.equal(comp_c.records, comp_g.records.cpu())
    assert torch.equal(comp_c.speculative_survival, comp_g.speculative_survival.cpu())

    # 2. HAS_RECORDS=True with HAS_SURVIVAL=False (completion.speculative_survival is None) at width=8 and width=1.
    for width, tc_w in ((8, 8), (1, 1)):
        st_c2, sl_c2, gn_c2, lv_c2, inp_c2, acc_c2, lim_c2, rng_c2, comp_c2, fr_c2, sq_c2, _, vw2 = _make_case(
            batch=4, capacity=8, width=width, token_capacity=tc_w,
            with_history=True, with_rng=True, with_records=True, with_limits=False, seed=97 + width,
        )
        comp_c2 = replace(comp_c2, speculative_survival=None)
        st_g2 = DeviceRequestState(**{f: (None if getattr(st_c2, f) is None else getattr(st_c2, f).cuda().clone()) for f in st_c2.__dataclass_fields__})
        st_g2.ple_history = st_c2.ple_history.cuda().clone()
        acc_g2 = SpeculativeAcceptance(**{f: getattr(acc_c2, f).cuda().clone() for f in acc_c2.__dataclass_fields__})
        rng_g2 = SpeculativeRngState(rng_c2.generation.cuda().clone(), rng_c2.target_offset.cuda().clone())
        comp_g2 = replace(
            CompletionOutputs.allocate((2, st_c2.capacity, VECTOR_TOKENS_FIELD + tc_w), device="cuda"),
            speculative_survival=None,
        )
        comp_g2.records.copy_(comp_c2.records.cuda())
        c_cpu2 = PreparedSpeculativeStateCommit(
            st_c2, acc_c2, inp_c2, sl_c2, gn_c2, lv_c2, comp_c2, fr_c2, sq_c2,
            logprobs=_NoLogprobs(), rng=rng_c2, verification_width=vw2,
        )
        c_gpu2 = PreparedSpeculativeStateCommit(
            st_g2, acc_g2, inp_c2.cuda(), sl_c2.cuda(), gn_c2.cuda(), lv_c2.cuda(),
            comp_g2, fr_c2.cuda(), sq_c2.cuda(),
            logprobs=_NoLogprobs(), rng=rng_g2, verification_width=vw2,
        )
        assert c_gpu2.records is not None and c_gpu2.survival is None
        assert c_gpu2._can_fuse_triton(st_g2, inp_c2.cuda(), c_gpu2)
        o_cpu2 = c_cpu2()
        o_gpu2 = c_gpu2()
        torch.cuda.synchronize()
        for name in c_cpu2._output_names:
            assert torch.equal(getattr(o_cpu2, name), getattr(o_gpu2, name).cpu()), name
        assert torch.equal(comp_c2.records, comp_g2.records.cpu())
        assert torch.equal(st_c2.ple_history, st_g2.ple_history.cpu())
        muts = traced_mutated_tensors(lambda: c_gpu2().emitted_count)
        assert len(muts) == 1 and "Records" in muts[0] and "Survival" not in muts[0]

    # 3. CUDA PyTorch fallback when _can_fuse_triton returns False (batch=64, width=32 -> 64 * 32 > 1024).
    st_f, sl_f, gn_f, lv_f, inp_f, acc_f, lim_f, rng_f, comp_f, fr_f, sq_f, tc_f, vw_f = _make_case(
        batch=64, capacity=64, width=32, token_capacity=32,
        with_history=True, with_rng=True, with_records=True, with_limits=True, seed=103,
    )
    st_fg = DeviceRequestState(**{f: (None if getattr(st_f, f) is None else getattr(st_f, f).cuda().clone()) for f in st_f.__dataclass_fields__})
    st_fg.ple_history = st_f.ple_history.cuda().clone()
    acc_fg = SpeculativeAcceptance(**{f: getattr(acc_f, f).cuda().clone() for f in acc_f.__dataclass_fields__})
    rng_fg = SpeculativeRngState(rng_f.generation.cuda().clone(), rng_f.target_offset.cuda().clone())
    comp_fg = CompletionOutputs.allocate((2, st_f.capacity, VECTOR_TOKENS_FIELD + tc_f), device="cuda")
    comp_fg.records.copy_(comp_f.records.cuda())
    comp_fg.speculative_survival.copy_(comp_f.speculative_survival.cuda())
    c_fcpu = PreparedSpeculativeStateCommit(
        st_f, acc_f, inp_f, sl_f, gn_f, lv_f, comp_f, fr_f, sq_f,
        logprobs=_NoLogprobs(), rng=rng_f, token_limits=lim_f, verification_width=vw_f,
    )
    c_fgpu = PreparedSpeculativeStateCommit(
        st_fg, acc_fg, inp_f.cuda(), sl_f.cuda(), gn_f.cuda(), lv_f.cuda(),
        comp_fg, fr_f.cuda(), sq_f.cuda(),
        logprobs=_NoLogprobs(), rng=rng_fg, token_limits=lim_f.cuda(), verification_width=vw_f,
    )
    assert not c_fgpu._can_fuse_triton(st_fg, inp_f.cuda(), c_fgpu)
    o_fcpu = c_fcpu()
    o_fgpu = c_fgpu()
    torch.cuda.synchronize()
    for name in c_fcpu._output_names:
        assert torch.equal(getattr(o_fcpu, name), getattr(o_fgpu, name).cpu()), name
    assert torch.equal(st_f.consumed_tokens, st_fg.consumed_tokens.cpu())
    assert torch.equal(st_f.ple_history, st_fg.ple_history.cpu())
    assert torch.equal(comp_f.records, comp_fg.records.cpu())


@torch.no_grad()
def test_compact_logprobs_gather_compile_forward_and_cuda_graph_replay():
    """Verify compact_logits=True -> _requested_logit_row_gather -> real PreparedLogprobs under compile_forward & CUDAGraph."""
    batch, width, tokens, vocab, capacity = 2, 4, 5, 256, 4
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(4216)

    def _make_setup(*, compact: bool, logits_buf: torch.Tensor):
        st = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=capacity)
        for s in range(capacity):
            admission = RequestAdmission(
                generation=11, seed=900 + s, max_new_tokens=64,
                temperature=1.0, top_k=0, top_p=1.0,
            )
            st.admit(s, admission, [1, 2], consumed_tokens=2)
            st.pending_token[s] = 5 + s
            st.generated_tokens[s] = 1
        slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
        gens = torch.tensor([11, 11], dtype=torch.int64, device=device)
        live = torch.tensor([2], dtype=torch.int32, device=device)
        inputs = torch.tensor(
            [[5, 10, 11, 12], [6, 20, 21, 22]], dtype=torch.int64, device=device
        )
        acc = SpeculativeAcceptance.allocate(batch, width, device)
        acc.token_ids.copy_(
            torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int64, device=device)
        )
        acc.proposed_count.copy_(torch.tensor([3, 4], dtype=torch.int32, device=device))
        acc.accepted_drafts.copy_(torch.tensor([2, 3], dtype=torch.int32, device=device))
        acc.offered_drafts.fill_(width - 1)
        acc.valid.fill_(True)
        acc.rng_increment.fill_(4)
        acc.survival.fill_(0.5)
        limits = torch.tensor([3, 4], dtype=torch.int32, device=device)
        rng = SpeculativeRngState.allocate(device, capacity=capacity)
        rng.generation.fill_(11)
        comp = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + width), device=device)
        frame = torch.tensor([0], dtype=torch.int32, device=device)
        seq = torch.tensor([1], dtype=torch.int64, device=device)
        commit = PreparedSpeculativeStateCommit(
            st, acc, inputs, slots, gens, live, comp, frame, seq,
            logits=logits_buf, rng=rng, token_limits=limits,
            compact_logits=compact, verification_width=width,
        )
        commit.prepare()
        commit.functional()
        saved_state = {f: (None if getattr(st, f) is None else getattr(st, f).clone()) for f in st.__dataclass_fields__}
        saved_rng = (rng.generation.clone(), rng.target_offset.clone())

        def restore(*, sentinel: int = -999):
            for f, v in saved_state.items():
                if v is not None:
                    getattr(st, f).copy_(v)
            rng.generation.copy_(saved_rng[0])
            rng.target_offset.copy_(saved_rng[1])
            comp.records.zero_()
            comp.logprobs.fill_(sentinel)
            if comp.speculative_survival is not None:
                comp.speculative_survival.fill_(-1.0)

        return SimpleNamespace(
            state=st, acc=acc, inputs=inputs, slots=slots, gens=gens, live=live,
            limits=limits, rng=rng, comp=comp, frame=frame, seq=seq,
            commit=commit, restore=restore,
        )

    base_compact = (torch.randn((tokens, vocab), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    sample_indices = torch.tensor([0, 1, 1, 1, 2, 3, 4, 4], dtype=torch.int64, device=device)
    compact_buf = base_compact.clone()
    dense_buf = base_compact[sample_indices].view(batch, width, vocab).contiguous()

    compact_ctx = _make_setup(compact=True, logits_buf=compact_buf)
    dense_ctx = _make_setup(compact=False, logits_buf=dense_buf)

    # Dense reference logprobs for both slots with finite logits.
    dense_ctx.restore(sentinel=-999)
    dense_ctx.comp.requested.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device))
    dense_ctx.commit(dense_buf, acceptance=dense_ctx.acc, inputs=dense_ctx.inputs, token_limits=dense_ctx.limits)
    torch.cuda.synchronize()
    expected_lp_slot0 = dense_ctx.comp.logprobs[0, 0].clone()
    expected_lp_slot1 = dense_ctx.comp.logprobs[0, 1].clone()
    assert (expected_lp_slot0[:3, 0] == torch.tensor([10, 11, 12], dtype=torch.int32, device=device)).all()
    assert (expected_lp_slot1[:4, 0] == torch.tensor([20, 21, 22, 23], dtype=torch.int32, device=device)).all()

    compiled = compile_forward(
        lambda: compact_ctx.commit(
            compact_buf,
            acceptance=compact_ctx.acc,
            inputs=compact_ctx.inputs,
            token_limits=compact_ctx.limits,
            sample_indices=sample_indices,
        ).emitted_count
    )

    # Warmup compile_forward eagerly on CUDA before capturing the graph.
    compact_ctx.restore(sentinel=-999)
    compact_ctx.comp.requested.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device))
    emitted_warm = compiled()
    torch.cuda.synchronize()
    assert emitted_warm.cpu().tolist() == [3, 4]
    assert torch.equal(compact_ctx.comp.logprobs[0, 0], expected_lp_slot0)
    assert torch.equal(compact_ctx.comp.logprobs[0, 1], expected_lp_slot1)

    # Poison allocator memory with NaNs before graph capture so unrequested rows in
    # the capture pool's torch.empty((batch, width, vocab)) start NaN-contaminated.
    poison = torch.full((batch, width, vocab), float("nan"), dtype=torch.bfloat16, device=device)
    del poison

    # Capture ONE CUDA graph and replay while toggling completion.requested across 0 and 1
    # with NaN-poisoned unrequested compact logit rows.
    compact_ctx.restore(sentinel=-999)
    compact_ctx.comp.requested.copy_(torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device))
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        emitted_g = compiled()
    torch.cuda.synchronize()

    # Case 1: requested=[0, 0] with all compact logits NaN -> logprobs untouched, commit succeeds.
    compact_buf.fill_(float("nan"))
    compact_ctx.restore(sentinel=-999)
    compact_ctx.comp.requested.copy_(torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()
    assert emitted_g.cpu().tolist() == [3, 4]
    assert (compact_ctx.comp.logprobs[0, :2] == -999).all()

    # Case 2: requested=[1, 0] with slot 1's source rows (2, 3, 4) NaN-poisoned.
    compact_buf.copy_(base_compact)
    compact_buf[2:].fill_(float("nan"))
    compact_ctx.restore(sentinel=-999)
    compact_ctx.comp.requested.copy_(torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(compact_ctx.comp.logprobs[0, 0], expected_lp_slot0)
    assert (compact_ctx.comp.logprobs[0, 1] == -999).all()

    # Case 3: requested=[0, 1] with slot 0's source rows (0, 1) NaN-poisoned.
    compact_buf.copy_(base_compact)
    compact_buf[:2].fill_(float("nan"))
    compact_ctx.restore(sentinel=-999)
    compact_ctx.comp.requested.copy_(torch.tensor([0, 1, 0, 0], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()
    assert (compact_ctx.comp.logprobs[0, 0] == -999).all()
    assert torch.equal(compact_ctx.comp.logprobs[0, 1], expected_lp_slot1)

    # Case 4: requested=[1, 1] with finite logits -> both slots match dense reference bit-exactly,
    # and steady-state CUDA graph replay allocates zero additional device memory.
    compact_buf.copy_(base_compact)
    compact_ctx.restore(sentinel=-999)
    compact_ctx.comp.requested.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device))
    alloc_before = torch.cuda.memory_allocated()
    for _ in range(3):
        compact_ctx.restore(sentinel=-999)
        graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == alloc_before
    assert torch.equal(compact_ctx.comp.logprobs[0, 0], expected_lp_slot0)
    assert torch.equal(compact_ctx.comp.logprobs[0, 1], expected_lp_slot1)
