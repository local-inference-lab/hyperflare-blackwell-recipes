# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Complete native continuation rows and reference cache aliases."""

import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41.reference_checkpoint import ReferenceCheckpoint
from hyperflare_recipes.recipes.deepseek41.reference_cache import ReferenceCacheLayout, ReferenceCacheStorage


@pytest.fixture(scope="module")
def reference_config():
    pytest.importorskip("deepinfer")
    path = os.environ.get("FLARE_DEEPSEEK41_CSF_SNAPSHOT")
    if not path:
        pytest.skip("requires the DeepSeek V4.1 CSF checkpoint")
    return ReferenceCheckpoint(Path(path)).model_config().gpt


@pytest.mark.parametrize("width", [1, 6, 8])
def test_complete_reference_continuation(reference_config, width):
    geometry = ReferenceCacheLayout.from_config(reference_config, verification_width=width)
    pool = ReferenceCacheStorage.allocate(geometry, 3, 2, "cpu")
    views = pool.cache_views()
    assert len(views) == 43
    assert geometry.window_tokens == 128 + width - 1
    assert len(pool.pages) == 8
    for layer in (2, 8, 14):
        assert views[layer].ca_state.shape == (3, width + 1, 2, 512)
        assert views[layer].ica_state is None
        assert views[layer].ca_cache.shape == (2, 64, 1, 288)
        assert views[layer].ica_cache.shape == (2, 64, 1, 68)
    assert views[20].ca_cache.shape == (2, 128, 1, 288)
    assert views[20].ca_state is None
    for owner, last in ((2, 7), (8, 13), (14, 19), (20, 39)):
        for layer in range(owner + 1, last + 1):
            assert views[layer].ca_cache is views[owner].ca_cache
            assert views[layer].ica_cache is views[owner].ica_cache
            assert views[layer].ca_state is None
    for layer in (0, 1, 40, 41, 42):
        assert views[layer].ca_cache is None and views[layer].ica_cache is None
    for index, region in enumerate(pool.layout.regions):
        pool.region(region.name)[1].fill_(index + 1)
    expected = pool.backing[1].clone()
    pool.backing[2].copy_(pool.backing[1])
    pool.backing[1].zero_()
    pool.backing[1].copy_(pool.backing[2])
    assert torch.equal(pool.backing[1], expected)
    assert not pool.backing[0].count_nonzero()
    for layer, view in enumerate(views):
        assert view.swa_cache.shape == (3, 128 + width - 1, 1, 528)
        assert view.swa_cache.data_ptr() == pool.region(f"layer{layer}.window").data_ptr()
        assert view.swa_cache.stride(0) % 528 == 0
        assert view.swa_cache.stride(0) == pool.layout.row_bytes
        if view.ca_state is not None:
            assert view.ca_state.data_ptr() == pool.region(f"layer{layer}.latent_history").data_ptr()
            assert view.ca_state.stride(0) * 4 == pool.layout.row_bytes
    for name, page in pool.partial_pages():
        assert pool.region(name).shape[1:] == page.shape[1:]
    pool.clear_for_preparation()
    assert not pool.backing.count_nonzero()
    assert all(not page.count_nonzero() for page in pool.pages.values())


@pytest.mark.parametrize("width,page", [(0, 128), (True, 128), (8, 127)])
def test_reference_cache_rejects_invalid_capacities(reference_config, width, page):
    with pytest.raises(ValueError):
        ReferenceCacheLayout.from_config(reference_config, verification_width=width, page_tokens=page)


def _compile_sm120_ptx(fn, sig, constexprs, attrs, *, num_warps=4):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    src = ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs)
    compiled = triton.compile(
        src,
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": num_warps, "num_stages": 3},
    )
    return compiled.asm["ptx"]


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1",
    reason="PTX compilation checks require native Triton compiler (TRITON_INTERPRET != 1)",
)
def test_reference_cache_snapshot_kernels_sm120_ptx_evict_first():
    import re

    from hyperflare_recipes.recipes.deepseek41.reference_cache import (
        _gather_pages_4,
        _restore_ring_slots,
        _scatter_pages_4,
        _snapshot_ring_slots,
    )

    ring_sig_snap = {
        "Backing": "*i64",
        "StateRows": "*i64",
        "Starts": "*i64",
        "Lengths": "*i32",
        "RingBases": "*i32",
        "RingLens": "*i32",
        "RingWords": "*i32",
        "SnapOffsets": "*i32",
        "Output": "*i64",
    }
    ring_cs = {"BACKING_STRIDE": 4096, "SNAP_STRIDE_B": 2048, "SNAP_STRIDE_K": 256, "BLOCK": 128}
    ring_attrs = {(0,): [["tt.divisibility", 16]], (8,): [["tt.divisibility", 16]]}
    snap_ptx = _compile_sm120_ptx(_snapshot_ring_slots, ring_sig_snap, ring_cs, ring_attrs)
    assert sum("evict_first" in op for op in re.findall(r"\bld\.global[^\s;]*", snap_ptx)) >= 1
    assert sum("evict_first" in op for op in re.findall(r"\bst\.global[^\s;]*", snap_ptx)) >= 1

    ring_sig_rest = {
        "Backing": "*i64",
        "StateRows": "*i64",
        "Starts": "*i64",
        "Lengths": "*i32",
        "Counts": "*i32",
        "RingBases": "*i32",
        "RingLens": "*i32",
        "RingWords": "*i32",
        "SnapOffsets": "*i32",
        "Snapshot": "*i64",
    }
    rest_attrs = {(0,): [["tt.divisibility", 16]], (9,): [["tt.divisibility", 16]]}
    rest_ptx = _compile_sm120_ptx(_restore_ring_slots, ring_sig_rest, ring_cs, rest_attrs)
    # Restore streams dead Snapshot loads (.evict_first) while keeping live Backing stores write-back.
    assert sum("evict_first" in op for op in re.findall(r"\bld\.global[^\s;]*", rest_ptx)) >= 1
    assert sum("evict_first" in op for op in re.findall(r"\bst\.global[^\s;]*", rest_ptx)) == 0

    g4_sig = {
        "V0": "*u8", "R0": "*i64", "O0": "*u8",
        "V1": "*u8", "R1": "*i64", "O1": "*u8",
        "V2": "*u8", "R2": "*i64", "O2": "*u8",
        "V3": "*u8", "R3": "*i64", "O3": "*u8",
    }
    g4_attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 2, 3, 5, 6, 8, 9, 11)}
    g4_cs = {"W0": 288, "W1": 288, "W2": 68, "W3": 68, "BLOCK": 512}
    g4_ptx = _compile_sm120_ptx(_gather_pages_4, g4_sig, g4_cs, g4_attrs)
    assert sum("evict_first" in op for op in re.findall(r"\bld\.global[^\s;]*", g4_ptx)) >= 4
    assert sum("evict_first" in op for op in re.findall(r"\bst\.global[^\s;]*", g4_ptx)) >= 4

    s4_sig = {
        "S0": "*u8", "R0": "*i64", "V0": "*u8", "A0": "*i1",
        "S1": "*u8", "R1": "*i64", "V1": "*u8", "A1": "*i1",
        "S2": "*u8", "R2": "*i64", "V2": "*u8", "A2": "*i1",
        "S3": "*u8", "R3": "*i64", "V3": "*u8", "A3": "*i1",
    }
    s4_attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 2, 4, 6, 8, 10, 12, 14)}
    s4_cs = {
        "W0": 288, "N0": 1024, "W1": 288, "N1": 1024,
        "W2": 68, "N2": 1024, "W3": 68, "N3": 1024,
        "BLOCK": 512,
    }
    s4_ptx = _compile_sm120_ptx(_scatter_pages_4, s4_sig, s4_cs, s4_attrs)
    # Scatter streams dead Snapshot loads (.evict_first) while keeping live V0..V3 stores write-back.
    assert sum("evict_first" in op for op in re.findall(r"\bld\.global[^\s;]*", s4_ptx)) >= 4
    assert sum("evict_first" in op for op in re.findall(r"\bst\.global[^\s;]*", s4_ptx)) == 0


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
@torch.no_grad()
def test_reference_cache_snapshot_kernels_cuda_parity_graph_and_sass():
    import re
    import shutil
    import subprocess
    import tempfile

    from hyperflare_recipes.recipes.deepseek41.reference_cache import (
        _gather_pages_4,
        _restore_ring_slots,
        _scatter_pages_4,
        _snapshot_ring_slots,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    capture_stream = torch.cuda.Stream(device=device)
    tokens, n_rows = 128, 512
    widths = (288, 288, 68, 68)

    with torch.cuda.stream(capture_stream):
        vs = [torch.randint(0, 256, (n_rows, w), dtype=torch.uint8, device=device) for w in widths]
        rs = [torch.randperm(n_rows, device=device)[:tokens].to(torch.int64) for _ in range(4)]
        outs = [torch.empty((tokens, w), dtype=torch.uint8, device=device) for w in widths]
        act = [torch.arange(tokens, device=device) % 2 == 0 for _ in range(4)]

        g4_prog = _gather_pages_4[(tokens,)](
            vs[0], rs[0], outs[0], widths[0],
            vs[1], rs[1], outs[1], widths[1],
            vs[2], rs[2], outs[2], widths[2],
            vs[3], rs[3], outs[3], widths[3],
            512,
        )
        corrupted = [v.clone() for v in vs]
        for c, r in zip(corrupted, rs, strict=True):
            c[r] = 0x5A
        s4_prog = _scatter_pages_4[(tokens,)](
            outs[0], rs[0], corrupted[0], act[0], widths[0], n_rows,
            outs[1], rs[1], corrupted[1], act[1], widths[1], n_rows,
            outs[2], rs[2], corrupted[2], act[2], widths[2], n_rows,
            outs[3], rs[3], corrupted[3], act[3], widths[3], n_rows,
            512,
        )

        # Ring snapshot + restore parity (verifying accepted prefix stays untouched, rejected suffix restores).
        batch, max_slots, ring_len, slot_words = 4, 8, 16, 160
        backing = torch.randint(0, 10000, (batch + 1, ring_len * slot_words), dtype=torch.int64, device=device)
        backing_ref = backing.clone()
        state_rows = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
        starts = torch.tensor([2, 12, 0, 15], dtype=torch.int64, device=device)
        lengths = torch.tensor([6, 8, 4, 5], dtype=torch.int32, device=device)
        counts = torch.tensor([2, 5, 4, 0], dtype=torch.int32, device=device)
        ring_bases = torch.tensor([0], dtype=torch.int32, device=device)
        ring_lens = torch.tensor([ring_len], dtype=torch.int32, device=device)
        ring_words = torch.tensor([slot_words], dtype=torch.int32, device=device)
        snap_offsets = torch.tensor([0], dtype=torch.int32, device=device)
        snap = torch.zeros((batch, max_slots, slot_words), dtype=torch.int64, device=device)

        snap_prog = _snapshot_ring_slots[(batch, 1, max_slots)](
            backing, state_rows, starts, lengths,
            ring_bases, ring_lens, ring_words, snap_offsets,
            snap, backing.stride(0), snap.stride(0), snap.stride(1), 128,
        )
        backing.fill_(-1)
        rest_prog = _restore_ring_slots[(batch, 1, max_slots)](
            backing, state_rows, starts, lengths, counts,
            ring_bases, ring_lens, ring_words, snap_offsets,
            snap, backing.stride(0), snap.stride(0), snap.stride(1), 128,
        )
    capture_stream.synchronize()

    for v, r, o, c, a in zip(vs, rs, outs, corrupted, act, strict=True):
        assert torch.equal(o, v[r])
        assert torch.equal(c[r[a]], v[r[a]])
        assert torch.all(c[r[~a]] == 0x5A)

    for b in range(batch):
        row = int(state_rows[b].item())
        st = int(starts[b].item())
        ln = int(lengths[b].item())
        acc = int(counts[b].item())
        for k in range(ln):
            slot = (st + k) % ring_len
            lo, hi = slot * slot_words, (slot + 1) * slot_words
            if k < acc:
                assert torch.all(backing[row, lo:hi] == -1)
            else:
                assert torch.equal(backing[row, lo:hi], backing_ref[row, lo:hi])

    # Stream-synced CUDA graph replay check for gather + scatter.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        _gather_pages_4[(tokens,)](
            vs[0], rs[0], outs[0], widths[0],
            vs[1], rs[1], outs[1], widths[1],
            vs[2], rs[2], outs[2], widths[2],
            vs[3], rs[3], outs[3], widths[3],
            512,
        )
        _scatter_pages_4[(tokens,)](
            outs[0], rs[0], corrupted[0], act[0], widths[0], n_rows,
            outs[1], rs[1], corrupted[1], act[1], widths[1], n_rows,
            outs[2], rs[2], corrupted[2], act[2], widths[2], n_rows,
            outs[3], rs[3], corrupted[3], act[3], widths[3], n_rows,
            512,
        )
    with torch.cuda.stream(capture_stream):
        for o, c in zip(outs, corrupted, strict=True):
            o.zero_()
            c.fill_(0x33)
        graph.replay()
    capture_stream.synchronize()
    for v, r, o, c, a in zip(vs, rs, outs, corrupted, act, strict=True):
        assert torch.equal(o, v[r])
        assert torch.equal(c[r[a]], v[r[a]])
        assert torch.all(c[r[~a]] == 0x33)

    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if os.environ.get("TRITON_INTERPRET") == "1" or not Path(cuobjdump).exists():
        return
    for prog, min_ldg_ef, expect_stg_ef in (
        (g4_prog, 4, 4),
        (s4_prog, 4, 0),
        (snap_prog, 1, 1),
        (rest_prog, 1, 0),
    ):
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
            tf.write(prog.asm["cubin"])
            p = tf.name
        try:
            sass = subprocess.check_output([cuobjdump, "--dump-sass", p], text=True)
            res = subprocess.check_output([cuobjdump, "--dump-resource-usage", p], text=True)
        finally:
            Path(p).unlink(missing_ok=True)
        stk = int(re.search(r"STACK:(\d+)", res).group(1))
        ops = re.findall(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", sass)
        assert stk == 0
        assert sum(1 for o in ops if o.startswith("LDG") and ".EF" in o) >= min_ldg_ef
        stg_ef = sum(1 for o in ops if o.startswith("STG") and ".EF" in o)
        if expect_stg_ef == 0:
            assert stg_ef == 0
        else:
            assert stg_ef >= expect_stg_ef
