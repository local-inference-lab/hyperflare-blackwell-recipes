# SPDX-License-Identifier: Apache-2.0

"""Exercise Tether reads and accepted-prefix writes against explicit tensor references."""

import os
from dataclasses import replace

import pytest
import torch

from ignition.components.state import gather_rows
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
from hyperflare_recipes.components.tether import (
    PreparedTetherContext,
    _tether_indexed_gdn_readout_kernel,
    _tether_q_norm_partial_rope_kernel,
    _tether_paged_kv_cross_attn_split_kernel,
    _tether_paged_kv_merge_kernel,
)
from hyperflare_recipes.recipes.qwen38.tether import (
    _tether_ple_publish_inactive_op,
    _tether_ple_publish_op,
)

pytestmark = pytest.mark.skipif(
    os.getenv("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the CUDA test suite",
)


def _grown_pool():
    # Retain only two preparation rows while backing six rows for replay.
    from .test_qwen4_tether import config

    pool = HybridStatePool.allocate(6, "cuda", speculative_tokens=7, geometry=QWEN4_35B_GEOMETRY,
                                    draft_config=config())
    gdn = {i: replace(state, convolution=state.convolution[:2], recurrent=state.recurrent[:2])
           for i, state in pool.gdn.items()}
    return replace(pool, backing=pool.backing[:2], gdn=gdn, backed_slots=2, reserved_backing=pool.backing)


def test_tether_acceptance_and_width_one():
    pool = _grown_pool()
    dest = pool.reserved_region("target_residual").fill_(-7)
    save = PreparedTetherContext(pool)
    graphs = []
    for width in (8, 1, 4):
        length = torch.tensor([width, 0, 1], dtype=torch.int32, device="cuda")
        rows = torch.tensor([4, 2, 1], device="cuda")
        meta = Metadata.pack(
            torch.tensor([13, 0, 21], device="cuda"), length, rows,
            torch.zeros((3, 2), dtype=torch.int32, device="cuda"),
            torch.arange(3 * width, device="cuda").view(3, width),
            torch.tensor([3], dtype=torch.int32, device="cuda"),
            token_capacity=3 * width, sample_count=3 * width,
        )
        count = torch.tensor([max(1, width - 2), 0, 1], dtype=torch.int32, device="cuda")
        residual = torch.randn(3 * width, 8192, device="cuda", dtype=torch.bfloat16)
        expected = dest.clone()
        expected[4] = residual[max(0, width - 3)]
        expected[1] = residual[width]
        save(residual, count, meta)
        gathered = torch.empty((3, 8192), device="cuda", dtype=torch.bfloat16)
        gather_rows(save.target_residual, rows, gathered)
        torch.testing.assert_close(gathered, expected[rows], rtol=0, atol=0)
        torch.testing.assert_close(dest, expected, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            save(residual, count, meta)
            gather_rows(save.target_residual, rows, gathered)
        graphs.append((graph, residual, count, meta, rows, gathered, expected))

    for graph, residual, count, meta, rows, gathered, expected in graphs * 2:
        dest.fill_(-7)
        gathered.fill_(float("nan"))
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        torch.testing.assert_close(gathered, expected[rows], rtol=0, atol=0)
        torch.testing.assert_close(dest, expected, rtol=0, atol=0)


@pytest.mark.parametrize("with_offset", [False, True])
def test_tether_queries_start_at_last_consumed_position(with_offset):
    # Unit inputs make the RMS normalization exact after the BF16 cast.
    device = "cuda"
    batch, slots, heads, kv_heads, dim, half = 4, 7, 8, 2, 256, 32
    raw = torch.ones((batch * slots, heads * dim), device=device, dtype=torch.bfloat16)
    norm = torch.zeros(dim, device=device, dtype=raw.dtype)
    freq = 10_000_000.0 ** (-torch.arange(half, device=device).float() / half)
    before = torch.tensor([0, 1, 65, 4097], device=device, dtype=torch.int64)
    offset = torch.tensor([0, 3, -2, 17], device=device, dtype=torch.int64)
    out = torch.empty((batch, kv_heads, slots * heads // kv_heads, dim), device=device, dtype=raw.dtype)
    _tether_q_norm_partial_rope_kernel[(batch * slots, heads)](
        raw, norm, freq, before, offset, out, 1e-6, slots, heads, kv_heads, dim, half, with_offset, num_warps=4
    )
    anchors = [0, 3, 62, 4113] if with_offset else [0, 0, 64, 4096]
    angles = (torch.tensor(anchors, device=device)[:, None] + torch.arange(slots, device=device))[:, :, None] * freq
    cos = angles.cos().bfloat16().float()
    sin = angles.sin().bfloat16().float()
    rotated = torch.cat((cos - sin, sin + cos), dim=-1).bfloat16()
    result = out.view(batch, heads, slots, dim)
    torch.testing.assert_close(result[..., :2 * half], rotated[:, None].expand(-1, heads, -1, -1), rtol=0, atol=0)
    assert (result[..., 2 * half:] == 1).all()


@pytest.mark.parametrize("splits", [1, 4, 8, 16])
def test_tether_fp8_paged_attention(splits):
    torch.manual_seed(77)
    batch, kv_heads, k, dim = 4, 2, 7, 256
    m = 4 * k
    q = torch.randn(batch, kv_heads, m, dim, device="cuda", dtype=torch.bfloat16)
    key, value = [torch.randn(18, 64, 2, dim, device="cuda").to(torch.float8_e4m3fn) for _ in range(2)]
    pages = torch.arange(18, device="cuda", dtype=torch.int32).expand(batch, -1).clone()
    pages[0, 0], pages[0, 2], pages[0, 8] = -1, 0, 18
    pages[1].fill_(-1)
    starts = torch.tensor([1101, 63, 1, 204], device="cuda")
    active = torch.tensor([True, True, True, False], device="cuda")
    partial = torch.empty(batch, kv_heads, splits, m, dim, device="cuda")
    lse = torch.empty(batch, kv_heads, splits, m, device="cuda")
    out = torch.empty(batch, k, 8, dim, dtype=torch.bfloat16, device="cuda")
    ks, vs = torch.tensor([0.5], device="cuda"), torch.tensor([1.25], device="cuda")
    _tether_paged_kv_cross_attn_split_kernel[(batch, kv_heads, splits)](
        q, key, value, pages, starts, active, ks, vs, partial, lse, out,
        *key.stride()[:3], *value.stride()[:3], 18, 18, 18,
        dim ** -0.5, k, 8, 2, m, 32, 128, 64, 1024, 16, 32, splits,
        num_warps=4, num_stages=2,
    )
    if splits > 1:
        _tether_paged_kv_merge_kernel[(batch * m, kv_heads)](partial, lse, active, out, k, 8, 2, m, dim, splits)
    assert not out[1].count_nonzero()
    assert not out[3].count_nonzero()
    for b in (0, 2):
        pos = torch.arange(int(starts[b]), device="cuda")
        block = pages[b, pos // 64]
        valid = ((pos < 16) | (pos >= starts[b] - 1008)) & (block >= 0) & (block < 18)
        index = block[valid].long(), pos[valid] % 64
        key_rows, value_rows = (t.float()[index].transpose(0, 1) for t in (key, value))
        scores = (q[b].float() @ key_rows.transpose(-1, -2)) * (0.5 / 16)
        expected = scores.bfloat16().float().softmax(-1) @ value_rows * 1.25
        expected = expected.view(8, k, dim).transpose(0, 1)
        torch.testing.assert_close(out[b].float(), expected, rtol=.015, atol=.003)


def test_tether_gdn_indexed_readout():
    torch.manual_seed(1234)
    pool = _grown_pool()
    recurrent = pool.reserved_region("gdn.10.recurrent")
    recurrent.normal_()
    assert recurrent.shape[0] > pool.gdn[10].recurrent.shape[0]
    rows = torch.tensor([3, 1, 0, 4], device="cuda")
    active = torch.tensor([True, True, True, False], device="cuda")
    q = torch.randn(4, 7, 16, 128, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(4, 7, 32, 128, device="cuda", dtype=torch.bfloat16)
    _tether_indexed_gdn_readout_kernel[(4, 32, 4)](
        q, recurrent, rows, active, out, *recurrent.stride()[:3], recurrent.shape[0],
        128 ** -0.5, 7, 16, 32, 128, 128, 32, num_warps=4,
    )
    normed = q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6) * 128 ** -0.5
    expected = torch.einsum("bhvd,bkhd->bkhv", recurrent[rows].bfloat16(),
                            normed.repeat_interleave(2, dim=2).bfloat16())
    expected[2:] = 0
    torch.testing.assert_close(out, expected, rtol=.01, atol=.001)


@pytest.mark.parametrize("tokens", [3, 4, 11, 24])
@pytest.mark.parametrize("multiplier", [23703573157769, 2**62 + 1])
def test_tether_ple_history_and_inactive_rows(tokens, multiplier):
    eos = 248044
    history = torch.tensor([[2, 3], [5, eos], [7, 9]], device="cuda")
    bonus = torch.tensor([11, 12, 13], device="cuda")
    active = torch.tensor([True, True, False], device="cuda")
    mult = torch.tensor([multiplier, 20109073645365, 8052911324071], device="cuda")
    primes = torch.arange(10007, 10039, 2, device="cuda")
    offsets = primes.cumsum(0) - primes
    hashes = torch.zeros(64, 16, dtype=torch.int64, device="cuda")
    mailbox = torch.zeros(1025, dtype=torch.int64, device="cuda")
    sequence = torch.tensor([97], device="cuda")
    _tether_ple_publish_op(bonus, history, active, mult, primes, offsets, hashes[:3], mailbox, sequence, tokens, eos)
    p1 = history[:, 1]
    p2 = torch.where(p1 == eos, eos, history[:, 0])
    mix = (bonus * mult[0]) ^ (p1 * mult[1])
    ids = torch.stack((mix, mix ^ (p2 * mult[2])), dim=1).repeat_interleave(8, dim=1) % primes + offsets
    assert torch.equal(hashes[:2], ids[:2])
    assert (hashes[2] == -1).all() and (hashes[3:] == 0).all()
    assert torch.equal(mailbox[:48], hashes[:3].flatten()) and mailbox[-1] == 97
    assert (mailbox[48:tokens * 16] == -1).all() and (mailbox[tokens * 16:-1] == 0).all()
    _tether_ple_publish_inactive_op(mailbox, sequence + 1, 1)
    assert (mailbox[:16] == -1).all() and mailbox[-1] == 98
    assert torch.equal(mailbox[16:32], ids[1])
    _tether_ple_publish_inactive_op(mailbox, sequence + 2, 64)
    assert (mailbox[:-1] == -1).all() and mailbox[-1] == 99
    with pytest.raises(ValueError, match="capacity"):
        _tether_ple_publish_op(bonus, history, active, mult, primes, offsets, hashes[:3], mailbox, sequence, 65, eos)
    with pytest.raises(ValueError, match="mailbox"):
        _tether_ple_publish_inactive_op(mailbox, sequence, 65)


def test_tether_native_dense_activations_with_uncalibrated_projection():
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.components.tether import _tether_projection
    from hyperflare_recipes.components.vocabulary import nvfp4_draft_projection

    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn((7, 2048), device=device, dtype=torch.bfloat16)
    weight = nvfp4_draft_projection(torch.eye(2048, device=device, dtype=x.dtype))
    assert weight.activation_global_scale is None
    with PreparationSession(device=device, autotune=False) as session:
        session.native_dense_activations = True
        workspace = ScratchArena(device)
        projection = _tether_projection(x, weight, torch.empty_like(x), session=session,
                                        name="tether.tok_in_proj", workspace=workspace)
        workspace.finalize()
        torch.testing.assert_close(projection(x), x, rtol=0, atol=0)


def test_tether_ple_staging_matches_loaded_target():
    from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
    from hyperflare_recipes.recipes.qwen38.ple import PLETable
    from hyperflare_recipes.recipes.qwen38.tether import TetherPLEChannel

    snapshot = os.environ.get("FLARE_QWEN4_SNAPSHOT")
    if not snapshot:
        pytest.skip("set FLARE_QWEN4_SNAPSHOT to a Qwen4-35B-A3B checkpoint")
    manifest = inspect_qwen38_checkpoint(snapshot)
    tokens = 4096
    target_table = PLETable.load(manifest, torch.device("cuda", 0), tokens=tokens)
    try:
        channel = TetherPLEChannel.allocate(target_table, max_tokens=tokens, max_batch=2)
        try:
            # A restore zeros all host requests. Replay the same captured
            # graph after a larger prefill and a change of live request.
            host = channel.mailbox.host_view
            device = channel.mailbox.device_view
            g = target_table.geometry
            bonus = torch.tensor([11, 12], device="cuda")
            history = torch.tensor([[2, 3], [5, 6]], device="cuda")
            active = torch.tensor([True, False], device="cuda")
            sequence = torch.tensor([97], device="cuda")
            args = (bonus, history, active, g.multipliers, g.prime_sizes, g.table_offsets,
                    channel.hashes[:2], device, sequence, 7, target_table.layout.caps.eos_token_id)
            _tether_ple_publish_op(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _tether_ple_publish_op(*args)
            torch.cuda.synchronize()
            host.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert host[-1] == 97 and (host[:16] >= 0).all()
            assert (host[16:112] == -1).all() and (host[112:-1] == 0).all()
            _tether_ple_publish_inactive_op(device, sequence + 1, tokens)
            active.logical_not_()
            sequence.add_(2)
            graph.replay()
            torch.cuda.synchronize()
            assert host[-1] == 99 and (host[:16] == -1).all()
            assert (host[16:32] >= 0).all() and (host[32:-1] == -1).all()
            assert channel.weights.shape == target_table.weights.shape
            assert channel.weights.data_ptr() != target_table.weights.data_ptr()
            assert channel.hashes.shape == target_table.hashes.shape
            assert channel.hashes.data_ptr() != target_table.hashes.data_ptr()
            fp8 = target_table.scales is None
            if not fp8:
                assert channel.scales.shape == target_table.scales.shape
                assert channel.scales.data_ptr() != target_table.scales.data_ptr()
            assert channel.staging_bytes == QWEN4_35B_GEOMETRY.ple_staging_bytes(tokens, fp8=fp8)
        finally:
            torch.cuda.synchronize()
            channel.close()
    finally:
        target_table.close()
