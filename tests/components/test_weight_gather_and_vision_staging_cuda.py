# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer 2 CUDA parity tests for _vision_inject_kernel, stage_copies, side_streams, and weight_gather Triton kernels."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.deepseek_vision import (
    PrefillVisionInputs,
    VisionState,
)
from hyperflare_recipes.components.vision_staging import stage_copies
from hyperflare_recipes.components.weight_gather import (
    _copy_unpack_qb_views,
    _copy_unpack_woa_views,
    _copy_unpack_wob_views,
    _extract_ds41_shard_views,
    _prepack_pair_u8,
    _weight_dma_unpack_qb,
    _weight_dma_unpack_wo_a,
    _weight_dma_unpack_wob,
    reconstruct_ds41_attention_asymmetric_packed,
    reconstruct_ds41_attention_from_rank_shards,
    reconstruct_ds41_attention_scratch_views,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA device",
)


def _make_vision_state(device: torch.device, *, hidden: int = 256, n_tokens: int = 6):
    gen = torch.Generator(device="cpu").manual_seed(123)
    token_ids = torch.tensor(
        [7, 101, 100, 102, 101, 103][:n_tokens], dtype=torch.int64, device=device
    )
    inputs = SimpleNamespace(
        token_ids=token_ids,
        row_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        row_generations=torch.tensor([1], dtype=torch.int64, device=device),
    )
    weights = {
        name: torch.randn((hidden,), dtype=torch.bfloat16, generator=gen).to(device)
        for name in ("image_start", "image_newline", "image_end")
    }
    prefill = PrefillVisionInputs.allocate(n_tokens, device)
    prefill.vision_token_indices.copy_(
        torch.tensor([-1, 2, -1, -1, 5, -1][:n_tokens], dtype=torch.int32)
    )
    prefill.vision_feature_slot.fill_(1)
    arena = torch.randn((2, 8, hidden), dtype=torch.bfloat16, generator=gen).to(device)
    state = VisionState(
        weights,
        inputs,
        prefill,
        SimpleNamespace(capacity=2),
        features=8,
        token_base=100,
        feature_type=1,
        image_slots=2,
        arena=arena,
        sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
    )
    return state, inputs


def _make_synthetic_ds41_shards(
    device: torch.device, *, world: int = 3, seed: int = 17
):
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights
    from b12x.quantization.mxfp8 import MXFP8Rows

    num_heads, head_dim, q_lora_rank = 5, 128, 128
    o_groups, o_lora_rank, hidden_size = 5, 128, 256
    config_text = {
        "num_attention_heads": num_heads,
        "head_dim": head_dim,
        "q_lora_rank": q_lora_rank,
        "o_groups": o_groups,
        "o_lora_rank": o_lora_rank,
        "hidden_size": hidden_size,
    }
    full_q_rows = num_heads * head_dim
    group_width = full_q_rows // o_groups
    full_o_cols = o_groups * o_lora_rank
    full_q_m_tiles = full_q_rows // 128
    q_k_tiles = q_lora_rank // 128
    wo_a_m_tiles = o_lora_rank // 128
    wo_a_k_tiles = group_width // 128
    wo_b_m_tiles = hidden_size // 128
    full_wo_b_k_tiles = full_o_cols // 128

    local_q_m_tiles = (full_q_m_tiles + world - 1) // world
    local_q_rows = local_q_m_tiles * 128
    local_groups = (o_groups + world - 1) // world
    local_o_cols = local_groups * o_lora_rank
    local_wo_b_k_tiles = local_o_cols // 128

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _rand_u8(shape):
        return torch.randint(1, 250, shape, dtype=torch.uint8, generator=gen).to(device)

    ref_qb_vals = _rand_u8((full_q_rows, q_lora_rank))
    ref_qb_sc = _rand_u8((1, full_q_m_tiles, q_k_tiles, 32, 4, 4))
    ref_woa_vals = _rand_u8((o_groups, o_lora_rank, group_width))
    ref_woa_sc = _rand_u8((o_groups, wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4))
    ref_wob_vals = _rand_u8((hidden_size, full_o_cols))
    ref_wob_sc = _rand_u8((1, wo_b_m_tiles, full_wo_b_k_tiles, 32, 4, 4))

    shards: list[dict[str, object]] = []
    for r in range(world):
        qb_v = torch.full(
            (local_q_rows, q_lora_rank), 0xCC, dtype=torch.uint8, device=device
        )
        r0 = r * local_q_rows
        r1 = min(r0 + local_q_rows, full_q_rows)
        if r1 > r0:
            qb_v[: r1 - r0].copy_(ref_qb_vals[r0:r1])

        qb_s = torch.full(
            (1, local_q_m_tiles, q_k_tiles, 32, 4, 4),
            0xCD,
            dtype=torch.uint8,
            device=device,
        )
        t0 = r * local_q_m_tiles
        t1 = min(t0 + local_q_m_tiles, full_q_m_tiles)
        if t1 > t0:
            qb_s[0, : t1 - t0].copy_(ref_qb_sc[0, t0:t1])

        woa_v = torch.full(
            (local_groups, o_lora_rank, group_width),
            0xCE,
            dtype=torch.uint8,
            device=device,
        )
        woa_s = torch.full(
            (local_groups, wo_a_m_tiles, wo_a_k_tiles, 32, 4, 4),
            0xCF,
            dtype=torch.uint8,
            device=device,
        )
        g0 = r * local_groups
        g1 = min(g0 + local_groups, o_groups)
        if g1 > g0:
            woa_v[: g1 - g0].copy_(ref_woa_vals[g0:g1])
            woa_s[: g1 - g0].copy_(ref_woa_sc[g0:g1])

        wob_v = torch.full(
            (hidden_size, local_o_cols), 0xD0, dtype=torch.uint8, device=device
        )
        c0 = r * local_o_cols
        c1 = min(c0 + local_o_cols, full_o_cols)
        if c1 > c0:
            wob_v[:, : c1 - c0].copy_(ref_wob_vals[:, c0:c1])

        wob_s = torch.full(
            (1, wo_b_m_tiles, local_wo_b_k_tiles, 32, 4, 4),
            0xD1,
            dtype=torch.uint8,
            device=device,
        )
        k0 = r * local_wo_b_k_tiles
        k1 = min(k0 + local_wo_b_k_tiles, full_wo_b_k_tiles)
        if k1 > k0:
            wob_s[0, :, : k1 - k0].copy_(ref_wob_sc[0, :, k0:k1])

        qb_w = MXFP8LinearWeight(
            weight=MXFP8Rows(
                values=qb_v.view(torch.float8_e4m3fn),
                scale_rows=None,
                scale_mma=qb_s.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            ),
            in_features=q_lora_rank,
            padded_in_features=q_lora_rank,
            out_features=local_q_rows,
        )
        wo_a = MXFP8Rows(
            values=woa_v.view(torch.float8_e4m3fn).permute(1, 2, 0),
            scale_rows=None,
            scale_mma=woa_s.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )
        wo_b = MXFP8Rows(
            values=wob_v.view(torch.float8_e4m3fn),
            scale_rows=None,
            scale_mma=wob_s.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0),
            values_tiled=None,
        )
        shards.append(
            {
                "q_b": qb_w,
                "output": WOProjectionMXFP8Weights(
                    wo_a=wo_a,
                    wo_b=wo_b,
                    groups=local_groups,
                    group_width=group_width,
                    rank=o_lora_rank,
                    hidden=hidden_size,
                    sfb_k_replicated=False,
                ),
            }
        )

    ref = {
        "qb_vals": ref_qb_vals.cpu(),
        "qb_sc": ref_qb_sc.permute(3, 4, 1, 5, 2, 0).cpu(),
        "woa_vals": ref_woa_vals.permute(1, 2, 0).cpu(),
        "woa_sc": ref_woa_sc.permute(3, 4, 1, 5, 2, 0).cpu(),
        "wob_vals": ref_wob_vals.cpu(),
        "wob_sc": ref_wob_sc.permute(3, 4, 1, 5, 2, 0).cpu(),
    }
    return shards, config_text, ref


def _assert_gathered_matches_cpu_ref(gathered, ref):
    assert torch.equal(
        gathered.q_b.weight.values.view(torch.uint8).cpu(), ref["qb_vals"]
    )
    assert torch.equal(
        gathered.q_b.weight.scale_mma.view(torch.uint8).cpu(), ref["qb_sc"]
    )
    assert torch.equal(
        gathered.output.wo_a.values.view(torch.uint8).cpu(), ref["woa_vals"]
    )
    assert torch.equal(
        gathered.output.wo_a.scale_mma.view(torch.uint8).cpu(), ref["woa_sc"]
    )
    assert torch.equal(
        gathered.output.wo_b.values.view(torch.uint8).cpu(), ref["wob_vals"]
    )
    assert torch.equal(
        gathered.output.wo_b.scale_mma.view(torch.uint8).cpu(), ref["wob_sc"]
    )


@pytest.mark.parametrize("shape", [(6, 256), (6, 1, 256), (6, 4, 256)])
@torch.no_grad()
def test_vision_inject_kernel_parity_vs_torch_fallback_cuda(shape):
    device = torch.device("cuda:0")
    state_gpu, inputs_gpu = _make_vision_state(device)
    state_cpu, inputs_cpu = _make_vision_state(torch.device("cpu"))

    base = torch.randn(
        shape, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(77)
    )
    emb_gpu = base.to(device).contiguous()
    emb_cpu = base.clone()

    state_gpu.inject(inputs_gpu, emb_gpu)
    state_cpu.inject(inputs_cpu, emb_cpu)
    torch.cuda.synchronize(device)
    assert torch.equal(emb_gpu.cpu(), emb_cpu)

    # Non-contiguous CUDA embedding exercises the CUDA Torch fallback and must match bitwise.
    padded = torch.empty(
        (*shape[:-1], shape[-1] + 8), dtype=torch.bfloat16, device=device
    )
    noncontig_gpu = padded[..., : shape[-1]]
    noncontig_gpu.copy_(base.to(device))
    assert not noncontig_gpu.is_contiguous()
    state_gpu.inject(inputs_gpu, noncontig_gpu)
    torch.cuda.synchronize(device)
    assert torch.equal(noncontig_gpu.cpu(), emb_cpu)


@pytest.mark.parametrize("streams", [None, 1, 4])
@torch.no_grad()
def test_vision_inject_rows_parity_and_oob_early_return_cuda(streams):
    device = torch.device("cuda:0")
    state_gpu, inputs_gpu = _make_vision_state(device)
    state_cpu, inputs_cpu = _make_vision_state(torch.device("cpu"))

    valid_rows = torch.tensor([4, 0, 2, 1], dtype=torch.int64)
    shape = (4, 256) if streams is None else (4, streams, 256)
    base = torch.randn(
        shape, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(91)
    )
    emb_gpu = base.to(device).contiguous()
    emb_cpu = base.clone()

    state_gpu.inject_rows(inputs_gpu, emb_gpu, valid_rows.to(device))
    state_cpu.inject_rows(inputs_cpu, emb_cpu, valid_rows)
    torch.cuda.synchronize(device)
    assert torch.equal(emb_gpu.cpu(), emb_cpu)

    # Out-of-bounds row_indices must early-return in _vision_inject_kernel, leaving OOB rows untouched.
    oob_rows = torch.tensor([-1, 1, 6, 99], dtype=torch.int64, device=device)
    emb_oob = base.to(device).contiguous()
    state_gpu.inject_rows(inputs_gpu, emb_oob, oob_rows)
    torch.cuda.synchronize(device)

    expected_row1 = state_cpu.arena[1, 2]
    if streams is not None:
        expected_row1 = expected_row1[None, :].expand(streams, -1)
    assert torch.equal(emb_oob[0].cpu(), base[0])
    assert torch.equal(emb_oob[1].cpu(), expected_row1)
    assert torch.equal(emb_oob[2].cpu(), base[2])
    assert torch.equal(emb_oob[3].cpu(), base[3])

    # Non-contiguous CUDA embedding exercises the Torch fallback and must match OOB behavior bitwise.
    padded = torch.empty(
        (*shape[:-1], shape[-1] + 8), dtype=torch.bfloat16, device=device
    )
    noncontig_oob = padded[..., : shape[-1]]
    noncontig_oob.copy_(base.to(device))
    assert not noncontig_oob.is_contiguous()
    state_gpu.inject_rows(inputs_gpu, noncontig_oob, oob_rows)
    torch.cuda.synchronize(device)
    assert torch.equal(noncontig_oob.cpu(), emb_oob.cpu())


@pytest.mark.parametrize("kernel_copy", [False, True])
@torch.no_grad()
def test_vision_staging_stage_copies_cuda(kernel_copy: bool):
    from ignition.preparation.storage_views import MappedHostAllocation

    device = torch.device("cuda:0")
    token = torch.zeros((1,), dtype=torch.int32, device=device)
    dev_sources = {
        "u8": torch.randint(0, 255, (16, 32), dtype=torch.uint8, device=device),
        "bf16": torch.randn((32, 64), dtype=torch.bfloat16, device=device),
        "i32": torch.arange(128, dtype=torch.int32, device=device).reshape(8, 16),
        "i64": torch.arange(64, dtype=torch.int64, device=device).reshape(4, 16),
    }
    staged = stage_copies(token, dev_sources, kernel_copy=kernel_copy)
    torch.cuda.synchronize(device)
    assert set(staged) == set(dev_sources)
    for name, src in dev_sources.items():
        dst = staged[name]
        assert dst.device == device
        assert dst.data_ptr() != src.data_ptr()
        assert torch.equal(dst, src)

    host_alloc = MappedHostAllocation((32, 64), torch.bfloat16, device)
    try:
        host_alloc.host_view.copy_(torch.randn((32, 64), dtype=torch.bfloat16))
        staged_host = stage_copies(
            token, {"w": host_alloc.device_view}, kernel_copy=kernel_copy
        )
        torch.cuda.synchronize(device)
        assert staged_host["w"].data_ptr() != host_alloc.device_view.data_ptr()
        assert torch.equal(staged_host["w"].cpu(), host_alloc.host_view)
    finally:
        host_alloc.close()


@torch.no_grad()
def test_side_streams_cuda():
    device = torch.device("cuda:0")
    s_def = side_streams.side_stream(device, "test-wg-default")
    s_hi = side_streams.side_stream(device, "test-wg-hiprio", high_priority=True)
    s_lo = side_streams.side_stream(device, "test-wg-loprio", low_priority=True)

    assert side_streams.side_stream(device, "test-wg-default") is s_def
    assert (
        side_streams.side_stream(device, "test-wg-hiprio", high_priority=True) is s_hi
    )
    assert side_streams.side_stream(device, "test-wg-loprio", low_priority=True) is s_lo
    assert len({s_def.cuda_stream, s_hi.cuda_stream, s_lo.cuda_stream}) == 3
    assert all(s.cuda_stream != 0 for s in (s_def, s_hi, s_lo))

    listed = side_streams.streams_on(
        device, purposes=("test-wg-default", "test-wg-hiprio")
    )
    assert s_def in listed and s_hi in listed and s_lo not in listed

    buf = torch.zeros((64,), dtype=torch.int32, device=device)
    with torch.cuda.stream(s_hi):
        buf.fill_(42)
    s_hi.synchronize()
    assert torch.all(buf == 42)


@torch.no_grad()
def test_reconstruct_ds41_attention_triton_kernels_cuda_parity():
    device = torch.device("cuda:0")
    shards, cfg, ref = _make_synthetic_ds41_shards(device, world=3)

    # 1. Pure shard gather (single-chunk and forced multi-chunk).
    w_single, counts_single = reconstruct_ds41_attention_from_rank_shards(shards, cfg)
    torch.cuda.synchronize(device)
    _assert_gathered_matches_cpu_ref(w_single, ref)
    assert all(c == 1 for c in counts_single.values())

    w_chunked, counts_chunked = reconstruct_ds41_attention_from_rank_shards(
        shards, cfg, max_shard_bytes=16384
    )
    torch.cuda.synchronize(device)
    _assert_gathered_matches_cpu_ref(w_chunked, ref)
    assert any(c > 1 for c in counts_chunked.values())

    # 2. Asymmetric packed (exercises _pack_pair_u32_kernel, _compact_wob_last_rank_kernel,
    #    _fused_unpack_qb_kernel, _fused_unpack_woa_kernel, _fused_unpack_wob_kernel).
    for split_woa in (True, False):
        w_asym, sb_map = reconstruct_ds41_attention_asymmetric_packed(
            shards, cfg, split_woa=split_woa, poison_byte=0xA5
        )
        torch.cuda.synchronize(device)
        _assert_gathered_matches_cpu_ref(w_asym, ref)
        assert sb_map["qb"][-1] < sb_map["qb"][0]
        assert sb_map["wob"][-1] < sb_map["wob"][0]

    # 3. Scratch views (exercises _fused_unpack_{qb,woa,wob}_views3_kernel on world=3).
    for asym in (True, False):
        w_views = reconstruct_ds41_attention_scratch_views(
            shards, cfg, asym=asym, poison_byte=0x5A
        )
        torch.cuda.synchronize(device)
        _assert_gathered_matches_cpu_ref(w_views, ref)

    # 4. Verify vec_unpack_views3={True, False} and evict_first={False, True} across views3 + custom unpack ops.
    from hyperflare_recipes.components.weight_gather import DS41AttentionWeightGatherer

    g = DS41AttentionWeightGatherer._build_geometry(shards[0], cfg, 3)
    rank_views = [_extract_ds41_shard_views(attn, g) for attn in shards]
    qb_packed = tuple(
        _prepack_pair_u8(rv[0], rv[1]).view(torch.bfloat16) for rv in rank_views
    )
    woa_packed = tuple(
        _prepack_pair_u8(rv[2], rv[3]).view(torch.bfloat16) for rv in rank_views
    )
    wob_packed = tuple(
        _prepack_pair_u8(rv[4], rv[5]).view(torch.bfloat16) for rv in rank_views
    )

    for vec_views3 in (False, True):
        for evict_first in (False, True):
            qb_v = torch.empty(
                (g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn, device=device
            )
            qb_s = torch.empty(
                (1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4),
                dtype=torch.uint8,
                device=device,
            )
            _copy_unpack_qb_views(
                qb_packed,
                qb_v,
                qb_s,
                world=3,
                full_q_rows=g.full_q_rows,
                local_q_rows=g.local_q_rows,
                q_lora_rank=g.q_lora_rank,
                full_q_m_tiles=g.full_q_m_tiles,
                local_q_m_tiles=g.local_q_m_tiles,
                q_k_tiles=g.q_k_tiles,
                asym_last_rank=False,
                evict_first=evict_first,
                vec_unpack_views3=vec_views3,
            )
            woa_v = torch.empty(
                (g.o_groups, g.o_lora_rank, g.group_width),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            woa_s = torch.empty(
                (g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4),
                dtype=torch.uint8,
                device=device,
            )
            _copy_unpack_woa_views(
                woa_packed,
                woa_v,
                woa_s,
                world=3,
                o_groups=g.o_groups,
                local_groups=g.local_groups,
                o_lora_rank=g.o_lora_rank,
                group_width=g.group_width,
                wo_a_m_tiles=g.wo_a_m_tiles,
                wo_a_k_tiles=g.wo_a_k_tiles,
                asym_last_rank=False,
                evict_first=evict_first,
                vec_unpack_views3=vec_views3,
            )
            wob_v = torch.empty(
                (g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=device
            )
            wob_s = torch.empty(
                (1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4),
                dtype=torch.uint8,
                device=device,
            )
            _copy_unpack_wob_views(
                wob_packed,
                wob_v,
                wob_s,
                world=3,
                hidden_size=g.hidden_size,
                local_o_cols=g.local_o_cols,
                full_o_cols=g.full_o_cols,
                wo_b_m_tiles=g.wo_b_m_tiles,
                local_wo_b_k_tiles=g.local_wo_b_k_tiles,
                full_wo_b_k_tiles=g.full_wo_b_k_tiles,
                asym_last_rank=False,
                evict_first=evict_first,
                vec_unpack_views3=vec_views3,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(qb_v.view(torch.uint8).cpu(), ref["qb_vals"])
            assert torch.equal(qb_s.permute(3, 4, 1, 5, 2, 0).cpu(), ref["qb_sc"])
            assert torch.equal(
                woa_v.permute(1, 2, 0).view(torch.uint8).cpu(), ref["woa_vals"]
            )
            assert torch.equal(woa_s.permute(3, 4, 1, 5, 2, 0).cpu(), ref["woa_sc"])
            assert torch.equal(wob_v.view(torch.uint8).cpu(), ref["wob_vals"])
            assert torch.equal(wob_s.permute(3, 4, 1, 5, 2, 0).cpu(), ref["wob_sc"])

    # Also exercise the flare::weight_dma_unpack_{qb,wo_a,wob} custom ops directly on CUDA (stream_handle=0).
    qb_cat = torch.stack(qb_packed, dim=0).contiguous()
    woa_cat = torch.stack(woa_packed, dim=0).contiguous()
    wob_cat = torch.stack(wob_packed, dim=0).contiguous()
    qb_v = torch.empty(
        (g.full_q_rows, g.q_lora_rank), dtype=torch.float8_e4m3fn, device=device
    )
    qb_s = torch.empty(
        (1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), dtype=torch.uint8, device=device
    )
    _weight_dma_unpack_qb(
        qb_cat,
        qb_v,
        qb_s,
        3,
        g.full_q_rows,
        g.local_q_rows,
        g.q_lora_rank,
        g.full_q_m_tiles,
        g.local_q_m_tiles,
        g.q_k_tiles,
        0,
        -1,
        False,
    )
    woa_v = torch.empty(
        (g.o_groups, g.o_lora_rank, g.group_width),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    woa_s = torch.empty(
        (g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4),
        dtype=torch.uint8,
        device=device,
    )
    _weight_dma_unpack_wo_a(
        [woa_cat],
        [],
        [],
        [],
        woa_v,
        woa_s,
        3,
        g.o_groups,
        g.local_groups,
        g.local_groups,
        0,
        g.o_lora_rank,
        g.group_width,
        g.wo_a_m_tiles,
        g.wo_a_k_tiles,
        True,
        False,
        0,
        -1,
        False,
        -1,
        False,
    )
    wob_v = torch.empty(
        (g.hidden_size, g.full_o_cols), dtype=torch.float8_e4m3fn, device=device
    )
    wob_s = torch.empty(
        (1, g.wo_b_m_tiles, g.full_wo_b_k_tiles, 32, 4, 4),
        dtype=torch.uint8,
        device=device,
    )
    _weight_dma_unpack_wob(
        [wob_cat],
        [],
        wob_v,
        wob_s,
        3,
        g.hidden_size,
        g.local_o_cols,
        g.full_o_cols,
        g.wo_b_m_tiles,
        g.local_wo_b_k_tiles,
        g.full_wo_b_k_tiles,
        True,
        0,
        -1,
        False,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(qb_v.view(torch.uint8).cpu(), ref["qb_vals"])
    assert torch.equal(qb_s.permute(3, 4, 1, 5, 2, 0).cpu(), ref["qb_sc"])
    assert torch.equal(woa_v.permute(1, 2, 0).view(torch.uint8).cpu(), ref["woa_vals"])
    assert torch.equal(woa_s.permute(3, 4, 1, 5, 2, 0).cpu(), ref["woa_sc"])
    assert torch.equal(wob_v.view(torch.uint8).cpu(), ref["wob_vals"])
    assert torch.equal(wob_s.permute(3, 4, 1, 5, 2, 0).cpu(), ref["wob_sc"])


def test_weight_gather_non_views3_sass_and_cudagraph_replay(tmp_path):
    """Verify LDG.EF + LDG.128 + write-back STG + STACK:0 + CUDAGraph replay across all 4 non-views3 kernels."""
    import re
    import shutil
    import subprocess

    from hyperflare_recipes.components.weight_gather import (
        _compact_wob_last_rank_kernel,
        _fused_unpack_qb_kernel,
        _fused_unpack_woa_kernel,
        _fused_unpack_wob_kernel,
    )

    device = torch.device("cuda")
    torch.manual_seed(19)

    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        for base in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
            if base:
                candidate = os.path.join(base, "bin", "cuobjdump")
                if os.path.exists(candidate):
                    cuobjdump = candidate
                    break

    def _audit(name: str, compiled, *, expect_128: bool) -> None:
        assert compiled.n_spills == 0, f"{name}: n_spills={compiled.n_spills}"
        if cuobjdump is None or "cubin" not in compiled.asm:
            return
        cubin = tmp_path / f"{name}.cubin"
        cubin.write_bytes(compiled.asm["cubin"])
        res = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin)], text=True)
        assert "STACK:0" in res, f"{name}: unexpected stack spill:\n{res}"
        sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin)], text=True)
        ldg_ef = len(re.findall(r"\bLDG\.E[^\n]*\.EF\b", sass))
        ldg_128 = len(re.findall(r"\bLDG\.E[^\n]*\.128\b", sass))
        stg_ef = len(re.findall(r"\bSTG\.E[^\n]*\.EF\b", sass))
        assert ldg_ef > 0, f"{name}: expected LDG.E*.EF in SASS"
        if expect_128:
            assert ldg_128 > 0, f"{name}: expected 128-bit LDG.E*.128 in SASS"
        assert stg_ef == 0, f"{name}: expected 0 STG.E*.EF on live DST writes, got {stg_ef}"

    # 1. _compact_wob_last_rank_kernel
    hidden, l_cols, la_cols, m_tiles, l_kt, la_kt = 256, 3072, 2048, 2, 24, 16
    full_v = (hidden * l_cols) // 4
    last_v = (hidden * la_cols) // 4
    full_s = (m_tiles * l_kt * 512) // 4
    src_cw = torch.randint(-2**30, 2**30, (full_v + full_s,), dtype=torch.int32, device=device)
    dst_cw = torch.empty_like(src_cw)
    cw_kw = dict(
        HIDDEN=hidden,
        LOCAL_COLS_I32=l_cols // 4,
        LAST_COLS_I32=la_cols // 4,
        M_TILES=m_tiles,
        LOCAL_KTILES=l_kt,
        LAST_KTILES=la_kt,
        FULL_VALS_I32=full_v,
        LAST_VALS_I32=last_v,
        BLOCK_I32=512,
        num_warps=4,
    )
    c_cw = _compact_wob_last_rank_kernel[(hidden + m_tiles,)](src_cw, dst_cw, **cw_kw)

    # 2. _fused_unpack_wob_kernel
    full_cols, full_kt = 8192, 64
    wob_stride = full_v + full_s
    src_wob = torch.randint(-2**30, 2**30, (3 * wob_stride,), dtype=torch.int32, device=device)
    dst_wob_v = torch.empty((hidden * full_cols) // 4, dtype=torch.int32, device=device)
    dst_wob_s = torch.empty((m_tiles * full_kt * 512) // 4, dtype=torch.int32, device=device)
    wob_kw = dict(
        WORLD=3,
        HIDDEN=hidden,
        LOCAL_COLS_I32=l_cols // 4,
        LAST_COLS_I32=la_cols // 4,
        FULL_COLS_I32=full_cols // 4,
        M_TILES=m_tiles,
        LOCAL_KTILES=l_kt,
        LAST_KTILES=la_kt,
        FULL_KTILES=full_kt,
        RANK_VALS_STRIDE_I32=wob_stride,
        RANK_SC_STRIDE_I32=wob_stride,
        SC_LAST_DELTA_I32=last_v - full_v,
        BLOCK_I32=256,
        num_warps=4,
    )
    c_wob = _fused_unpack_wob_kernel[(hidden + m_tiles,)](
        src_wob, src_wob[full_v:], dst_wob_v, dst_wob_s, **wob_kw
    )

    # 3. _fused_unpack_woa_kernel
    o_groups, loc_g, w1_g, o_rank, g_width, woa_m, woa_k = 8, 3, 2, 64, 1024, 2, 8
    w1_v = (w1_g * o_rank * g_width) // 4
    w1_s = (w1_g * woa_m * woa_k * 512) // 4
    w1_stride = w1_v + w1_s
    w2_v = (1 * o_rank * g_width) // 4
    w2_s = (1 * woa_m * woa_k * 512) // 4
    w2_stride = w2_v + w2_s
    src_w1 = torch.randint(-2**30, 2**30, (3 * w1_stride,), dtype=torch.int32, device=device)
    src_w2 = torch.randint(-2**30, 2**30, (3 * w2_stride,), dtype=torch.int32, device=device)
    dst_woa_v = torch.empty((o_groups * o_rank * g_width) // 4, dtype=torch.int32, device=device)
    dst_woa_s = torch.empty((o_groups * woa_m * woa_k * 512) // 4, dtype=torch.int32, device=device)
    woa_kw = dict(
        WORLD=3,
        O_GROUPS=o_groups,
        LOCAL_GROUPS=loc_g,
        W1_GROUPS=w1_g,
        O_RANK=o_rank,
        GROUP_WIDTH_I32=g_width // 4,
        M_TILES=woa_m,
        K_TILES=woa_k,
        W1_VALS_STRIDE_I32=w1_stride,
        W1_SC_STRIDE_I32=w1_stride,
        W2_VALS_STRIDE_I32=w2_stride,
        W2_SC_STRIDE_I32=w2_stride,
        W1_SC_LAST_DELTA_I32=0,
        W2_SC_LAST_DELTA_I32=0,
        ROWS_PER_CTA=16,
        BLOCK_I32=512,
        num_warps=4,
    )
    c_woa = _fused_unpack_woa_kernel[(o_groups * (o_rank // 16) + o_groups * woa_m,)](
        src_w1, src_w1[w1_v:], src_w2, src_w2[w2_v:], dst_woa_v, dst_woa_s, **woa_kw
    )

    # 4. _fused_unpack_qb_kernel
    full_q_rows, loc_q_rows, q_rank, full_q_mt, loc_q_mt, q_kt = 1024, 384, 1280, 8, 3, 10
    qb_v_per = (loc_q_rows * q_rank) // 4
    qb_last_v = ((full_q_rows - 2 * loc_q_rows) * q_rank) // 4
    qb_s_per = (loc_q_mt * q_kt * 512) // 4
    qb_stride = qb_v_per + qb_s_per
    src_qb = torch.randint(-2**30, 2**30, (3 * qb_stride,), dtype=torch.int32, device=device)
    dst_qb_v = torch.empty((full_q_rows * q_rank) // 4, dtype=torch.int32, device=device)
    dst_qb_s = torch.empty((full_q_mt * q_kt * 512) // 4, dtype=torch.int32, device=device)
    qb_kw = dict(
        WORLD=3,
        FULL_Q_ROWS=full_q_rows,
        LOCAL_Q_ROWS=loc_q_rows,
        Q_K_I32=q_rank // 4,
        FULL_Q_MTILES=full_q_mt,
        LOCAL_Q_MTILES=loc_q_mt,
        Q_KTILES=q_kt,
        VALS_I32_PER_RANK=qb_v_per,
        LAST_VALS_I32=qb_last_v,
        RANK_STRIDE_I32=qb_stride,
        ROWS_PER_CTA=32,
        BLOCK_I32=512,
        num_warps=4,
    )
    c_qb = _fused_unpack_qb_kernel[(full_q_rows // 32 + full_q_mt,)](
        src_qb, dst_qb_v, dst_qb_s, **qb_kw
    )
    torch.cuda.synchronize(device)

    _audit("compact_wob", c_cw, expect_128=True)
    _audit("unpack_wob", c_wob, expect_128=False)
    _audit("unpack_woa", c_woa, expect_128=True)
    _audit("unpack_qb", c_qb, expect_128=True)

    # CUDAGraph capture + replay with mutated source buffers and pre-poisoned destinations.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _compact_wob_last_rank_kernel[(hidden + m_tiles,)](src_cw, dst_cw, **cw_kw)
        _fused_unpack_wob_kernel[(hidden + m_tiles,)](
            src_wob, src_wob[full_v:], dst_wob_v, dst_wob_s, **wob_kw
        )
        _fused_unpack_woa_kernel[(o_groups * (o_rank // 16) + o_groups * woa_m,)](
            src_w1, src_w1[w1_v:], src_w2, src_w2[w2_v:], dst_woa_v, dst_woa_s, **woa_kw
        )
        _fused_unpack_qb_kernel[(full_q_rows // 32 + full_q_mt,)](
            src_qb, dst_qb_v, dst_qb_s, **qb_kw
        )
    torch.cuda.synchronize(device)

    src_cw.random_(-2**30, 2**30)
    src_wob.random_(-2**30, 2**30)
    src_w1.random_(-2**30, 2**30)
    src_w2.random_(-2**30, 2**30)
    src_qb.random_(-2**30, 2**30)
    for out in (dst_cw, dst_wob_v, dst_wob_s, dst_woa_v, dst_woa_s, dst_qb_v, dst_qb_s):
        out.fill_(-1)

    graph.replay()
    torch.cuda.synchronize(device)
    got = [t.clone() for t in (dst_cw, dst_wob_v, dst_wob_s, dst_woa_v, dst_woa_s, dst_qb_v, dst_qb_s)]

    for out in (dst_cw, dst_wob_v, dst_wob_s, dst_woa_v, dst_woa_s, dst_qb_v, dst_qb_s):
        out.fill_(-2)
    _compact_wob_last_rank_kernel[(hidden + m_tiles,)](src_cw, dst_cw, **cw_kw)
    _fused_unpack_wob_kernel[(hidden + m_tiles,)](
        src_wob, src_wob[full_v:], dst_wob_v, dst_wob_s, **wob_kw
    )
    _fused_unpack_woa_kernel[(o_groups * (o_rank // 16) + o_groups * woa_m,)](
        src_w1, src_w1[w1_v:], src_w2, src_w2[w2_v:], dst_woa_v, dst_woa_s, **woa_kw
    )
    _fused_unpack_qb_kernel[(full_q_rows // 32 + full_q_mt,)](
        src_qb, dst_qb_v, dst_qb_s, **qb_kw
    )
    torch.cuda.synchronize(device)
    for g_out, e_out in zip(
        got[1:], (dst_wob_v, dst_wob_s, dst_woa_v, dst_woa_s, dst_qb_v, dst_qb_s), strict=True
    ):
        assert torch.equal(g_out, e_out)
    compact_len = last_v + (m_tiles * la_kt * 512) // 4
    assert torch.equal(got[0][:compact_len], dst_cw[:compact_len])
    assert bool((got[0][compact_len:] == -1).all())
    assert bool((dst_cw[compact_len:] == -2).all())
