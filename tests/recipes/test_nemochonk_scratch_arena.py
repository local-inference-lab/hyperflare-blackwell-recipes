# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA tests for NemoChonkScratchArena aliasing invariants and zero-alloc prefill absorb."""

from __future__ import annotations

import pathlib

import pytest
import torch

from hyperflare_recipes.components.pixtral_vision_sm103 import PixtralVisionConfig
from hyperflare_recipes.recipes.nemochonk.bootstrap import speculative_shapes
from hyperflare_recipes.recipes.nemochonk.config import ModelConfig
from hyperflare_recipes.recipes.nemochonk.pool import ContinuationPool, page_bytes
from hyperflare_recipes.recipes.nemochonk.scratch import NemoChonkScratchArena
from hyperflare_recipes.recipes.nemochonk.speculative import (
    SpeculativePreparation,
    _HIDDEN_PACK_BLOCK,
    _pack_prefill_absorb_kernel,
)
from ignition.preparation.triton import launch_triton, prepare_triton

FLASH_DIR = pathlib.Path("/data/checkpoints/NemoChonk-Flash-422B-A24B-Preview")
NANO_DIR = pathlib.Path("/data/checkpoints/NemoChonk-Nano-95B-A7B-Preview")


def _span(t: torch.Tensor) -> tuple[int, int]:
    start = int(t.data_ptr())
    nbytes = int(t.numel()) * int(t.element_size())
    return start, start + nbytes


def _assert_disjoint(named: list[tuple[str, torch.Tensor | None]]) -> None:
    spans = [(name, *_span(t)) for name, t in named if t is not None and t.numel() > 0]
    spans.sort(key=lambda item: item[1])
    for i in range(len(spans) - 1):
        n0, s0, e0 = spans[i]
        n1, s1, e1 = spans[i + 1]
        assert e0 <= s1, f"Buffer overlap between {n0} [{s0:#x}, {e0:#x}) and {n1} [{s1:#x}, {e1:#x})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "ckpt_dir,max_gib",
    [
        (FLASH_DIR, 2.85),
        (NANO_DIR, 1.85),
    ],
)
def test_scratch_arena_footprint_and_disjointness(ckpt_dir: pathlib.Path, max_gib: float):
    if not ckpt_dir.exists():
        pytest.skip(f"Checkpoint metadata not present at {ckpt_dir}")
    device = torch.device("cuda:0")
    cfg = ModelConfig.load(ckpt_dir)
    vcfg = PixtralVisionConfig(text_hidden_size=cfg.dim)
    shapes = speculative_shapes(32, (1, 2, 4), 128)
    logits_dtype = torch.float32 if cfg.unemb_logits_in_fp32 else torch.bfloat16
    samp_bytes = SpeculativePreparation.sampling_workspace_bytes(shapes, cfg.vocab_size, logits_dtype)

    arena = NemoChonkScratchArena.allocate(
        cfg,
        device=device,
        context=1_048_576,
        prefill_chunk_size=8192,
        max_active=32,
        max_spec_width=4,
        max_spec_rows=128,
        mtp=True,
        use_inline_csf=True,
        use_fused_finalize=True,
        vision_config=vcfg,
        vision_staged=(ckpt_dir == FLASH_DIR),
        sampling_workspace_bytes=samp_bytes,
    )
    arena_gib = arena.nbytes / (1024**3)
    assert arena_gib <= max_gib, f"Arena too large ({arena_gib:.2f} GiB > {max_gib:.2f} GiB)"

    # Verify every carved view resides strictly inside arena.backing.
    base_start, base_end = _span(arena.backing)

    def _check_inside(name: str, t: torch.Tensor | None) -> None:
        if t is None or t.numel() == 0:
            return
        s, e = _span(t)
        assert base_start <= s and e <= base_end, f"{name} [{s:#x},{e:#x}) outside backing"

    ps = arena.prefill_scratch
    for fname in ps.__dataclass_fields__:
        v = getattr(ps, fname)
        if isinstance(v, torch.Tensor):
            _check_inside(f"prefill.{fname}", v)

    # 1. Prefill Region P + GDP sub-phase disjointness
    _assert_disjoint(
        [
            ("streams_a", ps.streams_a),
            ("streams_b", ps.streams_b),
            ("shortcut_in", ps.shortcut_in),
            ("prefill_embeddings", arena.prefill_embeddings),
            ("gemm_ws", ps.gemm_workspace),
            ("side_gemm_ws", ps.side_gemm_workspace),
            ("mix_in", ps.mix_in),
            ("mix_in_q", ps.mix_in_q),
            ("mix_in_sf", ps.mix_in_sf),
            ("mix_out", ps.mix_out),
            ("routed_out", ps.routed_out),
            ("gdp_in_proj", ps.gdp_in_proj),
            ("gdp_q", ps.gdp_q),
            ("gdp_k", ps.gdp_k),
            ("gdp_v", ps.gdp_v),
            ("gdp_beta_u", ps.gdp_beta_u),
            ("gdp_log_decay", ps.gdp_log_decay),
            ("gdp_raw_out", ps.gdp_raw_out),
            ("gdp_norm_out", ps.gdp_norm_out),
            ("gdp_ws", ps.gdp_prefill_workspace_box[0] if ps.gdp_prefill_workspace_box else None),
        ]
    )

    # 2. Prefill Region P + Sparse MQA sub-phase disjointness
    _assert_disjoint(
        [
            ("streams_a", ps.streams_a),
            ("streams_b", ps.streams_b),
            ("shortcut_in", ps.shortcut_in),
            ("prefill_embeddings", arena.prefill_embeddings),
            ("mix_in", ps.mix_in),
            ("mix_out", ps.mix_out),
            ("routed_out", ps.routed_out),
            ("mqa_qkv", ps.mqa_qkv),
            ("mqa_attn_out", ps.mqa_attn_out),
            ("idx_q_in", ps.idx_q_in),
            ("idx_q_proj", ps.idx_q_proj),
            ("idx_wk_w", ps.idx_wk_w),
            ("idx_k_norm", ps.idx_k_norm),
            ("idx_selected", ps.idx_selected),
            ("idx_q_fp8", ps.idx_q_fp8),
            ("idx_weights_fp32", ps.idx_weights_fp32),
            ("idx_row_lengths", ps.idx_row_lengths),
            ("idx_logits", ps.idx_logits),
        ]
    )

    # 3. Prefill Region P + sequential Routed MoE sub-phase disjointness
    moe_tensors = [(f"moe.{i}", t) for i, t in enumerate(ps.moe_scratch.zeroable_tensors())]
    _assert_disjoint(
        [
            ("streams_a", ps.streams_a),
            ("streams_b", ps.streams_b),
            ("shortcut_in", ps.shortcut_in),
            ("prefill_embeddings", arena.prefill_embeddings),
            ("mix_in", ps.mix_in),
            ("shared_out", ps.shared_out),
            ("routed_out", ps.routed_out),
            ("moe_packed", ps.moe_packed),
            ("moe_q", ps.moe_q),
            ("moe_sf", ps.moe_sf),
            ("moe_topk_ids", ps.moe_topk_ids),
            ("moe_topk_w", ps.moe_topk_w),
            ("moe_active_ids", ps.moe_active_ids),
            ("moe_active_count", ps.moe_active_count),
            ("moe_normed", ps.moe_normed),
            *moe_tensors,
        ]
    )

    # 4. MTP prefill absorb: MtpScratch + final_hidden + prefill_embeddings + MQA/indexer disjoint
    ms = arena.prefill_mtp_scratch
    assert ms is not None
    _assert_disjoint(
        [
            ("mtp.concat_eh", ms.concat_eh),
            ("mtp.x", ms.x),
            ("mtp.h_out", ms.h_out),
            ("final_hidden", ps.final_hidden),
            ("prefill_embeddings", arena.prefill_embeddings),
            ("mix_in", ps.mix_in),
            ("mix_out", ps.mix_out),
            ("mqa_qkv", ps.mqa_qkv),
            ("idx_wk_w", ps.idx_wk_w),
            ("idx_k_norm", ps.idx_k_norm),
            ("idx_q_fp8", ps.idx_q_fp8),
            ("idx_weights_fp32", ps.idx_weights_fp32),
            ("idx_row_lengths", ps.idx_row_lengths),
        ]
    )

    # 5. Decode / Speculative (32x4, stream_overlap=True): round-persistent + main + side disjoint
    ds32 = arena.decode_scratch_for(32, 4)
    d_moe_tensors = [(f"dmoe.{i}", t) for i, t in enumerate(ds32.moe_scratch.zeroable_tensors())]
    _assert_disjoint(
        [
            ("spec_probabilities", arena.spec_probabilities),
            ("spec_target_emb", arena.spec_target_emb),
            ("spec_draft_emb", arena.spec_draft_emb),
            ("spec_abs_hidden", arena.spec_abs_hidden),
            ("spec_previous", arena.spec_previous),
            ("spec_final_hidden", arena.spec_final_hidden),
            ("spec_draft_h_out", arena.spec_draft_h_out),
            ("decode_gemm_ws", ds32.gemm_workspace),
            ("decode_side_gemm_ws", ds32.side_gemm_workspace),
            # Main stream
            ("d.streams_a", ds32.streams_a),
            ("d.streams_b", ds32.streams_b),
            ("d.shortcut_in", ds32.shortcut_in),
            ("d.mix_in", ds32.mix_in),
            ("d.ffn_in", ds32.ffn_in),
            ("d.mix_out", ds32.mix_out),
            ("d.shared_out", ds32.shared_out),
            ("d.gdp_in_proj", ds32.gdp_in_proj),
            ("d.mqa_qkv", ds32.mqa_qkv),
            ("d.mqa_partial", ds32.mqa_partial),
            ("d.idx_logits", ds32.idx_logits),
            # Side stream (concurrent!)
            ("d.moe_packed", ds32.moe_packed),
            ("d.moe_q", ds32.moe_q),
            ("d.moe_sf", ds32.moe_sf),
            ("d.moe_normed", ds32.moe_normed),
            ("d.routed_out", ds32.routed_out),
            *d_moe_tensors,
        ]
    )

    # 6. Speculative post-decoder logits + sampling workspace disjoint from round-persistent
    post = arena.spec_post_arena()
    t_logits = post.alloc((128, cfg.vocab_size), logits_dtype)
    _check_inside("post.target_logits", t_logits)
    _assert_disjoint(
        [
            ("spec_probabilities", arena.spec_probabilities),
            ("spec_target_emb", arena.spec_target_emb),
            ("spec_previous", arena.spec_previous),
            ("spec_final_hidden", arena.spec_final_hidden),
            ("spec_draft_h_out", arena.spec_draft_h_out),
            ("post.target_logits", t_logits),
        ]
    )

    # 7. Vision scratch + staging disjoint within Vision mode
    vs = arena.vision_scratch
    assert vs is not None
    vis_list = [(f"vis.{k}", getattr(vs, k)) for k in vs.__dataclass_fields__]
    if arena.vision_staging is not None:
        vis_list.extend(
            (f"stg.{k}", getattr(arena.vision_staging, k))
            for k in arena.vision_staging.__dataclass_fields__
        )
    _assert_disjoint(vis_list)


def test_fp8_mtp_page_bytes_reduction():
    if not FLASH_DIR.exists() or not NANO_DIR.exists():
        pytest.skip("Checkpoints not present")
    flash_cfg = ModelConfig.load(FLASH_DIR)
    nano_cfg = ModelConfig.load(NANO_DIR)
    # 12 trunk attn + 1 MTP = 13 layers x 42,240 B/page = 549,120 B/page (8,580 B/tok)
    assert page_bytes(flash_cfg, mtp=True) == 13 * 42_240
    # 8 trunk attn + 1 MTP = 9 layers x 42,240 B/page = 380,160 B/page (5,940 B/tok)
    assert page_bytes(nano_cfg, mtp=True) == 9 * 42_240


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("before_val,length_val", [(0, 17), (0, 1), (10, 17), (64, 64)])
def test_pack_prefill_absorb_kernel_exact(before_val: int, length_val: int):
    import triton

    device = torch.device("cuda:0")
    cap, dim = 64, 5632
    torch.manual_seed(1234 + before_val + length_val)
    before = torch.tensor([before_val], dtype=torch.int64, device=device)
    length = torch.tensor([length_val], dtype=torch.int64, device=device)
    previous = torch.randn((1, dim), dtype=torch.bfloat16, device=device)
    trunk_hidden = torch.randn((cap, dim), dtype=torch.bfloat16, device=device)
    trunk_emb = torch.randn((cap, dim), dtype=torch.bfloat16, device=device)

    concat_eh = torch.full((cap, 2 * dim), 99.0, dtype=torch.bfloat16, device=device)
    out_emb = concat_eh[:, :dim]
    out_hid = concat_eh[:, dim:]

    grid = (cap, triton.cdiv(dim, _HIDDEN_PACK_BLOCK), 1)
    args = (
        before,
        length,
        previous,
        trunk_hidden,
        trunk_emb,
        out_emb,
        out_hid,
        trunk_hidden.stride(0),
        trunk_emb.stride(0),
        out_emb.stride(0),
        out_hid.stride(0),
        cap,
        dim,
        _HIDDEN_PACK_BLOCK,
    )
    compiled = prepare_triton(_pack_prefill_absorb_kernel, args, grid, num_warps=4).compiled
    launch_triton(_pack_prefill_absorb_kernel, compiled, args, grid, num_warps=4)

    # Eager reference matching PreparedNemoChonkPrefillAbsorb
    skip = 1 if before_val == 0 else 0
    draft_len = max(length_val - skip, 0)
    rows = torch.arange(cap, device=device)
    active = rows < draft_len
    indices = (rows + skip).clamp_max(cap - 1)
    ref_hid = trunk_hidden[(indices - 1).clamp_min(0)]
    ref_hid = torch.where(((rows == 0) & (before[0] > 0))[:, None], previous, ref_hid)
    ref_hid = ref_hid.masked_fill(~active[:, None], 0)
    ref_emb = trunk_emb[indices].masked_fill(~active[:, None], 0)

    assert torch.equal(out_emb, ref_emb)
    assert torch.equal(out_hid, ref_hid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flash_mxfp8_scratch_arena_layout():
    """Flash with has_mxfp8_dense=True allocates all MXFP8 + split GDP decay/beta scratch cleanly."""
    from dataclasses import replace

    if not FLASH_DIR.exists():
        pytest.skip("Flash checkpoint not present")
    cfg = replace(ModelConfig.load(FLASH_DIR), has_mxfp8_dense=True)
    device = torch.device("cuda:0")
    arena = NemoChonkScratchArena.allocate(
        cfg,
        device=device,
        context=1048576,
        prefill_chunk_size=8192,
        max_active=32,
        max_spec_width=8,
        max_spec_rows=128,
        mtp=True,
        use_inline_csf=True,
        use_fused_finalize=True,
        vision_config=cfg.vision,
        vision_staged=True,
        sampling_workspace_bytes=16 << 20,
    )
    ps = arena.prefill_scratch
    assert ps.mix_in_q is not None and ps.mix_in_sf is not None
    assert ps.gdp_in_db is not None and ps.gdp_in_db.shape == (8192, 4 * cfg.gdp_n_v_heads)
    assert ps.gdp_norm_out_q is not None and ps.gdp_norm_out_sf is not None
    assert ps.mqa_qkv_packed is None
    ps512 = arena.prefill_scratch_for(512, None)
    assert ps512.gdp_in_db is not None and ps512.gdp_in_db.shape == (512, 4 * cfg.gdp_n_v_heads)
    assert ps512.gdp_norm_out_q is not None and ps512.gdp_norm_out_sf is not None
    ds = arena.decode_scratch_for(4, 8)
    assert ds.gdp_in_db is not None and ds.gdp_in_db.shape == (32, 4 * cfg.gdp_n_v_heads)
    assert ds.gdp_norm_out_q is not None and ds.gdp_norm_out_sf is not None
    assert ds.mix_in_q is not None and ds.mix_in_sf is not None
    # Verify total arena remains ~2.90 GiB (only +57 MiB over BF16 Flash).
    assert arena.nbytes < 3_100_000_000

