# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-checkpoint GPU verification for Mistral 5 backbone modules and side-stream overlap."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5.attention import (
    PreparedSparseMQA,
    SparseMQAMetadata,
    SparseMQAScratch,
)
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.decoder import (
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedMistral5Decoder,
)
from hyperflare_recipes.recipes.mistral5.gdp import (
    GDPMetadata,
    GDPMultiLayerRecords,
    GDPRecords,
    GDPScratch,
    PreparedGDP,
)
from hyperflare_recipes.recipes.mistral5.moe import LatentMoEScratch, PreparedLatentMoE
from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
from hyperflare_recipes.recipes.mistral5.reference import (
    dsa_indexer_ref,
    fused_block_ref,
    gdp_layer_ref,
    latent_moe_ref,
    load_raw_checkpoint_prefix,
    sparse_mqa_layer_ref,
)
from tests.mistral5._helpers import TekkenOracle
from hyperflare_recipes.recipes.mistral5.weights import (
    Mistral5WeightLoader,
    Mistral5Weights,
    inspect_mistral5_checkpoint,
)
from ignition.preparation.scratch import ScratchArena

DEFAULT_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
    / "snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)


def _snapshot_path() -> Path:
    path = Path(os.environ.get("FLARE_MISTRAL5_SNAPSHOT", str(DEFAULT_SNAPSHOT)))
    if not (path / "params.json").is_file():
        pytest.skip(f"Cached NemoChonk Nano snapshot not present at {path}")
    return path


def _cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1. Hybrid state pool layout and Helios snapshot/restore lifecycle
# ---------------------------------------------------------------------------


def test_state_pool_layout_and_lifecycle() -> None:
    snap = _snapshot_path()
    device = _cuda_device()
    cfg = Mistral5Config.load(snap)

    pool = Mistral5StatePool.for_model(
        cfg,
        slots=4,
        pages=8,
        device=device,
        speculative_tokens=3,
        include_mtp=True,
        mtp_trailing_pages=True,
    )
    assert len(pool.gdp_states()) == 32
    gdp0 = pool.gdp(0)
    assert gdp0.conv_state.shape == (4, 16896, 6)
    assert gdp0.conv_state.dtype == torch.bfloat16
    assert gdp0.recurrent_state.shape == (4, 24, 64, 128)
    assert gdp0.recurrent_state.dtype == torch.float32

    mqa3 = pool.sparse_mqa(3)
    assert mqa3.fp8_kv_cache is True
    assert mqa3.key_cache.shape == (8, 64, 1, 256)
    assert mqa3.key_cache.dtype == torch.float8_e4m3fn
    assert mqa3.key_scales is not None and mqa3.key_scales.shape == (8, 64, 1, 2)
    assert mqa3.key_scales.dtype == torch.float32
    assert mqa3.index_k_cache is not None and mqa3.index_k_cache.shape == (8, 64 * 132)
    assert mqa3.index_k_cache.dtype == torch.uint8

    mtp_view = pool.mtp()
    assert mtp_view.fp8_kv_cache is False
    assert mtp_view.key_cache.shape == (8, 64, 1, 256)
    assert mtp_view.key_cache.dtype == torch.bfloat16
    assert mtp_view.key_scales is None and mtp_view.value_scales is None
    assert mtp_view.index_k_cache is not None and mtp_view.index_k_cache.shape == (8, 64 * 132)

    # Populate slot 1 + target page 1 + distinct shifted draft pages 2 (part 0) and 3 (part 1) for consumed=91.
    gdp0.conv_state[1].fill_(1.5)
    gdp0.recurrent_state[1].fill_(2.25)
    mqa3.key_cache[1].view(torch.uint8).fill_(77)
    mqa3.key_scales[1].fill_(0.5)
    mqa3.index_k_cache[1].fill_(33)
    mtp_view.key_cache[2].fill_(0.75)
    mtp_view.key_cache[3].fill_(1.25)

    page_tables_src = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    draft_tables_src = torch.tensor([[2, 3, 0, 1]], dtype=torch.int32, device=device)
    pool.snapshot_slots(
        [1],
        [2],
        page_tables=page_tables_src,
        draft_page_tables=draft_tables_src,
        consumed_tokens=[91],
    )

    # Reset live slot 1, then restore snapshot slot 2 into live slot 3 + target page 5 + draft pages 6 and 7.
    pool.init_slots([1])
    assert float(gdp0.conv_state[1].abs().max().item()) == 0.0
    assert float(gdp0.recurrent_state[1].abs().max().item()) == 0.0

    page_tables_dst = torch.tensor([[4, 5, 6, 7]], dtype=torch.int32, device=device)
    draft_tables_dst = torch.tensor([[6, 7, 4, 5]], dtype=torch.int32, device=device)
    pool.restore_slots(
        [2],
        [3],
        page_tables=page_tables_dst,
        draft_page_tables=draft_tables_dst,
        consumed_tokens=[91],
    )

    assert torch.equal(gdp0.conv_state[3], torch.full_like(gdp0.conv_state[3], 1.5))
    assert torch.equal(gdp0.recurrent_state[3], torch.full_like(gdp0.recurrent_state[3], 2.25))
    assert torch.equal(mqa3.key_cache[5].view(torch.uint8), torch.full_like(mqa3.key_cache[5].view(torch.uint8), 77))
    assert torch.equal(mqa3.key_scales[5], torch.full_like(mqa3.key_scales[5], 0.5))
    assert torch.equal(mqa3.index_k_cache[5], torch.full_like(mqa3.index_k_cache[5], 33))
    assert torch.equal(mtp_view.key_cache[6], torch.full_like(mtp_view.key_cache[6], 0.75))
    assert torch.equal(mtp_view.key_cache[7], torch.full_like(mtp_view.key_cache[7], 1.25))

    # Slot 0 remains immutable and rejected by lifecycle mutators.
    with pytest.raises(ValueError):
        pool.init_slots([0])

    base_addrs, slot_strides = pool.gdp_recurrent_address_tables()
    assert base_addrs.shape == (32,) and slot_strides.shape == (32,)
    assert int(base_addrs[0].item()) == gdp0.recurrent_state.data_ptr()
    assert int(slot_strides[0].item()) == gdp0.recurrent_state.stride(0)
    del pool
    _cleanup_cuda()


# ---------------------------------------------------------------------------
# 2. Real-checkpoint Block 0 (GDP + Dense FFN): prefill, decode, chunked, verify
# ---------------------------------------------------------------------------


def test_real_block0_gdp_prefill_decode_chunked_and_verify() -> None:
    snap = _snapshot_path()
    device = _cuda_device()
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config

    with Mistral5WeightLoader(manifest, device, shard=TensorParallelShard(0, 1), include_mtp=False) as loader:
        block0_w = loader.load_block(0, temporary=True)

    raw_mixer = load_raw_checkpoint_prefix(snap, "layers.0.", device=device)
    raw_ffn = load_raw_checkpoint_prefix(snap, "layers.1.", device=device)
    raw_attn = {k.removeprefix("attention."): v for k, v in raw_mixer.items() if k.startswith("attention.")}

    torch.manual_seed(17)
    x_full = torch.randn((32, cfg.dim), dtype=torch.bfloat16, device=device) * 0.5
    x_dec = torch.randn((5, cfg.dim), dtype=torch.bfloat16, device=device) * 0.5
    ref_out, ref_conv, ref_ssm = gdp_layer_ref(x_full, raw_attn, cfg.gdp, norm_eps=cfg.norm_eps)
    ref_dec_out, _, ref_dec_ssm = gdp_layer_ref(
        x_dec, raw_attn, cfg.gdp, norm_eps=cfg.norm_eps, conv_state=ref_conv, ssm_state=ref_ssm,
    )
    ref_v2_out, _, ref_v2_ssm = gdp_layer_ref(
        x_dec[:2], raw_attn, cfg.gdp, norm_eps=cfg.norm_eps, conv_state=ref_conv, ssm_state=ref_ssm,
    )

    pool = Mistral5StatePool.for_model(cfg, slots=4, pages=4, device=device, speculative_tokens=3)
    state = pool.gdp(0)

    arena = ScratchArena(device)
    meta_pre = GDPMetadata.allocate(1, device)
    scratch_pre = GDPScratch.allocate(32, cfg.dim, cfg.gdp, device)
    meta_c1 = GDPMetadata.allocate(1, device)
    scratch_c1 = GDPScratch.allocate(17, cfg.dim, cfg.gdp, device)
    meta_c2 = GDPMetadata.allocate(1, device)
    scratch_c2 = GDPScratch.allocate(15, cfg.dim, cfg.gdp, device)
    meta_dec = GDPMetadata.allocate(1, device)
    scratch_dec = GDPScratch.allocate(1, cfg.dim, cfg.gdp, device)
    meta_ver = GDPMetadata.allocate(1, device)
    scratch_ver = GDPScratch.allocate(4, cfg.dim, cfg.gdp, device)
    ver_records = GDPRecords.allocate(1, cfg.gdp.n_v_heads, 4, device)

    mini_weights = Mistral5Weights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((16, cfg.dim), dtype=torch.bfloat16, device=device),
        readout_logit=torch.zeros((3,), dtype=torch.float32, device=device),
        norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        lm_head=torch.zeros((16, cfg.dim), dtype=torch.bfloat16, device=device),
        blocks=(block0_w,),
        mtp=None,
        allocated_bytes=0,
    )
    meta_b0 = Mistral5Metadata.allocate(16, 1, 2, device, shared_page_table=True)
    ws_b0 = DecoderWorkspaces.create(device, stream_overlap=False)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        gdp_pre = PreparedGDP(
            block0_w.mixer, cfg.gdp, x_full, scratch_pre, state, meta_pre,
            mode="prefill", session=session, name="b0.gdp.pre", norm_eps=cfg.norm_eps, workspace=arena,
        )
        gdp_c1 = PreparedGDP(
            block0_w.mixer, cfg.gdp, x_full[:17].contiguous(), scratch_c1, state, meta_c1,
            mode="prefill", session=session, name="b0.gdp.c1", norm_eps=cfg.norm_eps, workspace=arena,
        )
        gdp_c2 = PreparedGDP(
            block0_w.mixer, cfg.gdp, x_full[17:].contiguous(), scratch_c2, state, meta_c2,
            mode="prefill", session=session, name="b0.gdp.c2", norm_eps=cfg.norm_eps, workspace=arena,
        )
        gdp_dec = PreparedGDP(
            block0_w.mixer, cfg.gdp, x_dec[:1].contiguous(), scratch_dec, state, meta_dec,
            mode="decode", session=session, name="b0.gdp.dec", norm_eps=cfg.norm_eps,
            max_width=1, workspace=arena,
        )
        gdp_ver = PreparedGDP(
            block0_w.mixer, cfg.gdp, x_dec[:4].contiguous(), scratch_ver, state, meta_ver,
            mode="verify", session=session, name="b0.gdp.ver", norm_eps=cfg.norm_eps,
            max_width=4, records=ver_records, workspace=arena,
        )
        dec_b0 = PreparedMistral5Decoder(
            mini_weights, pool, meta_b0, mode="prefill", session=session,
            workspace=ws_b0.main, moe_workspace=ws_b0.moe,
            stream_overlap=False, compute_logits=False, name="test.b0",
        )
        session.freeze()
        arena.finalize()
        arena.freeze()
        ws_b0.finalize()
        ws_b0.freeze()

        # (a) Full-sequence prefill (T=32) vs reference.
        pool.clear_for_preparation()
        meta_pre.query_start_loc.copy_(torch.tensor([0, 32], dtype=torch.int32, device=device))
        meta_pre.state_slot_ids[0] = 1
        meta_pre.state_is_fresh[0] = True
        meta_pre.initial_state_indices[0] = 0
        meta_pre.final_state_indices[0] = 1
        meta_pre.num_seqs[0] = 1
        meta_pre.num_tokens[0] = 32
        out_pre = gdp_pre(x_full).clone()

        cos_pre = _cosine(out_pre, ref_out)
        cos_ssm = _cosine(state.recurrent_state[1], ref_ssm)
        assert cos_pre > 0.9999, f"GDP prefill cosine={cos_pre}"
        assert cos_ssm > 0.9999, f"GDP prefill recurrent state cosine={cos_ssm}"
        torch.testing.assert_close(state.conv_state[1, :, :3], ref_conv, atol=2e-2, rtol=2e-2)

        # (b) Chunked prefill continuation: 17 + 15 tokens into slot 2 must match slot 1.
        meta_c1.query_start_loc.copy_(torch.tensor([0, 17], dtype=torch.int32, device=device))
        meta_c1.state_slot_ids[0] = 2
        meta_c1.state_is_fresh[0] = True
        meta_c1.initial_state_indices[0] = 0
        meta_c1.final_state_indices[0] = 2
        meta_c1.num_seqs[0] = 1
        meta_c1.num_tokens[0] = 17
        out_c1 = gdp_c1(x_full[:17].contiguous()).clone()

        meta_c2.query_start_loc.copy_(torch.tensor([0, 15], dtype=torch.int32, device=device))
        meta_c2.state_slot_ids[0] = 2
        meta_c2.state_is_fresh[0] = False
        meta_c2.initial_state_indices[0] = 2
        meta_c2.final_state_indices[0] = 2
        meta_c2.num_seqs[0] = 1
        meta_c2.num_tokens[0] = 15
        out_c2 = gdp_c2(x_full[17:].contiguous()).clone()

        out_chunked = torch.cat((out_c1, out_c2), dim=0)
        assert _cosine(out_chunked, out_pre) > 0.99995
        assert _cosine(state.recurrent_state[2], state.recurrent_state[1]) > 0.99995

        # (c) Snapshot slot 1 -> slot 3, then run 5 sequential decode steps on slot 1.
        pool.snapshot_slots([1], [3])
        dec_outs = []
        meta_dec.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
        meta_dec.state_slot_ids[0] = 1
        meta_dec.state_is_fresh[0] = False
        meta_dec.num_accepted_tokens[0] = 1
        meta_dec.initial_state_indices[0] = 1
        meta_dec.final_state_indices[0] = 1
        meta_dec.num_seqs[0] = 1
        meta_dec.num_tokens[0] = 1
        for step in range(5):
            dec_outs.append(gdp_dec(x_dec[step : step + 1].contiguous()).clone())
        dec_stacked = torch.cat(dec_outs, dim=0)
        assert _cosine(dec_stacked, ref_dec_out) > 0.9999
        assert _cosine(state.recurrent_state[1], ref_dec_ssm) > 0.9999

        # (d) Speculative verify 4 tokens on slot 3, then commit 2 accepted tokens.
        meta_ver.query_start_loc.copy_(torch.tensor([0, 4], dtype=torch.int32, device=device))
        meta_ver.state_slot_ids[0] = 3
        meta_ver.state_is_fresh[0] = False
        meta_ver.num_accepted_tokens[0] = 1
        meta_ver.initial_state_indices[0] = 3
        meta_ver.final_state_indices[0] = 3
        meta_ver.num_seqs[0] = 1
        meta_ver.num_tokens[0] = 4
        ver_out = gdp_ver(x_dec[:4].contiguous()).clone()
        assert _cosine(ver_out, dec_stacked[:4]) > 0.99995
        assert _cosine(ver_out[:2], ref_v2_out) > 0.9999
        gdp_ver.commit(
            source_state_indices=torch.tensor([3], dtype=torch.int64, device=device),
            accepted_lens=torch.tensor([2], dtype=torch.int32, device=device),
            num_seqs=torch.tensor([1], dtype=torch.int32, device=device),
        )
        assert _cosine(state.recurrent_state[3], ref_v2_ssm) > 0.9999

        # (e) Full Block 0 (GDP + Dense FFN) through PreparedMistral5Decoder vs fused_block_ref,
        # plus multi-layer GDP verify + commit_gdp_speculation hook verification.
        pool.clear_for_preparation()
        emb16 = torch.randn((16, cfg.dim), dtype=torch.bfloat16, device=device) * 0.4
        meta_b0.populate_single_sequence(list(range(16)), start_pos=0, state_slot=1)
        dec_b0.forward_embeddings(emb16)
        streams_ref = emb16.unsqueeze(1).expand(-1, 3, -1).contiguous()
        streams_ref, _ = fused_block_ref(streams_ref, block0_w.spec, raw_mixer, raw_ffn, cfg)
        cos_b0 = _cosine(dec_b0.scratch.streams, streams_ref)
        assert cos_b0 > 0.999, f"Block 0 fused_block_ref cosine={cos_b0}"

    # Verify PreparedMistral5Decoder(mode="verify") + commit_gdp_speculation across blocks 0 & 1.
    with Mistral5WeightLoader(manifest, device, shard=TensorParallelShard(0, 1), include_mtp=False) as loader:
        block1_w = loader.load_block(1, temporary=True)
    two_block_weights = Mistral5Weights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((16, cfg.dim), dtype=torch.bfloat16, device=device),
        readout_logit=torch.zeros((3,), dtype=torch.float32, device=device),
        norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        lm_head=torch.zeros((16, cfg.dim), dtype=torch.bfloat16, device=device),
        blocks=(block0_w, block1_w),
        mtp=None,
        allocated_bytes=0,
    )
    meta_2d = Mistral5Metadata.allocate(1, 1, 2, device, shared_page_table=False)
    meta_2v = Mistral5Metadata.allocate(4, 1, 2, device, shared_page_table=False)
    ws_2 = DecoderWorkspaces.create(device, stream_overlap=False)
    multi_rec = GDPMultiLayerRecords.allocate(2, 1, cfg.gdp.n_v_heads, 4, device)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        dec_2d = PreparedMistral5Decoder(
            two_block_weights, pool, meta_2d, mode="decode", session=session,
            workspace=ws_2.main, moe_workspace=ws_2.moe,
            stream_overlap=False, compute_logits=False, name="test.b01.dec",
        )
        dec_2v = PreparedMistral5Decoder(
            two_block_weights, pool, meta_2v, mode="verify", session=session,
            workspace=ws_2.main, moe_workspace=ws_2.moe,
            stream_overlap=False, max_width=4, gdp_records=multi_rec,
            compute_logits=False, name="test.b01.ver",
        )
        session.freeze()
        ws_2.finalize()
        ws_2.freeze()

        pool.clear_for_preparation()
        emb5 = torch.randn((5, cfg.dim), dtype=torch.bfloat16, device=device) * 0.4
        # Prime slot 1 with token 0, snapshot slot 1 -> slot 2, then compare 2 sequential decode steps
        # against 4-token speculative verify + multi-layer commit of 2 accepted tokens.
        meta_2d.populate_single_sequence([0], start_pos=0, state_slot=1, fresh=True, initial_state_slot=1)
        dec_2d.forward_embeddings(emb5[0:1].contiguous())
        pool.snapshot_slots([1], [2])

        for step in (1, 2):
            meta_2d.populate_single_sequence([step], start_pos=step, state_slot=1, fresh=False)
            dec_2d.forward_embeddings(emb5[step : step + 1].contiguous())

        meta_2v.populate_single_sequence([1, 2, 3, 4], start_pos=1, state_slot=2, fresh=False)
        dec_2v.forward_embeddings(emb5[1:5].contiguous())
        dec_2v.commit_gdp_speculation(
            source_state_indices=torch.tensor([2], dtype=torch.int64, device=device),
            accepted_lens=torch.tensor([2], dtype=torch.int32, device=device),
            num_seqs=torch.tensor([1], dtype=torch.int32, device=device),
        )
        for bidx in (0, 1):
            assert _cosine(pool.gdp(bidx).recurrent_state[2], pool.gdp(bidx).recurrent_state[1]) > 0.9999

    del dec_2d, dec_2v, two_block_weights, block1_w, dec_b0, mini_weights, block0_w, raw_mixer, raw_ffn, pool
    _cleanup_cuda()


# ---------------------------------------------------------------------------
# 3. Real-checkpoint Block 3 (Sparse MQA + FP8 KV + DSA + Shortcut Latent MoE)
# ---------------------------------------------------------------------------


def test_real_block3_sparse_mqa_dsa_moe_and_long_context() -> None:
    snap = _snapshot_path()
    device = _cuda_device()
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config

    with Mistral5WeightLoader(manifest, device, shard=TensorParallelShard(0, 1), include_mtp=False) as loader:
        block3_w = loader.load_block(3, prepare_b12x=True, temporary=True)
    raw_b3 = load_raw_checkpoint_prefix(snap, "layers.5.", device=device)
    raw_attn = {k.removeprefix("attention."): v for k, v in raw_b3.items() if k.startswith("attention.")}
    raw_idx = {k.removeprefix("indexer."): v for k, v in raw_attn.items() if k.startswith("indexer.")}

    torch.manual_seed(31)
    x32 = torch.randn((32, cfg.dim), dtype=torch.bfloat16, device=device) * 0.4
    x_sc32 = torch.randn((32, cfg.dim), dtype=torch.bfloat16, device=device) * 0.4
    x36 = torch.cat((x32, torch.randn((4, cfg.dim), dtype=torch.bfloat16, device=device) * 0.4), dim=0)
    emb16 = torch.randn((16, cfg.dim), dtype=torch.bfloat16, device=device) * 0.4

    pool = Mistral5StatePool.for_model(cfg, slots=2, pages=40, device=device)
    cache3 = pool.sparse_mqa(3)

    arena_mqa = ScratchArena(device)
    meta_pre = SparseMQAMetadata.allocate(32, 1, 40, device, shared_page_table=True)
    scratch_pre = SparseMQAScratch.allocate(32, cfg, device)
    meta_dec = SparseMQAMetadata.allocate(1, 1, 40, device, shared_page_table=False)
    scratch_dec = SparseMQAScratch.allocate(1, cfg, device)

    arena_moe = ScratchArena(device)
    moe_scratch = LatentMoEScratch.allocate(32, cfg.dim, cfg.moe, device)
    valid_32 = torch.tensor([32], dtype=torch.int32, device=device)

    mini_weights = Mistral5Weights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((16, cfg.dim), dtype=torch.bfloat16, device=device),
        readout_logit=torch.zeros((3,), dtype=torch.float32, device=device),
        norm=torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device),
        lm_head=torch.zeros((16, cfg.dim), dtype=torch.bfloat16, device=device),
        blocks=(block3_w,),
        mtp=None,
        allocated_bytes=0,
    )
    meta_ser = Mistral5Metadata.allocate(16, 1, 2, device, shared_page_table=True)
    ws_ser = DecoderWorkspaces.create(device, stream_overlap=False)
    meta_ovl = Mistral5Metadata.allocate(16, 1, 2, device, shared_page_table=True)
    ws_ovl = DecoderWorkspaces.create(device, stream_overlap=True)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        mqa_pre = PreparedSparseMQA(
            block3_w.mixer, cfg, x32, scratch_pre, cache3, meta_pre,
            mode="prefill", session=session, name="b3.mqa.pre", workspace=arena_mqa,
        )
        mqa_dec = PreparedSparseMQA(
            block3_w.mixer, cfg, x32[:1].contiguous(), scratch_dec, cache3, meta_dec,
            mode="decode", session=session, name="b3.mqa.dec", workspace=arena_mqa,
        )
        moe_op = PreparedLatentMoE(
            block3_w.ffn, cfg.moe, x_sc32, x32, moe_scratch,
            session=session, name="b3.moe", routed_workspace=arena_moe,
            clamp_scale=cfg.squared_relu_tanh_clamp_scale, norm_eps=cfg.norm_eps,
            num_valid_tokens=valid_32,
        )
        dec_ser = PreparedMistral5Decoder(
            mini_weights, pool, meta_ser, mode="prefill", session=session,
            workspace=ws_ser.main, moe_workspace=ws_ser.moe,
            stream_overlap=False, compute_logits=False, name="b3.serial",
        )
        dec_ovl = PreparedMistral5Decoder(
            mini_weights, pool, meta_ovl, mode="prefill", session=session,
            workspace=ws_ovl.main, moe_workspace=ws_ovl.moe,
            stream_overlap=True, compute_logits=False, name="b3.overlap",
        )
        session.freeze()
        arena_mqa.finalize()
        arena_mqa.freeze()
        arena_moe.finalize()
        arena_moe.freeze()
        ws_ser.finalize()
        ws_ser.freeze()
        ws_ovl.finalize()
        ws_ovl.freeze()

        # (a) Isolated Sparse MQA + FP8 block-128 KV + DSA: prefill (32) + decode (32..35) vs reference.
        pool.clear_for_preparation()
        ref_mqa36, _ = sparse_mqa_layer_ref(x36, raw_attn, cfg)

        meta_pre.page_table[0, 0] = 0
        meta_pre.request_ids.zero_()
        meta_pre.positions.copy_(torch.arange(32, dtype=torch.int64, device=device))
        meta_pre.slots.copy_(torch.arange(32, dtype=torch.int64, device=device))
        meta_pre.cache_lengths.copy_(torch.arange(1, 33, dtype=torch.int32, device=device))
        out_mqa_pre = mqa_pre(x36[:32].contiguous()).clone()
        assert _cosine(out_mqa_pre, ref_mqa36[:32]) > 0.998

        dec_outs = []
        for step in range(32, 36):
            meta_dec.page_table[0, 0] = 0
            meta_dec.token_page_table[0, 0] = 0
            meta_dec.request_ids[0] = 0
            meta_dec.positions[0] = step
            meta_dec.slots[0] = step
            meta_dec.cache_lengths[0] = step + 1
            dec_outs.append(mqa_dec(x36[step : step + 1].contiguous()).clone())
        out_mqa_dec = torch.cat(dec_outs, dim=0)
        assert _cosine(out_mqa_dec, ref_mqa36[32:]) > 0.998

        # (b) Long-context (>2048 tokens) sparse selection & decode check (L=2304, topk=2048).
        pool.clear_for_preparation()
        long_len = 2304  # 36 pages of 64 tokens (> 2048 topk threshold)
        x_long = torch.randn((long_len, cfg.dim), dtype=torch.bfloat16, device=device) * 0.3
        meta_pre.page_table[0, :36].copy_(torch.arange(36, dtype=torch.int32, device=device))
        for start in range(0, long_len, 32):
            pos = torch.arange(start, start + 32, dtype=torch.int64, device=device)
            meta_pre.positions.copy_(pos)
            meta_pre.slots.copy_(pos)
            meta_pre.cache_lengths.copy_((pos + 1).to(torch.int32))
            mqa_pre(x_long[start : start + 32].contiguous())

        x_q_long = torch.randn((1, cfg.dim), dtype=torch.bfloat16, device=device) * 0.3
        meta_dec.page_table[0, :37].copy_(torch.arange(37, dtype=torch.int32, device=device))
        meta_dec.token_page_table[0, :37].copy_(torch.arange(37, dtype=torch.int32, device=device))
        meta_dec.request_ids[0] = 0
        meta_dec.positions[0] = long_len
        meta_dec.slots[0] = long_len
        meta_dec.cache_lengths[0] = long_len + 1
        out_long_dec = mqa_dec(x_q_long).clone()
        assert mqa_dec.last_selected_positions is not None
        sel_long = mqa_dec.last_selected_positions[0].clone()
        assert sel_long.shape == (2048,)
        assert int((sel_long >= 0).sum().item()) == 2048
        assert int(sel_long.max().item()) <= long_len

        x_long_all = torch.cat((x_long, x_q_long), dim=0)
        ref_topk_long, _ = dsa_indexer_ref(x_long_all, raw_idx, cfg.dsa)
        recall = len(set(ref_topk_long[-1].cpu().tolist()) & set(sel_long.cpu().tolist())) / 2048.0
        assert recall > 0.99, f"Long-context (>2048) DSA top-2048 recall={recall:.4f}"

        same_topk = ref_topk_long.clone()
        same_topk[-1] = sel_long
        ref_long_same, _ = sparse_mqa_layer_ref(
            x_long_all, raw_attn, cfg, has_indexer=False, topk_indices=same_topk,
        )
        assert _cosine(out_long_dec[0], ref_long_same[-1]) > 0.997

        # (c) Isolated Shortcut Latent MoE (W4A8 clamped_relu2 + MXFP8 shared) vs latent_moe_ref.
        routed_out, shared_out = moe_op(x_sc32, x32)
        ref_routed, ref_shared = latent_moe_ref(
            x32, x_sc32, raw_b3, cfg.moe,
            clamp_scale=cfg.squared_relu_tanh_clamp_scale, norm_eps=cfg.norm_eps,
        )
        assert _cosine(routed_out, ref_routed) > 0.995, f"Routed MoE cosine={_cosine(routed_out, ref_routed)}"
        assert _cosine(shared_out, ref_shared) > 0.999, f"Shared MLP cosine={_cosine(shared_out, ref_shared)}"

        # (d) Full Block 3 side-stream overlap (stream_overlap=True) vs serial (stream_overlap=False) & reference.
        pool.clear_for_preparation()
        meta_ser.populate_single_sequence(list(range(16)), start_pos=0, state_slot=1)
        dec_ser.forward_embeddings(emb16)
        streams_ser = dec_ser.scratch.streams.clone()

        pool.clear_for_preparation()
        meta_ovl.populate_single_sequence(list(range(16)), start_pos=0, state_slot=1)
        dec_ovl.forward_embeddings(emb16)
        streams_ovl = dec_ovl.scratch.streams.clone()

        assert _cosine(streams_ovl, streams_ser) > 0.999999
        assert float((streams_ovl - streams_ser).abs().max().item()) <= 1e-2

        streams_ref = emb16.unsqueeze(1).expand(-1, 3, -1).contiguous()
        streams_ref, _ = fused_block_ref(streams_ref, block3_w.spec, raw_b3, raw_b3, cfg)
        assert _cosine(streams_ovl, streams_ref) > 0.998

    dec_ser.close()
    dec_ovl.close()
    del dec_ser, dec_ovl, mini_weights, moe_op, mqa_pre, mqa_dec, block3_w, raw_b3, pool
    _cleanup_cuda()


# ---------------------------------------------------------------------------
# 4. Full 40-block real-checkpoint backbone: generation, chunked prefill, CUDA graph, VRAM
# ---------------------------------------------------------------------------


def test_full_40_block_backbone_prefill_decode_chunked_graph_and_vram() -> None:
    snap = _snapshot_path()
    device = _cuda_device()
    _cleanup_cuda()
    torch.cuda.reset_peak_memory_stats(device)

    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config
    tokenizer = TekkenOracle(snap / "tekken.json")

    prompt = "The capital of France is"
    prompt_ids = [tokenizer.special_to_id["<s>"], *tokenizer.encode(prompt)]
    prompt_len = len(prompt_ids)
    assert 4 <= prompt_len <= 32

    weights = Mistral5Weights.load(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        include_mtp=False,
        prepare_b12x_moe=True,
    )
    torch.cuda.synchronize(device)
    vram_after_weights = torch.cuda.memory_allocated(device)

    pool = Mistral5StatePool.for_model(cfg, slots=4, pages=16, device=device, include_mtp=False)
    vram_after_pool = torch.cuda.memory_allocated(device)

    prefill_cap = 32
    meta_pre = Mistral5Metadata.allocate(prefill_cap, 1, 16, device, shared_page_table=True, logit_rows=1)
    meta_dec = Mistral5Metadata.allocate(1, 1, 16, device, shared_page_table=False)
    meta_ser = Mistral5Metadata.allocate(prefill_cap, 1, 16, device, shared_page_table=True, logit_rows=1)

    ws_pre = DecoderWorkspaces.create(device, stream_overlap=True)
    ws_dec = DecoderWorkspaces.create(device, stream_overlap=True)
    ws_ser = DecoderWorkspaces.create(device, stream_overlap=False)

    from hyperflare_recipes.components import side_streams

    tasks_before = set(side_streams._TASKS)
    dec_prefill = dec_decode = dec_serial = None
    try:
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            dec_prefill = PreparedMistral5Decoder(
                weights, pool, meta_pre, mode="prefill", session=session,
                workspace=ws_pre.main, moe_workspace=ws_pre.moe,
                stream_overlap=True, compute_logits=True, name="m5.prefill",
            )
            dec_decode = PreparedMistral5Decoder(
                weights, pool, meta_dec, mode="decode", session=session,
                workspace=ws_dec.main, moe_workspace=ws_dec.moe,
                stream_overlap=True, compute_logits=True, name="m5.decode",
            )
            dec_serial = PreparedMistral5Decoder(
                weights, pool, meta_ser, mode="prefill", session=session,
                workspace=ws_ser.main, moe_workspace=ws_ser.moe,
                stream_overlap=False, compute_logits=True, name="m5.serial",
            )
            session.freeze()
            ws_pre.finalize()
            ws_pre.freeze()
            ws_dec.finalize()
            ws_dec.freeze()
            ws_ser.finalize()
            ws_ser.freeze()

            torch.cuda.synchronize(device)
            vram_after_prepare = torch.cuda.memory_allocated(device)

            # Verify auto MXFP8 gating and dead-store skipping across decode (M=1) and prefill (M=32).
            assert all(not b.mixer_emit_mxfp8 and not b.ffn_emit_mxfp8 for b in dec_decode.blocks)
            assert all(not b.next_emit_mixer_mxfp8 for b in dec_decode.blocks)
            for b in dec_decode.blocks:
                assert b.end_write_next_read.grid == (1, 1, 1)
                if b.spec.is_sparse_mqa:
                    assert b.mixer.proj_qkv.encoded is None
                    assert b.mixer.proj_qkv.plan.prepared.selection.config.mode == "a16"
                if b.spec.has_ffn:
                    assert b.mixer_write_ffn_read is not None
                    assert b.mixer_write_ffn_read.store_normed_1 is True
                    assert b.mixer_write_ffn_read.emit_mxfp8_1 is False
                    assert b.mixer_write_ffn_read.grid == (1, 1, 1)
                    ffn_w1 = b.dense_ffn.w1 if b.spec.is_dense_ffn else b.moe.shared_mlp.w1
                    assert ffn_w1.encoded is None
                    assert ffn_w1.plan.prepared.selection.config.mode == "a16"

            for idx_b, b in enumerate(dec_prefill.blocks):
                if b.spec.is_sparse_mqa:
                    assert b.mixer_emit_mxfp8 is True
                    assert b.mixer.proj_qkv.encoded is not None
                    if idx_b > 0:
                        prev_end = dec_prefill.blocks[idx_b - 1].end_write_next_read
                        assert prev_end.emit_mxfp8_1 is True and prev_end.store_normed_1 is True
                if b.spec.has_ffn:
                    assert b.ffn_emit_mxfp8 is True
                    assert b.mixer_write_ffn_read is not None
                    assert b.mixer_write_ffn_read.emit_mxfp8_1 is True
                    assert b.mixer_write_ffn_read.store_normed_1 is False

            # (a) Prefill + 5 greedy decode steps with stream_overlap=True.
            # Poison scratch.ffn_in with NaN before prefill to confirm store_normed_1=False
            # neither writes nor reads scratch.ffn_in on the fused MXFP8 FFN path.
            pool.clear_for_preparation()
            dec_prefill.scratch.ffn_in.fill_(float("nan"))
            meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=1)
            logits_pre, _ = dec_prefill()
            assert torch.isnan(dec_prefill.scratch.ffn_in).all(), "Fused MXFP8 FFN path unexpectedly wrote ffn_in"
            assert logits_pre is not None and logits_pre.dtype == torch.float32
            assert logits_pre.shape == (1, cfg.vocab_size)
            assert torch.isfinite(logits_pre).all()

            generated: list[int] = [int(logits_pre[0].argmax().item())]
            first_logits_ovl = logits_pre[0].clone()
            pos = prompt_len
            for _ in range(4):
                meta_dec.populate_single_sequence([generated[-1]], start_pos=pos, state_slot=1, fresh=False)
                logits_step, _ = dec_decode()
                assert logits_step is not None and torch.isfinite(logits_step).all()
                generated.append(int(logits_step[0].argmax().item()))
                pos += 1

            decoded_text = tokenizer.decode(generated)
            assert "Paris" in decoded_text, f"Expected coherent Paris completion for {prompt!r}, got {decoded_text!r}"

            # (b) Verify stream_overlap=True vs stream_overlap=False across all 40 blocks.
            pool.clear_for_preparation()
            meta_ser.populate_single_sequence(prompt_ids, start_pos=0, state_slot=2)
            logits_ser, _ = dec_serial()
            assert logits_ser is not None
            assert int(logits_ser[0].argmax().item()) == generated[0]
            cos_ovl_vs_ser = _cosine(first_logits_ovl, logits_ser[0])
            # 28 dynamic MoE layers accumulate via non-deterministic atomics (~0.9995 across identical serial runs).
            assert cos_ovl_vs_ser > 0.998, f"40-block overlap vs serial logit cosine={cos_ovl_vs_ser}"

            # (c) Verify chunked prefill continuation matches single-shot prefill.
            split = prompt_len // 2
            pool.clear_for_preparation()
            meta_pre.populate_single_sequence(prompt_ids[:split], start_pos=0, state_slot=3, fresh=True)
            dec_prefill()
            meta_pre.populate_single_sequence(prompt_ids[split:], start_pos=split, state_slot=3, fresh=False)
            logits_chunked, _ = dec_prefill()
            assert logits_chunked is not None
            assert int(logits_chunked[0].argmax().item()) == generated[0]
            cos_chunked = _cosine(first_logits_ovl, logits_chunked[0])
            assert cos_chunked > 0.998, f"40-block chunked prefill logit cosine={cos_chunked}"

            # (d) CUDA graph capture and replay for prefill & decode with zero dynamic allocations.
            pool.clear_for_preparation()
            meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=1)
            pre_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(pre_graph):
                dec_prefill()
            torch.cuda.synchronize(device)

            pool.clear_for_preparation()
            meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=1)
            allocs_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            pre_graph.replay()
            torch.cuda.synchronize(device)
            allocs_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert allocs_after == allocs_before, "Prefill CUDA graph replay performed dynamic allocations"
            assert int(dec_prefill.scratch.logits[0].argmax().item()) == generated[0]
            cos_graph_pre = _cosine(dec_prefill.scratch.logits[0], first_logits_ovl)
            assert cos_graph_pre > 0.998, f"Prefill graph replay logit cosine={cos_graph_pre}"

            meta_dec.populate_single_sequence([generated[0]], start_pos=prompt_len, state_slot=1, fresh=False)
            dec_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(dec_graph):
                dec_decode()
            torch.cuda.synchronize(device)

            pool.clear_for_preparation()
            meta_pre.populate_single_sequence(prompt_ids, start_pos=0, state_slot=1)
            pre_graph.replay()
            meta_dec.populate_single_sequence([generated[0]], start_pos=prompt_len, state_slot=1, fresh=False)
            allocs_before_dec = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            dec_graph.replay()
            torch.cuda.synchronize(device)
            allocs_after_dec = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert allocs_after_dec == allocs_before_dec, "Decode CUDA graph replay performed dynamic allocations"
            assert int(dec_decode.scratch.logits[0].argmax().item()) == generated[1]

            vram_peak = torch.cuda.max_memory_allocated(device)
            vram_reserved = torch.cuda.memory_reserved(device)
            mib = 1024**2
            gib = 1024**3
            print(
                f"\n[Mistral 5 40-block TP1 GPU 0] prompt={prompt!r} -> generated={decoded_text!r} "
                f"(ids={generated}, overlap_vs_serial_cos={cos_ovl_vs_ser:.7f}, chunked_cos={cos_chunked:.6f})\n"
                f"  weights:  {vram_after_weights / gib:.2f} GiB ({vram_after_weights / mib:.1f} MiB)\n"
                f"  pool:     {(vram_after_pool - vram_after_weights) / mib:.1f} MiB\n"
                f"  prep+ws:  {(vram_after_prepare - vram_after_pool) / mib:.1f} MiB "
                f"(pre_ws={ws_pre.total_bytes / mib:.1f} MiB, dec_ws={ws_dec.total_bytes / mib:.1f} MiB)\n"
                f"  peak:     {vram_peak / gib:.2f} GiB, reserved: {vram_reserved / gib:.2f} GiB"
            )
            del pre_graph, dec_graph
    finally:
        for dec in (dec_prefill, dec_decode, dec_serial):
            if dec is not None:
                dec.close()
        assert set(side_streams._TASKS) == tasks_before
        dec = None
        dec_prefill = dec_decode = dec_serial = None
        session = None
        ws_pre = ws_dec = ws_ser = None
        weights = pool = None
        _cleanup_cuda()
        assert torch.cuda.memory_allocated(device) < 1 << 30, "decoder.close() failed to release pinned GPU weights"


# ---------------------------------------------------------------------------
# 5. TP2 sharding parity for GDP, Sparse MQA + DSA, and Shortcut Latent MoE
# ---------------------------------------------------------------------------


def test_tp2_sharded_gdp_sparse_mqa_and_latent_moe_parity() -> None:
    snap = _snapshot_path()
    device = _cuda_device()
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config

    raw_b0 = load_raw_checkpoint_prefix(snap, "layers.0.", device=device)
    raw_b0_attn = {k.removeprefix("attention."): v for k, v in raw_b0.items() if k.startswith("attention.")}
    raw_b3 = load_raw_checkpoint_prefix(snap, "layers.5.", device=device)
    raw_b3_attn = {k.removeprefix("attention."): v for k, v in raw_b3.items() if k.startswith("attention.")}

    torch.manual_seed(55)
    x16 = torch.randn((16, cfg.dim), dtype=torch.bfloat16, device=device) * 0.4
    x_sc16 = torch.randn((16, cfg.dim), dtype=torch.bfloat16, device=device) * 0.4

    ref_gdp, _, _ = gdp_layer_ref(x16, raw_b0_attn, cfg.gdp, norm_eps=cfg.norm_eps)
    ref_mqa, _ = sparse_mqa_layer_ref(x16, raw_b3_attn, cfg)
    ref_routed, ref_shared = latent_moe_ref(
        x16, x_sc16, raw_b3, cfg.moe,
        clamp_scale=cfg.squared_relu_tanh_clamp_scale, norm_eps=cfg.norm_eps,
    )

    gdp_partials: list[torch.Tensor] = []
    mqa_partials: list[torch.Tensor] = []
    moe_latent_partials: list[torch.Tensor] = []
    shared_partials: list[torch.Tensor] = []
    finish_norm_up: tuple[PreparedLatentMoE, torch.Tensor] | None = None

    for rank in (0, 1):
        shard = TensorParallelShard(rank, 2)
        with Mistral5WeightLoader(manifest, device, shard=shard, include_mtp=False) as loader:
            b0_w = loader.load_block(0, temporary=True)
            b3_w = loader.load_block(3, prepare_b12x=True, temporary=True)

        pool = Mistral5StatePool.for_model(cfg, slots=2, pages=4, device=device, shard=shard)
        assert pool.gdp(0).conv_state.shape == (2, 16896 // 2, 3)
        assert pool.gdp(0).recurrent_state.shape == (2, 24 // 2, 64, 128)
        assert pool.sparse_mqa(3).key_cache.shape == (4, 64, 1, 256)

        arena = ScratchArena(device)
        gdp_meta = GDPMetadata.allocate(1, device)
        gdp_scratch = GDPScratch.allocate(16, cfg.dim, cfg.gdp, device, world_size=2)
        mqa_meta = SparseMQAMetadata.allocate(16, 1, 4, device, shared_page_table=True)
        mqa_scratch = SparseMQAScratch.allocate(16, cfg, device, world_size=2)
        moe_scratch = LatentMoEScratch.allocate(16, cfg.dim, cfg.moe, device, world_size=2)
        valid_16 = torch.tensor([16], dtype=torch.int32, device=device)

        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            gdp_op = PreparedGDP(
                b0_w.mixer, cfg.gdp, x16, gdp_scratch, pool.gdp(0), gdp_meta,
                mode="prefill", session=session, name=f"tp2.r{rank}.gdp", norm_eps=cfg.norm_eps,
                workspace=arena,
            )
            mqa_op = PreparedSparseMQA(
                b3_w.mixer, cfg, x16, mqa_scratch, pool.sparse_mqa(3), mqa_meta,
                mode="prefill", session=session, name=f"tp2.r{rank}.mqa", workspace=arena,
            )
            moe_op = PreparedLatentMoE(
                b3_w.ffn, cfg.moe, x_sc16, x16, moe_scratch,
                session=session, name=f"tp2.r{rank}.moe", routed_workspace=arena,
                clamp_scale=cfg.squared_relu_tanh_clamp_scale, norm_eps=cfg.norm_eps,
                num_valid_tokens=valid_16,
            )
            session.freeze()
            arena.finalize()
            arena.freeze()

            pool.clear_for_preparation()
            gdp_meta.query_start_loc.copy_(torch.tensor([0, 16], dtype=torch.int32, device=device))
            gdp_meta.state_slot_ids[0] = 1
            gdp_meta.state_is_fresh[0] = True
            gdp_meta.initial_state_indices[0] = 0
            gdp_meta.final_state_indices[0] = 1
            gdp_meta.num_seqs[0] = 1
            gdp_meta.num_tokens[0] = 16
            gdp_partials.append(gdp_op(x16).float().clone())

            mqa_meta.page_table[0, 0] = 0
            mqa_meta.request_ids.zero_()
            mqa_meta.positions.copy_(torch.arange(16, dtype=torch.int64, device=device))
            mqa_meta.slots.copy_(torch.arange(16, dtype=torch.int64, device=device))
            mqa_meta.cache_lengths.copy_(torch.arange(1, 17, dtype=torch.int32, device=device))
            mqa_partials.append(mqa_op(x16).float().clone())

            moe_latent_partials.append(moe_op.run_routed_local(x_sc16).float().clone())
            shared_partials.append(moe_op.run_shared(x16).float().clone())
            if rank == 1:
                summed_latent = (moe_latent_partials[0] + moe_latent_partials[1]).to(torch.bfloat16)
                routed_tp2 = moe_op.finish_routed(summed_latent).clone()
                finish_norm_up = (moe_op, routed_tp2)

        del b0_w, b3_w, pool
        _cleanup_cuda()

    assert finish_norm_up is not None
    _, routed_tp2 = finish_norm_up
    assert _cosine(gdp_partials[0] + gdp_partials[1], ref_gdp) > 0.9999
    assert _cosine(mqa_partials[0] + mqa_partials[1], ref_mqa) > 0.998
    assert _cosine(routed_tp2, ref_routed) > 0.995
    assert _cosine(shared_partials[0] + shared_partials[1], ref_shared) > 0.999

    del raw_b0, raw_b3
    _cleanup_cuda()


def test_mxfp8_gdp_quantize_and_prepared_gdp_modes_cuda() -> None:
    """MXFP8 GDP weights match BF16 across prefill (fused encoded), decode, verify+commit, a16, and functional()."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
    from hyperflare_recipes.recipes.mistral5.gdp import (
        GDPMetadata,
        GDPRecords,
        GDPScratch,
        PreparedGDP,
    )
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool
    from hyperflare_recipes.recipes.mistral5.weights import GDPWeights
    from hyperflare_recipes.recipes.mistral5.wide_residual import (
        PreparedWideWriteDualRead,
        allocate_mxfp8_activation,
    )

    device = _cuda_device()
    _cleanup_cuda()

    dim = 256
    n_heads = 4
    qk_dim = 128
    v_dim = 64
    num_hh = 2
    cfg = Mistral5Config.from_dict(
        {
            "dim": dim,
            "n_layers": 2,
            "head_dim": 128,
            "hidden_dim": 256,
            "n_heads": 4,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 256,
            "tied_embeddings": False,
            "max_position_embeddings": 1024,
            "nope": "nope",
            "hybrid_layer_pattern": "M*",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": n_heads,
                "n_v_heads": n_heads,
                "qk_head_dim": qk_dim,
                "v_head_dim": v_dim,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": num_hh,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 64,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,full",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 0,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
        }
    )
    gdp_cfg = cfg.gdp
    q_dim = n_heads * qk_dim
    k_dim = n_heads * num_hh * qk_dim
    v_dim_tot = n_heads * num_hh * v_dim
    out_dim = n_heads * v_dim
    beta_dim = n_heads * num_hh

    # Verify non-128-aligned allocate_mxfp8_activation zero-initializes scale_mma M-tail pad rows.
    act_32 = allocate_mxfp8_activation(32, dim, device)
    assert bool((act_32.scale_mma == 0).all().item())
    # Verify GDPScratch.rows slices gated_mx at offset zero when present.
    s_check = GDPScratch.allocate(32, dim, gdp_cfg, device, include_mxfp8_gated=True, include_bf16_gated=False)
    assert s_check.gated is None and s_check.gated_mx is not None
    s_sub = s_check.rows(16)
    assert s_sub.gated is None and s_sub.gated_mx is not None
    assert s_sub.gated_mx.values.shape == (16, out_dim)
    assert s_sub.gated_mx.values.data_ptr() == s_check.gated_mx.values.data_ptr()
    assert s_sub.gated_mx.scale_mma.data_ptr() == s_check.gated_mx.scale_mma.data_ptr()

    torch.manual_seed(7)
    wqkv_bf = torch.randn((q_dim + k_dim + v_dim_tot + out_dim, dim), device=device, dtype=torch.bfloat16) * 0.05
    wdb_bf = torch.randn((n_heads + beta_dim, dim), device=device, dtype=torch.bfloat16) * 0.05
    wo_bf = torch.randn((dim, out_dim), device=device, dtype=torch.bfloat16) * 0.05
    conv1d = torch.randn((q_dim + k_dim + v_dim_tot, 4), device=device, dtype=torch.bfloat16) * 0.1
    a_log = torch.full((n_heads,), -1.0, device=device, dtype=torch.float32)
    dt_bias = torch.zeros((n_heads,), device=device, dtype=torch.float32)
    o_norm = torch.ones((out_dim,), device=device, dtype=torch.bfloat16)

    wqkv_mx = quantize_bf16_linear_as_mxfp8(wqkv_bf, allocate=None, rows_per_chunk=1024)
    wo_mx = quantize_bf16_linear_as_mxfp8(wo_bf, allocate=None, rows_per_chunk=1024)
    wo_mx_no_rows = quantize_bf16_linear_as_mxfp8(wo_bf, allocate=None, rows_per_chunk=1024, retain_scale_rows=False)
    assert wqkv_mx.weight.scale_rows is not None
    assert wo_mx_no_rows.weight.scale_rows is None

    with pytest.raises(ValueError, match="64-aligned"):
        quantize_bf16_linear_as_mxfp8(
            torch.randn((32, 128), device=device, dtype=torch.bfloat16),
            allocate=None,
            rows_per_chunk=1024,
        )

    w_bf = GDPWeights(
        wqkv_gate=wqkv_bf, w_decay_beta=wdb_bf, wo=wo_bf, conv1d=conv1d,
        A_log=a_log, dt_bias=dt_bias, o_norm=o_norm,
        q_dim=q_dim, k_dim=k_dim, v_dim=v_dim_tot, output_dim=out_dim, local_heads=n_heads,
    )
    w_mx = GDPWeights(
        wqkv_gate=wqkv_mx, w_decay_beta=wdb_bf, wo=wo_mx, conv1d=conv1d,
        A_log=a_log, dt_bias=dt_bias, o_norm=o_norm,
        q_dim=q_dim, k_dim=k_dim, v_dim=v_dim_tot, output_dim=out_dim, local_heads=n_heads,
    )

    streams = torch.randn((32, 3, dim), device=device, dtype=torch.bfloat16) * 0.3
    x_pre = torch.empty((32, dim), device=device, dtype=torch.bfloat16)
    x_dec = torch.randn((1, dim), device=device, dtype=torch.bfloat16) * 0.4
    x_ver = torch.randn((4, dim), device=device, dtype=torch.bfloat16) * 0.4
    read_logit = torch.zeros((3,), device=device, dtype=torch.float32)
    norm_w = torch.ones((dim,), device=device, dtype=torch.bfloat16)

    def _run_suite(
        weights_obj: GDPWeights,
        *,
        is_mx: bool,
        make_functional: bool = False,
        activation_mode: str = "auto",
    ):
        pool = Mistral5StatePool.for_model(cfg, slots=4, pages=4, device=device, speculative_tokens=3)
        meta_pre = GDPMetadata.allocate(2, device)
        meta_dec = GDPMetadata.allocate(2, device)
        meta_ver = GDPMetadata.allocate(2, device)
        recs = GDPRecords.allocate(2, n_heads, 4, device, num_householder=num_hh, key_head_dim=qk_dim, value_head_dim=v_dim)
        ws = ScratchArena(device)
        ws.reserve(64 << 20)
        emit_pre_mx = is_mx and activation_mode != "a16"
        emit_small_mx = is_mx and activation_mode == "quantized"
        pre_mx = allocate_mxfp8_activation(32, dim, device) if emit_pre_mx else None

        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            wr = PreparedWideWriteDualRead(
                streams, read_logit, norm_w, max_forget=0.99, eps_1=1e-5,
                store_normed_1=True, emit_mxfp8_1=emit_pre_mx,
            )
            # Prefill (M=32 >= 29) omits BF16 gated buffer when fused MXFP8 output_norm is active.
            s_pre = GDPScratch.allocate(
                32, dim, gdp_cfg, device,
                include_mxfp8_gated=emit_pre_mx,
                include_bf16_gated=not emit_pre_mx,
            )
            # Decode (M=1) and verify (M=4) use A16 in auto mode, fused MXFP8 in quantized mode.
            s_dec = GDPScratch.allocate(
                1, dim, gdp_cfg, device,
                include_mxfp8_gated=emit_small_mx,
                include_bf16_gated=not emit_small_mx,
            )
            s_ver = GDPScratch.allocate(
                4, dim, gdp_cfg, device,
                include_mxfp8_gated=emit_small_mx,
                include_bf16_gated=not emit_small_mx,
            )
            g_pre = PreparedGDP(
                weights_obj, gdp_cfg, x_pre, s_pre, pool.gdp(0), meta_pre,
                mode="prefill", session=session, name="t.pre", norm_eps=1e-5,
                workspace=ws,
                encoded=None if pre_mx is None else pre_mx.as_mxfp8_rows(),
                activation_mode=activation_mode,
            )
            g_dec = PreparedGDP(
                weights_obj, gdp_cfg, x_dec, s_dec, pool.gdp(0), meta_dec,
                mode="decode", session=session, name="t.dec", norm_eps=1e-5,
                workspace=ws, activation_mode=activation_mode,
            )
            g_ver = PreparedGDP(
                weights_obj, gdp_cfg, x_ver, s_ver, pool.gdp(0), meta_ver,
                mode="verify", session=session, name="t.ver", norm_eps=1e-5,
                max_width=4, records=recs, workspace=ws, activation_mode=activation_mode,
            )
            assert g_pre._use_gated_mx is emit_pre_mx
            assert g_dec._use_gated_mx is emit_small_mx
            assert g_ver._use_gated_mx is emit_small_mx
            if make_functional:
                g_pre.functional(session=session)
                g_dec.functional(session=session)
                g_ver.functional(session=session)
            session.freeze()
            ws.finalize()
            ws.freeze()

            pool.clear_for_preparation()
            _, (x_in, mx_in), _ = wr(streams, out_1=x_pre.clone(), mxfp8_out_1=pre_mx)
            assert x_in is not None
            meta_pre.query_start_loc[:2].copy_(torch.tensor([0, 32], dtype=torch.int32, device=device))
            meta_pre.state_slot_ids[0] = 1
            meta_pre.state_is_fresh[0] = True
            meta_pre.initial_state_indices[0] = 0
            meta_pre.final_state_indices[0] = 1
            meta_pre.num_seqs[0] = 1
            meta_pre.num_tokens[0] = 32
            y_pre = g_pre(x_in, encoded_bases=None if mx_in is None else mx_in.bases).clone()

            meta_dec.query_start_loc[:2].copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
            meta_dec.state_slot_ids[0] = 1
            meta_dec.state_is_fresh[0] = False
            meta_dec.initial_state_indices[0] = 1
            meta_dec.final_state_indices[0] = 1
            meta_dec.num_seqs[0] = 1
            meta_dec.num_tokens[0] = 1
            y_dec = g_dec(x_dec).clone()

            meta_ver.query_start_loc[:2].copy_(torch.tensor([0, 4], dtype=torch.int32, device=device))
            meta_ver.state_slot_ids[0] = 1
            meta_ver.state_is_fresh[0] = False
            meta_ver.initial_state_indices[0] = 1
            meta_ver.final_state_indices[0] = 1
            meta_ver.num_seqs[0] = 1
            meta_ver.num_tokens[0] = 4
            y_ver = g_ver(x_ver).clone()
            g_ver.commit(
                source_state_indices=torch.tensor([1, 0], dtype=torch.int64, device=device),
                accepted_lens=torch.tensor([2, 0], dtype=torch.int32, device=device),
                num_seqs=torch.tensor([1], dtype=torch.int32, device=device),
                final_state_indices=torch.tensor([2, 0], dtype=torch.int64, device=device),
            )
            state_committed = pool.gdp(0).recurrent_state[2].clone()
        return y_pre, y_dec, y_ver, state_committed

    bf_pre, bf_dec, bf_ver, bf_st = _run_suite(w_bf, is_mx=False)
    mx_pre, mx_dec, mx_ver, mx_st = _run_suite(w_mx, is_mx=True)
    fn_pre, fn_dec, fn_ver, fn_st = _run_suite(w_mx, is_mx=True, make_functional=True)
    q_pre, q_dec, q_ver, q_st = _run_suite(w_mx, is_mx=True, activation_mode="quantized")
    a16_pre, a16_dec, a16_ver, a16_st = _run_suite(w_mx, is_mx=True, activation_mode="a16")

    for label, a, b in (
        ("prefill", bf_pre, mx_pre),
        ("decode", bf_dec, mx_dec),
        ("verify", bf_ver, mx_ver),
        ("commit_state", bf_st, mx_st),
        ("quantized_prefill", bf_pre, q_pre),
        ("quantized_decode", bf_dec, q_dec),
        ("quantized_verify", bf_ver, q_ver),
        ("quantized_commit", bf_st, q_st),
        ("a16_prefill", bf_pre, a16_pre),
        ("a16_decode", bf_dec, a16_dec),
        ("a16_verify", bf_ver, a16_ver),
        ("a16_commit", bf_st, a16_st),
        ("functional_prefill", mx_pre, fn_pre),
        ("functional_decode", mx_dec, fn_dec),
        ("functional_verify", mx_ver, fn_ver),
        ("functional_commit", mx_st, fn_st),
    ):
        assert torch.isfinite(b).all(), f"Non-finite values in {label}"
        cos = _cosine(a, b)
        thresh = 0.99999 if label.startswith("functional_") else 0.995
        assert cos > thresh, f"{label} cosine {cos:.6f} <= {thresh}"


def test_dsa_layer_norm_mxfp8_kernel_parity_cuda() -> None:
    """Verify fused LayerNorm + MXFP8 matches separate LayerNorm + b12x quantizer across M shapes."""
    import triton
    from b12x.quantization import mxfp8

    from hyperflare_recipes.recipes.mistral5.attention import (
        _layer_norm_kernel,
        layer_norm_mxfp8_kernel,
        ln_mxfp8_num_warps,
    )
    from hyperflare_recipes.recipes.mistral5.wide_residual import allocate_mxfp8_activation

    device = torch.device("cuda")
    dim = 3072
    block = triton.next_power_of_2(dim)
    k_tiles = dim // 128
    eps = 1e-6

    torch.manual_seed(202604)
    w = torch.randn((dim,), dtype=torch.bfloat16, device=device)
    b = torch.randn((dim,), dtype=torch.bfloat16, device=device)
    b_zero = torch.zeros((dim,), dtype=torch.bfloat16, device=device)

    for tokens in (29, 32, 48, 64, 96, 128, 256, 1024, 4096):
        x = torch.randn((tokens, dim), dtype=torch.bfloat16, device=device) * 2.5
        # Exercise amax == 0.0 handling on row 0 when bias is zero.
        x[0].zero_()
        bias = b_zero if tokens == 29 else b

        ref_bf16 = torch.empty_like(x)
        _layer_norm_kernel[(tokens,)](
            x, w, bias, ref_bf16,
            x_row_stride=int(x.stride(0)),
            out_row_stride=int(ref_bf16.stride(0)),
            DIM=dim, EPS=eps, BLOCK=block, num_warps=4,
        )
        ref_mx = allocate_mxfp8_activation(tokens, dim, device)
        ref_mx.values.view(torch.uint8).fill_(0xA5)
        ref_mx.scale_rows.fill_(0xFF)
        ref_mx.scale_mma.fill_(0xFF)
        mxfp8.quantize_mxfp8_rows_cute(ref_bf16, ref_mx.values, ref_mx.scale_rows, ref_mx.scale_mma)

        fused_mx = allocate_mxfp8_activation(tokens, dim, device)
        fused_mx.values.view(torch.uint8).fill_(0xA5)
        fused_mx.scale_rows.fill_(0xFF)
        fused_mx.scale_mma.fill_(0xFF)
        padded_rows = ((tokens + 127) // 128) * 128
        layer_norm_mxfp8_kernel[(padded_rows,)](
            x, w, bias,
            fused_mx.values, fused_mx.scale_rows, fused_mx.scale_mma,
            tokens, int(x.stride(0)),
            DIM=dim, EPS=eps, BLOCK=block, K_TILES=k_tiles,
            num_warps=ln_mxfp8_num_warps(block),
        )

        # Every scale byte (including padded 128-row MMA tail filled with 127) must match b12x bit-for-bit.
        assert torch.equal(fused_mx.scale_rows, ref_mx.scale_rows), f"scale_rows mismatch at M={tokens}"
        assert torch.equal(fused_mx.scale_mma, ref_mx.scale_mma), f"scale_mma mismatch at M={tokens}"
        assert not (fused_mx.scale_mma == 0xFF).any(), f"unwritten 0xFF poison left in scale_mma at M={tokens}"
        if tokens == 29:
            assert (fused_mx.scale_rows[0, 0] == 127).all()
            assert (fused_mx.values[0].view(torch.uint8) == 0).all()

        val_diff = int((fused_mx.values.view(torch.uint8) != ref_mx.values.view(torch.uint8)).sum().item())
        assert val_diff <= max(2, fused_mx.values.numel() // 100_000), (
            f"Unexpected FP8 value divergence at M={tokens}: {val_diff}/{fused_mx.values.numel()}"
        )
        # Verify dequantized cosine similarity >= 0.99999.
        scales = torch.pow(2.0, fused_mx.scale_rows[0].to(torch.float32) - 127.0).repeat_interleave(32, dim=1)
        ref_scales = torch.pow(2.0, ref_mx.scale_rows[0].to(torch.float32) - 127.0).repeat_interleave(32, dim=1)
        deq_fused = fused_mx.values.float() * scales
        deq_ref = ref_mx.values.float() * ref_scales
        cos = _cosine(deq_fused, deq_ref)
        assert cos > 0.99999, f"Dequantized cosine {cos:.7f} <= 0.99999 at M={tokens}"


def test_prepared_dsa_indexer_fused_mxfp8_replay_and_a16_cuda() -> None:
    """Verify PreparedDSAIndexer fused LayerNorm+MXFP8 replay, poisoning, functional mode, and A16 fallback."""
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.recipes.mistral5.attention import (
        DSAIndexerScratch,
        PreparedDSAIndexer,
    )
    from hyperflare_recipes.recipes.mistral5.config import DSAConfig
    from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS
    from hyperflare_recipes.recipes.mistral5.weights import (
        DSAIndexerWeights,
        quantize_bf16_linear_as_mxfp8,
    )

    device = torch.device("cuda")
    hidden = 3072
    dsa = DSAConfig(topk=512, n_heads=4, head_dim=128, rope_head_dim=0, match_nope=True, ssmax_scaling=False, norm_eps=1e-6, sharing=None, fp8_indexer=True, fp8_kv_cache=True)
    q_dim = dsa.n_heads * dsa.head_dim
    kw_dim = dsa.head_dim + dsa.n_heads

    torch.manual_seed(202605)
    wq_b_bf = torch.randn((q_dim, hidden), dtype=torch.bfloat16, device=device) * 0.04
    wq_b_mx = quantize_bf16_linear_as_mxfp8(wq_b_bf, allocate=None, rows_per_chunk=1024)
    wk_w = torch.randn((kw_dim, hidden), dtype=torch.bfloat16, device=device) * 0.04
    q_norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    q_norm_b = torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.1
    k_norm_w = torch.ones((dsa.head_dim,), dtype=torch.bfloat16, device=device)
    k_norm_b = torch.zeros((dsa.head_dim,), dtype=torch.bfloat16, device=device)

    w_bf = DSAIndexerWeights(
        wq_b=wq_b_bf, wk_weights_proj=wk_w,
        q_input_norm_weight=q_norm_w, q_input_norm_bias=q_norm_b,
        k_norm_weight=k_norm_w, k_norm_bias=k_norm_b,
        head_dim=dsa.head_dim, n_heads=dsa.n_heads,
    )
    w_mx = DSAIndexerWeights(
        wq_b=wq_b_mx, wk_weights_proj=wk_w,
        q_input_norm_weight=q_norm_w, q_input_norm_bias=q_norm_b,
        k_norm_weight=k_norm_w, k_norm_bias=k_norm_b,
        head_dim=dsa.head_dim, n_heads=dsa.n_heads,
    )

    # 1. M=16 in auto mode keeps A16 BF16 path (fused MXFP8 inactive).
    pages_16 = 2
    idx_cache_16 = torch.zeros((pages_16, PAGE_TOKENS * (dsa.head_dim + 4)), dtype=torch.uint8, device=device)
    meta_16 = SparseMQAMetadata.allocate(16, 1, pages_16, device, shared_page_table=True)
    scratch_16 = DSAIndexerScratch.allocate(16, hidden, dsa, device)
    src_16 = torch.randn((16, hidden), dtype=torch.bfloat16, device=device) * 0.5
    ws_16 = ScratchArena(device)
    ws_16.reserve(16 << 20)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        idx_a16 = PreparedDSAIndexer(
            w_mx, dsa, src_16, scratch_16, idx_cache_16, meta_16,
            mode="prefill", session=session, name="t.idx16", workspace=ws_16, activation_mode="auto",
        )
        assert not idx_a16._fuse_q_mxfp8
        assert idx_a16.proj_q.activation_mode == "auto"
        session.freeze()
        ws_16.finalize()
        ws_16.freeze()

    # 2. Fused MXFP8 path across non-128-multiple and 4096 rows with CUDA graph replay + poisoning.
    for tokens in (29, 32, 96, 128, 4096):
        pages = (tokens + PAGE_TOKENS - 1) // PAGE_TOKENS
        cache_ref = torch.zeros((pages, PAGE_TOKENS * (dsa.head_dim + 4)), dtype=torch.uint8, device=device)
        cache_mx = torch.zeros_like(cache_ref)
        meta = SparseMQAMetadata.allocate(tokens, 1, pages, device, shared_page_table=True)
        meta.page_table[0, :pages].copy_(torch.arange(pages, dtype=torch.int32, device=device))
        meta.slots.copy_(torch.arange(tokens, dtype=torch.int64, device=device))
        meta.cache_lengths.copy_(torch.arange(1, tokens + 1, dtype=torch.int32, device=device))

        src_live = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.5
        sc_ref = DSAIndexerScratch.allocate(tokens, hidden, dsa, device)
        sc_mx = DSAIndexerScratch.allocate(
            tokens, hidden, dsa, device, include_mxfp8_q=True, include_bf16_q=False
        )
        assert sc_mx.q_normed is None and sc_mx.q_mx is not None

        ws = ScratchArena(device)
        ws.reserve(64 << 20)
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            op_ref = PreparedDSAIndexer(
                w_bf, dsa, src_live, sc_ref, cache_ref, meta,
                mode="prefill", session=session, name=f"t.ref{tokens}", workspace=ws,
            )
            op_mx = PreparedDSAIndexer(
                w_mx, dsa, src_live, sc_mx, cache_mx, meta,
                mode="prefill", session=session, name=f"t.mx{tokens}", workspace=ws,
                activation_mode="auto",
            )
            assert op_mx._fuse_q_mxfp8
            assert op_mx._q_mx is sc_mx.q_mx
            assert op_mx.proj_q.activation_mode == "quantized"
            session.freeze()
            ws.finalize()
            ws.freeze()

            # Capture CUDA graph for op_mx.
            op_mx(src_live)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                op_mx(src_live)

            # Mutate live input, poison output with NaN and MXFP8 scratch with 0xA5, then replay.
            src_live.copy_(torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.5)
            cache_ref.zero_()
            cache_mx.zero_()
            sc_mx.q_raw.fill_(float("nan"))
            sc_mx.q_mx.values.view(torch.uint8).fill_(0xA5)
            sc_mx.q_mx.scale_rows.fill_(0xA5)
            sc_mx.q_mx.scale_mma.fill_(0xA5)
            sc_mx.selected_positions.fill_(-99)

            op_ref(src_live)
            graph.replay()
            torch.cuda.synchronize()

            assert torch.isfinite(sc_mx.q_raw).all(), f"Non-finite q_raw after replay at M={tokens}"
            assert not (sc_mx.q_mx.scale_mma == 0xA5).any(), f"Unwritten poison in scale_mma at M={tokens}"
            cos_q = _cosine(sc_ref.q_raw, sc_mx.q_raw)
            assert cos_q > 0.996, f"PreparedDSAIndexer q_raw cosine {cos_q:.6f} <= 0.996 at M={tokens}"
            assert torch.equal(cache_ref, cache_mx), f"Index K cache diverged at M={tokens}"
            # Top-k indices are unordered per row; compare as sets across sampled rows.
            sample_rows = [0, tokens // 2, tokens - 1]
            overlaps = []
            for r in sample_rows:
                ref_set = set(sc_ref.selected_positions[r].tolist()) - {-1}
                mx_set = set(sc_mx.selected_positions[r].tolist()) - {-1}
                if ref_set:
                    overlaps.append(len(ref_set & mx_set) / len(ref_set))
            mean_overlap = sum(overlaps) / len(overlaps)
            assert mean_overlap > 0.92, f"Selected positions set overlap {mean_overlap:.4f} <= 0.92 at M={tokens}"

    # 3. Functional mode at non-128-multiple M=96 matches captured graph replay.
    tokens = 96
    pages = 2
    cache_g = torch.zeros((pages, PAGE_TOKENS * (dsa.head_dim + 4)), dtype=torch.uint8, device=device)
    cache_f = torch.zeros_like(cache_g)
    meta = SparseMQAMetadata.allocate(tokens, 1, pages, device, shared_page_table=True)
    meta.page_table[0, :pages].copy_(torch.arange(pages, dtype=torch.int32, device=device))
    meta.slots.copy_(torch.arange(tokens, dtype=torch.int64, device=device))
    meta.cache_lengths.copy_(torch.arange(1, tokens + 1, dtype=torch.int32, device=device))
    src = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.5
    sc_g = DSAIndexerScratch.allocate(tokens, hidden, dsa, device, include_mxfp8_q=True, include_bf16_q=False)
    sc_f = DSAIndexerScratch.allocate(tokens, hidden, dsa, device, include_mxfp8_q=True, include_bf16_q=False)
    ws = ScratchArena(device)
    ws.reserve(32 << 20)
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        op_g = PreparedDSAIndexer(
            w_mx, dsa, src, sc_g, cache_g, meta,
            mode="prefill", session=session, name="t.g96", workspace=ws, activation_mode="auto",
        )
        op_f = PreparedDSAIndexer(
            w_mx, dsa, src, sc_f, cache_f, meta,
            mode="prefill", session=session, name="t.f96", workspace=ws, activation_mode="auto",
        ).functional(session=session)
        session.freeze()
        ws.finalize()
        ws.freeze()
        sel_g = op_g(src).clone()
        sel_f = op_f(src).clone()
        assert torch.equal(sel_g, sel_f)
        assert torch.equal(cache_g, cache_f)



def test_prepared_mistral5_decoder_dsa_ln_mxfp8_aliasing_overlap_cuda() -> None:
    """Verify PreparedMistral5Decoder with stream_overlap=True, shared .rows(16/64), and ffn_mx aliasing."""
    from b12x.moe import fused_moe as b12x_moe
    from hyperflare_recipes.components.weights import prepare_experts_weights, quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.mistral5.decoder import (
        DecoderScratch,
        decoder_indexer_q_scratch_flags,
    )
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.weights import (
        BlockWeights,
        DSAIndexerWeights,
        LatentMoEWeights,
        SparseMQAWeights,
        WideResidualWeights,
    )

    device = _cuda_device()
    dim = 512
    hidden_dim = 512
    n_heads = 4
    n_kv_heads = 1
    head_dim = 256
    q_size = n_heads * head_dim
    kv_size = n_kv_heads * head_dim
    num_experts = 8
    top_k = 2
    latent_dim = 256
    moe_inter = 256
    shared_inter = 256
    vocab = 128
    dsa_heads = 4
    dsa_head_dim = 128

    cfg = Mistral5Config.from_dict(
        {
            "dim": dim,
            "n_layers": 4,
            "head_dim": head_dim,
            "hidden_dim": hidden_dim,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": vocab,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "nope": "nope",
            "hybrid_layer_pattern": "*-*E",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "n_heads": dsa_heads,
                "head_dim": dsa_head_dim,
                "rope_head_dim": 0,
                "topk": 2048,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "full,off,full,off",
                "fp8_kv_cache": True,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": num_experts,
                "num_experts_per_tok": top_k,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": moe_inter,
                "num_shared_experts": 1,
                "expert_latent_dim": latent_dim,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 0,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
        }
    )

    torch.manual_seed(20261219)
    shard = TensorParallelShard(rank=0, world_size=1)
    embedding = torch.randn((vocab, dim), dtype=torch.bfloat16, device=device) * 0.2
    readout_logit = torch.randn((3,), dtype=torch.float32, device=device) * 0.1
    final_norm = torch.ones((dim,), dtype=torch.bfloat16, device=device)
    lm_head = torch.randn((vocab, dim), dtype=torch.bfloat16, device=device) * 0.04

    def _wide_conn() -> WideResidualWeights:
        return WideResidualWeights(
            read_logit=torch.randn((3,), dtype=torch.float32, device=device) * 0.1,
            write_logit=torch.randn((3,), dtype=torch.float32, device=device) * 0.1,
            retention_logit=torch.randn((3,), dtype=torch.float32, device=device) * 0.1,
        )

    def _make_mqa_pair() -> tuple[SparseMQAWeights, SparseMQAWeights]:
        wq_b_bf = torch.randn((dsa_heads * dsa_head_dim, dim), dtype=torch.bfloat16, device=device) * 0.04
        wq_b_mx = quantize_bf16_linear_as_mxfp8(wq_b_bf, allocate=None, rows_per_chunk=1024)
        common_idx = dict(
            wk_weights_proj=torch.randn((dsa_head_dim + dsa_heads, dim), dtype=torch.bfloat16, device=device) * 0.04,
            q_input_norm_weight=torch.randn((dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0,
            q_input_norm_bias=torch.randn((dim,), dtype=torch.bfloat16, device=device) * 0.1,
            k_norm_weight=torch.ones((dsa_head_dim,), dtype=torch.bfloat16, device=device),
            k_norm_bias=torch.zeros((dsa_head_dim,), dtype=torch.bfloat16, device=device),
            head_dim=dsa_head_dim,
            n_heads=dsa_heads,
        )
        qkv_bf = torch.randn((q_size + 2 * kv_size, dim), dtype=torch.bfloat16, device=device) * 0.04
        wo_bf = torch.randn((dim, q_size), dtype=torch.bfloat16, device=device) * 0.04
        qkv_mx = quantize_bf16_linear_as_mxfp8(qkv_bf, allocate=None, rows_per_chunk=1024)
        wo_mx = quantize_bf16_linear_as_mxfp8(wo_bf, allocate=None, rows_per_chunk=1024)
        mqa_bf = SparseMQAWeights(
            qkv_proj=qkv_mx,
            wo=wo_mx,
            indexer=DSAIndexerWeights(wq_b=wq_b_bf, **common_idx),
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=n_heads,
        )
        mqa_mx = SparseMQAWeights(
            qkv_proj=qkv_mx,
            wo=wo_mx,
            indexer=DSAIndexerWeights(wq_b=wq_b_mx, **common_idx),
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=n_heads,
        )
        return mqa_bf, mqa_mx

    mqa0_bf, mqa0_mx = _make_mqa_pair()
    mqa1_bf, mqa1_mx = _make_mqa_pair()

    # Quantize FFN w1/w2 to MXFP8 so mixer_write_ffn_read actively populates and consumes ffn_mx.
    dense_w1 = quantize_bf16_linear_as_mxfp8(
        torch.randn((hidden_dim, dim), dtype=torch.bfloat16, device=device) * 0.04,
        allocate=None,
        rows_per_chunk=1024,
    )
    dense_w2 = quantize_bf16_linear_as_mxfp8(
        torch.randn((dim, hidden_dim), dtype=torch.bfloat16, device=device) * 0.04,
        allocate=None,
        rows_per_chunk=1024,
    )
    dense_ffn = UngatedMLPWeights(w1=dense_w1, w2=dense_w2)

    shared_w1 = quantize_bf16_linear_as_mxfp8(
        torch.randn((shared_inter, dim), dtype=torch.bfloat16, device=device) * 0.04,
        allocate=None,
        rows_per_chunk=1024,
    )
    shared_w2 = quantize_bf16_linear_as_mxfp8(
        torch.randn((dim, shared_inter), dtype=torch.bfloat16, device=device) * 0.04,
        allocate=None,
        rows_per_chunk=1024,
    )
    moe_plan = b12x_moe.plan_weights(
        source=b12x_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=b12x_moe.ActivationSpec(
            mode="a8",
            nonlinearity="clamped_relu2",
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=cfg.squared_relu_tanh_clamp_scale,
        ),
        geometry=b12x_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=latent_dim,
            intermediate_size=moe_inter,
        ),
    )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    routed_packed = b12x_moe.PackedWeights(
        w13=torch.randint(0, 256, (num_experts, moe_inter, latent_dim // 2), dtype=torch.uint8, device=device),
        w2=torch.randint(0, 256, (num_experts, latent_dim, moe_inter // 2), dtype=torch.uint8, device=device),
        w13_block_scales=torch.full((num_experts, moe_inter, latent_dim // 32), 122, dtype=torch.uint8, device=device),
        w2_block_scales=torch.full((num_experts, latent_dim, moe_inter // 32), 122, dtype=torch.uint8, device=device),
        w13_global_scales=ones,
        w2_global_scales=ones,
    )
    routed_prepared = prepare_experts_weights(plan=moe_plan, weights=routed_packed, allocate=None)
    moe_ffn = LatentMoEWeights(
        shortcut_read_logit=torch.randn((3,), dtype=torch.float32, device=device) * 0.1,
        shortcut_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
        gate=torch.randn((num_experts, dim), dtype=torch.bfloat16, device=device) * 0.04,
        router_biases=torch.zeros((num_experts,), dtype=torch.float32, device=device),
        routed_expert_down_proj=torch.randn((latent_dim, dim), dtype=torch.bfloat16, device=device) * 0.04,
        routed_expert_norm=torch.ones((latent_dim,), dtype=torch.bfloat16, device=device),
        routed_expert_up_proj=torch.randn((dim, latent_dim), dtype=torch.bfloat16, device=device) * 0.04,
        experts=routed_prepared,
        shared_experts=UngatedMLPWeights(w1=shared_w1, w2=shared_w2),
    )

    attn_norm0 = torch.ones((dim,), dtype=torch.bfloat16, device=device)
    attn_norm1 = torch.ones((dim,), dtype=torch.bfloat16, device=device)
    ffn_norm0 = torch.ones((dim,), dtype=torch.bfloat16, device=device)
    ffn_norm1 = torch.ones((dim,), dtype=torch.bfloat16, device=device)
    ac0, fc0 = _wide_conn(), _wide_conn()
    ac1, fc1 = _wide_conn(), _wide_conn()

    def _make_weights(mqa0: SparseMQAWeights, mqa1: SparseMQAWeights) -> Mistral5Weights:
        return Mistral5Weights(
            config=cfg,
            shard=shard,
            embedding=embedding,
            readout_logit=readout_logit,
            norm=final_norm,
            lm_head=lm_head,
            blocks=(
                BlockWeights(
                    spec=cfg.blocks[0],
                    attention_norm=attn_norm0,
                    attention_connection=ac0,
                    mixer=mqa0,
                    ffn_norm=ffn_norm0,
                    ffn_connection=fc0,
                    ffn=dense_ffn,
                ),
                BlockWeights(
                    spec=cfg.blocks[1],
                    attention_norm=attn_norm1,
                    attention_connection=ac1,
                    mixer=mqa1,
                    ffn_norm=ffn_norm1,
                    ffn_connection=fc1,
                    ffn=moe_ffn,
                ),
            ),
            mtp=None,
            allocated_bytes=0,
        )

    w_bf = _make_weights(mqa0_bf, mqa1_bf)
    w_mx = _make_weights(mqa0_mx, mqa1_mx)

    caps = (16, 64)
    pages = 2
    pool_bf = Mistral5StatePool.for_model(cfg, slots=2, pages=pages, device=device)
    pool_mx = Mistral5StatePool.for_model(cfg, slots=2, pages=pages, device=device)
    ws_bf = DecoderWorkspaces.create(device, stream_overlap=True)
    ws_mx = DecoderWorkspaces.create(device, stream_overlap=True)
    for ws in (ws_bf, ws_mx):
        ws.main.reserve(32 << 20)
        ws.moe.reserve(32 << 20)

    decoders_bf: dict[int, PreparedMistral5Decoder] = {}
    decoders_mx: dict[int, PreparedMistral5Decoder] = {}
    metas_bf: dict[int, Mistral5Metadata] = {}
    metas_mx: dict[int, Mistral5Metadata] = {}

    try:
        with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
            inc_mx, inc_bf = decoder_indexer_q_scratch_flags(
                w_mx, min(caps), max(caps), activation_mode="auto", session=session, device=device
            )
            assert (inc_mx, inc_bf) == (True, True)
            shared_mx = DecoderScratch.allocate(
                max(caps),
                cfg,
                device,
                world_size=1,
                compute_logits=False,
                include_mxfp8_indexer_q=inc_mx,
                include_bf16_indexer_q=inc_bf,
            )
            assert shared_mx.sparse_mqa.indexer is not None
            assert shared_mx.sparse_mqa.indexer.q_mx is shared_mx.ffn_mx
            assert shared_mx.sparse_mqa.indexer.q_normed is not None

            shared_bf = DecoderScratch.allocate(
                max(caps),
                cfg,
                device,
                world_size=1,
                compute_logits=False,
                include_mxfp8_indexer_q=False,
                include_bf16_indexer_q=True,
            )

            for cap in caps:
                metas_bf[cap] = Mistral5Metadata.allocate(cap, 1, pages, device)
                metas_mx[cap] = Mistral5Metadata.allocate(cap, 1, pages, device)
                decoders_bf[cap] = PreparedMistral5Decoder(
                    w_bf,
                    pool_bf,
                    metas_bf[cap],
                    mode="verify",
                    session=session,
                    workspace=ws_bf.main,
                    moe_workspace=ws_bf.moe,
                    scratch=shared_bf.rows(cap),
                    name=f"t.dec_bf.{cap}",
                    stream_overlap=True,
                    compute_logits=False,
                    activation_mode="auto",
                )
                decoders_mx[cap] = PreparedMistral5Decoder(
                    w_mx,
                    pool_mx,
                    metas_mx[cap],
                    mode="verify",
                    session=session,
                    workspace=ws_mx.main,
                    moe_workspace=ws_mx.moe,
                    scratch=shared_mx.rows(cap),
                    name=f"t.dec_mx.{cap}",
                    stream_overlap=True,
                    compute_logits=False,
                    activation_mode="auto",
                )

            # Verify cap=16 (< 29) uses A16 BF16 q_normed while cap=64 (>= 29) fuses MXFP8 aliased to ffn_mx.
            for block in decoders_mx[16].blocks:
                assert block.mixer.indexer is not None
                assert not block.mixer.indexer._fuse_q_mxfp8
                assert block.routed_task is not None or not block.spec.is_moe
            for block in decoders_mx[64].blocks:
                assert block.mixer.indexer is not None
                assert block.mixer.indexer._fuse_q_mxfp8
                assert block.mixer.indexer._q_mx is not None
                assert block.mixer.indexer._q_mx.values.data_ptr() == decoders_mx[64].scratch.ffn_mx.values.data_ptr()
                assert block.mixer.indexer._q_mx.scale_mma.data_ptr() == decoders_mx[64].scratch.ffn_mx.scale_mma.data_ptr()
                assert block.routed_task is not None or not block.spec.is_moe

            session.freeze()
            ws_bf.finalize()
            ws_bf.freeze()
            ws_mx.finalize()
            ws_mx.freeze()

            # Capture CUDA graphs for both capacities sharing one DecoderScratch, then poison ffn_mx and replay.
            for cap in caps:
                dec_bf = decoders_bf[cap]
                dec_mx = decoders_mx[cap]
                warm_ids = torch.arange(cap, dtype=torch.int32, device=device) % vocab
                metas_bf[cap].populate_single_sequence(warm_ids, start_pos=0, state_slot=1)
                metas_mx[cap].populate_single_sequence(warm_ids, start_pos=0, state_slot=1)
                dec_mx()
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    dec_mx()

                live_ids = ((torch.arange(cap, dtype=torch.int32, device=device) * 7 + 3) % vocab).to(torch.int32)
                metas_bf[cap].populate_single_sequence(live_ids, start_pos=0, state_slot=1)
                metas_mx[cap].populate_single_sequence(live_ids, start_pos=0, state_slot=1)

                # Reset KV/index caches and poison shared ffn_mx / final_hidden before replay.
                for p in (pool_bf, pool_mx):
                    for tensor in p.pages.values():
                        tensor.zero_()
                shared_mx.final_hidden.fill_(float("nan"))
                shared_mx.ffn_mx.values.view(torch.uint8).fill_(0xA5)
                shared_mx.ffn_mx.scale_rows.fill_(0xA5)
                shared_mx.ffn_mx.scale_mma.fill_(0xA5)

                _, ref_hidden = dec_bf()
                graph.replay()
                torch.cuda.synchronize()
                mx_hidden = dec_mx.scratch.final_hidden

                assert torch.isfinite(mx_hidden).all(), f"Non-finite final_hidden after replay at cap={cap}"
                if cap >= 29:
                    assert not (dec_mx.scratch.ffn_mx.scale_mma == 0xA5).any(), (
                        f"Unwritten poison in shared ffn_mx.scale_mma at cap={cap}"
                    )
                cos = _cosine(ref_hidden, mx_hidden)
                assert cos > 0.995, f"PreparedMistral5Decoder final_hidden cosine {cos:.6f} <= 0.995 at cap={cap}"
    finally:
        for dec in (*decoders_bf.values(), *decoders_mx.values()):
            dec.close()
        _cleanup_cuda()
