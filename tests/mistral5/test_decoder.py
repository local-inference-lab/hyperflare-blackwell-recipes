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
