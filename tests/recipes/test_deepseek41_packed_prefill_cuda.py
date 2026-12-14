# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA verification of packed multi-request prefill batches, rotary commits, and KV cache parity."""

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import (
    BatchInputs,
    Metadata,
    PreparedBatch,
    RotaryBatch,
    RotaryBatchInputs,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.sampling import DeviceRequestState, ERROR, RUNNING, RequestAdmission
from ignition.preparation.compilation import compile_forward

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)

_FP4_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _decode_latent_record(latent_pages: torch.Tensor, page_id: int, record_idx: int) -> torch.Tensor:
    """Decode one 288-byte NVFP4 indexed latent record (512 elements) to FP32."""
    rec = latent_pages[page_id].view(-1, 288)[record_idx]
    packed = rec[:256].long()
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1)
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=rec.device)
    scales = rec[256:288].contiguous().view(torch.float8_e4m3fn).float()
    return lut[codes] * scales.repeat_interleave(16)


def _decode_index_record(
    index_pages: torch.Tensor, page_id: int, record_idx: int, records_per_page: int
) -> torch.Tensor:
    """Decode one MXFP4 index record (128 elements) from split [page_size, 64] + [page_size, 4] layout."""
    page = index_pages[page_id]
    data = page[: records_per_page * 64].view(records_per_page, 64)[record_idx].long()
    scales_u8 = page[records_per_page * 64 :].view(records_per_page, 4)[record_idx]
    codes = torch.stack((data & 15, data >> 4), dim=-1).reshape(-1)
    lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=page.device)
    scales = torch.exp2(scales_u8.to(torch.int32) - 127).float()
    return lut[codes] * scales.repeat_interleave(32)


def _reset_slots(requests, inputs, device, lanes):
    """Admit lanes=(slot, gen, start, length, state_row) and clear unused slots/inputs."""
    for slot in range(requests.capacity):
        requests.status[slot] = 0
        requests.consumed_tokens[slot] = 0
        requests.error_code[slot] = 0
    inputs.row_slot_ids.fill_(-1)
    inputs.row_generations.zero_()
    inputs.query_lengths.zero_()
    inputs.token_ids.zero_()
    inputs.request_state_rows.zero_()
    for row, (slot, gen, start, length, state_row) in enumerate(lanes):
        admit_len = max(start + max(length, 0), 1)
        requests.admit(slot, RequestAdmission(generation=gen, seed=0), [1] * admit_len, consumed_tokens=start)
        inputs.request_state_rows[slot, 0] = state_row
        inputs.row_slot_ids[row] = slot
        inputs.row_generations[row] = gen
        inputs.query_lengths[row] = length
        inputs.page_tables[slot].copy_(
            torch.tensor([slot * 4 + j for j in range(4)], dtype=torch.int32, device=device)
        )
    inputs.live_rows.fill_(len(lanes))


@torch.no_grad()
def test_prepared_batch_multi_request_packed_prefill_cuda_graph_and_validation():
    device = torch.device("cuda", 0)
    requests = DeviceRequestState.allocate(device, vocab_size=1024, capacity=4)
    inputs = BatchInputs.allocate(256, 4, device, capacity=4)
    metadata = Metadata.allocate(256, 4, 4, device, max_query_tokens=128)
    pool = SimpleNamespace(memory_capacity=torch.tensor([8, 16], dtype=torch.int64, device=device))

    with pytest.raises(ValueError, match="vision prefill validation"):
        PreparedBatch(
            inputs, requests, metadata, mode="prefill",
            shard=TensorParallelShard(0, 1), pool=pool,
            validate_prefill=lambda tokens, lengths: torch.tensor(True, device=device),
        )

    with pytest.raises(ValueError, match="one sample index per request row"):
        PreparedBatch(
            inputs, requests, Metadata.allocate(256, 4, 4, device, samples=8, max_query_tokens=128),
            mode="prefill", shard=TensorParallelShard(0, 1), pool=pool,
        )

    batch = PreparedBatch(
        inputs, requests, metadata, mode="prefill",
        shard=TensorParallelShard(0, 1), pool=pool,
    )

    out_qsl = torch.empty_like(metadata.query_start_loc)
    out_samples = torch.empty_like(metadata.sample_indices)
    out_lengths = torch.empty_like(metadata.lengths)
    out_state = torch.empty_like(metadata.state_rows)
    out_live = torch.empty_like(metadata.live_counts)
    out_tokens = torch.empty_like(metadata.token_ids)
    out_positions = torch.empty_like(metadata.positions)

    def step():
        validation, present = batch.validate()
        step_meta = batch.begin(validation, present=present)
        batch.finish(step_meta)
        out_qsl.copy_(step_meta.query_start_loc)
        out_samples.copy_(step_meta.sample_indices)
        out_lengths.copy_(step_meta.lengths)
        out_state.copy_(step_meta.state_rows)
        out_live.copy_(step_meta.live_counts)
        out_tokens.copy_(step_meta.token_ids)
        out_positions.copy_(step_meta.positions)

    compiled = compile_forward(step)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    try:
        # 1. Happy path: 3 active lanes (distinct odd/even starts) + 1 inactive lane, zero allocations.
        _reset_slots(requests, inputs, device, [
            (0, 1, 0, 64, 1),
            (1, 2, 17, 100, 2),
            (2, 3, 128, 32, 3),
        ])
        lane0_toks = list(range(10, 10 + 64))
        lane1_toks = list(range(200, 200 + 100))
        lane2_toks = list(range(500, 500 + 32))
        packed_tokens = lane0_toks + lane1_toks + lane2_toks
        inputs.token_ids[: len(packed_tokens)].copy_(
            torch.tensor(packed_tokens, dtype=torch.int64, device=device)
        )

        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

        assert out_qsl.tolist() == [0, 64, 164, 196, 196]
        assert out_samples.tolist() == [63, 163, 195, 195]
        assert out_lengths.tolist() == [64, 100, 32, 0]
        assert out_state.tolist() == [1, 2, 3, 0]
        assert out_live.tolist() == [196, 3]
        assert out_tokens[:196].tolist() == packed_tokens
        assert out_tokens[196:].tolist() == [0] * (256 - 196)
        expected_positions = (
            list(range(0, 64)) + list(range(17, 117)) + list(range(128, 160)) + [-1] * (256 - 196)
        )
        assert out_positions.tolist() == expected_positions
        assert requests.consumed_tokens.tolist() == [64, 117, 160, 0]
        assert requests.status[:3].tolist() == [RUNNING, RUNNING, RUNNING]

        # 2. Rejected first lane (invalid state_row=0): surviving second lane must gather from its own
        #    source span (token 21), NOT offset 0 (token 11).
        _reset_slots(requests, inputs, device, [
            (0, 5, 0, 2, 0),  # invalid state_row=0 -> rejected
            (1, 6, 10, 1, 2),
        ])
        inputs.token_ids[:3].copy_(torch.tensor([11, 12, 21], dtype=torch.int64, device=device))
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[:2].tolist() == [ERROR, RUNNING]
        assert requests.error_code[:2].tolist() == [32, 0]
        assert out_lengths.tolist() == [0, 1, 0, 0]
        assert out_qsl.tolist() == [0, 0, 1, 1, 1]
        assert out_state.tolist() == [0, 2, 0, 0]
        assert out_live.tolist() == [1, 2]
        assert out_tokens[0].item() == 21
        assert out_tokens[1:].eq(0).all()
        assert out_positions[0].item() == 10
        assert out_positions[1:].eq(-1).all()
        assert requests.consumed_tokens[:2].tolist() == [0, 11]

        # 3. Well-framed upload with out-of-vocab token in lane 0: ONLY lane 0 fails; lanes 1 and 2
        #    keep their exact submitted tokens and advance state.
        _reset_slots(requests, inputs, device, [
            (0, 10, 0, 64, 1),
            (1, 11, 17, 100, 2),
            (2, 12, 128, 32, 3),
        ])
        bad_lane0 = list(lane0_toks)
        bad_lane0[12] = 2048
        inputs.token_ids[: len(packed_tokens)].copy_(
            torch.tensor(bad_lane0 + lane1_toks + lane2_toks, dtype=torch.int64, device=device)
        )
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[:3].tolist() == [ERROR, RUNNING, RUNNING]
        assert requests.error_code[:3].tolist() == [32, 0, 0]
        assert out_lengths.tolist() == [0, 100, 32, 0]
        assert out_qsl.tolist() == [0, 0, 100, 132, 132]
        assert out_state.tolist() == [0, 2, 3, 0]
        assert out_tokens[:132].tolist() == lane1_toks + lane2_toks
        assert out_tokens[132:].eq(0).all()
        assert out_positions[:132].tolist() == list(range(17, 117)) + list(range(128, 160))
        assert requests.consumed_tokens[:3].tolist() == [0, 117, 160]

        # 4. Per-lane length exceeding W_req (128) while total submitted fits in P (256): ONLY lane 1
        #    fails, and surviving lane 2 gathers from its original offset [193, 225) instead of [64, 96).
        _reset_slots(requests, inputs, device, [
            (0, 20, 0, 64, 1),
            (1, 21, 5, 129, 2),
            (2, 22, 30, 32, 3),
        ])
        lane1_over = [777] * 129
        lane2_distinct = list(range(800, 800 + 32))
        inputs.token_ids[: 64 + 129 + 32].copy_(
            torch.tensor(lane0_toks + lane1_over + lane2_distinct, dtype=torch.int64, device=device)
        )
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[:3].tolist() == [RUNNING, ERROR, RUNNING]
        assert requests.error_code[:3].tolist() == [0, 32, 0]
        assert out_lengths.tolist() == [64, 0, 32, 0]
        assert out_qsl.tolist() == [0, 64, 64, 96, 96]
        assert out_state.tolist() == [1, 0, 3, 0]
        assert out_tokens[:96].tolist() == lane0_toks + lane2_distinct
        assert out_tokens[96:].eq(0).all()
        assert out_positions[:96].tolist() == list(range(0, 64)) + list(range(30, 62))
        assert requests.consumed_tokens[:3].tolist() == [64, 5, 62]

        # 5. Exact W_req=128 boundary on two lanes (total 256 == P): both succeed.
        _reset_slots(requests, inputs, device, [
            (0, 25, 0, 128, 1),
            (1, 26, 12, 128, 2),
        ])
        tok_a = list(range(1, 129))
        tok_b = list(range(300, 428))
        inputs.token_ids[:256].copy_(torch.tensor(tok_a + tok_b, dtype=torch.int64, device=device))
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[:2].tolist() == [RUNNING, RUNNING]
        assert out_lengths.tolist() == [128, 128, 0, 0]
        assert out_tokens.tolist() == tok_a + tok_b
        assert requests.consumed_tokens[:2].tolist() == [128, 140]

        # 6. Negative length attempting to defeat aggregate capacity check: surviving positive sum is
        #    128 + 128 + 64 = 320 > 256 while signed sum is 256 <= 256. Must reject ALL lanes.
        _reset_slots(requests, inputs, device, [
            (0, 30, 0, 128, 1),
            (1, 31, 0, 128, 2),
            (2, 32, 0, 64, 3),
            (3, 33, 0, -64, 4),
        ])
        inputs.token_ids.fill_(7)
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status.tolist() == [ERROR, ERROR, ERROR, ERROR]
        assert requests.error_code.tolist() == [32, 32, 32, 32]
        assert out_lengths.tolist() == [0, 0, 0, 0]
        assert out_live[0].item() == 0
        assert out_samples.tolist() == [0, 0, 0, 0]
        assert requests.consumed_tokens.tolist() == [0, 0, 0, 0]

        # 7. Active lane sum exceeding P (256) with all positive lengths must fail validation on all lanes.
        _reset_slots(requests, inputs, device, [
            (0, 40, 0, 128, 1),
            (1, 41, 0, 128, 2),
            (2, 42, 0, 1, 3),
        ])
        inputs.token_ids.fill_(7)
        graph.replay()
        torch.cuda.synchronize()
        assert requests.status[:3].tolist() == [ERROR, ERROR, ERROR]
        assert out_lengths.tolist() == [0, 0, 0, 0]
        assert out_live[0].item() == 0
    finally:
        graph.reset()


@torch.no_grad()
def test_rotary_batch_multi_request_prefill_commits_per_row_offsets_cuda():
    device = torch.device("cuda", 0)
    requests = DeviceRequestState.allocate(device, vocab_size=512, capacity=2)
    inputs = RotaryBatchInputs.allocate(128, 2, device, capacity=2)
    metadata = Metadata.allocate(128, 2, 2, device, max_query_tokens=64)
    rotary_region = torch.zeros((4, 1), dtype=torch.int64, device=device)
    pool = SimpleNamespace(
        memory_capacity=torch.tensor([4, 8], dtype=torch.int64, device=device),
        layout=SimpleNamespace(rotary_region="rotary_offset"),
        region=lambda name: rotary_region,
        reserved_region=lambda name: rotary_region,
    )
    batch = RotaryBatch(
        inputs, requests, metadata, mode="prefill",
        shard=TensorParallelShard(0, 1), pool=pool,
    )
    for slot, length in enumerate((10, 20)):
        requests.admit(slot, RequestAdmission(generation=slot + 1, seed=0), [1] * length, consumed_tokens=0)
        inputs.request_state_rows[slot, 0] = slot + 1
        inputs.row_slot_ids[slot] = slot
        inputs.row_generations[slot] = slot + 1
        inputs.query_lengths[slot] = length
        inputs.page_tables[slot].copy_(
            torch.tensor([slot * 2, slot * 2 + 1], dtype=torch.int32, device=device)
        )
    inputs.live_rows.fill_(2)
    inputs.token_ids[:10].copy_(torch.arange(100, 110, dtype=torch.int64, device=device))
    inputs.token_ids[10:30].copy_(torch.arange(200, 220, dtype=torch.int64, device=device))
    for i in range(10):
        inputs.prefill_positions[i] = torch.tensor([i, i, i], dtype=torch.int64, device=device)
    for i in range(20):
        inputs.prefill_positions[10 + i] = torch.tensor([i + 10, i + 10, i + 10], dtype=torch.int64, device=device)

    v, present = batch.validate()
    step_meta = batch.begin(v, present=present)
    batch.finish(step_meta)
    assert rotary_region[1, 0].item() == 0
    assert rotary_region[2, 0].item() == 10

    # Rejected first lane: surviving second lane must gather both its tokens and its uploaded
    # prefill_positions from offset 10 (not offset 0), leaving lane 0's rotary offset untouched.
    rotary_region.zero_()
    rotary_region[1, 0] = 99
    for slot, length in enumerate((10, 20)):
        requests.admit(slot, RequestAdmission(generation=slot + 10, seed=0), [1] * length, consumed_tokens=0)
        inputs.row_slot_ids[slot] = slot
        inputs.row_generations[slot] = slot + 10
        inputs.query_lengths[slot] = length
    inputs.request_state_rows[0, 0] = 0  # reject lane 0
    inputs.request_state_rows[1, 0] = 2

    v, present = batch.validate()
    step_meta = batch.begin(v, present=present)
    batch.finish(step_meta)
    assert requests.status[:2].tolist() == [ERROR, RUNNING]
    assert step_meta.lengths.tolist() == [0, 20]
    assert step_meta.token_ids[:20].tolist() == list(range(200, 220))
    assert step_meta.token_ids[20:].eq(0).all()
    assert torch.equal(step_meta.rotary_positions[:20], inputs.prefill_positions[10:30])
    assert step_meta.rotary_positions[20:].eq(-1).all()
    assert rotary_region[1, 0].item() == 99  # untouched
    assert rotary_region[2, 0].item() == 10  # committed from lane 1's own rotary positions


@pytest.mark.parametrize(("layer_idx", "ratio"), [(2, 2), (20, 1)])
@torch.no_grad()
def test_deepseek41_packed_prefill_global_kv_matches_serial_solo_cuda(layer_idx: int, ratio: int):
    """Packed (B=4, W=128, P=512) prefill writes matching compressed KV records and pending state per lane."""
    from b12x.preparation import autotune_effort as b12x_autotune_effort
    from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    cfg = ModelConfig(
        {
            **TEXT_GEOMETRY,
            **QUALIFIED_ENCODER_SCHEDULE,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "compress_rope_theta": 10000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "factor": 40.0,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
            },
        },
        {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0",
         "expert_dtype": "fp4", "activation_scheme": "dynamic"},
    )
    gen = torch.Generator(device=device).manual_seed(71500 + layer_idx)
    weights = {
        "compressor": {
            "norm": (torch.rand(512, dtype=torch.float32, device=device, generator=gen) + 0.5).contiguous(),
            "values": (torch.randn((512, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous(),
        },
        "index_k": (torch.randn((128, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous(),
        "index_norm": (torch.rand(128, dtype=torch.bfloat16, device=device, generator=gen) + 0.5).contiguous(),
    }
    if ratio == 2:
        weights["compressor"]["gates"] = (
            torch.randn((512, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
        ).contiguous()

    pool_packed = ContinuationPool.allocate(cfg, 6, 32, device, dspark=False)
    pool_serial = ContinuationPool.allocate(cfg, 6, 32, device, dspark=False)
    rotary = ds_attention.Rotary(cfg, device)

    # Packed (B=4, W=128, P=512) vs solo (B=1, W=128).
    meta_packed = Metadata.allocate(512, 4, 8, device, max_query_tokens=128)
    meta_solo = Metadata.allocate(128, 1, 8, device, max_query_tokens=128)
    scr_packed = ds_attention.AttentionScratch.allocate(512, 1, device, candidate_tokens=512)
    scr_solo = ds_attention.AttentionScratch.allocate(128, 1, device, candidate_tokens=128)
    src_packed = torch.zeros((512, 5120), dtype=torch.bfloat16, device=device)
    src_solo = torch.zeros((128, 5120), dtype=torch.bfloat16, device=device)

    with b12x_autotune_effort("off"):
        session = RecordedPreparationSession(
            device=device, checkpoint=f"test-packed-gkv-{layer_idx}",
            workload_schema="verify", numerical_policy="default", autotune_effort="off",
        )
        session.__enter__()
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)

        wm_packed = ds_attention.AttentionIndices(
            meta_packed, mode="prefill", tokens=512, page_size=128 + 128, width=128, ratios=(ratio,),
        )
        geom_p = wm_packed.compressed(ratio)
        idx_packed = PreparedMXFP4Indexer(
            scr_packed.index_query[:512], scr_packed.index_weights[:512],
            pool_packed.pages[f"layer{layer_idx}.index_page"],
            meta_packed.token_page_table[:512], geom_p.lengths[:512], geom_p.active_width,
            scr_packed.selected[:512], page_size=128 // ratio, session=session, name="idx_packed",
            workspace=arena, mode="prefill",
        ).functional(session=session)
        kv_packed = ds_attention.PreparedGlobalKV(
            layer_idx, weights, src_packed, scr_packed, meta_packed, pool_packed, rotary,
            session=session, name="kv_packed", indices=wm_packed, examples={},
        )
        wm_packed.functional()

        wm_solo = ds_attention.AttentionIndices(
            meta_solo, mode="prefill", tokens=128, page_size=128 + 128, width=128, ratios=(ratio,),
        )
        geom_s = wm_solo.compressed(ratio)
        idx_solo = PreparedMXFP4Indexer(
            scr_solo.index_query[:128], scr_solo.index_weights[:128],
            pool_serial.pages[f"layer{layer_idx}.index_page"],
            meta_solo.token_page_table[:128], geom_s.lengths[:128], geom_s.active_width,
            scr_solo.selected[:128], page_size=128 // ratio, session=session, name="idx_solo",
            workspace=arena, mode="prefill",
        ).functional(session=session)
        kv_solo = ds_attention.PreparedGlobalKV(
            layer_idx, weights, src_solo, scr_solo, meta_solo, pool_serial, rotary,
            session=session, name="kv_solo", indices=wm_solo, examples={},
        )
        wm_solo.functional()
        session.tune(show_progress=False)

    try:
        # Three active lanes covering the W_req=128 boundary, odd start with pending carry,
        # and odd length leaving a pending carry, plus 1 inactive lane (row 3).
        lanes = [
            # (state_row, start_pos, length, pages)
            (1, 0, 128, [0, 1, 2, 3, 4, 5, 6, 7]),
            (2, 17, 100, [8, 9, 10, 11, 12, 13, 14, 15]),
            (3, 128, 65, [16, 17, 18, 19, 20, 21, 22, 23]),
        ]
        lane_inputs = [
            (torch.randn((length, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
            for _, _, length, _ in lanes
        ]
        init_pv = torch.randn((6, 512), dtype=torch.float32, device=device, generator=gen)
        init_pg = torch.randn((6, 512), dtype=torch.float32, device=device, generator=gen)
        init_pos = torch.tensor([-1, -1, 16, -1, -1, -1], dtype=torch.int64, device=device).unsqueeze(1)

        for pool in (pool_packed, pool_serial):
            pool.backing.fill_(0x5A)
            pool.pages[f"layer{layer_idx}.latent_page"].zero_()
            pool.pages[f"layer{layer_idx}.index_page"].zero_()
            if ratio == 2:
                pool.region(f"layer{layer_idx}.pending_values").copy_(init_pv)
                pool.region(f"layer{layer_idx}.pending_gates").copy_(init_pg)
                pool.region(f"layer{layer_idx}.pending_position").copy_(init_pos)

        # 1. Run single packed (B=4, W=128, P=512) forward.
        total_tokens = sum(length for _, _, length, _ in lanes)
        src_packed.zero_()
        meta_packed.starts.copy_(torch.tensor([0, 17, 128, 0], dtype=torch.int64, device=device))
        meta_packed.lengths.copy_(torch.tensor([128, 100, 65, 0], dtype=torch.int32, device=device))
        meta_packed.query_start_loc.copy_(torch.tensor([0, 128, 228, 293, 293], dtype=torch.int32, device=device))
        meta_packed.live_counts.copy_(torch.tensor([total_tokens, 3], dtype=torch.int32, device=device))
        meta_packed.state_rows.copy_(torch.tensor([1, 2, 3, 0], dtype=torch.int64, device=device))
        meta_packed.page_table.fill_(-1)
        meta_packed.token_page_table.fill_(-1)
        meta_packed.positions.fill_(-1)
        meta_packed.requests.fill_(3)
        cursor = 0
        for row, ((_, start_pos, length, pages), x) in enumerate(zip(lanes, lane_inputs, strict=True)):
            src_packed[cursor : cursor + length].copy_(x)
            meta_packed.positions[cursor : cursor + length] = torch.arange(
                start_pos, start_pos + length, dtype=torch.int64, device=device
            )
            meta_packed.requests[cursor : cursor + length] = row
            page_row = torch.tensor(pages, dtype=torch.int32, device=device)
            meta_packed.page_table[row].copy_(page_row)
            meta_packed.token_page_table[cursor : cursor + length].copy_(page_row.unsqueeze(0).expand(length, -1))
            cursor += length

        ind_p = wm_packed(meta_packed)
        kv_packed(src_packed, idx_packed, meta_packed, ind_p.compressed(ratio), angles=ind_p.angles[(True, ratio)])

        # 2. Run 3 serial solo (B=1, W=128) forwards.
        for (state_row, start_pos, length, pages), x in zip(lanes, lane_inputs, strict=True):
            src_solo.zero_()
            src_solo[:length].copy_(x)
            meta_solo.starts.fill_(start_pos)
            meta_solo.lengths.fill_(length)
            meta_solo.query_start_loc.copy_(torch.tensor([0, length], dtype=torch.int32, device=device))
            meta_solo.live_counts.copy_(torch.tensor([length, 1], dtype=torch.int32, device=device))
            meta_solo.state_rows.fill_(state_row)
            meta_solo.requests.zero_()
            meta_solo.positions.fill_(-1)
            meta_solo.positions[:length] = torch.arange(
                start_pos, start_pos + length, dtype=torch.int64, device=device
            )
            page_row = torch.tensor(pages, dtype=torch.int32, device=device)
            meta_solo.page_table[0].copy_(page_row)
            ind_s = wm_solo(meta_solo)
            kv_solo(src_solo, idx_solo, meta_solo, ind_s.compressed(ratio), angles=ind_s.angles[(True, ratio)])

        torch.cuda.synchronize()
        lat_p = pool_packed.pages[f"layer{layer_idx}.latent_page"]
        lat_s = pool_serial.pages[f"layer{layer_idx}.latent_page"]
        idx_p = pool_packed.pages[f"layer{layer_idx}.index_page"]
        idx_s = pool_serial.pages[f"layer{layer_idx}.index_page"]
        records_per_page = 128 // ratio

        # Compare every emitted record individually per lane and position (catching any boundary fault).
        emitted: set[tuple[int, int]] = set()
        for lane_idx, (_, start_pos, length, pages) in enumerate(lanes):
            for pos in range(start_pos, start_pos + length):
                if pos % ratio != ratio - 1:
                    continue
                compressed_idx = pos // ratio
                page_id = pages[compressed_idx // records_per_page]
                record_idx = compressed_idx % records_per_page
                emitted.add((page_id, record_idx))

                lp = _decode_latent_record(lat_p, page_id, record_idx)
                ls = _decode_latent_record(lat_s, page_id, record_idx)
                assert ls.abs().max().item() > 0.0, f"lane {lane_idx} pos {pos}: serial latent record is zero"
                assert lp.abs().max().item() > 0.0, f"lane {lane_idx} pos {pos}: packed latent record is zero"
                lat_cos = torch.nn.functional.cosine_similarity(lp.unsqueeze(0), ls.unsqueeze(0)).item()
                lat_rel = ((lp - ls).norm() / ls.norm()).item()
                # BF16 GEMM M-tile differences (512 vs 128) can flip occasional FP4 E2M1 / scale boundaries;
                # every emitted record must still match closely in direction and norm.
                assert lat_cos > 0.99, f"lane {lane_idx} pos {pos}: latent cosine {lat_cos:.6f}"
                assert lat_rel < 0.15, f"lane {lane_idx} pos {pos}: latent rel L2 {lat_rel:.4f}"

                ip = _decode_index_record(idx_p, page_id, record_idx, records_per_page)
                is_ = _decode_index_record(idx_s, page_id, record_idx, records_per_page)
                assert is_.abs().max().item() > 0.0, f"lane {lane_idx} pos {pos}: serial index record is zero"
                assert ip.abs().max().item() > 0.0, f"lane {lane_idx} pos {pos}: packed index record is zero"
                idx_cos = torch.nn.functional.cosine_similarity(ip.unsqueeze(0), is_.unsqueeze(0)).item()
                idx_rel = ((ip - is_).norm() / is_.norm()).item()
                assert idx_cos > 0.985, f"lane {lane_idx} pos {pos}: index cosine {idx_cos:.6f}"
                assert idx_rel < 0.20, f"lane {lane_idx} pos {pos}: index rel L2 {idx_rel:.4f}"

        assert len(emitted) == (128 + 100 + 65 if ratio == 1 else 64 + 50 + 32)

        # Verify every untouched record (both unwritten slots in active pages and all inactive pages)
        # remains bit-for-bit zero in both pools.
        for page_id in range(lat_p.shape[0]):
            lat_rows_p = lat_p[page_id].view(records_per_page, 288)
            lat_rows_s = lat_s[page_id].view(records_per_page, 288)
            idx_data_p = idx_p[page_id, : records_per_page * 64].view(records_per_page, 64)
            idx_data_s = idx_s[page_id, : records_per_page * 64].view(records_per_page, 64)
            idx_scale_p = idx_p[page_id, records_per_page * 64 :].view(records_per_page, 4)
            idx_scale_s = idx_s[page_id, records_per_page * 64 :].view(records_per_page, 4)
            for record_idx in range(records_per_page):
                if (page_id, record_idx) in emitted:
                    continue
                assert lat_rows_p[record_idx].eq(0).all() and lat_rows_s[record_idx].eq(0).all(), (
                    f"untouched latent slot ({page_id}, {record_idx}) modified"
                )
                assert idx_data_p[record_idx].eq(0).all() and idx_data_s[record_idx].eq(0).all(), (
                    f"untouched index data ({page_id}, {record_idx}) modified"
                )
                assert idx_scale_p[record_idx].eq(0).all() and idx_scale_s[record_idx].eq(0).all(), (
                    f"untouched index scale ({page_id}, {record_idx}) modified"
                )

        if ratio == 2:
            assert torch.equal(
                pool_packed.region(f"layer{layer_idx}.pending_position"),
                pool_serial.region(f"layer{layer_idx}.pending_position"),
            )
            pv_diff = (
                pool_packed.region(f"layer{layer_idx}.pending_values")
                - pool_serial.region(f"layer{layer_idx}.pending_values")
            ).abs().max().item()
            pg_diff = (
                pool_packed.region(f"layer{layer_idx}.pending_gates")
                - pool_serial.region(f"layer{layer_idx}.pending_gates")
            ).abs().max().item()
            assert pv_diff < 1e-2, f"pending_values max diff {pv_diff}"
            assert pg_diff < 1e-2, f"pending_gates max diff {pg_diff}"
            # Sentinel row 0 and unused rows 4..5 remain untouched.
            assert torch.equal(
                pool_packed.region(f"layer{layer_idx}.pending_values")[0], init_pv[0]
            )
            assert torch.equal(
                pool_packed.region(f"layer{layer_idx}.pending_values")[4:], init_pv[4:]
            )
    finally:
        session.__exit__(None, None, None)


@torch.no_grad()
@pytest.mark.parametrize(
    "batch,max_q,packed_cap,lengths,starts",
    [
        (2, 1024, 2048, [1024, 17], [0, 300]),
        (4, 512, 2048, [512, 0, 129, 128], [0, 99, 50, 4096]),
        (8, 256, 2048, [256, 1, 0, 128, 129, 255, 64, 199], [0, 10, 0, 17, 127, 500, 1024, 2048]),
    ],
)
def test_wide_packed_prefill_decoder_suffix_cuda_graph_replay_and_parity(
    batch, max_q, packed_cap, lengths, starts
):
    from hyperflare_recipes.components.window_indices import PreparedWindowIndices
    from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix

    device = torch.device("cuda", 0)
    blocks = 32
    expected_cap = min(packed_cap, batch * 128)
    source = Metadata.allocate(packed_cap, batch, blocks, device, max_query_tokens=max_q)
    packing = PreparedDecoderSuffix(source, window=128).functional()
    win_op = PreparedWindowIndices(
        Metadata.allocate(expected_cap, batch, blocks, device, max_query_tokens=128),
        mode="prefill", tokens=expected_cap, page_size=256, width=128,
    ).functional()
    values = torch.empty((packed_cap, 16), dtype=torch.bfloat16, device=device)
    out_gathered = torch.empty((expected_cap, 16), dtype=torch.bfloat16, device=device)
    out_positions = torch.empty((expected_cap,), dtype=torch.int64, device=device)
    out_samples = torch.empty((batch,), dtype=torch.int64, device=device)
    out_replay_start = torch.empty((batch,), dtype=torch.int64, device=device)
    out_win_lengths = torch.empty((expected_cap,), dtype=torch.int32, device=device)

    def step():
        packed = packing.begin(source)
        win = win_op(packed.metadata, replay_start=packed.replay_start)
        out_gathered.copy_(packed.gather(values))
        out_positions.copy_(packed.metadata.positions)
        out_samples.copy_(packed.metadata.sample_indices)
        out_replay_start.copy_(packed.replay_start)
        out_win_lengths.copy_(win.window_lengths)

    compiled = compile_forward(step)
    compiled()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()

    # Poison source values and outputs with NaN on pruned prefix & padding rows before replay.
    values.fill_(float("nan"))
    out_gathered.fill_(float("nan"))
    source.page_table.copy_(torch.arange(batch * blocks, dtype=torch.int32, device=device).view(batch, blocks))
    source.starts.copy_(torch.tensor(starts, dtype=torch.int64, device=device))
    source.lengths.copy_(torch.tensor(lengths, dtype=torch.int32, device=device))
    ends = source.lengths.cumsum(0, dtype=torch.int32)
    source.query_start_loc[0] = 0
    source.query_start_loc[1:].copy_(ends)
    source.state_rows.copy_(torch.arange(batch, dtype=torch.int64, device=device) + 1)
    total_src = int(ends[-1].item())
    source.live_counts.copy_(
        torch.tensor([total_src, sum(1 for x in lengths if x > 0)], dtype=torch.int32, device=device)
    )
    source.sample_indices.copy_((ends - 1).clamp(0, packed_cap - 1).to(torch.int64))
    source.token_ids.zero_()
    source.positions.fill_(-1)
    cur = 0
    for r, (ql, st) in enumerate(zip(lengths, starts)):
        if ql > 0:
            source.token_ids[cur : cur + ql] = torch.arange(ql, device=device) + 1000 * (r + 1)
            source.positions[cur : cur + ql] = torch.arange(st, st + ql, device=device)
            kept = min(ql, 128)
            skipped = ql - kept
            # Populate only retained suffix rows; pruned prefix rows remain NaN to prove zero leakage.
            values[cur + skipped : cur + ql] = (
                torch.arange(kept, dtype=torch.float32, device=device)[:, None] * 0.01 + (r + 1)
            ).to(torch.bfloat16)
        cur += ql

    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before

    expected_kept = [min(ql, 128) for ql in lengths]
    expected_total = sum(expected_kept)
    assert not torch.isnan(out_gathered).any()
    assert torch.all(out_gathered[expected_total:] == 0)
    assert torch.all(out_positions[expected_total:] == -1)

    solo_meta = Metadata.allocate(max_q, 1, blocks, device, max_query_tokens=max_q)
    solo_pack = PreparedDecoderSuffix(solo_meta, window=128).functional()
    solo_win_op = PreparedWindowIndices(
        Metadata.allocate(128, 1, blocks, device, max_query_tokens=128),
        mode="prefill", tokens=128, page_size=256, width=128,
    ).functional()
    src_cur = 0
    out_cur = 0
    for r, (ql, st) in enumerate(zip(lengths, starts)):
        k = expected_kept[r]
        if k > 0:
            assert int(out_samples[r].item()) == out_cur + k - 1
            solo_meta.page_table.copy_(source.page_table[r : r + 1])
            solo_meta.starts.fill_(st)
            solo_meta.lengths.fill_(ql)
            solo_meta.query_start_loc.copy_(torch.tensor([0, ql], dtype=torch.int32, device=device))
            solo_meta.state_rows.fill_(r + 1)
            solo_meta.live_counts.copy_(torch.tensor([ql, 1], dtype=torch.int32, device=device))
            solo_meta.sample_indices.fill_(ql - 1)
            solo_meta.positions.fill_(-1)
            solo_meta.positions[:ql] = source.positions[src_cur : src_cur + ql]
            solo_vals = torch.full((max_q, 16), float("nan"), dtype=torch.bfloat16, device=device)
            solo_vals[:ql] = values[src_cur : src_cur + ql]
            solo_res = solo_pack.begin(solo_meta)
            solo_win = solo_win_op(solo_res.metadata, replay_start=solo_res.replay_start)
            sl = slice(out_cur, out_cur + k)
            assert torch.equal(out_gathered[sl], solo_res.gather(solo_vals)[:k])
            assert torch.equal(out_positions[sl], solo_res.metadata.positions[:k])
            assert int(out_replay_start[r].item()) == int(solo_res.replay_start.item())
            assert torch.equal(out_win_lengths[sl], solo_win.window_lengths[:k])
        src_cur += ql
        out_cur += k
