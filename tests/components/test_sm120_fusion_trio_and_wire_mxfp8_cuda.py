# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 GPU parity, torch.compile, CUDA-graph capture, and TP2 tests for #372/#377/#382 and PreparedWireMxfp8RSAG."""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from b12x._lib.intrinsics.reference import as_grouped_scale_view
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import blockscaled
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mxfp8, nvfp4
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.collectives import (
    PreparedWireMxfp8RSAG,
    create_wire_mxfp8_rsag_runtime,
)
from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
from hyperflare_recipes.components.linear import QuantizedProjection
from hyperflare_recipes.components.paged_attention import (
    PreparedFusedRoPEFP8KVWriter,
    PreparedPagedAttention,
    build_rope_cos_sin_cache,
)
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm


def _requires_sm12x() -> None:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run GPU tests")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    major, _ = torch.cuda.get_device_capability(0)
    if major != 12:
        pytest.skip(f"SM120/SM121 required, found sm_{major}x")


def _quantize_mxfp8_weight(w_bf16: torch.Tensor) -> blockscaled.MXFP8LinearWeight:
    out_features, in_features = (int(d) for d in w_bf16.shape)
    device = w_bf16.device
    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(out_features, in_features)
    rows = mxfp8.dense_rows_from_bases(
        torch.empty(v_sh, dtype=torch.float8_e4m3fn, device=device),
        torch.full(sr_sh, 127, dtype=torch.uint8, device=device),
        torch.full(sm_sh, 127, dtype=torch.uint8, device=device),
    )
    mxfp8.quantize_mxfp8_rows_cute(w_bf16, rows.values, rows.scale_rows, rows.scale_mma)
    torch.cuda.synchronize(device)
    return blockscaled.MXFP8LinearWeight(
        weight=rows,
        in_features=in_features,
        out_features=out_features,
        padded_in_features=in_features,
    )


def _quantize_nvfp4_weight(
    w_bf16: torch.Tensor, *, act_global_scale: float = 1.0
) -> blockscaled.NVFP4LinearWeight:
    out_features, in_features = (int(d) for d in w_bf16.shape)
    device = w_bf16.device
    amax = float(w_bf16.float().abs().max().item())
    w_gs_val = (448.0 * 6.0) / max(amax, 1e-4)
    w_gs = torch.tensor([w_gs_val], dtype=torch.float32, device=device)
    q_plan = nvfp4.plan(out_features, in_features, invocation={"dtype": "bfloat16"})
    q_out = nvfp4.allocate_outputs(q_plan, device=device)
    with PreparationSession(device=device) as q_sess:
        q_sess.prepare(
            (
                q_plan.request(
                    name="quant_w",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(w_bf16, w_gs, q_out)
                    ),
                ),
            ),
            autotune=False,
        )
        nvfp4.run(plan=q_plan, x=w_bf16, global_scale=w_gs, outputs=q_out)
        torch.cuda.synchronize(device)
    scale_mma = as_grouped_scale_view(
        q_out.scale_storage.reshape(1, -1), out_features, in_features
    )
    act_gs = torch.tensor([act_global_scale], dtype=torch.float32, device=device)
    return blockscaled.NVFP4LinearWeight(
        values=q_out.packed_a_storage.squeeze(0).contiguous(),
        scale_mma=scale_mma,
        global_scale=w_gs,
        global_scale_kind="reciprocal",
        in_features=in_features,
        out_features=out_features,
        activation_global_scale=act_gs,
    )


def test_prepared_rmsnorm_mxfp8_prequantized_projection_cuda() -> None:
    _requires_sm12x()
    device = torch.device("cuda", 0)
    torch.manual_seed(101)
    m, k, n = 128, 1024, 512

    residual = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
    update = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.5
    norm_w = torch.randn((k,), dtype=torch.bfloat16, device=device) * 0.2
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.1
    w_mx = _quantize_mxfp8_weight(w_bf16)

    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(m, k)
    enc = mxfp8.dense_rows_from_bases(
        torch.zeros(v_sh, dtype=torch.float8_e4m3fn, device=device),
        torch.zeros(sr_sh, dtype=torch.uint8, device=device),
        torch.zeros(sm_sh, dtype=torch.uint8, device=device),
    )
    normed_decl = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    out_decl = torch.zeros((m, n), dtype=torch.bfloat16, device=device)

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="fusion-trio-rmsnorm",
        workload_schema="test",
        numerical_policy="mxfp8",
        autotune_effort="off",
        compile_workers=2,
    ) as session:
        session.register_scratch(arena)
        norm = PreparedRMSNorm(
            residual.clone(),
            norm_w,
            normed_decl,
            residual=update,
            eps=1e-6,
            zero_centered=True,
            session=session,
            name="rms_mxfp8",
            encoded=enc,
        ).functional()
        proj = QuantizedProjection(
            normed_decl,
            w_mx,
            out_decl,
            session=session,
            name="proj_mxfp8",
            workspace=arena,
            activation_mode="quantized",
            encoded=enc,
        ).functional(session=session)
        session.tune(show_progress=False)

        def _forward(res_, upd_):
            bases, bf16_norm = norm(res_, upd_)
            out = proj(res_, encoded_bases=bases, prequantized=True)
            return out, bf16_norm

        compiled = torch.compile(_forward, fullgraph=True)
        res_run = residual.clone()
        with kernel_resolution_guard():
            out_fused, bf16_norm = compiled(res_run, update)
        torch.cuda.synchronize(device)

        # CUDA graph capture + zero-allocation replay.
        res_graph = residual.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), kernel_resolution_guard():
            out_g, bf16_g = _forward(res_graph, update)
        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_allocated(device)
        res_graph.copy_(residual)
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == alloc_before

    # Reference parity.
    ref_added = (residual.float() + update.float()).to(torch.bfloat16)
    torch.testing.assert_close(res_run, ref_added, atol=0.0, rtol=0.0)
    torch.testing.assert_close(res_graph, ref_added, atol=0.0, rtol=0.0)
    var = ref_added.float().pow(2).mean(dim=-1, keepdim=True)
    ref_norm = (ref_added.float() * torch.rsqrt(var + 1e-6) * (1.0 + norm_w.float())).to(torch.bfloat16)
    torch.testing.assert_close(bf16_norm, ref_norm, atol=2e-2, rtol=2e-2)
    ref_out = ref_norm.float() @ w_bf16.float().T
    cos = torch.nn.functional.cosine_similarity(out_fused.float().flatten(), ref_out.flatten(), dim=0)
    assert cos.item() > 0.995
    torch.testing.assert_close(out_g, out_fused, atol=0.0, rtol=0.0)


def test_prepared_gated_rmsnorm_nvfp4_prequantized_projection_cuda() -> None:
    _requires_sm12x()
    device = torch.device("cuda", 0)
    torch.manual_seed(202)
    m, heads, dim, n = 128, 8, 128, 512
    width = heads * dim

    hidden = torch.randn((m, heads, dim), dtype=torch.bfloat16, device=device) * 0.4
    gate = torch.randn((m, heads, dim), dtype=torch.bfloat16, device=device) * 0.4
    weight = torch.randn((heads, dim), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    live = torch.tensor([m], dtype=torch.int32, device=device)
    w_bf16 = torch.randn((n, width), dtype=torch.bfloat16, device=device) * 0.1
    w_fp4 = _quantize_nvfp4_weight(w_bf16, act_global_scale=1.0)

    sf_shape = nvfp4.fused_gated_rmsnorm_nvfp4_scale_shape(m, heads, dim)
    nvfp4_enc = (
        torch.zeros((m, width // 2), dtype=torch.uint8, device=device),
        torch.zeros(sf_shape, dtype=torch.uint8, device=device),
    )
    gated_decl = torch.zeros((m, width), dtype=torch.bfloat16, device=device)
    out_decl = torch.zeros((m, n), dtype=torch.bfloat16, device=device)

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="fusion-trio-gated-nvfp4",
        workload_schema="test",
        numerical_policy="nvfp4",
        autotune_effort="off",
        compile_workers=2,
    ) as session:
        session.register_scratch(arena)
        gnorm = PreparedGatedRMSNorm(
            hidden,
            gate,
            weight,
            None,
            live,
            eps=1e-6,
            activation="silu",
            norm_before_gate=False,
            session=session,
            name="gated_nvfp4",
            encoded=nvfp4_enc,
            global_scale=w_fp4.activation_global_scale,
        ).functional(session=session, dynamic_live=True)
        proj = QuantizedProjection(
            gated_decl,
            w_fp4,
            out_decl,
            session=session,
            name="proj_nvfp4",
            workspace=arena,
            activation_mode="quantized",
            encoded=nvfp4_enc,
        ).functional(session=session)
        session.tune(show_progress=False)

        def _forward(h_, g_, live_):
            bases = gnorm(h_, g_, live=live_)
            return proj(h_.flatten(1), encoded_bases=bases, prequantized=True)

        compiled = torch.compile(_forward, fullgraph=True)
        with kernel_resolution_guard():
            out_fused = compiled(hidden, gate, live)
        torch.cuda.synchronize(device)

    # Reference: norm_before_gate=False -> h_gated = hidden * silu(gate), then RMSNorm * weight, then GEMM.
    h_f = hidden.float() * torch.nn.functional.silu(gate.float())
    var = h_f.pow(2).mean(dim=-1, keepdim=True)
    ref_gated = (h_f * torch.rsqrt(var + 1e-6) * weight.float()).to(torch.bfloat16).flatten(1)
    ref_out = ref_gated.float() @ w_bf16.float().T
    cos = torch.nn.functional.cosine_similarity(out_fused.float().flatten(), ref_out.flatten(), dim=0)
    assert cos.item() > 0.985


def test_prepared_fused_rope_fp8_kv_writer_and_attention_readback_cuda() -> None:
    _requires_sm12x()
    device = torch.device("cuda", 0)
    torch.manual_seed(303)
    tokens, hq, hkv, dk, dv, page_size = 8, 8, 2, 128, 128, 64
    num_pages = 4

    q = torch.randn((tokens, hq, dk), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((tokens, hkv, dk), dtype=torch.bfloat16, device=device) * 0.5
    v = torch.randn((tokens, hkv, dv), dtype=torch.bfloat16, device=device) * 0.5
    q_out = torch.empty_like(q)
    k_cache = torch.zeros((num_pages, page_size, hkv, dk), dtype=torch.float8_e4m3fn, device=device)
    v_cache = torch.zeros((num_pages, page_size, hkv, dv), dtype=torch.float8_e4m3fn, device=device)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dk, 2, dtype=torch.float32, device=device) / dk))
    cos_sin = build_rope_cos_sin_cache(inv_freq, 64)
    qw = torch.ones((dk,), dtype=torch.bfloat16, device=device)
    kw = torch.ones((dk,), dtype=torch.bfloat16, device=device)

    page_table = torch.zeros((1, num_pages), dtype=torch.int32, device=device)
    lengths = torch.tensor([tokens], dtype=torch.int32, device=device)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    attn_out = torch.empty((tokens, hq, dv), dtype=torch.bfloat16, device=device)

    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="fusion-trio-rope-fp8-kv",
        workload_schema="test",
        numerical_policy="fp8-kv",
        autotune_effort="off",
        compile_workers=2,
    ) as session:
        session.register_scratch(arena)
        writer = PreparedFusedRoPEFP8KVWriter(
            q,
            k,
            v,
            k_cache,
            v_cache,
            slots,
            session=session,
            name="rope_fp8_kv",
            q_out=q_out,
            q_norm_weight=qw,
            k_norm_weight=kw,
            v_norm=True,
            cos_sin_cache=cos_sin,
            positions=positions,
            rotary_dim=dk,
            rope_style="neox",
            eps=1e-6,
            weight_offset=1.0,
        ).functional()
        attn = PreparedPagedAttention(
            q_out,
            k_cache,
            v_cache,
            page_table,
            lengths,
            cu,
            attn_out,
            mode="prefill",
            session=session,
            workspace=arena,
            name="paged_attn",
        ).functional(session=session)
        session.tune(show_progress=False)

        def _forward(q_, k_, v_, slots_, pos_):
            q_rot = writer(q_, k_, v_, slots_, pos_)
            return attn(q_rot)

        compiled = torch.compile(_forward, fullgraph=True)
        with kernel_resolution_guard():
            out = compiled(q, k, v, slots, positions)
        torch.cuda.synchronize(device)

    assert torch.isfinite(out).all()
    assert (k_cache[0, :tokens].float().abs().sum() > 0).item()
    assert (v_cache[0, :tokens].float().abs().sum() > 0).item()


def _tp2_wire_mxfp8_worker(rank: int, world_size: int, store_path: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    try:
        rows, hidden, out_features = 16, 1024, 256
        shard_rows = rows // world_size
        rt = create_wire_mxfp8_rsag_runtime(
            dist.group.WORLD, device, max_rows=rows, hidden_size=hidden
        )
        assert rt.rs_wire == "bf16"
        try:
            torch.manual_seed(500 + rank)
            inp = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
            torch.manual_seed(777)
            norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=device) * 0.2
            w_bf16 = torch.randn((out_features, hidden), dtype=torch.bfloat16, device=device) * 0.1
            w_mx = _quantize_mxfp8_weight(w_bf16)
            torch.manual_seed(600 + rank)
            residual = torch.randn((shard_rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
            residual_out = torch.empty_like(residual)

            v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(rows, hidden)
            enc = mxfp8.dense_rows_from_bases(
                torch.zeros(v_sh, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(sr_sh, dtype=torch.uint8, device=device),
                torch.zeros(sm_sh, dtype=torch.uint8, device=device),
            )
            out_decl = torch.zeros((rows, out_features), dtype=torch.bfloat16, device=device)
            arena = ScratchArena(device, overlap=False)

            coordinator = CollectivePreparation(dist.group.WORLD)
            with RecordedPreparationSession(
                device=device,
                checkpoint="fusion-trio-wire-mxfp8",
                workload_schema="test",
                numerical_policy="mxfp8",
                autotune_effort="off",
                compile_workers=2,
                coordinator=coordinator,
            ) as session:
                session.register_scratch(arena)
                comm = PreparedWireMxfp8RSAG(
                    inp,
                    norm_w,
                    eps=1e-6,
                    runtime=rt,
                    session=session,
                    coordinator=coordinator,
                    name="wire_rsag",
                    residual=residual,
                    residual_out=residual_out,
                ).functional(session=session)
                proj = QuantizedProjection(
                    inp,
                    w_mx,
                    out_decl,
                    session=session,
                    name="proj_after_rsag",
                    workspace=arena,
                    activation_mode="quantized",
                    encoded=enc,
                ).functional(session=session)
                session.tune(show_progress=False)

                def _forward(inp_, res_):
                    bases, res_o = comm(inp_, res_)
                    out_ = proj(inp_, encoded_bases=bases, prequantized=True)
                    return out_, res_o

                compiled = torch.compile(_forward, fullgraph=True)
                with kernel_resolution_guard():
                    out_fused, res_o = compiled(inp, residual)
                torch.cuda.synchronize(device)

            all_inps = [torch.empty_like(inp.cpu()) for _ in range(world_size)]
            all_res = [torch.empty_like(residual.cpu()) for _ in range(world_size)]
            dist.all_gather(all_inps, inp.cpu())
            dist.all_gather(all_res, residual.cpu())
            summed = sum(t.float() for t in all_inps)
            full_res = torch.cat([t.float() for t in all_res], dim=0)
            added = (summed + full_res).to(torch.bfloat16)
            torch.testing.assert_close(
                res_o.cpu(),
                added[rank * shard_rows : (rank + 1) * shard_rows],
                atol=1e-2,
                rtol=1e-2,
            )
            var = added.float().pow(2).mean(dim=-1, keepdim=True)
            normed = (added.float() * torch.rsqrt(var + 1e-6) * norm_w.cpu().float()).to(torch.bfloat16)
            ref_out = normed.float() @ w_bf16.cpu().float().T
            cos = torch.nn.functional.cosine_similarity(
                out_fused.cpu().float().flatten(), ref_out.flatten(), dim=0
            )
            assert cos.item() > 0.995
            dist.barrier()
        finally:
            rt.close()
    finally:
        dist.destroy_process_group()


def test_prepared_wire_mxfp8_rsag_tp2_with_projection_cuda(tmp_path) -> None:
    _requires_sm12x()
    if os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1":
        pytest.skip("set FLARE_RUN_TP_CUDA_TESTS=1 to run TP2 GPU tests")
    if torch.cuda.device_count() < 2:
        pytest.skip("2 CUDA devices required")
    store_path = str(tmp_path / "wire_mxfp8_component_tp2_store")
    mp.spawn(_tp2_wire_mxfp8_worker, args=(2, store_path), nprocs=2, join=True)
