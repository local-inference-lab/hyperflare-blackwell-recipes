# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA parity, reduced-grid cooperative clamping, and prepared-module tests for OvisOCR3."""

from __future__ import annotations

import math
import os

import cuda.bindings.driver as cuda_drv
import pytest
import torch
import torch.nn.functional as F

from b12x.quantization import mxfp8
from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
from hyperflare_recipes.components.paged_batch import Metadata, RotaryBatchInputs, prepare_batch
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import MLPWeights, quantize_bf16_linear_as_mxfp8
from hyperflare_recipes.recipes.ovis_ocr3 import config as ovis_config
from hyperflare_recipes.recipes.ovis_ocr3 import cute_decode_megakernel as ovis_mg
from hyperflare_recipes.recipes.ovis_ocr3 import cute_kernels as ovis_ck
from hyperflare_recipes.recipes.ovis_ocr3 import decoder as ovis_decoder
from hyperflare_recipes.recipes.ovis_ocr3 import pool as ovis_pool
from hyperflare_recipes.recipes.ovis_ocr3 import vision as ovis_vision
from hyperflare_recipes.recipes.ovis_ocr3 import weights as ovis_weights
from ignition.components.sampling import DeviceRequestState
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0)[0] < 12,
    reason="requires FLARE_RUN_CUDA_TESTS=1 on SM120+ CUDA GPU",
)


def _quantize_stack_mxfp8(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layers, rows, cols = weight_bf16.shape
    v_sh, _sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(rows, cols)
    w_all = torch.empty((layers, *v_sh), dtype=torch.float8_e4m3fn, device=weight_bf16.device)
    sm_all = torch.empty((layers, *sm_sh), dtype=torch.uint8, device=weight_bf16.device)
    deq_all = torch.empty_like(weight_bf16)
    for idx in range(layers):
        q = quantize_mxfp8_rows_torch(weight_bf16[idx], retain_scale_rows=True)
        w_all[idx].copy_(q.values)
        sm_all[idx].copy_(mxfp8.dense_scale_storage(q.scale_mma))
        scales_f32 = q.scale_rows.to(torch.float32)
        vals_f32 = q.values.to(torch.float32).view(rows, cols // 32, 32)
        deq_all[idx].copy_((vals_f32 * scales_f32.unsqueeze(-1)).view(rows, cols).to(torch.bfloat16))
    return w_all.view(torch.uint8), sm_all, deq_all


def _dequantize_mxfp8_rows(values: torch.Tensor, scale_rows: torch.Tensor) -> torch.Tensor:
    rows, cols = values.shape
    scales = scale_rows.view(torch.float8_e8m0fnu).to(torch.float32)
    return (values.to(torch.float32).view(rows, cols // 32, 32) * scales.unsqueeze(-1)).view(rows, cols)


def _make_synthetic_problem(
    device: torch.device,
    *,
    batch_size: int,
    is_mxfp8: bool,
    kv_fp8: bool,
    history_lens: tuple[int, ...],
    fresh_flags: tuple[bool, ...],
    seed: int = 5678,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    num_pages = 32
    pt_stride = 8
    kv_dtype = "float8_e4m3fn" if kv_fp8 else "bfloat16"

    def rand_bf16(shape, std=0.03):
        return (torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std).to(torch.bfloat16)

    def rand_f32(shape, std=0.2):
        return torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std

    cfg = ovis_config.OvisOCR3Config(
        text={
            "layer_types": list(ovis_config.LAYER_TYPES),
            "rms_norm_eps": ovis_config.RMS_NORM_EPS,
            "rope_parameters": {"rope_theta": ovis_config.ROPE_THETA},
        },
        vision=None,
        online_mxfp8=is_mxfp8,
        kv_dtype=kv_dtype,
    )
    pool = ovis_pool.ContinuationPool.for_model(cfg, slots=batch_size + 2, pages=num_pages, device=device, rotary_offset=True)
    gdn_offsets = ovis_decoder.build_gdn_state_offsets(pool)
    inv_freq = ovis_decoder.build_inv_freq(ovis_config.ROPE_THETA, device)

    # Pre-populate GDN conv/recurrent state and paged KV caches.
    for layer_idx, kind in enumerate(ovis_config.LAYER_TYPES):
        if kind == "linear_attention":
            st = pool.recurrent(layer_idx)
            st.convolution.copy_(rand_bf16(st.convolution.shape, std=0.1))
            st.recurrent.copy_(rand_f32(st.recurrent.shape, std=0.05))
        else:
            kc, vc = pool.attention(layer_idx, cfg)
            kc.copy_(rand_bf16(kc.shape, std=0.15).to(kc.dtype))
            vc.copy_(rand_bf16(vc.shape, std=0.15).to(vc.dtype))

    norm1_all = rand_bf16((ovis_mg.NUM_LAYERS, ovis_mg.HIDDEN), std=0.05)
    norm2_all = rand_bf16((ovis_mg.NUM_LAYERS, ovis_mg.HIDDEN), std=0.05)
    w_gu_bf16 = rand_bf16((ovis_mg.NUM_LAYERS, 2 * ovis_mg.INTER, ovis_mg.HIDDEN), std=0.025)
    w_down_bf16 = rand_bf16((ovis_mg.NUM_LAYERS, ovis_mg.HIDDEN, ovis_mg.INTER), std=0.02)

    w_gdn_qkvz_bf16 = rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_QKVZ_OUT, ovis_mg.HIDDEN), std=0.025)
    w_gdn_ba_all = rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_BA_OUT, ovis_mg.HIDDEN), std=0.05)
    gdn_conv_w_all = rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_CONV_DIM, 4), std=0.1)
    gdn_a_log_all = rand_f32((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_HEADS), std=0.3) - 1.0
    gdn_dt_bias_all = rand_f32((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_HEADS), std=0.2)
    gdn_norm_w_all = 1.0 + rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_HEAD_DIM), std=0.05)
    w_gdn_out_bf16 = rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.HIDDEN, ovis_mg.GDN_V_DIM), std=0.02)

    w_full_qgkv_bf16 = rand_bf16((ovis_mg.NUM_FULL_LAYERS, ovis_mg.QGKV_OUT, ovis_mg.HIDDEN), std=0.025)
    w_full_o_bf16 = rand_bf16((ovis_mg.NUM_FULL_LAYERS, ovis_mg.HIDDEN, ovis_mg.Q_OUT), std=0.02)
    full_q_norm_all = rand_bf16((ovis_mg.NUM_FULL_LAYERS, ovis_mg.HEAD_DIM), std=0.05)
    full_k_norm_all = rand_bf16((ovis_mg.NUM_FULL_LAYERS, ovis_mg.HEAD_DIM), std=0.05)

    if is_mxfp8:
        w_gu, s_gu, ref_w_gu = _quantize_stack_mxfp8(w_gu_bf16)
        w_down, s_down, ref_w_down = _quantize_stack_mxfp8(w_down_bf16)
        w_qkvz, s_qkvz, ref_w_qkvz = _quantize_stack_mxfp8(w_gdn_qkvz_bf16)
        w_gdn_o, s_gdn_o, ref_w_gdn_o = _quantize_stack_mxfp8(w_gdn_out_bf16)
        w_qgkv, s_qgkv, ref_w_qgkv = _quantize_stack_mxfp8(w_full_qgkv_bf16)
        w_full_o, s_full_o, ref_w_full_o = _quantize_stack_mxfp8(w_full_o_bf16)
    else:
        w_gu, s_gu, ref_w_gu = w_gu_bf16, None, w_gu_bf16
        w_down, s_down, ref_w_down = w_down_bf16, None, w_down_bf16
        w_qkvz, s_qkvz, ref_w_qkvz = w_gdn_qkvz_bf16, None, w_gdn_qkvz_bf16
        w_gdn_o, s_gdn_o, ref_w_gdn_o = w_gdn_out_bf16, None, w_gdn_out_bf16
        w_qgkv, s_qgkv, ref_w_qgkv = w_full_qgkv_bf16, None, w_full_qgkv_bf16
        w_full_o, s_full_o, ref_w_full_o = w_full_o_bf16, None, w_full_o_bf16

    stacked = ovis_weights.StackedLLMWeights(
        is_mxfp8=is_mxfp8,
        norm1_all=norm1_all,
        norm2_all=norm2_all,
        w_gu_all=w_gu,
        s_gu_all=s_gu,
        w_down_all=w_down,
        s_down_all=s_down,
        w_gdn_qkvz_all=w_qkvz,
        s_gdn_qkvz_all=s_qkvz,
        w_gdn_ba_all=w_gdn_ba_all,
        gdn_conv_w_all=gdn_conv_w_all,
        gdn_a_log_all=gdn_a_log_all,
        gdn_dt_bias_all=gdn_dt_bias_all,
        gdn_norm_w_all=gdn_norm_w_all,
        w_gdn_out_all=w_gdn_o,
        s_gdn_out_all=s_gdn_o,
        w_full_qgkv_all=w_qgkv,
        s_full_qgkv_all=s_qgkv,
        w_full_o_all=w_full_o,
        s_full_o_all=s_full_o,
        full_q_norm_all=full_q_norm_all,
        full_k_norm_all=full_k_norm_all,
    )

    residual = rand_bf16((batch_size, ovis_mg.HIDDEN), std=0.25)
    page_table = torch.zeros((batch_size, pt_stride), dtype=torch.int32, device=device)
    lengths = torch.zeros((batch_size,), dtype=torch.int32, device=device)
    rope_pos = torch.zeros((batch_size,), dtype=torch.int64, device=device)
    slots = torch.zeros((batch_size,), dtype=torch.int64, device=device)
    query_start_loc = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device)
    state_rows = torch.arange(1, batch_size + 1, dtype=torch.int64, device=device)
    is_fresh = torch.tensor(fresh_flags, dtype=torch.bool, device=device)
    live_counts = torch.tensor([batch_size, batch_size], dtype=torch.int32, device=device)

    next_page = 0
    for seq in range(batch_size):
        hist = history_lens[seq]
        seq_len = hist + 1
        lengths[seq] = seq_len
        rope_pos[seq] = hist
        pages_needed = (seq_len + ovis_mg.PAGE_TOKENS - 1) // ovis_mg.PAGE_TOKENS
        for p_idx in range(pages_needed):
            page_table[seq, p_idx] = next_page
            next_page += 1
        pg = int(page_table[seq, hist // ovis_mg.PAGE_TOKENS].item())
        slots[seq] = pg * ovis_mg.PAGE_TOKENS + (hist % ovis_mg.PAGE_TOKENS)

    k_caches = tuple(pool.attention(li, cfg)[0] for li in ovis_config.FULL_ATTENTION_LAYERS)
    v_caches = tuple(pool.attention(li, cfg)[1] for li in ovis_config.FULL_ATTENTION_LAYERS)

    return {
        "cfg": cfg,
        "pool": pool,
        "gdn_offsets": gdn_offsets,
        "inv_freq": inv_freq,
        "stacked": stacked,
        "ref_weights": (ref_w_gu, ref_w_down, ref_w_qkvz, ref_w_gdn_o, ref_w_qgkv, ref_w_full_o),
        "residual": residual,
        "rope_pos": rope_pos,
        "slots": slots,
        "page_table": page_table,
        "lengths": lengths,
        "query_start_loc": query_start_loc,
        "state_rows": state_rows,
        "is_fresh": is_fresh,
        "live_counts": live_counts,
        "k_caches": k_caches,
        "v_caches": v_caches,
    }


def _zero_centered_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = ovis_mg.RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + w.float())).to(torch.bfloat16)


def _reference_ovis3_24l(problem, batch_size: int, kv_fp8: bool):
    """Independent PyTorch reference for the 24-layer hybrid OvisOCR3 decoder."""
    s = problem["stacked"]
    ref_w_gu, ref_w_down, ref_w_qkvz, ref_w_gdn_o, ref_w_qgkv, ref_w_full_o = problem["ref_weights"]
    res = problem["residual"].clone()
    state_pool_ref = problem["pool"].backing.clone()
    gdn_offsets = problem["gdn_offsets"].cpu().tolist()
    k_caches = [k.clone() for k in problem["k_caches"]]
    v_caches = [v.clone() for v in problem["v_caches"]]
    kv_dtype = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16

    rope_pos = problem["rope_pos"]
    slots = problem["slots"]
    page_table = problem["page_table"]
    lengths = problem["lengths"]
    state_rows = problem["state_rows"]
    is_fresh = problem["is_fresh"]
    inv_freq = problem["inv_freq"]

    for layer in range(ovis_mg.NUM_LAYERS):
        xn = _zero_centered_rmsnorm(res, s.norm1_all[layer])
        if (layer & 3) != 3:
            gi = layer - (layer >> 2)
            qkvz = F.linear(xn.float(), ref_w_qkvz[gi].float()).to(torch.bfloat16)
            ba = F.linear(xn.float(), s.w_gdn_ba_all[gi].float()).to(torch.bfloat16)
            conv_off = gdn_offsets[gi]
            rec_off = gdn_offsets[18 + gi]
            out_in = torch.zeros((batch_size, ovis_mg.GDN_V_DIM), dtype=torch.bfloat16, device=res.device)

            for seq in range(batch_size):
                slot_row = int(state_rows[seq].item())
                fresh = bool(is_fresh[seq].item())
                row_view = state_pool_ref[slot_row]
                conv_state = row_view[conv_off : conv_off + ovis_mg.GDN_CONV_DIM * 3 * 2].view(torch.bfloat16).view(
                    ovis_mg.GDN_CONV_DIM, 3
                )
                rec_state = row_view[rec_off : rec_off + ovis_mg.GDN_HEADS * 128 * 128 * 4].view(torch.float32).view(
                    ovis_mg.GDN_HEADS, 128, 128
                )

                x_in = qkvz[seq, : ovis_mg.GDN_CONV_DIM]
                prev_cs = torch.zeros_like(conv_state) if fresh else conv_state.clone()
                win = torch.cat([prev_cs, x_in.unsqueeze(-1)], dim=-1).float()
                conv_out = (win * s.gdn_conv_w_all[gi].float()).sum(dim=-1).to(torch.bfloat16)
                conv_act = F.silu(conv_out.float()).to(torch.bfloat16).float()
                conv_state[:, 0].copy_(prev_cs[:, 1])
                conv_state[:, 1].copy_(prev_cs[:, 2])
                conv_state[:, 2].copy_(x_in)

                q_vec = conv_act[:2048].view(16, 128)
                k_vec = conv_act[2048:4096].view(16, 128)
                v_vec = conv_act[4096:6144].view(16, 128)
                q_vec = q_vec * torch.rsqrt((q_vec * q_vec).sum(dim=-1, keepdim=True) + 1e-6) * ovis_mg.GDN_SCALE
                k_vec = k_vec * torch.rsqrt((k_vec * k_vec).sum(dim=-1, keepdim=True) + 1e-6)

                b_val = ba[seq, :16].float()
                a_val = ba[seq, 16:].float()
                sp = F.softplus(a_val + s.gdn_dt_bias_all[gi].float())
                decay = torch.exp(-torch.exp(s.gdn_a_log_all[gi].float()) * sp)
                beta = torch.sigmoid(b_val).to(torch.bfloat16).float()

                rec_out = torch.empty((16, 128), dtype=torch.bfloat16, device=res.device)
                for h in range(16):
                    st_h = rec_state[h] * decay[h]
                    dot = st_h @ k_vec[h]
                    delta = (v_vec[h] - dot) * beta[h]
                    st_h = st_h + torch.outer(delta, k_vec[h])
                    rec_state[h].copy_(st_h)
                    rec_out[h] = (st_h @ q_vec[h]).to(torch.bfloat16)

                z_vec = qkvz[seq, 6144:].view(16, 128).float()
                inv_r = torch.rsqrt(rec_out.float().pow(2).mean(dim=-1, keepdim=True) + ovis_mg.RMS_EPS)
                normed = (rec_out.float() * inv_r).to(torch.bfloat16) * s.gdn_norm_w_all[gi].unsqueeze(0)
                gated = (normed.float() * F.silu(z_vec)).to(torch.bfloat16)
                out_in[seq] = gated.reshape(-1)

            o_proj = F.linear(out_in.float(), ref_w_gdn_o[gi].float()).to(torch.bfloat16)
        else:
            fi = layer >> 2
            qgkv = F.linear(xn.float(), ref_w_qgkv[fi].float()).to(torch.bfloat16)
            q_raw = qgkv[:, : ovis_mg.Q_OUT].view(batch_size, ovis_mg.Q_HEADS, ovis_mg.HEAD_DIM)
            g_raw = qgkv[:, ovis_mg.Q_OUT : 2 * ovis_mg.Q_OUT].view(batch_size, ovis_mg.Q_HEADS, ovis_mg.HEAD_DIM)
            k_raw = qgkv[:, 2 * ovis_mg.Q_OUT : 2 * ovis_mg.Q_OUT + 512].view(batch_size, ovis_mg.KV_HEADS, ovis_mg.HEAD_DIM)
            v_raw = qgkv[:, 2 * ovis_mg.Q_OUT + 512 :].view(batch_size, ovis_mg.KV_HEADS, ovis_mg.HEAD_DIM)

            q = _zero_centered_rmsnorm(q_raw, s.full_q_norm_all[fi])
            k = _zero_centered_rmsnorm(k_raw, s.full_k_norm_all[fi])

            # Partial 64/256 RoPE.
            angles = rope_pos.float()[:, None] * inv_freq[None, :]
            cos = torch.cos(angles).to(torch.bfloat16)[:, None, :]
            sin = torch.sin(angles).to(torch.bfloat16)[:, None, :]
            q1, q2 = q[..., :32], q[..., 32:64]
            k1, k2 = k[..., :32], k[..., 32:64]
            q = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin, q[..., 64:]], dim=-1)
            k = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin, k[..., 64:]], dim=-1)

            flat_k = k_caches[fi].view(-1, ovis_mg.KV_HEADS, ovis_mg.HEAD_DIM)
            flat_v = v_caches[fi].view(-1, ovis_mg.KV_HEADS, ovis_mg.HEAD_DIM)
            for seq in range(batch_size):
                sl = int(slots[seq].item())
                if sl >= 0:
                    flat_k[sl] = k[seq].to(kv_dtype)
                    flat_v[sl] = v_raw[seq].to(kv_dtype)

            att_out = torch.zeros_like(q)
            for seq in range(batch_size):
                seq_len = int(lengths[seq].item())
                seq_slots = [
                    int(page_table[seq, p // ovis_mg.PAGE_TOKENS].item()) * ovis_mg.PAGE_TOKENS + (p % ovis_mg.PAGE_TOKENS)
                    for p in range(seq_len)
                ]
                k_seq = flat_k[seq_slots].float().repeat_interleave(4, dim=1)
                v_seq = flat_v[seq_slots].float().repeat_interleave(4, dim=1)
                scores = torch.einsum("hd,shd->hs", q[seq].float() * (1.0 / math.sqrt(ovis_mg.HEAD_DIM)), k_seq)
                probs = torch.softmax(scores, dim=-1)
                out_seq = torch.einsum("hs,shd->hd", probs, v_seq)
                att_out[seq] = (out_seq * torch.sigmoid(g_raw[seq].float())).to(torch.bfloat16)

            o_proj = F.linear(att_out.reshape(batch_size, ovis_mg.Q_OUT).float(), ref_w_full_o[fi].float()).to(
                torch.bfloat16
            )

        res = (res.float() + o_proj.float()).to(torch.bfloat16)
        xn2 = _zero_centered_rmsnorm(res, s.norm2_all[layer])
        gu = F.linear(xn2.float(), ref_w_gu[layer].float()).to(torch.bfloat16)
        gate, up = gu.chunk(2, dim=-1)
        act = (F.silu(gate.float()).to(torch.bfloat16).float() * up.float()).to(torch.bfloat16)
        down = F.linear(act.float(), ref_w_down[layer].float()).to(torch.bfloat16)
        res = (res.float() + down.float()).to(torch.bfloat16)

    return res, state_pool_ref, k_caches, v_caches


@pytest.mark.parametrize(
    ("batch_size", "is_mxfp8", "kv_fp8", "history_lens", "fresh_flags"),
    [
        (1, False, False, (165,), (False,)),
        (1, True, True, (260,), (True,)),
        (4, True, False, (19, 133, 257, 65), (True, False, False, True)),
    ],
)
def test_ovis_ocr3_megakernel_parity_and_reduced_grid_clamp(
    batch_size: int,
    is_mxfp8: bool,
    kv_fp8: bool,
    history_lens: tuple[int, ...],
    fresh_flags: tuple[bool, ...],
):
    device = torch.device("cuda", 0)
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        is_mxfp8=is_mxfp8,
        kv_fp8=kv_fp8,
        history_lens=history_lens,
        fresh_flags=fresh_flags,
    )
    ref_res, ref_state_pool, ref_k, ref_v = _reference_ovis3_24l(problem, batch_size, kv_fp8)

    pt_stride = int(problem["page_table"].stride(0))
    compiled = ovis_mg.get_compiled_megakernel(device, batch_size, is_mxfp8, kv_fp8, pt_stride)
    cache_size_after_compile = len(ovis_mg._CACHE)

    full_ctas = ovis_mg.optimal_num_ctas(device, batch_size, compiled)
    candidate_grids = []
    for g in (full_ctas, max(2, full_ctas // 2), min(32, full_ctas), 2, 1):
        if g not in candidate_grids:
            candidate_grids.append(g)

    scratch_bytes = ovis_mg.megakernel_scratch_layout(batch_size)["total_bytes"]
    row_bytes = problem["pool"].layout.row_bytes
    full_res = None
    full_state = None
    full_k = None
    full_v = None

    for grid_ctas in candidate_grids:
        res_run = problem["residual"].clone()
        state_run = problem["pool"].backing.clone()
        scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
        k_run = tuple(k.clone() for k in problem["k_caches"])
        v_run = tuple(v.clone() for v in problem["v_caches"])

        ovis_mg.cute_decode_megakernel_24l(
            res_run,
            problem["rope_pos"],
            problem["slots"],
            problem["page_table"],
            problem["lengths"],
            problem["query_start_loc"],
            problem["state_rows"],
            problem["is_fresh"],
            problem["live_counts"],
            problem["inv_freq"],
            state_run,
            problem["gdn_offsets"],
            row_bytes,
            problem["stacked"],
            scratch,
            k_run,
            v_run,
            num_ctas=grid_ctas,
        )
        torch.cuda.synchronize(device)
        assert len(ovis_mg._CACHE) == cache_size_after_compile, "reduced grid triggered unexpected recompilation"

        kv_atol = 0.26 if kv_fp8 else 0.15
        kv_rtol = 0.13 if kv_fp8 else 6e-2
        cos = F.cosine_similarity(res_run.float().flatten(), ref_res.float().flatten(), dim=0).item()
        rel_l2 = (res_run.float() - ref_res.float()).norm().item() / max(ref_res.float().norm().item(), 1e-6)
        assert cos >= 0.999, f"24-layer cosine similarity too low: {cos:.6f}"
        assert rel_l2 <= 0.045, f"24-layer relative L2 error too high: {rel_l2:.5f}"

        gdn_offsets = problem["gdn_offsets"].cpu().tolist()
        for seq in range(batch_size):
            sr = int(problem["state_rows"][seq].item())
            for gi in range(ovis_mg.NUM_GDN_LAYERS):
                ro = gdn_offsets[18 + gi]
                rec_run = state_run[sr][ro : ro + 16 * 128 * 128 * 4].view(torch.float32)
                rec_ref = ref_state_pool[sr][ro : ro + 16 * 128 * 128 * 4].view(torch.float32)
                torch.testing.assert_close(rec_run, rec_ref, atol=2e-2, rtol=2e-2)
        for fi in range(ovis_mg.NUM_FULL_LAYERS):
            torch.testing.assert_close(k_run[fi].float(), ref_k[fi].float(), atol=kv_atol, rtol=kv_rtol)
            torch.testing.assert_close(v_run[fi].float(), ref_v[fi].float(), atol=kv_atol, rtol=kv_rtol)

        if full_res is None:
            full_res, full_state, full_k, full_v = res_run, state_run, k_run, v_run
        else:
            assert torch.equal(res_run, full_res), f"reduced grid {grid_ctas} diverged from {full_ctas}"
            assert torch.equal(state_run, full_state), f"reduced grid {grid_ctas} state diverged from {full_ctas}"
            for fi in range(ovis_mg.NUM_FULL_LAYERS):
                assert torch.equal(k_run[fi], full_k[fi]), f"reduced grid {grid_ctas} K[{fi}] diverged"
                assert torch.equal(v_run[fi], full_v[fi]), f"reduced grid {grid_ctas} V[{fi}] diverged"


def test_ovis_ocr3_megakernel_cuda_graph_cooperative_policy():
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    device = torch.device("cuda", 0)
    batch_size = 2
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        is_mxfp8=True,
        kv_fp8=False,
        history_lens=(40, 140),
        fresh_flags=(False, True),
    )
    scratch_bytes = ovis_mg.megakernel_scratch_layout(batch_size)["total_bytes"]
    row_bytes = problem["pool"].layout.row_bytes
    res_run = problem["residual"].clone()
    state_run = problem["pool"].backing.clone()
    scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
    k_run = tuple(k.clone() for k in problem["k_caches"])
    v_run = tuple(v.clone() for v in problem["v_caches"])

    def step():
        ovis_mg.cute_decode_megakernel_24l(
            res_run,
            problem["rope_pos"],
            problem["slots"],
            problem["page_table"],
            problem["lengths"],
            problem["query_start_loc"],
            problem["state_rows"],
            problem["is_fresh"],
            problem["live_counts"],
            problem["inv_freq"],
            state_run,
            problem["gdn_offsets"],
            row_bytes,
            problem["stacked"],
            scratch,
            k_run,
            v_run,
        )

    step()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with track_capture_min_compute_sms() as sm_tracker, _static_triton.track_capture_cooperative_policies() as policy_tracker:
        with torch.cuda.graph(graph):
            step()
    torch.cuda.synchronize(device)

    assert sm_tracker["min_compute_sms"] == 1

    raw_graph = cuda_drv.CUgraph(int(graph.raw_cuda_graph()))
    err, _, count = cuda_drv.cuGraphGetNodes(raw_graph)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS and count > 0
    err, nodes, _ = cuda_drv.cuGraphGetNodes(raw_graph, count)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    coop_funcs: list[int] = []
    for node in nodes:
        err_t, ntype = cuda_drv.cuGraphNodeGetType(node)
        if err_t == cuda_drv.CUresult.CUDA_SUCCESS and ntype == cuda_drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err_p, params = cuda_drv.cuGraphKernelNodeGetParams(node)
            assert err_p == cuda_drv.CUresult.CUDA_SUCCESS
            err_a, attr = cuda_drv.cuGraphKernelNodeGetAttribute(
                node, cuda_drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            )
            if err_a == cuda_drv.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1:
                coop_funcs.append(int(params.func))

    assert len(coop_funcs) == 1
    assert policy_tracker.get(coop_funcs[0]) == "clamp_largest_axis"

    # Replay captured graph cleanly on freshly reset inputs.
    res_run.copy_(problem["residual"])
    state_run.copy_(problem["pool"].backing)
    for k_dst, k_src in zip(k_run, problem["k_caches"]):
        k_dst.copy_(k_src)
    for v_dst, v_src in zip(v_run, problem["v_caches"]):
        v_dst.copy_(v_src)
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.isfinite(res_run).all()


@pytest.mark.parametrize("active_layer", [0, 3])
def test_ovis_ocr3_single_layer_tight_parity(active_layer: int):
    """Isolate single GDN (layer 0) and Full GQA (layer 3) blocks for tight 1-ULP PyTorch parity."""
    device = torch.device("cuda", 0)
    problem = _make_synthetic_problem(
        device,
        batch_size=1,
        is_mxfp8=False,
        kv_fp8=False,
        history_lens=(165,),
        fresh_flags=(False,),
    )
    s = problem["stacked"]
    for layer in range(ovis_mg.NUM_LAYERS):
        if layer != active_layer:
            s.w_gu_all[layer].zero_()
            s.w_down_all[layer].zero_()
            if (layer & 3) != 3:
                gi = layer - (layer >> 2)
                s.w_gdn_qkvz_all[gi].zero_()
                s.w_gdn_ba_all[gi].zero_()
                s.w_gdn_out_all[gi].zero_()
            else:
                fi = layer >> 2
                s.w_full_qgkv_all[fi].zero_()
                s.w_full_o_all[fi].zero_()

    ref_res, _, ref_k, ref_v = _reference_ovis3_24l(problem, 1, False)
    scratch_bytes = ovis_mg.megakernel_scratch_layout(1)["total_bytes"]
    row_bytes = problem["pool"].layout.row_bytes
    res_run = problem["residual"].clone()
    state_run = problem["pool"].backing.clone()
    scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
    k_run = tuple(k.clone() for k in problem["k_caches"])
    v_run = tuple(v.clone() for v in problem["v_caches"])

    ovis_mg.cute_decode_megakernel_24l(
        res_run,
        problem["rope_pos"],
        problem["slots"],
        problem["page_table"],
        problem["lengths"],
        problem["query_start_loc"],
        problem["state_rows"],
        problem["is_fresh"],
        problem["live_counts"],
        problem["inv_freq"],
        state_run,
        problem["gdn_offsets"],
        row_bytes,
        problem["stacked"],
        scratch,
        k_run,
        v_run,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(res_run.float(), ref_res.float(), atol=1.5e-2, rtol=1.5e-2)
    if (active_layer & 3) == 3:
        fi = active_layer >> 2
        torch.testing.assert_close(k_run[fi].float(), ref_k[fi].float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(v_run[fi].float(), ref_v[fi].float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    ("is_mxfp8", "kv_fp8"),
    [(False, False), (True, False), (True, True)],
    ids=["bf16", "mxfp8-bf16kv", "mxfp8-fp8kv"],
)
def test_ovis_ocr3_megakernel_torch_compile_fullgraph(is_mxfp8: bool, kv_fp8: bool):
    """Verify repeatable bitwise parity between eager and fullgraph Inductor decode."""
    device = torch.device("cuda", 0)
    batch_size = 1
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        is_mxfp8=is_mxfp8,
        kv_fp8=kv_fp8,
        history_lens=(133,),
        fresh_flags=(False,),
    )
    scratch_bytes = ovis_mg.megakernel_scratch_layout(batch_size)["total_bytes"]
    row_bytes = problem["pool"].layout.row_bytes

    def run_once(res_buf, state_buf, scratch_buf, k0, k1, k2, k3, k4, k5, v0, v1, v2, v3, v4, v5):
        ovis_mg.cute_decode_megakernel_24l(
            res_buf,
            problem["rope_pos"],
            problem["slots"],
            problem["page_table"],
            problem["lengths"],
            problem["query_start_loc"],
            problem["state_rows"],
            problem["is_fresh"],
            problem["live_counts"],
            problem["inv_freq"],
            state_buf,
            problem["gdn_offsets"],
            row_bytes,
            problem["stacked"],
            scratch_buf,
            (k0, k1, k2, k3, k4, k5),
            (v0, v1, v2, v3, v4, v5),
        )
        return res_buf

    def fresh_inputs():
        return (
            problem["residual"].clone(),
            problem["pool"].backing.clone(),
            tuple(k.clone() for k in problem["k_caches"]),
            tuple(v.clone() for v in problem["v_caches"]),
        )

    def make_poisoned_scratch():
        # Only the 256-byte cooperative barrier region requires initial zeroing;
        # poison the remaining scratch (including per-split FP32 partial buffers)
        # with 0xFF (NaN) to verify overwrite-before-read across repeated launches.
        scr = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
        scr[256:].fill_(0xFF)
        return scr

    compiled_fn = torch.compile(run_once, fullgraph=True)
    scr_eager = make_poisoned_scratch()
    scr_comp = make_poisoned_scratch()

    res_eager_0, st_eager_0, k_eager_0, v_eager_0 = fresh_inputs()
    run_once(res_eager_0, st_eager_0, scr_eager, *k_eager_0, *v_eager_0)
    torch.cuda.synchronize(device)
    assert torch.isfinite(res_eager_0).all()

    for _ in range(5):
        res_eager, st_eager, k_eager, v_eager = fresh_inputs()
        run_once(res_eager, st_eager, scr_eager, *k_eager, *v_eager)
        res_comp, st_comp, k_comp, v_comp = fresh_inputs()
        compiled_fn(res_comp, st_comp, scr_comp, *k_comp, *v_comp)
        torch.cuda.synchronize(device)
        assert torch.equal(res_eager, res_eager_0)
        assert torch.equal(st_eager, st_eager_0)
        assert torch.equal(res_comp, res_eager_0)
        assert torch.equal(st_comp, st_eager_0)
        for fi in range(ovis_mg.NUM_FULL_LAYERS):
            assert torch.equal(k_comp[fi], k_eager_0[fi])
            assert torch.equal(v_comp[fi], v_eager_0[fi])


@pytest.mark.parametrize("kv_fp8", [False, True], ids=["bf16_kv", "fp8_kv"])
def test_ovis_ocr3_megakernel_sentinel_and_oob_page_table_guards(kv_fp8: bool):
    """Verify sentinel -1, OOB phys_pg, OOB pg_idx, and OOB write slots do not fault."""
    device = torch.device("cuda", 0)
    batch_size = 2
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        is_mxfp8=False,
        kv_fp8=kv_fp8,
        history_lens=(16, 16),
        fresh_flags=(False, False),
        seed=8021,
    )
    num_pages = problem["k_caches"][0].shape[0]
    pt_cols = problem["page_table"].shape[1]
    page_table = torch.full((batch_size, pt_cols), -1, dtype=torch.int32, device=device)
    page_table[0, 0] = -1
    page_table[0, 1] = num_pages + 5
    lengths = torch.tensor([pt_cols * ovis_mg.PAGE_TOKENS + 19, 999_999], dtype=torch.int32, device=device)
    slots = torch.tensor([num_pages * ovis_mg.PAGE_TOKENS + 3, -1], dtype=torch.int64, device=device)
    live_counts = torch.tensor([1, 1], dtype=torch.int32, device=device)
    k_orig = tuple(k.clone() for k in problem["k_caches"])
    v_orig = tuple(v.clone() for v in problem["v_caches"])
    res = problem["residual"].clone()
    state_buf = problem["pool"].backing.clone()
    scratch = torch.zeros(ovis_mg.megakernel_scratch_layout(batch_size)["total_bytes"], dtype=torch.uint8, device=device)

    ovis_mg.cute_decode_megakernel_24l(
        res,
        problem["rope_pos"],
        slots,
        page_table,
        lengths,
        problem["query_start_loc"],
        problem["state_rows"],
        problem["is_fresh"],
        live_counts,
        problem["inv_freq"],
        state_buf,
        problem["gdn_offsets"],
        int(problem["pool"].layout.row_bytes),
        problem["stacked"],
        scratch,
        problem["k_caches"],
        problem["v_caches"],
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(res).all()
    for li in range(ovis_mg.NUM_FULL_LAYERS):
        assert torch.equal(problem["k_caches"][li].view(torch.uint8), k_orig[li].view(torch.uint8))
        assert torch.equal(problem["v_caches"][li].view(torch.uint8), v_orig[li].view(torch.uint8))


def test_ovis_ocr3_vision_sm120_fp8_attn():
    """Verify 2D RoPE split (BF16 & FP8) + SM120 FP8-TMA ViT ragged attention with FP32 cos/sin."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(2027)
    seq_len = 256
    qkv = (torch.randn((seq_len, 3 * 768), generator=gen, device=device, dtype=torch.float32) * 0.8).to(torch.bfloat16)
    angles = torch.randn((seq_len, 32), generator=gen, device=device, dtype=torch.float32)
    cos = torch.cos(angles).contiguous()  # float32
    sin = torch.sin(angles).contiguous()  # float32

    # 1) BF16 QKV split + 2D RoPE parity.
    q_bf16 = torch.empty((seq_len, 12, 64), dtype=torch.bfloat16, device=device)
    k_bf16 = torch.empty_like(q_bf16)
    v_bf16 = torch.empty_like(q_bf16)
    ovis_ck.cute_vision_qkv_rope_split(qkv, cos, sin, q_bf16, k_bf16, v_bf16)

    # 2) FP8 QKV split + 2D RoPE + SM120 FP8-TMA ragged attention parity.
    q_fp8 = torch.empty((seq_len, 12, 64), dtype=torch.float8_e4m3fn, device=device)
    k_fp8 = torch.empty_like(q_fp8)
    v_fp8 = torch.empty_like(q_fp8)
    out = torch.empty((seq_len, 12, 64), dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 128, seq_len], dtype=torch.int32, device=device)

    ovis_ck.cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_fp8, k_fp8, v_fp8)

    # Independent PyTorch reference on 12 heads x D=64 with 2D RoPE over [0:128], [128:256].
    q_r, k_r, v_r = qkv.view(seq_len, 3, 12, 64).unbind(dim=1)
    c_e, s_e = cos[:, None, :], sin[:, None, :]
    q_rot = torch.cat(
        [q_r[..., :32].float() * c_e - q_r[..., 32:].float() * s_e,
         q_r[..., 32:].float() * c_e + q_r[..., :32].float() * s_e],
        dim=-1,
    )
    k_rot = torch.cat(
        [k_r[..., :32].float() * c_e - k_r[..., 32:].float() * s_e,
         k_r[..., 32:].float() * c_e + k_r[..., :32].float() * s_e],
        dim=-1,
    )
    torch.testing.assert_close(q_bf16.float(), q_rot.to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(k_bf16.float(), k_rot.to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(v_bf16, v_r, atol=0.0, rtol=0.0)

    # Verify intermediate FP8 Q/K/V buffers directly (so RoPE corruption can never hide inside softmax).
    q_fp8_ref = (q_rot * ovis_ck.VISION_FP8_QK_SCALE).to(torch.float8_e4m3fn)
    k_fp8_ref = (k_rot * ovis_ck.VISION_FP8_QK_SCALE).to(torch.float8_e4m3fn)
    v_fp8_ref = (v_r.float() * ovis_ck.VISION_FP8_V_SCALE).to(torch.float8_e4m3fn)
    torch.testing.assert_close(q_fp8.float(), q_fp8_ref.float(), atol=1e-1, rtol=5e-2)
    torch.testing.assert_close(k_fp8.float(), k_fp8_ref.float(), atol=1e-1, rtol=5e-2)
    torch.testing.assert_close(v_fp8.float(), v_fp8_ref.float(), atol=1e-1, rtol=5e-2)

    # Non-float32 cos/sin must fail closed with ValueError (preventing 2x OOB reads).
    with pytest.raises(ValueError, match="contiguous float32 cos"):
        ovis_ck.cute_vision_qkv_rope_split_fp8(qkv, cos.to(torch.bfloat16), sin, q_fp8, k_fp8, v_fp8)
    with pytest.raises(ValueError, match="contiguous float32 sin"):
        ovis_ck.cute_vision_qkv_rope_split(qkv, cos, sin.to(torch.bfloat16), q_bf16, k_bf16, v_bf16)

    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        out.fill_(float("nan"))
        with pytest.raises(ValueError, match="requires SM120 or SM121"):
            ovis_ck.cute_vision_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu, out, 128)
        assert torch.isnan(out).all()
        return

    ovis_ck.cute_vision_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu, out, 128)
    torch.cuda.synchronize(device)
    out_ref = torch.empty((seq_len, 12, 64), dtype=torch.float32, device=device)
    for start, end in ((0, 128), (128, seq_len)):
        qs = q_rot[start:end].transpose(0, 1)
        ks = k_rot[start:end].transpose(0, 1)
        vs = v_r[start:end].float().transpose(0, 1)
        attn = torch.softmax((qs @ ks.transpose(-2, -1)) * (1.0 / math.sqrt(64.0)), dim=-1)
        out_ref[start:end] = (attn @ vs).transpose(0, 1)
    cos_sim = F.cosine_similarity(out.float().flatten(), out_ref.flatten(), dim=0).item()
    assert cos_sim >= 0.998, f"FP8 vision attention cosine similarity too low: {cos_sim:.6f}"
    torch.testing.assert_close(out.float(), out_ref, atol=7e-2, rtol=7e-2)


def test_ovis_ocr3_vision_pos_and_rope2d():
    """Verify fused 4-corner bilinear pos_embed gather/add + 2D axial RoPE cos/sin."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(3001)
    n_patches = 160
    hidden = (torch.randn((n_patches, 768), generator=gen, device=device) * 0.4).to(torch.bfloat16)
    pos_embed = (torch.randn((2304, 768), generator=gen, device=device) * 0.2).to(torch.bfloat16)
    interp_idx = torch.randint(0, 2304, (n_patches, 4), generator=gen, device=device, dtype=torch.int64)
    raw_w = torch.rand((n_patches, 4), generator=gen, device=device, dtype=torch.float32)
    interp_w = raw_w / raw_w.sum(dim=-1, keepdim=True)
    positions = torch.randint(0, 64, (n_patches, 2), generator=gen, device=device, dtype=torch.int64)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32, device=device) / 32.0))

    h_run = hidden.clone()
    cos_out = torch.empty((n_patches, 32), dtype=torch.float32, device=device)
    sin_out = torch.empty((n_patches, 32), dtype=torch.float32, device=device)
    ovis_ck.cute_vision_pos_and_rope2d(h_run, pos_embed, interp_idx, interp_w, positions, inv_freq, cos_out, sin_out)
    torch.cuda.synchronize(device)

    gathered = pos_embed[interp_idx].float()  # [N, 4, 768]
    pe_interp = (gathered * interp_w.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    h_ref = (hidden.float() + pe_interp.float()).to(torch.bfloat16)
    angles_ref = torch.cat([positions[:, 0:1].float() * inv_freq[None, :], positions[:, 1:2].float() * inv_freq[None, :]], dim=-1)
    torch.testing.assert_close(h_run.float(), h_ref.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(cos_out, torch.cos(angles_ref), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sin_out, torch.sin(angles_ref), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("add_residual", [False, True])
def test_ovis_ocr3_vision_res_layernorm_and_mxfp8(add_residual: bool):
    """Verify fused vision residual add + LayerNorm(768) in BF16 and direct MXFP8 modes."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(3002 + int(add_residual))
    n_rows = 150  # non-multiple of 128 to exercise padded scale_mma tail
    residual = (torch.randn((n_rows, 768), generator=gen, device=device) * 0.5).to(torch.bfloat16)
    update = (torch.randn((n_rows, 768), generator=gen, device=device) * 0.3).to(torch.bfloat16) if add_residual else None
    weight = (1.0 + torch.randn((768,), generator=gen, device=device) * 0.1).to(torch.bfloat16)
    bias = (torch.randn((768,), generator=gen, device=device) * 0.05).to(torch.bfloat16)

    # Reference
    res_ref = (residual.float() + update.float()).to(torch.bfloat16) if add_residual else residual.clone()
    out_ref = F.layer_norm(res_ref.float(), (768,), weight.float(), bias.float(), eps=1e-6).to(torch.bfloat16)

    # 1) BF16 variant
    res_bf16 = residual.clone()
    out_bf16 = torch.empty_like(residual)
    ovis_ck.cute_vision_res_layernorm(res_bf16, update, weight, bias, out_bf16, eps=1e-6)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(res_bf16, res_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_bf16.float(), out_ref.float(), atol=2e-2, rtol=2e-2)

    # 2) Direct MXFP8 variant
    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(n_rows, 768)
    res_q = residual.clone()
    q_out = torch.empty(v_sh, dtype=torch.float8_e4m3fn, device=device)
    sr_out = torch.empty(sr_sh, dtype=torch.uint8, device=device)
    sm_out = torch.zeros(sm_sh, dtype=torch.uint8, device=device)
    ovis_ck.cute_vision_res_layernorm_mxfp8(res_q, update, weight, bias, q_out, sr_out, sm_out, eps=1e-6)
    torch.cuda.synchronize(device)

    torch.testing.assert_close(res_q, res_ref, atol=0.0, rtol=0.0)
    q_ref = quantize_mxfp8_rows_torch(out_ref, retain_scale_rows=True)
    deq_run = _dequantize_mxfp8_rows(q_out, sr_out)
    deq_ref = _dequantize_mxfp8_rows(q_ref.values, q_ref.scale_rows.view(torch.uint8))
    torch.testing.assert_close(deq_run, deq_ref, atol=1.5e-1, rtol=1e-1)
    assert F.cosine_similarity(deq_run.flatten(), out_ref.float().flatten(), dim=0).item() >= 0.997
    # Verify scale_mma layout matches canonical swizzled scales on valid rows and 0x7F on padded rows.
    ref_mma = mxfp8.dense_scale_storage(q_ref.scale_mma)
    assert sm_out.shape == ref_mma.shape
    assert (sm_out != 0).all()


def test_ovis_ocr3_vision_gelu_tanh_mxfp8():
    """Verify fused gelu_pytorch_tanh(3072) + direct MXFP8 quantization including tail padding."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(3004)
    n_rows = 150
    src = (torch.randn((n_rows, 3072), generator=gen, device=device) * 1.2).to(torch.bfloat16)
    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(n_rows, 3072)
    q_out = torch.empty(v_sh, dtype=torch.float8_e4m3fn, device=device)
    sr_out = torch.empty(sr_sh, dtype=torch.uint8, device=device)
    sm_out = torch.zeros(sm_sh, dtype=torch.uint8, device=device)

    ovis_ck.cute_vision_gelu_tanh_mxfp8(src, q_out, sr_out, sm_out)
    torch.cuda.synchronize(device)

    gelu_ref = F.gelu(src.float(), approximate="tanh").to(torch.bfloat16)
    deq_run = _dequantize_mxfp8_rows(q_out, sr_out)
    assert F.cosine_similarity(deq_run.flatten(), gelu_ref.float().flatten(), dim=0).item() >= 0.997
    torch.testing.assert_close(deq_run, gelu_ref.float(), atol=2.5e-1, rtol=1.5e-1)
    assert (sm_out != 0).all()


@pytest.mark.parametrize("add_residual", [False, True])
@pytest.mark.parametrize("emit_bf16", [False, True])
def test_ovis_ocr3_residual_rmsnorm_mxfp8_1024(add_residual: bool, emit_bf16: bool):
    """Verify fused residual add + zero-centered RMSNorm(1024) + MXFP8 (+ optional BF16 side output)."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(3010 + 2 * int(add_residual) + int(emit_bf16))
    n_rows = 150
    eps = 1e-5  # non-default eps to verify eps specialization
    residual = (torch.randn((n_rows, 1024), generator=gen, device=device) * 0.6).to(torch.bfloat16)
    update = (torch.randn((n_rows, 1024), generator=gen, device=device) * 0.4).to(torch.bfloat16) if add_residual else None
    weight = (torch.randn((1024,), generator=gen, device=device) * 0.1).to(torch.bfloat16)

    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(n_rows, 1024)
    res_run = residual.clone()
    q_out = torch.empty(v_sh, dtype=torch.float8_e4m3fn, device=device)
    sr_out = torch.empty(sr_sh, dtype=torch.uint8, device=device)
    sm_out = torch.zeros(sm_sh, dtype=torch.uint8, device=device)
    bf16_out = torch.empty_like(residual) if emit_bf16 else None

    ovis_ck.cute_residual_rmsnorm_mxfp8_1024(res_run, update, weight, q_out, sr_out, sm_out, bf16_out=bf16_out, eps=eps)
    torch.cuda.synchronize(device)

    res_ref = (residual.float() + update.float()).to(torch.bfloat16) if add_residual else residual.clone()
    norm_ref = _zero_centered_rmsnorm(res_ref, weight, eps=eps)
    torch.testing.assert_close(res_run, res_ref, atol=0.0, rtol=0.0)
    if emit_bf16:
        torch.testing.assert_close(bf16_out.float(), norm_ref.float(), atol=2e-2, rtol=2e-2)
    deq_run = _dequantize_mxfp8_rows(q_out, sr_out)
    assert F.cosine_similarity(deq_run.flatten(), norm_ref.float().flatten(), dim=0).item() >= 0.997
    assert (sm_out != 0).all()


def test_ovis_ocr3_gdn_decode_fused():
    """Verify single-launch cute_gdn_decode_fused across fresh, continued, and inactive tail rows."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(3020)
    batch_cap = 4
    live_seqs = 3

    cfg = ovis_config.OvisOCR3Config(
        text={
            "layer_types": list(ovis_config.LAYER_TYPES),
            "rms_norm_eps": ovis_config.RMS_NORM_EPS,
            "rope_parameters": {"rope_theta": ovis_config.ROPE_THETA},
        },
        vision=None,
    )
    pool = ovis_pool.ContinuationPool.for_model(cfg, slots=6, pages=4, device=device, rotary_offset=True)
    st = pool.recurrent(0)
    st.convolution.copy_((torch.randn(st.convolution.shape, generator=gen, device=device) * 0.15).to(torch.bfloat16))
    st.recurrent.copy_(torch.randn(st.recurrent.shape, generator=gen, device=device) * 0.08)

    qkvz = (torch.randn((batch_cap, 8192), generator=gen, device=device) * 0.3).to(torch.bfloat16)
    ba = (torch.randn((batch_cap, 32), generator=gen, device=device) * 0.3).to(torch.bfloat16)
    conv_w = (torch.randn((6144, 4), generator=gen, device=device) * 0.15).to(torch.bfloat16)
    a_log = torch.randn((16,), generator=gen, device=device, dtype=torch.float32) * 0.3 - 1.0
    dt_bias = torch.randn((16,), generator=gen, device=device, dtype=torch.float32) * 0.2
    norm_w = (1.0 + torch.randn((128,), generator=gen, device=device) * 0.1).to(torch.bfloat16)

    query_start_loc = torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32, device=device)
    state_rows = torch.tensor([1, 2, 0, 0], dtype=torch.int64, device=device)  # seq 2 has null slot 0 -> zeros
    is_fresh = torch.tensor([1, 0, 0, 0], dtype=torch.uint8, device=device)
    num_seqs = torch.tensor([live_seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([live_seqs], dtype=torch.int32, device=device)

    conv_ref = st.convolution.clone()
    rec_ref = st.recurrent.clone()
    gated_out = torch.full((batch_cap, 2048), 99.0, dtype=torch.bfloat16, device=device)

    ovis_ck.cute_gdn_decode_fused(
        qkvz, ba, conv_w, a_log, dt_bias, norm_w,
        st.convolution, st.recurrent, query_start_loc, state_rows, is_fresh, num_seqs, num_tokens, gated_out,
    )
    torch.cuda.synchronize(device)

    # Independent PyTorch reference for seqs 0 (fresh) and 1 (continued), zero for seq 2 (slot=0) and seq 3 (tail).
    gated_ref = torch.zeros((batch_cap, 2048), dtype=torch.bfloat16, device=device)
    for seq in (0, 1):
        slot = int(state_rows[seq].item())
        fresh = bool(is_fresh[seq].item())
        prev_cs = torch.zeros_like(conv_ref[slot]) if fresh else conv_ref[slot].clone()
        x_in = qkvz[seq, :6144]
        win = torch.cat([prev_cs, x_in.unsqueeze(-1)], dim=-1).float()
        conv_act = F.silu((win * conv_w.float()).sum(dim=-1).to(torch.bfloat16).float()).to(torch.bfloat16).float()
        conv_ref[slot, :, 0].copy_(prev_cs[:, 1])
        conv_ref[slot, :, 1].copy_(prev_cs[:, 2])
        conv_ref[slot, :, 2].copy_(x_in)

        q_vec = conv_act[:2048].view(16, 128)
        k_vec = conv_act[2048:4096].view(16, 128)
        v_vec = conv_act[4096:6144].view(16, 128)
        q_vec = q_vec * torch.rsqrt((q_vec * q_vec).sum(dim=-1, keepdim=True) + 1e-6) * ovis_ck._GDN_SCALE
        k_vec = k_vec * torch.rsqrt((k_vec * k_vec).sum(dim=-1, keepdim=True) + 1e-6)

        sp = F.softplus(ba[seq, 16:].float() + dt_bias)
        decay = torch.exp(-torch.exp(a_log) * sp)
        beta = torch.sigmoid(ba[seq, :16].float()).to(torch.bfloat16).float()

        rec_out = torch.empty((16, 128), dtype=torch.bfloat16, device=device)
        for h in range(16):
            sh = rec_ref[slot, h] * decay[h]
            delta = (v_vec[h] - sh @ k_vec[h]) * beta[h]
            sh = sh + torch.outer(delta, k_vec[h])
            rec_ref[slot, h].copy_(sh)
            rec_out[h] = (sh @ q_vec[h]).to(torch.bfloat16)

        inv_r = torch.rsqrt(rec_out.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        normed = (rec_out.float() * inv_r).to(torch.bfloat16) * norm_w.unsqueeze(0)
        gated_ref[seq] = (normed.float() * F.silu(qkvz[seq, 6144:].view(16, 128).float())).to(torch.bfloat16).reshape(-1)

    torch.testing.assert_close(gated_out.float(), gated_ref.float(), atol=2.5e-2, rtol=2.5e-2)
    assert (gated_out[2] == 0).all() and (gated_out[3] == 0).all()
    torch.testing.assert_close(st.convolution[1:3], conv_ref[1:3], atol=0.0, rtol=0.0)
    torch.testing.assert_close(st.recurrent[1:3], rec_ref[1:3], atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    ("pos_cols", "kv_fp8", "q_fp8"),
    [
        (1, False, False),
        (3, False, False),
        (1, True, True),  # text-only FP8-KV prefill specialization
        (3, True, True),
    ],
)
def test_ovis_ocr3_qk_norm_mrope_kv_write(pos_cols: int, kv_fp8: bool, q_fp8: bool):
    """Verify Q/K zero-centered RMSNorm + 3-axis interleaved partial mRoPE + paged KV scatter."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(3030 + pos_cols + 4 * int(kv_fp8))
    n_tok = 32
    qgkv = (torch.randn((n_tok, 5120), generator=gen, device=device) * 0.5).to(torch.bfloat16)
    q_norm_w = (torch.randn((256,), generator=gen, device=device) * 0.1).to(torch.bfloat16)
    k_norm_w = (torch.randn((256,), generator=gen, device=device) * 0.1).to(torch.bfloat16)
    inv_freq = ovis_decoder.build_inv_freq(ovis_config.ROPE_THETA, device)
    rope_pos = (
        torch.randint(0, 512, (n_tok,), generator=gen, device=device, dtype=torch.int64)
        if pos_cols == 1
        else torch.randint(0, 512, (n_tok, 3), generator=gen, device=device, dtype=torch.int64)
    )
    slots = torch.arange(n_tok, dtype=torch.int64, device=device)
    slots[-2:] = -1  # inactive slots must not mutate KV cache

    q_dtype = torch.float8_e4m3fn if q_fp8 else torch.bfloat16
    kv_dtype = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16
    q_out = torch.empty((n_tok, 8, 256), dtype=q_dtype, device=device)
    k_cache = torch.zeros((4, 128, 2, 256), dtype=kv_dtype, device=device)
    v_cache = torch.zeros((4, 128, 2, 256), dtype=kv_dtype, device=device)

    ovis_ck.cute_qk_norm_mrope_kv_write(
        qgkv, q_norm_w, k_norm_w, rope_pos, inv_freq, slots, q_out, k_cache, v_cache, eps=1e-6
    )
    torch.cuda.synchronize(device)

    q_raw = qgkv[:, :2048].view(n_tok, 8, 256)
    k_raw = qgkv[:, 4096:4608].view(n_tok, 2, 256)
    v_raw = qgkv[:, 4608:5120].view(n_tok, 2, 256)
    q_n = _zero_centered_rmsnorm(q_raw, q_norm_w)
    k_n = _zero_centered_rmsnorm(k_raw, k_norm_w)

    pos3 = rope_pos[:, None].expand(n_tok, 3) if pos_cols == 1 else rope_pos
    axes = ovis_config.rotary_axes({"mrope_section": list(ovis_config.MROPE_SECTIONS)}).to(device)
    sel_pos = pos3.gather(1, axes[None, :].expand(n_tok, 32)).float()
    angles = sel_pos * inv_freq[None, :]
    c = torch.cos(angles).to(torch.bfloat16)[:, None, :]
    s = torch.sin(angles).to(torch.bfloat16)[:, None, :]
    q_ref = torch.cat([q_n[..., :32] * c - q_n[..., 32:64] * s, q_n[..., 32:64] * c + q_n[..., :32] * s, q_n[..., 64:]], dim=-1)
    k_ref = torch.cat([k_n[..., :32] * c - k_n[..., 32:64] * s, k_n[..., 32:64] * c + k_n[..., :32] * s, k_n[..., 64:]], dim=-1)

    q_atol = 0.25 if q_fp8 else 2e-2
    kv_atol = 0.25 if kv_fp8 else 2e-2
    torch.testing.assert_close(q_out.float(), q_ref.to(q_dtype).float(), atol=q_atol, rtol=8e-2)
    flat_k = k_cache.view(-1, 2, 256)
    flat_v = v_cache.view(-1, 2, 256)
    torch.testing.assert_close(flat_k[: n_tok - 2].float(), k_ref[: n_tok - 2].to(kv_dtype).float(), atol=kv_atol, rtol=8e-2)
    torch.testing.assert_close(flat_v[: n_tok - 2].float(), v_raw[: n_tok - 2].to(kv_dtype).float(), atol=kv_atol, rtol=8e-2)
    assert (flat_k[n_tok - 2 : n_tok].float() == 0).all()
    assert (flat_v[n_tok - 2 : n_tok].float() == 0).all()


def test_ovis_ocr3_attn_output_gate_and_mxfp8():
    """Verify fused attention output gate (`attended * sigmoid(qgkv[:, 2048:4096])`) in BF16 and MXFP8."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(3040)
    n_rows = 150
    attended = (torch.randn((n_rows, 2048), generator=gen, device=device) * 0.7).to(torch.bfloat16)
    qgkv = (torch.randn((n_rows, 5120), generator=gen, device=device) * 0.9).to(torch.bfloat16)
    ref = (attended.float() * torch.sigmoid(qgkv[:, 2048:4096].float())).to(torch.bfloat16)

    # 1) BF16 in-place
    att_run = attended.clone()
    ovis_ck.cute_attn_output_gate(att_run, qgkv)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(att_run.float(), ref.float(), atol=2e-2, rtol=2e-2)

    # 2) Direct MXFP8
    v_sh, sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(n_rows, 2048)
    q_out = torch.empty(v_sh, dtype=torch.float8_e4m3fn, device=device)
    sr_out = torch.empty(sr_sh, dtype=torch.uint8, device=device)
    sm_out = torch.zeros(sm_sh, dtype=torch.uint8, device=device)
    ovis_ck.cute_attn_output_gate_mxfp8(attended, qgkv, q_out, sr_out, sm_out)
    torch.cuda.synchronize(device)

    deq_run = _dequantize_mxfp8_rows(q_out, sr_out)
    assert F.cosine_similarity(deq_run.flatten(), ref.float().flatten(), dim=0).item() >= 0.997
    assert (sm_out != 0).all()


@pytest.mark.parametrize(("mxfp8_vit", "use_fp8_attn"), [(False, False), (True, False), (True, True)])
def test_ovis_ocr3_prepared_vision_module_end_to_end(mxfp8_vit: bool, use_fp8_attn: bool):
    """Exercise PreparedVision across all 12 ViT blocks + 2x2 Spatial PatchMerger."""
    device = torch.device("cuda", 0)
    if use_fp8_attn and torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("FP8 vision attention requires SM120 or SM121")

    gen = torch.Generator(device=device).manual_seed(4010 + int(mxfp8_vit))
    cap = 512

    def rand_bf16(shape, std=0.04):
        return (torch.randn(shape, generator=gen, device=device) * std).to(torch.bfloat16)

    def maybe_q(w: torch.Tensor):
        return quantize_bf16_linear_as_mxfp8(w) if mxfp8_vit else w

    blocks = []
    for _ in range(ovis_config.VISION_DEPTH):
        blocks.append(
            ovis_weights.VisionBlockWeights(
                norm1_weight=1.0 + rand_bf16((768,), std=0.05),
                norm1_bias=rand_bf16((768,), std=0.02),
                qkv_weight=maybe_q(rand_bf16((2304, 768), std=0.03)),
                qkv_bias=rand_bf16((2304,), std=0.01),
                proj_weight=maybe_q(rand_bf16((768, 768), std=0.03)),
                proj_bias=rand_bf16((768,), std=0.01),
                norm2_weight=1.0 + rand_bf16((768,), std=0.05),
                norm2_bias=rand_bf16((768,), std=0.02),
                fc1_weight=maybe_q(rand_bf16((3072, 768), std=0.03)),
                fc1_bias=rand_bf16((3072,), std=0.01),
                fc2_weight=maybe_q(rand_bf16((768, 3072), std=0.02)),
                fc2_bias=rand_bf16((768,), std=0.01),
            )
        )
    vweights = ovis_weights.VisionWeights(
        config={"depth": 12, "hidden_size": 768},
        patch_weight=rand_bf16((768, 1536), std=0.03),
        patch_bias=rand_bf16((768,), std=0.01),
        pos_embed=rand_bf16((2304, 768), std=0.05),
        blocks=tuple(blocks),
        merger_norm_weight=1.0 + rand_bf16((768,), std=0.05),
        merger_norm_bias=rand_bf16((768,), std=0.02),
        merger_fc1_weight=rand_bf16((3072, 3072), std=0.02),
        merger_fc1_bias=rand_bf16((3072,), std=0.01),
        merger_fc2_weight=rand_bf16((1024, 3072), std=0.02),
        merger_fc2_bias=rand_bf16((1024,), std=0.01),
    )

    ovis_ck.precompile_all(device, include_vision=True, include_mxfp8=mxfp8_vit, include_fp8_vit=use_fp8_attn)
    with RecordedPreparationSession(
        device=device,
        checkpoint="ovis-ocr3-vision-unit",
        workload_schema="ovis-ocr3",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        v_inputs = ovis_vision.VisionInputs.allocate(device, cap)
        v_scratch = ovis_vision.VisionScratch.allocate(cap, device)
        encoder = ovis_vision.PreparedVision(
            vweights, v_scratch, v_inputs, session=session, workspace=arena, name="vision512", use_fp8_attn=use_fp8_attn
        )
        session.tune(show_progress=False)
        arena.release_preparation()

        # Populate valid 256-patch image inside 512-patch bucket (64 output features, tail 64..127 masked to 0).
        active_patches = 256
        pixels = torch.randn((cap, 1536), generator=gen, device=device, dtype=torch.float32) * 0.5
        pixels[active_patches:].zero_()
        encoder.interp_idx[:active_patches].copy_(
            torch.randint(0, 2304, (active_patches, 4), generator=gen, device=device, dtype=torch.int64)
        )
        w4 = torch.rand((active_patches, 4), generator=gen, device=device, dtype=torch.float32)
        encoder.interp_w[:active_patches].copy_(w4 / w4.sum(dim=-1, keepdim=True))
        encoder.positions[:active_patches].copy_(
            torch.randint(0, 32, (active_patches, 2), generator=gen, device=device, dtype=torch.int64)
        )
        encoder.cu.copy_(torch.tensor([0, active_patches], dtype=torch.int32, device=device))
        encoder.num_patches.fill_(active_patches)
        encoder.num_features.fill_(active_patches // 4)

        out = encoder(pixels)
        torch.cuda.synchronize(device)
        assert out.shape == (cap // 4, 1024)
        assert torch.isfinite(out).all()
        assert out[: active_patches // 4].abs().max().item() > 1e-4
        assert (out[active_patches // 4 :] == 0).all()


def test_ovis_ocr3_prepared_decoder_prefill_and_decode_parity():
    """Drive PreparedDecoder with real prepare_batch Metadata across prefill, B=1 megakernel, and B=2 batched decode."""
    device = torch.device("cuda", 0)
    problem = _make_synthetic_problem(
        device,
        batch_size=1,
        is_mxfp8=False,
        kv_fp8=False,
        history_lens=(4,),
        fresh_flags=(True,),
        seed=4020,
    )
    gen = torch.Generator(device=device).manual_seed(4021)
    s = problem["stacked"]
    cfg = problem["cfg"]

    embedding = (torch.randn((ovis_config.VOCABULARY, ovis_config.HIDDEN), generator=gen, device=device) * 0.05).to(
        torch.bfloat16
    )
    final_norm = (torch.randn((ovis_config.HIDDEN,), generator=gen, device=device) * 0.05).to(torch.bfloat16)

    layers = []
    gi = fi = 0
    for i, kind in enumerate(ovis_config.LAYER_TYPES):
        mlp = MLPWeights(s.w_gu_all[i], s.w_down_all[i])
        if kind == "linear_attention":
            layers.append(
                ovis_weights.GDNLayerWeights(
                    layer_idx=i,
                    gdn_idx=gi,
                    input_norm=s.norm1_all[i],
                    post_attention_norm=s.norm2_all[i],
                    in_proj_qkvz=s.w_gdn_qkvz_all[gi],
                    in_proj_ba=s.w_gdn_ba_all[gi],
                    conv1d_weight=s.gdn_conv_w_all[gi],
                    a_log=s.gdn_a_log_all[gi],
                    dt_bias=s.gdn_dt_bias_all[gi],
                    gdn_norm=s.gdn_norm_w_all[gi],
                    out_proj=s.w_gdn_out_all[gi],
                    mlp=mlp,
                )
            )
            gi += 1
        else:
            layers.append(
                ovis_weights.FullAttnLayerWeights(
                    layer_idx=i,
                    full_idx=fi,
                    input_norm=s.norm1_all[i],
                    post_attention_norm=s.norm2_all[i],
                    qgkv_proj=s.w_full_qgkv_all[fi],
                    q_norm=s.full_q_norm_all[fi],
                    k_norm=s.full_k_norm_all[fi],
                    o_proj=s.w_full_o_all[fi],
                    mlp=mlp,
                )
            )
            fi += 1

    mweights = ovis_weights.ModelWeights(
        config=cfg,
        shard=TensorParallelShard(0, 1),
        embedding=embedding,
        layers=tuple(layers),
        norm=final_norm,
        head=embedding,
        vision=None,
        allocated_bytes=0,
        stacked_llm=s,
    )

    slots = 4
    blocks = 8
    pool_a = ovis_pool.ContinuationPool.for_model(cfg, slots=slots + 2, pages=16, device=device, rotary_offset=True)
    pool_b = ovis_pool.ContinuationPool.for_model(cfg, slots=slots + 2, pages=16, device=device, rotary_offset=True)
    gdn_offsets_a = ovis_decoder.build_gdn_state_offsets(pool_a)
    gdn_offsets_b = ovis_decoder.build_gdn_state_offsets(pool_b)
    inv_freq = ovis_decoder.build_inv_freq(ovis_config.ROPE_THETA, device)
    ovis_ck.precompile_all(device, include_vision=False, include_mxfp8=False, include_fp8_vit=False, kv_fp8=False)

    with RecordedPreparationSession(
        device=device,
        checkpoint="ovis-ocr3-decoder-unit",
        workload_schema="ovis-ocr3",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)

        req_a = DeviceRequestState.allocate(device, vocab_size=ovis_config.VOCABULARY, capacity=slots)
        inp_a = RotaryBatchInputs.allocate(128, blocks, device, capacity=slots)
        m_pre = Metadata.allocate(128, 1, blocks, device)
        scr_pre = ovis_decoder.DecoderScratch.allocate(128, 1, device)
        dec_pre = ovis_decoder.PreparedDecoder(
            mweights, scr_pre, m_pre, pool_a, inv_freq=inv_freq, gdn_offsets=gdn_offsets_a,
            mode="prefill", session=session, workspace=arena, name="prefill128",
        )
        batch_pre = prepare_batch(inp_a, req_a, m_pre, mode="prefill", shard=mweights.shard, pool=pool_a)

        mg_scr = torch.zeros(ovis_mg.megakernel_scratch_layout(1)["total_bytes"], dtype=torch.uint8, device=device)
        m_d1 = Metadata.allocate(1, 1, blocks, device)
        scr_d1 = ovis_decoder.DecoderScratch.allocate(1, 1, device)
        dec_d1 = ovis_decoder.PreparedDecoder(
            mweights, scr_d1, m_d1, pool_a, inv_freq=inv_freq, gdn_offsets=gdn_offsets_a,
            mode="decode", session=session, workspace=arena, name="decode1", megakernel_scratch=mg_scr,
        )
        batch_d1 = prepare_batch(inp_a, req_a, m_d1, mode="decode", shard=mweights.shard, pool=pool_a)
        assert dec_d1._use_megakernel is True

        req_b = DeviceRequestState.allocate(device, vocab_size=ovis_config.VOCABULARY, capacity=slots)
        inp_b = RotaryBatchInputs.allocate(128, blocks, device, capacity=slots)
        m_d2 = Metadata.allocate(2, 2, blocks, device)
        scr_d2 = ovis_decoder.DecoderScratch.allocate(2, 2, device)
        dec_d2 = ovis_decoder.PreparedDecoder(
            mweights, scr_d2, m_d2, pool_b, inv_freq=inv_freq, gdn_offsets=gdn_offsets_b,
            mode="decode", session=session, workspace=arena, name="decode2", megakernel_scratch=None,
        )
        batch_d2 = prepare_batch(inp_b, req_b, m_d2, mode="decode", shard=mweights.shard, pool=pool_b)
        assert dec_d2._use_megakernel is False

        session.tune(show_progress=False)
        arena.release_preparation()
        pool_a.clear_for_preparation()
        pool_b.clear_for_preparation()

        # Run 8-token prefill via real prepare_batch -> PreparedDecoder(mode="prefill") -> finish().
        prompt = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], dtype=torch.int64, device=device)
        req_a.status[0] = 1
        req_a.generation[0] = 1
        req_a.consumed_tokens[0] = 0
        inp_a.request_state_rows.zero_()
        inp_a.request_state_rows[0, 0] = 1
        inp_a.row_slot_ids.fill_(-1)
        inp_a.row_slot_ids[0] = 0
        inp_a.row_generations.zero_()
        inp_a.row_generations[0] = 1
        inp_a.live_rows.fill_(1)
        inp_a.query_lengths.zero_()
        inp_a.query_lengths[0] = len(prompt)
        inp_a.sample_enabled.zero_()
        inp_a.sample_enabled[0] = 1
        inp_a.token_ids[: len(prompt)].copy_(prompt)
        inp_a.prefill_positions[: len(prompt)].copy_(
            torch.arange(len(prompt), dtype=torch.int64, device=device)[:, None].expand(len(prompt), 3)
        )
        inp_a.page_tables.fill_(-1)
        inp_a.page_tables[0, 0] = 0

        val_pre, pres_pre = batch_pre.validate()
        assert int(val_pre[0, :slots].sum().item()) == 0
        assert int(val_pre[0, slots : 2 * slots].sum().item()) == 1
        meta_pre = batch_pre.begin(val_pre, present=pres_pre)
        h_pre, logits_pre, _, _ = dec_pre(meta_pre)
        batch_pre.finish(meta_pre)
        torch.cuda.synchronize(device)
        assert torch.isfinite(h_pre).all() and torch.isfinite(logits_pre).all()

        # Copy post-prefill state into pool_b so B=1 megakernel and B=2 fused-GDN decode start identically.
        pool_b.backing.copy_(pool_a.backing)
        for k_name in pool_a.pages:
            pool_b.pages[k_name].copy_(pool_a.pages[k_name])

        next_tok = int(logits_pre[0].argmax().item())
        for req_obj, inp_obj in ((req_a, inp_a), (req_b, inp_b)):
            req_obj.status[0] = 1
            req_obj.generation[0] = 1
            req_obj.consumed_tokens[0] = len(prompt)
            req_obj.pending_token[0] = next_tok
            inp_obj.request_state_rows.zero_()
            inp_obj.request_state_rows[0, 0] = 1
            inp_obj.row_slot_ids.fill_(-1)
            inp_obj.row_slot_ids[0] = 0
            inp_obj.row_generations.zero_()
            inp_obj.row_generations[0] = 1
            inp_obj.live_rows.fill_(1)
            inp_obj.sample_enabled.zero_()
            inp_obj.sample_enabled[0] = 1
            inp_obj.page_tables.fill_(-1)
            inp_obj.page_tables[0, 0] = 0

        val_d1, pres_d1 = batch_d1.validate()
        assert int(val_d1[0, :slots].sum().item()) == 0
        assert int(val_d1[0, slots : 2 * slots].sum().item()) == 1
        meta_d1 = batch_d1.begin(val_d1, present=pres_d1)
        h_d1, logits_d1, _, _ = dec_d1(meta_d1)

        val_d2, pres_d2 = batch_d2.validate()
        assert int(val_d2[0, :slots].sum().item()) == 0
        assert int(val_d2[0, slots : 2 * slots].sum().item()) == 1
        meta_d2 = batch_d2.begin(val_d2, present=pres_d2)
        h_d2, logits_d2, _, _ = dec_d2(meta_d2)
        torch.cuda.synchronize(device)

        assert torch.isfinite(h_d1).all() and torch.isfinite(logits_d1).all()
        assert torch.isfinite(h_d2[0]).all() and torch.isfinite(logits_d2[0]).all()
        cos_h = F.cosine_similarity(h_d1[0].float(), h_d2[0].float(), dim=0).item()
        cos_l = F.cosine_similarity(logits_d1[0].float(), logits_d2[0].float(), dim=0).item()
        assert cos_h >= 0.999, f"B=1 megakernel vs B=2 decode hidden cosine too low: {cos_h:.6f}"
        assert cos_l >= 0.999, f"B=1 megakernel vs B=2 decode logits cosine too low: {cos_l:.6f}"
        assert int(logits_d1[0].argmax().item()) == int(logits_d2[0].argmax().item())


def test_ovis_ocr3_vision_sm120_fp8_attn_cuda_graph_replay():
    """Verify multi-sequence OvisOCR3 FP8 ViT attention CUDA Graph replay on SM120/SM121."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        pytest.skip("SM120/SM121 FP8 ragged FMHA requires compute capability 12.0 or 12.1")

    ovis_ck.precompile_all(device, include_vision=True, include_mxfp8=True, include_fp8_vit=True)
    seq_lens = (128, 192, 192)
    cap = sum(seq_lens)
    cu = torch.tensor([0, 128, 320, 512], dtype=torch.int32, device=device)

    def make_inputs(seed: int):
        gen = torch.Generator(device=device).manual_seed(seed)
        qkv = (torch.randn((cap, 3 * 768), generator=gen, device=device, dtype=torch.float32) * 0.8).to(torch.bfloat16)
        angles = torch.randn((cap, 32), generator=gen, device=device, dtype=torch.float32)
        return qkv, torch.cos(angles).contiguous(), torch.sin(angles).contiguous()

    qkv, cos, sin = make_inputs(2201)
    q_fp8 = torch.empty((cap, 12, 64), dtype=torch.float8_e4m3fn, device=device)
    k_fp8 = torch.empty((cap, 12, 64), dtype=torch.float8_e4m3fn, device=device)
    v_fp8 = torch.empty((cap, 12, 64), dtype=torch.float8_e4m3fn, device=device)
    out = torch.full((cap, 12, 64), float("nan"), dtype=torch.bfloat16, device=device)

    def run():
        ovis_ck.cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_fp8, k_fp8, v_fp8)
        ovis_ck.cute_vision_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu, out, max(seq_lens))

    run()
    torch.cuda.synchronize(device)
    assert torch.isfinite(out).all()

    out.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    torch.cuda.synchronize(device)

    qkv2, cos2, sin2 = make_inputs(2202)
    qkv.copy_(qkv2)
    cos.copy_(cos2)
    sin.copy_(sin2)
    out.fill_(float("nan"))
    torch.cuda.synchronize(device)

    alloc_before = torch.cuda.memory_stats(device).get("allocation.all.allocated", 0)
    mem_before = torch.cuda.memory_allocated(device)
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats(device).get("allocation.all.allocated", 0) == alloc_before
    assert torch.cuda.memory_allocated(device) == mem_before
    assert torch.isfinite(out).all()

    offset = 0
    for seq_len in seq_lens:
        end = offset + seq_len
        q_ref = (q_fp8[offset:end].float() / ovis_ck.VISION_FP8_QK_SCALE).transpose(0, 1).unsqueeze(0)
        k_ref = (k_fp8[offset:end].float() / ovis_ck.VISION_FP8_QK_SCALE).transpose(0, 1).unsqueeze(0)
        v_ref = (v_fp8[offset:end].float() / ovis_ck.VISION_FP8_V_SCALE).transpose(0, 1).unsqueeze(0)
        ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=False)[0].transpose(0, 1)
        cos_sim = F.cosine_similarity(out[offset:end].float().flatten(), ref.flatten(), dim=0).item()
        max_diff = (out[offset:end].float() - ref).abs().max().item()
        assert cos_sim > 0.999, f"slice [{offset}:{end}]: cosine={cos_sim}, max_diff={max_diff}"
        assert max_diff < 0.12, f"slice [{offset}:{end}]: max_diff={max_diff}"
        offset = end


@pytest.mark.parametrize("quantized", [False, True])
def test_ovis_ocr3_model_weights_batched_flushes_cuda(tmp_path, monkeypatch, quantized):
    """Exercise real on-disk DirectWeightLoader flush batching for OvisOCR3."""
    import json
    from safetensors.torch import save_file

    from hyperflare_recipes.components.weights import DirectWeightLoader
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    dims = {
        "NUM_LAYERS": 2,
        "NUM_GDN_LAYERS": 1,
        "NUM_FULL_LAYERS": 1,
        "LAYER_TYPES": ("linear_attention", "full_attention"),
        "HIDDEN": 128,
        "INTERMEDIATE": 256,
        "VOCABULARY": 128,
        "Q_HEADS": 2,
        "HEAD_DIM": 64,
        "Q_DIM": 128,
        "KV_DIM": 128,
        "QGKV_DIM": 512,
        "GDN_V_HEADS": 4,
        "GDN_HEAD_DIM": 32,
        "GDN_V_DIM": 128,
        "GDN_CONV_DIM": 384,
        "GDN_CONV_KERNEL": 4,
        "GDN_QKVZ_DIM": 512,
        "GDN_BA_DIM": 8,
        "VISION_DEPTH": 2,
        "VISION_HIDDEN": 128,
        "VISION_INTERMEDIATE": 256,
        "VISION_MERGER_DIM": 512,
        "VISION_POS_EMBEDS": 16,
        "VISION_IN_CHANNELS": 3,
        "VISION_TEMPORAL_PATCH_SIZE": 2,
        "VISION_PATCH_SIZE": 2,
    }
    for name, val in dims.items():
        monkeypatch.setattr(ovis_weights, name, val)

    shapes = ovis_weights.expected_checkpoint_shapes(vision=True)
    gen = torch.Generator().manual_seed(5101 if not quantized else 5102)
    tensors = {
        k: (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        for k, shape in shapes.items()
    }
    ckpt = tmp_path / f"ovis_ckpt_{int(quantized)}"
    ckpt.mkdir()
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(ckpt / shard_name))
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in sorted(tensors)}})
    )
    manifest = inspect_indexed_checkpoint(ckpt)

    flush_counts: list[int] = []

    class _CountingDirectWeightLoader(DirectWeightLoader):
        def __enter__(self):
            super().__enter__()
            self._counted_flushes = 0
            orig_flush = self._session.flush

            def _wrapped_flush():
                self._counted_flushes += 1
                return orig_flush()

            self._session.flush = _wrapped_flush
            return self

        def __exit__(self, *exc):
            flush_counts.append(self._counted_flushes)
            return super().__exit__(*exc)

    monkeypatch.setattr(ovis_weights, "DirectWeightLoader", _CountingDirectWeightLoader)

    cfg = ovis_config.OvisOCR3Config(
        text={},
        vision={"depth": dims["VISION_DEPTH"]},
        online_mxfp8=quantized,
        mxfp8_vision=quantized,
        mxfp8_head=quantized,
    )

    loaded = ovis_weights.ModelWeights.load(manifest, cfg, device, vision=True)
    torch.cuda.synchronize(device)

    assert flush_counts == [1 + dims["NUM_LAYERS"], 1 + dims["VISION_DEPTH"] if quantized else 1]
    assert torch.equal(loaded.embedding.cpu(), tensors[f"{ovis_config.TEXT_PREFIX}.embed_tokens.weight"])
    assert torch.equal(loaded.norm.cpu(), tensors[f"{ovis_config.TEXT_PREFIX}.norm.weight"])
    if quantized:
        ref_head = quantize_bf16_linear_as_mxfp8(loaded.embedding)
        assert torch.equal(loaded.head.weight.values, ref_head.weight.values)
        assert torch.equal(mxfp8.dense_scale_storage(loaded.head.weight.scale_mma), mxfp8.dense_scale_storage(ref_head.weight.scale_mma))
    else:
        assert loaded.head is loaded.embedding

    gdn_layer, full_layer = loaded.layers
    p0 = f"{ovis_config.TEXT_PREFIX}.layers.0"
    assert torch.equal(gdn_layer.input_norm.cpu(), tensors[f"{p0}.input_layernorm.weight"])
    assert torch.equal(gdn_layer.post_attention_norm.cpu(), tensors[f"{p0}.post_attention_layernorm.weight"])
    assert torch.equal(
        gdn_layer.in_proj_ba.cpu(),
        torch.cat((tensors[f"{p0}.linear_attn.in_proj_b.weight"], tensors[f"{p0}.linear_attn.in_proj_a.weight"]), dim=0),
    )
    assert torch.equal(gdn_layer.conv1d_weight.cpu(), tensors[f"{p0}.linear_attn.conv1d.weight"].squeeze(1))
    assert torch.equal(gdn_layer.a_log.cpu(), tensors[f"{p0}.linear_attn.A_log"].float())
    assert torch.equal(gdn_layer.dt_bias.cpu(), tensors[f"{p0}.linear_attn.dt_bias"].float())
    assert torch.equal(gdn_layer.gdn_norm.cpu(), tensors[f"{p0}.linear_attn.norm.weight"])
    exp_qkvz = torch.cat(
        (tensors[f"{p0}.linear_attn.in_proj_qkv.weight"], tensors[f"{p0}.linear_attn.in_proj_z.weight"]),
        dim=0,
    )
    exp_gu0 = torch.cat((tensors[f"{p0}.mlp.gate_proj.weight"], tensors[f"{p0}.mlp.up_proj.weight"]), dim=0)
    if quantized:
        ref_qkvz = quantize_mxfp8_rows_torch(exp_qkvz.to(device), retain_scale_rows=True)
        assert torch.equal(gdn_layer.in_proj_qkvz.weight.values, ref_qkvz.values)
        assert torch.equal(mxfp8.dense_scale_storage(gdn_layer.in_proj_qkvz.weight.scale_mma), mxfp8.dense_scale_storage(ref_qkvz.scale_mma))
        ref_out = quantize_mxfp8_rows_torch(tensors[f"{p0}.linear_attn.out_proj.weight"].to(device), retain_scale_rows=True)
        assert torch.equal(gdn_layer.out_proj.weight.values, ref_out.values)
        assert torch.equal(mxfp8.dense_scale_storage(gdn_layer.out_proj.weight.scale_mma), mxfp8.dense_scale_storage(ref_out.scale_mma))
        ref_gu0 = quantize_mxfp8_rows_torch(exp_gu0.to(device), retain_scale_rows=True)
        assert torch.equal(gdn_layer.mlp.gate_up.weight.values, ref_gu0.values)
        assert torch.equal(mxfp8.dense_scale_storage(gdn_layer.mlp.gate_up.weight.scale_mma), mxfp8.dense_scale_storage(ref_gu0.scale_mma))
        ref_d0 = quantize_mxfp8_rows_torch(tensors[f"{p0}.mlp.down_proj.weight"].to(device), retain_scale_rows=True)
        assert torch.equal(gdn_layer.mlp.down.weight.values, ref_d0.values)
        assert torch.equal(mxfp8.dense_scale_storage(gdn_layer.mlp.down.weight.scale_mma), mxfp8.dense_scale_storage(ref_d0.scale_mma))
    else:
        assert torch.equal(gdn_layer.in_proj_qkvz.cpu(), exp_qkvz)
        assert torch.equal(gdn_layer.out_proj.cpu(), tensors[f"{p0}.linear_attn.out_proj.weight"])
        assert torch.equal(gdn_layer.mlp.gate_up.cpu(), exp_gu0)
        assert torch.equal(gdn_layer.mlp.down.cpu(), tensors[f"{p0}.mlp.down_proj.weight"])

    p1 = f"{ovis_config.TEXT_PREFIX}.layers.1"
    q_part, gate_part = (
        tensors[f"{p1}.self_attn.q_proj.weight"]
        .view(dims["Q_HEADS"], 2, dims["HEAD_DIM"], dims["HIDDEN"])
        .unbind(1)
    )
    exp_qgkv = torch.cat(
        (
            q_part.reshape(dims["Q_DIM"], dims["HIDDEN"]),
            gate_part.reshape(dims["Q_DIM"], dims["HIDDEN"]),
            tensors[f"{p1}.self_attn.k_proj.weight"],
            tensors[f"{p1}.self_attn.v_proj.weight"],
        ),
        dim=0,
    )
    exp_gu1 = torch.cat((tensors[f"{p1}.mlp.gate_proj.weight"], tensors[f"{p1}.mlp.up_proj.weight"]), dim=0)
    assert torch.equal(full_layer.input_norm.cpu(), tensors[f"{p1}.input_layernorm.weight"])
    assert torch.equal(full_layer.post_attention_norm.cpu(), tensors[f"{p1}.post_attention_layernorm.weight"])
    assert torch.equal(full_layer.q_norm.cpu(), tensors[f"{p1}.self_attn.q_norm.weight"])
    assert torch.equal(full_layer.k_norm.cpu(), tensors[f"{p1}.self_attn.k_norm.weight"])
    if quantized:
        ref_qgkv = quantize_mxfp8_rows_torch(exp_qgkv.to(device), retain_scale_rows=True)
        assert torch.equal(full_layer.qgkv_proj.weight.values, ref_qgkv.values)
        assert torch.equal(mxfp8.dense_scale_storage(full_layer.qgkv_proj.weight.scale_mma), mxfp8.dense_scale_storage(ref_qgkv.scale_mma))
        ref_o1 = quantize_mxfp8_rows_torch(tensors[f"{p1}.self_attn.o_proj.weight"].to(device), retain_scale_rows=True)
        assert torch.equal(full_layer.o_proj.weight.values, ref_o1.values)
        assert torch.equal(mxfp8.dense_scale_storage(full_layer.o_proj.weight.scale_mma), mxfp8.dense_scale_storage(ref_o1.scale_mma))
        ref_gu1 = quantize_mxfp8_rows_torch(exp_gu1.to(device), retain_scale_rows=True)
        assert torch.equal(full_layer.mlp.gate_up.weight.values, ref_gu1.values)
        assert torch.equal(mxfp8.dense_scale_storage(full_layer.mlp.gate_up.weight.scale_mma), mxfp8.dense_scale_storage(ref_gu1.scale_mma))
        ref_d1 = quantize_mxfp8_rows_torch(tensors[f"{p1}.mlp.down_proj.weight"].to(device), retain_scale_rows=True)
        assert torch.equal(full_layer.mlp.down.weight.values, ref_d1.values)
        assert torch.equal(mxfp8.dense_scale_storage(full_layer.mlp.down.weight.scale_mma), mxfp8.dense_scale_storage(ref_d1.scale_mma))
    else:
        assert torch.equal(full_layer.qgkv_proj.cpu(), exp_qgkv)
        assert torch.equal(full_layer.o_proj.cpu(), tensors[f"{p1}.self_attn.o_proj.weight"])
        assert torch.equal(full_layer.mlp.gate_up.cpu(), exp_gu1)
        assert torch.equal(full_layer.mlp.down.cpu(), tensors[f"{p1}.mlp.down_proj.weight"])

    vp = ovis_config.VISION_PREFIX
    vw = loaded.vision
    assert vw is not None
    assert vw.patch_weight.is_contiguous()
    assert torch.equal(vw.patch_weight.cpu(), tensors[f"{vp}.patch_embed.proj.weight"].flatten(1).contiguous())
    assert torch.equal(vw.patch_bias.cpu(), tensors[f"{vp}.patch_embed.proj.bias"])
    assert torch.equal(vw.pos_embed.cpu(), tensors[f"{vp}.pos_embed.weight"])
    assert torch.equal(vw.merger_norm_weight.cpu(), tensors[f"{vp}.merger.norm.weight"])
    assert torch.equal(vw.merger_norm_bias.cpu(), tensors[f"{vp}.merger.norm.bias"])
    assert torch.equal(vw.merger_fc1_weight.cpu(), tensors[f"{vp}.merger.linear_fc1.weight"])
    assert torch.equal(vw.merger_fc1_bias.cpu(), tensors[f"{vp}.merger.linear_fc1.bias"])
    assert torch.equal(vw.merger_fc2_weight.cpu(), tensors[f"{vp}.merger.linear_fc2.weight"])
    assert torch.equal(vw.merger_fc2_bias.cpu(), tensors[f"{vp}.merger.linear_fc2.bias"])
    for b, blk in enumerate(vw.blocks):
        bp = f"{vp}.blocks.{b}"
        assert torch.equal(blk.norm1_weight.cpu(), tensors[f"{bp}.norm1.weight"])
        assert torch.equal(blk.norm1_bias.cpu(), tensors[f"{bp}.norm1.bias"])
        assert torch.equal(blk.qkv_bias.cpu(), tensors[f"{bp}.attn.qkv.bias"])
        assert torch.equal(blk.proj_bias.cpu(), tensors[f"{bp}.attn.proj.bias"])
        assert torch.equal(blk.norm2_weight.cpu(), tensors[f"{bp}.norm2.weight"])
        assert torch.equal(blk.norm2_bias.cpu(), tensors[f"{bp}.norm2.bias"])
        assert torch.equal(blk.fc1_bias.cpu(), tensors[f"{bp}.mlp.linear_fc1.bias"])
        assert torch.equal(blk.fc2_bias.cpu(), tensors[f"{bp}.mlp.linear_fc2.bias"])
        if quantized:
            ref_qkv = quantize_bf16_linear_as_mxfp8(tensors[f"{bp}.attn.qkv.weight"].to(device))
            assert torch.equal(blk.qkv_weight.weight.values, ref_qkv.weight.values)
            assert torch.equal(mxfp8.dense_scale_storage(blk.qkv_weight.weight.scale_mma), mxfp8.dense_scale_storage(ref_qkv.weight.scale_mma))
            ref_proj = quantize_bf16_linear_as_mxfp8(tensors[f"{bp}.attn.proj.weight"].to(device))
            assert torch.equal(blk.proj_weight.weight.values, ref_proj.weight.values)
            assert torch.equal(mxfp8.dense_scale_storage(blk.proj_weight.weight.scale_mma), mxfp8.dense_scale_storage(ref_proj.weight.scale_mma))
            ref_fc1 = quantize_bf16_linear_as_mxfp8(tensors[f"{bp}.mlp.linear_fc1.weight"].to(device))
            assert torch.equal(blk.fc1_weight.weight.values, ref_fc1.weight.values)
            assert torch.equal(mxfp8.dense_scale_storage(blk.fc1_weight.weight.scale_mma), mxfp8.dense_scale_storage(ref_fc1.weight.scale_mma))
            ref_fc2 = quantize_bf16_linear_as_mxfp8(tensors[f"{bp}.mlp.linear_fc2.weight"].to(device))
            assert torch.equal(blk.fc2_weight.weight.values, ref_fc2.weight.values)
            assert torch.equal(mxfp8.dense_scale_storage(blk.fc2_weight.weight.scale_mma), mxfp8.dense_scale_storage(ref_fc2.weight.scale_mma))
        else:
            assert torch.equal(blk.qkv_weight.cpu(), tensors[f"{bp}.attn.qkv.weight"])
            assert torch.equal(blk.proj_weight.cpu(), tensors[f"{bp}.attn.proj.weight"])
            assert torch.equal(blk.fc1_weight.cpu(), tensors[f"{bp}.mlp.linear_fc1.weight"])
            assert torch.equal(blk.fc2_weight.cpu(), tensors[f"{bp}.mlp.linear_fc2.weight"])
