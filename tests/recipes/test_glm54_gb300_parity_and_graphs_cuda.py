# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Real-weight GB300 SM103 parity and zero-alloc CUDA-graph tests for GLM-5.4-NVFP4.

Verifies against a local GLM-5.4-NVFP4 checkpoint and upstream `GlmLoopForConditionalGeneration`:
  1. Recipe registry resolution, LoopLM 2x-weighted Knapsack placement (28 looped layers 100% HBM),
     and GLM54_IMAGE_SPEC + chat template frontend validation.
  2. Real Layer 0 (Dense MXFP8 + Full Indexer + 3D MRoPE) parity vs BF16/FP32 reference.
  3. Real Layer 10 (Dynamic HBM + Grace-C2C inline 4-bit CSF MoE + Full Indexer + shared overlap).
  4. Real Layer 26 Loop Cycle 0 + Cycle 1 dual-bank 128-tok SWA + `loop_region_gate_1_{0,1}`
     on both prefill (linear SWA slab) and incremental decode (256-slot ring).
  5. Real MTP Layer 78 (BF16 -> NVFP4 inline 4-bit CSF quantization + eh_proj + shared_head.norm).
  6. Zero-allocation CUDA graph capture & replay parity for M=1 and M=4.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.glm54_gb300.bootstrap import build_expert_mover_runtime
from hyperflare_recipes.recipes.glm54_gb300.config import Glm54Config, PAGE_TOKENS, TEXT_PREFIX
from hyperflare_recipes.recipes.glm54_gb300.decoder import Glm54DecoderScratch, PreparedGlm54Decoder
from hyperflare_recipes.recipes.glm54_gb300.frontend import prepare_glm54_frontend
from hyperflare_recipes.recipes.glm54_gb300.mtp import Glm54MtpScratch, PreparedGlm54Mtp
from hyperflare_recipes.recipes.glm54_gb300.pool import ContinuationPool
from hyperflare_recipes.recipes.glm54_gb300.weights import (
    Glm54ParallaxConfig,
    calibrate_glm54_shadow_heads,
    load_glm54_weights,
    plan_glm54_expert_placements,
)
from hyperflare_recipes.recipes.glm54_gb300.sm103_ops import (
    compute_mrope_axes,
    glm54_loop_damp_blend,
    glm54_loop_damp_gate,
)

CHECKPOINT_DIR = Path(os.environ.get("GLM54_CHECKPOINT_DIR", "/data/checkpoints/GLM-5.4-NVFP4"))
KERNEL_CACHE = Path(tempfile.gettempdir()) / "flare_kcache"


def _require_sm103_and_checkpoint():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3):
        pytest.skip("SM103 GPU required")
    if not (CHECKPOINT_DIR / "model.safetensors.index.json").is_file():
        pytest.skip("Local GLM-5.4-NVFP4 checkpoint not present")


def _load_raw_tensors(keys: list[str]) -> dict[str, torch.Tensor]:
    idx = json.loads((CHECKPOINT_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k in keys:
        if k in idx:
            by_shard.setdefault(idx[k], []).append(k)
    out: dict[str, torch.Tensor] = {}
    for shard, ks in by_shard.items():
        with safe_open(str(CHECKPOINT_DIR / shard), framework="pt", device="cpu") as f:
            for k in ks:
                out[k] = f.get_tensor(k)
    return out


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def _ref_mrope_cos_sin(pos_3d: torch.Tensor, theta: float = 8_000_000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=pos_3d.device) / 64.0))
    axes = torch.tensor(compute_mrope_axes((8, 12, 12)), dtype=torch.long, device=pos_3d.device)
    freqs = pos_3d[..., None].float() * inv_freq
    axes_idx = axes.view(1, 1, 32).expand(1, pos_3d.shape[1], 32)
    return freqs.cos().gather(0, axes_idx).squeeze(0), freqs.sin().gather(0, axes_idx).squeeze(0)


def _ref_interleave_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    c = cos.unsqueeze(-2) if x.ndim == 3 else cos
    s = sin.unsqueeze(-2) if x.ndim == 3 else sin
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


def _dequant_nvfp4_matrix(q_u8: torch.Tensor, sf_f8: torch.Tensor, gs: float, device: torch.device) -> torch.Tensor:
    """Reference FP32 dequantizer for ModelOpt NVFP4 weights [N, K//2] + [N, K//16] + scalar gs."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=device,
    )
    q = q_u8.to(device=device, dtype=torch.int64)
    lo = lut[q & 0xF]
    hi = lut[(q >> 4) & 0xF]
    vals = torch.stack((lo, hi), dim=-1).reshape(q.shape[0], q.shape[1] * 2)
    sf = sf_f8.to(device=device, dtype=torch.float32)
    return (vals.view(q.shape[0], -1, 16) * sf.unsqueeze(-1)).reshape(q.shape[0], -1) * float(gs)


def _ref_mla_forward(
    x: torch.Tensor,
    raw: dict[str, torch.Tensor],
    prefix: str,
    pos_3d: torch.Tensor,
    *,
    c0_kv_hist: tuple[torch.Tensor, torch.Tensor] | None = None,
    c1_kv_hist: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Exact FP32/BF16 reference for GlmLoopAttention (dense causal <= 2048, single-bank or Cycle-1 dual-bank)."""
    dev = x.device
    a = f"{prefix}.self_attn"
    m = x.shape[0]
    cos, sin = _ref_mrope_cos_sin(pos_3d)

    q_a = F.linear(x.float(), raw[f"{a}.q_a_proj.weight"].to(dev).float())
    q_r = _ref_rms_norm(q_a.to(torch.bfloat16), raw[f"{a}.q_a_layernorm.weight"].to(dev)).float()
    q_b = F.linear(q_r, raw[f"{a}.q_b_proj.weight"].to(dev).float()).view(m, 64, 256)
    q_nope = q_b[:, :, :192]
    q_rope = _ref_interleave_rope(q_b[:, :, 192:], cos, sin)

    kv_a = F.linear(x.float(), raw[f"{a}.kv_a_proj_with_mqa.weight"].to(dev).float())
    k_pass = _ref_rms_norm(kv_a[:, :512].to(torch.bfloat16), raw[f"{a}.kv_a_layernorm.weight"].to(dev)).float()
    k_rope = _ref_interleave_rope(kv_a[:, 512:], cos, sin)

    kv_b = raw[f"{a}.kv_b_proj.weight"].to(dev).float().view(64, 448, 512)
    w_k = kv_b[:, :192, :]  # [64, 192, 512]
    w_v = kv_b[:, 192:, :]  # [64, 256, 512]

    def expand_kv(kp: torch.Tensor, kr: torch.Tensor):
        k_n = torch.einsum("sd,hnd->shn", kp, w_k)
        v_s = torch.einsum("sd,hvd->shv", kp, w_v)
        k_full = torch.cat((k_n, kr.unsqueeze(1).expand(-1, 64, -1)), dim=-1)
        return k_full, v_s

    if c0_kv_hist is None:
        all_kp, all_kr = k_pass, k_rope
    else:
        all_kp = torch.cat((c0_kv_hist[0], k_pass), dim=0)
        all_kr = torch.cat((c0_kv_hist[1], k_rope), dim=0)

    q_full = torch.cat((q_nope, q_rope), dim=-1)  # [M, 64, 256]
    scale = 256.0 ** -0.5

    if c1_kv_hist is None:
        # Single-bank causal attention (Prelude / Cycle 0 / Coda / MTP)
        k_full, v_full = expand_kv(all_kp, all_kr)
        total_s = k_full.shape[0]
        start_s = total_s - m
        outs = []
        for i in range(m):
            end = start_s + i + 1
            logits = torch.einsum("hd,shd->hs", q_full[i], k_full[:end]) * scale
            probs = F.softmax(logits, dim=-1)
            outs.append(torch.einsum("hs,shv->hv", probs, v_full[:end]))
        att = torch.stack(outs, dim=0)
        out = F.linear(att.reshape(m, 64 * 256), raw[f"{a}.o_proj.weight"].to(dev).float()).to(torch.bfloat16)
        return out, (all_kp, all_kr)

    # Dual-bank Cycle 1: Bank 0 = Cycle-0 full KV, Bank 1 = Cycle-1 128-tok SWA KV!
    c1_kp = torch.cat((c1_kv_hist[0], k_pass), dim=0) if c1_kv_hist[0].shape[0] > 0 else k_pass
    c1_kr = torch.cat((c1_kv_hist[1], k_rope), dim=0) if c1_kv_hist[1].shape[0] > 0 else k_rope
    k0, v0 = expand_kv(c0_kv_hist[0], c0_kv_hist[1])
    k1, v1 = expand_kv(c1_kp, c1_kr)
    total_s = c1_kp.shape[0]
    start_s = total_s - m
    outs = []
    for i in range(m):
        pos = start_s + i
        end0 = pos + 1
        swa_start = max(0, pos - 127)
        k_cat = torch.cat((k0[:end0], k1[swa_start : pos + 1]), dim=0)
        v_cat = torch.cat((v0[:end0], v1[swa_start : pos + 1]), dim=0)
        logits = torch.einsum("hd,shd->hs", q_full[i], k_cat) * scale
        probs = F.softmax(logits, dim=-1)
        outs.append(torch.einsum("hs,shv->hv", probs, v_cat))
    att = torch.stack(outs, dim=0)
    out = F.linear(att.reshape(m, 64 * 256), raw[f"{a}.o_proj.weight"].to(dev).float()).to(torch.bfloat16)
    return out, (c1_kp, c1_kr)


def _ref_moe_layer_forward(
    x: torch.Tensor,
    raw: dict[str, torch.Tensor],
    prefix: str,
    *,
    is_bf16_experts: bool = False,
) -> torch.Tensor:
    dev = x.device
    w_gate = raw[f"{prefix}.mlp.gate.weight"].to(dev).float()
    bias = raw[f"{prefix}.mlp.gate.e_score_correction_bias"].to(dev).float()
    scores = F.linear(x.float(), w_gate).sigmoid()
    topk_ids = (scores + bias).topk(8, dim=-1, sorted=False).indices
    topk_w = scores.gather(1, topk_ids)
    topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5

    routed = torch.zeros_like(x, dtype=torch.float32)
    unique_e = sorted({int(e) for e in topk_ids.reshape(-1).tolist()})
    for e in unique_e:
        ep = f"{prefix}.mlp.experts.{e}"
        if is_bf16_experts:
            wu = raw[f"{ep}.up_proj.weight"].to(dev).float()
            wg = raw[f"{ep}.gate_proj.weight"].to(dev).float()
            wd = raw[f"{ep}.down_proj.weight"].to(dev).float()
        else:
            wu = _dequant_nvfp4_matrix(raw[f"{ep}.up_proj.weight"], raw[f"{ep}.up_proj.weight_scale"], float(raw[f"{ep}.up_proj.weight_scale_2"].item()), dev)
            wg = _dequant_nvfp4_matrix(raw[f"{ep}.gate_proj.weight"], raw[f"{ep}.gate_proj.weight_scale"], float(raw[f"{ep}.gate_proj.weight_scale_2"].item()), dev)
            wd = _dequant_nvfp4_matrix(raw[f"{ep}.down_proj.weight"], raw[f"{ep}.down_proj.weight_scale"], float(raw[f"{ep}.down_proj.weight_scale_2"].item()), dev)
        mask = topk_ids == e
        tok_idx, slot_idx = torch.where(mask)
        xe = x[tok_idx].float()
        act = F.silu(F.linear(xe, wg)) * F.linear(xe, wu)
        ye = F.linear(act, wd) * topk_w[tok_idx, slot_idx].unsqueeze(-1)
        routed.index_add_(0, tok_idx, ye)

    # Shared expert
    sp = f"{prefix}.mlp.shared_experts"
    sg = F.linear(x.float(), raw[f"{sp}.gate_proj.weight"].to(dev).float())
    su = F.linear(x.float(), raw[f"{sp}.up_proj.weight"].to(dev).float())
    shared = F.linear(F.silu(sg) * su, raw[f"{sp}.down_proj.weight"].to(dev).float())
    return (routed + shared).to(torch.bfloat16)


def test_glm54_registry_knapsack_and_frontend_cpu():
    """Verify recipe registration, LoopLM 2x-weighted Knapsack pinning, and processor/frontend validation."""
    resolved = resolve("glm-5.4-nvfp4-gb300")
    assert resolved.recipe.name == "glm54_gb300"
    assert resolved.checkpoint.architecture == "GlmLoopForConditionalGeneration"

    cfg = Glm54Config()
    assert cfg.effective_num_hidden_layers == 106
    assert len(cfg.full_indexer_layers) == 21
    assert len(cfg.moe_layers) == 75
    assert len(cfg.loop_layer_indices) == 28

    # Simulate 75 MoE layers with total budget 10,305 slots (Adaptive VMM FP8 KV plan)
    torch.manual_seed(54)
    biases = {idx: torch.randn((256,), dtype=torch.float32) * 0.2 for idx in cfg.moe_layers}
    placements = plan_glm54_expert_placements(cfg, biases, total_hbm_expert_slots=10_305, spare_slots=2, pin_loop_layers=True)
    assert len(placements) == 75
    # All 28 looped layers (L26..53) MUST be 100% full-HBM (host == (), len(hbm) == 256)
    for idx in cfg.loop_layer_indices:
        pl = placements[idx]
        assert pl.host == (), f"Looped layer {idx} should be pinned 100% full-HBM"
        assert len(pl.hbm) == 256
    # Prelude & coda layers share remaining ~3,137 slots cleanly
    dyn_slots = sum(len(placements[i].hbm) + (2 if placements[i].host else 0) for i in cfg.moe_layers if not cfg.is_loop_layer(i))
    assert 3000 <= dyn_slots <= 3137

    if (CHECKPOINT_DIR / "config.json").is_file():
        fe = prepare_glm54_frontend(CHECKPOINT_DIR, vision=True)
        assert fe["eos_token_ids"] == [154820, 154827, 154829]
        assert fe["image"] == {"glm": {}}
        if "video" in fe:
            assert fe["video"]["temporal_patch_size"] == 2
            assert fe["video"]["chunk_frames"] == 2
            assert fe["video"]["framing"] == 2


def test_glm54_real_weights_layers_loop_mtp_and_cuda_graphs_cuda():
    """Real-weight GB300 parity, global elastic pool + shadow lookahead mover, and zero-alloc CUDA graph test."""
    _require_sm103_and_checkpoint()
    device = torch.device("cuda:0")
    KERNEL_CACHE.mkdir(parents=True, exist_ok=True)

    # Load real L0 (dense+full idx), L3 + L10 (shared 128-slot global elastic pool, 4x32 bands, 16 spares),
    # L26 (pinned 100% full-HBM loop), and MTP L78 (online BF16->NVFP4 inline-4bit-CSF).
    parallax = Glm54ParallaxConfig(
        total_hbm_expert_slots=256 + 128,
        min_slots_per_dynamic_layer=16,
        pin_loop_layers=True,
        global_pool=True,
        elastic_reserved_spares=16,
        elastic_slot_granularity=32,
        min_resident_slots=16,
        shadow_lookahead=True,
        shadow_top_k=16,
        shadow_max_prefetch=2,
        shadow_admit=True,
        mxfp8_dense=True,
        mxfp8_lm_head=os.environ.get("GLM54_MXFP8_LM_HEAD", "1") == "1",
        moe_quant_format=os.environ.get("GLM54_MOE_QUANT_FORMAT", "nvfp4_static"),
        host_embed_tokens=True,
        quantize_mtp_experts_nvfp4=True,
    )
    weights = load_glm54_weights(
        CHECKPOINT_DIR,
        device,
        parallax=parallax,
        load_mtp=True,
        load_vision=False,
        layer_indices=(0, 3, 10, 26),
    )
    lmap = {l.layer_idx: l for l in weights.layers}
    assert lmap[0].dense_mlp is not None
    assert weights.global_moe_pool is not None
    gpool = weights.global_moe_pool
    assert gpool.total_slots == 128
    assert gpool.slot_granularity == 32
    assert gpool.base_slots == 64
    assert gpool.csf_row_bytes % 65536 == 0
    for idx in (3, 10):
        exp = lmap[idx].experts
        assert exp is not None and not exp.is_full_hbm and exp.is_global_pool
        assert exp.hbm_slots == 128
        assert exp.w13_hbm.data_ptr() == gpool.w13_hbm.data_ptr()
        assert exp.w2_hbm.data_ptr() == gpool.w2_hbm.data_ptr()
        assert exp.csf_hbm.data_ptr() == gpool.csf_hbm.data_ptr()
        assert exp.host_tier is not None and exp.host_tier.slot_owner.data_ptr() == gpool.slot_owner.data_ptr()
        assert lmap[idx].warm_order is not None and lmap[idx].warm_order.shape == (256,)
    assert lmap[26].experts is not None and lmap[26].experts.is_full_hbm and lmap[26].experts.hbm_slots == 256
    assert weights.mtp is not None and weights.mtp.layer.experts is not None and weights.mtp.layer.experts.is_full_hbm

    # Build 8-SM persistent mover with global pool + inline TinyLFU predictor + warm orders.
    mover, compute_sms = build_expert_mover_runtime(
        weights, storage=weights.standalone_storage, kernel_cache=KERNEL_CACHE, device=device
    )
    assert mover is not None and mover.global_pool

    pool = ContinuationPool.for_model(weights.config, slots=4, pages=16, device=device, mtp=True, pin_index=False)

    # --- 1. Real-weight Prefill (T=16) + Incremental Decode (M=1) parity on L0, L3+L10 (Global Elastic), L26 (Loop C0+C1) ---
    T = 16
    scratch_pf = Glm54DecoderScratch.allocate(
        T, 2048, weights.config, device, batch_size=1, is_prefill=True,
        moe_quant_format=parallax.moe_quant_format,
    )
    shared_stream = torch.cuda.Stream(device=device)
    dec_pf = PreparedGlm54Decoder(
        weights,
        scratch_pf,
        kernel_cache=KERNEL_CACHE,
        is_prefill=True,
        queue_header=mover.queue_header,
        shared_stream=shared_stream,
        compute_sms=compute_sms,
    )

    torch.manual_seed(5400)
    x_pf = (torch.randn((T, 6144), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    # Non-trivial 3D MRoPE positions (simulating text + 2x2 image grid + text)
    pos_pf_3d = torch.tensor(
        [
            [0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        ],
        dtype=torch.int64,
        device=device,
    )
    seq_pos_pf = torch.arange(T, dtype=torch.int64, device=device)
    slots_pf = torch.arange(T, dtype=torch.int32, device=device)
    bt_pf = torch.arange(16, dtype=torch.int32, device=device).unsqueeze(0)
    req_pf = torch.zeros((T,), dtype=torch.int32, device=device)
    st_slots_pf = torch.zeros((T,), dtype=torch.int32, device=device)
    seq_lens_pf = torch.tensor([T], dtype=torch.int32, device=device)

    # Load raw reference tensors for L0, L10, L26, damp gates, and MTP L78
    ref_keys = [
        "loop_region_gate_1_0.weight", "loop_region_gate_1_0.bias",
        "loop_region_gate_1_1.weight", "loop_region_gate_1_1.bias",
        f"{TEXT_PREFIX}.embed_tokens.weight",
    ]
    for lidx in (0, 3, 10, 26, 78):
        p = f"{TEXT_PREFIX}.layers.{lidx}"
        ref_keys.extend([
            f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight",
            f"{p}.self_attn.q_a_proj.weight", f"{p}.self_attn.q_a_layernorm.weight",
            f"{p}.self_attn.q_b_proj.weight", f"{p}.self_attn.kv_a_proj_with_mqa.weight",
            f"{p}.self_attn.kv_a_layernorm.weight", f"{p}.self_attn.kv_b_proj.weight",
            f"{p}.self_attn.o_proj.weight",
        ])
        if lidx == 0:
            ref_keys.extend([f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight", f"{p}.mlp.down_proj.weight"])
        else:
            ref_keys.extend([
                f"{p}.mlp.gate.weight", f"{p}.mlp.gate.e_score_correction_bias",
                f"{p}.mlp.shared_experts.gate_proj.weight", f"{p}.mlp.shared_experts.up_proj.weight",
                f"{p}.mlp.shared_experts.down_proj.weight",
            ])
            for e in range(256):
                ep = f"{p}.mlp.experts.{e}"
                for proj in ("up_proj", "gate_proj", "down_proj"):
                    ref_keys.append(f"{ep}.{proj}.weight")
                    if lidx != 78:
                        ref_keys.extend([f"{ep}.{proj}.weight_scale", f"{ep}.{proj}.weight_scale_2"])
    ref_keys.extend([
        f"{TEXT_PREFIX}.layers.78.enorm.weight",
        f"{TEXT_PREFIX}.layers.78.hnorm.weight",
        f"{TEXT_PREFIX}.layers.78.eh_proj.weight",
        f"{TEXT_PREFIX}.layers.78.shared_head.norm.weight",
    ])
    raw = _load_raw_tensors(ref_keys)

    # Check Layer 0 (Dense MXFP8 + Full Indexer + 3D MRoPE)
    h0_ours = x_pf.clone()
    dec_pf.run_single_layer(
        lmap[0], h0_ours,
        positions=pos_pf_3d, seq_positions=seq_pos_pf, slot_mapping=slots_pf,
        block_table=bt_pf, requests=req_pf, state_slots=st_slots_pf, seq_lens=seq_lens_pf,
        kv_cache=pool.mla_kv_cache(0), index_cache=pool.index_cache(0),
        topk_buf=scratch_pf.mla.cur_topk, run_indexer=True, is_cycle1=False,
    )
    p0 = f"{TEXT_PREFIX}.layers.0"
    n0 = _ref_rms_norm(x_pf, raw[f"{p0}.input_layernorm.weight"].to(device))
    a0_ref, _ = _ref_mla_forward(n0, raw, p0, pos_pf_3d)
    h0_mid = x_pf + a0_ref
    n0_2 = _ref_rms_norm(h0_mid, raw[f"{p0}.post_attention_layernorm.weight"].to(device)).float()
    g0 = F.linear(n0_2, raw[f"{p0}.mlp.gate_proj.weight"].to(device).float())
    u0 = F.linear(n0_2, raw[f"{p0}.mlp.up_proj.weight"].to(device).float())
    h0_ref = h0_mid + F.linear(F.silu(g0) * u0, raw[f"{p0}.mlp.down_proj.weight"].to(device).float()).to(torch.bfloat16)
    cos_l0 = F.cosine_similarity(h0_ours.float().flatten(), h0_ref.float().flatten(), dim=0).item()
    assert cos_l0 > 0.996, f"Real Layer-0 (Dense+MLA+3D MRoPE) parity cos={cos_l0}"

    # Check Layer 3 & Layer 10 (Shared 128-slot Global Elastic HBM Pool + Grace-C2C inline-4-bit-CSF MoE)
    h3_ours = h0_ours.clone()
    dec_pf.run_single_layer(
        lmap[3], h3_ours,
        positions=pos_pf_3d, seq_positions=seq_pos_pf, slot_mapping=slots_pf,
        block_table=bt_pf, requests=req_pf, state_slots=st_slots_pf, seq_lens=seq_lens_pf,
        kv_cache=pool.mla_kv_cache(3), index_cache=None,
        topk_buf=scratch_pf.mla.cur_topk, run_indexer=False, is_cycle1=False,
    )
    p3 = f"{TEXT_PREFIX}.layers.3"
    n3 = _ref_rms_norm(h0_ours, raw[f"{p3}.input_layernorm.weight"].to(device))
    a3_ref, _ = _ref_mla_forward(n3, raw, p3, pos_pf_3d)
    h3_mid = h0_ours + a3_ref
    n3_2 = _ref_rms_norm(h3_mid, raw[f"{p3}.post_attention_layernorm.weight"].to(device))
    h3_ref = h3_mid + _ref_moe_layer_forward(n3_2, raw, p3)
    cos_l3 = F.cosine_similarity(h3_ours.float().flatten(), h3_ref.float().flatten(), dim=0).item()
    assert cos_l3 > 0.995, f"Real Layer-3 (Global Elastic Pool inline-4bit-CSF MoE) parity cos={cos_l3}"

    h10_ours = h3_ours.clone()
    dec_pf.run_single_layer(
        lmap[10], h10_ours,
        positions=pos_pf_3d, seq_positions=seq_pos_pf, slot_mapping=slots_pf,
        block_table=bt_pf, requests=req_pf, state_slots=st_slots_pf, seq_lens=seq_lens_pf,
        kv_cache=pool.mla_kv_cache(10), index_cache=pool.index_cache(10),
        topk_buf=scratch_pf.mla.cur_topk, run_indexer=True, is_cycle1=False,
    )
    p10 = f"{TEXT_PREFIX}.layers.10"
    n10 = _ref_rms_norm(h3_ours, raw[f"{p10}.input_layernorm.weight"].to(device))
    a10_ref, _ = _ref_mla_forward(n10, raw, p10, pos_pf_3d)
    h10_mid = h3_ours + a10_ref
    n10_2 = _ref_rms_norm(h10_mid, raw[f"{p10}.post_attention_layernorm.weight"].to(device))
    h10_ref = h10_mid + _ref_moe_layer_forward(n10_2, raw, p10)
    cos_l10 = F.cosine_similarity(h10_ours.float().flatten(), h10_ref.float().flatten(), dim=0).item()
    assert cos_l10 > 0.995, f"Real Layer-10 (Global Elastic Pool inline-4bit-CSF MoE) parity cos={cos_l10}"

    # Verify residual-ridge shadow head calibration over real pre/post-MLA normed hidden states.
    cal = calibrate_glm54_shadow_heads(
        {3: _ref_rms_norm(h0_ours, raw[f"{p3}.post_attention_layernorm.weight"].to(device)),
         10: _ref_rms_norm(h3_ours, raw[f"{p10}.post_attention_layernorm.weight"].to(device))},
        {3: n3_2, 10: n10_2},
        weights.layers,
        ridge_lambda=50.0,
    )
    assert set(cal.keys()) == {3, 10}
    for idx in (3, 10):
        w_eff, b_eff = cal[idx]
        assert w_eff.shape == (256, 6144) and w_eff.dtype == torch.bfloat16
        assert b_eff.shape == (256,) and b_eff.dtype == torch.bfloat16

    # Check Layer 26 Loop Cycle 0 + Cycle 1 (Dual-bank 128-tok SWA + damp gates) on Prefill AND Decode!
    h26_in = h10_ours.clone()
    # Cycle 0
    beta0 = torch.empty((T,), dtype=torch.float32, device=device)
    glm54_loop_damp_gate(h26_in, weights.loop_damp_weights[0], weights.loop_damp_biases[0], beta0)
    h26_c0 = h26_in.clone()
    dec_pf.run_single_layer(
        lmap[26], h26_c0,
        positions=pos_pf_3d, seq_positions=seq_pos_pf, slot_mapping=slots_pf,
        block_table=bt_pf, requests=req_pf, state_slots=st_slots_pf, seq_lens=seq_lens_pf,
        kv_cache=pool.mla_kv_cache(26), index_cache=pool.index_cache(26),
        topk_buf=scratch_pf.mla.loop_topk_bank[0], run_indexer=True, is_cycle1=False,
    )
    glm54_loop_damp_blend(h26_in, h26_c0, beta0)

    # Cycle 1 (dual-bank: Cycle-0 KV + Cycle-1 SWA slab committed to 256-slot ring!)
    beta1 = torch.empty((T,), dtype=torch.float32, device=device)
    glm54_loop_damp_gate(h26_c0, weights.loop_damp_weights[1], weights.loop_damp_biases[1], beta1)
    h26_c1 = h26_c0.clone()
    dec_pf.run_single_layer(
        lmap[26], h26_c1,
        positions=pos_pf_3d, seq_positions=seq_pos_pf, slot_mapping=slots_pf,
        block_table=bt_pf, requests=req_pf, state_slots=st_slots_pf, seq_lens=seq_lens_pf,
        kv_cache=pool.mla_kv_cache(26), index_cache=None, cycle1_ring=pool.cycle1_ring(26),
        cycle1_ring_row_stride=pool.ring_row_tokens,
        topk_buf=scratch_pf.mla.loop_topk_bank[0], run_indexer=False, is_cycle1=True,
    )
    glm54_loop_damp_blend(h26_c0, h26_c1, beta1)

    # Reference Cycle 0 + Cycle 1 on L26
    p26 = f"{TEXT_PREFIX}.layers.26"
    b0_ref = torch.sigmoid(F.linear(F.rms_norm(h26_in.float(), (6144,)), raw["loop_region_gate_1_0.weight"].to(device).float(), raw["loop_region_gate_1_0.bias"].to(device).float()))
    n26_0 = _ref_rms_norm(h26_in, raw[f"{p26}.input_layernorm.weight"].to(device))
    a26_0, kv26_c0 = _ref_mla_forward(n26_0, raw, p26, pos_pf_3d)
    m26_0 = h26_in + a26_0
    r26_0 = m26_0 + _ref_moe_layer_forward(_ref_rms_norm(m26_0, raw[f"{p26}.post_attention_layernorm.weight"].to(device)), raw, p26)
    h26_c0_ref = (h26_in.float() + b0_ref * (r26_0.float() - h26_in.float())).to(torch.bfloat16)

    b1_ref = torch.sigmoid(F.linear(F.rms_norm(h26_c0_ref.float(), (6144,)), raw["loop_region_gate_1_1.weight"].to(device).float(), raw["loop_region_gate_1_1.bias"].to(device).float()))
    n26_1 = _ref_rms_norm(h26_c0_ref, raw[f"{p26}.input_layernorm.weight"].to(device))
    empty_c1 = (torch.empty((0, 512), device=device), torch.empty((0, 64), device=device))
    a26_1, kv26_c1 = _ref_mla_forward(n26_1, raw, p26, pos_pf_3d, c0_kv_hist=kv26_c0, c1_kv_hist=empty_c1)
    m26_1 = h26_c0_ref + a26_1
    r26_1 = m26_1 + _ref_moe_layer_forward(_ref_rms_norm(m26_1, raw[f"{p26}.post_attention_layernorm.weight"].to(device)), raw, p26)
    h26_c1_ref = (h26_c0_ref.float() + b1_ref * (r26_1.float() - h26_c0_ref.float())).to(torch.bfloat16)

    cos_l26_c0 = F.cosine_similarity(h26_c0.float().flatten(), h26_c0_ref.float().flatten(), dim=0).item()
    cos_l26_c1 = F.cosine_similarity(h26_c1.float().flatten(), h26_c1_ref.float().flatten(), dim=0).item()
    assert cos_l26_c0 > 0.995, f"Real Layer-26 Cycle-0 parity cos={cos_l26_c0}"
    assert cos_l26_c1 > 0.993, f"Real Layer-26 Cycle-1 Dual-Bank SWA parity cos={cos_l26_c1}"

    # Incremental decode step (M=1 at pos=16) with live 8-SM global elastic mover + pre-MLA shadow lookahead!
    scratch_d1 = Glm54DecoderScratch.allocate(
        1, 2048, weights.config, device, batch_size=1, is_prefill=False,
        moe_quant_format=parallax.moe_quant_format,
    )
    dec_d1 = PreparedGlm54Decoder(
        weights,
        scratch_d1,
        kernel_cache=KERNEL_CACHE,
        is_prefill=False,
        queue_header=mover.queue_header,
        shared_stream=shared_stream,
        compute_sms=compute_sms,
    )
    assert set(dec_d1._shadow_heads.keys()) == {3, 10}
    x_d1 = (torch.randn((1, 6144), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    pos_d1 = torch.tensor([[14], [14], [14]], dtype=torch.int64, device=device)
    seq_pos_d1 = torch.tensor([T], dtype=torch.int64, device=device)
    slot_d1 = torch.tensor([T], dtype=torch.int32, device=device)
    req_d1 = torch.zeros((1,), dtype=torch.int32, device=device)
    st_d1 = torch.zeros((1,), dtype=torch.int32, device=device)
    lens_d1 = torch.tensor([T + 1], dtype=torch.int32, device=device)

    h_d1_c0 = x_d1.clone()
    dec_d1.run_single_layer(
        lmap[26], h_d1_c0,
        positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
        block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
        kv_cache=pool.mla_kv_cache(26), index_cache=pool.index_cache(26),
        topk_buf=scratch_d1.mla.loop_topk_bank[0], run_indexer=True, is_cycle1=False,
    )
    h_d1_c1 = h_d1_c0.clone()
    dec_d1.run_single_layer(
        lmap[26], h_d1_c1,
        positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
        block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
        kv_cache=pool.mla_kv_cache(26), index_cache=None, cycle1_ring=pool.cycle1_ring(26),
        cycle1_ring_row_stride=pool.ring_row_tokens,
        topk_buf=scratch_d1.mla.loop_topk_bank[0], run_indexer=False, is_cycle1=True,
    )
    a26_d0, kv26_c0_all = _ref_mla_forward(_ref_rms_norm(x_d1, raw[f"{p26}.input_layernorm.weight"].to(device)), raw, p26, pos_d1, c0_kv_hist=kv26_c0)
    m_d0 = x_d1 + a26_d0
    h_d1_c0_ref = m_d0 + _ref_moe_layer_forward(_ref_rms_norm(m_d0, raw[f"{p26}.post_attention_layernorm.weight"].to(device)), raw, p26)
    a26_d1, _ = _ref_mla_forward(_ref_rms_norm(h_d1_c0_ref, raw[f"{p26}.input_layernorm.weight"].to(device)), raw, p26, pos_d1, c0_kv_hist=kv26_c0_all, c1_kv_hist=kv26_c1)
    m_d1 = h_d1_c0_ref + a26_d1
    h_d1_c1_ref = m_d1 + _ref_moe_layer_forward(_ref_rms_norm(m_d1, raw[f"{p26}.post_attention_layernorm.weight"].to(device)), raw, p26)
    cos_d1_c1 = F.cosine_similarity(h_d1_c1.float().flatten(), h_d1_c1_ref.float().flatten(), dim=0).item()
    assert cos_d1_c1 > 0.992, f"Real Layer-26 Decode M=1 Dual-Bank SWA ring continuity cos={cos_d1_c1}"

    # --- 2. Real MTP Layer 78 parity (BF16 -> NVFP4 inline 4-bit CSF) ---
    mtp_scratch = Glm54MtpScratch.allocate(
        4, 2048, weights.config, device, batch_size=1, is_prefill=False,
        moe_quant_format=parallax.moe_quant_format,
    )
    mtp = PreparedGlm54Mtp(weights, mtp_scratch, kernel_cache=KERNEL_CACHE, is_prefill=False, shared_stream=shared_stream)
    toks_m = torch.tensor([100, 200, 300, 400], dtype=torch.int64, device=device)
    prev_h_m = (torch.randn((4, 6144), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    pos_m = torch.arange(4, dtype=torch.int64, device=device).view(1, 4).expand(3, 4).contiguous()
    seq_pos_m = torch.arange(4, dtype=torch.int64, device=device)
    slots_m = torch.arange(4, dtype=torch.int32, device=device)
    req_m = torch.zeros((4,), dtype=torch.int32, device=device)
    st_m = torch.zeros((4,), dtype=torch.int32, device=device)
    lens_m = torch.tensor([4], dtype=torch.int32, device=device)

    _, mtp_hn_ours = mtp.forward(
        toks_m, prev_h_m, pool,
        positions=pos_m, seq_positions=seq_pos_m, slot_mapping=slots_m,
        block_table=bt_pf, requests=req_m, state_slots=st_m, seq_lens=lens_m,
    )
    p78 = f"{TEXT_PREFIX}.layers.78"
    emb_ref = raw[f"{TEXT_PREFIX}.embed_tokens.weight"][toks_m.cpu()].to(device)
    en_ref = _ref_rms_norm(emb_ref, raw[f"{p78}.enorm.weight"].to(device))
    hn_ref = _ref_rms_norm(prev_h_m, raw[f"{p78}.hnorm.weight"].to(device))
    eh_ref = F.linear(torch.cat((en_ref, hn_ref), dim=-1).float(), raw[f"{p78}.eh_proj.weight"].to(device).float()).to(torch.bfloat16)
    a78_ref, _ = _ref_mla_forward(_ref_rms_norm(eh_ref, raw[f"{p78}.input_layernorm.weight"].to(device)), raw, p78, pos_m)
    m78_ref = eh_ref + a78_ref
    o78_ref = m78_ref + _ref_moe_layer_forward(_ref_rms_norm(m78_ref, raw[f"{p78}.post_attention_layernorm.weight"].to(device)), raw, p78, is_bf16_experts=True)
    mtp_hn_ref = _ref_rms_norm(o78_ref, raw[f"{p78}.shared_head.norm.weight"].to(device))
    cos_mtp = F.cosine_similarity(mtp_hn_ours.float().flatten(), mtp_hn_ref.float().flatten(), dim=0).item()
    norm_ratio_mtp = mtp_hn_ours.float().norm().item() / max(mtp_hn_ref.float().norm().item(), 1e-6)
    # Online BF16 -> NVFP4 W4A4 quantization of 256 routed experts vs unquantized BF16 reference.
    assert cos_mtp > 0.978, f"Real MTP Layer-78 (NVFP4 inline-CSF) parity cos={cos_mtp}"
    assert 0.96 < norm_ratio_mtp < 1.04, f"Real MTP Layer-78 norm ratio drift={norm_ratio_mtp}"

    # --- 2b. Live 8-SM persistent mover: urgent shadow lookahead + Dekker-RCU elastic watermark shrink/expand ---
    # Warm up compute kernels on a non-default stream before starting the persistent worker so no
    # lazy JIT compilation or legacy stream-0 synchronization runs while the worker is active.
    import time

    compute_stream = torch.cuda.Stream(device=device)
    h_live = torch.empty_like(x_d1)
    with torch.cuda.stream(compute_stream):
        h_live.copy_(x_d1)
        dec_d1.run_single_layer(
            lmap[3], h_live,
            positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
            block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
            kv_cache=pool.mla_kv_cache(3), index_cache=None,
            topk_buf=scratch_d1.mla.cur_topk, run_indexer=False, is_cycle1=False,
        )
        dec_d1.run_single_layer(
            lmap[10], h_live,
            positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
            block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
            kv_cache=pool.mla_kv_cache(10), index_cache=pool.index_cache(10),
            topk_buf=scratch_d1.mla.cur_topk, run_indexer=True, is_cycle1=False,
        )
    compute_stream.synchronize()
    mover.reset_runtime_state()

    worker_stream = torch.cuda.Stream(device=device)
    mover.reset_stop_flag()
    mover.launch_worker(stream_handle=int(worker_stream.cuda_stream))
    try:
        # Run L3 + L10 decode on compute_stream with shadow lookahead and live mover active.
        with torch.cuda.stream(compute_stream):
            for _ in range(4):
                h_live.copy_(x_d1)
                dec_d1.run_single_layer(
                    lmap[3], h_live,
                    positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
                    block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
                    kv_cache=pool.mla_kv_cache(3), index_cache=None,
                    topk_buf=scratch_d1.mla.cur_topk, run_indexer=False, is_cycle1=False,
                )
                dec_d1.run_single_layer(
                    lmap[10], h_live,
                    positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
                    block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
                    kv_cache=pool.mla_kv_cache(10), index_cache=pool.index_cache(10),
                    topk_buf=scratch_d1.mla.cur_topk, run_indexer=True, is_cycle1=False,
                )
        compute_stream.synchronize()
        deadline = time.monotonic() + 2.0
        metrics_live = mover.read_metrics()
        while metrics_live.swaps_completed == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
            metrics_live = mover.read_metrics()
        assert metrics_live.swaps_completed > 0, f"Expected live global-elastic/shadow swaps > 0, got {metrics_live}"
    finally:
        mover.signal_stop()
        worker_stream.synchronize()
        mover.reset_runtime_state()

    # --- 3. Zero-allocation CUDA Graph Capture & Replay Parity (M=1 global-elastic+shadow+loop and M=4 MTP-78) ---
    g_in = x_d1.clone()
    g_buf = torch.empty_like(g_in)

    def _run_graph_body():
        g_buf.copy_(g_in)
        dec_d1.run_single_layer(
            lmap[3], g_buf,
            positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
            block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
            kv_cache=pool.mla_kv_cache(3), index_cache=None,
            topk_buf=scratch_d1.mla.cur_topk, run_indexer=False, is_cycle1=False,
        )
        dec_d1.run_single_layer(
            lmap[10], g_buf,
            positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
            block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
            kv_cache=pool.mla_kv_cache(10), index_cache=pool.index_cache(10),
            topk_buf=scratch_d1.mla.cur_topk, run_indexer=True, is_cycle1=False,
        )
        dec_d1.run_single_layer(
            lmap[26], g_buf,
            positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
            block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
            kv_cache=pool.mla_kv_cache(26), index_cache=pool.index_cache(26),
            topk_buf=scratch_d1.mla.loop_topk_bank[0], run_indexer=True, is_cycle1=False,
        )
        dec_d1.run_single_layer(
            lmap[26], g_buf,
            positions=pos_d1, seq_positions=seq_pos_d1, slot_mapping=slot_d1,
            block_table=bt_pf, requests=req_d1, state_slots=st_d1, seq_lens=lens_d1,
            kv_cache=pool.mla_kv_cache(26), index_cache=None, cycle1_ring=pool.cycle1_ring(26),
            cycle1_ring_row_stride=pool.ring_row_tokens,
            topk_buf=scratch_d1.mla.loop_topk_bank[0], run_indexer=False, is_cycle1=True,
        )

    cap_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(cap_stream):
        _run_graph_body()
    torch.cuda.synchronize(device)
    eager_ref = g_buf.clone()

    torch.cuda.reset_peak_memory_stats(device)
    mem_before = torch.cuda.memory_allocated(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        _run_graph_body()
    mem_after = torch.cuda.memory_allocated(device)
    assert mem_after == mem_before, f"CUDA graph capture allocated {mem_after - mem_before} bytes dynamically!"

    g_buf.zero_()
    graph.replay()
    torch.cuda.synchronize(device)
    cos_graph = F.cosine_similarity(g_buf.float().flatten(), eager_ref.float().flatten(), dim=0).item()
    assert cos_graph > 0.9998, f"CUDA graph replay mismatch cos={cos_graph}"

    # Also capture M=4 MTP Layer-78 graph with 0 dynamic allocations!
    mtp_out_buf = torch.empty((4, 6144), dtype=torch.bfloat16, device=device)

    def _run_mtp_body():
        mtp.forward(
            toks_m, prev_h_m, pool,
            positions=pos_m, seq_positions=seq_pos_m, slot_mapping=slots_m,
            block_table=bt_pf, requests=req_m, state_slots=st_m, seq_lens=lens_m,
            out_head_normed=mtp_out_buf,
        )

    with torch.cuda.stream(cap_stream):
        _run_mtp_body()
    torch.cuda.synchronize(device)
    mtp_eager = mtp_out_buf.clone()
    mem_m0 = torch.cuda.memory_allocated(device)
    g_mtp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mtp, stream=cap_stream):
        _run_mtp_body()
    mem_m1 = torch.cuda.memory_allocated(device)
    assert mem_m1 == mem_m0, f"MTP CUDA graph capture allocated {mem_m1 - mem_m0} bytes dynamically!"
    mtp_out_buf.zero_()
    g_mtp.replay()
    torch.cuda.synchronize(device)
    assert F.cosine_similarity(mtp_out_buf.float().flatten(), mtp_eager.float().flatten(), dim=0).item() > 0.9998
    mover.close()


def test_glm54_fwht128_prefill_indexer_and_mxfp8_tactics_cuda():
    """Verify in-register FWHT-128, virtual-batch M=4096 prefill indexer, and MXFP8 runner parity."""
    _require_sm103_and_checkpoint()
    from hyperflare_recipes.recipes.glm54_gb300.sm103_ops import (
        compute_mrope_axes,
        glm54_indexer_k_norm_mrope_hadamard_fp8_write,
        glm54_indexer_q_mrope_hadamard_fp8_quant,
        make_hadamard_matrix_128,
    )
    from hyperflare_recipes.recipes.glm54_gb300.linear import Mxfp8Weight, _CUTLASS_TACTIC_CACHE, run_linear_into, swizzled_mxfp8_scale_bytes
    from hyperflare_recipes.recipes.glm54_gb300.mla import Glm54MlaScratch, PreparedGlm54MlaEngine

    device = torch.device("cuda:0")
    cfg = Glm54Config.load(CHECKPOINT_DIR)
    torch.manual_seed(5402)

    # 1. Exact Sylvester H_128 parity for fused FWHT-128 Q and K indexer kernels
    m_small = 16
    h128 = make_hadamard_matrix_128(device)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
    axes = torch.tensor(compute_mrope_axes(cfg.mrope_section), dtype=torch.int32, device=device)
    pos_3d = torch.arange(m_small, dtype=torch.int64, device=device).view(1, m_small).expand(3, m_small).contiguous()

    wk_in = torch.randn((m_small, 128), dtype=torch.bfloat16, device=device) * 0.5
    kn_w = torch.randn((128,), dtype=torch.float32, device=device) * 0.2 + 1.0
    kn_b = torch.randn((128,), dtype=torch.float32, device=device) * 0.1
    index_cache = torch.zeros((2, PAGE_TOKENS * 132), dtype=torch.uint8, device=device)
    slots = torch.arange(m_small, dtype=torch.int32, device=device)
    glm54_indexer_k_norm_mrope_hadamard_fp8_write(
        wk_in, kn_w, kn_b, None, pos_3d, inv_freq, axes, slots, index_cache, page_size=PAGE_TOKENS, ln_eps=1e-6
    )

    k_ln = F.layer_norm(wk_in.float(), (128,), kn_w, kn_b, eps=1e-6)
    cos, sin = _ref_mrope_cos_sin(pos_3d)
    k_rot = _ref_interleave_rope(k_ln[:, :64], cos, sin)
    k_had_ref = torch.matmul(torch.cat((k_rot, k_ln[:, 64:]), dim=-1), h128)
    k_fp8 = index_cache[0, : PAGE_TOKENS * 128].view(PAGE_TOKENS, 128)[:m_small].view(torch.float8_e4m3fn).float()
    k_scale = index_cache[0, PAGE_TOKENS * 128 :].view(torch.float32)[:m_small].unsqueeze(-1)
    k_deq = k_fp8 * k_scale
    assert F.cosine_similarity(k_deq.flatten(), k_had_ref.flatten(), dim=0).item() > 0.999

    wq_in = torch.randn((m_small, 32, 128), dtype=torch.bfloat16, device=device) * 0.5
    raw_w = torch.randn((m_small, 32), dtype=torch.bfloat16, device=device) * 0.2
    q_fp8_out = torch.empty((m_small, 32, 128), dtype=torch.float8_e4m3fn, device=device)
    w_folded = torch.empty((m_small, 32), dtype=torch.float32, device=device)
    glm54_indexer_q_mrope_hadamard_fp8_quant(
        wq_in, raw_w, None, pos_3d, inv_freq, axes, q_fp8_out, w_folded
    )
    q_rot = _ref_interleave_rope(wq_in[:, :, :64].float(), cos, sin)
    q_had_ref = torch.matmul(torch.cat((q_rot, wq_in[:, :, 64:].float()), dim=-1), h128)
    q_max = q_had_ref.abs().amax(dim=-1).clamp_min(1e-4)
    q_deq = q_fp8_out.float() * (q_max / 448.0).unsqueeze(-1)
    assert F.cosine_similarity(q_deq.flatten(), q_had_ref.flatten(), dim=0).item() > 0.999

    # 2. Virtual-batch M=4096 prefill index scorer parity vs exact dense reference + zero-alloc graph
    m_pf = 4096
    n_pages = m_pf // PAGE_TOKENS
    idx_cache_pf = torch.zeros((n_pages, PAGE_TOKENS * 132), dtype=torch.uint8, device=device)
    wk_pf = torch.randn((m_pf, 128), dtype=torch.bfloat16, device=device) * 0.5
    pos_pf = torch.arange(m_pf, dtype=torch.int64, device=device)
    slots_pf = torch.arange(m_pf, dtype=torch.int32, device=device)
    glm54_indexer_k_norm_mrope_hadamard_fp8_write(
        wk_pf, kn_w, kn_b, None, pos_pf, inv_freq, axes, slots_pf, idx_cache_pf, page_size=PAGE_TOKENS, ln_eps=1e-6
    )
    mla_scratch = Glm54MlaScratch.allocate(m_pf, m_pf, cfg, device, batch_size=1, is_prefill=True)
    mla_eng = PreparedGlm54MlaEngine(
        cfg, m_pf, device, inv_freq=inv_freq, mrope_axes=axes, hadamard_128=h128, is_prefill=True, prefill_scratch=mla_scratch
    )
    assert mla_eng._prefill_scorer is not None
    wq_pf = torch.randn((m_pf, 32, 128), dtype=torch.bfloat16, device=device) * 0.5
    rw_pf = torch.randn((m_pf, 32), dtype=torch.bfloat16, device=device) * 0.2
    glm54_indexer_q_mrope_hadamard_fp8_quant(
        wq_pf, rw_pf, None, pos_pf, inv_freq, axes, mla_scratch.idx_q_fp8, mla_scratch.idx_w_folded
    )
    bt_pf = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)
    seq_lens_pf = torch.tensor([m_pf], dtype=torch.int32, device=device)
    mla_eng._score_and_select_topk(
        mla_scratch,
        index_cache=idx_cache_pf,
        block_table=bt_pf,
        seq_lens=seq_lens_pf,
        seq_positions=slots_pf,
        topk_out=mla_scratch.cur_topk,
        compute_idx_schedule=True,
    )
    torch.cuda.synchronize(device)
    # Check causal recall against exact FP32 dot product on representative late rows (> 2048)
    k_all_fp8 = idx_cache_pf[:, : PAGE_TOKENS * 128].contiguous().view(m_pf, 128).view(torch.float8_e4m3fn).float()
    k_all_sc = idx_cache_pf[:, PAGE_TOKENS * 128 :].contiguous().view(torch.float32).reshape(m_pf)
    k_all = k_all_fp8 * k_all_sc.unsqueeze(-1)
    for row in (2100, 3072, 4095):
        q_row = mla_scratch.idx_q_fp8[row].float()  # [32, 128]
        w_row = mla_scratch.idx_w_folded[row].float()  # [32]
        dots = F.relu(torch.matmul(q_row, k_all[: row + 1].T))  # [32, row+1]
        ref_scores = torch.matmul(w_row, dots)
        ref_top = set(torch.topk(ref_scores, cfg.index_topk).indices.tolist())
        got_top = set(mla_scratch.cur_topk[row].tolist())
        overlap = len(ref_top & got_top) / cfg.index_topk
        assert overlap > 0.995, f"Prefill index scorer row={row} top-2048 overlap={overlap:.4f}"

    # 3. MXFP8 linear runner parity across M <= 64 (CuteDSL) and M >= 256 (cached CUTLASS tactic)
    w_bf16 = (torch.randn((6144, 6144), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    w_mx = Mxfp8Weight.from_bf16(w_bf16)
    ws = torch.empty((32 << 20,), dtype=torch.uint8, device=device)
    for m_lin in (8, 64, 512, 4096):
        x_lin = (torch.randn((m_lin, 6144), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        out_mx = torch.empty((m_lin, 6144), dtype=torch.bfloat16, device=device)
        act_q = torch.empty((m_lin * 6144,), dtype=torch.uint8, device=device)
        act_sf = torch.empty((swizzled_mxfp8_scale_bytes(m_lin, 6144),), dtype=torch.uint8, device=device)
        out_pad = torch.empty((m_lin * 6144,), dtype=torch.bfloat16, device=device)
        run_linear_into(x_lin, w_mx, out_mx, act_q=act_q, act_sf=act_sf, out_pad_buf=out_pad, workspace=ws)
        ref_lin = F.linear(x_lin.float(), w_bf16.float())
        cos_lin = F.cosine_similarity(out_mx.float().flatten(), ref_lin.flatten(), dim=0).item()
        assert cos_lin > 0.997, f"MXFP8 linear M={m_lin} parity cos={cos_lin}"
    assert (0, 4096, 6144, 6144) in _CUTLASS_TACTIC_CACHE


def test_glm54_padded_positions_moe_masking_invariance_cuda():
    """Verify padded rows (seq_positions == -1) do not affect live MoE outputs or predictor route counts."""
    _require_sm103_and_checkpoint()
    device = torch.device("cuda:0")
    torch.manual_seed(5403)

    parallax = Glm54ParallaxConfig(
        total_hbm_expert_slots=128,
        global_pool=True,
        shadow_lookahead=True,
        shadow_admit=True,
        shadow_max_prefetch=2,
        mxfp8_dense=True,
        prefill_stager_rows=0,
        host_embed_tokens=False,
    )
    weights = load_glm54_weights(
        CHECKPOINT_DIR,
        device,
        parallax=parallax,
        load_mtp=False,
        load_dflash=False,
        load_vision=False,
        layer_indices=(10,),
    )
    mover, compute_sms = build_expert_mover_runtime(weights, storage=weights.standalone_storage, kernel_cache=KERNEL_CACHE, device=device)
    assert mover is not None
    pool = ContinuationPool.for_model(weights.config, slots=2, pages=32, device=device, mtp=False, pin_index=True)
    shared_stream = torch.cuda.Stream(device=device, priority=-1)
    layer10 = weights.layers[0]

    scratch_8 = Glm54DecoderScratch.allocate(8, 2048, weights.config, device, batch_size=1, is_prefill=False, allocate_cold=False)
    dec_8 = PreparedGlm54Decoder(
        weights, scratch_8, kernel_cache=KERNEL_CACHE, is_prefill=False,
        queue_header=mover.queue_header, shared_stream=shared_stream, compute_sms=compute_sms,
    )
    x_live = (torch.randn((4, 6144), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    x_pad_a = torch.cat((x_live, torch.zeros((4, 6144), dtype=torch.bfloat16, device=device)), dim=0)
    x_pad_b = torch.cat((x_live, torch.randn((4, 6144), dtype=torch.bfloat16, device=device) * 4.0), dim=0)
    bt = torch.arange(32, dtype=torch.int32, device=device).unsqueeze(0)
    req = torch.zeros((8,), dtype=torch.int32, device=device)
    st = torch.zeros((8,), dtype=torch.int32, device=device)
    lens = torch.tensor([4], dtype=torch.int32, device=device)
    seq_pos = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32, device=device)
    pos_1d = torch.tensor([0, 1, 2, 3, 0, 0, 0, 0], dtype=torch.int64, device=device)
    slots = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32, device=device)

    compute_stream = torch.cuda.Stream(device=device)
    worker_stream = torch.cuda.Stream(device=device)
    h_a = x_pad_a.clone()
    h_b = x_pad_b.clone()
    with torch.cuda.stream(compute_stream):
        dec_8.run_single_layer(
            layer10, h_a, positions=pos_1d, seq_positions=seq_pos, slot_mapping=slots,
            block_table=bt, requests=req, state_slots=st, seq_lens=lens,
            kv_cache=pool.mla_kv_cache(10), index_cache=pool.index_cache(10),
            topk_buf=scratch_8.mla.cur_topk, run_indexer=True, is_cycle1=False,
        )
    compute_stream.synchronize()
    mover.reset_runtime_state()
    mover.reset_stop_flag()
    mover.launch_worker(stream_handle=int(worker_stream.cuda_stream))
    try:
        with torch.cuda.stream(compute_stream):
            h_a.copy_(x_pad_a)
            dec_8.run_single_layer(
                layer10, h_a, positions=pos_1d, seq_positions=seq_pos, slot_mapping=slots,
                block_table=bt, requests=req, state_slots=st, seq_lens=lens,
                kv_cache=pool.mla_kv_cache(10), index_cache=pool.index_cache(10),
                topk_buf=scratch_8.mla.cur_topk, run_indexer=True, is_cycle1=False,
            )
            h_b.copy_(x_pad_b)
            dec_8.run_single_layer(
                layer10, h_b, positions=pos_1d, seq_positions=seq_pos, slot_mapping=slots,
                block_table=bt, requests=req, state_slots=st, seq_lens=lens,
                kv_cache=pool.mla_kv_cache(10), index_cache=pool.index_cache(10),
                topk_buf=scratch_8.mla.cur_topk, run_indexer=True, is_cycle1=False,
            )
        compute_stream.synchronize()
        import time
        deadline = time.monotonic() + 2.0
        metrics = mover.read_metrics()
        while (metrics.predict_hits + metrics.predict_misses) < 64 and time.monotonic() < deadline:
            time.sleep(0.005)
            metrics = mover.read_metrics()
        # Exactly 2 runs * 4 live tokens * 8 experts = 64 routes (padded rows masked out)
        assert metrics.predict_hits + metrics.predict_misses == 64, f"Padded rows polluted predictor: {metrics}"
        cos_live = F.cosine_similarity(h_a[:4].float().flatten(), h_b[:4].float().flatten(), dim=0).item()
        assert cos_live > 0.9999, f"Padded rows perturbed live outputs: cos={cos_live}"
    finally:
        mover.signal_stop()
        worker_stream.synchronize()
        mover.close()


def test_glm54_dflash2_mxfp8_parity_aliasing_and_graph_cuda():
    """Verify real Inferact/GLM-5.4-DFlash2 SM103 MXFP8 parity, scratch aliasing, and zero-alloc graph capture."""
    _require_sm103_and_checkpoint()
    from hyperflare_recipes.recipes.glm54_gb300.dflash import (
        Glm54DFlash2Scratch,
        Glm54DFlash2Weights,
        PreparedGlm54DFlash2Context,
        PreparedGlm54DFlash2Draft,
    )
    from hyperflare_recipes.recipes.glm54_gb300.mla import Glm54MlaScratch

    configured_draft = os.environ.get("GLM54_DFLASH2_SNAPSHOT")
    draft_snapshot = Path(configured_draft).expanduser() if configured_draft else None
    if draft_snapshot is None or not (draft_snapshot / "config.json").is_file():
        pytest.skip("GLM54_DFLASH2_SNAPSHOT must point to a local GLM-5.4-DFlash2 checkpoint")

    device = torch.device("cuda:0")
    torch.manual_seed(5404)
    cfg = Glm54Config.load(CHECKPOINT_DIR)

    # Load embedding + lm_head (no decoder layers needed for isolated DFlash2 parity)
    model_w = load_glm54_weights(
        CHECKPOINT_DIR,
        device,
        parallax=Glm54ParallaxConfig(total_hbm_expert_slots=128, mxfp8_dense=True, host_embed_tokens=False),
        load_mtp=False,
        load_dflash=False,
        load_vision=False,
        layer_indices=(),
    )
    df_bf16 = Glm54DFlash2Weights.load(draft_snapshot, cfg, device, use_mxfp8=False)
    df_mx = Glm54DFlash2Weights.load(draft_snapshot, cfg, device, use_mxfp8=True)

    pool_bf = ContinuationPool.for_model(cfg, slots=5, pages=64, device=device, mtp=False, dflash_config=df_bf16.config, pin_index=True)
    pool_mx = ContinuationPool.for_model(cfg, slots=5, pages=64, device=device, mtp=False, dflash_config=df_mx.config, pin_index=True)

    mla_sc = Glm54MlaScratch.allocate(4096, 8192, cfg, device, batch_size=1, is_prefill=True)
    sc_bf = Glm54DFlash2Scratch.allocate(df_bf16.config, max_batch=4, max_ctx_tokens=2048, device=device, workspace=mla_sc.gemm_workspace)
    sc_mx = Glm54DFlash2Scratch.allocate(
        df_mx.config,
        max_batch=4,
        max_ctx_tokens=2048,
        device=device,
        workspace=mla_sc.gemm_workspace,
        shared_act_q=mla_sc.mxfp8_act_q,
        post_decoder_slab=mla_sc.q_abs,
        aux_backing=mla_sc.loop_topk_backing,
    )
    # Verify zero-copy aliasing onto MLA slabs
    assert sc_mx.aux_hidden.data_ptr() == mla_sc.loop_topk_backing.data_ptr()
    assert sc_mx.ctx_proj.data_ptr() == mla_sc.q_abs.data_ptr()
    assert sc_mx.draft_logits.untyped_storage().data_ptr() == mla_sc.q_abs.untyped_storage().data_ptr()

    ctx_bf = PreparedGlm54DFlash2Context(df_bf16, pool_bf, sc_bf)
    ctx_mx = PreparedGlm54DFlash2Context(df_mx, pool_mx, sc_mx)

    ctx_len = 32
    aux = (torch.randn((ctx_len, 5 * cfg.hidden_size), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    rope_pos = torch.arange(ctx_len, dtype=torch.int64, device=device)
    slots = torch.arange(ctx_len, dtype=torch.int64, device=device)
    ctx_bf.absorb_rows(aux, rope_pos, slots)
    ctx_mx.absorb_rows(aux, rope_pos, slots)

    draft_bf = PreparedGlm54DFlash2Draft(model_w, df_bf16, pool_bf, sc_bf, batch=1, width=8)
    draft_mx = PreparedGlm54DFlash2Draft(model_w, df_mx, pool_mx, sc_mx, batch=1, width=8)

    active = torch.tensor([True], dtype=torch.bool, device=device)
    before = torch.tensor([ctx_len], dtype=torch.int64, device=device)
    rot_off = torch.tensor([0], dtype=torch.int64, device=device)
    pending = torch.tensor([1234], dtype=torch.int64, device=device)
    st_rows = torch.tensor([0], dtype=torch.int32, device=device)

    u_bf, ids_bf, feat_bf = draft_bf.forward(active=active, before=before, rotary_offset=rot_off, pending=pending, state_rows=st_rows)
    u_mx, ids_mx, feat_mx = draft_mx.forward(active=active, before=before, rotary_offset=rot_off, pending=pending, state_rows=st_rows)
    torch.cuda.synchronize(device)

    cos_feat = F.cosine_similarity(feat_mx.float().flatten(), feat_bf.float().flatten(), dim=0).item()
    assert cos_feat > 0.98, f"DFlash2 MXFP8 vs BF16 selector feature parity cos={cos_feat}"
    cos_unary = F.cosine_similarity(u_mx.float().flatten(), u_bf.float().flatten(), dim=0).item()
    assert cos_unary > 0.99, f"DFlash2 MXFP8 vs BF16 shortlist unary parity cos={cos_unary}"
    top1_in_top16 = float((ids_mx[:, :, :1] == ids_bf).any(dim=-1).float().mean().item())
    assert top1_in_top16 >= 0.85, f"DFlash2 MXFP8 top-1 draft missing from BF16 top-16 shortlist: {top1_in_top16}"

    # Zero-allocation CUDA graph capture & replay for B=4, W=8
    draft_b4 = PreparedGlm54DFlash2Draft(model_w, df_mx, pool_mx, sc_mx, batch=4, width=8)
    act4 = torch.tensor([True, True, True, False], dtype=torch.bool, device=device)
    bef4 = torch.tensor([ctx_len, ctx_len, ctx_len, 0], dtype=torch.int64, device=device)
    rot4 = torch.zeros((4,), dtype=torch.int64, device=device)
    pend4 = torch.tensor([1234, 5678, 9101, 0], dtype=torch.int64, device=device)
    st4 = torch.tensor([0, 0, 0, 1], dtype=torch.int32, device=device)
    cap_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(cap_stream):
        u_e, _, f_e = draft_b4.forward(active=act4, before=bef4, rotary_offset=rot4, pending=pend4, state_rows=st4)
    cap_stream.synchronize()
    u_ref = u_e.clone()
    f_ref = f_e.clone()

    mem0 = torch.cuda.memory_allocated(device)
    g_df = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_df, stream=cap_stream):
        u_g, _, f_g = draft_b4.forward(active=act4, before=bef4, rotary_offset=rot4, pending=pend4, state_rows=st4)
    mem1 = torch.cuda.memory_allocated(device)
    assert mem1 == mem0, f"DFlash2 B=4x8 graph capture allocated {mem1 - mem0} bytes dynamically!"
    u_g.zero_()
    f_g.zero_()
    g_df.replay()
    torch.cuda.synchronize(device)
    assert F.cosine_similarity(f_g[:3].float().flatten(), f_ref[:3].float().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(u_g[:3].float().flatten(), u_ref[:3].float().flatten(), dim=0).item() > 0.9999


def test_glm54_streaming_3way_prefill_parity_and_live_mover():
    """Verify 3-way balanced streaming 2-buffer TMA prefill matches direct Grace-C2C and full-HBM parity.

    Exercises real GLM-5.4 dynamic global-pool layers (L3, L4) at M=1024 with padded trailing tokens
    (positions < 0) across both eager fallback and live 8-SM persistent TMA mover execution, and
    verifies zero-copy aliasing of prefill idx_logits and streaming cold_out onto MLA slab_a.
    """
    import time

    from hyperflare_recipes.components.sm103_cutedsl_moe import CuteDslPrefillStager

    _require_sm103_and_checkpoint()
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    m = 1024
    live_m = 960

    # Load real L0 (dense), L3, L4 (dynamic global-pool) and L26 (full-HBM loop) from checkpoint.
    parallax = Glm54ParallaxConfig(
        total_hbm_expert_slots=448,
        global_pool=True,
        shadow_lookahead=False,
        prefill_stager_rows=86,
        pin_loop_layers=True,
    )
    weights = load_glm54_weights(
        CHECKPOINT_DIR,
        device,
        parallax=parallax,
        layer_indices=(0, 3, 4, 26),
        load_mtp=False,
        load_dflash=False,
        load_vision=False,
    )
    cfg = weights.config
    mover, compute_sms = build_expert_mover_runtime(
        weights, storage=weights.standalone_storage, kernel_cache=KERNEL_CACHE, device=device
    )
    assert mover is not None and compute_sms is not None

    dyn_layers = [l.experts for l in weights.layers if l.experts is not None and not l.experts.is_full_hbm]
    assert len(dyn_layers) == 2
    max_csf_row = max(l.csf_row_bytes for l in dyn_layers)
    stager = CuteDslPrefillStager(
        quant_format="nvfp4_static",
        num_host_experts=cfg.n_routed_experts,
        max_staged_rows=86,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.moe_intermediate_size,
        max_csf_row_bytes=max_csf_row,
        kernel_cache=KERNEL_CACHE,
        device=device,
        num_buffers=2,
    )

    pool = ContinuationPool.for_model(cfg, slots=2, pages=32, device=device, mtp=False, pin_index=False)
    scratch = Glm54DecoderScratch.allocate(
        num_tokens=m,
        max_seq_len=2048,
        config=cfg,
        device=device,
        batch_size=1,
        is_prefill=True,
        idx_logits=None,
        allocate_cold=False,
    )
    # Verify prefill idx_logits aliases MLA slab_a (q_abs) with zero extra VRAM.
    assert scratch.mla.idx_logits_backing.data_ptr() == scratch.mla.q_abs.data_ptr()

    dec_direct = PreparedGlm54Decoder(
        weights,
        scratch,
        kernel_cache=KERNEL_CACHE,
        is_prefill=True,
        queue_header=mover.queue_header,
        prefill_stager=None,
        compute_sms=compute_sms,
    )
    dec_stream = PreparedGlm54Decoder(
        weights,
        scratch,
        kernel_cache=KERNEL_CACHE,
        is_prefill=True,
        queue_header=mover.queue_header,
        prefill_stager=stager,
        compute_sms=compute_sms,
    )
    assert dec_stream._use_streaming_stage is True
    assert dec_stream._cold_out_alias is not None
    assert dec_stream._cold_out_alias.data_ptr() == scratch.mla.q_abs.data_ptr()

    x_in = (torch.randn((m, cfg.hidden_size), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    seq_pos = torch.full((m,), -1, dtype=torch.int32, device=device)
    seq_pos[:live_m] = torch.arange(live_m, dtype=torch.int32, device=device)
    pos_3d = seq_pos.clamp_min(0).unsqueeze(0).expand(3, m).contiguous()
    slot_map = seq_pos.clone()
    bt = torch.arange(32, dtype=torch.int32, device=device).unsqueeze(0)
    reqs = torch.zeros((m,), dtype=torch.int32, device=device)
    st_slots = torch.zeros((m,), dtype=torch.int32, device=device)
    seq_lens = torch.tensor([live_m], dtype=torch.int32, device=device)
    live_t = torch.tensor([live_m], dtype=torch.int32, device=device)

    out_direct = torch.empty_like(x_in)
    out_stream_eager = torch.empty_like(x_in)
    out_stream_live = torch.empty_like(x_in)

    pool.clear_for_preparation()
    dec_direct.forward(
        x_in, pool, positions=pos_3d, seq_positions=seq_pos, slot_mapping=slot_map,
        block_table=bt, requests=reqs, state_slots=st_slots, seq_lens=seq_lens,
        num_live_tokens=live_t, out_hidden=out_direct, apply_final_norm=True,
    )
    # Eager fallback parity (worker not running yet).
    pool.clear_for_preparation()
    dec_stream.forward(
        x_in, pool, positions=pos_3d, seq_positions=seq_pos, slot_mapping=slot_map,
        block_table=bt, requests=reqs, state_slots=st_slots, seq_lens=seq_lens,
        num_live_tokens=live_t, out_hidden=out_stream_eager, apply_final_norm=True,
    )
    torch.cuda.synchronize(device)
    cos_eager = F.cosine_similarity(
        out_stream_eager[:live_m].float().flatten(), out_direct[:live_m].float().flatten(), dim=0
    ).item()
    assert cos_eager > 0.9999, f"Streaming 3-way eager fallback parity mismatch: cos={cos_eager}"

    # Live 8-SM persistent TMA mover parity + CUDA graph zero-alloc capture!
    mover.reset_runtime_state()
    stager.reset_state()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)

    mover_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.Stream(device=device)
    # Seed cuBLASLt's per-stream 32 MiB workspace on compute_stream before zero-alloc capture check.
    with torch.cuda.stream(compute_stream):
        dec_stream.forward(
            x_in, pool, positions=pos_3d, seq_positions=seq_pos, slot_mapping=slot_map,
            block_table=bt, requests=reqs, state_slots=st_slots, seq_lens=seq_lens,
            num_live_tokens=live_t, out_hidden=out_stream_live, apply_final_norm=True,
        )
    compute_stream.synchronize()
    mover.reset_runtime_state()
    stager.reset_state()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)

    g_stream = torch.cuda.CUDAGraph()
    mem0 = torch.cuda.memory_allocated(device)
    with torch.cuda.graph(g_stream, stream=compute_stream):
        dec_stream.forward(
            x_in, pool, positions=pos_3d, seq_positions=seq_pos, slot_mapping=slot_map,
            block_table=bt, requests=reqs, state_slots=st_slots, seq_lens=seq_lens,
            num_live_tokens=live_t, out_hidden=out_stream_live, apply_final_norm=True,
        )
    mem1 = torch.cuda.memory_allocated(device)
    assert mem1 == mem0, f"Streaming 3-way prefill graph capture allocated {mem1 - mem0} bytes dynamically!"
    torch.cuda.synchronize(device)
    mover.reset_runtime_state()
    stager.reset_state()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)

    out_direct_cpu = out_direct[:live_m].cpu()
    out_live_host = torch.empty((live_m, cfg.hidden_size), dtype=torch.bfloat16, pin_memory=True)
    mover.reset_stop_flag()
    mover.launch_worker(stream_handle=int(mover_stream.cuda_stream))
    time.sleep(0.05)
    try:
        with torch.cuda.stream(compute_stream):
            out_stream_live.zero_()
            g_stream.replay()
            out_live_host.copy_(out_stream_live[:live_m], non_blocking=True)
        compute_stream.synchronize()
    finally:
        mover.control_region.host_view.view(torch.int32)[0] = 1
        mover_stream.synchronize()

    cos_live = F.cosine_similarity(
        out_live_host.float().flatten(), out_direct_cpu.float().flatten(), dim=0
    ).item()
    assert cos_live > 0.9999, f"Streaming 3-way live 8-SM mover CUDA-graph parity mismatch: cos={cos_live}"


def test_glm54_two_layer_shadow_lookahead_and_streaming_512_cuda():
    """Verify 2-layer shadow lookahead calibration/execution and M=512 3-way TMA prefill parity."""
    import time

    from hyperflare_recipes.components.sm103_cutedsl_moe import CuteDslPrefillStager
    from hyperflare_recipes.recipes.glm54_gb300.calibration import calibrate_glm54_residency_and_shadow

    _require_sm103_and_checkpoint()
    device = torch.device("cuda:0")
    torch.manual_seed(11)

    parallax = Glm54ParallaxConfig(
        total_hbm_expert_slots=422,
        global_pool=True,
        shadow_lookahead=True,
        shadow_next_lookahead=True,
        shadow_top_k=8,
        shadow_max_prefetch=4,
        prefill_stager_rows=86,
        pin_loop_layers=True,
        host_vision=False,
    )
    weights = load_glm54_weights(
        CHECKPOINT_DIR,
        device,
        parallax=parallax,
        layer_indices=(0, 3, 4, 26),
        load_mtp=False,
        load_dflash=False,
        load_vision=False,
    )
    cfg = weights.config
    weights, cal_summary = calibrate_glm54_residency_and_shadow(
        weights,
        snapshot=CHECKPOINT_DIR,
        kernel_cache=KERNEL_CACHE,
        cal_tokens=512,
    )
    assert cal_summary is not None
    layer_by_idx = {l.layer_idx: l for l in weights.layers}
    assert layer_by_idx[3].shadow_weight is not None
    assert layer_by_idx[3].shadow_next_weight is not None
    assert layer_by_idx[4].shadow_weight is not None
    assert layer_by_idx[4].shadow_next_weight is None

    mover, compute_sms = build_expert_mover_runtime(
        weights, storage=weights.standalone_storage, kernel_cache=KERNEL_CACHE, device=device
    )
    assert mover is not None and compute_sms is not None

    # 1. Decode M=8 with 1-layer + 2-layer shadow lookahead inside a zero-alloc CUDA graph + live mover.
    m_dec = 8
    pool_dec = ContinuationPool.for_model(cfg, slots=2, pages=16, device=device, mtp=False, pin_index=False)
    scr_dec = Glm54DecoderScratch.allocate(
        num_tokens=m_dec, max_seq_len=1024, config=cfg, device=device, batch_size=1, is_prefill=False, allocate_cold=False
    )
    dec_shadow = PreparedGlm54Decoder(
        weights, scr_dec, kernel_cache=KERNEL_CACHE, is_prefill=False,
        queue_header=mover.queue_header, compute_sms=compute_sms,
    )
    assert 3 in dec_shadow._shadow_heads and 4 in dec_shadow._shadow_heads
    assert 3 in dec_shadow._shadow_next_heads and 4 not in dec_shadow._shadow_next_heads

    dec_ref = PreparedGlm54Decoder(
        weights, scr_dec, kernel_cache=KERNEL_CACHE, is_prefill=False,
        queue_header=None, compute_sms=compute_sms,
    )
    x_dec = (torch.randn((m_dec, cfg.hidden_size), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    seq_pos_d = torch.arange(m_dec, dtype=torch.int32, device=device)
    pos_3d_d = seq_pos_d.unsqueeze(0).expand(3, m_dec).contiguous()
    bt_d = torch.arange(16, dtype=torch.int32, device=device).unsqueeze(0)
    reqs_d = torch.zeros((m_dec,), dtype=torch.int32, device=device)
    st_d = torch.zeros((m_dec,), dtype=torch.int32, device=device)
    sl_d = torch.tensor([m_dec], dtype=torch.int32, device=device)
    lt_d = torch.tensor([m_dec], dtype=torch.int32, device=device)
    out_ref = torch.empty_like(x_dec)
    out_sh = torch.empty_like(x_dec)

    compute_stream = torch.cuda.Stream(device=device)
    mover_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(compute_stream):
        dec_ref.forward(
            x_dec, pool_dec, positions=pos_3d_d, seq_positions=seq_pos_d, slot_mapping=seq_pos_d,
            block_table=bt_d, requests=reqs_d, state_slots=st_d, seq_lens=sl_d,
            num_live_tokens=lt_d, out_hidden=out_ref, apply_final_norm=True,
        )
        dec_shadow.forward(
            x_dec, pool_dec, positions=pos_3d_d, seq_positions=seq_pos_d, slot_mapping=seq_pos_d,
            block_table=bt_d, requests=reqs_d, state_slots=st_d, seq_lens=sl_d,
            num_live_tokens=lt_d, out_hidden=out_sh, apply_final_norm=True,
        )
    compute_stream.synchronize()
    out_ref_cpu = out_ref.cpu()

    mover.reset_runtime_state()
    pool_dec.clear_for_preparation()
    torch.cuda.synchronize(device)
    g_dec = torch.cuda.CUDAGraph()
    mem0 = torch.cuda.memory_allocated(device)
    with torch.cuda.graph(g_dec, stream=compute_stream):
        dec_shadow.forward(
            x_dec, pool_dec, positions=pos_3d_d, seq_positions=seq_pos_d, slot_mapping=seq_pos_d,
            block_table=bt_d, requests=reqs_d, state_slots=st_d, seq_lens=sl_d,
            num_live_tokens=lt_d, out_hidden=out_sh, apply_final_norm=True,
        )
    mem1 = torch.cuda.memory_allocated(device)
    assert mem1 == mem0, f"2-layer shadow decode graph capture allocated {mem1 - mem0} bytes!"
    torch.cuda.synchronize(device)
    mover.reset_runtime_state()
    pool_dec.clear_for_preparation()
    torch.cuda.synchronize(device)

    out_sh_host = torch.empty((m_dec, cfg.hidden_size), dtype=torch.bfloat16, pin_memory=True)
    mover.reset_stop_flag()
    mover.launch_worker(stream_handle=int(mover_stream.cuda_stream))
    time.sleep(0.05)
    try:
        with torch.cuda.stream(compute_stream):
            out_sh.zero_()
            g_dec.replay()
            out_sh_host.copy_(out_sh, non_blocking=True)
        compute_stream.synchronize()
    finally:
        mover.control_region.host_view.view(torch.int32)[0] = 1
        mover_stream.synchronize()
    cos_dec = F.cosine_similarity(out_sh_host.float().flatten(), out_ref_cpu.float().flatten(), dim=0).item()
    assert cos_dec > 0.9999, f"2-layer shadow lookahead live mover parity mismatch: cos={cos_dec}"

    # 2. Prefill M=512 activates 3-way TMA streaming and matches direct C2C parity.
    m_pre = 512
    dyn_exps = [l.experts for l in weights.layers if l.experts is not None and not l.experts.is_full_hbm]
    stager = CuteDslPrefillStager(
        quant_format="nvfp4_static", num_host_experts=cfg.n_routed_experts, max_staged_rows=86,
        hidden_size=cfg.hidden_size, intermediate_size=cfg.moe_intermediate_size,
        max_csf_row_bytes=max(e.csf_row_bytes for e in dyn_exps),
        kernel_cache=KERNEL_CACHE, device=device, num_buffers=2,
    )
    pool_pre = ContinuationPool.for_model(cfg, slots=2, pages=16, device=device, mtp=False, pin_index=False)
    scr_pre = Glm54DecoderScratch.allocate(
        num_tokens=m_pre, max_seq_len=1024, config=cfg, device=device, batch_size=1, is_prefill=True, allocate_cold=False
    )
    dec_pre_dir = PreparedGlm54Decoder(
        weights, scr_pre, kernel_cache=KERNEL_CACHE, is_prefill=True,
        queue_header=mover.queue_header, prefill_stager=None, compute_sms=compute_sms,
    )
    dec_pre_str = PreparedGlm54Decoder(
        weights, scr_pre, kernel_cache=KERNEL_CACHE, is_prefill=True,
        queue_header=mover.queue_header, prefill_stager=stager, compute_sms=compute_sms,
    )
    assert dec_pre_str._use_streaming_stage is True
    x_pre = (torch.randn((m_pre, cfg.hidden_size), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    sp_p = torch.arange(m_pre, dtype=torch.int32, device=device)
    p3_p = sp_p.unsqueeze(0).expand(3, m_pre).contiguous()
    reqs_p = torch.zeros((m_pre,), dtype=torch.int32, device=device)
    st_p = torch.zeros((m_pre,), dtype=torch.int32, device=device)
    sl_p = torch.tensor([m_pre], dtype=torch.int32, device=device)
    lt_p = torch.tensor([m_pre], dtype=torch.int32, device=device)
    out_p_dir = torch.empty_like(x_pre)
    out_p_str = torch.empty_like(x_pre)
    dec_pre_dir.forward(
        x_pre, pool_pre, positions=p3_p, seq_positions=sp_p, slot_mapping=sp_p,
        block_table=bt_d, requests=reqs_p, state_slots=st_p, seq_lens=sl_p,
        num_live_tokens=lt_p, out_hidden=out_p_dir, apply_final_norm=True,
    )
    pool_pre.clear_for_preparation()
    dec_pre_str.forward(
        x_pre, pool_pre, positions=p3_p, seq_positions=sp_p, slot_mapping=sp_p,
        block_table=bt_d, requests=reqs_p, state_slots=st_p, seq_lens=sl_p,
        num_live_tokens=lt_p, out_hidden=out_p_str, apply_final_norm=True,
    )
    torch.cuda.synchronize(device)
    cos_512 = F.cosine_similarity(out_p_str.float().flatten(), out_p_dir.float().flatten(), dim=0).item()
    assert cos_512 > 0.9999, f"M=512 streaming 3-way parity mismatch: cos={cos_512}"

    # 3. Zero-disk global HBM pool boot warm-fill: clear HBM arena and slot maps, launch mover,
    #    verify Priority-4 warm-fill restores exact calibrated global top-K residency with 0 RCU waits
    #    and matches pre-populated decode parity.
    expected_hot = {
        idx: set((layer_by_idx[idx].initial_score > 0).nonzero(as_tuple=False).reshape(-1).tolist())
        for idx in (3, 4)
    }
    expected_total = sum(len(s) for s in expected_hot.values())
    assert expected_total > 0
    for idx in (3, 4):
        layer_by_idx[idx].experts.host_tier.live_slot_map.fill_(-1)
    for gp in weights.global_moe_pools:
        gp.w13_hbm.zero_()
        gp.w2_hbm.zero_()
        gp.csf_hbm.zero_()
        gp.slot_owner.fill_(-1)
    mover.reset_runtime_state()
    pool_dec.clear_for_preparation()
    torch.cuda.synchronize(device)

    live_warm_host = {
        idx: torch.empty((cfg.n_routed_experts,), dtype=torch.int32, pin_memory=True)
        for idx in (3, 4)
    }
    mover.reset_stop_flag()
    mover.launch_worker(stream_handle=int(mover_stream.cuda_stream))
    deadline = time.monotonic() + 5.0
    try:
        while time.monotonic() < deadline:
            if mover.read_metrics().swaps_completed >= expected_total:
                break
            time.sleep(0.01)
        time.sleep(0.03)
        m_done = mover.read_metrics()
        swaps_done = m_done.swaps_completed
        rcu_waits = m_done.rcu_waits
        with torch.cuda.stream(compute_stream):
            for idx in (3, 4):
                live_warm_host[idx].copy_(layer_by_idx[idx].experts.host_tier.live_slot_map, non_blocking=True)
            out_sh.zero_()
            g_dec.replay()
            out_sh_host.copy_(out_sh, non_blocking=True)
        compute_stream.synchronize()
    finally:
        mover.signal_stop()
        mover_stream.synchronize()

    assert swaps_done == expected_total, f"Expected exact {expected_total} warm-fill swaps, got {swaps_done}"
    assert rcu_waits == 0, f"Idle boot warm-fill incurred {rcu_waits} RCU waits"
    for idx in (3, 4):
        actual_hot = set((live_warm_host[idx] >= 0).nonzero(as_tuple=False).reshape(-1).tolist())
        assert actual_hot == expected_hot[idx], (
            f"Layer {idx} warm-fill mismatch: missing={sorted(expected_hot[idx] - actual_hot)[:8]}, "
            f"extra={sorted(actual_hot - expected_hot[idx])[:8]}"
        )
    cos_warm = F.cosine_similarity(out_sh_host.float().flatten(), out_ref_cpu.float().flatten(), dim=0).item()
    assert cos_warm > 0.9999, f"Post-warm-fill decode parity mismatch: cos={cos_warm}"
