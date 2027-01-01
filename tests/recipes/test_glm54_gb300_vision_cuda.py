# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Real-weight GB300 CUDA parity test for GLM-5.4 Vision tower on images and multi-frame videos."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes.glm54_gb300.vision import (
    Glm54VisionWeights,
    PreparedGlm54Vision,
    VISION_OUT_HIDDEN,
    VISION_PATCH_WIDTH,
    build_vision_grid_metadata,
)

CHECKPOINT_DIR = Path("/data/checkpoints/GLM-5.4-NVFP4")


def _require_sm103_and_checkpoint():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3):
        pytest.skip("SM103 GPU required")
    if not (CHECKPOINT_DIR / "model.safetensors.index.json").is_file():
        pytest.skip("Local GLM-5.4-NVFP4 checkpoint not present")


def _reference_glm_loop_vision_forward(
    raw_state: dict[str, torch.Tensor],
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Direct Conv3d/Conv2d reference following upstream GlmLoopVisionModel.forward."""
    device = pixel_values.device
    eps = 1e-5
    pos_ids, cu_seqlens = build_vision_grid_metadata(grid_thw)

    def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        return (w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(orig))

    # 3D patch embed conv3d
    x_5d = pixel_values.view(-1, 3, 2, 14, 14).to(dtype)
    h = F.conv3d(
        x_5d,
        raw_state["patch_embed.proj.weight"].to(device=device, dtype=dtype),
        raw_state["patch_embed.proj.bias"].to(device=device, dtype=dtype),
        stride=(2, 14, 14),
    ).view(-1, 1024)

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32, device=device) / 32.0))
    freqs = (pos_ids[..., None].float() * inv_freq).flatten(1)
    cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).unsqueeze(-2)
    sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).unsqueeze(-2)

    def rot_half(t: torch.Tensor) -> torch.Tensor:
        return torch.cat((-t[..., t.shape[-1] // 2 :], t[..., : t.shape[-1] // 2]), dim=-1)

    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    for i in range(24):
        p = f"blocks.{i}."
        n1 = rms_norm(h, raw_state[p + "norm1.weight"].to(device=device, dtype=dtype))
        qkv = F.linear(
            n1,
            raw_state[p + "attn.qkv.weight"].to(device=device, dtype=dtype),
            raw_state[p + "attn.qkv.bias"].to(device=device, dtype=dtype),
        ).view(-1, 3, 16, 64)
        q = rms_norm(qkv[:, 0], raw_state[p + "attn.q_norm.weight"].to(device=device, dtype=dtype))
        k = rms_norm(qkv[:, 1], raw_state[p + "attn.k_norm.weight"].to(device=device, dtype=dtype))
        v = qkv[:, 2]
        q = (q.float() * cos + rot_half(q.float()) * sin).to(dtype)
        k = (k.float() * cos + rot_half(k.float()) * sin).to(dtype)

        chunks = []
        off = 0
        for L in lengths:
            qs = q[off : off + L].transpose(0, 1).unsqueeze(0)
            ks = k[off : off + L].transpose(0, 1).unsqueeze(0)
            vs = v[off : off + L].transpose(0, 1).unsqueeze(0)
            ao = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)
            chunks.append(ao.squeeze(0).transpose(0, 1).reshape(L, 1024))
            off += L
        attn_out = F.linear(
            torch.cat(chunks, dim=0),
            raw_state[p + "attn.proj.weight"].to(device=device, dtype=dtype),
            raw_state[p + "attn.proj.bias"].to(device=device, dtype=dtype),
        )
        h = h + attn_out

        n2 = rms_norm(h, raw_state[p + "norm2.weight"].to(device=device, dtype=dtype))
        g = F.linear(
            n2,
            raw_state[p + "mlp.gate_proj.weight"].to(device=device, dtype=dtype),
            raw_state[p + "mlp.gate_proj.bias"].to(device=device, dtype=dtype),
        )
        u = F.linear(
            n2,
            raw_state[p + "mlp.up_proj.weight"].to(device=device, dtype=dtype),
            raw_state[p + "mlp.up_proj.bias"].to(device=device, dtype=dtype),
        )
        h = h + F.linear(
            F.silu(g) * u,
            raw_state[p + "mlp.down_proj.weight"].to(device=device, dtype=dtype),
            raw_state[p + "mlp.down_proj.bias"].to(device=device, dtype=dtype),
        )

    h = rms_norm(h, raw_state["post_layernorm.weight"].to(device=device, dtype=dtype))
    h_4d = h.view(-1, 2, 2, 1024).permute(0, 3, 1, 2)
    h = F.conv2d(
        h_4d,
        raw_state["downsample.weight"].to(device=device, dtype=dtype),
        raw_state["downsample.bias"].to(device=device, dtype=dtype),
        stride=2,
    ).view(-1, VISION_OUT_HIDDEN)

    proj = F.linear(h, raw_state["merger.proj.weight"].to(device=device, dtype=dtype))
    proj = F.layer_norm(
        proj,
        (VISION_OUT_HIDDEN,),
        raw_state["merger.post_projection_norm.weight"].to(device=device, dtype=dtype),
        raw_state["merger.post_projection_norm.bias"].to(device=device, dtype=dtype),
        eps=eps,
    )
    proj = F.gelu(proj)
    mg = F.linear(proj, raw_state["merger.gate_proj.weight"].to(device=device, dtype=dtype))
    mu = F.linear(proj, raw_state["merger.up_proj.weight"].to(device=device, dtype=dtype))
    return F.linear(F.silu(mg) * mu, raw_state["merger.down_proj.weight"].to(device=device, dtype=dtype))


def test_glm54_vision_real_weights_image_and_video_parity_cuda():
    _require_sm103_and_checkpoint()
    from safetensors import safe_open

    device = torch.device("cuda:0")
    weights = Glm54VisionWeights.from_checkpoint_dir(CHECKPOINT_DIR, device=device)
    vision = PreparedGlm54Vision(weights)

    # Load raw dict for independent Conv3d/Conv2d reference
    idx = json.loads((CHECKPOINT_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    raw = {}
    shards = sorted({idx[k] for k in idx if k.startswith("model.visual.")})
    for s in shards:
        with safe_open(str(CHECKPOINT_DIR / s), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.visual."):
                    raw[k.removeprefix("model.visual.")] = f.get_tensor(k)

    torch.manual_seed(544)

    # 1. Still image: 224x224 -> grid [1, 16, 16] = 256 patches -> 64 visual tokens [64, 6144]
    img_grid = torch.tensor([[1, 16, 16]], dtype=torch.int64, device=device)
    img_pixels = torch.randn((256, VISION_PATCH_WIDTH), dtype=torch.float32, device=device) * 0.5
    out_img = vision.encode_eager(img_pixels, img_grid)
    ref_img_bf16 = _reference_glm_loop_vision_forward(raw, img_pixels, img_grid, dtype=torch.bfloat16)
    ref_img_fp32 = _reference_glm_loop_vision_forward(raw, img_pixels, img_grid, dtype=torch.float32)
    torch.cuda.synchronize(device)
    assert out_img.shape == (64, VISION_OUT_HIDDEN)
    cos_img = F.cosine_similarity(out_img.float().flatten(), ref_img_bf16.float().flatten(), dim=0).item()
    cos_img_fp32 = F.cosine_similarity(out_img.float().flatten(), ref_img_fp32.flatten(), dim=0).item()
    cos_ref_fp32 = F.cosine_similarity(ref_img_bf16.float().flatten(), ref_img_fp32.flatten(), dim=0).item()
    assert cos_img > 0.996, f"Real GLM-5.4 image vision parity vs BF16 Conv cos={cos_img}"
    assert cos_img_fp32 >= cos_ref_fp32 - 0.001, (
        f"PreparedGlm54Vision ({cos_img_fp32}) diverged further from FP32 than BF16 Conv ({cos_ref_fp32})"
    )

    # 2. Multi-frame video: 4 temporal pairs (8 frames) at 168x224 -> grid [4, 12, 16] = 768 patches -> 192 tokens
    vid_grid = torch.tensor([[4, 12, 16]], dtype=torch.int64, device=device)
    vid_pixels = torch.randn((4 * 12 * 16, VISION_PATCH_WIDTH), dtype=torch.float32, device=device) * 0.5
    out_vid = vision.encode_eager(vid_pixels, vid_grid)
    ref_vid_bf16 = _reference_glm_loop_vision_forward(raw, vid_pixels, vid_grid, dtype=torch.bfloat16)
    ref_vid_fp32 = _reference_glm_loop_vision_forward(raw, vid_pixels, vid_grid, dtype=torch.float32)
    torch.cuda.synchronize(device)
    assert out_vid.shape == (192, VISION_OUT_HIDDEN)
    cos_vid = F.cosine_similarity(out_vid.float().flatten(), ref_vid_bf16.float().flatten(), dim=0).item()
    cos_vid_fp32 = F.cosine_similarity(out_vid.float().flatten(), ref_vid_fp32.flatten(), dim=0).item()
    cos_vid_ref_fp32 = F.cosine_similarity(ref_vid_bf16.float().flatten(), ref_vid_fp32.flatten(), dim=0).item()
    assert cos_vid > 0.996, f"Real GLM-5.4 video vision parity vs BF16 Conv cos={cos_vid}"
    assert cos_vid_fp32 >= cos_vid_ref_fp32 - 0.001, (
        f"PreparedGlm54Vision video ({cos_vid_fp32}) diverged further from FP32 than BF16 Conv ({cos_vid_ref_fp32})"
    )

    # Verify per-frame-pair independence: running each temporal pair separately matches batched video!
    pair_outs = [
        vision.encode_eager(vid_pixels[t * 192 : (t + 1) * 192], torch.tensor([[1, 12, 16]], dtype=torch.int64, device=device))
        for t in range(4)
    ]
    cat_pairs = torch.cat(pair_outs, dim=0)
    assert F.cosine_similarity(out_vid.float().flatten(), cat_pairs.float().flatten(), dim=0).item() > 0.99999

    # Verify VisionScratch backing_slabs aliasing parity and zero-allocation CUDA graph capture
    from hyperflare_recipes.recipes.glm54_gb300.vision import (
        VISION_HIDDEN,
        VISION_INTERMEDIATE,
        VisionMetadata,
        VisionScratch,
    )

    cap_patches = 256
    slab_ab = torch.empty((2 * cap_patches * VISION_INTERMEDIATE,), dtype=torch.bfloat16, device=device)
    slab_hc = torch.empty((2 * cap_patches * VISION_HIDDEN + (cap_patches // 4) * VISION_OUT_HIDDEN,), dtype=torch.bfloat16, device=device)
    v_scratch = VisionScratch.allocate(cap_patches, device, backing_slabs=(slab_ab, slab_hc))
    assert v_scratch._backing[2].data_ptr() == slab_ab.data_ptr()
    assert v_scratch.hidden.data_ptr() == slab_hc.data_ptr()
    v_cap = PreparedGlm54Vision(weights, scratch=v_scratch, capacity=cap_patches)
    meta = VisionMetadata.allocate(cap_patches, 1, device)
    pos_ids, cu_seq = build_vision_grid_metadata(img_grid)
    meta.position_ids.copy_(pos_ids)
    meta.cu_seqlens.copy_(cu_seq)
    meta.num_patches.fill_(cap_patches)
    pix_bf16 = img_pixels.to(torch.bfloat16).contiguous()

    v_unaliased = PreparedGlm54Vision(weights, scratch=VisionScratch.allocate(cap_patches, device), capacity=cap_patches)
    cap_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(cap_stream):
        v_ref = v_unaliased(pix_bf16, meta).clone()
        v_eager = v_cap(pix_bf16, meta).clone()
    cap_stream.synchronize()
    assert F.cosine_similarity(v_eager.float().flatten(), v_ref.float().flatten(), dim=0).item() > 0.99999
    assert F.cosine_similarity(v_eager.float().flatten(), ref_img_bf16.float().flatten(), dim=0).item() > 0.993

    mem0 = torch.cuda.memory_allocated(device)
    g_vis = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_vis, stream=cap_stream):
        v_gout = v_cap(pix_bf16, meta)
    mem1 = torch.cuda.memory_allocated(device)
    assert mem1 == mem0, f"Aliased VisionScratch CUDA graph capture allocated {mem1 - mem0} bytes!"
    v_gout.zero_()
    g_vis.replay()
    torch.cuda.synchronize(device)
    assert F.cosine_similarity(v_gout.float().flatten(), v_eager.float().flatten(), dim=0).item() > 0.9999

    # Verify mapped Grace HOST RAM vision placement matches GPU HBM bit-exactly and captures cleanly
    from hyperflare_recipes.recipes.glm54_gb300.weights import _StandaloneMappedStorage

    host_storage = _StandaloneMappedStorage(device)
    host_weights = Glm54VisionWeights.from_checkpoint_dir(CHECKPOINT_DIR, device=device, host_storage=host_storage)
    assert host_weights.host_region is not None
    assert host_weights.blocks[0].qkv_weight.data_ptr() != weights.blocks[0].qkv_weight.data_ptr()
    v_host = PreparedGlm54Vision(host_weights, scratch=v_scratch, capacity=cap_patches)
    with torch.cuda.stream(cap_stream):
        vh_eager = v_host(pix_bf16, meta).clone()
    cap_stream.synchronize()
    assert (vh_eager.float() - v_eager.float()).abs().max().item() == 0.0
    mem_h0 = torch.cuda.memory_allocated(device)
    g_vis_host = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_vis_host, stream=cap_stream):
        vh_gout = v_host(pix_bf16, meta)
    mem_h1 = torch.cuda.memory_allocated(device)
    assert mem_h1 == mem_h0, f"Host-mapped Vision CUDA graph capture allocated {mem_h1 - mem_h0} bytes!"
    vh_gout.zero_()
    g_vis_host.replay()
    torch.cuda.synchronize(device)
    assert (vh_gout.float() - v_eager.float()).abs().max().item() == 0.0
