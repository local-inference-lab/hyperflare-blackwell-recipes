# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA kernel parity, 64-bit addressing, and live Qwen3.5-9B tests for KIVI 3-bit + SealKV BMS KV."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.kivi_bms_kv import (
    KiviBmsConfig,
    KiviBmsKvCache,
    _kivi_bms_dequantize_key_kernel,
    _kivi_bms_dequantize_value_kernel,
    _kivi_bms_quantize_key_kernel,
    _kivi_bms_quantize_value_kernel,
    coda_verify_draft_logits,
    dequantize_kivi_bms_blocks,
    dequantize_kivi_bms_blocks_ref,
    quantize_kivi_bms_blocks,
    quantize_kivi_bms_blocks_ref,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA GPU",
)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is not available")
    return torch.device("cuda", 0)


@pytest.mark.parametrize("head_dim,v_group", [(64, 64), (128, 64), (128, 128), (256, 64), (256, 128), (256, 256)])
@pytest.mark.parametrize("bms_mean_bits", [4, 16])
@pytest.mark.parametrize("enable_bms", [True, False])
@torch.no_grad()
def test_triton_kernel_parity_against_pytorch_reference(
    head_dim: int, v_group: int, bms_mean_bits: int, enable_bms: bool
):
    device = _require_cuda()
    torch.manual_seed(1337 + head_dim + v_group + bms_mean_bits + int(enable_bms))
    cfg = KiviBmsConfig(
        block_size=64,
        value_group_size=v_group,
        bms_mean_bits=bms_mean_bits,
        enable_bms=enable_bms,
    )
    batch, kv_heads, seq_len = 2, 4, 256
    # Include both strong channel DC bias and random residuals plus one zero-variance block.
    k_dc = torch.randn((batch, kv_heads, 1, head_dim), device=device) * 8.0
    v_dc = torch.randn((batch, kv_heads, 1, head_dim), device=device) * 4.0
    k = (k_dc + torch.randn((batch, kv_heads, seq_len, head_dim), device=device) * 0.4).bfloat16()
    v = (v_dc + torch.randn((batch, kv_heads, seq_len, head_dim), device=device) * 0.4).bfloat16()
    k[0, 0, :64, :] = 0.0
    v[0, 0, :64, :] = 1.25

    blk_tri = quantize_kivi_bms_blocks(k, v, cfg)
    blk_ref = quantize_kivi_bms_blocks_ref(k, v, cfg)

    k_tri, v_tri = dequantize_kivi_bms_blocks(blk_tri, dtype=torch.float32)
    k_ref, v_ref = dequantize_kivi_bms_blocks_ref(blk_ref, dtype=torch.float32)

    assert torch.isfinite(k_tri).all() and torch.isfinite(v_tri).all()
    k_err = float((k_tri - k_ref).abs().max().item())
    v_err = float((v_tri - v_ref).abs().max().item())
    assert k_err < 1e-3, f"Key Triton vs ref max_abs_err={k_err}"
    assert v_err < 1e-3, f"Value Triton vs ref max_abs_err={v_err}"

    # Verify dequantize Triton vs dequantize ref on the exact same packed block is bit-exact / <1e-5.
    k_tri_same, v_tri_same = dequantize_kivi_bms_blocks(blk_ref, dtype=torch.float32)
    torch.testing.assert_close(k_tri_same, k_ref, rtol=0, atol=1e-5)
    torch.testing.assert_close(v_tri_same, v_ref, rtol=0, atol=1e-5)


@torch.no_grad()
def test_cuda_streaming_equivalence():
    device = _require_cuda()
    torch.manual_seed(404)
    cfg = KiviBmsConfig(block_size=64, residual_length=64, value_group_size=64, bms_mean_bits=4, sink_tokens=16)
    k = torch.randn((1, 4, 211, 256), device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn((1, 4, 211, 256), device=device, dtype=torch.bfloat16) * 0.5

    batch_cache = KiviBmsKvCache(cfg)
    batch_cache.append(k, v)

    stream_cache = KiviBmsKvCache(cfg)
    for t in range(211):
        stream_cache.append(k[:, :, t : t + 1, :], v[:, :, t : t + 1, :])

    kb, vb = batch_cache.materialize()
    ks, vs = stream_cache.materialize()
    assert torch.equal(kb, ks)
    assert torch.equal(vb, vs)
    assert batch_cache.nbytes == stream_cache.nbytes


@torch.no_grad()
def test_big_pid_64bit_offset_addressing_above_2gib():
    """Verify Triton 64-bit pointer arithmetic when ``pid * stride`` exceeds ``2^31`` elements."""
    device = _require_cuda()
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 10 << 30:
        pytest.skip("requires >= 10 GiB free VRAM to exercise >2^31 element offsets")

    block_size = 64
    head_dim = 256
    v_group = 64
    block_elems = block_size * head_dim  # 16,384
    # Choose total_blocks so (total_blocks - 1) * block_elems > 2^31 (2,147,483,648).
    # 131,073 blocks * 16,384 = 2,147,500,032 elements (~4.0 GiB BF16).
    total_blocks = (1 << 31) // block_elems + 2
    assert (total_blocks - 1) * block_elems > (1 << 31)

    # Allocate 1-element-per-byte or BF16 backing so input/output offsets exceed 2^31 elements.
    k_big = torch.zeros((total_blocks, block_size, head_dim), dtype=torch.bfloat16, device=device)
    v_big = torch.zeros((total_blocks, block_size, head_dim), dtype=torch.bfloat16, device=device)
    torch.manual_seed(9001)
    sample_k = (torch.randn((1, 1, block_size, head_dim), device=device) * 0.7 + 3.5).bfloat16()
    sample_v = (torch.randn((1, 1, block_size, head_dim), device=device) * 0.7 - 2.25).bfloat16()
    last_pid = total_blocks - 1
    k_big[last_pid].copy_(sample_k[0, 0])
    v_big[last_pid].copy_(sample_v[0, 0])

    packed_t_bytes = (block_size // 8) * 3
    packed_d_bytes = (head_dim // 8) * 3
    num_v_groups = head_dim // v_group

    key_codes = torch.empty((total_blocks, head_dim, packed_t_bytes), dtype=torch.uint8, device=device)
    key_scales = torch.empty((total_blocks, head_dim), dtype=torch.float16, device=device)
    key_zeros = torch.empty((total_blocks, head_dim), dtype=torch.float16, device=device)
    key_bms_means = torch.empty((total_blocks, head_dim // 2), dtype=torch.uint8, device=device)
    key_bms_scales = torch.empty((total_blocks, 1), dtype=torch.float16, device=device)

    val_codes = torch.empty((total_blocks, block_size, packed_d_bytes), dtype=torch.uint8, device=device)
    val_scales = torch.empty((total_blocks, block_size, num_v_groups), dtype=torch.float16, device=device)
    val_zeros = torch.empty((total_blocks, block_size, num_v_groups), dtype=torch.float16, device=device)
    val_bms_means = torch.empty((total_blocks, head_dim // 2), dtype=torch.uint8, device=device)
    val_bms_scales = torch.empty((total_blocks, 1), dtype=torch.float16, device=device)

    _kivi_bms_quantize_key_kernel[(total_blocks,)](
        k_big, key_codes, key_scales, key_zeros, key_bms_means, key_bms_scales,
        k_big.stride(0), k_big.stride(1), k_big.stride(2),
        head_dim * packed_t_bytes, head_dim, head_dim // 2, 1,
        BLOCK_T=block_size, HEAD_DIM=head_dim, TILE_D=64, ENABLE_BMS=True, BMS_MEAN_BITS=4,
    )
    _kivi_bms_quantize_value_kernel[(total_blocks,)](
        v_big, val_codes, val_scales, val_zeros, val_bms_means, val_bms_scales,
        v_big.stride(0), v_big.stride(1), v_big.stride(2),
        block_size * packed_d_bytes, block_size * num_v_groups, head_dim // 2, 1,
        BLOCK_T=block_size, HEAD_DIM=head_dim, V_GROUP=v_group, ENABLE_BMS=True, BMS_MEAN_BITS=4,
    )

    k_out = torch.empty_like(k_big)
    v_out = torch.empty_like(v_big)
    _kivi_bms_dequantize_key_kernel[(total_blocks,)](
        key_codes, key_scales, key_zeros, key_bms_means, key_bms_scales, k_out,
        head_dim * packed_t_bytes, head_dim, head_dim // 2, 1,
        k_out.stride(0), k_out.stride(1), k_out.stride(2),
        BLOCK_T=block_size, HEAD_DIM=head_dim, TILE_D=64, ENABLE_BMS=True, BMS_MEAN_BITS=4,
    )
    _kivi_bms_dequantize_value_kernel[(total_blocks,)](
        val_codes, val_scales, val_zeros, val_bms_means, val_bms_scales, v_out,
        block_size * packed_d_bytes, block_size * num_v_groups, head_dim // 2, 1,
        v_out.stride(0), v_out.stride(1), v_out.stride(2),
        BLOCK_T=block_size, HEAD_DIM=head_dim, V_GROUP=v_group, ENABLE_BMS=True, BMS_MEAN_BITS=4,
    )
    torch.cuda.synchronize()

    cfg = KiviBmsConfig(block_size=block_size, value_group_size=v_group, bms_mean_bits=4, enable_bms=True)
    ref_blk = quantize_kivi_bms_blocks_ref(sample_k, sample_v, cfg)
    k_ref, v_ref = dequantize_kivi_bms_blocks_ref(ref_blk, dtype=torch.bfloat16)

    assert float((k_out[last_pid].float() - k_ref[0, 0].float()).abs().max().item()) < 1e-3
    assert float((v_out[last_pid].float() - v_ref[0, 0].float()).abs().max().item()) < 1e-3
    # Spot-check that index 0 was not corrupted by 32-bit wraparound from last_pid.
    assert float(k_out[0].abs().max().item()) == 0.0
    assert float(v_out[0].abs().max().item()) == 0.0


@torch.no_grad()
def test_sm120_pack_dequantize_microbenchmark():
    device = _require_cuda()
    cfg = KiviBmsConfig(block_size=64, value_group_size=64, bms_mean_bits=4, enable_bms=True)
    # 8K context on one Qwen3.5-9B full-attention layer: 4 KV heads x 8192 tokens x 256 head_dim.
    k = torch.randn((1, 4, 8192, 256), device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn((1, 4, 8192, 256), device=device, dtype=torch.bfloat16) * 0.5

    # Warmup.
    blk = quantize_kivi_bms_blocks(k, v, cfg)
    _ = dequantize_kivi_bms_blocks(blk, dtype=torch.bfloat16)
    torch.cuda.synchronize()

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters = 20
    ev0.record()
    for _ in range(iters):
        blk = quantize_kivi_bms_blocks(k, v, cfg)
    ev1.record()
    torch.cuda.synchronize()
    quant_us = ev0.elapsed_time(ev1) * 1000.0 / iters

    ev0.record()
    for _ in range(iters):
        _ = dequantize_kivi_bms_blocks(blk, dtype=torch.bfloat16)
    ev1.record()
    torch.cuda.synchronize()
    dequant_us = ev0.elapsed_time(ev1) * 1000.0 / iters

    assert 0.0 < quant_us < 50_000.0
    assert 0.0 < dequant_us < 50_000.0
    assert blk.nbytes == 128 * 58_384  # 8192 / 64 = 128 blocks


@torch.no_grad()
def test_live_qwen35_9b_coda_quant_verification():
    """Live SM120 check on Qwen3.5-9B confirming VRAM compression, KL, and tau@64 lift from BMS."""
    device = _require_cuda()
    model_dir = Path("/data/models/Qwen3.5-9B")
    if not model_dir.exists():
        pytest.skip(f"Qwen3.5-9B weights not present at {model_dir}")

    import copy
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = Qwen3_5ForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()
    full_attn_layers = [
        i for i, kind in enumerate(model.config.layer_types) if kind == "full_attention"
    ]
    assert len(full_attn_layers) == 8

    # Construct a real 4,096-token Python source prompt from this component itself.
    src_text = (
        Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "components" / "kivi_bms_kv.py"
    ).read_text()
    prompt_body = (src_text + "\n\n") * 4
    header = "You are a systems engineer. Read the Python module below carefully.\n\n"
    question = (
        "\n\nSummarize the exact 3-bit packing format and BMS residual subtraction used above,"
        " then write a concise Python unit test verifying streaming equivalence:\n```python\n"
    )
    h_ids = tokenizer.encode(header, add_special_tokens=True)
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    b_ids = tokenizer.encode(prompt_body, add_special_tokens=False)
    ctx_len = 4096
    input_ids = torch.tensor(
        [h_ids + b_ids[: ctx_len - len(h_ids) - len(q_ids)] + q_ids],
        dtype=torch.long,
        device=device,
    )

    # Prefill target cache.
    pos_ids = torch.arange(ctx_len, device=device, dtype=torch.long).unsqueeze(0)
    out = model(input_ids=input_ids, position_ids=pos_ids, use_cache=True)
    init_cache = out.past_key_values
    first_tok = int(torch.argmax(out.logits[0, -1]).item())

    # Generate 64 exact BF16 target tokens + target logits.
    gamma = 64
    gt_cache = copy.deepcopy(init_cache)
    gt_tokens = [first_tok]
    gt_logits_list = []
    cur = first_tok
    for step in range(gamma):
        step_out = model(
            input_ids=torch.tensor([[cur]], dtype=torch.long, device=device),
            position_ids=torch.tensor([[ctx_len + step]], dtype=torch.long, device=device),
            past_key_values=gt_cache,
            use_cache=True,
        )
        l = step_out.logits[0, -1]
        gt_logits_list.append(l)
        cur = int(torch.argmax(l).item())
        gt_tokens.append(cur)
    gt_logits = torch.stack(gt_logits_list, dim=0)
    del gt_cache

    def eval_config(
        cfg: KiviBmsConfig,
        *,
        eval_model,
        base_cache,
    ) -> tuple[float, int, float]:
        # 1) Teacher-forced top-20 KL on exact target prefix.
        tf_cache = copy.deepcopy(base_cache)
        total_packed_bytes = 0
        total_bf16_bytes = 0
        for li in full_attn_layers:
            layer = tf_cache.layers[li]
            kv_cache = KiviBmsKvCache(cfg)
            kv_cache.append(layer.keys, layer.values)
            total_packed_bytes += kv_cache.nbytes
            total_bf16_bytes += kv_cache.bf16_equivalent_nbytes
            layer.keys, layer.values = kv_cache.materialize(dtype=torch.bfloat16)

        draft_cache = copy.deepcopy(tf_cache)
        tf_logits_list = []
        tf_tokens_list = []
        for step in range(gamma):
            d_out = eval_model(
                input_ids=torch.tensor([[gt_tokens[step]]], dtype=torch.long, device=device),
                position_ids=torch.tensor([[ctx_len + step]], dtype=torch.long, device=device),
                past_key_values=tf_cache,
                use_cache=True,
            )
            dl = d_out.logits[0, -1]
            tf_logits_list.append(dl)
            tf_tokens_list.append(int(torch.argmax(dl).item()))
        tf_verify = coda_verify_draft_logits(
            torch.tensor(tf_tokens_list, dtype=torch.long, device=device),
            torch.stack(tf_logits_list, dim=0),
            gt_logits,
            temperature=0.0,
        )
        del tf_cache

        # 2) Free-running self-speculative draft + lossless verification.
        draft_tokens_list = []
        draft_logits_list = []
        cur_in = first_tok
        for step in range(gamma):
            d_out = eval_model(
                input_ids=torch.tensor([[cur_in]], dtype=torch.long, device=device),
                position_ids=torch.tensor([[ctx_len + step]], dtype=torch.long, device=device),
                past_key_values=draft_cache,
                use_cache=True,
            )
            dl = d_out.logits[0, -1]
            draft_logits_list.append(dl)
            pred = int(torch.argmax(dl).item())
            draft_tokens_list.append(pred)
            cur_in = pred

        verify = coda_verify_draft_logits(
            torch.tensor(draft_tokens_list, dtype=torch.long, device=device),
            torch.stack(draft_logits_list, dim=0),
            gt_logits,
            temperature=0.0,
        )
        del draft_cache
        return total_bf16_bytes / total_packed_bytes, verify.accepted_count, tf_verify.mean_kl_top_k

    cfg_bms = KiviBmsConfig(block_size=64, residual_length=128, value_group_size=64, bms_mean_bits=4, enable_bms=True)
    cfg_van = KiviBmsConfig(block_size=64, residual_length=128, value_group_size=64, bms_mean_bits=4, enable_bms=False)

    ratio_bms, acc_bms, kl20_bms = eval_config(cfg_bms, eval_model=model, base_cache=init_cache)
    _, acc_van, kl20_van = eval_config(cfg_van, eval_model=model, base_cache=init_cache)

    del model, init_cache
    torch.cuda.empty_cache()

    assert ratio_bms >= 4.0, f"expected >=4.0x active KV compression at 4K ctx, got {ratio_bms:.2f}x"
    assert acc_bms >= acc_van, f"expected BMS tau ({acc_bms}) >= vanilla KIVI 3-bit ({acc_van})"
    assert kl20_bms < 0.02, f"unexpectedly high teacher-forced top-20 KL: {kl20_bms:.5f} (vanilla={kl20_van:.5f})"
