# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for packed KIVI 3-bit + SealKV BMS KV cache quantization."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from hyperflare_recipes.components.kivi_bms_kv import (
    KiviBmsConfig,
    KiviBmsKvCache,
    coda_verify_draft_logits,
    compare_kv_formats,
    compute_logit_kl,
    decode_bms_mean,
    dequantize_kivi_bms_blocks,
    effective_pcie_offload_amortization,
    encode_bms_mean,
    kivi_bms_block_bytes,
    kivi_bms_page_specs,
    kv_memory_geometry,
    pack_3bit,
    paged_block_byte_offset,
    quantize_kivi_bms_blocks,
    unpack_3bit,
)
from hyperflare_recipes.parameters import KiviBmsKvParameters, kivi_bms_kv_block_bytes
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


@pytest.mark.parametrize("length", [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 256])
def test_pack_unpack_3bit_exact_roundtrip_all_levels_and_non_aligned_lengths(length: int):
    gen = torch.Generator().manual_seed(1000 + length)
    codes = torch.randint(0, 8, (2, 3, length), dtype=torch.uint8, generator=gen)
    # Guarantee every quantization level 0..7 is covered when length >= 8.
    if length >= 8:
        codes[0, 0, :8] = torch.arange(8, dtype=torch.uint8)
    packed, n = pack_3bit(codes)
    assert n == length
    expected_bytes = ((length + 7) // 8) * 3 if length > 0 else 0
    assert packed.shape == (2, 3, expected_bytes)
    assert packed.dtype == torch.uint8
    recovered = unpack_3bit(packed, n)
    assert recovered.dtype == torch.uint8
    assert torch.equal(recovered, codes)


def test_pack_unpack_3bit_validation():
    with pytest.raises(ValueError, match="\\[0, 7\\]"):
        pack_3bit(torch.tensor([0, 7, 8], dtype=torch.int32))
    with pytest.raises(ValueError, match="\\[0, 7\\]"):
        pack_3bit(torch.tensor([-1, 0, 1], dtype=torch.int32))
    with pytest.raises(TypeError, match="integer tensor"):
        pack_3bit(torch.zeros((8,), dtype=torch.float32))
    packed, _ = pack_3bit(torch.arange(8, dtype=torch.uint8))
    with pytest.raises(ValueError, match="does not match expected"):
        unpack_3bit(packed, 16)


@pytest.mark.parametrize("mean_bits", [4, 16])
def test_bms_mean_codec_roundtrip_and_zero_mean(mean_bits: int):
    gen = torch.Generator().manual_seed(42 + mean_bits)
    mean = torch.randn((2, 4, 3, 64), generator=gen) * 2.5
    mean[0, 0, 0].zero_()  # Zero-variance / zero-mean block.
    enc, scales, rec = encode_bms_mean(mean, mean_bits=mean_bits)
    dec = decode_bms_mean(enc, scales, mean_bits=mean_bits)
    torch.testing.assert_close(dec, rec, rtol=0, atol=0)
    assert torch.equal(dec[0, 0, 0], torch.zeros(64))
    assert torch.isfinite(dec).all()
    if mean_bits == 4:
        assert enc.dtype == torch.uint8 and enc.shape == (2, 4, 3, 32)
        assert scales is not None and scales.dtype == torch.float16 and scales.shape == (2, 4, 3, 1)
    else:
        assert enc.dtype == torch.float16 and enc.shape == (2, 4, 3, 64)
        assert scales is None


@pytest.mark.parametrize("bms_mean_bits", [4, 16])
@pytest.mark.parametrize("enable_bms", [True, False])
def test_zero_variance_channels_and_constant_blocks_reconstruct_cleanly(bms_mean_bits: int, enable_bms: bool):
    cfg = KiviBmsConfig(block_size=64, value_group_size=64, bms_mean_bits=bms_mean_bits, enable_bms=enable_bms)
    k = torch.zeros((1, 2, 64, 128), dtype=torch.bfloat16)
    v = torch.zeros((1, 2, 64, 128), dtype=torch.bfloat16)
    # Channel 0: constant non-zero DC offset across all 64 tokens.
    k[:, :, :, 0] = 3.25
    v[:, :, :, 0] = -1.5
    # Token 5 in V: constant across group 0.
    v[:, :, 5, :64] = 2.0

    blk = quantize_kivi_bms_blocks(k, v, cfg)
    k_deq, v_deq = dequantize_kivi_bms_blocks(blk, dtype=torch.float32)
    assert torch.isfinite(k_deq).all()
    assert torch.isfinite(v_deq).all()
    torch.testing.assert_close(k_deq[:, :, :, 0], torch.full((1, 2, 64), 3.25), rtol=0, atol=1e-2)
    torch.testing.assert_close(k_deq[:, :, :, 1:], torch.zeros((1, 2, 64, 127)), rtol=0, atol=0)
    torch.testing.assert_close(v_deq[:, :, 5, :64], torch.full((1, 2, 64), 2.0), rtol=0, atol=1e-2)


def test_nan_and_inf_guards():
    cfg = KiviBmsConfig(block_size=64, residual_length=64, value_group_size=64)
    k = torch.randn((1, 2, 64, 64), dtype=torch.bfloat16)
    v = torch.randn((1, 2, 64, 64), dtype=torch.bfloat16)

    k_nan = k.clone()
    k_nan[0, 1, 2, 5] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        quantize_kivi_bms_blocks(k_nan, v, cfg)

    v_inf = v.clone()
    v_inf[0, 0, 3, 12] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        quantize_kivi_bms_blocks(k, v_inf, cfg)

    cache = KiviBmsKvCache(cfg)
    with pytest.raises(ValueError, match="NaN or Inf"):
        cache.append(k_nan[:, :, :4, :], v[:, :, :4, :])
    assert cache.seq_len == 0


@pytest.mark.parametrize("sink_tokens,residual_length", [(0, 64), (0, 0), (16, 64)])
def test_streaming_equivalence_incremental_vs_chunked_vs_batch(sink_tokens: int, residual_length: int):
    gen = torch.Generator().manual_seed(777 + sink_tokens + residual_length)
    cfg = KiviBmsConfig(
        block_size=64,
        residual_length=residual_length,
        value_group_size=64,
        bms_mean_bits=4,
        sink_tokens=sink_tokens,
        enable_bms=True,
    )
    seq_len = 223  # Spans sink + multiple 64-token flushes + partial residual.
    k = (torch.randn((1, 2, seq_len, 128), generator=gen) * 0.5).bfloat16()
    v = (torch.randn((1, 2, seq_len, 128), generator=gen) * 0.5).bfloat16()

    # 1. Batch append.
    batch_cache = KiviBmsKvCache(cfg)
    batch_cache.append(k, v)

    # 2. Token-by-token append (t=1).
    token_cache = KiviBmsKvCache(cfg)
    for t in range(seq_len):
        token_cache.append(k[:, :, t : t + 1, :], v[:, :, t : t + 1, :])

    # 3. Irregular chunks.
    chunk_cache = KiviBmsKvCache(cfg)
    chunks = [1, 13, 64, 7, 50, 19, 69]
    assert sum(chunks) == seq_len
    pos = 0
    for c in chunks:
        chunk_cache.append(k[:, :, pos : pos + c, :], v[:, :, pos : pos + c, :])
        pos += c

    k_batch, v_batch = batch_cache.materialize()
    k_tok, v_tok = token_cache.materialize()
    k_chunk, v_chunk = chunk_cache.materialize()

    assert batch_cache.seq_len == token_cache.seq_len == chunk_cache.seq_len == seq_len
    assert batch_cache.packed_len == token_cache.packed_len == chunk_cache.packed_len
    assert batch_cache.residual_len == token_cache.residual_len == chunk_cache.residual_len
    assert batch_cache.nbytes == token_cache.nbytes == chunk_cache.nbytes

    # Bit-exact equality on packed blocks and materialized tensors.
    blk_b = batch_cache.packed_blocks_consolidated()
    blk_t = token_cache.packed_blocks_consolidated()
    blk_c = chunk_cache.packed_blocks_consolidated()
    assert blk_b is not None and blk_t is not None and blk_c is not None
    assert torch.equal(blk_b.key_codes, blk_t.key_codes)
    assert torch.equal(blk_b.key_codes, blk_c.key_codes)
    assert torch.equal(blk_b.value_codes, blk_t.value_codes)
    assert torch.equal(blk_b.value_codes, blk_c.value_codes)
    assert torch.equal(k_batch, k_tok) and torch.equal(k_batch, k_chunk)
    assert torch.equal(v_batch, v_tok) and torch.equal(v_batch, v_chunk)

    # SDPA smoke test with GQA (8 Q heads -> 2 KV heads).
    q = torch.randn((1, 8, 4, 128), generator=gen, dtype=torch.bfloat16) * 0.25
    out = batch_cache.sdpa(q)
    assert out.shape == (1, 8, 4, 128) and torch.isfinite(out).all()


def test_bms_reduces_quantization_error_on_dc_biased_kv():
    gen = torch.Generator().manual_seed(2026)
    batch, kv_heads, seq_len, head_dim = 1, 4, 256, 256

    # Synthesize DC-biased RoPE-like keys (massive per-channel DC offset + small residual)
    # and channel-biased values (strong cross-token per-channel DC bias + small per-token variance).
    k_dc = torch.randn((batch, kv_heads, 1, head_dim), generator=gen) * 12.0
    k_res = torch.randn((batch, kv_heads, seq_len, head_dim), generator=gen) * 0.15
    k = (k_dc + k_res).bfloat16()

    v_dc = torch.randn((batch, kv_heads, 1, head_dim), generator=gen) * 6.0
    v_res = torch.randn((batch, kv_heads, seq_len, head_dim), generator=gen) * 0.25
    v = (v_dc + v_res).bfloat16()

    cfg_van = KiviBmsConfig(block_size=64, value_group_size=64, bms_mean_bits=4, enable_bms=False)
    cfg_bms = KiviBmsConfig(block_size=64, value_group_size=64, bms_mean_bits=4, enable_bms=True)

    blk_van = quantize_kivi_bms_blocks(k, v, cfg_van)
    blk_bms = quantize_kivi_bms_blocks(k, v, cfg_bms)

    k_van, v_van = dequantize_kivi_bms_blocks(blk_van, dtype=torch.float32)
    k_bms, v_bms = dequantize_kivi_bms_blocks(blk_bms, dtype=torch.float32)

    v_mse_van = float(((v.float() - v_van) ** 2).mean().item())
    v_mse_bms = float(((v.float() - v_bms) ** 2).mean().item())
    k_mse_van = float(((k.float() - k_van) ** 2).mean().item())
    k_mse_bms = float(((k.float() - k_bms) ** 2).mean().item())

    # BMS dramatically cuts quantization MSE on DC-biased values (>20x) and keeps or improves DC-biased keys.
    assert v_mse_bms < v_mse_van * 0.05, f"expected >20x V MSE reduction: {v_mse_bms:.6f} vs {v_mse_van:.6f}"
    assert k_mse_bms <= k_mse_van * 1.01, f"expected BMS key MSE <= vanilla: {k_mse_bms:.6f} vs {k_mse_van:.6f}"


def test_vram_footprint_compression_geometry_and_64bit_page_offsets():
    # Qwen3.5-9B full-attention geometry: 8 full-attn layers, 4 KV heads, head_dim=256.
    cfg_v256 = KiviBmsConfig(block_size=64, value_group_size=None, bms_mean_bits=4, enable_bms=True)
    cfg_v64 = KiviBmsConfig(block_size=64, value_group_size=64, bms_mean_bits=4, enable_bms=True)

    comp_256 = compare_kv_formats(kv_heads=4, head_dim=256, num_layers=8, page_tokens=128, config=cfg_v256)
    comp_64 = compare_kv_formats(kv_heads=4, head_dim=256, num_layers=8, page_tokens=128, config=cfg_v64)

    assert comp_256["bf16"].bits_per_element == pytest.approx(16.0)
    assert comp_256["fp8"].compression_ratio_vs_bf16 == pytest.approx(2.0)
    assert comp_256["nvfp4"].compression_ratio_vs_bf16 == pytest.approx(16.0 / 4.5)
    # Full per-token value scale + SealKV INT4 BMS achieves ~4.74x (~3.38 bits/elem).
    assert 4.70 <= comp_256["kivi3_bms"].compression_ratio_vs_bf16 <= 4.76
    assert 3.35 <= comp_256["kivi3_bms"].bits_per_element <= 3.40
    # Per-group-64 value scale + SealKV INT4 BMS achieves ~4.49x (~3.56 bits/elem).
    assert 4.48 <= comp_64["kivi3_bms"].compression_ratio_vs_bf16 <= 4.50

    # Exact byte parity between actual packed tensors, kivi_bms_block_bytes, kivi_bms_page_specs, and parameters helper.
    for cfg in (cfg_v64, cfg_v256):
        k = torch.randn((2, 4, 128, 256), dtype=torch.bfloat16)
        v = torch.randn((2, 4, 128, 256), dtype=torch.bfloat16)
        blk = quantize_kivi_bms_blocks(k, v, cfg)
        per_block = kivi_bms_block_bytes(kv_heads=4, head_dim=256, config=cfg)
        assert per_block == kivi_bms_kv_block_bytes(
            kv_heads=4,
            head_dim=256,
            block_size=cfg.block_size,
            value_group_size=cfg.value_group_size,
            bms_mean_bits=cfg.bms_mean_bits,
            enable_bms=cfg.enable_bms,
        )
        assert blk.nbytes == 2 * 2 * per_block  # batch=2, num_blocks=2
        specs = kivi_bms_page_specs("layer3", page_tokens=128, kv_heads=4, head_dim=256, config=cfg)
        assert sum(shape[0] for _, shape in specs) == 2 * per_block

    # Amortization check (tau=49.38 * 1.454 rANS32 ~= 71.8x).
    amort = effective_pcie_offload_amortization(49.38, wire_compression_ratio=1.454)
    assert 71.5 <= amort <= 72.1

    # 64-bit page offset addressing beyond 2^31 and 2^32.
    stride = 65_536
    big_page = 100_000
    offset = paged_block_byte_offset(big_page, 1, blocks_per_page=2, block_stride_bytes=stride)
    assert offset > (1 << 32)
    assert offset == (big_page * 2 + 1) * stride

    with pytest.raises(ValueError, match="unsupported KV format"):
        kv_memory_geometry("int2", kv_heads=4, head_dim=256)  # type: ignore[arg-type]


def test_coda_verify_draft_logits_greedy_and_stochastic():
    vocab = 32
    gamma = 8
    gen = torch.Generator().manual_seed(123)
    target = torch.randn((gamma + 1, vocab), generator=gen) * 2.0
    exact_draft_tokens = torch.argmax(target[:gamma], dim=-1)

    # 1. Greedy exact match -> accepts all gamma + bonus token.
    res_all = coda_verify_draft_logits(exact_draft_tokens, target[:gamma], target, temperature=0.0)
    assert res_all.accepted_count == gamma
    assert res_all.all_accepted is True
    assert res_all.emitted_tokens.shape == (gamma + 1,)
    assert int(res_all.emitted_tokens[-1].item()) == int(torch.argmax(target[gamma]).item())
    assert res_all.mean_kl_full == pytest.approx(0.0, abs=1e-6)
    assert res_all.mean_kl_top_k == pytest.approx(0.0, abs=1e-6)

    # 2. Greedy mismatch at position 3 -> accepts 3, emits exact target correction at index 3.
    corrupted_tokens = exact_draft_tokens.clone()
    corrupted_tokens[3] = (corrupted_tokens[3] + 1) % vocab
    perturbed_draft = target[:gamma].clone()
    perturbed_draft[3] = -target[3]
    res_mid = coda_verify_draft_logits(corrupted_tokens, perturbed_draft, target, temperature=0.0)
    assert res_mid.accepted_count == 3
    assert res_mid.all_accepted is False
    assert res_mid.emitted_tokens.shape == (4,)
    assert res_mid.bonus_or_correction_token == int(torch.argmax(target[3]).item())
    assert res_mid.mean_kl_full > 0.0 and res_mid.mean_kl_top_k > 0.0

    # 3. Stochastic lossless rejection sampling with deterministic uniforms.
    res_stoch = coda_verify_draft_logits(
        exact_draft_tokens,
        target[:gamma],
        target,
        temperature=0.6,
        uniform_samples=torch.full((gamma,), 0.5),
        generator=torch.Generator().manual_seed(99),
    )
    assert res_stoch.accepted_count == gamma
    assert res_stoch.all_accepted is True
    assert res_stoch.emitted_tokens.shape == (gamma + 1,)

    # Force rejection at index 2 by setting draft prob >> target prob on corrupted token 2.
    draft_bad = target[:gamma].clone()
    draft_bad[2].fill_(-10.0)
    draft_bad[2, corrupted_tokens[3]] = 10.0  # Very high draft prob on a low-target-prob token.
    toks_bad = exact_draft_tokens.clone()
    toks_bad[2] = corrupted_tokens[3]
    res_rej = coda_verify_draft_logits(
        toks_bad,
        draft_bad,
        target,
        temperature=1.0,
        uniform_samples=torch.tensor([0.0, 0.0, 0.999, 0.0, 0.0, 0.0, 0.0, 0.0]),
        generator=torch.Generator().manual_seed(99),
    )
    assert res_rej.accepted_count == 2
    assert res_rej.all_accepted is False
    assert res_rej.emitted_tokens.shape == (3,)

    kl_f, kl_k = compute_logit_kl(target[:gamma], perturbed_draft, top_k=10)
    assert kl_f >= kl_k >= 0.0


def test_kivi_bms_parameters_validation_and_torch_free_import():
    # Verify parameters.py stays torch/CUDA-free.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.parameters import KiviBmsKvParameters, kivi_bms_kv_block_bytes;"
            " assert kivi_bms_kv_block_bytes(kv_heads=4, head_dim=256) == 58384;"
            " assert not {'torch', 'triton', 'transformers'} & set(sys.modules)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    # Explicit sub-flags without --kivi-bms-kv fail closed.
    disabled = KiviBmsKvParameters(enabled=False, block_size=64)
    ctx_bad = ParameterContext(explicit_flags=frozenset({"--kivi-bms-block-size"}))
    with pytest.raises(UsageError, match="requires --kivi-bms-kv"):
        disabled.validate(ctx_bad)

    enabled = KiviBmsKvParameters(enabled=True, block_size=64, residual_length=128, bms_mean_bits=16, value_group_size=128)
    ctx_ok = ParameterContext(explicit_flags=frozenset({"--kivi-bms-kv"}))
    enabled.validate(ctx_ok)
    repro = enabled.reproduction_args(ctx_ok)
    assert repro == [
        "--kivi-bms-kv",
        "--kivi-bms-residual-length", "128",
        "--kivi-bms-mean-bits", "16",
        "--kivi-bms-value-group-size", "128",
    ]
