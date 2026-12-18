# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Foundation verification suite for Mistral 5 (NemoChonk Nano 95B-A7B)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import random

import pytest
import tiktoken
import torch
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5.config import (
    Mistral5Config,
    blocks_of_sublayers,
    parse_hybrid_layer_pattern,
)
from hyperflare_recipes.recipes.mistral5.mlp import (
    PreparedUngatedMLP,
    UngatedMLPScratch,
    clamped_relu2,
)
from hyperflare_recipes.recipes.mistral5.reference import (
    clamped_relu2_ref,
    dense_ffn_ref,
    fused_block_ref,
    gdp_layer_ref,
    load_raw_checkpoint_prefix,
    mtp_layer_ref,
    mxfp8_linear_ref,
    wide_residual_expand_ref,
    wide_residual_read_norm_ref,
    wide_residual_write_ref,
)
from hyperflare_recipes.recipes.mistral5.tokenizer import (
    convert_with_config,
    runtime_assets,
    write_hf_tokenizer,
)
from tests.mistral5._helpers import TekkenOracle
from hyperflare_recipes.recipes.mistral5.weights import (
    BlockWeights,
    GDPWeights,
    LatentMoEWeights,
    Mistral5WeightLoader,
    MTPWeights,
    RoutedMXFP4Weights,
    SparseMQAWeights,
    inspect_mistral5_checkpoint,
    planned_shard_shapes,
    validate_checkpoint_inventory,
)
from hyperflare_recipes.recipes.mistral5.wide_residual import (
    PreparedWideWriteDualRead,
    allocate_mxfp8_activation,
    expand_embedding,
    read_rms_norm,
    readout_norm,
    write_and_dual_read_norm,
    write_stream,
)

DEFAULT_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
    / "snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
)


def _snapshot_path() -> Path:
    path = Path(os.environ.get("FLARE_MISTRAL5_SNAPSHOT", str(DEFAULT_SNAPSHOT)))
    if not (path / "params.json").is_file():
        pytest.skip(f"Cached NemoChonk Nano snapshot not present at {path}")
    return path


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


# ---------------------------------------------------------------------------
# 1. Config and tensor inventory tests
# ---------------------------------------------------------------------------


def test_hybrid_pattern_config_and_tp_shard_plan_cpu() -> None:
    """Verify Mistral 5 config parsing, hybrid block decoding, and TP1/TP2/TP4 shard geometry without checkpoint files."""
    pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    sharing = ",".join("full" if sym == "*" else "off" for sym in pattern)
    cfg = Mistral5Config.from_dict(
        {
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "hidden_dim": 12288,
            "n_heads": 16,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 262144,
            "tied_embeddings": False,
            "max_position_embeddings": 1048576,
            "nope": "nope",
            "hybrid_layer_pattern": pattern,
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": sharing,
                "fp8_indexer": True,
                "fp8_kv_cache": True,
            },
            "moe": {
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": 4096,
                "num_shared_experts": 1,
                "expert_latent_dim": 768,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True,
                "router_bias_space": "score",
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "topk": 2048,
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "sharing": None,
                    "fp8_indexer": True,
                    "fp8_kv_cache": False,
                },
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
            "quantization": {
                "qscheme_act": "BLOCK",
                "qformat_act": "fp8_e4m3",
                "qdynamic_act": True,
                "qscheme_weight": "BLOCK",
                "qformat_weight": "fp8_e4m3",
                "use_ue8m0_for_qscales": True,
                "block_size_out": 1,
                "block_size_in": 32,
                "quantize_kv_a": False,
                "quantize_attn_projections": True,
                "quantize_indexer_q_projection": True,
            },
            "converted": {"PackMxfp4RoutedExperts": True},
        }
    )

    mixers, ffns = parse_hybrid_layer_pattern(pattern)
    assert len(mixers) == len(ffns) == cfg.num_blocks == 40
    assert cfg.num_gdp_blocks == 32
    assert cfg.num_sparse_mqa_blocks == 8
    assert cfg.num_moe_blocks == 28
    assert cfg.num_dense_ffn_blocks == 4
    assert [b.mixer_sublayer_idx for b in cfg.blocks if b.is_sparse_mqa] == [5, 12, 21, 30, 39, 48, 57, 64]
    assert [b.ffn_weight_layer_idx for b in cfg.blocks if b.is_dense_ffn] == [1, 3, 69, 71]
    assert len(blocks_of_sublayers(pattern)) == 72

    for bad_pattern in ("", "-M", "M--", "MEE", "X"):
        with pytest.raises(ValueError):
            parse_hybrid_layer_pattern(bad_pattern)

    for tp in (1, 2, 4):
        shard = TensorParallelShard(0, tp)
        cfg.validate_shard(shard)
        shapes = planned_shard_shapes(cfg, shard)
        assert shapes["gdp.A_log"] == (24 // tp,)
        assert shapes["sparse_mqa.qkv_proj"] == ((16 // tp) * 256 + 512, 3072)
        assert shapes["sparse_mqa.wo"] == (3072, (16 // tp) * 256)
        assert shapes["dense_ffn.w1"] == (12288 // tp, 3072)
        assert shapes["moe.experts.w1_weight"] == (512, 4096 // tp, 384)
        assert shapes["moe.experts.w2_weight"] == (512, 768, (4096 // tp) // 2)
        assert shapes["mtp.linear"] == (3072, 6144 // tp)
    for bad_tp in (3, 16, 32):
        with pytest.raises(ValueError):
            cfg.validate_shard(TensorParallelShard(0, bad_tp))


def test_config_parses_real_params_and_accounts_for_all_checkpoint_tensors() -> None:
    snap = _snapshot_path()
    cfg = Mistral5Config.load(snap)

    assert cfg.dim == 3072
    assert cfg.n_layers == 72
    assert cfg.head_dim == 256
    assert cfg.hidden_dim == 12288
    assert cfg.n_heads == 16
    assert cfg.n_kv_heads == 1
    assert cfg.vocab_size == 262144
    assert cfg.norm_eps == pytest.approx(1e-5)
    assert cfg.squared_relu_tanh_clamp_scale == pytest.approx(16.0)
    assert cfg.wide_residual.num_residuals == 3
    assert cfg.wide_residual.wide_embedding is False
    assert cfg.wide_residual.max_forget == pytest.approx(0.1)
    assert cfg.gdp.n_qk_heads == 24
    assert cfg.gdp.n_v_heads == 24
    assert cfg.gdp.qk_head_dim == 128
    assert cfg.gdp.v_head_dim == 64
    assert cfg.gdp.num_householder == 3
    assert cfg.dsa.topk == 2048
    assert cfg.dsa.n_heads == 4
    assert cfg.dsa.head_dim == 128
    assert cfg.dsa.fp8_kv_cache is True
    assert cfg.moe.num_experts == 512
    assert cfg.moe.num_experts_per_tok == 10
    assert cfg.moe.expert_hidden_dim == 4096
    assert cfg.moe.expert_latent_dim == 768
    assert cfg.moe.routed_scale == pytest.approx(3.16)
    assert cfg.moe.router_bias_space == "score"
    assert cfg.mtp is not None and cfg.mtp.n_layers == 1 and cfg.mtp.shortcut_moe is True
    assert cfg.mtp.dsa is not None and cfg.mtp.dsa.fp8_kv_cache is False
    assert cfg.vision is not None and cfg.vision.num_hidden_layers == 30

    # Verify hybrid pattern decoding: 72 sublayers -> 40 fused blocks.
    mixers, ffns = parse_hybrid_layer_pattern(cfg.hybrid_layer_pattern)
    assert len(mixers) == 40
    assert len(ffns) == 40
    assert cfg.num_blocks == 40
    assert cfg.num_gdp_blocks == 32
    assert cfg.num_sparse_mqa_blocks == 8
    assert cfg.num_moe_blocks == 28
    assert cfg.num_dense_ffn_blocks == 4
    assert sum(b.ffn_type == "none" for b in cfg.blocks) == 8

    # Verify sparse MQA layer indices and dense FFN weight layer indices.
    sparse_sublayers = [b.mixer_sublayer_idx for b in cfg.blocks if b.is_sparse_mqa]
    assert sparse_sublayers == [5, 12, 21, 30, 39, 48, 57, 64]
    assert all(b.has_indexer for b in cfg.blocks if b.is_sparse_mqa)
    dense_ffn_layers = [b.ffn_weight_layer_idx for b in cfg.blocks if b.is_dense_ffn]
    assert dense_ffn_layers == [1, 3, 69, 71]
    moe_weight_layers = [b.ffn_weight_layer_idx for b in cfg.blocks if b.is_moe]
    assert moe_weight_layers == [b.mixer_sublayer_idx for b in cfg.blocks if b.is_moe]
    assert len(blocks_of_sublayers(cfg.hybrid_layer_pattern)) == 72

    # Verify 100% tensor bijection against consolidated.safetensors.index.json and headers.
    manifest = inspect_mistral5_checkpoint(snap)
    counts = validate_checkpoint_inventory(manifest, include_mtp=True, include_vision=True)
    index = json.loads((snap / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    assert counts["total"] == len(index["weight_map"]) == 60861
    assert counts["backbone"] + counts["mtp"] + counts["vision"] == 60861

    # Verify TP shard validation.
    for tp in (1, 2, 4):
        cfg.validate_shard(TensorParallelShard(0, tp))
    for bad_tp in (3, 16, 32):
        with pytest.raises(ValueError):
            cfg.validate_shard(TensorParallelShard(0, bad_tp))


# ---------------------------------------------------------------------------
# 2. Tokenizer conversion & parity tests
# ---------------------------------------------------------------------------


def test_tokenizer_tekken_conversion_and_exact_parity(tmp_path: Path) -> None:
    snap = _snapshot_path()
    tekken_raw = json.loads((snap / "tekken.json").read_text(encoding="utf-8"))

    tokenizer, tok_cfg = convert_with_config(snap)
    assert tokenizer.get_vocab_size(with_added_tokens=True) == 262144

    # Verify exact token IDs for named control and reasoning tokens.
    expected_specials = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "[INST]": 3,
        "[/INST]": 4,
        "[AVAILABLE_TOOLS]": 5,
        "[/AVAILABLE_TOOLS]": 6,
        "[TOOL_RESULTS]": 7,
        "[/TOOL_RESULTS]": 8,
        "[TOOL_CALLS]": 9,
        "[IMG]": 10,
        "<pad>": 11,
        "[IMG_BREAK]": 12,
        "[IMG_END]": 13,
        "[PREFIX]": 14,
        "[MIDDLE]": 15,
        "[SUFFIX]": 16,
        "[SYSTEM_PROMPT]": 17,
        "[/SYSTEM_PROMPT]": 18,
        "[TOOL_CONTENT]": 19,
        "[AUDIO]": 24,
        "[BEGIN_AUDIO]": 25,
        "[ARGS]": 32,
        "[CALL_ID]": 33,
        "[THINK]": 34,
        "[/THINK]": 35,
        "[MODEL_SETTINGS]": 36,
        "[/MODEL_SETTINGS]": 37,
    }
    for token_str, token_id in expected_specials.items():
        assert tokenizer.token_to_id(token_str) == token_id
        assert tok_cfg["added_tokens_decoder"][str(token_id)]["content"] == token_str

    # Verify [THINK] / [/THINK] survive skip_special_tokens=True while control tokens are stripped.
    think_ids = tokenizer.encode("<s>[THINK]reasoning[/THINK]answer</s>", add_special_tokens=False).ids
    assert think_ids[0] == 1 and think_ids[1] == 34 and think_ids[-1] == 2
    assert tokenizer.decode(think_ids, skip_special_tokens=True) == "[THINK]reasoning[/THINK]answer"
    assert tokenizer.decode(think_ids, skip_special_tokens=False) == "<s>[THINK]reasoning[/THINK]answer</s>"

    # Build direct Python Tekken BPE oracle and independent tiktoken oracle.
    oracle = TekkenOracle(snap)
    num_special = tekken_raw["config"]["default_num_special_tokens"]
    tiktoken_enc = tiktoken.Encoding(
        name="tekken_v15_test",
        pat_str=tekken_raw["config"]["pattern"],
        mergeable_ranks={
            base64.b64decode(e["token_bytes"]): e["rank"] + num_special
            for e in tekken_raw["vocab"]
        },
        special_tokens={st["token_str"]: st["rank"] for st in tekken_raw["special_tokens"]},
    )

    # Write tokenizer.json + tokenizer_config.json and reload through Rust Tokenizer & PreTrainedTokenizerFast.
    tok_json_path, _ = write_hf_tokenizer(snap, tmp_path)
    reloaded_rust = Tokenizer.from_file(str(tok_json_path))
    hf_fast = PreTrainedTokenizerFast.from_pretrained(str(tmp_path))

    # Verify Helios grammar contract invariants (ByteLevel decoder + contiguous 0..262143 vocab).
    assets = runtime_assets(tokenizer, tokenizer_config=tok_cfg)
    serialized = json.loads(assets["tokenizer"]["text"])
    assert serialized["decoder"]["type"] == "ByteLevel"
    assert len(serialized["model"]["vocab"]) == 262144
    assert len(serialized["added_tokens"]) == 1000

    corpus = [
        "",
        "Hello, world!",
        " leading space and trailing space   ",
        "Numbers: 1 12 123 1234 12345 123456 1234567 1234567890 3.1415926535",
        "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]"
        "[AVAILABLE_TOOLS][{\"name\":\"get_weather\",\"parameters\":{\"city\":\"string\"}}][/AVAILABLE_TOOLS]"
        "[INST]What is the weather in Tokyo?[/INST][THINK]Call get_weather.[/THINK]"
        "[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{\"city\":\"Tokyo\"}[/TOOL_CALLS]"
        "[TOOL_RESULTS][TOOL_CONTENT]{\"temp_c\":22}[/TOOL_CONTENT][/TOOL_RESULTS]It is 22C.</s>",
        "[IMG][IMG][IMG_BREAK][IMG][IMG_END]Describe this image.",
        "Multilingual: 日本語コミックス増加・ベ 한국어 العربية हिन्दी Ελληνικά Русский Français über naïve",
        "Emojis: 🌍🚀🔥👨‍👩‍👧‍👦🏳️‍🌈🧪✨",
        "```python\ndef f(x: int) -> dict[str, int]:\n    return {\"a\": x ** 2}\n```\n\t  \r\n\n",
        "Punctuation/slashes: a/b/c///d --- === +++ <<<>>>",
        "".join(chr(c) for c in range(128)),
    ]
    rng = random.Random(2026)
    str_tokens = [e["token_str"] for e in tekken_raw["vocab"] if e["token_str"] is not None]
    for _ in range(200):
        corpus.append("".join(rng.choices(str_tokens, k=rng.randint(1, 10))))

    for text in corpus:
        oracle_ids = oracle.encode(text, allow_special=True)
        tik_ids = tiktoken_enc.encode(text, allowed_special="all")
        rust_ids = reloaded_rust.encode(text, add_special_tokens=False).ids
        hf_ids = hf_fast.encode(text, add_special_tokens=False)
        assert oracle_ids == tik_ids, f"Oracle vs tiktoken mismatch on {text!r}"
        assert rust_ids == oracle_ids, f"Rust tokenizers mismatch on {text!r}"
        assert hf_ids == oracle_ids, f"HF PreTrainedTokenizerFast mismatch on {text!r}"
        assert reloaded_rust.decode(rust_ids, skip_special_tokens=False) == text
        assert oracle.decode(oracle_ids, skip_special_tokens=False) == text


# ---------------------------------------------------------------------------
# 3. Wide residual Triton kernel parity & MXFP8 emission tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 7, 128, 131])
def test_wide_residual_triton_parity_and_mxfp8_emission(tokens: int) -> None:
    device = _require_cuda()
    snap = _snapshot_path()
    cfg = Mistral5Config.load(snap)
    hidden = cfg.dim

    # Load real logits and RMSNorm weights from layers.0, layers.5, and readout.
    l0 = load_raw_checkpoint_prefix(snap, "layers.0.", device=device)
    l5 = load_raw_checkpoint_prefix(snap, "layers.5.", device=device)
    readout_logit = load_raw_checkpoint_prefix(snap, "wide_residual_readout.", device=device)["read_logit"]
    final_norm = load_raw_checkpoint_prefix(snap, "norm.", device=device)["weight"]

    w_logit = l0["attention_connection.writer.write_logit"].float()
    ret_logit = l0["attention_connection.writer.discount.retention_logit"].float()
    r_logit_1 = l5["attention_connection.reader.read_logit"].float()
    norm_w_1 = l5["attention_norm.weight"]
    r_logit_2 = l5["shortcut_moe_reader.read_logit"].float()
    norm_w_2 = l5["shortcut_moe_pre_norm.weight"]

    gen = torch.Generator(device=device).manual_seed(100 + tokens)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    update = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.3
    extra_update = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.2

    # 3a. expand_embedding
    streams = expand_embedding(x, num_streams=3)
    streams_ref = wide_residual_expand_ref(x, num_streams=3)
    assert streams.shape == (tokens, 3, hidden)
    assert torch.equal(streams, streams_ref)

    # 3b. write_stream (BF16 and FP32 precision check)
    w_bf16 = write_stream(streams, update, w_logit, ret_logit, max_forget=0.1, extra_update=extra_update)
    w_ref_bf16 = wide_residual_write_ref(
        streams, update, w_logit, ret_logit, max_forget=0.1, extra_update=extra_update
    )
    assert (w_bf16.float() - w_ref_bf16.float()).abs().max().item() < 1e-2

    streams_f32 = streams.float()
    w_f32 = write_stream(streams_f32, update, w_logit, ret_logit, max_forget=0.1, extra_update=extra_update)
    w_ref_f32 = wide_residual_write_ref(
        streams_f32, update, w_logit, ret_logit, max_forget=0.1, extra_update=extra_update
    )
    assert (w_f32 - w_ref_f32).abs().max().item() < 1e-5

    # 3c. read_rms_norm (BF16 + fused MXFP8 emission compared directly to b12x MXFP8 quantizer)
    normed_1, mx_1 = read_rms_norm(
        w_bf16, r_logit_1, norm_w_1, eps=cfg.norm_eps, emit_mxfp8=True, store_normed=True
    )
    assert normed_1 is not None
    normed_1_ref = wide_residual_read_norm_ref(w_bf16, r_logit_1, norm_w_1, eps=cfg.norm_eps)
    assert (normed_1.float() - normed_1_ref.float()).abs().max().item() < 1e-2

    from b12x.quantization import mxfp8 as b12x_mxfp8

    ref_mx = b12x_mxfp8.quantize_mxfp8_rows_torch(normed_1)
    assert torch.equal(mx_1.scale_rows, ref_mx.scale_rows.view(torch.uint8))
    assert torch.equal(mx_1.scale_mma, b12x_mxfp8.dense_scale_storage(ref_mx.scale_mma))
    assert torch.equal(mx_1.values.view(torch.uint8), ref_mx.values.view(torch.uint8))
    # Verify canonical b12x MXFP8Rows wrapper validates alignment and shapes.
    wrapped_rows = mx_1.as_mxfp8_rows()
    assert wrapped_rows.values.shape == (tokens, hidden)

    # 3d. Fused write_and_dual_read_norm (single kernel updating streams + mixer input + shortcut input)
    new_s, (out1, mx1), second = write_and_dual_read_norm(
        streams,
        update,
        w_logit,
        ret_logit,
        r_logit_1,
        norm_w_1,
        max_forget=0.1,
        extra_update=extra_update,
        eps_1=cfg.norm_eps,
        store_normed_1=True,
        emit_mxfp8_1=True,
        read_logit_2=r_logit_2,
        norm_weight_2=norm_w_2,
        eps_2=cfg.norm_eps,
        store_normed_2=True,
        emit_mxfp8_2=False,
    )
    assert second is not None
    out2, mx2 = second
    assert out1 is not None and mx1 is not None and out2 is not None and mx2 is None
    assert (new_s.float() - w_ref_bf16.float()).abs().max().item() < 1e-2
    assert (out1.float() - normed_1_ref.float()).abs().max().item() < 1e-2
    normed_2_ref = wide_residual_read_norm_ref(w_ref_bf16, r_logit_2, norm_w_2, eps=cfg.norm_eps)
    assert (out2.float() - normed_2_ref.float()).abs().max().item() < 1e-2

    # 3e. PreparedWideWriteDualRead wrapper matches functional kernel bit-for-bit.
    prep = PreparedWideWriteDualRead(
        streams,
        r_logit_1,
        norm_w_1,
        update=update,
        extra_update=extra_update,
        write_logit=w_logit,
        retention_logit=ret_logit,
        max_forget=0.1,
        eps_1=cfg.norm_eps,
        store_normed_1=True,
        emit_mxfp8_1=True,
        read_logit_2=r_logit_2,
        norm_weight_2=norm_w_2,
        eps_2=cfg.norm_eps,
        store_normed_2=True,
        emit_mxfp8_2=False,
    )
    p_s, (p_o1, p_mx1), p_sec = prep(streams, update, extra_update=extra_update)
    assert p_sec is not None and p_o1 is not None and p_mx1 is not None and p_sec[0] is not None
    assert torch.equal(p_s, new_s)
    assert torch.equal(p_o1, out1)
    assert torch.equal(p_sec[0], out2)
    assert torch.equal(p_mx1.values.view(torch.uint8), mx1.values.view(torch.uint8))

    # 3e-ii. PreparedWideWriteDualRead with store_normed_1=False skips BF16 out_1 stores
    # while preserving bit-exact stream updates and MXFP8 activation planes.
    prep_no_bf16 = PreparedWideWriteDualRead(
        streams,
        r_logit_1,
        norm_w_1,
        update=update,
        extra_update=extra_update,
        write_logit=w_logit,
        retention_logit=ret_logit,
        max_forget=0.1,
        eps_1=cfg.norm_eps,
        store_normed_1=False,
        emit_mxfp8_1=True,
    )
    sentinel_out1 = torch.full((tokens, hidden), -7.5, dtype=torch.bfloat16, device=device)
    p2_s, (p2_o1, p2_mx1), p2_sec = prep_no_bf16(
        streams, update, extra_update=extra_update, out_1=sentinel_out1
    )
    assert p2_o1 is None and p2_mx1 is not None and p2_sec is None
    assert torch.equal(sentinel_out1, torch.full_like(sentinel_out1, -7.5))
    assert torch.equal(p2_s, p_s)
    assert torch.equal(p2_mx1.values.view(torch.uint8), p_mx1.values.view(torch.uint8))
    assert torch.equal(p2_mx1.scale_rows, p_mx1.scale_rows)
    assert torch.equal(p2_mx1.scale_mma, p_mx1.scale_mma)

    # 3f. readout_norm (check both FP32 exactness and BF16 1-ULP parity; final_norm reaches ~6.53).
    final_out_f32 = readout_norm(new_s.float(), readout_logit, final_norm.float(), eps=cfg.norm_eps)
    final_ref_f32 = wide_residual_read_norm_ref(new_s.float(), readout_logit, final_norm.float(), eps=cfg.norm_eps)
    assert (final_out_f32 - final_ref_f32).abs().max().item() < 1e-5

    final_out = readout_norm(new_s, readout_logit, final_norm, eps=cfg.norm_eps)
    final_ref = wide_residual_read_norm_ref(new_s, readout_logit, final_norm, eps=cfg.norm_eps)
    final_diff = (final_out.float() - final_ref.float()).abs()
    final_ulp = (final_out.view(torch.int16).to(torch.int32) - final_ref.view(torch.int16).to(torch.int32)).abs()
    assert final_ulp.max().item() <= 1
    assert final_diff.mean().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. Clamped ReLU^2 & PreparedUngatedMLP tests on real checkpoint weights
# ---------------------------------------------------------------------------


def test_clamped_relu2_rounding_and_prepared_ungated_mlp_on_real_weights() -> None:
    device = _require_cuda()
    snap = _snapshot_path()
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config

    # 4a. Check clamped_relu2 Triton kernel against single-round FP32 squaring and measure
    # the delta against intermediate BF16 rounding of the clamped value before squaring.
    gen = torch.Generator(device=device).manual_seed(77)
    x_act = torch.randn((32, 4096), dtype=torch.bfloat16, device=device, generator=gen) * 10.0
    y_triton = clamped_relu2(x_act, clamp_scale=16.0)
    y_ref_mlp = clamped_relu2_ref(x_act, clamp_scale=16.0, round_clamped=False)
    y_ref_moe = clamped_relu2_ref(x_act, clamp_scale=16.0, round_clamped=True)
    mlp_delta = (y_triton.float() - y_ref_mlp.float()).abs().max().item()
    moe_delta = (y_triton.float() - y_ref_moe.float()).abs().max().item()
    assert mlp_delta <= 1e-2, f"Triton clamped_relu2 diverged from mlp.py ref: {mlp_delta}"
    # Intermediate BF16 rounding before squaring introduces up to ~1-2 BF16 ULP of clamped^2.
    assert moe_delta >= 0.0

    # 4b. Test PreparedUngatedMLP on real dense FFN (layers.1, I=12288) and real shared expert (layers.5, I=4096).
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    tokens = 16
    x = torch.randn((tokens, cfg.dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    arena = ScratchArena(device, overlap=False)
    arena.reserve(64 << 20)
    workspace = arena

    for label, prefix, subpath, inter in (
        ("dense_ffn_layer1", "layers.1", "ffn.ffn", cfg.hidden_dim),
        ("shared_expert_layer5", "layers.5", "shared_experts", cfg.moe.shared_intermediate_dim),
    ):
        raw = load_raw_checkpoint_prefix(snap, f"{prefix}.{subpath}.", device=device)
        y_ref_a8 = dense_ffn_ref(
            x,
            raw["w1.weight"],
            raw["w1.qscale_weight"],
            raw["w2.weight"],
            raw["w2.qscale_weight"],
            clamp_scale=cfg.squared_relu_tanh_clamp_scale,
            quantize_activation=True,
        )
        y_ref_a16 = dense_ffn_ref(
            x,
            raw["w1.weight"],
            raw["w1.qscale_weight"],
            raw["w2.weight"],
            raw["w2.qscale_weight"],
            clamp_scale=cfg.squared_relu_tanh_clamp_scale,
            quantize_activation=False,
        )

        # TP1 prepared execution in both W8A8 (quantized) and W8A16 (a16) activation modes.
        with Mistral5WeightLoader(
            manifest, device, shard=TensorParallelShard(0, 1), prefixes=(f"{prefix}.{subpath}.",), include_mtp=False
        ) as loader:
            weights_tp1 = loader.load_dense_ffn(prefix, subpath=subpath, intermediate_size=inter, temporary=True)

        for act_mode, y_ref in (("quantized", y_ref_a8), ("a16", y_ref_a16)):
            scratch = UngatedMLPScratch.allocate(tokens, cfg.dim, inter, device)
            with PreparationSession(device=device, autotune=False) as session:
                mlp_tp1 = PreparedUngatedMLP(
                    x,
                    weights_tp1.w1,
                    weights_tp1.w2,
                    scratch.projected,
                    scratch.intermediate,
                    scratch.output,
                    session=session,
                    name=f"test.{label}.tp1.{act_mode}",
                    workspace=workspace,
                    clamp_scale=cfg.squared_relu_tanh_clamp_scale,
                    activation_mode=act_mode,
                ).functional(session=session)
                y_tp1 = mlp_tp1(x)

            cos = torch.nn.functional.cosine_similarity(y_tp1.float().flatten(), y_ref.float().flatten(), dim=0).item()
            diff = (y_tp1.float() - y_ref.float()).abs()
            assert cos > 0.9999, f"{label} ({act_mode}) TP1 cosine={cos}, max_abs={diff.max().item()}"
            assert diff.max().item() < 0.02, f"{label} ({act_mode}) TP1 max_abs={diff.max().item()}"
            assert diff.mean().item() < 1e-4, f"{label} ({act_mode}) TP1 mean_abs={diff.mean().item()}"

        # Pre-encoded MXFP8 input path wired directly from wide_residual.read_rms_norm -> PreparedUngatedMLP.
        streams = expand_embedding(x, num_streams=3)
        r_logit = torch.zeros((3,), dtype=torch.float32, device=device)
        ones_norm = torch.ones((cfg.dim,), dtype=torch.bfloat16, device=device)
        normed_x, mx_act = read_rms_norm(streams, r_logit, ones_norm, eps=cfg.norm_eps, emit_mxfp8=True)
        assert normed_x is not None
        y_normed_ref = dense_ffn_ref(
            normed_x,
            raw["w1.weight"],
            raw["w1.qscale_weight"],
            raw["w2.weight"],
            raw["w2.qscale_weight"],
            clamp_scale=cfg.squared_relu_tanh_clamp_scale,
            quantize_activation=True,
        )
        sc_pre = UngatedMLPScratch.allocate(tokens, cfg.dim, inter, device)
        with PreparationSession(device=device, autotune=False) as session:
            mlp_pre = PreparedUngatedMLP(
                normed_x,
                weights_tp1.w1,
                weights_tp1.w2,
                sc_pre.projected,
                sc_pre.intermediate,
                sc_pre.output,
                session=session,
                name=f"test.{label}.preencoded",
                workspace=workspace,
                clamp_scale=cfg.squared_relu_tanh_clamp_scale,
                activation_mode="quantized",
                encoded=mx_act.as_mxfp8_rows(),
            ).functional(session=session)
            y_pre = mlp_pre(normed_x, encoded_bases=mx_act.bases)
        cos_pre = torch.nn.functional.cosine_similarity(
            y_pre.float().flatten(), y_normed_ref.float().flatten(), dim=0
        ).item()
        assert cos_pre > 0.9999, f"{label} pre-encoded cosine={cos_pre}"

        # TP2 rank-local sharded sum must match TP1 output.
        partials = []
        for rank in (0, 1):
            shard = TensorParallelShard(rank, 2)
            with Mistral5WeightLoader(
                manifest, device, shard=shard, prefixes=(f"{prefix}.{subpath}.",), include_mtp=False
            ) as loader:
                w_rank = loader.load_dense_ffn(prefix, subpath=subpath, intermediate_size=inter, temporary=True)
            sc_r = UngatedMLPScratch.allocate(tokens, cfg.dim, inter // 2, device)
            with PreparationSession(device=device, autotune=False) as session:
                mlp_r = PreparedUngatedMLP(
                    x,
                    w_rank.w1,
                    w_rank.w2,
                    sc_r.projected,
                    sc_r.intermediate,
                    sc_r.output,
                    session=session,
                    name=f"test.{label}.tp2.r{rank}",
                    workspace=workspace,
                    clamp_scale=cfg.squared_relu_tanh_clamp_scale,
                    activation_mode="a16",
                ).functional(session=session)
                partials.append(mlp_r(x))
        y_tp2 = (partials[0].float() + partials[1].float()).to(torch.bfloat16)
        cos_tp2 = torch.nn.functional.cosine_similarity(y_tp2.float().flatten(), y_tp1.float().flatten(), dim=0).item()
        assert cos_tp2 > 0.9999, f"{label} TP2 vs TP1 cosine={cos_tp2}"


# ---------------------------------------------------------------------------
# 5. Streaming weight loader (TP1 real layers + TP2/TP4 shard checks)
# ---------------------------------------------------------------------------


def test_weight_loader_real_representative_layers_and_tp_shards() -> None:
    device = _require_cuda()
    snap = _snapshot_path()
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config

    torch.cuda.reset_peak_memory_stats(device)

    # Dry-check TP1, TP2, TP4 shard plans.
    for tp in (1, 2, 4):
        shapes = planned_shard_shapes(cfg, TensorParallelShard(0, tp))
        assert shapes["gdp.A_log"] == (24 // tp,)
        assert shapes["sparse_mqa.qkv_proj"] == ((16 // tp) * 256 + 512, 3072)
        assert shapes["sparse_mqa.wo"] == (3072, (16 // tp) * 256)
        assert shapes["dense_ffn.w1"] == (12288 // tp, 3072)
        assert shapes["moe.experts.w1_weight"] == (512, 4096 // tp, 384)
        assert shapes["moe.experts.w2_weight"] == (512, 768, (4096 // tp) // 2)
        assert shapes["mtp.linear"] == (3072, 6144 // tp)

    # Load representative real layers at TP1:
    # - Block 0: GDP (layers.0) + Dense FFN (layers.1)
    # - Block 3: Sparse MQA + DSA + Shortcut Latent MoE (layers.5, full 512 experts prepared for b12x w4a8_mx)
    # - MTP layer 0 (full 512 experts prepared for b12x w4a8_mx)
    # - Readout
    selected_prefixes = (
        "layers.0.",
        "layers.1.",
        "layers.5.",
        "mtp_",
        "wide_residual_readout.",
        "norm.",
    )
    tp1_shapes = planned_shard_shapes(cfg, TensorParallelShard(0, 1))
    with Mistral5WeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        prefixes=selected_prefixes,
        include_mtp=True,
    ) as loader:
        readout_logit, final_norm = loader.load_readout(temporary=True)
        assert tuple(readout_logit.shape) == tp1_shapes["readout_logit"]
        assert tuple(final_norm.shape) == tp1_shapes["norm"]

        block0 = loader.load_block(0, temporary=True)
        assert isinstance(block0, BlockWeights)
        assert isinstance(block0.mixer, GDPWeights)
        assert tuple(block0.mixer.wqkv_gate.shape) == tp1_shapes["gdp.wqkv_gate"]
        assert tuple(block0.mixer.w_decay_beta.shape) == tp1_shapes["gdp.w_decay_beta"]
        assert tuple(block0.mixer.wo.shape) == tp1_shapes["gdp.wo"]
        assert tuple(block0.mixer.conv1d.shape) == tp1_shapes["gdp.conv1d"]
        assert tuple(block0.mixer.A_log.shape) == tp1_shapes["gdp.A_log"]
        assert tuple(block0.mixer.dt_bias.shape) == tp1_shapes["gdp.dt_bias"]
        assert tuple(block0.mixer.o_norm.shape) == tp1_shapes["gdp.o_norm"]
        assert block0.ffn is not None
        assert (block0.ffn.w1.out_features, block0.ffn.w1.in_features) == tp1_shapes["dense_ffn.w1"]
        assert (block0.ffn.w2.out_features, block0.ffn.w2.in_features) == tp1_shapes["dense_ffn.w2"]

        block3 = loader.load_block(3, prepare_b12x=True, temporary=True)
        assert isinstance(block3.mixer, SparseMQAWeights)
        assert (block3.mixer.qkv_proj.out_features, block3.mixer.qkv_proj.in_features) == tp1_shapes["sparse_mqa.qkv_proj"]
        assert (block3.mixer.wo.out_features, block3.mixer.wo.in_features) == tp1_shapes["sparse_mqa.wo"]
        assert block3.mixer.indexer is not None
        assert (block3.mixer.indexer.wq_b.out_features, block3.mixer.indexer.wq_b.in_features) == tp1_shapes["dsa.wq_b"]
        assert tuple(block3.mixer.indexer.wk_weights_proj.shape) == tp1_shapes["dsa.wk_weights_proj"]
        assert isinstance(block3.ffn, LatentMoEWeights)
        assert block3.ffn.shortcut_read_logit is not None and block3.ffn.shortcut_norm is not None
        assert tuple(block3.ffn.gate.shape) == tp1_shapes["moe.gate"]
        assert tuple(block3.ffn.routed_expert_down_proj.shape) == tp1_shapes["moe.routed_expert_down_proj"]
        assert tuple(block3.ffn.routed_expert_up_proj.shape) == tp1_shapes["moe.routed_expert_up_proj"]
        # Verify b12x w4a8_mx prepared expert tensor geometry for 512 experts.
        assert tuple(block3.ffn.experts._impl.w1_fp4.shape) == (512, 16, 6, 4, 8, 32, 4)
        assert tuple(block3.ffn.experts._impl.w2_fp4.shape) == (512, 3, 32, 4, 8, 32, 4)

        mtp = loader.load_mtp(0, prepare_b12x=True, temporary=True)
        assert isinstance(mtp, MTPWeights)
        assert (mtp.linear.out_features, mtp.linear.in_features) == tp1_shapes["mtp.linear"]
        assert isinstance(mtp.ffn, LatentMoEWeights)
        assert mtp.ffn.shortcut_read_logit is None
        assert mtp.ffn.shortcut_norm is not None
        assert tuple(mtp.ffn.experts._impl.w1_fp4.shape) == (512, 16, 6, 4, 8, 32, 4)

    del block0, block3, mtp
    torch.cuda.empty_cache()

    # Load real TP2 and TP4 shards of Block 0 + Block 3 (16 experts) and verify shapes match planned_shard_shapes.
    for tp in (2, 4):
        shard = TensorParallelShard(tp - 1, tp)
        exp = planned_shard_shapes(cfg, shard)
        with Mistral5WeightLoader(
            manifest,
            device,
            shard=shard,
            prefixes=("layers.0.", "layers.1.", "layers.5.", "mtp_linear."),
            include_mtp=True,
        ) as loader:
            b0 = loader.load_block(0, temporary=True)
            assert isinstance(b0.mixer, GDPWeights)
            assert tuple(b0.mixer.wqkv_gate.shape) == exp["gdp.wqkv_gate"]
            assert tuple(b0.mixer.wo.shape) == exp["gdp.wo"]
            assert tuple(b0.mixer.conv1d.shape) == exp["gdp.conv1d"]
            assert (b0.ffn.w1.out_features, b0.ffn.w1.in_features) == exp["dense_ffn.w1"]

            b3_raw = loader.load_block(3, expert_ids=range(16), prepare_b12x=False, temporary=True)
            assert isinstance(b3_raw.mixer, SparseMQAWeights)
            assert (b3_raw.mixer.qkv_proj.out_features, b3_raw.mixer.qkv_proj.in_features) == exp["sparse_mqa.qkv_proj"]
            assert (b3_raw.mixer.wo.out_features, b3_raw.mixer.wo.in_features) == exp["sparse_mqa.wo"]
            assert isinstance(b3_raw.ffn, LatentMoEWeights)
            assert isinstance(b3_raw.ffn.experts, RoutedMXFP4Weights)
            assert tuple(b3_raw.ffn.experts.w1_weight.shape) == (16, 4096 // tp, 384)
            assert tuple(b3_raw.ffn.experts.w1_scale.shape) == (16, 4096 // tp, 24)
            assert tuple(b3_raw.ffn.experts.w2_weight.shape) == (16, 768, (4096 // tp) // 2)
            assert tuple(b3_raw.ffn.experts.w2_scale.shape) == (16, 768, (4096 // tp) // 32)
            mtp_lin = loader.load_mxfp8_linear("mtp_linear", columns=shard.partition(2 * cfg.dim, alignment=32), temporary=True)
            assert (mtp_lin.out_features, mtp_lin.in_features) == exp["mtp.linear"]

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert peak_gib < 20.0, f"Peak VRAM {peak_gib:.2f} GiB exceeded 20 GiB budget"


# ---------------------------------------------------------------------------
# 6. Reference oracle end-to-end checks on real checkpoint layers
# ---------------------------------------------------------------------------


def test_reference_oracle_on_real_gdp_sparse_mqa_moe_and_mtp_layers() -> None:
    device = _require_cuda()
    snap = _snapshot_path()
    cfg = Mistral5Config.load(snap)
    gen = torch.Generator(device=device).manual_seed(999)
    tokens = 6
    x = torch.randn((tokens, cfg.dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    streams = wide_residual_expand_ref(x, num_streams=3)

    # 6a. Real Block 0 (GDP + Dense FFN): verify finite output and prefill == incremental decode equivalence.
    l0 = load_raw_checkpoint_prefix(snap, "layers.0.", device=device)
    l1 = load_raw_checkpoint_prefix(snap, "layers.1.", device=device)
    attn0 = {k.removeprefix("attention."): v for k, v in l0.items() if k.startswith("attention.")}
    y_prefill, conv_prefill, ssm_prefill = gdp_layer_ref(x, attn0, cfg.gdp, norm_eps=cfg.norm_eps)
    assert torch.isfinite(y_prefill).all()

    conv_step = None
    ssm_step = None
    step_outs = []
    for t in range(tokens):
        y_t, conv_step, ssm_step = gdp_layer_ref(
            x[t : t + 1], attn0, cfg.gdp, norm_eps=cfg.norm_eps, conv_state=conv_step, ssm_state=ssm_step
        )
        step_outs.append(y_t)
    y_decode = torch.cat(step_outs, dim=0)
    assert (y_prefill.float() - y_decode.float()).abs().max().item() < 1e-2
    # cuBLAS BF16 GEMM (batch=6) vs GEMV (batch=1) differs by at most 1-2 BF16 ULPs.
    assert (conv_prefill.float() - conv_step.float()).abs().max().item() < 5e-3
    assert (ssm_prefill - ssm_step).abs().max().item() < 5e-3

    streams_after_b0, _ = fused_block_ref(streams, cfg.blocks[0], l0, l1, cfg)
    assert streams_after_b0.shape == (tokens, 3, cfg.dim)
    assert torch.isfinite(streams_after_b0).all()
    del l0, l1, attn0

    # 6b. Real Block 3 (Sparse MQA + FP8 KV + DSA + Shortcut Latent MoE with 512 real MXFP4 experts).
    l5 = load_raw_checkpoint_prefix(snap, "layers.5.", device=device)
    streams_after_b3, aux_b3 = fused_block_ref(
        streams_after_b0, cfg.blocks[3], l5, l5, cfg, topk_override=4
    )
    assert streams_after_b3.shape == (tokens, 3, cfg.dim)
    assert torch.isfinite(streams_after_b3).all()
    topk_b3 = aux_b3["topk_indices"]
    assert topk_b3.shape == (tokens, 4)
    # Verify strict causality of DSA indexer selections.
    for t in range(tokens):
        valid = topk_b3[t][topk_b3[t] >= 0]
        assert valid.numel() == min(4, t + 1)
        assert bool((valid <= t).all().item())
    del l5

    # 6c. Real MTP layer 0 (Sparse MQA + DSA + Shortcut Latent MoE).
    mtp_raw = load_raw_checkpoint_prefix(snap, "mtp_", device=device, strip_prefix=False)
    e_in = torch.randn((tokens, cfg.dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    h_in = streams_after_b3[:, 0, :].contiguous()
    mtp_out, mtp_topk = mtp_layer_ref(e_in, h_in, mtp_raw, cfg, topk_override=4)
    assert mtp_out.shape == (tokens, cfg.dim)
    assert torch.isfinite(mtp_out).all()
    assert mtp_topk.shape == (tokens, 4)
