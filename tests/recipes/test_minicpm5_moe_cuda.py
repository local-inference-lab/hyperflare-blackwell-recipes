# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA numerical parity, 160-expert graph capture, and CoreStorage 44-bit VA export tests for MiniCPM5-15B-A2.5B."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit FLARE_RUN_CUDA_TESTS=1 GPU assignment required",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FLARE_CACHE_HUB = Path.home() / ".cache/huggingface/hub"


def _tiny_raw_config(*, num_experts: int = 20, top_k: int = 4) -> dict:
    return {
        "architectures": ["MiniCPM5MoEForCausalLM"],
        "model_type": "minicpm5_moe",
        "attention_bias": False,
        "bos_token_id": 0,
        "eos_token_id": [1, 2],
        "pad_token_id": 1,
        "first_k_dense_replace": 1,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 256,
        "intermediate_size": 512,
        "max_position_embeddings": 524288,
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "moe_intermediate_size": 128,
        "n_group": 1,
        "n_routed_experts": num_experts,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 4,
        "num_experts_per_tok": top_k,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5_000_000.0,
        "routed_scaling_factor": 3.66,
        "tie_word_embeddings": False,
        "topk_group": 1,
        "use_gated_attention": True,
        "vocab_size": 512,
    }


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def _ref_minicpm5_moe_forward(
    x: torch.Tensor,
    *,
    router_w: torch.Tensor,
    correction: torch.Tensor,
    shared_gu: torch.Tensor,
    shared_down: torch.Tensor,
    experts_gu: torch.Tensor,
    experts_down: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 3.66,
) -> torch.Tensor:
    logits = F.linear(x.float(), router_w.float())
    scores = logits.sigmoid()
    scores_for_choice = scores + correction.float()
    topk_indices = torch.topk(scores_for_choice, k=top_k, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_indices)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weights = topk_weights * routed_scaling_factor

    routed = torch.zeros_like(x)
    num_experts = experts_gu.shape[0]
    for e in range(num_experts):
        tok_idx, k_pos = torch.where(topk_indices == e)
        if tok_idx.numel() == 0:
            continue
        gate, up = F.linear(x[tok_idx], experts_gu[e]).chunk(2, dim=-1)
        cur = F.linear(F.silu(gate) * up, experts_down[e])
        cur = (cur.float() * topk_weights[tok_idx, k_pos, None]).to(x.dtype)
        routed.index_add_(0, tok_idx, cur)

    sh_gate, sh_up = F.linear(x, shared_gu).chunk(2, dim=-1)
    shared = F.linear(F.silu(sh_gate) * sh_up, shared_down)
    return routed + shared


def _ref_full_model_logits(tensors: dict[str, torch.Tensor], raw: dict, token_ids: torch.Tensor) -> torch.Tensor:
    """Reference eager MiniCPM5MoeForCausalLM forward matching transformers modeling_minicpm5_moe.py."""
    device = token_ids.device
    heads = raw["num_attention_heads"]
    kv_heads = raw["num_key_value_heads"]
    groups = heads // kv_heads
    dim = raw["head_dim"]
    eps = raw["rms_norm_eps"]
    seq_len = int(token_ids.shape[0])

    x = tensors["model.embed_tokens.weight"][token_ids]
    inv_freq = 1.0 / (raw["rope_theta"] ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    freqs = torch.arange(seq_len, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().bfloat16().unsqueeze(1)
    sin = emb.sin().bfloat16().unsqueeze(1)
    causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1)

    for idx in range(raw["num_hidden_layers"]):
        lp = f"model.layers.{idx}"
        normed = _ref_rmsnorm(x, tensors[f"{lp}.input_layernorm.weight"], eps)
        qg = F.linear(normed, tensors[f"{lp}.self_attn.q_proj.weight"]).view(seq_len, heads, 2 * dim)
        q, gate = qg.chunk(2, dim=-1)
        k = F.linear(normed, tensors[f"{lp}.self_attn.k_proj.weight"]).view(seq_len, kv_heads, dim)
        v = F.linear(normed, tensors[f"{lp}.self_attn.v_proj.weight"]).view(seq_len, kv_heads, dim)

        half = dim // 2
        q_rot = (q * cos) + (torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin)
        k_rot = (k * cos) + (torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin)

        qh = q_rot.transpose(0, 1)
        kh = k_rot.transpose(0, 1).repeat_interleave(groups, dim=0)
        vh = v.transpose(0, 1).repeat_interleave(groups, dim=0)
        scores = torch.matmul(qh, kh.transpose(1, 2)) * (dim**-0.5) + causal_mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(torch.bfloat16)
        attn_out = torch.matmul(probs, vh).transpose(0, 1).reshape(seq_len, heads * dim)
        attn_out = attn_out * gate.reshape(seq_len, heads * dim).sigmoid()
        x = x + F.linear(attn_out, tensors[f"{lp}.self_attn.o_proj.weight"])

        normed2 = _ref_rmsnorm(x, tensors[f"{lp}.post_attention_layernorm.weight"], eps)
        mp = f"{lp}.mlp"
        if raw["mlp_layer_types"][idx] == "dense":
            g = F.linear(normed2, tensors[f"{mp}.gate_proj.weight"])
            u = F.linear(normed2, tensors[f"{mp}.up_proj.weight"])
            ffn_out = F.linear(F.silu(g) * u, tensors[f"{mp}.down_proj.weight"])
        else:
            num_exp = raw["n_routed_experts"]
            exp_gu = torch.stack(
                [
                    torch.cat((tensors[f"{mp}.experts.{e}.gate_proj.weight"], tensors[f"{mp}.experts.{e}.up_proj.weight"]), dim=0)
                    for e in range(num_exp)
                ],
                dim=0,
            )
            exp_dn = torch.stack([tensors[f"{mp}.experts.{e}.down_proj.weight"] for e in range(num_exp)], dim=0)
            sh_gu = torch.cat(
                (tensors[f"{mp}.shared_experts.gate_proj.weight"], tensors[f"{mp}.shared_experts.up_proj.weight"]),
                dim=0,
            )
            ffn_out = _ref_minicpm5_moe_forward(
                normed2,
                router_w=tensors[f"{mp}.gate.weight"],
                correction=tensors[f"{mp}.gate.e_score_correction_bias"],
                shared_gu=sh_gu,
                shared_down=tensors[f"{mp}.shared_experts.down_proj.weight"],
                experts_gu=exp_gu,
                experts_down=exp_dn,
                top_k=raw["num_experts_per_tok"],
                norm_topk_prob=raw["norm_topk_prob"],
                routed_scaling_factor=raw["routed_scaling_factor"],
            )
        x = x + ffn_out

    final = _ref_rmsnorm(x, tensors["model.norm.weight"], eps)
    return F.linear(final, tensors["lm_head.weight"])


def _write_tiny_checkpoint(directory: Path, raw_cfg: dict, *, seed: int = 20261230):
    from safetensors.torch import save_file
    from hyperflare_recipes.recipes import resolve

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    (directory / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 0, "eos_token_id": [1, 2], "pad_token_id": 1}),
        encoding="utf-8",
    )

    hub = Path(os.environ.get("HF_HUB_CACHE", str(FLARE_CACHE_HUB)))
    snap = resolve("minicpm5-15b-a2.5b").snapshot(hub)
    if (snap / "tokenizer.json").is_file():
        for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            (directory / fname).symlink_to(snap / fname)

    g = torch.Generator(device="cpu").manual_seed(seed)
    hidden = raw_cfg["hidden_size"]
    heads = raw_cfg["num_attention_heads"]
    kv_heads = raw_cfg["num_key_value_heads"]
    dim = raw_cfg["head_dim"]
    inter = raw_cfg["intermediate_size"]
    moe_inter = raw_cfg["moe_intermediate_size"]
    num_exp = raw_cfg["n_routed_experts"]
    vocab = raw_cfg["vocab_size"]

    def bf16_norm(shape, scale: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16).contiguous()

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": bf16_norm((vocab, hidden), 0.03),
        "model.norm.weight": (1.0 + bf16_norm((hidden,), 0.05)).contiguous(),
        "lm_head.weight": bf16_norm((vocab, hidden), 0.02),
    }
    tensors["model.embed_tokens.weight"][:, :4] += torch.tensor([1.4, -1.4, 1.1, -1.1], dtype=torch.bfloat16)

    for idx in range(raw_cfg["num_hidden_layers"]):
        lp = f"model.layers.{idx}"
        tensors[f"{lp}.input_layernorm.weight"] = (1.0 + bf16_norm((hidden,), 0.05)).contiguous()
        tensors[f"{lp}.post_attention_layernorm.weight"] = (1.0 + bf16_norm((hidden,), 0.05)).contiguous()
        tensors[f"{lp}.self_attn.q_proj.weight"] = bf16_norm((2 * heads * dim, hidden))
        tensors[f"{lp}.self_attn.k_proj.weight"] = bf16_norm((kv_heads * dim, hidden))
        tensors[f"{lp}.self_attn.v_proj.weight"] = bf16_norm((kv_heads * dim, hidden))
        tensors[f"{lp}.self_attn.o_proj.weight"] = bf16_norm((hidden, heads * dim))

        mp = f"{lp}.mlp"
        if raw_cfg["mlp_layer_types"][idx] == "dense":
            tensors[f"{mp}.gate_proj.weight"] = bf16_norm((inter, hidden))
            tensors[f"{mp}.up_proj.weight"] = bf16_norm((inter, hidden))
            tensors[f"{mp}.down_proj.weight"] = bf16_norm((hidden, inter))
        else:
            rw = bf16_norm((num_exp, hidden), 0.02)
            for e in range(num_exp):
                rw[e, e % 4] += 0.7 - 0.08 * (e // 4)
            tensors[f"{mp}.gate.weight"] = rw.contiguous()
            tensors[f"{mp}.gate.e_score_correction_bias"] = torch.linspace(
                -0.15, 0.15, num_exp, dtype=torch.float32
            ).contiguous()
            tensors[f"{mp}.shared_experts.gate_proj.weight"] = bf16_norm((moe_inter, hidden))
            tensors[f"{mp}.shared_experts.up_proj.weight"] = bf16_norm((moe_inter, hidden))
            tensors[f"{mp}.shared_experts.down_proj.weight"] = bf16_norm((hidden, moe_inter))
            for e in range(num_exp):
                tensors[f"{mp}.experts.{e}.gate_proj.weight"] = bf16_norm((moe_inter, hidden))
                tensors[f"{mp}.experts.{e}.up_proj.weight"] = bf16_norm((moe_inter, hidden))
                tensors[f"{mp}.experts.{e}.down_proj.weight"] = bf16_norm((hidden, moe_inter))

    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(directory / shard_name))
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": dict.fromkeys(tensors, shard_name)}, indent=2),
        encoding="utf-8",
    )
    return tensors


class _MoeCaptureForward:
    def __init__(self, moe, x_buf: torch.Tensor, valid_buf: torch.Tensor, out_buf: torch.Tensor):
        self.moe = moe
        self.x_buf = x_buf
        self.valid_buf = valid_buf
        self.out_buf = out_buf

    def __call__(self) -> None:
        self.out_buf.copy_(self.moe(self.x_buf, num_valid_tokens=self.valid_buf))


@pytest.mark.parametrize("tokens,valid_count", [(1, 1), (1, 0), (29, 29), (29, 13)])
@torch.no_grad()
def test_non_power_of_two_160_expert_moe_matches_reference_and_cuda_graph_replay(tokens: int, valid_count: int):
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.minicpm5_moe.config import ModelConfig
    from hyperflare_recipes.recipes.minicpm5_moe.moe import (
        BF16ExpertWeights,
        MiniCPM5MoeScratch,
        MiniCPM5MoeWeights,
        PreparedMiniCPM5Moe,
    )
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(20261230 + tokens * 10 + valid_count)

    # Exercise exact 160-expert non-power-of-two top-16 sigmoid + correction-bias routing.
    raw = _tiny_raw_config(num_experts=160, top_k=16)
    config = ModelConfig.from_dict(raw)
    hidden = config.hidden
    moe_inter = config.moe_intermediate

    router_w = (torch.randn((160, hidden), device=device, dtype=torch.bfloat16) * 0.05).contiguous()
    router_w[:, 0] += torch.linspace(-0.4, 0.4, 160, device=device, dtype=torch.bfloat16)
    correction = torch.linspace(-0.2, 0.2, 160, device=device, dtype=torch.float32).contiguous()
    shared_gu = (torch.randn((2 * moe_inter, hidden), device=device, dtype=torch.bfloat16) * 0.04).contiguous()
    shared_down = (torch.randn((hidden, moe_inter), device=device, dtype=torch.bfloat16) * 0.04).contiguous()
    experts_gu = (torch.randn((160, 2 * moe_inter, hidden), device=device, dtype=torch.bfloat16) * 0.04).contiguous()
    experts_down = (torch.randn((160, hidden, moe_inter), device=device, dtype=torch.bfloat16) * 0.04).contiguous()

    moe_weights = MiniCPM5MoeWeights(
        router=router_w,
        correction=correction,
        shared=MLPWeights(gate_up=shared_gu, down=shared_down),
        experts=BF16ExpertWeights(gate_up=experts_gu, down=experts_down),
    )

    x_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    valid_buf = torch.tensor([valid_count], dtype=torch.int32, device=device)
    out_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    scratch = MiniCPM5MoeScratch.allocate(tokens, config, device)
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        tuning_replica=None,
        native_dense_activations=False,
        lock_gpu_clocks=False,
        device=device,
        checkpoint=f"test-minicpm5-moe-160-{tokens}-{valid_count}",
        workload_schema="minicpm5_moe_test",
        numerical_policy="default",
        coordinator=None,
        headroom_bytes=128 << 20,
    ) as session:
        session.register_scratch(arena)
        moe = PreparedMiniCPM5Moe(
            x_buf,
            moe_weights,
            config,
            scratch,
            session=session,
            name="moe160",
            workspace=arena,
            num_valid_tokens=valid_buf,
        ).functional(session=session)
        del scratch
        session.tune(show_progress=False)
        arena.release_preparation()

        forward = _MoeCaptureForward(moe, x_buf, valid_buf, out_buf)
        kind = "decode" if tokens == 1 else "prefill"
        gname = "decode1" if tokens == 1 else f"prefill{tokens}"
        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle()
        graphs, _compiled = capture_forwards(
            {gname: forward},
            {gname: GraphSignature(kind, 1, tokens, ("x", "valid"), speculation_enabled=False)},
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=None,
            coordinator=None,
            compile_decoder=True,
            progress=None,
            cache_root=None,
            retain_graphs=True,
            compile_kinds=("prefill", "decode"),
        )
        session.freeze()

        x_test = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device) * 0.5
        x_buf.copy_(x_test)
        valid_buf.fill_(valid_count)
        out_buf.fill_(float("nan"))
        arena.tensor.zero_()
        graphs[gname].replay()
        torch.cuda.synchronize(device)

        if valid_count > 0:
            ref = _ref_minicpm5_moe_forward(
                x_test[:valid_count],
                router_w=router_w,
                correction=correction,
                shared_gu=shared_gu,
                shared_down=shared_down,
                experts_gu=experts_gu,
                experts_down=experts_down,
                top_k=16,
            )
            cos = F.cosine_similarity(out_buf[:valid_count].float(), ref.float(), dim=-1).min().item()
            assert cos > 0.999, f"160-expert MoE cosine similarity {cos} below 0.999"
            torch.testing.assert_close(out_buf[:valid_count], ref, atol=2e-2, rtol=2e-2)
        if valid_count < tokens:
            sh_gate, sh_up = F.linear(x_test[valid_count:], shared_gu).chunk(2, dim=-1)
            shared_only = F.linear(F.silu(sh_gate) * sh_up, shared_down)
            torch.testing.assert_close(out_buf[valid_count:], shared_only, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "kv_cache_dtype,online_mxfp8,expert_quantization,min_cos",
    [
        ("bf16", False, None, 0.999),
        ("fp8", False, None, 0.99),
        ("fp8", True, "nvfp4", 0.95),
    ],
)
@torch.no_grad()
def test_multilayer_decoder_prefill_and_decode_parity(
    tmp_path: Path,
    kv_cache_dtype: str,
    online_mxfp8: bool,
    expert_quantization: str | None,
    min_cos: float,
):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.minicpm5_moe.config import ModelConfig
    from hyperflare_recipes.recipes.minicpm5_moe.decoder import PreparedDecoder, Scratch
    from hyperflare_recipes.recipes.minicpm5_moe.pool import ContinuationPool
    from hyperflare_recipes.recipes.minicpm5_moe.weights import ModelWeights
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    ckpt_dir = tmp_path / f"ckpt_{kv_cache_dtype}_{int(online_mxfp8)}_{expert_quantization}"
    raw = _tiny_raw_config(num_experts=20, top_k=4)
    tensors_cpu = _write_tiny_checkpoint(ckpt_dir, raw)
    tensors_gpu = {k: v.to(device=device) for k, v in tensors_cpu.items()}

    prompt_len = 160  # crosses 128-token page boundary + 1 decode step
    torch.manual_seed(7171)
    full_ids = torch.randint(3, raw["vocab_size"], (prompt_len + 1,), device=device, dtype=torch.int64)
    ref_logits = _ref_full_model_logits(tensors_gpu, raw, full_ids)

    manifest = inspect_indexed_checkpoint(ckpt_dir)
    cfg = ModelConfig.load(ckpt_dir, kv_cache_dtype=kv_cache_dtype)
    weights = ModelWeights.load(
        manifest,
        device,
        online_mxfp8=online_mxfp8,
        expert_quantization=expert_quantization,
        config=cfg,
    )
    pool = ContinuationPool.for_model(cfg, 4, 8, device)
    pool.clear_for_preparation()
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        compile_workers=1,
        autotune_effort="off",
        tuning_replica=None,
        native_dense_activations=False,
        lock_gpu_clocks=False,
        device=device,
        checkpoint=f"test-dec-{kv_cache_dtype}-{int(online_mxfp8)}-{expert_quantization}",
        workload_schema="minicpm5_moe_dec_test",
        numerical_policy="default",
        coordinator=None,
        headroom_bytes=128 << 20,
    ) as session:
        session.register_scratch(arena)
        p_meta = Metadata.allocate(256, 1, 8, device)
        p_scratch = Scratch.allocate(256, 1, cfg, device)
        p_dec = PreparedDecoder(
            weights,
            p_scratch,
            p_meta,
            pool,
            mode="prefill",
            session=session,
            name="prefill256",
            workspace=arena,
            sample=True,
        )
        d_meta = Metadata.allocate(2, 2, 8, device)
        d_scratch = Scratch.allocate(2, 2, cfg, device)
        d_dec = PreparedDecoder(
            weights,
            d_scratch,
            d_meta,
            pool,
            mode="decode",
            session=session,
            name="decode2",
            workspace=arena,
            sample=True,
        )
        p_dec.release_outputs()
        d_dec.release_outputs()
        del p_scratch, d_scratch
        session.tune(show_progress=False)
        arena.release_preparation()
        session.freeze()

        pool.clear_for_preparation()
        pages = torch.arange(8, device=device, dtype=torch.int32).unsqueeze(0)

        mp = Metadata.allocate(256, 1, 8, device)
        mp.token_ids.zero_()
        mp.token_ids[:prompt_len].copy_(full_ids[:prompt_len].to(mp.token_ids.dtype))
        mp.positions.fill_(-1)
        mp.positions[:prompt_len].copy_(torch.arange(prompt_len, device=device, dtype=torch.int64))
        mp.starts.fill_(0)
        mp.lengths.fill_(prompt_len)
        mp.state_rows.fill_(1)
        mp.sample_indices.fill_(prompt_len - 1)
        mp.query_start_loc.copy_(torch.tensor([0, prompt_len], device=device, dtype=torch.int32))
        mp.live_counts.copy_(torch.tensor([prompt_len, 1], device=device, dtype=torch.int32))
        mp.page_table.copy_(pages)

        _, prefill_logits, _, _ = p_dec(mp)
        cos_prefill = F.cosine_similarity(prefill_logits[0].float(), ref_logits[prompt_len - 1].float(), dim=0).item()
        assert cos_prefill > min_cos, f"prefill cosine similarity {cos_prefill} below {min_cos}"

        # Decode 1 token at position 160 in row 0 with inactive row 1.
        md = Metadata.allocate(2, 2, 8, device)
        md.token_ids.zero_()
        md.token_ids[0] = full_ids[prompt_len].to(md.token_ids.dtype)
        md.positions.copy_(torch.tensor([prompt_len, -1], device=device, dtype=torch.int64))
        md.starts.copy_(torch.tensor([prompt_len, 0], device=device, dtype=torch.int32))
        md.lengths.copy_(torch.tensor([1, 0], device=device, dtype=torch.int32))
        md.state_rows.copy_(torch.tensor([1, 0], device=device, dtype=torch.int64))
        md.sample_indices.copy_(torch.tensor([0, 0], device=device, dtype=torch.int64))
        md.query_start_loc.copy_(torch.tensor([0, 1, 1], device=device, dtype=torch.int32))
        md.live_counts.copy_(torch.tensor([1, 1], device=device, dtype=torch.int32))
        md.page_table.zero_()
        md.page_table[0].copy_(pages[0])

        _, decode_logits, _, _ = d_dec(md)
        cos_decode = F.cosine_similarity(decode_logits[0].float(), ref_logits[prompt_len].float(), dim=0).item()
        assert cos_decode > min_cos, f"decode cosine similarity {cos_decode} below {min_cos}"


def test_core_storage_44bit_export_and_flare_inspect(tmp_path: Path):
    import ignition

    ckpt_dir = tmp_path / "mini_ckpt"
    raw = _tiny_raw_config(num_experts=20, top_k=4)
    _write_tiny_checkpoint(ckpt_dir, raw, seed=777)
    if not (ckpt_dir / "tokenizer.json").is_file():
        pytest.skip("openbmb/MiniCPM5-15B-A2.5B snapshot is not cached locally")
    core_dir = tmp_path / "exported_core"
    ignition_root = Path(ignition.__file__).resolve().parents[1]
    flare_override = os.environ.get("FLARE_CLI_BIN")
    flare_bin = (
        Path(flare_override)
        if flare_override
        else ignition_root / "flare-cli" / "target" / "release" / "flare"
    )
    if not flare_bin.is_file():
        pytest.skip(f"requires release flare binary at {flare_bin}")

    script = f"""
from dataclasses import replace
import json
from pathlib import Path
import struct
import subprocess
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from hyperflare_recipes.recipes.minicpm5_moe.bootstrap import PreparationConfig, prepare as prepare_model
from hyperflare_recipes.recipes.minicpm5_moe.recipe import RECIPE
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
from ignition.preparation.rebuild_manifest import rebuild_weights_metadata

ckpt_dir = Path({str(ckpt_dir)!r})
core_dir = Path({str(core_dir)!r})
cache_dir = Path({str(tmp_path / "export_cache")!r})
staging_dir = Path({str(tmp_path / "staging")!r})
staging_dir.mkdir(parents=True, exist_ok=True)
prep_cfg = PreparationConfig(
    parameters=replace(
        RECIPE.parameters,
        max_concurrency=2,
        prefill_chunk=256,
        autotune_effort="off",
        compile_workers=4,
    ),
    device=0,
    context=1024,
    snapshot_budget_bytes=32 << 20,
    headroom_bytes=256 << 20,
    retain_graphs=True,
    kernel_cache=Path({str(tmp_path / "kernels")!r}),
)
pub = Publisher(
    Ed25519PrivateKey.from_private_bytes(bytes([23]) * 32),
    "local-development",
    "local-development",
    development=True,
)
options = dict(
    model_id="mini-minicpm5-moe",
    served_names=["MiniCPM5-15B-A2.5B"],
    reserve_bytes=0,
    queue_capacity=8,
    frontend_workers=2,
    max_body_bytes=32 << 20,
    context_hint="miniature test core",
    capacity_hint="--max-concurrency sets the request limit",
)
recorder = ModuleImages()
with export_options(cache_dir), recorder:
    torch.cuda.set_device(0)
    storage = CoreStorage(world=1)
    with storage:
        prepared = prepare_model(ckpt_dir, prep_cfg, progress=None, core_storage=storage)
        catalog = rebuild_weights_metadata(prepared.rebuild_weights)
        assert catalog["unavailable"] == [], catalog["unavailable"]
        export_core(
            prepared,
            recorder,
            storage,
            core_dir,
            options=options,
            publisher=pub,
            staging=staging_dir,
        )

primary = core_dir / "model.safetensors"
assert primary.is_file()
with primary.open("rb") as fh:
    hlen, = struct.unpack("<Q", fh.read(8))
    primary_header = json.loads(fh.read(hlen))
tensor_keys = [k for k in primary_header if k != "__metadata__"]
assert "flare.manifest" in tensor_keys, tensor_keys
assert all(k.startswith(("flare.", "frontend.", "align.")) for k in tensor_keys), tensor_keys

pub_keys_path = Path({str(tmp_path / "publisher-keys.json")!r})
pub_keys_path.write_text(json.dumps([dict(
    public_key=list(pub.public_key),
    name="Local development signer",
    namespace="local-development",
    development=True,
)]))
trust_path = Path({str(tmp_path / "trust.toml")!r})
trust_path.write_text(
    f'[[trusted]]\\nfingerprint = "{{pub.fingerprint.hex()}}"\\n'
    f'namespace = "local-development"\\npublic_key = "{{pub.public_key.hex()}}"\\n'
    f'name = "Local development signer"\\nidentity = "profile"\\n'
)
inspected = json.loads(subprocess.check_output([
    {str(flare_bin)!r}, "inspect", str(core_dir),
    "--json", "--graphs", "--memory-map", "--frontend",
    "--publisher-keys", str(pub_keys_path),
    "--trust-store", str(trust_path),
], text=True))
assert inspected["core"]["signatures_verified"] is True
rank0 = inspected["ranks"][0]
assert rank0["external_extents"] == [], rank0["external_extents"]
allocations = rank0["memory_map"]["allocations"]
assert all(not a["name"].startswith("external-") for a in allocations), [a["name"] for a in allocations]
assert inspected["frontend"]["tools"]["kind"] == "XML_FUNCTION_ELEMENTS", inspected["frontend"]["tools"]
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    res = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
