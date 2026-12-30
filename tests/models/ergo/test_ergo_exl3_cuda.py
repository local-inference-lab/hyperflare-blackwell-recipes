# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer-2 SM120/SM121 CUDA parity, graph-replay, and CoreStorage tests for Ergo ``ergoq-2`` EXL3 MUL1."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from hyperflare_recipes.components.exl3_mul1 import (
    EXL3_MUL1_SENTINEL,
    _exl3_half_bits,
    dequantize_mul1_linear,
)
from hyperflare_recipes.components.linear import TrellisLinearProjection
from hyperflare_recipes.components.weights import prepare_trellis_linear_weight
from hyperflare_recipes.recipes.ergo.exl3 import (
    decode_exact_exponents_cpu,
    decode_exact_exponents_cuda,
)

from .test_ergo_exl3 import _encode_exact_exponents
from .test_parity_cuda import (
    _build_parity_checkpoint,
    _run_dspark_draft_and_greedy_rounds,
    _run_prefill_and_decode,
    _stub_frontend,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA_VISIBLE_DEVICES",
)


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture(scope="module")
def core_storage():
    from ignition.preparation.core_storage import CoreStorage

    device = _device()
    with CoreStorage(rank=0, world=1, device=device.index) as storage:
        yield storage


def test_exact_exponents_cuda_bit_exact_and_corrupt_detection() -> None:
    device = _device()
    gen = torch.Generator(device="cpu").manual_seed(2026)

    emb = (torch.randn((32, 512), generator=gen) * 0.25).float()
    emb[0, 0] = -0.0
    emb[1, 7] = float("inf")
    emb[2, 13] = float("nan")
    code, length, offset, raw, stream = _encode_exact_exponents(emb)
    for col_start, col_stop in ((0, 512), (0, 256), (128, 384), (256, 512)):
        cpu_ref = decode_exact_exponents_cpu(
            4, code, length, offset, raw, stream, col_start=col_start, col_stop=col_stop
        )
        out = torch.empty((32, col_stop - col_start), dtype=torch.float32, device=device)
        decode_exact_exponents_cuda(
            4,
            code,
            length,
            offset,
            raw,
            stream,
            out,
            col_start=col_start,
            col_stop=col_stop,
            chunk_rows=10,
        )
        assert torch.equal(out.cpu().view(torch.uint8), cpu_ref.view(torch.uint8))

    head = (torch.randn((24, 512), generator=gen) * 0.5).bfloat16()
    code, length, offset, raw, stream = _encode_exact_exponents(head)
    cpu_ref = decode_exact_exponents_cpu(2, code, length, offset, raw, stream, start_row=5, stop_row=19)
    out_h = torch.empty((14, 512), dtype=torch.bfloat16, device=device)
    decode_exact_exponents_cuda(
        2, code, length, offset, raw, stream, out_h, start_row=5, stop_row=19, chunk_rows=6
    )
    assert torch.equal(out_h.cpu().view(torch.uint8), cpu_ref.view(torch.uint8))

    # Corrupt a stream byte to trigger trailing-bit or code error.
    bad_stream = stream.clone()
    bad_stream[int(offset[1].item()) : int(offset[2].item())] ^= 0xFF
    out_bad = torch.empty((24, 512), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="corrupt|Huffman|underrun|trailing"):
        decode_exact_exponents_cuda(2, code, length, offset, raw, bad_stream, out_bad)


@pytest.mark.parametrize("k,n,bits,m", [(512, 256, 6, 16), (512, 512, 5, 32)])
def test_trellis_linear_projection_parity_compile_cudagraph_and_transient(
    core_storage, k: int, n: int, bits: int, m: int
) -> None:
    from ignition.preparation.persistent import persistent_copy
    from ignition.preparation.tuning import RecordedPreparationSession

    device = _device()
    gen = torch.Generator(device="cpu").manual_seed(300 + k + n + bits + m)
    tile_w = 8 * _exl3_half_bits(bits)
    trellis_cpu = torch.randint(-32768, 32767, (k // 16, n // 16, tile_w), generator=gen, dtype=torch.int16)
    suh_cpu = (torch.randn((k,), generator=gen) * 0.05 + 0.25).half()
    svh_cpu = (torch.randn((n,), generator=gen) * 0.05 + 0.25).half()
    mul1_cpu = torch.tensor(EXL3_MUL1_SENTINEL - (1 << 32), dtype=torch.int32)

    with core_storage.transient():
        trellis = persistent_copy(trellis_cpu.to(device))
        suh = persistent_copy(suh_cpu.to(device))
        svh = persistent_copy(svh_cpu.to(device))
        weight = prepare_trellis_linear_weight(trellis, suh, svh, mul1=mul1_cpu)

    x = (torch.randn((m, k), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16)
    out_ex = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-ergo-exl3",
        workload_schema="test.v1",
        numerical_policy="fp16",
        autotune_effort="off",
    ) as session:
        # Plan a larger prefill projection first to prove decode does not inherit its c_tmp size.
        x_large = torch.zeros((max(m * 8, 128), k), dtype=torch.bfloat16, device=device)
        out_large = torch.empty((x_large.shape[0], n), dtype=torch.bfloat16, device=device)
        proj_large = TrellisLinearProjection(
            x_large, weight, out_large, session=session, name=f"tlp_large_{k}_{n}_{bits}_{m}"
        ).functional(session=session)
        proj = TrellisLinearProjection(
            x, weight, out_ex, session=session, name=f"tlp_{k}_{n}_{bits}_{m}"
        ).functional(session=session)
        session.tune()

        from b12x.preparation.types import require_prepared

        state = require_prepared(proj.plan, "gemm.trellis_linear", device)
        assert proj.plan.query.c_tmp_mode == "call"
        assert state.launch.c_tmp is None
        assert proj.c_tmp_elements == state.c_tmp_elements
        assert proj.c_tmp_elements < proj_large.c_tmp_elements

        # Eager functional execution
        y_eager = proj(x)
        torch.cuda.synchronize(device)
        assert torch.isfinite(y_eager).all()

        # Dynamo FX trace / torch.compile eager smoke check
        compiled_fn = torch.compile(lambda inp: proj(inp), backend="eager")
        y_compiled = compiled_fn(x)
        torch.cuda.synchronize(device)
        assert torch.equal(y_compiled, y_eager)

        # CUDA graph capture and replay
        x_buf = x.clone()
        y_buf = torch.empty_like(y_eager)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_cap = proj(x_buf)
            y_buf.copy_(y_cap)
        y_buf.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(y_buf, y_eager)

    w_ref = dequantize_mul1_linear(trellis_cpu.to(device), suh_cpu.to(device), svh_cpu.to(device))
    y_ref = x.float() @ w_ref.float().transpose(0, 1)
    rel = (y_eager.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert float(rel) < 2e-2, f"rel_err={float(rel)}"


def _make_exl3_mat(
    gen: torch.Generator, k: int, n: int, bits: int, *, scale: float = 0.08
) -> dict[str, torch.Tensor]:
    tile_w = 8 * _exl3_half_bits(bits)
    trellis = torch.randint(-32768, 32767, (k // 16, n // 16, tile_w), generator=gen, dtype=torch.int16)
    suh = (torch.randn((k,), generator=gen) * (scale * 0.25) + scale).half()
    svh = (torch.randn((n,), generator=gen) * (scale * 0.25) + scale).half()
    mul1 = torch.tensor(EXL3_MUL1_SENTINEL - (1 << 32), dtype=torch.int32)
    return {"trellis": trellis, "suh": suh, "svh": svh, "mul1": mul1}


def _put_mat(tensors: dict[str, torch.Tensor], prefix: str, mat: dict[str, torch.Tensor]) -> None:
    for part, t in mat.items():
        tensors[f"{prefix}.{part}"] = t


def _build_synthetic_ergoq2_checkpoint(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    hidden = 256
    q_heads, kv_heads, head_dim = 4, 2, 128
    q_total, kv_total = q_heads * head_dim, kv_heads * head_dim
    qkv_out = q_total + 2 * kv_total
    dense_inter = 512
    moe_inter = 256
    shared_inter = 256
    num_experts = 8
    vocab = 256
    dense_widths = [6, 5, 5]
    expert_up = [None, [3] * num_experts, [2, 2, 3, 3, 4, 4, 3, 2]]
    expert_down = [None, [3] * num_experts, [3, 2, 4, 3, 3, 4, 2, 4]]

    cfg = {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "first_dense_intermediate_size": dense_inter,
        "global_attention_every_n_layers": 2,
        "global_attention_scale": None,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "intermediate_size": moe_inter,
        "local_attention_window": 128,
        "max_position_embeddings": 512,
        "model_flavor": "tiny-exl3",
        "model_type": "ergo",
        "moe_expert_output_rms_norm": True,
        "moe_intermediate_size": moe_inter,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": q_heads,
        "num_dense_blocks": 1,
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 3,
        "num_key_value_heads": kv_heads,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": shared_inter,
        "source_tp_size": 1,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": vocab,
        "quantization_config": {
            "quant_method": "exl3",
            "codebook": "mul1",
            "layout": "ergoq-2",
            "head_bits": 16,
            "head_format": "bf16_exact",
            "top_layout": "exact_exponents_v1",
            "embedding": "fp32_exact",
            "widths": {
                "dense": dense_widths,
                "expert_up": expert_up,
                "expert_down": expert_down,
                "head": 16,
            },
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    gen = torch.Generator(device="cpu").manual_seed(4242)
    emb = (torch.randn((vocab, hidden), generator=gen) * 0.2).float()
    head = (torch.randn((vocab, hidden), generator=gen) * 0.2).bfloat16()
    norm = (1.0 + 0.05 * torch.randn((hidden,), generator=gen)).float()

    e_code, e_len, e_off, e_raw, e_str = _encode_exact_exponents(emb)
    h_code, h_len, h_off, h_raw, h_str = _encode_exact_exponents(head)
    top = {
        "embedding.code": e_code,
        "embedding.length": e_len,
        "embedding.offset": e_off,
        "embedding.raw": e_raw,
        "embedding.stream": e_str,
        "head.code": h_code,
        "head.length": h_len,
        "head.offset": h_off,
        "head.raw": h_raw,
        "head.stream": h_str,
        "norm.weight": norm,
    }
    save_file(top, str(root / "top.safetensors"), metadata={"format": "pt"})

    ref_state: dict[str, object] = {
        "embedding": emb,
        "head": head,
        "norm": norm,
        "layers": [],
    }
    for layer in range(3):
        p = f"layers.{layer}"
        db = dense_widths[layer]
        t: dict[str, torch.Tensor] = {}
        wqkv = _make_exl3_mat(gen, hidden, qkv_out, db, scale=0.12)
        wo = _make_exl3_mat(gen, q_total, hidden, db, scale=0.12)
        _put_mat(t, f"{p}.attention.wqkv", wqkv)
        _put_mat(t, f"{p}.attention.wo", wo)
        q_norm = (1.0 + 0.05 * torch.randn((head_dim,), generator=gen)).float()
        k_norm = (1.0 + 0.05 * torch.randn((head_dim,), generator=gen)).float()
        t[f"{p}.attention.q_norm.weight"] = q_norm
        t[f"{p}.attention.k_norm.weight"] = k_norm

        attn_norm = (1.0 + 0.05 * torch.randn((hidden,), generator=gen)).float()
        post_attn_norm = (1.0 + 0.05 * torch.randn((hidden,), generator=gen)).float()
        post_attn_res = (torch.randn((hidden,), generator=gen) * 0.2).float()
        ffn_norm = (1.0 + 0.05 * torch.randn((hidden,), generator=gen)).float()
        post_ffn_norm = (1.0 + 0.05 * torch.randn((hidden,), generator=gen)).float()
        post_ffn_res = (torch.randn((hidden,), generator=gen) * 0.2).float()
        t[f"{p}.attention_norm.weight"] = attn_norm
        t[f"{p}.post_attention_norm.weight"] = post_attn_norm
        t[f"{p}.post_attention_residual.scale"] = post_attn_res
        t[f"{p}.ffn_norm.weight"] = ffn_norm
        t[f"{p}.post_ffn_norm.weight"] = post_ffn_norm
        t[f"{p}.post_ffn_residual.scale"] = post_ffn_res

        layer_ref: dict[str, object] = {
            "wqkv": wqkv,
            "wo": wo,
            "q_norm": q_norm,
            "k_norm": k_norm,
            "attn_norm": attn_norm,
            "post_attn_norm": post_attn_norm,
            "post_attn_res": post_attn_res,
            "ffn_norm": ffn_norm,
            "post_ffn_norm": post_ffn_norm,
            "post_ffn_res": post_ffn_res,
        }
        if layer == 0:
            up = _make_exl3_mat(gen, hidden, dense_inter, db, scale=0.08)
            dn = _make_exl3_mat(gen, dense_inter, hidden, db, scale=0.08)
            _put_mat(t, f"{p}.feed_forward.up", up)
            _put_mat(t, f"{p}.feed_forward.down", dn)
            layer_ref["up"] = up
            layer_ref["down"] = dn
        else:
            gate = (torch.randn((hidden, num_experts), generator=gen) * 0.05).bfloat16()
            order = torch.roll(torch.arange(num_experts, dtype=torch.float32), shifts=3 * layer)
            router_bias = order * 2.0
            sup = _make_exl3_mat(gen, hidden, shared_inter, db, scale=0.08)
            sdn = _make_exl3_mat(gen, shared_inter, hidden, db, scale=0.08)
            son = (1.0 + 0.05 * torch.randn((hidden,), generator=gen)).float()
            eon = (1.0 + 0.05 * torch.randn((num_experts, hidden), generator=gen)).float()
            t[f"{p}.feed_forward.gate_kernel"] = gate
            t[f"{p}.feed_forward.router_bias"] = router_bias
            t[f"{p}.feed_forward.shared_expert_output_norm.scale"] = son
            t[f"{p}.feed_forward.expert_output_norm.scale"] = eon
            _put_mat(t, f"{p}.feed_forward.shared_up_proj", sup)
            _put_mat(t, f"{p}.feed_forward.shared_down_proj", sdn)
            ups, dns = [], []
            for e in range(num_experts):
                eu = _make_exl3_mat(gen, hidden, moe_inter, expert_up[layer][e], scale=0.08)
                ed = _make_exl3_mat(gen, moe_inter, hidden, expert_down[layer][e], scale=0.08)
                _put_mat(t, f"{p}.feed_forward.up_proj.{e}", eu)
                _put_mat(t, f"{p}.feed_forward.down_proj.{e}", ed)
                ups.append(eu)
                dns.append(ed)
            layer_ref.update(
                gate=gate,
                router_bias=router_bias,
                sup=sup,
                sdn=sdn,
                son=son,
                eon=eon,
                ups=ups,
                dns=dns,
            )
        ref_state["layers"].append(layer_ref)
        save_file(t, str(root / f"layer-{layer:03d}.safetensors"), metadata={"format": "pt"})
    return {"config": cfg, **ref_state}


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps) * w.float()


def _ergoq2_reference_forward(ref: dict, ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    from hyperflare_recipes.recipes.ergo.residual import residual_coefficients

    cfg = ref["config"]
    eps = float(cfg["rms_norm_eps"])
    hidden = cfg["hidden_size"]
    qh, kvh, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    t_len = int(ids.shape[0])
    x = ref["embedding"].to(device)[ids.to(device)].float()
    pos = torch.arange(t_len, dtype=torch.float64, device=device)
    inv_f = 1.0 / (float(cfg["rope_theta"]) ** (torch.arange(0, hd, 2, dtype=torch.float64, device=device) / hd))

    def _dq(mat: dict[str, torch.Tensor]) -> torch.Tensor:
        return dequantize_mul1_linear(
            mat["trellis"].to(device), mat["suh"].to(device), mat["svh"].to(device)
        ).bfloat16().float()

    dq_layers = []
    for i, lref in enumerate(ref["layers"]):
        dq = {"wqkv": _dq(lref["wqkv"]), "wo": _dq(lref["wo"])}
        if i == 0:
            dq["up"] = _dq(lref["up"])
            dq["down"] = _dq(lref["down"])
        else:
            dq["sup"] = _dq(lref["sup"])
            dq["sdn"] = _dq(lref["sdn"])
            dq["ups"] = [_dq(mat) for mat in lref["ups"]]
            dq["dns"] = [_dq(mat) for mat in lref["dns"]]
        dq_layers.append(dq)

    h = _rms_norm(x, ref["layers"][0]["attn_norm"].to(device), eps).bfloat16().float()
    for i, lref in enumerate(ref["layers"]):
        layer_dq = dq_layers[i]
        is_local = (i + 1) % cfg["global_attention_every_n_layers"] != 0
        qkv = h @ layer_dq["wqkv"].T
        q, k, v = qkv.split((qh * hd, kvh * hd, kvh * hd), dim=-1)
        q = _rms_norm(q.view(t_len, qh, hd), lref["q_norm"].to(device), eps).bfloat16().float()
        k = _rms_norm(k.view(t_len, kvh, hd), lref["k_norm"].to(device), eps).bfloat16().float()
        v = v.view(t_len, kvh, hd)
        if is_local:
            ang = pos[:, None] * inv_f[None, :]
            cs, sn = torch.cos(ang).float()[:, None, :], torch.sin(ang).float()[:, None, :]
            for ten in (q, k):
                e0, e1 = ten[..., 0::2].clone(), ten[..., 1::2].clone()
                ten[..., 0::2] = e0 * cs - e1 * sn
                ten[..., 1::2] = e1 * cs + e0 * sn
        k_exp = k.repeat_interleave(qh // kvh, dim=1)
        v_exp = v.repeat_interleave(qh // kvh, dim=1)
        scores = torch.einsum("thd,shd->hts", q, k_exp) / (hd**0.5)
        idx = torch.arange(t_len, device=device)
        diff = idx[:, None] - idx[None, :]
        mask = diff < 0
        if is_local:
            mask = mask | (diff >= cfg["local_attention_window"])
        scores = scores.masked_fill(mask[None], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("hts,shd->thd", attn, v_exp).reshape(t_len, qh * hd).bfloat16().float()
        ao = (ctx @ layer_dq["wo"].T).bfloat16().float()

        bc, rc = residual_coefficients(lref["post_attn_res"].to(device))
        x = bc * _rms_norm(ao, lref["post_attn_norm"].to(device), eps) + rc * x
        b = _rms_norm(x, lref["ffn_norm"].to(device), eps).bfloat16().float()

        if i == 0:
            z = F.relu(b @ layer_dq["up"].T).bfloat16().float()
            fo = ((z * z) @ layer_dq["down"].T).bfloat16().float()
        else:
            logits = b @ lref["gate"].to(device).float()
            probs = torch.sigmoid(logits)
            biased = probs + lref["router_bias"].to(device)
            top_idx = torch.topk(biased, k=cfg["num_experts_per_tok"], dim=-1).indices
            top_w = probs.gather(-1, top_idx)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True) * float(cfg["moe_routed_scaling_factor"])
            routed = torch.zeros((t_len, hidden), dtype=torch.float32, device=device)
            eon = lref["eon"].to(device)
            for tok in range(t_len):
                for r in range(cfg["num_experts_per_tok"]):
                    e = int(top_idx[tok, r].item())
                    z = F.relu(b[tok] @ layer_dq["ups"][e].T)
                    y = (z * z) @ layer_dq["dns"][e].T
                    y = _rms_norm(y, eon[e], eps).bfloat16().float()
                    routed[tok] += y * top_w[tok, r]
            sz = F.relu(b @ layer_dq["sup"].T).bfloat16().float()
            so = ((sz * sz) @ layer_dq["sdn"].T).bfloat16().float()
            so = _rms_norm(so, lref["son"].to(device), eps).bfloat16().float()
            fo = (routed.bfloat16().float() + so).bfloat16().float()

        bc, rc = residual_coefficients(lref["post_ffn_res"].to(device))
        x = bc * _rms_norm(fo, lref["post_ffn_norm"].to(device), eps) + rc * x
        if i + 1 < len(ref["layers"]):
            h = _rms_norm(x, ref["layers"][i + 1]["attn_norm"].to(device), eps).bfloat16().float()

    final = _rms_norm(x, ref["norm"].to(device), eps).bfloat16().float()
    return final @ ref["head"].to(device).float().T


def test_prepared_ungated_mlp_relu2_overflow_matches_fp32_reference() -> None:
    from hyperflare_recipes.components.mlp import PreparedUngatedMLP
    from ignition.preparation.tuning import RecordedPreparationSession

    device = _device()
    gen = torch.Generator(device="cpu").manual_seed(2027)
    m, k, inter, bits = 16, 256, 512, 5
    tile_w = 8 * _exl3_half_bits(bits)

    up_trellis = torch.randint(-32768, 32767, (k // 16, inter // 16, tile_w), generator=gen, dtype=torch.int16)
    up_suh = torch.full((k,), 0.05, dtype=torch.float16)
    up_svh = torch.full((inter,), 1.0, dtype=torch.float16)
    dn_trellis = torch.randint(-32768, 32767, (inter // 16, k // 16, tile_w), generator=gen, dtype=torch.int16)
    dn_suh = torch.full((inter,), 0.0065, dtype=torch.float16)
    dn_suh[1] = 0.0
    dn_svh = (torch.randn((k,), generator=gen) * 0.1 + 1.0).half()
    mul1_cpu = torch.tensor(EXL3_MUL1_SENTINEL - (1 << 32), dtype=torch.int32)

    up_w = prepare_trellis_linear_weight(
        up_trellis.to(device),
        up_suh.to(device),
        up_svh.to(device),
        mul1=mul1_cpu,
    )
    dn_w = prepare_trellis_linear_weight(
        dn_trellis.to(device),
        dn_suh.to(device),
        dn_svh.to(device),
        mul1=mul1_cpu,
    )

    # Large positive rows push relu2(up) well past FP16 max (65504) while remaining finite in BF16.
    x = (torch.randn((m, k), generator=gen) * 10.0).to(device=device, dtype=torch.bfloat16)
    proj_ex = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    inter_ex = torch.empty((m, inter), dtype=torch.bfloat16, device=device)
    out_ex = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    w_up_ref = dequantize_mul1_linear(up_trellis.to(device), up_suh.to(device), up_svh.to(device))
    w_dn_ref = dequantize_mul1_linear(dn_trellis.to(device), dn_suh.to(device), dn_svh.to(device))
    up_ref = (x.float() @ w_up_ref.float().transpose(0, 1)).to(torch.bfloat16)
    # Guarantee at least some channels exceed FP16 max (65504).
    scale_boost = 400.0 / up_ref.float().abs().max().clamp_min(1e-6)
    x = (x.float() * scale_boost).to(torch.bfloat16)
    up_ref = (x.float() @ w_up_ref.float().transpose(0, 1)).to(torch.bfloat16)
    act_ref = torch.relu(up_ref).square()
    assert float(act_ref.float().max()) > 65_504.0
    y_ref = act_ref.float() @ w_dn_ref.float().transpose(0, 1)

    with RecordedPreparationSession(
        device=device,
        checkpoint="test-ergo-exl3-relu2-overflow",
        workload_schema="test.v1",
        numerical_policy="fp16",
        autotune_effort="off",
    ) as session:
        mlp = PreparedUngatedMLP(
            x,
            up_w,
            dn_w,
            proj_ex,
            inter_ex,
            out_ex,
            activation="relu2",
            session=session,
            name="ergo.relu2_overflow",
            workspace=None,
        ).functional(session=session)
        session.tune()
        y_got = mlp(x)
        torch.cuda.synchronize(device)

    assert torch.isfinite(y_got).all()
    rel = (y_got.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert float(rel) < 5e-2, f"rel_err={float(rel)}"


def test_ergo_exl3_end_to_end_prefill_decode_parity(core_storage, monkeypatch, tmp_path) -> None:
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters

    _stub_frontend(monkeypatch)
    snapshot = tmp_path / "ergo-exl3-synth"
    ref = _build_synthetic_ergoq2_checkpoint(snapshot)

    params = ErgoParameters(
        max_concurrency=2,
        max_concurrency_limit=2,
        prefill_chunk=128,
        compiled_forwards=False,
        autotune_effort="off",
    )
    config = PreparationConfig(
        parameters=params,
        device=0,
        context=512,
        snapshot_budget_bytes=16 << 20,
    )
    prepared = prepare(snapshot, config, core_storage=core_storage)
    try:
        prompt = torch.randint(12, 240, (134,), dtype=torch.int64)
        ref_logits = _ergoq2_reference_forward(ref, prompt, _device()).cpu()

        got_prefill, got_decode = _run_prefill_and_decode(prepared, prompt)
        cos_prefill = F.cosine_similarity(got_prefill, ref_logits[127].float(), dim=0).item()
        assert cos_prefill > 0.99, f"ergoq-2 prefill cosine {cos_prefill}"

        for offset in range(got_decode.shape[0]):
            cos_step = F.cosine_similarity(
                got_decode[offset], ref_logits[128 + offset].float(), dim=0
            ).item()
            assert cos_step > 0.985, f"ergoq-2 decode step {128 + offset} cosine {cos_step}"
    finally:
        prepared.close()


def test_ergo_exl3_dspark_parity(tmp_path, monkeypatch) -> None:
    if os.environ.get("_ERGO_EXL3_DSPARK_SUBPROC") != "1":
        import subprocess
        import sys

        env = dict(os.environ, _ERGO_EXL3_DSPARK_SUBPROC="1")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-k",
                "test_ergo_exl3_dspark_parity",
                __file__,
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + "\n" + result.stderr
        return

    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters
    from hyperflare_recipes.reference.ergo import (
        create_synthetic_exl3_dspark_checkpoint,
        dspark_reference_forward,
    )
    from ignition import runtime_patches
    from ignition.parameters import SpeculationParameters

    runtime_patches.apply()
    _stub_frontend(monkeypatch)
    snapshot = tmp_path / "ergo-dspark-target"
    _build_parity_checkpoint(snapshot, "mxfp4")
    prompt = torch.randint(12, 1000, (128,), dtype=torch.int64, generator=torch.Generator().manual_seed(17))
    params = ErgoParameters(
        max_concurrency=2,
        max_concurrency_limit=2,
        prefill_chunk=128,
        speculation=SpeculationParameters(
            draft_tokens=4,
            max_draft_tokens=4,
            token_capacity=32,
            packed_verification=True,
            graph_budget=16,
            mtp_only=False,
        ),
        compiled_forwards=False,
        autotune_effort="off",
    )
    for pruned, include_head in ((False, True), (True, True), (False, False)):
        label = f"pruned={pruned},head={include_head}"
        draft_snapshot = create_synthetic_exl3_dspark_checkpoint(
            tmp_path / f"ergo-dspark-exl3-{'pruned' if pruned else 'full'}-{'head' if include_head else 'nohead'}",
            snapshot,
            pruned_vocab_size=512 if pruned else None,
            include_head=include_head,
            seed=310 + 2 * int(pruned) + int(include_head),
        )
        config = PreparationConfig(
            parameters=params,
            device=0,
            context=512,
            snapshot_budget_bytes=16 << 20,
            draft_checkpoint=str(draft_snapshot),
        )
        prepared = prepare(snapshot, config)
        try:
            for fwd in prepared.resources:
                if isinstance(fwd, dict):
                    for item in fwd.values():
                        for attr in ("layers",):
                            for layer in getattr(item, attr, ()):
                                moe_mod = getattr(layer, "mlp", None)
                                if moe_mod is not None:
                                    assert not hasattr(moe_mod, "routed")
            first_token, local_draft_logits, _ = _run_dspark_draft_and_greedy_rounds(
                prepared, prompt, rounds=2
            )
            mask_token = 4
            ref = dspark_reference_forward(
                snapshot,
                draft_snapshot,
                prompt,
                [first_token, mask_token, mask_token, mask_token],
                device="cuda",
            )
            ref_logits = ref["base_logits"].float().cpu()
            assert local_draft_logits.shape == ref_logits.shape
            for pos in range(4):
                got = local_draft_logits[pos]
                expected = ref_logits[pos]
                finite = torch.isfinite(expected)
                assert bool(torch.isfinite(got).equal(finite))
                if pruned:
                    assert bool(torch.isneginf(got[~finite]).all())
                    assert int(finite.sum()) == 512
                cosine = F.cosine_similarity(got[finite], expected[finite], dim=0).item()
                assert cosine > 0.99, f"EXL3 DSpark {label} pos {pos} cosine {cosine}"
        finally:
            prepared.close()


def test_ergo_exl3_compiled_forwards_end_to_end_parity(tmp_path) -> None:
    if os.environ.get("_ERGO_EXL3_AOT_SUBPROC") != "1":
        import subprocess
        import sys

        # CoreStorage initializes a process-wide native allocator whose persistent
        # arena is closed by prepared.close() in the eager end-to-end test.
        env = dict(os.environ, _ERGO_EXL3_AOT_SUBPROC="1")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-k",
                "test_ergo_exl3_compiled_forwards_end_to_end_parity",
                __file__,
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + "\n" + result.stderr
        return

    from _pytest.monkeypatch import MonkeyPatch

    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters
    from ignition.preparation.core_storage import CoreStorage

    monkeypatch = MonkeyPatch()
    try:
        _stub_frontend(monkeypatch)
        snapshot = tmp_path / "ergo-exl3-synth-aot"
        ref = _build_synthetic_ergoq2_checkpoint(snapshot)

        params = ErgoParameters(
            max_concurrency=2,
            max_concurrency_limit=2,
            prefill_chunk=128,
            compiled_forwards=True,
            autotune_effort="off",
        )
        config = PreparationConfig(
            parameters=params,
            device=0,
            context=512,
            snapshot_budget_bytes=16 << 20,
        )
        device = _device()
        with CoreStorage(rank=0, world=1, device=device.index) as storage:
            prepared = prepare(snapshot, config, core_storage=storage)
            try:
                prompt = torch.randint(12, 240, (134,), dtype=torch.int64)
                ref_logits = _ergoq2_reference_forward(ref, prompt, device).cpu()

                got_prefill, got_decode = _run_prefill_and_decode(prepared, prompt)
                cos_prefill = F.cosine_similarity(got_prefill, ref_logits[127].float(), dim=0).item()
                assert cos_prefill > 0.99, f"ergoq-2 AOT prefill cosine {cos_prefill}"

                for offset in range(got_decode.shape[0]):
                    cos_step = F.cosine_similarity(
                        got_decode[offset], ref_logits[128 + offset].float(), dim=0
                    ).item()
                    assert cos_step > 0.985, f"ergoq-2 AOT decode step {128 + offset} cosine {cos_step}"
            finally:
                prepared.close()
    finally:
        monkeypatch.undo()


def test_ergo_exl3_dspark_pruned_compiled_with_core_storage(tmp_path) -> None:
    if os.environ.get("_ERGO_EXL3_DSPARK_AOT_SUBPROC") != "1":
        import subprocess
        import sys

        env = dict(os.environ, _ERGO_EXL3_DSPARK_AOT_SUBPROC="1")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-k",
                "test_ergo_exl3_dspark_pruned_compiled_with_core_storage",
                __file__,
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + "\n" + result.stderr
        return

    from _pytest.monkeypatch import MonkeyPatch

    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare
    from hyperflare_recipes.recipes.ergo.dspark import PreparedDraft
    from hyperflare_recipes.recipes.ergo.moe import PreparedMoE
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters
    from hyperflare_recipes.reference.ergo import (
        create_synthetic_exl3_dspark_checkpoint,
        dspark_reference_forward,
    )
    from ignition import runtime_patches
    from ignition.parameters import SpeculationParameters
    from ignition.preparation.core_storage import CoreStorage

    monkeypatch = MonkeyPatch()
    try:
        runtime_patches.apply()
        _stub_frontend(monkeypatch)
        snapshot = tmp_path / "ergo-dspark-target-aot"
        _build_parity_checkpoint(snapshot, "mxfp4")
        draft_snapshot = create_synthetic_exl3_dspark_checkpoint(
            tmp_path / "ergo-dspark-exl3-pruned-aot",
            snapshot,
            pruned_vocab_size=512,
            include_head=True,
            seed=333,
        )
        prompt = torch.randint(12, 1000, (128,), dtype=torch.int64, generator=torch.Generator().manual_seed(29))
        params = ErgoParameters(
            max_concurrency=2,
            max_concurrency_limit=2,
            prefill_chunk=128,
            speculation=SpeculationParameters(
                draft_tokens=4,
                max_draft_tokens=4,
                token_capacity=32,
                packed_verification=True,
                graph_budget=16,
                mtp_only=False,
            ),
            compiled_forwards=True,
            autotune_effort="off",
        )
        config = PreparationConfig(
            parameters=params,
            device=0,
            context=512,
            snapshot_budget_bytes=16 << 20,
            draft_checkpoint=str(draft_snapshot),
            draft_allow_hub_fallback=False,
        )
        device = _device()
        with CoreStorage(rank=0, world=1, device=device.index) as storage:
            prepared = prepare(snapshot, config, core_storage=storage)
            try:
                for res in prepared.resources:
                    if isinstance(res, dict):
                        for fwd in res.values():
                            if isinstance(fwd, PreparedDraft):
                                assert not hasattr(fwd, "full_logits")
                            for layer in getattr(fwd, "layers", ()):
                                if isinstance(getattr(layer, "mlp", None), PreparedMoE):
                                    assert not hasattr(layer.mlp, "routed")
                first_token, local_draft_logits, _ = _run_dspark_draft_and_greedy_rounds(
                    prepared, prompt, rounds=2
                )
                ref = dspark_reference_forward(
                    snapshot,
                    draft_snapshot,
                    prompt,
                    [first_token, 4, 4, 4],
                    device="cuda",
                )
                ref_logits = ref["base_logits"].float().cpu()
                for pos in range(4):
                    got = local_draft_logits[pos]
                    expected = ref_logits[pos]
                    finite = torch.isfinite(expected)
                    assert bool(torch.isfinite(got).equal(finite))
                    assert bool(torch.isneginf(got[~finite]).all())
                    assert int(finite.sum()) == 512
                    cosine = F.cosine_similarity(got[finite], expected[finite], dim=0).item()
                    assert cosine > 0.99, f"AOT pruned EXL3 DSpark pos {pos} cosine {cosine}"
            finally:
                prepared.close()
    finally:
        monkeypatch.undo()
