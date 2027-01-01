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


def test_exact_exponents_cuda_rejects_invalid_ranges() -> None:
    device = _device()
    gen = torch.Generator(device="cpu").manual_seed(2028)
    emb = (torch.randn((8, 256), generator=gen) * 0.25).float()
    code, length, offset, raw, stream = _encode_exact_exponents(emb)
    for kwargs, out_shape, match in (
        ({"start_row": -1, "stop_row": 4}, (5, 256), "invalid row range"),
        ({"start_row": 0, "stop_row": 9}, (9, 256), "invalid row range"),
        ({"start_row": 4, "stop_row": 4}, (0, 256), "invalid row range"),
        ({"start_row": 5, "stop_row": 4}, (0, 256), "invalid row range"),
        ({"col_start": -1, "col_stop": 64}, (8, 65), "invalid col range"),
        ({"col_start": 0, "col_stop": 257}, (8, 257), "invalid col range"),
        ({"col_start": 128, "col_stop": 128}, (8, 0), "invalid col range"),
    ):
        out = torch.empty(out_shape, dtype=torch.float32, device=device)
        with pytest.raises(ValueError, match=match):
            decode_exact_exponents_cuda(4, code, length, offset, raw, stream, out, **kwargs)


def test_ergo_exl3_padded_vocab_head_unaligned_cuda() -> None:
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ergo.exl3 import load_ergo_exl3_head

    device = _device()
    vocab, hidden, width = 100, 256, 64
    gen = torch.Generator(device="cpu").manual_seed(2027)
    head = (torch.randn((vocab, hidden), generator=gen) * 0.5).bfloat16()
    code, length, offset, raw, stream = _encode_exact_exponents(head)

    class _FakeLoader:
        _sources = {
            "head.code": code,
            "head.length": length,
            "head.offset": offset,
            "head.raw": raw,
            "head.stream": stream,
        }
        device = torch.device("cuda", torch.cuda.current_device())
        config = SimpleNamespace(vocabulary=vocab, hidden=hidden)

        def load_tensors(self, names, *, extents=None, temporary=True):
            del temporary
            outputs = []
            for index, name in enumerate(names):
                tensor = self._sources[name]
                extent = None if extents is None else extents[index]
                if extent is not None:
                    tensor = tensor[extent]
                outputs.append(tensor.contiguous().to(self.device))
            return tuple(outputs)

    loader = _FakeLoader()
    empty = load_ergo_exl3_head(loader, device, v0=128, v1=100, width=width)
    torch.cuda.synchronize(device)
    assert empty.shape == (width, hidden) and empty.dtype == torch.bfloat16 and empty.device == device
    assert not empty.count_nonzero()

    partial = load_ergo_exl3_head(loader, device, v0=64, v1=100, width=width)
    torch.cuda.synchronize(device)
    assert partial.shape == (width, hidden)
    assert torch.equal(
        partial[:36].cpu().contiguous().view(torch.uint8),
        head[64:100].contiguous().view(torch.uint8),
    )
    assert not partial[36:].count_nonzero()

    with pytest.raises(ValueError, match="invalid row range"):
        load_ergo_exl3_head(loader, device, v0=100, v1=111, width=width)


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


def _ergoq2_reference_forward(
    ref: dict,
    ids: torch.Tensor,
    device: torch.device,
    *,
    attn_backend: str = "eager",
    return_stages: bool = False,
):
    from hyperflare_recipes.recipes.ergo.residual import residual_coefficients

    if attn_backend not in ("eager", "sdpa"):
        raise ValueError(f"unsupported reference attention backend: {attn_backend!r}")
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

    stages: dict[str, object] | None = {"layers": []} if return_stages else None
    h = _rms_norm(x, ref["layers"][0]["attn_norm"].to(device), eps).bfloat16().float()
    for i, lref in enumerate(ref["layers"]):
        layer_dq = dq_layers[i]
        is_local = (i + 1) % cfg["global_attention_every_n_layers"] != 0
        layer_stage = {"attn_input": h, "dq": layer_dq} if stages is not None else None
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
        idx = torch.arange(t_len, device=device)
        diff = idx[:, None] - idx[None, :]
        mask = diff < 0
        if is_local:
            mask = mask | (diff >= cfg["local_attention_window"])
        if attn_backend == "sdpa":
            bias = torch.zeros((t_len, t_len), dtype=torch.float32, device=device).masked_fill(
                mask, float("-inf")
            )
            ctx = (
                F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k_exp.transpose(0, 1).unsqueeze(0),
                    v_exp.transpose(0, 1).unsqueeze(0),
                    attn_mask=bias,
                )
                .squeeze(0)
                .transpose(0, 1)
                .reshape(t_len, qh * hd)
                .bfloat16()
                .float()
            )
        else:
            scores = torch.einsum("thd,shd->hts", q, k_exp) / (hd**0.5)
            scores = scores.masked_fill(mask[None], float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.einsum("hts,shd->thd", attn, v_exp).reshape(t_len, qh * hd).bfloat16().float()
        ao = (ctx @ layer_dq["wo"].T).bfloat16().float()

        bc, rc = residual_coefficients(lref["post_attn_res"].to(device))
        x = bc * _rms_norm(ao, lref["post_attn_norm"].to(device), eps) + rc * x
        b = _rms_norm(x, lref["ffn_norm"].to(device), eps).bfloat16().float()

        if i == 0:
            up_raw = b @ layer_dq["up"].T
            z = F.relu(up_raw).bfloat16().float()
            fo = ((z * z) @ layer_dq["down"].T).bfloat16().float()
            if layer_stage is not None:
                layer_stage["dense_up"] = up_raw
                layer_stage["dense_out"] = fo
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
            shared_raw = ((sz * sz) @ layer_dq["sdn"].T).bfloat16().float()
            so = _rms_norm(shared_raw, lref["son"].to(device), eps).bfloat16().float()
            fo = (routed.bfloat16().float() + so).bfloat16().float()
            if layer_stage is not None:
                layer_stage["routed"] = routed
                layer_stage["shared"] = shared_raw
                layer_stage["fo"] = fo

        if layer_stage is not None:
            layer_stage.update(
                qkv=qkv,
                q=q,
                k=k,
                v=v,
                attended=ctx,
                attn_out=ao,
                ffn_input=b,
            )
            stages["layers"].append(layer_stage)

        bc, rc = residual_coefficients(lref["post_ffn_res"].to(device))
        x = bc * _rms_norm(fo, lref["post_ffn_norm"].to(device), eps) + rc * x
        if i + 1 < len(ref["layers"]):
            h = _rms_norm(x, ref["layers"][i + 1]["attn_norm"].to(device), eps).bfloat16().float()

    final = _rms_norm(x, ref["norm"].to(device), eps).bfloat16().float()
    logits = final @ ref["head"].to(device).float().T
    if return_stages:
        return logits, stages
    return logits


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual_f = actual.float()
    expected_f = expected.float()
    return float((actual_f - expected_f).norm() / expected_f.norm().clamp_min(1e-12))


def _packed_trellis_i16(weight) -> torch.Tensor:
    packed = weight.packed
    return packed.trellis.view(torch.int16).reshape(
        packed.in_features // 16, packed.out_features // 16, -1
    )


def _check_ergoq2_stages(prepared, ref: dict, prompt: torch.Tensor) -> dict[str, float]:
    """Compare isolated EXL3 dequant, projections, attention, and MoE stages against the FP32 reference."""
    from hyperflare_recipes.components.exl3_mul1 import Exl3DequantCache
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.window_attention import stage_windows
    from hyperflare_recipes.recipes.ergo.pool import KV_DTYPE, PAGE_TOKENS

    device = _device()
    forwards = next(r for r in prepared.resources if isinstance(r, dict) and "prefill128" in r)
    decoder = forwards["prefill128"].decoder
    weights = decoder.weights
    prefix_len = 128
    _, stages = _ergoq2_reference_forward(
        ref, prompt[:prefix_len], device, return_stages=True
    )
    pages = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    metadata = Metadata.allocate(prefix_len, 1, 4, device, samples=1)
    metadata.set(
        starts=torch.tensor([0], dtype=torch.int64, device=device),
        lengths=torch.tensor([prefix_len], dtype=torch.int32, device=device),
        state_rows=torch.tensor([0], dtype=torch.int64, device=device),
        pages=pages,
        tokens=prompt[:prefix_len].to(device=device, dtype=torch.int64).view(1, prefix_len),
        live_rows=torch.tensor([1], dtype=torch.int32, device=device),
    )
    errors: dict[str, float] = {}
    cache = Exl3DequantCache()

    def compare(name: str, actual: torch.Tensor, expected: torch.Tensor, *, limit: float = 0.03) -> None:
        value = _relative_l2(actual, expected)
        errors[name] = value
        assert value < limit, f"ergoq-2 stage {name} relative_l2 {value} (limit {limit})"

    def check_dequant(name: str, weight, expected: torch.Tensor) -> None:
        got = dequantize_mul1_linear(
            _packed_trellis_i16(weight), weight.packed.suh, weight.packed.svh, cache=cache
        )
        compare(name, got, expected)

    for index, ref_layer in enumerate(stages["layers"]):
        layer = decoder.layers[index]
        dq = ref_layer["dq"]
        check_dequant(f"layer{index}.wqkv_dequant", weights.layers[index].attention.wqkv, dq["wqkv"])
        check_dequant(f"layer{index}.wo_dequant", weights.layers[index].attention.wo, dq["wo"])
        feed_forward = weights.layers[index].feed_forward
        if index == 0:
            check_dequant(f"layer{index}.up_dequant", feed_forward.up, dq["up"])
            check_dequant(f"layer{index}.down_dequant", feed_forward.down, dq["down"])
        else:
            check_dequant(f"layer{index}.shared_up_dequant", feed_forward.shared_up, dq["sup"])
            check_dequant(f"layer{index}.shared_down_dequant", feed_forward.shared_down, dq["sdn"])

        attn_in = ref_layer["attn_input"].to(device).bfloat16().contiguous()
        qkv = layer.attention.qkv_proj(attn_in)
        compare(f"layer{index}.qkv_proj", qkv, ref_layer["qkv"])
        q, k, v = layer.attention.qk_norm_rope(qkv, metadata.positions)
        compare(f"layer{index}.q", q, ref_layer["q"])
        compare(f"layer{index}.k", k, ref_layer["k"])
        compare(f"layer{index}.v", v, ref_layer["v"])

        attention_impl = layer.attention
        geometry = attention_impl.geometry
        if geometry.window < 0:
            columns = (metadata.positions.clamp_min(0) // PAGE_TOKENS).clamp(
                max=metadata.token_page_table.shape[1] - 1
            )
            rows = torch.arange(metadata.positions.numel(), device=device)
            page_ids = metadata.token_page_table[rows, columns]
            slots = torch.where(
                (metadata.positions >= 0) & (page_ids >= 0),
                page_ids.long() * PAGE_TOKENS + metadata.positions.remainder(PAGE_TOKENS),
                -1,
            )
            lengths = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).int(), 0)
            attention_impl.writer(k, v, slots)
            attended = attention_impl.attention(
                q,
                page_table=metadata.page_table,
                cache_seqlens=lengths,
                cu_seqlens_q=metadata.query_start_loc,
            )
        else:
            window_key = torch.empty(attention_impl.window_pages_shape, dtype=KV_DTYPE, device=device)
            window_value = torch.empty(attention_impl.window_pages_shape, dtype=KV_DTYPE, device=device)
            stage_windows(attention_impl.key_cache, k, window_key, metadata)
            stage_windows(attention_impl.value_cache, v, window_value, metadata)
            lengths = torch.where(
                metadata.lengths > 0,
                metadata.starts.clamp(max=geometry.window).int() + metadata.lengths,
                0,
            )
            attended = attention_impl.attention(
                q,
                k_cache=window_key,
                v_cache=window_value,
                cache_seqlens=lengths,
                cu_seqlens_q=metadata.query_start_loc,
            )
        attended_flat = attended.reshape(prefix_len, -1).contiguous()
        # Paged/window attention reads FP8 E4M3 KV cache (~0.034 relative L2 vs FP32 reference).
        compare(f"layer{index}.attention", attended_flat, ref_layer["attended"], limit=0.05)
        ref_attended = (
            ref_layer["attended"]
            .to(device)
            .bfloat16()
            .contiguous()
            .reshape(prefix_len, attention_impl.heads * attention_impl.dim)
        )
        o_out = attention_impl.o_proj(ref_attended)
        compare(f"layer{index}.attn_out", attention_impl.reduce(o_out), ref_layer["attn_out"])

        ffn_in = ref_layer["ffn_input"].to(device).bfloat16().contiguous()
        if index == 0:
            dense_mlp = layer.feed_forward.mlp
            compare(f"layer{index}.dense_up", dense_mlp.up_projection(ffn_in), ref_layer["dense_up"])
            compare(f"layer{index}.dense_out", layer.feed_forward(ffn_in), ref_layer["dense_out"])
        else:
            moe = layer.feed_forward
            live = torch.tensor([prefix_len], dtype=torch.int32, device=device)
            routes, partial_routes, shared_partial = moe._run_local(
                ffn_in, overlap=None, launch_order=None, live=live
            )
            routed = moe._reduce_and_finalize(partial_routes, routes.weights, routes.ids, live, None)
            shared = moe.shared_reduce(shared_partial)
            compare(f"layer{index}.routed_moe", routed, ref_layer["routed"])
            compare(f"layer{index}.shared_moe", shared, ref_layer["shared"])
    return errors


def _assert_no_pinned_transient_attrs(prepared, *, expect_draft: bool = True) -> None:
    """Verify neither PreparedDraft.full_logits nor PreparedMoE.routed is retained."""
    from hyperflare_recipes.recipes.ergo.dspark import PreparedDraft
    from hyperflare_recipes.recipes.ergo.moe import PreparedMoE

    checked_draft = 0
    checked_moe = 0
    for res in prepared.resources:
        if not isinstance(res, dict):
            continue
        for fwd in res.values():
            draft = getattr(fwd, "draft", None)
            if isinstance(draft, PreparedDraft):
                checked_draft += 1
                assert not hasattr(draft, "full_logits")
            decoder = getattr(fwd, "decoder", None)
            for layer in getattr(decoder, "layers", ()):
                ff = getattr(layer, "feed_forward", None)
                if isinstance(ff, PreparedMoE):
                    checked_moe += 1
                    assert not hasattr(ff, "routed")
    assert checked_moe > 0, "expected to inspect at least one PreparedMoE"
    if expect_draft:
        assert checked_draft > 0, "expected to inspect at least one PreparedDraft"


def _check_dspark_stages(
    prepared, snapshot: Path, draft_snapshot: Path, prompt: torch.Tensor, first_token: int
) -> dict[str, float]:
    """Compare isolated EXL3 DSpark projections, attention, and MLP stages against the FP32 reference."""
    from hyperflare_recipes.components.exl3_mul1 import Exl3DequantCache
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.ergo.dspark import PreparedDraft, rotate_half
    from hyperflare_recipes.reference.ergo import dspark_reference_forward

    device = _device()
    forwards = next(
        r for r in prepared.resources if isinstance(r, dict) and "speculative1x5-tokens5" in r
    )
    spec_forward = forwards["speculative1x5-tokens5"]
    draft = spec_forward.draft
    assert isinstance(draft, PreparedDraft)
    draft_weights = forwards["prefill128"].decoder.weights.draft
    assert draft_weights is not None
    context_len = int(prompt.numel())
    block_ids = torch.tensor([[first_token, 4, 4, 4]], dtype=torch.int64, device=device)
    draft_metadata = Metadata.pack(
        torch.tensor([context_len], dtype=torch.int64, device=device),
        torch.tensor([4], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        prepared.buffers["page_tables"][:1],
        block_ids,
        torch.tensor([1], dtype=torch.int32, device=device),
        token_capacity=4,
        sample_count=4,
    )
    ref = dspark_reference_forward(
        snapshot,
        draft_snapshot,
        prompt,
        [first_token, 4, 4, 4],
        device="cuda",
        return_stages=True,
    )
    stages = ref["stages"]
    errors: dict[str, float] = {}
    cache = Exl3DequantCache()

    def compare(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
        value = _relative_l2(actual, expected)
        errors[name] = value
        assert value < 0.03, f"EXL3 DSpark stage {name} relative_l2 {value}"

    def check_dequant(name: str, weight, expected: torch.Tensor) -> None:
        got = dequantize_mul1_linear(
            _packed_trellis_i16(weight), weight.packed.suh, weight.packed.svh, cache=cache
        )
        compare(name, got, expected)

    hidden_size = int(draft_weights.layers[0].qkv.packed.in_features)
    q_total = int(draft_weights.layers[0].output.packed.in_features)
    for slot, projection in enumerate(draft_weights.projection):
        expected = stages["fc_weight"][:, slot * hidden_size : (slot + 1) * hidden_size]
        check_dequant(f"projection{slot}_dequant", projection, expected)
    if draft_weights.draft_head is not None:
        check_dequant("draft_head_dequant", draft_weights.draft_head, stages["draft_head_weight"])

    embedding = draft.embedding(
        token_ids=draft_metadata.token_ids, num_rows=draft_metadata.live_counts[:1]
    ).to(torch.bfloat16)
    compare("embedding", embedding, stages["embedding"])
    for index, layer in enumerate(draft.layers):
        ref_layer = stages["layers"][index]
        layer_weights = draft_weights.layers[index]
        check_dequant(f"layer{index}.qkv_dequant", layer_weights.qkv, ref_layer["qkv_proj_weight"])
        check_dequant(
            f"layer{index}.context_kv_dequant",
            draft_weights.context_kv[index],
            ref_layer["qkv_proj_weight"][q_total:],
        )
        check_dequant(f"layer{index}.o_proj_dequant", layer_weights.output, ref_layer["o_proj_weight"])
        check_dequant(f"layer{index}.gate_dequant", layer_weights.mlp.gate, ref_layer["gate_weight"])
        check_dequant(f"layer{index}.up_dequant", layer_weights.mlp.up, ref_layer["up_weight"])
        check_dequant(f"layer{index}.down_dequant", layer_weights.mlp.down, ref_layer["down_weight"])

        layer_input = ref_layer["input"].to(device).bfloat16().contiguous()
        normed = ref_layer["input_normed"].to(device).bfloat16().contiguous()
        qkv = layer.attention.qkv(normed)
        compare(f"layer{index}.qkv_proj", qkv, ref_layer["qkv_proj"])
        query_shape = layer.attention.query_shape
        key_shape = layer.attention.key_shape
        q_width = query_shape[1] * query_shape[2]
        kv_width = key_shape[1] * key_shape[2]
        q, k, v = qkv.split((q_width, kv_width, kv_width), dim=-1)
        head_dim = layer.attention.head_dim
        q = layer.attention.q_norm(q.contiguous().view(-1, head_dim)).view(query_shape)
        k = layer.attention.k_norm(k.contiguous().view(-1, head_dim)).view(key_shape)
        q = rotate_half(q, draft_metadata.positions, layer.attention.inverse)
        k = rotate_half(k, draft_metadata.positions, layer.attention.inverse)
        v = v.contiguous().view(key_shape)
        compare(f"layer{index}.q", q, ref_layer["q"])
        compare(f"layer{index}.k", k, ref_layer["k"])
        compare(f"layer{index}.v", v, ref_layer["v"])
        compare(f"layer{index}.attention", layer.attention(normed, draft_metadata), ref_layer["attn_out"])

        mlp_in = ref_layer["mlp_in"].to(device).bfloat16().contiguous()
        gate = layer.gate_proj(mlp_in)
        up = layer.up_proj(mlp_in)
        compare(f"layer{index}.gate_proj", gate, ref_layer["gate"])
        compare(f"layer{index}.up_proj", up, ref_layer["up"])
        mlp_out = layer.down_proj(torch.nn.functional.silu(gate) * up)
        compare(f"layer{index}.mlp", layer.mlp_reduce(mlp_out), ref_layer["mlp_out"])
        compare(f"layer{index}.output", layer(layer_input, draft_metadata), ref_layer["output"])
    return errors


def _dspark_reference_spread(ref_sdpa: dict, ref_eager: dict) -> float:
    sdpa = ref_sdpa["base_logits"].float()
    eager = ref_eager["base_logits"].float()
    finite = torch.isfinite(sdpa) & torch.isfinite(eager)
    assert bool(torch.isfinite(sdpa).equal(torch.isfinite(eager)))
    return float((sdpa[finite] - eager[finite]).norm() / eager[finite].norm().clamp_min(1e-12))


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
        prompt = torch.randint(12, 240, (134,), dtype=torch.int64, generator=torch.Generator().manual_seed(17))
        device = _device()
        ref_eager = _ergoq2_reference_forward(ref, prompt, device)
        ref_sdpa = _ergoq2_reference_forward(ref, prompt, device, attn_backend="sdpa")
        spread = _relative_l2(ref_sdpa, ref_eager)
        ref_logits = ref_eager.cpu()

        got_prefill, got_decode = _run_prefill_and_decode(prepared, prompt)
        stage_errors = _check_ergoq2_stages(prepared, ref, prompt)
        prefill_relative = _relative_l2(got_prefill, ref_logits[127].float())
        prefill_cos = F.cosine_similarity(got_prefill, ref_logits[127].float(), dim=0).item()
        metrics = {
            "canonical_backend_relative_l2": spread,
            "maximum_stage_relative_l2": max(stage_errors.values()),
            "prefill_relative_l2": prefill_relative,
            "prefill_cosine": prefill_cos,
            "stage_errors": stage_errors,
        }
        print(f"ergo_exl3_parity={json.dumps(metrics)}")
        assert prefill_relative < spread + 0.06, metrics
        assert prefill_cos > 0.99, metrics

        for offset in range(got_decode.shape[0]):
            step_relative = _relative_l2(got_decode[offset], ref_logits[128 + offset].float())
            step_cos = F.cosine_similarity(
                got_decode[offset], ref_logits[128 + offset].float(), dim=0
            ).item()
            metrics[f"decode{128 + offset}_relative_l2"] = step_relative
            metrics[f"decode{128 + offset}_cosine"] = step_cos
            assert step_relative < spread + 0.06, metrics
            assert step_cos > 0.99, metrics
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
            _assert_no_pinned_transient_attrs(prepared, expect_draft=True)
            first_token, local_draft_logits, _ = _run_dspark_draft_and_greedy_rounds(
                prepared, prompt, rounds=2
            )
            mask_token = 4
            block_tokens = [first_token, mask_token, mask_token, mask_token]
            ref = dspark_reference_forward(
                snapshot,
                draft_snapshot,
                prompt,
                block_tokens,
                device="cuda",
            )
            ref_eager = dspark_reference_forward(
                snapshot,
                draft_snapshot,
                prompt,
                block_tokens,
                device="cuda",
                attn_backend="eager",
            )
            spread = _dspark_reference_spread(ref, ref_eager)
            stage_errors = _check_dspark_stages(
                prepared, snapshot, draft_snapshot, prompt, first_token
            )
            ref_logits = ref["base_logits"].float().cpu()
            assert local_draft_logits.shape == ref_logits.shape
            metrics = {
                "variant": label,
                "canonical_backend_relative_l2": spread,
                "maximum_stage_relative_l2": max(stage_errors.values()),
                "stage_errors": stage_errors,
            }
            for pos in range(4):
                got = local_draft_logits[pos]
                expected = ref_logits[pos]
                finite = torch.isfinite(expected)
                assert bool(torch.isfinite(got).equal(finite))
                if pruned:
                    assert bool(torch.isneginf(got[~finite]).all())
                    assert int(finite.sum()) == 512
                relative = _relative_l2(got[finite], expected[finite])
                cosine = F.cosine_similarity(got[finite], expected[finite], dim=0).item()
                metrics[f"pos{pos}_relative_l2"] = relative
                metrics[f"pos{pos}_cosine"] = cosine
                assert relative < spread + 0.03, metrics
                assert cosine > 0.99, metrics
            print(f"ergo_exl3_dspark={json.dumps(metrics)}")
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
                prompt = torch.randint(12, 240, (134,), dtype=torch.int64, generator=torch.Generator().manual_seed(17))
                ref_eager = _ergoq2_reference_forward(ref, prompt, device)
                ref_sdpa = _ergoq2_reference_forward(ref, prompt, device, attn_backend="sdpa")
                spread = _relative_l2(ref_sdpa, ref_eager)
                ref_logits = ref_eager.cpu()

                got_prefill, got_decode = _run_prefill_and_decode(prepared, prompt)
                stage_errors = _check_ergoq2_stages(prepared, ref, prompt)
                prefill_relative = _relative_l2(got_prefill, ref_logits[127].float())
                prefill_cos = F.cosine_similarity(got_prefill, ref_logits[127].float(), dim=0).item()
                metrics = {
                    "canonical_backend_relative_l2": spread,
                    "maximum_stage_relative_l2": max(stage_errors.values()),
                    "prefill_relative_l2": prefill_relative,
                    "prefill_cosine": prefill_cos,
                    "stage_errors": stage_errors,
                }
                print(f"ergo_exl3_aot_parity={json.dumps(metrics)}")
                assert prefill_relative < spread + 0.06, metrics
                assert prefill_cos > 0.99, metrics

                for offset in range(got_decode.shape[0]):
                    step_relative = _relative_l2(got_decode[offset], ref_logits[128 + offset].float())
                    step_cos = F.cosine_similarity(
                        got_decode[offset], ref_logits[128 + offset].float(), dim=0
                    ).item()
                    metrics[f"decode{128 + offset}_relative_l2"] = step_relative
                    metrics[f"decode{128 + offset}_cosine"] = step_cos
                    assert step_relative < spread + 0.06, metrics
                    assert step_cos > 0.99, metrics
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
                _assert_no_pinned_transient_attrs(prepared, expect_draft=True)
                first_token, local_draft_logits, _ = _run_dspark_draft_and_greedy_rounds(
                    prepared, prompt, rounds=2
                )
                block_tokens = [first_token, 4, 4, 4]
                ref = dspark_reference_forward(
                    snapshot,
                    draft_snapshot,
                    prompt,
                    block_tokens,
                    device="cuda",
                )
                ref_eager = dspark_reference_forward(
                    snapshot,
                    draft_snapshot,
                    prompt,
                    block_tokens,
                    device="cuda",
                    attn_backend="eager",
                )
                spread = _dspark_reference_spread(ref, ref_eager)
                stage_errors = _check_dspark_stages(
                    prepared, snapshot, draft_snapshot, prompt, first_token
                )
                ref_logits = ref["base_logits"].float().cpu()
                metrics = {
                    "canonical_backend_relative_l2": spread,
                    "maximum_stage_relative_l2": max(stage_errors.values()),
                    "stage_errors": stage_errors,
                }
                for pos in range(4):
                    got = local_draft_logits[pos]
                    expected = ref_logits[pos]
                    finite = torch.isfinite(expected)
                    assert bool(torch.isfinite(got).equal(finite))
                    assert bool(torch.isneginf(got[~finite]).all())
                    assert int(finite.sum()) == 512
                    relative = _relative_l2(got[finite], expected[finite])
                    cosine = F.cosine_similarity(got[finite], expected[finite], dim=0).item()
                    metrics[f"pos{pos}_relative_l2"] = relative
                    metrics[f"pos{pos}_cosine"] = cosine
                    assert relative < spread + 0.03, metrics
                    assert cosine > 0.99, metrics
                print(f"ergo_exl3_dspark_aot={json.dumps(metrics)}")
            finally:
                prepared.close()
    finally:
        monkeypatch.undo()
