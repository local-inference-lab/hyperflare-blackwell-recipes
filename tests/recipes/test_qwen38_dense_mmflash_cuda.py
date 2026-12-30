# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer 2 CUDA parity tests for full-attention DFlash (MMFlash) context, draft, and state transfer."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from hyperflare_recipes.components.dflash import (
    DFlashConfig,
    DFlashScratch,
    DFlashWeights,
    PreparedDFlashContext,
    PreparedDFlashDraft,
)
from hyperflare_recipes.components.paged_batch import Metadata, ROTARY_OFFSET
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.qwen38_dense.config import ModelConfig, PAGE_TOKENS
from hyperflare_recipes.recipes.qwen38_dense.pool import ContinuationPool

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires assigned CUDA GPU",
)


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    source = x.float()
    return weight * (source * (source.square().mean(-1, keepdim=True) + eps).rsqrt()).to(x.dtype)


def _rotary(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000000.0) -> torch.Tensor:
    if positions.ndim == 2:
        positions = positions[:, 0]
    dim = x.shape[-1]
    inverse = theta ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    angle = positions.clamp_min(0).float()[:, None] * inverse[None]
    angle = torch.cat((angle, angle), dim=-1)
    left, right = x.chunk(2, dim=-1)
    return x * angle.cos().to(x.dtype)[:, None] + torch.cat((-right, left), dim=-1) * angle.sin().to(x.dtype)[:, None]


def _make_synthetic_dflash_snapshot(
    directory: Path,
    *,
    hidden: int,
    intermediate: int,
    vocab: int,
    num_layers: int = 5,
    q_heads: int = 32,
    kv_heads: int = 8,
    head_dim: int = 128,
    num_target_layers: int = 32,
    target_layer_ids: list[int] | None = None,
    seed: int = 2026,
) -> tuple[DFlashConfig, dict[str, torch.Tensor]]:
    directory.mkdir(parents=True, exist_ok=True)
    taps = [1, 8, 15, 22, 29] if target_layer_ids is None else target_layer_ids
    raw = {
        "architectures": ["DFlashDraftModel"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "block_size": 16,
        "dflash_config": {
            "mask_token_id": vocab - 1,
            "target_layer_ids": taps,
        },
        "draft_vocab_size": vocab,
        "dtype": "bfloat16",
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "is_causal": False,
        "layer_types": ["full_attention"] * num_layers,
        "max_position_embeddings": 262144,
        "model_type": "qwen3",
        "num_attention_heads": q_heads,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": kv_heads,
        "num_target_layers": num_target_layers,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "sliding_window": None,
        "tie_word_embeddings": False,
        "use_sliding_window": False,
        "vocab_size": vocab,
    }
    (directory / "config.json").write_text(json.dumps(raw))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def mat(rows: int, cols: int) -> torch.Tensor:
        return (torch.randn((rows, cols), generator=gen, dtype=torch.float32) * 0.02).to(torch.bfloat16)

    def norm_w(size: int) -> torch.Tensor:
        return (1.0 + 0.1 * torch.randn((size,), generator=gen, dtype=torch.float32)).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "fc.weight": mat(hidden, hidden * len(taps)),
        "hidden_norm.weight": norm_w(hidden),
        "norm.weight": norm_w(hidden),
    }
    for layer in range(num_layers):
        p = f"layers.{layer}."
        tensors[p + "self_attn.q_proj.weight"] = mat(q_heads * head_dim, hidden)
        tensors[p + "self_attn.k_proj.weight"] = mat(kv_heads * head_dim, hidden)
        tensors[p + "self_attn.v_proj.weight"] = mat(kv_heads * head_dim, hidden)
        tensors[p + "self_attn.o_proj.weight"] = mat(hidden, q_heads * head_dim)
        tensors[p + "self_attn.q_norm.weight"] = norm_w(head_dim)
        tensors[p + "self_attn.k_norm.weight"] = norm_w(head_dim)
        tensors[p + "input_layernorm.weight"] = norm_w(hidden)
        tensors[p + "post_attention_layernorm.weight"] = norm_w(hidden)
        tensors[p + "mlp.gate_proj.weight"] = mat(intermediate, hidden)
        tensors[p + "mlp.up_proj.weight"] = mat(intermediate, hidden)
        tensors[p + "mlp.down_proj.weight"] = mat(hidden, intermediate)
    save_file(tensors, directory / "model.safetensors")
    draft_cfg = DFlashConfig.from_dict(
        raw,
        target_hidden=hidden,
        target_vocabulary=vocab,
        target_layers=num_target_layers,
    )
    return draft_cfg, tensors


def _synthetic_target_config(hidden: int, vocab: int, draft_cfg: DFlashConfig) -> ModelConfig:
    text = dict(
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        vocab_size=vocab,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(32)],
    )
    return ModelConfig(text, {}, draft=draft_cfg)


def _mock_direct_loader(monkeypatch, sources: dict[str, torch.Tensor]) -> None:
    def enter(loader):
        loader._sources = sources
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, **kwargs: dst.copy_(src)
        return loader

    monkeypatch.setattr(DirectWeightLoader, "__enter__", enter)
    monkeypatch.setattr(DirectWeightLoader, "__exit__", lambda *args: None)


@torch.no_grad()
def test_mmflash_context_paged_kv_writes_compiled_graph_parity(tmp_path, monkeypatch):
    """Compiled PreparedDFlashContext writes exact paged FP8 draft KV across counts, boundaries, inactive rows, and 3-axis M-RoPE."""
    from b12x.preparation import PreparationSession
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda:0")
    hidden, inter, vocab, width, rows = 512, 1024, 1024, 16, 4
    draft_dir = tmp_path / "mmflash-ctx"
    draft_cfg, raw_tensors = _make_synthetic_dflash_snapshot(
        draft_dir, hidden=hidden, intermediate=inter, vocab=vocab, seed=6811,
    )
    _mock_direct_loader(monkeypatch, raw_tensors)
    shard = TensorParallelShard(0, 1)
    draft_weights = DFlashWeights.load(draft_dir, draft_cfg, device, shard)
    model_cfg = _synthetic_target_config(hidden, vocab, draft_cfg)
    weights = SimpleNamespace(config=model_cfg, draft=draft_weights, shard=shard)

    num_pages = 16
    caches = {
        f"draft{i}.{kind}": torch.zeros((num_pages, PAGE_TOKENS, 8, 128), device=device, dtype=torch.float8_e4m3fn)
        for i in range(5)
        for kind in ("key", "value")
    }
    pool = SimpleNamespace(
        draft_attention=lambda layer, cfg: (caches[f"draft{layer}.key"], caches[f"draft{layer}.value"]),
        memory_capacity=torch.tensor([rows, num_pages], device=device, dtype=torch.int64),
    )

    ctx_gen = torch.Generator(device="cpu").manual_seed(6812)
    auxiliary = torch.randn((width * rows, hidden * 5), generator=ctx_gen, dtype=torch.float32).to(
        device=device, dtype=torch.bfloat16
    )
    metadata = replace(
        Metadata.allocate(width * rows, rows, 4, device, samples=width * rows),
        rotary_positions=torch.zeros((width * rows, 3), dtype=torch.int64, device=device),
    )
    counts = torch.zeros(rows, device=device, dtype=torch.int32)
    examples = {}

    with PreparationSession(device=device, autotune=False) as session:
        arena = ScratchArena(device)
        prepared = PreparedDFlashContext(
            weights,
            auxiliary,
            metadata,
            pool,
            session=session,
            name="mmflash.context",
            workspace=arena,
            runtime=None,
            coordinator=None,
            page_tokens=PAGE_TOKENS,
            examples=examples,
        )
        arena.finalize()
        forward = compile_forward(lambda: prepared(auxiliary, counts, metadata))
        forward()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            forward()

        page_table = torch.tensor(
            [
                [2, 7, 11, 14],
                [5, 9, 12, 15],
                [1, 4, 8, 13],
                [3, 6, 10, 0],
            ],
            device=device,
            dtype=torch.int32,
        )
        starts = torch.tensor([127, 128, 255, 0], device=device, dtype=torch.int64)
        lengths = torch.tensor([16, 16, 16, 0], device=device, dtype=torch.int32)
        states = torch.tensor([3, 1, 2, 0], device=device, dtype=torch.int64)
        token_ids = torch.zeros((rows, width), device=device, dtype=torch.int64)
        rotary_offsets = torch.tensor([13, 29, 7, 0], device=device, dtype=torch.int64)

        fc_w = raw_tensors["fc.weight"].to(device)
        hidden_norm_w = raw_tensors["hidden_norm.weight"].to(device)
        layer_ref = [
            (
                raw_tensors[f"layers.{i}.self_attn.k_proj.weight"].to(device),
                raw_tensors[f"layers.{i}.self_attn.v_proj.weight"].to(device),
                raw_tensors[f"layers.{i}.self_attn.k_norm.weight"].to(device),
            )
            for i in range(5)
        ]

        for accepted in (0, 1, 7, 15, 16):
            metadata.set(
                starts,
                lengths,
                states,
                page_table,
                token_ids,
                torch.tensor([rows], device=device, dtype=torch.int32),
            )
            # Populate distinct 3-axis M-RoPE positions (temporal offset + distinct H/W columns).
            t_pos = metadata.positions + rotary_offsets[metadata.requests]
            metadata.rotary_positions.copy_(
                torch.stack((t_pos, t_pos + 100, t_pos + 200), dim=1)
            )
            row_counts = torch.tensor([accepted, 16 - accepted, min(accepted, 4), 16], device=device, dtype=torch.int32)
            counts.copy_(row_counts)
            auxiliary.copy_(
                (torch.randn(auxiliary.shape, generator=ctx_gen, dtype=torch.float32) * 0.25).to(
                    device=device, dtype=torch.bfloat16
                )
            )
            sentinel = 3.0
            for tensor in caches.values():
                tensor.fill_(sentinel)
            sentinel_byte = int(caches["draft0.key"].view(torch.uint8).reshape(-1)[0].item())

            expected = {name: tensor.clone() for name, tensor in caches.items()}
            hidden_ref = _rms(F.linear(auxiliary, fc_w), hidden_norm_w)
            for layer in range(5):
                k_w, v_w, kn_w = layer_ref[layer]
                k_all = _rotary(
                    _rms(F.linear(hidden_ref, k_w).view(-1, 8, 128), kn_w),
                    metadata.rotary_positions,
                ).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                v_all = F.linear(hidden_ref, v_w).view(-1, 8, 128).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                for row in range(3):  # row 3 is inactive (length=0)
                    for token in range(int(row_counts[row])):
                        index = row * width + token
                        position = int(starts[row]) + token
                        phys_page = int(page_table[row, position // PAGE_TOKENS])
                        slot_in_page = position % PAGE_TOKENS
                        expected[f"draft{layer}.key"][phys_page, slot_in_page] = k_all[index]
                        expected[f"draft{layer}.value"][phys_page, slot_in_page] = v_all[index]

            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated

            for name, actual in caches.items():
                changed = expected[name].view(torch.uint8) != sentinel_byte
                assert torch.equal(
                    actual.view(torch.uint8)[~changed],
                    expected[name].view(torch.uint8)[~changed],
                ), (accepted, name)
                if changed.any():
                    err = _relative_l2(actual[changed], expected[name][changed])
                    assert err < 0.015, (accepted, name, err)
        graph.reset()


@pytest.mark.parametrize(
    "case,hidden,intermediate,vocab,tied,online_mxfp8,head_quant,op_max_err,end_max_err",
    [
        ("bf16_untied", 512, 1024, 2048, False, False, None, 0.008, 0.02),
        ("online_mxfp8", 512, 1024, 2048, False, True, None, 0.08, 0.12),
        ("draft_head_mxfp8", 512, 1024, 2048, False, False, "mxfp8", 0.008, 0.04),
        ("draft_head_nvfp4", 512, 1024, 2048, False, False, "nvfp4", 0.008, 0.09),
        ("tied_4b_geometry", 2560, 9728, 2048, True, False, None, 0.008, 0.02),
        ("untied_9b_geometry", 4096, 12288, 2048, False, False, None, 0.008, 0.02),
    ],
)
@torch.no_grad()
def test_mmflash_draft_and_noncausal_tail_attention_compiled_graph_parity(
    tmp_path, monkeypatch, case, hidden, intermediate, vocab, tied, online_mxfp8, head_quant, op_max_err, end_max_err,
):
    """Compiled PreparedDFlashDraft and noncausal DFlashAttention match eager reference with shared tail buffers and zero allocation."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda:0")
    rows, block_size = 4, 16
    tokens = rows * block_size
    draft_dir = tmp_path / f"mmflash-{case}"
    draft_cfg, raw_tensors = _make_synthetic_dflash_snapshot(
        draft_dir, hidden=hidden, intermediate=intermediate, vocab=vocab, seed=6820,
    )
    _mock_direct_loader(monkeypatch, raw_tensors)
    shard = TensorParallelShard(0, 1)
    draft_weights = DFlashWeights.load(draft_dir, draft_cfg, device, shard, online_mxfp8=online_mxfp8)
    model_cfg = _synthetic_target_config(hidden, vocab, draft_cfg)
    weights = SimpleNamespace(config=model_cfg, draft=draft_weights, shard=shard)

    input_gen = torch.Generator(device="cpu").manual_seed(6821)
    embedding = (torch.randn((vocab, hidden), generator=input_gen, dtype=torch.float32) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    head_bf16 = (
        embedding
        if tied
        else (torch.randn((vocab, hidden), generator=input_gen, dtype=torch.float32) * (hidden ** -0.5)).to(
            device=device, dtype=torch.bfloat16
        )
    )
    if head_quant == "mxfp8":
        head = mxfp8_draft_head(head_bf16)
    elif head_quant == "nvfp4":
        head = nvfp4_draft_head(head_bf16)
    else:
        head = head_bf16

    num_pages = 16
    caches = {
        f"draft{i}.{kind}": (
            torch.randn((num_pages, PAGE_TOKENS, 8, 128), generator=input_gen, dtype=torch.float32) * 0.1
        ).to(device=device, dtype=torch.float8_e4m3fn)
        for i in range(5)
        for kind in ("key", "value")
    }
    saved_caches = {name: tensor.view(torch.uint8).clone() for name, tensor in caches.items()}
    pool = SimpleNamespace(
        draft_attention=lambda layer, cfg: (caches[f"draft{layer}.key"], caches[f"draft{layer}.value"]),
        memory_capacity=torch.tensor([rows, num_pages], device=device, dtype=torch.int64),
    )

    metadata = replace(
        Metadata.allocate(tokens, rows, 4, device, samples=tokens),
        rotary_positions=torch.zeros((tokens, 3), dtype=torch.int64, device=device),
    )
    starts = torch.tensor([17, 127, 128, 0], device=device, dtype=torch.int64)
    lengths = torch.tensor([block_size, block_size, block_size, 0], device=device, dtype=torch.int32)
    states = torch.tensor([2, 0, 3, 1], device=device, dtype=torch.int64)
    page_table = torch.tensor(
        [
            [2, 7, 11, 14],
            [5, 9, 12, 15],
            [1, 4, 8, 13],
            [3, 6, 10, 0],
        ],
        device=device,
        dtype=torch.int32,
    )
    ids = torch.full((rows, block_size), draft_cfg.noise_token, device=device, dtype=torch.int64)
    ids[:, 0] = torch.tensor([5, 19, 41, 0], device=device, dtype=torch.int64)
    metadata.set(starts, lengths, states, page_table, ids, torch.tensor([rows], device=device, dtype=torch.int32))
    rotary_offsets = torch.tensor([11, 0, 23, 0], device=device, dtype=torch.int64)
    t_pos = metadata.positions + rotary_offsets[metadata.requests]
    metadata.rotary_positions.copy_(torch.stack((t_pos, t_pos + 50, t_pos + 100), dim=1))

    examples = {}
    with PreparationSession(device=device, autotune=False) as session:
        arena = ScratchArena(device)
        scratch = DFlashScratch.allocate(draft_cfg, shard, tokens, device, block_size=block_size)
        prepared = PreparedDFlashDraft(
            weights,
            scratch,
            metadata,
            pool,
            runtime=None,
            vocabulary_runtime=None,
            embedding_runtime=None,
            coordinator=None,
            session=session,
            name=f"mmflash.draft.{case}",
            workspace=arena,
            embedding=embedding,
            head=head,
            page_tokens=PAGE_TOKENS,
            examples=examples,
        )
        # Verify shared zero-initialized tail_key/tail_value declaration tensors across all layers.
        tail_key_storage = examples[("dflash.draft.tail_key", torch.float8_e4m3fn, device)]
        tail_val_storage = examples[("dflash.draft.tail_value", torch.float8_e4m3fn, device)]
        assert torch.all(tail_key_storage.view(torch.uint8) == 0)
        assert torch.all(tail_val_storage.view(torch.uint8) == 0)

        out_hidden = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)
        out_logits = torch.empty((tokens, vocab), device=device, dtype=torch.bfloat16)

        def capture_fn():
            h, logits = prepared.forward(metadata)
            out_hidden.copy_(h)
            out_logits.copy_(logits)

        arena.finalize()
        forward = compile_forward(capture_fn)
        forward()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            forward()

        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated

        # Committed paged draft KV history must never be mutated by block proposals.
        for name, tensor in caches.items():
            assert torch.equal(tensor.view(torch.uint8), saved_caches[name]), (case, name)

        def _eager_reference(
            weight_map: dict[str, torch.Tensor], *, check_modules: bool
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = F.embedding(ids.reshape(-1), embedding)
            for layer_idx in range(5):
                p = f"layers.{layer_idx}."
                in_norm = _rms(x, weight_map[p + "input_layernorm.weight"])
                q = F.linear(in_norm, weight_map[p + "self_attn.q_proj.weight"]).view(tokens, 32, 128)
                k = F.linear(in_norm, weight_map[p + "self_attn.k_proj.weight"]).view(tokens, 8, 128)
                v = F.linear(in_norm, weight_map[p + "self_attn.v_proj.weight"]).view(tokens, 8, 128)
                q = _rotary(_rms(q, weight_map[p + "self_attn.q_norm.weight"]), metadata.rotary_positions)
                k = _rotary(_rms(k, weight_map[p + "self_attn.k_norm.weight"]), metadata.rotary_positions)
                k_fp8 = k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                v_fp8 = v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

                attended = torch.zeros((tokens, 32, 128), device=device, dtype=torch.bfloat16)
                k_hist_pool = caches[f"draft{layer_idx}.key"]
                v_hist_pool = caches[f"draft{layer_idx}.value"]
                for row in range(3):
                    start = int(starts[row])
                    q_row = q[row * block_size:(row + 1) * block_size]
                    hist_k_parts, hist_v_parts = [], []
                    for pos in range(start):
                        pg = int(page_table[row, pos // PAGE_TOKENS])
                        off = pos % PAGE_TOKENS
                        hist_k_parts.append(k_hist_pool[pg, off])
                        hist_v_parts.append(v_hist_pool[pg, off])
                    hist_k = torch.stack(hist_k_parts, dim=0)
                    hist_v = torch.stack(hist_v_parts, dim=0)
                    full_k = torch.cat((hist_k, k_fp8[row * block_size:(row + 1) * block_size]), dim=0).bfloat16().repeat_interleave(4, dim=1)
                    full_v = torch.cat((hist_v, v_fp8[row * block_size:(row + 1) * block_size]), dim=0).bfloat16().repeat_interleave(4, dim=1)
                    scores = torch.einsum("qhd,khd->hqk", q_row.float(), full_k.float()) * (128.0 ** -0.5)
                    attended[row * block_size:(row + 1) * block_size] = torch.einsum(
                        "hqk,khd->qhd", scores.softmax(-1), full_v.float()
                    ).to(torch.bfloat16)

                attn_out = F.linear(attended.flatten(1), weight_map[p + "self_attn.o_proj.weight"])
                if check_modules:
                    # Verify each layer's compiled noncausal DFlashAttention and MLP against eager references.
                    _, attn_mod, _, mlp_mod, red_mod = prepared.layers[layer_idx]
                    actual_attn_out = attn_mod(in_norm, metadata)
                    for row in range(3):
                        row_slice = slice(row * block_size, (row + 1) * block_size)
                        layer_attn_err = _relative_l2(actual_attn_out[row_slice], attn_out[row_slice])
                        assert layer_attn_err < op_max_err, (case, layer_idx, row, layer_attn_err)
                    assert torch.all(actual_attn_out[3 * block_size:] == 0), (case, layer_idx, "inactive row")
                x = x + attn_out
                post = _rms(x, weight_map[p + "post_attention_layernorm.weight"])
                gate = F.linear(post, weight_map[p + "mlp.gate_proj.weight"])
                up = F.linear(post, weight_map[p + "mlp.up_proj.weight"])
                mlp_out = F.linear(F.silu(gate) * up, weight_map[p + "mlp.down_proj.weight"])
                if check_modules:
                    actual_mlp_out = red_mod(mlp_mod(post))
                    layer_mlp_err = _relative_l2(actual_mlp_out[: 3 * block_size], mlp_out[: 3 * block_size])
                    assert layer_mlp_err < op_max_err, (case, layer_idx, "mlp", layer_mlp_err)
                x = x + mlp_out

            hidden_ref = _rms(x, weight_map["norm.weight"])
            return hidden_ref, F.linear(hidden_ref, head_bf16)

        bf16_weights = {name: tensor.to(device) for name, tensor in raw_tensors.items()}
        if online_mxfp8:
            from b12x.quantization.mxfp8 import dequantize_mxfp8_rows_torch, quantize_mxfp8_rows_torch

            # Quantize and dequantize each eligible draft linear independently so the reference
            # reflects MXFP8 weight rounding while still validating packed qkv/gate_up layouts.
            ref_weights: dict[str, torch.Tensor] = {}
            for name, tensor in bf16_weights.items():
                if name.startswith("layers.") and tensor.ndim == 2:
                    encoded = quantize_mxfp8_rows_torch(tensor)
                    ref_weights[name] = dequantize_mxfp8_rows_torch(
                        encoded.values, encoded.scale_rows
                    ).to(torch.bfloat16)
                else:
                    ref_weights[name] = tensor
        else:
            ref_weights = bf16_weights

        ref_hidden, ref_logits = _eager_reference(ref_weights, check_modules=True)

        active = slice(0, 3 * block_size)
        hidden_err = _relative_l2(out_hidden[active], ref_hidden[active])
        logits_err = _relative_l2(out_logits[active], ref_logits[active])
        assert hidden_err < end_max_err, (case, hidden_err)
        assert logits_err < end_max_err, (case, logits_err)
        if online_mxfp8:
            bf16_hidden, bf16_logits = _eager_reference(bf16_weights, check_modules=False)
            hidden_cos = float(
                F.cosine_similarity(out_hidden[active].float().reshape(-1), bf16_hidden[active].float().reshape(-1), dim=0)
            )
            logits_cos = float(
                F.cosine_similarity(out_logits[active].float().reshape(-1), bf16_logits[active].float().reshape(-1), dim=0)
            )
            assert hidden_cos > 0.985, (case, hidden_cos)
            assert logits_cos > 0.985, (case, logits_cos)
        graph.reset()


@pytest.mark.parametrize("endpoint", [1, 127, 128, 129, 255, 256, 257])
@pytest.mark.parametrize("rotary_offset", [False, True])
@torch.no_grad()
def test_mmflash_paged_draft_state_transfer_snapshot_branch_restore(tmp_path, endpoint, rotary_offset):
    """PreparedStateTransfer preserves paged draft0..draft4 planes (and respects draft_state=False exclusions)."""
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state_transfer import PreparedStateTransfer, StateCommands

    device = torch.device("cuda:0")
    draft_cfg, _ = _make_synthetic_dflash_snapshot(
        tmp_path / f"mmflash-transfer-{endpoint}-{rotary_offset}",
        hidden=256, intermediate=512, vocab=512, seed=6830,
    )
    model_cfg = _synthetic_target_config(256, 512, draft_cfg)
    pool = ContinuationPool.for_model(
        model_cfg, 4, 36, device, mtp=True, verification_width=16, rotary_offset=rotary_offset,
    )
    commands = StateCommands.allocate(device, capacity=2)
    tables = torch.arange(36, device=device, dtype=torch.int32).view(2, 18)
    requests = DeviceRequestState.allocate(device, vocab_size=512, capacity=2)
    requests.consumed_tokens.fill_(endpoint)

    # 1. Full speculative state transfer (draft_state=True): snapshot slot 1 -> 3, then branch/restore 3 -> 2.
    transfer = PreparedStateTransfer(
        pool,
        commands,
        tables,
        pages=pool.partial_pages(),
        page_tokens=PAGE_TOKENS,
        state_rows=torch.tensor([[1] * 8, [2] * 8], device=device),
        requests=requests,
    )
    transfer.prepare()
    pool.backing[1].random_(0, 256)
    pool.region("consumed_tokens")[1] = endpoint
    if rotary_offset:
        pool.region(ROTARY_OFFSET)[1] = 37
    for page in pool.pages.values():
        page.random_(0, 256)

    commands.request_slots[0] = 0
    commands.source_slots[0], commands.destination_slots[0] = 1, 3
    commands.expected_consumed[0], commands.num_ops[0] = endpoint, 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        transfer.validate()
        transfer.apply()
    allocated = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == allocated
    assert not commands.errors.count_nonzero()

    for region in pool.layout.regions:
        if region.name not in pool.pages:
            assert torch.equal(
                pool.region(region.name)[3].view(torch.uint8),
                pool.region(region.name)[1].view(torch.uint8),
            ), region.name
    if rotary_offset:
        assert int(pool.region(ROTARY_OFFSET)[3, 0].item()) == 37

    partial = endpoint % PAGE_TOKENS
    page_idx = endpoint // PAGE_TOKENS
    src_page = int(tables[0, page_idx].item())
    dst_page = int(tables[1, page_idx].item())
    saved_snapshot = pool.backing[3].clone()

    commands.request_slots[0] = 1
    commands.source_slots[0], commands.destination_slots[0] = 3, 2
    graph.replay()
    torch.cuda.synchronize()
    assert not commands.errors.count_nonzero()
    assert torch.equal(pool.backing[3], saved_snapshot)
    if rotary_offset:
        assert int(pool.region(ROTARY_OFFSET)[2, 0].item()) == 37
    if partial > 0:
        for layer in range(5):
            for kind in ("key", "value"):
                k_or_v = pool.pages[f"draft{layer}.{kind}"].view(-1, PAGE_TOKENS, 8, 128)
                assert torch.equal(k_or_v[dst_page, :partial], k_or_v[src_page, :partial]), (endpoint, layer, kind)
    graph.reset()

    # 2. --include-no-mtp transfer (draft_state=False): excluded draft0..draft4 planes remain untouched on restore.
    if partial > 0:
        commands.num_ops.zero_()
        excluded = tuple(name for name in pool.pages if name.startswith("draft"))
        no_mtp_transfer = PreparedStateTransfer(
            pool,
            commands,
            tables,
            pages=pool.partial_pages(),
            page_tokens=PAGE_TOKENS,
            state_rows=torch.tensor([[1] * 8, [2] * 8], device=device),
            requests=requests,
            excluded_regions=excluded,
        )
        no_mtp_transfer.prepare()
        for name in excluded:
            pool.pages[name][dst_page].fill_(17)
        before_draft = {name: pool.pages[name][dst_page].clone() for name in excluded}
        commands.request_slots[0] = 1
        commands.source_slots[0], commands.destination_slots[0] = 3, 2
        commands.num_ops[0] = 1
        no_mtp_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(no_mtp_graph):
            no_mtp_transfer.validate()
            no_mtp_transfer.apply()
        no_mtp_graph.replay()
        torch.cuda.synchronize()
        assert not commands.errors.count_nonzero()
        for name in excluded:
            assert torch.equal(pool.pages[name][dst_page], before_draft[name]), (endpoint, name)
        no_mtp_graph.reset()
