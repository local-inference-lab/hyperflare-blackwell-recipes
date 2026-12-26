# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Four-GPU TP=4 and DCP=1/4 collective parity and prepare_rank tests for Ling-3.3-flash.

Run on four assigned Blackwell (SM120/SM121) GPUs:

    CUDA_VISIBLE_DEVICES=0,1,2,3 FLARE_RUN_TP_CUDA_TESTS=1 pytest -v tests/recipes/test_ling33_tp_cuda.py
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.device_count() < 4,
    reason="requires four assigned CUDA devices and FLARE_RUN_TP_CUDA_TESTS=1",
)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(
        torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()
    )


def _quantize_block_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D [N, K] tensor into 128x128 block-FP8 (E4M3 + FP32 scale_inv)."""
    n, k = w.shape
    bn, bk = (n + 127) // 128, (k + 127) // 128
    wf = w.float()
    pad_n = bn * 128 - n
    pad_k = bk * 128 - k
    if pad_n or pad_k:
        wf = torch.nn.functional.pad(wf, (0, pad_k, 0, pad_n))
    blocks = wf.view(bn, 128, bk, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    scale_inv = (amax / 448.0).to(torch.float32)
    q = (
        (blocks / scale_inv[:, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    return q.view(bn * 128, bk * 128)[:n, :k].contiguous(), scale_inv.contiguous()


def _write_tp4_ling33_checkpoint(tmp_path: Path) -> None:
    """Write a deterministic 2-layer (KDA+Dense, CSA-MLA+16E Block-FP8 MoE) TP4-divisible checkpoint."""
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(7540)
    hidden, vocab = 512, 1024
    heads, head_dim = 32, 128
    q_lora_rank, kv_lora_rank = 128, 512
    qk_nope, qk_rope, v_dim = 128, 64, 128
    inter_dense, inter_moe, inter_shared = 512, 256, 512
    num_experts = 16

    raw_cfg = {
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": hidden,
            "intermediate_size": inter_dense,
            "first_k_dense_replace": 1,
            "moe_intermediate_size": inter_moe,
            "num_experts_per_tok": 4,
            "num_attention_heads": heads,
            "q_lora_rank": q_lora_rank,
            "kv_lora_rank": kv_lora_rank,
            "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope,
            "v_head_dim": v_dim,
            "num_experts": num_experts,
            "rope_theta": 20_000_000.0,
            "rms_norm_eps": 1e-6,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "routed_scaling_factor": 2.5,
            "n_group": 4,
            "topk_group": 2,
            "moe_shared_expert_intermediate_size": inter_shared,
            "num_shared_experts": 1,
            "layer_group_size": [1, 0],
            "short_conv_kernel_size": 4,
            "gated_attention_proj_granularity_type": "head_wise",
            "no_kda_lora": True,
            "kda_safe_gate": True,
            "kda_lower_bound": -5.0,
            "norm_topk_prob": True,
            "expert_swiglu_limit_list": [0, 10],
            "share_expert_swiglu_limit_list": [0, 10],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_compress_ratio": 4,
            "index_weighted_pooling": True,
            "index_k_norm_type": "LayerNorm",
            "index_k_norm_eps": 1e-5,
            "indexer_rope_interleave": True,
            "rope_interleave": True,
            "eos_token_id": 1,
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"version": "1.0"}))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": "</s>"})
    )

    def _randn(shape, scale=0.04, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(
            dtype
        )

    def _put_fp8(
        store: dict[str, torch.Tensor],
        name: str,
        rows: int,
        cols: int,
        scale: float = 0.04,
    ):
        w_q, s = _quantize_block_fp8(
            _randn((rows, cols), scale=scale, dtype=torch.float32)
        )
        store[f"{name}.weight"] = w_q
        store[f"{name}.weight_scale_inv"] = s

    tensors: dict[str, torch.Tensor] = {
        "model.word_embeddings.weight": _randn((vocab, hidden), scale=0.1),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": _randn((vocab, hidden), scale=0.05),
    }

    # Layer 0: KDA + Dense MLP
    tensors["model.layers.0.input_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    tensors["model.layers.0.post_attention_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    for proj in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
        _put_fp8(tensors, f"model.layers.0.attention.{proj}", heads * head_dim, hidden)
    _put_fp8(tensors, "model.layers.0.attention.o_proj", hidden, heads * head_dim)
    tensors["model.layers.0.attention.b_proj.weight"] = _randn(
        (heads, hidden), scale=0.05
    )
    for conv in ("q_conv1d", "k_conv1d", "v_conv1d"):
        tensors[f"model.layers.0.attention.{conv}.weight"] = _randn(
            (heads * head_dim, 1, 4), scale=0.1
        )
    tensors["model.layers.0.attention.A_log"] = torch.full(
        (heads,), -1.0, dtype=torch.float32
    )
    tensors["model.layers.0.attention.dt_bias"] = torch.zeros(
        heads * head_dim, dtype=torch.float32
    )
    tensors["model.layers.0.attention.o_norm.weight"] = torch.ones(
        head_dim, dtype=torch.bfloat16
    )
    _put_fp8(tensors, "model.layers.0.mlp.gate_proj", inter_dense, hidden)
    _put_fp8(tensors, "model.layers.0.mlp.up_proj", inter_dense, hidden)
    _put_fp8(tensors, "model.layers.0.mlp.down_proj", hidden, inter_dense)

    # Layer 1: CSA Sparse MLA + 16-expert Block-FP8 MoE
    tensors["model.layers.1.input_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    tensors["model.layers.1.post_attention_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    _put_fp8(tensors, "model.layers.1.attention.q_a_proj", q_lora_rank, hidden)
    tensors["model.layers.1.attention.q_a_layernorm.weight"] = torch.ones(
        q_lora_rank, dtype=torch.bfloat16
    )
    _put_fp8(
        tensors,
        "model.layers.1.attention.q_b_proj",
        heads * (qk_nope + qk_rope),
        q_lora_rank,
    )
    _put_fp8(
        tensors,
        "model.layers.1.attention.kv_a_proj_with_mqa",
        kv_lora_rank + qk_rope,
        hidden,
    )
    tensors["model.layers.1.attention.kv_a_layernorm.weight"] = torch.ones(
        kv_lora_rank, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.w_kc"] = _randn(
        (heads, qk_nope, kv_lora_rank), scale=0.04
    )
    tensors["model.layers.1.attention.w_vc"] = _randn(
        (heads, kv_lora_rank, v_dim), scale=0.04
    )
    tensors["model.layers.1.attention.g_proj.weight"] = _randn(
        (heads, hidden), scale=0.05
    )
    _put_fp8(tensors, "model.layers.1.attention.dense", hidden, heads * v_dim)
    tensors["model.layers.1.attention.indexer.wq_b.weight"] = _randn(
        (32 * 128, q_lora_rank), scale=0.04
    )
    tensors["model.layers.1.attention.indexer.wk.weight"] = _randn(
        (128, hidden), scale=0.05
    )
    tensors["model.layers.1.attention.indexer.wk_gate.weight"] = _randn(
        (128, hidden), scale=0.05
    )
    tensors["model.layers.1.attention.indexer.wk_gate_ape"] = _randn(
        (4, 128), scale=0.05
    )
    tensors["model.layers.1.attention.indexer.k_norm.weight"] = torch.ones(
        128, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.k_norm.bias"] = torch.zeros(
        128, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.weights_proj.weight"] = _randn(
        (32, hidden), scale=0.05
    )

    tensors["model.layers.1.mlp.gate.weight"] = _randn(
        (num_experts, hidden), scale=0.05, dtype=torch.float32
    )
    tensors["model.layers.1.mlp.gate.expert_bias"] = _randn(
        (num_experts,), scale=0.02, dtype=torch.float32
    )
    _put_fp8(
        tensors, "model.layers.1.mlp.shared_experts.gate_proj", inter_shared, hidden
    )
    _put_fp8(tensors, "model.layers.1.mlp.shared_experts.up_proj", inter_shared, hidden)
    _put_fp8(
        tensors, "model.layers.1.mlp.shared_experts.down_proj", hidden, inter_shared
    )
    for e in range(num_experts):
        _put_fp8(
            tensors, f"model.layers.1.mlp.experts.{e}.gate_proj", inter_moe, hidden
        )
        _put_fp8(tensors, f"model.layers.1.mlp.experts.{e}.up_proj", inter_moe, hidden)
        _put_fp8(
            tensors, f"model.layers.1.mlp.experts.{e}.down_proj", hidden, inter_moe
        )

    shard_file = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_file))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": sum(
                        t.numel() * t.element_size() for t in tensors.values()
                    )
                },
                "weight_map": {k: shard_file for k in tensors},
            }
        )
    )


@torch.no_grad()
def _decoder_parity_worker(
    rank: int,
    world_size: int,
    dcp_size: int,
    snapshot_str: str,
    rendezvous: str | None,
    ref_path_str: str,
    prompt_len: int,
) -> None:
    from ignition.preparation.capture import capture_forwards, reset_captured_graphs
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from ignition.preparation.collectives import CollectivePreparation
    from hyperflare_recipes.components.collectives import (
        create_all_gather_runtime,
        create_all_reduce_runtime,
    )
    from hyperflare_recipes.components.head_exchange import create_head_exchange
    from hyperflare_recipes.recipes.ling33.bootstrap import _combine_capture_collectives
    from hyperflare_recipes.recipes.ling33.config import Ling33Config
    from hyperflare_recipes.recipes.ling33.dcp import ContextParallel, ContextShards
    from hyperflare_recipes.recipes.ling33.decoder import PreparedLingDecoder
    from hyperflare_recipes.recipes.ling33.kda import KDAMetadata
    from hyperflare_recipes.recipes.ling33.pool import Ling33Pool
    from hyperflare_recipes.recipes.ling33.state import StepMetadata
    from hyperflare_recipes.recipes.ling33.weights import (
        Ling33WeightLoader,
        TensorParallelShard,
    )

    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)

    if world_size > 1:
        assert rendezvous is not None
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=5),
        )

    coordinator = None
    collective = None
    vocab_collective = None
    dcp_heads = None
    dcp_candidates = None
    graphs = {}
    try:
        cfg = Ling33Config.load(Path(snapshot_str))
        shard = TensorParallelShard(rank, world_size)
        weights = Ling33WeightLoader(Path(snapshot_str), cfg, shard, device).load()
        pool = Ling33Pool.allocate(
            cfg.layer_types,
            pages=8,
            slots=4,
            world_size=world_size,
            num_heads=cfg.num_attention_heads,
            head_dim=cfg.head_dim,
            hidden_size=cfg.hidden_size,
            device=device,
        )

        dcp_ctx = None
        if world_size > 1:
            coordinator = CollectivePreparation(dist.group.WORLD)
            collective = create_all_reduce_runtime(
                dist.group.WORLD,
                device,
                max_tokens=prompt_len,
                hidden_size=cfg.hidden_size,
            )
            local_vocab = int(weights.head.shape[0])
            vocab_collective = create_all_gather_runtime(
                dist.group.WORLD,
                device,
                max_rows=2,
                columns=local_vocab * world_size,
            )
            if dcp_size > 1:
                h_local = cfg.num_attention_heads // world_size
                q_abs_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
                cand_cols = (cfg.index_topk // cfg.index_compress_ratio) * 4
                dcp_heads = create_head_exchange(
                    dist.group.WORLD,
                    device,
                    max_rows=prompt_len,
                    heads=h_local * dcp_size,
                    head_dim=cfg.kv_lora_rank,
                    query_head_dim=q_abs_dim,
                )
                dcp_candidates = create_all_gather_runtime(
                    dist.group.WORLD,
                    device,
                    max_rows=prompt_len,
                    columns=cand_cols * dcp_size,
                )
                dcp_ctx = ContextParallel(
                    shards=ContextShards.on(rank, dcp_size, device),
                    heads=dcp_heads,
                    candidates=dcp_candidates,
                    coordinator=coordinator,
                    remote=False,
                )
        shards = (
            dcp_ctx.shards if dcp_ctx is not None else ContextShards.on(0, 1, device)
        )

        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"ling33-tp{world_size}-dcp{dcp_size}",
            workload_schema="tp-parity",
            numerical_policy="block-fp8",
            coordinator=coordinator,
        ) as session:
            session.register_scratch(arena)

            pre_tokens = torch.zeros(prompt_len, dtype=torch.int64, device=device)
            dec_tokens = torch.zeros(1, dtype=torch.int64, device=device)
            pre_src = torch.zeros(
                (prompt_len, cfg.hidden_size), dtype=torch.bfloat16, device=device
            )
            dec_src = torch.zeros(
                (1, cfg.hidden_size), dtype=torch.bfloat16, device=device
            )
            pre_kda = KDAMetadata.allocate(1, device)
            dec_kda = KDAMetadata.allocate(1, device)
            pre_step = StepMetadata.allocate(prompt_len, 1, 8, device)
            dec_step = StepMetadata.allocate(1, 1, 8, device)

            pre_dec = PreparedLingDecoder(
                weights,
                pre_src,
                pool.decoder,
                pre_kda,
                pre_step,
                mode="prefill",
                shards=shards,
                dcp=dcp_ctx,
                collective=collective,
                vocabulary_collective=vocab_collective,
                coordinator=coordinator,
                session=session,
                name="pre",
                workspace=arena,
                sample_rows=1,
            )
            dec_dec = PreparedLingDecoder(
                weights,
                dec_src,
                pool.decoder,
                dec_kda,
                dec_step,
                mode="decode",
                shards=shards,
                dcp=dcp_ctx,
                collective=collective,
                vocabulary_collective=vocab_collective,
                coordinator=coordinator,
                session=session,
                name="dec",
                workspace=arena,
                sample_rows=1,
            )
            session.tune(show_progress=False)
            arena.release_preparation()

            pre_out = torch.empty(
                (1, cfg.vocab_size), dtype=torch.bfloat16, device=device
            )
            dec_out = torch.empty(
                (1, cfg.vocab_size), dtype=torch.bfloat16, device=device
            )
            sample_idx = torch.tensor(
                [prompt_len - 1], dtype=torch.int64, device=device
            )

            def run_pre() -> None:
                emb = torch.nn.functional.embedding(pre_tokens, weights.embedding)
                normed = pre_dec.forward_hidden(emb, pre_kda, pre_step)
                logits = pre_dec.project_logits(normed.index_select(0, sample_idx))
                pre_out.copy_(logits)

            def run_dec() -> None:
                logits = dec_dec(dec_tokens, dec_kda, dec_step)
                dec_out.copy_(logits)

            cap_coll = _combine_capture_collectives(
                collective, vocab_collective, dcp_heads, dcp_candidates
            )
            stream = torch.cuda.Stream(device=device)
            graphs, _ = capture_forwards(
                {"prefill": run_pre, "decode": run_dec},
                {
                    "prefill": GraphSignature("prefill", 1, prompt_len),
                    "decode": GraphSignature("decode", 1, 1),
                },
                session=session,
                device=device,
                stream=stream,
                pool=torch.cuda.graph_pool_handle(),
                collective=cap_coll,
                coordinator=coordinator,
                compile_decoder=False,
                report_catalog=False,
            )
            session.freeze()

            # Deterministic token sequence
            gen = torch.Generator().manual_seed(999)
            seq = torch.randint(
                0, cfg.vocab_size, (prompt_len + 2,), generator=gen, dtype=torch.int64
            )
            pages = torch.arange(8, dtype=torch.int32, device=device)

            # Prefill prompt_len tokens into state row 1
            pre_tokens.copy_(seq[:prompt_len].to(device))
            pre_kda.query_start_loc.copy_(
                torch.tensor([0, prompt_len], dtype=torch.int32, device=device)
            )
            pre_kda.convolution_slots.fill_(1)
            pre_kda.fresh.fill_(True)
            pre_kda.initial_state_indices.zero_()
            pre_kda.final_state_indices.fill_(1)
            pre_kda.accepted_tokens.fill_(1)
            pre_kda.num_seqs.fill_(1)
            pre_kda.num_tokens.fill_(prompt_len)

            pre_step.positions.copy_(
                torch.arange(prompt_len, dtype=torch.int64, device=device)
            )
            pre_step.requests.zero_()
            pre_step.state_slots.fill_(1)
            pre_step.query_start_loc.copy_(
                torch.tensor([0, prompt_len], dtype=torch.int32, device=device)
            )
            pre_step.block_table[0].copy_(pages)
            pre_step.live_tokens.fill_(prompt_len)
            pre_step.live_sequences.fill_(1)

            if coordinator is not None:
                coordinator.barrier("pre_replay", coordinator.ranks)
            graphs["prefill"].replay()
            torch.cuda.synchronize(device)
            logits_pre = pre_out.clone().cpu()

            # Two decode steps
            dec_logits: list[torch.Tensor] = []
            for step_i in range(2):
                pos = prompt_len + step_i
                dec_tokens.copy_(seq[pos : pos + 1].to(device))
                dec_kda.query_start_loc.copy_(
                    torch.tensor([0, 1], dtype=torch.int32, device=device)
                )
                dec_kda.convolution_slots.fill_(1)
                dec_kda.fresh.fill_(False)
                dec_kda.state_indices[:, 0].fill_(1)
                dec_kda.accepted_tokens.fill_(1)
                dec_kda.num_seqs.fill_(1)
                dec_kda.num_tokens.fill_(1)

                dec_step.positions.fill_(pos)
                dec_step.requests.zero_()
                dec_step.state_slots.fill_(1)
                dec_step.query_start_loc.copy_(
                    torch.tensor([0, 1], dtype=torch.int32, device=device)
                )
                dec_step.block_table[0].copy_(pages)
                dec_step.live_tokens.fill_(1)
                dec_step.live_sequences.fill_(1)

                if coordinator is not None:
                    coordinator.barrier(f"dec_replay_{step_i}", coordinator.ranks)
                graphs["decode"].replay()
                torch.cuda.synchronize(device)
                dec_logits.append(dec_out.clone().cpu())

        if world_size == 1:
            torch.save({"pre": logits_pre, "dec": dec_logits}, ref_path_str)
        else:
            # Verify bit-identical replicated logits across all 4 ranks
            gathered_pre: list[torch.Tensor | None] = [None] * world_size
            gathered_dec: list[list[torch.Tensor] | None] = [None] * world_size
            dist.all_gather_object(gathered_pre, logits_pre)
            dist.all_gather_object(gathered_dec, dec_logits)
            if rank == 0:
                for r in range(1, world_size):
                    assert torch.equal(gathered_pre[0], gathered_pre[r]), (
                        f"dcp={dcp_size} prefill rank {r} diverged from rank 0"
                    )
                    for step_i in range(2):
                        assert torch.equal(
                            gathered_dec[0][step_i], gathered_dec[r][step_i]
                        ), f"dcp={dcp_size} decode[{step_i}] rank {r} diverged"

                ref = torch.load(ref_path_str, weights_only=True)
                cos_pre = _cosine(logits_pre, ref["pre"])
                cos_d0 = _cosine(dec_logits[0], ref["dec"][0])
                cos_d1 = _cosine(dec_logits[1], ref["dec"][1])
                assert cos_pre > 0.997, f"dcp={dcp_size} prefill cos={cos_pre:.6f}"
                assert cos_d0 > 0.997, f"dcp={dcp_size} decode[0] cos={cos_d0:.6f}"
                assert cos_d1 > 0.997, f"dcp={dcp_size} decode[1] cos={cos_d1:.6f}"
    finally:
        reset_captured_graphs(graphs.values())
        for res in (
            dcp_candidates,
            dcp_heads,
            vocab_collective,
            collective,
            coordinator,
        ):
            if res is not None and hasattr(res, "close"):
                res.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("dcp_size", [1, 4])
def test_ling33_tp4_dcp_decoder_parity(tmp_path, dcp_size):
    """Verify real 4-GPU TP=4 + DCP=1/4 2-layer decoder (KDA+Dense, CSA-MLA+EP4 MoE, LM head) matches 1-GPU reference."""
    import torch.multiprocessing as mp

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _write_tp4_ling33_checkpoint(ckpt)
    ref_path = tmp_path / "ref.pt"
    prompt_len = 64

    # 1-GPU reference in a clean child process so parent never initializes CUDA.
    mp.spawn(
        _decoder_parity_worker,
        args=(1, 1, str(ckpt), None, str(ref_path), prompt_len),
        nprocs=1,
        join=True,
    )
    # 4-GPU TP4 + DCP{1,4} run
    mp.spawn(
        _decoder_parity_worker,
        args=(
            4,
            dcp_size,
            str(ckpt),
            (tmp_path / f"gloo_dcp{dcp_size}").as_uri(),
            str(ref_path),
            prompt_len,
        ),
        nprocs=4,
        join=True,
    )


@torch.no_grad()
def _sparse_dcp4_mla_worker(
    rank: int,
    world_size: int,
    snapshot_str: str,
    rendezvous: str | None,
    ref_path_str: str,
) -> None:
    """Exercise >2048-token sparse CSA C4 pool selection + 4-rank PCIe candidate/head exchange."""
    from ignition.preparation.capture import capture_forwards, reset_captured_graphs
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from ignition.preparation.collectives import CollectivePreparation
    from hyperflare_recipes.components.collectives import (
        PreparedAllReduce,
        create_all_gather_runtime,
        create_all_reduce_runtime,
    )
    from hyperflare_recipes.components.head_exchange import create_head_exchange
    from hyperflare_recipes.recipes.ling33.bootstrap import _combine_capture_collectives
    from hyperflare_recipes.recipes.ling33.config import Ling33Config
    from hyperflare_recipes.recipes.ling33.dcp import ContextParallel, ContextShards
    from hyperflare_recipes.recipes.ling33.mla import PreparedLingMLA
    from hyperflare_recipes.recipes.ling33.rotary import BailingRotary
    from hyperflare_recipes.recipes.ling33.state import MLAState, StepMetadata
    from hyperflare_recipes.recipes.ling33.weights import (
        Ling33WeightLoader,
        TensorParallelShard,
    )

    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    seq_len = 2060  # > 2048 tokens -> 515 complete C4 pools > pool_topk=512
    pages = 10

    if world_size > 1:
        assert rendezvous is not None
        dist.init_process_group(
            "gloo",
            init_method=rendezvous,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=5),
        )

    coordinator = None
    collective = None
    dcp_heads = None
    dcp_candidates = None
    graphs = {}
    try:
        cfg = Ling33Config.load(Path(snapshot_str))
        shard = TensorParallelShard(rank, world_size)
        weights = Ling33WeightLoader(Path(snapshot_str), cfg, shard, device).load()
        mla_w = weights.layers[1].attention
        state = MLAState.allocate(pages=pages, slots=4, device=device)
        rotary = BailingRotary(cfg.qk_rope_head_dim, cfg.rope_theta, device)

        dcp_ctx = None
        if world_size > 1:
            coordinator = CollectivePreparation(dist.group.WORLD)
            collective = create_all_reduce_runtime(
                dist.group.WORLD,
                device,
                max_tokens=seq_len,
                hidden_size=cfg.hidden_size,
            )
            h_local = cfg.num_attention_heads // world_size
            q_abs_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
            cand_cols = (cfg.index_topk // cfg.index_compress_ratio) * 4
            dcp_heads = create_head_exchange(
                dist.group.WORLD,
                device,
                max_rows=seq_len,
                heads=h_local * world_size,
                head_dim=cfg.kv_lora_rank,
                query_head_dim=q_abs_dim,
            )
            dcp_candidates = create_all_gather_runtime(
                dist.group.WORLD,
                device,
                max_rows=seq_len,
                columns=cand_cols * world_size,
            )
            dcp_ctx = ContextParallel(
                shards=ContextShards.on(rank, world_size, device),
                heads=dcp_heads,
                candidates=dcp_candidates,
                coordinator=coordinator,
                remote=False,
            )
        shards = (
            dcp_ctx.shards if dcp_ctx is not None else ContextShards.on(0, 1, device)
        )

        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"ling33-sparse-mla-w{world_size}",
            workload_schema="sparse-csa-dcp4",
            numerical_policy="block-fp8",
            coordinator=coordinator,
        ) as session:
            session.register_scratch(arena)

            pre_in = torch.zeros(
                (seq_len, cfg.hidden_size), dtype=torch.bfloat16, device=device
            )
            dec_in = torch.zeros(
                (1, cfg.hidden_size), dtype=torch.bfloat16, device=device
            )
            pre_step = StepMetadata.allocate(seq_len, 1, pages, device)
            dec_step = StepMetadata.allocate(1, 1, pages, device)

            pre_mla = PreparedLingMLA(
                mla_w,
                pre_in,
                state,
                pre_step,
                rotary,
                mode="prefill",
                shards=shards,
                dcp=dcp_ctx,
                pool_topk=cfg.index_pool_topk,
                eps=cfg.rms_norm_eps,
                index_k_norm_eps=cfg.index_k_norm_eps,
                session=session,
                name="sparse_pre",
                workspace=arena,
            )
            dec_mla = PreparedLingMLA(
                mla_w,
                dec_in,
                state,
                dec_step,
                rotary,
                mode="decode",
                shards=shards,
                dcp=dcp_ctx,
                pool_topk=cfg.index_pool_topk,
                eps=cfg.rms_norm_eps,
                index_k_norm_eps=cfg.index_k_norm_eps,
                session=session,
                name="sparse_dec",
                workspace=arena,
            )
            pre_ar = (
                PreparedAllReduce(
                    pre_in,
                    pre_in,
                    runtime=collective,
                    session=session,
                    coordinator=coordinator,
                    name="sparse_pre_ar",
                ).functional(session=session)
                if collective is not None
                else None
            )
            dec_ar = (
                PreparedAllReduce(
                    dec_in,
                    dec_in,
                    runtime=collective,
                    session=session,
                    coordinator=coordinator,
                    name="sparse_dec_ar",
                ).functional(session=session)
                if collective is not None
                else None
            )
            session.tune(show_progress=False)
            arena.release_preparation()

            pre_out = torch.empty_like(pre_in)
            dec_out = torch.empty_like(dec_in)

            def run_pre() -> None:
                y = pre_mla(pre_in, pre_step)
                if pre_ar is not None:
                    y = pre_ar(y)
                pre_out.copy_(y)

            def run_dec() -> None:
                y = dec_mla(dec_in, dec_step)
                if dec_ar is not None:
                    y = dec_ar(y)
                dec_out.copy_(y)

            cap_coll = _combine_capture_collectives(
                collective, dcp_heads, dcp_candidates
            )
            stream = torch.cuda.Stream(device=device)
            graphs, _ = capture_forwards(
                {"prefill": run_pre, "decode": run_dec},
                {
                    "prefill": GraphSignature("prefill", 1, seq_len),
                    "decode": GraphSignature("decode", 1, 1),
                },
                session=session,
                device=device,
                stream=stream,
                pool=torch.cuda.graph_pool_handle(),
                collective=cap_coll,
                coordinator=coordinator,
                compile_decoder=False,
                report_catalog=False,
            )
            session.freeze()

            gen = torch.Generator().manual_seed(2060)
            x_all = (
                torch.randn(
                    (seq_len + 2, cfg.hidden_size), generator=gen, dtype=torch.float32
                )
                * 0.25
            ).to(torch.bfloat16)
            page_ids = torch.arange(pages, dtype=torch.int32, device=device)

            pre_in.copy_(x_all[:seq_len].to(device))
            pre_step.positions.copy_(
                torch.arange(seq_len, dtype=torch.int64, device=device)
            )
            pre_step.requests.zero_()
            pre_step.state_slots.fill_(1)
            pre_step.query_start_loc.copy_(
                torch.tensor([0, seq_len], dtype=torch.int32, device=device)
            )
            pre_step.block_table[0].copy_(page_ids)
            pre_step.live_tokens.fill_(seq_len)
            pre_step.live_sequences.fill_(1)

            if coordinator is not None:
                coordinator.barrier("sparse_pre", coordinator.ranks)
            graphs["prefill"].replay()
            torch.cuda.synchronize(device)
            y_pre = pre_out[-8:].clone().cpu()

            y_decs: list[torch.Tensor] = []
            for step_i in range(2):
                pos = seq_len + step_i
                dec_in.copy_(x_all[pos : pos + 1].to(device))
                dec_step.positions.fill_(pos)
                dec_step.requests.zero_()
                dec_step.state_slots.fill_(1)
                dec_step.query_start_loc.copy_(
                    torch.tensor([0, 1], dtype=torch.int32, device=device)
                )
                dec_step.block_table[0].copy_(page_ids)
                dec_step.live_tokens.fill_(1)
                dec_step.live_sequences.fill_(1)

                if coordinator is not None:
                    coordinator.barrier(f"sparse_dec_{step_i}", coordinator.ranks)
                graphs["decode"].replay()
                torch.cuda.synchronize(device)
                y_decs.append(dec_out.clone().cpu())

        if world_size == 1:
            torch.save({"pre": y_pre, "dec": y_decs}, ref_path_str)
        else:
            g_pre: list[torch.Tensor | None] = [None] * world_size
            g_dec: list[list[torch.Tensor] | None] = [None] * world_size
            dist.all_gather_object(g_pre, y_pre)
            dist.all_gather_object(g_dec, y_decs)
            if rank == 0:
                for r in range(1, world_size):
                    assert torch.equal(g_pre[0], g_pre[r])
                    for step_i in range(2):
                        assert torch.equal(g_dec[0][step_i], g_dec[r][step_i])
                ref = torch.load(ref_path_str, weights_only=True)
                cos_pre = _cosine(y_pre, ref["pre"])
                cos_d0 = _cosine(y_decs[0], ref["dec"][0])
                cos_d1 = _cosine(y_decs[1], ref["dec"][1])
                assert cos_pre > 0.998, f"sparse dcp4 prefill cos={cos_pre:.6f}"
                assert cos_d0 > 0.998, f"sparse dcp4 decode[0] cos={cos_d0:.6f}"
                assert cos_d1 > 0.998, f"sparse dcp4 decode[1] cos={cos_d1:.6f}"
    finally:
        reset_captured_graphs(graphs.values())
        for res in (dcp_candidates, dcp_heads, collective, coordinator):
            if res is not None and hasattr(res, "close"):
                res.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def test_ling33_tp4_dcp4_sparse_csa_selection_over_2048_tokens(tmp_path):
    """Verify real 4-GPU DCP=4 sparse top-512 C4 pool exchange + head exchange over >2048 tokens."""
    import torch.multiprocessing as mp

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _write_tp4_ling33_checkpoint(ckpt)
    ref_path = tmp_path / "sparse_ref.pt"

    mp.spawn(
        _sparse_dcp4_mla_worker,
        args=(1, str(ckpt), None, str(ref_path)),
        nprocs=1,
        join=True,
    )
    mp.spawn(
        _sparse_dcp4_mla_worker,
        args=(4, str(ckpt), (tmp_path / "gloo_sparse").as_uri(), str(ref_path)),
        nprocs=4,
        join=True,
    )


@torch.no_grad()
def _prepare_rank_tp4_dcp4_worker(
    rank: int, snapshot_str: str, rendezvous: str, cache_dir: str
) -> None:
    from hyperflare_recipes.recipes.ling33.bootstrap import (
        PreparationConfig,
        prepare_rank,
    )
    from hyperflare_recipes.recipes.ling33.recipe import (
        RECIPE,
        Ling33ContextParallelParameters,
        PromptLogprobsParameters,
        usage,
    )

    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(minutes=5),
    )
    prepared = None
    try:
        params = replace(
            RECIPE.parameters,
            max_concurrency=2,
            prefill_chunk=512,
            compiled_forwards=False,
            context_parallel=Ling33ContextParallelParameters(size=4),
            prompt_logprobs=PromptLogprobsParameters(enabled=True),
        )
        prep_cfg = PreparationConfig(
            parameters=params,
            devices=(0, 1, 2, 3),
            context=4096,
            pages=16,
            minimum_pages=8,
            kernel_cache=Path(cache_dir) / f"rank{rank}",
        )
        prepared = prepare_rank(
            Path(snapshot_str), prep_cfg, rank=rank, group=dist.group.WORLD
        )
        rank_usage = usage(prepared)
        assert len(rank_usage) == 1
        assert rank_usage[0].pages == 16
        assert rank_usage[0].free_bytes > 0
        assert prepared.server_config["page_tokens"] == 1024
        kinds = {sig.kind for sig in prepared.signatures.values()}
        assert {
            "prefill",
            "terminal_prefill",
            "scored_prefill",
            "decode",
            "resume",
            "init",
            "restore",
            "snapshot",
        } <= kinds
        dec1_owner = getattr(
            prepared.forwards["decode1"], "owner", prepared.forwards["decode1"]
        )
        dec2_owner = getattr(
            prepared.forwards["decode2"], "owner", prepared.forwards["decode2"]
        )
        assert dec1_owner.step_meta.token_block_table is None
        assert dec2_owner.step_meta.token_block_table is not None
    finally:
        if prepared is not None:
            prepared.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_ling33_tp4_dcp4_prepare_rank_end_to_end(tmp_path):
    """Verify real 4-GPU TP=4 + DCP=4 prepare_rank() + usage() end-to-end across all graph kinds."""
    import torch.multiprocessing as mp

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _write_tp4_ling33_checkpoint(ckpt)
    mp.spawn(
        _prepare_rank_tp4_dcp4_worker,
        args=(
            str(ckpt),
            (tmp_path / "gloo_prep").as_uri(),
            str(tmp_path / "kcache"),
        ),
        nprocs=4,
        join=True,
    )
