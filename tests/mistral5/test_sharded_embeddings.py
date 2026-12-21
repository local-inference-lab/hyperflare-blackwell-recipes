# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral CPU tests for 64-column TP-sharded Mistral 5 tok_embeddings.weight."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import bootstrap
from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder
from hyperflare_recipes.recipes.mistral5 import mtp as m5_mtp
from hyperflare_recipes.recipes.mistral5 import weights as m5_weights
from ignition.preparation import provenance
from ignition.preparation.scratch import ScratchArena


def _minimal_cfg(dim: int) -> SimpleNamespace:
    return SimpleNamespace(
        vocab_size=262144,
        dim=dim,
        n_heads=32,
        n_kv_heads=1,
        head_dim=256,
        hidden_dim=22528,
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        gdp=SimpleNamespace(
            n_qk_heads=40,
            n_v_heads=40,
            qk_head_dim=128,
            v_head_dim=64,
            num_householder=3,
            conv_kernel_size=4,
            q_dim=5120,
            k_dim=15360,
            v_dim=7680,
            output_dim=2560,
            beta_dim=120,
            conv_dim=5120 + 15360 + 7680,
        ),
        dsa=SimpleNamespace(n_heads=8, head_dim=128, topk=2048),
        moe=SimpleNamespace(
            num_experts=512,
            num_experts_per_tok=10,
            shared_intermediate_dim=7168,
            expert_hidden_dim=7168,
            expert_latent_dim=1536,
        ),
        blocks=(),
        validate_shard=lambda _s: None,
    )


def test_planned_shard_shapes_shards_aligned_embeddings_only() -> None:
    cfg_flash = _minimal_cfg(5632)
    assert m5_weights.planned_shard_shapes(cfg_flash, TensorParallelShard(0, 1))["embedding"] == (262144, 5632)
    assert m5_weights.planned_shard_shapes(cfg_flash, TensorParallelShard(0, 2))["embedding"] == (262144, 2816)
    assert m5_weights.planned_shard_shapes(cfg_flash, TensorParallelShard(0, 4))["embedding"] == (262144, 1408)
    assert m5_weights.planned_shard_shapes(cfg_flash, TensorParallelShard(0, 8))["embedding"] == (262144, 704)

    # Unaligned dim (100 % (2 * 64) != 0) remains replicated.
    cfg_unaligned = _minimal_cfg(100)
    assert m5_weights.planned_shard_shapes(cfg_unaligned, TensorParallelShard(0, 2))["embedding"] == (262144, 100)


@pytest.mark.parametrize("use_host_allocator", [False, True], ids=["device", "host_allocator"])
def test_load_embeddings_slices_and_records_valid_provenance(use_host_allocator: bool, tmp_path: Path) -> None:
    vocab, dim = 8, 256
    full = torch.arange(vocab * dim, dtype=torch.bfloat16).reshape(vocab, dim)
    entry = SimpleNamespace(shard="missing.safetensors", shape=(vocab, dim), dtype="BF16")
    manifest = SimpleNamespace(
        snapshot=tmp_path,
        tensors={"tok_embeddings.weight": entry},
        config=SimpleNamespace(dim=dim),
    )

    for rank in (0, 1):
        loader = object.__new__(m5_weights.Mistral5WeightLoader)
        loader.config = manifest.config
        loader.manifest = manifest
        loader.shard = TensorParallelShard(rank, 2)
        loader.device = torch.device("cpu")
        loader._open = True
        loader._overlay_keys = frozenset()
        loader._sources = {"tok_embeddings.weight": full}
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
        loader._require_open = lambda: None
        loader.mapped_host_bytes = 0

        if use_host_allocator:
            def _alloc(name, shape, dtype):
                buf = torch.empty(shape, dtype=dtype)
                return SimpleNamespace(host_view=buf, device_view=buf, nbytes=buf.numel() * buf.element_size())
            loader.host_allocator = _alloc
        else:
            loader.host_allocator = None

        out = loader.load_embeddings(temporary=False)
        c0, c1 = rank * 128, (rank + 1) * 128
        assert tuple(out.shape) == (vocab, 128)
        assert torch.equal(out, full[:, c0:c1])
        if use_host_allocator:
            assert loader.mapped_host_bytes == vocab * 128 * 2

        rec = provenance.lookup(out)
        assert rec is not None, f"missing provenance on rank {rank} (host_allocator={use_host_allocator})"
        assert rec["sources"][0]["tensor"] == "tok_embeddings.weight"
        assert rec["sources"][0]["ranges"] == ((0, vocab), (c0, c1))


def test_decoder_scratch_and_fail_closed_without_embedding_runtime() -> None:
    cfg = SimpleNamespace(
        dim=256,
        head_dim=64,
        n_heads=4,
        n_kv_heads=1,
        hidden_dim=512,
        vocab_size=32,
        norm_eps=1e-5,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        gdp=SimpleNamespace(
            n_qk_heads=2,
            n_v_heads=2,
            qk_head_dim=64,
            v_head_dim=64,
            num_householder=3,
            conv_kernel_size=4,
            q_dim=128,
            k_dim=384,
            v_dim=384,
            output_dim=128,
            beta_dim=6,
            conv_dim=128 + 384 + 384,
        ),
        dsa=SimpleNamespace(n_heads=2, head_dim=64, topk=4),
        moe=SimpleNamespace(num_experts=4, num_experts_per_tok=2, expert_latent_dim=64, shared_intermediate_dim=64),
        squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=False,
        blocks=(),
    )
    scratch_tp2 = m5_decoder.DecoderScratch.allocate(4, cfg, "cpu", world_size=2, compute_logits=False)
    assert scratch_tp2.local_embed_out is not None
    assert tuple(scratch_tp2.local_embed_out.shape) == (4, 128)
    sliced = scratch_tp2.rows(2)
    assert sliced.local_embed_out is not None
    assert tuple(sliced.local_embed_out.shape) == (2, 128)

    weights = m5_weights.Mistral5Weights(
        config=cfg,
        shard=TensorParallelShard(0, 2),
        embedding=torch.zeros((32, 128), dtype=torch.bfloat16),
        readout_logit=torch.zeros((3,), dtype=torch.float32),
        norm=torch.ones((256,), dtype=torch.bfloat16),
        lm_head=torch.zeros((16, 256), dtype=torch.bfloat16),
        blocks=(),
        mtp=None,
        allocated_bytes=0,
    )
    pool = SimpleNamespace(include_donor_indices=False)
    meta = m5_decoder.Mistral5Metadata.allocate(4, 1, 1, "cpu", steering=False)
    with pytest.raises(ValueError, match="embedding_runtime"):
        m5_decoder.PreparedMistral5Decoder(
            weights,
            pool,
            meta,
            mode="decode",
            compute_logits=False,
            session=SimpleNamespace(),
            workspace=ScratchArena("cpu"),
            moe_workspace=ScratchArena("cpu"),
            runtime=SimpleNamespace(world_size=2),
            embedding_runtime=None,
            name="dec.missing_emb_rt",
        )


def test_mtp_cache_write_lane_fail_closed_and_close_resources() -> None:
    lane = object.__new__(m5_mtp._MTPCacheWriteLane)
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    local_buf = torch.Tensor._make_subclass(_FakeCudaTensor, torch.zeros((4, 128), dtype=torch.bfloat16))
    for attr in (
        "token_ids", "input_hidden", "embedded", "fused_in", "local_residual",
        "residual", "normed", "qkv", "kw_idx", "slot_mapping",
        "local_state_rows", "local_positions",
    ):
        setattr(lane, attr, torch.zeros((1,)))
    lane.local_embedded = local_buf
    assert lane.disposable_tensors() == [local_buf]

    # Verify _collect_close_resources includes embedding_collective and deduplicates aliases.
    emb = object()
    shared = object()
    assert bootstrap._collect_close_resources((), (), emb, shared) == (emb, shared)
    assert bootstrap._collect_close_resources((), (), shared, shared) == (shared,)
