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
        local_expert_intermediate_for_block=lambda _b, s: 7168 // s.world_size,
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


def test_load_embeddings_on_disk_safetensors_get_slice_and_provenance(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    vocab, dim = 8, 256
    full = torch.arange(vocab * dim, dtype=torch.bfloat16).reshape(vocab, dim)
    shard_file = tmp_path / "model-00001.safetensors"
    save_file({"tok_embeddings.weight": full}, str(shard_file))
    entry = SimpleNamespace(shard=shard_file.name, shape=(vocab, dim), dtype="BF16")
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
        loader._sources = {}
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
        loader._require_open = lambda: None
        loader.mapped_host_bytes = 0

        def _alloc(name, shape, dtype):
            buf = torch.empty(shape, dtype=dtype)
            return SimpleNamespace(host_view=buf, device_view=buf, nbytes=buf.numel() * buf.element_size())

        loader.host_allocator = _alloc
        out = loader.load_embeddings(temporary=False)
        c0, c1 = rank * 128, (rank + 1) * 128
        assert tuple(out.shape) == (vocab, 128)
        assert torch.equal(out, full[:, c0:c1])
        assert loader.mapped_host_bytes == vocab * 128 * 2
        rec = provenance.lookup(out)
        assert rec is not None
        assert rec["sources"][0]["tensor"] == "tok_embeddings.weight"
        assert rec["sources"][0]["ranges"] == ((0, vocab), (c0, c1))


def test_sharded_embedding_positive_dispatch_and_mtp_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    class _FakeShardedEmbed:
        def __init__(self, weight, token_ids, local_out, full_out, *, runtime, coordinator=None, session=None, name="", num_rows=None):
            calls.append(
                {
                    "name": name,
                    "weight_shape": tuple(weight.shape),
                    "local_shape": tuple(local_out.shape),
                    "full_shape": tuple(full_out.shape),
                    "runtime": runtime,
                    "coordinator": coordinator,
                }
            )

    monkeypatch.setattr(m5_decoder, "PreparedShardedEmbedding", _FakeShardedEmbed)
    monkeypatch.setattr(m5_mtp, "PreparedShardedEmbedding", _FakeShardedEmbed)
    class _StopAfterEmbed(RuntimeError):
        pass
    monkeypatch.setattr(m5_decoder, "prepare_triton", lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterEmbed()))
    monkeypatch.setattr(m5_mtp, "prepare_projection", lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterEmbed()))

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
            n_qk_heads=2, n_v_heads=2, qk_head_dim=64, v_head_dim=64, num_householder=3,
            conv_kernel_size=4, q_dim=128, k_dim=384, v_dim=384, output_dim=128, beta_dim=6,
            conv_dim=128 + 384 + 384,
        ),
        dsa=SimpleNamespace(n_heads=2, head_dim=64, topk=4),
        moe=SimpleNamespace(num_experts=4, num_experts_per_tok=2, expert_latent_dim=64, shared_intermediate_dim=64),
        squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=False,
        blocks=(),
    )
    emb_rt = object()
    coord = object()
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
    with pytest.raises(_StopAfterEmbed):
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
            embedding_runtime=emb_rt,
            coordinator=coord,
            name="dec.sharded_ok",
        )
    assert len(calls) == 1
    assert calls[0]["name"] == "dec.sharded_ok.embedding"
    assert calls[0]["weight_shape"] == (32, 128)
    assert calls[0]["local_shape"] == (4, 128)
    assert calls[0]["full_shape"] == (4, 256)
    assert calls[0]["runtime"] is emb_rt
    assert calls[0]["coordinator"] is coord

    # _MTPCacheWriteBuffers.rows() keeps local_embedded prefix-aligned and MTP fails closed without embedding_runtime.
    mtp_bufs = m5_mtp._MTPCacheWriteBuffers(
        token_ids=torch.zeros((4,), dtype=torch.int64),
        input_hidden=torch.zeros((4, 256), dtype=torch.bfloat16),
        embedded=torch.zeros((4, 256), dtype=torch.bfloat16),
        local_embedded=torch.zeros((4, 128), dtype=torch.bfloat16),
        fused_in=torch.zeros((4, 512), dtype=torch.bfloat16),
        local_residual=torch.zeros((4, 256), dtype=torch.bfloat16),
        residual=torch.zeros((4, 256), dtype=torch.bfloat16),
        normed=torch.zeros((4, 256), dtype=torch.bfloat16),
        qkv=torch.zeros((4, 256), dtype=torch.bfloat16),
        kw_idx=torch.zeros((4, 64), dtype=torch.bfloat16),
        slot_mapping=torch.zeros((4,), dtype=torch.int64),
        local_state_rows=torch.zeros((4,), dtype=torch.int64),
        local_positions=torch.zeros((4,), dtype=torch.int64),
    )
    mtp_sub = mtp_bufs.rows(2)
    assert mtp_sub.local_embedded is not None
    assert tuple(mtp_sub.local_embedded.shape) == (2, 128)

    mtp_pool = SimpleNamespace(
        device=torch.device("cpu"),
        index_k_cache=torch.zeros((16,), dtype=torch.uint8),
    )
    mtp_weights = SimpleNamespace(
        linear=torch.zeros((256, 512)),
        attention=SimpleNamespace(
            local_q_heads=2,
            q_size=128,
            kv_size=64,
            qkv_proj=torch.zeros((256, 256), dtype=torch.bfloat16),
            indexer=object(),
        ),
    )
    mtp_cfg = SimpleNamespace(norm_strategy="standard")
    dsa_cfg = cfg.dsa
    monkeypatch.setattr(m5_mtp, "MTPPool", type(mtp_pool))
    with pytest.raises(ValueError, match="embedding_runtime"):
        m5_mtp._MTPCacheWriteLane(
            rows=2,
            weights=mtp_weights,
            tok_embeddings=torch.zeros((32, 128), dtype=torch.bfloat16),
            pool=mtp_pool,
            buffers=mtp_sub,
            config=cfg,
            mtp_cfg=mtp_cfg,
            dsa_cfg=dsa_cfg,
            shard=TensorParallelShard(0, 2),
            session=SimpleNamespace(),
            workspace=ScratchArena("cpu"),
            all_reduce=lambda x: x,
            activation_mode="bf16",
            embedding_runtime=None,
            kv_only=False,
            name="mtp.missing_emb_rt",
        )

    with pytest.raises(_StopAfterEmbed):
        m5_mtp._MTPCacheWriteLane(
            rows=2,
            weights=mtp_weights,
            tok_embeddings=torch.zeros((32, 128), dtype=torch.bfloat16),
            pool=mtp_pool,
            buffers=mtp_sub,
            config=cfg,
            mtp_cfg=mtp_cfg,
            dsa_cfg=dsa_cfg,
            shard=TensorParallelShard(0, 2),
            session=SimpleNamespace(),
            workspace=ScratchArena("cpu"),
            all_reduce=lambda x: x,
            activation_mode="bf16",
            embedding_runtime=emb_rt,
            coordinator=coord,
            name="mtp.sharded_ok",
        )
    assert len(calls) == 2
    assert calls[1]["name"] == "mtp.sharded_ok.embed"
    assert calls[1]["weight_shape"] == (32, 128)
    assert calls[1]["local_shape"] == (2, 128)
    assert calls[1]["full_shape"] == (2, 256)
    assert calls[1]["runtime"] is emb_rt
    assert calls[1]["coordinator"] is coord


def test_manifest_parameters_emit_embedding_layout_for_aligned_tp() -> None:
    import subprocess
    import sys

    from hyperflare_recipes.recipes.mistral5.config import sharded_embedding_columns
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE
    from ignition.parameters import ParameterContext, ParameterScope

    ckpt = {c.alias: c for c in RECIPE.checkpoints}["nemochonk-nano"]
    gpu = SimpleNamespace(name="NVIDIA RTX", total_bytes=96 << 30, capability=(12, 0), integrated=False)
    entries_tp1 = RECIPE.parameters.manifest_parameters(
        ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=1, gpus=(gpu,))
    )
    entries_tp2 = RECIPE.parameters.manifest_parameters(
        ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=2, gpus=(gpu, gpu))
    )
    entries_tp4 = RECIPE.parameters.manifest_parameters(
        ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=4, gpus=(gpu,) * 4)
    )
    assert ("mistral5.embedding_layout", ParameterScope.TARGET_WEIGHT, "col_shard") in entries_tp1
    assert ("mistral5.embedding_layout", ParameterScope.TARGET_WEIGHT, "col_shard") in entries_tp2
    assert ("mistral5.embedding_layout", ParameterScope.TARGET_WEIGHT, "col_shard") in entries_tp4
    assert sharded_embedding_columns(5632, 2) == 2816
    assert sharded_embedding_columns(5632, 1) is None
    assert sharded_embedding_columns(100, 2) is None
    assert m5_weights.sharded_embedding_columns is sharded_embedding_columns

    # Planning/manifest path must remain stdlib-only (no torch or .weights import).
    probe = (
        "import sys; from types import SimpleNamespace; "
        "from hyperflare_recipes.recipes.mistral5.recipe import RECIPE; "
        "from ignition.parameters import ParameterContext; "
        "ckpt = {c.alias: c for c in RECIPE.checkpoints}['nemochonk-nano']; "
        "gpu = SimpleNamespace(name='RTX', total_bytes=96<<30, capability=(12,0), integrated=False); "
        "RECIPE.parameters.manifest_parameters(ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=2, gpus=(gpu, gpu))); "
        "assert 'torch' not in sys.modules; "
        "assert 'hyperflare_recipes.recipes.mistral5.weights' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_mixed_prefill_forwards_embedding_runtime_to_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mixed-prefill constructors must thread embedding_runtime to PreparedMistral5Decoder."""
    import inspect

    from hyperflare_recipes.recipes.mistral5 import mixed as m5_mixed

    assert "embedding_runtime" in inspect.signature(m5_mixed.PreparedMixedW1Core.__init__).parameters

    seen: list[object] = []

    class _Stop(RuntimeError):
        pass

    def _capture_decoder(*args, **kwargs):
        seen.append(kwargs.get("embedding_runtime"))
        raise _Stop()

    monkeypatch.setattr(m5_mixed, "PreparedMistral5Decoder", _capture_decoder)
    monkeypatch.setattr(m5_mixed, "_allocate_role_inputs", lambda *a, **kw: SimpleNamespace(token_ids=torch.zeros((1,), dtype=torch.int64)))
    monkeypatch.setattr(m5_mixed.GDPMetadata, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace(query_start_loc=torch.zeros((2,), dtype=torch.int32))))
    monkeypatch.setattr(m5_mixed.MixedGDPPacking, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace()))
    monkeypatch.setattr(m5_mixed.Mistral5Metadata, "allocate", staticmethod(lambda *a, **kw: SimpleNamespace()))

    emb_rt = object()
    pool = SimpleNamespace(backing=torch.zeros((1,), dtype=torch.uint8))
    inputs = SimpleNamespace(page_tables=torch.zeros((1, 1), dtype=torch.int32), steering_scales=None)
    weights = SimpleNamespace(shard=TensorParallelShard(0, 2))
    workspaces = SimpleNamespace(main=ScratchArena("cpu"), moe=ScratchArena("cpu"))
    shared_prefill = SimpleNamespace(rows=lambda *a, **kw: SimpleNamespace())
    shared_gdp = SimpleNamespace(slice=lambda *a, **kw: SimpleNamespace())

    with pytest.raises(_Stop):
        m5_mixed.PreparedMixedW1Core(
            weights=weights,
            pool=pool,
            requests=SimpleNamespace(),
            inputs=inputs,
            workspaces=workspaces,
            shared_prefill_scratch=shared_prefill,
            shared_mixed_gdp_scratch=shared_gdp,
            completion=SimpleNamespace(),
            prompt_completion=SimpleNamespace(),
            decode_completion=SimpleNamespace(),
            frame=torch.zeros((1,), dtype=torch.int64),
            sequence=torch.zeros((1,), dtype=torch.int64),
            session=SimpleNamespace(),
            runtime=SimpleNamespace(),
            prefill_runtime=SimpleNamespace(),
            vocabulary_runtime=SimpleNamespace(),
            embedding_runtime=emb_rt,
            coordinator=SimpleNamespace(),
            context=None,
            batch=2,
            prefill=4,
            stream_overlap=False,
            indexer_supertile_k=128,
            page_tokens=128,
            name="mixed.w1",
        )
    assert seen == [emb_rt]

    # Also verify PreparedMixedSpeculativeRound forwards ctx.embedding_runtime.
    ctx_emb_rt = object()
    ctx = SimpleNamespace(
        pool=pool,
        inputs=inputs,
        weights=SimpleNamespace(
            shard=TensorParallelShard(0, 2),
            config=SimpleNamespace(dim=256, local_vocab_size=lambda s: 16),
        ),
        requests=SimpleNamespace(vocab_size=32),
        workspaces=workspaces,
        vocabulary_parallel=True,
        session=SimpleNamespace(),
        embedding_runtime=ctx_emb_rt,
        vocabulary_runtime=SimpleNamespace(),
        coordinator=SimpleNamespace(),
        context=None,
        gdp_records_for=lambda b, w: SimpleNamespace(),
        conv_state_for_batch=lambda b, w: SimpleNamespace(),
    )
    with pytest.raises(_Stop):
        m5_mixed.PreparedMixedSpeculativeRound(
            ctx,
            batch=2,
            width=2,
            prefill=4,
            name="mixed.spec",
            shared_prefill_scratch=shared_prefill,
            shared_mixed_gdp_scratch=shared_gdp,
            prompt_mtp_scratch=SimpleNamespace(),
            prompt_completion=SimpleNamespace(),
            decode_completion=SimpleNamespace(),
            prefill_runtime=SimpleNamespace(),
            stream_overlap=False,
            indexer_supertile_k=128,
        )
    assert seen == [emb_rt, ctx_emb_rt]

