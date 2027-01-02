# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, planning, validation, and lifecycle tests for Mistral 5 SM120 rooftop paths.

Covers:
- Functional ``PreparedDSAIndexer`` page-table selection and baked-``ROWS`` gate bounds checks.
- ``--dcp-size {2,4}`` parameter planning, Nit #1 ``page_tokens`` alignment, and multi-host
  subgroup DCP routing (intra-host PCIe vs cross-host subgroup RoCE vs full-world RoCE).
- Unified ``supports_dcp_prefill_recon`` predicate preventing BF16-KV (``fp8_kv_cache=False``)
  prefill crashes between ``bootstrap``, ``PreparedMistral5Decoder``, and ``PreparedSparseMQA``.
- Speculative teardown registering ``spec_ctx.mtp`` in both ``_RankCleanup.decoders`` and
  ``_collect_close_resources`` so ``_MTPLane._routed_task`` closures are deregistered from
  ``side_streams._TASKS``.
- Persistent megakernel SM portability (``min_compute_sms``, ``cooperative_grid_policy is None``,
  reduced-SM ``inspect_*`` fallback) and ``ScratchArena`` ``reserve_sms`` / ``register_parallel``
  contracts on ``PreparedMistral5RoutedLocal``, ``PreparedMistral5CompactPrefillExperts``, and
  ``_MTPCollectives.dim_all_reduce_plan``.
- ``--moe-w2-compact`` VRAM ledger invariance with/without ``--expert-scale-compression csf``
  and SM120/SM121, offload, ``PreparationConfig``, and ``Mistral5Weights.load`` validation guards.
- Disjoint vs in-place noalias dispatch in ``merge_owned_topk`` and partial-overlap rejection.
- Rebase hygiene confirming no duplicate ``expert_scale_compression`` definitions in ``bootstrap``.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    TieredMoeOffloadParameters,
)
from hyperflare_recipes.recipes.mistral5 import attention as m5_attn
from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_boot
from hyperflare_recipes.recipes.mistral5 import dcp as m5_dcp
from hyperflare_recipes.recipes.mistral5 import decoder as m5_decoder
from hyperflare_recipes.recipes.mistral5 import persistent_finish as m5_finish
from hyperflare_recipes.recipes.mistral5 import persistent_gdp as m5_gdp
from hyperflare_recipes.recipes.mistral5 import persistent_routed as m5_routed
from hyperflare_recipes.recipes.mistral5 import recipe as m5_recipe
from hyperflare_recipes.recipes.mistral5.config import DSAConfig, FusedBlockSpec, GDPConfig
from hyperflare_recipes.recipes.mistral5.dcp import (
    ContextParallel,
    ContextShards,
    supports_dcp_prefill_recon,
)
from hyperflare_recipes.recipes.mistral5.mtp import PreparedMistral5MTP
from hyperflare_recipes.recipes.mistral5.recipe import (
    RECIPE,
    Mistral5Parameters,
    _Mistral5ContextParallelParameters,
)
from b12x.decode import Mistral5CompactMoEWeights
from hyperflare_recipes.recipes.mistral5.weights import (
    DSAIndexerWeights,
    Mistral5Weights,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters
from ignition.preparation.scratch import ScratchArena


def _checkpoint(alias: str):
    for ckpt in RECIPE.checkpoints:
        if ckpt.alias == alias:
            return ckpt
    raise AssertionError(f"checkpoint {alias!r} not found")


def _gpu(capability: tuple[int, int] = (12, 0), memory_bytes: int = 96 << 30):
    return SimpleNamespace(capability=capability, memory_bytes=memory_bytes)


def _dummy_dsa_indexer_parts(tokens: int = 16, hidden: int = 128, topk: int = 512):
    dsa_cfg = DSAConfig(
        topk=topk,
        n_heads=4,
        head_dim=128,
        rope_head_dim=64,
        match_nope=False,
        ssmax_scaling=False,
        norm_eps=1e-5,
        sharing=None,
        fp8_indexer=True,
        fp8_kv_cache=True,
    )
    weights = DSAIndexerWeights(
        q_input_norm_weight=torch.ones((hidden,), dtype=torch.bfloat16),
        q_input_norm_bias=torch.zeros((hidden,), dtype=torch.bfloat16),
        wq_b=torch.zeros((dsa_cfg.n_heads * dsa_cfg.head_dim, hidden), dtype=torch.bfloat16),
        wk_weights_proj=torch.zeros((dsa_cfg.head_dim + dsa_cfg.n_heads, hidden), dtype=torch.bfloat16),
        k_norm_weight=torch.ones((dsa_cfg.head_dim,), dtype=torch.bfloat16),
        k_norm_bias=torch.zeros((dsa_cfg.head_dim,), dtype=torch.bfloat16),
        head_dim=dsa_cfg.head_dim,
        n_heads=dsa_cfg.n_heads,
    )
    index_k_cache = torch.zeros((4, 64 * 128 + 64 * 4), dtype=torch.uint8)
    source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    return dsa_cfg, weights, index_k_cache, source


# ---------------------------------------------------------------------------
# Blocker #1 & Should-Fix #2: Functional PreparedDSAIndexer page-table & rows
# ---------------------------------------------------------------------------


def test_functional_dsa_indexer_uses_replacement_token_page_table_and_honors_custom_select_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Functional PreparedDSAIndexer scores replacement meta.token_page_table unless custom select_page_table was bound."""
    seen_tables: list[torch.Tensor] = []

    class _FakeProj:
        def __init__(self, source, weight, output, **kwargs):
            self.output = output

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.zeros((x.shape[0], self.output.shape[1]), dtype=self.output.dtype, device=x.device)

    class _FakeSparseIndexer:
        def __init__(self, q, w, cache, page_table, lengths, active_width, output, *, caps, **kwargs):
            self._topk = int(caps.topk)
            self._functional = False
            self.init_page_table = page_table

        def functional(self, *, session):
            self._functional = True
            return self

        def __call__(self, q=None, w=None, page_table=None, lengths=None, active_width=None, **kwargs):
            seen_tables.append(page_table)
            return torch.zeros((q.shape[0], self._topk), dtype=torch.int32, device=q.device)

    monkeypatch.setattr(m5_attn, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(m5_attn, "PreparedSparseIndexer", _FakeSparseIndexer)
    monkeypatch.setattr(m5_attn, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(m5_attn, "launch_triton", lambda *a, **kw: None)
    monkeypatch.setattr(m5_attn, "supports_fp8_request_ids", lambda *a, **kw: True)

    tokens = 32
    dsa_cfg, weights, index_k_cache, source = _dummy_dsa_indexer_parts(tokens=tokens)
    scratch = m5_attn.DSAIndexerScratch.allocate(tokens, 128, dsa_cfg, "cpu", context_world=1)
    meta_init = m5_attn.SparseMQAMetadata.allocate(tokens, 4, 16, "cpu", shared_page_table=False)
    meta_runtime = m5_attn.SparseMQAMetadata.allocate(tokens, 4, 16, "cpu", shared_page_table=False)
    meta_runtime.token_page_table.fill_(7)

    # 1. Default (no custom select_page_table): functional call must score meta_runtime.token_page_table.
    op_default = m5_attn.PreparedDSAIndexer(
        weights,
        dsa_cfg,
        source,
        scratch,
        index_k_cache,
        meta_init,
        mode="decode",
        session=SimpleNamespace(),
        name="idx.default",
        workspace=None,
    )
    op_default.functional(session=SimpleNamespace())
    op_default(source, metadata=meta_runtime)
    assert len(seen_tables) == 1
    assert seen_tables[0] is meta_runtime.token_page_table
    assert seen_tables[0] is not meta_init.token_page_table

    # 2. Custom select_page_table (e.g. DCP recon identity table): stays pinned and disables grouped request_ids.
    custom_pt = torch.arange(16, dtype=torch.int32).view(1, 16)
    op_custom = m5_attn.PreparedDSAIndexer(
        weights,
        dsa_cfg,
        source,
        scratch,
        index_k_cache,
        meta_init,
        mode="decode",
        session=SimpleNamespace(),
        name="idx.custom",
        workspace=None,
        select_page_table=custom_pt,
    )
    assert op_custom._has_custom_select_page_table is True
    assert op_custom._use_grouped_request_ids is False
    assert op_custom.selection.init_page_table is custom_pt
    op_custom.functional(session=SimpleNamespace())
    op_custom(source, metadata=meta_runtime)
    assert len(seen_tables) == 2
    assert seen_tables[1] is custom_pt


def test_dsa_indexer_rejects_mismatched_positions_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """PreparedDSAIndexer fails closed when replacement metadata.positions length disagrees with self.tokens."""

    class _FakeProj:
        def __init__(self, source, weight, output, **kwargs):
            self.output = output

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.zeros((x.shape[0], self.output.shape[1]), dtype=self.output.dtype, device=x.device)

    class _FakeSparseIndexer:
        def __init__(self, *a, caps, **kw):
            self._topk = int(caps.topk)

        def functional(self, *, session):
            return self

        def __call__(self, *a, **kw):
            return torch.zeros((16, self._topk), dtype=torch.int32)

    monkeypatch.setattr(m5_attn, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(m5_attn, "PreparedSparseIndexer", _FakeSparseIndexer)
    monkeypatch.setattr(m5_attn, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(m5_attn, "launch_triton", lambda *a, **kw: None)

    tokens = 16
    dsa_cfg, weights, index_k_cache, source = _dummy_dsa_indexer_parts(tokens=tokens)
    scratch = m5_attn.DSAIndexerScratch.allocate(tokens, 128, dsa_cfg, "cpu", context_world=1)
    meta_init = m5_attn.SparseMQAMetadata.allocate(tokens, 4, 8, "cpu", shared_page_table=False)
    op = m5_attn.PreparedDSAIndexer(
        weights,
        dsa_cfg,
        source,
        scratch,
        index_k_cache,
        meta_init,
        mode="decode",
        session=SimpleNamespace(),
        name="idx.bounds",
        workspace=None,
    )
    bad_meta = m5_attn.SparseMQAMetadata.allocate(tokens - 4, 4, 8, "cpu", shared_page_table=False)

    with pytest.raises(ValueError, match=r"metadata\.positions has 12 rows, expected 16"):
        op.run_local_scores(source, metadata=bad_meta)
    op.functional(session=SimpleNamespace())
    with pytest.raises(ValueError, match=r"metadata\.positions has 12 rows, expected 16"):
        op(source, metadata=bad_meta)


# ---------------------------------------------------------------------------
# Blocker #2 & Nit #1: --dcp-size planning and multi-host subgroup DCP
# ---------------------------------------------------------------------------


def test_dcp_size_cli_defaults_validation_and_flash_tp8_page_tokens() -> None:
    """Validate --dcp-size defaults, invalid combinations, and TP8 default page_tokens alignment."""
    flash = _checkpoint("nemochonk-flash")
    params_default = Mistral5Parameters()
    assert params_default.context_parallel.effective_size(1) == 1
    assert params_default.context_parallel.effective_size(2) == 2
    assert params_default.context_parallel.effective_size(4) == 4
    assert params_default.context_parallel.effective_size(8) == 4

    # Nit #1: direct recipe.costs(8, ...) matches default DCP=4 (64 * 4 = 256).
    costs_tp8 = RECIPE.costs(8, params_default.speculation, flash)
    assert costs_tp8.page_tokens == 64 * 4

    # Valid --dcp-size 2 on TP4 and TP8.
    p_dcp2 = replace(params_default, context_parallel=_Mistral5ContextParallelParameters(enabled=True, size=2))
    ctx_tp4 = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=4, root=p_dcp2, gpus=(_gpu(),) * 4)
    p_dcp2.validate(ctx_tp4)
    assert p_dcp2.context_parallel.adjust_page_tokens(64, ctx_tp4) == 128
    assert p_dcp2.context_parallel.reproduction_args(ctx_tp4) == ["--dcp-size", "2"]

    # Reject --dcp-size on TP1, non-divisor, unsupported size, and --no-context-parallel.
    ctx_tp1 = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=1, root=p_dcp2, gpus=(_gpu(),))
    with pytest.raises(UsageError, match="divide|requires tensor-parallel world size > 1"):
        p_dcp2.validate(ctx_tp1)

    p_dcp4 = replace(params_default, context_parallel=_Mistral5ContextParallelParameters(enabled=True, size=4))
    ctx_tp2 = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=2, root=p_dcp4, gpus=(_gpu(),) * 2)
    with pytest.raises(UsageError, match="divide"):
        p_dcp4.validate(ctx_tp2)

    p_disabled_with_size = replace(
        params_default, context_parallel=_Mistral5ContextParallelParameters(enabled=False, size=2)
    )
    ctx_disabled = ParameterContext(
        recipe=RECIPE, checkpoint=flash, world_size=4, root=p_disabled_with_size, gpus=(_gpu(),) * 4
    )
    with pytest.raises(UsageError, match="cannot be combined with --no-context-parallel"):
        p_disabled_with_size.validate(ctx_disabled)


def test_build_dcp_context_multi_host_subgroup_and_intra_host_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_build_dcp_context routes intra-host subgroups to local PCIe and cross-host subgroups to subgroup RoCE."""
    import torch.distributed as dist
    from b12x.comm.pcie import pcie_dcp_kv_reconstruct, pcie_sm_allgather

    model_cfg = SimpleNamespace(n_heads=32, head_dim=256, dsa=SimpleNamespace(topk=2048))

    def _run_case(*, world_size: int, rank: int, dcp_size: int | None, hosts: list[str]):
        roce_calls: list[dict] = []
        pcie_calls: list[str] = []
        registered_groups: list[tuple[tuple[int, ...], object]] = []
        new_groups: list[tuple[int, ...]] = []

        class _FakePG:
            def __init__(self, ranks: tuple[int, ...]):
                self.ranks = ranks

        monkeypatch.setattr(dist, "get_backend", lambda _g: "gloo")
        monkeypatch.setattr(dist, "get_process_group_ranks", lambda _g: list(range(world_size)))

        def _fake_new_group(ranks, backend=None):
            t = tuple(ranks)
            new_groups.append(t)
            return _FakePG(t)

        monkeypatch.setattr(dist, "new_group", _fake_new_group)
        monkeypatch.setattr(
            m5_boot,
            "create_roce_runtime",
            lambda group, device, **kw: (
                roce_calls.append({"ranks": group.ranks, "gather_bytes": kw["gather_bytes"]})
                or SimpleNamespace(kind="sub_roce", world_size=len(group.ranks), ranks=group.ranks, close=lambda: None)
            ),
        )
        monkeypatch.setattr(
            m5_boot,
            "create_head_exchange",
            lambda group, device, **kw: (
                pcie_calls.append("heads")
                or SimpleNamespace(kind="pcie_heads", world_size=len(group.ranks), close=lambda: None)
            ),
        )
        monkeypatch.setattr(
            pcie_sm_allgather.PCIeSmP2PAllGather,
            "from_exchange_group",
            classmethod(
                lambda cls, **kw: (
                    pcie_calls.append("cands")
                    or SimpleNamespace(kind="pcie_cands", close=lambda: None)
                )
            ),
        )
        monkeypatch.setattr(
            pcie_dcp_kv_reconstruct.PCIeDCPKVReconstruct,
            "from_exchange_group",
            classmethod(
                lambda cls, **kw: (
                    pcie_calls.append("recon")
                    or SimpleNamespace(kind="pcie_recon", close=lambda: None)
                )
            ),
        )
        monkeypatch.setattr(
            m5_boot.Mistral5DCPReconBuffer,
            "allocate",
            classmethod(lambda cls, **kw: SimpleNamespace(max_superpages=kw["max_superpages"])),
        )
        monkeypatch.setattr(
            "ignition.preparation.persistent.persistent_copy",
            lambda tensor: tensor,
        )

        params = replace(
            m5_boot._default_parameters(),
            context_parallel=_Mistral5ContextParallelParameters(enabled=True, size=dcp_size),
        )
        cfg = m5_boot.PreparationConfig(devices=tuple(range(world_size)), parameters=params)
        coordinator = SimpleNamespace(
            hosts=hosts,
            spans_hosts=len(set(hosts)) > 1,
            register_group=lambda ranks, pg: registered_groups.append((ranks, pg)),
        )
        ipc = SimpleNamespace(for_group=lambda pg: SimpleNamespace(group=pg))
        full_collective = SimpleNamespace(kind="full_roce", world_size=world_size)
        cleanup = m5_boot._RankCleanup(torch.device("cpu"))

        ctx, pg_closer = m5_boot._build_dcp_context(
            config=cfg,
            model_cfg=model_cfg,
            shard=TensorParallelShard(rank, world_size),
            group=_FakePG(tuple(range(world_size))),
            device=torch.device("cpu"),
            coordinator=coordinator,
            ipc=ipc,
            collective=full_collective,
            core_storage=None,
            exchange_rows=256,
            blocks=4,
            cleanup=cleanup,
        )
        return ctx, pg_closer, roce_calls, pcie_calls, registered_groups, cleanup, full_collective

    # Case A: 2x4G TP8 default DCP=4 -> each 4-GPU subgroup is intra-host -> local PCIe DCP!
    ctx_a, closer_a, roce_a, pcie_a, regs_a, cleanup_a, _ = _run_case(
        world_size=8, rank=5, dcp_size=None, hosts=["h0"] * 4 + ["h1"] * 4
    )
    assert ctx_a is not None and ctx_a.remote is False
    assert ctx_a.shards.world == 4 and ctx_a.shards.rank == 1
    assert roce_a == []
    assert pcie_a == ["heads", "cands", "recon"]
    assert regs_a[0][0] == (4, 5, 6, 7)
    assert closer_a in cleanup_a.process_groups
    assert len(cleanup_a.collectives) == 3

    # Case B: 4x2G TP8 default DCP=4 -> subgroup {0,1,2,3} spans 2 hosts -> dedicated 4-rank RoCE runtime!
    ctx_b, closer_b, roce_b, pcie_b, regs_b, cleanup_b, full_b = _run_case(
        world_size=8, rank=2, dcp_size=None, hosts=["h0", "h0", "h1", "h1", "h2", "h2", "h3", "h3"]
    )
    assert ctx_b is not None and ctx_b.remote is True
    assert ctx_b.shards.world == 4 and ctx_b.shards.rank == 2
    assert ctx_b.heads is not full_b and ctx_b.candidates is ctx_b.heads
    assert ctx_b.heads.world_size == 4
    assert len(roce_b) == 1 and roce_b[0]["ranks"] == (0, 1, 2, 3)
    assert pcie_b == []
    assert ctx_b.heads in cleanup_b.collectives
    assert closer_b in cleanup_b.process_groups

    # Case C: 4x1G TP4 --dcp-size 2 -> subgroup {2,3} spans 2 hosts -> dedicated 2-rank RoCE runtime!
    ctx_c, _, roce_c, pcie_c, _, cleanup_c, full_c = _run_case(
        world_size=4, rank=3, dcp_size=2, hosts=["h0", "h1", "h2", "h3"]
    )
    assert ctx_c is not None and ctx_c.remote is True
    assert ctx_c.shards.world == 2 and ctx_c.shards.rank == 1
    assert ctx_c.heads is not full_c and ctx_c.heads.world_size == 2
    assert len(roce_c) == 1 and roce_c[0]["ranks"] == (2, 3)
    assert pcie_c == []
    assert ctx_c.heads in cleanup_c.collectives

    # Case D: 4x1G TP4 full-world DCP=4 -> reuses full-world RoCE collective directly!
    ctx_d, closer_d, roce_d, pcie_d, _, cleanup_d, full_d = _run_case(
        world_size=4, rank=1, dcp_size=None, hosts=["h0", "h1", "h2", "h3"]
    )
    assert ctx_d is not None and ctx_d.remote is True
    assert ctx_d.heads is full_d and ctx_d.candidates is full_d
    assert roce_d == [] and pcie_d == [] and closer_d is None
    assert cleanup_d.collectives == []


# ---------------------------------------------------------------------------
# Blocker #3: Single-host DCP prefill recon vs BF16 KV (fp8_kv_cache=False)
# ---------------------------------------------------------------------------


def test_dcp_prefill_recon_predicate_requires_fp8_kv_cache() -> None:
    """Shared supports_dcp_prefill_recon requires fp8_kv_cache=True across all callers."""
    shards = ContextShards.on(0, 2, torch.device("cpu"))
    local_ctx = ContextParallel(
        shards=shards,
        heads=object(),
        candidates=object(),
        coordinator=None,
        remote=False,
        recon=object(),
        recon_buffer=object(),
        identity_page_table=torch.zeros((1, 4), dtype=torch.int32),
    )
    remote_ctx = ContextParallel(
        shards=shards,
        heads=object(),
        candidates=object(),
        coordinator=None,
        remote=True,
    )
    assert local_ctx.supports_prefill_recon is True
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=True, mode="prefill", shared_page_table=True, has_indexer=True
    ) is True
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=False, mode="prefill", shared_page_table=True, has_indexer=True
    ) is False
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=True, mode="decode", shared_page_table=True, has_indexer=True
    ) is False
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=True, mode="prefill", shared_page_table=False, has_indexer=True
    ) is False
    assert supports_dcp_prefill_recon(
        local_ctx, fp8_kv_cache=True, mode="prefill", shared_page_table=True, has_indexer=False
    ) is False
    assert supports_dcp_prefill_recon(
        remote_ctx, fp8_kv_cache=True, mode="prefill", shared_page_table=True, has_indexer=True
    ) is False
    assert supports_dcp_prefill_recon(
        None, fp8_kv_cache=True, mode="prefill", shared_page_table=True, has_indexer=True
    ) is False


def test_decoder_and_sparse_mqa_agree_on_bf16_kv_dcp_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    """When fp8_kv_cache=False, PreparedMistral5Decoder disables recon and allocates DCP scratch."""
    tokens, dim = 4, 128
    seen_mqa: list[dict] = []

    def _fake_mqa(*args, **kwargs):
        scratch_arg = args[3]
        seen_mqa.append({
            "context": kwargs.get("context"),
            "has_dcp_scores": scratch_arg.indexer is not None and scratch_arg.indexer.selected_scores is not None,
        })
        return SimpleNamespace(all_reduce=None, collective_plans=lambda: ())

    monkeypatch.setattr(m5_decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_decoder, "PreparedWideWriteDualRead", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_decoder, "PreparedSparseMQA", _fake_mqa)
    monkeypatch.setattr(m5_decoder, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(m5_decoder, "decoder_weights_support_fused_w2_mxfp8", lambda *a, **kw: False)
    monkeypatch.setattr(m5_decoder, "decoder_weights_have_mxfp8_inputs", lambda *a, **kw: False)
    monkeypatch.setattr(m5_decoder, "decoder_weights_have_tiered_moe", lambda *a, **kw: False)

    spec = FusedBlockSpec(
        block_idx=0,
        mixer_sublayer_idx=0,
        ffn_sublayer_idx=None,
        ffn_weight_layer_idx=None,
        mixer_type="sparse_mqa",
        ffn_type="none",
        use_sparse=True,
        has_indexer=True,
        has_shortcut_moe=False,
    )
    dsa_cfg = DSAConfig(
        topk=512,
        n_heads=4,
        head_dim=128,
        rope_head_dim=64,
        match_nope=False,
        ssmax_scaling=False,
        norm_eps=1e-5,
        sharing=None,
        fp8_indexer=True,
        fp8_kv_cache=False,
    )
    cfg = SimpleNamespace(
        dim=dim,
        head_dim=64,
        hidden_dim=128,
        n_heads=4,
        n_kv_heads=1,
        vocab_size=256,
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=True,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        gdp=GDPConfig(
            n_qk_heads=4,
            n_v_heads=4,
            qk_head_dim=64,
            v_head_dim=64,
            conv_kernel_size=4,
            output_gate="silu",
            decay_activation="softplus",
            decay_lower_bound=None,
            num_householder=3,
        ),
        dsa=dsa_cfg,
        moe=SimpleNamespace(
            num_experts=8,
            num_experts_per_tok=2,
            expert_latent_dim=32,
            shared_intermediate_dim=128,
            routed_scale=1.0,
            renorm_strategy="NORMALIZED_SIGMOID",
            router_bias_space="score",
            expert_latent_rms_norm=True,
        ),
        blocks=(spec,),
    )
    z3 = torch.zeros((3,), dtype=torch.float32)
    zn = torch.ones((dim,), dtype=torch.bfloat16)
    conn = SimpleNamespace(read_logit=z3, write_logit=z3, retention_logit=z3)
    block = SimpleNamespace(
        spec=spec,
        mixer=SimpleNamespace(
            qkv_proj=torch.zeros((1, 1), dtype=torch.bfloat16),
            indexer=SimpleNamespace(wq_b=torch.zeros((1, 1), dtype=torch.bfloat16)),
        ),
        attention_connection=conn,
        attention_norm=zn,
        ffn=None,
        ffn_connection=None,
        ffn_norm=None,
    )
    weights = SimpleNamespace(
        config=cfg,
        shard=TensorParallelShard(0, 2),
        blocks=(block,),
        embedding=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        lm_head=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        readout_logit=z3,
        norm=zn,
        steering=None,
    )
    pool = SimpleNamespace(
        sparse_mqa=lambda _idx: SimpleNamespace(fp8_kv_cache=False),
        include_donor_indices=False,
    )
    meta = m5_decoder.Mistral5Metadata.allocate(
        tokens, max_seqs=1, max_pages_per_seq=4, device="cpu", shared_page_table=True, use_local_positions=True
    )
    local_ctx = ContextParallel(
        shards=ContextShards.on(0, 2, torch.device("cpu")),
        heads=object(),
        candidates=object(),
        coordinator=None,
        remote=False,
        recon=object(),
        recon_buffer=SimpleNamespace(max_superpages=4),
        identity_page_table=torch.zeros((1, 8), dtype=torch.int32),
    )
    dec = m5_decoder.PreparedMistral5Decoder(
        weights,
        pool,
        meta,
        mode="prefill",
        session=SimpleNamespace(),
        workspace=ScratchArena("cpu"),
        stream_overlap=False,
        compute_logits=False,
        runtime=SimpleNamespace(world_size=2),
        context=local_ctx,
    )
    assert dec.use_dcp_recon is False
    assert len(seen_mqa) == 1
    assert seen_mqa[0]["context"] is local_ctx
    assert seen_mqa[0]["has_dcp_scores"] is True


# ---------------------------------------------------------------------------
# Blocker #4: Speculative teardown closes spec_ctx.mtp & side-stream tasks
# ---------------------------------------------------------------------------


def test_spec_ctx_mtp_teardown_closes_side_stream_tasks() -> None:
    """Both _RankCleanup.close() and _collect_close_resources close spec_ctx.mtp and deregister tasks."""
    # Register a synthetic side_streams.Task in _TASKS via a minimal stubbed _MTPLane + PreparedMistral5MTP.
    task = side_streams.Task.__new__(side_streams.Task)
    task.run = lambda i, o: None
    task.purpose = "mistral5-mtp-moe"
    task.handle = next(side_streams._HANDLES)
    task._closed = False
    side_streams._TASKS[task.handle] = task

    lane = SimpleNamespace(_routed_task=task, close=lambda: task.close())
    mtp = object.__new__(PreparedMistral5MTP)
    mtp._decode_lanes = {1: lane}

    # 1. _collect_close_resources includes spec_ctx.mtp so PreparedModel.close() closes it.
    resources = m5_boot._collect_close_resources(
        [],
        (),
        mtp,
    )
    assert mtp in resources

    # 2. _RankCleanup.close() closes decoders (including spec_ctx.mtp) and clears _TASKS.
    cleanup = m5_boot._RankCleanup(torch.device("cpu"))
    cleanup.decoders.append(mtp)
    assert task.handle in side_streams._TASKS
    cleanup.close()
    assert task.handle not in side_streams._TASKS
    assert task._closed is True

    # Also verify _prepare_rank_body statically wires spec_ctx.mtp into cleanup.decoders and _collect_close_resources.
    boot_src = inspect.getsource(m5_boot._prepare_rank_body)
    assert "cleanup.decoders.append(spec_ctx.mtp)" in boot_src
    assert "[spec_ctx.mtp] if spec_ctx is not None" in boot_src


# ---------------------------------------------------------------------------
# Blocker #5: Persistent megakernel SM reservation & portability contracts
# ---------------------------------------------------------------------------


def test_persistent_wrappers_sm_portability_and_non_cooperative_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All Mistral 5 persistent wrappers declare non-cooperative policy, exact SM floors, and fail closed under low SMs."""
    assert m5_gdp.PreparedMistral5GdpWoAr.cooperative_grid_policy is None
    assert m5_finish.PreparedMistral5Finish.cooperative_grid_policy is None
    assert m5_routed.PreparedMistral5RoutedLocal.cooperative_grid_policy is None
    assert m5_routed.PreparedMistral5CompactPrefillExperts.cooperative_grid_policy is None

    # Full-grid SM floors matching b12x.decode._mistral5_gdp / _mistral5_finish
    # (n_tasks = hidden_size // 32 plus epilogue CTAs).
    assert m5_gdp.gdp_wo_ar_min_compute_sms(4, 4, 4, hidden_size=5632) == 48  # (176 + 16) / 4
    assert m5_gdp.gdp_wo_ar_min_compute_sms(4, 4, 1, hidden_size=4096) == 36  # (128 + 16) / 4
    assert m5_gdp.gdp_wo_ar_min_compute_sms(8, 8, 1, hidden_size=4096) == 54  # ceil((128 + 32) / 3)
    assert m5_gdp.gdp_wo_ar_min_compute_sms(16, 16, 1, hidden_size=4096) == 64  # (128 + 64) / 3
    assert m5_gdp.gdp_wo_ar_min_compute_sms(32, 32, 1, hidden_size=4096) == 54  # ceil((128 + 32) / 3)
    assert m5_gdp.gdp_wo_ar_min_compute_sms(64, 64, 1, hidden_size=4096) == 64  # (128 + 64) / 3
    assert m5_gdp.gdp_wo_ar_min_compute_sms(128, 128, 1, hidden_size=4096) == 96  # (128 + 64) / 2
    assert m5_finish.finish_min_compute_sms(4, 4, 4, hidden_size=5632, absorb_mwr=False) == 48
    assert m5_finish.finish_min_compute_sms(16, 16, 1, hidden_size=4096, absorb_mwr=False) == 64
    assert m5_finish.finish_min_compute_sms(32, 32, 1, hidden_size=4096, absorb_mwr=False) == 54
    assert m5_finish.finish_min_compute_sms(128, 128, 1, hidden_size=4096, absorb_mwr=False) == 96
    assert m5_finish.finish_min_compute_sms(4, 4, 4, hidden_size=5632, absorb_mwr=True) == 64
    assert m5_finish.finish_min_compute_sms(4, 4, 4, hidden_size=5632, absorb_mwr=True) > m5_finish.finish_min_compute_sms(
        4, 4, 4, hidden_size=5632, absorb_mwr=False
    )
    assert m5_routed.routed_local_min_compute_sms(0) == 1
    assert m5_routed.routed_local_min_compute_sms(16) == 17
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="reserve_sms"):
            m5_routed.routed_local_min_compute_sms(bad)  # type: ignore[arg-type]

    # Reduced-SM fail-closed fallback on inspect_mistral5_routed_local (and finish/gdp).
    monkeypatch.setattr(m5_routed, "_b12x_decode_is_supported", lambda _dev: True)
    monkeypatch.setattr(m5_routed, "get_active_sm_count", lambda _dev: 8)
    fake_cuda = SimpleNamespace(type="cuda", index=0)

    class _FakeCudaTensor(torch.Tensor):
        pass

    # Verify invalid reserve_sms fails immediately even on CPU.
    with pytest.raises(ValueError, match="reserve_sms"):
        m5_routed.inspect_mistral5_routed_local(
            SimpleNamespace(), SimpleNamespace(), tokens=1, mode="decode", device=torch.device("cpu"), reserve_sms=-2
        )

    # Verify _record_active_sm_requirement forwards min_compute_sms to require_min_compute_sms on CUDA
    # across all four persistent/compact wrappers.
    recorded: list[tuple[int, str]] = []
    for mod in (m5_gdp, m5_finish, m5_routed):
        monkeypatch.setattr(
            mod,
            "require_min_compute_sms",
            lambda min_sms, *, device, stream, owner: recorded.append((min_sms, owner)),
        )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev: object())

    stub_gdp = object.__new__(m5_gdp.PreparedMistral5GdpWoAr)
    stub_gdp.device = fake_cuda
    stub_gdp._runner = None
    stub_gdp.spec = SimpleNamespace(compile_max_tokens=4, tokens=4, world_size=4, hidden_size=5632)
    assert stub_gdp._record_active_sm_requirement(4) == m5_gdp.gdp_wo_ar_min_compute_sms(
        4, 4, 4, hidden_size=5632
    )

    stub_fin = object.__new__(m5_finish.PreparedMistral5Finish)
    stub_fin.device = fake_cuda
    stub_fin._runner = None
    stub_fin.spec = SimpleNamespace(
        compile_max_tokens=4, tokens=4, world_size=4, hidden_size=5632, absorb_mwr=False
    )
    assert stub_fin._record_active_sm_requirement(4) == m5_finish.finish_min_compute_sms(
        4, 4, 4, hidden_size=5632, absorb_mwr=False
    )

    stub_rl = object.__new__(m5_routed.PreparedMistral5RoutedLocal)
    stub_rl.device = fake_cuda
    stub_rl.reserve_sms = 12
    assert stub_rl._record_active_sm_requirement() == 13

    stub_cp = object.__new__(m5_routed.PreparedMistral5CompactPrefillExperts)
    stub_cp.device = fake_cuda
    stub_cp.reserve_sms = 8
    assert stub_cp._record_active_sm_requirement() == 9

    assert [owner for _, owner in recorded] == [
        "PreparedMistral5GdpWoAr",
        "PreparedMistral5Finish",
        "PreparedMistral5RoutedLocal",
        "PreparedMistral5CompactPrefillExperts",
    ]


@pytest.mark.parametrize("tokens", [8, 16, 32, 64, 128])
def test_inspect_mistral5_gdp_and_finish_reject_48sm_when_full_grid_exceeds_device_sms(
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
) -> None:
    """On a 48-SM GPU (e.g. GB10), inspect_* must fail closed when full_grid_sms > 48 and accept at exact floor."""
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

    def _cuda_like(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype).as_subclass(_FakeCudaTensor)

    hidden_size = 4096
    output_dim = 1536
    latent_dim = 512
    dev = torch.device("cuda", 0)
    shard = SimpleNamespace(rank=0, world_size=1)
    expected_min_sms = m5_gdp.gdp_wo_ar_min_compute_sms(tokens, tokens, 1, hidden_size=hidden_size)
    assert expected_min_sms > 48

    # GDP wo + AR inspection: rejected at 48 SMs (and expected_min_sms - 1), accepted at expected_min_sms.
    wo_w = _cuda_like((hidden_size, output_dim), torch.float8_e4m3fn)
    wo_s = _cuda_like((hidden_size, output_dim // 32), torch.uint8)
    fake_wo = object.__new__(m5_gdp.MXFP8LinearWeight)
    object.__setattr__(fake_wo, "weight", SimpleNamespace(values=wo_w, scale_mma=wo_s))
    monkeypatch.setattr(m5_gdp, "_b12x_decode_is_supported", lambda _d: True)
    monkeypatch.setattr(m5_gdp, "check_m5_channel", lambda *a, **kw: ("bypass", "bypass", "bypass", False, 1, 0))
    monkeypatch.setattr(m5_gdp.mxfp8, "dense_scale_storage", lambda s: s)

    for sms, should_accept in ((48, False), (expected_min_sms - 1, False), (expected_min_sms, True)):
        monkeypatch.setattr(m5_gdp, "get_active_sm_count", lambda _d, _s=sms: _s)
        res = m5_gdp.inspect_mistral5_gdp_wo_ar(
            SimpleNamespace(wo=fake_wo),
            tokens=tokens,
            mode="decode",
            shard=shard,
            runtime=None,
            device=dev,
            input_is_mxfp8=False,
        )
        if should_accept:
            assert res is not None, f"expected GDP accept at tokens={tokens}, sms={sms}"
        else:
            assert res is None, f"expected GDP reject at tokens={tokens}, sms={sms}"

    # Finish combine inspection: rejected at 48 SMs (and expected_min_sms - 1), accepted at expected_min_sms.
    norm_w = _cuda_like((latent_dim,), torch.bfloat16)
    up_w = _cuda_like((hidden_size, latent_dim), torch.bfloat16)
    monkeypatch.setattr(m5_finish, "_b12x_decode_is_supported", lambda _d: True)
    monkeypatch.setattr(m5_finish, "check_m5_channel", lambda *a, **kw: ("bypass", "bypass", "bypass", False, 1, 0))

    ffn_weights = SimpleNamespace(
        routed_expert_norm=norm_w,
        routed_expert_up_proj=up_w,
        shared_experts=None,
    )
    moe_cfg = SimpleNamespace(expert_latent_rms_norm=True, shared_intermediate_dim=2048)

    for sms, should_accept in ((48, False), (expected_min_sms - 1, False), (expected_min_sms, True)):
        monkeypatch.setattr(m5_finish, "get_active_sm_count", lambda _d, _s=sms: _s)
        res = m5_finish.inspect_mistral5_finish(
            ffn_weights,
            moe_cfg,
            tokens=tokens,
            mode="decode",
            shard=shard,
            runtime=None,
            device=dev,
        )
        if should_accept:
            assert res is not None, f"expected finish accept at tokens={tokens}, sms={sms}"
        else:
            assert res is None, f"expected finish reject at tokens={tokens}, sms={sms}"


def test_persistent_routed_and_compact_prefill_propagate_reserve_sms_and_arena_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreparedMistral5RoutedLocal and PreparedMistral5CompactPrefillExperts honor ScratchArena reserve_sms & register_parallel."""
    monkeypatch.setattr(m5_routed, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(m5_routed, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(
        m5_routed,
        "compute_mistral5_routed_scratch_layout",
        lambda **kw: SimpleNamespace(sync_bytes=256, work_bytes=1024),
    )
    monkeypatch.setattr(
        m5_routed,
        "compute_mistral5_sparse_prefill_scratch_layout",
        lambda **kw: SimpleNamespace(work_bytes=1024),
    )

    arena = ScratchArena("cpu", min_reserve_sms=12)
    spec = m5_routed.Mistral5RoutedLocalSpec(
        device=torch.device("cpu"),
        hidden_size=512,
        latent_dim=256,
        inter_local=128,
        experts=16,
        top_k=2,
        tokens=4,
        compile_max_tokens=4,
        weight_pack="mxfp4",
        csf_inline=False,
        has_bias=False,
        bias_is_bf16=False,
        bias_in_logit_space=True,
        ascending_tie_break=True,
        active_mode=m5_routed.M5_ACTIVE_ALL,
        routed_scale=1.0,
        clamp_scale=16.0,
    )
    tensors = {
        "gate_w": torch.zeros((16, 512), dtype=torch.bfloat16),
        "router_biases": None,
        "down_w": torch.zeros((256, 512), dtype=torch.bfloat16),
        "w1_rp": torch.zeros((16, 128, 128), dtype=torch.uint8),
        "w1_sfb": torch.zeros((16, 128, 8), dtype=torch.uint8),
        "alpha1": torch.ones((16,), dtype=torch.float32),
        "w2_rp": torch.zeros((16, 256, 64), dtype=torch.uint8),
        "w2_sfb": torch.zeros((16, 256, 4), dtype=torch.uint8),
        "alpha2": torch.ones((16,), dtype=torch.float32),
    }
    rl = m5_routed.PreparedMistral5RoutedLocal(
        spec,
        tensors,
        session=SimpleNamespace(),
        workspace=arena,
        name="rl.test",
        reserve_sms=4,
    )
    # Must inherit arena.min_reserve_sms=12 rather than keeping 4.
    assert rl.reserve_sms == 12
    assert rl.plan.query.reserve_sms == 12
    assert rl.min_compute_sms() == 13
    # Parallel collective needing <= 12 SMs succeeds; needing > 12 SMs fails closed!
    coll_plan = object()
    arena.register_parallel(coll_plan, rl.plan, reserve_sms=12)
    with pytest.raises(ValueError, match="reserve_sms"):
        arena.register_parallel(object(), rl.plan, reserve_sms=16)

    # PreparedMistral5CompactPrefillExperts must ALSO propagate reserve_sms (never `del reserve_sms`).
    compact_w = Mistral5CompactMoEWeights(
        w1_rp=torch.zeros((16, 2, 4, 4, 32, 4), dtype=torch.int32),
        w1_csf_storage=torch.zeros((16,), dtype=torch.uint8),
        w1_csf_codes_off=0,
        w1_csf_pb_off=0,
        w1_csf_off_off=0,
        w1_csf_rec_off=0,
        expert_n128_off=torch.zeros((17,), dtype=torch.int32),
        expert_k_live=torch.zeros((16,), dtype=torch.int32),
        expert_k_off=torch.zeros((17,), dtype=torch.int32),
        w2_t=torch.zeros((2048, 48), dtype=torch.int32),
        w2_s_row=torch.zeros((16, 256), dtype=torch.uint8),
        alpha1=torch.ones((16,), dtype=torch.float32),
        alpha2=torch.ones((16,), dtype=torch.float32),
        experts=16,
        latent_dim=256,
        inter_local=128,
        w2_format="e4m1",
        weight_pack="mxfp4",
        dead_frac=0.2,
        total_n128=16,
        total_k_live=2048,
        w1_csf_pages=0,
        w1_csf_prefixes=0,
        w1_csf_code_bytes=0,
    )
    arena2 = ScratchArena("cpu", min_reserve_sms=10)
    prefill_op = m5_routed.PreparedMistral5CompactPrefillExperts(
        torch.zeros((8, 256), dtype=torch.bfloat16),
        compact_w,
        torch.zeros((8, 2), dtype=torch.int32),
        torch.ones((8, 2), dtype=torch.float32),
        torch.zeros((8, 256), dtype=torch.bfloat16),
        session=SimpleNamespace(),
        name="compact_prefill.test",
        workspace=arena2,
        reserve_sms=6,
    )
    assert prefill_op.reserve_sms == 10
    assert prefill_op.plan.query.reserve_sms == 10
    assert prefill_op.min_compute_sms() == 11
    arena2.register_parallel(object(), prefill_op.plan, reserve_sms=10)
    with pytest.raises(ValueError, match="reserve_sms"):
        arena2.register_parallel(object(), prefill_op.plan, reserve_sms=12)

    # _MTPCollectives exposes dim_all_reduce_plan for _MTPLane overlap registration.
    fake_ar = SimpleNamespace(single=False, plan="mtp_dim_ar_plan", runtime="rt")
    coll_obj = object.__new__(m5_boot._MTPCollectives)
    coll_obj._dim_ar = {4: fake_ar}
    assert coll_obj.dim_all_reduce_plan(4) == ("mtp_dim_ar_plan", "rt")
    assert coll_obj.dim_all_reduce_plan(8) is None


# ---------------------------------------------------------------------------
# Blocker #7: --moe-w2-compact VRAM planning & validation guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias", "world_size", "mode", "draft_tokens"),
    [
        ("nemochonk-flash", 4, "auto", 3),
        ("nemochonk-flash", 4, "e4m1", 3),
        ("nemochonk-flash", 4, "e3m1", 3),
        ("nemochonk-flash", 4, "auto", 0),
        ("nemochonk-flash", 8, "auto", 3),
        ("nemochonk-nano", 1, "auto", 3),
        ("nemochonk-nano", 2, "e4m1", 3),
        ("nemochonk-nano", 4, "e3m1", 0),
    ],
)
def test_moe_w2_compact_adjust_weights_bytes_invariant_to_csf_flag(
    alias: str, world_size: int, mode: str, draft_tokens: int
) -> None:
    """adjust_weights_bytes gives identical VRAM budgets whether --expert-scale-compression csf is passed or omitted."""
    ckpt = _checkpoint(alias)
    spec = SpeculationParameters(draft_tokens=draft_tokens, max_draft_tokens=7, token_capacity=64)
    base_bytes = RECIPE.base_weights_bytes(ckpt, world_size, spec)

    p_no_csf = replace(
        Mistral5Parameters(),
        speculation=spec,
        moe_w2_compact=mode,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
    )
    p_with_csf = replace(
        Mistral5Parameters(),
        speculation=spec,
        moe_w2_compact=mode,
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
    )
    ctx_no = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=world_size, root=p_no_csf, gpus=(_gpu(),) * world_size)
    ctx_csf = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=world_size, root=p_with_csf, gpus=(_gpu(),) * world_size)

    bytes_no_csf = p_no_csf.adjust_weights_bytes(base_bytes, ctx_no)
    bytes_with_csf = p_with_csf.adjust_weights_bytes(base_bytes, ctx_csf)
    assert bytes_no_csf == bytes_with_csf


def test_moe_w2_compact_validation_guards() -> None:
    """--moe-w2-compact validates SM120/SM121, offload/extents_dir, PreparationConfig, and Mistral5Weights.load."""
    flash = _checkpoint("nemochonk-flash")
    p_compact = replace(Mistral5Parameters(), moe_w2_compact="auto")

    # SM120 and SM121 pass validation.
    for cap in ((12, 0), (12, 1)):
        ctx_ok = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=4, root=p_compact, gpus=(_gpu(cap),) * 4)
        p_compact.validate(ctx_ok)

    # SM103 rejected cleanly.
    ctx_sm103 = ParameterContext(
        recipe=RECIPE, checkpoint=flash, world_size=4, root=p_compact, gpus=(_gpu((10, 3)),) * 4
    )
    with pytest.raises(UsageError, match="SM120/121"):
        p_compact.validate(ctx_sm103)

    # --enable-offload rejected.
    p_offload = replace(
        p_compact,
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=True),
    )
    ctx_offload = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=4, root=p_offload, gpus=(_gpu(),) * 4)
    with pytest.raises(UsageError, match="--enable-offload"):
        p_offload.validate(ctx_offload)

    # --offload-extents-dir rejected even if enabled=False.
    p_extents = replace(
        p_compact,
        tiered_moe_offload=TieredMoeOffloadParameters(enabled=False, extents_dir="/tmp/extents"),
    )
    ctx_extents = ParameterContext(recipe=RECIPE, checkpoint=flash, world_size=4, root=p_extents, gpus=(_gpu(),) * 4)
    with pytest.raises(UsageError, match="--offload-extents-dir"):
        p_extents.validate(ctx_extents)

    # PreparationConfig.__post_init__ validates mode and rejects offload/extents_dir.
    with pytest.raises(ValueError, match="moe_w2_compact must be"):
        m5_boot.PreparationConfig(parameters=replace(m5_boot._default_parameters(), moe_w2_compact="bogus"))
    with pytest.raises(ValueError, match="incompatible with tiered MoE offload"):
        m5_boot.PreparationConfig(
            parameters=replace(
                m5_boot._default_parameters(),
                moe_w2_compact="auto",
                tiered_moe_offload=TieredMoeOffloadParameters(enabled=False, extents_dir="/tmp/extents"),
            )
        )

    # Mistral5Weights.load fails closed on prepare_b12x_moe=False, non-SM120/121 device, and tiered_packer.
    with pytest.raises(ValueError, match="requires prepare_b12x_moe=True"):
        Mistral5Weights.load(
            SimpleNamespace(),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            prepare_b12x_moe=False,
            moe_w2_compact="auto",
        )
    with pytest.raises(ValueError, match="requires an SM120/SM121 CUDA device"):
        Mistral5Weights.load(
            SimpleNamespace(),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            prepare_b12x_moe=True,
            moe_w2_compact="auto",
        )
    with pytest.raises(ValueError, match="cannot be combined with tiered_packer"):
        Mistral5Weights.load(
            SimpleNamespace(),  # type: ignore[arg-type]
            device=torch.device("cpu"),
            shard=TensorParallelShard(0, 1),
            prepare_b12x_moe=True,
            moe_w2_compact="auto",
            tiered_packer=object(),  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Should-Fix #1: Disjoint vs in-place noalias dispatch in merge_owned_topk
# ---------------------------------------------------------------------------


def test_merge_owned_topk_dispatches_disjoint_vs_inplace_and_rejects_partial_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """merge_owned_topk routes aliased identical buffers to single-pointer kernel and rejects partial overlap."""
    launched: list[object] = []
    monkeypatch.setattr(m5_dcp, "_launch", lambda kernel, *_a, **_kw: launched.append(kernel))

    shards = ContextShards.on(0, 2, torch.device("cpu"))
    gathered = torch.zeros((2, 4, 2048), dtype=torch.float32)
    lens = torch.full((4,), 1024, dtype=torch.int32)
    sel = torch.zeros((4, 2048), dtype=torch.int32)
    disjoint_out = torch.zeros((4, 2048), dtype=torch.int32)

    m5_dcp.merge_owned_topk(gathered, sel, lens, disjoint_out, shards)
    m5_dcp.merge_owned_topk(gathered, sel, lens, sel, shards)
    assert launched == [m5_dcp._merge_owned_topk_kernel, m5_dcp._merge_owned_topk_inplace_kernel]

    # Partial overlap must fail closed with ValueError.
    big = torch.zeros((6, 2048), dtype=torch.int32)
    with pytest.raises(ValueError, match="disjoint or the exact same slice"):
        m5_dcp.merge_owned_topk(gathered, big[:4], lens, big[2:6], shards)


# ---------------------------------------------------------------------------
# Subtract/Simplify #1: No duplicate expert_scale_compression in bootstrap.py
# ---------------------------------------------------------------------------


def test_no_duplicate_expert_scale_compression_in_bootstrap() -> None:
    """PreparationConfig defines expert_scale_compression once and _preparation_identities sets it once."""
    boot_path = Path(m5_boot.__file__).resolve()
    tree = ast.parse(boot_path.read_text(encoding="utf-8"))

    prop_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "PreparationConfig":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "expert_scale_compression":
                    prop_count += 1
    assert prop_count == 1

    id_src = inspect.getsource(m5_boot._preparation_identities)
    assert id_src.count('tuning_payload["expert_scale_compression"]') == 1
    assert id_src.count('tuning_payload["moe_w2_compact"]') == 1


# ---------------------------------------------------------------------------
# Round-3 Blocker #2: persistent_gdp + fallback PreparedLatentMoE register_parallel
# ---------------------------------------------------------------------------


def test_persistent_gdp_registers_parallel_against_fallback_latent_moe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When persistent_gdp is active (skip_proj_out=True) and MoE falls back to PreparedLatentMoE, register_parallel fires."""
    from hyperflare_recipes.recipes.mistral5.weights import LatentMoEWeights

    tokens, dim, d_lat = 4, 128, 64
    parallel_regs: list[tuple[object, object, int]] = []

    class _TrackingArena(ScratchArena):
        def register_parallel(self, a, b, *, reserve_sms=0):
            parallel_regs.append((a, b, int(reserve_sms)))

    gdp_plan_sentinel = object()
    moe_plan_sentinel = object()

    class _FakePersistentGDP:
        def __init__(self, *a, **kw):
            self.plan = gdp_plan_sentinel

    class _FakeGDP:
        def __init__(self, *a, skip_proj_out=False, **kw):
            assert skip_proj_out is True
            # Mirrors PreparedGDP(skip_proj_out=True) setting all_reduce = None.
            self.all_reduce = None
            self.recurrent_plan = None
            self._use_gated_mx = False

    class _FakeMoE:
        def __init__(self, *a, **kw):
            self.has_routed_collective = True
            self.has_fused_collective = True
            self.shared_all_reduce = None
            self.routed_all_reduce = None
            self.experts = SimpleNamespace(plan=moe_plan_sentinel)

    monkeypatch.setattr(m5_decoder, "PreparedEmbedding", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_decoder, "PreparedWideWriteDualRead", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        m5_decoder,
        "inspect_mistral5_gdp_wo_ar",
        lambda *a, **kw: (SimpleNamespace(input_is_mxfp8=False), torch.zeros(1), torch.zeros(1)),
    )
    monkeypatch.setattr(m5_decoder, "PreparedGDP", _FakeGDP)
    monkeypatch.setattr(m5_decoder, "PreparedMistral5GdpWoAr", _FakePersistentGDP)
    monkeypatch.setattr(m5_decoder, "inspect_mistral5_routed_local", lambda *a, **kw: None)
    monkeypatch.setattr(m5_decoder, "inspect_mistral5_finish", lambda *a, **kw: None)
    monkeypatch.setattr(m5_decoder, "PreparedLatentMoE", _FakeMoE)
    monkeypatch.setattr(m5_decoder, "_collective_reserve_sms", lambda _rt: 6)
    monkeypatch.setattr(m5_decoder, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))
    monkeypatch.setattr(m5_decoder, "decoder_weights_support_fused_w2_mxfp8", lambda *a, **kw: False)
    monkeypatch.setattr(m5_decoder, "decoder_weights_have_mxfp8_inputs", lambda *a, **kw: False)
    monkeypatch.setattr(m5_decoder, "decoder_weights_have_tiered_moe", lambda *a, **kw: False)
    monkeypatch.setattr(
        m5_decoder.side_streams,
        "register",
        lambda fn, name, dev, **kw: SimpleNamespace(close=lambda: None),
    )

    spec = FusedBlockSpec(
        block_idx=0,
        mixer_sublayer_idx=0,
        ffn_sublayer_idx=1,
        ffn_weight_layer_idx=1,
        mixer_type="gdp",
        ffn_type="moe",
        use_sparse=False,
        has_indexer=False,
        has_shortcut_moe=True,
    )
    cfg = SimpleNamespace(
        dim=dim,
        head_dim=64,
        hidden_dim=128,
        n_heads=2,
        n_kv_heads=1,
        vocab_size=256,
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=True,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        gdp=GDPConfig(
            n_qk_heads=2,
            n_v_heads=2,
            qk_head_dim=32,
            v_head_dim=32,
            conv_kernel_size=4,
            output_gate="silu",
            decay_activation="softplus",
            decay_lower_bound=None,
            num_householder=1,
        ),
        dsa=SimpleNamespace(topk=4, n_heads=2, head_dim=32, fp8_kv_cache=True),
        moe=SimpleNamespace(
            num_experts=8,
            num_experts_per_tok=2,
            expert_latent_dim=d_lat,
            shared_intermediate_dim=128,
            routed_scale=1.0,
            renorm_strategy="NORMALIZED_SIGMOID",
            router_bias_space="score",
            expert_latent_rms_norm=True,
        ),
        blocks=(spec,),
    )
    z3 = torch.zeros((3,), dtype=torch.float32)
    zn = torch.ones((dim,), dtype=torch.bfloat16)
    conn = SimpleNamespace(read_logit=z3, write_logit=z3, retention_logit=z3)
    ffn = object.__new__(LatentMoEWeights)
    object.__setattr__(ffn, "shortcut_read_logit", z3)
    object.__setattr__(ffn, "shortcut_norm", zn)
    object.__setattr__(
        ffn,
        "shared_experts",
        SimpleNamespace(w1=torch.zeros((1, 1), dtype=torch.bfloat16), w2=torch.zeros((1, 1), dtype=torch.bfloat16)),
    )
    block = SimpleNamespace(
        spec=spec,
        mixer=SimpleNamespace(wqkv_gate=torch.zeros((1, 1), dtype=torch.bfloat16), wo=torch.zeros((1, 1), dtype=torch.bfloat16)),
        attention_connection=conn,
        attention_norm=zn,
        ffn=ffn,
        ffn_connection=conn,
        ffn_norm=zn,
    )
    weights = SimpleNamespace(
        config=cfg,
        shard=TensorParallelShard(0, 2),
        blocks=(block,),
        embedding=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        lm_head=torch.zeros((cfg.vocab_size, dim), dtype=torch.bfloat16),
        readout_logit=z3,
        norm=zn,
        steering=None,
    )
    pool = SimpleNamespace(
        include_donor_indices=False,
        gdp=lambda _i: SimpleNamespace(),
        gdp_recurrent_address_tables=lambda **_kw: (
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int64),
        ),
    )
    meta = m5_decoder.Mistral5Metadata.allocate(tokens, max_seqs=1, max_pages_per_seq=2, device="cpu")
    ws_main = _TrackingArena("cpu")
    ws_moe = _TrackingArena("cpu")
    m5_decoder.PreparedMistral5Decoder(
        weights,
        pool,
        meta,
        mode="decode",
        session=SimpleNamespace(),
        workspace=ws_main,
        moe_workspace=ws_moe,
        stream_overlap=True,
        compute_logits=False,
        runtime=SimpleNamespace(world_size=2),
    )
    assert (gdp_plan_sentinel, moe_plan_sentinel, 6) in parallel_regs


# ---------------------------------------------------------------------------
# Round-3 Blocker #3: DecoderScratch.split_two_halves MXFP8 indexer-q sharing
# ---------------------------------------------------------------------------


def test_decoder_scratch_split_two_halves_shares_mxfp8_indexer_q_without_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """split_two_halves propagates include_mxfp8_indexer_q/include_bf16_indexer_q and aliases q_mx onto ffn_mx."""
    tokens, dim = 512, 256
    cfg = SimpleNamespace(
        dim=dim,
        head_dim=64,
        hidden_dim=512,
        n_heads=4,
        n_kv_heads=1,
        vocab_size=256,
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        unemb_logits_in_fp32=True,
        wide_residual=SimpleNamespace(num_residuals=3, max_forget=0.1),
        gdp=GDPConfig(
            n_qk_heads=4,
            n_v_heads=4,
            qk_head_dim=64,
            v_head_dim=64,
            conv_kernel_size=4,
            output_gate="silu",
            decay_activation="softplus",
            decay_lower_bound=None,
            num_householder=1,
        ),
        dsa=DSAConfig(
            topk=512,
            n_heads=4,
            head_dim=128,
            rope_head_dim=64,
            match_nope=False,
            ssmax_scaling=False,
            norm_eps=1e-5,
            sharing=None,
            fp8_indexer=True,
            fp8_kv_cache=True,
        ),
        moe=SimpleNamespace(
            num_experts=8,
            num_experts_per_tok=2,
            expert_latent_dim=128,
            shared_intermediate_dim=256,
            routed_scale=1.0,
            renorm_strategy="NORMALIZED_SIGMOID",
            router_bias_space="score",
            expert_latent_rms_norm=True,
        ),
    )

    scratch = m5_decoder.DecoderScratch.allocate(
        tokens,
        cfg,
        "cpu",
        world_size=2,
        compute_logits=False,
        allocate_mxfp8=True,
        include_mxfp8_indexer_q=True,
        include_bf16_indexer_q=False,
    )
    assert scratch.ffn_mx is not None
    assert scratch.sparse_mqa.indexer is not None
    assert scratch.sparse_mqa.indexer.q_normed is None
    assert scratch.sparse_mqa.indexer.q_mx is scratch.ffn_mx

    halves = scratch.split_two_halves(
        cfg,
        world_size=2,
        include_mxfp8_gdp_gated=False,
        include_bf16_gdp_gated=True,
        allocate_w2_mx=False,
        allocate_intermediate=True,
        include_mxfp8_indexer_q=True,
        include_bf16_indexer_q=False,
    )
    assert halves is not None, "split_two_halves must fit inside overlay_slab when BF16 q_normed is omitted"
    s0, s1 = halves
    for half_scratch in (s0, s1):
        assert half_scratch.ffn_mx is not None
        assert half_scratch.sparse_mqa.indexer is not None
        assert half_scratch.sparse_mqa.indexer.q_normed is None
        assert half_scratch.sparse_mqa.indexer.q_mx is half_scratch.ffn_mx
        assert half_scratch.sparse_mqa.indexer.q_mx.values.shape == (tokens // 2, dim)
        assert half_scratch.sparse_mqa.indexer.q_mx.values.untyped_storage().data_ptr() == (
            scratch.ffn_mx.values.untyped_storage().data_ptr()
        )
    # Row slices must be strictly disjoint between the two microbatch halves.
    assert s0.ffn_mx.values.data_ptr() != s1.ffn_mx.values.data_ptr()

    # Verify PreparedDSAIndexer with fused MXFP8 reuses half_scratch.sparse_mqa.indexer.q_mx (zero leaked allocs).
    from hyperflare_recipes.recipes.mistral5.wide_residual import MXFP8Activation

    monkeypatch.setattr(MXFP8Activation, "as_mxfp8_rows", lambda self: SimpleNamespace(values=self.values))
    monkeypatch.setattr(m5_attn, "weight_supports_fused_mxfp8", lambda *a, **kw: True)
    monkeypatch.setattr(m5_attn, "uses_quantized_dense_activation", lambda *a, **kw: True)
    monkeypatch.setattr(
        m5_attn,
        "allocate_mxfp8_activation",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must reuse shared half q_mx without allocating")),
    )
    monkeypatch.setattr(m5_attn, "QuantizedProjection", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_attn, "UnquantizedProjection", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_attn, "PreparedSparseIndexer", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(m5_attn, "prepare_layer_norm_mxfp8", lambda *a, **kw: (object(), (1, 1, 1), {}))
    monkeypatch.setattr(m5_attn, "prepare_triton", lambda *a, **kw: SimpleNamespace(compiled=object()))

    dsa_cfg, idx_w, index_k_cache, _ = _dummy_dsa_indexer_parts(tokens=tokens // 2, hidden=dim)
    idx_meta = m5_attn.SparseMQAMetadata.allocate(tokens // 2, 1, 8, "cpu", shared_page_table=True)
    for tag, half_scratch in (("mb0", s0), ("mb1", s1)):
        op = m5_attn.PreparedDSAIndexer(
            idx_w,
            dsa_cfg,
            half_scratch.mixer_in,
            half_scratch.sparse_mqa.indexer,
            index_k_cache,
            idx_meta,
            mode="prefill",
            session=SimpleNamespace(),
            name=f"idx.{tag}",
            workspace=ScratchArena("cpu"),
        )
        assert op._fuse_q_mxfp8 is True
        assert op._q_mx is half_scratch.ffn_mx


# ---------------------------------------------------------------------------
# Round-3 Should-Fix #2 & Nit #1: Compact MoE validation & raw tensor workspace
# ---------------------------------------------------------------------------


def test_compact_moe_weights_validation_and_raw_workspace_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compact MoE weights validate contiguity/dtypes/shapes/w2_format and raw workspace guards contiguity."""
    def _valid_compact(**overrides) -> Mistral5CompactMoEWeights:
        base = dict(
            w1_rp=torch.zeros((16, 2, 4, 4, 32, 4), dtype=torch.int32),
            w1_csf_storage=torch.zeros((16,), dtype=torch.uint8),
            w1_csf_codes_off=0,
            w1_csf_pb_off=0,
            w1_csf_off_off=0,
            w1_csf_rec_off=0,
            expert_n128_off=torch.zeros((17,), dtype=torch.int32),
            expert_k_live=torch.zeros((16,), dtype=torch.int32),
            expert_k_off=torch.zeros((17,), dtype=torch.int32),
            w2_t=torch.zeros((2048, 48), dtype=torch.int32),
            w2_s_row=torch.zeros((16, 256), dtype=torch.uint8),
            alpha1=torch.ones((16,), dtype=torch.float32),
            alpha2=torch.ones((16,), dtype=torch.float32),
            experts=16,
            latent_dim=256,
            inter_local=128,
            w2_format="e4m1",
            weight_pack="mxfp4",
            dead_frac=0.2,
            total_n128=16,
            total_k_live=2048,
            w1_csf_pages=0,
            w1_csf_prefixes=0,
            w1_csf_code_bytes=0,
        )
        base.update(overrides)
        return Mistral5CompactMoEWeights(**base)

    # Valid e4m1 & e3m1 pass.
    assert m5_routed._validate_compact_moe_weights(_valid_compact(), device=torch.device("cpu"), require_cuda=False) is None
    assert (
        m5_routed._validate_compact_moe_weights(
            _valid_compact(w2_format="e3m1", w2_t=torch.zeros((2048, 40), dtype=torch.int32)),
            device=torch.device("cpu"),
            require_cuda=False,
        )
        is None
    )
    # Invalid format, wrong dtype, wrong shape, non-contiguous tensor all rejected.
    assert m5_routed._validate_compact_moe_weights(
        _valid_compact(w2_format="fp4"), device=torch.device("cpu"), require_cuda=False
    ) is not None
    assert m5_routed._validate_compact_moe_weights(
        _valid_compact(w1_rp=torch.zeros((16, 2, 4, 4, 32, 4), dtype=torch.uint8)),
        device=torch.device("cpu"),
        require_cuda=False,
    ) is not None
    assert m5_routed._validate_compact_moe_weights(
        _valid_compact(w2_t=torch.zeros((2048, 40), dtype=torch.int32)),
        device=torch.device("cpu"),
        require_cuda=False,
    ) is not None
    assert m5_routed._validate_compact_moe_weights(
        _valid_compact(w2_s_row=torch.zeros((256, 16), dtype=torch.uint8).t()),
        device=torch.device("cpu"),
        require_cuda=False,
    ) is not None

    # PreparedMistral5CompactPrefillExperts raises ValueError on invalid compact weights.
    lat = torch.zeros((4, 256), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    wts = torch.ones((4, 2), dtype=torch.float32)
    out = torch.zeros_like(lat)
    with pytest.raises(ValueError, match="unsupported compact w2_format"):
        m5_routed.PreparedMistral5CompactPrefillExperts(
            lat, _valid_compact(w2_format="bad"), ids, wts, out, session=SimpleNamespace(), name="bad", workspace=None
        )

    # Nit #1: _finalize rejects non-contiguous raw tensor workspace and flattens 2D contiguous raw workspace cleanly.
    finalizers: list = []
    monkeypatch.setattr(m5_routed, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(m5_routed, "register_finalizer", lambda sess, fn, **kw: finalizers.append(fn))
    monkeypatch.setattr(
        m5_routed,
        "compute_mistral5_sparse_prefill_scratch_layout",
        lambda **kw: SimpleNamespace(work_bytes=64),
    )

    monkeypatch.setattr("b12x.preparation.types.require_prepared", lambda *a, **kw: object())

    noncontig_ws = torch.zeros((16, 16), dtype=torch.uint8).t()
    m5_routed.PreparedMistral5CompactPrefillExperts(
        lat, _valid_compact(), ids, wts, out, session=SimpleNamespace(), name="nc", workspace=noncontig_ws
    )
    with pytest.raises(ValueError, match="raw tensor workspace must be contiguous"):
        finalizers.pop()()

    contig_2d_ws = torch.zeros((8, 16), dtype=torch.bfloat16)
    op_2d = m5_routed.PreparedMistral5CompactPrefillExperts(
        lat, _valid_compact(), ids, wts, out, session=SimpleNamespace(), name="c2d", workspace=contig_2d_ws
    )
    finalizers.pop()()
    assert op_2d.work_scratch is not None
    assert op_2d.work_scratch.shape == (64,)
    assert op_2d.work_scratch.dtype == torch.uint8


# ---------------------------------------------------------------------------
# Round-3 Should-Fix #3 & #4: ContextShards.token_slots bounds & meta aliasing
# ---------------------------------------------------------------------------


def test_context_shards_token_slots_masks_out_of_range_page_columns() -> None:
    """token_slots returns -1 instead of clamping onto the last valid page when local // PAGE_TOKENS >= width."""
    shards = ContextShards.on(0, 2, torch.device("cpu"))
    # Two logical pages (width=2 -> local tokens [0, 128) valid for rank 0, i.e., global groups 0, 2, 4, 6, 8, 10, 12, 14).
    tables = torch.tensor([[3, 7]], dtype=torch.int32)
    # pos=0 -> group 0 (owned, local=0, col=0 -> page 3 -> slot 192)
    # pos=128 -> group 8 (owned, local=64, col=1 -> page 7 -> slot 448)
    # pos=256 -> group 16 (owned, local=128, col=2 >= width=2 -> MUST be -1, NOT clamped to page 7!)
    # pos=16 -> group 1 (peer-owned -> -1)
    # pos=-1 -> inactive (-1)
    positions = torch.tensor([0, 128, 256, 16, -1], dtype=torch.int64)
    slots = shards.token_slots(positions, tables)
    assert slots.tolist() == [3 * 64, 7 * 64, -1, -1, -1]

    # Empty page table width=0 returns all -1 cleanly.
    empty_tables = torch.empty((1, 0), dtype=torch.int32)
    assert shards.token_slots(positions, empty_tables).tolist() == [-1, -1, -1, -1, -1]


def test_is_inplace_merge_detects_meta_tensor_aliasing() -> None:
    """_is_inplace_merge detects identical, disjoint, and partially overlapping slices on device='meta'."""
    meta_buf = torch.empty((8, 2048), dtype=torch.int32, device="meta")
    assert m5_dcp._is_inplace_merge(meta_buf[:4], meta_buf[:4]) is True
    assert m5_dcp._is_inplace_merge(meta_buf[:4], meta_buf[4:8]) is False
    with pytest.raises(ValueError, match="disjoint or the exact same slice"):
        m5_dcp._is_inplace_merge(meta_buf[:4], meta_buf[2:6])
