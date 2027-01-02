# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for opt-in shared component extensions (collectives, DFlash2, sparse MLA, MoE, weights)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.collectives import (
    create_dma_all_reduce_runtime,
    one_shot_all_reduce_tokens,
)
from hyperflare_recipes.components.dflash2 import (
    DraftScratch,
    PreparedContext,
    _local_hidden,
    _local_intermediate,
)
from hyperflare_recipes.components.dflash2_geometry import (
    DFlash2Config,
    DraftAttentionGeometry,
    draft_context_specs,
)
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import prefill_graph_count, prefill_modes
from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA
from hyperflare_recipes.components.weights import DirectWeightLoader


class _WeakOwner:
    """Weak-referenceable owner double for WeakValueDictionary custom-op tables."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def test_one_shot_all_reduce_tokens_handles_tp9_non_divisible_and_custom_scored() -> None:
    # At TP9 with hidden_size=6144, capacity*6144 must be divisible by 9*8=72 -> capacity % 3 == 0.
    # Capacity 256 is >= dma_threshold=128 but NOT divisible by 3, so it stays on one-shot.
    toks = one_shot_all_reduce_tokens(
        prefill_capacities=(256, 384, 768),
        decode_tokens=64,
        dma_threshold=128,
        hidden_size=6144,
        world_size=9,
    )
    assert toks == 256

    # Custom scored_capacities with non-DMA-divisible 512 routes 512 onto one-shot.
    toks_scored = one_shot_all_reduce_tokens(
        prefill_capacities=(384, 768),
        decode_tokens=64,
        dma_threshold=128,
        prompt_logprobs=True,
        scored_capacities=(192, 512),
        hidden_size=6144,
        world_size=9,
    )
    assert toks_scored == 512

    # When hidden_size/world_size are omitted, existing threshold behavior is unchanged.
    assert one_shot_all_reduce_tokens(prefill_capacities=(256, 512), decode_tokens=64, dma_threshold=128) == 64

    # Invalid hidden_size/world_size or scored_capacities fail closed.
    with pytest.raises(ValueError, match="both be provided"):
        one_shot_all_reduce_tokens(prefill_capacities=(256,), decode_tokens=64, hidden_size=6144)
    with pytest.raises(ValueError, match="positive integers"):
        one_shot_all_reduce_tokens(prefill_capacities=(256,), decode_tokens=64, hidden_size=6144, world_size=0)
    with pytest.raises(ValueError, match="scored_capacities"):
        one_shot_all_reduce_tokens(prefill_capacities=(256,), decode_tokens=64, scored_capacities=())
    with pytest.raises(ValueError, match="scored_capacities"):
        one_shot_all_reduce_tokens(prefill_capacities=(256,), decode_tokens=64, scored_capacities=(True,))


def test_create_dma_all_reduce_runtime_forwards_optional_fp8_and_memop(monkeypatch) -> None:
    import b12x.comm.pcie as pcie_mod

    recorded: list[dict] = []

    class _FakeDmaWithMemop:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None, fp8=None, use_memop_sync=False):
            recorded.append(
                dict(
                    exchange_group=exchange_group,
                    device=device,
                    max_bytes=max_bytes,
                    ipc=ipc,
                    fp8=fp8,
                    use_memop_sync=use_memop_sync,
                )
            )

    monkeypatch.setattr(pcie_mod, "DmaAllReduce", _FakeDmaWithMemop)
    create_dma_all_reduce_runtime("grp", "cuda:0", max_tokens=256, hidden_size=6144, element_bytes=4)
    assert recorded[-1]["fp8"] is None and recorded[-1]["use_memop_sync"] is False
    assert recorded[-1]["max_bytes"] == 256 * 6144 * 4

    create_dma_all_reduce_runtime(
        "grp", "cuda:0", max_tokens=256, hidden_size=6144, element_bytes=2, fp8="e4m3", use_memop_sync=True
    )
    assert recorded[-1]["fp8"] == "e4m3"
    assert recorded[-1]["use_memop_sync"] is True

    # Legacy DmaAllReduce without use_memop_sync ignores use_memop_sync=False and rejects True fail-closed.
    legacy_calls: list[dict] = []

    class _LegacyDma:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None, fp8=None):
            legacy_calls.append(dict(max_bytes=max_bytes, fp8=fp8))

    monkeypatch.setattr(pcie_mod, "DmaAllReduce", _LegacyDma)
    create_dma_all_reduce_runtime(
        "grp", "cuda:0", max_tokens=256, hidden_size=6144, use_memop_sync=False
    )
    assert len(legacy_calls) == 1
    with pytest.raises(ValueError, match="use_memop_sync=True requires"):
        create_dma_all_reduce_runtime(
            "grp", "cuda:0", max_tokens=256, hidden_size=6144, use_memop_sync=True
        )


def test_all_reduce_rmsnorm_forwards_round_before_weight_and_use_pdl(monkeypatch) -> None:
    from hyperflare_recipes.components import collectives

    calls: list[dict] = []

    class _FakeRuntime:
        def all_reduce_fused_add_rms_norm(self, *args, **kwargs):
            calls.append(kwargs)

    owner_default = _WeakOwner(
        runtime=_FakeRuntime(),
        plan="p0",
        eps=1e-6,
        zero_centered=False,
        reduction_dtype=None,
        group_id_limit=None,
        round_before_weight=False,
        use_pdl=False,
    )
    owner_opt = _WeakOwner(
        runtime=_FakeRuntime(),
        plan="p1",
        eps=1e-6,
        zero_centered=False,
        reduction_dtype=None,
        group_id_limit=None,
        round_before_weight=True,
        use_pdl=True,
    )
    monkeypatch.setitem(collectives._OWNERS, 999001, owner_default)
    monkeypatch.setitem(collectives._OWNERS, 999002, owner_opt)

    t = torch.zeros((4, 8), dtype=torch.bfloat16)
    w = torch.ones((8,), dtype=torch.bfloat16)
    collectives._all_reduce_rmsnorm(t, t.clone(), w, t.clone(), 999001)
    assert "round_before_weight" not in calls[-1]
    assert "use_pdl" not in calls[-1]

    collectives._all_reduce_rmsnorm(t, t.clone(), w, t.clone(), 999002)
    assert calls[-1]["round_before_weight"] is True
    assert calls[-1]["use_pdl"] is True


def test_prefill_modes_and_graph_count_accept_explicit_scored_capacities() -> None:
    modes = prefill_modes((128, 384, 768), (1, 4), scoring=True, scored_capacities=(192, 384))
    assert modes == [
        ("prefill", "prefill", (768, 384, 128)),
        ("scored_prefill", "prefill", (384, 192)),
        ("decode", "decode", (1, 4)),
    ]
    assert prefill_graph_count((128, 384, 768), scoring=True, scored_capacities=(192, 384)) == 5
    with pytest.raises(ValueError, match="scored_capacities"):
        prefill_modes((128,), (1,), scoring=True, scored_capacities=())
    with pytest.raises(ValueError, match="scored_capacities"):
        prefill_modes((128,), (1,), scoring=True, scored_capacities=(0,))


def test_head_exchange_lse_base_on_e_validation_and_forwarding(monkeypatch) -> None:
    from hyperflare_recipes.components import collectives, head_exchange

    # RoCE rejects base-2 LSE fail-closed.
    roce_rt = SimpleNamespace(world_size=2, max_batch_size=8)
    monkeypatch.setattr(collectives, "_roce", lambda rt: True)
    partial = torch.zeros((2, 8, 512), dtype=torch.bfloat16)
    lse = torch.zeros((2, 8), dtype=torch.float32)
    out = torch.zeros((2, 4, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="natural-log LSE"):
        PreparedLseReduceScatter(
            partial, lse, out, runtime=roce_rt, session=None, coordinator=None,
            name="test", is_lse_base_on_e=False,
        )

    # Custom op forwards owner.is_lse_base_on_e cleanly.
    recorded: list[bool] = []
    fake_rt = SimpleNamespace(
        lse_reduce_scatter=lambda *a, **kw: recorded.append(kw["is_lse_base_on_e"])
    )
    owner = _WeakOwner(runtime=fake_rt, plan="plan", is_lse_base_on_e=False)
    monkeypatch.setitem(head_exchange._OWNERS, 999003, owner)
    head_exchange._lse_reduce_scatter(partial, lse, out, 999003)
    assert recorded == [False]


def test_sparse_mla_functional_call_avoids_zeroing_and_adds_no_new_ops(monkeypatch) -> None:
    from hyperflare_recipes.components import sparse_mla as sm_mod

    # No net-new flare::sparse_mla*_raw_lse ops or duplicate attend_raw_lse method exist.
    assert not hasattr(torch.ops.flare, "sparse_mla_raw_lse")
    assert not hasattr(torch.ops.flare, "sparse_mla_dual_raw_lse")
    assert not hasattr(PreparedSparseMLA, "attend_raw_lse")

    calls: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    monkeypatch.setattr(
        sm_mod,
        "_attend",
        lambda q, c, sel, lens, slens, sink, out, lse, sc, h: calls.append(("single", out, lse)),
    )
    monkeypatch.setattr(
        sm_mod,
        "_attend_dual",
        lambda q, c, sel, lens, slens, ec, esel, eslens, sink, out, lse, sc, h: calls.append(("dual", out, lse)),
    )

    obj = object.__new__(PreparedSparseMLA)
    obj.output = None
    obj.return_lse = True
    obj.has_extra_cache = False
    obj._scratch_output_view = None
    obj.output_layout = ((2, 8, 512), (4096, 512, 1), torch.bfloat16)
    obj.lse_layout = ((2, 8), (8, 1))
    obj.scratch_layout = (((64,), torch.uint8),)
    obj.inputs = {"kv_cache": torch.zeros(1), "attention_sink": None}
    obj.plan = SimpleNamespace(handle=7)

    q = torch.zeros((2, 8, 576), dtype=torch.bfloat16)
    sel = torch.zeros((2, 4), dtype=torch.int32)
    lens = torch.zeros((2,), dtype=torch.int32)
    out, lse = obj(q, sel, lens, lens)
    assert out.shape == (2, 8, 512) and lse.shape == (2, 8)
    assert len(calls) == 1 and calls[0][0] == "single"

    # Dual-bank path calls existing _attend_dual and validates extra args.
    obj.has_extra_cache = True
    obj.inputs["extra_kv_cache"] = torch.zeros(1)
    with pytest.raises(ValueError, match="extra_selected"):
        obj(q, sel, lens, lens)
    obj(q, sel, lens, lens, extra_selected=sel, extra_selected_lengths=lens)
    assert len(calls) == 2 and calls[1][0] == "dual"


def test_prepared_routed_experts_scales_expanded_validation_and_reuse(monkeypatch) -> None:
    import b12x.moe.fused_moe as fm_mod

    recorded: list[tuple] = []

    def fake_prepared_moe_out(*args, **kwargs):
        recorded.append((args, kwargs))

    monkeypatch.setattr(fm_mod, "prepared_moe_out", fake_prepared_moe_out)
    obj = object.__new__(PreparedRoutedExperts)
    obj.output = None
    obj.grouped_output = False
    obj.integrated_routing = False
    obj.fused_routing = False
    obj.prequantized_input = False
    obj.workspace_nbytes = 64
    obj.scale_layouts = [((4,), (1,), torch.uint8)]
    obj.scale_inputs = [torch.zeros((4,), dtype=torch.uint8)]
    obj.output_layout = ((2, 8), (8, 1), torch.bfloat16)
    obj.plan = SimpleNamespace(handle=11)
    obj.precision = {}
    obj.supports_w1_scale_reuse = True

    src = torch.zeros((2, 8), dtype=torch.bfloat16)
    w = torch.zeros((2, 2), dtype=torch.float32)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    pre_scales = [torch.ones((4,), dtype=torch.uint8)]

    with pytest.raises(ValueError, match="scales_expanded=True requires"):
        obj(src, ids, w, scales_expanded=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        obj(src, ids, w, scale_storage=pre_scales, scales_expanded=True, skip_w1_csf_decode=True)

    obj(src, ids, w, scale_storage=pre_scales, scales_expanded=True)
    assert len(recorded) == 1
    args, _ = recorded[0]
    # prepared_moe_out receives (source, weights, ids, ..., call_scale_inputs, call_scale_storage, ..., scales_expanded).
    assert args[0] is src
    assert args[1] is w
    assert args[2] is ids
    assert args[5] == pre_scales
    assert args[6] == []
    assert args[14] is True

    # Non-CSF plan (empty scale_layouts) fails closed on scales_expanded=True.
    obj.scale_layouts = []
    with pytest.raises(ValueError, match="scale_layouts"):
        obj(src, ids, w, scale_storage=[], scales_expanded=True)


def test_dflash2_tp9_padded_geometry_bf16_specs_and_split_context() -> None:
    # 96Q / 12KV over TP9: ranks 0..2 get 2 real KV heads (16Q), ranks 3..8 get 1 real KV head (8Q),
    # all uniformly padded to local_kv=2, local_q=16.
    geom = DraftAttentionGeometry(
        heads=96, kv_heads=12, key_dim=128, value_dim=128, rotary_dim=128, theta=1e6, window=2048
    )
    real_kv_total = 0
    for r in range(9):
        shard = TensorParallelShard(r, 9)
        qs, qe, lq, kvs, kve, lkv = geom.local_partition(shard)
        assert lq == 16 and lkv == 2
        assert (qe - qs) == (kve - kvs) * 8
        real_kv_total += kve - kvs
    assert real_kv_total == 12

    cfg = DFlash2Config(
        text={
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "vocab_size": 154880,
            "num_hidden_layers": 2,
            "num_attention_heads": 96,
            "num_key_value_heads": 12,
            "head_dim": 128,
            "sliding_window": 2048,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
            "block_size": 8,
            "dflash_config": {"target_layer_ids": [1, 2], "mask_token_id": 0, "block_size": 8},
        },
    )
    shard9 = TensorParallelShard(0, 9)
    cfg.validate_shard(shard9)
    assert cfg.local_hidden(shard9) == _local_hidden(cfg, shard9)
    assert cfg.local_intermediate(shard9) == _local_intermediate(cfg, shard9)
    assert cfg.local_hidden(shard9) * 9 >= 6144
    assert cfg.local_intermediate(shard9) * 9 >= 12288

    # BF16 context specs override default FP8 E4M3.
    specs_bf16 = list(draft_context_specs(cfg, shard9, dtype=torch.bfloat16))
    assert len(specs_bf16) == 4
    assert all(dt == torch.bfloat16 for _, _, dt in specs_bf16)

    # DraftScratch.allocate supports separate body_shard (e.g. TP1 body with TP9 vocab head).
    sc = DraftScratch.allocate(cfg, shard9, 16, body_shard=TensorParallelShard(0, 1))
    assert sc.local_hidden_size == 6144

    # PreparedContext split API (project_local + finish_projection + scatter) preserves __call__ semantics.
    ctx = object.__new__(PreparedContext)
    trace: list[str] = []
    ctx.project = lambda aux: (trace.append("project"), aux + 1)[1]
    ctx.gather = lambda loc: (trace.append("gather"), loc)[1]
    ctx.hidden_size = 4
    ctx.norm = lambda x: (trace.append("norm"), x)[1]
    ctx.project_kv = lambda x: (trace.append("project_kv"), x * 2)[1]
    ctx.scatter = lambda kv, counts, meta: trace.append(f"scatter:{kv.shape}")
    ctx(torch.zeros((2, 6)), None, None)
    assert trace == ["project", "gather", "norm", "project_kv", "scatter:torch.Size([2, 4])"]


def test_direct_weight_loader_padding_and_provenance_validation(monkeypatch) -> None:
    from ignition.preparation import provenance
    from hyperflare_recipes.components.dflash2 import PooledDraftScratch
    from hyperflare_recipes.components.weights import _record_fp4_expert_owner_provenance

    loader = object.__new__(DirectWeightLoader)
    loader._session = object()
    loader.quantization = {"q.proj": {"quant_algo": "FP8"}}
    loader.linear_format = lambda _p: "tensor_fp8"
    with pytest.raises(ValueError, match="only supported for bfloat16 and float32"):
        loader.load_linear_group(("q.proj",), padded_rows=128)
    loader.linear_format = lambda _p: "bfloat16"
    with pytest.raises(ValueError, match="padded_rows must be a positive integer"):
        loader.load_linear_group(("q.proj",), padded_rows=True)

    dummy_scales = tuple(torch.ones((1,), dtype=torch.float32) for _ in range(4))
    with pytest.raises(ValueError, match="padded_intermediate_size"):
        loader.load_nvfp4_experts(
            ["layer.0"],
            hidden_size=128,
            intermediate_size=256,
            scale_vectors=dummy_scales,
            intermediate_range=(0, 128),
            padded_intermediate_size=96,  # < actual_local=128
        )
    with pytest.raises(ValueError, match="padded_intermediate_size"):
        loader.load_nvfp4_experts(
            ["layer.0"],
            hidden_size=128,
            intermediate_size=256,
            scale_vectors=dummy_scales,
            intermediate_range=(0, 128),
            padded_intermediate_size=144,  # not 32-aligned
        )
    with pytest.raises(ValueError, match="integer"):
        loader.load_nvfp4_experts(
            ["layer.0"],
            hidden_size=128,
            intermediate_size=256,
            scale_vectors=dummy_scales,
            intermediate_range=(0, 128),
            padded_intermediate_size=True,  # bool rejected
        )

    # Padded FP4 expert provenance must not emit out-of-bounds scale or partial w4a16_packed w2 pieces.
    recorded_prov: list[tuple[tuple[int, ...], list]] = []
    monkeypatch.setattr(
        provenance,
        "record_sources",
        lambda tensor, sources, **kwargs: recorded_prov.append((tuple(tensor.shape), list(sources))),
    )

    class _FakeSource:
        def __init__(self, shape):
            self.shape = shape
            self.dtype = torch.uint8
            self._strides = (shape[1], 1)

        def element_size(self):
            return 1

        def stride(self, dim):
            return self._strides[dim]

    hidden, actual_local, padded_local = 128, 128, 256
    fake_sources = {
        "e0.w1.weight": _FakeSource((256, hidden // 2)),
        "e0.w3.weight": _FakeSource((256, hidden // 2)),
        "e0.w2.weight": _FakeSource((hidden, 256 // 2)),
        "e0.w1.weight_scale": _FakeSource((256, hidden // 16)),
        "e0.w3.weight_scale": _FakeSource((256, hidden // 16)),
        "e0.w2.weight_scale": _FakeSource((hidden, 256 // 16)),
    }
    w13 = torch.zeros((1, hidden // 16, (2 * padded_local // 64) * 128), dtype=torch.int32)
    w2 = torch.zeros((1, padded_local // 16, (hidden // 64) * 128), dtype=torch.int32)
    s13 = torch.zeros((1, 2 * padded_local, hidden // 16), dtype=torch.uint8)
    s2 = torch.zeros((1, hidden, padded_local // 16), dtype=torch.uint8)
    prepared = SimpleNamespace(
        _impl=SimpleNamespace(
            w1_fp4=w13,
            w2_fp4=w2,
            w1_blockscale=s13,
            w2_blockscale=s2,
            plan=SimpleNamespace(transforms=("w4a16_packed",)),
        )
    )
    _record_fp4_expert_owner_provenance(
        prepared,
        prefixes=["e0"],
        sources=fake_sources,
        projection_names=("w1", "w3", "w2"),
        weight_name="weight",
        scale_name="weight_scale",
        first=0,
        last=actual_local,
        hidden_size=hidden,
        local=padded_local,
        group=16,
        format="nvfp4",
        scale_compression=None,
        w13_layout="w13",
    )
    assert len(recorded_prov) == 4
    for _shape, entries in recorded_prov:
        for entry in entries:
            assert "pieces" not in entry, f"Padded FP4 expert provenance must not emit raw pieces: {entry}"

    # Unpadded provenance still emits pieces for w13, w2, s13, s2.
    recorded_prov.clear()
    _record_fp4_expert_owner_provenance(
        prepared,
        prefixes=["e0"],
        sources=fake_sources,
        projection_names=("w1", "w3", "w2"),
        weight_name="weight",
        scale_name="weight_scale",
        first=0,
        last=padded_local,
        hidden_size=hidden,
        local=padded_local,
        group=16,
        format="nvfp4",
        scale_compression=None,
        w13_layout="w13",
    )
    assert len(recorded_prov) == 4
    assert all("pieces" in entry for _shape, entries in recorded_prov for entry in entries)

    # PooledDraftScratch rejects non-divisible TP shards fail-closed.
    cfg_tp9 = DFlash2Config(
        text={
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "vocab_size": 154880,
            "num_hidden_layers": 1,
            "num_attention_heads": 96,
            "num_key_value_heads": 12,
            "head_dim": 128,
            "sliding_window": 2048,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
            "block_size": 8,
            "dflash_config": {"target_layer_ids": [1], "mask_token_id": 0, "block_size": 8},
        },
    )
    with pytest.raises(ValueError, match="divisible by shard.world_size"):
        PooledDraftScratch.allocate(
            cfg_tp9, TensorParallelShard(0, 9), 8, torch.device("cpu"), buffers=SimpleNamespace(fork=lambda: None)
        )


def test_draft_weights_mxfp8_rejects_non_divisible_sharding_on_all_ranks(monkeypatch) -> None:
    from hyperflare_recipes.components import dflash2_weights as dw

    monkeypatch.setattr(dw, "inspect_indexed_checkpoint", lambda _snap: SimpleNamespace(tensors={}))
    monkeypatch.setattr(dw, "validate_metadata", lambda _manifest, _cfg: ())

    def _make_mxfp8_cfg(*, heads: int, kv_heads: int, hidden: int, intermediate: int) -> DFlash2Config:
        return DFlash2Config(
            text={
                "hidden_size": hidden,
                "intermediate_size": intermediate,
                "vocab_size": 154880,
                "num_hidden_layers": 1,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": 128,
                "sliding_window": 2048,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
                "block_size": 8,
                "dflash_config": {"target_layer_ids": [1], "mask_token_id": 0, "block_size": 8},
                "quantization_config": {"quant_method": "modelopt", "quant_algo": "MXFP8"},
            }
        )

    # TP9 non-divisible attention + hidden/intermediate must fail closed on BOTH rank 0 and rank 8.
    cfg_tp9 = _make_mxfp8_cfg(heads=96, kv_heads=12, hidden=6144, intermediate=12288)
    for rank in (0, 2, 8):
        with pytest.raises(ValueError, match="ModelOpt MXFP8"):
            dw.DraftWeights.load("unused", cfg_tp9, torch.device("cpu"), TensorParallelShard(rank, 9))

    # Divisible attention (24Q/6KV on TP3) but non-divisible hidden (4096) must fail closed on rank 0 too.
    cfg_tp3 = _make_mxfp8_cfg(heads=24, kv_heads=6, hidden=4096, intermediate=12288)
    for rank in (0, 1, 2):
        with pytest.raises(ValueError, match="ModelOpt MXFP8"):
            dw.DraftWeights.load("unused", cfg_tp3, torch.device("cpu"), TensorParallelShard(rank, 3))
