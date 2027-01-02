# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gemma 4 packed global KV admission, physical page cost, dataflow, and partial-page preservation."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch
from b12x.attention import paged_decode, paged_kv_write, paged_nvfp4
from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.declaration import RankCosts
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.contract import CodecEncoding

from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import KvCacheDtypeParameters
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.gemma4 import bootstrap as gemma4_bootstrap
from hyperflare_recipes.recipes.gemma4.attention import PreparedAttention, rms_norm, rms_norm_no_scale
from hyperflare_recipes.recipes.gemma4.bootstrap import PreparationConfig, prepare_rank, validate_nvfp4_readers
from hyperflare_recipes.recipes.gemma4.config import ModelConfig, PAGE_TOKENS
from hyperflare_recipes.recipes.gemma4.contract import checkpoint_encoding, prepare
from hyperflare_recipes.recipes.gemma4.pool import ContinuationPool, page_bytes
from hyperflare_recipes.recipes.gemma4.recipe import RECIPE
from tests.recipes.test_gemma4 import (
    _dense_31b_raw,
    _e2b_raw,
    _e4b_raw,
    _gemma4_12b_raw,
    _moe_26b_raw,
    _rope_params,
)


def _assistant_31b_raw():
    return {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 5376,
        "use_ordered_embeddings": False,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "attention_k_eq_v": True,
            "head_dim": 256,
            "global_head_dim": 512,
            "hidden_size": 768,
            "intermediate_size": 3072,
            "vocab_size": 262144,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "num_global_key_value_heads": 4,
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 0,
            "enable_moe_block": False,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": _rope_params(),
        },
    }


_MODELS = {
    "gemma-4-e2b": _e2b_raw,
    "gemma-4-e4b": _e4b_raw,
    "gemma-4-12b": _gemma4_12b_raw,
    "gemma-4-26b-a4b": _moe_26b_raw,
    "gemma-4-31b": _dense_31b_raw,
}


def _plan(alias, world, *flags, capability=(12, 0)):
    model = resolve(alias)
    args = parse_args(["export", alias, "--gpus", ",".join(map(str, range(world))), *flags], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    gpus = tuple(planning.Gpu(i, "GPU", f"UUID-{i}", 96 << 30, 96 << 30, capability) for i in range(world))
    return planning.plan(RECIPE, model.checkpoint, gpus, selected=tuple(range(world)), parameters=params)


@pytest.mark.parametrize("alias", [c.alias for c in RECIPE.checkpoints])
@pytest.mark.parametrize("world", [1, 2, 4])
def test_packed_page_and_continuation_costs(alias, world):
    raw = _MODELS[alias.removesuffix("-nvfp4")]()
    config = ModelConfig.from_dict(raw)
    packed = replace(config, kv_cache_dtype="nvfp4")
    shard = TensorParallelShard(world - 1, world)
    pool = ContinuationPool.for_model(packed, 3, 2, "meta", shard=shard)
    fp8_pool = ContinuationPool.for_model(config, 3, 2, "meta", shard=shard)
    values = sum(2 * PAGE_TOKENS * config.local_kv_heads(i, shard) * config.layer_head_dim(i)
                 for i in range(config.first_kv_shared_layer) if not config.is_sliding(i))
    data = sum(t[0].nbytes for name, t in pool.pages.items() if name.endswith((".key", ".value")))
    scales = sum(t[0].nbytes for name, t in pool.pages.items() if name.endswith("_scales"))
    assert data == values // 2 and scales == values // 16
    assert page_bytes(packed, shard) == data + scales
    # The saved partial page shrinks with the packed planes; FP8 circular sliding rings keep their size.
    assert fp8_pool.layout.row_bytes - pool.layout.row_bytes == values * 7 // 16
    for spec in (None, RECIPE.speculation):
        fp8 = RECIPE.costs(world, spec, resolve(alias).checkpoint)
        assert fp8.page_bytes == values
        params = replace(
            RECIPE.parameters,
            speculation=spec,
            kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="nvfp4"),
        )
        costs = params.adjust_rank_costs(fp8, ParameterContext(world_size=world, root=params))
        assert costs.page_bytes == data + scales
        assert costs.state_row_bytes == pool.layout.row_bytes
        assert costs.state_row_bytes - costs.page_bytes == fp8.state_row_bytes - fp8.page_bytes


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
@pytest.mark.parametrize("flags", [(), ("--no-mtp",)])
def test_export_plan_and_reproduction(capability, flags):
    alias = "gemma-4-31b-nvfp4"
    plain = _plan(alias, 2, *flags, capability=capability)
    plan = _plan(alias, 2, *flags, "--kv-cache-dtype", "nvfp4", capability=capability)
    assert plain.parameters.kv_cache_dtype.dtype == "fp8"
    assert "--kv-cache-dtype" not in plain.parameters.reproduction_args(plain.parameter_context)
    assert plan.costs.page_bytes * 16 == plain.costs.page_bytes * 9
    assert plan.pages == (plan.supply_bytes - plan.fixed_bytes) // plan.costs.page_bytes
    assert plan.pages > plain.pages
    ctx = plan.parameter_context
    assert plan.parameters.to_dict(ctx)["kv_cache_dtype"] == "nvfp4"
    assert {k: v for k, _, v in plan.parameters.manifest_parameters(ctx)}["kv_cache_dtype"] == "nvfp4"
    repro = plan.parameters.reproduction_args(ctx)
    assert repro[repro.index("--kv-cache-dtype") + 1] == "nvfp4"


def test_unsupported_precision_and_architecture(capsys):
    with pytest.raises(UsageError, match="SM120 or SM121"):
        _plan("gemma-4-e2b", 1, "--kv-cache-dtype", "nvfp4", capability=(10, 3))
    with pytest.raises(SystemExit) as error:
        _plan("gemma-4-e2b", 1, "--kv-cache-dtype", "int4")
    assert error.value.code == 2 and "--kv-cache-dtype" in capsys.readouterr().err
    with pytest.raises(ValueError, match="unsupported kv_cache_dtype"):
        PreparationConfig(
            parameters=replace(
                RECIPE.parameters,
                kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="int4"),
            )
        )
    unaligned = KvCacheDtypeParameters(dtype="nvfp4", all_pages=True)
    with pytest.raises(UsageError, match="16-aligned"):
        unaligned.adjust_rank_costs(RankCosts(1024, 100, 1024), ParameterContext(world_size=1))


def test_full_page_and_saved_tail_share_four_opaque_planes():
    config = replace(ModelConfig.from_dict(_e4b_raw()), kv_cache_dtype="nvfp4")
    pool = ContinuationPool.for_model(config, 2, 3, "cpu")
    assert pool.kv_cache_dtype == "nvfp4"
    assert checkpoint_encoding("cache.layer0.key", torch.uint8, (PAGE_TOKENS * 512,), kv_dtype="fp8") == CodecEncoding.FP8_PAGE_512
    assert checkpoint_encoding("cache.layer0.key", torch.uint8, (PAGE_TOKENS * 512,), kv_dtype="nvfp4") == CodecEncoding.BYTES
    assert checkpoint_encoding("cache.layer0.key_scales", torch.uint8, (PAGE_TOKENS * 64,), kv_dtype="nvfp4") == CodecEncoding.BYTES
    buffers = {}
    cache = prepare({}, buffers, pool, vocabulary=config.vocabulary, mtp=True)["cache"]
    fields = cache["codec_layout"]["fields"]
    pages = {f["buffer"]: f for f in fields if f["buffer"].startswith("cache.")}
    tails = {f["offset"]: f for f in fields if f["buffer"] == "state_pool"}
    global_layers = [i for i in range(config.first_kv_shared_layer) if not config.is_sliding(i)]
    assert len(pages) == 4 * len(global_layers)
    for name, tensor in pool.partial_pages():
        region = pool.layout.region(name)
        page, tail = pages[f"cache.{name}"], tails[region.offset]
        assert page["encoding"] == tail["encoding"] == CodecEncoding.BYTES
        assert page["length"] == tail["length"] == tensor[0].nbytes == region.nbytes
        assert buffers[f"cache.{name}"] is tensor
    for layer in (35, 41):
        donor = config.kv_source_layer(layer)
        views = pool.attention(layer, config)
        dim = config.layer_head_dim(layer)
        assert len({t.data_ptr() for t in views}) == 4
        for t, other, divisor in zip(views, pool.attention(donor, config), (2, 16, 2, 16), strict=True):
            assert t.data_ptr() == other.data_ptr()
            assert t.shape == (3, 128, 2, dim // divisor)
            assert t.dtype == torch.uint8
            paged_kv_write.check_layout("cache", t, device=t.device, rank=4, align=16 if divisor == 2 else 8)

    # Explicit kv_dtype="nvfp4" on a default config keeps layout, page_specs, and pool.kv_cache_dtype consistent.
    default_cfg = ModelConfig.from_dict(_e4b_raw())
    explicit_pool = ContinuationPool.for_model(default_cfg, 2, 2, "cpu", kv_dtype="nvfp4")
    assert explicit_pool.kv_cache_dtype == "nvfp4"
    assert explicit_pool.has_packed_kv(default_cfg.full_donor_layer, default_cfg)
    with pytest.raises(ValueError, match="unsupported kv_cache_dtype"):
        ContinuationPool.for_model(default_cfg, 2, 2, "cpu", kv_dtype="NVFP4")


@pytest.mark.parametrize("tokens,widths", [(4096, ()), (0, (1,)), (0, (8,))])
def test_reader_admission_matches_full_width_not_split_value_support(tokens, widths):
    model = ModelConfig.from_dict(_e2b_raw())
    shard = TensorParallelShard(0, 1)
    geometry = dict(num_q_heads=8, num_kv_heads=1, head_dim_qk=512, head_dim_vo=512,
                    page_size=128, window_left=-1, causal=True)
    if tokens:
        supported = paged_nvfp4.supports(kv_format="nvfp4_4o6k", max_q_per_req=tokens, **geometry)
    else:
        supported = paged_decode.supports(kv_dtype="nvfp4_4o6k", max_q_per_req=widths[0], **geometry)
    if supported:
        validate_nvfp4_readers(model, shard, prefill_tokens=tokens, widths=widths)
    else:
        mode = "prefill/extend" if tokens else "decode/verify"
        with pytest.raises(ValueError, match=rf"{mode} reads for D=512"):
            validate_nvfp4_readers(model, shard, prefill_tokens=tokens, widths=widths)


@pytest.mark.parametrize("mode,width", [("prefill", 128), ("extend", 4), ("decode", 1), ("verify", 8)])
def test_packed_views_reach_the_mode_specific_reader_guard(mode, width):
    config = replace(ModelConfig.from_dict(_e4b_raw()), kv_cache_dtype="nvfp4")
    pool = ContinuationPool.for_model(config, 2, 2, "cpu")
    key, k_scales, value, v_scales = pool.attention(config.full_donor_layer, config)
    # Three query heads cannot form integral groups over two KV heads, even on wide-reader builds.
    q = torch.empty((width, 3, 512), dtype=torch.bfloat16)
    pages = torch.tensor([[0, 1]], dtype=torch.int32)
    lengths = torch.tensor([128 + width], dtype=torch.int32)
    cu = torch.tensor([0, width], dtype=torch.int32)
    reader = "paged_nvfp4" if mode in ("prefill", "extend") else "paged_decode"
    with pytest.raises(ValueError, match=f"supported {reader} geometry"):
        PreparedPagedAttention(
            q, key, value, pages, lengths, cu, torch.empty_like(q),
            mode=mode, width=width if mode == "verify" else 1, nvfp4_softmax_scale=1.0,
            k_scales=k_scales, v_scales=v_scales,
            name="global", session=None, workspace=None,
        )
    with pytest.raises(ValueError, match="nvfp4_softmax_scale requires NVFP4"):
        PreparedPagedAttention(q, key, value, pages, lengths, cu, torch.empty_like(q), mode=mode,
                               nvfp4_softmax_scale=1.0, name="global", session=None, workspace=None)


def test_nvfp4_softmax_scale_rejects_non_positive_non_finite_or_non_float():
    config = replace(ModelConfig.from_dict(_e4b_raw()), kv_cache_dtype="nvfp4")
    pool = ContinuationPool.for_model(config, 2, 2, "cpu")
    key, k_scales, value, v_scales = pool.attention(config.full_donor_layer, config)
    q = torch.empty((1, 8, 512), dtype=torch.bfloat16)
    pages = torch.tensor([[0, 1]], dtype=torch.int32)
    lengths = torch.tensor([129], dtype=torch.int32)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    for bad in (0.0, -1.0, float("nan"), float("inf"), 1, True):
        with pytest.raises(ValueError, match="positive finite float"):
            PreparedPagedAttention(
                q, key, value, pages, lengths, cu, torch.empty_like(q),
                mode="decode", width=1, nvfp4_softmax_scale=bad,
                k_scales=k_scales, v_scales=v_scales,
                name="global", session=None, workspace=None,
            )


def test_missing_global_reader_stops_before_loading_weights(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(_e2b_raw()))
    events = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: events.append(("set_device", device.index)))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    monkeypatch.setattr(paged_nvfp4, "supports", lambda **kwargs: False)
    monkeypatch.setattr(
        gemma4_bootstrap.ModelWeights,
        "load",
        staticmethod(lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ModelWeights.load must not run"))),
    )
    config = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            speculation=None,
            kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="nvfp4"),
        )
    )
    with pytest.raises(ValueError, match="prefill/extend reads for D=512"):
        prepare_rank(tmp_path, config)
    assert events == [("set_device", 0)]


def test_non_sm120_sm121_rejected_after_set_device_and_before_reader_validation(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(_e2b_raw()))
    events = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: events.append(("set_device", device.index)))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device: (events.append(("capability", device.index)), (10, 3))[1],
    )
    monkeypatch.setattr(
        gemma4_bootstrap,
        "validate_nvfp4_readers",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("validate_nvfp4_readers must not run on SM103")),
    )
    config = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            speculation=None,
            kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="nvfp4"),
        )
    )
    with pytest.raises(ValueError, match="requires SM120 or SM121 GPUs"):
        prepare_rank(tmp_path, config)
    assert events == [("set_device", 0), ("capability", 0)]


def test_missing_draft_reader_stops_before_loading_weights(tmp_path, monkeypatch):
    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    target_dir.mkdir()
    draft_dir.mkdir()
    raw_target = _dense_31b_raw()
    (target_dir / "config.json").write_text(json.dumps(raw_target))
    (draft_dir / "config.json").write_text(json.dumps(_assistant_31b_raw()))

    calls = []

    def fake_validate(model, shard, *, prefill_tokens, widths):
        calls.append((type(model).__name__, prefill_tokens, widths))
        if type(model).__name__ == "DraftConfig":
            raise ValueError("draft NVFP4 reader unsupported")

    def fail_weight_load(*args, **kwargs):
        raise AssertionError("ModelWeights.load must not run after draft reader rejection")

    monkeypatch.setattr(torch.cuda, "set_device", lambda device: calls.append(("set_device", device.index)))
    monkeypatch.setattr(gemma4_bootstrap, "validate_nvfp4_readers", fake_validate)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    monkeypatch.setattr(gemma4_bootstrap.ModelWeights, "load", staticmethod(fail_weight_load))
    monkeypatch.setattr(
        "hyperflare_recipes.components.draft_snapshot.resolve_draft_snapshot",
        lambda *args, **kwargs: draft_dir,
    )

    config = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="nvfp4"),
        ),
        draft_checkpoint=str(draft_dir),
        draft_source=("example/draft", "main"),
    )
    with pytest.raises(ValueError, match="draft NVFP4 reader unsupported"):
        prepare_rank(target_dir, config)
    assert calls == [
        ("set_device", 0),
        ("ModelConfig", config.prefill_chunk_size, config.speculative_widths),
        ("DraftConfig", 0, (1,)),
    ]


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("k_eq_v", [False, True])
def test_nvfp4_attention_forward_dataflow(shared, k_eq_v):
    attention = PreparedAttention.__new__(PreparedAttention)
    attention.nvfp4 = True
    attention.heads, attention.kv_heads, attention.dim = 2, 1, 4
    attention.shared_kv, attention.is_sliding = shared, False
    attention.eps = 1e-6
    attention.q_norm = torch.ones(4)
    attention.k_norm = torch.full((4,), 2.0)
    attention.q_proj = lambda source: source.clone()
    attention.k_proj = lambda source: source[:, :4].clone()
    attention.v_proj = None if k_eq_v else (lambda source: (source[:, :4] * 3.0).clone())
    attention.o_proj = lambda source: source
    attention.reduce = lambda source: source
    written, attended_calls = [], []

    def writer(key, value, slots):
        written.append((key.clone(), value.clone(), slots.clone()))

    def attend(query, *, page_table, cache_seqlens, cu_seqlens_q):
        attended_calls.append((query.clone(), page_table, cache_seqlens, cu_seqlens_q))
        return query

    attention.writer = writer
    attention.attention = attend
    metadata = SimpleNamespace(page_table=torch.tensor([[3, 4]]), query_start_loc=torch.tensor([0, 2]))
    bindings = SimpleNamespace(slots=torch.tensor([384, 385]), lengths=torch.tensor([2]))
    source = torch.arange(1, 17, dtype=torch.bfloat16).reshape(2, 8)
    output = attention(source, torch.ones(2, 4), torch.zeros(2, 4), metadata=metadata, cache_metadata=bindings)

    expected_q = rms_norm(source.view(2, 2, 4), attention.q_norm, attention.eps)
    assert torch.equal(output, expected_q.flatten(1))
    assert len(attended_calls) == 1
    assert attended_calls[0][1] is metadata.page_table
    assert attended_calls[0][2] is bindings.lengths
    assert attended_calls[0][3] is metadata.query_start_loc
    if shared:
        assert written == []
    else:
        assert len(written) == 1
        k_written, v_written, slots_written = written[0]
        assert torch.equal(slots_written, bindings.slots)
        expected_k = rms_norm(source[:, :4].view(2, 1, 4), attention.k_norm, attention.eps)
        expected_v_src = source[:, :4] if k_eq_v else source[:, :4] * 3.0
        expected_v = rms_norm_no_scale(expected_v_src.view(2, 1, 4), attention.eps)
        assert torch.equal(k_written, expected_k)
        assert torch.equal(v_written, expected_v)
