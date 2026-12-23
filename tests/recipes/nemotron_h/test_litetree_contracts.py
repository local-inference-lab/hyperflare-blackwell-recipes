# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for PRQ loaders, tree-masked attention, and LiteTree config/wiring."""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest
import torch


def _base_litetree_draft_dict():
    return {
        "architectures": ["LiLiCorrDraftModel"],
        "model_type": "qwen3",
        "block_size": 8,
        "hidden_size": 4096,
        "vocab_size": 131072,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "rope_scaling": None,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 5,
        "intermediate_size": 12288,
        "use_sliding_window": True,
        "sliding_window": 128,
        "layer_types": ["sliding_attention"] * 5,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "dflash_config": {
            "use_swa": True,
            "swa_window_size": 128,
            "causal": False,
            "projector_type": "lilicorr",
            "lilicorr_enabled": True,
            "lilicorr_candidate_topk": 8,
            "lilicorr_hidden_size": 1024,
            "lilicorr_num_layers": 2,
            "lilicorr_num_heads": 8,
            "lilicorr_mlp_ratio": 2.0,
            "lilicorr_factor_dim": 1024,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "target_layer_ids": [0, 2, 4],
            "mask_token_id": 1,
            "lilicorr_vector_eps": 1e-6,
            "lilicorr_logit_scale": 1.0,
            "litetree_enabled": True,
            "litetree_num_drafts": 7,
            "litetree_num_candidates": 20,
            "litetree_bigram_entries_per_token": 8,
            "litetree_nucleus_top_p": 0.95,
            "litetree_sampled_token_weight": 0.5,
        },
    }


def test_draft_config_validates_litetree_fields():
    from hyperflare_recipes.recipes.nemotron_h.draft_config import DraftConfig

    target = SimpleNamespace(hidden=4096, vocabulary=131072, layers=(0, 1, 2, 3, 4, 5))
    cfg = DraftConfig.from_dict(_base_litetree_draft_dict(), target)
    assert cfg.is_litetree is True
    assert cfg.litetree_num_drafts == 7
    assert cfg.litetree_num_candidates == 20
    assert cfg.litetree_bigram_entries_per_token == 8
    assert cfg.litetree_nucleus_top_p == 0.95
    assert cfg.litetree_sampled_token_weight == 0.5

    bad_drafts = _base_litetree_draft_dict()
    bad_drafts["dflash_config"]["litetree_num_drafts"] = 5
    with pytest.raises(ValueError, match="num_drafts"):
        DraftConfig.from_dict(bad_drafts, target)

    bad_cands = _base_litetree_draft_dict()
    bad_cands["dflash_config"]["litetree_num_candidates"] = 16
    with pytest.raises(ValueError, match="20 candidates"):
        DraftConfig.from_dict(bad_cands, target)

    bad_prob = _base_litetree_draft_dict()
    bad_prob["dflash_config"]["litetree_nucleus_top_p"] = 0.0
    with pytest.raises(ValueError, match="valid probabilities"):
        DraftConfig.from_dict(bad_prob, target)


def test_load_litetree_head_validates_presence_keys_and_dtype(tmp_path):
    from safetensors.torch import save_file
    from hyperflare_recipes.recipes.nemotron_h.draft_weights import _LITETREE_HEAD_KEYS, _load_litetree_head

    with pytest.raises(FileNotFoundError, match="tree_head/model.safetensors"):
        _load_litetree_head(tmp_path, torch.device("cpu"))

    head_dir = tmp_path / "tree_head"
    head_dir.mkdir()
    head_file = head_dir / "model.safetensors"

    # Missing parameters rejected.
    save_file({"Wh.weight": torch.zeros((4, 4), dtype=torch.float32)}, str(head_file))
    with pytest.raises(ValueError, match="missing parameters"):
        _load_litetree_head(tmp_path, torch.device("cpu"))

    # Wrong dtype rejected.
    tensors = {key: torch.zeros((2, 2), dtype=torch.float32) for key in _LITETREE_HEAD_KEYS}
    tensors["Wh.weight"] = torch.zeros((2, 2), dtype=torch.bfloat16)
    save_file(tensors, str(head_file))
    with pytest.raises(ValueError, match="must be float32"):
        _load_litetree_head(tmp_path, torch.device("cpu"))

    # Valid FP32 tree head loads cleanly.
    tensors["Wh.weight"] = torch.ones((2, 2), dtype=torch.float32)
    save_file(tensors, str(head_file))
    loaded = _load_litetree_head(tmp_path, torch.device("cpu"))
    assert set(loaded) == set(_LITETREE_HEAD_KEYS)
    assert all(t.dtype == torch.float32 for t in loaded.values())


def test_recipe_prepare_prefers_embedded_local_draft_directory(monkeypatch, tmp_path):
    from ignition import planning
    from hyperflare_recipes.recipes.nemotron_h import bootstrap
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE

    checkpoint = RECIPE.checkpoints[0]
    gpus = (planning.Gpu(0, "Blackwell", "GPU-0", 96 << 30, 90 << 30, (12, 0)),)
    plan = planning.fit(RECIPE, checkpoint, gpus, parameters=RECIPE.parameters, reserve_bytes=0)

    local_draft = tmp_path / "draft"
    local_draft.mkdir()
    (local_draft / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (local_draft / "model.safetensors").write_bytes(b"placeholder")

    captured = {}
    monkeypatch.setattr(
        bootstrap,
        "prepare",
        lambda snapshot, config, **kwargs: captured.setdefault("config", config),
    )

    config = RECIPE.prepare(tmp_path, plan, compile_forwards=True, kernel_cache=None, progress=None)
    assert config is captured["config"]
    assert config.draft_checkpoint == str(local_draft)
    assert config.draft_is_embedded is True
    assert config.draft_source is None


def test_prepare_rank_rejects_tp2_litetree(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.nemotron_h import bootstrap
    from hyperflare_recipes.recipes.nemotron_h.recipe import RECIPE

    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(bootstrap, "inspect_nemotron_checkpoint", lambda snap: SimpleNamespace(shards=(), shard_paths=()))
    monkeypatch.setattr(
        bootstrap.ModelWeights,
        "load",
        classmethod(lambda cls, *args, **kwargs: SimpleNamespace(
            draft=object(),
            config=SimpleNamespace(
                text={"max_position_embeddings": 262144, "head_dim": 128},
                draft=SimpleNamespace(is_litetree=True),
            ),
        )),
    )

    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    config = bootstrap.PreparationConfig(
        parameters=RECIPE.parameters,
        devices=(0, 1),
        draft_checkpoint=str(draft_dir),
        draft_is_embedded=True,
    )
    storage = SimpleNamespace(transient=lambda: contextlib.nullcontext())
    with pytest.raises(ValueError, match="single-GPU \\(world_size=1\\)"):
        bootstrap.prepare_rank(tmp_path, config, rank=0, group=object(), core_storage=storage)


def test_litetree_round_rejects_short_grammar_delivery_mask_words():
    from hyperflare_recipes.recipes.nemotron_h.litetree import PreparedLiteTreeRound

    gd = SimpleNamespace(mask_words=10)
    draft_cfg = SimpleNamespace(
        litetree_num_candidates=20,
        litetree_num_drafts=7,
        litetree_sampled_token_weight=0.5,
        litetree_nucleus_top_p=0.95,
    )
    owner = SimpleNamespace(
        weights=SimpleNamespace(config=SimpleNamespace(draft=draft_cfg, vocabulary=1024)),
        requests=SimpleNamespace(grammar_delivery=gd),
        completion=object(),
    )
    with pytest.raises(ValueError, match="mask_words"):
        PreparedLiteTreeRound(owner, batch=4, width=8, name="litetree.bad_mask")


def test_run_tree_short_conv_rejects_insufficient_state_columns():
    from hyperflare_recipes.recipes.nemotron_h.litetree import run_tree_short_conv

    x = torch.zeros((8, 16), dtype=torch.bfloat16)
    w = torch.zeros((16, 4), dtype=torch.bfloat16)
    b = torch.zeros((16,), dtype=torch.bfloat16)
    state = torch.zeros((2, 16, 8), dtype=torch.bfloat16)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    slots = torch.tensor([0], dtype=torch.int32)
    fresh = torch.tensor([0], dtype=torch.int32)
    parent = torch.full((8,), -1, dtype=torch.int32)
    with pytest.raises(ValueError, match="columns >= max_width \\+ 2"):
        run_tree_short_conv(x, w, b, state, cu, slots, fresh, parent, max_width=8)


def test_paged_attention_rejects_non_decode_tree_mask_and_forwards_bound_call(monkeypatch):
    from hyperflare_recipes.components import paged_attention as pa

    monkeypatch.setattr(pa.paged_decode, "supports", lambda **kw: False)
    q = torch.zeros((4, 8, 128), dtype=torch.bfloat16)
    k = torch.zeros((2, 128, 2, 128), dtype=torch.bfloat16)
    v = torch.zeros((2, 128, 2, 128), dtype=torch.bfloat16)
    pages = torch.zeros((1, 2), dtype=torch.int32)
    lengths = torch.tensor([4], dtype=torch.int32)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    out = torch.zeros_like(q)
    tm = torch.tensor([1, 3, 7, 15], dtype=torch.int32)

    with pytest.raises(ValueError, match="tree-masked paged attention"):
        pa.PreparedPagedAttention(
            q, k, v, pages, lengths, cu, out,
            mode="verify", width=4, session=None, workspace=None, name="pa.reject",
            tree_mask=tm,
        )

    seen = []
    monkeypatch.setattr(pa, "_attend", lambda *args: seen.append(("std", args[-1])))
    monkeypatch.setattr(pa, "_attend_nvfp4", lambda *args: seen.append(("nvfp4", args[-1])))

    stub = object.__new__(pa.PreparedPagedAttention)
    stub.tma = None
    stub.nvfp4 = False
    stub.compact_decode = None
    stub.selected_blocks = None
    stub.plan = SimpleNamespace(handle=1)
    stub.decode = True
    stub.window = -1
    stub.schedule_storage = None
    stub.schedule_slot = -1
    stub.scratch = []
    stub.arguments = dict(
        q=q, k_cache=k, v_cache=v, page_table=pages, cache_seqlens=lengths, cu_seqlens_q=cu,
        attention_sink_bias=None, output=out, k_descale=None, v_descale=None,
        relative_attention_bias=None, tree_mask=tm,
    )
    stub()

    stub.nvfp4 = True
    stub.arguments["k_scales"] = k
    stub.arguments["v_scales"] = v
    stub()

    assert seen == [("std", tm), ("nvfp4", tm)]


def test_prq_dense_and_expert_loader_validation(monkeypatch):
    from b12x.gemm import blockscaled
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.nemotron_h.weights import NemotronWeightLoader

    loader = object.__new__(DirectWeightLoader)
    loader.device = torch.device("cpu")
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader._sources = {
        "a.weight": torch.zeros((8, 64), dtype=torch.uint8),
        "a.weight_scale": torch.ones((8, 4), dtype=torch.float8_e4m3fn),
        "a.weight_scale_2": torch.tensor([1.5], dtype=torch.float32),
        "b.weight": torch.zeros((8, 64), dtype=torch.uint8),
        "b.weight_scale": torch.ones((8, 4), dtype=torch.float8_e4m3fn),
        "b.weight_scale_2": torch.tensor([2.0], dtype=torch.float32),
    }

    with pytest.raises(ValueError, match="unsupported dense PRQ recipe"):
        loader._load_prq_group(("a",), fmt="prq1_g128", row_ranges=(None,))
    with pytest.raises(ValueError, match="identical weight_scale_2"):
        loader._load_prq_group(("a", "b"), fmt="prq2_g64", row_ranges=(None, None))

    packed_calls = []
    monkeypatch.setattr(
        blockscaled,
        "pack_weight",
        lambda seeds, scales, **kw: packed_calls.append((seeds.shape, seeds.dtype, scales.shape, kw)) or "packed",
    )
    persistent_calls = []
    monkeypatch.setattr(
        "hyperflare_recipes.components.weights.persistent_empty",
        lambda shape, dtype, device: persistent_calls.append((shape, dtype)) or torch.empty(shape, dtype=dtype, device=device),
    )

    result = loader._load_prq_group(("a",), fmt="prq2_g64", row_ranges=(None,), temporary=False)
    assert result == "packed"
    seeds_shape, seeds_dtype, scales_shape, kw = packed_calls[0]
    assert seeds_shape == (8, 32) and seeds_dtype == torch.uint16
    assert scales_shape == (8, 8)
    assert kw["recipe"] == "nrv2" and kw["group_size"] == 32
    assert torch.allclose(kw["global_scale"], torch.tensor([1.5]))
    assert persistent_calls == [((1,), torch.float32)]

    nloader = object.__new__(NemotronWeightLoader)
    nloader.quantization = {"m.experts": {"quant_algo": "PRQ1", "group_size": 32}}
    with pytest.raises(ValueError, match="unsupported PRQ1 expert quantization"):
        nloader._resolve_nrv_expert_spec("m", ("e0", "e1"))
    nloader.quantization = {"m.experts": {"quant_algo": "PRQ1", "group_size": 128}}
    assert nloader._resolve_nrv_expert_spec("m", ("e0", "e1")) == ("prq1", 128)

    nloader.device = torch.device("cpu")
    nloader._sources = {
        "e0.up_proj.weight_scale_2": torch.tensor([1.0], dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="partial PRQ weight_scale_2"):
        nloader._load_prq_experts(("e0", "e1"), fmt="prq2", group_size=128, hidden_size=128, intermediate_size=128)

    nloader._sources = {
        "e0.up_proj.input_scale": torch.tensor([1.0], dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="partial PRQ2 input_scale"):
        nloader._load_prq_experts(("e0", "e1"), fmt="prq2", group_size=128, hidden_size=128, intermediate_size=128)


def test_draft_weights_cross_layer_mixed_qkv_preserves_all_context_kv(monkeypatch):
    from hyperflare_recipes.recipes.nemotron_h import draft_weights as dw

    recorded_mixed_ctx = []

    class _FakeLoader:
        def __init__(self, *args, **kwargs):
            self.quantization = {"layers.1.self_attn.q_proj": {"quant_algo": "PRQ2", "group_size": 128}}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def linear_format(self, prefix):
            return "prq2_g128" if prefix in self.quantization else "bfloat16"

        def _prq_weight_scale_2(self, prefix):
            return None

        def projection(self, prefix, *, rows=None, columns=None, temporary=False):
            return torch.zeros((4, 4), dtype=torch.bfloat16)

        def tensor(self, name, **kwargs):
            return torch.zeros((4,), dtype=torch.bfloat16)

        def load_linear_group(self, prefixes, *, row_ranges=None, temporary=False):
            return torch.zeros((16, 4), dtype=torch.bfloat16)

        def load_mixed_linear_group(self, prefixes, *, row_ranges=None):
            if len(prefixes) == 4:
                recorded_mixed_ctx.append(tuple(prefixes))
            return ("mixed", tuple(prefixes))

        def lattice(self, config):
            return None

    monkeypatch.setattr(dw, "inspect_indexed_checkpoint", lambda snap: object())
    monkeypatch.setattr(dw, "DraftWeightLoader", _FakeLoader)
    monkeypatch.setattr(dw, "_load_litetree_head", lambda snap, dev: {})

    config = SimpleNamespace(
        text={"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 2, "intermediate_size": 16, "vocab_size": 16},
        layers=2,
        has_own_lm_head=False,
        has_sink_bias=False,
        is_litetree=True,
        validate_shard=lambda s: None,
        local_attention_heads=lambda s: 4,
    )
    loaded = dw.DraftWeights.load(".", config, torch.device("cpu"))
    assert recorded_mixed_ctx == [(
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.1.self_attn.k_proj",
        "layers.1.self_attn.v_proj",
    )]
    assert loaded.context_kv == ("mixed", recorded_mixed_ctx[0])


def test_gumbel_argmax_packed_part_sm120_ptx_emits_evict_first():
    import os
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from hyperflare_recipes.recipes.nemotron_h import litetree as lt

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    vocab = 131072
    block = lt._SCORE_BLOCK
    blocks = triton.cdiv(vocab, block)
    signature = {
        "FilteredProbs": "*fp32",
        "PackedReq": "*i32",
        "PackedDepth": "*i32",
        "Seed": "*i64",
        "BaseOffset": "*i64",
        "Parameters": "*fp32",
        "Slots": "*i32",
        "PartVal": "*fp32",
        "PartId": "*i32",
    }
    constexprs = {
        "CAPACITY": 64,
        "V": vocab,
        "BLOCK": block,
        "BLOCKS": blocks,
    }
    compiled = triton_compile(
        ASTSource(
            fn=lt._gumbel_argmax_packed_part_kernel,
            signature=signature,
            constexprs=constexprs,
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 8},
    )
    ptx = compiled.asm["ptx"]
    assert any(
        "evict_first" in line and "ld.global" in line for line in ptx.splitlines()
    )
