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

        def tensors(self, requests):
            out = []
            for name, _extent, _temporary in requests:
                if name.endswith(".weight") and any(
                    tag in name for tag in ("fc", "lm_head", "down_proj", "o_proj", "gate_proj", "up_proj", "kernel_projection")
                ):
                    out.append(torch.zeros((4, 4), dtype=torch.bfloat16))
                else:
                    out.append(torch.zeros((4,), dtype=torch.bfloat16))
            return tuple(out)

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


def test_draft_weights_batches_top_layer_and_lattice_flushes_with_parity_cpu(monkeypatch):
    """Verify DraftWeights.load + DraftWeightLoader.lattice batch unquantized BF16 flushes bit-exactly."""
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.nemotron_h import draft_weights as dw

    num_layers = 5
    lat_layers = 4
    n_heads, kv_heads, head_dim = 4, 2, 4
    hidden, inter, vocab = 8, 32, 16
    lat_h = 8
    shard = TensorParallelShard(1, 2)

    gen = torch.Generator().manual_seed(2604)

    def bf16(shape):
        return (torch.randn(shape, generator=gen) * 0.25).to(torch.bfloat16)

    sources: dict[str, torch.Tensor] = {
        "fc.weight": bf16((hidden, hidden * 2)),
        "hidden_norm.weight": bf16((hidden,)),
        "norm.weight": bf16((hidden,)),
        "lm_head.weight": bf16((vocab, hidden)),
    }
    for i in range(num_layers):
        p = f"layers.{i}."
        sources[p + "self_attn.q_proj.weight"] = bf16((n_heads * head_dim, hidden))
        sources[p + "self_attn.k_proj.weight"] = bf16((kv_heads * head_dim, hidden))
        sources[p + "self_attn.v_proj.weight"] = bf16((kv_heads * head_dim, hidden))
        sources[p + "self_attn.o_proj.weight"] = bf16((hidden, n_heads * head_dim))
        sources[p + "self_attn.q_norm.weight"] = bf16((head_dim,))
        sources[p + "self_attn.k_norm.weight"] = bf16((head_dim,))
        sources[p + "self_attn.attention_sink_bias"] = bf16((n_heads,))
        sources[p + "input_layernorm.weight"] = bf16((hidden,))
        sources[p + "post_attention_layernorm.weight"] = bf16((hidden,))
        sources[p + "mlp.gate_proj.weight"] = bf16((inter, hidden))
        sources[p + "mlp.up_proj.weight"] = bf16((inter, hidden))
        sources[p + "mlp.down_proj.weight"] = bf16((hidden, inter))
        for kind in ("attention_conv", "mlp_conv"):
            sources[p + kind + ".base_kernel"] = bf16((hidden, 4))
            sources[p + kind + ".kernel_projection.weight"] = bf16((hidden, hidden))

    lp = "lilicorr."
    for name in ("slot_embedding", "rank_embedding", "relative_slot_bias", "same_slot_bias"):
        sources[lp + name] = bf16((4, lat_h))
    for name in ("token_proj", "pass_hidden_proj", "context_proj", "anchor_out_head"):
        sources[lp + name + ".weight"] = bf16((lat_h, lat_h))
        sources[lp + name + ".bias"] = bf16((lat_h,))
    sources[lp + "feature_norm.weight"] = bf16((lat_h,))
    sources[lp + "feature_norm.bias"] = bf16((lat_h,))
    sources[lp + "output_norm.weight"] = bf16((lat_h,))
    sources[lp + "anchor_norm.weight"] = bf16((lat_h,))
    for name in ("up_proj", "down_proj"):
        sources[lp + "feature_mlp." + name + ".weight"] = bf16((lat_h, lat_h))
        sources[lp + "feature_mlp." + name + ".bias"] = bf16((lat_h,))
    sources[lp + "factor_input_proj.weight"] = bf16((lat_h, 3 * lat_h))
    sources[lp + "factor_input_proj.bias"] = bf16((lat_h,))
    for name in ("out_head", "in_head"):
        sources[lp + name + ".weight"] = bf16((lat_h, lat_h))
        sources[lp + name + ".bias"] = bf16((lat_h,))
    for i in range(lat_layers):
        p = f"{lp}layers.{i}."
        sources[p + "attn_norm.weight"] = bf16((lat_h,))
        sources[p + "attn.in_proj_weight"] = bf16((3 * lat_h, lat_h))
        sources[p + "attn.in_proj_bias"] = bf16((3 * lat_h,))
        sources[p + "attn.out_proj.weight"] = bf16((lat_h, lat_h))
        sources[p + "attn.out_proj.bias"] = bf16((lat_h,))
        sources[p + "mlp_norm.weight"] = bf16((lat_h,))
        for name in ("up_proj", "down_proj"):
            sources[p + "mlp." + name + ".weight"] = bf16((lat_h, lat_h))
            sources[p + "mlp." + name + ".bias"] = bf16((lat_h,))

    flush_batches: list[int] = []
    group_calls: list[tuple[str, ...]] = []
    queued_temp_flags: dict[str, bool] = {}

    class _RecordingSession:
        def __init__(self):
            self.pending = 0

        def flush(self):
            flush_batches.append(self.pending)
            self.pending = 0

    class _RecordingDraftLoader(dw.DraftWeightLoader):
        def __init__(self, manifest, device, **kwargs):
            self.manifest = manifest
            self.device = device
            self._sources = sources
            self._session = _RecordingSession()
            self._open = True

        @property
        def quantization(self):
            return {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._open = False
            return False

        def _require_open(self):
            assert self._open

        def load_tensor(self, name, **kwargs):
            raise AssertionError(f"unexpected serial load_tensor({name!r})")

        def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            t = self._sources[name]
            if extent is not None:
                t = t[extent]
            queued_temp_flags[name] = temporary
            self._session.pending += 1
            return t.clone()

        def linear_format(self, prefix):
            return "bfloat16"

        def load_linear_group(self, prefixes, *, row_ranges=None, temporary=False):
            group_calls.append(tuple(prefixes))
            parts = []
            for pfx, rr in zip(prefixes, row_ranges, strict=True):
                parts.append(self._sources[pfx + ".weight"][slice(*rr)].clone())
            flush_batches.append(len(prefixes))
            return torch.cat(parts, dim=0)

    monkeypatch.setattr(dw, "inspect_indexed_checkpoint", lambda snap: object())
    monkeypatch.setattr(dw, "DraftWeightLoader", _RecordingDraftLoader)
    monkeypatch.setattr(dw, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(dw, "persistent_cat", lambda ts, dim=0: torch.cat(tuple(ts), dim=dim))

    config = SimpleNamespace(
        text={
            "num_attention_heads": n_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": inter,
            "vocab_size": vocab,
            "dflash_config": {
                "lilicorr_hidden_size": lat_h,
                "lilicorr_num_layers": lat_layers,
            },
        },
        layers=num_layers,
        has_own_lm_head=True,
        has_sink_bias=True,
        is_litetree=False,
        validate_shard=lambda s: None,
        local_attention_heads=lambda s: n_heads // s.world_size,
    )

    loaded = dw.DraftWeights.load(".", config, torch.device("cpu"), shard=shard)

    # 1 top flush (4 tensors) + 5 layers * (qkv group + 11-tensor layer flush + gate_up group) + 1 lattice flush (66 tensors) = 17 flushes.
    assert flush_batches == [4] + [3, 11, 2] * num_layers + [66]
    assert len(group_calls) == 2 * num_layers

    # Temporary flags match retained vs ephemeral ownership.
    assert queued_temp_flags["layers.0.self_attn.attention_sink_bias"] is True
    assert queued_temp_flags["lilicorr.factor_input_proj.weight"] is True
    assert queued_temp_flags["lilicorr.out_head.weight"] is True
    assert queued_temp_flags["lilicorr.in_head.bias"] is True
    assert queued_temp_flags["hidden_norm.weight"] is False
    assert queued_temp_flags["fc.weight"] is False
    assert queued_temp_flags["lm_head.weight"] is False

    # Field-complete bit-exact parity.
    q_range = shard.partition(n_heads * head_dim, alignment=head_dim)
    kv_slice = shard.replicated_partition(kv_heads)
    kv_range = (kv_slice[0] * head_dim, kv_slice[1] * head_dim)
    mlp_range = shard.partition(inter, alignment=16)
    sink_slice = slice(*shard.partition(n_heads))
    head_slice = slice(*shard.partition(vocab))

    assert torch.equal(loaded.projection, sources["fc.weight"])
    assert torch.equal(loaded.hidden_norm, sources["hidden_norm.weight"])
    assert torch.equal(loaded.norm, sources["norm.weight"])
    assert torch.equal(loaded.head, sources["lm_head.weight"][head_slice])
    assert loaded.tree_head is None

    exp_ctx = []
    for i, layer in enumerate(loaded.layers):
        p = f"layers.{i}."
        exp_qkv = torch.cat(
            (
                sources[p + "self_attn.q_proj.weight"][slice(*q_range)],
                sources[p + "self_attn.k_proj.weight"][slice(*kv_range)],
                sources[p + "self_attn.v_proj.weight"][slice(*kv_range)],
            ),
            dim=0,
        )
        exp_ctx.append(exp_qkv[(n_heads // 2) * head_dim :])
        assert torch.equal(layer["qkv"], exp_qkv)
        assert torch.equal(layer["output"], sources[p + "self_attn.o_proj.weight"][:, slice(*q_range)])
        assert torch.equal(layer["q_norm"], sources[p + "self_attn.q_norm.weight"])
        assert torch.equal(layer["k_norm"], sources[p + "self_attn.k_norm.weight"])
        assert layer["sink"].dtype == torch.float32
        assert torch.equal(layer["sink"], sources[p + "self_attn.attention_sink_bias"][sink_slice].float())
        assert torch.equal(layer["input_norm"], sources[p + "input_layernorm.weight"])
        assert torch.equal(layer["post_norm"], sources[p + "post_attention_layernorm.weight"])
        exp_gu = torch.cat(
            (
                sources[p + "mlp.gate_proj.weight"][slice(*mlp_range)],
                sources[p + "mlp.up_proj.weight"][slice(*mlp_range)],
            ),
            dim=0,
        )
        assert torch.equal(layer["mlp"].gate_up, exp_gu)
        assert torch.equal(layer["mlp"].down, sources[p + "mlp.down_proj.weight"][:, slice(*mlp_range)])
        for kind in ("attention_conv", "mlp_conv"):
            assert torch.equal(layer[kind]["base"], sources[p + kind + ".base_kernel"])
            assert torch.equal(layer[kind]["projection"], sources[p + kind + ".kernel_projection.weight"])
    assert torch.equal(loaded.context_kv, torch.cat(exp_ctx, dim=0))

    lat = loaded.lattice
    assert lat is not None
    for name in ("slot_embedding", "rank_embedding", "relative_slot_bias", "same_slot_bias"):
        assert torch.equal(lat[name], sources[lp + name])
    for name in ("token_proj", "pass_hidden_proj", "context_proj", "anchor_out_head"):
        assert torch.equal(lat[name][0], sources[lp + name + ".weight"])
        assert torch.equal(lat[name][1], sources[lp + name + ".bias"])
    assert torch.equal(lat["feature_norm"][0], sources[lp + "feature_norm.weight"])
    assert torch.equal(lat["feature_norm"][1], sources[lp + "feature_norm.bias"])
    assert torch.equal(lat["output_norm"], sources[lp + "output_norm.weight"])
    assert torch.equal(lat["anchor_norm"], sources[lp + "anchor_norm.weight"])
    f_parts = sources[lp + "factor_input_proj.weight"].split(lat_h, dim=1)
    assert torch.equal(lat["factor"][0][0], torch.cat((f_parts[0], f_parts[2]), dim=1))
    assert torch.equal(lat["factor"][0][1], f_parts[1])
    assert torch.equal(lat["factor"][1], sources[lp + "factor_input_proj.bias"])
    assert torch.equal(lat["edges"][0], torch.cat((sources[lp + "out_head.weight"], sources[lp + "in_head.weight"]), dim=0))
    assert torch.equal(lat["edges"][1], torch.cat((sources[lp + "out_head.bias"], sources[lp + "in_head.bias"]), dim=0))
    assert len(lat["layers"]) == lat_layers
    for i, ll in enumerate(lat["layers"]):
        p = f"{lp}layers.{i}."
        assert torch.equal(ll["attn_norm"], sources[p + "attn_norm.weight"])
        assert torch.equal(ll["qkv"][0], sources[p + "attn.in_proj_weight"])
        assert torch.equal(ll["qkv"][1], sources[p + "attn.in_proj_bias"])
        assert torch.equal(ll["output"][0], sources[p + "attn.out_proj.weight"])
        assert torch.equal(ll["output"][1], sources[p + "attn.out_proj.bias"])
        assert torch.equal(ll["mlp_norm"], sources[p + "mlp_norm.weight"])
        for j, name in enumerate(("up_proj", "down_proj")):
            assert torch.equal(ll["mlp"][j][0], sources[p + "mlp." + name + ".weight"])
            assert torch.equal(ll["mlp"][j][1], sources[p + "mlp." + name + ".bias"])


def test_draft_weight_loader_tensors_fail_closed_before_queuing_cpu():
    """Verify DraftWeightLoader.tensors rejects non-BF16 sources before queuing or flushing."""
    from hyperflare_recipes.recipes.nemotron_h import draft_weights as dw

    queued = []
    flushed = []

    class _CheckingLoader(dw.DraftWeightLoader):
        def __init__(self):
            self._sources = {
                "good": torch.zeros((4,), dtype=torch.bfloat16),
                "bad": torch.zeros((4,), dtype=torch.float32),
            }
            self._session = SimpleNamespace(flush=lambda: flushed.append(True))

        def _require_open(self):
            return None

        def _queue_tensor(self, name, **_kwargs):
            queued.append(name)
            return self._sources[name]

    loader = _CheckingLoader()
    with pytest.raises(ValueError, match="LiLiCorr requires BF16 unquantized parameters: bad"):
        loader.tensors((("good", None, False), ("bad", None, False)))
    assert queued == []
    assert flushed == []


def test_draft_weights_mixed_quantization_and_body_quantization_cpu(monkeypatch):
    """Verify batched BF16 loading preserves mixed quantized projections, unfused MLP, and mxfp8 body quantization."""
    from hyperflare_recipes.recipes.nemotron_h import draft_weights as dw

    n_heads, kv_heads, head_dim = 4, 2, 4
    hidden, inter, vocab = 8, 16, 16
    lat_h = 8
    gen = torch.Generator().manual_seed(2605)

    def bf16(shape):
        return (torch.randn(shape, generator=gen) * 0.25).to(torch.bfloat16)

    quantized_prefixes = {
        "fc",
        "lm_head",
        "layers.0.mlp.gate_proj",
        "layers.0.attention_conv.kernel_projection",
        "lilicorr.token_proj",
        "lilicorr.layers.0.attn.out_proj",
    }
    sources: dict[str, torch.Tensor] = {
        "hidden_norm.weight": bf16((hidden,)),
        "norm.weight": bf16((hidden,)),
        "layers.0.self_attn.q_proj.weight": bf16((n_heads * head_dim, hidden)),
        "layers.0.self_attn.k_proj.weight": bf16((kv_heads * head_dim, hidden)),
        "layers.0.self_attn.v_proj.weight": bf16((kv_heads * head_dim, hidden)),
        "layers.0.self_attn.o_proj.weight": bf16((hidden, n_heads * head_dim)),
        "layers.0.self_attn.q_norm.weight": bf16((head_dim,)),
        "layers.0.self_attn.k_norm.weight": bf16((head_dim,)),
        "layers.0.input_layernorm.weight": bf16((hidden,)),
        "layers.0.post_attention_layernorm.weight": bf16((hidden,)),
        "layers.0.mlp.up_proj.weight": bf16((inter, hidden)),
        "layers.0.mlp.down_proj.weight": bf16((hidden, inter)),
        "layers.0.attention_conv.base_kernel": bf16((hidden, 4)),
        "layers.0.mlp_conv.base_kernel": bf16((hidden, 4)),
        "layers.0.mlp_conv.kernel_projection.weight": bf16((hidden, hidden)),
    }
    lp = "lilicorr."
    for name in ("slot_embedding", "rank_embedding", "relative_slot_bias", "same_slot_bias"):
        sources[lp + name] = bf16((4, lat_h))
    for name in ("token_proj", "pass_hidden_proj", "context_proj", "anchor_out_head"):
        if lp + name not in quantized_prefixes:
            sources[lp + name + ".weight"] = bf16((lat_h, lat_h))
        sources[lp + name + ".bias"] = bf16((lat_h,))
    sources[lp + "feature_norm.weight"] = bf16((lat_h,))
    sources[lp + "feature_norm.bias"] = bf16((lat_h,))
    sources[lp + "output_norm.weight"] = bf16((lat_h,))
    sources[lp + "anchor_norm.weight"] = bf16((lat_h,))
    for name in ("up_proj", "down_proj"):
        sources[lp + "feature_mlp." + name + ".weight"] = bf16((lat_h, lat_h))
        sources[lp + "feature_mlp." + name + ".bias"] = bf16((lat_h,))
    sources[lp + "factor_input_proj.weight"] = bf16((lat_h, 3 * lat_h))
    sources[lp + "factor_input_proj.bias"] = bf16((lat_h,))
    for name in ("out_head", "in_head"):
        sources[lp + name + ".weight"] = bf16((lat_h, lat_h))
        sources[lp + name + ".bias"] = bf16((lat_h,))
    p0 = f"{lp}layers.0."
    sources[p0 + "attn_norm.weight"] = bf16((lat_h,))
    sources[p0 + "attn.in_proj_weight"] = bf16((3 * lat_h, lat_h))
    sources[p0 + "attn.in_proj_bias"] = bf16((3 * lat_h,))
    sources[p0 + "attn.out_proj.bias"] = bf16((lat_h,))
    sources[p0 + "mlp_norm.weight"] = bf16((lat_h,))
    for name in ("up_proj", "down_proj"):
        sources[p0 + "mlp." + name + ".weight"] = bf16((lat_h, lat_h))
        sources[p0 + "mlp." + name + ".bias"] = bf16((lat_h,))

    flush_batches: list[int] = []
    linear_calls: list[tuple[str, bool]] = []
    queued_temp_flags: dict[str, bool] = {}

    class _RecordingSession:
        def __init__(self):
            self.pending = 0

        def flush(self):
            flush_batches.append(self.pending)
            self.pending = 0

    class _MixedDraftLoader(dw.DraftWeightLoader):
        def __init__(self, manifest, device, **kwargs):
            self.manifest = manifest
            self.device = device
            self._sources = sources
            self._session = _RecordingSession()
            self._open = True

        @property
        def quantization(self):
            return {p: {"quant_algo": "W4A16_NVFP4"} for p in quantized_prefixes}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._open = False
            return False

        def _require_open(self):
            assert self._open

        def _queue_tensor(self, name, *, dtype=None, extent=None, temporary=False):
            t = self._sources[name]
            if extent is not None:
                t = t[extent]
            queued_temp_flags[name] = temporary
            self._session.pending += 1
            return t.clone()

        def linear_format(self, prefix):
            return "nvfp4" if prefix in quantized_prefixes else "bfloat16"

        def load_linear(self, prefix, *, rows=None, columns=None, temporary=False):
            linear_calls.append((prefix, temporary))
            return ("quant", prefix, rows, columns)

        def load_linear_group(self, prefixes, *, row_ranges=None, temporary=False):
            parts = [self._sources[p + ".weight"][slice(*rr)].clone() for p, rr in zip(prefixes, row_ranges, strict=True)]
            flush_batches.append(len(prefixes))
            return torch.cat(parts, dim=0)

    monkeypatch.setattr(dw, "inspect_indexed_checkpoint", lambda snap: object())
    monkeypatch.setattr(dw, "DraftWeightLoader", _MixedDraftLoader)
    monkeypatch.setattr(dw, "persistent_copy", lambda t: t.clone())
    monkeypatch.setattr(dw, "persistent_cat", lambda ts, dim=0: torch.cat(tuple(ts), dim=dim))
    monkeypatch.setattr(dw, "quantize_bf16_linear_as_mxfp8", lambda w: ("mxfp8", w.clone()))

    config = SimpleNamespace(
        text={
            "num_attention_heads": n_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": inter,
            "vocab_size": vocab,
            "dflash_config": {
                "lilicorr_hidden_size": lat_h,
                "lilicorr_num_layers": 1,
            },
        },
        layers=1,
        has_own_lm_head=True,
        has_sink_bias=False,
        is_litetree=False,
        validate_shard=lambda s: None,
        local_attention_heads=lambda s: n_heads,
    )

    loaded = dw.DraftWeights.load(".", config, torch.device("cpu"), draft_body_quantization="mxfp8")

    # Top flush has only hidden_norm + norm (2), layer 0 has qkv (3) + 10 unquantized layer tensors,
    # and 1-layer lattice has 34 unquantized tensors (36 total minus 2 quantized projections).
    assert flush_batches == [2, 3, 10, 34]
    assert loaded.projection == ("quant", "fc", None, None)
    assert loaded.head == ("quant", "lm_head", (0, vocab), None)
    assert loaded.layers[0]["attention_conv"]["projection"] == ("quant", "layers.0.attention_conv.kernel_projection", None, None)
    assert torch.equal(loaded.layers[0]["mlp_conv"]["projection"], sources["layers.0.mlp_conv.kernel_projection.weight"])

    # Unfused MLP: quantized gate_proj, mxfp8-quantized BF16 up_proj and down_proj (loaded as temporary=True).
    gate_w, up_w, down_w = loaded.layers[0]["mlp"]
    assert gate_w == ("quant", "layers.0.mlp.gate_proj", (0, inter), None)
    assert up_w[0] == "mxfp8" and torch.equal(up_w[1], sources["layers.0.mlp.up_proj.weight"])
    assert down_w[0] == "mxfp8" and torch.equal(down_w[1], sources["layers.0.mlp.down_proj.weight"])
    assert loaded.layers[0]["output"][0] == "mxfp8"
    assert torch.equal(loaded.layers[0]["output"][1], sources["layers.0.self_attn.o_proj.weight"])
    assert queued_temp_flags["layers.0.mlp.up_proj.weight"] is True
    assert queued_temp_flags["layers.0.mlp.down_proj.weight"] is True
    assert queued_temp_flags["layers.0.self_attn.o_proj.weight"] is True
    assert queued_temp_flags["layers.0.mlp_conv.kernel_projection.weight"] is False

    # Lattice routes quantized projections to load_linear while batching their biases and unquantized siblings.
    assert loaded.lattice["token_proj"][0] == ("quant", "lilicorr.token_proj", None, None)
    assert torch.equal(loaded.lattice["token_proj"][1], sources["lilicorr.token_proj.bias"])
    assert loaded.lattice["layers"][0]["output"][0] == ("quant", "lilicorr.layers.0.attn.out_proj", None, None)
    assert torch.equal(loaded.lattice["layers"][0]["output"][1], sources["lilicorr.layers.0.attn.out_proj.bias"])
    assert ("fc", False) in linear_calls
    assert ("lilicorr.token_proj", False) in linear_calls
    assert ("lilicorr.layers.0.attn.out_proj", False) in linear_calls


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
