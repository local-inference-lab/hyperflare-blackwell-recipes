# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Hy4.1-flash recipe declaration, EXL3 shape table, weight plan, and dry-run byte budget (CPU)."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from ignition import planning
from ignition.parameters import SpeculationParameters

from hyperflare_recipes.recipes import aliases, recipes, resolve
from hyperflare_recipes.recipes.hy41 import pool, recipe, weights
from hyperflare_recipes.recipes.hy41.config import (
    DENSE_MLP_LAYERS,
    ENGRAM_WEIGHT_LAYERS,
    MOE_MLP_LAYERS,
    PAGE_TOKENS,
    SPARSE_LAYER_IDS,
    ModelConfig,
    page_bytes,
    state_row_bytes,
)
from hyperflare_recipes.recipes.hy41.exl3 import (
    Exl3DequantCache,
    dequantize_mul1_linear,
    expected_exl3_linear_shape,
    quantize_mul1_to_mxfp8_blocks,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "hy41_exl3_config.json"
GIB = 1 << 30


def _config() -> ModelConfig:
    return ModelConfig.from_dict(json.loads(FIXTURE.read_text()))


def _gpu(free_gib: float = 95.5) -> planning.Gpu:
    return planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 * GIB,
                        int(free_gib * GIB), (12, 0))


def test_recipe_is_registered_and_resolves():
    assert "hy4.1-flash-exl3" in aliases()
    assert any(r.name == "hy41" for r in recipes())
    model = resolve("hy4.1-flash-exl3")
    assert model.recipe.name == "hy41"
    assert model.checkpoint.alias == "hy4.1-flash-exl3"
    assert model.checkpoint.repository == "Xylolabs/Hy4.1-flash-EXL3-4.0bpw"
    assert model.checkpoint.revision == "73c54b9c6972c4c6e07e035775b00ab3e4722913"
    assert model.checkpoint.draft_bytes == 0
    # DFly2.1 spec is the recipe default (so the speculation CLI flags exist);
    # text-only exports pass --no-mtp.
    assert model.recipe.speculation is not None
    assert model.recipe.speculation.method == "dfly2"
    assert model.recipe.sampling_defaults.temperature == 0.9
    assert model.recipe.sampling_defaults.top_p == 1.0
    assert model.recipe.max_draft_tokens == 7


def test_dry_run_byte_budget_at_1m_tokens():
    model = resolve("hy4.1-flash-exl3")
    r, ckpt = model.recipe, model.checkpoint
    params = replace(r.parameters, max_concurrency=1)
    plan = planning.fit(r, ckpt, (_gpu(),), parameters=params, reserve_bytes=0)
    # Default (DFly2.1 draft included): 83,340,557,620 + 1,704,230,480 draft bytes.
    assert plan.weights_bytes == 85_044_788_100
    assert plan.graph_bytes == 4 << 30
    assert plan.declared_context == 1_048_576
    assert plan.fixed_bytes == 85_044_788_100 + (4 << 30) + plan.live_bytes
    # One logical page spans 128 tokens in every sparse layer's latent and index planes:
    # 12 x 128 x 1152 + 12 x 32 x 256 = 1,867,776 B/page, 17.82 KiB/token.
    assert page_bytes() == 12 * (PAGE_TOKENS * 1152) + 12 * (PAGE_TOKENS // 4 * 256)
    assert page_bytes() == 1_867_776
    # Default includes the 5 DFly2.1 draft_index regions (+40,960 B/row) and
    # the vision rotary_offset region; the planner prices the vision + draft row.
    assert state_row_bytes() == 19_606_016
    assert state_row_bytes(dfly=True) == 19_646_976
    assert state_row_bytes(vision=True) == 19_606_272
    assert state_row_bytes(vision=True, dfly=True) == 19_647_232
    assert plan.costs.state_row_bytes == 19_647_232
    assert plan.costs.image_state_row_bytes == 19_647_232
    assert plan.costs.image_state_row_bytes == state_row_bytes(vision=True, dfly=True)
    assert plan.costs.page_bytes == page_bytes()
    assert plan.fits
    # At 95.5 GiB free with Ignition's default 1 GiB headroom and the DFly2.1
    # draft included, the planner holds 6,420 pages = 821,760 tokens.
    assert plan.pages == 6420
    assert plan.context == 821_760
    # --no-mtp (speculation=None) keeps the target-only byte budget.
    plain = replace(r.parameters, max_concurrency=1, speculation=None)
    plain_plan = planning.fit(r, ckpt, (_gpu(),), parameters=plain, reserve_bytes=0)
    assert plain_plan.weights_bytes == 83_340_557_620
    assert plain_plan.costs.state_row_bytes == 19_606_272
    assert plain_plan.costs.image_state_row_bytes == 19_606_272
    assert plain_plan.pages == 7385
    assert plain_plan.context == 945_280
    need_pages = 1_048_576 // PAGE_TOKENS
    assert need_pages * page_bytes() == 15_300_820_992
    # With the DFly2.1 draft resident, full 1M context needs ~99 GiB free.
    roomy = planning.fit(r, ckpt, (_gpu(99.0),), parameters=params, reserve_bytes=0)
    assert roomy.context == 1_048_576 and roomy.pages >= need_pages


def test_continuation_pool_layout_matches_recipe_costs():
    config = _config()
    layout = pool.continuation_layout(config)
    assert layout.row_bytes == state_row_bytes(config) == recipe.RECIPE.ranks[1].state_row_bytes
    names = {region.name for region in layout.regions}
    window_layers = {int(n.split(".")[0].removeprefix("layer")) for n in names if n.endswith(".window")}
    assert window_layers == set(range(42)) - set(SPARSE_LAYER_IDS)
    assert len(window_layers) == 30
    for layer in SPARSE_LAYER_IDS:
        assert f"layer{layer}.indexer_tail" in names
    # Every sparse layer's latent page holds 128 FP16 576-dim records; index page holds
    # 32 pooled FP16 128-dim keys.
    specs = dict(page_bytes_specs(config))
    assert specs["layer0.latent_page"] == (PAGE_TOKENS * 1152,)
    assert specs["layer0.index_page"] == (PAGE_TOKENS // 4 * 256,)
    assert "layer2.latent_page" not in specs
    assert sum(shape[0] for shape in specs.values()) == page_bytes(config)


def page_bytes_specs(config):
    from hyperflare_recipes.recipes.hy41.config import page_specs

    return page_specs(config)


def test_inspect_replacement_validates_config_and_requires_shards(tmp_path):
    # Duplicate-alias / range invariants are checked by tests/cli/test_models.py.
    dst = tmp_path / "ckpt"
    dst.mkdir()
    raw = json.loads(FIXTURE.read_text())
    (dst / "config.json").write_text(json.dumps(raw))
    replacement = recipe.RECIPE.checkpoints[0]
    # A non-EXL3 config is not a Hy4.1-flash checkpoint.
    non_exl3 = dict(raw, quantization_config={"quant_method": "fp8"})
    (dst / "config.json").write_text(json.dumps(non_exl3))
    assert recipe.inspect_replacement(dst, replacement) is None
    # Metadata-only EXL3 directory: geometry validates, then the byte estimator
    # demands locally present shard headers (mirrors DeepSeek V4.1 replacement).
    (dst / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="locally present"):
        recipe.inspect_replacement(dst, replacement)
    # An invalid Hy4.1 geometry fails closed before shard inspection.
    bad = json.loads(FIXTURE.read_text())
    bad["text_config"]["num_hidden_layers"] = 40
    (dst / "config.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="num_hidden_layers"):
        recipe.inspect_replacement(dst, replacement)


def test_hy41_accepts_dfly21_speculation():
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    context = ParameterContext(recipe=recipe.RECIPE, checkpoint=recipe.RECIPE.checkpoints[0],
                               root=recipe.RECIPE.parameters, defaults=recipe.RECIPE.parameters)
    # DFly2.1 is the declared default, and an explicit --no-mtp clears it.
    assert recipe.RECIPE.parameters.speculation is not None
    assert recipe.RECIPE.parameters.speculation.method == "dfly2"
    spec = recipe.RECIPE.parameters.speculation
    spec.validate(context)
    replace(recipe.RECIPE.parameters, speculation=None).validate(context)
    with pytest.raises(UsageError, match="DFly2.1"):
        replace(recipe.RECIPE.parameters, speculation=SpeculationParameters(
            draft_tokens=3, method="dspark")).validate(context)
    from hyperflare_recipes.recipes.hy41.bootstrap import PreparationConfig

    cfg = PreparationConfig(parameters=recipe.RECIPE.parameters)
    assert cfg.mtp and max(cfg.speculative_widths) == 6
    assert cfg.speculative_round_shapes
    # A single-GPU template prepares one GPU only.
    with pytest.raises(ValueError, match="one local GPU"):
        PreparationConfig(devices=(0, 1))


def test_weight_plan_covers_layer_kinds_and_engram_tables():
    config = _config()
    plans = weights.weight_plan(config)
    assert len(plans) == 42
    assert {p.layer for p in plans if p.sparse_attention} == set(SPARSE_LAYER_IDS)
    assert {p.layer for p in plans if p.dense_mlp} == set(DENSE_MLP_LAYERS)
    assert {p.layer for p in plans if p.has_engram} == set(ENGRAM_WEIGHT_LAYERS)
    assert all(p.sparse_indexer == p.sparse_attention for p in plans)
    assert len(MOE_MLP_LAYERS) == 41
    assert weights.ngram_table_spec(config, 1) == (164_994_380, 25)
    assert weights.ngram_table_spec(config, 31) == (165_008_942, 25)
    with pytest.raises(ValueError, match="no Engram table"):
        weights.ngram_table_spec(config, 0)
    assert "model.embed_tokens.weight" in weights.model_tensor_names()
    assert "lm_head.trellis" in weights.model_tensor_names()


class _Manifest:
    def __init__(self, config_path: Path, names=()):
        self.metadata_path = config_path
        self.tensors = {name: None for name in names}


def _stub_manifest(tmp_path: Path) -> _Manifest:
    (tmp_path / "config.json").write_text(FIXTURE.read_text())
    # Supply every layer's names from the documented checkpoint layout.
    names = set(weights.model_tensor_names())
    config = _config()
    for layer in range(config.layers):
        attn = f"model.layers.{layer}.self_attn"
        mlp = f"model.layers.{layer}.mlp"
        names |= {
            f"model.layers.{layer}.hc_attn_layer.hc_pre.hc_fn",
            f"model.layers.{layer}.hc_attn_layer.hc_pre.hc_scale",
            f"model.layers.{layer}.hc_attn_layer.hc_pre.hc_base",
            f"model.layers.{layer}.hc_mlp_layer.hc_pre.hc_fn",
            f"model.layers.{layer}.hc_mlp_layer.hc_pre.hc_scale",
            f"model.layers.{layer}.hc_mlp_layer.hc_pre.hc_base",
            f"model.layers.{layer}.input_layernorm.weight",
            f"model.layers.{layer}.post_attention_layernorm.weight",
            f"{attn}.q_a_proj.trellis", f"{attn}.q_a_layernorm.weight",
            f"{attn}.q_b_proj.trellis", f"{attn}.kv_a_proj_with_mqa.trellis",
            f"{attn}.kv_a_layernorm.weight", f"{attn}.kv_b_proj.weight",
            f"{attn}.o_proj.trellis", f"{attn}.linear_gate.trellis",
            f"{attn}.learnable_sink_param", f"{attn}.post_proj_norm.weight",
        }
        if layer in SPARSE_LAYER_IDS:
            idx = f"{attn}.compressed_indexer"
            names |= {
                f"{idx}.query_projection.trellis", f"{idx}.token_key_projection.weight",
                f"{idx}.token_key_norm.weight", f"{idx}.head_weight_projection.weight",
                f"{idx}.key_value_projection.weight", f"{idx}.key_gate_projection.weight",
                f"{idx}.key_norm.weight", f"{idx}.intra_group_ape",
            }
        if layer in DENSE_MLP_LAYERS:
            names |= {f"{mlp}.gate_proj.trellis", f"{mlp}.up_proj.trellis",
                      f"{mlp}.down_proj.trellis", f"{mlp}.post_fc2_norm.weight"}
        else:
            names |= {
                f"{mlp}.gate.weight", f"{mlp}.gate.e_score_correction_bias",
                f"{mlp}.routed_expert_up_proj.trellis", f"{mlp}.routed_expert_down_proj.trellis",
                f"{mlp}.shared_experts.gate_proj.trellis", f"{mlp}.shared_experts.up_proj.trellis",
                f"{mlp}.shared_experts.down_proj.trellis", f"{mlp}.combine_output_norm.weight",
            }
        if layer in ENGRAM_WEIGHT_LAYERS:
            e = f"model.layers.{layer}.engram_layer"
            names |= {f"{e}.key_proj.weight", f"{e}.key_proj.bias", f"{e}.value_proj.weight",
                      f"{e}.value_proj.bias", f"{e}.head_norm.weight", f"{e}.norm_key.weight",
                      f"{e}.norm_query.weight", f"{e}.unified_pre_gamma", f"{e}.branch_scales",
                      f"{e}.lookup_table"}
    return _Manifest(tmp_path, sorted(names))


def test_weight_loader_selects_and_validates_checkpoint_names(tmp_path):
    manifest = _stub_manifest(tmp_path)
    loader = weights.Hy41WeightLoader(manifest, "cpu")
    assert loader.missing(0) == []
    assert loader.missing(2) == []
    loader.validate()
    layer_names = loader.layer_tensor_names(5)
    assert "indexer" in layer_names and "model.layers.5.mlp.gate.weight" in layer_names["mlp"]
    assert "indexer" not in loader.layer_tensor_names(2)
    # A missing attention projection is reported.
    broken = weights.Hy41WeightLoader(_Manifest(tmp_path, [n for n in manifest.tensors
                                                           if n != "model.layers.3.self_attn.o_proj.trellis"]), "cpu")
    assert broken.missing(3) == ["model.layers.3.self_attn.o_proj"]
    with pytest.raises(ValueError, match="missing tensors"):
        broken.validate()


def test_exl3_shape_table_matches_hy41_checkpoint_prefixes():
    config = _config()
    assert expected_exl3_linear_shape(config, "lm_head") == (120_832, 3072)
    assert expected_exl3_linear_shape(config, "model.layers.0.self_attn.q_a_proj") == (1024, 3072)
    assert expected_exl3_linear_shape(config, "model.layers.0.self_attn.q_b_proj") == (32 * 256, 1024)
    assert expected_exl3_linear_shape(config, "model.layers.2.self_attn.q_b_proj") == (64 * 256, 1024)
    assert expected_exl3_linear_shape(config, "model.layers.0.self_attn.kv_a_proj_with_mqa") == (576, 3072)
    assert expected_exl3_linear_shape(config, "model.layers.0.self_attn.o_proj") == (3072, 32 * 256)
    assert expected_exl3_linear_shape(config, "model.layers.2.self_attn.o_proj") == (3072, 64 * 256)
    assert expected_exl3_linear_shape(config, "model.layers.0.self_attn.linear_gate") == (32 * 256, 3072)
    assert expected_exl3_linear_shape(config, "model.layers.1.self_attn.compressed_indexer.query_projection") == (16 * 128, 1024)
    assert expected_exl3_linear_shape(config, "model.layers.1.mlp.experts.0.gate_proj") == (1536, 1536)
    assert expected_exl3_linear_shape(config, "model.layers.1.mlp.experts.511.down_proj") == (1536, 1536)
    assert expected_exl3_linear_shape(config, "model.layers.1.mlp.routed_expert_up_proj") == (3072, 1536)
    assert expected_exl3_linear_shape(config, "model.layers.1.mlp.routed_expert_down_proj") == (1536, 3072)
    assert expected_exl3_linear_shape(config, "model.layers.1.mlp.shared_experts.gate_proj") == (1536, 3072)
    assert expected_exl3_linear_shape(config, "model.layers.1.mlp.shared_experts.down_proj") == (3072, 1536)
    assert expected_exl3_linear_shape(config, "model.layers.0.mlp.gate_proj") == (13824, 3072)
    assert expected_exl3_linear_shape(config, "model.layers.0.mlp.down_proj") == (3072, 13824)
    # No MTP / draft tensors are defined; expert indices are range-checked.
    with pytest.raises(ValueError, match="out of range"):
        expected_exl3_linear_shape(config, "model.layers.1.mlp.experts.512.gate_proj")
    assert expected_exl3_linear_shape(config, "mtp.0.main_proj") is None
    assert expected_exl3_linear_shape(config, "model.layers.0.self_attn.wo_b") is None


def test_exl3_mul1_decode_and_mxfp8_requantize_roundtrip():
    gen = torch.Generator().manual_seed(5)
    tile = torch.randint(-32768, 32767, (8, 8, 64), generator=gen, dtype=torch.int16)
    suh = (torch.randn(128, generator=gen) * 0.5).to(torch.float16)
    svh = (torch.randn(128, generator=gen) * 0.5).to(torch.float16)
    cache = Exl3DequantCache()
    dense = dequantize_mul1_linear(tile, suh, svh, cache=cache)
    assert dense.shape == (128, 128) and dense.dtype == torch.float32
    assert bool(torch.isfinite(dense).all())
    values, scales = quantize_mul1_to_mxfp8_blocks(tile, suh, svh, cache=cache)
    assert values.shape == (128, 128) and values.dtype == torch.float8_e4m3fn
    assert scales.shape == (128, 4) and scales.dtype == torch.uint8
    # Decoded FP8 * UE8M0 scale approximates the dense weight at E4M3 precision.
    scale = torch.ldexp(torch.ones(128, 4), (scales.to(torch.int32) - 127))
    approx = (values.float().view(128, 4, 32) * scale.unsqueeze(-1)).reshape(128, 128)
    rel = ((approx - dense).abs() / dense.abs().clamp_min(1e-3)).max().item()
    assert rel < 1.0
    # Sentinel validation rejects a wrong codebook.
    from hyperflare_recipes.recipes.hy41.exl3 import validate_mul1_sentinel

    validate_mul1_sentinel(0x83DCD12D, name="ok")
    with pytest.raises(ValueError, match="MUL1 sentinel"):
        validate_mul1_sentinel(torch.tensor(0x11111111, dtype=torch.int32), name="bad")
    with pytest.raises(ValueError, match="bitrate"):
        dequantize_mul1_linear(torch.zeros((8, 8, 72), dtype=torch.int16), suh, svh)


def test_engram_host_table_loader_maps_and_checks_format(tmp_path):
    from safetensors.torch import save_file

    trellis = torch.zeros((4, 25), dtype=torch.int16)
    save_file({"model.layers.1.engram_layer.multi_head_embedding.embedding.trellis": trellis},
              str(tmp_path / "ngram_embedding.safetensors"),
              metadata={"format": "exl3_ngram_trellis", "K": "4", "codebook": "mul1", "row_dim": "96"})
    loaded = weights.load_host_ngram_table(tmp_path, 1)
    assert loaded["trellis"] is not None and loaded["trellis"].shape == (4, 25)

    class _Region:
        def __init__(self, shape, dtype):
            self.device_view = torch.zeros(shape, dtype=dtype)

    regions = []

    def allocator(name, shape, dtype):
        region = _Region(shape, dtype)
        regions.append((name, region))
        return region

    loaded = weights.load_host_ngram_table(tmp_path, 1, host_allocator=allocator)
    assert regions[0][0] == "layer1.engram.trellis"
    assert loaded["trellis"] is regions[0][1].device_view
    save_file({"x": trellis}, str(tmp_path / "ngram_embedding.safetensors"),
              metadata={"format": "exl3_ngram_trellis", "K": "4"})
    with pytest.raises(ValueError, match="K=4 MUL1"):
        weights.load_host_ngram_table(tmp_path, 1)


def test_reference_block_semantics():
    from hyperflare_recipes.recipes.hy41 import reference as ref

    gen = torch.Generator().manual_seed(21)
    hidden, latent, inter = 32, 16, 24
    x = torch.randn(2, hidden, generator=gen)
    experts = {e: (torch.randn(inter, latent, generator=gen) / 8,
                   torch.randn(inter, latent, generator=gen) / 8,
                   torch.randn(latent, inter, generator=gen) / 8) for e in range(6)}
    router = torch.randn(6, hidden, generator=gen) / 8
    bias = torch.randn(6, generator=gen)
    pre = torch.randn(latent, hidden, generator=gen) / 8
    post = torch.randn(hidden, latent, generator=gen) / 8
    shared = tuple(torch.randn(*shape, generator=gen) / 8 for shape in
                   ((inter, hidden), (inter, hidden), (hidden, inter)))
    norm = torch.ones(hidden)
    weights, ids = ref.router_topk(x, router, bias, top_k=3)
    assert weights.shape == (2, 3) and ids.shape == (2, 3)
    torch.testing.assert_close(weights.sum(-1), torch.full((2,), 3.998), rtol=1e-4, atol=1e-4)
    out = ref.latent_moe(x, router_weight=router, correction_bias=bias, pre_expert=pre,
                         post_expert=post, shared=shared, experts=experts,
                         combine_output_norm=norm, top_k=3)
    assert out.shape == x.shape and bool(torch.isfinite(out).all())
    # SwiGLU clamp: gate > 10 saturates, up clamps to +-10.
    g = torch.tensor([[20.0, -20.0]])
    u = torch.tensor([[50.0, -50.0]])
    clamped = ref.swiglu_limit(g, u, 10.0)
    gate_clamped = torch.tensor([[10.0, -20.0]])
    torch.testing.assert_close(clamped, torch.nn.functional.silu(gate_clamped) * torch.tensor([[10.0, -10.0]]),
                               rtol=1e-6, atol=1e-6)
    # Dense MLP is unclamped.
    torch.testing.assert_close(ref.dense_mlp(x, *shared), (torch.nn.functional.silu(x @ shared[0].t())
                                                           * (x @ shared[1].t())) @ shared[2].t())
    # Interleaved RoPE: rotation is orthogonal and position 0 is the identity.
    positions = torch.arange(4)
    cos, sin = ref.text_rope(positions, 64, ref.rope_theta(0))
    assert ref.rope_theta(0) == 1e7 and ref.rope_theta(2) == 1e4
    q = torch.randn(4, 64, generator=gen)
    rotated = ref.interleaved_rope(q, cos, sin)
    torch.testing.assert_close(rotated[0], q[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(rotated.norm(dim=-1), q.norm(dim=-1), rtol=1e-5, atol=1e-5)
    # Linear gate is elementwise sigmoid.
    gate = torch.randn(2, 4, 8, generator=gen)
    attn = torch.randn(2, 4, 8, generator=gen)
    torch.testing.assert_close(ref.linear_gate(attn, gate), attn * torch.sigmoid(gate))
    # RMSNorm matches fp32-variance reference.
    y = torch.randn(2, 4, 16, generator=gen)
    w = torch.randn(16, generator=gen)
    expected = w * (y.float() * torch.rsqrt(y.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(y.dtype)
    torch.testing.assert_close(ref.rms_norm(y, w, 1e-5), expected)


def test_resolve_dfly_shard_download_branch_joins_path(monkeypatch, tmp_path):
    """The Hub download branch must join the downloaded dir with the shard file.

    Regression: snapshot_download returns a str; ``snapshot_download(...) / name``
    raised TypeError and broke every export that relied on the pinned download.
    """
    import hyperflare_recipes.recipes.hy41.recipe as recipe

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()

    class _Plan:
        hub_cache = tmp_path / "cache"

    def fake_download(repo, revision, cache_dir=None, allow_patterns=None):
        out = tmp_path / "dl"
        out.mkdir()
        (out / recipe.DFLY_SHARD_FILE).write_bytes(b"x")
        return str(out)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    got = recipe._resolve_dfly_shard(snapshot, _Plan())
    assert got == str(tmp_path / "dl" / recipe.DFLY_SHARD_FILE)


def test_speculative_round_wiring_carries_shared_expert_overlap(monkeypatch):
    """``build_speculation`` threads ``shared_expert_overlap`` to the target decoder factory.

    Regression: the speculative-round target decoder silently kept the default
    ``shared_expert_overlap=False`` even when the prefill / -no-mtp decode graphs
    ran with overlap on.
    """
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.hy41 import dfly_bootstrap, model

    captured = {}

    class _FakeDecoder:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(model, "PreparedHy41Decoder", _FakeDecoder)
    cpu = torch.device("cpu")
    for overlap in (True, False):
        pool = SimpleNamespace(backing=SimpleNamespace(device=cpu))
        requests = SimpleNamespace(capacity=2, generation=torch.zeros(2, dtype=torch.int64))
        preparation = dfly_bootstrap.build_speculation(
            object(), object(), None, pool, requests, object(), object(), object(), object(),
            object(), session=None, workspace=None, draft_tokens=5, page_tokens=128,
            shared_expert_overlap=overlap)
        captured.clear()
        preparation.forwards.decoder(
            object(), None, None, None, pool, mode="verify", session=None, name="target",
            workspace=None)
        assert captured["shared_expert_overlap"] is overlap
        assert captured["mode"] == "verify"


def test_draft_weights_are_declared_as_weight_components():
    """The DFly2.1 draft bundle is declared so Heliopause resolves its weight views.

    Regression: ``declare_weights`` omitted ``weights.draft``, so every draft
    tensor fell through to unclassified payload (the sibling recipes all declare
    their draft).
    """
    from dataclasses import fields
    from types import SimpleNamespace

    from ignition.preparation.rebuild_manifest import declared_views, declare_weights
    from hyperflare_recipes.recipes.hy41.dfly import DFlyGeometry
    from hyperflare_recipes.recipes.hy41.dfly_gpu import DFlyDraftWeights
    from hyperflare_recipes.recipes.hy41.dfly_weights import (
        DFlyConfidenceHeadWeights, DFlyLayerWeights, DFlyLogitCorrectionWeights,
        DFlyMTPFusionWeights, DFlyWeights,
    )

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.bfloat16)

    geom = DFlyGeometry(hidden=2, vocab=4, q_lora_rank=1, kv_lora_rank=1,
                        qk_nope=1, qk_rope=1, v_dim=1, heads=1, sm_scale=1.0)
    layer_fields = {f.name: zeros(2) for f in fields(DFlyLayerWeights)}
    layer_fields["kv_b_proj"] = zeros(1 * (geom.qk_nope + geom.v_dim), geom.kv_lora_rank)
    layer = DFlyLayerWeights(**layer_fields)
    draft = DFlyWeights(
        config=SimpleNamespace(),
        layers=(layer,),
        mtp_fusion=DFlyMTPFusionWeights(**{f.name: zeros(2) for f in fields(DFlyMTPFusionWeights)}),
        logit_correction=DFlyLogitCorrectionWeights(
            **{f.name: zeros(2) for f in fields(DFlyLogitCorrectionWeights)}),
        confidence_head=DFlyConfidenceHeadWeights(weight=zeros(1, 2), bias=zeros(1)),
        final_norm=zeros(2),
    )
    bundle = DFlyDraftWeights(
        config=SimpleNamespace(), draft=draft, embed_tokens=zeros(4, 2), lm_head=zeros(4, 2),
        last_hidden=zeros(3, 2), draft_index=torch.zeros((5, 8), dtype=torch.int64),
        geometry=geom)
    declaration = declare_weights(
        {"draft": bundle}, components=("draft",), layers=("layers",))
    names = {name for name, *_ in declared_views(declaration)}
    # 12 declared draft-layer tensors: the 15 fields minus kv_b_proj, mlp_gate and
    # mlp_up, whose bytes are declared once via the fused kv_b_halves / mlp_gate_up.
    assert len([n for n in names if n.startswith("draft.draft.layers[0].")]) == 12
    assert not any(n.endswith(("kv_b_proj", ".mlp_gate", ".mlp_up"))
                   for n in names if n.startswith("draft.draft.layers[0]."))
    assert "draft.draft.mtp_fusion.eh_proj" in names
    assert "draft.draft.logit_correction.out_proj" in names
    assert "draft.draft.confidence_head.weight" in names
    assert "draft.draft.final_norm" in names
    # The fused draft tensors are materialised once and declared so captured
    # graphs' reads are tracked in the rebuild manifest.
    assert "draft.mlp_gate_up[0]" in names
    assert "draft.kv_b_halves[0][0]" in names and "draft.kv_b_halves[0][1]" in names
    assert "draft.correction_gate_up" in names
    assert not any(n.endswith((".gate_proj", ".up_proj")) for n in names)
    # Shared target tensors are not part of the draft declaration.
    assert not any("embed_tokens" in n or "lm_head" in n or "last_hidden" in n
                   or "draft_index" in n for n in names)


def test_static_layer_weights_declare_fused_gate_up_and_split_kv_b_once():
    """Every decoder layer's static bundle is declared once, with the fused weights the graphs read.

    Regression: ``roots["layers"]`` was a bare tuple, so ``declare_weights(...,
    layers=("layers",))`` resolved nothing and all 42 layers fell through to
    unclassified payload; the unfused gate/up and the dropped BF16 kv_b_proj
    were declared/retained alongside the fused/split tensors they produce.
    """
    from ignition.preparation.rebuild_manifest import declared_views, declare_weights
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight, MXFP8Rows

    from hyperflare_recipes.recipes.hy41 import decoder as Dec
    from hyperflare_recipes.recipes.hy41 import decoder_layer as D

    def packed(n, k):
        rows = MXFP8Rows(
            values=torch.zeros(n, k, dtype=torch.float8_e4m3fn),
            scale_rows=torch.zeros(1, n, k // 32, dtype=torch.uint8),
            scale_mma=torch.zeros(32, 4, (n + 127) // 128, 4, (k + 127) // 128, 1, dtype=torch.uint8),
        )
        return MXFP8LinearWeight(weight=rows, in_features=k, padded_in_features=k, out_features=n)

    hidden = 128
    ihc = D.Hy41IHCWeights(torch.zeros(8, 4 * hidden), torch.zeros(2), torch.zeros(8))
    attn = Dec.Hy41AttentionWeights(
        heads=32, q_a_proj=packed(1024, hidden), q_a_layernorm=torch.zeros(1024),
        q_b_proj=packed(8192, 1024), kv_a_proj_with_mqa=packed(576, hidden),
        kv_a_layernorm=torch.zeros(512), kv_b_proj=None, linear_gate=packed(8192, hidden),
        o_proj=packed(hidden, 8192), sink=torch.zeros(32),
    )
    dense = D.Hy41DenseMLPWeights(
        gate=None, up=None, down=packed(hidden, 16), post_fc2_norm=torch.zeros(hidden),
        gate_up=packed(32, hidden))
    moe_weights = D.Hy41MoEWeights(
        router_weight=torch.zeros(8, hidden), correction_bias=torch.zeros(8),
        pre_expert=torch.zeros(4, hidden), post_expert=torch.zeros(hidden, 4),
        shared=(None, None, torch.zeros(hidden, 4)), shared_gate_up=packed(16, hidden),
        combine_output_norm=torch.zeros(hidden))
    layer0 = weights.Hy41StaticLayerWeights(
        layer=0, sparse=False, attention=attn, key_half=torch.zeros(32, 192, 512),
        value_half=torch.zeros(32, 512, 256), indexer=None, attn_hc=ihc, ffn_hc=ihc,
        input_layernorm=torch.zeros(hidden), post_attention_layernorm=torch.zeros(hidden),
        post_proj_norm=torch.zeros(hidden), dense_mlp=dense, moe=None, engram=None)
    layer1 = weights.Hy41StaticLayerWeights(
        layer=1, sparse=False, attention=attn, key_half=torch.zeros(32, 192, 512),
        value_half=torch.zeros(32, 512, 256), indexer=None, attn_hc=ihc, ffn_hc=ihc,
        input_layernorm=torch.zeros(hidden), post_attention_layernorm=torch.zeros(hidden),
        post_proj_norm=torch.zeros(hidden), dense_mlp=None,
        moe={"weights": moe_weights, "experts": object(), "top_k": 16}, engram=None)

    declaration = declare_weights(
        {"embed_tokens": torch.zeros(1), "norm": torch.zeros(1), "lm_head": torch.zeros(1),
         "layers": weights.Hy41StaticWeights(layers=(layer0, layer1))},
        components=("embed_tokens", "norm", "lm_head"), layers=("layers",))
    names = {name for name, *_ in declared_views(declaration)}
    layer0_names = {n for n in names if n.startswith("layers.layers[0].")}
    assert layer0_names, "static layers must be declared (was an empty tuple root)"
    # Fused gate_up rows are declared per layer, and the unfused gate/up fields
    # (kept as dataclass fields for the CPU oracle) are not declared twice.
    assert "layers.layers[0].dense_mlp.gate_up.weight.values" in names
    assert "layers.layers[1].moe['weights'].shared_gate_up.weight.values" in names
    assert not any(n.endswith((".gate", ".up")) for n in layer0_names)
    # BF16 kv_b_proj was dropped after the split; only the halves are declared.
    assert "layers.layers[0].key_half" in names and "layers.layers[0].value_half" in names
    assert not any(n.endswith(".kv_b_proj") for n in layer0_names)
    assert not any(n.endswith(".gate_proj") for n in names)
    # Routed experts are not declared through Hy41MoEWeights.experts (that field
    # is deliberately outside the declared allowlist): they live on the static
    # layer's ``moe["experts"]`` prepared bundle, reached through the layer.
    assert not any("moe['weights'].experts" in n for n in names)


def test_prepared_dfly_layer_functional_releases_every_projection():
    """``PreparedDFlyLayer.functional`` releases all 7 prepared projections' static outputs.

    Regression: it called only ``history.functional`` and left each bound output
    tensor retained per speculative round shape.
    """
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.hy41.dfly_gpu import PreparedDFlyLayer

    released = []

    class _Proj:
        def __init__(self, name):
            self.name = name

        def functional(self, *, session):
            released.append((self.name, session))
            return self

    class _History:
        def functional(self, *, session):
            released.append(("history", session))
            return self

    layer = object.__new__(PreparedDFlyLayer)
    layer.history = _History()
    for name in ("q_a", "q_b", "kv_a", "linear_gate", "o_proj", "mlp_gate_up", "mlp_down"):
        setattr(layer, name, _Proj(name))
    session = SimpleNamespace()
    assert layer.functional(session=session) is layer
    assert [name for name, _ in released] == [
        "history", "q_a", "q_b", "kv_a", "linear_gate", "o_proj", "mlp_gate_up", "mlp_down"]
    assert all(seen is session for _, seen in released)
