# SPDX-License-Identifier: Apache-2.0

"""Check Glimmer 1.5 NVFP4 metadata, vision math, frontend, and resource costs."""

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes.muse_glimmer.config import ModelConfig
from hyperflare_recipes.recipes.muse_glimmer.recipe import RECIPE, _TEXT_BYTES


@pytest.fixture
def checkpoint():
    path = os.environ.get("FLARE_MUSE_GLIMMER_SNAPSHOT")
    if not path:
        pytest.skip("requires the Glimmer 1.5 NVFP4 checkpoint")
    return Path(path)


@pytest.fixture
def assistant():
    path = os.environ.get("FLARE_MUSE_GLIMMER_ASSISTANT")
    if not path:
        pytest.skip("requires the Glimmer 1.5 NVFP4 assistant checkpoint")
    return Path(path)


def test_checkpoint(checkpoint):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.pool import continuation_layout, page_bytes

    model = ModelConfig.load(checkpoint)
    assert model.vision is not None
    shard = TensorParallelShard(0, 1)
    assert sum(model.attention(i).window == 2048 for i in range(model.layers)) == 39
    assert sum(model.attention(i).rotary_dim == 0 for i in range(model.layers)) == 13
    assert page_bytes(model, shard, kv_dtype="fp8") == RECIPE.ranks[1].page_bytes
    assert page_bytes(model, shard, kv_dtype="bf16") == RECIPE.ranks[1].page_bytes * 2
    layout = continuation_layout(model, shard, kv_dtype="fp8", dflash=False)
    assert layout.row_bytes == RECIPE.plain_ranks[1].state_row_bytes
    assert model.vocabulary_partition(shard) == (0, 202048, 202048)


@pytest.mark.parametrize("name,value", [
    ("num_key_value_heads", 0),
    ("head_dim", 64),
    ("hidden_size", 6656.0),
    ("sliding_window", 4096),
])
def test_reject_incompatible_target_geometry(checkpoint, name, value):
    raw = json.loads((checkpoint / "config.json").read_text())
    raw["text_config"][name] = value
    with pytest.raises(ValueError, match=name):
        ModelConfig.from_dict(raw)


@pytest.mark.parametrize("name", [
    "lm_head",
    "model.language_model.embed_tokens",
    "model.language_model.layers.0.self_attn.gate_proj",
    "model.language_model.layers.51.mlp.down_proj",
    "model.vision_tower.layers.0.attn.q_proj",
    "model.vision_tower.layers.0.mlp.fc1",
])
def test_reject_wrong_activation_precision(checkpoint, name):
    raw = json.loads((checkpoint / "config.json").read_text())
    layer = raw["quantization_config"]["quantized_layers"][name]
    if name == "model.language_model.embed_tokens":
        layer["quant_algo"] = "MXFP8"
    else:
        layer["quant_algo"] = "W4A16_NVFP4" if layer["quant_algo"] != "W4A16_NVFP4" else "NVFP4"
    with pytest.raises(ValueError, match="requires ModelOpt"):
        ModelConfig.from_dict(raw)


def test_assistant_geometry_and_costs(checkpoint, assistant):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_weights import validate_metadata
    from hyperflare_recipes.recipes.muse_glimmer.pool import continuation_layout
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    target = ModelConfig.load(checkpoint)
    config = DraftConfig.load(assistant, target)
    assert config.is_nvfp4
    manifest = inspect_indexed_checkpoint(assistant)
    validate_metadata(manifest, config)
    shard = TensorParallelShard(0, 1)
    full = replace(target, draft=config)
    layout = continuation_layout(full, shard, kv_dtype="fp8")
    assert layout.row_bytes == RECIPE.ranks[1].state_row_bytes
    bf16_layout = continuation_layout(full, shard, kv_dtype="bf16")
    assert bf16_layout.row_bytes == 100 << 20
    context = RECIPE.declared_context(RECIPE.checkpoints[0])
    assert context == 1_048_576
    assert context <= min(target.text["max_position_embeddings"], config.text["max_position_embeddings"])
    params = PreparationConfig(draft_snapshot=assistant, context=context)
    assert params.vision is True
    assert params.kv_cache_dtype == "fp8"
    assert params.completion_token_capacity == 8
    assert all((batch, 1, batch) in params.speculative_round_shapes for batch in (1, 2, 4))
    plain = replace(RECIPE.parameters, speculation=None)
    assert not PreparationConfig(parameters=plain).speculative_round_shapes
    cp = RECIPE.checkpoints[0]
    assert RECIPE.weights_bytes(cp, 1) - RECIPE.weights_bytes(cp, 1, plain) == cp.draft_bytes
    assert RECIPE.weights_bytes(cp, 1, plain) == _TEXT_BYTES + cp.expansion_bytes


def test_local_assistant_requires_weights_not_just_config(tmp_path):
    from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

    asst = tmp_path / "model" / "assistant"
    asst.mkdir(parents=True)
    (asst / "config.json").write_text("{}")
    assert not has_draft_checkpoint_files(asst, allow_sharded=True)
    (asst / "model.safetensors").touch()
    assert has_draft_checkpoint_files(asst, allow_sharded=True)


@pytest.mark.parametrize("field,value", [
    ("target_layer_ids", [0, 12, 24, 36, 48]),
    ("block_size", 8),
    ("mask_token_id", 201817),
    ("output_multiplier", 2.0),
])
def test_reject_incompatible_assistant(checkpoint, assistant, field, value):
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig

    target = ModelConfig.load(checkpoint)
    raw = json.loads((assistant / "config.json").read_text())
    raw["dflash_config"][field] = value
    with pytest.raises(ValueError, match="DFlash"):
        DraftConfig.from_dict(raw, target)


@pytest.mark.parametrize("rank", [0, 1])
def test_two_host_partitions(checkpoint, assistant, rank):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig
    from hyperflare_recipes.recipes.muse_glimmer.pool import continuation_layout, page_bytes

    shard = TensorParallelShard(rank, 2)
    target = ModelConfig.load(checkpoint)
    draft = DraftConfig.load(assistant, target)
    draft.validate_shard(shard)
    model = replace(target, draft=draft)
    assert model.attention(3).local(shard) == (16, 1)
    assert draft.attention.local(shard) == (16, 4)
    assert model.vocabulary_partition(shard) == (
        (0, 101056, 101056) if rank == 0 else (101056, 202048, 101056)
    )
    page = page_bytes(model, shard, kv_dtype="fp8")
    assert page == RECIPE.ranks[2].page_bytes == RECIPE.plain_ranks[2].page_bytes
    for enabled, cost in ((True, RECIPE.ranks[2]), (False, RECIPE.plain_ranks[2])):
        assert continuation_layout(model, shard, kv_dtype="fp8", dflash=enabled).row_bytes == cost.state_row_bytes
    config = PreparationConfig(devices=(0, 0), hosts=("first", "second"), draft_snapshot=assistant)
    assert config.completion_token_capacity == 8
    local = PreparationConfig(devices=(0, 1), hosts=None, draft_snapshot=assistant)
    assert local.hosts is None and local.devices == (0, 1)
    with pytest.raises(ValueError, match="distinct GPUs"):
        replace(config, hosts=None)


@pytest.mark.parametrize("grid_h,grid_w", [(4, 4), (16, 24), (32, 32), (34, 66), (64, 64)])
def test_vision_bilinear_pos_emb_and_window_partition_match_transformers(grid_h, grid_w):
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        get_vision_interpolation_indices_and_weights,
        get_vision_window_index,
    )
    from hyperflare_recipes.recipes.muse_glimmer.vision import (
        POSITION_TABLE,
        bilinear_position_embeddings,
        window_capacity,
        window_partition,
    )

    # Order patches in 2x2 merged blocks, matching Helios PatchMerge / Bracketed layout.
    n = grid_h * grid_w
    bh, bw = grid_h // 2, grid_w // 2
    rows = torch.arange(grid_h).view(bh, 2, 1, 1).expand(bh, 2, bw, 2).permute(0, 2, 1, 3).reshape(n)
    cols = torch.arange(grid_w).view(1, 1, bw, 2).expand(bh, 2, bw, 2).permute(0, 2, 1, 3).reshape(n)
    positions = torch.stack((rows, cols), dim=1)
    live = torch.ones(n, dtype=torch.bool)
    table = torch.randn(POSITION_TABLE, 16)

    # Compare bilinear position embedding against transformers on raster-ordered grid.
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    ref_idx, ref_w = get_vision_interpolation_indices_and_weights(
        grid_thw,
        num_grid_per_side=32,
        mode="bilinear",
        align_corners=False,
        spatial_merge_size=1,
        padding="zeros",
    )
    ref_raster = (table[ref_idx] * ref_w[:, :, None]).sum(dim=1)
    actual_merged = bilinear_position_embeddings(
        table, positions, live, torch.tensor(grid_h), torch.tensor(grid_w)
    )
    raster_index = rows * grid_w + cols
    assert torch.allclose(actual_merged, ref_raster[raster_index], atol=2e-5)

    # Compare window partition against transformers.
    ref_win_idx, ref_cu_win = get_vision_window_index(
        grid_thw, spatial_merge_size=1, window_size=32 * 14, patch_size=14
    )
    max_wins = window_capacity(n, 1)
    perm, inv_perm, cu_win = window_partition(
        positions, live, torch.tensor(grid_h), torch.tensor(grid_w), max_wins
    )
    assert torch.equal(raster_index[perm], ref_win_idx)
    assert torch.equal(perm[inv_perm], torch.arange(n))
    active_wins = len(ref_cu_win) - 1
    assert torch.equal(cu_win[: active_wins + 1], ref_cu_win.to(torch.int32))
    assert bool((cu_win[active_wins + 1 :] == n).all())


def test_patch_embedding_column_permutation_matches_temporal_channel_order():
    from hyperflare_recipes.recipes.muse_glimmer.vision import (
        PIXEL_WIDTH,
        VISION_HIDDEN,
        permute_patch_embedding_weight,
    )

    weight = torch.randn(VISION_HIDDEN, PIXEL_WIDTH, dtype=torch.float64)
    # One RGB patch duplicated temporally: [T=2, C=3, 14, 14] vs Helios [C=3, T=2, 14, 14].
    frame = torch.randn(1, 3, 14, 14, dtype=torch.float64)
    x_tc = frame.unsqueeze(1).expand(1, 2, 3, 14, 14).reshape(1, PIXEL_WIDTH)
    x_ct = frame.unsqueeze(2).expand(1, 3, 2, 14, 14).reshape(1, PIXEL_WIDTH)
    permuted = permute_patch_embedding_weight(weight)
    assert torch.allclose(x_tc @ weight.T, x_ct @ permuted.T, atol=1e-11)


def test_multimodal_frontend_and_language_model_only(checkpoint):
    from hyperflare_recipes.recipes.muse_glimmer.frontend import FRONTEND, prepare_frontend
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig

    # Causal-attention VLMs allow image tokens to cross prefill chunks (span=None).
    assert FRONTEND["image_tokens"] == {"feature_token": 200092, "span": None}

    target = ModelConfig.load(checkpoint)
    mm = prepare_frontend(checkpoint, eos_token_ids=target.text["eos_token_id"], vision=True)
    pm = mm["image"]["patch_merge"]
    assert pm["patch_size"] == 14
    assert pm["min_pixels"] == 784
    assert pm["max_pixels"] == 4096 * 784
    assert pm["image_token"] == "<|patch|>"
    assert pm["start_token"] == "<|image_start|>"
    assert pm["end_token"] == "<|image_end|>"

    text_only = prepare_frontend(checkpoint, eos_token_ids=target.text["eos_token_id"], vision=False)
    assert "image" not in text_only

    lm_only_params = replace(
        RECIPE.parameters,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
        speculation=None,
    )
    cfg = PreparationConfig(parameters=lm_only_params)
    assert cfg.vision is False and cfg.image_concurrency == 0


def test_host_vision_relieves_gpu_vision_bytes_and_requires_vision(tmp_path):
    from hyperflare_recipes.recipes.muse_glimmer.recipe import (
        _VISION_BYTES,
        _VISION_RANK_BYTES,
        _VISION_UPLOAD_BYTES,
    )
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import Host, derive
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from ignition.planning import Gpu
    from hyperflare_recipes.recipes import ResolvedModel

    assert RECIPE.parameters.host_vision is False
    cfg = Configuration(tmp_path / "config.toml", {}, exists=True)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    host = Host((Gpu(0, "Blackwell", "GPU-0", 32 << 30, 31 << 30, (12, 0)),), None)
    native = derive(cfg, model, host, gpus="0", parameters=replace(RECIPE.parameters, max_concurrency=4))
    hosted = derive(
        cfg,
        model,
        host,
        gpus="0",
        parameters=replace(RECIPE.parameters, max_concurrency=4, host_vision=True),
    )
    assert hosted.graph_bytes == native.graph_bytes - _VISION_BYTES
    assert hosted.graph_bytes == native.graph_bytes - (_VISION_RANK_BYTES - _VISION_UPLOAD_BYTES)
    assert hosted.pages > native.pages

    invalid = replace(
        RECIPE.parameters,
        host_vision=True,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
    )
    with pytest.raises(UsageError, match="host-vision"):
        invalid.validate(
            ParameterContext(
                recipe=RECIPE,
                checkpoint=RECIPE.checkpoints[0],
                root=invalid,
                defaults=RECIPE.parameters,
            )
        )


def test_vision_memory_accounting_replicated_on_tp2_and_relieved_by_language_model_only(tmp_path):
    from hyperflare_recipes.recipes.muse_glimmer.recipe import _VISION_RANK_BYTES, _IMAGE_SLOT_BYTES
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import Host, derive
    from ignition.planning import Gpu
    from hyperflare_recipes.recipes import ResolvedModel

    tp1 = RECIPE.ranks[1]
    tp2 = RECIPE.ranks[2]
    assert tp1.vision_bytes == _VISION_RANK_BYTES > 0
    assert tp2.vision_bytes == _VISION_RANK_BYTES
    assert tp1.vision_slot_bytes == _IMAGE_SLOT_BYTES > 0
    assert tp2.vision_slot_bytes == _IMAGE_SLOT_BYTES
    # Vision weights live on replicated RankCosts.vision_bytes, not sharded Checkpoint.device_bytes.
    assert RECIPE.checkpoints[0].device_bytes < 18_500_000_000

    cfg = Configuration(tmp_path / "config.toml", {}, exists=True)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    host1 = Host((Gpu(0, "Blackwell", "GPU-0", 32 << 30, 31 << 30, (12, 0)),), None)
    mm_plan = derive(cfg, model, host1, gpus="0", parameters=replace(RECIPE.parameters, max_concurrency=4))
    lmo_plan = derive(
        cfg,
        model,
        host1,
        gpus="0",
        parameters=replace(
            RECIPE.parameters,
            max_concurrency=4,
            vision=replace(RECIPE.parameters.vision, language_model_only=True),
        ),
    )
    assert lmo_plan.minimum_pages >= mm_plan.minimum_pages
    assert lmo_plan.parameters.vision.effective_image_concurrency(4) == 0
    assert mm_plan.parameters.vision.effective_image_concurrency(4) == 4


def test_two_host_remote_peer_resolves_sharded_embedded_assistant(tmp_path):
    from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import REPOSITORY, REVISION

    snapshot = tmp_path / "glimmer-sharded"
    assistant = snapshot / "assistant"
    assistant.mkdir(parents=True)
    (assistant / "config.json").write_text("{}")
    (assistant / "model.safetensors.index.json").write_text(
        '{"weight_map": {"model.layers.0.weight": "model-00001-of-00002.safetensors"}}'
    )
    (assistant / "model-00001-of-00002.safetensors").write_bytes(b"")

    resolved = resolve_draft_snapshot(
        tmp_path / "head-only-path" / "assistant",
        repository=REPOSITORY,
        revision=REVISION,
        rank=1,
        hosts=("host-a", "host-b"),
        local_subdir=snapshot / "assistant",
        expect_local_subdir=True,
        allow_sharded=True,
    )
    assert resolved == assistant
    with pytest.raises(FileNotFoundError):
        resolve_draft_snapshot(
            tmp_path / "head-only-path" / "assistant",
            repository=REPOSITORY,
            revision=REVISION,
            rank=1,
            hosts=("host-a", "host-b"),
            local_subdir=snapshot / "assistant",
            expect_local_subdir=True,
            allow_sharded=False,
        )


def test_inspect_replacement_handles_minimal_and_invalid_config(tmp_path):
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.muse_glimmer.recipe import inspect_replacement

    minimal = tmp_path / "minimal"
    minimal.mkdir()
    (minimal / "config.json").write_text('{"architectures": ["MuseGlimmerForConditionalGeneration"]}')
    assert inspect_replacement(minimal, RECIPE.checkpoints[0]) is None

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text('{"text_config": {"hidden_size": 128}}')
    with pytest.raises(UsageError):
        inspect_replacement(broken, RECIPE.checkpoints[0])


def test_host_vision_staging_maps_layer_and_tail_weights(monkeypatch):
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.muse_glimmer.vision import PreparedVision

    device = torch.device("cpu")

    def weight(shape):
        return torch.zeros(shape, dtype=torch.bfloat16, device=device)

    layers = [
        SimpleNamespace(
            qkv_weight=weight((12, 4)),
            proj_weight=weight((4, 4)),
            fc1_weight=weight((8, 4)),
            fc2_weight=weight((4, 8)),
        ),
        SimpleNamespace(
            qkv_weight=weight((12, 4)),
            proj_weight=weight((4, 4)),
            fc1_weight=weight((8, 4)),
            fc2_weight=weight((4, 8)),
        ),
    ]
    weights = SimpleNamespace(
        layers=layers,
        patch_embedding=weight((4, 3)),
        position_embedding_table=weight((5, 4)),
        adapter_fc1=weight((6, 4)),
        adapter_fc2=weight((4, 6)),
        projection=weight((5, 4)),
    )
    encoder = PreparedVision.__new__(PreparedVision)

    def reject_empty(*args, **kwargs):
        raise AssertionError("host-vision staging example slab must be zero-initialized")

    monkeypatch.setattr(torch, "empty", reject_empty)
    layer_sources, resident_sources, tail_sources, example_weight = encoder._prepare_staging(
        weights, device
    )
    assert encoder._example_slab is not None
    assert torch.count_nonzero(encoder._example_slab) == 0
    assert len(layer_sources) == len(layers)
    assert all(
        set(sources) == {"qkv_weight", "proj_weight", "fc1_weight", "fc2_weight"}
        for sources in layer_sources
    )
    assert set(resident_sources) == {"patch_embedding", "position_embedding_table"}
    assert set(tail_sources) == {"adapter_fc1", "adapter_fc2", "projection"}
    for sources in (layer_sources[0], resident_sources, tail_sources):
        for source in sources.values():
            example = example_weight(source)
            assert example.shape == source.shape
            assert example.dtype == source.dtype
            assert example.device == source.device
            assert example.is_contiguous()


def test_host_vision_dequantizers_match_independent_reference_on_checkpoint(checkpoint):
    from safetensors import safe_open
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.reference.qwen38_quant import decode_mxfp8, decode_nvfp4
    from hyperflare_recipes.recipes.muse_glimmer.vision import (
        _dequantize_mxfp8,
        _dequantize_w4a16_nvfp4,
    )

    manifest = inspect_indexed_checkpoint(checkpoint)
    files = {}

    def read(name):
        shard = manifest.tensors[name].shard
        if shard not in files:
            files[shard] = safe_open(checkpoint / shard, framework="pt", device="cpu")
        return files[shard].get_tensor(name)

    weight = read("model.vision_tower.layers.0.attn.q_proj.weight")
    scales = read("model.vision_tower.layers.0.attn.q_proj.weight_scale_inv")
    actual = _dequantize_mxfp8(weight, scales)
    expected = decode_mxfp8(weight, scales).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    weight = read("model.vision_tower.layers.0.mlp.fc1.weight")
    scales = read("model.vision_tower.layers.0.mlp.fc1.weight_scale")
    scale2 = read("model.vision_tower.layers.0.mlp.fc1.weight_scale_2")
    actual = _dequantize_w4a16_nvfp4(weight, scales, scale2)
    expected = decode_nvfp4(weight, scales, scale2).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_host_vision_dequantizers_match_reference_and_reject_invalid_storage():
    from hyperflare_recipes.recipes.muse_glimmer.config import FP4_E2M1_TABLE
    from hyperflare_recipes.recipes.muse_glimmer.vision import (
        _dequantize_mxfp8,
        _dequantize_w4a16_nvfp4,
    )

    rows, columns = 2, 64
    weight = (torch.arange(1, rows * columns + 1, dtype=torch.float32) / 8).reshape(rows, columns)
    mxfp8 = weight.to(torch.float8_e4m3fn)
    scales = torch.tensor([[127, 128], [129, 126]], dtype=torch.uint8)
    expected = (
        mxfp8.float().reshape(rows, columns // 32, 32)
        * torch.ldexp(torch.ones((rows, columns // 32)), scales.int() - 127)[..., None]
    ).reshape(rows, columns).to(torch.bfloat16)
    actual = _dequantize_mxfp8(mxfp8, scales)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    e8m0 = scales.view(torch.float8_e8m0fnu)
    torch.testing.assert_close(_dequantize_mxfp8(mxfp8, e8m0), expected, rtol=0, atol=0)

    with pytest.raises(ValueError, match="2D float8_e4m3fn"):
        _dequantize_mxfp8(torch.zeros(rows, columns), scales)
    with pytest.raises(ValueError, match="divisible by 32"):
        _dequantize_mxfp8(torch.zeros(rows, 30, dtype=torch.float8_e4m3fn), scales[:, :1])
    with pytest.raises(ValueError, match="uint8 or float8_e8m0fnu"):
        _dequantize_mxfp8(mxfp8, scales.float())
    with pytest.raises(ValueError, match="cover every 32-column"):
        _dequantize_mxfp8(mxfp8, scales[:1])
    with pytest.raises(ValueError, match="255 encodes NaN"):
        _dequantize_mxfp8(mxfp8, torch.full_like(scales, 255))

    packed = torch.tensor(
        [[0x11, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF],
         [0xF0, 0x0F, 0x55, 0xAA, 0x01, 0x10, 0x77, 0x88]],
        dtype=torch.uint8,
    )
    nv_scales = torch.tensor([[1.0], [0.25]], dtype=torch.float32).to(torch.float8_e4m3fn)
    scale2 = torch.tensor(0.5, dtype=torch.float32)
    lut = torch.tensor(FP4_E2M1_TABLE, dtype=torch.float32)
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    deq = torch.stack((lo, hi), dim=-1).view(2, 1, 16)
    expected_nv = (deq * (nv_scales.float() * 0.5).unsqueeze(-1)).reshape(2, 16).to(torch.bfloat16)
    actual_nv = _dequantize_w4a16_nvfp4(packed, nv_scales, scale2)
    torch.testing.assert_close(actual_nv, expected_nv, rtol=0, atol=0)
    torch.testing.assert_close(
        _dequantize_w4a16_nvfp4(packed, nv_scales, scale2, chunk_rows=1),
        expected_nv,
        rtol=0,
        atol=0,
    )

    with pytest.raises(ValueError, match="2D uint8"):
        _dequantize_w4a16_nvfp4(packed.to(torch.int8), nv_scales, scale2)
    with pytest.raises(ValueError, match="divisible by 8"):
        _dequantize_w4a16_nvfp4(torch.zeros(2, 7, dtype=torch.uint8), nv_scales, scale2)
    with pytest.raises(ValueError, match="2D float8_e4m3fn"):
        _dequantize_w4a16_nvfp4(packed, nv_scales.float(), scale2)
    with pytest.raises(ValueError, match="cover every 16-column"):
        _dequantize_w4a16_nvfp4(packed, nv_scales[:, :0], scale2)
    with pytest.raises(ValueError, match="scalar float32"):
        _dequantize_w4a16_nvfp4(packed, nv_scales, torch.tensor([0.5], dtype=torch.float64))
    with pytest.raises(ValueError, match="positive and finite"):
        _dequantize_w4a16_nvfp4(packed, nv_scales, torch.tensor(0.0, dtype=torch.float32))
    with pytest.raises(ValueError, match="chunk_rows"):
        _dequantize_w4a16_nvfp4(packed, nv_scales, scale2, chunk_rows=0)


def test_host_vision_loader_single_slab_mixed_formats(monkeypatch):
    import math
    from types import SimpleNamespace
    import hyperflare_recipes.recipes.muse_glimmer.vision as vision

    sources = {}
    quantization = {}

    def plain(name, shape, fill=1.0):
        sources[name] = torch.full(shape, fill, dtype=torch.bfloat16)

    def mxfp8(prefix, rows, columns, *, scale_suffix=".weight_scale_inv"):
        sources[prefix + ".weight"] = torch.full(
            (rows, columns), 1.0, dtype=torch.float32
        ).to(torch.float8_e4m3fn)
        sources[prefix + scale_suffix] = torch.full(
            (rows, columns // 32), 127, dtype=torch.uint8
        )
        quantization[prefix] = {"quant_algo": "MXFP8", "group_size": 32}

    def nvfp4(prefix, rows, packed):
        sources[prefix + ".weight"] = torch.full((rows, packed), 0x11, dtype=torch.uint8)
        sources[prefix + ".weight_scale"] = torch.ones(
            (rows, packed // 8), dtype=torch.float32
        ).to(torch.float8_e4m3fn)
        sources[prefix + ".weight_scale_2"] = torch.tensor(0.5, dtype=torch.float32)
        quantization[prefix] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}

    tower = vision.TOWER_PREFIX
    patch = tower + "patch_embedder.patch_embedding"
    position = tower + "patch_embedder.position_embedding_table"
    plain(patch + ".weight", (2, 2), 3.0)
    plain(position + ".weight", (4, 4), 2.0)
    base = tower + "layers.0"
    for role, value in (("q", 1.0), ("k", 2.0), ("v", 3.0)):
        mxfp8(f"{base}.attn.{role}_proj", 2, 32)
        sources[f"{base}.attn.{role}_proj.bias"] = torch.full((2,), value, dtype=torch.bfloat16)
    for name in ("ln_pre", "ln_post"):
        sources[tower + f"{name}.weight"] = torch.ones(4, dtype=torch.bfloat16)
        sources[tower + f"{name}.bias"] = torch.zeros(4, dtype=torch.bfloat16)
    for name in ("norm1", "norm2"):
        sources[f"{base}.{name}.weight"] = torch.ones(4, dtype=torch.bfloat16)
        sources[f"{base}.{name}.bias"] = torch.zeros(4, dtype=torch.bfloat16)
    plain(f"{base}.attn.proj.weight", (3, 2), 4.0)
    sources[f"{base}.attn.proj.bias"] = torch.full((3,), 5.0, dtype=torch.bfloat16)
    nvfp4(f"{base}.mlp.fc1", 2, 8)
    sources[f"{base}.mlp.fc1.bias"] = torch.full((2,), 6.0, dtype=torch.bfloat16)
    mxfp8(f"{base}.mlp.fc2", 3, 32, scale_suffix=".weight_scale")
    sources[f"{base}.mlp.fc2.bias"] = torch.full((3,), 7.0, dtype=torch.bfloat16)
    plain(vision.ADAPTER_PREFIX + "fc1.weight", (2, 4), 8.0)
    plain(vision.ADAPTER_PREFIX + "fc2.weight", (3, 2), 9.0)
    plain(vision.PROJECTION_NAME + ".weight", (2, 3), 10.0)

    load_calls = []
    copy_calls = []

    class FakeLoader:
        def __init__(self):
            self._sources = sources
            self.quantization = quantization
            self.device = torch.device("cpu")
            self._session = SimpleNamespace(flush=lambda: None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def _copy(self, destination, source, *, numeric=True):
            copy_calls.append((tuple(destination.shape), tuple(source.shape)))
            destination.copy_(source)

        def load_tensor(self, name, *, dtype=None, temporary=False):
            load_calls.append((name, temporary))
            return self._sources[name].to(dtype=dtype).clone()

        def linear_format(self, prefix):
            if prefix in self.quantization:
                algo = self.quantization[prefix]["quant_algo"]
                return "mxfp8" if algo == "MXFP8" else "nvfp4"
            source = self._sources[prefix + ".weight"]
            if source.dtype not in (torch.bfloat16, torch.float32) or source.ndim != 2:
                raise ValueError(f"{prefix}: plain vision weight must be a BF16/FP32 matrix")
            return str(source.dtype).removeprefix("torch.")

    loader = FakeLoader()
    monkeypatch.setattr(vision, "GlimmerLoader", lambda *args, **kwargs: loader)
    monkeypatch.setattr(vision, "permute_patch_embedding_weight", lambda tensor: tensor)
    allocations = []

    class Region:
        def __init__(self, nbytes):
            self.buffer = torch.zeros(nbytes, dtype=torch.uint8)
            self.host_view = self.buffer
            self.device_view = self.buffer
            self.nbytes = nbytes

    def allocate(name, shape, dtype):
        assert name == "vision_weights" and dtype is torch.uint8
        nbytes = math.prod(shape) * dtype.itemsize
        region = Region(nbytes)
        allocations.append(region)
        return region

    config = SimpleNamespace(vision={
        "num_hidden_layers": 1,
        "layer_types": ["full_attention"],
        "layer_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 10000.0},
    })
    from ignition.preparation.tensor_metadata import NumericStorage

    with NumericStorage() as numeric:
        weights = vision.VisionWeights._load_host(
            None, config, torch.device("cpu"), progress=None, host_allocator=allocate
        )
    assert len(allocations) == 1
    assert weights.mapped_host_bytes == allocations[0].nbytes
    assert weights.patch_embedding.shape == (2, 2)
    assert weights.position_embedding_table.shape == (4, 4)
    layer = weights.layers[0]
    assert tuple(layer.qkv_weight.shape) == (6, 32)
    assert tuple(layer.qkv_bias.shape) == (6,)
    assert tuple(layer.proj_weight.shape) == (3, 2)
    assert tuple(layer.fc1_weight.shape) == (2, 16)
    assert tuple(layer.fc2_weight.shape) == (3, 32)
    assert weights.adapter_fc1.shape == (2, 4)
    assert weights.adapter_fc2.shape == (3, 2)
    assert weights.projection.shape == (2, 3)
    torch.testing.assert_close(weights.patch_embedding, torch.full((2, 2), 3.0, dtype=torch.bfloat16))
    torch.testing.assert_close(
        weights.layers[0].qkv_bias, torch.tensor([1, 1, 2, 2, 3, 3], dtype=torch.bfloat16)
    )
    torch.testing.assert_close(
        weights.layers[0].fc1_weight, torch.full((2, 16), 0.25, dtype=torch.bfloat16)
    )
    slab_ptr = allocations[0].buffer.data_ptr()
    slab_end = slab_ptr + allocations[0].nbytes
    assert slab_ptr <= weights.layers[0].qkv_weight.data_ptr() < slab_end
    assert not (slab_ptr <= weights.ln_pre[0].data_ptr() < slab_end)
    assert not (slab_ptr <= weights.layers[0].qkv_bias.data_ptr() < slab_end)
    recorded = {address for _, address, _, _ in numeric.entries.values()}
    assert weights.layers[0].qkv_bias.untyped_storage().data_ptr() in recorded
    fused_biases = {f"{base}.attn.{role}_proj.bias" for role in ("q", "k", "v")}
    assert not (fused_biases & {name for name, _ in load_calls})
    assert copy_calls.count(((2,), (2,))) == 3

    bad_sources = dict(sources)
    bad_sources[f"{base}.mlp.fc1.weight"] = torch.zeros(2, 8, dtype=torch.bfloat16)
    bad_loader = FakeLoader()
    bad_loader._sources = bad_sources
    monkeypatch.setattr(vision, "GlimmerLoader", lambda *args, **kwargs: bad_loader)
    with pytest.raises(ValueError, match="invalid W4A16_NVFP4"):
        vision.VisionWeights._load_host(
            None, config, torch.device("cpu"), progress=None, host_allocator=allocate
        )


def test_host_allocator_fallback_and_local_channel_sizing(monkeypatch):
    from types import SimpleNamespace
    from pathlib import Path
    from hyperflare_recipes.components.collectives import one_shot_all_reduce_tokens
    from hyperflare_recipes.recipes.muse_glimmer import bootstrap

    class FakeAllocation:
        def __init__(self, shape, dtype, device, *, write_combined=True):
            self.shape, self.dtype, self.device = shape, dtype, device
            self.write_combined = write_combined
            self.nbytes = shape[0] * dtype.itemsize
            self.host_view = torch.zeros(shape, dtype=dtype)
            self.device_view = self.host_view

    monkeypatch.setattr("ignition.preparation.storage_views.MappedHostAllocation", FakeAllocation)
    host_regions, fallback = [], []
    allocator = bootstrap._make_host_allocator(None, torch.device("cpu"), host_regions, fallback)
    region = allocator("vision_weights", (64,), torch.uint8)
    assert isinstance(region, FakeAllocation) and region.shape == (64,)
    assert region.write_combined is False
    assert host_regions == [region] and fallback == [region]

    class FakeStorage:
        def host_allocate(self, name, shape, dtype):
            return FakeAllocation(shape, dtype, torch.device("cpu"))

    host_regions, fallback = [], []
    allocator = bootstrap._make_host_allocator(
        FakeStorage(), torch.device("cpu"), host_regions, fallback
    )
    region = allocator("vision_weights", (32,), torch.uint8)
    assert host_regions == [region] and fallback == []

    config = bootstrap.PreparationConfig(devices=(0, 1), draft_snapshot=Path("draft"))
    rows = bootstrap._local_channel_rows(config, draft_rows=32, tokens=2048, dma_available=True)
    assert rows["one_shot"] == one_shot_all_reduce_tokens(
        decode_tokens=config.decode_tokens,
        prefill_capacities=bootstrap.prefill_capacities(config.prefill_chunk_size),
        draft_tokens=32,
        prompt_logprobs=config.prompt_logprobs,
    )
    assert rows["one_shot"] < 2048
    assert rows["shortlist"] == 32
    assert rows["target_topk"] == rows["logprob"] == rows["vocabulary"] == config.decode_samples
    fallback_rows = bootstrap._local_channel_rows(
        config, draft_rows=32, tokens=2048, dma_available=False
    )
    assert fallback_rows["one_shot"] == 2048
    a, b, c = SimpleNamespace(), SimpleNamespace(), SimpleNamespace()
    assert bootstrap._unique_resources(a, b, a, None, c) == (a, b, c)


def test_local_dflash_gather_specs_keep_shortlist_collectives_when_nvfp4():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.muse_glimmer import bootstrap

    draft = SimpleNamespace(text={
        "hidden_size": 256,
        "dflash_config": {
            "conv_kernel_size": 4,
            "conv_group_size": 64,
            "selector_top_k": 12,
        },
    })
    rows = {
        "shortlist": 32,
        "target_topk": 4,
        "logprob": 4,
        "vocabulary": 4,
        "embedding": 2048,
    }
    dense = bootstrap._local_dflash_gather_specs(
        SimpleNamespace(dflash=True, draft_body_quantization=None),
        draft,
        rows,
        draft_rows=32,
        world_size=2,
    )
    quantized = bootstrap._local_dflash_gather_specs(
        SimpleNamespace(dflash=True, draft_body_quantization="nvfp4"),
        draft,
        rows,
        draft_rows=32,
        world_size=2,
    )
    assert dense["convolution"] == (32, 2 * 4 * (256 // 64))
    assert "convolution" not in quantized
    assert set(quantized) == {"shortlist", "target_topk", "logprob"}
    for specs in (dense, quantized):
        assert specs["shortlist"] == (32, 128)
        assert specs["target_topk"][0] == specs["logprob"][0] == 4
        assert specs["target_topk"][1] > 0
        assert specs["logprob"][1] > 0
    assert bootstrap._local_dflash_gather_specs(
        SimpleNamespace(dflash=False, draft_body_quantization=None), draft, rows,
        draft_rows=32, world_size=2,
    ) == {}


def test_host_vision_formats_use_real_direct_weight_loader(tmp_path):
    from types import SimpleNamespace
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.muse_glimmer import vision

    layers = {
        "mxfp8": {"quant_algo": "MXFP8", "group_size": 32},
        "nvfp4": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
    }
    (tmp_path / "config.json").write_text(json.dumps({
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": layers,
        },
    }))
    loader = DirectWeightLoader(
        SimpleNamespace(snapshot=tmp_path, metadata_path=tmp_path), "cpu"
    )
    loader._sources["mxfp8.weight"] = torch.zeros((2, 32), dtype=torch.float8_e4m3fn)
    loader._sources["nvfp4.weight"] = torch.zeros((2, 8), dtype=torch.uint8)
    loader._sources["plain.weight"] = torch.zeros((2, 3), dtype=torch.bfloat16)
    loader._sources["fp8.weight"] = torch.zeros((2, 3), dtype=torch.float8_e4m3fn)

    assert vision._vision_weight_format(loader, "mxfp8") == ("mxfp8", (2, 32))
    assert vision._vision_weight_format(loader, "nvfp4") == ("nvfp4", (2, 16))
    assert vision._vision_weight_format(loader, "plain") == ("bfloat16", (2, 3))
    with pytest.raises(ValueError, match="missing quantized_layers"):
        vision._vision_weight_format(loader, "fp8")


def test_prepared_vision_release_examples_clears_staged_weights():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.muse_glimmer.vision import PreparedVision

    def projection():
        return SimpleNamespace(weight=torch.ones(1))

    encoder = PreparedVision.__new__(PreparedVision)
    encoder.patch_embedding = projection()
    encoder.adapter_fc1 = projection()
    encoder.adapter_fc2 = projection()
    encoder.projection = projection()
    encoder.layers = [SimpleNamespace(
        qkv=projection(), proj=projection(), fc1=projection(), fc2=projection(),
    )]
    encoder._example_slab = torch.ones(1)
    encoder._release_examples()
    assert encoder._example_slab is None
    assert encoder.patch_embedding.weight is None
    assert encoder.adapter_fc1.weight is None
    assert encoder.adapter_fc2.weight is None
    assert encoder.projection.weight is None
    for key in ("qkv", "proj", "fc1", "fc2"):
        assert getattr(encoder.layers[0], key).weight is None


def test_mapped_host_allocation_real_signature_accepts_write_combined():
    import inspect
    from ignition.preparation.storage_views import MappedHostAllocation

    parameter = inspect.signature(MappedHostAllocation).parameters.get("write_combined")
    assert parameter is not None
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_muse_host_vision_rank_costs_and_integrated_rejection():
    from types import SimpleNamespace
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext

    params = replace(RECIPE.parameters, host_vision=True)
    discrete = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=params,
        defaults=RECIPE.parameters,
        gpus=(SimpleNamespace(integrated=False),),
    )
    text_only = replace(RECIPE.ranks[1], vision_bytes=0, vision_slot_bytes=0)
    adjusted = params.adjust_rank_costs(text_only, discrete)
    assert adjusted.vision_bytes == 0
    adjusted = params.adjust_rank_costs(RECIPE.ranks[1], discrete)
    assert adjusted.vision_bytes < RECIPE.ranks[1].vision_bytes
    integrated = replace(discrete, gpus=(SimpleNamespace(integrated=True),))
    with pytest.raises(UsageError, match="discrete GPU memory"):
        params.validate(integrated)
    with pytest.raises(UsageError, match="discrete GPU memory"):
        params.adjust_rank_costs(RECIPE.ranks[1], integrated)


def test_native_1m_context_planning_caps_32gb_and_serves_96gb(tmp_path):
    from hyperflare_recipes.recipes import ResolvedModel
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import Host, derive
    from ignition.planning import Gpu

    assert RECIPE.declared_context(RECIPE.checkpoints[0]) == 1_048_576
    assert PreparationConfig(parameters=replace(RECIPE.parameters, speculation=None)).context == 1_048_576

    cfg = Configuration(tmp_path / "config.toml", {}, exists=True)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])

    host_32g = Host((Gpu(0, "Blackwell", "GPU-0", 32 << 30, 31 << 30, (12, 0)),), None)
    plan_32g = derive(cfg, model, host_32g, gpus="0", parameters=RECIPE.parameters)
    assert plan_32g.fits
    assert plan_32g.declared_context == 1_048_576
    assert plan_32g.context == plan_32g.tokens < 1_048_576

    host_96g = Host((Gpu(0, "Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0)),), None)
    plan_96g_fp8 = derive(cfg, model, host_96g, gpus="0", parameters=RECIPE.parameters)
    assert plan_96g_fp8.fits
    assert plan_96g_fp8.declared_context == 1_048_576
    assert plan_96g_fp8.context == 1_048_576

    bf16_params = replace(
        RECIPE.parameters,
        kv_cache_dtype=replace(RECIPE.parameters.kv_cache_dtype, dtype="bf16"),
    )
    plan_96g_bf16 = derive(cfg, model, host_96g, gpus="0", parameters=bf16_params)
    assert plan_96g_bf16.fits
    assert plan_96g_bf16.declared_context == 1_048_576
    assert plan_96g_bf16.context == 1_048_576
