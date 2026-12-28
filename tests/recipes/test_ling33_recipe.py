# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, CLI, config, DCP, KV sizing, routing, KDA metadata, and FakeTensor tests for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import replace
import json
import math

from google.protobuf.json_format import ParseDict
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from ignition import planning
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.preparation import contract as ignition_contract
from ignition.preparation import runtime_core_pb2 as wire

from hyperflare_recipes.recipes import aliases, recipes, resolve
from hyperflare_recipes.recipes.ling33 import contract as ling33_contract
from hyperflare_recipes.recipes.ling33.config import (
    CSA_MAX_SELECTED_TOKENS,
    CSA_POOL_TOPK,
    Ling33Config,
    PAGE_RECORDS,
)
from hyperflare_recipes.recipes.ling33.dcp import (
    ContextShards,
    combine_dcp_attention,
    expand_selected_pools_to_local_slots,
    merge_dcp_candidates,
    merge_two_attention_lse,
    pack_candidates,
)
from hyperflare_recipes.recipes.ling33.moe import (
    route_group_limited_sigmoid,
    swiglu_with_optional_limit,
)
from hyperflare_recipes.recipes.ling33.pool import Ling33Pool, continuation_layout
from hyperflare_recipes.recipes.ling33.recipe import (
    RECIPE,
    SUPPORTED_DCP_SIZES,
    SUPPORTED_WORLD_SIZES,
    continuation_row_bytes,
)
from hyperflare_recipes.recipes.ling33.rotary import (
    BailingRotary,
    apply_interleaved_rope,
)


def _sample_ling33_raw_config() -> dict:
    layer_group = [1, 1, 1, 1, 1, 1, 1, 0] * 9
    limits = [0] * 64 + [10] * 8
    return {
        "model_type": "bailing_moe_v3_vl",
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "image_token_id": 157157,
        "video_token_id": 156909,
        "vision_start_token_id": 157158,
        "vision_end_token_id": 157159,
        "text_config": {
            "num_hidden_layers": 72,
            "hidden_size": 4096,
            "intermediate_size": 10240,
            "first_k_dense_replace": 4,
            "max_position_embeddings": 1048576,
            "moe_intermediate_size": 1280,
            "num_experts_per_tok": 8,
            "num_attention_heads": 64,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_experts": 512,
            "rope_theta": 20000000,
            "rms_norm_eps": 1e-6,
            "head_dim": 128,
            "vocab_size": 157184,
            "routed_scaling_factor": 2.5,
            "n_group": 8,
            "topk_group": 4,
            "moe_shared_expert_intermediate_size": 1280,
            "num_shared_experts": 1,
            "layer_group_size": layer_group,
            "short_conv_kernel_size": 4,
            "gated_attention_proj_granularity_type": "head_wise",
            "no_kda_lora": True,
            "kda_safe_gate": True,
            "kda_lower_bound": -5.0,
            "norm_topk_prob": True,
            "use_attention_residual": False,
            "expert_swiglu_limit_list": limits,
            "share_expert_swiglu_limit_list": limits,
            "use_power_adaptive_activation": False,
            "use_latent_moe": False,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_compress_ratio": 4,
            "index_weighted_pooling": True,
            "index_k_norm_type": "LayerNorm",
            "index_k_norm_eps": 1e-6,
            "indexer_rope_interleave": True,
            "rope_interleave": True,
        },
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "model.visual",
                "linear_proj",
                "lm_head",
                "model.word_embeddings",
            ],
        },
    }


def test_ling33_recipe_registration_cli_and_sampling_defaults():
    assert "ling-3.3-flash" in aliases()
    resolved = resolve("ling-3.3-flash")
    assert resolved.recipe is RECIPE
    assert resolved.checkpoint.repository == "inclusionAI/Ling-3.3-flash"
    assert resolved.checkpoint.architecture == "BailingMoeV3VLForConditionalGeneration"
    assert RECIPE.context == 1_048_576
    assert RECIPE.speculation is None
    assert SUPPORTED_WORLD_SIZES == (4, 8, 16)
    assert SUPPORTED_DCP_SIZES == (1, 2, 4, 8, 16)
    assert RECIPE.sampling_defaults.temperature == 1.0
    assert RECIPE.sampling_defaults.top_p == 0.95
    assert RECIPE.sampling_defaults.top_k == 20

    # Default CLI invocation (omitting --dcp-size) resolves cleanly to DCP=1 (replicated KV).
    default_args = parse_args(["export", "ling-3.3-flash"], recipes=recipes())
    default_params = resolve_parameters(resolved, default_args)
    assert default_params.effective_dcp_size(4) == 1
    ctx4 = planning.ParameterContext(
        recipe=RECIPE, checkpoint=resolved.checkpoint, world_size=4
    )
    assert default_params.context_parallel.graph_credits == ()
    assert default_params.context_parallel.to_dict(ctx4) == {
        "context_parallel": False,
        "context_parallel_size": 1,
    }
    assert default_params.context_parallel.reproduction_args(ctx4) == []
    assert dict(
        (k, v) for k, _, v in default_params.context_parallel.manifest_parameters(ctx4)
    ) == {"context_parallel": False, "context_parallel_size": 0}

    # Explicit --dcp-size 4 enables DCP=4 cleanly through CLI resolution.
    args = parse_args(
        [
            "export",
            "ling-3.3-flash",
            "--dcp-size",
            "4",
            "--native-dense-activations",
        ],
        recipes=recipes(),
    )
    params = resolve_parameters(resolved, args)
    assert params.context_parallel.enabled is True
    assert params.context_parallel.size == 4
    assert params.effective_dcp_size(4) == 4
    assert params.context_parallel.to_dict(ctx4) == {
        "context_parallel": True,
        "context_parallel_size": 4,
    }
    assert params.context_parallel.reproduction_args(ctx4) == ["--dcp-size", "4"]
    assert dict(
        (k, v) for k, _, v in params.context_parallel.manifest_parameters(ctx4)
    ) == {"context_parallel": True, "context_parallel_size": 4}
    assert params.native_dense_activations.enabled is True
    assert params.speculation is None

    # --no-context-parallel disables DCP cleanly and conflicts with --dcp-size > 1.
    no_cp_args = parse_args(
        ["export", "ling-3.3-flash", "--no-context-parallel"], recipes=recipes()
    )
    no_cp_params = resolve_parameters(resolved, no_cp_args)
    assert no_cp_params.effective_dcp_size(4) == 1
    assert no_cp_params.context_parallel.reproduction_args(ctx4) == [
        "--no-context-parallel"
    ]
    conflict_args = parse_args(
        ["export", "ling-3.3-flash", "--no-context-parallel", "--dcp-size", "4"],
        recipes=recipes(),
    )
    with pytest.raises(UsageError, match="--no-context-parallel"):
        resolve_parameters(resolved, conflict_args)


@pytest.mark.parametrize(
    "world_size,cli_flags,expected_dcp",
    [
        (4, [], 1),
        (4, ["--dcp-size", "1"], 1),
        (4, ["--no-context-parallel"], 1),
        (4, ["--dcp-size", "2"], 2),
        (4, ["--dcp-size", "4"], 4),
        (8, [], 1),
        (8, ["--dcp-size", "4"], 4),
        (8, ["--dcp-size", "8"], 8),
        (16, ["--dcp-size", "4"], 4),
        (16, ["--dcp-size", "16"], 16),
    ],
)
def test_ling33_planning_and_dcp_page_scaling(world_size, cli_flags, expected_dcp):
    resolved = resolve("ling-3.3-flash")
    args = parse_args(
        ["export", "ling-3.3-flash", "--max-concurrency", "1", *cli_flags],
        recipes=recipes(),
    )
    params = resolve_parameters(resolved, args)
    gpus = tuple(
        planning.Gpu(i, "SM120", f"GPU-{i}", 180 << 30, 178 << 30, (12, 0))
        for i in range(world_size)
    )
    plan = planning.fit(
        resolved.recipe, resolved.checkpoint, gpus, parameters=params, reserve_bytes=0
    )
    assert plan.world_size == world_size
    assert plan.parameters.effective_dcp_size(world_size) == expected_dcp
    assert plan.page_tokens == 256 * expected_dcp
    ctx = planning.ParameterContext(
        recipe=RECIPE, checkpoint=resolved.checkpoint, world_size=world_size
    )
    expected_enabled = expected_dcp > 1
    assert plan.parameters.context_parallel.to_dict(ctx) == {
        "context_parallel": expected_enabled,
        "context_parallel_size": expected_dcp,
    }
    assert dict(
        (k, v) for k, _, v in plan.parameters.context_parallel.manifest_parameters(ctx)
    ) == {
        "context_parallel": expected_enabled,
        "context_parallel_size": expected_dcp if expected_enabled else 0,
    }


def test_ling33_invalid_dcp_and_world_size_rejected():
    resolved = resolve("ling-3.3-flash")
    params = replace(
        resolved.recipe.parameters,
        context_parallel=replace(
            resolved.recipe.parameters.context_parallel, enabled=True, size=8
        ),
    )
    with pytest.raises(UsageError):
        params.validate(
            planning.ParameterContext(
                recipe=RECIPE,
                checkpoint=resolved.checkpoint,
                world_size=4,
            )
        )
    with pytest.raises(UsageError):
        resolved.recipe.parameters.validate(
            planning.ParameterContext(
                recipe=RECIPE,
                checkpoint=resolved.checkpoint,
                world_size=1,
            )
        )


def test_ling33_config_parsing_and_layout(tmp_path):
    raw = _sample_ling33_raw_config()
    (tmp_path / "config.json").write_text(json.dumps(raw))
    cfg = Ling33Config.load(tmp_path)
    assert cfg.num_layers == 72
    assert len(cfg.kda_layer_indices) == 63
    assert cfg.mla_layer_indices == (7, 15, 23, 31, 39, 47, 55, 63, 71)
    assert cfg.first_k_dense_replace == 4
    assert all(cfg.expert_swiglu_limits[i] is None for i in range(64))
    assert all(cfg.expert_swiglu_limits[i] == 10.0 for i in range(64, 72))
    assert all(cfg.shared_swiglu_limits[i] is None for i in range(64))
    assert all(cfg.shared_swiglu_limits[i] == 10.0 for i in range(64, 72))


def test_ling33_pool_and_contract_kv_replication_and_partial_page_codecs():
    raw = _sample_ling33_raw_config()
    cfg = Ling33Config.from_dict(raw)
    for world in (1, 4, 8):
        layout = continuation_layout(cfg.layer_types, world)
        assert layout.row_bytes == continuation_row_bytes(world)

    # Verify lossless codecs match both full cache planes and state_pool partial pages.
    latent_656 = getattr(ignition_contract.CodecEncoding, "LATENT_656", None)
    if latent_656 is not None:
        assert (
            ling33_contract.checkpoint_encoding(
                "cache.7.latent", torch.uint8, (2, 256, 656)
            )
            == latent_656
        )
        assert (
            ling33_contract.checkpoint_encoding(
                "layer7.latent_page", torch.uint8, (256, 656)
            )
            == latent_656
        )
    assert (
        ling33_contract.checkpoint_encoding("cache.7.index", torch.uint8, (2, 64, 132))
        == ignition_contract.CodecEncoding.INDEX_132
    )
    assert (
        ling33_contract.checkpoint_encoding("layer7.index_page", torch.uint8, (64, 132))
        == ignition_contract.CodecEncoding.INDEX_132
    )

    # Allocate a compact 8-layer slice (7 KDA + 1 CSA MLA) to test pool & protobuf roundtrip cleanly.
    mini_types = ("kda",) * 7 + ("csa_mla",)
    pool = Ling33Pool.allocate(mini_types, world_size=4, slots=3, pages=2, device="cpu")
    assert pool.page_bytes == PAGE_RECORDS * 656 + 64 * 132

    for dcp_size, expected_replicated in ((1, True), (4, False)):
        buffers = {}
        contract_dict = ling33_contract.prepare(
            {},
            buffers,
            pool,
            page_tokens=PAGE_RECORDS * dcp_size,
            replicated=(dcp_size == 1),
        )
        parsed = ParseDict(contract_dict, wire.ModelContract())
        reloaded = wire.ModelContract()
        reloaded.ParseFromString(parsed.SerializeToString())
        regions = {r.storage.buffer: r for r in reloaded.cache.regions}
        assert regions["state_pool"].replicated is False
        assert regions["cache.7.latent"].replicated is expected_replicated
        assert regions["cache.7.index"].replicated is expected_replicated


@pytest.mark.parametrize("world", [1, 2, 4, 8, 16])
def test_dcp_c4_shards_partition_every_position_exactly(world):
    total_tokens = 256 * world + 17
    positions = torch.arange(total_tokens, dtype=torch.int64)
    tables = torch.arange(4, dtype=torch.int32).unsqueeze(0).expand(total_tokens, -1)

    owned_counts = torch.zeros(total_tokens, dtype=torch.int64)
    for rank in range(world):
        shards = ContextShards.on(rank, world, "cpu")
        slots = shards.token_slots(positions, tables)
        owned_counts += (slots >= 0).long()
        # Every 4-token CSA block must be 100% owned by a single rank.
        full = (total_tokens // 4) * 4
        blk = (slots[:full] >= 0).view(-1, 4)
        assert torch.equal(blk.all(dim=-1), blk.any(dim=-1))
        assert int(shards.local_tokens(torch.tensor([total_tokens])).item()) == int(
            (slots >= 0).sum().item()
        )
        assert int(shards.local_pools(torch.tensor([total_tokens // 4])).item()) == int(
            blk.all(dim=-1).sum().item()
        )
    assert torch.all(owned_counts == 1)


def test_dcp_candidate_merge_and_slot_expansion_including_incomplete_tail():
    # Verify global top-512 C4 merge across 4 DCP ranks equals single-rank full sort.
    torch.manual_seed(7)
    world = 4
    rows = 3
    pools_per_rank = 600
    total_pools = world * pools_per_rank
    all_scores = torch.randn(rows, total_pools)
    expected_top = torch.topk(all_scores, k=CSA_POOL_TOPK, dim=-1).indices

    g_pools_list, g_scores_list = [], []
    for rank in range(world):
        shards = ContextShards.on(rank, world, "cpu")
        rank_scores = all_scores[:, rank::world]
        top_s, top_i = torch.topk(rank_scores, k=CSA_POOL_TOPK, dim=-1)
        gp, gs = pack_candidates(top_i, top_s, shards)
        g_pools_list.append(gp)
        g_scores_list.append(gs)

    merged = merge_dcp_candidates(
        torch.cat(g_pools_list, dim=-1), torch.cat(g_scores_list, dim=-1)
    )
    assert torch.equal(
        merged.sort(dim=-1).values, expected_top.to(torch.int32).sort(dim=-1).values
    )

    # Verify incomplete trailing block (<4 tokens) is always included outside the 512-block budget.
    pos = torch.tensor(
        [2050, 9600, 9602], dtype=torch.int64
    )  # rem = 3, 0, 0 -> 2051, 2052, 2056 visible
    tables = torch.arange(40, dtype=torch.int32).unsqueeze(0).expand(rows, -1)
    shards1 = ContextShards.on(0, 1, "cpu")
    slots, counts = expand_selected_pools_to_local_slots(merged, pos, tables, shards1)
    assert slots.shape == (rows, CSA_MAX_SELECTED_TOKENS)
    assert counts.tolist() == [2051, 2049, 2051]
    assert set(slots[0, :2051].tolist()) == set(range(2051))


def test_dcp_lse_combine_matches_full_softmax_and_guards_empty_nan_shard():
    torch.manual_seed(11)
    q = torch.randn(2, 8, 64)
    k = torch.randn(40, 64)
    v = torch.randn(40, 32)
    scale = 64**-0.5
    full_logits = torch.einsum("rhd,kd->rhk", q, k) * scale
    ref = torch.einsum("rhk,kd->rhd", full_logits.softmax(dim=-1), v)

    partials, lses = [], []
    for rank in range(4):
        idx = torch.arange(rank, 40, 4)
        logits = torch.einsum("rhd,kd->rhk", q, k[idx]) * scale
        lse_nat = torch.logsumexp(logits, dim=-1)
        out = torch.einsum("rhk,kd->rhd", logits.softmax(dim=-1), v[idx])
        partials.append(out)
        lses.append(lse_nat / math.log(2.0))
    combined = combine_dcp_attention(
        torch.stack(partials, 0), torch.stack(lses, 0), lse_base2=True
    )
    assert torch.allclose(combined, ref, atol=1e-5, rtol=1e-5)

    # Guard 0.0 * NaN when an empty shard has LSE = -inf and NaN partial output.
    good_out = torch.randn(2, 4, 16)
    good_lse = torch.zeros(2, 4)
    nan_out = torch.full_like(good_out, float("nan"))
    neg_inf_lse = torch.full_like(good_lse, float("-inf"))
    merged_two, merged_lse = merge_two_attention_lse(
        good_out, good_lse, nan_out, neg_inf_lse
    )
    assert torch.isfinite(merged_two).all() and torch.isfinite(merged_lse).all()
    assert torch.allclose(merged_two, good_out, atol=1e-6)
    merged_dcp = combine_dcp_attention(
        torch.stack([good_out, nan_out], dim=0),
        torch.stack([good_lse, neg_inf_lse], dim=0),
        lse_base2=False,
    )
    assert torch.isfinite(merged_dcp).all()
    assert torch.allclose(merged_dcp, good_out, atol=1e-6)


def test_routing_swiglu_limit_and_rotary():
    torch.manual_seed(13)
    x = torch.randn(5, 64, dtype=torch.bfloat16)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    bias = torch.randn(32, dtype=torch.float32) * 0.1
    idx, wt = route_group_limited_sigmoid(
        torch.nn.functional.linear(x, w),
        bias,
        num_experts_per_tok=4,
        n_group=4,
        topk_group=2,
        routed_scaling_factor=2.5,
    )
    assert idx.shape == (5, 4) and wt.shape == (5, 4)
    assert torch.allclose(wt.sum(dim=-1), torch.full((5,), 2.5), atol=1e-5)

    # SwiGLU clamping check: post-SiLU gate max=10, up in [-10, 10].
    gate = torch.tensor([15.0, -2.0, 5.0])
    up = torch.tensor([20.0, -20.0, 3.0])
    out = swiglu_with_optional_limit(gate, up, swiglu_limit=10.0)
    assert torch.isclose(out[0], torch.tensor(100.0))
    assert torch.isclose(out[1], torch.nn.functional.silu(gate[1]) * (-10.0))
    assert torch.isclose(out[2], torch.nn.functional.silu(gate[2]) * 3.0)

    # 1D interleaved RoPE check.
    rot = BailingRotary(64, 20_000_000.0, "cpu")
    pos1 = torch.arange(6, dtype=torch.int64)
    c1, s1 = rot.cos_sin(pos1)
    assert c1.shape == (6, 64) and s1.shape == (6, 64)
    assert torch.allclose(
        c1.float() * c1.float() + s1.float() * s1.float(),
        torch.ones_like(c1, dtype=torch.float32),
        atol=1e-2,
    )


def test_fake_tensor_tracing_for_routing_rotary_and_dcp():
    with FakeTensorMode():
        x = torch.empty((4, 128), dtype=torch.bfloat16)
        w = torch.empty((32, 128), dtype=torch.bfloat16)
        b = torch.empty((32,), dtype=torch.float32)
        idx, wt = route_group_limited_sigmoid(
            torch.nn.functional.linear(x, w),
            b,
            num_experts_per_tok=4,
            n_group=4,
            topk_group=2,
            routed_scaling_factor=2.5,
        )
        assert idx.shape == (4, 4) and wt.shape == (4, 4)
        q = torch.empty((4, 8, 64), dtype=torch.bfloat16)
        cos = torch.empty((4, 64), dtype=torch.bfloat16)
        sin = torch.empty((4, 64), dtype=torch.bfloat16)
        q_rot = apply_interleaved_rope(q, cos, sin)
        assert q_rot.shape == (4, 8, 64)


def test_ling33_chat_template_patch_and_usage(tmp_path):
    """Verify chat_template.patch.json structure, corruption rejection, and recipe.usage()."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.ling33.frontend import ASSETS, chat_template_asset
    from hyperflare_recipes.recipes.ling33.recipe import usage

    patch = json.loads((ASSETS / "chat_template.patch.json").read_text())
    assert patch["source"]["repository"] == "inclusionAI/Ling-3.3-flash"
    assert len(patch["insertions"]) == 6
    assert patch["insertions"] == sorted(patch["insertions"])

    # Corrupt template bytes must fail closed with SHA-256 mismatch.
    (tmp_path / "chat_template.jinja").write_text("corrupted template")
    with pytest.raises(ValueError, match="SHA-256"):
        chat_template_asset(tmp_path)

    # Single-rank and multi-rank usage() reporting from PreparedModel.memory_report.
    single = usage(
        SimpleNamespace(memory_report={"pages": 128, "free_device_bytes": 4 << 30})
    )
    assert (
        len(single) == 1
        and single[0].pages == 128
        and single[0].free_bytes == (4 << 30)
    )
    multi = usage(
        SimpleNamespace(
            memory_report={
                "ranks": (
                    {"pages": 256, "free_device_bytes": 8 << 30},
                    {"pages": 256, "free_device_bytes": 7 << 30},
                )
            }
        )
    )
    assert len(multi) == 2 and multi[1].free_bytes == (7 << 30)


def test_ling33_weight_loader_indexed_safetensors_sharding_and_declare_weights(
    tmp_path,
):
    """Verify indexed Block-FP8 + BF16 + native FP32 router loading, TP/EP sharding, and declare_weights."""
    from safetensors.torch import save_file
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.ling33.weights import Ling33WeightLoader
    from ignition.preparation.rebuild_manifest import declare_weights

    hidden, vocab = (
        256,
        260,
    )  # 260 tests 64-aligned vocab padding (260 -> 320 -> 80/rank @ TP4)
    heads, head_dim = 4, 128
    inter_dense = 512
    inter_moe = 256
    inter_shared = 640
    num_experts = 8
    raw_cfg = {
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": hidden,
            "intermediate_size": inter_dense,
            "first_k_dense_replace": 1,
            "moe_intermediate_size": inter_moe,
            "num_experts_per_tok": 2,
            "num_attention_heads": heads,
            "q_lora_rank": 128,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_experts": num_experts,
            "rope_theta": 20_000_000.0,
            "rms_norm_eps": 1e-6,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "routed_scaling_factor": 2.5,
            "n_group": 2,
            "topk_group": 1,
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
            "index_k_norm_eps": 1e-6,
            "indexer_rope_interleave": True,
            "rope_interleave": True,
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg))

    def _fp8(rows, cols):
        return (
            torch.zeros((rows, cols), dtype=torch.float8_e4m3fn),
            torch.ones(((rows + 127) // 128, (cols + 127) // 128), dtype=torch.float32),
        )

    tensors: dict[str, torch.Tensor] = {
        "model.word_embeddings.weight": torch.randn(
            vocab, hidden, dtype=torch.bfloat16
        ),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
    }

    def _put_fp8(name, rows, cols):
        w, s = _fp8(rows, cols)
        tensors[f"{name}.weight"] = w
        tensors[f"{name}.weight_scale_inv"] = s

    # Layer 0: KDA + Dense MLP
    tensors["model.layers.0.input_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    tensors["model.layers.0.post_attention_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    for proj in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
        _put_fp8(f"model.layers.0.attention.{proj}", heads * head_dim, hidden)
    _put_fp8("model.layers.0.attention.o_proj", hidden, heads * head_dim)
    tensors["model.layers.0.attention.b_proj.weight"] = torch.randn(
        heads, hidden, dtype=torch.bfloat16
    )
    for conv in ("q_conv1d", "k_conv1d", "v_conv1d"):
        tensors[f"model.layers.0.attention.{conv}.weight"] = torch.randn(
            heads * head_dim, 1, 4, dtype=torch.bfloat16
        )
    tensors["model.layers.0.attention.A_log"] = torch.zeros(heads, dtype=torch.float32)
    tensors["model.layers.0.attention.dt_bias"] = torch.zeros(
        heads * head_dim, dtype=torch.float32
    )
    tensors["model.layers.0.attention.o_norm.weight"] = torch.ones(
        head_dim, dtype=torch.bfloat16
    )
    _put_fp8("model.layers.0.mlp.gate_proj", inter_dense, hidden)
    _put_fp8("model.layers.0.mlp.up_proj", inter_dense, hidden)
    _put_fp8("model.layers.0.mlp.down_proj", hidden, inter_dense)

    # Layer 1: CSA MLA + MoE (gate.weight stored in FP32 matching router_dtype="fp32")
    tensors["model.layers.1.input_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    tensors["model.layers.1.post_attention_layernorm.weight"] = torch.ones(
        hidden, dtype=torch.bfloat16
    )
    _put_fp8("model.layers.1.attention.q_a_proj", 128, hidden)
    tensors["model.layers.1.attention.q_a_layernorm.weight"] = torch.ones(
        128, dtype=torch.bfloat16
    )
    _put_fp8("model.layers.1.attention.q_b_proj", heads * 192, 128)
    _put_fp8("model.layers.1.attention.kv_a_proj_with_mqa", 576, hidden)
    tensors["model.layers.1.attention.kv_a_layernorm.weight"] = torch.ones(
        512, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.w_kc"] = torch.randn(
        heads, 128, 512, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.w_vc"] = torch.randn(
        heads, 512, 128, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.g_proj.weight"] = torch.randn(
        heads, hidden, dtype=torch.bfloat16
    )
    _put_fp8("model.layers.1.attention.dense", hidden, heads * 128)
    tensors["model.layers.1.attention.indexer.wq_b.weight"] = torch.randn(
        32 * 128, 128, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.wk.weight"] = torch.randn(
        128, hidden, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.wk_gate.weight"] = torch.randn(
        128, hidden, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.wk_gate_ape"] = torch.randn(
        4, 128, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.k_norm.weight"] = torch.ones(
        128, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.k_norm.bias"] = torch.zeros(
        128, dtype=torch.bfloat16
    )
    tensors["model.layers.1.attention.indexer.weights_proj.weight"] = torch.randn(
        32, hidden, dtype=torch.bfloat16
    )
    tensors["model.layers.1.mlp.gate.weight"] = torch.randn(
        num_experts, hidden, dtype=torch.float32
    )
    tensors["model.layers.1.mlp.gate.expert_bias"] = torch.zeros(
        num_experts, dtype=torch.float32
    )
    _put_fp8("model.layers.1.mlp.shared_experts.gate_proj", inter_shared, hidden)
    _put_fp8("model.layers.1.mlp.shared_experts.up_proj", inter_shared, hidden)
    _put_fp8("model.layers.1.mlp.shared_experts.down_proj", hidden, inter_shared)
    for e in range(num_experts):
        _put_fp8(f"model.layers.1.mlp.experts.{e}.gate_proj", inter_moe, hidden)
        _put_fp8(f"model.layers.1.mlp.experts.{e}.up_proj", inter_moe, hidden)
        _put_fp8(f"model.layers.1.mlp.experts.{e}.down_proj", hidden, inter_moe)

    shard_file = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_file))
    index = {
        "metadata": {
            "total_size": sum(t.numel() * t.element_size() for t in tensors.values())
        },
        "weight_map": {k: shard_file for k in tensors},
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    cfg = Ling33Config.load(tmp_path)
    for rank in (0, 3):
        shard = TensorParallelShard(rank, 4)
        loader = Ling33WeightLoader(tmp_path, cfg, shard, "cpu")
        loaded = loader.load()
        assert loader.manifest.shards
        # Native FP32 router_weight preserved (router_dtype="fp32").
        assert loaded.layers[1].mlp.router_weight.dtype == torch.float32
        # Vocabulary-sharded lm_head: 260 padded to 320 (4 * 80, 64-aligned partition).
        v0, v1 = shard.padded_partition(vocab, alignment=64)
        assert loaded.head.shape == (v1 - v0, hidden)
        # kv_a_proj padded 576 -> 640 for BlockFP8Projection.
        assert loaded.layers[1].attention.kv_a_proj.values.shape == (640, hidden)
        # TP-sharded shared_experts along exact 128-row Block-FP8 boundaries:
        # 640 = 5x128 across TP4 -> rank 0 owns 256, ranks 1..3 own 128 (all padded to 256).
        shared = loaded.layers[1].mlp.shared_expert
        assert shared.gate_up_proj.values.shape == (512, hidden)
        assert shared.down_proj.values.shape == (hidden, 256)
        assert shared.valid_intermediate == (256 if rank == 0 else 128)
        # EP-sharded routed experts: 8 / 4 = 2 per rank, offset = rank * 2, total = 8.
        exp = loaded.layers[1].mlp.experts
        assert exp.w1_weight.shape == (2, 2 * inter_moe, hidden)
        assert exp.expert_offset == rank * 2 and exp.total_experts == num_experts
        # @weight_container + declare_weights works cleanly on Ling33Weights.
        manifest_weights = declare_weights(
            loaded,
            components={"embedding": "embedding", "norm": "norm", "head": "head"},
        )
        assert loaded in manifest_weights.roots.values()


def test_negative_expert_bias_never_routes_to_excluded_group():
    """Verify group-limited sigmoid routing masks excluded groups with -inf (not 0.0) under negative bias."""
    logits = torch.zeros((2, 8), dtype=torch.float32)
    logits[:, :4] = 2.0
    logits[:, 4:] = -2.0
    bias = torch.tensor([-2.0, -2.0, -2.0, -2.0, -5.0, -5.0, -5.0, -5.0])
    idx, wt = route_group_limited_sigmoid(
        logits,
        bias,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=2.5,
    )
    assert (idx < 4).all(), (
        f"Excluded group leaked into top-k under negative bias: {idx}"
    )
    assert torch.allclose(wt.sum(dim=-1), torch.full((2,), 2.5), atol=1e-5)


def test_official_ling33_token_ids_and_continuation_row_bytes():
    """Verify rejected multimodal token IDs match official config and continuation_row_bytes matches layout."""
    from hyperflare_recipes.recipes.ling33.contract import (
        IMAGE_END_TOKEN_ID,
        IMAGE_PATCH_TOKEN_ID,
        IMAGE_START_TOKEN_ID,
        VIDEO_END_TOKEN_ID,
        VIDEO_PATCH_TOKEN_ID,
        VIDEO_START_TOKEN_ID,
    )

    assert (IMAGE_PATCH_TOKEN_ID, IMAGE_START_TOKEN_ID, IMAGE_END_TOKEN_ID) == (
        157157,
        157158,
        157159,
    )
    assert (VIDEO_PATCH_TOKEN_ID, VIDEO_START_TOKEN_ID, VIDEO_END_TOKEN_ID) == (
        156909,
        157160,
        157161,
    )

    cfg = Ling33Config.from_dict(_sample_ling33_raw_config())
    assert cfg.eos_token_ids == (156892,)
    for world in (1, 2, 4, 8, 16):
        layout = continuation_layout(cfg.layer_types, world)
        expected = continuation_row_bytes(world)
        assert layout.row_bytes == expected, (
            f"world={world}: layout.row_bytes={layout.row_bytes} != {expected}"
        )


def test_bind_step_metadata_masks_inactive_kda_rows_and_sets_accepted_tokens_one():
    """Verify _bind_step_metadata masks inactive padded rows so KDA never touches row 0/unowned state."""
    from hyperflare_recipes.components.paged_batch import Metadata as BatchMetadata
    from hyperflare_recipes.recipes.ling33.bootstrap import _bind_step_metadata
    from hyperflare_recipes.recipes.ling33.kda import KDAMetadata
    from hyperflare_recipes.recipes.ling33.state import StepMetadata

    # Decode batch with capacity=4, 2 active rows (state_rows 3, 5) and 2 inactive padded rows (lengths=0, stale state_rows=7, 0).
    seqs, blocks = 4, 4
    bmeta_dec = BatchMetadata.allocate(seqs, seqs, blocks, "cpu", steering=False)
    bmeta_dec.positions.copy_(torch.tensor([10, 20, 0, 0], dtype=torch.int64))
    bmeta_dec.lengths.copy_(torch.tensor([1, 1, 0, 0], dtype=torch.int32))
    bmeta_dec.starts.copy_(torch.tensor([10, 0, 0, 0], dtype=torch.int64))
    bmeta_dec.state_rows.copy_(torch.tensor([3, 5, 7, 0], dtype=torch.int64))
    bmeta_dec.query_start_loc.copy_(torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32))
    bmeta_dec.live_counts.copy_(torch.tensor([2, 2], dtype=torch.int32))

    kda_dec = KDAMetadata.allocate(seqs, "cpu")
    step_dec = StepMetadata.allocate(seqs, seqs, blocks, "cpu", token_table=True)
    # Simulate left-packed decode with an inactive leading submission row (row 0 = -1 pages,
    # live tokens packed at token 0 -> request 1, token 1 -> request 2).
    bmeta_dec.requests.copy_(torch.tensor([1, 2, 3, 3], dtype=torch.int32))
    bmeta_dec.page_table.copy_(
        torch.tensor(
            [[-1, -1, -1, -1], [10, 11, -1, -1], [20, 21, -1, -1], [-1, -1, -1, -1]],
            dtype=torch.int32,
        )
    )
    bmeta_dec.token_page_table.copy_(bmeta_dec.page_table[bmeta_dec.requests.long()])
    _bind_step_metadata(bmeta_dec, kda_dec, step_dec, mode="decode")

    assert kda_dec.convolution_slots.tolist() == [3, 5, -1, -1]
    assert kda_dec.fresh.tolist() == [False, True, False, False]
    assert kda_dec.state_indices[:, 0].tolist() == [3, 5, 0, 0]
    assert kda_dec.accepted_tokens.tolist() == [1, 1, 1, 1]
    assert step_dec.state_slots.tolist() == [3, 5, 0, 0]
    assert step_dec.token_block_table is not None
    assert step_dec.token_block_table[0].tolist() == [10, 11, -1, -1]
    assert step_dec.token_block_table[1].tolist() == [20, 21, -1, -1]

    # Prefill with 1 active chunk (length=6, start=4) and 1 inactive row (length=0, start=0).
    tokens, pseqs = 8, 2
    bmeta_pre = BatchMetadata.allocate(tokens, pseqs, blocks, "cpu", steering=False)
    bmeta_pre.positions.copy_(torch.tensor([4, 5, 6, 7, 8, 9, 0, 0], dtype=torch.int64))
    bmeta_pre.lengths.copy_(torch.tensor([6, 0], dtype=torch.int32))
    bmeta_pre.starts.copy_(torch.tensor([4, 0], dtype=torch.int64))
    bmeta_pre.state_rows.copy_(torch.tensor([2, 9], dtype=torch.int64))
    bmeta_pre.query_start_loc.copy_(torch.tensor([0, 6, 6], dtype=torch.int32))
    bmeta_pre.live_counts.copy_(torch.tensor([6, 1], dtype=torch.int32))

    kda_pre = KDAMetadata.allocate(pseqs, "cpu")
    step_pre = StepMetadata.allocate(tokens, pseqs, blocks, "cpu")
    _bind_step_metadata(bmeta_pre, kda_pre, step_pre, mode="prefill")

    assert kda_pre.convolution_slots.tolist() == [2, -1]
    assert kda_pre.fresh.tolist() == [False, False]
    assert kda_pre.initial_state_indices.tolist() == [2, 0]
    assert kda_pre.final_state_indices.tolist() == [2, 0]
    assert kda_pre.accepted_tokens.tolist() == [1, 1]


def test_virtual_extent_limits_not_capped_by_minimum_pages():
    """Verify core_storage virtual extents scale to device memory rather than minimum_pages."""
    from hyperflare_recipes.recipes.ling33.bootstrap import _virtual_extent_limits

    total_device_bytes = 128 << 30
    per_page_bytes = 1_587_456
    row_bytes = 500 << 20
    max_pages, max_rows = _virtual_extent_limits(
        total_device_bytes,
        per_page_bytes=per_page_bytes,
        row_bytes=row_bytes,
        initial_pages=16,
        state_rows=33,
        explicit_pages=None,
        group=None,
    )
    assert max_pages == total_device_bytes // per_page_bytes
    assert max_pages > 80_000
    assert max_rows == total_device_bytes // row_bytes
    assert max_rows > 200


def test_init_collectives_and_dcp_pcie_and_roce_wiring(monkeypatch):
    """Verify all 7 TP/DCP/RoCE collective constructors receive exact required kwargs."""
    from hyperflare_recipes.recipes.ling33 import bootstrap

    cfg = Ling33Config.from_dict(
        {
            "text_config": {
                "num_hidden_layers": 8,
                "hidden_size": 4096,
                "num_attention_heads": 64,
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 64,
                "index_topk": 2048,
                "index_compress_ratio": 4,
                "layer_group_size": [1, 1, 1, 1, 1, 1, 1, 0],
            }
        }
    )

    calls: list[tuple[str, tuple, dict]] = []

    class _FakePeer:
        def for_group(self, g):
            return f"ipc:{g}"

    class _FakeCore:
        peer_storage = _FakePeer()

    class _FakeCoord:
        def __init__(self, group):
            calls.append(("CollectivePreparation", (group,), {}))
            self.spans_hosts = False
            self.registered = []

        def register_group(self, ranks, subgroup):
            self.registered.append((ranks, subgroup))

    monkeypatch.setattr(bootstrap, "CollectivePreparation", _FakeCoord)
    monkeypatch.setattr(
        bootstrap,
        "create_prefill_dma_all_reduce_runtime",
        lambda *a, **kw: calls.append(("dma_ar", a, kw)) or "dma_ar",
    )
    monkeypatch.setattr(
        bootstrap,
        "one_shot_all_reduce_tokens",
        lambda **kw: calls.append(("one_shot_tokens", (), kw)) or 256,
    )
    monkeypatch.setattr(
        bootstrap,
        "create_all_reduce_runtime",
        lambda *a, **kw: calls.append(("ar", a, kw)) or "ar",
    )
    monkeypatch.setattr(
        bootstrap,
        "create_all_gather_runtime",
        lambda *a, **kw: calls.append(("ag", a, kw)) or f"ag:{kw.get('columns')}",
    )
    monkeypatch.setattr(
        bootstrap,
        "create_head_exchange",
        lambda *a, **kw: calls.append(("head_ex", a, kw)) or "head_ex",
    )
    monkeypatch.setattr(bootstrap.dist, "get_backend", lambda g: "nccl")
    monkeypatch.setattr(
        bootstrap.dist,
        "new_group",
        lambda ranks, backend: f"sub:{ranks[0]}-{ranks[-1]}",
    )

    params_pcie = replace(
        RECIPE.parameters,
        max_concurrency=8,
        prefill_chunk=2048,
        context_parallel=replace(
            RECIPE.parameters.context_parallel, enabled=True, size=4
        ),
    )
    prep_pcie = bootstrap.PreparationConfig(
        parameters=params_pcie,
        devices=(0, 1, 2, 3, 4, 5, 6, 7),
    )
    res_pcie = bootstrap._init_collectives_and_dcp(
        cfg,
        prep_pcie,
        rank=5,
        world_size=8,
        dcp_size=4,
        local_vocab=19648,
        group="WORLD",
        device=torch.device("cpu"),
        core_storage=_FakeCore(),
    )
    assert res_pcie.dcp_ctx is not None
    assert res_pcie.dcp_ctx.shards.rank == 1
    assert res_pcie.dcp_ctx.shards.world == 4
    assert res_pcie.dcp_ctx.shards.index is not None
    assert res_pcie.dcp_ctx.remote is False
    assert res_pcie.dcp_ctx.heads == "head_ex"
    assert res_pcie.dcp_ctx.candidates == "ag:8192"

    by_name = {name: (a, kw) for name, a, kw in calls}
    assert by_name["CollectivePreparation"][0] == ("WORLD",)
    assert "decode_tokens" in by_name["one_shot_tokens"][1]
    assert "prefill_capacities" in by_name["one_shot_tokens"][1]
    assert by_name["head_ex"][1]["head_dim"] == 512
    assert by_name["head_ex"][1]["query_head_dim"] == 576
    assert by_name["head_ex"][1]["heads"] == (64 // 8) * 4
    assert by_name["head_ex"][1]["ipc"] == "ipc:sub:4-7"

    from hyperflare_recipes.components.head_exchange import pack_width

    # Case 2: Multi-host RoCE TP=8, DCP=8 (full-world DCP reuses single TP RoCE runtime).
    calls.clear()

    class _FakeRoceFullCoord(_FakeCoord):
        def __init__(self, group):
            super().__init__(group)
            self.spans_hosts = True
            self.hosts = ("h0", "h0", "h0", "h0", "h1", "h1", "h1", "h1")

    monkeypatch.setattr(bootstrap, "CollectivePreparation", _FakeRoceFullCoord)
    monkeypatch.setattr(
        bootstrap,
        "create_roce_runtime",
        lambda *a, **kw: calls.append(("roce", a, kw)) or f"roce:{a[0]}",
    )
    res_full = bootstrap._init_collectives_and_dcp(
        cfg,
        prep_pcie,
        rank=5,
        world_size=8,
        dcp_size=8,
        local_vocab=19648,
        group="WORLD",
        device=torch.device("cpu"),
        core_storage=_FakeCore(),
    )
    assert res_full.dcp_ctx is not None
    assert res_full.dcp_ctx.remote is True
    assert res_full.dcp_ctx.heads == "roce:WORLD"
    assert res_full.dcp_ctx.candidates == "roce:WORLD"
    assert res_full.collective == "roce:WORLD"
    roce_full_calls = [(a, kw) for name, a, kw in calls if name == "roce"]
    assert len(roce_full_calls) == 1
    expected_full_row_bytes = pack_width(8, 64, 512) * 2
    assert (
        roce_full_calls[0][1]["gather_bytes"]
        >= prep_pcie.token_capacity * expected_full_row_bytes
    )

    # Case 3: Multi-host TP=8 across 2x4-GPU hosts with intra-host DCP=4 -> local PCIe DCP!
    calls.clear()
    res_intra = bootstrap._init_collectives_and_dcp(
        cfg,
        prep_pcie,
        rank=5,
        world_size=8,
        dcp_size=4,
        local_vocab=19648,
        group="WORLD",
        device=torch.device("cpu"),
        core_storage=_FakeCore(),
    )
    assert res_intra.dcp_ctx is not None
    assert res_intra.dcp_ctx.remote is False
    assert res_intra.dcp_ctx.heads == "head_ex"
    assert res_intra.dcp_ctx.candidates == "ag:8192"
    assert len([c for c in calls if c[0] == "roce"]) == 1

    # Case 4: Multi-host TP=8 with cross-host subgroup DCP=4 -> routes over single world RoCE transport.
    calls.clear()

    class _FakeRoceSplitCoord(_FakeCoord):
        def __init__(self, group):
            super().__init__(group)
            self.spans_hosts = True
            self.hosts = ("h0", "h0", "h1", "h1", "h2", "h2", "h3", "h3")

    monkeypatch.setattr(bootstrap, "CollectivePreparation", _FakeRoceSplitCoord)
    res_roce = bootstrap._init_collectives_and_dcp(
        cfg,
        prep_pcie,
        rank=5,
        world_size=8,
        dcp_size=4,
        local_vocab=19648,
        group="WORLD",
        device=torch.device("cpu"),
        core_storage=_FakeCore(),
    )
    assert res_roce.dcp_ctx is not None
    assert res_roce.dcp_ctx.remote is True
    assert res_roce.dcp_ctx.heads == "roce:WORLD"
    assert res_roce.dcp_ctx.candidates == "roce:WORLD"
    assert res_roce.dcp_ctx.subgroup_ranks is not None
    assert res_roce.dcp_ctx.subgroup_ranks.tolist() == [4, 5, 6, 7]
    roce_calls = [(a, kw) for name, a, kw in calls if name == "roce"]
    assert len(roce_calls) == 1
    for _, kw in roce_calls:
        for req in ("pipe_tokens", "gather_bytes", "ring", "ring_open", "core_storage"):
            assert req in kw
    expected_dcp_row_bytes = pack_width(4, (64 // 8) * 4, 512) * 2
    assert (
        roce_calls[0][1]["gather_bytes"]
        >= prep_pcie.token_capacity * expected_dcp_row_bytes
    )


def test_pack_and_unpack_candidate_words_round_trip():
    """Verify pack_candidate_words / unpack_candidate_words preserve -1 IDs and -inf scores across ranks."""
    from hyperflare_recipes.recipes.ling33.dcp import (
        pack_candidate_words,
        unpack_candidate_words,
    )

    rows, dcp_world, pool_topk = 3, 4, 4
    per_rank_pools = []
    per_rank_scores = []
    packed_chunks = []
    for r in range(dcp_world):
        pools = torch.tensor(
            [
                [r, r + dcp_world, -1, -1],
                [r + 2 * dcp_world, -1, r + 4 * dcp_world, -1],
                [-1, -1, -1, -1],
            ],
            dtype=torch.int32,
        )
        scores = torch.tensor(
            [
                [1.25 + r, -0.5 * (r + 1), float("-inf"), float("-inf")],
                [3.5 - r, float("-inf"), 0.0, float("-inf")],
                [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
            ],
            dtype=torch.float32,
        )
        per_rank_pools.append(pools)
        per_rank_scores.append(scores)
        packed = pack_candidate_words(pools, scores)
        assert packed.shape == (rows, 2 * pool_topk)
        assert packed.dtype == torch.float32
        assert packed.is_contiguous()
        packed_chunks.append(packed)

    gathered = torch.cat(packed_chunks, dim=-1).contiguous()
    unpacked_pools, unpacked_scores = unpack_candidate_words(
        gathered, dcp_world=dcp_world, pool_topk=pool_topk
    )
    expected_pools = torch.cat(per_rank_pools, dim=-1)
    expected_scores = torch.cat(per_rank_scores, dim=-1)
    assert unpacked_pools.dtype == torch.int32
    assert unpacked_scores.dtype == torch.float32
    assert torch.equal(unpacked_pools, expected_pools)
    assert torch.equal(unpacked_scores, expected_scores)


def test_token_and_pool_slots_direct_request_lookup_matches_gathered_tables():
    """Verify request-indexed token_slots/pool_slots match gathered [tokens, max_pages] tables."""
    tables = torch.tensor(
        [[10, 11, 12, 13], [20, 21, -1, 23], [30, 31, 32, 33]], dtype=torch.int32
    )
    requests = torch.tensor([0, 2, 1, 2, 0, 1], dtype=torch.int32)
    positions = torch.tensor([0, 7, 260, 1025, -1, 513], dtype=torch.int64)
    pools = torch.tensor([0, 1, 65, 256, -1, 128], dtype=torch.int64)

    gathered = tables[requests.long()]
    for world in (1, 2, 4):
        for rank in range(world):
            shards = ContextShards(
                rank=rank,
                world=world,
                index=torch.tensor([rank], dtype=torch.int64),
            )
            direct_tok = shards.token_slots(positions, tables, requests=requests)
            ref_tok = shards.token_slots(positions, gathered)
            assert torch.equal(direct_tok, ref_tok)

            direct_pool = shards.pool_slots(pools, tables, requests=requests)
            ref_pool = shards.pool_slots(pools, gathered)
            assert torch.equal(direct_pool, ref_pool)

            # 2D positions [rows, K] with 1D requests [rows]
            pos2d = torch.stack((positions, positions + 4, positions + 8), dim=-1)
            direct_2d = shards.token_slots(pos2d, tables, requests=requests)
            ref_2d = shards.token_slots(pos2d, gathered)
            assert torch.equal(direct_2d, ref_2d)


def test_ling33_rejects_non_sm12x_gpus_and_allows_deferred_capability():
    """Verify SF1: SM103/SM110 fail fast at planning time while SM120/SM121 and None pass."""
    resolved = resolve("ling-3.3-flash")
    params = resolved.recipe.parameters

    for bad_cap in ((10, 3), (11, 0), (9, 0)):
        gpus = tuple(
            planning.Gpu(i, "Unsupported", f"GPU-{i}", 180 << 30, 178 << 30, bad_cap)
            for i in range(4)
        )
        with pytest.raises(UsageError, match="SM120/SM121"):
            params.validate(
                planning.ParameterContext(
                    recipe=RECIPE,
                    checkpoint=resolved.checkpoint,
                    world_size=4,
                    gpus=gpus,
                )
            )

    for ok_cap in ((12, 0), (12, 1), None):
        gpus = tuple(
            planning.Gpu(i, "Blackwell", f"GPU-{i}", 180 << 30, 178 << 30, ok_cap)
            for i in range(4)
        )
        params.validate(
            planning.ParameterContext(
                recipe=RECIPE,
                checkpoint=resolved.checkpoint,
                world_size=4,
                gpus=gpus,
            )
        )


def test_tp16_padded_vocabulary_projection_prompt_scoring_and_non_sampling_head(
    monkeypatch,
):
    """Verify Blocker #2 & S1: TP=16 padded vocab uses exact vocab_size in lm_head and PromptScoring, and sample=False omits head."""
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.ling33 import bootstrap, decoder as ling_decoder

    vocab = 157_184
    world = 16
    start, local_vocab = TensorParallelShard(0, world).padded_partition(
        vocab, alignment=64
    )
    assert start == 0
    assert local_vocab == 9856
    assert local_vocab * world == 157_696 > vocab

    captured_vocab_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class _FakeVocabProj:
        def __init__(
            self,
            source,
            weight,
            local_out,
            full_out,
            *,
            runtime,
            session,
            coordinator,
            name,
        ):
            captured_vocab_calls.append((tuple(local_out.shape), tuple(full_out.shape)))
            self.padded = local_out.shape[1] * runtime.world_size != full_out.shape[1]
            self.out_cols = full_out.shape[1]

        def functional(self, *, session):
            out_cols = self.out_cols

            def _run(x):
                return torch.zeros(
                    (x.shape[0], out_cols), dtype=torch.bfloat16, device=x.device
                )

            return _run

    monkeypatch.setattr(ling_decoder, "PreparedVocabularyProjection", _FakeVocabProj)

    cfg = Ling33Config.from_dict(
        {
            "text_config": {
                "num_hidden_layers": 0,
                "hidden_size": 128,
                "vocab_size": vocab,
                "num_attention_heads": 64,
                "qk_rope_head_dim": 64,
                "rms_norm_eps": 1e-6,
                "rope_theta": 20_000_000,
                "layer_group_size": [],
            }
        }
    )
    fake_weights = SimpleNamespace(
        config=cfg,
        head=torch.zeros((local_vocab, 128), dtype=torch.bfloat16),
        norm=torch.ones(128, dtype=torch.bfloat16),
        embedding=torch.zeros((vocab, 128), dtype=torch.bfloat16),
        layers=(),
        shard=TensorParallelShard(0, world),
    )
    fake_state = SimpleNamespace(layers=())
    fake_runtime = SimpleNamespace(world_size=world)
    src = torch.zeros((4, 128), dtype=torch.bfloat16)

    dec_sample = ling_decoder.PreparedLingDecoder(
        fake_weights,
        src,
        fake_state,
        None,
        None,
        mode="decode",
        shards=ContextShards(0, 1),
        vocabulary_collective=fake_runtime,
        session=None,
        name="tp16_dec",
        sample_rows=4,
        sample=True,
    )
    assert captured_vocab_calls == [((4, 9856), (4, vocab))]
    logits = dec_sample.project_logits(src)
    assert logits.shape == (4, vocab)
    assert logits.is_contiguous()
    assert logits.stride() == (vocab, 1)

    dec_nosample = ling_decoder.PreparedLingDecoder(
        fake_weights,
        src,
        fake_state,
        None,
        None,
        mode="prefill",
        shards=ContextShards(0, 1),
        vocabulary_collective=fake_runtime,
        session=None,
        name="tp16_pre",
        sample_rows=1,
        sample=False,
    )
    assert dec_nosample.head is None
    with pytest.raises(RuntimeError, match="sample=False"):
        dec_nosample.project_logits(src[:1])

    # Verify _PreparedTextStep passes exact vocabulary=vocab, valid_vocabulary=vocab to PromptScoring.
    scoring_kwargs: list[dict] = []

    class _FakeScoring:
        def prepare(self, *args, **kwargs):
            scoring_kwargs.append(kwargs)
            return lambda x: None

    class _FakeAllReduce:
        def __init__(self, *a, **kw):
            pass

        def functional(self, *, session):
            return lambda x: x

    class _FakeSampling:
        def __init__(self, *a, **kw):
            pass

        def prepare(self):
            pass

        def functional(self, *, session):
            pass

    monkeypatch.setattr(bootstrap, "PreparedAllReduce", _FakeAllReduce)
    monkeypatch.setattr(bootstrap, "PreparedSampling", _FakeSampling)
    monkeypatch.setattr(bootstrap, "prepare_sampling_broadcast", lambda *a, **kw: None)

    fake_batch = SimpleNamespace(
        validation_input=torch.zeros(2, dtype=torch.int32),
        validation_sum=torch.zeros(2, dtype=torch.int32),
        requests=SimpleNamespace(grammar_delivery=None),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(4, dtype=torch.int32),
            row_generations=torch.zeros(4, dtype=torch.int64),
            live_rows=torch.zeros(1, dtype=torch.int32),
            sample_enabled=torch.ones(4, dtype=torch.bool),
        ),
        functional=lambda: None,
    )
    fake_pool = SimpleNamespace(backing=torch.zeros((2, 16), dtype=torch.uint8))
    step = bootstrap._PreparedTextStep(
        "prefill",
        1,
        4,
        dec_sample,
        fake_batch,
        None,
        None,
        fake_pool,
        None,
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        sample=True,
        runtime=None,
        vocabulary_runtime=fake_runtime,
        coordinator=None,
        session=None,
        name="tp16_scored",
        scoring=_FakeScoring(),
    )
    assert step.compilation_variant == "sample"
    assert len(scoring_kwargs) == 1
    assert scoring_kwargs[0]["vocabulary"] == vocab
    assert scoring_kwargs[0]["valid_vocabulary"] == vocab


def test_token_and_pool_slots_out_of_bounds_page_column_returns_minus_one():
    """Verify Nit 2: out-of-range positions/pools return -1 instead of clamping onto the last page."""
    tables = torch.tensor(
        [[0, 1]], dtype=torch.int32
    )  # 2 pages -> 512 tokens, 128 pools
    reqs = torch.zeros(4, dtype=torch.int32)
    shards = ContextShards(0, 1)
    tok = shards.token_slots(
        torch.tensor([0, 511, 512, 1024], dtype=torch.int64), tables, requests=reqs
    )
    assert tok.tolist() == [0, 511, -1, -1]
    pool = shards.pool_slots(
        torch.tensor([0, 127, 128, 256], dtype=torch.int64), tables, requests=reqs
    )
    assert pool.tolist() == [0, 127, -1, -1]


def test_index_k_norm_eps_plumbed_separately_from_rms_norm_eps(monkeypatch):
    """Verify Round-5 Nit #1: distinct index_k_norm_eps reaches PreparedLingCSAIndexer."""
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ling33 import decoder as dec_mod
    from hyperflare_recipes.recipes.ling33 import mla as mla_mod
    from hyperflare_recipes.recipes.ling33.config import Ling33Config
    from hyperflare_recipes.recipes.ling33.dcp import ContextShards

    cfg = Ling33Config.from_dict(
        {
            "text_config": {
                "num_hidden_layers": 1,
                "hidden_size": 256,
                "num_attention_heads": 8,
                "head_dim": 128,
                "q_lora_rank": 128,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "vocab_size": 256,
                "rope_theta": 20_000_000.0,
                "rms_norm_eps": 1e-6,
                "index_k_norm_eps": 1e-5,
                "layer_group_size": [0],
                "first_k_dense_replace": 1,
                "num_experts": 0,
                "num_experts_per_tok": 2,
                "n_group": 2,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "norm_topk_prob": True,
                "kda_lower_bound": -5.0,
            }
        }
    )
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.index_k_norm_eps == 1e-5

    captured_indexer_eps: list[float] = []
    captured_mla_eps: list[tuple[float, float | None]] = []

    class _DummyProj:
        def __init__(self, *a, **kw):
            pass

        def functional(self, *, session):
            return lambda x: x

    class _FakeIndexer:
        def __init__(self, *a, eps=1e-6, **kw):
            captured_indexer_eps.append(eps)

    monkeypatch.setattr(mla_mod, "prepare_projection", lambda *a, **kw: _DummyProj())
    monkeypatch.setattr(mla_mod, "PreparedGlmNsaLatentCacheWriter", _DummyProj)
    monkeypatch.setattr(mla_mod, "PreparedSparseMLA", _DummyProj)
    monkeypatch.setattr(mla_mod, "PreparedLingCSAIndexer", _FakeIndexer)

    orig_mla_init = mla_mod.PreparedLingMLA.__init__

    def _spy_mla_init(self, *a, eps=1e-6, index_k_norm_eps=None, **kw):
        captured_mla_eps.append((eps, index_k_norm_eps))
        return orig_mla_init(self, *a, eps=eps, index_k_norm_eps=index_k_norm_eps, **kw)

    monkeypatch.setattr(mla_mod.PreparedLingMLA, "__init__", _spy_mla_init)
    monkeypatch.setattr(dec_mod, "PreparedLingDenseMLP", _DummyProj)

    mla_w = SimpleNamespace(
        q_a_proj=None,
        q_a_layernorm=torch.ones(128),
        q_b_proj=None,
        kv_a_proj=SimpleNamespace(out_features=576),
        kv_a_layernorm=torch.ones(512),
        w_kc=torch.zeros(8, 128, 512),
        w_vc=torch.zeros(8, 512, 128),
        g_proj=None,
        dense=None,
        indexer=SimpleNamespace(),
    )
    layer_w = SimpleNamespace(
        kind="csa_mla",
        attention=mla_w,
        mlp=dec_mod.DenseMLPWeights(gate_up_proj=None, down_proj=None),
        input_layernorm=torch.ones(256),
        post_attention_layernorm=torch.ones(256),
    )
    weights = SimpleNamespace(
        config=cfg,
        layers=(layer_w,),
        embedding=torch.zeros(256, 256, dtype=torch.bfloat16),
        norm=torch.ones(256, dtype=torch.bfloat16),
        head=torch.zeros(256, 256, dtype=torch.bfloat16),
    )
    state = SimpleNamespace(
        layers=(
            mla_mod.MLAState(
                cache=torch.zeros(1, 256, 656, dtype=torch.uint8),
                index=SimpleNamespace(),
            ),
        )
    )
    step_meta = SimpleNamespace(block_table=torch.zeros(1, 4, dtype=torch.int32))
    dec_mod.PreparedLingDecoder(
        weights,
        torch.zeros((2, 256), dtype=torch.bfloat16),
        state,
        None,
        step_meta,
        mode="decode",
        shards=ContextShards(0, 1),
        session=None,
        name="eps_test",
        sample=False,
    )
    assert captured_mla_eps == [(1e-6, 1e-5)]
    assert captured_indexer_eps == [1e-5]


def test_router_weight_converted_to_fp32_at_load_and_non_fp32_rejected(tmp_path):
    """Verify Round-5 Nit #2: BF16 gate.weight loads as FP32 and PreparedLingMoE rejects non-FP32."""
    import json
    from safetensors.torch import save_file

    from hyperflare_recipes.recipes.ling33.config import Ling33Config
    from hyperflare_recipes.recipes.ling33.moe import PreparedLingMoE
    from hyperflare_recipes.recipes.ling33.weights import (
        BlockFP8ExpertsWeights,
        Ling33WeightLoader,
        MoELayerWeights,
        TensorParallelShard,
    )

    hidden, vocab, heads, head_dim = 256, 256, 8, 128
    raw_cfg = {
        "text_config": {
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "intermediate_size": 256,
            "first_k_dense_replace": 0,
            "moe_intermediate_size": 256,
            "num_experts_per_tok": 2,
            "num_attention_heads": heads,
            "q_lora_rank": 128,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_experts": 4,
            "rope_theta": 20_000_000.0,
            "rms_norm_eps": 1e-6,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "routed_scaling_factor": 2.5,
            "n_group": 2,
            "topk_group": 1,
            "moe_shared_expert_intermediate_size": 256,
            "num_shared_experts": 1,
            "layer_group_size": [1],
            "short_conv_kernel_size": 4,
            "no_kda_lora": True,
            "kda_safe_gate": True,
            "kda_lower_bound": -5.0,
            "norm_topk_prob": True,
            "expert_swiglu_limit_list": [0],
            "share_expert_swiglu_limit_list": [0],
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg))

    def _fp8(rows, cols):
        return (
            torch.zeros((rows, cols), dtype=torch.float8_e4m3fn),
            torch.ones(((rows + 127) // 128, (cols + 127) // 128), dtype=torch.float32),
        )

    tensors: dict[str, torch.Tensor] = {
        "model.word_embeddings.weight": torch.zeros(
            vocab, hidden, dtype=torch.bfloat16
        ),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(vocab, hidden, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(
            hidden, dtype=torch.bfloat16
        ),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(
            hidden, dtype=torch.bfloat16
        ),
        "model.layers.0.attention.b_proj.weight": torch.zeros(
            heads, hidden, dtype=torch.bfloat16
        ),
        "model.layers.0.attention.A_log": torch.zeros(heads, dtype=torch.float32),
        "model.layers.0.attention.dt_bias": torch.zeros(
            heads * head_dim, dtype=torch.float32
        ),
        "model.layers.0.attention.o_norm.weight": torch.ones(
            head_dim, dtype=torch.bfloat16
        ),
        # Deliberately store gate.weight as BF16 to verify load-time FP32 conversion.
        "model.layers.0.mlp.gate.weight": torch.randn(4, hidden, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.expert_bias": torch.zeros(4, dtype=torch.bfloat16),
    }
    for proj in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
        w, s = _fp8(heads * head_dim, hidden)
        tensors[f"model.layers.0.attention.{proj}.weight"] = w
        tensors[f"model.layers.0.attention.{proj}.weight_scale_inv"] = s
    w, s = _fp8(hidden, heads * head_dim)
    tensors["model.layers.0.attention.o_proj.weight"] = w
    tensors["model.layers.0.attention.o_proj.weight_scale_inv"] = s
    for conv in ("q_conv1d", "k_conv1d", "v_conv1d"):
        tensors[f"model.layers.0.attention.{conv}.weight"] = torch.zeros(
            heads * head_dim, 1, 4, dtype=torch.bfloat16
        )
    for proj, r, c in (
        ("shared_experts.gate_proj", 256, hidden),
        ("shared_experts.up_proj", 256, hidden),
        ("shared_experts.down_proj", hidden, 256),
    ):
        w, s = _fp8(r, c)
        tensors[f"model.layers.0.mlp.{proj}.weight"] = w
        tensors[f"model.layers.0.mlp.{proj}.weight_scale_inv"] = s
    for e in range(4):
        for proj, r, c in (
            ("gate_proj", 256, hidden),
            ("up_proj", 256, hidden),
            ("down_proj", hidden, 256),
        ):
            w, s = _fp8(r, c)
            tensors[f"model.layers.0.mlp.experts.{e}.{proj}.weight"] = w
            tensors[f"model.layers.0.mlp.experts.{e}.{proj}.weight_scale_inv"] = s

    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in tensors}})
    )

    cfg = Ling33Config.load(tmp_path)
    loaded = Ling33WeightLoader(
        tmp_path, cfg, TensorParallelShard(0, 1), torch.device("cpu")
    ).load()
    assert loaded.layers[0].mlp.router_weight.dtype == torch.float32
    assert loaded.layers[0].mlp.expert_bias.dtype == torch.float32

    bad_moe = MoELayerWeights(
        router_weight=torch.zeros(4, hidden, dtype=torch.bfloat16),
        expert_bias=None,
        experts=BlockFP8ExpertsWeights(
            w1_weight=torch.zeros(4, 512, hidden, dtype=torch.float8_e4m3fn),
            w1_weight_sf=torch.ones(4, 4, 2, dtype=torch.float32),
            w2_weight=torch.zeros(4, hidden, 256, dtype=torch.float8_e4m3fn),
            w2_weight_sf=torch.ones(4, 2, 2, dtype=torch.float32),
        ),
        shared_expert=None,
    )
    with pytest.raises(ValueError, match="float32 router_weight"):
        PreparedLingMoE(
            bad_moe,
            torch.zeros(2, hidden, dtype=torch.bfloat16),
            session=None,
            name="bad_router",
        )


def test_decode1_skips_token_block_table_allocation():
    """Verify Round-5 Nit #3: decode1 leaves token_block_table None while decode>1 allocates it."""
    from hyperflare_recipes.components.paged_batch import Metadata as BatchMetadata
    from hyperflare_recipes.recipes.ling33.bootstrap import (
        _bind_step_metadata,
        _needs_token_block_table,
    )
    from hyperflare_recipes.recipes.ling33.kda import KDAMetadata
    from hyperflare_recipes.recipes.ling33.state import StepMetadata

    assert _needs_token_block_table("prefill", 1) is False
    assert _needs_token_block_table("decode", 1) is False
    assert _needs_token_block_table("decode", 2) is True

    step_dec1 = StepMetadata.allocate(
        1, 1, 4, "cpu", token_table=_needs_token_block_table("decode", 1)
    )
    assert step_dec1.token_block_table is None
    kda_dec1 = KDAMetadata.allocate(1, "cpu")
    bmeta_dec1 = BatchMetadata.allocate(1, 1, 4, "cpu", steering=False)
    bmeta_dec1.lengths.fill_(1)
    bmeta_dec1.state_rows.fill_(2)
    bmeta_dec1.page_table[0].copy_(torch.tensor([7, 8, -1, -1], dtype=torch.int32))
    _bind_step_metadata(bmeta_dec1, kda_dec1, step_dec1, mode="decode")
    assert step_dec1.block_table[0].tolist() == [7, 8, -1, -1]


def test_dedupe_close_resources_filters_non_closeable_objects():
    """Verify non-closeable coordinator objects are excluded from PreparedModel.close_resources."""
    from hyperflare_recipes.recipes.ling33.bootstrap import _dedupe_close_resources

    class _Closeable:
        def close(self) -> None:
            pass

    a = _Closeable()
    b = object()
    assert _dedupe_close_resources(None, b, a, a) == (a,)


def test_adjust_weights_bytes_accounts_for_68_replicated_fp32_moe_routers():
    """Verify Round-6 Should-Fix #1: 68 replicated FP32 MoE routers + BF16->FP32 promotion are budgeted per rank."""
    from ignition.parameters import ParameterContext

    from hyperflare_recipes.recipes.ling33 import recipe as rec

    expected_router_stored = 68 * (512 * 4096 * 2 + 512 * 4)
    expected_router_device = 68 * (512 * 4096 * 4 + 512 * 4)
    assert rec._ROUTER_STORED_BYTES == expected_router_stored
    assert rec._ROUTER_DEVICE_BYTES == expected_router_device
    assert rec._ROUTER_PROMOTION_BYTES == 68 * 512 * 4096 * 2

    params = rec.Ling33Parameters()
    sharded_stored = rec._STORED_BYTES - rec._REPLICATED_STORED_BYTES
    for world_size in (4, 8, 16):
        ctx = ParameterContext(
            checkpoint=rec.RECIPE.checkpoints[0],
            world_size=world_size,
            gpus=(),
        )
        base = rec._STORED_BYTES // world_size
        adjusted = params.adjust_weights_bytes(base, ctx)
        expected = (
            base
            + rec._REPLICATED_TEXT_BYTES
            - rec._REPLICATED_STORED_BYTES // world_size
        )
        assert adjusted == expected
        # Exact sharded slice + full replicated device weights (including 544.13 MiB FP32 routers)
        assert (
            abs(adjusted - (sharded_stored // world_size + rec._REPLICATED_TEXT_BYTES))
            <= 1
        )


@pytest.mark.parametrize(
    ("world_size", "dcp_size", "hosts", "expect_remote"),
    [
        # 4 single-GPU hosts (TP=4, DCP=2): both subgroups span hosts -> route over single world RoCE.
        (4, 2, ("h0", "h1", "h2", "h3"), True),
        # Heterogeneous placement: subgroup (0,1) intra-host, subgroup (2,3) inter-host -> all ranks route uniformly over world RoCE.
        (4, 2, ("h0", "h0", "h1", "h2"), True),
        # 2x4-GPU hosts (TP=8, DCP=4): each DCP subgroup lives on one host -> single world RoCE for TP, local PCIe for DCP.
        (8, 4, ("h0", "h0", "h0", "h0", "h1", "h1", "h1", "h1"), False),
        # Full-world multi-host DCP (TP=4, DCP=4): single world RoCE with no subgroup slicing.
        (4, 4, ("h0", "h1", "h2", "h3"), True),
    ],
)
def test_ling33_init_collectives_routes_multihost_subgroup_dcp_over_single_roce_transport(
    monkeypatch, world_size, dcp_size, hosts, expect_remote
):
    from types import SimpleNamespace

    from ignition.preparation.core_storage import CoreStorage, _SingleTransportList

    from hyperflare_recipes.components.head_exchange import pack_width
    from hyperflare_recipes.recipes.ling33 import bootstrap
    from hyperflare_recipes.recipes.ling33.config import Ling33Config

    cfg = Ling33Config.from_dict(_sample_ling33_raw_config())
    config = SimpleNamespace(
        request_capacity=16,
        token_capacity=64,
        prefill_chunk_size=64,
        prefill_capacities=(64,),
        prompt_logprobs=False,
        roce_ring=False,
        roce_chain=False,
    )

    roce_calls = []
    pcie_head_calls = []
    pcie_cand_calls = []
    registered_subgroups = []

    class _FakeCoordinator:
        def __init__(self, group):
            self.group = group
            self.hosts = hosts
            self.spans_hosts = len(set(hosts)) > 1

        def register_group(self, ranks, subgroup):
            registered_subgroups.append((ranks, subgroup))

    class _FakePeerStorage:
        def for_group(self, subgroup):
            return SimpleNamespace(group=subgroup)

    def _fake_create_roce(group, device, **kwargs):
        storage = kwargs.get("core_storage")
        rt = SimpleNamespace(group=group, world_size=world_size, **kwargs)
        if storage is not None:
            storage.register_transport(rt)
        roce_calls.append(kwargs)
        return rt

    monkeypatch.setattr(bootstrap, "CollectivePreparation", _FakeCoordinator)
    monkeypatch.setattr(bootstrap, "create_roce_runtime", _fake_create_roce)
    monkeypatch.setattr(
        bootstrap,
        "create_head_exchange",
        lambda group, device, **kw: pcie_head_calls.append(kw) or SimpleNamespace(kind="pcie_head", **kw),
    )
    monkeypatch.setattr(
        bootstrap,
        "create_all_gather_runtime",
        lambda group, device, **kw: pcie_cand_calls.append(kw) or SimpleNamespace(kind="pcie_cand", **kw),
    )
    monkeypatch.setattr(bootstrap.dist, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(
        bootstrap.dist,
        "new_group",
        lambda *, ranks, backend: SimpleNamespace(ranks=tuple(ranks), backend=backend),
    )

    for rank in range(world_size):
        roce_calls.clear()
        pcie_head_calls.clear()
        pcie_cand_calls.clear()
        registered_subgroups.clear()

        storage = object.__new__(CoreStorage)
        storage.transports = _SingleTransportList()
        storage.peer_storage = _FakePeerStorage()

        result = bootstrap._init_collectives_and_dcp(
            cfg,
            config,
            rank=rank,
            world_size=world_size,
            dcp_size=dcp_size,
            local_vocab=cfg.vocab_size // world_size,
            group=SimpleNamespace(name="world"),
            device=torch.device("cpu"),
            core_storage=storage,
        )

        # Exactly one RoCE transport per rank is ever created and registered on CoreStorage.
        assert len(roce_calls) == 1
        assert len(storage.transports) == 1
        assert storage.transports[0] is result.collective

        assert result.dcp_ctx is not None
        assert result.dcp_ctx.remote is expect_remote
        assert result.dcp_ctx.shards.world == dcp_size
        assert result.dcp_ctx.shards.rank == rank % dcp_size

        h_local = cfg.num_attention_heads // world_size
        q_abs_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
        pool_topk = cfg.index_topk // cfg.index_compress_ratio
        expected_dcp_gather = config.token_capacity * max(
            h_local * q_abs_dim * 2,
            pool_topk * 4 * 2,
            pack_width(dcp_size, h_local * dcp_size, cfg.kv_lora_rank) * 2,
        )

        if expect_remote:
            assert result.dcp_roce is result.collective
            assert result.dcp_heads is result.collective
            assert result.dcp_candidates is result.collective
            assert roce_calls[0]["gather_bytes"] >= expected_dcp_gather
            assert pcie_head_calls == []
            assert pcie_cand_calls == []
            assert registered_subgroups == []
            if dcp_size < world_size:
                dcp_start = (rank // dcp_size) * dcp_size
                assert result.dcp_ctx.subgroup_ranks is not None
                assert result.dcp_ctx.subgroup_ranks.dtype == torch.int64
                assert result.dcp_ctx.subgroup_ranks.tolist() == list(
                    range(dcp_start, dcp_start + dcp_size)
                )
            else:
                assert result.dcp_ctx.subgroup_ranks is None
        else:
            assert result.dcp_roce is None
            assert result.dcp_ctx.subgroup_ranks is None
            assert len(pcie_head_calls) == 1
            assert len(pcie_cand_calls) == 1
            assert len(registered_subgroups) == world_size // dcp_size


def test_prepared_lse_reduce_scatter_roce_subgroup_validation_and_slice(monkeypatch):
    from types import SimpleNamespace

    from ignition.components import roce

    from hyperflare_recipes.components import head_exchange

    world_rt = object.__new__(roce.AllReduce)
    world_rt.world_size = 4
    world_rt.rank = 2
    world_rt._group = object()
    world_rt.max_gather_bytes = 1 << 20

    rows, dcp_world, local_heads, dim = 2, 2, 4, 16
    heads = local_heads * dcp_world
    pw = head_exchange.pack_width(dcp_world, heads, dim)
    partial = torch.randn(rows, heads, dim, dtype=torch.bfloat16)
    lse = torch.randn(rows, heads, dtype=torch.float32)
    out = torch.empty(rows, local_heads, dim, dtype=torch.bfloat16)
    send = torch.empty(rows, pw, dtype=torch.bfloat16)
    world_recv = torch.empty(rows, 4 * pw, dtype=torch.bfloat16)
    rank_t = torch.tensor([0], dtype=torch.int64)
    subgroup_ranks = torch.tensor([2, 3], dtype=torch.int64)

    # Missing subgroup_ranks when group_world < runtime.world_size fails eagerly.
    with pytest.raises(ValueError, match="subgroup_ranks"):
        head_exchange.PreparedLseReduceScatter(
            partial,
            lse,
            out,
            runtime=world_rt,
            session=None,
            coordinator=SimpleNamespace(hosts=("h0", "h1", "h2", "h3")),
            name="test.combine",
            staging=(send, world_recv),
            rank=rank_t,
            group_world=dcp_world,
        )

    # Mock PreparedAllGather and pack/merge to verify world gather + subgroup index_select slicing.
    captured_gather = {}
    captured_merge = {}

    class _FakeAllGather:
        def __init__(self, s, r, **kwargs):
            captured_gather["send_shape"] = tuple(s.shape)
            captured_gather["recv_shape"] = tuple(r.shape)

        def functional(self, *, session):
            return self

        def __call__(self, s):
            # Populate each world rank r in [0..3] with distinct marker values r + 1.
            gathered = torch.zeros(rows, 4, pw, dtype=torch.bfloat16)
            for r in range(4):
                gathered[:, r, :] = float(r + 1)
            return gathered.reshape(rows, 4 * pw)

    monkeypatch.setattr(
        "hyperflare_recipes.components.collectives.PreparedAllGather",
        _FakeAllGather,
    )
    monkeypatch.setattr(head_exchange, "pack", lambda *a, **kw: None)
    monkeypatch.setattr(
        head_exchange,
        "merge",
        lambda received, p, l, o, r, w: captured_merge.update(
            received=received.clone(), world=w
        ),
    )

    op = head_exchange.PreparedLseReduceScatter(
        partial,
        lse,
        out,
        runtime=world_rt,
        session=None,
        coordinator=SimpleNamespace(hosts=("h0", "h1", "h2", "h3")),
        name="test.combine",
        staging=(send, world_recv),
        rank=rank_t,
        group_world=dcp_world,
        subgroup_ranks=subgroup_ranks,
    ).functional(session=None)

    assert captured_gather == {
        "send_shape": (rows, pw),
        "recv_shape": (rows, 4 * pw),
    }
    op(partial, lse)
    assert captured_merge["world"] == dcp_world
    sliced = captured_merge["received"].view(rows, dcp_world, pw)
    assert torch.all(sliced[:, 0, :] == 3.0)  # global rank 2
    assert torch.all(sliced[:, 1, :] == 4.0)  # global rank 3
