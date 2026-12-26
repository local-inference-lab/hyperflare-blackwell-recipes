# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, CLI, config, DCP, KV sizing, routing, MRoPE, and FakeTensor tests for Ling-3.3-flash."""

from __future__ import annotations

from dataclasses import replace
import json

from google.protobuf.json_format import ParseDict
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from ignition import planning
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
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
    apply_video_rope,
    compute_ling_mrope_positions,
)
from hyperflare_recipes.recipes.ling33.vision import build_vision_metadata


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
        "vision_config": {
            "model_type": "qwen3_moe_vit",
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 2304,
            "out_hidden_size": 4608,
            "disable_merger_proj": True,
        },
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
            "mrope_section": [8, 12, 12],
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
        "dspark_config": {
            "architectures": ["LingV3ForCausalLMDSparkMLA"],
            "attention_type": "mla",
            "num_hidden_layers": 3,
            "num_attention_heads": 64,
            "num_target_layers": 72,
            "target_layer_ids": [55, 63, 71],
            "block_size": 5,
            "mask_token_id": 156894,
            "markov_rank": 256,
            "markov_head_type": "vanilla",
            "confidence_head_with_markov": True,
            "confidence_head_pre_norm": True,
            "swa_window_size": 2048,
            "num_experts": 128,
            "num_experts_per_tok": 4,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
        },
    }


def test_ling33_recipe_registration_cli_and_sampling_defaults():
    assert "ling-3.3-flash" in aliases()
    resolved = resolve("ling-3.3-flash")
    assert resolved.recipe is RECIPE
    assert resolved.checkpoint.repository == "inclusionAI/Ling-3.3-flash"
    assert resolved.checkpoint.architecture == "BailingMoeV3VLForConditionalGeneration"
    assert RECIPE.context == 1_048_576
    assert RECIPE.sampling_defaults.temperature == 1.0
    assert RECIPE.sampling_defaults.top_p == 0.95
    assert RECIPE.sampling_defaults.top_k == 20

    args = parse_args(
        [
            "export",
            "ling-3.3-flash",
            "--dcp-size",
            "4",
            "--speculative-method",
            "dspark",
        ],
        recipes=recipes(),
    )
    params = resolve_parameters(resolved, args)
    assert params.context_parallel.size == 4
    assert params.speculation is not None and params.speculation.method == "dspark"
    assert RECIPE.parameters.speculation.draft_tokens == 4
    assert RECIPE.parameters.speculation.max_draft_tokens == 4


@pytest.mark.parametrize(
    "world_size,dcp_size",
    [(1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (4, 4), (8, 4), (8, 8)],
)
def test_ling33_planning_and_dcp_page_scaling(world_size, dcp_size):
    resolved = resolve("ling-3.3-flash")
    params = replace(
        resolved.recipe.parameters,
        max_concurrency=1,
        context_parallel=replace(
            resolved.recipe.parameters.context_parallel,
            enabled=(dcp_size > 1),
            size=dcp_size if dcp_size > 1 else None,
        ),
    )
    gpus = tuple(
        planning.Gpu(i, "SM120", f"GPU-{i}", 180 << 30, 178 << 30, (12, 0))
        for i in range(world_size)
    )
    if world_size * (178 << 30) < resolved.checkpoint.device_bytes:
        # Verify validation passes even if single-GPU VRAM is smaller than 528 GiB checkpoint.
        params.validate(
            planning.ParameterContext(
                recipe=RECIPE,
                checkpoint=resolved.checkpoint,
                world_size=world_size,
                gpus=gpus,
            )
        )
        return
    plan = planning.fit(
        resolved.recipe, resolved.checkpoint, gpus, parameters=params, reserve_bytes=0
    )
    assert plan.world_size == world_size
    eff = (
        plan.parameters.context_parallel.effective_size(world_size)
        if plan.parameters.context_parallel.enabled
        else 1
    )
    assert eff == dcp_size


def test_ling33_invalid_dcp_rejected():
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
    assert (
        cfg.vision is not None
        and cfg.vision.depth == 27
        and cfg.vision.disable_merger_proj is True
    )
    assert cfg.dspark is not None and cfg.dspark.target_layer_ids == (55, 63, 71)
    assert cfg.dspark.confidence_in_features == 4352
    for w in SUPPORTED_WORLD_SIZES:
        for d in SUPPORTED_DCP_SIZES:
            if d <= w and w % d == 0:
                cfg.validate_shard(w, dcp_size=d)


def test_ling33_pool_and_contract_kv_replication():
    raw = _sample_ling33_raw_config()
    cfg = Ling33Config.from_dict(raw)
    for world in (1, 4, 8):
        layout = continuation_layout(cfg.layer_types, world, dspark=False)
        assert (
            layout.row_bytes <= continuation_row_bytes(world, speculating=False) + 4096
        )
        layout_spec = continuation_layout(cfg.layer_types, world, dspark=True)
        assert layout_spec.row_bytes > layout.row_bytes

    # Allocate a compact 8-layer slice (7 KDA + 1 CSA MLA) to test pool & protobuf roundtrip cleanly.
    mini_types = ("kda",) * 7 + ("csa_mla",)
    pool = Ling33Pool.allocate(
        mini_types, world_size=4, slots=3, pages=2, device="cpu", dspark=False
    )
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
    # For pos=2050 (total=2051 -> 512 complete pools + 3 trailing tokens 2048, 2049, 2050):
    assert set(slots[0, :2051].tolist()) == set(range(2051))


def test_dcp_lse_combine_matches_full_softmax():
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
        lses.append(lse_nat / 0.6931471805599453)
    combined = combine_dcp_attention(
        torch.stack(partials, 0), torch.stack(lses, 0), lse_base2=True
    )
    assert torch.allclose(combined, ref, atol=1e-5, rtol=1e-5)


def test_routing_swiglu_limit_and_mrope_centered_positions():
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

    # Text-only MRoPE identity check + multimodal centered coordinate check.
    rot = BailingRotary(64, 20_000_000.0, "cpu", mrope_section=(8, 12, 12))
    pos1 = torch.arange(6, dtype=torch.int64)
    c1, s1 = rot.cos_sin(pos1)
    c3, s3 = rot.cos_sin(pos1.unsqueeze(0).expand(3, -1))
    assert torch.equal(c1, c3) and torch.equal(s1, s3)

    # Multimodal prompt: 2 text tokens, <|vision_start|>, 4 <|image_pad|> (2x2 merged grid from 4x4 patches), <|vision_end|>, 2 text tokens.
    ids = torch.tensor(
        [[10, 11, 157158, 157157, 157157, 157157, 157157, 157159, 12, 13]],
        dtype=torch.long,
    )
    grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
    pos_3d, deltas = compute_ling_mrope_positions(ids, image_grid_thw=grid)
    assert pos_3d.shape == (3, 1, 10)
    # Image starts at token index 3 (t=3); centered 2x2 grid has offsets [0, 1] - 0 = [0, 1].
    assert pos_3d[0, 0, 3:7].tolist() == [3, 3, 3, 3]
    assert pos_3d[1, 0, 3:7].tolist() == [3, 3, 4, 4]
    assert pos_3d[2, 0, 3:7].tolist() == [3, 4, 3, 4]
    # Next token (<|vision_end|>) advances from t_max + 1 = 4 (not 3 + 2 = 5).
    assert pos_3d[0, 0, 7].item() == 4
    assert deltas.item() == 6 - 10 + 1 and pos_3d[0, 0, -1].item() == 6

    # Vision metadata geometry check.
    vm = build_vision_metadata(torch.tensor([[1, 4, 6]], dtype=torch.long))
    assert vm.position_ids.shape == (24, 2)
    assert vm.cu_seqlens.tolist() == [0, 24]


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
        c3 = torch.empty((3, 4, 64), dtype=torch.float32)
        s3 = torch.empty((3, 4, 64), dtype=torch.float32)
        vc, vs = apply_video_rope(c3, s3, (8, 12, 12))
        assert vc.shape == (4, 64) and vs.shape == (4, 64)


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
    """Verify indexed Block-FP8 + BF16 checkpoint loading, TP/EP sharding, shared_experts padding, and declare_weights."""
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
    inter_shared = 640  # 640 / 4 = 160 -> padded up to 256 (multiple of 128) with valid_intermediate=160!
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
            "mrope_section": [8, 12, 12],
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

    # Layer 1: CSA MLA + MoE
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
        num_experts, hidden, dtype=torch.bfloat16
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
        loaded = Ling33WeightLoader(
            tmp_path, cfg, shard, "cpu", load_vision=False
        ).load()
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


def test_dspark_indexed_safetensors_loader_and_kv_b_split(tmp_path):
    """Verify DSparkWeights.load against exact inclusionAI/Ling-3.3-flash-dspark index schema."""
    from safetensors.torch import save_file
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.ling33.config import DSparkConfig
    from hyperflare_recipes.recipes.ling33.dspark import DSparkWeights

    hidden, heads, experts, inter, vocab = 256, 4, 8, 128, 260
    dspark_cfg = DSparkConfig(
        num_hidden_layers=1,
        num_attention_heads=heads,
        num_target_layers=3,
        target_layer_ids=(55, 63, 71),
        block_size=5,
        mask_token_id=156894,
        markov_rank=64,
        markov_head_type="low_rank",
        confidence_head_with_markov=True,
        confidence_head_pre_norm=True,
        swa_window_size=2048,
        num_experts=experts,
        num_experts_per_tok=2,
        q_lora_rank=128,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        hidden_size=hidden,
        moe_intermediate_size=inter,
        moe_shared_expert_intermediate_size=inter,
        num_shared_experts=1,
        routed_scaling_factor=2.5,
        rms_norm_eps=1e-6,
        rope_theta=20_000_000.0,
        vocab_size=vocab,
        n_group=2,
        topk_group=1,
    )
    kv_b_full = torch.randn(heads * (128 + 128), 512, dtype=torch.bfloat16)
    tensors = {
        "dspark.target_proj.weight": torch.randn(
            hidden, 3 * hidden, dtype=torch.bfloat16
        ),
        "dspark.target_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "dspark.final_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "dspark.markov_head.markov_w1.weight": torch.randn(
            vocab, 64, dtype=torch.bfloat16
        ),
        "dspark.markov_head.markov_w2.weight": torch.randn(
            vocab, 64, dtype=torch.bfloat16
        ),
        "dspark.confidence_head.proj.weight": torch.randn(
            1, hidden + 64, dtype=torch.bfloat16
        ),
        "dspark.confidence_head.proj.bias": torch.zeros(1, dtype=torch.bfloat16),
        "dspark.layers.0.input_layernorm.weight": torch.ones(
            hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.post_attention_layernorm.weight": torch.ones(
            hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.q_a_proj.weight": torch.randn(
            128, hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.q_a_layernorm.weight": torch.ones(
            128, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.q_b_proj.weight": torch.randn(
            heads * 192, 128, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.kv_a_proj_with_mqa.weight": torch.randn(
            576, hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.kv_a_layernorm.weight": torch.ones(
            512, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.kv_b_proj.weight": kv_b_full,
        "dspark.layers.0.attention.g_proj.weight": torch.randn(
            heads, hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.attention.dense.weight": torch.randn(
            hidden, heads * 128, dtype=torch.bfloat16
        ),
        "dspark.layers.0.mlp.gate.weight": torch.randn(
            experts, hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.mlp.gate.expert_bias": torch.zeros(
            experts, dtype=torch.float32
        ),
        "dspark.layers.0.mlp.shared_experts.gate_proj.weight": torch.randn(
            inter, hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.mlp.shared_experts.up_proj.weight": torch.randn(
            inter, hidden, dtype=torch.bfloat16
        ),
        "dspark.layers.0.mlp.shared_experts.down_proj.weight": torch.randn(
            hidden, inter, dtype=torch.bfloat16
        ),
    }
    for e in range(experts):
        tensors[f"dspark.layers.0.mlp.experts.{e}.gate_proj.weight"] = torch.randn(
            inter, hidden, dtype=torch.bfloat16
        )
        tensors[f"dspark.layers.0.mlp.experts.{e}.up_proj.weight"] = torch.randn(
            inter, hidden, dtype=torch.bfloat16
        )
        tensors[f"dspark.layers.0.mlp.experts.{e}.down_proj.weight"] = torch.randn(
            hidden, inter, dtype=torch.bfloat16
        )

    shard_file = "draft_model.safetensors"
    save_file(tensors, str(tmp_path / shard_file))
    (tmp_path / "draft_model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": sum(
                        t.numel() * t.element_size() for t in tensors.values()
                    )
                },
                "weight_map": {k: shard_file for k in tensors},
            }
        )
    )

    for rank in (0, 1):
        shard = TensorParallelShard(rank, 2)
        w = DSparkWeights.load(tmp_path, dspark_cfg, shard, "cpu")
        attn = w.layers[0].attention
        assert attn.w_kc.shape == (2, 128, 512) and attn.w_vc.shape == (2, 512, 128)
        ref_slice = kv_b_full.view(heads, 256, 512)[rank * 2 : (rank + 1) * 2]
        assert torch.equal(attn.w_kc, ref_slice[:, :128, :])
        assert torch.equal(attn.w_vc, ref_slice[:, 128:, :].transpose(1, 2))
        assert w.layers[0].mlp.shared_expert is not None
        assert w.layers[0].mlp.shared_expert.down_proj.shape == (hidden, inter // 2)
        assert w.layers[0].mlp.experts.expert_offset == rank * 4
        assert w.markov_w1.shape == (vocab, 64)
        v0, v1 = shard.padded_partition(vocab, alignment=64)
        assert w.markov_w2.shape == (v1 - v0, 64)


def test_negative_expert_bias_never_routes_to_excluded_group():
    """Verify group-limited sigmoid routing masks excluded groups with -inf (not 0.0) under negative bias."""
    from hyperflare_recipes.recipes.ling33.moe import route_group_limited_sigmoid

    # 8 experts in 2 groups of 4; select top 1 group.
    # Group 0 has bias -2.0 -> scores_for_choice in (-2.0, -1.0) (ALL negative, highest sum = -2.2).
    # Group 1 has bias -5.0 -> scores_for_choice in (-5.0, -4.0) (EXCLUDED group).
    # If excluded group were masked with 0.0 instead of -inf, group 1 (0.0) would beat group 0 (-1.1)!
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


def test_official_ling33_vision_video_token_ids_and_continuation_row_bytes():
    """Verify video/image token IDs match official ling33_config.json and continuation_row_bytes matches layout."""
    from hyperflare_recipes.recipes.ling33.contract import (
        IMAGE_END_TOKEN_ID,
        IMAGE_PATCH_TOKEN_ID,
        IMAGE_START_TOKEN_ID,
        VIDEO_END_TOKEN_ID,
        VIDEO_PATCH_TOKEN_ID,
        VIDEO_START_TOKEN_ID,
    )
    from hyperflare_recipes.recipes.ling33.pool import continuation_layout
    from hyperflare_recipes.recipes.ling33.recipe import continuation_row_bytes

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
    for world in (1, 2, 4, 8):
        for dspark in (False, True):
            layout = continuation_layout(cfg.layer_types, world, dspark=dspark)
            expected = continuation_row_bytes(world, speculating=dspark)
            assert layout.row_bytes == expected, (
                f"world={world} dspark={dspark}: layout.row_bytes={layout.row_bytes} != {expected}"
            )


def test_bind_step_metadata_populates_mrope_positions_and_accepted_tokens():
    """Verify _bind_step_metadata populates non-zero 3D MRoPE positions (prefill & decode) and KDA accepted_tokens."""
    from dataclasses import replace

    from hyperflare_recipes.components.paged_batch import Metadata as BatchMetadata
    from hyperflare_recipes.recipes.ling33.bootstrap import _bind_step_metadata
    from hyperflare_recipes.recipes.ling33.kda import KDAMetadata
    from hyperflare_recipes.recipes.ling33.state import StepMetadata

    tokens, seqs, blocks = 6, 2, 4
    # Prefill with 3D rotary_positions [tokens, 3]
    bmeta_pre = BatchMetadata.allocate(tokens, seqs, blocks, "cpu", steering=False)
    bmeta_pre.positions.copy_(torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64))
    bmeta_pre.lengths.copy_(torch.tensor([4, 2], dtype=torch.int32))
    bmeta_pre.starts.copy_(torch.tensor([0, 0], dtype=torch.int64))
    bmeta_pre.state_rows.copy_(torch.tensor([1, 2], dtype=torch.int64))
    bmeta_pre.query_start_loc.copy_(torch.tensor([0, 4, 6], dtype=torch.int32))
    bmeta_pre.live_counts.copy_(torch.tensor([6, 2], dtype=torch.int32))
    rot_3d = torch.tensor(
        [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 3],
            [2, 3, 2],
            [5, 5, 5],
            [6, 6, 6],
        ],
        dtype=torch.int64,
    )
    bmeta_pre = replace(bmeta_pre, rotary_positions=rot_3d)

    kda_meta = KDAMetadata.allocate(seqs, "cpu")
    step_meta = StepMetadata.allocate(tokens, seqs, blocks, "cpu", multimodal=True)
    _bind_step_metadata(bmeta_pre, kda_meta, step_meta, mode="prefill")

    assert step_meta.mrope_positions is not None
    assert torch.equal(step_meta.mrope_positions, rot_3d.transpose(0, 1))
    assert torch.equal(
        kda_meta.accepted_tokens, torch.tensor([4, 2], dtype=torch.int32)
    )

    # Decode with 1D rotary_positions [tokens, 1] (logical + mrope_delta)
    bmeta_dec = BatchMetadata.allocate(seqs, seqs, blocks, "cpu", steering=False)
    bmeta_dec.positions.copy_(torch.tensor([10, 20], dtype=torch.int64))
    bmeta_dec.lengths.copy_(torch.tensor([1, 1], dtype=torch.int32))
    bmeta_dec.starts.copy_(torch.tensor([10, 20], dtype=torch.int64))
    bmeta_dec.state_rows.copy_(torch.tensor([1, 2], dtype=torch.int64))
    bmeta_dec.query_start_loc.copy_(torch.tensor([0, 1, 2], dtype=torch.int32))
    bmeta_dec.live_counts.copy_(torch.tensor([2, 2], dtype=torch.int32))
    rot_1d = torch.tensor([[17], [31]], dtype=torch.int64)
    bmeta_dec = replace(bmeta_dec, rotary_positions=rot_1d)

    kda_dec = KDAMetadata.allocate(seqs, "cpu")
    step_dec = StepMetadata.allocate(seqs, seqs, blocks, "cpu", multimodal=True)
    _bind_step_metadata(bmeta_dec, kda_dec, step_dec, mode="decode")

    assert step_dec.mrope_positions is not None
    expected_dec = torch.tensor([[17, 31], [17, 31], [17, 31]], dtype=torch.int64)
    assert torch.equal(step_dec.mrope_positions, expected_dec)
    assert torch.equal(kda_dec.accepted_tokens, torch.tensor([1, 1], dtype=torch.int32))


def test_init_collectives_and_dcp_pcie_and_roce_wiring(monkeypatch):
    """Verify all 7 TP/DCP/RoCE collective constructors receive exact required kwargs."""
    from dataclasses import replace

    from hyperflare_recipes.recipes.ling33 import bootstrap
    from hyperflare_recipes.recipes.ling33.config import Ling33Config
    from hyperflare_recipes.recipes.ling33.recipe import RECIPE

    cfg = Ling33Config.from_dict(
        {
            "text_config": {
                "num_hidden_layers": 8,
                "hidden_size": 4096,
                "intermediate_size": 9216,
                "first_k_dense_replace": 4,
                "moe_intermediate_size": 1280,
                "num_experts_per_tok": 8,
                "num_attention_heads": 64,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "num_experts": 512,
                "head_dim": 128,
                "vocab_size": 157184,
                "layer_group_size": [1, 1, 1, 1, 1, 1, 1, 0],
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "index_compress_ratio": 4,
            }
        }
    )

    calls: list[tuple[str, tuple, dict]] = []

    class _FakeCoord:
        def __init__(self, group):
            calls.append(("CollectivePreparation", (group,), {}))
            self.spans_hosts = False
            self.registered = []

        def register_group(self, ranks, subgroup):
            self.registered.append((ranks, subgroup))
            calls.append(("register_group", (ranks, subgroup), {}))

    class _FakePeer:
        def for_group(self, grp):
            calls.append(("peer.for_group", (grp,), {}))
            return f"ipc:{grp}"

    class _FakeCore:
        peer_storage = _FakePeer()

    # Case 1: PCIe TP=8, DCP=4 (hybrid contiguous subgroups)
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

    # Case 2: Multi-host RoCE TP=8, DCP=4
    calls.clear()

    class _FakeRoceCoord(_FakeCoord):
        def __init__(self, group):
            super().__init__(group)
            self.spans_hosts = True

    monkeypatch.setattr(bootstrap, "CollectivePreparation", _FakeRoceCoord)
    monkeypatch.setattr(
        bootstrap,
        "create_roce_runtime",
        lambda *a, **kw: calls.append(("roce", a, kw)) or f"roce:{a[0]}",
    )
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
    assert res_roce.dcp_ctx.heads == "roce:sub:4-7"
    assert res_roce.dcp_ctx.candidates == "roce:sub:4-7"
    roce_calls = [(a, kw) for name, a, kw in calls if name == "roce"]
    assert len(roce_calls) == 2
    for _, kw in roce_calls:
        for req in ("pipe_tokens", "gather_bytes", "ring", "ring_open", "core_storage"):
            assert req in kw
    from hyperflare_recipes.components.head_exchange import pack_width

    expected_dcp_row_bytes = pack_width(4, (64 // 8) * 4, 512) * 2
    assert (
        roce_calls[1][1]["gather_bytes"]
        >= prep_pcie.token_capacity * expected_dcp_row_bytes
    )


def test_vision_inputs_include_qwen_interpolation_buffers():
    """Verify VisionInputs exposes Helios QWEN_IMAGE_PREPARATION bilinear interpolation buffers."""
    from hyperflare_recipes.recipes.ling33.vision import VisionInputs

    vi = VisionInputs.allocate("cpu", max_patches=32, patch_dim=1536)
    bufs = vi.buffers()
    assert bufs["vision_interpolation_indices"].shape == (32, 4)
    assert bufs["vision_interpolation_indices"].dtype == torch.int64
    assert bufs["vision_interpolation_weights"].shape == (32, 4)
    assert bufs["vision_interpolation_weights"].dtype == torch.float32
