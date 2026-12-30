# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for dead-neuron width-pruned MXFP4 + pre-quantized MXFP8 Flash support."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from hyperflare_recipes.recipes.mistral5 import bootstrap as m5_bootstrap
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config, QuantizationConfig
from hyperflare_recipes.recipes.mistral5.recipe import (
    GDPQuantizationParameters,
    Mistral5Parameters,
    RECIPE,
    _FLASH_PRUNED_DEVICE_BYTES,
    _FLASH_PRUNED_REPO,
    _FLASH_PRUNED_REVISION,
    _flash_pruned_padding_bytes,
)
from hyperflare_recipes.recipes.mistral5.weights import (
    Mistral5Checkpoint,
    Mistral5WeightLoader,
    mxfp8_scale_exponents,
    pack_prequantized_mxfp8_with_qscale,
    planned_shard_shapes,
    validate_checkpoint_inventory,
)
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.checkpoint import CheckpointError, TensorMetadata


_PRUNED_BLOCKS = {
    "3": [[512, 2560]],
    "4": [[512, 5248]],
    "5": [[512, 6144]],
    "7": [[512, 1920]],
    "8": [[512, 5760]],
    "9": [[512, 1792]],
    "11": [[512, 4224]],
    "12": [[512, 2304]],
    "13": [[512, 3712]],
    "15": [[512, 3328]],
    "16": [[512, 3072]],
    "17": [[512, 4224]],
    "19": [[512, 6656]],
    "20": [[512, 6656]],
    "21": [[512, 6272]],
    "23": [[512, 7040]],
}


def _ttgai_params_dict() -> dict:
    return {
        "converted": {"PackMxfp4RoutedExperts": True},
        "dim": 5632,
        "dsa": {
            "fp8_indexer": True,
            "fp8_kv_cache": True,
            "head_dim": 128,
            "match_nope": True,
            "n_heads": 8,
            "norm_eps": 1e-6,
            "rope_head_dim": 0,
            "sharing": (
                "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,"
                "full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,"
                "off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,"
                "off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,"
                "off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"
            ),
            "ssmax_scaling": False,
            "topk": 2048,
        },
        "ffn_type": "squared_relu",
        "gdp": {
            "conv_kernel_size": 4,
            "decay": {"activation": "softplus", "lower_bound": -20.0},
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "num_householder": 3,
            "output_gate": "mamba2",
            "qk_head_dim": 128,
            "v_head_dim": 64,
        },
        "head_dim": 256,
        "hidden_dim": 22528,
        "hybrid_layer_pattern": (
            "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*"
            "EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
        ),
        "layer_naming_convention": "megatron",
        "max_position_embeddings": 1048576,
        "moe": {
            "expert_hidden_dim": 7168,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": True,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_shared_experts": 1,
            "expert_model_parallel": 1,
            "expert_parallel": 1,
            "experts_fake_quant": "mxfp4",
            "first_k_dense_replace": 0,
            "route_every_n": 1,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "routed_scale": 3.16,
            "router_bias_space": "logit",
            "shortcut_moe_pos1": True,
            "use_load_balancing_bias": True,
        },
        "mtp": {
            "depth": 3,
            "dsa": {
                "fp8_indexer": True,
                "fp8_kv_cache": False,
                "head_dim": 128,
                "match_nope": True,
                "n_heads": 8,
                "norm_eps": 1e-6,
                "rope_head_dim": 0,
                "sharing": None,
                "ssmax_scaling": False,
                "topk": 2048,
            },
            "is_moe": True,
            "n_layers": 1,
            "nope": "nope",
            "norm_strategy": "megatron",
            "target_activation_layers": "-1",
        },
        "mxfp4_pruned_experts": {"blocks": _PRUNED_BLOCKS, "format": "ml5_mxfp4_pruned_v1"},
        "n_heads": 32,
        "n_kv_heads": 1,
        "n_layers": 92,
        "nope": "nope",
        "norm_eps": 1e-5,
        "quantization": {
            "block_size_in": 32,
            "block_size_out": 1,
            "qformat_weight": "fp8_e4m3",
            "qscheme_weight": "BLOCK",
            "quantize_indexer_q_projection": False,
            "use_ue8m0_for_qscales": True,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"init": 0.999, "max_forget": 0.1},
                "wide_embedding": False,
                "write_init_scale": 0.01,
            }
        },
        "rope_theta": 10000.0,
        "squared_relu_tanh_clamp_scale": 16.0,
        "tied_embeddings": False,
        "unemb_logits_in_fp32": True,
        "vision_encoder": {
            "adapter_bias": False,
            "add_pre_mm_projector_layer_norm": True,
            "hidden_size": 2048,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "image_size": 1540,
            "image_token_id": 10,
            "intermediate_size": 6144,
            "max_image_size": 1540,
            "mm_projector_id": "patch_merge",
            "num_attention_heads": 16,
            "num_channels": 3,
            "num_hidden_layers": 30,
            "patch_size": 14,
            "projector_gelu_tanh_approximate": True,
            "rope_theta": 10000.0,
            "spatial_merge_size": 2,
        },
        "vocab_size": 262144,
    }


def test_parse_ttgai_config_and_pruned_widths() -> None:
    cfg = Mistral5Config.from_dict(_ttgai_params_dict())
    assert cfg.quantization is not None
    assert cfg.quantization.qformat_act == "fp8_e4m3"
    assert cfg.quantization.qscheme_act == "BLOCK"
    assert cfg.quantization.qdynamic_act is True
    assert cfg.quantization.quantize_indexer_q_projection is False
    assert len(cfg.pruned_expert_hidden_dims) == 16
    assert cfg.expert_hidden_dim_for_block(3) == 2560
    assert cfg.expert_hidden_dim_for_block(9) == 1792
    assert cfg.expert_hidden_dim_for_block(23) == 7040
    # Late MoE block (e.g., block 24 = L42) stays untouched at 7168.
    assert cfg.expert_hidden_dim_for_block(24) == 7168
    assert cfg.expert_hidden_dim_for_block(None) == 7168


def test_invalid_pruned_config_rejected() -> None:
    bad = _ttgai_params_dict()
    bad["mxfp4_pruned_experts"] = {"format": "wrong_v0", "blocks": {"3": [[512, 2560]]}}
    with pytest.raises(ValueError, match="format"):
        Mistral5Config.from_dict(bad)

    bad2 = _ttgai_params_dict()
    bad2["mxfp4_pruned_experts"] = {"format": "ml5_mxfp4_pruned_v1", "blocks": {"0": [[512, 2560]]}}
    with pytest.raises(ValueError, match="trunk MoE block"):
        Mistral5Config.from_dict(bad2)

    bad3 = _ttgai_params_dict()
    bad3["mxfp4_pruned_experts"] = {"format": "ml5_mxfp4_pruned_v1", "blocks": {"3": [[512, 2500]]}}
    with pytest.raises(ValueError, match="multiple of 128"):
        Mistral5Config.from_dict(bad3)


def test_tp_partition_coverage_all_16_pruned_widths() -> None:
    cfg = Mistral5Config.from_dict(_ttgai_params_dict())
    tp2_r0 = TensorParallelShard(0, 2)
    tp2_r1 = TensorParallelShard(1, 2)
    for raw_bid, buckets in _PRUNED_BLOCKS.items():
        bid = int(raw_bid)
        inter = buckets[0][1]
        assert cfg.local_expert_intermediate_for_block(bid, TensorParallelShard(0, 1)) == -(-inter // 256) * 256
        covered: list[tuple[int, int]] = []
        for shard in (tp2_r0, tp2_r1):
            first, last, valid = cfg.partition_routed_experts(bid, shard)
            local = last - first
            assert local % 256 == 0
            assert local == cfg.local_expert_intermediate_for_block(bid, shard)
            assert valid % 32 == 0
            assert valid > 0
            covered.append((first, first + valid))
        assert covered[0][0] == 0
        assert covered[0][1] == covered[1][0]
        assert covered[1][1] == inter
        shapes = planned_shard_shapes(cfg, tp2_r0, block_idx=bid)
        assert shapes["moe.experts.w1_weight"][1] == cfg.local_expert_intermediate_for_block(bid, tp2_r0)
        assert shapes["moe.experts.w2_weight"][2] == cfg.local_expert_intermediate_for_block(bid, tp2_r0) // 2


def test_validate_inventory_accepts_prequantized_mxfp8_and_rejects_bad_extra() -> None:
    cfg = Mistral5Config.from_dict(_ttgai_params_dict())
    expected = cfg.expected_checkpoint_tensors(include_mtp=True, include_vision=True)
    # Spot-check pruned expert shape in expected inventory (block 3 -> L05 = 2560, block 24 -> L42 = 7168).
    assert expected["layers.5.experts.0.w1.weight"] == ("U8", (2560, 768))
    assert expected["layers.5.experts.0.w2.weight"] == ("U8", (1536, 1280))
    assert expected["layers.42.experts.0.w1.weight"] == ("U8", (7168, 768))
    assert expected["mtp_layers.0.experts.0.w1.weight"] == ("U8", (7168, 768))

    tensors: dict[str, TensorMetadata] = {}
    for name, (dtype, shape) in expected.items():
        if name in (
            "layers.5.shared_experts.w1.weight",
            "mtp_linear.weight",
        ):
            tensors[name] = TensorMetadata(name=name, shard="s.safetensors", dtype="F8_E4M3", shape=shape, offset=0, nbytes=1)
        else:
            tensors[name] = TensorMetadata(name=name, shard="s.safetensors", dtype=dtype, shape=shape, offset=0, nbytes=1)

    # Add pre-quantized GDP wq + marker w_decay + latent down_proj scale
    tensors["layers.0.attention.wq.weight"] = TensorMetadata(
        name="layers.0.attention.wq.weight", shard="s.safetensors", dtype="F8_E4M3", shape=(5120, 5632), offset=0, nbytes=1
    )
    tensors["layers.0.attention.wq.qscale_weight"] = TensorMetadata(
        name="layers.0.attention.wq.qscale_weight", shard="s.safetensors", dtype="F32", shape=(5120, 176), offset=0, nbytes=1
    )
    tensors["layers.0.attention.w_decay.qscale_weight"] = TensorMetadata(
        name="layers.0.attention.w_decay.qscale_weight", shard="s.safetensors", dtype="F32", shape=(40, 176), offset=0, nbytes=1
    )
    tensors["layers.5.routed_expert_down_proj.weight"] = TensorMetadata(
        name="layers.5.routed_expert_down_proj.weight", shard="s.safetensors", dtype="F8_E4M3", shape=(1536, 5632), offset=0, nbytes=1
    )
    tensors["layers.5.routed_expert_down_proj.qscale_weight"] = TensorMetadata(
        name="layers.5.routed_expert_down_proj.qscale_weight", shard="s.safetensors", dtype="F32", shape=(1536, 176), offset=0, nbytes=1
    )

    manifest = Mistral5Checkpoint(snapshot=Path("/tmp/fake"), tensors=MappingProxyType(tensors), shards=(), config=cfg)
    counts = validate_checkpoint_inventory(manifest, include_mtp=True, include_vision=True)
    assert counts["total"] == len(tensors)

    # Unknown extra tensor must still fail closed.
    bad_tensors = dict(tensors)
    bad_tensors["layers.0.mystery.weight"] = TensorMetadata(
        name="layers.0.mystery.weight", shard="s.safetensors", dtype="BF16", shape=(16,), offset=0, nbytes=1
    )
    bad_manifest = Mistral5Checkpoint(snapshot=Path("/tmp/fake"), tensors=MappingProxyType(bad_tensors), shards=(), config=cfg)
    with pytest.raises(CheckpointError, match="extra=1"):
        validate_checkpoint_inventory(bad_manifest, include_mtp=True, include_vision=True)

    # F8_E4M3 without matching qscale_weight must fail closed.
    bad_tensors2 = dict(tensors)
    bad_tensors2["layers.5.gate.weight"] = TensorMetadata(
        name="layers.5.gate.weight", shard="s.safetensors", dtype="F8_E4M3", shape=(512, 5632), offset=0, nbytes=1
    )
    bad_manifest2 = Mistral5Checkpoint(snapshot=Path("/tmp/fake"), tensors=MappingProxyType(bad_tensors2), shards=(), config=cfg)
    with pytest.raises(CheckpointError, match="layers.5.gate.weight"):
        validate_checkpoint_inventory(bad_manifest2, include_mtp=True, include_vision=True)


def test_mxfp8_scale_exponents_validation_cpu() -> None:
    valid = torch.tensor([[1.0, 0.5, 2.0, 2.0**-15]], dtype=torch.float32)
    exp = mxfp8_scale_exponents(valid, validate=True)
    assert exp.dtype == torch.uint8
    assert exp.tolist() == [[127, 126, 128, 112]]

    with pytest.raises(ValueError, match="powers of two"):
        mxfp8_scale_exponents(torch.tensor([[1.5]], dtype=torch.float32), validate=True)

    with pytest.raises(ValueError, match="powers of two"):
        mxfp8_scale_exponents(torch.tensor([[-2.0]], dtype=torch.float32), validate=True)

    with pytest.raises(ValueError, match="outside normal E8M0 range"):
        mxfp8_scale_exponents(torch.tensor([[0.0]], dtype=torch.float32), validate=True)

    with pytest.raises(ValueError, match="outside normal E8M0 range"):
        mxfp8_scale_exponents(torch.tensor([[float("inf")]], dtype=torch.float32), validate=True)

    # Non-power-of-two error takes precedence when both violations occur in one tensor.
    with pytest.raises(ValueError, match="powers of two"):
        mxfp8_scale_exponents(torch.tensor([[0.0, 1.5]], dtype=torch.float32), validate=True)


def test_load_routed_experts_padded_slice_cpu() -> None:
    cfg = Mistral5Config.from_dict(_ttgai_params_dict())
    inter = 5248  # block 4 (odd multiple of 128 -> TP2 pads rank 1 tail)
    latent = 1536
    w1_0 = torch.randint(1, 255, (inter, latent // 2), dtype=torch.uint8)
    s1_0 = torch.full((inter, latent // 32), 120, dtype=torch.uint8)
    w2_0 = torch.randint(1, 255, (latent, inter // 2), dtype=torch.uint8)
    s2_0 = torch.full((latent, inter // 32), 121, dtype=torch.uint8)

    class _FakeSession:
        def flush(self) -> None:
            pass

    for rank in (0, 1):
        loader = object.__new__(Mistral5WeightLoader)
        loader.config = cfg
        loader.shard = TensorParallelShard(rank, 2)
        loader.device = torch.device("cpu")
        loader._session = _FakeSession()
        loader._open = True
        loader.expert_scale_compression = None
        loader._expert_scale_scratch = None
        loader._sources = {
            "layers.7.experts.0.w1.weight": w1_0,
            "layers.7.experts.0.w1.weight_scale": s1_0,
            "layers.7.experts.0.w2.weight": w2_0,
            "layers.7.experts.0.w2.weight_scale": s2_0,
        }
        loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
        loader._require_open = lambda: None
        out = loader.load_routed_experts(
            "layers.7", expert_ids=[0], expert_hidden_dim=inter, prepare_b12x=False, temporary=True
        )
        assert tuple(out.w1_weight.shape) == (1, 2816, latent // 2)
        assert tuple(out.w2_weight.shape) == (1, latent, 1408)
        if rank == 0:
            assert torch.equal(out.w1_weight[0], w1_0[:2816])
            assert torch.equal(out.w2_weight[0], w2_0[:, :1408])
        else:
            valid = inter - 2816
            assert valid == 2432
            assert torch.equal(out.w1_weight[0, :valid], w1_0[2816:])
            assert torch.equal(out.w1_weight[0, valid:], torch.zeros_like(out.w1_weight[0, valid:]))
            assert torch.all(out.w1_scale[0, valid:] == 127)
            assert torch.equal(out.w2_weight[0, :, : valid // 2], w2_0[:, 1408:])
            assert torch.equal(out.w2_weight[0, :, valid // 2 :], torch.zeros_like(out.w2_weight[0, :, valid // 2 :]))
            assert torch.all(out.w2_scale[0, :, valid // 32 :] == 127)


def test_recipe_checkpoint_registration_and_no_double_subtract() -> None:
    ckpts = {c.alias: c for c in RECIPE.checkpoints}
    assert "nemochonk-flash-pruned-mxfp4" in ckpts
    assert "mistral5-flash-pruned-mxfp4" in ckpts
    ckpt = ckpts["nemochonk-flash-pruned-mxfp4"]
    assert ckpt.repository == _FLASH_PRUNED_REPO
    assert ckpt.revision == _FLASH_PRUNED_REVISION
    assert ckpt.device_bytes == _FLASH_PRUNED_DEVICE_BYTES

    gpu = SimpleNamespace(name="NVIDIA GB10", total_bytes=123 << 30, capability=(12, 1), integrated=True)
    for world, expected_pad in ((1, 855_638_016), (2, 1_390_411_776), (4, 1_657_798_656)):
        ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=world, gpus=(gpu,) * world)
        base_bytes = ckpt.device_bytes // world
        assert _flash_pruned_padding_bytes(world) == expected_pad
        p_plain = Mistral5Parameters()
        p_flags = Mistral5Parameters(
            gdp_quantization=GDPQuantizationParameters(gdp_quantization="mxfp8"),
        )
        assert p_plain.adjust_weights_bytes(base_bytes, ctx) == base_bytes + expected_pad
        assert p_flags.adjust_weights_bytes(base_bytes, ctx) == base_bytes + expected_pad


def test_quantization_config_validates_activation_fields() -> None:
    base = _ttgai_params_dict()["quantization"]
    for override in (
        {"qscheme_act": "PER_TENSOR"},
        {"qformat_act": "fp8_e5m2"},
        {"qdynamic_act": False},
    ):
        raw = {**base, **override}
        with pytest.raises(ValueError, match="Unsupported Mistral 5 linear quantization"):
            QuantizationConfig.from_dict(raw)


def test_validate_inventory_rejects_fp8_on_marker_and_vision_layers() -> None:
    cfg = Mistral5Config.from_dict(_ttgai_params_dict())
    expected = cfg.expected_checkpoint_tensors(include_mtp=True, include_vision=True)

    def _make_manifest(tensors: dict[str, tuple[str, tuple[int, ...]]]) -> Mistral5Checkpoint:
        meta = {
            k: TensorMetadata(name=k, shard="s.safetensors", dtype=v[0], shape=v[1], offset=0, nbytes=1)
            for k, v in tensors.items()
        }
        return Mistral5Checkpoint(
            snapshot=Path("/tmp/fake"),
            config=cfg,
            tensors=MappingProxyType(meta),
            shards=(),
        )

    # Marker-only w_decay.qscale_weight accepts BF16 w_decay.weight, rejects F8_E4M3.
    t_marker = dict(expected)
    decay_w = "layers.0.attention.w_decay.weight"
    decay_s = "layers.0.attention.w_decay.qscale_weight"
    t_marker[decay_s] = ("F32", (t_marker[decay_w][1][0], t_marker[decay_w][1][1] // 32))
    validate_checkpoint_inventory(_make_manifest(t_marker), include_mtp=True, include_vision=True)
    t_marker[decay_w] = ("F8_E4M3", t_marker[decay_w][1])
    with pytest.raises(CheckpointError, match="dtype/shape mismatch"):
        validate_checkpoint_inventory(_make_manifest(t_marker), include_mtp=True, include_vision=True)

    # Vision attention layers must never accept optional qscale_weight or F8_E4M3.
    vis_w = next(k for k in expected if k.startswith("vision_encoder.") and k.endswith(".attention.wq.weight"))
    vis_s = vis_w[: -len(".weight")] + ".qscale_weight"
    t_vis = dict(expected)
    t_vis[vis_s] = ("F32", (t_vis[vis_w][1][0], t_vis[vis_w][1][1] // 32))
    t_vis[vis_w] = ("F8_E4M3", t_vis[vis_w][1])
    with pytest.raises(CheckpointError, match="extra="):
        validate_checkpoint_inventory(_make_manifest(t_vis), include_mtp=True, include_vision=True)


def test_load_routed_experts_validates_all_experts_when_valid_is_zero() -> None:
    cfg = Mistral5Config.from_dict(_ttgai_params_dict())
    inter = 2304  # block 12: TP4 rank 3 owns [2304, 3072) -> valid == 0
    latent = 1536

    class _FakeSession:
        def flush(self) -> None:
            pass

    loader = object.__new__(Mistral5WeightLoader)
    loader.config = cfg
    loader.shard = TensorParallelShard(3, 4)
    loader.device = torch.device("cpu")
    loader._session = _FakeSession()
    loader._open = True
    loader.expert_scale_compression = None
    loader._expert_scale_scratch = None
    loader._sources = {
        "layers.18.experts.0.w1.weight": torch.zeros((inter, latent // 2), dtype=torch.float16),  # wrong dtype
        "layers.18.experts.0.w1.weight_scale": torch.zeros((inter, latent // 32), dtype=torch.uint8),
        "layers.18.experts.0.w2.weight": torch.zeros((latent, inter // 2), dtype=torch.uint8),
        "layers.18.experts.0.w2.weight_scale": torch.zeros((latent, inter // 32), dtype=torch.uint8),
    }
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader._require_open = lambda: None
    with pytest.raises(ValueError, match="unexpected MXFP4 expert geometry or dtype"):
        loader.load_routed_experts(
            "layers.18", expert_ids=[0], expert_hidden_dim=inter, prepare_b12x=False, temporary=True
        )


def test_offload_and_tp8_rejected_for_pruned_flash() -> None:
    ckpts = {c.alias: c for c in RECIPE.checkpoints}
    ckpt = ckpts["nemochonk-flash-pruned-mxfp4"]
    gpu = SimpleNamespace(name="RTX PRO 6000", total_bytes=96 << 30, capability=(12, 0), integrated=False)
    p = Mistral5Parameters()
    assert p.filter_world_sizes((1, 2, 4, 8), ParameterContext(recipe=RECIPE, checkpoint=ckpt, gpus=(gpu,) * 4)) == (4,)

    with pytest.raises(UsageError, match="128-aligned"):
        p.validate(ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=8, gpus=(gpu,) * 8))

    p_offload = Mistral5Parameters(tiered_moe_offload=TieredMoeOffloadParameters(enabled=True))
    with pytest.raises(UsageError, match="offload"):
        p_offload.validate(ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=4, gpus=(gpu,) * 4))

    p_extents = Mistral5Parameters(tiered_moe_offload=TieredMoeOffloadParameters(extents_dir="/tmp/extents"))
    with pytest.raises(UsageError, match="offload"):
        p_extents.validate(ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=4, gpus=(gpu,) * 4))

    cfg = Mistral5Config.from_dict(_ttgai_params_dict())
    fake_boot_cfg = SimpleNamespace(tiered_moe_offload=TieredMoeOffloadParameters(enabled=True), mtp=True)
    fake_manifest = SimpleNamespace(config=cfg)
    with pytest.raises(ValueError, match="heterogeneous-width"):
        m5_bootstrap._configure_tiered_moe(
            fake_boot_cfg,
            fake_manifest,
            shard=TensorParallelShard(0, 4),
            group=None,
            is_low_vram_discrete=False,
        )


def test_load_mxfp8_linear_group_fp8_mixed_dtype_and_staging_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    import b12x.gemm.blockscaled as blockscaled
    import hyperflare_recipes.recipes.mistral5.weights as m5_weights

    alloc_calls: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _fake_alloc(shape, *, dtype, device):
        alloc_calls.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device=device)

    def _fake_pack(qweight, e8m0, *, recipe, allocate, retain_scale_rows):
        return SimpleNamespace(
            weight=SimpleNamespace(values=qweight, scale_rows=e8m0 if retain_scale_rows else None, scale_mma=e8m0)
        )

    monkeypatch.setattr(blockscaled, "pack_weight", _fake_pack)
    monkeypatch.setattr(m5_weights, "persistent_empty", _fake_alloc)
    monkeypatch.setattr(m5_weights, "record_numeric_tensor", lambda _t: None)

    class _FakeSession:
        def flush(self) -> None:
            pass

    loader = object.__new__(Mistral5WeightLoader)
    loader.config = Mistral5Config.from_dict(_ttgai_params_dict())
    loader.shard = TensorParallelShard(0, 2)
    loader.device = torch.device("cpu")
    loader._session = _FakeSession()
    loader._open = True
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader._require_open = lambda: None
    loader.validate_scales = True
    loader._sources = {
        "layers.0.attention.wq.weight": torch.ones((16, 160), dtype=torch.float8_e4m3fn),
        "layers.0.attention.wq.qscale_weight": torch.ones((16, 5), dtype=torch.float32),
        "layers.0.attention.wk.weight": torch.ones((16, 160), dtype=torch.bfloat16),
        "layers.0.attention.wk.qscale_weight": torch.ones((16, 5), dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="Mixed source dtypes"):
        loader.load_mxfp8_linear_group(("layers.0.attention.wq", "layers.0.attention.wk"))

    # Non-128-aligned cols must NOT allocate staging via persistent_empty.
    loader._sources["layers.0.attention.wk.weight"] = torch.ones((16, 160), dtype=torch.float8_e4m3fn)
    monkeypatch.setattr(
        torch.Tensor,
        "is_cuda",
        property(lambda self: True),
        raising=False,
    )
    packed = pack_prequantized_mxfp8_with_qscale(
        loader._sources["layers.0.attention.wq.weight"],
        loader._sources["layers.0.attention.wq.qscale_weight"],
        allocate=_fake_alloc,
        retain_scale_rows=False,
    )
    assert alloc_calls == []
    assert packed.weight.values.dtype == torch.float8_e4m3fn

    # Non-finite FP8 weight is rejected when validate_scales=True.
    bad_w = torch.full((16, 128), float("nan"), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="non-finite"):
        pack_prequantized_mxfp8_with_qscale(
            bad_w,
            torch.ones((16, 4), dtype=torch.float32),
            allocate=_fake_alloc,
            retain_scale_rows=False,
        )


def test_baseline_flash_tp8_preserves_exact_896_sharding() -> None:
    raw = _ttgai_params_dict()
    raw.pop("mxfp4_pruned_experts", None)
    raw.pop("quantization", None)
    base_cfg = Mistral5Config.from_dict(raw)
    assert not base_cfg.pruned_expert_hidden_dims
    for rank in range(8):
        first, last, valid = base_cfg.partition_routed_experts(None, TensorParallelShard(rank, 8))
        assert last - first == 896
        assert valid == 896
        assert first == rank * 896


def test_load_mxfp8_linear_group_fp8_success_and_load_gdp_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    import b12x.gemm.blockscaled as blockscaled
    import hyperflare_recipes.recipes.mistral5.weights as m5_weights

    alloc_calls: list[tuple[tuple[int, ...], torch.dtype]] = []
    pack_calls: list[dict[str, object]] = []

    def _fake_alloc(shape, *, dtype, device):
        alloc_calls.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device=device)

    def _fake_pack(qweight, e8m0, *, recipe, allocate, retain_scale_rows):
        pack_calls.append(
            {
                "shape": tuple(qweight.shape),
                "dtype": qweight.dtype,
                "recipe": recipe,
                "retain_scale_rows": retain_scale_rows,
            }
        )
        return SimpleNamespace(
            weight=SimpleNamespace(values=qweight, scale_rows=e8m0 if retain_scale_rows else None, scale_mma=e8m0)
        )

    monkeypatch.setattr(blockscaled, "pack_weight", _fake_pack)
    monkeypatch.setattr(m5_weights, "persistent_empty", _fake_alloc)
    monkeypatch.setattr(m5_weights, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True), raising=False)

    loader = object.__new__(Mistral5WeightLoader)
    loader.config = Mistral5Config.from_dict(_ttgai_params_dict())
    loader.shard = TensorParallelShard(0, 2)
    loader.device = torch.device("cpu")
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._open = True
    loader.expert_scale_compression = None
    loader._expert_scale_scratch = None
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader._require_open = lambda: None
    loader.validate_scales = True

    # 1. Real entry-point FP8_E4M3 success path for both cols%128==0 and cols%128!=0.
    for cols in (128, 160):
        alloc_calls.clear()
        pack_calls.clear()
        loader._sources = {
            "p.wq.weight": torch.ones((16, cols), dtype=torch.float8_e4m3fn),
            "p.wq.qscale_weight": torch.ones((16, cols // 32), dtype=torch.float32),
            "p.wk.weight": torch.ones((16, cols), dtype=torch.float8_e4m3fn),
            "p.wk.qscale_weight": torch.ones((16, cols // 32), dtype=torch.float32),
        }
        out = loader.load_mxfp8_linear_group(("p.wq", "p.wk"), temporary=False)
        assert out.weight.values.dtype == torch.float8_e4m3fn
        assert len(pack_calls) == 1
        assert pack_calls[0]["shape"] == (32, cols)
        if cols % 128 == 0:
            assert (32, cols) in [(s, d)[0] for s, d in alloc_calls]
        else:
            assert alloc_calls == []

    # 2. load_gdp rejects mixed qscale presence and non-128-aligned TP8.
    gdp = loader.config.gdp
    dim = loader.config.dim
    attn = "layers.0.attention"
    loader._sources = {
        f"{attn}.wq.weight": torch.ones((gdp.q_dim, dim), dtype=torch.float8_e4m3fn),
        f"{attn}.wq.qscale_weight": torch.ones((gdp.q_dim, dim // 32), dtype=torch.float32),
        f"{attn}.wk.weight": torch.ones((gdp.k_dim, dim), dtype=torch.float8_e4m3fn),
        f"{attn}.wv.weight": torch.ones((gdp.v_dim, dim), dtype=torch.float8_e4m3fn),
        f"{attn}.wo_gate.weight": torch.ones((gdp.output_dim, dim), dtype=torch.float8_e4m3fn),
        f"{attn}.wo.weight": torch.ones((dim, gdp.output_dim), dtype=torch.float8_e4m3fn),
    }
    with pytest.raises(ValueError, match="mixed qscale_weight"):
        loader.load_gdp("layers.0")

    loader._sources.update(
        {
            f"{attn}.wk.qscale_weight": torch.ones((gdp.k_dim, dim // 32), dtype=torch.float32),
            f"{attn}.wv.qscale_weight": torch.ones((gdp.v_dim, dim // 32), dtype=torch.float32),
            f"{attn}.wo_gate.qscale_weight": torch.ones((gdp.output_dim, dim // 32), dtype=torch.float32),
            f"{attn}.wo.qscale_weight": torch.ones((dim, gdp.output_dim // 32), dtype=torch.float32),
        }
    )
    loader.shard = TensorParallelShard(0, 8)
    with pytest.raises(ValueError, match="128-aligned"):
        loader.load_gdp("layers.0")


@pytest.mark.skipif(
    not (torch.cuda.is_available() and __import__("os").environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_prequantized_mxfp8_and_pruned_routed_experts_cuda_parity() -> None:
    from b12x.quantization.mxfp8 import dequantize_mxfp8_rows_torch
    from hyperflare_recipes.recipes.mistral5.reference import dequantize_mxfp8_weight_ref

    torch.manual_seed(0)
    w_bf16 = torch.randn((128, 256), dtype=torch.bfloat16, device="cuda") * 0.5
    exps = torch.randint(-3, 4, (128, 8), dtype=torch.int32, device="cuda")
    qscale = torch.pow(2.0, exps.float())
    w_fp8 = w_bf16.to(torch.float8_e4m3fn)
    packed = pack_prequantized_mxfp8_with_qscale(w_fp8, qscale, allocate=None, retain_scale_rows=True)
    deq = dequantize_mxfp8_rows_torch(packed.weight.values, packed.weight.scale_rows)
    ref = dequantize_mxfp8_weight_ref(w_fp8, qscale)
    assert torch.allclose(deq.float(), ref, atol=1e-4, rtol=1e-4)

    # Padded width including valid == 0 (TP4 block 12 rank 3: layers.18, inter=2304 -> local=768).
    cfg = Mistral5Config.from_dict(_ttgai_params_dict())
    loader = object.__new__(Mistral5WeightLoader)
    loader.config = cfg
    loader.shard = TensorParallelShard(3, 4)
    loader.device = torch.device("cuda")
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._open = True
    loader.expert_scale_compression = None
    loader._expert_scale_scratch = None
    loader._copy = lambda dst, src, numeric=True: dst.copy_(src)
    loader._require_open = lambda: None
    inter, latent = 2304, 1536
    loader._sources = {
        "layers.18.experts.0.w1.weight": torch.zeros((inter, latent // 2), dtype=torch.uint8),
        "layers.18.experts.0.w1.weight_scale": torch.full((inter, latent // 32), 127, dtype=torch.uint8),
        "layers.18.experts.0.w2.weight": torch.zeros((latent, inter // 2), dtype=torch.uint8),
        "layers.18.experts.0.w2.weight_scale": torch.full((latent, inter // 32), 127, dtype=torch.uint8),
    }
    first, last, valid = cfg.partition_routed_experts(12, TensorParallelShard(3, 4), expert_hidden_dim=inter)
    assert valid == 0 and (last - first) == 768
    prepared = loader.load_routed_experts(
        "layers.18",
        expert_ids=[0],
        expert_hidden_dim=inter,
        prepare_b12x=True,
        temporary=True,
    )
    assert prepared is not None

    # Non-zero partial tail (TP2 block 4 rank 1: inter=5248 -> local=2816, valid=2432).
    inter_p = 5248
    loader.shard = TensorParallelShard(1, 2)
    w1 = torch.randint(0, 256, (inter_p, latent // 2), dtype=torch.uint8)
    s1 = torch.randint(120, 132, (inter_p, latent // 32), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (latent, inter_p // 2), dtype=torch.uint8)
    s2 = torch.randint(120, 132, (latent, inter_p // 32), dtype=torch.uint8)
    loader._sources = {
        "layers.6.experts.0.w1.weight": w1,
        "layers.6.experts.0.w1.weight_scale": s1,
        "layers.6.experts.0.w2.weight": w2,
        "layers.6.experts.0.w2.weight_scale": s2,
    }
    first_p, last_p, valid_p = cfg.partition_routed_experts(4, TensorParallelShard(1, 2), expert_hidden_dim=inter_p)
    assert valid_p == 2432 and (last_p - first_p) == 2816
    raw_p = loader.load_routed_experts(
        "layers.6",
        expert_ids=[0],
        expert_hidden_dim=inter_p,
        prepare_b12x=False,
        temporary=True,
    )
    assert torch.equal(raw_p.w1_weight[0, valid_p:].cpu(), torch.zeros_like(raw_p.w1_weight[0, valid_p:].cpu()))
    assert torch.all(raw_p.w1_scale[0, valid_p:].cpu() == 127)
    prepared_p = loader.load_routed_experts(
        "layers.6",
        expert_ids=[0],
        expert_hidden_dim=inter_p,
        prepare_b12x=True,
        temporary=True,
    )
    assert prepared_p is not None
