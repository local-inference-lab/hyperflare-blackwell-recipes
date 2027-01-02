# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU byte-exact verification for Muse-Glimmer LCM weight partition annotations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib

import pytest
import torch

from b12x.gemm.blockscaled._linear import (
    MXFP8LinearWeight,
    NVFP4LinearWeight,
    TensorFP8LinearWeight,
)
from b12x.quantization.mxfp8 import MXFP8Rows
from hyperflare_recipes.components.dflash2_weights import DraftLayerWeights, DraftWeights
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import LayerSteeringV2, SteeringSidecarV2
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
from hyperflare_recipes.components.weights import GroupedLinearWeights, MLPWeights
from hyperflare_recipes.recipes.muse_glimmer.config import ModelConfig
from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig
from hyperflare_recipes.recipes.muse_glimmer.weights import (
    LayerWeights,
    ModelWeights,
    annotate_muse_glimmer_weights,
)
from ignition.preparation.rebuild_manifest import (
    declare_weights,
    declared_views,
    lookup_partition,
    weight_container,
    weight_payload_declaration,
)


def _raw_view_bytes(tensor: torch.Tensor) -> bytes:
    """Return physical byte span covered by a contiguous or permuted-contiguous tensor view."""
    storage = tensor.untyped_storage()
    offset = tensor.storage_offset() * tensor.element_size()
    nbytes = tensor.numel() * tensor.element_size()
    raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(storage, offset, (nbytes,))
    return raw.cpu().numpy().tobytes()


def _extract_part_bytes(raw: bytes, part: dict) -> bytes:
    """Extract dense atom bytes matching Heliopause StridedAtomStream geometry."""
    outer_rows = part["outer_rows"]
    outer_stride = part["outer_stride_bytes"]
    inner_count = part["inner_count"]
    inner_stride = part["inner_stride_bytes"]
    atom_row = part["atom_row_bytes"]
    base = part["byte_offset"]
    chunks = []
    for o in range(outer_rows):
        o_base = base + o * outer_stride
        for i in range(inner_count):
            start = o_base + i * inner_stride
            end = start + atom_row
            assert 0 <= start < end <= len(raw)
            chunks.append(raw[start:end])
    return b"".join(chunks)


def _validate_partition_coverage(view_name: str, part_spec: dict, total_bytes: int) -> None:
    """Verify Heliopause partition invariants: pairwise disjoint and exact full-tensor coverage."""
    covered = bytearray(total_bytes)
    total_part_bytes = 0
    for part in part_spec["parts"]:
        outer_rows = part["outer_rows"]
        outer_stride = part["outer_stride_bytes"]
        inner_count = part["inner_count"]
        inner_stride = part["inner_stride_bytes"]
        atom_row = part["atom_row_bytes"]
        base = part["byte_offset"]
        for o in range(outer_rows):
            o_base = base + o * outer_stride
            for i in range(inner_count):
                start = o_base + i * inner_stride
                end = start + atom_row
                assert 0 <= start < end <= total_bytes, (
                    f"{view_name}: part [{start}..{end}) out of [0..{total_bytes})"
                )
                assert not any(covered[start:end]), f"{view_name}: overlapping part at [{start}..{end})"
                covered[start:end] = bytes([1]) * atom_row
                total_part_bytes += atom_row
    assert total_part_bytes == total_bytes, f"{view_name}: covered {total_part_bytes} != {total_bytes}"
    assert all(covered), f"{view_name}: uncovered bytes in partition"


def _swizzle_scale_mma_cpu(scales_u8: torch.Tensor, scale_dtype: torch.dtype) -> torch.Tensor:
    """Pack 2D block scales into b12x swizzled [32, 4, m_tiles, 4, k_tiles, 1] layout on CPU."""
    m, k_blocks = int(scales_u8.shape[0]), int(scales_u8.shape[1])
    m_tiles = (m + 127) // 128
    k_tiles = (k_blocks + 3) // 4
    padded = torch.full((1, m_tiles * 128, k_tiles * 4), 127, dtype=torch.uint8)
    padded[0, :m, :k_blocks] = scales_u8
    physical = (
        padded.view(1, m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )
    return physical.view(scale_dtype).permute(3, 4, 1, 5, 2, 0)


def _pack_mxfp8_cpu(weight_u8: torch.Tensor, scale_u8: torch.Tensor) -> MXFP8LinearWeight:
    out_features, in_features = weight_u8.shape
    values = weight_u8.view(torch.float8_e4m3fn).contiguous()
    scale_rows = scale_u8.view(torch.float8_e8m0fnu).reshape(1, out_features, in_features // 32).contiguous()
    scale_mma = _swizzle_scale_mma_cpu(scale_u8, torch.float8_e8m0fnu)
    return MXFP8LinearWeight(
        weight=MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma),
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
    )


def _pack_nvfp4_cpu(
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    global_scale: torch.Tensor,
    activation_global_scale: torch.Tensor | None = None,
) -> NVFP4LinearWeight:
    out_features, packed_k = weight_u8.shape
    in_features = packed_k * 2
    values = weight_u8.contiguous()
    scale_mma = _swizzle_scale_mma_cpu(scale_u8, torch.float8_e4m3fn)
    return NVFP4LinearWeight(
        values=values,
        scale_mma=scale_mma,
        global_scale=global_scale.clone(),
        global_scale_kind="multiplier",
        in_features=in_features,
        out_features=out_features,
        activation_global_scale=None if activation_global_scale is None else activation_global_scale.clone(),
    )


def _pack_tensor_fp8_cpu(
    weight_u8: torch.Tensor,
    output_scale: torch.Tensor,
    block_scale: torch.Tensor | None = None,
) -> TensorFP8Weight:
    out_features, in_features = weight_u8.shape
    values = weight_u8.view(torch.float8_e4m3fn).contiguous()
    scale_u8 = torch.full((out_features, in_features // 32), 127, dtype=torch.uint8)
    scale_mma = _swizzle_scale_mma_cpu(scale_u8, torch.float8_e8m0fnu)
    if block_scale is None:
        block_scale = torch.ones((out_features // 128, in_features // 128), dtype=torch.float32)
    packed = TensorFP8LinearWeight(
        values=values,
        scale_mma=scale_mma,
        block_scale=block_scale.contiguous(),
        output_scale=output_scale.clone(),
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
    )
    return TensorFP8Weight(packed=packed, input_scale=torch.ones(1, dtype=torch.float32))


def _det_u8(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(1, 250, shape, dtype=torch.uint8, generator=gen)


def _det_bf16(seed: int, shape: tuple[int, ...]) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.float32, generator=gen).to(torch.bfloat16)


@weight_container(("proj",))
@dataclass(frozen=True)
class _FakeVision:
    proj: torch.Tensor


def _make_configs(*, vocab: int = 1024, hidden: int = 512, inter: int = 512, draft_nvfp4: bool = True):
    text = {
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "post_norm_eps": 1e-6,
        "sliding_window": 2048,
        "layer_types": ["sliding_attention", "full_attention"],
        "layer_rope_theta": [1000000.0, 0.0],
        "rope_parameters": {"rope_theta": 1000000.0},
    }
    draft_text = {
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [0, 1],
            "conv_kernel_size": 4,
            "conv_group_size": 16,
            "mask_token_id": 0,
        },
        "quantization_config": (
            {"quant_method": "modelopt", "quant_algo": "NVFP4"} if draft_nvfp4 else None
        ),
    }
    draft_cfg = DraftConfig(text=draft_text)
    cfg = ModelConfig(
        text=text,
        quantization={},
        vision=None,
        draft=draft_cfg,
        kv_cache_quant_algo="FP8",
    )
    return cfg


def _build_full_source(cfg: ModelConfig):
    """Build deterministic full unsharded synthetic tensors matching Muse-Glimmer geometry."""
    vocab, hidden, inter = cfg.vocabulary, cfg.hidden, cfg.intermediate
    q_dim = 4 * 128
    kv_dim = 2 * 128
    dc = cfg.draft.text
    d = dc["dflash_config"]
    conv_channels = 2 * int(d["conv_kernel_size"]) * (hidden // int(d["conv_group_size"]))

    src = {
        "embedding": _det_bf16(1, (vocab, hidden)),
        "norm": _det_bf16(2, (hidden,)),
        "head_fp8": _det_u8(3, (vocab, hidden)),
        "head_block_scale": torch.arange(
            1, 1 + (vocab // 128) * (hidden // 128), dtype=torch.float32
        ).reshape(vocab // 128, hidden // 128),
        "head_nvfp4_w": _det_u8(5, (vocab, hidden // 2)),
        "head_nvfp4_s": _det_u8(6, (vocab, hidden // 16)),
        "head_scale": torch.tensor([0.25], dtype=torch.float32),
        "head_bf16": _det_bf16(4, (vocab, hidden)),
        "layers": [],
        "draft": {
            "hidden_norm": _det_bf16(200, (hidden,)),
            "norm": _det_bf16(201, (hidden,)),
            "fc_w": _det_u8(202, (hidden, hidden * 2 // 2)),
            "fc_s": _det_u8(203, (hidden, hidden * 2 // 16)),
            "fc_bf16": _det_bf16(204, (hidden, hidden * 2)),
            "fc_gs": torch.tensor([0.5], dtype=torch.float32),
            "ctx_k_w": _det_u8(205, (kv_dim, hidden // 2)),
            "ctx_k_s": _det_u8(206, (kv_dim, hidden // 16)),
            "ctx_v_w": _det_u8(207, (kv_dim, hidden // 2)),
            "ctx_v_s": _det_u8(208, (kv_dim, hidden // 16)),
            "ctx_k_bf16": _det_bf16(209, (kv_dim, hidden)),
            "ctx_v_bf16": _det_bf16(210, (kv_dim, hidden)),
            "ctx_gs": torch.tensor([0.75], dtype=torch.float32),
            "q_w": _det_u8(211, (q_dim, hidden // 2)),
            "q_s": _det_u8(212, (q_dim, hidden // 16)),
            "k_w": _det_u8(213, (kv_dim, hidden // 2)),
            "k_s": _det_u8(214, (kv_dim, hidden // 16)),
            "v_w": _det_u8(215, (kv_dim, hidden // 2)),
            "v_s": _det_u8(216, (kv_dim, hidden // 16)),
            "o_w": _det_u8(217, (hidden, q_dim // 2)),
            "o_s": _det_u8(218, (hidden, q_dim // 16)),
            "g_w": _det_u8(219, (inter, hidden // 2)),
            "g_s": _det_u8(220, (inter, hidden // 16)),
            "u_w": _det_u8(221, (inter, hidden // 2)),
            "u_s": _det_u8(222, (inter, hidden // 16)),
            "d_w": _det_u8(223, (hidden, inter // 2)),
            "d_s": _det_u8(224, (hidden, inter // 16)),
            "q_bf16": _det_bf16(225, (q_dim, hidden)),
            "k_bf16": _det_bf16(226, (kv_dim, hidden)),
            "v_bf16": _det_bf16(227, (kv_dim, hidden)),
            "o_bf16": _det_bf16(228, (hidden, q_dim)),
            "g_bf16": _det_bf16(229, (inter, hidden)),
            "u_bf16": _det_bf16(230, (inter, hidden)),
            "d_bf16": _det_bf16(231, (hidden, inter)),
            "q_norm": _det_bf16(232, (128,)),
            "k_norm": _det_bf16(233, (128,)),
            "in_norm": _det_bf16(234, (hidden,)),
            "post_norm": _det_bf16(235, (hidden,)),
            "conv_base": _det_bf16(236, (4, 16)),
            "conv_proj": _det_bf16(237, (conv_channels, hidden)),
        },
        "vision": _det_bf16(300, (64, 64)),
        "steering": _det_bf16(301, (2, hidden)),
    }
    for i in range(cfg.layers):
        s = 20 + i * 30
        src["layers"].append({
            "q_w": _det_u8(s + 0, (q_dim, hidden)),
            "q_s": _det_u8(s + 1, (q_dim, hidden // 32)),
            "k_w": _det_u8(s + 2, (kv_dim, hidden)),
            "k_s": _det_u8(s + 3, (kv_dim, hidden // 32)),
            "v_w": _det_u8(s + 4, (kv_dim, hidden)),
            "v_s": _det_u8(s + 5, (kv_dim, hidden // 32)),
            "gate_w": _det_u8(s + 6, (q_dim, hidden)),
            "gate_s": _det_u8(s + 7, (q_dim, hidden // 32)),
            "o_w": _det_u8(s + 8, (hidden, q_dim)),
            "o_s": _det_u8(s + 9, (hidden, q_dim // 32)),
            "mlp_g_w": _det_u8(s + 10, (inter, hidden // 2)),
            "mlp_g_s": _det_u8(s + 11, (inter, hidden // 16)),
            "mlp_u_w": _det_u8(s + 12, (inter, hidden // 2)),
            "mlp_u_s": _det_u8(s + 13, (inter, hidden // 16)),
            "mlp_d_w": _det_u8(s + 14, (hidden, inter // 2)),
            "mlp_d_s": _det_u8(s + 15, (hidden, inter // 16)),
            "gs": torch.tensor([0.5 + 0.1 * i], dtype=torch.float32),
            "ags": torch.tensor([1.25], dtype=torch.float32),
            "norms": tuple(_det_bf16(s + 16 + j, (hidden,)) for j in range(4)),
            "k_scale": torch.tensor([0.125], dtype=torch.float32),
            "v_scale": torch.tensor([0.25], dtype=torch.float32),
        })
    return src


def _build_rank_weights(
    cfg: ModelConfig,
    src: dict,
    *,
    rank: int,
    world_size: int,
    head_kind: str = "tensor_fp8",
    sharded_conv: bool = True,
) -> ModelWeights:
    shard = TensorParallelShard(rank, world_size)
    h0, h1 = shard.partition(cfg.hidden, alignment=16)
    embedding = src["embedding"][:, h0:h1].contiguous()
    norm = src["norm"].clone()

    v0, v1, width = cfg.vocabulary_partition(shard)
    if head_kind == "tensor_fp8":
        head = _pack_tensor_fp8_cpu(
            src["head_fp8"][v0:v1],
            src["head_scale"],
            block_scale=src["head_block_scale"][v0 // 128 : v1 // 128],
        )
    elif head_kind == "mxfp8":
        head_s = torch.full((v1 - v0, cfg.hidden // 32), 127, dtype=torch.uint8)
        head = _pack_mxfp8_cpu(src["head_fp8"][v0:v1], head_s)
    elif head_kind == "nvfp4":
        head = _pack_nvfp4_cpu(src["head_nvfp4_w"][v0:v1], src["head_nvfp4_s"][v0:v1], src["head_scale"])
    elif head_kind == "bf16":
        head = src["head_bf16"][v0:v1].contiguous()
    else:
        raise ValueError(head_kind)

    inter0, inter1 = shard.partition(cfg.intermediate, alignment=128)
    layers = []
    for i in range(cfg.layers):
        ls = src["layers"][i]
        a = cfg.attention(i)
        q0, q1 = shard.partition(a.heads * a.key_dim, alignment=a.key_dim)
        kv0, kv1 = shard.partition(a.kv_heads * a.key_dim, alignment=a.key_dim)
        qkv_w = torch.cat((ls["q_w"][q0:q1], ls["k_w"][kv0:kv1], ls["v_w"][kv0:kv1], ls["gate_w"][q0:q1]), dim=0)
        qkv_s = torch.cat((ls["q_s"][q0:q1], ls["k_s"][kv0:kv1], ls["v_s"][kv0:kv1], ls["gate_s"][q0:q1]), dim=0)
        qkv = _pack_mxfp8_cpu(qkv_w, qkv_s)
        output = _pack_mxfp8_cpu(ls["o_w"][:, q0:q1], ls["o_s"][:, q0 // 32 : q1 // 32])
        gu_w = torch.cat((ls["mlp_g_w"][inter0:inter1], ls["mlp_u_w"][inter0:inter1]), dim=0)
        gu_s = torch.cat((ls["mlp_g_s"][inter0:inter1], ls["mlp_u_s"][inter0:inter1]), dim=0)
        mlp_gu = _pack_nvfp4_cpu(gu_w, gu_s, ls["gs"], ls["ags"])
        mlp_dn = _pack_nvfp4_cpu(
            ls["mlp_d_w"][:, inter0 // 2 : inter1 // 2],
            ls["mlp_d_s"][:, inter0 // 16 : inter1 // 16],
            ls["gs"],
            ls["ags"],
        )
        layers.append(
            LayerWeights(
                qkv=qkv,
                output=output,
                input_norm=ls["norms"][0].clone(),
                post_attention_norm=ls["norms"][1].clone(),
                pre_feedforward_norm=ls["norms"][2].clone(),
                post_feedforward_norm=ls["norms"][3].clone(),
                mlp_gate_up=mlp_gu,
                mlp_down=mlp_dn,
                k_scale=ls["k_scale"].clone(),
                v_scale=ls["v_scale"].clone(),
            )
        )

    ds = src["draft"]
    dc = cfg.draft.text
    dh0, dh1 = shard.partition(int(dc["hidden_size"]), alignment=128)
    dq0, dq1 = shard.partition(4 * 128, alignment=128)
    dkv0, dkv1 = shard.partition(2 * 128, alignment=128)
    di0, di1 = shard.partition(int(dc["intermediate_size"]), alignment=128)
    d = dc["dflash_config"]
    conv_channels = 2 * int(d["conv_kernel_size"]) * (int(dc["hidden_size"]) // int(d["conv_group_size"]))
    c0, c1 = shard.partition(conv_channels) if sharded_conv else (0, conv_channels)

    if cfg.draft.text.get("quantization_config") is not None:
        proj = _pack_nvfp4_cpu(ds["fc_w"][dh0:dh1], ds["fc_s"][dh0:dh1], ds["fc_gs"])
        ctx_part = _pack_nvfp4_cpu(
            torch.cat((ds["ctx_k_w"][dkv0:dkv1], ds["ctx_v_w"][dkv0:dkv1]), dim=0),
            torch.cat((ds["ctx_k_s"][dkv0:dkv1], ds["ctx_v_s"][dkv0:dkv1]), dim=0),
            ds["ctx_gs"],
        )
        dqkv = _pack_nvfp4_cpu(
            torch.cat((ds["q_w"][dq0:dq1], ds["k_w"][dkv0:dkv1], ds["v_w"][dkv0:dkv1]), dim=0),
            torch.cat((ds["q_s"][dq0:dq1], ds["k_s"][dkv0:dkv1], ds["v_s"][dkv0:dkv1]), dim=0),
            ds["ctx_gs"],
        )
        dout = _pack_nvfp4_cpu(ds["o_w"][:, dq0 // 2 : dq1 // 2], ds["o_s"][:, dq0 // 16 : dq1 // 16], ds["ctx_gs"])
        dgu = _pack_nvfp4_cpu(
            torch.cat((ds["g_w"][di0:di1], ds["u_w"][di0:di1]), dim=0),
            torch.cat((ds["g_s"][di0:di1], ds["u_s"][di0:di1]), dim=0),
            ds["ctx_gs"],
        )
        ddn = _pack_nvfp4_cpu(ds["d_w"][:, di0 // 2 : di1 // 2], ds["d_s"][:, di0 // 16 : di1 // 16], ds["ctx_gs"])
    else:
        proj = ds["fc_bf16"][dh0:dh1].contiguous()
        ctx_part = torch.cat((ds["ctx_k_bf16"][dkv0:dkv1], ds["ctx_v_bf16"][dkv0:dkv1]), dim=0).contiguous()
        dqkv = torch.cat((ds["q_bf16"][dq0:dq1], ds["k_bf16"][dkv0:dkv1], ds["v_bf16"][dkv0:dkv1]), dim=0).contiguous()
        dout = ds["o_bf16"][:, dq0:dq1].contiguous()
        dgu = torch.cat((ds["g_bf16"][di0:di1], ds["u_bf16"][di0:di1]), dim=0).contiguous()
        ddn = ds["d_bf16"][:, di0:di1].contiguous()

    conv_dict = {
        "base": ds["conv_base"].clone(),
        "projection": ds["conv_proj"][c0:c1].contiguous(),
    }
    dlayer = DraftLayerWeights(
        qkv=dqkv,
        output=dout,
        mlp=MLPWeights(gate_up=dgu, down=ddn),
        query_norm=ds["q_norm"].clone(),
        key_norm=ds["k_norm"].clone(),
        input_norm=ds["in_norm"].clone(),
        post_attention_norm=ds["post_norm"].clone(),
        attention_conv=conv_dict,
        mlp_conv={"base": ds["conv_base"].clone(), "projection": ds["conv_proj"][c0:c1].contiguous()},
    )
    draft_context_kv = (
        GroupedLinearWeights(parts=(ctx_part,), widths=(2 * (dkv1 - dkv0),))
        if cfg.draft.text.get("quantization_config") is not None
        else ctx_part
    )
    draft = DraftWeights(
        projection=proj,
        hidden_norm=ds["hidden_norm"].clone(),
        norm=ds["norm"].clone(),
        context_kv=draft_context_kv,
        layers=(dlayer,),
        selector={
            "projection": _det_bf16(250, (32, cfg.hidden)),
            "predecessor": _det_bf16(251, (16, 32)),
            "successor": _det_bf16(252, (16, 32)),
        },
    )
    steering = SteeringSidecarV2(
        layers={
            0: LayerSteeringV2(
                basis=src["steering"].clone(),
                strength=torch.ones(2, dtype=torch.bfloat16),
            )
        },
        sha256=hashlib.sha256(b"steering").digest(),
    )
    return ModelWeights(
        config=cfg,
        shard=shard,
        embedding=embedding,
        norm=norm,
        head=head,
        layers=tuple(layers),
        allocated_bytes=0,
        draft=draft,
        vision=_FakeVision(proj=src["vision"].clone()),
        steering=steering,
    )


@pytest.mark.parametrize("draft_nvfp4", [True, False])
@pytest.mark.parametrize("head_kind", ["tensor_fp8", "mxfp8", "nvfp4", "bf16"])
def test_muse_glimmer_lcm_tp1_tp2_byte_exact_reconstruction(draft_nvfp4: bool, head_kind: str):
    """TP1 and TP2 ranks produce bit-identical replicated blobs and LCM shard atoms."""
    cfg = _make_configs(draft_nvfp4=draft_nvfp4)
    src = _build_full_source(cfg)
    lcm_shards = 2

    replicated_hashes: dict[tuple[int, str], bytes] = {}
    atom_hashes: dict[tuple[int, str, int], bytes] = {}
    view_kinds_by_tp: dict[int, dict[str, str]] = {}

    for world_size in (1, 2):
        kinds: dict[str, str] = {}
        seen_shards: dict[str, set[int]] = defaultdict(set)
        for rank in range(world_size):
            weights = _build_rank_weights(cfg, src, rank=rank, world_size=world_size, head_kind=head_kind)
            annotate_muse_glimmer_weights(weights, lcm_shards=lcm_shards)
            declared = declare_weights(
                weights,
                components=("embedding", "norm", "head", "draft", "vision", "steering"),
            )
            payload = weight_payload_declaration(declared)
            tensors_by_name = {name: tensor for name, _owner, tensor, _group, _storage in declared_views(declared)}

            assert len(payload["views"]) > 0
            for view in payload["views"]:
                name = view["name"]
                tensor = tensors_by_name[name]
                raw = _raw_view_bytes(tensor)
                part = view.get("partition")
                assert part is not None, f"{name}: missing partition annotation"
                kind = part["kind"]
                kinds[name] = kind
                if kind == "replicated":
                    digest = hashlib.sha256(raw).digest()
                    if (world_size, name) in replicated_hashes:
                        assert replicated_hashes[(world_size, name)] == digest
                    replicated_hashes[(world_size, name)] = digest
                elif kind == "partitioned":
                    assert part["lcm_shards"] == lcm_shards
                    _validate_partition_coverage(name, part, len(raw))
                    by_shard: dict[int, list[bytes]] = defaultdict(list)
                    for piece in part["parts"]:
                        by_shard[piece["shard_index"]].append(_extract_part_bytes(raw, piece))
                    for shard_idx, chunks in by_shard.items():
                        seen_shards[name].add(shard_idx)
                        digest = hashlib.sha256(b"".join(chunks)).digest()
                        atom_hashes[(world_size, name, shard_idx)] = digest
                else:
                    raise AssertionError(f"{name}: unexpected opaque partition for aligned TP1/TP2 geometry")
        # Every partitioned view must cover all LCM shards across the world.
        for name, shards in seen_shards.items():
            assert shards == set(range(lcm_shards)), f"TP={world_size} {name}: covered shards {shards}"
        view_kinds_by_tp[world_size] = kinds

    # TP1 and TP2 declare the exact same view names and partition kinds.
    assert view_kinds_by_tp[1] == view_kinds_by_tp[2]
    assert any(k == "partitioned" for k in view_kinds_by_tp[1].values())
    assert any(k == "replicated" for k in view_kinds_by_tp[1].values())

    # Every replicated tensor and every partitioned LCM atom is SHA-256 bit-identical between TP1 and TP2.
    for name, kind in view_kinds_by_tp[1].items():
        if kind == "replicated":
            assert replicated_hashes[(1, name)] == replicated_hashes[(2, name)], (
                f"replicated tensor diverged between TP1 and TP2: {name}"
            )
        elif kind == "partitioned":
            for shard_idx in range(lcm_shards):
                assert atom_hashes[(1, name, shard_idx)] == atom_hashes[(2, name, shard_idx)], (
                    f"LCM shard {shard_idx} diverged between TP1 and TP2: {name}"
                )


def test_muse_glimmer_lcm_noop_and_opaque_fallbacks():
    """No-op when lcm_shards is disabled/invalid; unaligned tail-padded head falls back to opaque."""
    cfg = _make_configs(vocab=1024 + 64)  # not divisible by 2 * 128 -> tail-padded head
    src = _build_full_source(cfg)
    weights = _build_rank_weights(cfg, src, rank=0, world_size=1, head_kind="bf16")

    # Disabled / invalid lcm_shards leaves tensors unannotated.
    annotate_muse_glimmer_weights(weights, lcm_shards=None)
    assert lookup_partition(weights.embedding) is None
    annotate_muse_glimmer_weights(weights, lcm_shards=1)
    assert lookup_partition(weights.embedding) is None
    tp2_weights = _build_rank_weights(cfg, src, rank=0, world_size=2, head_kind="bf16")
    annotate_muse_glimmer_weights(tp2_weights, lcm_shards=3)
    assert lookup_partition(tp2_weights.embedding) is None

    # With lcm_shards=2, tail-padded head falls back to opaque while aligned weights stay partitioned.
    annotate_muse_glimmer_weights(weights, lcm_shards=2)
    assert lookup_partition(weights.head).to_dict()["kind"] == "opaque"
    assert lookup_partition(weights.embedding).to_dict()["kind"] == "partitioned"
    assert lookup_partition(weights.norm).to_dict()["kind"] == "replicated"


def test_muse_glimmer_lcm_draft_head_and_replicated_nvfp4_conv():
    """Online draft_head and rank-local BF16->NVFP4 draft stay opaque; replicated NVFP4 conv shares."""
    cfg = _make_configs(draft_nvfp4=False)
    src = _build_full_source(cfg)
    weights = _build_rank_weights(cfg, src, rank=0, world_size=1, head_kind="tensor_fp8", sharded_conv=False)

    # Attach an online NVFP4 draft_head, online NVFP4 draft fc, and replicated NVFP4 conv projection.
    vocab, hidden = cfg.vocabulary, cfg.hidden
    draft_head = _pack_nvfp4_cpu(_det_u8(400, (vocab, hidden // 2)), _det_u8(401, (vocab, hidden // 16)), torch.tensor([0.5]))
    d = cfg.draft.text["dflash_config"]
    full_conv_rows = 2 * int(d["conv_kernel_size"]) * (hidden // int(d["conv_group_size"]))
    conv_nvfp4 = _pack_nvfp4_cpu(
        _det_u8(402, (full_conv_rows, hidden // 2)),
        _det_u8(403, (full_conv_rows, hidden // 16)),
        torch.tensor([0.5]),
    )
    online_fc = _pack_nvfp4_cpu(
        _det_u8(404, (hidden, hidden)),
        _det_u8(405, (hidden, hidden * 2 // 16)),
        torch.tensor([0.5]),
    )
    dlayer = weights.draft.layers[0]
    dlayer_nvfp4 = DraftLayerWeights(
        qkv=dlayer.qkv,
        output=dlayer.output,
        mlp=dlayer.mlp,
        query_norm=dlayer.query_norm,
        key_norm=dlayer.key_norm,
        input_norm=dlayer.input_norm,
        post_attention_norm=dlayer.post_attention_norm,
        attention_conv={"base": dlayer.attention_conv["base"], "projection": conv_nvfp4},
        mlp_conv={"base": dlayer.mlp_conv["base"], "projection": conv_nvfp4},
    )
    draft_online = DraftWeights(
        projection=online_fc,
        hidden_norm=weights.draft.hidden_norm,
        norm=weights.draft.norm,
        context_kv=weights.draft.context_kv,
        layers=(dlayer_nvfp4,),
        selector=weights.draft.selector,
    )
    weights_with_draft_head = ModelWeights(
        config=weights.config,
        shard=weights.shard,
        embedding=weights.embedding,
        norm=weights.norm,
        head=weights.head,
        layers=weights.layers,
        allocated_bytes=0,
        draft=draft_online,
        draft_head=draft_head,
        vision=weights.vision,
        steering=weights.steering,
    )
    annotate_muse_glimmer_weights(weights_with_draft_head, lcm_shards=2)
    assert lookup_partition(draft_head.values).to_dict()["kind"] == "opaque"
    assert lookup_partition(online_fc.values).to_dict()["kind"] == "opaque"
    assert lookup_partition(conv_nvfp4.values).to_dict()["kind"] == "replicated"
    assert lookup_partition(conv_nvfp4.scale_mma).to_dict()["kind"] == "replicated"


def test_muse_glimmer_lcm_tensor_fp8_dim1_and_full_k_alignment():
    """Column-sharded TensorFP8 partitions 2D block_scale and fails closed when full_k is unaligned."""
    from hyperflare_recipes.recipes.muse_glimmer.weights import _annotate_linear_dim1

    full_w = _det_u8(400, (256, 512))
    full_bs = torch.arange(1, 1 + 2 * 4, dtype=torch.float32).reshape(2, 4)
    scale = torch.tensor([0.5], dtype=torch.float32)

    tp1 = _pack_tensor_fp8_cpu(full_w, scale, block_scale=full_bs)
    _annotate_linear_dim1(tp1, 2, (0, 1), expected_k=512, full_k=512)
    assert lookup_partition(tp1.input_scale).to_dict()["kind"] == "replicated"
    assert lookup_partition(tp1.packed.values).to_dict()["kind"] == "partitioned"
    assert lookup_partition(tp1.packed.scale_mma).to_dict()["kind"] == "partitioned"
    assert lookup_partition(tp1.packed.block_scale).to_dict()["kind"] == "partitioned"
    assert lookup_partition(tp1.packed.output_scale).to_dict()["kind"] == "replicated"

    tp2_r0 = _pack_tensor_fp8_cpu(full_w[:, :256].contiguous(), scale, block_scale=full_bs[:, :2])
    tp2_r1 = _pack_tensor_fp8_cpu(full_w[:, 256:].contiguous(), scale, block_scale=full_bs[:, 2:])
    _annotate_linear_dim1(tp2_r0, 2, (0,), expected_k=256, full_k=512)
    _annotate_linear_dim1(tp2_r1, 2, (1,), expected_k=256, full_k=512)
    def _atoms(tensor: torch.Tensor) -> dict[int, bytes]:
        raw = _raw_view_bytes(tensor)
        part = lookup_partition(tensor).to_dict()
        by_shard: dict[int, list[bytes]] = defaultdict(list)
        for piece in part["parts"]:
            by_shard[piece["shard_index"]].append(_extract_part_bytes(raw, piece))
        return {idx: b"".join(chunks) for idx, chunks in by_shard.items()}

    for attr in ("values", "scale_mma", "block_scale"):
        assert _atoms(getattr(tp1.packed, attr)) == {
            **_atoms(getattr(tp2_r0.packed, attr)),
            **_atoms(getattr(tp2_r1.packed, attr)),
        }

    # Global K not divisible by lcm_shards * 128 must fail closed to Opaque for MXFP8/TensorFP8.
    unaligned_w = _det_u8(401, (256, 384))
    unaligned_s = torch.full((256, 384 // 32), 127, dtype=torch.uint8)
    unaligned = _pack_mxfp8_cpu(unaligned_w, unaligned_s)
    _annotate_linear_dim1(unaligned, 2, (0, 1), expected_k=384, full_k=384)
    assert lookup_partition(unaligned.weight.values).to_dict()["kind"] == "opaque"
    assert lookup_partition(unaligned.weight.scale_mma).to_dict()["kind"] == "opaque"
