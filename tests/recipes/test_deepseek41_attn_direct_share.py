# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and CUDA contract tests for DeepSeek V4.1 direct-view TP attention weight sharing."""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows, WOProjectionMXFP8Weights
from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import (
    config as ds_config,
    weights as ds_weights,
)
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import (
    declare_weights,
    declared_views,
    weight_payload_declaration,
)
from ignition.preparation.tensor_metadata import (
    merge_ranges,
    subtract_ranges,
    tensor_ranges,
)

from .test_deepseek41_lcm_weights import _extract_part_bytes, _raw_view_bytes

_DECLARED_COMPONENTS = (
    "embedding",
    "norm",
    "head",
    "vision",
    "draft",
    "replicated_attention",
)


def _aligned_empty(
    shape: tuple[int, ...], dtype: torch.dtype, alignment: int = 256
) -> torch.Tensor:
    """Allocate a contiguous CPU tensor whose ``data_ptr()`` is ``alignment``-byte aligned."""
    nbytes = math.prod(shape) * dtype.itemsize
    raw = torch.empty(nbytes + alignment, dtype=torch.uint8)
    rem = raw.data_ptr() % alignment
    offset = 0 if rem == 0 else alignment - rem
    view = raw[offset : offset + nbytes].view(dtype).view(shape)
    assert view.data_ptr() % alignment == 0
    return view


def _cpu_pack_scale_mma(
    scale_rows: torch.Tensor, *, m: int, k: int, num_groups: int
) -> torch.Tensor:
    """CPU equivalent of ``b12x`` ``pack_mxfp8_scales_for_dense_gemm`` with 256B-aligned storage."""
    sf_k = k // 32
    grouped = scale_rows.view(torch.uint8).reshape(num_groups, m, sf_k)
    m_tiles = math.ceil(m / 128)
    k_tiles = math.ceil(sf_k / 4)
    padded = torch.full(
        (num_groups, m_tiles * 128, k_tiles * 4), 127, dtype=torch.uint8
    )
    padded[:, :m, :sf_k] = grouped
    physical_src = padded.view(num_groups, m_tiles, 4, 32, k_tiles, 4).permute(
        0, 1, 4, 3, 2, 5
    )
    physical = _aligned_empty(tuple(physical_src.shape), torch.float8_e8m0fnu)
    physical.view(torch.uint8).copy_(physical_src)
    return physical.permute(3, 4, 1, 5, 2, 0)


def _cpu_pack_linear(
    weight: torch.Tensor,
    scale_rows: torch.Tensor,
    *,
    retain_scale_rows: bool,
) -> MXFP8LinearWeight:
    """CPU equivalent of ``pack_mxfp8_linear_weight`` with 256B-aligned storage."""
    m, k = int(weight.shape[0]), int(weight.shape[1])
    vals = _aligned_empty((m, k), torch.float8_e4m3fn)
    vals.copy_(weight)
    sr_out = None
    if retain_scale_rows:
        sr_out = _aligned_empty((1, m, k // 32), torch.float8_e8m0fnu)
        sr_out.view(torch.uint8).copy_(
            scale_rows.view(torch.uint8).reshape(1, m, k // 32)
        )
    scale_mma = _cpu_pack_scale_mma(scale_rows, m=m, k=k, num_groups=1)
    return MXFP8LinearWeight(
        weight=MXFP8Rows(
            values=vals, scale_rows=sr_out, scale_mma=scale_mma, values_tiled=None
        ),
        in_features=k,
        padded_in_features=k,
        out_features=m,
    )


def _cpu_pack_wo(
    wo_a_w: torch.Tensor,
    wo_a_s: torch.Tensor,
    wo_b_w: torch.Tensor,
    wo_b_s: torch.Tensor,
    *,
    groups: int,
    group_width: int,
    rank: int,
    hidden: int,
    retain_scale_rows: bool,
    sfb_k_replicated: bool = False,
) -> WOProjectionMXFP8Weights:
    """CPU equivalent of ``wo_projection.pack_weights`` with 256B-aligned storage."""
    if groups == 1:
        a_vals = _aligned_empty((rank, group_width), torch.float8_e4m3fn)
        a_vals.copy_(wo_a_w.reshape(rank, group_width))
    else:
        a_storage = _aligned_empty((groups, rank, group_width), torch.float8_e4m3fn)
        a_storage.copy_(wo_a_w.reshape(groups, rank, group_width))
        a_vals = a_storage.permute(1, 2, 0)
    a_sr = None
    if retain_scale_rows:
        a_sr = _aligned_empty((groups, rank, group_width // 32), torch.float8_e8m0fnu)
        a_sr.view(torch.uint8).copy_(
            wo_a_s.view(torch.uint8).reshape(groups, rank, group_width // 32)
        )
    a_mma = _cpu_pack_scale_mma(wo_a_s, m=rank, k=group_width, num_groups=groups)
    a_tiled = None
    if (groups, rank, group_width) == (4, 1024, 4096):
        lnk = a_vals.permute(2, 0, 1)
        src = lnk.reshape(groups, rank // 64, 64, group_width // 128, 128).permute(
            0, 1, 3, 2, 4
        )
        a_tiled = _aligned_empty(tuple(src.shape), torch.float8_e4m3fn)
        a_tiled.copy_(src)
    wo_a = MXFP8Rows(
        values=a_vals, scale_rows=a_sr, scale_mma=a_mma, values_tiled=a_tiled
    )

    b_linear = _cpu_pack_linear(wo_b_w, wo_b_s, retain_scale_rows=retain_scale_rows)
    return WOProjectionMXFP8Weights(
        wo_a=wo_a,
        wo_b=b_linear.weight,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        sfb_k_replicated=sfb_k_replicated,
    )


def _qualified_config(
    *, is_exl3: bool = False, layers: int | None = None
) -> ds_config.ModelConfig:
    num_layers = 40 if layers is None else layers
    base_ratios = list(
        ds_config.QUALIFIED_ENCODER_SCHEDULE["compress_ratios"][:num_layers]
    )
    text = {
        **ds_config.TEXT_GEOMETRY,
        **ds_config.QUALIFIED_ENCODER_SCHEDULE,
        "num_hidden_layers": num_layers,
        "compress_ratios": base_ratios + [0, 0, 0],
        "engram_layer_ids": [],
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 0,
        "dspark_target_layer_ids": [20],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    quant = (
        {"quant_method": "exl3"}
        if is_exl3
        else {"quant_method": "fp8", "weight_block_size": [32, 32]}
    )
    return ds_config.ModelConfig(text, quant)


def _make_attention_checkpoint(seed: int = 2026) -> dict[str, torch.Tensor]:
    """Build deterministic real-DS41-geometry FP8/UE8M0 attention tensors with distinct group values."""
    gen = torch.Generator().manual_seed(seed)

    def _pair(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.randint(0, 256, (rows, cols), dtype=torch.uint8, generator=gen).view(
            torch.float8_e4m3fn
        )
        s = torch.randint(
            112, 136, (rows, cols // 32), dtype=torch.uint8, generator=gen
        ).view(torch.float8_e8m0fnu)
        return w, s

    qb_w, qb_s = _pair(64 * 512, 1280)
    wo_a_w, wo_a_s = _pair(8 * 1024, 4096)
    wo_b_w, wo_b_s = _pair(5120, 8 * 1024)
    return {
        "qb_w": qb_w,
        "qb_s": qb_s,
        "wo_a_w": wo_a_w,
        "wo_a_s": wo_a_s,
        "wo_b_w": wo_b_w,
        "wo_b_s": wo_b_s,
        "sink": torch.arange(64, dtype=torch.float32) * 0.25 + 1.0,
    }


def _slice_padded_rows(
    tensor: torch.Tensor, r0: int, r1: int, *, fill_u8: int
) -> torch.Tensor:
    out = torch.full((r1 - r0, *tensor.shape[1:]), fill_u8, dtype=torch.uint8)
    valid = max(0, min(r1, int(tensor.shape[0])) - r0)
    if valid:
        out[:valid].copy_(tensor.view(torch.uint8)[r0 : r0 + valid])
    return out.view(tensor.dtype)


def _slice_padded_cols(
    tensor: torch.Tensor, c0: int, c1: int, *, fill_u8: int
) -> torch.Tensor:
    out = torch.full((int(tensor.shape[0]), c1 - c0), fill_u8, dtype=torch.uint8)
    valid = max(0, min(c1, int(tensor.shape[1])) - c0)
    if valid:
        out[:, :valid].copy_(tensor.view(torch.uint8)[:, c0 : c0 + valid])
    return out.view(tensor.dtype)


class _BaseStubDeepSeekLoader(ds_weights.DeepSeekWeightLoader):
    """Shared loader attribute setup and non-attention stubs for CPU and CUDA contract tests."""

    def __init__(
        self,
        cfg: ds_config.ModelConfig,
        shard: TensorParallelShard,
        device: torch.device,
        ckpt: dict[str, torch.Tensor],
        *,
        retain_linear_scale_rows: bool = False,
        contiguous_layers: frozenset[int] = frozenset(),
    ):
        self.config = cfg
        self.shard = shard
        self.device = device
        self.trellismx_source = None
        self.tiered_packer = None
        self.share_expert_slabs = False
        self.lcm_shards = None
        self._expert_scale_scratch = {}
        self._exl3_cache = SimpleNamespace(clear=lambda: None)
        self._replicated_attention = {}
        self._contiguous_attn_layers = contiguous_layers
        self.retain_linear_scale_rows = retain_linear_scale_rows
        self._ckpt = ckpt

    def load_linear(self, prefix, *, rows=None, columns=None):
        return None

    def load_experts(
        self, prefixes, interval, *, scale_compression=..., layer=None, draft=False
    ):
        if getattr(self.config, "is_exl3", False):
            return SimpleNamespace(
                representation=SimpleNamespace(value=SimpleNamespace(trellis=object()))
            )
        return None


class _CpuDeepSeekLoader(_BaseStubDeepSeekLoader):
    """Real ``DeepSeekWeightLoader`` subclass executing exact MXFP8 packing on CPU."""

    def __init__(
        self,
        cfg: ds_config.ModelConfig,
        shard: TensorParallelShard,
        ckpt: dict[str, torch.Tensor],
        *,
        retain_linear_scale_rows: bool = False,
        sfb_k_replicated: bool = False,
        contiguous_layers: frozenset[int] = frozenset(),
    ):
        super().__init__(
            cfg,
            shard,
            torch.device("cpu"),
            ckpt,
            retain_linear_scale_rows=retain_linear_scale_rows,
            contiguous_layers=contiguous_layers,
        )
        self._sfb_k_replicated = sfb_k_replicated
        self.calls: list[tuple[str, str]] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def load_tensors(self, names):
        return tuple(self.load_tensor(name) for name in names)

    def load_tensor(self, name: str, *, dtype=None, extent=None, temporary=False):
        if name == "embed.weight":
            return torch.ones((16, 64), dtype=torch.bfloat16)
        if name == "norm.weight":
            return torch.ones((64,), dtype=torch.bfloat16)
        return torch.ones(
            (16,), dtype=torch.float32 if dtype is torch.float32 else torch.bfloat16
        )

    def load_padded_tensor(self, name: str, *, rows: tuple[int, int], temporary=False):
        r0, r1 = rows
        if name.endswith(".attn_sink"):
            out = torch.zeros((r1 - r0,), dtype=torch.float32)
            src = self._ckpt["sink"]
            valid = max(0, min(r1, int(src.shape[0])) - r0)
            if valid:
                out[:valid].copy_(src[r0 : r0 + valid])
            return out
        return torch.ones((max(1, (r1 - r0) // 1024), 64), dtype=torch.bfloat16)

    def load_linear(self, prefix, *, rows=None, columns=None):
        self.calls.append(("load_linear", prefix))
        return _cpu_pack_linear(
            torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
            torch.full((128, 4), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            retain_scale_rows=self.retain_linear_scale_rows,
        )

    def load_linear_group(
        self,
        prefixes,
        *,
        row_ranges=None,
        column_range=None,
        pad=False,
        temporary=False,
        k_alignment=128,
        contiguous_pair: bool = False,
    ):
        prefixes = tuple(prefixes)
        self.calls.append(("load_linear_group", ",".join(prefixes)))
        if len(prefixes) == 1 and prefixes[0].endswith(".wq_b"):
            r0, r1 = row_ranges[0]
            w = _slice_padded_rows(self._ckpt["qb_w"], r0, r1, fill_u8=0)
            s = _slice_padded_rows(self._ckpt["qb_s"], r0, r1, fill_u8=127)
            return _cpu_pack_linear(
                w, s, retain_scale_rows=self.retain_linear_scale_rows
            )
        return _cpu_pack_linear(
            torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
            torch.full((128, 4), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            retain_scale_rows=self.retain_linear_scale_rows,
        )

    def load_attention_output(
        self,
        prefix,
        groups,
        *,
        pad=False,
        retain_scale_rows: bool = True,
        contiguous_pair: bool = False,
    ):
        self.calls.append(
            ("load_attention_output", f"{prefix}:{groups[0]}-{groups[1]}")
        )
        g0, g1 = groups
        num_groups = (g1 - g0) // 1024
        wo_a_w = _slice_padded_rows(self._ckpt["wo_a_w"], g0, g1, fill_u8=0)
        wo_a_s = _slice_padded_rows(self._ckpt["wo_a_s"], g0, g1, fill_u8=127)
        wo_b_w = _slice_padded_cols(self._ckpt["wo_b_w"], g0, g1, fill_u8=0)
        wo_b_s = _slice_padded_cols(
            self._ckpt["wo_b_s"], g0 // 32, g1 // 32, fill_u8=127
        )
        return _cpu_pack_wo(
            wo_a_w,
            wo_a_s,
            wo_b_w,
            wo_b_s,
            groups=num_groups,
            group_width=4096,
            rank=1024,
            hidden=5120,
            retain_scale_rows=retain_scale_rows,
            sfb_k_replicated=self._sfb_k_replicated,
        )

    def load_attention_wo_b(
        self, prefix, groups, *, pad=False, retain_scale_rows: bool = False
    ):
        self.calls.append(("load_attention_wo_b", f"{prefix}:{groups[0]}-{groups[1]}"))
        g0, g1 = groups
        wo_b_w = _slice_padded_cols(self._ckpt["wo_b_w"], g0, g1, fill_u8=0)
        wo_b_s = _slice_padded_cols(
            self._ckpt["wo_b_s"], g0 // 32, g1 // 32, fill_u8=127
        )
        return _cpu_pack_linear(
            wo_b_w, wo_b_s, retain_scale_rows=retain_scale_rows
        ).weight


def _assert_mxfp8_rows_identical(
    actual: MXFP8Rows, expected: MXFP8Rows, *, label: str
) -> None:
    for field in ("values", "scale_mma", "scale_rows", "values_tiled"):
        act_t = getattr(actual, field)
        exp_t = getattr(expected, field)
        if exp_t is None:
            assert act_t is None, f"{label}.{field} expected None"
            continue
        assert act_t is not None, f"{label}.{field} unexpectedly None"
        assert act_t.shape == exp_t.shape, f"{label}.{field} shape mismatch"
        assert act_t.stride() == exp_t.stride(), f"{label}.{field} stride mismatch"
        assert act_t.dtype == exp_t.dtype, f"{label}.{field} dtype mismatch"
        assert torch.equal(act_t.view(torch.uint8), exp_t.view(torch.uint8)), (
            f"{label}.{field} bytes mismatch"
        )


def _build_model_via_cpu_loader(
    monkeypatch: pytest.MonkeyPatch,
    cfg: ds_config.ModelConfig,
    ckpt: dict[str, torch.Tensor],
    *,
    world: int,
    rank: int,
    lcm_shards: int | None,
    retain_scale_rows: bool = False,
) -> ds_weights.ModelWeights:
    class _FactoryLoader(_CpuDeepSeekLoader):
        def __init__(self, manifest, device, *, shard, **kwargs):
            super().__init__(
                cfg, shard, ckpt, retain_linear_scale_rows=retain_scale_rows
            )

    monkeypatch.setattr(ds_weights, "_retain_wo_scale_rows", lambda: retain_scale_rows)
    monkeypatch.setattr(
        ds_weights.ModelConfig, "load", classmethod(lambda cls, _p: cfg)
    )
    monkeypatch.setattr(ds_weights, "DeepSeekWeightLoader", _FactoryLoader)
    monkeypatch.setattr(ds_weights, "allocated_tensor_bytes", lambda _dev: 0)
    return ds_weights.ModelWeights.load(
        SimpleNamespace(metadata_path=Path("/tmp/fake")),
        "cpu",
        shard=TensorParallelShard(rank, world),
        dspark=False,
        row_shard_attention=True,
        lcm_shards=lcm_shards,
    )


def _declared_payload(
    model: ds_weights.ModelWeights,
) -> tuple[dict, dict[str, torch.Tensor]]:
    decl = declare_weights(model, components=_DECLARED_COMPONENTS)
    payload = weight_payload_declaration(decl)
    tensors = {name: t for name, _owner, t, _grp, _st in declared_views(decl)}
    return payload, tensors


def _layer0_attention_view_names(
    retain_scale_rows: bool,
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    attrs = ("values", "scale_mma", *(("scale_rows",) if retain_scale_rows else ()))
    shared_pairs = [
        (
            f"weights.layers[0].attention['q_b'].weight.{a}",
            f"weights.replicated_attention[0]['q_b_full'].weight.{a}",
        )
        for a in attrs
    ] + [
        (
            f"weights.layers[0].attention['output'].wo_a.{a}",
            f"weights.replicated_attention[0]['output_full'].wo_a.{a}",
        )
        for a in attrs
    ]
    expected_kinds = {
        **{layer_name: "partitioned" for layer_name, _ in shared_pairs},
        **{rep_name: "opaque" for _, rep_name in shared_pairs},
        **{
            f"weights.layers[0].attention['output'].wo_b.{a}": "partitioned"
            for a in attrs
        },
        **{
            f"weights.replicated_attention[0]['output_full'].wo_b.{a}": "replicated"
            for a in attrs
        },
        "weights.replicated_attention[0]['sink_full']": "replicated",
    }
    return shared_pairs, expected_kinds


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("retain_scale_rows", [False, True])
def test_direct_view_share_tp2_tp4_tp8_exact_parity_alignment_and_storage(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    retain_scale_rows: bool,
) -> None:
    """Verify bit-exact parity, canonical strides, 256B alignment, and storage sharing (CPU geometry)."""
    monkeypatch.setattr(ds_weights, "_retain_wo_scale_rows", lambda: retain_scale_rows)
    cfg = _qualified_config()
    ckpt = _make_attention_checkpoint(seed=100 + world_size)

    rank_attns = []
    rank_reps = []
    for rank in range(world_size):
        shard = TensorParallelShard(rank, world_size)
        shared_loader = _CpuDeepSeekLoader(
            cfg, shard, ckpt, retain_linear_scale_rows=retain_scale_rows
        )
        sep_loader = _CpuDeepSeekLoader(
            cfg, shard, ckpt, retain_linear_scale_rows=retain_scale_rows
        )

        rep = shared_loader.load_replicated_attention(0)
        shared_loader.calls.clear()
        shared_layer = shared_loader.load_layer(0)
        sep_layer = sep_loader.load_layer(0)

        assert ("load_linear_group", "layers.0.attn.wq_b") not in shared_loader.calls
        assert not any(
            kind == "load_attention_output" for kind, _ in shared_loader.calls
        )
        assert any(kind == "load_attention_wo_b" for kind, _ in shared_loader.calls)

        attn_sh = shared_layer.attention
        attn_sep = sep_layer.attention

        assert attn_sh["q_b"].out_features == attn_sep["q_b"].out_features
        assert attn_sh["q_b"].in_features == attn_sep["q_b"].in_features
        assert attn_sh["q_b"].padded_in_features == attn_sep["q_b"].padded_in_features
        _assert_mxfp8_rows_identical(
            attn_sh["q_b"].weight, attn_sep["q_b"].weight, label="q_b"
        )

        assert attn_sh["output"].groups == attn_sep["output"].groups == 8 // world_size
        assert attn_sh["output"].sfb_k_replicated is attn_sep["output"].sfb_k_replicated
        _assert_mxfp8_rows_identical(
            attn_sh["output"].wo_a, attn_sep["output"].wo_a, label="wo_a"
        )
        _assert_mxfp8_rows_identical(
            attn_sh["output"].wo_b, attn_sep["output"].wo_b, label="wo_b"
        )
        assert torch.equal(attn_sh["sink"], attn_sep["sink"])

        # Canonical stride on size-1 axis of q_b.scale_mma (matches b12x dense_scale_storage validator).
        m_tiles = attn_sh["q_b"].out_features // 128
        k_tiles = 1280 // 128
        assert attn_sh["q_b"].weight.scale_mma.stride() == (
            16,
            4,
            k_tiles * 512,
            1,
            512,
            m_tiles * k_tiles * 512,
        )
        if world_size == 8:
            assert attn_sh["output"].wo_a.values.shape == (1024, 4096)
            assert attn_sh["output"].wo_a.values.stride() == (4096, 1)
            assert attn_sh["output"].wo_a.scale_mma.stride() == (
                16,
                4,
                32 * 512,
                1,
                512,
                8 * 32 * 512,
            )

        shared_pairs = [
            (attn_sh["q_b"].weight.values, rep["q_b_full"].weight.values),
            (attn_sh["q_b"].weight.scale_mma, rep["q_b_full"].weight.scale_mma),
            (attn_sh["output"].wo_a.values, rep["output_full"].wo_a.values),
            (attn_sh["output"].wo_a.scale_mma, rep["output_full"].wo_a.scale_mma),
        ]
        if retain_scale_rows:
            shared_pairs.extend(
                (
                    (
                        attn_sh["q_b"].weight.scale_rows,
                        rep["q_b_full"].weight.scale_rows,
                    ),
                    (
                        attn_sh["output"].wo_a.scale_rows,
                        rep["output_full"].wo_a.scale_rows,
                    ),
                )
            )
        for decode_t, full_t in shared_pairs:
            assert decode_t.storage_offset() == 0
            assert decode_t.data_ptr() % 256 == 0
            assert ds_weights._shares_storage(decode_t, full_t)
            full_base = full_t.untyped_storage().data_ptr()
            full_end = full_base + full_t.untyped_storage().nbytes()
            assert full_base <= decode_t.data_ptr() < full_end

        assert not ds_weights._shares_storage(
            attn_sh["output"].wo_b.values, rep["output_full"].wo_b.values
        )
        assert not ds_weights._shares_storage(
            attn_sh["output"].wo_b.scale_mma, rep["output_full"].wo_b.scale_mma
        )
        rank_attns.append(attn_sh)
        rank_reps.append(rep)

    # Multi-rank AOT Inductor artifact sharing requires identical StorageBackend signatures
    # (including storage_offset == 0 and alias structure) across rank 0 and rank >= 1.
    from ignition.preparation.aot import _signature as aot_signature

    def _aot_tensors(rep_map: dict, attn_map: dict) -> tuple[torch.Tensor, ...]:
        rep_items: list[torch.Tensor] = [
            rep_map["q_b_full"].weight.values,
            rep_map["q_b_full"].weight.scale_mma,
            rep_map["output_full"].wo_a.values,
            rep_map["output_full"].wo_a.scale_mma,
        ]
        decode_items: list[torch.Tensor] = [
            attn_map["q_b"].weight.values,
            attn_map["q_b"].weight.scale_mma,
            attn_map["output"].wo_a.values,
            attn_map["output"].wo_a.scale_mma,
        ]
        if retain_scale_rows:
            rep_items.extend(
                (
                    rep_map["q_b_full"].weight.scale_rows,
                    rep_map["output_full"].wo_a.scale_rows,
                )
            )
            decode_items.extend(
                (
                    attn_map["q_b"].weight.scale_rows,
                    attn_map["output"].wo_a.scale_rows,
                )
            )
        return tuple(rep_items + decode_items)

    sig_r0 = aot_signature(_aot_tensors(rank_reps[0], rank_attns[0]))
    n_rep = len(sig_r0) // 2
    for rank in range(1, world_size):
        sig_r = aot_signature(_aot_tensors(rank_reps[rank], rank_attns[rank]))
        # Decode views (second half) must match identically, including storage_offset == 0.
        assert sig_r[n_rep:] == sig_r0[n_rep:]
        # Full (replicated + decode) alias table must stay identical across ranks.
        assert tuple(entry[5] for entry in sig_r) == tuple(entry[5] for entry in sig_r0)

    # Negative check: rank 0 and rank 1 must own distinct weight slices.
    for get_tensor in (
        lambda a: a["q_b"].weight.values,
        lambda a: a["q_b"].weight.scale_mma,
        lambda a: a["output"].wo_a.values,
        lambda a: a["output"].wo_a.scale_mma,
        lambda a: a["output"].wo_b.values,
    ):
        assert not torch.equal(
            get_tensor(rank_attns[0]).view(torch.uint8),
            get_tensor(rank_attns[1]).view(torch.uint8),
        )


def test_direct_view_share_values_tiled_and_sfb_k_replicated_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ds_weights, "_retain_wo_scale_rows", lambda: False)
    cfg = _qualified_config()
    ckpt = _make_attention_checkpoint(seed=303)

    # TP2 (4, 1024, 4096) packs values_tiled and preserves sfb_k_replicated provenance.
    for sfb_k_replicated in (False, True):
        shard = TensorParallelShard(1, 2)
        loader = _CpuDeepSeekLoader(cfg, shard, ckpt, sfb_k_replicated=sfb_k_replicated)
        sep_loader = _CpuDeepSeekLoader(
            cfg, shard, ckpt, sfb_k_replicated=sfb_k_replicated
        )
        loader.load_replicated_attention(0)

        shared_layer = loader.load_layer(0)
        sep_layer = sep_loader.load_layer(0)

        vt = shared_layer.attention["output"].wo_a.values_tiled
        assert vt is not None
        assert tuple(vt.shape) == (4, 16, 32, 64, 128)
        assert vt.is_contiguous()
        assert not ds_weights._shares_storage(
            vt, shared_layer.attention["output"].wo_a.values
        )
        assert torch.equal(
            vt.view(torch.uint8),
            sep_layer.attention["output"].wo_a.values_tiled.view(torch.uint8),
        )
        assert shared_layer.attention["output"].sfb_k_replicated is sfb_k_replicated

    # TP4 (2, 1024, 4096) keeps values_tiled as None.
    tp4_loader = _CpuDeepSeekLoader(cfg, TensorParallelShard(0, 4), ckpt)
    tp4_loader.load_replicated_attention(0)
    assert tp4_loader.load_layer(0).attention["output"].wo_a.values_tiled is None


def test_direct_view_share_fallbacks_tp3_exl3_zero_rep_non_encoder_draft_contiguous_and_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ds_weights, "_retain_wo_scale_rows", lambda: False)
    ckpt = _make_attention_checkpoint(seed=404)
    cfg = _qualified_config()

    def _assert_fallback(
        loader: _CpuDeepSeekLoader,
        rep: dict,
        *,
        layer_idx: int = 0,
        draft: bool = False,
        expected_qb_prefix: str | None = None,
    ):
        loader.calls.clear()
        loaded = loader.load_layer(layer_idx, draft=draft)
        assert not any(kind == "load_attention_wo_b" for kind, _ in loader.calls)
        assert any(kind == "load_attention_output" for kind, _ in loader.calls)
        if expected_qb_prefix is not None:
            assert ("load_linear_group", expected_qb_prefix) in loader.calls
        assert not ds_weights._shares_storage(
            loaded.attention["q_b"].weight.values, rep["q_b_full"].weight.values
        )
        assert not ds_weights._shares_storage(
            loaded.attention["output"].wo_a.values, rep["output_full"].wo_a.values
        )
        return loaded

    # Non-positive o_groups / heads_dim must return 0 without ZeroDivisionError.
    assert (
        ds_config.direct_view_attention_shared_layer_bytes(
            2, {**ds_config.TEXT_GEOMETRY, "o_groups": 0}
        )
        == 0
    )
    assert (
        ds_config.direct_view_attention_shared_layer_bytes(
            2, {**ds_config.TEXT_GEOMETRY, "head_dim": 0}
        )
        == 0
    )

    # 1. Padded TP3 (3, 3, 2 -> rank 2 spans groups 6..9): all 3 ranks fall back safely.
    for rank in range(3):
        shard = TensorParallelShard(rank, 3)
        loader = _CpuDeepSeekLoader(cfg, shard, ckpt)
        sep_loader = _CpuDeepSeekLoader(cfg, shard, ckpt)
        rep = loader.load_replicated_attention(0)
        layer = _assert_fallback(loader, rep, expected_qb_prefix="layers.0.attn.wq_b")
        sep = sep_loader.load_layer(0)
        _assert_mxfp8_rows_identical(
            layer.attention["q_b"].weight,
            sep.attention["q_b"].weight,
            label=f"tp3_r{rank}_qb",
        )
        _assert_mxfp8_rows_identical(
            layer.attention["output"].wo_a,
            sep.attention["output"].wo_a,
            label=f"tp3_r{rank}_woa",
        )
        _assert_mxfp8_rows_identical(
            layer.attention["output"].wo_b,
            sep.attention["output"].wo_b,
            label=f"tp3_r{rank}_wob",
        )

    # 2. Non-encoder layer (i >= 20) and draft layer (draft=True) stay untouched.
    tp2_loader = _CpuDeepSeekLoader(cfg, TensorParallelShard(0, 2), ckpt)
    rep0 = tp2_loader.load_replicated_attention(0)
    _assert_fallback(
        tp2_loader, rep0, layer_idx=20, expected_qb_prefix="layers.20.attn.wq_b"
    )
    _assert_fallback(
        tp2_loader, rep0, layer_idx=0, draft=True, expected_qb_prefix="mtp.0.attn.wq_b"
    )

    # 3. EXL3 and contiguous_pair (_contiguous_attn_layers) fall back safely.
    exl3_loader = _CpuDeepSeekLoader(
        _qualified_config(is_exl3=True), TensorParallelShard(0, 2), ckpt
    )
    _assert_fallback(exl3_loader, exl3_loader.load_replicated_attention(0))

    contig_loader = _CpuDeepSeekLoader(
        cfg, TensorParallelShard(0, 2), ckpt, contiguous_layers=frozenset({0})
    )
    _assert_fallback(contig_loader, contig_loader.load_replicated_attention(0))

    # 4. Non-contiguous and misaligned (_is_aligned_view == False) layouts fall back cleanly.
    bad_loader = _CpuDeepSeekLoader(cfg, TensorParallelShard(1, 2), ckpt)
    rep_base = bad_loader.load_replicated_attention(0)

    qb_vals = rep_base["q_b_full"].weight.values
    non_contig_qb = torch.empty(
        (qb_vals.shape[0] * 2, qb_vals.shape[1]), dtype=qb_vals.dtype
    )[::2]
    assert not non_contig_qb.is_contiguous()
    rep_nc_qb = {
        **rep_base,
        "q_b_full": replace(
            rep_base["q_b_full"],
            weight=replace(rep_base["q_b_full"].weight, values=non_contig_qb),
        ),
    }
    bad_loader._replicated_attention[0] = rep_nc_qb
    _assert_fallback(bad_loader, rep_nc_qb, expected_qb_prefix="layers.0.attn.wq_b")

    woa_phys = rep_base["output_full"].wo_a.values.permute(2, 0, 1)
    non_contig_woa = torch.empty(
        (woa_phys.shape[0] * 2, woa_phys.shape[1], woa_phys.shape[2]),
        dtype=woa_phys.dtype,
    )[::2].permute(1, 2, 0)
    assert not non_contig_woa.permute(2, 0, 1).is_contiguous()
    rep_nc_woa = {
        **rep_base,
        "output_full": replace(
            rep_base["output_full"],
            wo_a=replace(rep_base["output_full"].wo_a, values=non_contig_woa),
        ),
    }
    bad_loader._replicated_attention[0] = rep_nc_woa
    _assert_fallback(bad_loader, rep_nc_woa)

    bad_loader._replicated_attention[0] = rep_base
    orig_is_aligned = ds_weights._is_aligned_view
    monkeypatch.setattr(ds_weights, "_is_aligned_view", lambda *_a, **_kw: False)
    try:
        _assert_fallback(bad_loader, rep_base, expected_qb_prefix="layers.0.attn.wq_b")
    finally:
        monkeypatch.setattr(ds_weights, "_is_aligned_view", orig_is_aligned)

    raw = _aligned_empty((1024,), torch.uint8)
    assert ds_weights._is_aligned_view(raw[256:512], raw) is True
    assert ds_weights._is_aligned_view(raw[128:384], raw) is False
    rebased_lo = ds_weights._rebase_zero_offset_view(raw[0:256])
    rebased_hi = ds_weights._rebase_zero_offset_view(raw[256:512])
    assert rebased_hi.storage_offset() == 0
    assert ds_weights._shares_storage(rebased_hi, raw) is True
    assert ds_weights._shares_storage(rebased_lo, rebased_hi) is False
    assert (
        ds_weights._shares_storage(
            torch.empty((0,), dtype=torch.uint8), torch.empty((0,), dtype=torch.uint8)
        )
        is False
    )

    # 5. zero_rep_attention=True loads sinks only and never caches or shares replicated weights.
    sink_calls: list[int] = []

    class _ZeroRepLoader(_CpuDeepSeekLoader):
        def __init__(self, manifest, device, *, shard, **kwargs):
            super().__init__(cfg, shard, ckpt)

        def load_replicated_attention_sinks(self, layer):
            sink_calls.append(layer)
            return {"sink_full": self._ckpt["sink"].clone()}

    small_cfg = _qualified_config(layers=22)
    monkeypatch.setattr(
        ds_weights.ModelConfig, "load", classmethod(lambda cls, _p: small_cfg)
    )
    monkeypatch.setattr(ds_weights, "DeepSeekWeightLoader", _ZeroRepLoader)
    monkeypatch.setattr(ds_weights, "allocated_tensor_bytes", lambda _dev: 0)
    zra_policy = SimpleNamespace(
        memory=SimpleNamespace(
            embed_host=False,
            vision_host=False,
            markov_embed_host=False,
            zero_rep_attention=True,
            rep_wob=False,
            engram_projection_gather=False,
        ),
        prefill=SimpleNamespace(weight_prepack=False),
    )
    model_zra = ds_weights.ModelWeights.load(
        SimpleNamespace(metadata_path=Path("/tmp/fake")),
        "cpu",
        shard=TensorParallelShard(0, 2),
        dspark=False,
        row_shard_attention=True,
        policy=zra_policy,
    )
    assert tuple(sink_calls) == tuple(range(20))
    assert set(model_zra.replicated_attention[0]) == {"sink_full"}
    tp2_loader.close()
    assert tp2_loader._replicated_attention == {}


@pytest.mark.parametrize("retain_scale_rows", [False, True])
def test_direct_view_share_lcm_annotations_declare_weights_and_span_dedup(
    monkeypatch: pytest.MonkeyPatch,
    retain_scale_rows: bool,
) -> None:
    ckpt = _make_attention_checkpoint(seed=505)
    cfg = _qualified_config(layers=21)
    shared_view_pairs, expected_kinds = _layer0_attention_view_names(retain_scale_rows)

    def _collect_layer0_atoms(world: int):
        shard_bytes: dict[tuple[str, int], bytes] = {}
        kinds_by_rank: list[dict[str, str]] = []
        for rank in range(world):
            model = _build_model_via_cpu_loader(
                monkeypatch,
                cfg,
                ckpt,
                world=world,
                rank=rank,
                lcm_shards=4,
                retain_scale_rows=retain_scale_rows,
            )
            assert (
                0 in model.replicated_attention and 20 not in model.replicated_attention
            )
            assert ds_weights._shares_storage(
                model.layers[0].attention["q_b"].weight.values,
                model.replicated_attention[0]["q_b_full"].weight.values,
            )
            payload, tensors = _declared_payload(model)
            rank_kinds = {}
            for view in payload["views"]:
                name = view["name"]
                if not (
                    "layers[0].attention" in name or "replicated_attention[0]" in name
                ):
                    continue
                spec = view["partition"]
                rank_kinds[name] = spec["kind"]
                if spec["kind"] == "partitioned":
                    raw = _raw_view_bytes(tensors[name])
                    for part in spec["parts"]:
                        key = (name, part["shard_index"])
                        assert key not in shard_bytes
                        shard_bytes[key] = _extract_part_bytes(raw, part)
            kinds_by_rank.append(rank_kinds)

            # Real lexicographic first-claim span ownership over weight_payload_declaration.
            claimed: list[tuple[int, int]] = []
            claimed_by_view: dict[str, list[tuple[int, int]]] = {}
            for view in sorted(payload["views"], key=lambda v: v["name"]):
                unclaimed = subtract_ranges(
                    tensor_ranges(tensors[view["name"]]), claimed
                )
                claimed_by_view[view["name"]] = unclaimed
                claimed = merge_ranges([*claimed, *unclaimed])

            for layer_name, rep_name in shared_view_pairs:
                full_t = tensors[rep_name]
                full_spans = tensor_ranges(full_t)
                layer_claimed = claimed_by_view[layer_name]
                rep_claimed = claimed_by_view[rep_name]
                full_nbytes = full_t.numel() * full_t.element_size()
                assert sum(hi - lo for lo, hi in layer_claimed) == full_nbytes // world
                assert (
                    sum(hi - lo for lo, hi in rep_claimed)
                    == full_nbytes - full_nbytes // world
                )
                assert merge_ranges([*layer_claimed, *rep_claimed]) == full_spans
                assert subtract_ranges(layer_claimed, rep_claimed) == layer_claimed
                assert len(rep_claimed) == (1 if rank in (0, world - 1) else 2)
        return shard_bytes, kinds_by_rank

    sh_tp2, kinds_tp2 = _collect_layer0_atoms(2)
    sh_tp4, kinds_tp4 = _collect_layer0_atoms(4)

    for kinds in (*kinds_tp2, *kinds_tp4):
        for view_name, expected_kind in expected_kinds.items():
            assert kinds[view_name] == expected_kind, f"{view_name}: {kinds[view_name]}"
    assert (
        kinds_tp2[0]["weights.layers[0].attention['output'].wo_a.values_tiled"]
        == "opaque"
    )

    partitioned_views = [
        name for name, kind in expected_kinds.items() if kind == "partitioned"
    ]
    common = {name for name, _ in sh_tp2} & {name for name, _ in sh_tp4}
    for name in partitioned_views:
        assert name in common
        for s in range(4):
            assert sh_tp2[(name, s)] == sh_tp4[(name, s)], (
                f"LCM shard {s} mismatch for {name}"
            )


@pytest.mark.parametrize("lcm_shards,worlds", [(6, (2, 3)), (12, (3, 4))])
@pytest.mark.parametrize("retain_scale_rows", [False, True])
def test_direct_view_share_lcm_cross_deployment_opaque_schema(
    monkeypatch: pytest.MonkeyPatch,
    lcm_shards: int,
    worlds: tuple[int, ...],
    retain_scale_rows: bool,
) -> None:
    """Unified multi-TP LCM exports combining unpadded (TP2/TP4) and padded (TP3) worlds emit identical opaque schemas."""
    ckpt = _make_attention_checkpoint(seed=606 + lcm_shards)
    cfg = _qualified_config(layers=21)
    shared_pairs, expected_kinds = _layer0_attention_view_names(retain_scale_rows)
    shared_parent_views = [rep_name for _, rep_name in shared_pairs]
    replicated_views = [
        name for name, kind in expected_kinds.items() if kind == "replicated"
    ]

    schemas_by_view: dict[str, set[str]] = {
        name: set() for name in (*shared_parent_views, *replicated_views)
    }
    for world in worlds:
        for rank in range(world):
            model = _build_model_via_cpu_loader(
                monkeypatch,
                cfg,
                ckpt,
                world=world,
                rank=rank,
                lcm_shards=lcm_shards,
                retain_scale_rows=retain_scale_rows,
            )
            payload, _ = _declared_payload(model)
            view_map = {
                v["name"]: v["partition"]["kind"]
                for v in payload["views"]
                if v["name"] in schemas_by_view
            }
            for name in shared_parent_views:
                assert view_map[name] == "opaque", (
                    f"lcm={lcm_shards} TP={world} r={rank} {name} got {view_map[name]}"
                )
                schemas_by_view[name].add(view_map[name])
            for name in replicated_views:
                assert view_map[name] == "replicated", (
                    f"lcm={lcm_shards} TP={world} r={rank} {name} got {view_map[name]}"
                )
                schemas_by_view[name].add(view_map[name])

    assert all(len(kinds) == 1 for kinds in schemas_by_view.values())

    # Controls: TP3-only (lcm_shards=3, no sharing sibling) and EXL3 (lcm_shards=6) keep parents replicated.
    if lcm_shards == 6 and not retain_scale_rows:
        for ctrl_cfg, ctrl_world, ctrl_lcm in (
            (cfg, 3, 3),
            (_qualified_config(is_exl3=True, layers=21), 2, 6),
        ):
            ctrl_model = _build_model_via_cpu_loader(
                monkeypatch,
                ctrl_cfg,
                ckpt,
                world=ctrl_world,
                rank=0,
                lcm_shards=ctrl_lcm,
                retain_scale_rows=False,
            )
            ctrl_payload, _ = _declared_payload(ctrl_model)
            ctrl_map = {
                v["name"]: v["partition"]["kind"] for v in ctrl_payload["views"]
            }
            for name in shared_parent_views:
                assert ctrl_map[name] == "replicated"


class _CudaCoreStorageLoader(_BaseStubDeepSeekLoader):
    """Real ``DeepSeekWeightLoader`` executing unmocked ``BlockFP8WeightLoader`` packing inside ``CoreStorage``."""

    def __init__(
        self,
        cfg: ds_config.ModelConfig,
        shard: TensorParallelShard,
        device: torch.device,
        ckpt: dict[str, torch.Tensor],
    ):
        super().__init__(cfg, shard, device, ckpt, retain_linear_scale_rows=False)
        self._session = SimpleNamespace(flush=lambda: None)

    def _dense_blocks(
        self,
        prefix,
        *,
        rows=None,
        columns=None,
        pad=False,
        temporary=True,
        k_alignment=128,
    ):
        if prefix.endswith(".wq_b"):
            src_w, src_s = self._ckpt["qb_w"], self._ckpt["qb_s"]
        elif prefix.endswith(".wo_a"):
            src_w, src_s = self._ckpt["wo_a_w"], self._ckpt["wo_a_s"]
        elif prefix.endswith(".wo_b"):
            src_w, src_s = self._ckpt["wo_b_w"], self._ckpt["wo_b_s"]
        else:
            raise AssertionError(f"unexpected dense_blocks prefix: {prefix}")
        n, k = int(src_w.shape[0]), int(src_w.shape[1])
        r0, r1 = (0, n) if rows is None else rows
        c0, c1 = (0, k) if columns is None else columns
        allocate = (
            torch.empty if temporary or (c1 - c0) % k_alignment else persistent_empty
        )
        vals = allocate(
            (r1 - r0, c1 - c0), dtype=torch.float8_e4m3fn, device=self.device
        )
        scales = torch.empty(
            (r1 - r0, (c1 - c0) // 32), dtype=torch.uint8, device=self.device
        )
        nr = max(0, min(r1, n) - r0)
        nc = max(0, min(c1, k) - c0)
        if nr != r1 - r0 or nc != c1 - c0:
            vals.zero_()
            scales.fill_(127)
        if nr and nc:
            vals[:nr, :nc].copy_(src_w[r0 : r0 + nr, c0 : c0 + nc])
            scales[:nr, : nc // 32].copy_(
                src_s.view(torch.uint8)[r0 : r0 + nr, c0 // 32 : c0 // 32 + nc // 32]
            )
        return vals, scales, 1, 32

    def load_linear_group(self, prefixes, **kwargs):
        prefixes = tuple(prefixes)
        if len(prefixes) == 1 and prefixes[0].endswith(".wq_b"):
            return super().load_linear_group(prefixes, **kwargs)
        return None

    def load_tensor(self, name: str, *, dtype=None, extent=None, temporary=False):
        return torch.zeros((1,), dtype=torch.bfloat16, device=self.device)

    def load_padded_tensor(self, name: str, *, rows: tuple[int, int], temporary=False):
        r0, r1 = rows
        out = persistent_empty((r1 - r0,), dtype=torch.float32, device=self.device)
        out.copy_(self._ckpt["sink"][r0:r1])
        return out


def _collect_attention_tensors(rep: dict, attn: dict) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = [rep["sink_full"], attn["sink"]]
    for obj in (
        rep["q_b_full"].weight,
        rep["output_full"].wo_a,
        rep["output_full"].wo_b,
        attn["q_b"].weight,
        attn["output"].wo_a,
        attn["output"].wo_b,
    ):
        for field in ("values", "scale_rows", "scale_mma", "values_tiled"):
            t = getattr(obj, field, None)
            if isinstance(t, torch.Tensor):
                tensors.append(t)
    return tensors


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="CUDA MXFP8 CoreStorage + projection parity requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU",
)
def test_direct_view_share_cuda_core_storage_and_mxfp8_projection_parity() -> None:
    """Exercise real ``DeepSeekWeightLoader`` + ``BlockFP8WeightLoader.load_attention_wo_b`` in ``CoreStorage`` and verify CUDA kernel parity."""
    from b12x.gemm import blockscaled, wo_projection
    from hyperflare_recipes.components import persistent_decode
    from ignition.preparation.core_storage import CoreStorage

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    cfg = _qualified_config()
    text = cfg.text
    num_heads = int(text["num_attention_heads"])
    head_dim = int(text["head_dim"])
    q_rank = int(text["q_lora_rank"])
    o_groups = int(text["o_groups"])
    o_rank = int(text["o_lora_rank"])
    hidden = int(text["hidden_size"])
    group_width = num_heads * head_dim // o_groups
    heads_per_group = num_heads // o_groups
    rope_dim = int(text["qk_rope_head_dim"])
    nope_dim = head_dim - rope_dim

    gen = torch.Generator(device=device).manual_seed(721)

    def _nan_bf16(*shape: int) -> torch.Tensor:
        return torch.full(shape, float("nan"), dtype=torch.bfloat16, device=device)

    def _rand_fp8(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        w = (
            torch.randn(
                (rows, cols), dtype=torch.bfloat16, device=device, generator=gen
            )
            .mul_(0.25)
            .to(torch.float8_e4m3fn)
        )
        s = torch.randint(
            122,
            130,
            (rows, cols // 32),
            dtype=torch.uint8,
            device=device,
            generator=gen,
        ).view(torch.float8_e8m0fnu)
        return w, s

    def _assert_wo_parity(
        out_sh: torch.Tensor,
        out_ref: torch.Tensor,
        out_rep: torch.Tensor,
        *,
        label: str,
    ) -> None:
        if torch.equal(out_ref, out_rep):
            assert torch.equal(out_sh, out_ref), f"{label} mismatch"
            return
        self_max = (out_ref.float() - out_rep.float()).abs().max().item()
        diff = (out_sh.float() - out_ref.float()).abs()
        rel_l2 = (
            diff.pow(2).sum().sqrt()
            / out_ref.float().pow(2).sum().sqrt().clamp_min(1e-6)
        ).item()
        assert diff.max().item() <= max(2.0 * self_max, 1e-2) and rel_l2 < 1e-2, label

    qb_w, qb_s = _rand_fp8(num_heads * head_dim, q_rank)
    wo_a_w, wo_a_s = _rand_fp8(o_groups * o_rank, group_width)
    wo_b_w, wo_b_s = _rand_fp8(hidden, o_groups * o_rank)
    ckpt = {
        "qb_w": qb_w,
        "qb_s": qb_s,
        "wo_a_w": wo_a_w,
        "wo_a_s": wo_a_s,
        "wo_b_w": wo_b_w,
        "wo_b_s": wo_b_s,
        "sink": torch.arange(num_heads, dtype=torch.float32, device=device) * 0.25
        + 1.0,
    }

    retain_wo_sr = ds_weights._retain_wo_scale_rows()
    qb_one_scale = num_heads * head_dim * q_rank * 33 // 32
    wo_a_scales = 34 if retain_wo_sr else 33
    wo_a_bytes = o_groups * o_rank * group_width * wo_a_scales // 32

    # CoreStorage initializes the process-global native allocator once; loop topologies inside one scope.
    storage = CoreStorage(device=0)
    try:
        with storage:
            for world_size, rank in ((2, 1), (4, 2)):
                local_groups = o_groups // world_size
                local_heads_dim = num_heads * head_dim // world_size
                expected_saved_bytes = (qb_one_scale + wo_a_bytes) // world_size
                planned_saved_bytes = ds_config.direct_view_attention_shared_layer_bytes(
                    world_size, text
                )
                if not retain_wo_sr:
                    assert planned_saved_bytes == expected_saved_bytes
                else:
                    assert 0 < planned_saved_bytes < expected_saved_bytes
                shard = TensorParallelShard(rank, world_size)
                other_shard = TensorParallelShard((rank + 1) % world_size, world_size)

                # 1. Direct-view path: load_replicated_attention(0) then load_layer(0) -> real load_attention_wo_b.
                shared_start = (
                    0
                    if storage._persistent_arena is None
                    else storage._persistent_arena.used
                )
                shared_loader = _CudaCoreStorageLoader(cfg, shard, device, ckpt)
                rep_shared = shared_loader.load_replicated_attention(0)
                layer_shared = shared_loader.load_layer(0)
                shared_end = storage._persistent_arena.used
                shared_used = shared_end - shared_start

                arena = storage._persistent_arena
                retained_sh = merge_ranges(
                    [
                        span
                        for t in _collect_attention_tensors(
                            rep_shared, layer_shared.attention
                        )
                        for span in tensor_ranges(t)
                    ]
                )
                unowned = subtract_ranges(
                    [
                        (
                            arena.region.address + shared_start,
                            arena.region.address + shared_end,
                        )
                    ],
                    merge_ranges([*retained_sh, *arena.unused_ranges()]),
                )
                unowned_bytes = sum(hi - lo for lo, hi in unowned)
                assert unowned_bytes <= 1024, (
                    f"W={world_size} r={rank}: retained {unowned_bytes} unowned bytes in CoreStorage"
                )

                # 2. Separate baseline: load_layer(0) without cached replicated_attention, then load_replicated_attention(0).
                sep_start = storage._persistent_arena.used
                sep_loader = _CudaCoreStorageLoader(cfg, shard, device, ckpt)
                layer_sep = sep_loader.load_layer(0)
                rep_sep = sep_loader.load_replicated_attention(0)
                sep_used = storage._persistent_arena.used - sep_start

                retained_sep = merge_ranges(
                    [
                        span
                        for t in _collect_attention_tensors(
                            rep_sep, layer_sep.attention
                        )
                        for span in tensor_ranges(t)
                    ]
                )
                retained_sh_bytes = sum(hi - lo for lo, hi in retained_sh)
                retained_sep_bytes = sum(hi - lo for lo, hi in retained_sep)
                assert retained_sep_bytes - retained_sh_bytes == expected_saved_bytes, (
                    f"W={world_size} r={rank}: retained saved {retained_sep_bytes - retained_sh_bytes} B, "
                    f"expected {expected_saved_bytes} B"
                )
                assert (
                    expected_saved_bytes
                    <= sep_used - shared_used
                    <= expected_saved_bytes + 512
                ), (
                    f"W={world_size} r={rank}: arena saved {sep_used - shared_used} B, "
                    f"expected {expected_saved_bytes} B (+<=512B alignment pad)"
                )

                # 3. Also load an opposite rank's direct-view slice for negative parity check.
                other_loader = _CudaCoreStorageLoader(cfg, other_shard, device, ckpt)
                other_loader._replicated_attention[0] = rep_shared
                layer_other = other_loader.load_layer(0)

                attn_sh = layer_shared.attention
                attn_sep = layer_sep.attention
                attn_other = layer_other.attention

                # Verify real CoreStorage CUDA alignment, zero-offset rebasing, storage overlap,
                # identical StorageBackend signatures across rank 0 vs rank >= 1, and persistent_decode validators.
                from ignition.preparation.aot import _signature as aot_signature

                for attn_check in (attn_sh, attn_other):
                    for view_t, full_t in (
                        (
                            attn_check["q_b"].weight.values,
                            rep_shared["q_b_full"].weight.values,
                        ),
                        (
                            attn_check["q_b"].weight.scale_mma,
                            rep_shared["q_b_full"].weight.scale_mma,
                        ),
                        (
                            attn_check["output"].wo_a.values,
                            rep_shared["output_full"].wo_a.values,
                        ),
                        (
                            attn_check["output"].wo_a.scale_mma,
                            rep_shared["output_full"].wo_a.scale_mma,
                        ),
                    ):
                        assert view_t.is_cuda and view_t.data_ptr() % 256 == 0
                        assert view_t.storage_offset() == 0
                        assert ds_weights._shares_storage(view_t, full_t)
                assert aot_signature(
                    (
                        rep_shared["q_b_full"].weight.values,
                        rep_shared["q_b_full"].weight.scale_mma,
                        rep_shared["output_full"].wo_a.values,
                        rep_shared["output_full"].wo_a.scale_mma,
                        attn_sh["q_b"].weight.values,
                        attn_sh["q_b"].weight.scale_mma,
                        attn_sh["output"].wo_a.values,
                        attn_sh["output"].wo_a.scale_mma,
                    )
                ) == aot_signature(
                    (
                        rep_shared["q_b_full"].weight.values,
                        rep_shared["q_b_full"].weight.scale_mma,
                        rep_shared["output_full"].wo_a.values,
                        rep_shared["output_full"].wo_a.scale_mma,
                        attn_other["q_b"].weight.values,
                        attn_other["q_b"].weight.scale_mma,
                        attn_other["output"].wo_a.values,
                        attn_other["output"].wo_a.scale_mma,
                    )
                )
                from tests.components._triton_test_support import (
                    compile_and_check_aot_guards,
                )

                cuda_stage_a = _DirectViewAotStage(rep_shared, attn_sh)
                cuda_stage_b = _DirectViewAotStage(rep_shared, attn_other)
                cuda_compiled = compile_and_check_aot_guards(cuda_stage_a, cuda_stage_b)
                torch.testing.assert_close(
                    cuda_compiled(cuda_stage_a), cuda_stage_a(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    cuda_compiled(cuda_stage_b), cuda_stage_b(), rtol=0, atol=0
                )
                assert not ds_weights._shares_storage(
                    attn_sh["output"].wo_b.values,
                    rep_shared["output_full"].wo_b.values,
                )
                assert persistent_decode._is_physical_wo_a_values(
                    attn_sh["output"].wo_a.values, local_groups, o_rank, group_width
                )
                assert persistent_decode._is_physical_scale_mma(
                    attn_sh["output"].wo_a.scale_mma,
                    expected_rows=o_rank,
                    expected_cols=group_width,
                    expected_groups=local_groups,
                    device=device,
                )
                _assert_mxfp8_rows_identical(
                    attn_sh["q_b"].weight,
                    attn_sep["q_b"].weight,
                    label=f"cuda_qb_r{rank}",
                )
                _assert_mxfp8_rows_identical(
                    attn_sh["output"].wo_a,
                    attn_sep["output"].wo_a,
                    label=f"cuda_woa_r{rank}",
                )
                _assert_mxfp8_rows_identical(
                    attn_sh["output"].wo_b,
                    attn_sep["output"].wo_b,
                    label=f"cuda_wob_r{rank}",
                )

                # 4. Execute real b12x MXFP8 CUDA kernels (plain + fused inv-RoPE) on shared views vs separate shards.
                wo_plans = {}
                scratches = {}
                wo_a_tiled = (local_groups, o_rank, group_width) == (4, 1024, 4096)
                for m in (1, 8, 64):
                    plan = wo_projection.plan(
                        wo_projection.Caps(
                            device=device,
                            max_tokens=m,
                            groups=local_groups,
                            group_width=group_width,
                            rank=o_rank,
                            hidden=hidden,
                            dtype=torch.bfloat16,
                        ),
                        invocation={"wo_a_tiled": wo_a_tiled},
                    )
                    wo_plans[m] = plan
                    spec = plan.scratch_specs()[0]
                    scratches[m] = torch.empty(
                        spec.shape, dtype=spec.dtype, device=device
                    )

                for m in (1, 8, 64):
                    x_q = torch.randn(
                        (m, q_rank), dtype=torch.bfloat16, device=device, generator=gen
                    ).mul_(0.5)
                    out_qb_sh, out_qb_ref = (
                        _nan_bf16(m, local_heads_dim),
                        _nan_bf16(m, local_heads_dim),
                    )
                    blockscaled.mm(x_q, attn_sh["q_b"], out=out_qb_sh)
                    blockscaled.mm(x_q, attn_sep["q_b"], out=out_qb_ref)
                    assert torch.equal(out_qb_sh, out_qb_ref), (
                        f"q_b mismatch at W={world_size} r={rank} M={m}"
                    )

                    x_o = torch.randn(
                        (m, local_groups, group_width),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=gen,
                    ).mul_(0.5)
                    out_wo_sh, out_wo_ref, out_wo_rep = (
                        _nan_bf16(m, hidden),
                        _nan_bf16(m, hidden),
                        _nan_bf16(m, hidden),
                    )
                    sc, plan = scratches[m], wo_plans[m]
                    sc.fill_(0xA5)
                    wo_projection.run_out(
                        x_o, attn_sh["output"], out=out_wo_sh, scratch=sc, plan=plan
                    )
                    sc.fill_(0x5A)
                    wo_projection.run_out(
                        x_o, attn_sep["output"], out=out_wo_ref, scratch=sc, plan=plan
                    )
                    sc.fill_(0x3C)
                    wo_projection.run_out(
                        x_o, attn_sep["output"], out=out_wo_rep, scratch=sc, plan=plan
                    )
                    _assert_wo_parity(
                        out_wo_sh,
                        out_wo_ref,
                        out_wo_rep,
                        label=f"wo W={world_size} r={rank} M={m}",
                    )

                    if m == 8:
                        out_qb_other = torch.empty_like(out_qb_sh)
                        out_wo_other = torch.empty_like(out_wo_sh)
                        blockscaled.mm(x_q, attn_other["q_b"], out=out_qb_other)
                        wo_projection.run_out(
                            x_o,
                            attn_other["output"],
                            out=out_wo_other,
                            scratch=sc,
                            plan=plan,
                        )
                        assert not torch.equal(out_qb_sh, out_qb_other)
                        assert not torch.equal(out_wo_sh, out_wo_other)

                # Also exercise fused inv-RoPE WO path (which gates _retain_wo_scale_rows()).
                if hasattr(wo_projection, "run_inv_rope_out"):
                    m_ir = 8
                    ir_plan = wo_projection.plan(
                        wo_projection.Caps(
                            device=device,
                            max_tokens=m_ir,
                            groups=local_groups,
                            group_width=group_width,
                            rank=o_rank,
                            hidden=hidden,
                            dtype=torch.bfloat16,
                        ),
                        invocation={
                            "operation": "inv_rope",
                            "heads_per_group": heads_per_group,
                            "nope_dim": nope_dim,
                            "rope_dim": rope_dim,
                            "positions_dtype": "int32",
                            "cos_sin_dtype": "float32",
                            "wo_a_tiled": wo_a_tiled,
                        },
                    )
                    ir_spec = ir_plan.scratch_specs()[0]
                    ir_sc = torch.empty(
                        ir_spec.shape, dtype=ir_spec.dtype, device=device
                    )
                    o_ir = torch.randn(
                        (m_ir, local_groups * heads_per_group, head_dim),
                        dtype=torch.bfloat16,
                        device=device,
                        generator=gen,
                    ).mul_(0.5)
                    pos_ir = torch.arange(m_ir, dtype=torch.int32, device=device)
                    theta = torch.randn(
                        (m_ir, rope_dim // 2),
                        dtype=torch.float32,
                        device=device,
                        generator=gen,
                    )
                    cs_ir = torch.cat((torch.cos(theta), torch.sin(theta)), dim=-1)
                    out_ir_sh, out_ir_ref, out_ir_rep = (
                        _nan_bf16(m_ir, hidden),
                        _nan_bf16(m_ir, hidden),
                        _nan_bf16(m_ir, hidden),
                    )
                    ir_sc.fill_(0xA5)
                    wo_projection.run_inv_rope_out(
                        o_ir,
                        pos_ir,
                        cs_ir,
                        attn_sh["output"],
                        out=out_ir_sh,
                        scratch=ir_sc,
                        plan=ir_plan,
                    )
                    ir_sc.fill_(0x5A)
                    wo_projection.run_inv_rope_out(
                        o_ir,
                        pos_ir,
                        cs_ir,
                        attn_sep["output"],
                        out=out_ir_ref,
                        scratch=ir_sc,
                        plan=ir_plan,
                    )
                    ir_sc.fill_(0x3C)
                    wo_projection.run_inv_rope_out(
                        o_ir,
                        pos_ir,
                        cs_ir,
                        attn_sep["output"],
                        out=out_ir_rep,
                        scratch=ir_sc,
                        plan=ir_plan,
                    )
                    _assert_wo_parity(
                        out_ir_sh,
                        out_ir_ref,
                        out_ir_rep,
                        label=f"wo_inv_rope W={world_size} r={rank} M={m_ir}",
                    )
                    out_ir_other = torch.empty_like(out_ir_sh)
                    wo_projection.run_inv_rope_out(
                        o_ir,
                        pos_ir,
                        cs_ir,
                        attn_other["output"],
                        out=out_ir_other,
                        scratch=ir_sc,
                        plan=ir_plan,
                    )
                    assert not torch.equal(out_ir_sh, out_ir_other)
                    del ir_plan, ir_sc, o_ir, pos_ir, theta, cs_ir

                del (
                    rep_shared,
                    layer_shared,
                    layer_sep,
                    rep_sep,
                    layer_other,
                    wo_plans,
                    scratches,
                )
            torch.cuda.synchronize(device)
    finally:
        storage.close()
        torch.cuda.empty_cache()


class _DirectViewAotStage:
    """Minimal callable binding replicated and rebased decode ``q_b``/``wo_a`` views for AOT guard checks."""

    def __init__(self, rep: dict, attn: dict) -> None:
        self.qb_full = rep["q_b_full"].weight.values
        self.qb_full_sc = rep["q_b_full"].weight.scale_mma
        self.woa_full = rep["output_full"].wo_a.values
        self.woa_full_sc = rep["output_full"].wo_a.scale_mma
        self.qb_local = attn["q_b"].weight.values
        self.qb_local_sc = attn["q_b"].weight.scale_mma
        self.woa_local = attn["output"].wo_a.values
        self.woa_local_sc = attn["output"].wo_a.scale_mma

    def __call__(self) -> torch.Tensor:
        return (
            self.qb_full.view(torch.uint8)[:4, :4].to(torch.int32).sum()
            + self.qb_full_sc.view(torch.uint8)[0, 0, 0, 0, 0, 0].to(torch.int32)
            + self.woa_full.view(torch.uint8)[:4, :4, 0].to(torch.int32).sum()
            + self.woa_full_sc.view(torch.uint8)[0, 0, 0, 0, 0, 0].to(torch.int32)
            + self.qb_local.view(torch.uint8)[:4, :4].to(torch.int32).sum()
            + self.qb_local_sc.view(torch.uint8)[0, 0, 0, 0, 0, 0].to(torch.int32)
            + self.woa_local.view(torch.uint8)[:4, :4, 0].to(torch.int32).sum()
            + self.woa_local_sc.view(torch.uint8)[0, 0, 0, 0, 0, 0].to(torch.int32)
        )


def test_direct_view_attention_planner_33_32_deduction_and_kv_gains() -> None:
    """Planner deducts conservative 33/32 bytes/element (0 B gap without scale_rows, safe vs 34/32)."""
    from hyperflare_recipes.recipes.deepseek41 import recipe as ds_recipe

    assert ds_config.supports_direct_view_attention(2) is True
    assert ds_config.supports_direct_view_attention(4) is True
    assert ds_config.supports_direct_view_attention(8) is True
    assert ds_config.supports_direct_view_attention(1) is False
    assert ds_config.supports_direct_view_attention(3) is False
    assert ds_config.supports_direct_view_attention(6) is False
    assert ds_config.supports_direct_view_attention(2, {**ds_config.TEXT_GEOMETRY, "o_groups": 0}) is False

    # Nit 1: _is_aligned_view rejects byte extents that are not 256-byte aligned even at offset 0.
    parent = _aligned_empty((512,), torch.uint8)
    assert ds_weights._is_aligned_view(parent[:256], parent) is True
    assert ds_weights._is_aligned_view(parent[:128], parent) is False

    assert ds_config._attention_q_b_wo_a_bytes(retain_scale_rows=False) == 77_856_768
    assert ds_config._attention_q_b_wo_a_bytes(retain_scale_rows=True) == 80_216_064
    assert ds_config.direct_view_attention_shared_layer_bytes(2) == 38_928_384
    assert ds_config.direct_view_attention_shared_layer_bytes(4) == 19_464_192
    assert ds_config.direct_view_attention_shared_layer_bytes(3) == 0

    tp2_saved = 20 * ds_config.direct_view_attention_shared_layer_bytes(2)
    tp4_saved = 20 * ds_config.direct_view_attention_shared_layer_bytes(4)
    assert tp2_saved == 778_567_680  # 742.50 MiB/GPU
    assert tp4_saved == 389_283_840  # 371.25 MiB/GPU
    page_bytes = ds_recipe.RECIPE.ranks[4].page_bytes
    assert page_bytes == 113_920
    assert tp2_saved // page_bytes == 6_834
    assert tp4_saved // page_bytes == 3_417


@pytest.mark.parametrize("world_size", [2, 4])
def test_direct_view_attention_aot_guards_shared_across_ranks(
    monkeypatch: pytest.MonkeyPatch, world_size: int
) -> None:
    """Compiled AOT Inductor guards produced on rank 0 accept rebased views on every sibling rank."""
    from tests.components._triton_test_support import compile_and_check_aot_guards

    monkeypatch.setattr(ds_weights, "_retain_wo_scale_rows", lambda: False)
    cfg = _qualified_config()
    ckpt = _make_attention_checkpoint(seed=911 + world_size)

    stages = []
    reps = []
    for rank in range(world_size):
        shard = TensorParallelShard(rank, world_size)
        loader = _CpuDeepSeekLoader(cfg, shard, ckpt)
        rep = loader.load_replicated_attention(0)
        layer = loader.load_layer(0)
        reps.append(rep)
        stages.append(_DirectViewAotStage(rep, layer.attention))

    compiled = compile_and_check_aot_guards(stages[0], stages[1])
    for stage in stages:
        assert compiled.guard_check(stage)
        torch.testing.assert_close(compiled(stage), stage(), rtol=0, atol=0)

    # Sensitivity control: without zero-offset rebasing, rank 1's non-zero storage_offset fails guards.
    unrebased_stage = _DirectViewAotStage(
        reps[1],
        {
            "q_b": replace(
                reps[1]["q_b_full"],
                weight=replace(
                    reps[1]["q_b_full"].weight,
                    values=reps[1]["q_b_full"].weight.values[
                        (64 * 512) // world_size : 2 * (64 * 512) // world_size
                    ],
                ),
            ),
            "output": replace(
                reps[1]["output_full"],
                wo_a=replace(
                    reps[1]["output_full"].wo_a,
                    values=reps[1]["output_full"].wo_a.values.permute(2, 0, 1)[
                        8 // world_size : 2 * (8 // world_size)
                    ].permute(1, 2, 0),
                ),
            ),
        },
    )
    assert unrebased_stage.qb_local.storage_offset() > 0
    assert not compiled.guard_check(unrebased_stage)
