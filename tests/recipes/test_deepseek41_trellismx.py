# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for unified DeepSeek V4.1 TrellisMX TP=1 / TP=2 resolution, merge, and recipe contracts."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.recipe import (
    DeepSeek41Checkpoint,
    RECIPE,
    _inspect_trellismx_replacement,
)
from hyperflare_recipes.recipes.deepseek41.trellismx import (
    TRELLISMX_PREDICTOR_MODEL_TAG,
    decode_row_base_csf_plane,
    has_trellismx_p8_attachment,
    load_trellismx_layer_payload,
    merge_tp2_layer_to_tp1,
    pack_trellismx_lcm_atoms,
    reshard_tp2_layer,
    resolve_trellismx_source,
    trellismx_lcm_atom_bytes,
    trellismx_predictor_model_tag,
)
from ignition.parameters import ParameterContext


def _encode_row_base_csf(plane: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = plane.contiguous().reshape(-1, plane.shape[-1])
    rows, cols = flat.shape
    base = flat.min(dim=1).values.clamp(max=254).to(torch.uint8)
    delta = flat.to(torch.int16) - base[:, None].to(torch.int16)
    in_range = (delta == 0) | (delta == 1)
    bits = (delta == 1).to(torch.uint8)
    pad = (8 - (cols % 8)) % 8
    if pad:
        bits = torch.cat((bits, torch.zeros((rows, pad), dtype=torch.uint8)), dim=1)
    shifts = torch.arange(8, dtype=torch.uint8)
    bitplane = ((bits.reshape(rows, -1, 8) << shifts).sum(dim=-1, dtype=torch.int16)).to(torch.uint8).contiguous()
    exc_idx = torch.nonzero((~in_range).reshape(-1), as_tuple=False).squeeze(-1).to(torch.int64)
    exc_val = flat.reshape(-1)[exc_idx].to(torch.uint8).contiguous()
    return base.contiguous(), bitplane, exc_val, exc_idx.to(torch.uint32).contiguous()


def _write_synthetic_sidecar_dir(
    root: Path,
    *,
    tp_size: int,
    num_layers: int = 2,
    experts: int = 4,
    hidden: int = 64,
    local_inter: int = 32,
    seed: int = 7,
) -> tuple[Path, dict[int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]]:
    sub = root / f"trellismx_tp{tp_size}"
    sub.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    h_tiles, i_tiles = hidden // 16, local_inter // 16
    rates_cycle = ("k2", "p25", "k3", "k4")
    rates_list = [rates_cycle[e % len(rates_cycle)] for e in range(experts)]
    rate_code = {"k2": 0, "p25": 1, "k3": 2, "k4": 3}
    tile_i16 = {"k2": 32, "p25": 40, "k3": 48, "k4": 64}
    rates_u8 = torch.tensor([rate_code[r] for r in rates_list], dtype=torch.uint8)
    slots_u16 = torch.zeros(experts, dtype=torch.uint16)
    counts = {r: 0 for r in rate_code}
    for e, r in enumerate(rates_list):
        slots_u16[e] = counts[r]
        counts[r] += 1

    raw_scales: dict[int, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
    for layer in range(num_layers):
        suh = torch.randn((hidden,), generator=gen).to(torch.float16)
        svh = torch.randn((hidden,), generator=gen).to(torch.float16)
        draws = torch.zeros((experts,), dtype=torch.uint8)
        per_rank_plain: list[dict[str, torch.Tensor]] = []
        for rank in range(tp_size):
            inter = torch.randn((experts, 3 * local_inter), generator=gen).to(torch.float16)
            s13 = torch.randint(120, 122, (experts, 2 * local_inter, hidden // 32), generator=gen, dtype=torch.uint8)
            s2 = torch.randint(121, 123, (experts, hidden, local_inter // 32), generator=gen, dtype=torch.uint8)
            s13.reshape(-1)[::13] = 134
            s2.reshape(-1)[::11] = 111
            b13, bp13, ex13, idx13 = _encode_row_base_csf(s13)
            b2, bp2, ex2, idx2 = _encode_row_base_csf(s2)
            tensors: dict[str, torch.Tensor] = {
                "gate_up_suh_fp16": suh,
                "down_svh_fp16": svh,
                "coupled_sign_draw_u8": draws,
                "expert_rate_u8": rates_u8,
                "expert_slot_u16": slots_u16,
                "intermediate_scales_fp16": inter,
                "w13_scale_csf_base": b13,
                "w13_scale_csf_bitplane": bp13,
                "w13_scale_csf_exceptions": ex13,
                "w13_scale_csf_exc_index": idx13,
                "w2_scale_csf_base": b2,
                "w2_scale_csf_bitplane": bp2,
                "w2_scale_csf_exceptions": ex2,
                "w2_scale_csf_exc_index": idx2,
            }
            for r, c in counts.items():
                if c == 0:
                    continue
                tensors[f"w13_trellis_{r}"] = torch.randint(
                    -32768, 32768, (2, c, h_tiles, i_tiles, tile_i16[r]), generator=gen, dtype=torch.int16,
                )
                tensors[f"w2_trellis_{r}"] = torch.randint(
                    -32768, 32768, (c, i_tiles, h_tiles, tile_i16[r]), generator=gen, dtype=torch.int16,
                )
            meta = {
                "schema": "trellismx-p8-coupled-per-expert-rank.v2",
                "layer": str(layer),
                "rank": str(rank),
                "tp_size": str(tp_size),
                "world_size": str(tp_size),
                "num_experts": str(experts),
                "hidden_size": str(hidden),
                "local_intermediate_size": str(local_inter),
                "rate_set": "k2,p25,k3,k4",
                "scale_storage": "csf",
                "csf_encoding": "ue8m0-row-base-offset1-u32-exceptions.v1",
                "weight_payload_bits": "1024",
            }
            save_file(tensors, str(sub / f"layer-{layer:03d}-rank-{rank}.safetensors"), metadata=meta)
            per_rank_plain.append({"s13": s13, "s2": s2, **tensors})
        if tp_size == 2:
            raw_scales[layer] = (per_rank_plain[0], per_rank_plain[1])
    return sub, raw_scales


def test_resolve_trellismx_source_world_size_gating_and_cardinality(tmp_path):
    assert resolve_trellismx_source(tmp_path, num_layers=2) is None
    assert trellismx_predictor_model_tag(None) == "deepseek41"

    _write_synthetic_sidecar_dir(tmp_path, tp_size=2, num_layers=2, local_inter=192)

    # Unsupported world sizes (e.g. TP=5/8) MUST return None even when trellismx_tp2/ exists.
    for ws in (5, 8):
        assert resolve_trellismx_source(tmp_path, world_size=ws, num_layers=2) is None

    # TP=2 resolves directly without reshard/merge.
    src_tp2 = resolve_trellismx_source(tmp_path, world_size=2, num_layers=2)
    assert src_tp2 is not None
    assert src_tp2.source_tp_size == 2
    assert src_tp2.needs_tp2_to_tp1_merge is False
    assert src_tp2.needs_tp2_reshard is False
    assert src_tp2.total_sidecar_bytes > 0
    assert trellismx_predictor_model_tag(src_tp2) == TRELLISMX_PREDICTOR_MODEL_TAG

    # TP=1/3/4/6 seamlessly fall back to canonical trellismx_tp2/ with lossless on-the-fly resharding.
    for ws in (1, 3, 4, 6):
        src_ws = resolve_trellismx_source(tmp_path, world_size=ws, num_layers=2)
        assert src_ws is not None
        assert src_ws.source_tp_size == 2
        assert src_ws.target_world_size == ws
        assert src_ws.needs_tp2_reshard is True
        assert src_ws.needs_tp2_to_tp1_merge is (ws == 1)
        assert src_ws.manifest_sha256 == src_tp2.manifest_sha256
        # Verify load_streams=False omits heavy trellis weight banks while preserving scales/metadata.
        meta_only, meta = load_trellismx_layer_payload(src_ws, layer=0, rank=ws - 1, load_streams=False)
        assert meta["tp_size"] == str(ws)
        assert meta["rank"] == str(ws - 1)
        assert "w13_scale_csf_base" in meta_only and "expert_rate_u8" in meta_only
        assert not any(k.startswith(("w13_trellis_", "w2_trellis_")) for k in meta_only)

    # Non-merge branch also supports load_streams=False and validates tp_size/rank/layer headers.
    tp2_meta_only, tp2_meta = load_trellismx_layer_payload(src_tp2, layer=0, rank=1, load_streams=False)
    assert tp2_meta["tp_size"] == "2" and tp2_meta["rank"] == "1"
    assert not any(k.startswith(("w13_trellis_", "w2_trellis_")) for k in tp2_meta_only)

    bad_layer_path = tmp_path / "trellismx_tp2" / "layer-001-rank-0.safetensors"
    from safetensors import safe_open

    with safe_open(str(bad_layer_path), framework="pt", device="cpu") as fh:
        bad_meta = dict(fh.metadata() or {})
        bad_tensors = {k: fh.get_tensor(k) for k in fh.keys()}
    orig_meta = dict(bad_meta)
    bad_meta["layer"] = "99"
    save_file(bad_tensors, str(bad_layer_path), metadata=bad_meta)
    with pytest.raises(ValueError, match="declares layer='99'"):
        load_trellismx_layer_payload(src_tp2, layer=1, rank=0)
    bad_meta = dict(orig_meta, rank="1")
    save_file(bad_tensors, str(bad_layer_path), metadata=bad_meta)
    with pytest.raises(ValueError, match="declares rank='1'"):
        load_trellismx_layer_payload(src_tp2, layer=1, rank=0)
    bad_meta = dict(orig_meta, tp_size="4")
    save_file(bad_tensors, str(bad_layer_path), metadata=bad_meta)
    with pytest.raises(ValueError, match="declares tp_size='4'"):
        load_trellismx_layer_payload(src_tp2, layer=1, rank=0)
    save_file(bad_tensors, str(bad_layer_path), metadata=orig_meta)

    # Native trellismx_tp1/ takes precedence when present for world_size=1.
    _write_synthetic_sidecar_dir(tmp_path, tp_size=1, num_layers=2, local_inter=384, seed=19)
    src_tp1_native = resolve_trellismx_source(tmp_path, world_size=1, num_layers=2)
    assert src_tp1_native is not None
    assert src_tp1_native.source_tp_size == 1
    assert src_tp1_native.needs_tp2_to_tp1_merge is False
    assert src_tp1_native.needs_tp2_reshard is False

    # Incomplete sidecar directory raises ValueError rather than silently failing later.
    (tmp_path / "trellismx_tp2" / "layer-001-rank-1.safetensors").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        resolve_trellismx_source(tmp_path, world_size=2, num_layers=2)


def test_merge_tp2_layer_to_tp1_is_bit_exact_and_validates_invariants(tmp_path):
    _, raw_scales = _write_synthetic_sidecar_dir(tmp_path, tp_size=2, num_layers=2, experts=4, hidden=64, local_inter=32)
    src_tp1 = resolve_trellismx_source(tmp_path, world_size=1, num_layers=2)
    assert src_tp1 is not None and src_tp1.needs_tp2_to_tp1_merge is True

    for layer in range(2):
        merged, meta = load_trellismx_layer_payload(src_tp1, layer=layer, rank=0)
        r0, r1 = raw_scales[layer]
        assert meta["tp_size"] == "1"
        assert meta["world_size"] == "1"
        assert meta["rank"] == "0"
        assert meta["local_intermediate_size"] == "64"
        assert meta["scale_storage"] == "csf"
        assert meta["weight_payload_bits"] == "2048"
        assert meta["csf_encoding"] == "ue8m0-row-base-offset1-u32-exceptions.v1"

        expected_inter = torch.cat(
            (r0["intermediate_scales_fp16"].reshape(4, 3, 32), r1["intermediate_scales_fp16"].reshape(4, 3, 32)),
            dim=2,
        ).reshape(4, 192)
        assert torch.equal(merged["intermediate_scales_fp16"], expected_inter)

        expected_s13 = torch.cat(
            (r0["s13"].reshape(4, 2, 32, 2), r1["s13"].reshape(4, 2, 32, 2)), dim=2
        ).reshape(4, 128, 2)
        expected_s2 = torch.cat((r0["s2"], r1["s2"]), dim=2)
        decoded_s13 = decode_row_base_csf_plane(
            merged["w13_scale_csf_base"],
            merged["w13_scale_csf_bitplane"],
            merged["w13_scale_csf_exceptions"],
            merged["w13_scale_csf_exc_index"],
            shape=(4, 128, 2),
        )
        decoded_s2 = decode_row_base_csf_plane(
            merged["w2_scale_csf_base"],
            merged["w2_scale_csf_bitplane"],
            merged["w2_scale_csf_exceptions"],
            merged["w2_scale_csf_exc_index"],
            shape=(4, 64, 2),
        )
        assert torch.equal(decoded_s13, expected_s13)
        assert torch.equal(decoded_s2, expected_s2)

        for rate in ("k2", "p25", "k3", "k4"):
            assert torch.equal(merged[f"w13_trellis_{rate}"], torch.cat((r0[f"w13_trellis_{rate}"], r1[f"w13_trellis_{rate}"]), dim=3))
            assert torch.equal(merged[f"w2_trellis_{rate}"], torch.cat((r0[f"w2_trellis_{rate}"], r1[f"w2_trellis_{rate}"]), dim=1))

    # Mismatched replicated tensor across ranks fails closed.
    r0, r1 = raw_scales[0]
    bad_r1 = dict(r1)
    bad_r1["gate_up_suh_fp16"] = r1["gate_up_suh_fp16"] + 1.0
    m0 = {"tp_size": "2", "rank": "0", "layer": "0", "num_experts": "4", "hidden_size": "64", "local_intermediate_size": "32"}
    m1 = {"tp_size": "2", "rank": "1", "layer": "0", "num_experts": "4", "hidden_size": "64", "local_intermediate_size": "32"}
    with pytest.raises(ValueError, match="replicated tensor"):
        merge_tp2_layer_to_tp1(r0, m0, bad_r1, m1, layer=0)

    # Direct decode_row_base_csf_plane round-trip check & uint8 overflow guard.
    plane = torch.randint(115, 130, (4, 16, 8), dtype=torch.uint8)
    b, bp, ex, idx = _encode_row_base_csf(plane)
    assert torch.equal(decode_row_base_csf_plane(b, bp, ex, idx, shape=(4, 16, 8)), plane)

    with pytest.raises(ValueError, match="overflows uint8"):
        decode_row_base_csf_plane(
            torch.tensor([255], dtype=torch.uint8),
            torch.tensor([[1]], dtype=torch.uint8),
            torch.empty((0,), dtype=torch.uint8),
            torch.empty((0,), dtype=torch.uint32),
            shape=(1, 8),
        )


def test_has_trellismx_p8_attachment_handles_missing_optional_module(monkeypatch):
    import builtins

    real_import = builtins.__import__
    for exc_cls in (ModuleNotFoundError, ImportError):
        def _blocked_import(name, *args, _exc_cls=exc_cls, **kwargs):
            if name == "b12x.moe.fused_moe.trellismx_p8":
                raise _exc_cls(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _blocked_import)
        assert has_trellismx_p8_attachment(object()) is False


def test_deepseek41_trellismx_planning_for_2p35bpw_and_3bpw_without_env_vars(tmp_path, monkeypatch):
    # TP=2/4/6 vocabulary-parallel sampling and TP=2/4 PCIe row-sharded prefill enabled,
    # with TP=3 gated to RoCE/SM121 or b12x TP=3 DcpAllToAll support.
    assert RECIPE.parameters.vocabulary_parallel_world_sizes == (2, 4, 6)
    assert RECIPE.parameters.row_shard_prefill_world_sizes == (2, 4)

    # Simulate _inspect_trellismx_replacement for 2.35 bpw (~151 GiB), 3.00 bpw (~193 GiB), and >4.25 bpw (300 GiB).
    base_ckpt = RECIPE.checkpoints[0]
    sm120_2 = (SimpleNamespace(capability=(12, 0)),) * 2
    for sidecar_bytes in (151_200_000_000, 193_000_000_000, 300_000_000_000):
        fake_src = SimpleNamespace(
            total_sidecar_bytes=sidecar_bytes,
            manifest_sha256="a" * 64,
            predictor_model_tag=TRELLISMX_PREDICTOR_MODEL_TAG,
        )
        monkeypatch.setattr(
            "hyperflare_recipes.recipes.deepseek41.trellismx.resolve_trellismx_source",
            lambda _path, **kw: fake_src,
        )
        tmx_ckpt = _inspect_trellismx_replacement(tmp_path, base_ckpt)
        assert isinstance(tmx_ckpt, DeepSeek41Checkpoint)
        expected_non_moe = base_ckpt.device_bytes - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes
        assert tmx_ckpt.trellismx_sidecar_bytes == sidecar_bytes
        assert tmx_ckpt.device_bytes == sidecar_bytes + expected_non_moe
        assert tmx_ckpt.draft_bytes == base_ckpt.draft_bytes
        assert tmx_ckpt.ranks[2].graph_bytes == 4 << 30

        # Resident TP=2 allowed for TrellisMX checkpoints without env vars; TP=1 requires --enable-offload.
        ctx_res = ParameterContext(
            recipe=RECIPE, checkpoint=tmx_ckpt, root=RECIPE.parameters,
            defaults=RECIPE.parameters, gpus=sm120_2, world_size=2, command="export",
        )
        assert RECIPE.parameters.filter_world_sizes((1, 2, 3, 4, 6), ctx_res) == (2, 3, 4, 6)
        assert RECIPE.parameters.adjust_headroom_bytes(4 << 30, ctx_res) == 0

        # Offload-only subtracts exact trellismx_sidecar_bytes / world_size directly (no byte-size heuristic!).
        off_only = replace(
            RECIPE.parameters,
            tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True, offload_only=True),
        )
        for ws in (1, 2):
            ctx_off = ParameterContext(
                recipe=RECIPE, checkpoint=tmx_ckpt, root=off_only,
                defaults=RECIPE.parameters, gpus=sm120_2[:ws], world_size=ws, command="export",
            )
            assert ws in off_only.filter_world_sizes((1, 2, 3, 4, 6), ctx_off)
            assert off_only.adjust_headroom_bytes(4 << 30, ctx_off) == 4 << 30
            est = RECIPE.weights_bytes(tmx_ckpt, ws, off_only)
            pol_off = off_only.resolve_policy(world_size=ws, trellismx=True)
            assert pol_off.memory.host_offload_bytes > 0
            expected = (
                RECIPE.base_weights_bytes(tmx_ckpt, ws, off_only.speculation)
                - sidecar_bytes // ws
                - pol_off.memory.host_offload_bytes
            )
            assert est == expected

    # A small non-TrellisMX Checkpoint (device_bytes < 288.8 GB, trellismx_sidecar_bytes=None) must NOT be treated as TrellisMX.
    small_non_tmx = replace(base_ckpt, device_bytes=120_000_000_000)
    ctx_non_tmx = ParameterContext(
        recipe=RECIPE, checkpoint=small_non_tmx, root=RECIPE.parameters,
        defaults=RECIPE.parameters, gpus=sm120_2, world_size=2, command="export",
    )
    assert RECIPE.parameters.filter_world_sizes((1, 2, 3, 4, 6), ctx_non_tmx) == (3, 4, 6)
    assert RECIPE.parameters.adjust_headroom_bytes(4 << 30, ctx_non_tmx) == 4 << 30

    # PreparationConfig admits TP=2 resident with trellismx_sidecar_sha256 and TP=1/TP=2 with offload,
    # and rejects TP=1/TP=2 plain without env vars.
    with pytest.raises(ValueError, match="DeepSeek V4.1 Flash preparation requires"):
        PreparationConfig(devices=(0, 1))
    with pytest.raises(ValueError, match="DeepSeek V4.1 Flash preparation requires"):
        PreparationConfig(devices=(0,))
    cfg_tp2_tmx = PreparationConfig(devices=(0, 1), trellismx_sidecar_sha256="b" * 64)
    assert cfg_tp2_tmx.devices == (0, 1)
    cfg_tp1_off = PreparationConfig(
        devices=(0,),
        parameters=replace(
            RECIPE.parameters,
            tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True),
        ),
    )
    assert cfg_tp1_off.devices == (0,)


def test_deepseek_weight_loader_requires_layer_for_trellismx():
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    loader = object.__new__(DeepSeekWeightLoader)
    loader.config = SimpleNamespace(text={"hidden_size": 5120, "moe_intermediate_size": 2304})
    loader.trellismx_source = SimpleNamespace(root_dir=Path("/tmp"))
    with pytest.raises(ValueError, match="requires layer index"):
        loader.load_experts([], (0, 1152), layer=None, draft=False)


def test_ds41_trellismx_lcm_atom_4kib_alignment_zero_padding():
    """DS4.1 production geometry (H=5120, I=2304) has exact 4 KiB alignment across M in {1,2,3,4,6,12}."""
    expected_m4 = {"k2": 540 * 4096, "p25": 675 * 4096, "k3": 810 * 4096, "k4": 1080 * 4096}
    expected_m6 = {"k2": 360 * 4096, "p25": 450 * 4096, "k3": 540 * 4096, "k4": 720 * 4096}
    expected_m12 = {"k2": 180 * 4096, "p25": 225 * 4096, "k3": 270 * 4096, "k4": 360 * 4096}

    for m in (1, 2, 3, 4, 6, 12):
        for rate in ("k2", "p25", "k3", "k4"):
            half_b, atom_b = trellismx_lcm_atom_bytes(
                rate, hidden=5120, global_intermediate=2304, lcm_shards=m
            )
            assert half_b % 4096 == 0, f"M={m} rate={rate} half={half_b} not 4 KiB aligned"
            assert atom_b % 4096 == 0, f"M={m} rate={rate} atom={atom_b} not 4 KiB aligned"
            assert atom_b == 3 * half_b
            if m == 4:
                assert atom_b == expected_m4[rate]
            elif m == 6:
                assert atom_b == expected_m6[rate]
            elif m == 12:
                assert atom_b == expected_m12[rate]


def test_reshard_tp2_layer_to_all_tp_sizes_is_bit_exact(tmp_path):
    """Canonical TP=2 sidecars reshard losslessly to TP=1, TP=2, TP=3, TP=4, and TP=6."""
    _, raw_scales = _write_synthetic_sidecar_dir(
        tmp_path, tp_size=2, num_layers=1, experts=4, hidden=64, local_inter=192
    )
    r0_path = tmp_path / "trellismx_tp2" / "layer-000-rank-0.safetensors"
    r1_path = tmp_path / "trellismx_tp2" / "layer-000-rank-1.safetensors"
    from safetensors import safe_open

    with safe_open(str(r0_path), framework="pt", device="cpu") as f0:
        m0, t0 = dict(f0.metadata() or {}), {k: f0.get_tensor(k) for k in f0.keys()}
    with safe_open(str(r1_path), framework="pt", device="cpu") as f1:
        m1, t1 = dict(f1.metadata() or {}), {k: f1.get_tensor(k) for k in f1.keys()}

    full, full_meta = reshard_tp2_layer(t0, m0, t1, m1, target_world_size=1, target_rank=0, layer=0)
    assert full_meta["local_intermediate_size"] == "384"

    for ws in (1, 2, 3, 4, 6):
        local_w = 384 // ws
        inter_parts = []
        s13_parts = []
        s2_parts = []
        w13_parts = {r: [] for r in ("k2", "p25", "k3", "k4")}
        w2_parts = {r: [] for r in ("k2", "p25", "k3", "k4")}
        for rank in range(ws):
            sh, sh_meta = reshard_tp2_layer(t0, m0, t1, m1, target_world_size=ws, target_rank=rank, layer=0)
            assert sh_meta["tp_size"] == str(ws)
            assert sh_meta["rank"] == str(rank)
            assert sh_meta["local_intermediate_size"] == str(local_w)
            assert torch.equal(sh["expert_rate_u8"], full["expert_rate_u8"])
            assert torch.equal(sh["gate_up_suh_fp16"], full["gate_up_suh_fp16"])
            inter_parts.append(sh["intermediate_scales_fp16"].reshape(4, 3, local_w))
            sh_s13 = decode_row_base_csf_plane(
                sh["w13_scale_csf_base"],
                sh["w13_scale_csf_bitplane"],
                sh["w13_scale_csf_exceptions"],
                sh["w13_scale_csf_exc_index"],
                shape=(4, 2 * local_w, 2),
            )
            sh_s2 = decode_row_base_csf_plane(
                sh["w2_scale_csf_base"],
                sh["w2_scale_csf_bitplane"],
                sh["w2_scale_csf_exceptions"],
                sh["w2_scale_csf_exc_index"],
                shape=(4, 64, local_w // 32),
            )
            s13_parts.append(sh_s13.reshape(4, 2, local_w, 2))
            s2_parts.append(sh_s2)
            for rate in ("k2", "p25", "k3", "k4"):
                w13_parts[rate].append(sh[f"w13_trellis_{rate}"])
                w2_parts[rate].append(sh[f"w2_trellis_{rate}"])
        full_s13 = decode_row_base_csf_plane(
            full["w13_scale_csf_base"],
            full["w13_scale_csf_bitplane"],
            full["w13_scale_csf_exceptions"],
            full["w13_scale_csf_exc_index"],
            shape=(4, 2 * 384, 2),
        )
        full_s2 = decode_row_base_csf_plane(
            full["w2_scale_csf_base"],
            full["w2_scale_csf_bitplane"],
            full["w2_scale_csf_exceptions"],
            full["w2_scale_csf_exc_index"],
            shape=(4, 64, 384 // 32),
        )
        assert torch.equal(torch.cat(inter_parts, dim=2).reshape(4, 3 * 384), full["intermediate_scales_fp16"])
        assert torch.equal(torch.cat(s13_parts, dim=2).reshape(4, 2 * 384, 2), full_s13)
        assert torch.equal(torch.cat(s2_parts, dim=2), full_s2)
        for rate in ("k2", "p25", "k3", "k4"):
            assert torch.equal(torch.cat(w13_parts[rate], dim=3), full[f"w13_trellis_{rate}"])
            assert torch.equal(torch.cat(w2_parts[rate], dim=1), full[f"w2_trellis_{rate}"])

    with pytest.raises(ValueError, match="invalid target TP geometry"):
        reshard_tp2_layer(t0, m0, t1, m1, target_world_size=3, target_rank=3, layer=0)


def _reference_pack_streams(
    tensors: dict[str, torch.Tensor],
    rate_order: tuple[str, ...] = ("k2", "p25", "k3", "k4"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference byte layout matching b12x pack_per_expert_streams_cpu for w13_stream and w2_stream."""
    w13_parts: list[torch.Tensor] = []
    w2_parts: list[torch.Tensor] = []
    for rate in rate_order:
        k13 = f"w13_trellis_{rate}"
        if k13 not in tensors:
            continue
        w13 = tensors[k13].contiguous()
        w2 = tensors[f"w2_trellis_{rate}"].contiguous()
        w13_parts.append(w13[0].contiguous().view(torch.uint8).reshape(-1))
        w13_parts.append(w13[1].contiguous().view(torch.uint8).reshape(-1))
        w2_parts.append(w2.contiguous().view(torch.uint8).reshape(-1))
    return torch.cat(w13_parts, dim=0), torch.cat(w2_parts, dim=0)


def _verify_3d_periodic_disjointness_and_scatter(
    specs,
    alloc_buffers: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Check Helios two-stage 3D periodic disjointness on Ignition StridedInitializerSpecs & simulate scatter."""
    alloc_ranges = {
        name: (int(buf.data_ptr()), int(buf.numel() * buf.element_size()))
        for name, buf in alloc_buffers.items()
    }

    def _owner_and_offset(addr: int) -> tuple[str, int]:
        for name, (base, size) in alloc_ranges.items():
            if base <= addr < base + size:
                return name, addr - base
        raise AssertionError(f"strided field address {addr:#x} outside known allocations")

    for alloc_name, (_base_ptr, total_bytes) in alloc_ranges.items():
        by_stage1: dict[tuple[int, int, int, int], list[tuple[int, int]]] = {}
        for sp in specs:
            for fld in sp.fields:
                owner, dest_off = _owner_and_offset(fld.address)
                if owner != alloc_name:
                    continue
                if fld.inner_count <= 1:
                    assert fld.inner_source_stride == 0 and fld.inner_destination_stride == 0
                else:
                    assert fld.nbytes <= fld.inner_destination_stride
                key = (sp.record_count, fld.destination_stride, fld.inner_count, fld.inner_destination_stride)
                by_stage1.setdefault(key, []).append((dest_off, fld.nbytes))

        envelopes: list[tuple[int, int]] = []
        for (outer_count, outer_stride, inner_count, inner_stride), items in by_stage1.items():
            items.sort()
            clusters: list[list[tuple[int, int]]] = []
            for off, nb in items:
                if not clusters or (off - clusters[-1][0][0]) >= outer_stride:
                    clusters.append([(off, nb)])
                else:
                    clusters[-1].append((off, nb))
            for cl in clusters:
                base = cl[0][0]
                phases = [(off - base, off - base + nb) for off, nb in cl]
                for a, b in zip(phases, phases[1:]):
                    assert a[1] <= b[0], f"overlapping inner phases in {alloc_name}: {a} vs {b}"
                phase_end = phases[-1][1]
                if inner_count > 1:
                    assert phase_end <= inner_stride, f"inner phase exceeds stride: {phase_end} > {inner_stride}"
                    span = (inner_count - 1) * inner_stride + phase_end
                else:
                    span = phase_end
                assert span <= outer_stride, f"inner cluster exceeds outer stride: {span} > {outer_stride}"
                env_end = base + (outer_count - 1) * outer_stride + span
                assert 0 <= base < env_end <= total_bytes
                envelopes.append((base, env_end))
        envelopes.sort()
        for a, b in zip(envelopes, envelopes[1:]):
            assert a[1] <= b[0], f"overlapping outer envelopes in {alloc_name}: {a} vs {b}"

    # Simulate exact byte-level 2D/3D DMA scatter from on-disk segment files and prove 100% single-write coverage.
    out = {k: torch.zeros((sz,), dtype=torch.uint8) for k, (_ptr, sz) in alloc_ranges.items()}
    written = {k: torch.zeros((sz,), dtype=torch.int32) for k, (_ptr, sz) in alloc_ranges.items()}
    file_cache: dict[str, torch.Tensor] = {}
    for sp in specs:
        blob = file_cache.get(sp.source_path)
        if blob is None:
            blob = torch.frombuffer(bytearray(Path(sp.source_path).read_bytes()), dtype=torch.uint8)
            file_cache[sp.source_path] = blob
        for rec in range(sp.record_count):
            rec_src_base = sp.source_offset + rec * sp.record_stride
            for fld in sp.fields:
                owner, dest_off = _owner_and_offset(fld.address)
                dst_buf = out[owner]
                cov_buf = written[owner]
                ic = max(1, fld.inner_count)
                for ii in range(ic):
                    s0 = rec_src_base + fld.source_offset + ii * fld.inner_source_stride
                    d0 = dest_off + rec * fld.destination_stride + ii * fld.inner_destination_stride
                    dst_buf[d0 : d0 + fld.nbytes] = blob[s0 : s0 + fld.nbytes]
                    cov_buf[d0 : d0 + fld.nbytes] += 1
    for alloc_name, cov_buf in written.items():
        assert bool((cov_buf == 1).all().item()), f"{alloc_name} was not written exactly once per byte"
    return out


@pytest.mark.parametrize(
    ("lcm_shards", "target_tps"),
    [
        (2, (1, 2)),
        (6, (1, 2, 3, 6)),
        (12, (1, 2, 3, 4, 6)),
    ],
)
def test_trellismx_lcm_3d_strided_scatter_and_disjointness_roundtrip(tmp_path, lcm_shards, target_tps):
    """Canonical M-shard TrellisMX atoms reassemble bit-exact w13/w2 via real StridedInitializerSpecs across TPs."""
    from hyperflare_recipes.components.tiered_moe_offload import TieredExpertExtentPacker, TieredMoeConfig
    from safetensors import safe_open

    # H=1024 (64 K-tiles), I_global=768 (48 N-tiles): exact 4 KiB alignment at M=2, 6, 12 across all 4 rates!
    hidden = 1024
    global_inter = 768
    local2 = global_inter // 2
    experts = 6
    _write_synthetic_sidecar_dir(
        tmp_path / "ckpt", tp_size=2, num_layers=1, experts=experts, hidden=hidden, local_inter=local2
    )

    r0_path = tmp_path / "ckpt" / "trellismx_tp2" / "layer-000-rank-0.safetensors"
    r1_path = tmp_path / "ckpt" / "trellismx_tp2" / "layer-000-rank-1.safetensors"
    with safe_open(str(r0_path), framework="pt", device="cpu") as f0:
        m0, t0 = dict(f0.metadata() or {}), {k: f0.get_tensor(k) for k in f0.keys()}
    with safe_open(str(r1_path), framework="pt", device="cpu") as f1:
        m1, t1 = dict(f1.metadata() or {}), {k: f1.get_tensor(k) for k in f1.keys()}

    # Pack canonical shards directly from TP=2 ranks AND from TP=1 merged layer -> must be byte-identical!
    s0, layout0 = pack_trellismx_lcm_atoms(t0, m0, lcm_shards=lcm_shards, align_bytes=4096)
    s1, layout1 = pack_trellismx_lcm_atoms(t1, m1, lcm_shards=lcm_shards, align_bytes=4096)
    assert layout0 == layout1
    tp2_shards = {**s0, **s1}
    assert set(tp2_shards.keys()) == set(range(lcm_shards))

    full_t, full_m = reshard_tp2_layer(t0, m0, t1, m1, target_world_size=1, target_rank=0, layer=0)
    full_shards, full_layout = pack_trellismx_lcm_atoms(full_t, full_m, lcm_shards=lcm_shards, align_bytes=4096)
    assert full_layout == layout0
    for sid in range(lcm_shards):
        assert torch.equal(tp2_shards[sid], full_shards[sid])

    # Reassemble every target TP & every rank via REAL TieredExpertExtentPacker.build_strided_initializers()!
    shared_dir = tmp_path / f"shared_m{lcm_shards}"
    manifest_sha = "cafebabe" * 8
    for ws in target_tps:
        local_w = global_inter // ws
        for rank in range(ws):
            ref_t, ref_m = reshard_tp2_layer(t0, m0, t1, m1, target_world_size=ws, target_rank=rank, layer=0)
            prep, p8_rt = _make_fake_resident_trellis_prepared(
                ref_t, ref_m, hidden=hidden, local_inter=local_w, manifest_sha256=manifest_sha
            )
            cfg = TieredMoeConfig(
                num_layers=1,
                num_experts=experts,
                hidden_size=hidden,
                intermediate_size=local_w,
                top_k=2,
                extents_dir=shared_dir / f"tp{ws}_rank{rank}",
                shared_base_dir=shared_dir,
                predictor_mode="none",
                rank=rank,
                world_size=ws,
                lcm_shards=lcm_shards,
            )
            packer = TieredExpertExtentPacker(cfg, lcm_shards=lcm_shards)
            packer.attach_resident_layer(0, prep)
            specs = packer.build_strided_initializers()
            reconstructed = _verify_3d_periodic_disjointness_and_scatter(
                specs,
                {"w13_stream": p8_rt.w13_stream, "w2_stream": p8_rt.w2_stream},
            )
            assert torch.equal(reconstructed["w13_stream"], p8_rt.w13_stream.view(torch.uint8).reshape(-1))
            assert torch.equal(reconstructed["w2_stream"], p8_rt.w2_stream.view(torch.uint8).reshape(-1))
            packer.close()


def _reference_unpack_trellismx_cuh(
    raw_atoms: torch.Tensor,
    *,
    atoms_per_expert: int,
    hidden_size: int,
) -> torch.Tensor:
    """Bit-exact Python equivalent of ``unpack_trellismx_slot_range`` in ``csrc/unpack_trellismx.cuh``."""
    C = atoms_per_expert
    total_bytes = int(raw_atoms.numel())
    assert total_bytes % (3 * C) == 0
    atom_bytes = total_bytes // C
    half_atom_bytes = atom_bytes // 3
    half_local_bytes = C * half_atom_bytes
    k_tiles = hidden_size // 16
    assert half_atom_bytes % k_tiles == 0
    row_bytes = half_atom_bytes // k_tiles

    dst = torch.empty((total_bytes,), dtype=torch.uint8)
    for c in range(C):
        atom_src = raw_atoms[c * atom_bytes : (c + 1) * atom_bytes]
        g_src = atom_src[0:half_atom_bytes]
        u_src = atom_src[half_atom_bytes : 2 * half_atom_bytes]
        d_src = atom_src[2 * half_atom_bytes : 3 * half_atom_bytes]
        for k in range(k_tiles):
            s0 = k * row_bytes
            d0 = (k * C + c) * row_bytes
            dst[d0 : d0 + row_bytes] = g_src[s0 : s0 + row_bytes]
            dst[half_local_bytes + d0 : half_local_bytes + d0 + row_bytes] = u_src[s0 : s0 + row_bytes]
        dst[2 * half_local_bytes + c * half_atom_bytes : 2 * half_local_bytes + (c + 1) * half_atom_bytes] = d_src
    return dst


@pytest.mark.parametrize("lcm_shards", [2, 3, 4, 6, 12])
def test_unpack_trellismx_cuh_formula_matches_canonical_p8_layout(tmp_path, lcm_shards):
    """Verify ``unpack_trellismx.cuh`` de-interleave reproduces exact P8 direct-pool slabs across all rates."""
    from safetensors import safe_open

    hidden, global_inter, experts = 1024, 768, 4
    _write_synthetic_sidecar_dir(
        tmp_path, tp_size=2, num_layers=1, experts=experts, hidden=hidden, local_inter=global_inter // 2, seed=41
    )
    with safe_open(str(tmp_path / "trellismx_tp2" / "layer-000-rank-0.safetensors"), framework="pt", device="cpu") as f0:
        m0, t0 = dict(f0.metadata() or {}), {k: f0.get_tensor(k) for k in f0.keys()}
    with safe_open(str(tmp_path / "trellismx_tp2" / "layer-000-rank-1.safetensors"), framework="pt", device="cpu") as f1:
        m1, t1 = dict(f1.metadata() or {}), {k: f1.get_tensor(k) for k in f1.keys()}

    full_t, full_m = reshard_tp2_layer(t0, m0, t1, m1, target_world_size=1, target_rank=0, layer=0)
    shards, rate_layout = pack_trellismx_lcm_atoms(full_t, full_m, lcm_shards=lcm_shards, align_bytes=4096)

    for rate, (src_off, atom_bytes, count) in rate_layout.items():
        assert count == 1
        raw_concat = torch.cat([shards[c][src_off : src_off + atom_bytes] for c in range(lcm_shards)], dim=0)
        unpacked = _reference_unpack_trellismx_cuh(
            raw_concat, atoms_per_expert=lcm_shards, hidden_size=hidden
        )
        # Direct-pool P8 single-expert layout: [gate_expert | up_expert | down_expert].
        w13 = full_t[f"w13_trellis_{rate}"].contiguous()
        w2 = full_t[f"w2_trellis_{rate}"].contiguous()
        expected = torch.cat(
            (
                w13[0, 0].contiguous().view(torch.uint8).reshape(-1),
                w13[1, 0].contiguous().view(torch.uint8).reshape(-1),
                w2[0].contiguous().view(torch.uint8).reshape(-1),
            ),
            dim=0,
        )
        assert torch.equal(unpacked, expected), f"mismatch for M={lcm_shards} rate={rate}"


def _make_fake_resident_trellis_prepared(
    tensors: dict[str, torch.Tensor],
    meta: dict[str, str],
    *,
    hidden: int,
    local_inter: int,
    manifest_sha256: str = "",
):
    """Build a CPU-only synthetic resident TrellisMX PreparedExperts for canonical packer / annotation tests."""
    rate_set = tuple(r.strip() for r in meta["rate_set"].split(",") if r.strip())
    w13_u8, w2_u8 = _reference_pack_streams(tensors, rate_order=rate_set)
    w13_stream = w13_u8.view(torch.int32).contiguous()
    w2_stream = w2_u8.view(torch.int32).contiguous()
    E = int(meta["num_experts"])
    p8_rt = SimpleNamespace(
        experts=E,
        hidden=hidden,
        intermediate=local_inter,
        rate_set=rate_set,
        sidecar_manifest_sha256=manifest_sha256,
        w13_stream=w13_stream,
        w2_stream=w2_stream,
        w13_sfb=torch.zeros((E * 16,), dtype=torch.int32),
        w2_sfb=torch.zeros((E * 16,), dtype=torch.int32),
        w13_scale_mx=torch.zeros((E * 16,), dtype=torch.int32),
        w2_scale_mx=torch.zeros((E * 16,), dtype=torch.int32),
        scale_component_packed=torch.zeros((E * 32,), dtype=torch.uint8),
        w13_csf_payload=SimpleNamespace(storage=torch.zeros((E * 64,), dtype=torch.uint8)),
        w2_csf_payload=SimpleNamespace(storage=torch.zeros((E * 64,), dtype=torch.uint8)),
        ones=torch.ones((16,), dtype=torch.float32),
        expert_rate=tensors["expert_rate_u8"].to(torch.int32).contiguous(),
        expert_rate_u8=tensors["expert_rate_u8"].contiguous(),
        expert_slot_u16=tensors["expert_slot_u16"].contiguous(),
        w13_expert_base=torch.zeros((E,), dtype=torch.int64),
        w2_expert_base=torch.zeros((E,), dtype=torch.int64),
        w13_expert_base_upload=torch.zeros((E,), dtype=torch.int64),
        sentinel=torch.zeros((4,), dtype=torch.int32),
        zero_lut=torch.zeros((4,), dtype=torch.int32),
        zero_rotation=torch.zeros((4,), dtype=torch.float16),
        gate_up_suh_fp16=tensors["gate_up_suh_fp16"].contiguous(),
        down_svh_fp16=tensors["down_svh_fp16"].contiguous(),
        intermediate_scales_fp16=tensors["intermediate_scales_fp16"].contiguous(),
    )
    impl = SimpleNamespace(
        w1_fp4=w13_stream,
        w2_fp4=w2_stream,
        w1_blockscale=p8_rt.w13_sfb,
        w2_blockscale=p8_rt.w2_sfb,
        a1_gscale=torch.ones((E,), dtype=torch.float32),
        w1_alphas=torch.ones((E,), dtype=torch.float32),
        a2_gscale=torch.ones((E,), dtype=torch.float32),
        w2_alphas=torch.ones((E,), dtype=torch.float32),
        nvfp4_csf=None,
        mxfp4_csf=None,
        mxfp4_csf_inline=None,
        representation=None,
    )
    return SimpleNamespace(_impl=impl, _trellismx_p8_runtime=p8_rt), p8_rt


def test_canonical_trellismx_packer_cross_tp_atoms_and_strided_initializers(tmp_path, monkeypatch):
    """Verify resident + offload TieredExpertExtentPacker canonical TrellisMX LCM atom sharing and 3D init."""
    import struct
    import sys

    from hyperflare_recipes.components.tiered_moe_offload import (
        OffloadedTrellisLayer,
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TrellisSlabLayout,
    )

    hidden, global_inter, experts, layers = 1024, 768, 6, 2
    lcm_shards = 6
    _write_synthetic_sidecar_dir(
        tmp_path / "ckpt", tp_size=2, num_layers=layers, experts=experts, hidden=hidden, local_inter=global_inter // 2,
    )
    shared_dir = tmp_path / "shared_extents"

    # 1. Resident TP=2 ranks 0 and 1 write all 6 canonical atom segment files + emit 2D/3D StridedInitializerSpecs.
    src_tp2 = resolve_trellismx_source(tmp_path / "ckpt", world_size=2, num_layers=layers)
    assert src_tp2 is not None
    tp2_specs_by_rank = {}
    tp2_streams_by_rank = {}
    for rank in range(2):
        cfg = TieredMoeConfig(
            num_layers=layers,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size=global_inter // 2,
            top_k=2,
            extents_dir=shared_dir / f"tp2_rank{rank}",
            shared_base_dir=shared_dir,
            predictor_mode="none",
            rank=rank,
            world_size=2,
            lcm_shards=lcm_shards,
        )
        packer = TieredExpertExtentPacker(cfg, lcm_shards=lcm_shards)
        layer_streams = []
        for layer_idx in range(layers):
            t_l, m_l = load_trellismx_layer_payload(src_tp2, layer=layer_idx, rank=rank)
            prep, p8_rt = _make_fake_resident_trellis_prepared(
                t_l, m_l, hidden=hidden, local_inter=global_inter // 2, manifest_sha256=src_tp2.manifest_sha256
            )
            packer.attach_resident_layer(layer_idx, prep)
            layer_streams.append((p8_rt.w13_stream, p8_rt.w2_stream))
        assert packer.uses_canonical_trellis_atoms is True
        assert packer.uses_canonical_atoms is False
        assert len(packer.resident_zero_ranges()) == 2 * layers
        specs = packer.build_strided_initializers()
        assert len(specs) > 0
        assert all(sp.payload_name.startswith("shard-") for sp in specs)
        assert any(fld.inner_count == hidden // 16 for sp in specs for fld in sp.fields)
        tp2_specs_by_rank[rank] = specs
        tp2_streams_by_rank[rank] = layer_streams
        packer.close()

    # Verify all 6 canonical atom segment files exist on disk under shared_dir/canonical_trellismx_atoms/.
    for c in range(lcm_shards):
        seg_file = shared_dir / "canonical_trellismx_atoms" / f"atom_{c:02d}_seg_000.bin"
        assert seg_file.is_file() and seg_file.stat().st_size > 0
        assert (shared_dir / "canonical_trellismx_atoms" / f"atom_{c:02d}.manifest.json").is_file()

    # Simulate exact 2D/3D StridedInitializerSpec scatter from the on-disk atom files back into w13/w2 streams!
    for rank in range(2):
        addr_to_buf: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for w13_s, w2_s in tp2_streams_by_rank[rank]:
            for buf in (w13_s, w2_s):
                addr_to_buf[int(buf.data_ptr())] = (buf.view(torch.uint8).reshape(-1), torch.zeros((buf.nbytes,), dtype=torch.uint8))
        for sp in tp2_specs_by_rank[rank]:
            raw_seg = torch.frombuffer(bytearray(Path(sp.source_path).read_bytes()), dtype=torch.uint8)
            for rec in range(sp.record_count):
                rec_src = sp.source_offset + rec * sp.record_stride
                for fld in sp.fields:
                    owner_ptr = next(
                        ptr for ptr, (ref_u8, _) in addr_to_buf.items()
                        if ptr <= fld.address < ptr + ref_u8.numel()
                    )
                    _, dst_u8 = addr_to_buf[owner_ptr]
                    dst_base = fld.address - owner_ptr
                    ic = max(1, fld.inner_count)
                    for ii in range(ic):
                        s0 = rec_src + fld.source_offset + ii * fld.inner_source_stride
                        d0 = dst_base + rec * fld.destination_stride + ii * fld.inner_destination_stride
                        dst_u8[d0 : d0 + fld.nbytes] = raw_seg[s0 : s0 + fld.nbytes]
        for ref_u8, dst_u8 in addr_to_buf.values():
            assert torch.equal(dst_u8, ref_u8)

    # 2. Offload TP=1 & TP=3 reuse the EXACT same 6 canonical atom files written by TP=2 with zero weight rewrite,
    #    driving ingest_trellismx_layer with the real 2-arg partial(load_trellismx_layer_payload, ...) loader!
    from dataclasses import dataclass as _dataclass

    @_dataclass(frozen=True)
    class _StubCsfPayload:
        storage: torch.Tensor

    class _StubP8NativeTPMoE:
        def __init__(self, source, *, layer, tp_rank, world_size, device, topk, hidden, intermediate, swiglu_limit, options, external_stream_pool=None):
            E = int(source.metadata["num_experts"])
            self.experts = E
            self.hidden = hidden
            self.intermediate = intermediate
            self.external_stream_pool = external_stream_pool
            self.w13_csf_payload = _StubCsfPayload(storage=torch.zeros((E * 16,), dtype=torch.uint8))
            self.w2_csf_payload = _StubCsfPayload(storage=torch.zeros((E * 16,), dtype=torch.uint8))
            self.w13_sfb = self.w13_csf_payload.storage.view(torch.int32)
            self.w2_sfb = self.w2_csf_payload.storage.view(torch.int32)
            self.w13_scale_mx = self.w13_sfb
            self.w2_scale_mx = self.w2_sfb
            self.scale_component_packed = torch.zeros((E * 16,), dtype=torch.uint8)
            self.ones = torch.ones((8,), dtype=torch.float32)
            self.expert_rate = source.tensors["expert_rate_u8"].to(torch.int32).contiguous()
            self.w13_expert_base = torch.zeros((E,), dtype=torch.int64)
            self.w2_expert_base = torch.zeros((E,), dtype=torch.int64)
            self.w13_expert_base_upload = torch.zeros((E,), dtype=torch.int64)
            self.sentinel = torch.zeros((4,), dtype=torch.int32)
            self.zero_lut = torch.zeros((4,), dtype=torch.int32)
            self.zero_rotation = torch.zeros((4,), dtype=torch.float16)

    class _StubP8TensorSource:
        def __init__(self, tensors, metadata):
            self.tensors = tensors
            self.metadata = metadata

    stub_mod = SimpleNamespace(P8NativeTPMoE=_StubP8NativeTPMoE, P8TensorSource=_StubP8TensorSource)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8_runtime", stub_mod)

    src_tp1 = resolve_trellismx_source(tmp_path / "ckpt", world_size=1, num_layers=layers)
    assert src_tp1 is not None
    cfg_tp1 = TieredMoeConfig(
        num_layers=layers,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=global_inter,
        top_k=2,
        extents_dir=shared_dir / "tp1_rank0",
        shared_base_dir=shared_dir,
        predictor_mode="none",
        rank=0,
        world_size=1,
        lcm_shards=lcm_shards,
    )
    packer_tp1 = TieredExpertExtentPacker(cfg_tp1, lcm_shards=lcm_shards)
    real_loader_tp1 = partial(load_trellismx_layer_payload, src_tp1, rank=0)
    stream_flags: list[bool] = []

    def _tracking_loader(layer_idx: int, load_streams: bool = True):
        stream_flags.append(load_streams)
        return real_loader_tp1(layer_idx, load_streams)

    off_layers = [
        packer_tp1.ingest_trellismx_layer(
            layer_idx,
            _tracking_loader,
            global_intermediate_size=global_inter,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256=src_tp1.manifest_sha256,
            options=None,
        )
        for layer_idx in range(layers)
    ]
    assert all(isinstance(lay, OffloadedTrellisLayer) for lay in off_layers)
    # Single shared placeholder dummy_pool across all ingested layers (never 40x 32 MiB transient copies!).
    assert len({id(lay.p8_runtime.external_stream_pool) for lay in off_layers}) == 1
    # Layer 0 reads streams for spot-verification against existing canonical atoms; Layer 1 skips reading stream banks!
    assert stream_flags == [True, False]
    dir_path, seg_paths, layout = packer_tp1.finalize()
    assert isinstance(layout, TrellisSlabLayout)
    assert layout.lcm_shards == lcm_shards
    assert layout.atoms_per_expert == lcm_shards
    assert len(seg_paths) == lcm_shards
    assert packer_tp1.segment_names == tuple(f"shard-{c:02d}/extents-experts-seg-000" for c in range(lcm_shards))
    # Directory holds L * E * C entries (24 bytes each), and every extent unpacks cleanly into the exact TP=1 P8 slab!
    raw_dir = dir_path.read_bytes()
    assert len(raw_dir) == layers * experts * lcm_shards * 24
    seg_bytes_list = [p.read_bytes() for p in seg_paths]
    for layer_idx in range(layers):
        ref_t, _ = load_trellismx_layer_payload(src_tp1, layer=layer_idx, rank=0)
        rates = ref_t["expert_rate_u8"].tolist()
        slots = ref_t["expert_slot_u16"].tolist()
        code_to_rate = {0: "k2", 1: "p25", 2: "k3", 3: "k4"}
        for e in range(experts):
            atom_chunks = []
            for c in range(lcm_shards):
                idx = (layer_idx * experts + e) * lcm_shards + c
                seg_idx, _pad, rel_off, nbytes = struct.unpack_from("<IIQQ", raw_dir, idx * 24)
                assert seg_idx == c
                atom_chunks.append(torch.frombuffer(bytearray(seg_bytes_list[seg_idx][rel_off : rel_off + nbytes]), dtype=torch.uint8))
            unpacked = _reference_unpack_trellismx_cuh(
                torch.cat(atom_chunks, dim=0), atoms_per_expert=lcm_shards, hidden_size=hidden
            )
            rname = code_to_rate[rates[e]]
            slot_j = slots[e]
            w13_r = ref_t[f"w13_trellis_{rname}"].contiguous()
            w2_r = ref_t[f"w2_trellis_{rname}"].contiguous()
            expected = torch.cat(
                (
                    w13_r[0, slot_j].contiguous().view(torch.uint8).reshape(-1),
                    w13_r[1, slot_j].contiguous().view(torch.uint8).reshape(-1),
                    w2_r[slot_j].contiguous().view(torch.uint8).reshape(-1),
                ),
                dim=0,
            )
            assert torch.equal(unpacked, expected)
    packer_tp1.close()

    # 2b. Offload TP=3 (M=6, C=2) reuses the exact same canonical atoms via real partial(load_trellismx_layer_payload, ...).
    src_tp3 = resolve_trellismx_source(tmp_path / "ckpt", world_size=3, num_layers=layers)
    assert src_tp3 is not None
    cfg_tp3 = TieredMoeConfig(
        num_layers=layers,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=global_inter // 3,
        top_k=2,
        extents_dir=shared_dir / "tp3_rank1",
        shared_base_dir=shared_dir,
        predictor_mode="none",
        rank=1,
        world_size=3,
        lcm_shards=lcm_shards,
    )
    packer_tp3 = TieredExpertExtentPacker(cfg_tp3, lcm_shards=lcm_shards)
    for layer_idx in range(layers):
        packer_tp3.ingest_trellismx_layer(
            layer_idx,
            partial(load_trellismx_layer_payload, src_tp3, rank=1),
            global_intermediate_size=global_inter,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256=src_tp3.manifest_sha256,
            options=None,
        )
    _, segs_tp3, lay_tp3 = packer_tp3.finalize()
    assert isinstance(lay_tp3, TrellisSlabLayout) and lay_tp3.atoms_per_expert == 2 and len(segs_tp3) == 2
    assert packer_tp3.segment_names == ("shard-02/extents-experts-seg-000", "shard-03/extents-experts-seg-000")
    packer_tp3.close()

    # 2c. Standalone offload (lcm_shards=None) and unified --tp 1,2 (M=2) fresh-write + reuse with real partial loader.
    standalone_dir = tmp_path / "standalone_tp1"
    cfg_sa = TieredMoeConfig(
        num_layers=layers,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=global_inter,
        top_k=2,
        extents_dir=standalone_dir,
        predictor_mode="none",
        rank=0,
        world_size=1,
    )
    packer_sa = TieredExpertExtentPacker(cfg_sa)
    for layer_idx in range(layers):
        packer_sa.ingest_trellismx_layer(
            layer_idx,
            partial(load_trellismx_layer_payload, src_tp1, rank=0),
            global_intermediate_size=global_inter,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256=src_tp1.manifest_sha256,
            options=None,
        )
    _, _, lay_sa = packer_sa.finalize()
    assert isinstance(lay_sa, TrellisSlabLayout) and lay_sa.lcm_shards == 0
    packer_sa.close()

    # Second standalone ingest reuses existing extents and skips loading streams on layer 1.
    sa_flags: list[bool] = []
    packer_sa2 = TieredExpertExtentPacker(cfg_sa)
    for layer_idx in range(layers):
        packer_sa2.ingest_trellismx_layer(
            layer_idx,
            lambda li, ls=True: (sa_flags.append(ls), load_trellismx_layer_payload(src_tp1, li, ls, rank=0))[1],
            global_intermediate_size=global_inter,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256=src_tp1.manifest_sha256,
            options=None,
        )
    assert packer_sa2._reuse_existing is True
    assert sa_flags == [True, False]
    packer_sa2.finalize()
    packer_sa2.close()

    # Unified --tp 1,2 --enable-offload (M=2): TP=1 writes atoms 0 & 1, then TP=2 ranks 0 & 1 reuse them directly!
    m2_dir = tmp_path / "unified_m2"
    cfg_m2_tp1 = TieredMoeConfig(
        num_layers=layers, num_experts=experts, hidden_size=hidden, intermediate_size=global_inter,
        top_k=2, extents_dir=m2_dir / "tp1_rank0", shared_base_dir=m2_dir, predictor_mode="none",
        rank=0, world_size=1, lcm_shards=2,
    )
    p_m2_1 = TieredExpertExtentPacker(cfg_m2_tp1, lcm_shards=2)
    for layer_idx in range(layers):
        p_m2_1.ingest_trellismx_layer(
            layer_idx,
            partial(load_trellismx_layer_payload, src_tp1, rank=0),
            global_intermediate_size=global_inter, swiglu_limit=10.0, device=torch.device("cpu"),
            manifest_sha256=src_tp1.manifest_sha256, options=None,
        )
    _, segs_m2_1, lay_m2_1 = p_m2_1.finalize()
    assert isinstance(lay_m2_1, TrellisSlabLayout) and lay_m2_1.atoms_per_expert == 2 and len(segs_m2_1) == 2
    p_m2_1.close()

    for r in range(2):
        cfg_m2_tp2 = TieredMoeConfig(
            num_layers=layers, num_experts=experts, hidden_size=hidden, intermediate_size=global_inter // 2,
            top_k=2, extents_dir=m2_dir / f"tp2_rank{r}", shared_base_dir=m2_dir, predictor_mode="none",
            rank=r, world_size=2, lcm_shards=2,
        )
        p_m2_2 = TieredExpertExtentPacker(cfg_m2_tp2, lcm_shards=2)
        m2_flags: list[bool] = []
        for layer_idx in range(layers):
            p_m2_2.ingest_trellismx_layer(
                layer_idx,
                lambda li, ls=True, r=r: (m2_flags.append(ls), load_trellismx_layer_payload(src_tp2, li, ls, rank=r))[1],
                global_intermediate_size=global_inter, swiglu_limit=10.0, device=torch.device("cpu"),
                manifest_sha256=src_tp2.manifest_sha256, options=None,
            )
        assert m2_flags == [True, False]
        _, segs_m2_2, lay_m2_2 = p_m2_2.finalize()
        assert isinstance(lay_m2_2, TrellisSlabLayout) and lay_m2_2.atoms_per_expert == 1 and len(segs_m2_2) == 1
        assert segs_m2_2[0] == segs_m2_1[r]
        p_m2_2.close()

    # 3. Corrupted canonical atom file fails closed during spot verification.
    corrupt_path = shared_dir / "canonical_trellismx_atoms" / "atom_00_seg_000.bin"
    raw = bytearray(corrupt_path.read_bytes())
    raw[0] ^= 0xFF
    corrupt_path.write_bytes(bytes(raw))
    packer_bad = TieredExpertExtentPacker(cfg_tp1, lcm_shards=lcm_shards)
    with pytest.raises(ValueError, match="does not match"):
        packer_bad.ingest_trellismx_layer(
            0,
            real_loader_tp1,
            global_intermediate_size=global_inter,
            swiglu_limit=10.0,
            device=torch.device("cpu"),
            manifest_sha256=src_tp1.manifest_sha256,
            options=None,
        )
    packer_bad.close()


def test_annotate_deepseek41_weights_trellismx_offloaded_and_resident(tmp_path):
    """Verify LCM weight annotations on both OffloadedTrellisLayer and resident TrellisMX P8 layers."""
    from hyperflare_recipes.components.tiered_moe_offload import OffloadedTrellisLayer
    from hyperflare_recipes.recipes.deepseek41.weights import (
        ExpertWeights,
        LayerWeights,
        ModelWeights,
        annotate_deepseek41_weights,
    )
    from ignition.preparation.rebuild_manifest import Opaque, Partitioned, Replicated, lookup_partition

    hidden, global_inter, experts, world_size, lcm_shards = 128, 384, 4, 2, 12
    local_inter = global_inter // world_size
    _write_synthetic_sidecar_dir(
        tmp_path, tp_size=2, num_layers=1, experts=experts, hidden=hidden, local_inter=local_inter
    )
    src_tp2 = resolve_trellismx_source(tmp_path, world_size=2, num_layers=1)
    assert src_tp2 is not None
    t0, m0 = load_trellismx_layer_payload(src_tp2, layer=0, rank=0)
    resident_prep, resident_p8 = _make_fake_resident_trellis_prepared(t0, m0, hidden=hidden, local_inter=local_inter)

    off_layer = OffloadedTrellisLayer(
        w13_sfb=torch.zeros((16,), dtype=torch.int32),
        w2_sfb=torch.zeros((16,), dtype=torch.int32),
        scale_component_packed=torch.zeros((32,), dtype=torch.uint8),
        ones=torch.ones((8,), dtype=torch.float32),
        expert_rate=torch.zeros((experts,), dtype=torch.int32),
        sentinel=torch.zeros((4,), dtype=torch.int32),
        zero_lut=torch.zeros((4,), dtype=torch.int32),
        zero_rotation=torch.zeros((4,), dtype=torch.float16),
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=local_inter,
        global_intermediate_size=global_inter,
        top_k=2,
        swiglu_limit=10.0,
        layer=0,
    )

    def _fake_mxfp8(rows: int, cols: int):
        return SimpleNamespace(
            values=torch.zeros((rows, cols), dtype=torch.uint8),
            scale_rows=torch.zeros((1, rows, cols // 32), dtype=torch.uint8),
            scale_mma=torch.zeros((32, 4, max(1, rows // 128), 4, max(1, cols // 128), 1), dtype=torch.uint8),
            in_features=cols,
            padded_in_features=cols,
        )

    def _build_weights(experts_obj):
        attn = {
            "qkv_a": torch.zeros((16, hidden), dtype=torch.bfloat16),
            "q_b": _fake_mxfp8(128, hidden),
            "output": SimpleNamespace(
                groups=6,
                wo_a=SimpleNamespace(
                    values=torch.zeros((6, 16, 16), dtype=torch.uint8),
                    scale_rows=None,
                    scale_mma=torch.zeros((6, 16), dtype=torch.uint8),
                ),
                wo_b=_fake_mxfp8(hidden, 6 * 32),
            ),
            "q_norm": torch.ones((16,), dtype=torch.bfloat16),
            "kv_norm": torch.ones((16,), dtype=torch.bfloat16),
            "sink": torch.zeros((6,), dtype=torch.float32),
        }
        shared = SimpleNamespace(
            gate_up=_fake_mxfp8(2 * local_inter, hidden),
            down=_fake_mxfp8(hidden, local_inter),
        )
        ew = ExpertWeights(
            router=torch.zeros((experts, hidden), dtype=torch.bfloat16),
            correction=torch.zeros((experts,), dtype=torch.float32),
            experts=experts_obj,
            shared=shared,
        )
        cfg = SimpleNamespace(
            text={
                "vocab_size": 768 * 2,
                "o_groups": 12,
                "o_lora_rank": 32,
                "moe_intermediate_size": global_inter,
                "n_routed_experts": experts,
                "hidden_size": hidden,
            }
        )
        return ModelWeights(
            config=cfg,
            shard=SimpleNamespace(rank=0, world_size=world_size),
            embedding=torch.zeros((16, hidden), dtype=torch.bfloat16),
            norm=torch.ones((hidden,), dtype=torch.bfloat16),
            head=torch.zeros((768, hidden), dtype=torch.bfloat16),
            layers=(LayerWeights(attn, ew, {"attn_norm.weight": torch.ones((hidden,))}, None),),
            draft=None,
            allocated_bytes=0,
        )

    # Offloaded TrellisMX: TP-sharded inline-CSF scales & coupled vector stay Opaque; replicated tables stay Replicated.
    annotate_deepseek41_weights(_build_weights(off_layer), lcm_shards=lcm_shards)
    assert isinstance(lookup_partition(off_layer.w13_sfb), Opaque)
    assert isinstance(lookup_partition(off_layer.w2_sfb), Opaque)
    assert isinstance(lookup_partition(off_layer.scale_component_packed), Opaque)
    for t in (off_layer.ones, off_layer.expert_rate, off_layer.sentinel, off_layer.zero_lut, off_layer.zero_rotation):
        assert isinstance(lookup_partition(t), Replicated)

    # Resident TrellisMX: streams & inline-CSF scales are Opaque, rotations/rates/unit scales Replicated,
    # and unaliased intermediate_scales_fp16 is 2D-Partitioned across LCM shards.
    annotate_deepseek41_weights(_build_weights(resident_prep), lcm_shards=lcm_shards)
    for t in (
        resident_p8.w13_stream,
        resident_p8.w2_stream,
        resident_p8.w13_sfb,
        resident_p8.w2_sfb,
        resident_p8.scale_component_packed,
        resident_p8.w13_csf_payload.storage,
        resident_p8.w2_csf_payload.storage,
    ):
        assert isinstance(lookup_partition(t), Opaque)
    for t in (
        resident_p8.ones,
        resident_p8.expert_rate,
        resident_p8.expert_rate_u8,
        resident_p8.gate_up_suh_fp16,
        resident_p8.down_svh_fp16,
        resident_prep._impl.a1_gscale,
        resident_prep._impl.w1_alphas,
        resident_prep._impl.a2_gscale,
        resident_prep._impl.w2_alphas,
    ):
        assert isinstance(lookup_partition(t), Replicated)
    inter_spec = lookup_partition(resident_p8.intermediate_scales_fp16)
    assert isinstance(inter_spec, Partitioned)
    assert inter_spec.lcm_shards == lcm_shards
    assert len(inter_spec.parts) == lcm_shards // world_size
    assert all(p.outer_rows == experts * 3 for p in inter_spec.parts)


def test_tiered_moe_attachment_identity_fields_separates_trellismx_modes(tmp_path):
    """Ensure AOT forward-cache identity separates standalone vs canonical C=1 vs canonical C>1 TrellisMX vs MXFP4."""
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredMoeAttachment,
        TieredMoeConfig,
        TrellisSlabLayout,
    )
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters

    params = TieredMoeOffloadParameters(enabled=True, predictor_mode="learned", default_predictor_model=TRELLISMX_PREDICTOR_MODEL_TAG)

    def _att(lcm_shards: int | None, layout_obj: object, *, canonical_w4a8: bool = False):
        cfg = TieredMoeConfig(
            num_layers=2, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
            extents_dir=tmp_path / "ext", predictor_mode="learned",
            predictor_weights_path=tmp_path / "pred.safetensors",
            lcm_shards=lcm_shards,
        )
        packer = SimpleNamespace(
            uses_canonical_atoms=canonical_w4a8,
            uses_canonical_trellis_atoms=isinstance(layout_obj, TrellisSlabLayout) and layout_obj.lcm_shards > 1,
            layout=layout_obj if canonical_w4a8 else None,
            trellis_layout=layout_obj if isinstance(layout_obj, TrellisSlabLayout) else None,
        )
        return TieredMoeAttachment(params, cfg, packer=packer)

    id_mxfp4_legacy = _att(None, None).identity_fields()
    id_tmx_standalone = _att(None, TrellisSlabLayout(rate_bytes=(4096, 8192), max_slab_bytes=8192, total_model_bytes=32768, atoms_per_expert=0, lcm_shards=0)).identity_fields()
    id_tmx_canon_c1 = _att(2, TrellisSlabLayout(rate_bytes=(4096, 8192), max_slab_bytes=8192, total_model_bytes=32768, atoms_per_expert=1, lcm_shards=2)).identity_fields()
    id_tmx_canon_c2 = _att(2, TrellisSlabLayout(rate_bytes=(4096, 8192), max_slab_bytes=8192, total_model_bytes=32768, atoms_per_expert=2, lcm_shards=2)).identity_fields()

    all_ids = [id_mxfp4_legacy, id_tmx_standalone, id_tmx_canon_c1, id_tmx_canon_c2]
    assert len({tuple(sorted(d.items())) for d in all_ids}) == 4
    assert "tiered_moe_format" not in id_mxfp4_legacy
    assert id_tmx_standalone["tiered_moe_format"] == "trellismx_p8"
    assert id_tmx_standalone["tiered_moe_atoms_per_expert"] == "0"
    assert "tiered_moe_lcm_shards" not in id_tmx_standalone
    assert id_tmx_canon_c1["tiered_moe_lcm_shards"] == "2" and id_tmx_canon_c1["tiered_moe_atoms_per_expert"] == "1"
    assert id_tmx_canon_c2["tiered_moe_lcm_shards"] == "2" and id_tmx_canon_c2["tiered_moe_atoms_per_expert"] == "2"


def test_compute_manifest_sha256_fallback_hashes_file_contents_for_same_size_sidecars(tmp_path):
    """Without manifest.json, sidecars with identical filenames and byte sizes but different contents
    must produce distinct digests so extent reuse cannot silently serve stale weights."""
    from hyperflare_recipes.recipes.deepseek41.trellismx import _compute_manifest_sha256

    dir_a = tmp_path / "snap_a" / "trellismx_tp2"
    dir_b = tmp_path / "snap_b" / "trellismx_tp2"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)

    payload_a0 = bytes([0x11] * 4096)
    payload_a1 = bytes([0x22] * 4096)
    payload_b0 = bytes([0x11] * 4096)
    payload_b1 = bytes([0x22] * 4095 + [0x23])  # identical size (4096 B), 1 byte different
    assert len(payload_a1) == len(payload_b1)

    files_a = [dir_a / "layer_00_rank0.safetensors", dir_a / "layer_00_rank1.safetensors"]
    files_b = [dir_b / "layer_00_rank0.safetensors", dir_b / "layer_00_rank1.safetensors"]
    files_a[0].write_bytes(payload_a0)
    files_a[1].write_bytes(payload_a1)
    files_b[0].write_bytes(payload_b0)
    files_b[1].write_bytes(payload_b1)

    sha_a = _compute_manifest_sha256(dir_a, files_a)
    sha_b = _compute_manifest_sha256(dir_b, files_b)
    assert len(sha_a) == 64 and len(sha_b) == 64
    assert sha_a != sha_b
    assert sha_a == _compute_manifest_sha256(dir_a, files_a)

    # Single-file fallback also hashes content rather than filename:size.
    assert _compute_manifest_sha256(dir_a, [files_a[1]]) != _compute_manifest_sha256(dir_b, [files_b[1]])

    # When manifest.json exists, it takes precedence.
    (dir_a / "manifest.json").write_text('{"version": 1}\n', encoding="utf-8")
    assert _compute_manifest_sha256(dir_a, files_a) != sha_a


def test_load_ds41_trellis_experts_verify_sha256_contract(monkeypatch):
    """Native un-resharded sidecars verify sha256_* digests on host without moving stream banks to device;
    resharded sidecars or sidecars omitting sha256_* skip verification."""
    import contextlib
    import hashlib
    import sys
    import types
    import hyperflare_recipes.recipes.deepseek41.trellismx as tmx_mod

    seen_calls: list[tuple[bool, dict[str, object]]] = []
    p8_calls: list[int] = []

    fake_trellismx = types.ModuleType("b12x.moe.fused_moe.trellismx")
    fake_trellismx.prepare_trellismx_experts = lambda payload, meta, **kw: (
        seen_calls.append((bool(kw["verify_sha256"]), dict(payload))) or SimpleNamespace()
    )
    fake_p8 = types.ModuleType("b12x.moe.fused_moe.trellismx_p8")
    fake_p8.attach_trellismx_p8_runtime = lambda prep, rt, **kw: ("attached", prep, rt)
    fake_p8_rt = types.ModuleType("b12x.moe.fused_moe.trellismx_p8_runtime")
    fake_p8_rt.P8NativeTPMoE = lambda *a, **kw: (p8_calls.append(1) or SimpleNamespace())
    fake_p8_rt.P8TensorSource = lambda *a, **kw: SimpleNamespace()
    fake_p8_rt.in_tree_p8_backend = lambda: "backend"

    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx", fake_trellismx)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8", fake_p8)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8_runtime", fake_p8_rt)
    monkeypatch.setattr(tmx_mod, "layer_transient_scope", contextlib.nullcontext)
    monkeypatch.setattr(tmx_mod, "persist_p8_runtime_fields", lambda rt, include_streams=True: None)
    monkeypatch.setattr(tmx_mod, "_persist_tiny_prepared_fields", lambda prep: prep)
    monkeypatch.setattr(tmx_mod, "ds41_inline_csf_options", lambda *a, **kw: None)

    suh = torch.tensor([1.0, -2.0], dtype=torch.float16)
    stream = torch.tensor([7, 11, 13, 17], dtype=torch.int16)
    valid_meta = {
        "sha256_gate_up_suh_fp16": hashlib.sha256(suh.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "sha256_w13_trellis_k2": hashlib.sha256(stream.view(torch.uint8).numpy().tobytes()).hexdigest(),
    }

    moved_keys: list[str] = []

    class _RecordingTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor, key: str):
            out = torch.Tensor._make_subclass(cls, data, require_grad=False)
            out._test_key = key
            return out

        def to(self, *args, **kwargs):
            moved_keys.append(self._test_key)
            return super().to(*args, **kwargs)

    # 1. Native sidecar with valid sha256_* passes host verification, calls prepare_trellismx_experts
    #    with verify_sha256=False, and moves only boundary tensors (never stream banks) via .to(device=...).
    src_native = SimpleNamespace(needs_tp2_reshard=False, manifest_sha256="a" * 64)
    monkeypatch.setattr(
        tmx_mod,
        "load_trellismx_layer_payload",
        lambda _s, layer, rank: (
            {
                "gate_up_suh_fp16": _RecordingTensor(suh.clone(), "gate_up_suh_fp16"),
                "w13_trellis_k2": _RecordingTensor(stream.clone(), "w13_trellis_k2"),
            },
            dict(valid_meta),
        ),
    )
    tmx_mod.load_ds41_trellis_experts(
        src_native, layer=0, rank=0, world_size=2,
        num_experts=4, hidden_size=64, global_intermediate_size=64,
        top_k=2, swiglu_limit=7.0, device=torch.device("cpu"),
    )
    assert seen_calls[-1][0] is False
    assert moved_keys == ["gate_up_suh_fp16"]

    # 2. Tampered boundary tensor and tampered stream bank both fail fast before P8NativeTPMoE runs.
    for tamper_key in ("gate_up_suh_fp16", "w13_trellis_k2"):
        p8_before = len(p8_calls)
        bad_meta = dict(valid_meta)
        bad_meta[f"sha256_{tamper_key}"] = "0" * 64
        monkeypatch.setattr(
            tmx_mod,
            "load_trellismx_layer_payload",
            lambda _s, layer, rank, _m=bad_meta: (
                {"gate_up_suh_fp16": suh.clone(), "w13_trellis_k2": stream.clone()},
                _m,
            ),
        )
        with pytest.raises(ValueError, match=rf"TrellisMX {tamper_key} sha256 .* does not match"):
            tmx_mod.load_ds41_trellis_experts(
                src_native, layer=0, rank=0, world_size=2,
                num_experts=4, hidden_size=64, global_intermediate_size=64,
                top_k=2, swiglu_limit=7.0, device=torch.device("cpu"),
            )
        assert len(p8_calls) == p8_before

    # 3. Missing sha256_* metadata or resharded sidecars skip host verification.
    for needs_reshard, meta in (
        (False, {}),
        (True, {"sha256_gate_up_suh_fp16": "0" * 64, "sha256_w13_trellis_k2": "0" * 64}),
    ):
        src = SimpleNamespace(needs_tp2_reshard=needs_reshard, manifest_sha256="a" * 64)
        monkeypatch.setattr(
            tmx_mod,
            "load_trellismx_layer_payload",
            lambda _s, layer, rank, _m=meta: (
                {"gate_up_suh_fp16": suh.clone(), "w13_trellis_k2": stream.clone()},
                _m,
            ),
        )
        tmx_mod.load_ds41_trellis_experts(
            src, layer=0, rank=0, world_size=2,
            num_experts=4, hidden_size=64, global_intermediate_size=64,
            top_k=2, swiglu_limit=7.0, device=torch.device("cpu"),
        )
        assert seen_calls[-1][0] is False


def test_tiered_moe_runtime_trellis_import_error_names_flashinfer_pr228(tmp_path, monkeypatch):
    """Missing prepare_trellismx_p8_external_experts surfaces an actionable RuntimeError naming flashinfer#228."""
    import builtins
    import sys
    import types
    import hyperflare_recipes.components.tiered_moe.runtime as rt_mod
    from hyperflare_recipes.components.tiered_moe.packer import TrellisSlabLayout
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeConfig

    cfg = TieredMoeConfig(
        num_layers=1, num_experts=4, hidden_size=64, intermediate_size=32, top_k=2,
        extents_dir=tmp_path / "ext", predictor_mode="none",
    )
    layout = TrellisSlabLayout(
        rate_bytes=(12288, 24576), max_slab_bytes=24576, total_model_bytes=49152,
        atoms_per_expert=0, lcm_shards=0,
    )
    dir_p = tmp_path / "directory.bin"
    seg_p = tmp_path / "seg0.bin"
    dir_p.write_bytes(b"\x00" * 24)
    seg_p.write_bytes(b"\x00" * 4096)

    monkeypatch.setattr(rt_mod, "init_tiered_kernel", lambda _p: SimpleNamespace())
    monkeypatch.setattr(rt_mod, "persistent_zeros", lambda shape, **kw: torch.zeros(shape, dtype=kw["dtype"]))
    monkeypatch.setattr(rt_mod, "persistent_copy", lambda t, **kw: t.clone())
    monkeypatch.setattr(rt_mod, "persistent_empty", lambda shape, **kw: torch.empty(shape, dtype=kw["dtype"]))

    fake_p8 = types.ModuleType("b12x.moe.fused_moe.trellismx_p8")
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8", fake_p8)
    real_import = builtins.__import__

    def _missing_external(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "b12x.moe.fused_moe.trellismx_p8" and "prepare_trellismx_p8_external_experts" in (fromlist or ()):
            raise ImportError("cannot import name 'prepare_trellismx_p8_external_experts'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _missing_external)

    fake_packer = SimpleNamespace(
        finalize=lambda: (dir_p, (seg_p,), layout),
        segment_names=("seg0.bin",),
        trellis_layers=(),
        layer_scales=(),
        expert_rates_cpu=[torch.zeros((4,), dtype=torch.int32)],
    )
    fake_storage = SimpleNamespace(
        RESERVATION_BYTES=1 << 40,
        device_allocate=lambda _name, *, shape, dtype, **kw: torch.zeros(shape, dtype=dtype),
        host_allocate=lambda _name, *, shape, dtype, **kw: SimpleNamespace(
            host_view=torch.zeros(shape, dtype=dtype),
            device_view=torch.zeros(shape, dtype=dtype),
        ),
    )
    with pytest.raises(RuntimeError, match="local-inference-lab/flashinfer#228"):
        rt_mod.TieredMoeRuntime(
            config=cfg,
            packer=fake_packer,
            router_weights=(),
            device=torch.device("cpu"),
            kernel_cache=tmp_path / "cache",
            core_storage=fake_storage,
        )


def test_load_trellismx_layer_payload_releases_page_cache_on_integrated_gpu(tmp_path, monkeypatch):
    """Both direct and reshard payloads defer page-cache release to the consumer helper on integrated CUDA."""
    import contextlib
    import sys
    import types

    from ignition.preparation import host_memory

    import hyperflare_recipes.recipes.deepseek41.trellismx as tmx_mod

    _write_synthetic_sidecar_dir(tmp_path, tp_size=2, num_layers=1, local_inter=192, seed=7)
    src_tp2 = resolve_trellismx_source(tmp_path, world_size=2, num_layers=1)
    src_tp1 = resolve_trellismx_source(tmp_path, world_size=1, num_layers=1)
    assert src_tp2 is not None and src_tp1 is not None

    p0 = src_tp2.root_dir / "layer-000-rank-0.safetensors"
    p1 = src_tp2.root_dir / "layer-000-rank-1.safetensors"

    events: list[tuple[str, object]] = []
    monkeypatch.setattr(host_memory, "release_page_cache", lambda paths: events.append(("release", tuple(paths))))

    # 1. Explicit integrated CUDA device: neither direct nor reshard load calls release_page_cache while
    #    returned anonymous CPU payload buffers remain live; consumer helper drops pages cached by buffered
    #    fallback reads or manifest hashing for (p0,) and (p0, p1) after free.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=True))
    direct_tensors, _ = load_trellismx_layer_payload(src_tp2, layer=0, rank=0)
    reshard_tensors, _ = load_trellismx_layer_payload(src_tp1, layer=0, rank=0)
    assert events == []
    del direct_tensors, reshard_tensors
    tmx_mod.release_trellismx_layer_page_cache(src_tp2, layer=0, rank=0, device=torch.device("cuda", 0))
    tmx_mod.release_trellismx_layer_page_cache(src_tp1, layer=0, rank=0, device=torch.device("cuda", 0))
    assert events == [("release", (p0,)), ("release", (p0, p1))]

    # 2. device=None with initialized integrated CUDA drops both direct and reshard sidecars via current_device().
    events.clear()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    tmx_mod.release_trellismx_layer_page_cache(src_tp2, layer=0, rank=0)
    tmx_mod.release_trellismx_layer_page_cache(src_tp1, layer=0, rank=0)
    assert events == [("release", (p0,)), ("release", (p0, p1))]

    # 3. device=None with uninitialized CUDA never calls current_device() and skips release_page_cache.
    events.clear()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def _fail_current_device():
        raise AssertionError("current_device must not be called when CUDA is uninitialized")

    monkeypatch.setattr(torch.cuda, "current_device", _fail_current_device)
    tmx_mod.release_trellismx_layer_page_cache(src_tp2, layer=0, rank=0)
    tmx_mod.release_trellismx_layer_page_cache(src_tp1, layer=0, rank=0)
    assert events == []

    # 4. Discrete CUDA device skips release_page_cache.
    events.clear()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=False))
    tmx_mod.release_trellismx_layer_page_cache(src_tp2, layer=0, rank=0, device=torch.device("cuda", 0))
    tmx_mod.release_trellismx_layer_page_cache(src_tp1, layer=0, rank=0, device=torch.device("cuda", 0))
    assert events == []

    # 5. Explicit CPU device skips release_page_cache without querying CUDA device properties.
    events.clear()

    def _fail_get_device_properties(_d):
        raise AssertionError("get_device_properties must not be called for CPU device")

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fail_get_device_properties)
    tmx_mod.release_trellismx_layer_page_cache(src_tp2, layer=0, rank=0, device=torch.device("cpu"))
    tmx_mod.release_trellismx_layer_page_cache(src_tp1, layer=0, rank=0, device=torch.device("cpu"))
    assert events == []

    # 6. load_ds41_trellis_experts drops both direct (p0,) and reshard (p0, p1) strictly after consuming cpu_tensors.
    events.clear()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=True))
    fake_trellismx = types.ModuleType("b12x.moe.fused_moe.trellismx")
    fake_trellismx.prepare_trellismx_experts = lambda payload, meta, **kw: (
        events.append(("prepare", None)) or SimpleNamespace()
    )
    fake_p8 = types.ModuleType("b12x.moe.fused_moe.trellismx_p8")
    fake_p8.attach_trellismx_p8_runtime = lambda prep, rt, **kw: ("attached", prep, rt)
    fake_p8_rt = types.ModuleType("b12x.moe.fused_moe.trellismx_p8_runtime")
    fake_p8_rt.P8NativeTPMoE = lambda *a, **kw: SimpleNamespace()
    fake_p8_rt.P8TensorSource = lambda *a, **kw: SimpleNamespace()
    fake_p8_rt.in_tree_p8_backend = lambda: "backend"
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx", fake_trellismx)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8", fake_p8)
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.trellismx_p8_runtime", fake_p8_rt)
    monkeypatch.setattr(tmx_mod, "layer_transient_scope", contextlib.nullcontext)
    monkeypatch.setattr(tmx_mod, "persist_p8_runtime_fields", lambda rt, include_streams=True: None)
    monkeypatch.setattr(tmx_mod, "_persist_tiny_prepared_fields", lambda prep: prep)
    monkeypatch.setattr(tmx_mod, "ds41_inline_csf_options", lambda *a, **kw: None)

    class _FakeDevTensor:
        def to(self, *, device):
            return torch.zeros((2,), dtype=torch.uint8)

    monkeypatch.setattr(
        tmx_mod,
        "load_trellismx_layer_payload",
        lambda _s, layer, rank: ({"w13": _FakeDevTensor()}, {}),
    )
    tmx_mod.load_ds41_trellis_experts(
        src_tp2, layer=0, rank=0, world_size=2,
        num_experts=4, hidden_size=64, global_intermediate_size=64,
        top_k=2, swiglu_limit=7.0, device=torch.device("cuda", 0),
    )
    tmx_mod.load_ds41_trellis_experts(
        src_tp1, layer=0, rank=0, world_size=1,
        num_experts=4, hidden_size=64, global_intermediate_size=64,
        top_k=2, swiglu_limit=7.0, device=torch.device("cuda", 0),
    )
    assert events == [
        ("prepare", None),
        ("release", (p0,)),
        ("prepare", None),
        ("release", (p0, p1)),
    ]


def test_deepseek_weight_loader_releases_trellismx_page_cache_after_offload_ingest(tmp_path, monkeypatch):
    """DeepSeekWeightLoader.load_layer runs gc.collect and releases sidecar page cache after offload ingest on integrated GPUs."""
    from ignition.preparation import host_memory

    from hyperflare_recipes.components.parallel import TensorParallelShard
    import hyperflare_recipes.recipes.deepseek41.trellismx as tmx_mod
    import hyperflare_recipes.recipes.deepseek41.weights as weights_mod

    _write_synthetic_sidecar_dir(tmp_path, tp_size=2, num_layers=1, local_inter=192, seed=11)
    src_tp2 = resolve_trellismx_source(tmp_path, world_size=2, num_layers=1)
    src_tp1 = resolve_trellismx_source(tmp_path, world_size=1, num_layers=1)
    assert src_tp2 is not None and src_tp1 is not None

    p0 = src_tp2.root_dir / "layer-000-rank-0.safetensors"
    p1 = src_tp2.root_dir / "layer-000-rank-1.safetensors"

    events: list[tuple[str, object]] = []
    monkeypatch.setattr(tmx_mod, "ds41_inline_csf_options", lambda *a, **kw: None)
    monkeypatch.setattr(weights_mod, "_retain_wo_scale_rows", lambda: False)
    monkeypatch.setattr(weights_mod, "should_pack_unpadded_k64", lambda *_a, **_kw: False)
    monkeypatch.setattr(tmx_mod.gc, "collect", lambda: events.append(("gc_collect", None)) or 0)
    monkeypatch.setattr(host_memory, "release_page_cache", lambda paths: events.append(("release", tuple(paths))))

    class _FakePacker:
        def ingest_trellismx_layer(self, layer_idx, layer_loader, **_kw):
            payload, _meta = layer_loader(layer_idx, True)
            del payload
            events.append(("ingest", layer_idx))
            return object()

    def _make_loader(src, world_size: int):
        loader = object.__new__(weights_mod.DeepSeekWeightLoader)
        loader.config = SimpleNamespace(
            text={
                "kv_source_layer_ids": (),
                "index_source_layer_ids": (),
                "engram_layer_ids": (),
                "moe_intermediate_size": 384,
                "swiglu_limit": 7.0,
            },
            vision=None,
            is_exl3=False,
        )
        loader.shard = TensorParallelShard(rank=0, world_size=world_size)
        loader.device = torch.device("cuda", 0)
        loader.tiered_packer = _FakePacker()
        loader.trellismx_source = src
        loader.share_expert_slabs = False
        loader.lcm_shards = 1
        loader.load_linear_group = lambda *_a, **_kw: object()
        loader.load_attention_output = lambda *_a, **_kw: object()
        loader.load_tensor = lambda *_a, **_kw: object()
        loader.load_padded_tensor = lambda *_a, **_kw: object()
        loader.load_linear = lambda *_a, **_kw: object()
        return loader

    # 1. Integrated GPU: direct (TP=2) and reshard (TP=1) both run ingest -> gc_collect -> release.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=True))
    _make_loader(src_tp2, world_size=2).load_layer(0)
    assert events == [("ingest", 0), ("gc_collect", None), ("release", (p0,))]

    events.clear()
    _make_loader(src_tp1, world_size=1).load_layer(0)
    assert events == [("ingest", 0), ("gc_collect", None), ("release", (p0, p1))]

    # 2. Discrete GPU: ingest runs with zero gc.collect and zero release_page_cache.
    events.clear()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: SimpleNamespace(is_integrated=False))
    _make_loader(src_tp2, world_size=2).load_layer(0)
    assert events == [("ingest", 0)]


def test_direct_safetensors_loader_bit_exact_fallbacks_alignment_and_stream_skip(tmp_path, monkeypatch):
    """Direct sidecar loader matches safe_open bit-for-bit across O_DIRECT, EINVAL fallbacks,
    misaligned offsets, load_streams=False gap skipping, independent small-tensor storage, and error cleanup."""
    import errno
    import os
    from safetensors import safe_open
    import hyperflare_recipes.recipes.deepseek41.trellismx as tmx_mod

    # Build a file with an odd-length uint8 tensor, an empty tensor, a >1 MiB stream bank, and a trailing small tensor.
    gen = torch.Generator().manual_seed(123)
    raw = {
        "gate_up_suh_fp16": torch.randn((64,), generator=gen).to(torch.float16),
        "w13_scale_csf_exceptions": torch.randint(0, 256, (137,), generator=gen, dtype=torch.uint8),
        "w2_scale_csf_exceptions": torch.empty((0,), dtype=torch.uint8),
        "w13_trellis_k2": torch.randint(-32768, 32768, (1, 1, 128, 128, 64), generator=gen, dtype=torch.int16),
        "down_svh_fp16": torch.randn((64,), generator=gen).to(torch.float16),
    }
    meta = {"schema": "test", "layer": "0", "rank": "0", "tp_size": "2"}
    st_path = tmp_path / "layer-000-rank-0.safetensors"
    save_file(raw, str(st_path), metadata=meta)

    with safe_open(str(st_path), framework="pt", device="cpu") as fh:
        ref = {k: fh.get_tensor(k).clone() for k in fh.keys()}
        ref_meta = dict(fh.metadata() or {})

    # 1. Default path (O_DIRECT on supported FS, buffered fallback on tmpfs) is bit-exact and isolates
    #    non-stream allocations from stream buffer storage.
    got, got_meta = tmx_mod._load_safetensors_direct_cpu(st_path, load_streams=True)
    assert got_meta == ref_meta
    assert set(got) == set(ref)
    for k, expected in ref.items():
        assert got[k].dtype == expected.dtype and got[k].shape == expected.shape
        assert torch.equal(got[k], expected)
    stream_ptr = got["w13_trellis_k2"].untyped_storage().data_ptr()
    for small_key in ("gate_up_suh_fp16", "w13_scale_csf_exceptions", "down_svh_fp16"):
        assert got[small_key].untyped_storage().data_ptr() != stream_ptr

    # 2. Simulated tmpfs O_DIRECT open EINVAL fallback returns identical tensors.
    real_open = os.open
    o_direct = getattr(os, "O_DIRECT", 0)
    if o_direct:
        open_flags: list[int] = []

        def _einval_on_open(p, flags, *args, **kwargs):
            open_flags.append(flags)
            if flags & o_direct:
                raise OSError(errno.EINVAL, "Invalid argument")
            return real_open(p, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", _einval_on_open)
        got_tmpfs, _ = tmx_mod._load_safetensors_direct_cpu(st_path, load_streams=True)
        assert any(f & o_direct for f in open_flags) and any(not (f & o_direct) for f in open_flags)
        for k, expected in ref.items():
            assert torch.equal(got_tmpfs[k], expected)
        monkeypatch.setattr(os, "open", real_open)

        # 3. Simulated overlayfs/FUSE O_DIRECT read EINVAL fallback reopens buffered cleanly
        #    (strips O_DIRECT in the mocked initial open so used_direct=True holds even on tmpfs).
        real_preadv = os.preadv
        pread_attempts = [0]
        fuse_open_flags: list[int] = []

        def _open_allow_direct(p, flags, *args, **kwargs):
            fuse_open_flags.append(flags)
            return real_open(p, flags & ~o_direct, *args, **kwargs)

        def _einval_first_preadv(fd, bufs, offset):
            pread_attempts[0] += 1
            if pread_attempts[0] == 1:
                raise OSError(errno.EINVAL, "Invalid argument")
            return real_preadv(fd, bufs, offset)

        with monkeypatch.context() as mp:
            mp.setattr(os, "open", _open_allow_direct)
            mp.setattr(os, "preadv", _einval_first_preadv)
            got_fuse, _ = tmx_mod._load_safetensors_direct_cpu(st_path, load_streams=True)
        assert len(fuse_open_flags) == 2
        assert bool(fuse_open_flags[0] & o_direct)
        assert not (fuse_open_flags[1] & o_direct)
        assert pread_attempts[0] >= 2
        for k, expected in ref.items():
            assert torch.equal(got_fuse[k], expected)

    # 4. Non-POSIX safe_open anonymous fallback returns independent cloned tensors.
    got_fallback, got_fb_meta = tmx_mod._load_safetensors_via_safe_open_anon(st_path, load_streams=True)
    assert got_fb_meta == ref_meta
    for k, expected in ref.items():
        assert torch.equal(got_fallback[k], expected)

    # 5. load_streams=False skips reading the >1 MiB stream bank bytes from disk.
    real_preadv = os.preadv
    bytes_read = [0]

    def _counting_preadv(fd, bufs, offset):
        n = real_preadv(fd, bufs, offset)
        bytes_read[0] += n
        return n

    monkeypatch.setattr(os, "preadv", _counting_preadv)
    no_streams, _ = tmx_mod._load_safetensors_direct_cpu(st_path, load_streams=False)
    monkeypatch.setattr(os, "preadv", real_preadv)
    assert "w13_trellis_k2" not in no_streams
    assert set(no_streams) == set(ref) - {"w13_trellis_k2"}
    assert bytes_read[0] < ref["w13_trellis_k2"].nbytes // 2

    # 6. Error during span read closes fd and releases mmap cleanly without leaking.
    closed_fds: list[int] = []
    opened_fds: list[int] = []
    real_open = os.open
    real_close = os.close
    real_preadv = os.preadv

    def _track_open(p, flags, *a, **kw):
        fd = real_open(p, flags, *a, **kw)
        opened_fds.append(fd)
        return fd

    def _track_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    read_calls = [0]

    def _fail_second_read(fd, bufs, offset):
        read_calls[0] += 1
        if read_calls[0] >= 2:
            raise OSError(errno.EIO, "simulated I/O error")
        return real_preadv(fd, bufs, offset)

    monkeypatch.setattr(os, "open", _track_open)
    monkeypatch.setattr(os, "close", _track_close)
    monkeypatch.setattr(os, "preadv", _fail_second_read)
    with pytest.raises(OSError, match="simulated I/O error"):
        tmx_mod._load_safetensors_direct_cpu(st_path, load_streams=True)
    assert set(opened_fds).issubset(set(closed_fds))


def test_direct_safetensors_loader_no_double_close_on_buffered_reopen_failure(tmp_path, monkeypatch):
    """Failed buffered reopen after O_DIRECT preadv EINVAL propagates the open error and closes the fd once."""
    import errno
    import os

    import hyperflare_recipes.recipes.deepseek41.trellismx as tmx_mod

    o_direct = getattr(os, "O_DIRECT", 0)
    if os.name != "posix" or not hasattr(os, "preadv") or not o_direct:
        pytest.skip("requires POSIX os.preadv and os.O_DIRECT")

    st_path = tmp_path / "layer-000-rank-0.safetensors"
    save_file({"gate_up_suh_fp16": torch.zeros((16,), dtype=torch.float16)}, str(st_path))

    real_open = os.open
    real_close = os.close
    opened_fds: list[int] = []
    closed_fds: list[int] = []
    open_flags: list[int] = []

    def _open_then_enoent(p, flags, *args, **kwargs):
        open_flags.append(flags)
        if flags & o_direct:
            fd = real_open(p, flags & ~o_direct, *args, **kwargs)
            opened_fds.append(fd)
            return fd
        raise OSError(errno.ENOENT, "No such file")

    def _einval_preadv(_fd, _bufs, _offset):
        raise OSError(errno.EINVAL, "Invalid argument")

    def _track_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    monkeypatch.setattr(os, "open", _open_then_enoent)
    monkeypatch.setattr(os, "preadv", _einval_preadv)
    monkeypatch.setattr(os, "close", _track_close)

    with pytest.raises(OSError) as exc_info:
        tmx_mod._load_safetensors_direct_cpu(st_path, load_streams=True)

    assert exc_info.value.errno == errno.ENOENT
    assert len(open_flags) == 2
    assert bool(open_flags[0] & o_direct) and not (open_flags[1] & o_direct)
    assert len(opened_fds) == 1
    assert closed_fds == opened_fds


def test_direct_safetensors_loader_misaligned_weight_bank_clones_cleanly(tmp_path, monkeypatch):
    """A weight-bank tensor at an odd byte offset executes the misaligned clone path without pinning its span mmap."""
    import json
    import mmap
    import os

    import hyperflare_recipes.recipes.deepseek41.trellismx as tmx_mod

    if os.name != "posix" or not hasattr(os, "preadv") or not hasattr(mmap, "MAP_ANONYMOUS"):
        pytest.skip("requires POSIX os.preadv and MAP_ANONYMOUS")

    gen = torch.Generator().manual_seed(456)
    expected_prefix = torch.randint(0, 256, (137,), generator=gen, dtype=torch.uint8)
    expected_k2 = torch.randint(-32768, 32768, (32,), generator=gen, dtype=torch.int16)
    prefix_bytes = expected_prefix.numpy().tobytes()
    k2_bytes = expected_k2.numpy().tobytes()
    assert len(prefix_bytes) == 137 and len(k2_bytes) == 64

    header_obj = {
        "__metadata__": {"schema": "misaligned-test"},
        "prefix_u8": {"dtype": "U8", "shape": [137], "data_offsets": [0, 137]},
        "w13_trellis_k2": {"dtype": "I16", "shape": [32], "data_offsets": [137, 137 + 64]},
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    assert (8 + len(header_bytes)) % 8 == 0

    st_path = tmp_path / "misaligned-layer-000-rank-0.safetensors"
    st_path.write_bytes(len(header_bytes).to_bytes(8, "little") + header_bytes + prefix_bytes + k2_bytes)

    real_mmap = mmap.mmap
    created_mmaps: list[mmap.mmap] = []

    def _tracking_mmap(*args, **kwargs):
        mm = real_mmap(*args, **kwargs)
        created_mmaps.append(mm)
        return mm

    monkeypatch.setattr(tmx_mod.mmap, "mmap", _tracking_mmap)

    got, meta = tmx_mod._load_safetensors_direct_cpu(st_path, load_streams=True)

    assert meta == {"schema": "misaligned-test"}
    assert torch.equal(got["prefix_u8"], expected_prefix)
    assert got["w13_trellis_k2"].dtype == torch.int16
    assert got["w13_trellis_k2"].shape == (32,)
    assert torch.equal(got["w13_trellis_k2"], expected_k2)
    assert got["w13_trellis_k2"].untyped_storage().data_ptr() % 2 == 0
    assert got["w13_trellis_k2"].untyped_storage().data_ptr() != got["prefix_u8"].untyped_storage().data_ptr()
    # Every anonymous mmap (header and span) must be closed because the misaligned weight bank was cloned.
    assert len(created_mmaps) >= 2
    assert all(mm.closed for mm in created_mmaps)


def test_direct_safetensors_loader_rejects_malformed_layout_and_metadata(tmp_path):
    """Direct safetensors reader matches safe_open layout and __metadata__ validation invariants."""
    import json
    import mmap
    import os

    import hyperflare_recipes.recipes.deepseek41.trellismx as tmx_mod

    if os.name != "posix" or not hasattr(os, "preadv") or not hasattr(mmap, "MAP_ANONYMOUS"):
        pytest.skip("requires POSIX os.preadv and MAP_ANONYMOUS")

    def _write_raw_st(name: str, header_obj: dict[str, object], payload: bytes) -> Path:
        raw_hdr = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
        p = tmp_path / name
        p.write_bytes(len(raw_hdr).to_bytes(8, "little") + raw_hdr + payload)
        return p

    # 1. Overlapping tensor data_offsets are rejected (both load_streams=True and False).
    overlap_path = _write_raw_st(
        "overlap.safetensors",
        {
            "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "b": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
        },
        b"\x01\x02",
    )
    with pytest.raises(ValueError, match="data_offsets layout"):
        tmx_mod._load_safetensors_direct_cpu(overlap_path, load_streams=True)

    # 2. Overlapping unselected weight-bank tensor is still rejected when load_streams=False.
    overlap_stream_path = _write_raw_st(
        "overlap_stream.safetensors",
        {
            "meta_u8": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "w13_trellis_k2": {"dtype": "U8", "shape": [2], "data_offsets": [1, 3]},
        },
        b"\x01\x02\x03",
    )
    with pytest.raises(ValueError, match="data_offsets layout"):
        tmx_mod._load_safetensors_direct_cpu(overlap_stream_path, load_streams=False)

    # 3. Uncovered gaps and trailing bytes are rejected.
    gap_path = _write_raw_st(
        "gap.safetensors",
        {
            "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "b": {"dtype": "U8", "shape": [2], "data_offsets": [4, 6]},
        },
        b"\x01\x02\x00\x00\x03\x04",
    )
    with pytest.raises(ValueError, match="data_offsets layout"):
        tmx_mod._load_safetensors_direct_cpu(gap_path, load_streams=True)

    trailing_path = _write_raw_st(
        "trailing.safetensors",
        {"a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}},
        b"\x01\x02\x00\x00",
    )
    with pytest.raises(ValueError, match="incomplete safetensors payload"):
        tmx_mod._load_safetensors_direct_cpu(trailing_path, load_streams=True)

    # 4. Zero-byte tensor placed inside another tensor's byte range is rejected,
    #    while zero-byte tensors on valid boundaries succeed cleanly.
    zero_inside_path = _write_raw_st(
        "zero_inside.safetensors",
        {
            "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
            "z": {"dtype": "U8", "shape": [0], "data_offsets": [2, 2]},
        },
        b"\x01\x02\x03\x04",
    )
    with pytest.raises(ValueError, match="data_offsets layout"):
        tmx_mod._load_safetensors_direct_cpu(zero_inside_path, load_streams=True)

    zero_ok_path = _write_raw_st(
        "zero_ok.safetensors",
        {
            "z0": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]},
            "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "z1": {"dtype": "U8", "shape": [0], "data_offsets": [2, 2]},
        },
        b"\x07\x08",
    )
    got_zero, _ = tmx_mod._load_safetensors_direct_cpu(zero_ok_path, load_streams=True)
    assert got_zero["z0"].numel() == 0 and got_zero["z1"].numel() == 0
    assert torch.equal(got_zero["a"], torch.tensor([7, 8], dtype=torch.uint8))

    # 5. Non-string __metadata__ values or non-mapping __metadata__ are rejected.
    bad_meta_val = _write_raw_st(
        "bad_meta_val.safetensors",
        {
            "__metadata__": {"tp_size": 2},
            "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
        },
        b"\x01\x02",
    )
    with pytest.raises(ValueError, match="__metadata__"):
        tmx_mod._load_safetensors_direct_cpu(bad_meta_val, load_streams=True)

    bad_meta_type = _write_raw_st(
        "bad_meta_type.safetensors",
        {
            "__metadata__": ["not", "a", "mapping"],
            "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
        },
        b"\x01\x02",
    )
    with pytest.raises(ValueError, match="__metadata__"):
        tmx_mod._load_safetensors_direct_cpu(bad_meta_type, load_streams=True)

    # 6. Valid safetensors dtype on a skipped stream tensor succeeds when load_streams=False.
    skipped_fnuz_path = _write_raw_st(
        "skipped_fnuz.safetensors",
        {
            "meta_u8": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "w13_trellis_k2": {"dtype": "F8_E4M3FNUZ", "shape": [2], "data_offsets": [2, 4]},
        },
        b"\x05\x06\xaa\xbb",
    )
    got_skipped, _ = tmx_mod._load_safetensors_direct_cpu(skipped_fnuz_path, load_streams=False)
    assert set(got_skipped) == {"meta_u8"}
    assert torch.equal(got_skipped["meta_u8"], torch.tensor([5, 6], dtype=torch.uint8))

    # 7. Oversized shape dimensions (>= 2**64) and left-to-right usize multiplication overflow
    #    before a zero dimension match safetensors.safe_open 1:1.
    oversized_dim_path = _write_raw_st(
        "oversized_dim.safetensors",
        {
            "meta_u8": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "w13_trellis_k2": {
                "dtype": "U8",
                "shape": [0, 1 << 64],
                "data_offsets": [2, 2],
            },
        },
        b"\x05\x06",
    )
    with pytest.raises(ValueError, match="invalid safetensors metadata"):
        tmx_mod._load_safetensors_direct_cpu(oversized_dim_path, load_streams=False)

    overflow_prod_path = _write_raw_st(
        "overflow_prod.safetensors",
        {
            "meta_u8": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "w13_trellis_k2": {
                "dtype": "U8",
                "shape": [1 << 62, 4, 0],
                "data_offsets": [2, 2],
            },
        },
        b"\x05\x06",
    )
    with pytest.raises(ValueError, match="shape overflow"):
        tmx_mod._load_safetensors_direct_cpu(overflow_prod_path, load_streams=False)

    zero_before_large_path = _write_raw_st(
        "zero_before_large.safetensors",
        {
            "meta_u8": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "w13_trellis_k2": {
                "dtype": "U8",
                "shape": [0, 1 << 61],
                "data_offsets": [2, 2],
            },
        },
        b"\x05\x06",
    )
    got_zero_large, _ = tmx_mod._load_safetensors_direct_cpu(
        zero_before_large_path, load_streams=False
    )
    assert torch.equal(got_zero_large["meta_u8"], torch.tensor([5, 6], dtype=torch.uint8))


def test_load_ds41_trellis_experts_cuda_parity_and_tamper_detection(tmp_path):
    """Real CUDA parity check: load_ds41_trellis_experts matches reference P8 + prepare_trellismx_experts
    bit-for-bit, leaves zero file mmap VMAs pinned, handles TP=2->TP=1 reshard, and rejects tampered sha256."""
    import hashlib
    import os

    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1 and a CUDA GPU")

    from b12x.moe._shared.p8.rates import PAIR_MIX_INCREMENT, PAIR_MIX_MULTIPLIER
    from b12x.moe.fused_moe.trellismx import prepare_trellismx_experts
    from b12x.moe.fused_moe.trellismx_p8 import (
        attach_trellismx_p8_runtime,
        trellismx_p8_attachment,
        verify_trellismx_p8_attachment,
    )
    from b12x.moe.fused_moe.trellismx_p8_runtime import P8NativeTPMoE, P8TensorSource, in_tree_p8_backend
    from safetensors import safe_open
    from hyperflare_recipes.recipes.deepseek41.trellismx import (
        ds41_inline_csf_options,
        load_ds41_trellis_experts,
    )

    experts, hidden, local_inter = 4, 512, 256
    sub, layers = _write_synthetic_sidecar_dir(
        tmp_path, tp_size=2, num_layers=1, experts=experts, hidden=hidden, local_inter=local_inter, seed=19,
    )
    for tp2_rank, plain in enumerate(layers[0]):
        p = sub / f"layer-000-rank-{tp2_rank}.safetensors"
        with safe_open(str(p), framework="pt", device="cpu") as fh:
            meta = dict(fh.metadata() or {})
            payload = {k: fh.get_tensor(k).clone() for k in fh.keys()}
        payload["coupled_sign_draw_u8"].fill_(1)
        meta.update(
            law="procedural-npk",
            alphabet="e4m3",
            compander_scale="2.0",
            scale="ue8m0-k32",
            pair_mix_multiplier=str(PAIR_MIX_MULTIPLIER),
            pair_mix_increment=str(PAIR_MIX_INCREMENT),
            rate_assignment_sha256=hashlib.sha256(payload["expert_rate_u8"].numpy()).hexdigest(),
            experts_k2="1",
            experts_p25="1",
            experts_k3="1",
            experts_k4="1",
            slice_begin=str(tp2_rank * local_inter),
            slice_end=str((tp2_rank + 1) * local_inter),
        )
        for k, v in payload.items():
            meta[f"sha256_{k}"] = hashlib.sha256(
                memoryview(v.contiguous().reshape(-1).view(torch.uint8).numpy())
            ).hexdigest()
        meta["sha256_w13_scale_ue8m0"] = hashlib.sha256(
            memoryview(plain["s13"].contiguous().numpy())
        ).hexdigest()
        meta["sha256_w2_scale_ue8m0"] = hashlib.sha256(
            memoryview(plain["s2"].contiguous().numpy())
        ).hexdigest()
        save_file(payload, str(p), metadata=meta)

    device = torch.device("cuda", 0)
    src_tp2 = resolve_trellismx_source(tmp_path, world_size=2, num_layers=1)
    assert src_tp2 is not None
    attached = load_ds41_trellis_experts(
        src_tp2,
        layer=0,
        rank=0,
        world_size=2,
        hidden_size=hidden,
        global_intermediate_size=2 * local_inter,
        num_experts=experts,
        top_k=2,
        swiglu_limit=10.0,
        device=device,
    )
    verify_trellismx_p8_attachment(attached)

    # Confirm zero pinned file mmap VMAs for the loaded sidecar.
    p0 = sub / "layer-000-rank-0.safetensors"
    maps_path = Path("/proc/self/maps")
    if maps_path.is_file():
        assert not any(str(p0) in line for line in maps_path.read_text().splitlines())

    # Compare every persistent runtime tensor bit-for-bit against independent safe_open reference.
    with safe_open(str(p0), framework="pt", device="cpu") as fh:
        ref_meta = dict(fh.metadata() or {})
        ref_cpu = {k: fh.get_tensor(k).clone() for k in fh.keys()}
    ref_rt = P8NativeTPMoE(
        P8TensorSource(ref_cpu, ref_meta),
        layer=0, tp_rank=0, world_size=2, device=device,
        topk=2, hidden=hidden, intermediate=local_inter, swiglu_limit=10.0,
        options=ds41_inline_csf_options(local_intermediate=local_inter),
    )
    ref_dev = {k: v.to(device=device) for k, v in ref_cpu.items()}
    ref_prep = prepare_trellismx_experts(
        ref_dev, ref_meta,
        num_experts=experts, hidden_size=hidden, intermediate_size=local_inter,
        top_k=2, device=device, global_intermediate_size=2 * local_inter, verify_sha256=True,
    )
    ref_attached = attach_trellismx_p8_runtime(ref_prep, ref_rt, backend=in_tree_p8_backend())
    got_rt = trellismx_p8_attachment(attached).runtime
    for attr in (
        "w13_stream", "w2_stream", "w13_sfb", "w2_sfb", "scale_component_packed",
        "expert_rate", "w13_expert_base_upload", "w2_expert_base",
    ):
        assert torch.equal(getattr(got_rt, attr), getattr(ref_rt, attr)), f"mismatch on {attr}"
    assert got_rt.sidecar_manifest_sha256 == src_tp2.manifest_sha256
    del ref_attached, ref_prep, ref_rt, ref_dev, attached

    # Confirm TP=2 -> TP=1 reshard path succeeds on CUDA and passes attachment verification.
    src_tp1 = resolve_trellismx_source(tmp_path, world_size=1, num_layers=1)
    assert src_tp1 is not None and src_tp1.needs_tp2_reshard
    attached_tp1 = load_ds41_trellis_experts(
        src_tp1,
        layer=0,
        rank=0,
        world_size=1,
        hidden_size=hidden,
        global_intermediate_size=2 * local_inter,
        num_experts=experts,
        top_k=2,
        swiglu_limit=10.0,
        device=device,
    )
    verify_trellismx_p8_attachment(attached_tp1)
    del attached_tp1

    # Tamper one byte of w13_trellis_k2 on disk while keeping old metadata sha256 -> must raise ValueError.
    with safe_open(str(p0), framework="pt", device="cpu") as fh:
        tamper_meta = dict(fh.metadata() or {})
        tamper_tensors = {k: fh.get_tensor(k).clone() for k in fh.keys()}
    tamper_tensors["w13_trellis_k2"].reshape(-1)[0] ^= 1
    save_file(tamper_tensors, str(p0), metadata=tamper_meta)
    with pytest.raises(ValueError, match=r"TrellisMX w13_trellis_k2 sha256 .* does not match"):
        load_ds41_trellis_experts(
            src_tp2,
            layer=0,
            rank=0,
            world_size=2,
            hidden_size=hidden,
            global_intermediate_size=2 * local_inter,
            num_experts=experts,
            top_k=2,
            swiglu_limit=10.0,
            device=device,
        )
