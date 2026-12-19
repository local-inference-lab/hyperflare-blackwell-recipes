# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 CUDA tests for canonical LCM resident MXFP4 CSF weight sharing in DeepSeek V4.1."""

from __future__ import annotations

from dataclasses import fields, replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41.recipe import (
    RECIPE,
    DeepSeek41Checkpoint,
    DeepSeek41Parameters,
)


def _gpu(capability=(12, 0), total_bytes=96 << 30, *, integrated=False):
    return SimpleNamespace(
        capability=capability,
        total_bytes=total_bytes,
        integrated=integrated,
    )


def test_weights_preserves_csf_for_canonical_resident_shared_extents():
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41 import weights as weights_mod

    for share_slabs, lcm, expected_kept in (
        (False, None, True),   # plain resident -> keep CSF
        (True, 12, True),      # canonical multi-TP resident shared extents -> keep CSF
        (True, None, False),   # single-slab shared extents -> disable CSF
        (True, 1, False),      # lcm=1 non-canonical -> disable CSF
    ):
        recorded: list[object] = []

        class _StubLoader(weights_mod.DeepSeekWeightLoader):
            def load_experts(self, prefixes, interval, *, scale_compression=..., **kwargs):
                recorded.append(scale_compression)
                raise RuntimeError("_stop_after_load_experts")

        loader = object.__new__(_StubLoader)
        loader.config = SimpleNamespace(
            text={
                "n_routed_experts": 4,
                "moe_intermediate_size": 256,
                "hidden_size": 256,
                "o_groups": 8,
                "engram_layer_ids": (),
                "kv_source_layer_ids": (),
                "index_source_layer_ids": (),
            },
            draft=None,
            vision=None,
        )
        loader.shard = TensorParallelShard(0, 4)
        loader.device = torch.device("cpu")
        loader.tiered_packer = None
        loader.share_expert_slabs = share_slabs
        loader.lcm_shards = lcm
        loader.trellismx_source = None
        loader.load_attention_output = lambda *a, **kw: SimpleNamespace()
        loader.load_padded_tensor = lambda *a, **kw: torch.zeros((4,))
        loader.load_linear = lambda *a, **kw: SimpleNamespace()
        loader.load_linear_group = lambda *a, **kw: SimpleNamespace()
        loader.load_tensor = lambda *a, **kw: torch.zeros((4,))
        with pytest.raises(RuntimeError, match="_stop_after_load_experts"):
            loader.load_layer(0)
        assert len(recorded) == 1
        if expected_kept:
            assert recorded[0] is Ellipsis
        else:
            assert recorded[0] is None


def test_bootstrap_w4a8_repack_chunk_experts_tp3_vs_tp4():
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    assert bootstrap._w4a8_resident_repack_chunk_experts(3) == 2
    assert bootstrap._w4a8_resident_repack_chunk_experts(4) == 16
    assert bootstrap._w4a8_resident_repack_chunk_experts(6) == 16
    # TP=3 chunk_experts=2 reduces temporary repack scratch from 60 MiB to 7.5 MiB (-52.5 MiB/GPU).
    hidden_size = 5120
    w13_bytes_per_expert_tp3 = 2 * 768 * (hidden_size // 2)
    assert 16 * w13_bytes_per_expert_tp3 == 60 << 20
    assert 2 * w13_bytes_per_expert_tp3 == (15 << 19)


def test_pure_resident_multi_tp_uses_lcm_atom_dir_and_auto_extents_provenance(tmp_path: Path, monkeypatch):
    from ignition.cli import preparation as cli_prep
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from ignition.preparation import core_snapshot
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    params = RECIPE.parameters
    ckpt = RECIPE.checkpoints[0]
    kcache = tmp_path / "kcache"
    work_dir = tmp_path / "export-work"
    atom_dir = work_dir / "atoms"
    staging = work_dir / "shared"

    # Planning must NEVER invoke live NVML Host.discover().
    def _forbid_discover(cls):
        raise AssertionError("unified_export_entries must not call Host.discover()")

    monkeypatch.setattr(cli_prep.Host, "discover", classmethod(_forbid_discover))

    # 1. Pure-resident multi-TP exports (--tp 3,4 / --tp 3,6 / empty gpus / SM103 / TrellisMX)
    #    do NOT override unified_export_entries() and NEVER inject --offload-extents-dir.
    for world, lcm, gpus in (
        (3, 12, tuple(_gpu((12, 0)) for _ in range(3))),
        (4, 12, tuple(_gpu((12, 0)) for _ in range(4))),
        (3, 6, tuple(_gpu((12, 0)) for _ in range(3))),
        (6, 6, tuple(_gpu((12, 0)) for _ in range(6))),
        (4, 12, ()),
        (4, 12, tuple(_gpu((10, 3)) for _ in range(4))),
        (4, None, tuple(_gpu((12, 0)) for _ in range(4))),
    ):
        ctx = ParameterContext(
            recipe=RECIPE,
            checkpoint=ckpt,
            world_size=world,
            lcm_shards=lcm,
            gpus=gpus,
            command="export",
        )
        assert params.unified_export_entries(ctx, kernel_cache=kcache, staging_dir=staging) is None
        assert "--offload-extents-dir" not in params.reproduction_args(ctx)
        assert "shared slab extents" not in params.status_parts(ctx)
    params.validate(
        ParameterContext(
            recipe=RECIPE,
            checkpoint=ckpt,
            world_size=4,
            lcm_shards=12,
            gpus=tuple(_gpu((10, 3)) for _ in range(4)),
            command="export",
        )
    )

    # 2. Pure-resident multi-TP canonical atom sharing uses ignition's internal lcm_atom_dir
    #    in prepare_rank() without mutating config.parameters or leaking --offload-extents-dir.
    resolved_sm120 = bootstrap._resolve_resident_canonical_offload_params(
        params.tiered_moe_offload,
        lcm_shards=12,
        lcm_atom_dir=atom_dir,
        tmx_source=None,
        device_capability=(12, 0),
    )
    assert resolved_sm120.enabled is False
    assert resolved_sm120.extents_dir == str(atom_dir / "canonical-mxfp4-extents")
    assert resolved_sm120.auto_extents_dir is True
    assert resolved_sm120.uses_shared_extents is True
    assert resolved_sm120.reproduction_args(ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=4)) == []
    assert resolved_sm120.status_parts(ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=4)) == []

    # SM121 is supported; SM103, single-TP (lcm<=1/None), missing lcm_atom_dir, TrellisMX,
    # explicit extents_dir, and offload-enabled all stay unchanged.
    resolved_sm121 = bootstrap._resolve_resident_canonical_offload_params(
        params.tiered_moe_offload,
        lcm_shards=6,
        lcm_atom_dir=atom_dir,
        tmx_source=None,
        device_capability=lambda: (12, 1),
    )
    assert resolved_sm121.extents_dir == str(atom_dir / "canonical-mxfp4-extents")

    def _forbid_cap():
        raise AssertionError("device_capability must not be queried when preconditions fail")

    assert bootstrap._resolve_resident_canonical_offload_params(
        params.tiered_moe_offload, lcm_shards=12, lcm_atom_dir=atom_dir, tmx_source=None, device_capability=(10, 3),
    ) is params.tiered_moe_offload
    assert bootstrap._resolve_resident_canonical_offload_params(
        params.tiered_moe_offload, lcm_shards=None, lcm_atom_dir=atom_dir, tmx_source=None, device_capability=_forbid_cap,
    ) is params.tiered_moe_offload
    assert bootstrap._resolve_resident_canonical_offload_params(
        params.tiered_moe_offload, lcm_shards=1, lcm_atom_dir=atom_dir, tmx_source=None, device_capability=_forbid_cap,
    ) is params.tiered_moe_offload
    assert bootstrap._resolve_resident_canonical_offload_params(
        params.tiered_moe_offload, lcm_shards=12, lcm_atom_dir=None, tmx_source=None, device_capability=_forbid_cap,
    ) is params.tiered_moe_offload
    assert bootstrap._resolve_resident_canonical_offload_params(
        params.tiered_moe_offload, lcm_shards=12, lcm_atom_dir=atom_dir, tmx_source=object(), device_capability=_forbid_cap,
    ) is params.tiered_moe_offload
    explicit_dir = str(tmp_path / "custom-extents")
    explicit_offload = replace(params.tiered_moe_offload, extents_dir=explicit_dir)
    assert bootstrap._resolve_resident_canonical_offload_params(
        explicit_offload, lcm_shards=12, lcm_atom_dir=atom_dir, tmx_source=None, device_capability=_forbid_cap,
    ) is explicit_offload
    enabled_offload = replace(params.tiered_moe_offload, enabled=True)
    assert bootstrap._resolve_resident_canonical_offload_params(
        enabled_offload, lcm_shards=12, lcm_atom_dir=atom_dir, tmx_source=None, device_capability=_forbid_cap,
    ) is enabled_offload

    # 3. Explicit --offload-extents-dir (both arbitrary paths AND user paths directly under
    #    <kernel_cache>/tiered-moe-extents/...) is preserved verbatim in reproduction_args/status_parts,
    #    rejected on SM103, and rejected on pre-encoded MXFP4 CSF (both outside and inside export_options).
    kcache_user_dir = str(kcache / "tiered-moe-extents" / "user-custom")
    preencoded_ckpt = DeepSeek41Checkpoint(
        **{f.name: getattr(ckpt, f.name) for f in fields(ckpt)},
        preencoded_mxfp4_csf=True,
    )
    ctx_explicit = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        world_size=3,
        lcm_shards=12,
        gpus=tuple(_gpu((12, 1)) for _ in range(3)),
        command="export",
    )
    for user_dir in (explicit_dir, kcache_user_dir):
        user_params = replace(
            params,
            tiered_moe_offload=replace(params.tiered_moe_offload, extents_dir=user_dir),
        )
        assert user_params.tiered_moe_offload.reproduction_args(ctx_explicit) == [
            "--offload-extents-dir",
            user_dir,
        ]
        assert user_params.tiered_moe_offload.status_parts(ctx_explicit) == ["shared slab extents"]
        with pytest.raises(UsageError, match="SM120/SM121"):
            user_params.validate(
                ParameterContext(
                    recipe=RECIPE,
                    checkpoint=ckpt,
                    world_size=4,
                    lcm_shards=12,
                    gpus=tuple(_gpu((10, 3)) for _ in range(4)),
                    command="export",
                )
            )
        for bad_lcm in (None, 1):
            with pytest.raises(UsageError, match="pre-encoded MXFP4 CSF"):
                user_params.validate(
                    ParameterContext(
                        recipe=RECIPE,
                        checkpoint=preencoded_ckpt,
                        world_size=4,
                        lcm_shards=bad_lcm,
                        gpus=tuple(_gpu((12, 0)) for _ in range(4)),
                        command="export",
                    )
                )
        # Active ignition export_options() must NEVER misclassify or suppress user --offload-extents-dir.
        for active_lcm in (1, 4, 12):
            with core_snapshot.export_options(
                None, kernel_cache=kcache, lcm_atom_dir=atom_dir, lcm_shards=active_lcm,
            ):
                assert user_params.tiered_moe_offload.reproduction_args(ctx_explicit) == [
                    "--offload-extents-dir",
                    user_dir,
                ]
                assert user_params.tiered_moe_offload.status_parts(ctx_explicit) == ["shared slab extents"]
                with pytest.raises(UsageError, match="SM120/SM121"):
                    user_params.validate(
                        ParameterContext(
                            recipe=RECIPE,
                            checkpoint=ckpt,
                            world_size=4,
                            lcm_shards=active_lcm,
                            gpus=tuple(_gpu((10, 3)) for _ in range(4)),
                            command="export",
                        )
                    )
                if active_lcm <= 1:
                    with pytest.raises(UsageError, match="pre-encoded MXFP4 CSF"):
                        user_params.validate(
                            ParameterContext(
                                recipe=RECIPE,
                                checkpoint=preencoded_ckpt,
                                world_size=4,
                                lcm_shards=active_lcm,
                                gpus=tuple(_gpu((12, 0)) for _ in range(4)),
                                command="export",
                            )
                        )

    # Even auto_extents_dir=True fails closed in validate() on SM103 and pre-encoded non-canonical CSF.
    auto_only_params = replace(params, tiered_moe_offload=resolved_sm120)
    with pytest.raises(UsageError, match="SM120/SM121"):
        auto_only_params.validate(
            ParameterContext(
                recipe=RECIPE,
                checkpoint=ckpt,
                world_size=4,
                lcm_shards=12,
                gpus=tuple(_gpu((10, 3)) for _ in range(4)),
                command="export",
            )
        )
    with pytest.raises(UsageError, match="pre-encoded MXFP4 CSF"):
        auto_only_params.validate(
            ParameterContext(
                recipe=RECIPE,
                checkpoint=preencoded_ckpt,
                world_size=4,
                lcm_shards=1,
                gpus=tuple(_gpu((12, 0)) for _ in range(4)),
                command="export",
            )
        )

    # 4. --enable-offload unified_export_variants() suppresses auto-staged extents_dir in-process
    #    for BOTH staging_dir and staging_dir=None via explicit auto_extents_dir=True, while
    #    preserving explicit user --offload-extents-dir (including under kcache/tiered-moe-extents/).
    offload_params = replace(
        params,
        tiered_moe_offload=replace(params.tiered_moe_offload, enabled=True),
    )
    ctx_off = ParameterContext(
        recipe=RECIPE,
        checkpoint=ckpt,
        world_size=4,
        lcm_shards=4,
        gpus=tuple(_gpu((12, 0)) for _ in range(4)),
        command="export",
    )
    for stage_arg in (staging, None):
        off_entries = offload_params.unified_export_entries(ctx_off, kernel_cache=kcache, staging_dir=stage_arg)
        assert off_entries is not None and len(off_entries) == 2
        expected_dir = off_entries[0].parameters.tiered_moe_offload.extents_dir
        assert expected_dir is not None
        for off_entry in off_entries:
            assert off_entry.parameters.tiered_moe_offload.auto_extents_dir is True
            assert "--offload-extents-dir" not in off_entry.parameters.reproduction_args(ctx_off)
        assert "shared slab extents" not in off_entries[0].parameters.status_parts(ctx_off)

        explicit_offload_params = replace(
            params,
            tiered_moe_offload=replace(
                params.tiered_moe_offload, enabled=True, extents_dir=kcache_user_dir,
            ),
        )
        explicit_entries = explicit_offload_params.unified_export_entries(
            ctx_off, kernel_cache=kcache, staging_dir=stage_arg,
        )
        assert explicit_entries is not None and len(explicit_entries) == 2
        for explicit_entry in explicit_entries:
            assert explicit_entry.parameters.tiered_moe_offload.auto_extents_dir is False
            repro = explicit_entry.parameters.tiered_moe_offload.reproduction_args(ctx_off)
            assert "--offload-extents-dir" in repro and kcache_user_dir in repro
        assert explicit_entries[0].parameters.tiered_moe_offload.status_parts(ctx_off) == [
            "shared slab extents"
        ]


def test_adjust_weights_and_headroom_parent_child_agreement_across_offload_and_resident(tmp_path: Path):
    from ignition import planning
    from ignition.parameters import ParameterContext

    ckpt = RECIPE.checkpoints[0]
    gpus4 = tuple(_gpu((12, 0)) for _ in range(4))
    kcache = tmp_path / "kcache"
    staging = tmp_path / "shared"
    base_weights_tp4 = RECIPE.base_weights_bytes(ckpt, 4, RECIPE.parameters.speculation)
    plain_csf_ctx = ParameterContext(
        recipe=RECIPE, checkpoint=ckpt, world_size=4, gpus=gpus4, command="export",
    )
    expected_csf_tp4 = RECIPE.parameters.adjust_weights_bytes(base_weights_tp4, plain_csf_ctx)
    assert expected_csf_tp4 < base_weights_tp4
    expected_offload_tp4 = (
        base_weights_tp4 - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes // 4
    )
    base_headroom = 2 * planning.HEADROOM_BYTES

    # 1. --tp 4 --enable-offload (lcm_shards=4) and --tp 2,4 --enable-offload (lcm_shards=4):
    #    parent export and resident child BOTH plan CSF bytes and full headroom (matching
    #    weights.py canonical CSF execution), while offload child plans native - offloaded/4.
    offload_parent = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True),
    )
    for lcm in (4, 12):
        ctx_parent = ParameterContext(
            recipe=RECIPE, checkpoint=ckpt, world_size=4, lcm_shards=lcm, gpus=gpus4, command="export",
        )
        entries = offload_parent.unified_export_entries(ctx_parent, kernel_cache=kcache, staging_dir=staging)
        assert entries is not None and len(entries) == 2
        res_params = entries[0].parameters
        off_params = entries[1].parameters
        assert offload_parent._uses_canonical_resident_csf(ctx_parent) is True
        assert res_params._uses_canonical_resident_csf(ctx_parent) is True
        assert off_params._uses_canonical_resident_csf(ctx_parent) is False
        assert offload_parent.adjust_weights_bytes(base_weights_tp4, ctx_parent) == expected_csf_tp4
        assert res_params.adjust_weights_bytes(base_weights_tp4, ctx_parent) == expected_csf_tp4
        assert off_params.adjust_weights_bytes(base_weights_tp4, ctx_parent) == expected_offload_tp4
        assert offload_parent.adjust_headroom_bytes(base_headroom, ctx_parent) == base_headroom
        assert res_params.adjust_headroom_bytes(base_headroom, ctx_parent) == base_headroom
        assert off_params.adjust_headroom_bytes(base_headroom, ctx_parent) == base_headroom

    # 2. Single-slab --enable-offload (no --tp: lcm_shards=None on parent, lcm_shards=1 on children):
    #    parent and resident child BOTH plan native bytes; resident child applies 96 GiB SM120
    #    TP=4 base headroom discount; offload child plans native - offloaded/4.
    ctx_single_parent = ParameterContext(
        recipe=RECIPE, checkpoint=ckpt, world_size=4, lcm_shards=None, gpus=gpus4, command="export",
    )
    ctx_single_child = ParameterContext(
        recipe=RECIPE, checkpoint=ckpt, world_size=4, lcm_shards=1, gpus=gpus4, command="export",
    )
    single_entries = offload_parent.unified_export_entries(
        ctx_single_parent, kernel_cache=kcache, staging_dir=staging,
    )
    assert single_entries is not None and len(single_entries) == 2
    res_single, off_single = single_entries[0].parameters, single_entries[1].parameters
    assert offload_parent._uses_canonical_resident_csf(ctx_single_parent) is False
    assert res_single._uses_canonical_resident_csf(ctx_single_child) is False
    assert offload_parent.adjust_weights_bytes(base_weights_tp4, ctx_single_parent) == base_weights_tp4
    assert res_single.adjust_weights_bytes(base_weights_tp4, ctx_single_child) == base_weights_tp4
    assert off_single.adjust_weights_bytes(base_weights_tp4, ctx_single_child) == expected_offload_tp4
    assert res_single.adjust_headroom_bytes(base_headroom, ctx_single_child) == base_headroom - planning.HEADROOM_BYTES

    # 3. Serve/offload-only with lcm_shards=4 never claims canonical resident CSF.
    ctx_serve = ParameterContext(
        recipe=RECIPE, checkpoint=ckpt, world_size=4, lcm_shards=4, gpus=gpus4, command="serve",
    )
    assert offload_parent._uses_canonical_resident_csf(ctx_serve) is False
    assert offload_parent.adjust_weights_bytes(base_weights_tp4, ctx_serve) == expected_offload_tp4

    # 4. Plain multi-TP resident (--tp 3,4, lcm_shards=12) and explicit --offload-extents-dir:
    ctx_plain_tp4 = ParameterContext(
        recipe=RECIPE, checkpoint=ckpt, world_size=4, lcm_shards=12, gpus=gpus4, command="export",
    )
    assert RECIPE.parameters.adjust_weights_bytes(base_weights_tp4, ctx_plain_tp4) == expected_csf_tp4
    assert RECIPE.parameters.adjust_headroom_bytes(base_headroom, ctx_plain_tp4) == base_headroom

    shared_params = replace(
        RECIPE.parameters,
        tiered_moe_offload=replace(
            RECIPE.parameters.tiered_moe_offload,
            extents_dir=str(tmp_path / "extents"),
        ),
    )
    assert isinstance(shared_params, DeepSeek41Parameters)
    assert shared_params._uses_canonical_resident_csf(ctx_plain_tp4) is True
    assert shared_params.adjust_weights_bytes(base_weights_tp4, ctx_plain_tp4) == expected_csf_tp4
    assert shared_params.adjust_headroom_bytes(base_headroom, ctx_plain_tp4) == base_headroom
    for lcm in (None, 1):
        ctx_non_canonical = ParameterContext(
            recipe=RECIPE, checkpoint=ckpt, world_size=4, lcm_shards=lcm, gpus=gpus4, command="export",
        )
        assert shared_params._uses_canonical_resident_csf(ctx_non_canonical) is False
        assert shared_params.adjust_weights_bytes(base_weights_tp4, ctx_non_canonical) == base_weights_tp4
        assert (
            shared_params.adjust_headroom_bytes(base_headroom, ctx_non_canonical)
            == base_headroom - planning.HEADROOM_BYTES
        )


def test_configure_skips_shard_hashing_for_preencoded_w31_mxfp4_csf(tmp_path: Path, monkeypatch):
    """Pre-encoded w31 MXFP4 CSF checkpoints must be detected from metadata BEFORE hashing ~510 GB of shards."""
    import json
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.deepseek41.recipe import _inspect_trellismx_replacement

    def _forbid_hashing(cls, manifest):
        raise AssertionError("TieredMoeAttachment.configure() must not hash shards on pre-encoded w31 MXFP4 CSF")

    monkeypatch.setattr(TieredMoeAttachment, "checkpoint_key_for", classmethod(_forbid_hashing))

    # Build two pre-encoded w31 manifests: (a) DeepSeek41 config.json quant_method="mxfp4_csf",
    # and (b) header-only .mxfp4_csf_fixed tensor names without config.json.
    cfg_dir = tmp_path / "ds41_preencoded_cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps({
            "model_type": "deepseek_v41",
            "quantization_config": {
                "quant_method": "mxfp4_csf",
                "format_version": 1,
                "weight_scale_encoding": "csf",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            },
        })
    )
    manifest_cfg = SimpleNamespace(
        snapshot=cfg_dir,
        metadata_path=cfg_dir,
        tensors={},
        shards=(SimpleNamespace(path="model-00001.safetensors", header_sha256="a" * 64),),
    )
    manifest_hdr = SimpleNamespace(
        snapshot=tmp_path / "no_cfg",
        metadata_path=tmp_path / "no_cfg",
        tensors={"layers.0.ffn.experts.0.w1.scale.mxfp4_csf_fixed": object()},
        shards=(SimpleNamespace(path="model-00001.safetensors", header_sha256="b" * 64),),
    )

    common_kwargs = dict(
        model_tag="deepseek41",
        num_layers=2,
        num_experts=4,
        hidden_size=256,
        intermediate_size=128,
        top_k=2,
        kernel_cache=tmp_path / "kcache",
        rank=0,
        world_size=4,
    )
    for manifest in (manifest_cfg, manifest_hdr):
        # Canonical resident (lcm_shards > 1): falls back to unshared resident weights with ZERO hashing.
        res_params = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path / "ext"))
        att = TieredMoeAttachment.configure(res_params, manifest=manifest, lcm_shards=12, **common_kwargs)
        assert att.slab_packer is None
        assert att.packer is None
        assert att.shares_resident_slabs is False

        # Offload: fails fast BEFORE hashing shards.
        off_params = TieredMoeOffloadParameters(enabled=True, predictor_mode="none")
        with pytest.raises(ValueError, match="pre-encoded MXFP4 CSF"):
            TieredMoeAttachment.configure(off_params, manifest=manifest, lcm_shards=12, **common_kwargs)

        # Non-canonical explicit --offload-extents-dir: fails fast BEFORE hashing shards.
        with pytest.raises(ValueError, match="pre-encoded MXFP4 CSF"):
            TieredMoeAttachment.configure(res_params, manifest=manifest, lcm_shards=None, **common_kwargs)

    # TrellisMX external experts bypass the pre-encoded MXFP4 CSF check cleanly.
    tmx_att = TieredMoeAttachment.configure(
        TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path / "tmx_ext")),
        manifest=manifest_cfg,
        checkpoint_key="sha256:" + "1" * 64,
        external_experts=True,
        lcm_shards=12,
        **common_kwargs,
    )
    assert tmx_att.shares_resident_slabs is True

    # NVFP4 CSF (Qwen3.8-style .csf32_bases + NVFP4 config.json) must NOT be misclassified as MXFP4 CSF.
    nvfp4_dir = tmp_path / "qwen38_nvfp4_csf"
    nvfp4_dir.mkdir()
    (nvfp4_dir / "config.json").write_text(
        json.dumps({
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.experts": {
                        "quant_algo": "NVFP4",
                        "group_size": 16,
                        "weight_scale_encoding": "csf_32x2_v1",
                    }
                },
            }
        })
    )
    nvfp4_manifest = SimpleNamespace(
        snapshot=nvfp4_dir,
        metadata_path=nvfp4_dir,
        tensors={"model.language_model.layers.0.mlp.experts.0.w1.weight_scale.csf32_bases": object()},
        shards=(),
    )
    assert TieredMoeAttachment._manifest_has_preencoded_mxfp4_csf(nvfp4_manifest) is False

    # Planning-time inspection + validate() rejects --enable-offload / non-canonical --offload-extents-dir early.
    inspected = _inspect_trellismx_replacement(cfg_dir, RECIPE.checkpoints[0])
    assert isinstance(inspected, DeepSeek41Checkpoint)
    assert inspected.preencoded_mxfp4_csf is True
    gpus4 = tuple(_gpu((12, 0)) for _ in range(4))
    with pytest.raises(UsageError, match="pre-encoded MXFP4 CSF"):
        replace(
            RECIPE.parameters,
            tiered_moe_offload=replace(RECIPE.parameters.tiered_moe_offload, enabled=True),
        ).validate(ParameterContext(recipe=RECIPE, checkpoint=inspected, world_size=4, gpus=gpus4, command="export"))
    with pytest.raises(UsageError, match="pre-encoded MXFP4 CSF"):
        replace(
            RECIPE.parameters,
            tiered_moe_offload=replace(
                RECIPE.parameters.tiered_moe_offload, extents_dir=str(tmp_path / "user_ext"),
            ),
        ).validate(ParameterContext(recipe=RECIPE, checkpoint=inspected, world_size=4, gpus=gpus4, command="export"))


def test_deepseek41_identity_payload_separates_csf_and_native_codecs():
    """tuning_payload / identity_payload must include effective expert_scale_compression so CSF and native never collide."""
    import hashlib
    import json
    from hyperflare_recipes.recipes.deepseek41 import bootstrap
    from hyperflare_recipes.recipes.deepseek41.weights import effective_backbone_scale_compression

    cfg = {"model_type": "deepseek_v41"}
    headers = ["hdr0", "hdr1"]

    eff_plain_csf = effective_backbone_scale_compression("csf", share_expert_slabs=False, lcm_shards=None)
    eff_plain_native = effective_backbone_scale_compression(None, share_expert_slabs=False, lcm_shards=None)
    eff_canon_csf = effective_backbone_scale_compression("csf", share_expert_slabs=True, lcm_shards=4)
    eff_single_slab = effective_backbone_scale_compression("csf", share_expert_slabs=True, lcm_shards=1)
    eff_offload = effective_backbone_scale_compression("csf", offload_enabled=True, lcm_shards=4)
    eff_trellismx = effective_backbone_scale_compression("csf", trellismx=True)

    assert eff_plain_csf == "csf"
    assert eff_canon_csf == "csf"
    assert eff_plain_native is None
    assert eff_single_slab is None
    assert eff_offload is None
    assert eff_trellismx is None

    p_csf = bootstrap._preparation_identity_payload(
        cfg, headers, world_size=4, expert_scale_compression=eff_canon_csf,
    )
    p_plain_csf = bootstrap._preparation_identity_payload(
        cfg, headers, world_size=4, expert_scale_compression=eff_plain_csf,
    )
    p_native = bootstrap._preparation_identity_payload(
        cfg, headers, world_size=4, expert_scale_compression=eff_single_slab,
    )
    p_offload = bootstrap._preparation_identity_payload(
        cfg, headers, world_size=4, expert_scale_compression=eff_offload,
    )
    p_trellismx = bootstrap._preparation_identity_payload(
        cfg, headers, world_size=4, expert_scale_compression=eff_trellismx, trellismx_manifest_sha256="ab" * 32,
    )
    assert p_csf["expert_scale_compression"] == "csf"
    assert p_csf == p_plain_csf
    # Native / offloaded / TrellisMX omit expert_scale_compression to preserve existing tuning cache keys.
    assert "expert_scale_compression" not in p_native
    assert p_native == {
        "config": cfg,
        "headers": headers,
        "world_size": 4,
        "contract": "deepseek41.graph-inputs.v1",
    }
    assert p_offload == p_native
    assert "expert_scale_compression" not in p_trellismx

    id_csf = hashlib.sha256(json.dumps(p_csf, sort_keys=True).encode()).hexdigest()
    id_native = hashlib.sha256(json.dumps(p_native, sort_keys=True).encode()).hexdigest()
    assert id_csf != id_native


def test_bind_weights_falls_back_cleanly_for_preencoded_w31_mxfp4_csf(tmp_path: Path):
    """Pre-encoded mxfp4_csf checkpoints (w13_layout='w31') must fall back to unshared resident weights across all layers."""
    from b12x.moe import fused_moe
    from hyperflare_recipes.components.tiered_moe.runtime import TieredMoeAttachment
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters

    params = TieredMoeOffloadParameters(enabled=False, extents_dir=str(tmp_path / "extents"))
    attachment = TieredMoeAttachment.configure(
        params,
        model_tag="deepseek41",
        num_layers=2,
        num_experts=4,
        hidden_size=256,
        intermediate_size=128,
        top_k=2,
        kernel_cache=tmp_path / "kcache",
        checkpoint_key="sha256:" + "d" * 64,
        rank=0,
        world_size=4,
        lcm_shards=12,
    )
    assert attachment.shares_resident_slabs is True
    assert attachment.slab_packer is not None
    assert attachment.slab_packer.lcm_shards == 12

    def _make_mxfp4_csf_layer(w13_layout: str):
        experts = object.__new__(fused_moe.PreparedExperts)
        object.__setattr__(
            experts,
            "_impl",
            SimpleNamespace(
                plan=SimpleNamespace(quant_mode="w4a8_mx", source_format="fp4_e8m0_k32", w13_layout=w13_layout),
                representation=SimpleNamespace(
                    quant_mode="w4a8_mx",
                    value=SimpleNamespace(
                        source_format="fp4_e8m0_k32",
                        w13_rp=torch.zeros((4, 256, 128), dtype=torch.uint8),
                        w2_rp=torch.zeros((4, 256, 64), dtype=torch.uint8),
                    ),
                ),
                nvfp4_csf=SimpleNamespace(first="csf_w1", second="csf_w2"),
            ),
        )
        return experts

    # Layer 0 is w13 while layer 1 is pre-encoded w31: bind_weights must inspect ALL layers, not just resident[0].
    fake_weights = SimpleNamespace(
        layers=(
            SimpleNamespace(experts=SimpleNamespace(experts=_make_mxfp4_csf_layer("w13"))),
            SimpleNamespace(experts=SimpleNamespace(experts=_make_mxfp4_csf_layer("w31"))),
        )
    )

    result = attachment.bind_weights(fake_weights, device=torch.device("cpu"), core_storage=None)
    assert result is None
    assert attachment.slab_packer is None
    assert attachment.shares_resident_slabs is False
    assert attachment.uses_canonical_w4a8_atoms is False
    assert attachment.zero_ranges() == ()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and SM120 CUDA device",
)
def test_cuda_lcm12_canonical_csf_resident_repack_bit_exact_tp3_and_tp4(tmp_path: Path):
    """End-to-end REAL b12x MXFP4 CSF -> LCM=12 canonical atoms -> strided load -> CUDAGraph repack bit-exact."""
    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components.tiered_moe.packer import TieredExpertExtentPacker, TieredMoeConfig
    from hyperflare_recipes.recipes.deepseek41.bootstrap import _capture_w4a8_resident_repack

    def _apply_strided_to_gpu(specs, target_buffers):
        for spec in specs:
            seg_bytes = Path(spec.source_path).read_bytes()
            for field in spec.fields:
                matched = next(
                    (
                        (base, buf)
                        for base, (buf, nbytes) in target_buffers.items()
                        if base <= field.address < base + nbytes
                    ),
                    None,
                )
                assert matched is not None
                base_addr, buf = matched
                flat_cpu = buf.detach().cpu().view(torch.uint8).reshape(-1).clone()
                rel_dst_base = field.address - base_addr
                inner_count = int(getattr(field, "inner_count", 1))
                inner_src_stride = int(getattr(field, "inner_source_stride", 0))
                inner_dst_stride = int(getattr(field, "inner_destination_stride", 0))
                for r in range(spec.record_count):
                    rec_src = spec.source_offset + r * spec.record_stride + field.source_offset
                    rec_dst = rel_dst_base + r * field.destination_stride
                    for i in range(inner_count):
                        src_off = rec_src + i * inner_src_stride
                        dst_off = rec_dst + i * inner_dst_stride
                        chunk = seg_bytes[src_off : src_off + field.nbytes]
                        assert len(chunk) == field.nbytes
                        flat_cpu[dst_off : dst_off + field.nbytes] = torch.frombuffer(
                            bytearray(chunk), dtype=torch.uint8,
                        )
                buf.view(torch.uint8).reshape(-1).copy_(flat_cpu.to(buf.device))

    device = torch.device("cuda", 0)
    H = 5120
    I_full = 2304  # Exact DS41 geometry: LCM=12 -> I_atom=192; TP=4 -> 576 (n64), TP=3 -> 768 (rp).
    M = 12
    E = 5  # Exercises full chunk_experts=2 chunks + 1-expert tail on TP=3.
    gen = torch.Generator().manual_seed(410034)
    w3_full = torch.randint(0, 256, (E, I_full, H // 2), generator=gen, dtype=torch.uint8)
    w1_full = torch.randint(0, 256, (E, I_full, H // 2), generator=gen, dtype=torch.uint8)
    w2_full = torch.randint(0, 256, (E, H, I_full // 2), generator=gen, dtype=torch.uint8)
    w3_sf_full = torch.randint(120, 122, (E, I_full, H // 32), generator=gen, dtype=torch.uint8)
    w1_sf_full = torch.randint(120, 122, (E, I_full, H // 32), generator=gen, dtype=torch.uint8)
    w2_sf_full = torch.randint(120, 122, (E, H, I_full // 32), generator=gen, dtype=torch.uint8)
    ones = torch.ones(E, dtype=torch.float32, device=device)

    extents_dir = tmp_path / "cuda_lcm12_csf"
    ckpt_key = "sha256:" + "c" * 64
    kcache = tmp_path / "kernels"

    def _prepare_real_b12x_csf(rank: int, world: int):
        I_local = I_full // world
        row0, row1 = rank * I_local, (rank + 1) * I_local
        col0, col1 = rank * (I_local // 2), (rank + 1) * (I_local // 2)
        scol0, scol1 = rank * (I_local // 32), (rank + 1) * (I_local // 32)
        w13_log = torch.cat((w3_full[:, row0:row1, :], w1_full[:, row0:row1, :]), dim=1).contiguous().to(device)
        w2_log = w2_full[:, :, col0:col1].contiguous().to(device)
        w13_sf = torch.cat((w3_sf_full[:, row0:row1, :], w1_sf_full[:, row0:row1, :]), dim=1).contiguous().to(device)
        w2_sf = w2_sf_full[:, :, scol0:scol1].contiguous().to(device)
        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
            geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
            constraints=moe.WeightPlanConstraints(scale_compression="csf"),
        )
        packed = moe.PackedWeights(
            w13=w13_log,
            w2=w2_log,
            w13_block_scales=w13_sf,
            w2_block_scales=w2_sf,
            w13_global_scales=ones.clone(),
            w2_global_scales=ones.clone(),
        )
        scale_scratch = (
            torch.empty(w13_sf.numel() * 2, dtype=torch.uint8, device=device),
            torch.empty(w2_sf.numel() * 2, dtype=torch.uint8, device=device),
        )
        return moe.prepare_weights(plan=plan, weights=packed, scale_scratch=scale_scratch)

    # 1. Pack all 12 canonical atoms via TP=4 rank 0..3 (C=3, n64_repack=True, REAL b12x MXFP4 CSF).
    for rank in range(4):
        prepared = _prepare_real_b12x_csf(rank, 4)
        assert prepared._impl.nvfp4_csf is not None
        assert bool(prepared._impl.representation.value.n64_repack) is True
        cfg = TieredMoeConfig(
            num_layers=1, num_experts=E, hidden_size=H, intermediate_size=I_full // 4,
            top_k=6, extents_dir=extents_dir, rank=rank, world_size=4, checkpoint_key=ckpt_key,
        )
        packer = TieredExpertExtentPacker(cfg, lcm_shards=M)
        packer.attach_resident_layer(0, prepared)
        packer.finalize()
        assert packer.layout.csf_resident_scales is True
        assert packer.layout.b_w1s == 0 and packer.layout.b_w2s == 0
        assert not packer.sfb_dir.exists()
        packer.close()

    # 2. Verify BOTH TP=4 (I_local=576, n64_repack=True, chunk_experts=16)
    #    AND TP=3 (I_local=768, n64_repack=False, chunk_experts=2) on rank 0 against real b12x.
    for world, I_local, expect_n64, chunk_experts in (
        (4, 576, True, 16),
        (3, 768, False, 2),
    ):
        prepared = _prepare_real_b12x_csf(0, world)
        impl = prepared._impl
        assert impl.nvfp4_csf is not None
        assert bool(impl.representation.value.n64_repack) is expect_n64
        ref_w1 = impl.w1_fp4.clone()
        ref_w2 = impl.w2_fp4.clone()
        ref_csf_w1 = impl.nvfp4_csf.first.scales.storage.clone()
        ref_csf_w2 = impl.nvfp4_csf.second.scales.storage.clone()

        cfg = TieredMoeConfig(
            num_layers=1, num_experts=E, hidden_size=H, intermediate_size=I_local,
            top_k=6, extents_dir=extents_dir, rank=0, world_size=world, checkpoint_key=ckpt_key,
        )
        packer = TieredExpertExtentPacker(cfg, lcm_shards=M)
        packer.attach_resident_layer(0, prepared)
        assert packer.layout.csf_resident_scales is True
        assert all(packer._atom_reuse[c] is True for c in range(M // world))
        assert not packer.sfb_dir.exists()

        zero_ptrs = {ptr for ptr, _ in packer.resident_zero_ranges()}
        assert zero_ptrs == {int(impl.w1_fp4.data_ptr()), int(impl.w2_fp4.data_ptr())}
        assert int(impl.nvfp4_csf.first.scales.storage.data_ptr()) not in zero_ptrs
        assert int(impl.nvfp4_csf.second.scales.storage.data_ptr()) not in zero_ptrs

        fake_layer = SimpleNamespace(experts=SimpleNamespace(experts=prepared))
        stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        tuning_graphs, _bindings, buffers, scratch = _capture_w4a8_resident_repack(
            (fake_layer,),
            hidden_size=H,
            intermediate_size=I_local,
            device=device,
            stream=stream,
            graph_pool=pool,
            core_storage=None,
            serving_graph_names=("decode1",),
            chunk_experts=chunk_experts,
            kernel_cache=kcache,
        )
        try:
            assert scratch is None

            specs = packer.build_strided_initializers(repack_flag=buffers["w4a8_repack_needed"])
            assert not any("sfb" in (s.payload_name or "") for s in specs)
            assert any(s.payload_name == "shared/w4a8-repack-flag" for s in specs)

            impl.w1_fp4.zero_()
            impl.w2_fp4.zero_()
            buffers["w4a8_repack_needed"].zero_()
            buffers["w4a8_repack_ready"].zero_()
            buffers["w4a8_repack_status"].fill_(-1)

            _apply_strided_to_gpu(
                specs,
                {
                    int(impl.w1_fp4.data_ptr()): (impl.w1_fp4, impl.w1_fp4.numel() * impl.w1_fp4.element_size()),
                    int(impl.w2_fp4.data_ptr()): (impl.w2_fp4, impl.w2_fp4.numel() * impl.w2_fp4.element_size()),
                    int(buffers["w4a8_repack_needed"].data_ptr()): (buffers["w4a8_repack_needed"], 4),
                },
            )
            assert int(buffers["w4a8_repack_needed"].item()) == 1
            assert not torch.equal(impl.w1_fp4, ref_w1)
            assert not torch.equal(impl.w2_fp4, ref_w2)

            with torch.cuda.stream(stream):
                tuning_graphs["w4a8_resident_repack"].graph.replay()
            stream.synchronize()

            assert torch.equal(impl.w1_fp4, ref_w1)
            assert torch.equal(impl.w2_fp4, ref_w2)
            assert torch.equal(impl.nvfp4_csf.first.scales.storage, ref_csf_w1)
            assert torch.equal(impl.nvfp4_csf.second.scales.storage, ref_csf_w2)
            assert int(buffers["w4a8_repack_needed"].item()) == 0
            assert int(buffers["w4a8_repack_ready"].item()) == 1
            assert int(buffers["w4a8_repack_status"].item()) == 0

            # Second replay must be an idempotent no-op (repack_needed == 0).
            with torch.cuda.stream(stream):
                tuning_graphs["w4a8_resident_repack"].graph.replay()
            stream.synchronize()
            assert torch.equal(impl.w1_fp4, ref_w1)
            assert torch.equal(impl.w2_fp4, ref_w2)
        finally:
            tuning_graphs["w4a8_resident_repack"].graph.reset()
            packer.close()


def test_deepseek_weight_loader_load_attention_output_forwards_kwargs(monkeypatch):
    """DeepSeekWeightLoader.load_attention_output must forward **kwargs to BlockFP8WeightLoader."""
    from hyperflare_recipes.components.block_fp8_weights import BlockFP8WeightLoader
    from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader

    captured: list[tuple[str, object, bool, dict[str, object]]] = []

    def _fake_super_load(self, prefix, groups, *, pad=False, **kwargs):
        captured.append((prefix, groups, pad, dict(kwargs)))
        return ("sentinel", prefix, groups, pad, kwargs)

    monkeypatch.setattr(BlockFP8WeightLoader, "load_attention_output", _fake_super_load)

    loader = DeepSeekWeightLoader.__new__(DeepSeekWeightLoader)
    loader.config = SimpleNamespace(is_exl3=False)
    loader._sources = {}

    result = loader.load_attention_output(
        "model.layers.0.self_attn",
        (0, 24),
        pad=True,
        temporary=True,
        precompact_wob=True,
    )
    assert result[0] == "sentinel"
    assert captured == [
        (
            "model.layers.0.self_attn",
            (0, 24),
            True,
            {"temporary": True, "precompact_wob": True},
        )
    ]


def test_canonical_resident_atoms_skip_non_primary_tuning_replicas(tmp_path):
    """Only primary replica (tuning_replica is None or index == 0) packs canonical atoms."""
    from hyperflare_recipes.recipes.deepseek41 import bootstrap

    params = DeepSeek41Parameters()
    atom_dir = tmp_path / "lcm-atoms"

    def _forbid_cap():
        raise AssertionError("device_capability must not be queried on non-primary tuning replicas")

    # Primary cases: tuning_replica=None and tuning_replica.index==0 enable canonical atoms.
    for replica in (None, SimpleNamespace(index=0, count=4)):
        resolved = bootstrap._resolve_resident_canonical_offload_params(
            params.tiered_moe_offload,
            lcm_shards=12,
            lcm_atom_dir=atom_dir,
            tmx_source=None,
            device_capability=(12, 0),
            tuning_replica=replica,
        )
        assert resolved.extents_dir == str(atom_dir / "canonical-mxfp4-extents")
        assert resolved.auto_extents_dir is True
        assert resolved.uses_shared_extents is True

    # Non-primary tuning replicas (index > 0) skip canonical atom packing without touching CUDA.
    for idx in (1, 2, 3):
        skipped = bootstrap._resolve_resident_canonical_offload_params(
            params.tiered_moe_offload,
            lcm_shards=12,
            lcm_atom_dir=atom_dir,
            tmx_source=None,
            device_capability=_forbid_cap,
            tuning_replica=SimpleNamespace(index=idx, count=4),
        )
        assert skipped is params.tiered_moe_offload
        assert skipped.extents_dir is None
        assert skipped.uses_shared_extents is False
