# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct `ModelWeights` and `ModelConfig` directly from a signed core's `PreparedWeightCatalog`."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import re
from types import MappingProxyType

import torch

from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight
from hyperflare_recipes.components.steering import LayerSteeringV2, SteeringSidecarV2
from hyperflare_recipes.components.weights import (
    MLPWeights,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    W4A8_WEIGHT_PACK_STANDARD,
    normalize_w4a8_weight_pack,
    retained_storage_context,
    supports_w4a8_canonical_presplit,
)
from ignition.preparation import provenance
from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.progress import phase

from .config import ModelConfig, QUALIFIED_ENCODER_SCHEDULE, TEXT_GEOMETRY
from .steering import GlpSidecar, LayerSteering, SteeringSidecar
from .weights import (
    DSparkWeights,
    ExpertWeights,
    LayerWeights,
    ModelWeights,
    annotate_deepseek41_weights,
)


_VISION_GEOMETRY = {
    "num_hidden_layers": 32,
    "hidden_size": 1024,
    "num_attention_heads": 16,
    "intermediate_size": 2816,
    "patch_size": 14,
    "rope_theta": 10000,
    "downsample_ratio": 3,
    "max_image_tokens": 1024,
    "min_pixels": 295936,
    "max_wh_ratio": None,
}

_EXL3_VIEW_MARKERS = (".gate_suh", ".up_suh", ".down_svh", ".intermediate_rotations", ".trellis")


def _validate_supported_source_catalog(catalog) -> None:
    """Reject EXL3, TrellisMX/external-extent, and DFly2 source cores up front."""
    if catalog.external_extents:
        raise ValueError(
            "DeepSeek V4.1 prepared-weight rebuild does not support TrellisMX or external-extent offload cores"
        )
    view_names = catalog.views
    if any(any(marker in name for marker in _EXL3_VIEW_MARKERS) for name in view_names):
        raise ValueError("DeepSeek V4.1 prepared-weight rebuild does not support EXL3 cores")
    has_draft_views = any(name.startswith("weights.draft.") for name in view_names)
    if has_draft_views and "weights.draft.main_projection.weight.values" not in view_names:
        raise ValueError(
            "DeepSeek V4.1 prepared-weight rebuild only supports DSpark MTP draft cores (DFly2 draft cores are unsupported)"
        )


def reconstruct_model_config(importer, *, rank: int = 0) -> ModelConfig:
    """Reconstruct a validated DeepSeek V4.1 Flash `ModelConfig` from signed core metadata."""
    catalog = importer.rank_catalog(rank)
    _validate_supported_source_catalog(catalog)
    has_vision = any(name.startswith("weights.vision[") for name in catalog.views)
    has_dspark = "weights.draft.main_projection.weight.values" in catalog.views
    engram_manifest = importer.engram_manifest()
    if engram_manifest is None:
        raise ValueError("DeepSeek V4.1 rebuild requires an Engram manifest in the source core")
    tables = sorted(engram_manifest.get("tables", ()), key=lambda item: int(item["layer"]))
    for table in tables:
        encoding = str(table.get("encoding", "FP8_E4M3_E8M0"))
        if encoding != "FP8_E4M3_E8M0":
            raise ValueError(
                "DeepSeek V4.1 prepared-weight rebuild only supports FP8_E4M3_E8M0 Engram tables "
                f"(source core layer {int(table['layer'])} uses {encoding!r})"
            )
    layer_ids = [int(t["layer"]) for t in tables]
    num_embeddings = [int(t["rows"]) for t in tables]
    compressed_vocab = int(engram_manifest["compressed_vocabulary"])

    text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "model_type": "deepseek_v41_text",
        "hidden_act": "silu",
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "use_cache": True,
        "tie_word_embeddings": False,
        "max_position_embeddings": int((importer.serving_contract or {}).get("max_sequence_tokens") or 1048576),
        "rope_theta": 10000,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 16,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 65536,
        },
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "compress_rope_theta": 160000,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": layer_ids,
        "engram_vocab_size": 16000000,
        "engram_pad_token_id": int(engram_manifest.get("pad_token_id", 2)),
        "engram_compressed_vocab_size": compressed_vocab,
        "engram_num_embeddings": num_embeddings,
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
    }
    # Ensure `compress_ratios` covers the 3 DSpark layers as uncompressed sliding-window layers.
    if has_dspark and len(text["compress_ratios"]) == text["num_hidden_layers"]:
        text["compress_ratios"] = [*text["compress_ratios"], 0, 0, 0]

    raw = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "text_config": text,
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
            "activation_scheme": "dynamic",
        },
    }
    if has_vision:
        raw["vision_config"] = {"model_type": "deepseek_v41_vision", **_VISION_GEOMETRY}
        raw["image_token_id"] = 129264
    return ModelConfig.from_dict(raw)


def _require_view(views: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    tensor = views.get(name)
    if tensor is None:
        raise ValueError(f"prepared weight catalog is missing required view {name!r}")
    return tensor


def _copy_provenance(src: torch.Tensor, dst: torch.Tensor) -> None:
    """Copy restored provenance metadata from `src` onto a re-homed `dst` tensor."""
    entry = provenance.lookup(src)
    if entry is None:
        return
    sources = entry.get("sources")
    if not sources:
        return
    provenance.record_sources(
        dst,
        [dict(s) for s in sources],
        packing=entry.get("packing", ""),
        statistics_domain=entry.get("statistics_domain", "tensor"),
        packing_parameters=entry.get("packing_parameters"),
    )


def _record_repacked_w4a8_provenance(tensor: torch.Tensor, *, weight_pack: str) -> None:
    """Update W4A8 packing provenance on an in-place repacked expert tensor for chained rebuilds."""
    existing = provenance.lookup(tensor)
    sources = [dict(s) for s in existing.get("sources", ())] if existing is not None else []
    statistics_domain = (
        existing.get("statistics_domain", "tensor") if existing is not None else "tensor"
    )
    normalized_pack = normalize_w4a8_weight_pack(weight_pack)
    packing_format = (
        "w4a8_qmma_canonical_presplit"
        if normalized_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        else "w4a8_qmma"
    )
    params = dict(existing.get("packing_parameters") or {}) if existing is not None else {}
    params.pop("weight_pack", None)
    params["format"] = packing_format
    params.setdefault("group_size", 32)
    if sources:
        provenance.record_sources(
            tensor,
            sources,
            packing=packing_format,
            statistics_domain=statistics_domain,
            packing_parameters=params,
        )
    else:
        provenance.record(
            tensor,
            tensor_name="w4a8_repacked",
            packing=packing_format,
            statistics_domain=statistics_domain,
            packing_parameters=params,
        )


def _build_mxfp8_rows(views: dict[str, torch.Tensor], prefix: str):
    from b12x.gemm.blockscaled._linear import MXFP8Rows

    values = _require_view(views, f"{prefix}.values")
    scale_mma = _require_view(views, f"{prefix}.scale_mma")
    scale_rows = views.get(f"{prefix}.scale_rows")
    values_tiled = views.get(f"{prefix}.values_tiled")
    return MXFP8Rows(
        values=values,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
        values_tiled=values_tiled,
    )


def _build_mxfp8_linear(
    views: dict[str, torch.Tensor],
    prefix: str,
    *,
    in_features: int | None = None,
):
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

    rows = _build_mxfp8_rows(views, f"{prefix}.weight")
    out_features = int(rows.values.shape[0])
    padded_in_features = int(rows.values.shape[1])
    actual_in = padded_in_features if in_features is None else int(in_features)
    return MXFP8LinearWeight(
        weight=rows,
        in_features=actual_in,
        padded_in_features=padded_in_features,
        out_features=out_features,
    )


def _build_wo_projection(views: dict[str, torch.Tensor], prefix: str):
    from b12x.gemm.wo_projection import WOProjectionMXFP8Weights

    wo_a = _build_mxfp8_rows(views, f"{prefix}.wo_a")
    wo_b = _build_mxfp8_rows(views, f"{prefix}.wo_b")
    rank, group_width, groups = (int(v) for v in wo_a.values.shape)
    hidden = int(wo_b.values.shape[0])
    return WOProjectionMXFP8Weights(
        wo_a=wo_a,
        wo_b=wo_b,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )


def _build_nvfp4_linear(views: dict[str, torch.Tensor], prefix: str):
    from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight

    values = _require_view(views, f"{prefix}.values")
    scale_mma = _require_view(views, f"{prefix}.scale_mma")
    global_scale = _require_view(views, f"{prefix}.global_scale")
    activation_global_scale = views.get(f"{prefix}.activation_global_scale")
    out_features = int(values.shape[0])
    in_features = int(values.shape[1]) * 2
    return NVFP4LinearWeight(
        values=values,
        scale_mma=scale_mma,
        global_scale=global_scale,
        global_scale_kind="multiplier",
        in_features=in_features,
        out_features=out_features,
        activation_global_scale=activation_global_scale,
    )


def _infer_w4a8_weight_pack(spec) -> str | None:
    """Return 'canonical_presplit' or 'standard' when recorded on view metadata, else None."""
    if spec is None:
        return None
    packing = getattr(spec, "packing", None)
    if packing is not None:
        fmt = str(getattr(packing, "format", "") or "")
        if "canonical_presplit" in fmt:
            return W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        params = getattr(packing, "parameters", None)
        if isinstance(params, dict):
            if "weight_pack" in params:
                return normalize_w4a8_weight_pack(params["weight_pack"])
            pfmt = str(params.get("format", "") or "")
            if "canonical_presplit" in pfmt:
                return W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    for src in getattr(spec, "sources", ()):
        enc = str(getattr(src, "piece_encoding", "") or "")
        if "canonical_presplit" in enc:
            return W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        if enc.startswith("w4a8_qmma"):
            return W4A8_WEIGHT_PACK_STANDARD
    return None


def _repack_canonical_w4a8_inplace(
    w1_fp4: torch.Tensor,
    w2_fp4: torch.Tensor,
    *,
    hidden_size: int,
    local_intermediate: int,
    n64_repack: bool,
    canonical_presplit: bool,
    device: torch.device,
    world_size: int = 4,
    repack_scratch: dict | None = None,
    kernel_cache=None,
    synchronize: bool = True,
) -> None:
    """Repack canonical LCM MXFP4 expert weights in-place to b12x W4A8 layout."""
    from pathlib import Path
    import tempfile
    from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel

    cache_dir = (
        Path(kernel_cache)
        if kernel_cache is not None
        else Path(tempfile.gettempdir()) / "flare-tiered-moe-kernel"
    )
    mod_key = ("mod", str(cache_dir))
    if repack_scratch is not None and mod_key in repack_scratch:
        mod = repack_scratch[mod_key]
    else:
        mod = init_tiered_kernel(cache_dir)
        if repack_scratch is not None:
            repack_scratch[mod_key] = mod
    num_experts = int(w1_fp4.shape[0])
    w1_rows = 2 * local_intermediate
    w13_words = w1_rows * (hidden_size // 8)
    w2_words = hidden_size * (local_intermediate // 8)
    w13_i32 = w1_fp4.view(torch.int32).reshape(num_experts, w13_words)
    w2_i32 = w2_fp4.view(torch.int32).reshape(num_experts, w2_words)
    max_words = max(w13_words, w2_words)
    # Match bootstrap._w4a8_resident_repack_chunk_experts: 2-expert (7.5 MiB) cap on tight-VRAM TP3.
    chunk_experts = min(2 if world_size == 3 else 16, num_experts)
    scratch_words = chunk_experts * max_words
    scratch_key = ("scratch", device, scratch_words)
    if repack_scratch is not None and scratch_key in repack_scratch:
        scratch = repack_scratch[scratch_key]
    else:
        scratch = torch.empty((scratch_words,), dtype=torch.int32, device=device)
        if repack_scratch is not None:
            repack_scratch[scratch_key] = scratch
    with torch.cuda.device(device):
        mod.tiered_moe_repack_w4a8_resident(
            w13_i32,
            w2_i32,
            scratch,
            scratch,
            hidden_size,
            local_intermediate,
            int(n64_repack),
            None,
            int(canonical_presplit),
        )
        if synchronize:
            torch.cuda.current_stream(device).synchronize()


def _validate_prepared_expert_tensors(
    prefix: str,
    *,
    num_experts: int,
    hidden_size: int,
    local_intermediate: int,
    n64_repack: bool,
    canonical_repack_available: bool,
    w1_fp4: torch.Tensor,
    w2_fp4: torch.Tensor,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    w1_alphas: torch.Tensor,
    w2_alphas: torch.Tensor,
) -> None:
    if hidden_size % 8 != 0 or local_intermediate % 8 != 0:
        raise ValueError(
            f"{prefix}: W4A8 expert weights require hidden_size ({hidden_size}) and "
            f"local_intermediate ({local_intermediate}) divisible by 8"
        )
    if not (w1_fp4.is_contiguous() and w2_fp4.is_contiguous()):
        raise ValueError(f"{prefix}: W4A8 expert weights `w1_fp4` and `w2_fp4` must be contiguous")
    if w1_fp4.ndim < 1 or int(w1_fp4.shape[0]) != num_experts:
        raise ValueError(
            f"{prefix}: `w1_fp4` leading dimension {tuple(w1_fp4.shape)} does not match num_experts={num_experts}"
        )
    if w2_fp4.ndim < 1 or int(w2_fp4.shape[0]) != num_experts:
        raise ValueError(
            f"{prefix}: `w2_fp4` leading dimension {tuple(w2_fp4.shape)} does not match num_experts={num_experts}"
        )
    expected_w1_bytes = num_experts * 2 * local_intermediate * (hidden_size // 2)
    expected_w2_bytes = num_experts * hidden_size * (local_intermediate // 2)
    actual_w1_bytes = w1_fp4.numel() * w1_fp4.element_size()
    actual_w2_bytes = w2_fp4.numel() * w2_fp4.element_size()
    if actual_w1_bytes != expected_w1_bytes or actual_w2_bytes != expected_w2_bytes:
        raise ValueError(
            f"{prefix}: W4A8 expert weight byte counts ({actual_w1_bytes}, {actual_w2_bytes}) do not "
            f"match expected geometry ({expected_w1_bytes}, {expected_w2_bytes}) for "
            f"num_experts={num_experts}, hidden_size={hidden_size}, local_intermediate={local_intermediate}"
        )
    if canonical_repack_available and not n64_repack and (
        (2 * local_intermediate) % 256 != 0 or hidden_size % 256 != 0 or local_intermediate % 128 != 0
    ):
        raise ValueError(
            f"{prefix}: W4A8 resident repack requires 256/128-aligned geometry without tail padding "
            f"(got hidden_size={hidden_size}, local_intermediate={local_intermediate})"
        )
    for scale_name, tensor in (
        ("a1_gscale", a1_gscale),
        ("a2_gscale", a2_gscale),
        ("w1_alphas", w1_alphas),
        ("w2_alphas", w2_alphas),
    ):
        if tuple(tensor.shape) != (num_experts,):
            raise ValueError(
                f"{prefix}: `{scale_name}` shape {tuple(tensor.shape)} does not match ({num_experts},)"
            )


def _build_prepared_experts(
    views: dict[str, torch.Tensor],
    prefix: str,
    *,
    num_experts: int,
    hidden_size: int,
    local_intermediate: int,
    swiglu_limit: float | None,
    scale_compression: str | None,
    scale_scratch: dict,
    device: torch.device,
    world_size: int = 4,
    catalog=None,
    canonical_repack_available: bool = False,
    repack_scratch: dict | None = None,
    kernel_cache=None,
):
    from b12x._lib.quant.csf_blocks import CsfBlockPayload, Nvfp4CompactBlockPlane
    from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._impl import (
        B12XFP4ExpertWeights,
        PreparedWeightLayout,
        _PreparedW4A8Weights,
        _PreparedWeightRepresentation,
    )
    from b12x.moe.fused_moe.weights import PreparedExperts

    impl_prefix = f"{prefix}._impl"
    a1_gscale = _require_view(views, f"{impl_prefix}.a1_gscale")
    a2_gscale = _require_view(views, f"{impl_prefix}.a2_gscale")
    w1_fp4 = _require_view(views, f"{impl_prefix}.w1_fp4")
    w2_fp4 = _require_view(views, f"{impl_prefix}.w2_fp4")
    w1_alphas = _require_view(views, f"{impl_prefix}.w1_alphas")
    w2_alphas = _require_view(views, f"{impl_prefix}.w2_alphas")

    w1_spec = None if catalog is None else catalog.views.get(f"{impl_prefix}.w1_fp4")
    n64_repack = bool(local_intermediate % 128 == 64)
    _validate_prepared_expert_tensors(
        impl_prefix,
        num_experts=num_experts,
        hidden_size=hidden_size,
        local_intermediate=local_intermediate,
        n64_repack=n64_repack,
        canonical_repack_available=canonical_repack_available,
        w1_fp4=w1_fp4,
        w2_fp4=w2_fp4,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        w1_alphas=w1_alphas,
        w2_alphas=w2_alphas,
    )
    # Cores carrying a `w4a8_resident_repack` startup tuning graph store raw logical MXFP4
    # canonical atoms in their strided initializers even when `packing.format == "w4a8_qmma"`.
    if canonical_repack_available:
        weight_pack = (
            W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
            if supports_w4a8_canonical_presplit()
            else W4A8_WEIGHT_PACK_STANDARD
        )
        _repack_canonical_w4a8_inplace(
            w1_fp4,
            w2_fp4,
            hidden_size=hidden_size,
            local_intermediate=local_intermediate,
            n64_repack=n64_repack,
            canonical_presplit=(weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT),
            device=device,
            world_size=world_size,
            repack_scratch=repack_scratch,
            kernel_cache=kernel_cache,
            synchronize=(repack_scratch is None),
        )
        _record_repacked_w4a8_provenance(w1_fp4, weight_pack=weight_pack)
        _record_repacked_w4a8_provenance(w2_fp4, weight_pack=weight_pack)
    else:
        inferred = _infer_w4a8_weight_pack(w1_spec)
        if inferred is not None:
            weight_pack = inferred
        elif (
            w1_spec is not None
            and getattr(getattr(w1_spec, "packing", None), "format", "") == "w4a8_qmma"
            and supports_w4a8_canonical_presplit()
        ):
            # Native single-TP cores exported on presplit-capable b12x builds write
            # canonical_presplit bytes (components/weights.py:prepare_experts_weights),
            # while PackingSpec omits packing_parameters['weight_pack'] and non-256-aligned
            # shards (such as DeepSeek-V4.1 TP4 local=576) omit piece_encoding.
            weight_pack = W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        else:
            weight_pack = W4A8_WEIGHT_PACK_STANDARD

    csf1_storage = views.get(f"{impl_prefix}.nvfp4_csf.first.scales.storage")
    csf2_storage = views.get(f"{impl_prefix}.nvfp4_csf.second.scales.storage")
    has_csf = csf1_storage is not None and csf2_storage is not None
    has_dense_scales = (
        views.get(f"{impl_prefix}.w1_blockscale") is not None
        and views.get(f"{impl_prefix}.w2_blockscale") is not None
    )
    if scale_compression == "csf" and not has_csf:
        raise ValueError(
            f"{impl_prefix}: --expert-scale-compression csf requested, but source core lacks "
            "PreparedWeightCatalog CSF scale planes (`nvfp4_csf.*.scales.storage`)"
        )
    if scale_compression is None and has_csf and not has_dense_scales:
        raise ValueError(
            f"{impl_prefix}: source core stores CSF-compressed expert scales without uncompressed "
            "block scales; pass `--expert-scale-compression csf` to rebuild"
        )
    use_csf = scale_compression == "csf" and has_csf
    effective_csf = "csf" if use_csf else None

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            swiglu_limit=swiglu_limit,
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=local_intermediate,
        ),
        constraints=moe.WeightPlanConstraints(scale_compression=effective_csf),
    )

    if use_csf:
        destination = 3 if n64_repack else 2
        key = (num_experts, hidden_size, local_intermediate)
        if key not in scale_scratch:
            with retained_storage_context():
                # W4A8 SFB layout size: matches `_e8m0_scale_to_w4a8_sfb_inplace` / `load_mxfp4_experts`.
                scale_scratch[key] = (
                    torch.empty((num_experts, hidden_size // 32, 2 * local_intermediate), dtype=torch.uint8, device=device),
                    torch.empty((num_experts, local_intermediate // 32, hidden_size), dtype=torch.uint8, device=device),
                )
        out13, out2 = scale_scratch[key]
        payload1 = CsfBlockPayload(
            csf1_storage,
            local_intermediate,
            hidden_size // 32,
            num_experts * 2,
            "mxfp4",
            True,
            3,
            destination,
            2,
        )
        payload2 = CsfBlockPayload(
            csf2_storage,
            hidden_size,
            local_intermediate // 32,
            num_experts,
            "mxfp4",
            True,
            3,
            destination,
            1,
        )
        plane1 = Nvfp4CompactBlockPlane(payload1, layout=0)
        plane2 = Nvfp4CompactBlockPlane(payload2, layout=0)
        decoder = Nvfp4CsfDecoder.prepare(plane1, plane2, out13, out2)
        impl_plan = replace(plan._impl, csf_inline_scales=True)
        w1_blockscale, w2_blockscale = out13, out2
    else:
        w1_blockscale = views.get(f"{impl_prefix}.w1_blockscale")
        w2_blockscale = views.get(f"{impl_prefix}.w2_blockscale")
        if w1_blockscale is None or w2_blockscale is None:
            raise ValueError(
                f"{impl_prefix}: source core lacks both uncompressed block scales and "
                "PreparedWeightCatalog CSF scale planes (`nvfp4_csf.*.scales.storage`). "
                "Re-export once with CSF catalog support to enable prepared-weight rebuild."
            )
        decoder = None
        impl_plan = plan._impl

    rep_val = _PreparedW4A8Weights(
        w13_rp=w1_fp4,
        w13_sfb=w1_blockscale,
        w2_rp=w2_fp4,
        w2_sfb=w2_blockscale,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=local_intermediate,
        params_dtype=torch.bfloat16,
        source_format=impl_plan.source_format,
        w13_layout=impl_plan.w13_layout,
        n64_repack=n64_repack,
        weight_pack=weight_pack,
    )
    rep = _PreparedWeightRepresentation(
        quant_mode="w4a8_mx",
        layout=PreparedWeightLayout.QMMA_REPACKED,
        value=rep_val,
    )
    impl = B12XFP4ExpertWeights(
        plan=impl_plan,
        a1_gscale=a1_gscale,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_blockscale,
        w1_alphas=w1_alphas,
        a2_gscale=a2_gscale,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_blockscale,
        w2_alphas=w2_alphas,
        representation=rep,
        nvfp4_csf=decoder,
    )
    return PreparedExperts(plan=replace(plan, _impl=impl_plan), _impl=impl)


def _load_layer_from_views(
    views: dict[str, torch.Tensor],
    prefix: str,
    layer: int,
    *,
    config: ModelConfig,
    shard,
    scale_compression: str | None,
    scale_scratch: dict,
    device: torch.device,
    draft: bool = False,
    catalog=None,
    canonical_repack_available: bool = False,
    repack_scratch: dict | None = None,
    kernel_cache=None,
    engram_full_projection: bool | None = None,
    policy=None,
) -> LayerWeights:
    text = config.text
    attn_prefix = f"{prefix}.attention"
    attention = {
        "qkv_a": _build_mxfp8_linear(views, f"{attn_prefix}['qkv_a']", in_features=text["hidden_size"]),
        "q_b": _build_mxfp8_linear(views, f"{attn_prefix}['q_b']", in_features=text["q_lora_rank"]),
        "output": _build_wo_projection(views, f"{attn_prefix}['output']"),
        "q_norm": _require_view(views, f"{attn_prefix}['q_norm']"),
        "kv_norm": _require_view(views, f"{attn_prefix}['kv_norm']"),
        "sink": _require_view(views, f"{attn_prefix}['sink']"),
    }
    if not draft and layer in text["kv_source_layer_ids"]:
        comp = {
            "values": _require_view(views, f"{attn_prefix}['compressor']['values']"),
            "norm": _require_view(views, f"{attn_prefix}['compressor']['norm']"),
        }
        if text["compress_ratios"][layer] == 2:
            comp["gates"] = _require_view(views, f"{attn_prefix}['compressor']['gates']")
        attention["compressor"] = comp
        attention["index_k"] = _require_view(views, f"{attn_prefix}['index_k']")
        attention["index_norm"] = _require_view(views, f"{attn_prefix}['index_norm']")
    if not draft and layer in text["index_source_layer_ids"]:
        attention["index_q"] = _build_mxfp8_linear(
            views, f"{attn_prefix}['index_q']", in_features=text["q_lora_rank"],
        )
        attention["index_weights"] = _require_view(views, f"{attn_prefix}['index_weights']")

    interval = shard.partition(text["moe_intermediate_size"], alignment=32)
    local_intermediate = interval[1] - interval[0]
    exp_prefix = f"{prefix}.experts"
    num_experts = config.draft.experts if draft else text["n_routed_experts"]
    experts = _build_prepared_experts(
        views,
        f"{exp_prefix}.experts",
        num_experts=num_experts,
        hidden_size=text["hidden_size"],
        local_intermediate=local_intermediate,
        swiglu_limit=text["swiglu_limit"],
        scale_compression=scale_compression,
        scale_scratch=scale_scratch,
        device=device,
        world_size=shard.world_size,
        catalog=catalog,
        canonical_repack_available=(canonical_repack_available and not draft),
        repack_scratch=repack_scratch,
        kernel_cache=kernel_cache,
    )
    shared = MLPWeights(
        gate_up=_build_mxfp8_linear(views, f"{exp_prefix}.shared.gate_up", in_features=text["hidden_size"]),
        down=_build_mxfp8_linear(views, f"{exp_prefix}.shared.down", in_features=local_intermediate),
    )
    routed = ExpertWeights(
        router=_require_view(views, f"{exp_prefix}.router"),
        correction=_require_view(views, f"{exp_prefix}.correction"),
        experts=experts,
        shared=shared,
        vision_correction=views.get(f"{exp_prefix}.vision_correction"),
    )

    res_prefix = f"{prefix}.residual"
    residual = {
        name: _require_view(views, f"{res_prefix}[{name!r}]")
        for name in (
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
            "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
            "attn_norm.weight", "ffn_norm.weight",
        )
    }

    engram = None
    if not draft and layer in text["engram_layer_ids"]:
        eng_prefix = f"{prefix}.engram"
        mem = None if policy is None else policy.memory
        allow_full = (
            shard.world_size > 1 and (mem is None or mem.engram_full_projection)
            if engram_full_projection is None
            else bool(engram_full_projection) and shard.world_size > 1
        )
        want_gather = bool(allow_full and mem is not None and mem.engram_projection_gather)
        engram = {
            "projection": _build_mxfp8_linear(views, f"{eng_prefix}['projection']"),
            "weight": _require_view(views, f"{eng_prefix}['weight']"),
        }
        if allow_full:
            if want_gather:
                engram["projection_gather"] = True
            elif f"{eng_prefix}['projection_full'].weight.values" in views:
                engram["projection_full"] = _build_mxfp8_linear(views, f"{eng_prefix}['projection_full']")
            else:
                raise ValueError(
                    f"{eng_prefix}: target rebuild requires replicated Engram projection "
                    "(`engram_full_projection=True`), but source core lacks "
                    f"`{eng_prefix}['projection_full']` (rebuild with matching `--row-shard-prefill` / "
                    "`--prefill-chunk-size` flags or re-export from checkpoint)"
                )

    return LayerWeights(attention, routed, residual, engram)


def _load_steering_from_views(views: dict[str, torch.Tensor]) -> SteeringSidecar | SteeringSidecarV2 | None:
    v1_pattern = re.compile(
        r"^weights\.steering\.layers\[(\d+)\]\.(alpha_tensor|direction|attention_gain_delta)$"
    )
    v2_pattern = re.compile(
        r"^weights\.steering\.layers\[(\d+)\]\.(basis|read_basis|strength)$"
    )
    v1_grouped: dict[int, dict[str, torch.Tensor]] = {}
    v2_grouped: dict[int, dict[str, torch.Tensor]] = {}
    for name, tensor in views.items():
        match = v1_pattern.match(name)
        if match:
            v1_grouped.setdefault(int(match.group(1)), {})[match.group(2)] = tensor
            continue
        match = v2_pattern.match(name)
        if match:
            v2_grouped.setdefault(int(match.group(1)), {})[match.group(2)] = tensor
    if v1_grouped and v2_grouped:
        raise ValueError("prepared weight catalog mixes schema-v1 and schema-v2 steering views")
    if v2_grouped:
        v2_layers: dict[int, LayerSteeringV2] = {}
        for idx, parts in sorted(v2_grouped.items()):
            missing = [field for field in ("basis", "strength") if field not in parts]
            if missing:
                raise ValueError(
                    f"prepared weight catalog schema-v2 steering layer {idx} is missing required view(s): "
                    f"{', '.join(missing)} (pass --steering-sidecar explicitly to rebuild)"
                )
            v2_layers[idx] = LayerSteeringV2(
                basis=parts["basis"],
                strength=parts["strength"],
                read_basis=parts.get("read_basis"),
            )
        digest = hashlib.sha256()
        for idx, entry in v2_layers.items():
            digest.update(b"v2:" + str(idx).encode())
            for t in (entry.basis, entry.strength, entry.read_basis):
                if t is None:
                    digest.update(b"none")
                else:
                    digest.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return SteeringSidecarV2(layers=MappingProxyType(v2_layers), sha256=digest.digest())
    if not v1_grouped:
        return None
    required = ("alpha_tensor", "direction", "attention_gain_delta")
    layers: dict[int, LayerSteering] = {}
    for idx, parts in sorted(v1_grouped.items()):
        missing = [field for field in required if field not in parts]
        if missing:
            raise ValueError(
                f"prepared weight catalog steering layer {idx} is missing required view(s): {', '.join(missing)}"
            )
        layers[idx] = LayerSteering(
            alpha_tensor=parts["alpha_tensor"],
            direction=parts["direction"],
            attention_gain_delta=parts["attention_gain_delta"],
        )
    digest = hashlib.sha256()
    for idx, entry in layers.items():
        digest.update(str(idx).encode())
        for t in (entry.alpha_tensor, entry.direction, entry.attention_gain_delta):
            digest.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return SteeringSidecar(layers=layers, sha256=digest.digest())


def load_prepared_model_weights(
    importer,
    config: ModelConfig,
    device: torch.device,
    *,
    shard,
    dspark: bool = False,
    confidence: bool = False,
    expert_scale_compression: str | None = None,
    draft_head_quantization: str | None = None,
    markov_head_quantization: str | None = None,
    vocabulary_parallel_sampling: bool = False,
    row_shard_attention: bool = False,
    zero_rep_attention: bool = False,
    engram_full_projection: bool | None = None,
    steering_sidecar: str | None = None,
    glp: str | None = None,
    lcm_shards: int | None = None,
    kernel_cache=None,
    host_allocator=None,
    policy=None,
    progress=None,
) -> ModelWeights:
    """Materialize `ModelWeights` directly from a verified `PreparedWeightCatalog`."""
    if steering_sidecar is not None and glp is not None:
        raise ValueError("steering_sidecar and glp are mutually exclusive")
    if row_shard_attention and shard.world_size > 1:
        config.require_planned_attention_schedule()
    mem = None if policy is None else policy.memory
    park_embed = bool(mem is not None and mem.embed_host and host_allocator is not None)
    park_vision = bool(mem is not None and mem.vision_host and host_allocator is not None)
    park_markov = bool(mem is not None and mem.markov_embed_host and host_allocator is not None)
    before = allocated_tensor_bytes(device) if device.type == "cuda" else 0
    with phase(progress, "Load prepared weights from signed core") as stage:
        catalog = importer.rank_catalog(shard.rank)
        _validate_supported_source_catalog(catalog)
        catalog_has_glp = any(name.startswith("weights.glp.") for name in catalog.views)
        catalog_has_steering = any(name.startswith("weights.steering.") for name in catalog.views)
        if glp is not None and catalog_has_steering:
            raise ValueError(
                "prepared weight catalog contains steering sidecar views and cannot be combined with --glp"
            )
        if glp is None and catalog_has_glp:
            if steering_sidecar is not None:
                raise ValueError(
                    "prepared weight catalog contains GLP views and cannot be combined with --steering-sidecar"
                )
            raise ValueError(
                "prepared weight catalog contains GLP views; pass --glp PATH explicitly to rebuild"
            )
        if dspark and "weights.draft.main_projection.weight.values" not in catalog.views:
            raise ValueError(
                "DeepSeek V4.1 rebuild requested DSpark speculation, but source core has no DSpark draft views "
                "(pass `--no-mtp` to rebuild a target-only core)"
            )
        raw_views = importer.load_views(
            rank=shard.rank,
            device=device,
            mapped_host_device="cpu" if host_allocator is not None else device,
            preserve_aliases=True,
            restore_provenance=True,
        )
        # Re-home mapped_host views (and policy host-parked tensors) into CoreStorage host_allocator,
        # releasing raw_views entries incrementally to avoid duplicate peak copies and preserving provenance.
        views: dict[str, torch.Tensor] = {}
        for name in list(raw_views):
            tensor = raw_views.pop(name)
            spec = catalog.views[name]
            wants_host = (
                spec.memory == "mapped_host"
                or (park_embed and name == "weights.embedding")
                or (park_markov and name == "weights.draft.markov_embedding")
                or (
                    park_vision
                    and name.startswith(("weights.vision['vision.", "weights.vision['aligner."))
                )
            )
            if wants_host and host_allocator is not None:
                region = host_allocator(name, tuple(tensor.shape), tensor.dtype)
                region.device_view.copy_(tensor)
                _copy_provenance(tensor, region.device_view)
                views[name] = region.device_view
                del tensor
            else:
                views[name] = tensor
        del raw_views
        stage.update(f"{len(views)} prepared views materialized on rank {shard.rank}")

    scale_scratch: dict = {}
    repack_scratch: dict = {}
    has_canonical_repack = "w4a8_resident_repack" in catalog.tuning_graphs
    embedding = _require_view(views, "weights.embedding")
    norm = _require_view(views, "weights.norm")
    head = _require_view(views, "weights.head")

    layers = tuple(
        _load_layer_from_views(
            views,
            f"weights.layers[{i}]",
            i,
            config=config,
            shard=shard,
            scale_compression=expert_scale_compression,
            scale_scratch=scale_scratch,
            device=device,
            draft=False,
            catalog=catalog,
            canonical_repack_available=has_canonical_repack,
            repack_scratch=repack_scratch,
            kernel_cache=kernel_cache,
            engram_full_projection=engram_full_projection,
            policy=policy,
        )
        for i in range(config.layers)
    )
    if has_canonical_repack:
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.current_stream(device).synchronize()
        repack_scratch.clear()

    draft = None
    if dspark:
        draft_layers = tuple(
            _load_layer_from_views(
                views,
                f"weights.draft.layers[{i}]",
                i,
                config=config,
                shard=shard,
                scale_compression=expert_scale_compression,
                scale_scratch=scale_scratch,
                device=device,
                draft=True,
                catalog=catalog,
                canonical_repack_available=has_canonical_repack,
                kernel_cache=kernel_cache,
                policy=policy,
            )
            for i in range(config.draft.layers)
        )
        main_proj = _build_mxfp8_linear(views, "weights.draft.main_projection")
        context_kv = _build_mxfp8_linear(views, "weights.draft.context_kv")
        main_norm = _require_view(views, "weights.draft.main_norm")
        draft_norm = _require_view(views, "weights.draft.norm")
        markov_embedding = _require_view(views, "weights.draft.markov_embedding")
        confidence_head = views.get("weights.draft.confidence_head")
        if confidence and confidence_head is None:
            raise ValueError(
                "DeepSeek V4.1 rebuild requested learned confidence (`confidence=True`), "
                "but source core is missing `weights.draft.confidence_head`"
            )

        has_markov_fp8 = "weights.draft.markov_head.scale" in views
        has_markov_nvfp4 = "weights.draft.markov_head.global_scale" in views
        has_markov_bf16 = "weights.draft.markov_head" in views
        if markov_head_quantization == "fp8":
            if not has_markov_fp8:
                raise ValueError(
                    "DeepSeek V4.1 rebuild requested `--markov-head-quantization fp8`, "
                    "but source core lacks FP8 markov head views"
                )
            markov_head = RowScaledFP8MarkovWeight(
                values=_require_view(views, "weights.draft.markov_head.values"),
                scale=_require_view(views, "weights.draft.markov_head.scale"),
            )
        elif markov_head_quantization == "nvfp4":
            if not has_markov_nvfp4:
                raise ValueError(
                    "DeepSeek V4.1 rebuild requested `--markov-head-quantization nvfp4`, "
                    "but source core lacks NVFP4 markov head views"
                )
            markov_head = _build_nvfp4_linear(views, "weights.draft.markov_head")
        elif markov_head_quantization is None:
            if not has_markov_bf16:
                available = "fp8" if has_markov_fp8 else ("nvfp4" if has_markov_nvfp4 else "none")
                raise ValueError(
                    f"DeepSeek V4.1 rebuild requested unquantized markov head, but source core stores "
                    f"`{available}`; pass `--markov-head-quantization {available}` to match the source core"
                )
            markov_head = _require_view(views, "weights.draft.markov_head")
        else:
            raise ValueError(f"unsupported markov_head_quantization {markov_head_quantization!r}")

        has_draft_nvfp4 = "weights.draft.draft_head.global_scale" in views
        has_draft_mxfp8 = "weights.draft.draft_head.weight.values" in views
        if draft_head_quantization == "nvfp4":
            if not has_draft_nvfp4:
                raise ValueError(
                    "DeepSeek V4.1 rebuild requested `--draft-head-quantization nvfp4`, "
                    "but source core lacks NVFP4 draft head views"
                )
            draft_head = _build_nvfp4_linear(views, "weights.draft.draft_head")
        elif draft_head_quantization == "mxfp8":
            if not has_draft_mxfp8:
                raise ValueError(
                    "DeepSeek V4.1 rebuild requested `--draft-head-quantization mxfp8`, "
                    "but source core lacks MXFP8 draft head views"
                )
            draft_head = _build_mxfp8_linear(views, "weights.draft.draft_head")
        elif draft_head_quantization is None:
            if has_draft_nvfp4 or has_draft_mxfp8:
                available = "nvfp4" if has_draft_nvfp4 else "mxfp8"
                raise ValueError(
                    f"DeepSeek V4.1 rebuild requested unquantized draft head, but source core stores "
                    f"`{available}`; pass `--draft-head-quantization {available}` to match the source core"
                )
            draft_head = None
        else:
            raise ValueError(f"unsupported draft_head_quantization {draft_head_quantization!r}")

        draft = DSparkWeights(
            layers=draft_layers,
            main_projection=main_proj,
            context_kv=context_kv,
            main_norm=main_norm,
            norm=draft_norm,
            markov_embedding=markov_embedding,
            markov_head=markov_head,
            confidence_head=confidence_head,
            draft_head=draft_head,
        )

    vision = None
    vision_pattern = re.compile(r"^weights\.vision\['(.+)'\]$")
    vision_entries = {}
    for name, tensor in views.items():
        match = vision_pattern.match(name)
        if match:
            vision_entries[match.group(1)] = tensor
    if vision_entries:
        vision = vision_entries

    replicated_attention = None
    if row_shard_attention and shard.world_size > 1:
        want_rep_wob = bool(mem is not None and mem.rep_wob)
        rep_layers: dict[int, dict[str, object]] = {}
        rep_pattern = re.compile(r"^weights\.replicated_attention\[(\d+)\]\['([^']+)'\]")
        rep_indices = sorted({
            int(m.group(1))
            for name in views
            if (m := rep_pattern.match(name)) is not None
        })
        for idx in rep_indices:
            base = f"weights.replicated_attention[{idx}]"
            entry: dict[str, object] = {}
            if f"{base}['sink_full']" in views:
                entry["sink_full"] = views[f"{base}['sink_full']"]
            if not zero_rep_attention:
                if f"{base}['q_b_full'].weight.values" in views:
                    entry["q_b_full"] = _build_mxfp8_linear(
                        views, f"{base}['q_b_full']", in_features=config.text["q_lora_rank"],
                    )
                if f"{base}['output_full'].wo_a.values" in views:
                    entry["output_full"] = _build_wo_projection(views, f"{base}['output_full']")
            if (not zero_rep_attention or want_rep_wob) and f"{base}['wo_b_full'].values" in views:
                entry["wo_b_full"] = _build_mxfp8_rows(views, f"{base}['wo_b_full']")
            if entry:
                rep_layers[idx] = entry
        if rep_layers:
            replicated_attention = rep_layers

    has_glp_views = any(name.startswith("weights.glp.") for name in views)
    has_steering_views = any(name.startswith("weights.steering.") for name in views)
    glp_sidecar: GlpSidecar | None = None
    if glp is not None:
        if has_steering_views:
            raise ValueError(
                "prepared weight catalog contains steering sidecar views and cannot be combined with --glp"
            )
        steering = None
        glp_sidecar = GlpSidecar.load(
            glp,
            device,
            hidden_size=int(config.text["hidden_size"]),
            layer_count=len(layers),
        )
    else:
        if has_glp_views and steering_sidecar is None:
            raise ValueError(
                "prepared weight catalog contains GLP views; pass --glp PATH explicitly to rebuild"
            )
        if has_glp_views and steering_sidecar is not None:
            raise ValueError(
                "prepared weight catalog contains GLP views and cannot be combined with --steering-sidecar"
            )
        if steering_sidecar is not None:
            steering = SteeringSidecar.load(
                steering_sidecar,
                device,
                hidden_size=int(config.text["hidden_size"]),
                layer_count=len(layers),
            )
        else:
            steering = _load_steering_from_views(views)

    result = ModelWeights(
        config=config,
        shard=shard,
        embedding=embedding,
        norm=norm,
        head=head,
        layers=layers,
        draft=draft,
        allocated_bytes=(allocated_tensor_bytes(device) - before) if device.type == "cuda" else 0,
        vision=vision,
        replicated_attention=replicated_attention,
        steering=steering,
        glp=glp_sidecar,
    )
    annotate_deepseek41_weights(
        result, lcm_shards=lcm_shards, vocabulary_parallel_sampling=vocabulary_parallel_sampling,
    )
    return result
