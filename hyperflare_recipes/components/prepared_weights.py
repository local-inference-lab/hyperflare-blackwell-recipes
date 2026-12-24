# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared `PreparedWeightImporter` view reconstruction helpers for recipe rebuild paths."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any

import torch

from ignition.preparation import provenance
from ignition.preparation.prepared_weights import (
    PreparedWeightImporter,
    PreparedWeightViewSpec,
    RankWeightCatalog,
)
from ignition.preparation.rebuild_manifest import MODULE_BUFFER_FIELDS
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .weights import GroupedLinearWeights, MLPWeights, _retain_prepared_workspace

_INDEX_RE = re.compile(r"^\[([0-9]+)\](?:$|\.|\[)")
_KEY_RE = re.compile(r"^\[('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")\](?:$|\.|\[)")


class PreparedAssetStaging:
    """Own a temporary directory holding materialized signed frontend assets until model close."""

    def __init__(self, prefix: str = "flare-rebuild-assets-"):
        self._tmpdir: TemporaryDirectory[str] | None = TemporaryDirectory(prefix=prefix)
        self.path = Path(self._tmpdir.name)

    def close(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


def materialize_rebuild_frontend_and_assets(
    importer: PreparedWeightImporter,
    *,
    vision_enabled: bool,
    fallback_sampling_defaults: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any] | None, PreparedAssetStaging]:
    """Materialize signed frontend assets and return `(assets, frontend, sampling_defaults, staging)`."""
    staging = PreparedAssetStaging()
    try:
        assets = importer.materialize_assets(staging.path)
        raw_frontend = importer.frontend
        if raw_frontend is None:
            raise ValueError("source core carries no frontend metadata; cannot rebuild")
        frontend = copy.deepcopy(dict(raw_frontend))
        if not vision_enabled:
            frontend.pop("image", None)
            frontend.pop("video", None)
        raw_sampling = importer.sampling_defaults
        if raw_sampling is not None:
            sampling_defaults: dict[str, Any] | None = copy.deepcopy(dict(raw_sampling))
        elif fallback_sampling_defaults is not None:
            sampling_defaults = copy.deepcopy(dict(fallback_sampling_defaults))
        else:
            sampling_defaults = None
        return assets, frontend, sampling_defaults, staging
    except BaseException:
        staging.close()
        raise


def rebuild_identity(
    importer: PreparedWeightImporter,
    recipe_name: str,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Return a weight-stable SHA-256 identity derived from the source core and deployment options."""
    payload: dict[str, Any] = {
        "source": "prepared_core_rebuild",
        "recipe": str(recipe_name),
        "model_identity": importer.model_identity,
        "core_id": importer.core_id,
    }
    if extra:
        payload["extra"] = dict(extra)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class PreparedViewStore:
    """Indexed materialized weight views and catalog metadata for one rank."""

    def __init__(
        self,
        catalog: RankWeightCatalog,
        tensors: dict[str, torch.Tensor],
    ):
        self.catalog = catalog
        self.tensors = tensors
        self._sorted_names: tuple[str, ...] = tuple(sorted(tensors))

    @classmethod
    def from_importer(
        cls,
        importer: PreparedWeightImporter,
        *,
        rank: int = 0,
        device: str | object = "cuda:0",
        mapped_host_device: str | object | None = "cpu",
        names: Sequence[str] | None = None,
        forbid_unavailable: bool = False,
    ) -> PreparedViewStore:
        catalog = importer.rank_catalog(rank)
        tensors = importer.load_views(
            names=names,
            rank=rank,
            device=device,
            mapped_host_device=mapped_host_device,
            preserve_aliases=True,
            restore_provenance=True,
            forbid_unavailable=forbid_unavailable,
        )
        return cls(catalog, tensors)

    def has(self, name: str) -> bool:
        return name in self.tensors

    def get(self, name: str) -> torch.Tensor | None:
        return self.tensors.get(name)

    def require(self, name: str) -> torch.Tensor:
        tensor = self.tensors.get(name)
        if tensor is None:
            if self.catalog.is_unavailable(name):
                raise ValueError(
                    f"rank {self.catalog.rank}: weight view {name!r} is marked unavailable in source core"
                )
            raise ValueError(
                f"rank {self.catalog.rank}: required weight view {name!r} is missing from source core"
            )
        return tensor

    def pop(self, name: str) -> torch.Tensor:
        tensor = self.require(name)
        del self.tensors[name]
        return tensor

    def spec(self, name: str) -> PreparedWeightViewSpec | None:
        return self.catalog.get(name)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(int(v) for v in self.require(name).shape)

    def has_prefix(self, prefix: str) -> bool:
        if prefix in self.tensors:
            return True
        dot = prefix + "."
        bracket = prefix + "["
        return any(name.startswith(dot) or name.startswith(bracket) for name in self.tensors)

    def names_under(self, prefix: str) -> list[str]:
        dot = prefix + "."
        bracket = prefix + "["
        return [
            name
            for name in self._sorted_names
            if name in self.tensors and (name == prefix or name.startswith(dot) or name.startswith(bracket))
        ]

    def has_unavailable(self, prefix: str) -> bool:
        dot = prefix + "."
        bracket = prefix + "["
        return any(
            name == prefix or name.startswith(dot) or name.startswith(bracket)
            for name in self.catalog.unavailable
        )

    def layout_type_under(self, prefix: str) -> str:
        for name in self.names_under(prefix):
            spec = self.catalog.get(name)
            if spec is not None and spec.layout_type:
                return spec.layout_type
        return ""

    def child_indices(self, prefix: str) -> list[int]:
        indices: set[int] = set()
        plen = len(prefix)
        for name in self.tensors:
            if not name.startswith(prefix):
                continue
            match = _INDEX_RE.match(name[plen:])
            if match is not None:
                indices.add(int(match.group(1)))
        return sorted(indices)

    def child_keys(self, prefix: str) -> list[str]:
        keys: set[str] = set()
        plen = len(prefix)
        for name in self.tensors:
            if not name.startswith(prefix):
                continue
            match = _KEY_RE.match(name[plen:])
            if match is not None:
                parsed = ast.literal_eval(match.group(1))
                if isinstance(parsed, str):
                    keys.add(parsed)
        return sorted(keys)

    def reject_external_extents(self, recipe_name: str) -> None:
        if self.catalog.external_extents:
            raise ValueError(
                f"{recipe_name} rebuild does not support source cores with external weight extents"
            )

    def rehome_mapped_host(
        self,
        name: str,
        core_storage,
        *,
        region_name: str | None = None,
    ) -> tuple[torch.Tensor, object | None]:
        """Copy a CPU-materialized `mapped_host` view into `core_storage.host_allocate` when active."""
        tensor = self.require(name)
        spec = self.spec(name)
        if spec is None or spec.memory != "mapped_host" or core_storage is None or tensor.device.type != "cpu":
            return tensor, None
        region = core_storage.host_allocate(region_name or name, tuple(tensor.shape), tensor.dtype)
        region.host_view.copy_(tensor)
        origin = provenance.lookup(tensor)
        if origin is not None:
            provenance.record_sources(region.device_view, **origin)
        record_numeric_tensor(region.device_view)
        return region.device_view, region


def _infer_nvfp4_global_scale_kind(
    store: PreparedViewStore,
    prefix: str,
    default_kind: str,
) -> str:
    spec = store.spec(f"{prefix}.global_scale")
    if spec is not None:
        for src in spec.sources:
            if src.tensor.endswith(".weight_global_scale"):
                return "reciprocal"
            if src.tensor.endswith(".weight_scale_2"):
                return "multiplier"
    val_spec = store.spec(f"{prefix}.values")
    if val_spec is not None:
        for src in val_spec.sources:
            if src.tensor.endswith(".weight_packed"):
                return "reciprocal"
    return default_kind


def _infer_block_quant_codec(
    store: PreparedViewStore,
    prefix: str,
    values: torch.Tensor,
    metadata: torch.Tensor,
    default_codec: str | None,
) -> str:
    spec = store.spec(f"{prefix}.values")
    if spec is not None and spec.packing is not None and spec.packing.format:
        fmt = spec.packing.format.lower()
        if fmt in ("iq2_xs", "iq2_xxs", "q8_0", "nrv2", "nrv3"):
            return fmt
    if default_codec is not None:
        return default_codec
    if metadata.ndim == 3 and metadata.shape[-1] == 1280:
        return "iq2_xs"
    if values.ndim == 4 and values.shape[-1] == 32 and metadata.ndim == 3 and metadata.shape[-1] == 2:
        return "q8_0"
    if values.ndim == 4 and values.shape[-1] == 64:
        return "nrv2"
    if values.ndim == 4 and values.shape[-1] == 96:
        return "nrv3"
    if metadata.ndim == 3 and metadata.shape[-1] == 2:
        return "iq2_xxs"
    raise ValueError(
        f"cannot infer BlockQuantLinearWeight codec for {prefix!r} "
        f"(values={tuple(values.shape)}, metadata={tuple(metadata.shape)})"
    )


def linear_out_features(weight: object) -> int:
    if isinstance(weight, torch.Tensor):
        return int(weight.shape[0])
    if isinstance(weight, GroupedLinearWeights):
        return sum(int(w) for w in weight.widths)
    if hasattr(weight, "out_features"):
        return int(weight.out_features)
    if hasattr(weight, "packed") and hasattr(weight.packed, "out_features"):
        return int(weight.packed.out_features)
    if hasattr(weight, "values"):
        return int(weight.values.shape[0])
    raise TypeError(f"cannot determine out_features from {type(weight).__name__}")


def linear_in_features(weight: object) -> int:
    if isinstance(weight, torch.Tensor):
        return int(weight.shape[1])
    if isinstance(weight, GroupedLinearWeights):
        return linear_in_features(weight.parts[0])
    if hasattr(weight, "in_features"):
        return int(weight.in_features)
    if hasattr(weight, "packed") and hasattr(weight.packed, "in_features"):
        return int(weight.packed.in_features)
    if hasattr(weight, "values"):
        return int(weight.values.shape[1])
    raise TypeError(f"cannot determine in_features from {type(weight).__name__}")


def reconstruct_mxfp8_rows(store: PreparedViewStore, prefix: str):
    """Reconstruct a b12x `MXFP8Rows` container from catalog views under `prefix`."""
    from b12x.gemm.blockscaled._linear import MXFP8Rows

    values = store.require(f"{prefix}.values")
    scale_mma = store.require(f"{prefix}.scale_mma")
    scale_rows = store.get(f"{prefix}.scale_rows")
    values_tiled = store.get(f"{prefix}.values_tiled")
    return MXFP8Rows(
        values=values,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
        values_tiled=values_tiled,
    )


def reconstruct_linear_weight(
    store: PreparedViewStore,
    prefix: str,
    *,
    out_features: int | None = None,
    in_features: int | None = None,
    default_nvfp4_global_scale_kind: str = "multiplier",
    default_block_codec: str | None = None,
):
    """Reconstruct a BF16 tensor or b12x/component linear weight container from `store`."""
    if store.has(prefix):
        return store.require(prefix)

    if store.has_prefix(f"{prefix}.parts[0]"):
        indices = store.child_indices(f"{prefix}.parts")
        if indices != list(range(len(indices))):
            raise ValueError(f"{prefix}.parts has non-contiguous indices {indices}")
        parts = tuple(
            reconstruct_linear_weight(
                store,
                f"{prefix}.parts[{index}]",
                in_features=in_features,
                default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
                default_block_codec=default_block_codec,
            )
            for index in indices
        )
        widths = tuple(linear_out_features(part) for part in parts)
        return GroupedLinearWeights(parts=parts, widths=widths)

    if store.has(f"{prefix}.packed_dense"):
        raise ValueError(
            f"{prefix}: BF12+CSR linear weights require the per-shard exp_lut table, which is not "
            "stored in PreparedWeightCatalog; rebuild of --lm-head-quantization bf12 cores is unsupported"
        )

    if store.has_prefix(f"{prefix}.packed"):
        from .tensor_fp8 import TensorFP8Weight

        packed = reconstruct_linear_weight(
            store,
            f"{prefix}.packed",
            out_features=out_features,
            in_features=in_features,
            default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
            default_block_codec=default_block_codec,
        )
        input_scale = store.require(f"{prefix}.input_scale")
        return TensorFP8Weight(packed=packed, input_scale=input_scale)

    if store.has_prefix(f"{prefix}.weight"):
        from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

        rows = reconstruct_mxfp8_rows(store, f"{prefix}.weight")
        padded_in = int(rows.values.shape[1])
        out_dim = int(rows.values.shape[0]) if out_features is None else int(out_features)
        in_dim = padded_in if in_features is None else int(in_features)
        return MXFP8LinearWeight(
            weight=rows,
            in_features=in_dim,
            padded_in_features=padded_in,
            out_features=out_dim,
        )

    if store.has(f"{prefix}.values") and store.has(f"{prefix}.block_scale"):
        from b12x.gemm.blockscaled._linear import TensorFP8LinearWeight

        values = store.require(f"{prefix}.values")
        scale_mma = store.require(f"{prefix}.scale_mma")
        block_scale = store.require(f"{prefix}.block_scale")
        output_scale = store.require(f"{prefix}.output_scale")
        padded_in = int(values.shape[1])
        out_dim = int(values.shape[0]) if out_features is None else int(out_features)
        in_dim = padded_in if in_features is None else int(in_features)
        return TensorFP8LinearWeight(
            values=values,
            scale_mma=scale_mma,
            block_scale=block_scale,
            output_scale=output_scale,
            in_features=in_dim,
            padded_in_features=padded_in,
            out_features=out_dim,
        )

    if store.has(f"{prefix}.values") and store.has(f"{prefix}.global_scale") and store.has(f"{prefix}.scale_mma"):
        from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight

        values = store.require(f"{prefix}.values")
        scale_mma = store.require(f"{prefix}.scale_mma")
        global_scale = store.require(f"{prefix}.global_scale")
        activation_global_scale = store.get(f"{prefix}.activation_global_scale")
        out_dim = int(values.shape[0]) if out_features is None else int(out_features)
        in_dim = int(values.shape[1]) * 2 if in_features is None else int(in_features)
        kind = _infer_nvfp4_global_scale_kind(store, prefix, default_nvfp4_global_scale_kind)
        return NVFP4LinearWeight(
            values=values,
            scale_mma=scale_mma,
            global_scale=global_scale,
            global_scale_kind=kind,
            in_features=in_dim,
            out_features=out_dim,
            activation_global_scale=activation_global_scale,
        )

    if store.has(f"{prefix}.values") and store.has(f"{prefix}.metadata"):
        from b12x.gemm.blockscaled._iq2_xs import BlockQuantLinearWeight

        values = store.require(f"{prefix}.values")
        metadata = store.require(f"{prefix}.metadata")
        global_scale = store.get(f"{prefix}.global_scale")
        codec = _infer_block_quant_codec(store, prefix, values, metadata, default_block_codec)
        if values.ndim == 4:
            # [N/B, K/block, B, payload_bytes]
            out_dim_inferred = int(values.shape[0]) * int(values.shape[2])
            block_w = 32 if codec == "q8_0" else 256
            in_dim_inferred = int(values.shape[1]) * block_w
        else:
            out_dim_inferred = int(values.shape[0])
            in_dim_inferred = int(values.shape[1]) * 4
        out_dim = out_dim_inferred if out_features is None else int(out_features)
        in_dim = in_dim_inferred if in_features is None else int(in_features)
        return BlockQuantLinearWeight(
            values=values,
            metadata=metadata,
            in_features=in_dim,
            out_features=out_dim,
            codec=codec,
            global_scale=global_scale,
        )

    if store.has(f"{prefix}.values") and store.has(f"{prefix}.scale_mma"):
        values = store.require(f"{prefix}.values")
        layout_type = store.layout_type_under(prefix)
        if values.dtype == torch.uint8 or layout_type.endswith(".MXFP4LinearWeight"):
            from b12x.gemm.blockscaled._linear import MXFP4LinearWeight

            scale_mma = store.require(f"{prefix}.scale_mma")
            out_dim = int(values.shape[0]) if out_features is None else int(out_features)
            in_dim = int(values.shape[1]) * 2 if in_features is None else int(in_features)
            return MXFP4LinearWeight(
                values=values,
                scale_mma=scale_mma,
                in_features=in_dim,
                out_features=out_dim,
            )
        return reconstruct_mxfp8_rows(store, prefix)

    raise ValueError(f"cannot reconstruct linear weight at {prefix!r}: no recognized views in catalog")


def reconstruct_mlp_weights(
    store: PreparedViewStore,
    prefix: str,
    *,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    default_nvfp4_global_scale_kind: str = "multiplier",
    default_block_codec: str | None = None,
) -> MLPWeights:
    """Reconstruct `MLPWeights(gate_up, down)` from catalog views under `prefix`."""
    gate_up = reconstruct_linear_weight(
        store,
        f"{prefix}.gate_up",
        out_features=None if intermediate_size is None else 2 * intermediate_size,
        in_features=hidden_size,
        default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
        default_block_codec=default_block_codec,
    )
    down = reconstruct_linear_weight(
        store,
        f"{prefix}.down",
        out_features=hidden_size,
        in_features=intermediate_size,
        default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
        default_block_codec=default_block_codec,
    )
    return MLPWeights(gate_up=gate_up, down=down)


def reconstruct_prepared_experts(
    store: PreparedViewStore,
    prefix: str,
    *,
    plan,
    immutable_input_scales: bool = False,
    w4a8_weight_pack: str | None = None,
):
    """Reconstruct a b12x `PreparedExperts` bundle from already-prepared catalog views."""
    from b12x.moe.fused_moe import PreparedExperts
    from b12x.moe.fused_moe._impl import (
        B12XFP4ExpertWeights,
        PreparedWeightLayout,
        WeightPreparationTransform,
        _PreparedW4A8Weights,
        _PreparedWeightRepresentation,
    )
    from b12x.moe._shared.kernels.activations import is_gated_moe_activation

    impl_prefix = f"{prefix}._impl" if store.has_prefix(f"{prefix}._impl") else prefix
    if store.has_prefix(f"{impl_prefix}.nvfp4_csf"):
        raise ValueError(
            f"{prefix}: NVFP4-CSF expert scale compression requires CSF decoder views that are not "
            "supported by this rebuild path"
        )
    unsupported = (
        WeightPreparationTransform.W4A16_TRELLIS,
        WeightPreparationTransform.W4A8_TRELLIS,
        WeightPreparationTransform.W4A16_IQ2_XS,
        WeightPreparationTransform.W4A16_IQ2_XXS,
        WeightPreparationTransform.W4A16_Q8_0,
        WeightPreparationTransform.W4A16_NRV1,
        WeightPreparationTransform.W4A16_NRV2,
        WeightPreparationTransform.W6A8_MXFP6,
    )
    if any(t in plan._impl.transforms for t in unsupported):
        raise ValueError(
            f"{prefix}: expert transforms {tuple(t.value for t in plan._impl.transforms)!r} are not "
            "supported by this rebuild path"
        )

    a1_gscale = store.require(f"{impl_prefix}.a1_gscale")
    w1_fp4 = store.require(f"{impl_prefix}.w1_fp4")
    w1_blockscale = store.require(f"{impl_prefix}.w1_blockscale")
    w1_alphas = store.require(f"{impl_prefix}.w1_alphas")
    a2_gscale = store.require(f"{impl_prefix}.a2_gscale")
    w2_fp4 = store.require(f"{impl_prefix}.w2_fp4")
    w2_blockscale = store.require(f"{impl_prefix}.w2_blockscale")
    w2_alphas = store.require(f"{impl_prefix}.w2_alphas")

    p = plan._impl
    params_dtype = getattr(torch, p.io_dtype) if isinstance(p.io_dtype, str) else p.io_dtype
    transforms = p.transforms
    representation = None

    if WeightPreparationTransform.W4A8_QMMA in transforms:
        pack = w4a8_weight_pack
        if pack is None:
            w1_spec = store.spec(f"{impl_prefix}.w1_fp4")
            if w1_spec is not None and w1_spec.sources:
                enc = w1_spec.sources[0].piece_encoding
                if "canonical_presplit" in enc:
                    pack = "canonical_presplit"
        kwargs: dict[str, Any] = dict(
            w13_rp=w1_fp4,
            w13_sfb=w1_blockscale,
            w2_rp=w2_fp4,
            w2_sfb=w2_blockscale,
            num_experts=p.num_experts,
            hidden_size=p.hidden_size,
            intermediate_size=p.intermediate_size,
            params_dtype=params_dtype,
            source_format=p.source_format,
            w13_layout=p.w13_layout,
        )
        if pack is not None:
            kwargs["weight_pack"] = pack
        value = _PreparedW4A8Weights(**kwargs)
        representation = _PreparedWeightRepresentation(
            quant_mode="w4a8_mx",
            layout=PreparedWeightLayout.QMMA_REPACKED,
            value=value,
        )
    elif WeightPreparationTransform.W8A8_MXFP8 in transforms:
        from b12x.moe.fused_moe._impl import _prepare_w8a8_from_mxfp8_source

        value = _prepare_w8a8_from_mxfp8_source(
            w1_fp8=w1_fp4,
            w1_blockscale=w1_blockscale,
            w1_global_scale=w1_alphas,
            w2_fp8=w2_fp4,
            w2_blockscale=w2_blockscale,
            w2_global_scale=w2_alphas,
            a1_gscale=a1_gscale,
            a2_gscale=a2_gscale,
            activation=p.activation,
            source_format=p.source_format,
            w13_layout=p.w13_layout,
            num_experts=p.num_experts,
            hidden_size=p.hidden_size,
            intermediate_size=p.intermediate_size,
        )
        representation = _PreparedWeightRepresentation(
            quant_mode="w8a8_mx",
            layout=PreparedWeightLayout.SOURCE_NATIVE,
            value=value,
        )
    elif WeightPreparationTransform.W4A16_NATIVE in transforms:
        from b12x.moe._shared.kernels.w4a16.prepare import (
            W4A16ModelOptWeights,
            _make_workspace,
        )

        scale_format = "e8m0_k32" if p.source_format == "fp4_e8m0_k32" else "e4m3_k16"
        value = W4A16ModelOptWeights(
            w13=w1_fp4,
            w13_scale=w1_blockscale,
            w13_global_scale=w1_alphas,
            w2=w2_fp4,
            w2_scale=w2_blockscale,
            w2_global_scale=w2_alphas,
            workspace=_make_workspace(w1_fp4.device, max_blocks_per_sm=4) if w1_fp4.device.type == "cuda" else None,
            hidden_size=p.hidden_size,
            intermediate_size=p.intermediate_size,
            num_experts=p.num_experts,
            is_gated=is_gated_moe_activation(p.activation),
            params_dtype=params_dtype,
            source_format=p.source_format,
            w13_layout=p.w13_layout,
            weight_layout="modelopt",
            scale_format=scale_format,
        )
        representation = _PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=PreparedWeightLayout.SOURCE_NATIVE,
            value=value,
        )
    elif WeightPreparationTransform.W4A16_PACKED in transforms:
        from b12x.moe._shared.kernels.w4a16.prepare import (
            W4A16PackedWeights,
            _make_workspace,
        )

        scale_format = "e8m0_k32" if p.source_format == "fp4_e8m0_k32" else "e4m3_k16"
        value = W4A16PackedWeights(
            w13=w1_fp4,
            w13_scale=w1_blockscale,
            w13_global_scale=w1_alphas,
            w2=w2_fp4,
            w2_scale=w2_blockscale,
            w2_global_scale=w2_alphas,
            workspace=_make_workspace(w1_fp4.device, max_blocks_per_sm=4) if w1_fp4.device.type == "cuda" else None,
            hidden_size=p.hidden_size,
            intermediate_size=p.intermediate_size,
            num_experts=p.num_experts,
            is_gated=is_gated_moe_activation(p.activation),
            params_dtype=params_dtype,
            source_format=p.source_format,
            w13_layout=p.w13_layout,
            weight_layout="packed",
            scale_format=scale_format,
        )
        representation = _PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=PreparedWeightLayout.MMA_PACKED,
            value=value,
        )
    elif any(t != WeightPreparationTransform.RUNTIME_ALPHAS for t in transforms):
        raise ValueError(
            f"{prefix}: unsupported PreparedExperts transforms {tuple(t.value for t in transforms)!r}"
        )

    impl = B12XFP4ExpertWeights(
        plan=p,
        a1_gscale=a1_gscale,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_blockscale,
        w1_alphas=w1_alphas,
        a2_gscale=a2_gscale,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_blockscale,
        w2_alphas=w2_alphas,
        representation=representation,
        immutable_input_scales=immutable_input_scales,
    )
    return _retain_prepared_workspace(PreparedExperts(plan=plan, _impl=impl))


def reconstruct_module_weights(
    store: PreparedViewStore,
    prefix: str,
    module: torch.nn.Module,
    *,
    skip_missing: bool = False,
) -> torch.nn.Module:
    """Populate `module` parameters and declared buffers in place from `store` views under `prefix`."""
    for name, _param in list(module.named_parameters()):
        view_name = f"{prefix}.{name}"
        tensor = store.get(view_name)
        if tensor is None:
            if skip_missing:
                continue
            store.require(view_name)
        parent_path, _, attr = name.rpartition(".")
        target = module.get_submodule(parent_path) if parent_path else module
        setattr(target, attr, torch.nn.Parameter(tensor, requires_grad=False))

    for mod_path, submod in module.named_modules():
        type_key = f"{type(submod).__module__}.{type(submod).__qualname__}"
        declared_bufs = MODULE_BUFFER_FIELDS.get(type_key, frozenset())
        for buf_name in sorted(declared_bufs):
            if buf_name not in submod._buffers:
                continue
            rel = f"{mod_path}.{buf_name}" if mod_path else buf_name
            view_name = f"{prefix}.{rel}"
            tensor = store.get(view_name)
            if tensor is None:
                if skip_missing:
                    continue
                store.require(view_name)
            submod._buffers[buf_name] = tensor
    return module


def reconstruct_dflash2_weights(
    store: PreparedViewStore,
    prefix: str,
    *,
    default_nvfp4_global_scale_kind: str = "multiplier",
):
    """Reconstruct `hyperflare_recipes.components.dflash2_weights.DraftWeights` from `store`."""
    from .dflash2_weights import DraftLayerWeights, DraftWeights

    projection = reconstruct_linear_weight(
        store, f"{prefix}.projection", default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
    )
    hidden_norm = store.require(f"{prefix}.hidden_norm")
    context_kv = reconstruct_linear_weight(
        store, f"{prefix}.context_kv", default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
    )
    norm = store.require(f"{prefix}.norm")
    layer_indices = store.child_indices(f"{prefix}.layers")
    if layer_indices != list(range(len(layer_indices))) or not layer_indices:
        raise ValueError(f"{prefix}.layers has invalid layer indices {layer_indices}")
    layers = []
    for index in layer_indices:
        lp = f"{prefix}.layers[{index}]"
        qkv = reconstruct_linear_weight(
            store, f"{lp}.qkv", default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
        )
        output = reconstruct_linear_weight(
            store, f"{lp}.output", default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
        )
        query_norm = store.require(f"{lp}.query_norm")
        key_norm = store.require(f"{lp}.key_norm")
        input_norm = store.require(f"{lp}.input_norm")
        post_attention_norm = store.require(f"{lp}.post_attention_norm")
        mlp = reconstruct_mlp_weights(
            store, f"{lp}.mlp", default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
        )
        attention_conv = {
            key: store.require(f"{lp}.attention_conv[{key!r}]")
            for key in store.child_keys(f"{lp}.attention_conv")
        }
        mlp_conv = {
            key: store.require(f"{lp}.mlp_conv[{key!r}]")
            for key in store.child_keys(f"{lp}.mlp_conv")
        }
        layers.append(
            DraftLayerWeights(
                qkv=qkv,
                output=output,
                query_norm=query_norm,
                key_norm=key_norm,
                input_norm=input_norm,
                post_attention_norm=post_attention_norm,
                mlp=mlp,
                attention_conv=attention_conv,
                mlp_conv=mlp_conv,
            )
        )
    selector = {
        key: store.require(f"{prefix}.selector[{key!r}]")
        for key in store.child_keys(f"{prefix}.selector")
    }
    return DraftWeights(
        projection=projection,
        hidden_norm=hidden_norm,
        context_kv=context_kv,
        norm=norm,
        layers=tuple(layers),
        selector=selector,
    )


def reconstruct_tether_weights(
    store: PreparedViewStore,
    prefix: str,
    *,
    default_nvfp4_global_scale_kind: str = "multiplier",
):
    """Reconstruct `hyperflare_recipes.components.tether_weights.TetherWeights` from `store`."""
    from .tether_weights import TetherLayerWeights, TetherWeights

    def lin(name: str):
        return reconstruct_linear_weight(
            store, name, default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
        )

    def opt_lin(name: str):
        return lin(name) if store.has_prefix(name) else None

    layer_indices = store.child_indices(f"{prefix}.layers")
    if layer_indices != list(range(len(layer_indices))) or not layer_indices:
        raise ValueError(f"{prefix}.layers has invalid layer indices {layer_indices}")
    layers = []
    for index in layer_indices:
        lp = f"{prefix}.layers[{index}]"
        layers.append(
            TetherLayerWeights(
                ctx_pre_norm=store.require(f"{lp}.ctx_pre_norm"),
                ctx_q_proj=lin(f"{lp}.ctx_q_proj"),
                ctx_q_norm=store.require(f"{lp}.ctx_q_norm"),
                ctx_o_proj=lin(f"{lp}.ctx_o_proj"),
                ctx_tanh_gate=store.require(f"{lp}.ctx_tanh_gate"),
                gdn_pre_norm=store.require(f"{lp}.gdn_pre_norm"),
                gdn_q_proj=lin(f"{lp}.gdn_q_proj"),
                gdn_z_proj=lin(f"{lp}.gdn_z_proj"),
                gdn_z_bias=store.require(f"{lp}.gdn_z_bias"),
                gdn_head_norm=store.require(f"{lp}.gdn_head_norm"),
                gdn_o_proj=lin(f"{lp}.gdn_o_proj"),
                gdn_tanh_gate=store.require(f"{lp}.gdn_tanh_gate"),
                blk_pre_norm=store.require(f"{lp}.blk_pre_norm"),
                blk_qkv_proj=lin(f"{lp}.blk_qkv_proj"),
                blk_o_proj=lin(f"{lp}.blk_o_proj"),
                blk_adj_proj=lin(f"{lp}.blk_adj_proj"),
                blk_tanh_adj_gate=store.require(f"{lp}.blk_tanh_adj_gate"),
                mlp_pre_norm=store.require(f"{lp}.mlp_pre_norm"),
                mlp=reconstruct_mlp_weights(
                    store, f"{lp}.mlp", default_nvfp4_global_scale_kind=default_nvfp4_global_scale_kind,
                ),
                attention_conv={
                    key: store.require(f"{lp}.attention_conv[{key!r}]")
                    for key in store.child_keys(f"{lp}.attention_conv")
                },
                mlp_conv={
                    key: store.require(f"{lp}.mlp_conv[{key!r}]")
                    for key in store.child_keys(f"{lp}.mlp_conv")
                },
            )
        )
    selector = {
        key: store.require(f"{prefix}.selector[{key!r}]")
        for key in store.child_keys(f"{prefix}.selector")
    }
    return TetherWeights(
        enorm=store.require(f"{prefix}.enorm"),
        hc_norm=store.require(f"{prefix}.hc_norm"),
        hc_proj=lin(f"{prefix}.hc_proj"),
        tok_in_proj=lin(f"{prefix}.tok_in_proj"),
        slot_hc_gate=store.require(f"{prefix}.slot_hc_gate"),
        slot_ctx_bias=store.require(f"{prefix}.slot_ctx_bias"),
        slot_ctx_scale=store.require(f"{prefix}.slot_ctx_scale"),
        slot_bonus_gate=store.require(f"{prefix}.slot_bonus_gate"),
        slot_embeddings=store.require(f"{prefix}.slot_embeddings"),
        ple_in_norm=store.get(f"{prefix}.ple_in_norm"),
        ple_in_proj=opt_lin(f"{prefix}.ple_in_proj"),
        slot_ple_gate=store.get(f"{prefix}.slot_ple_gate"),
        final_norm=store.require(f"{prefix}.final_norm"),
        out_proj=lin(f"{prefix}.out_proj"),
        pre_head_norm=store.get(f"{prefix}.pre_head_norm"),
        layers=tuple(layers),
        selector=selector,
    )


def reconstruct_steering_sidecar(
    store: PreparedViewStore,
    prefix: str,
    *,
    expected_sha256: str | bytes | None = None,
    read_site: str = "post_o_proj",
):
    """Reconstruct `SteeringSidecarV2` from catalog views under `prefix`, or None when absent."""
    if not store.has_prefix(prefix):
        return None
    from types import MappingProxyType
    from .steering import LayerSteeringV2, SteeringSidecarV2

    indices = store.child_indices(f"{prefix}.layers")
    layers: dict[int, LayerSteeringV2] = {}
    for index in indices:
        lp = f"{prefix}.layers[{index}]"
        basis = store.require(f"{lp}.basis")
        read_basis = store.get(f"{lp}.read_basis")
        strength_tensor = store.get(f"{lp}.strength")
        if strength_tensor is None:
            raise ValueError(
                f"{lp}: steering layer has scalar strength omitted from PreparedWeightCatalog; "
                "cannot reconstruct scalar-strength steering sidecar without tensor strength"
            )
        layers[index] = LayerSteeringV2(
            basis=basis,
            strength=strength_tensor,
            read_basis=read_basis,
        )
    if isinstance(expected_sha256, bytes):
        digest = expected_sha256
    elif isinstance(expected_sha256, str) and expected_sha256:
        digest = bytes.fromhex(expected_sha256)
    else:
        digest = b"\x00" * 32
    return SteeringSidecarV2(layers=MappingProxyType(layers), sha256=digest, read_site=read_site)
