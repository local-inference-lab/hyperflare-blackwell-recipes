# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the pinned Qwen checkpoint for b12x without dequantizing weights."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
import json
from math import isfinite
from typing import TYPE_CHECKING

from ignition.preparation.checkpoint import CheckpointError
from ignition.preparation.persistent import persistent_empty, persistent_zeros

from hyperflare_recipes.components.gated_delta import QKVZBA_ROW_ALIGNMENT
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader, _aligned_range, retained_storage_context
from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointManifest, qwen38_quantized_layers
from .checkpoint_schema import TEXT_PREFIX
from .geometry import QWEN38_GEOMETRY, QwenGeometry

if TYPE_CHECKING:
    import torch

    from b12x.gemm.blockscaled import Weight
    from b12x.moe.fused_moe import PreparedExperts


_NVFP4_EXPERT_FORMATS = frozenset(("nvfp4", "nvfp4_csf"))


def decoder_routed_expert_specs(
    quantization: Mapping[str, object],
    geometry: QwenGeometry,
) -> frozenset[tuple[str, str]]:
    """Return distinct ``(format, activation_mode)`` pairs across decoder routed experts."""
    from ignition.preparation.quantization import expert_format

    return frozenset(
        expert_format(quantization, f"{TEXT_PREFIX}.layers.{layer}.mlp.experts")
        for layer in range(geometry.num_hidden_layers)
    )


def require_uniform_decoder_routed_experts(
    quantization: Mapping[str, object],
    geometry: QwenGeometry,
) -> frozenset[tuple[str, str]]:
    """Reject mixed routed-expert formats or activation modes under tiered MoE offload."""
    specs = decoder_routed_expert_specs(quantization, geometry)
    if len(specs) > 1:
        raise ValueError(
            "tiered MoE offload requires uniform routed-expert quantization across decoder layers; "
            f"found {sorted(specs)}"
        )
    return specs


def has_nvfp4_a4_routed_experts(specs: frozenset[tuple[str, str]]) -> bool:
    """Return True when at least one decoder layer has calibrated W4A4 NVFP4 routed experts."""
    return any(fmt in _NVFP4_EXPERT_FORMATS and mode == "a4" for fmt, mode in specs)


def _expert_ids(
    layer: int,
    expert_ids: Sequence[int] | None,
    *,
    geometry: QwenGeometry = QWEN38_GEOMETRY,
) -> tuple[int, ...]:
    if type(layer) is not int or not 0 <= layer < geometry.num_hidden_layers:
        raise ValueError(f"decoder layer must be an integer in [0, {geometry.num_hidden_layers})")
    ids = tuple(range(geometry.num_experts)) if expert_ids is None else tuple(expert_ids)
    if not ids or any(type(i) is not int or not 0 <= i < geometry.num_experts for i in ids):
        raise ValueError(f"expert IDs must be a nonempty sequence of integers in [0, {geometry.num_experts})")
    if len(set(ids)) != len(ids):
        raise ValueError("expert IDs must be unique")
    return ids


@dataclass(frozen=True, slots=True)
class ExpertMemoryPlan:
    """Exact source sizes and shared scratch; excludes b12x derived metadata."""

    expert_ids: tuple[int, ...]
    packed_bytes: int
    csf_bytes: int
    scalar_bytes: int
    scale_scratch_bytes: int


def expert_memory_plan(
    manifest: CheckpointManifest, layer: int, expert_ids: Sequence[int] | None = None
) -> ExpertMemoryPlan:
    geometry = manifest.geometry
    ids = _expert_ids(layer, expert_ids, geometry=geometry)
    sizes = {"packed": 0, "csf": 0, "scalar": 0}
    for expert in ids:
        for projection in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.{expert}.{projection}"
            for suffix, kind in (
                ("weight", "packed"), ("weight_packed", "packed"),
                ("weight_scale_2", "scalar"), ("weight_global_scale", "scalar"),
                ("input_scale", "scalar"), ("input_global_scale", "scalar"),
                ("weight_scale.nvfp4_csf_fixed", "csf"), ("weight_scale.nvfp4_csf_exceptions", "csf"),
                *((f"weight_scale.csf32_{field}", "csf")
                  for field in ("bases", "codes", "page_bases", "offsets", "exceptions")),
            ):
                tensor = manifest.tensors.get(f"{prefix}.{suffix}")
                if tensor is not None:
                    sizes[kind] += tensor.nbytes
    return ExpertMemoryPlan(
        ids, sizes["packed"], sizes["csf"], sizes["scalar"],
        len(ids) * geometry.expert_scale_scratch_bytes_per_expert(),
    )


def allocate_expert_scale_scratch(
    device: torch.device | str,
    expert_count: int | None = None,
    *,
    shard: TensorParallelShard = TensorParallelShard(0, 1),
    geometry: QwenGeometry = QWEN38_GEOMETRY,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate scale expansion storage shared by serial decoder layer calls."""
    import torch

    if expert_count is None:
        expert_count = geometry.num_experts
    if type(expert_count) is not int or not 1 <= expert_count <= geometry.num_experts:
        raise ValueError(f"expert_count must be an integer in [1, {geometry.num_experts}]")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("expert scale scratch requires a CUDA device")
    (w13_rows, w13_cols), (w2_rows, w2_cols) = geometry.expert_scale_scratch_shapes(shard.world_size)
    with retained_storage_context():
        return (
            torch.empty((expert_count, w13_rows, w13_cols), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((expert_count, w2_rows, w2_cols), dtype=torch.float8_e4m3fn, device=device),
        )


def _require_equal_fc1_global_scales(
    sources: Mapping[str, torch.Tensor],
    root: str,
    ids: tuple[int, ...],
) -> None:
    import torch

    for expert in ids:
        up_name = f"{root}.{expert}.up_proj.weight_global_scale"
        gate_name = f"{root}.{expert}.gate_proj.weight_global_scale"
        if up_name not in sources or gate_name not in sources:
            continue
        up = sources[up_name]
        gate = sources[gate_name]
        if (
            up.dtype == torch.float32
            and gate.dtype == torch.float32
            and up.numel() == 1
            and gate.numel() == 1
            and up.item() != gate.item()
        ):
            raise ValueError(
                f"{root}.{expert}: W4A16 NVFP4 experts require equal gate_proj and up_proj "
                f"weight_global_scale (got {gate.item()!r} vs {up.item()!r}); b12x W4A16 requires "
                "one shared FC1 global scale per expert"
            )


def _expert_scale_vectors(
    sources: Mapping[str, torch.Tensor],
    layer: int,
    ids: tuple[int, ...],
    *,
    prefix=None,
    compressed: bool = False,
):
    import torch

    w13, w2, a1, a2 = [], [], [], []
    root = prefix or f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"
    weight_suffix = "weight_global_scale" if compressed else "weight_scale_2"
    input_suffix = "input_global_scale" if compressed else "input_scale"
    for expert in ids:
        expert_prefix = f"{root}.{expert}"
        values = {}
        for projection in ("gate_proj", "up_proj", "down_proj"):
            for suffix in (weight_suffix, input_suffix):
                name = f"{expert_prefix}.{projection}.{suffix}"
                if name not in sources:
                    raise ValueError(f"{name} is required for calibrated NVFP4 activations")
                value = sources[name]
                if value.device.type != "cpu" or value.dtype != torch.float32 or value.numel() != 1:
                    raise ValueError(f"{name} requires a CPU float32 scalar")
                scalar = value.item()
                if not isfinite(scalar) or scalar <= 0:
                    raise ValueError(f"{name} must be finite and positive")
                values[projection, suffix] = scalar
        if compressed:
            # Qwen routed experts use w13 layout (up_proj first, gate_proj second).
            # compressed-tensors stores weight_global_scale as a reciprocal (448*6/amax)
            # and input_global_scale directly as the activation quantization multiplier.
            w13.append((1.0 / values["up_proj", weight_suffix], 1.0 / values["gate_proj", weight_suffix]))
            w2.append(1.0 / values["down_proj", weight_suffix])
            a1.append(min(values["up_proj", input_suffix], values["gate_proj", input_suffix]))
            a2.append(values["down_proj", input_suffix])
        else:
            for suffix in (weight_suffix, input_suffix):
                if values["gate_proj", suffix] != values["up_proj", suffix]:
                    raise ValueError(f"{expert_prefix}: gate/up {suffix} differ; fused NVFP4 requires equal scales")
            w13.append(values["up_proj", weight_suffix])
            w2.append(values["down_proj", weight_suffix])
            a1.append(values["up_proj", input_suffix])
            a2.append(values["down_proj", input_suffix])
    if compressed:
        w13_tensor = torch.tensor(w13, dtype=torch.float32)
        if bool((w13_tensor[:, 0] == w13_tensor[:, 1]).all()):
            w13_tensor = w13_tensor[:, 0].contiguous()
        vectors = (
            w13_tensor,
            torch.tensor(w2, dtype=torch.float32),
            torch.tensor(a1, dtype=torch.float32),
            torch.tensor(a2, dtype=torch.float32),
        )
    else:
        vectors = (
            torch.tensor(w13, dtype=torch.float32), torch.tensor(w2, dtype=torch.float32),
            torch.tensor(a1, dtype=torch.float32).reciprocal(),
            torch.tensor(a2, dtype=torch.float32).reciprocal(),
        )
    if any(not bool((torch.isfinite(vector) & (vector > 0)).all()) for vector in vectors):
        raise ValueError("expert activation reciprocal scales must remain finite in float32")
    return vectors


def excluded_weight_components(*, language_model_only: bool = False) -> tuple[str, ...]:
    """Return manifest components omitted from GPU decoder weight loading."""
    return ("mtp", "ple_tables", "vision") if language_model_only else ("mtp", "ple_tables")


class QwenWeightLoader(DirectWeightLoader):
    """Direct checkpoint transfers and explicit, bounded b12x weight preparation.

    ``prefixes`` bounds component qualification; omit it for a complete recipe.
    MTP and PLE table payloads are excluded. Returned tensors own GPU storage
    beyond this context's lifetime. Compressed expert scales use at most one
    layer of GPU staging for partitioning and native-layout preparation.
    """

    # Class defaults preserved for lightweight test subclasses that bypass __init__.
    online_mxfp8: bool = False
    language_model_only: bool = False
    moe_prefill_activation: str | None = None

    def __init__(self, *args, shard=TensorParallelShard(0, 1), force_moe_decode_a16=False,
                 moe_prefill_activation=None,
                 expert_scale_compression=None, online_mxfp8=False, language_model_only=False, **kwargs):
        super().__init__(*args, **kwargs)
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("Qwen expert scale compression must be None or 'csf'")
        if moe_prefill_activation not in (None, "a4", "a4-2term", "a16"):
            raise ValueError("moe_prefill_activation must be None, 'a4', 'a4-2term', or 'a16'")
        if moe_prefill_activation is not None and not force_moe_decode_a16:
            raise ValueError("moe_prefill_activation requires force_moe_decode_a16")
        self.shard = shard
        self.force_moe_decode_a16 = force_moe_decode_a16
        self.moe_prefill_activation = moe_prefill_activation
        self.expert_scale_compression = expert_scale_compression
        self.online_mxfp8 = bool(online_mxfp8)
        self.language_model_only = bool(language_model_only)
        self.geometry = getattr(self.manifest, "geometry", QWEN38_GEOMETRY)

    @cached_property
    def quantization(self):
        cached = getattr(self.manifest, "quantized_layers", None)
        if cached is not None:
            return cached
        raw = json.loads((self.manifest.metadata_path / "config.json").read_text())
        return qwen38_quantized_layers(raw, self.geometry)

    def _selected_names(self):
        excluded = excluded_weight_components(language_model_only=self.language_model_only)
        return {
            name for name, tensor in self.manifest.tensors.items()
            if tensor.component not in excluded
            and (self.prefixes is None or name.startswith(self.prefixes))
        }

    def _nvfp4_calibration(self, prefix):
        entry = self.quantization[prefix]
        if entry.get("storage") != "compressed_tensors":
            return super()._nvfp4_calibration(prefix)
        import torch

        algorithm = entry["quant_algo"]
        names = ("weight_global_scale", "input_global_scale") if algorithm == "NVFP4" else ("weight_global_scale",)
        values = []
        for name in names:
            scalar = self._sources[f"{prefix}.{name}"]
            if (scalar.dtype != torch.float32 or scalar.numel() != 1
                    or not bool((torch.isfinite(scalar) & (scalar > 0)).all())):
                raise ValueError(f"{prefix}.{name} must be a positive finite FP32 scalar")
            values.append(float(scalar.item()))
        return algorithm, "compressed_tensors", tuple(values)

    def _load_nvfp4_group(self, prefixes, *, row_ranges, columns=None, temporary=False):
        storages = {self.quantization[prefix].get("storage") for prefix in prefixes}
        if storages == {None}:
            return super()._load_nvfp4_group(prefixes, row_ranges=row_ranges, columns=columns, temporary=temporary)
        if storages != {"compressed_tensors"}:
            raise ValueError("fused NVFP4 projections cannot mix compressed-tensors and ModelOpt storage")
        import torch
        from b12x.quantization import swizzle_block_scale
        from b12x.gemm.blockscaled import pack_weight
        from ignition.preparation import provenance

        calibration = self._nvfp4_calibration(prefixes[0])
        if any(self._nvfp4_calibration(prefix) != calibration for prefix in prefixes[1:]):
            raise ValueError("fused NVFP4 projections require identical weight and activation calibration")
        parts, sources = [], []
        for prefix, rows in zip(prefixes, row_ranges, strict=True):
            source = self._sources[f"{prefix}.weight_packed"]
            scale = self._sources[f"{prefix}.weight_scale"]
            if source.ndim != 2 or source.dtype != torch.uint8:
                raise ValueError(f"{prefix}: compressed-tensors NVFP4 weight_packed must be a packed uint8 matrix")
            n, packed_k = source.shape
            k = packed_k * 2
            if (k % 16 or scale.ndim != 2 or scale.dtype != torch.float8_e4m3fn
                    or scale.shape[0] < n or scale.shape[1] < k // 16):
                raise ValueError(f"{prefix}: compressed-tensors NVFP4 block scale geometry or dtype mismatch")
            r0, r1 = _aligned_range(rows, n, 1)
            c0, c1 = _aligned_range(columns, k, 16)
            parts.append((source[r0:r1, c0 // 2:c1 // 2], scale[r0:r1, c0 // 16:c1 // 16]))
            sources.append(dict(tensor=f"{prefix}.weight_packed", ranges=((r0, r1), (c0 // 2, c1 // 2))))
        logical_k = parts[0][0].shape[1] * 2
        if any(part.shape[1] * 2 != logical_k for part, _ in parts):
            raise ValueError("packed projections must share input width")
        stored_k = (logical_k + 127) // 128 * 128
        total_rows = sum(part.shape[0] for part, _ in parts)
        empty = torch.empty if temporary else persistent_empty
        zeros = torch.zeros if temporary else persistent_zeros
        allocate = None if temporary else persistent_empty
        values = zeros((total_rows, stored_k // 2), dtype=torch.uint8, device=self.device)
        scales = torch.zeros((total_rows, stored_k // 16), dtype=torch.float8_e4m3fn, device=self.device)
        offset = 0
        for source, scale in parts:
            end = offset + source.shape[0]
            self._copy(values[offset:end, :logical_k // 2], source)
            self._copy(scales[offset:end, :logical_k // 16], scale)
            offset = end
        raw_scalar = self._sources[f"{prefixes[0]}.weight_global_scale"]
        inv_gain = raw_scalar.reciprocal()
        if not bool((torch.isfinite(inv_gain) & (inv_gain > 0)).all()):
            raise ValueError(f"{prefixes[0]}.weight_global_scale reciprocal must remain positive and finite")
        gain = empty(raw_scalar.shape, dtype=torch.float32, device=self.device)
        self._copy(gain, inv_gain)
        activation_scale = None
        if calibration[0] == "NVFP4":
            activation = self._sources[f"{prefixes[0]}.input_global_scale"]
            activation_scale = empty(activation.shape, dtype=activation.dtype, device=self.device)
            self._copy(activation_scale, activation)
        self._session.flush()
        weight = pack_weight(values, swizzle_block_scale(scales, allocate=allocate), recipe="nvfp4",
                             global_scale=gain, global_scale_kind="multiplier",
                             activation_global_scale=activation_scale, allocate=allocate)
        provenance.record_sources(values, sources, packing="nvfp4", statistics_domain="tensor",
            concatenation_axis=0 if len(sources) > 1 else None,
            packing_parameters=dict(format="nvfp4", group_size=16))
        return replace(weight, in_features=logical_k)

    def load_gdn_projections(
        self, prefix: str, *, include_replicated_ba: bool = True, pack_ba: bool = False,
    ) -> dict[str, Weight]:
        g = self.geometry
        qkv = self.shard.fused_partitions((g.gdn_k_dim, g.gdn_k_dim, g.gdn_v_dim))
        value = self.shard.partition(g.gdn_v_dim)
        heads = self.shard.partition(g.linear_num_value_heads)
        qkvz_parts = (f"{prefix}.in_proj_qkv",) * 3 + (f"{prefix}.in_proj_z",)
        ba_parts = (f"{prefix}.in_proj_b", f"{prefix}.in_proj_a")
        if (
            pack_ba
            and all(self.linear_format(part) == "mxfp8" for part in (*qkvz_parts, *ba_parts))
        ):
            return {
                "in_proj_qkvzba": self.load_linear_group(
                    (*qkvz_parts, *ba_parts),
                    row_ranges=(*qkv, value, heads, heads),
                    row_alignment=QKVZBA_ROW_ALIGNMENT,
                ),
                "out_proj": self.load_linear(f"{prefix}.out_proj", columns=value),
            }
        if (
            self.online_mxfp8
            and pack_ba
            and all(self.linear_format(part) == "mxfp8" for part in qkvz_parts)
            and all(self.linear_format(part) == "bfloat16" for part in ba_parts)
        ):
            import torch
            from b12x.gemm.blockscaled import pack_weight
            from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
            from ignition.preparation.persistent import persistent_cat, persistent_empty

            qkvz = self.load_linear_group(qkvz_parts, row_ranges=(*qkv, value), temporary=True)
            ba_bf16 = self.load_linear_group(ba_parts, row_ranges=(heads, heads), temporary=True)
            if not bool(torch.isfinite(ba_bf16).all()):
                raise ValueError(f"{prefix}.in_proj_ba contains nonfinite BF16 weights")
            ba_mx = quantize_mxfp8_rows_torch(ba_bf16)
            qkvz_vals = qkvz.weight.values
            qkvz_scales = qkvz.weight.scale_rows.view(torch.uint8).reshape(qkvz_vals.shape[0], -1)
            ba_scales = ba_mx.scale_rows.view(torch.uint8).reshape(ba_bf16.shape[0], -1)
            total_rows = qkvz_vals.shape[0] + ba_mx.values.shape[0]
            pad_rows = (-total_rows) % QKVZBA_ROW_ALIGNMENT
            if pad_rows:
                val_pad = torch.zeros(
                    (pad_rows, qkvz_vals.shape[1]), dtype=qkvz_vals.dtype, device=qkvz_vals.device,
                )
                scale_pad = torch.full(
                    (pad_rows, qkvz_scales.shape[1]), 127, dtype=torch.uint8, device=qkvz_scales.device,
                )
                values = persistent_cat((qkvz_vals, ba_mx.values, val_pad), dim=0)
                scales = persistent_cat((qkvz_scales, ba_scales, scale_pad), dim=0)
                del val_pad, scale_pad
            else:
                values = persistent_cat((qkvz_vals, ba_mx.values), dim=0)
                scales = persistent_cat((qkvz_scales, ba_scales), dim=0)
            del qkvz, ba_bf16, ba_mx, qkvz_vals, qkvz_scales, ba_scales
            packed = pack_weight(values, scales, recipe="mxfp8", allocate=persistent_empty)
            del values, scales
            return {
                "in_proj_qkvzba": packed,
                "out_proj": self.load_linear(f"{prefix}.out_proj", columns=value),
            }
        result = {
            "in_proj_qkvz": self.load_linear_group(qkvz_parts, row_ranges=(*qkv, value)),
            "in_proj_ba": self.load_linear_group(ba_parts, row_ranges=(heads, heads)),
            "out_proj": self.load_linear(f"{prefix}.out_proj", columns=value),
        }
        ba_formats = {
            self.linear_format(f"{prefix}.in_proj_b"),
            self.linear_format(f"{prefix}.in_proj_a"),
        }
        if include_replicated_ba and self.shard.world_size > 1 and ba_formats == {"bfloat16"}:
            import torch

            if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device) == (12, 0):
                ba_names, ba_ranges = [], []
                for rank_idx in range(self.shard.world_size):
                    rank_heads = TensorParallelShard(rank_idx, self.shard.world_size).partition(
                        g.linear_num_value_heads
                    )
                    ba_names.extend((f"{prefix}.in_proj_b", f"{prefix}.in_proj_a"))
                    ba_ranges.extend((rank_heads, rank_heads))
                result["in_proj_ba_replicated"] = self.load_linear_group(
                    tuple(ba_names), row_ranges=tuple(ba_ranges)
                )
        return result

    def load_qsa_kv_scales(self, prefix: str) -> dict[str, object]:
        k_scale_name = f"{prefix}.k_proj.k_scale"
        v_scale_name = f"{prefix}.v_proj.v_scale"
        has_k, has_v = k_scale_name in self._sources, v_scale_name in self._sources
        if has_k != has_v:
            raise CheckpointError(f"{prefix}: k_proj.k_scale and v_proj.v_scale must be paired")
        if not has_k:
            return {}
        import torch
        from ignition.preparation.persistent import persistent_copy

        scales: dict[str, object] = {}
        for key, name in (("k_scale", k_scale_name), ("v_scale", v_scale_name)):
            scale = self.load_tensor(name, temporary=True).reshape(1).to(torch.float32)
            if not bool(torch.isfinite(scale).all() and (scale > 0).all()):
                raise CheckpointError(f"{name}: KV cache scale must be finite and positive")
            scales[key] = persistent_copy(scale)
        return scales

    def load_qsa_projections(self, prefix: str) -> dict[str, Weight]:
        from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8

        g = self.geometry
        kv = tuple(head * g.head_dim for head in self.shard.replicated_partition(g.num_key_value_heads))
        indexer_prefix = f"{prefix}.indexer.index_qk_proj"
        out = {
            "qkv_proj": self.load_linear_group(
                tuple(f"{prefix}.{name}" for name in ("q_proj", "k_proj", "v_proj")),
                row_ranges=(self.shard.partition(g.qsa_q_proj_width), kv, kv)),
            "o_proj": self.load_linear(f"{prefix}.o_proj", columns=self.shard.partition(g.qsa_o_proj_width)),
            "indexer.index_qk_proj": (
                quantize_bf16_linear_as_mxfp8(self.load_linear(indexer_prefix, temporary=True))
                if self.online_mxfp8 and self.linear_format(indexer_prefix) == "bfloat16"
                else self.load_linear(indexer_prefix)
            ),
        }
        out.update(self.load_qsa_kv_scales(prefix))
        return out

    def layer_uses_a4_prefill(self, layer: int) -> bool:
        if not self.force_moe_decode_a16 or getattr(self, "moe_prefill_activation", None) == "a16":
            return False
        from ignition.preparation.quantization import expert_format

        fmt, mode = expert_format(self.quantization, f"{TEXT_PREFIX}.layers.{layer}.mlp.experts")
        return fmt in _NVFP4_EXPERT_FORMATS and mode == "a4"

    def load_experts(
        self, layer: int, *, expert_ids: Sequence[int] | None = None,
        scale_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> PreparedExperts:
        """Prepare routed experts; subset IDs define local ordering in tests.

        Complete model layers require all experts. Reusing ``scale_scratch``
        across layers requires serialized execution on one CUDA stream.
        """
        self._require_open()
        from ignition.preparation.quantization import expert_format

        g = self.geometry
        ids = _expert_ids(layer, expert_ids, geometry=g)
        prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"
        fmt, mode = expert_format(self.quantization, prefix)
        activation_options = {}
        use_a4_prefill = bool(self.force_moe_decode_a16 and self.moe_prefill_activation != "a16")
        if self.expert_scale_compression is not None:
            if fmt not in _NVFP4_EXPERT_FORMATS:
                raise ValueError("Qwen expert scale compression requires NVFP4 routed experts")
            if scale_scratch is None:
                raise ValueError("Qwen expert scale compression requires scale_scratch")
        if fmt == "mxfp8":
            return self.load_mxfp8_experts(
                tuple(f"{prefix}.{expert}" for expert in ids),
                hidden_size=g.hidden_size,
                intermediate_size=g.moe_intermediate_size,
                intermediate_range=self.shard.partition(g.moe_intermediate_size, alignment=32),
            )
        if self.force_moe_decode_a16:
            if fmt not in _NVFP4_EXPERT_FORMATS or mode != "a4":
                raise ValueError("force_moe_decode_a16 requires calibrated W4A4 NVFP4 routed experts")
            if (g.moe_intermediate_size // self.shard.world_size) % 64:
                raise ValueError("force_moe_decode_a16 requires rank-local expert intermediate width divisible by 64")
            mode = "a16"
            if use_a4_prefill:
                activation_options["a4_prefill"] = True
        if fmt != "nvfp4_csf":
            compressed = self.quantization.get(prefix, {}).get("storage") == "compressed_tensors"
            if compressed and mode == "a16":
                _require_equal_fc1_global_scales(self._sources, prefix, ids)
            storage_options = (
                {
                    "weight_name": "weight_packed",
                    "global_scale_name": "weight_global_scale",
                    "global_scale_kind": "reciprocal",
                    "input_scale_name": (
                        "input_global_scale" if (mode == "a4" or use_a4_prefill) else None
                    ),
                }
                if compressed
                else {}
            )
            return self.load_fp4_experts(
                tuple(f"{prefix}.{expert}" for expert in ids),
                hidden_size=g.hidden_size, intermediate_size=g.moe_intermediate_size,
                format=fmt, activation_mode=mode,
                intermediate_range=self.shard.partition(g.moe_intermediate_size, alignment=32 if fmt == "mxfp4" else 16),
                scale_vectors=(
                    _expert_scale_vectors(self._sources, layer, ids, compressed=compressed)
                    if mode == "a4" or use_a4_prefill
                    else None
                ),
                scale_compression=self.expert_scale_compression,
                scale_scratch=scale_scratch if self.expert_scale_compression is not None else None,
                **storage_options,
                **activation_options)
        return self.load_nvfp4_experts(
            tuple(f"{TEXT_PREFIX}.layers.{layer}.mlp.experts.{expert}" for expert in ids),
            hidden_size=g.hidden_size, intermediate_size=g.moe_intermediate_size,
            intermediate_range=self.shard.partition(g.moe_intermediate_size, alignment=16),
            scale_vectors=_expert_scale_vectors(self._sources, layer, ids),
            scale_scratch=scale_scratch, activation_mode=mode, **activation_options,
        )
