# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8 checkpoint validation before b12x weight preparation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import fnmatch
import hashlib
import math
from pathlib import Path
import re
from types import MappingProxyType

from ignition.preparation.checkpoint import (
    CheckpointError,
    IndexedCheckpoint,
    TensorMetadata,
    _inspect_indexed_checkpoint,
    _parse_json,
)
from ignition.preparation.quantization import expert_format, linear_format, quantized_layers

from . import checkpoint_schema as qwen38
from .geometry import QWEN38_GEOMETRY, QwenGeometry, geometry_for_config

_FP8_SCALE_DTYPES = frozenset({None, "torch.float8_e4m3fn", "float8_e4m3fn", "fp8_e4m3"})
_FP4_STRATEGIES = frozenset({None, "tensor_group", "group"})
_PLE_DTYPE_TO_ALGO = {"fp8": "FP8", "float8_e4m3fn": "FP8", "nvfp4": "NVFP4"}


def is_compressed_tensors_quantization(config: Mapping) -> bool:
    """Return True when config.json declares a compressed-tensors quantization scheme."""
    quant = config.get("quantization_config")
    return isinstance(quant, Mapping) and quant.get("quant_method") == "compressed-tensors"


def _compile_matcher(
    patterns: list[str],
    *,
    allow_class: bool = False,
    allow_prefix: bool = False,
):
    match_all = False
    regex_matchers = []
    exact = set()
    globs = []
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"compressed-tensors pattern must be a nonempty string, got {pattern!r}")
        if pattern == "Linear":
            if allow_class:
                match_all = True
            continue
        if pattern.startswith("re:"):
            expr = pattern[3:]
            try:
                compiled = re.compile(expr)
            except re.error as exc:
                raise ValueError(f"invalid compressed-tensors regex {pattern!r}: {exc}") from exc
            regex_matchers.append(compiled.match)
        elif any(ch in pattern for ch in "*?["):
            globs.append(pattern)
        else:
            exact.add(pattern)
    if match_all:
        return lambda _name: True
    regex_tuple = tuple(regex_matchers)
    glob_tuple = tuple(globs)
    if not regex_tuple and not exact and not glob_tuple:
        return lambda _name: False

    def _matches(name: str) -> bool:
        if name in exact:
            return True
        if allow_prefix and exact:
            parent = name
            while "." in parent:
                parent = parent.rsplit(".", 1)[0]
                if parent in exact:
                    return True
        if regex_tuple and any(match(name) is not None for match in regex_tuple):
            return True
        if glob_tuple and any(fnmatch.fnmatchcase(name, pat) for pat in glob_tuple):
            return True
        return False

    return _matches


def _fused_dense_groups(geometry: QwenGeometry) -> tuple[tuple[str, ...], ...]:
    groups = []
    for i in range(geometry.num_hidden_layers):
        prefix = f"{qwen38.TEXT_PREFIX}.layers.{i}"
        groups.append((f"{prefix}.mlp.shared_expert.gate_proj", f"{prefix}.mlp.shared_expert.up_proj"))
        if i % 4 == 3:
            groups.append((
                f"{prefix}.self_attn.q_proj",
                f"{prefix}.self_attn.k_proj",
                f"{prefix}.self_attn.v_proj",
            ))
        else:
            groups.append((f"{prefix}.linear_attn.in_proj_qkv", f"{prefix}.linear_attn.in_proj_z"))
            groups.append((f"{prefix}.linear_attn.in_proj_b", f"{prefix}.linear_attn.in_proj_a"))
    return tuple(groups)


def _compressed_tensors_group_spec(group: Mapping, *, default_format: str | None) -> dict[str, object]:
    if not isinstance(group, Mapping):
        raise ValueError("compressed-tensors config_groups entries must be mappings")
    if group.get("output_activations") is not None:
        raise ValueError("compressed-tensors output_activations are not supported")
    fmt = group.get("format") or default_format
    if fmt != "nvfp4-pack-quantized":
        raise ValueError(f"unsupported Qwen compressed-tensors group format {fmt!r}")
    weights = group.get("weights")
    if not isinstance(weights, Mapping):
        raise ValueError("compressed-tensors nvfp4-pack-quantized group requires weights metadata")
    num_bits = weights.get("num_bits")
    group_size = weights.get("group_size")
    if (
        type(num_bits) is not int
        or num_bits != 4
        or weights.get("type") != "float"
        or type(group_size) is not int
        or group_size != 16
        or weights.get("dynamic", False) is not False
        or weights.get("symmetric", True) is not True
        or weights.get("strategy") not in _FP4_STRATEGIES
        or weights.get("actorder") not in (None, False)
        or weights.get("scale_dtype") not in _FP8_SCALE_DTYPES
    ):
        raise ValueError(f"unsupported compressed-tensors NVFP4 weight specification: {weights!r}")
    activations = group.get("input_activations")
    if activations is None:
        algo = "W4A16_NVFP4"
    elif isinstance(activations, Mapping):
        act_bits = activations.get("num_bits")
        act_group = activations.get("group_size")
        act_dynamic = activations.get("dynamic", False)
        if (
            type(act_bits) is not int
            or act_bits != 4
            or activations.get("type") != "float"
            or type(act_group) is not int
            or act_group != 16
            or not ((type(act_dynamic) is bool and not act_dynamic) or act_dynamic == "local")
            or activations.get("symmetric", True) is not True
            or activations.get("strategy") not in _FP4_STRATEGIES
            or activations.get("scale_dtype") not in _FP8_SCALE_DTYPES
        ):
            raise ValueError(
                f"unsupported compressed-tensors NVFP4 activation specification: {activations!r}"
            )
        algo = "NVFP4"
    else:
        raise ValueError(f"invalid compressed-tensors input_activations: {activations!r}")
    return {"quant_algo": algo, "group_size": 16, "storage": "compressed_tensors"}


def _unquantizable_linear_names(geometry: QwenGeometry) -> tuple[str, ...]:
    names = [
        "lm_head",
        f"{qwen38.TEXT_PREFIX}.hyper_connection_mixer.input_mix_weight_down",
        f"{qwen38.TEXT_PREFIX}.hyper_connection_mixer.input_mix_weight_up",
        f"{qwen38.TEXT_PREFIX}.layers.1.ple.key_proj",
        f"{qwen38.TEXT_PREFIX}.layers.1.ple.value_proj",
        "mtp.fc_embedding",
        "mtp.fc_hidden",
        "mtp.hyper_connection_mixer.input_mix_weight_down",
        "mtp.hyper_connection_mixer.input_mix_weight_up",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up",
        "mtp.layers.0.attn_hyper_connection.block_inject_weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up",
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight",
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.self_attn.k_proj",
        "mtp.layers.0.self_attn.v_proj",
        "mtp.layers.0.self_attn.o_proj",
        "mtp.layers.0.self_attn.indexer.index_qk_proj",
        "mtp.layers.0.mlp.shared_expert_gate",
        "mtp.layers.0.mlp.shared_expert.gate_proj",
        "mtp.layers.0.mlp.shared_expert.up_proj",
        "mtp.layers.0.mlp.shared_expert.down_proj",
    ]
    for i in range(geometry.num_hidden_layers):
        prefix = f"{qwen38.TEXT_PREFIX}.layers.{i}"
        for region in ("attn_hyper_connection", "mlp_hyper_connection"):
            names.append(f"{prefix}.{region}.input_mix_weight_down")
            names.append(f"{prefix}.{region}.input_mix_weight_up")
            names.append(f"{prefix}.{region}.block_inject_weight")
        names.append(f"{prefix}.mlp.shared_expert_gate")
    return tuple(names)


def _unquantizable_non_linear_names(geometry: QwenGeometry) -> tuple[str, ...]:
    names = [
        f"{qwen38.TEXT_PREFIX}.embed_tokens",
        f"{qwen38.PLE_PREFIX}.ngram_embedding",
        "mtp.layers.0.mlp.gate",
    ]
    for i in range(geometry.num_hidden_layers):
        names.append(f"{qwen38.TEXT_PREFIX}.layers.{i}.mlp.gate")
    return tuple(names)


def qwen38_quantized_layers(
    config: Mapping,
    geometry: QwenGeometry = QWEN38_GEOMETRY,
) -> dict[str, dict]:
    """Resolve ModelOpt or compressed-tensors quantization metadata into Qwen layer entries."""
    if not is_compressed_tensors_quantization(config):
        return quantized_layers(config)
    quant = config["quantization_config"]
    if quant.get("kv_cache_scheme") is not None:
        raise ValueError("compressed-tensors kv_cache_scheme is not supported")
    sparsity = quant.get("sparsity_config")
    if sparsity is not None and (not isinstance(sparsity, Mapping) or bool(sparsity)):
        raise ValueError("compressed-tensors sparsity_config is not supported")
    transforms = quant.get("transform_config")
    if transforms is not None and (not isinstance(transforms, Mapping) or bool(transforms)):
        raise ValueError("compressed-tensors transform_config is not supported")
    status = quant.get("quantization_status")
    if status not in (None, "compressed"):
        raise ValueError(f"compressed-tensors quantization_status must be 'compressed', got {status!r}")
    groups = quant.get("config_groups")
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("compressed-tensors requires a nonempty config_groups mapping")
    raw_ignore = quant.get("ignore", [])
    if not isinstance(raw_ignore, list):
        raise ValueError("compressed-tensors ignore must be a list of patterns")
    ignore_linear = _compile_matcher(raw_ignore, allow_class=True, allow_prefix=True)
    ignore_non_linear = _compile_matcher(raw_ignore, allow_class=False, allow_prefix=True)
    default_format = quant.get("format")
    if default_format is not None and not isinstance(default_format, str):
        raise ValueError(f"invalid compressed-tensors format: {default_format!r}")

    group_specs = []
    for group in groups.values():
        spec = _compressed_tensors_group_spec(group, default_format=default_format)
        targets = group.get("targets")
        if not isinstance(targets, list) or not targets:
            raise ValueError("compressed-tensors group requires a nonempty targets list")
        linear_matcher = _compile_matcher(targets, allow_class=True, allow_prefix=False)
        explicit_matcher = _compile_matcher(targets, allow_class=False, allow_prefix=False)
        group_specs.append((linear_matcher, explicit_matcher, spec))

    def match_module(name: str, *, is_linear: bool) -> dict | None:
        if (ignore_linear if is_linear else ignore_non_linear)(name):
            return None
        matched = None
        for linear_matcher, explicit_matcher, spec in group_specs:
            matcher = linear_matcher if is_linear else explicit_matcher
            if matcher(name):
                if matched is not None and matched != spec:
                    raise ValueError(
                        f"{name}: matches multiple conflicting compressed-tensors quantization groups"
                    )
                matched = spec
        return matched

    for name in _unquantizable_linear_names(geometry):
        if match_module(name, is_linear=True) is not None:
            raise ValueError(f"{name}: Qwen compressed-tensors cannot quantize {name}")
    for name in _unquantizable_non_linear_names(geometry):
        if match_module(name, is_linear=False) is not None:
            raise ValueError(f"{name}: Qwen compressed-tensors cannot quantize {name}")

    expected = qwen38.expected_quantization(geometry)
    ple_key = f"{qwen38.PLE_PREFIX}.ngram_embedding"
    result: dict[str, dict] = {}
    for name in expected:
        if name == ple_key or name == geometry.excluded_quantization_alias:
            continue
        if name.endswith(".experts"):
            group_spec = None
            matched_count = 0
            total_count = geometry.num_experts * 3
            for expert in range(geometry.num_experts):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    spec = match_module(f"{name}.{expert}.{proj}", is_linear=True)
                    if spec is not None:
                        matched_count += 1
                        if group_spec is None:
                            group_spec = spec
                        elif spec != group_spec:
                            raise ValueError(
                                f"{name}: all {geometry.num_experts} experts must share one quantization group"
                            )
            if 0 < matched_count < total_count:
                raise ValueError(
                    f"{name}: partial expert quantization ({matched_count}/{total_count} projections) is not supported"
                )
            if group_spec is not None:
                result[name] = dict(group_spec)
        else:
            spec = match_module(name, is_linear=True)
            if spec is not None:
                result[name] = dict(spec)

    for fused_group in _fused_dense_groups(geometry):
        specs = [result.get(member) for member in fused_group]
        if any(spec != specs[0] for spec in specs[1:]):
            raise ValueError(
                f"{fused_group[0]}: fused dense projections {fused_group} must share one quantization format"
            )

    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else {}
    ple_dtype = text_cfg.get("ple_embedding_dtype")
    if ple_dtype in ("fp8", "float8_e4m3fn"):
        result[ple_key] = {"quant_algo": "FP8"}
    elif ple_dtype in (None, "nvfp4"):
        result[ple_key] = {"quant_algo": "NVFP4", "group_size": 16}
    else:
        raise ValueError(f"text_config.ple_embedding_dtype: unsupported value {ple_dtype!r}")
    return result


def frontend_asset_path(snapshot: Path, name: str) -> Path:
    """Resolve a frontend asset from the snapshot root or its tokenizer-compat subdirectory."""
    direct = snapshot / name
    if direct.exists():
        return direct
    compat = snapshot / "tokenizer-compat" / name
    if compat.exists():
        return compat
    return direct


@dataclass(frozen=True, slots=True)
class CheckpointManifest(IndexedCheckpoint):
    metadata_sha256: Mapping[str, str]
    headers_sha256: str
    generation_config: Mapping
    geometry: QwenGeometry = QWEN38_GEOMETRY
    quantized_layers: Mapping[str, Mapping[str, object]] | None = None
    strict_frontend_hashes: bool | None = None

    def to_dict(self) -> dict:
        geometry = self.geometry
        quantized = (
            self.quantized_layers
            if self.quantized_layers is not None
            else qwen38_quantized_layers(
                _parse_json((self.snapshot / "config.json").read_bytes(), "config.json"),
                geometry,
            )
        )
        sizes = Counter()
        counts = Counter()
        csf_bytes = Counter()
        for tensor in self.tensors.values():
            sizes[tensor.component] += tensor.nbytes
            counts[tensor.component] += 1
            if ".csf32_" in tensor.name or ".nvfp4_csf_" in tensor.name:
                csf_bytes[tensor.name.rsplit(".", 1)[1]] += tensor.nbytes
        gpu_bytes = sum(sizes[key] for key in ("decoder_experts", "decoder_other", "vision"))
        return {
            "model_id": qwen38.MODEL_ID if geometry is QWEN38_GEOMETRY else geometry.name,
            "reference_revision": qwen38.REVISION if (geometry is QWEN38_GEOMETRY and self.strict_frontend_hashes is True) else None,
            "architecture": geometry.architecture,
            "snapshot": str(self.snapshot),
            "validation": {
                "tensor_payloads_read": False,
                "tensor_payloads_verified": False,
                "checks": [
                    "config", "generation_config", "quantization_map", "tensor_names",
                    "shapes", "dtypes", "file_ranges", "index_coverage", "header_fingerprints",
                    "frontend_asset_fingerprints",
                ],
                "unverified": [
                    "tensor_values", "scale_values", "csf_exception_contents",
                    "ple_hash_constants", "inference_correctness",
                ],
            },
            "metadata_sha256": dict(self.metadata_sha256),
            "frontend_assets": {
                name: {"path": str(frontend_asset_path(self.snapshot, name)), "sha256": self.metadata_sha256[name]}
                for name in qwen38.FRONTEND_SHA256
            },
            "headers_sha256": self.headers_sha256,
            "tensor_count": len(self.tensors),
            "shard_count": len(self.shards),
            "payload_bytes": sum(sizes.values()),
            "gpu_stored_bytes": gpu_bytes,
            "ngram_stored_bytes": sizes["ple_tables"],
            "excluded_stored_bytes": sizes["mtp"],
            "components": {
                key: {"tensor_count": counts[key], "stored_bytes": sizes[key]}
                for key in sorted(sizes)
            },
            "geometry": {
                "text": dict(geometry.text_geometry),
                "vision": dict(geometry.vision_geometry),
                "gdn_layers": list(geometry.gdn_layers),
                "sparse_attention_layers": list(geometry.qsa_layers),
            },
            "quantization": {
                "module_counts": dict(Counter(
                    entry["quant_algo"] for entry in quantized.values()
                )),
                "excluded_mtp_aliases": [geometry.excluded_quantization_alias],
                "csf_stored_bytes": dict(csf_bytes),
            },
            "ple": {
                "prefix": qwen38.PLE_PREFIX,
                "table_planes": geometry.ple_table_planes,
                "rows_per_plane": geometry.ple_rows_per_plane,
                "packed_width": geometry.ple_packed_width,
                "scale_width": geometry.ple_scale_width,
                "logical_embedding_width": geometry.ple_embedding_width,
            },
            "generation_config": dict(self.generation_config),
            "shards": [
                {
                    "path": shard.path, "file_size": shard.file_size,
                    "header_size": shard.header_size, "header_sha256": shard.header_sha256,
                    "tensor_count": shard.tensor_count,
                }
                for shard in self.shards
            ],
        }


def serving_context(text: dict, geometry: QwenGeometry = QWEN38_GEOMETRY) -> int:
    """The context a text configuration's rotary parameters serve: native, or YaRN `factor` times native."""
    native = geometry.max_position_embeddings
    rope = text.get("rope_parameters")
    if not isinstance(rope, dict):
        raise CheckpointError("text_config.rope_parameters: missing")
    for field, value in qwen38.ROPE_GEOMETRY.items():
        if rope.get(field) != value:
            raise CheckpointError(f"text_config.rope_parameters.{field}: expected {value!r}, got {rope.get(field)!r}")
    kind = rope.get("rope_type")
    scaling = set(rope) - set(qwen38.ROPE_GEOMETRY) - {"rope_type"}
    if kind == "default":
        if scaling:
            raise CheckpointError(f"text_config.rope_parameters.{min(scaling)}: not a default rope parameter")
        return native
    if kind != "yarn":
        raise CheckpointError(f"text_config.rope_parameters.rope_type: expected 'default' or 'yarn', got {kind!r}")
    if scaling - qwen38.YARN_KEYS:
        raise CheckpointError(
            f"text_config.rope_parameters.{min(scaling - qwen38.YARN_KEYS)}: not a YaRN rope parameter")
    if rope.get("original_max_position_embeddings") != native:
        raise CheckpointError("text_config.rope_parameters.original_max_position_embeddings: expected "
                              f"{native!r}, got {rope.get('original_max_position_embeddings')!r}")
    factor = rope.get("factor")
    context = factor * native if type(factor) in (int, float) and math.isfinite(factor) else 0
    if context != int(context) or context % 64 or not native < context <= qwen38.MAX_SCALED_CONTEXT:
        raise CheckpointError(
            f"text_config.rope_parameters.factor: {factor!r} must extend {native:,} tokens to a 64-aligned"
            f" context of at most {qwen38.MAX_SCALED_CONTEXT:,}")
    return int(context)


def _validate_config_and_quantization(config: dict) -> tuple[QwenGeometry, dict[str, dict]]:
    try:
        geometry = geometry_for_config(config)
    except ValueError as exc:
        raise CheckpointError(str(exc)) from exc
    compressed = is_compressed_tensors_quantization(config)
    allow_flexible_quant = compressed or not geometry.strict_frontend_hashes
    allowed_ple_dtypes = (
        (None, "fp8", "float8_e4m3fn", "nvfp4") if compressed else (None, "fp8", "nvfp4")
    )
    for section, expected in (
        ("text_config", geometry.text_geometry), ("vision_config", geometry.vision_geometry)
    ):
        actual = config.get(section)
        if not isinstance(actual, dict):
            raise CheckpointError(f"missing {section}")
        for field, value in expected.items():
            if (
                section == "text_config"
                and field == "ple_embedding_dtype"
                and allow_flexible_quant
                and actual.get(field) in allowed_ple_dtypes
            ):
                continue
            if actual.get(field) != value:
                raise CheckpointError(
                    f"{section}.{field}: expected {value!r}, got {actual.get(field)!r}"
                )
    serving_context(config["text_config"], geometry)
    expected_layers = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(geometry.num_hidden_layers)]
    if config["text_config"].get("layer_types") != expected_layers:
        raise CheckpointError(
            f"text_config.layer_types: expected {len(geometry.gdn_layers)} GDN and "
            f"{len(geometry.qsa_layers)} interleaved sparse-attention layers"
        )
    try:
        actual = qwen38_quantized_layers(config, geometry)
        expected = qwen38.expected_quantization(geometry)
        ple_key = f"{qwen38.PLE_PREFIX}.ngram_embedding"
        for name, recipe in expected.items():
            if allow_flexible_quant and name not in actual:
                if (name.endswith(".experts") and not name.startswith("mtp.")) or name == ple_key:
                    raise CheckpointError(f"missing required quantization declaration for {name}")
                continue
            if name.endswith(".experts"):
                fmt, mode = expert_format(actual, name)
                if name.startswith("mtp.") and fmt not in ("nvfp4", "mxfp4"):
                    raise CheckpointError("Qwen MTP experts require ordinary NVFP4 or MXFP4 storage")
            elif name == ple_key:
                ple_entry = actual.get(name)
                valid_fp8_ple = allow_flexible_quant and ple_entry == {"quant_algo": "FP8"}
                if ple_entry != recipe and not valid_fp8_ple:
                    raise CheckpointError(
                        f"quantized_layers.{name}: expected {recipe!r}, got {ple_entry!r}"
                    )
                declared_ple_dtype = config.get("text_config", {}).get("ple_embedding_dtype")
                if declared_ple_dtype is not None:
                    expected_algo = _PLE_DTYPE_TO_ALGO.get(declared_ple_dtype)
                    if expected_algo is not None and ple_entry.get("quant_algo") != expected_algo:
                        raise CheckpointError(
                            f"text_config.ple_embedding_dtype={declared_ple_dtype!r} disagrees with "
                            f"quantized_layers.{name}={ple_entry!r}"
                        )
            else:
                storage = linear_format(actual, name)
                if storage not in ("mxfp8", "mxfp4", "nvfp4"):
                    raise CheckpointError(
                        f"{name}: Qwen dense projections do not support {storage} storage"
                    )
        if "lm_head" in actual:
            storage = linear_format(actual, "lm_head")
            if storage != "mxfp8":
                raise CheckpointError(
                    f"lm_head: Qwen vocabulary head only supports BF16 or MXFP8 storage, got {storage}"
                )
    except ValueError as exc:
        raise CheckpointError(str(exc)) from exc
    extra = actual.keys() - expected.keys() - {"lm_head"}
    if extra:
        raise CheckpointError(f"unmapped quantization entry: {min(extra)}")
    return geometry, actual


def _validate_config(config: dict) -> QwenGeometry:
    return _validate_config_and_quantization(config)[0]


def _validate_tensors(
    tensors: Mapping[str, TensorMetadata],
    quantization=None,
    geometry: QwenGeometry = QWEN38_GEOMETRY,
) -> None:
    unmatched = set(tensors)
    max_csf_elements = geometry.moe_intermediate_size * (geometry.hidden_size // 16)
    for name, dtype, shape in qwen38.expected_tensors(quantization, geometry):
        tensor = tensors.get(name)
        if tensor is None:
            raise CheckpointError(f"missing required tensor: {name}")
        dtype_ok = tensor.dtype in dtype if isinstance(dtype, tuple) else tensor.dtype == dtype
        flexible_scalar = shape == (1,) and (
            name.endswith((".weight_global_scale", ".input_global_scale"))
            or (name == f"{qwen38.PLE_PREFIX}.ngram_embedding.weight_scale" and dtype == "BF16")
        )
        shape_ok = (
            tensor.shape in ((), (1,))
            if flexible_scalar
            else (
                len(tensor.shape) == len(shape)
                and all(expected is None or actual == expected
                        for actual, expected in zip(tensor.shape, shape))
            )
        )
        if not dtype_ok or not shape_ok:
            raise CheckpointError(
                f"{name}: expected {dtype} {shape}, got {tensor.dtype} {tensor.shape}"
            )
        if shape == (None,) and tensor.shape[0] > max_csf_elements:
            raise CheckpointError(f"{name}: CSF exception count exceeds the scale element count")
        unmatched.remove(name)
    qsa_kv_scale_pairs = (
        () if geometry.strict_frontend_hashes else tuple(
            (
                f"{qwen38.TEXT_PREFIX}.layers.{layer}.self_attn.k_proj.k_scale",
                f"{qwen38.TEXT_PREFIX}.layers.{layer}.self_attn.v_proj.v_scale",
            )
            for layer in geometry.qsa_layers
        ) + (
            (
                "mtp.layers.0.self_attn.k_proj.k_scale",
                "mtp.layers.0.self_attn.v_proj.v_scale",
            ),
        )
    )
    for k_name, v_name in qsa_kv_scale_pairs:
        has_k, has_v = k_name in unmatched, v_name in unmatched
        if has_k != has_v:
            missing = v_name if has_k else k_name
            raise CheckpointError(f"{missing}: unpaired KV cache scale")
        if has_k:
            for name in (k_name, v_name):
                tensor = tensors[name]
                if tensor.dtype != "F32" or tensor.shape not in ((), (1,)):
                    raise CheckpointError(f"{name}: expected one F32 KV cache scale")
                unmatched.remove(name)
    target_expert_roots = {
        f"{qwen38.TEXT_PREFIX}.layers.{layer}.mlp.experts"
        for layer in range(geometry.num_hidden_layers)
    }
    expert_input_scale_counts: dict[str, int] = {}
    for name in tuple(unmatched):
        if not name.endswith(".input_scale") or quantization is None:
            continue
        stem = name.removesuffix(".input_scale")
        entry = quantization.get(stem)
        expected_algo = "NVFP4"
        expert_root = None
        if entry is None and ".mlp.experts." in stem:
            expert_prefix, tail = stem.split(".mlp.experts.", 1)
            parts = tail.split(".")
            candidate_root = f"{expert_prefix}.mlp.experts"
            if (
                candidate_root in target_expert_roots
                and candidate_root != geometry.excluded_quantization_alias
                and len(parts) == 2
                and parts[0].isascii()
                and parts[0].isdigit()
                and (parts[0] == "0" or not parts[0].startswith("0"))
                and int(parts[0]) < geometry.num_experts
                and parts[1] in ("gate_proj", "up_proj", "down_proj")
            ):
                expert_root = candidate_root
                entry = quantization.get(expert_root)
                expected_algo = "W4A16_NVFP4"
        if (
            not entry
            or entry.get("quant_algo") != expected_algo
            or entry.get("weight_scale_encoding") is not None
            or entry.get("storage") == "compressed_tensors"
        ):
            continue
        tensor = tensors[name]
        if tensor.dtype != "F32" or tensor.shape not in ((), (1,)):
            raise CheckpointError(f"{name}: expected one F32 activation scale")
        if expert_root is not None:
            expert_input_scale_counts[expert_root] = expert_input_scale_counts.get(expert_root, 0) + 1
        unmatched.remove(name)
    expected_expert_scales = 3 * geometry.num_experts
    for expert_root, count in sorted(expert_input_scale_counts.items()):
        if count != expected_expert_scales:
            raise CheckpointError(
                f"{expert_root}: partial expert input_scale set ({count}/{expected_expert_scales})"
            )
    if unmatched:
        raise CheckpointError(f"unmapped tensor: {min(unmatched)}")


def _inspect_frontend_assets(
    snapshot: Path,
    geometry: QwenGeometry = QWEN38_GEOMETRY,
    *,
    strict_frontend_hashes: bool | None = None,
) -> dict[str, str]:
    strict = geometry.strict_frontend_hashes if strict_frontend_hashes is None else strict_frontend_hashes
    fingerprints = {}
    for name, expected in qwen38.FRONTEND_SHA256.items():
        path = snapshot / name if strict else frontend_asset_path(snapshot, name)
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if strict and digest != expected:
            raise CheckpointError(
                f"{name}: SHA256 does not match reference revision {qwen38.REVISION}"
            )
        fingerprints[name] = digest
    return fingerprints


def inspect_qwen38_checkpoint(snapshot: str | Path) -> CheckpointManifest:
    """Validate model geometry and declared storage; tensor payloads are not read.

    The returned shard_paths and index_path can be passed to b12x's weight
    session. Exclude mtp.* while routing the remaining tensors into the recipe.
    File paths remain caller-owned and must not change between inspection and
    loading. The loader must perform its own range and source-lifetime checks.
    """
    snapshot = Path(snapshot).expanduser().absolute()
    metadata: dict[str, str] = {}

    def read_json(name):
        raw = (snapshot / name).read_bytes()
        metadata[name] = hashlib.sha256(raw).hexdigest()
        return _parse_json(raw, name)

    config = read_json("config.json")
    geometry, quantized = _validate_config_and_quantization(config)
    strict_frontend = geometry.strict_frontend_hashes and not is_compressed_tensors_quantization(config)
    metadata.update(_inspect_frontend_assets(snapshot, geometry, strict_frontend_hashes=strict_frontend))
    index = read_json("model.safetensors.index.json")
    generation = read_json("generation_config.json")
    indexed = _inspect_indexed_checkpoint(snapshot, index)
    tensors, shards = indexed.tensors, indexed.shards
    _validate_tensors(tensors, quantized, geometry)
    header_digest = hashlib.sha256()
    for shard in shards:
        header_digest.update(shard.path.encode() + b"\0" + bytes.fromhex(shard.header_sha256))
    return CheckpointManifest(
        snapshot, MappingProxyType(tensors), tuple(shards), MappingProxyType(metadata),
        header_digest.hexdigest(), MappingProxyType(generation), geometry,
        quantized_layers=MappingProxyType(quantized),
        strict_frontend_hashes=strict_frontend,
    )
