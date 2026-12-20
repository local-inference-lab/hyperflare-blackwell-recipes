# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Muse-Glimmer DFlash-2 checkpoint weights (BF16, online MXFP8, and official QAT W4A16_NVFP4)."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import sys

import torch

from hyperflare_recipes.components.dflash2_weights import (
    DraftLayerWeights,
    DraftWeights as _BaseDraftWeights,
    validate_metadata as _validate_bf16_metadata,
)
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    GroupedLinearWeights,
    MLPWeights,
    quantize_bf16_linear_as_mxfp8,
)
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_cat, persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container

from .weights import _SafetensorsWeightSession, _memlock_below_bounce_ring


class _DraftWeightLoader(DirectWeightLoader):
    """DirectWeightLoader with mmap fallback when RLIMIT_MEMLOCK < 16 MiB blocks io_uring."""

    def __enter__(self):
        if not _memlock_below_bounce_ring():
            return super().__enter__()
        if self._stack is not None:
            raise RuntimeError("weight loader context is already open")
        device = torch.device(self.device)
        if device.type != "cuda":
            raise ValueError(f"{type(self).__name__} requires a CUDA device")
        self.device = torch.device(
            "cuda", torch.cuda.current_device() if device.index is None else device.index
        )
        stack = ExitStack()
        try:
            if self.progress is not None:
                self._load_stats = stack.enter_context(self._loading_display())
            selected = self._selected_names()
            shards = {self.manifest.tensors[name].shard for name in selected}
            self._session = stack.enter_context(_SafetensorsWeightSession())
            if self._display is not None:
                self._display.source(len(shards))
            paths = [self.manifest.snapshot / shard for shard in sorted(shards)]
            self._sources = dict(
                self._session.weights(paths, skip=lambda name: name not in selected)
            )
            if self._sources.keys() != selected:
                raise ValueError("direct loader tensor coverage differs from the inspected checkpoint")
            if self._display is not None:
                self._display.phase("execute")
            self._stack = stack
            return self
        except BaseException:
            stack.__exit__(*sys.exc_info())
            self._session = None
            self._display = self._load_stats = None
            self._sources.clear()
            raise


def _nvfp4_linear_shapes(config) -> dict[str, tuple[int, int]]:
    c = config.text
    h, i = int(c["hidden_size"]), int(c["intermediate_size"])
    q = int(c["num_attention_heads"]) * int(c["head_dim"])
    kv = int(c["num_key_value_heads"]) * int(c["head_dim"])
    shapes: dict[str, tuple[int, int]] = {"fc": (h, h * len(config.target_layers))}
    for layer in range(config.layers):
        p = f"layers.{layer}."
        shapes[p + "self_attn.q_proj"] = (q, h)
        shapes[p + "self_attn.k_proj"] = (kv, h)
        shapes[p + "self_attn.v_proj"] = (kv, h)
        shapes[p + "self_attn.o_proj"] = (h, q)
        shapes[p + "mlp.gate_proj"] = (i, h)
        shapes[p + "mlp.up_proj"] = (i, h)
        shapes[p + "mlp.down_proj"] = (h, i)
    return shapes


def validate_metadata(manifest, config) -> None:
    """Validate DFlash-2 BF16 or ModelOpt QAT W4A16_NVFP4 checkpoint tensor metadata."""
    if not getattr(config, "is_nvfp4", False):
        _validate_bf16_metadata(manifest, config)
        return
    c = config.text
    h = int(c["hidden_size"])
    head = int(c["head_dim"])
    d = c["dflash_config"]
    expected: dict[str, tuple[tuple[int, ...], str]] = {
        "hidden_norm.weight": ((h,), "BF16"),
        "norm.weight": ((h,), "BF16"),
        "candidate_selector.hidden_projection.weight": ((d["selector_rank"], h), "BF16"),
        "candidate_selector.predecessor_codebook": ((c["vocab_size"], d["selector_rank"]), "BF16"),
        "candidate_selector.successor_codebook": ((c["vocab_size"], d["selector_rank"]), "BF16"),
    }
    for prefix, (out_dim, in_dim) in _nvfp4_linear_shapes(config).items():
        if in_dim % 16 != 0:
            raise ValueError(f"{prefix}: W4A16_NVFP4 requires 16-aligned in_features, got {in_dim}")
        expected[f"{prefix}.weight"] = ((out_dim, in_dim // 2), "U8")
        expected[f"{prefix}.weight_scale"] = ((out_dim, in_dim // 16), "F8_E4M3")
        expected[f"{prefix}.weight_scale_2"] = ((), "F32")
    for layer in range(config.layers):
        p = f"layers.{layer}."
        for name, shape in (
            ("self_attn.q_norm.weight", (head,)),
            ("self_attn.k_norm.weight", (head,)),
            ("input_layernorm.weight", (h,)),
            ("post_attention_layernorm.weight", (h,)),
        ):
            expected[p + name] = (shape, "BF16")
        for conv_name in ("attention_conv", "mlp_conv"):
            expected[p + conv_name + ".base_kernel"] = ((2, d["conv_kernel_size"], h), "BF16")
            expected[p + conv_name + ".kernel_projection.weight"] = (
                (2 * d["conv_kernel_size"] * (h // d["conv_group_size"]), h),
                "BF16",
            )
    if set(manifest.tensors) != set(expected):
        missing = sorted(set(expected) - set(manifest.tensors))
        extra = sorted(set(manifest.tensors) - set(expected))
        raise ValueError(
            f"DFlash-2 W4A16_NVFP4 tensor names disagree with architecture "
            f"(missing={missing[:4]}, extra={extra[:4]})"
        )
    for name, (shape, dtype) in expected.items():
        tensor = manifest.tensors[name]
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(
                f"{name}: DFlash-2 W4A16_NVFP4 requires {dtype} storage with shape {shape}, "
                f"got {tensor.dtype} {tensor.shape}"
            )


def _load_nvfp4_group(
    loader: _DraftWeightLoader,
    prefixes: tuple[str, ...],
    *,
    row_ranges: tuple[tuple[int, int] | None, ...],
    columns: tuple[int, int] | None = None,
    allow_scale_2_rescale: bool = False,
):
    from b12x.gemm.blockscaled import pack_weight
    from b12x.quantization import swizzle_block_scale

    # Read and validate shared FP32 weight_scale_2 across fused projections.
    scales_2 = []
    for prefix in prefixes:
        s2_src = loader._sources[f"{prefix}.weight_scale_2"]
        s2_cpu = s2_src.read() if hasattr(s2_src, "read") else s2_src
        val = float(s2_cpu.reshape(()).item())
        if not torch.isfinite(torch.tensor(val)) or val <= 0.0:
            raise ValueError(f"{prefix}.weight_scale_2 must be a positive finite scalar")
        scales_2.append(val)
    shared_s2 = max(scales_2)
    if not allow_scale_2_rescale and any(abs(v - scales_2[0]) > 1e-12 for v in scales_2[1:]):
        raise ValueError(f"fused NVFP4 projections {prefixes} require matching weight_scale_2, got {scales_2}")

    parts = []
    for prefix, rows, s2 in zip(prefixes, row_ranges, scales_2, strict=True):
        w_src = loader._sources[f"{prefix}.weight"]
        s_src = loader._sources[f"{prefix}.weight_scale"]
        n, packed_k = int(w_src.shape[0]), int(w_src.shape[1])
        k = packed_k * 2
        r0, r1 = (0, n) if rows is None else rows
        c0, c1 = (0, k) if columns is None else columns
        parts.append((w_src[r0:r1, c0 // 2 : c1 // 2], s_src[r0:r1, c0 // 16 : c1 // 16], s2 / shared_s2))

    logical_k = int(parts[0][0].shape[1]) * 2
    stored_k = (logical_k + 127) // 128 * 128
    total_rows = sum(int(p[0].shape[0]) for p in parts)
    values = persistent_zeros((total_rows, stored_k // 2), dtype=torch.uint8, device=loader.device)
    scales = torch.zeros((total_rows, stored_k // 16), dtype=torch.float8_e4m3fn, device=loader.device)
    offset = 0
    for w_slice, s_slice, ratio in parts:
        end = offset + int(w_slice.shape[0])
        loader._copy(values[offset:end, : logical_k // 2], w_slice)
        loader._copy(scales[offset:end, : logical_k // 16], s_slice)
        offset = end
    gain = persistent_empty((), dtype=torch.float32, device=loader.device)
    gain.fill_(shared_s2)
    loader._session.flush()
    if allow_scale_2_rescale:
        offset = 0
        for w_slice, _, ratio in parts:
            end = offset + int(w_slice.shape[0])
            if abs(ratio - 1.0) > 1e-12:
                block = scales[offset:end, : logical_k // 16]
                block.copy_((block.float() * ratio).to(torch.float8_e4m3fn))
            offset = end
    weight = pack_weight(
        values,
        swizzle_block_scale(scales, allocate=persistent_empty),
        recipe="nvfp4",
        global_scale=gain,
        global_scale_kind="multiplier",
        activation_global_scale=None,
        allocate=persistent_empty,
    )
    return replace(weight, in_features=logical_k)


@weight_container(("projection", "hidden_norm", "context_kv", "norm", "layers", "selector"))
class DraftWeights(_BaseDraftWeights):
    """DFlash-2 draft weights supporting BF16, online MXFP8, and ModelOpt QAT W4A16_NVFP4."""

    @classmethod
    def load(cls, snapshot, config, device, shard, *, progress=None, online_mxfp8=False):
        config.validate_shard(shard)
        manifest = inspect_indexed_checkpoint(snapshot)
        validate_metadata(manifest, config)
        c, a = config.text, config.attention
        q_range = shard.partition(a.heads * a.key_dim, alignment=a.key_dim)
        first, last = shard.replicated_partition(a.kv_heads)
        kv_range = first * a.key_dim, last * a.key_dim
        intermediate = shard.partition(c["intermediate_size"], alignment=128)
        hidden_range = shard.partition(c["hidden_size"], alignment=64)

        if getattr(config, "is_nvfp4", False):
            layers = []
            context_prefixes: list[str] = []
            context_ranges: list[tuple[int, int]] = []
            with _DraftWeightLoader(
                manifest, device, progress=progress, progress_label="Load NVFP4 draft weights"
            ) as loader:
                projection = _load_nvfp4_group(loader, ("fc",), row_ranges=(hidden_range,))
                hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
                for i in range(config.layers):
                    p = f"layers.{i}"
                    qkv = _load_nvfp4_group(
                        loader,
                        (f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"),
                        row_ranges=(q_range, kv_range, kv_range),
                    )
                    context_prefixes.extend((f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"))
                    context_ranges.extend((kv_range, kv_range))
                    output = _load_nvfp4_group(
                        loader,
                        (f"{p}.self_attn.o_proj",),
                        row_ranges=(None,),
                        columns=q_range,
                    )
                    qn, kn, inn, post = loader.load_tensors(
                        tuple(
                            p + n + ".weight"
                            for n in (
                                ".self_attn.q_norm",
                                ".self_attn.k_norm",
                                ".input_layernorm",
                                ".post_attention_layernorm",
                            )
                        )
                    )
                    mlp = MLPWeights(
                        _load_nvfp4_group(
                            loader,
                            (f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"),
                            row_ranges=(intermediate, intermediate),
                        ),
                        _load_nvfp4_group(
                            loader,
                            (f"{p}.mlp.down_proj",),
                            row_ranges=(None,),
                            columns=intermediate,
                        ),
                    )

                    def conv(name):
                        base, proj = loader.load_tensors(
                            (p + "." + name + ".base_kernel", p + "." + name + ".kernel_projection.weight")
                        )
                        return dict(base=base, projection=proj)

                    layers.append(
                        DraftLayerWeights(
                            qkv, output, qn, kn, inn, post, mlp, conv("attention_conv"), conv("mlp_conv")
                        )
                    )
                context = _load_nvfp4_group(
                    loader,
                    tuple(context_prefixes),
                    row_ranges=tuple(context_ranges),
                    allow_scale_2_rescale=True,
                )
                values = loader.load_tensors(
                    (
                        "candidate_selector.hidden_projection.weight",
                        "candidate_selector.predecessor_codebook",
                        "candidate_selector.successor_codebook",
                    )
                )
            return cls(
                projection,
                hidden_norm,
                context,
                norm,
                tuple(layers),
                dict(zip(("projection", "predecessor", "successor"), values, strict=True)),
            )

        layers, context_parts = [], []

        def pack(weight):
            return quantize_bf16_linear_as_mxfp8(weight) if online_mxfp8 else weight

        with _DraftWeightLoader(
            manifest, device, progress=progress, progress_label="Load draft weights"
        ) as loader:

            def matrix(prefix, rows=None, columns=None, *, temporary=None):
                return loader.load_tensor(
                    prefix + ".weight",
                    extent=(slice(*(rows or (None, None))), slice(*(columns or (None, None)))),
                    temporary=online_mxfp8 if temporary is None else temporary,
                )

            projection = pack(matrix("fc", rows=hidden_range))
            hidden_norm, norm = loader.load_tensors(("hidden_norm.weight", "norm.weight"))
            for i in range(config.layers):
                p = f"layers.{i}"
                concatenate = torch.cat if online_mxfp8 else persistent_cat
                qkv = concatenate(
                    [
                        matrix(p + ".self_attn." + n + "_proj", rows=r, temporary=True)
                        for n, r in zip(("q", "k", "v"), (q_range, kv_range, kv_range), strict=True)
                    ]
                )
                context_kv = qkv[q_range[1] - q_range[0] :]
                context_parts.append(context_kv.clone() if online_mxfp8 else context_kv)
                del context_kv
                qkv = pack(qkv)
                output = pack(matrix(p + ".self_attn.o_proj", columns=q_range))
                qn, kn, inn, post = loader.load_tensors(
                    tuple(
                        p + n + ".weight"
                        for n in (
                            ".self_attn.q_norm",
                            ".self_attn.k_norm",
                            ".input_layernorm",
                            ".post_attention_layernorm",
                        )
                    )
                )
                mlp = MLPWeights(
                    pack(
                        concatenate(
                            [
                                matrix(p + ".mlp." + n + "_proj", rows=intermediate, temporary=True)
                                for n in ("gate", "up")
                            ]
                        )
                    ),
                    pack(matrix(p + ".mlp.down_proj", columns=intermediate)),
                )

                def conv(name):
                    base, proj = loader.load_tensors(
                        (p + "." + name + ".base_kernel", p + "." + name + ".kernel_projection.weight")
                    )
                    return dict(base=base, projection=proj)

                layers.append(
                    DraftLayerWeights(
                        qkv, output, qn, kn, inn, post, mlp, conv("attention_conv"), conv("mlp_conv")
                    )
                )
            values = loader.load_tensors(
                (
                    "candidate_selector.hidden_projection.weight",
                    "candidate_selector.predecessor_codebook",
                    "candidate_selector.successor_codebook",
                )
            )
        context = pack((torch.cat if online_mxfp8 else persistent_cat)(context_parts))
        return cls(
            projection,
            hidden_norm,
            context,
            norm,
            tuple(layers),
            dict(zip(("projection", "predecessor", "successor"), values, strict=True)),
        )


__all__ = ["DraftLayerWeights", "DraftWeights", "validate_metadata"]
