# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lossless source planes for MXFP4 MegaMoE preparation."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Mxfp4Planes:
    """Packed gate/up and down weights with row-major native UE8M0 scales.

    These are preparation intermediates. MegaMoE's weight transform consumes
    gate rows followed by up rows; its final interleaving is a separate step.
    No activation quantization or expert execution occurs here.
    """

    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor


@dataclass(frozen=True)
class MegaMoeWeights:
    """MegaMoE's eight-row gate/up interleave and packed UTCCP scale layout."""

    gate_up: tuple[torch.Tensor, torch.Tensor]
    down: tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class SharedFp8Planes:
    """FP8 shared-expert matrices with equivalent native scales for each row."""

    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor


def _pack_scales(value, rows, columns, count):
    import deep_gemm

    fp32 = (value.to(torch.int32) << 23).view(torch.float32)
    return deep_gemm.transform_sf_into_required_layout(fp32, rows, columns, (1, 32), count)


def tile_mxfp4_weights(tensor: torch.Tensor) -> torch.Tensor:
    """Reorder packed ``[E, N, K//2]`` MXFP4 weights into contiguous 8 KiB (128x128) TMA tiles."""
    if tensor.ndim != 3:
        raise ValueError("tiled MXFP4 weights require a 3D [experts, rows, packed_cols] tensor")
    count, rows, half_cols = tensor.shape
    if rows % 128 or half_cols % 64:
        raise ValueError("tiled MXFP4 weights require 128-aligned rows and columns")
    return (
        tensor.view(count, rows // 128, 128, half_cols // 64, 64)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(count, rows, half_cols)
    )


def pack_mxfp4_planes(planes, *, temporary=False, gated=True, tiled_weights=False):
    """Apply DeepGEMM's reference MXFP4 transform without requantizing weights.

    Matches vLLM's SM100 MegaMoE preparation: reinterpret native exponent bytes
    as FP32 powers of two, pack the native scale layout, and for gated SwiGLU
    interleave gate and up rows. Call only during preparation. By default,
    returned planes use persistent storage for capture and export.
    ``temporary=True`` leaves them in disposable storage for copying into final
    tier rows.
    """
    import deep_gemm
    from ignition.preparation.persistent import persistent_copy

    count, l1_rows, packed_hidden = planes.w13.shape
    hidden = packed_hidden * 2
    if gated:
        if l1_rows % 2:
            raise ValueError("MegaMoE packing requires matched contiguous MXFP4 planes and 128-aligned widths")
        intermediate = l1_rows // 2
    else:
        intermediate = l1_rows
    expected = ((count, l1_rows, hidden // 32), (count, hidden, intermediate // 2),
                (count, hidden, intermediate // 32))
    if (intermediate % 128 or hidden % 128
            or any(t.shape != shape for t, shape in zip((planes.s13, planes.w2, planes.s2), expected))
            or any(t.dtype != torch.uint8 or t.device != planes.w13.device or not t.is_contiguous()
                   for t in (planes.w13, planes.s13, planes.w2, planes.s2))):
        raise ValueError("MegaMoE packing requires matched contiguous MXFP4 planes and 128-aligned widths")

    transform_kwargs = {} if gated else {"activation": "relu2"}
    gate_up, down = deep_gemm.transform_weights_for_mega_moe(
        (planes.w13.view(torch.int8), _pack_scales(planes.s13, l1_rows, hidden, count)),
        (planes.w2.view(torch.int8), _pack_scales(planes.s2, hidden, intermediate, count)),
        **transform_kwargs,
    )
    if tiled_weights:
        gate_up = (tile_mxfp4_weights(gate_up[0]), gate_up[1])
        down = (tile_mxfp4_weights(down[0]), down[1])
    if temporary:
        return MegaMoeWeights(gate_up, down)
    return MegaMoeWeights(tuple(persistent_copy(t) for t in gate_up),
                          tuple(persistent_copy(t) for t in down))


def load_mxfp4_planes(loader, prefixes, *, hidden_size, intermediate_size,
                     intermediate_range=None, projection_names=("w1", "w3", "w2"),
                     scale_name="scale"):
    """Expand checkpoint CSF once into exact native scale bytes for preparation.

    ``projection_names`` is gate, up, down. Packed FP4 bytes are only sliced
    and copied. Native and CSF source groups produce the same row-major planes.
    Temporary GPU storage is owned by the result and the caller must retain it
    until the consuming weight transform has completed.
    """
    from b12x._lib.quant._csf_prepare import expand_source_scales
    from hyperflare_recipes.components.weights import _aligned_range

    loader._require_open()
    prefixes = tuple(prefixes)
    if (not prefixes or len(set(prefixes)) != len(prefixes)
            or hidden_size <= 0 or hidden_size % 128):
        raise ValueError("MegaMoE source planes require unique experts and 128-aligned hidden width")
    if len(projection_names) != 3 or len(set(projection_names)) != 3:
        raise ValueError("MegaMoE source projections must name distinct gate, up, and down weights")
    first, last = _aligned_range(intermediate_range, intermediate_size, 32)
    local, count = last - first, len(prefixes)
    gate, up, down = projection_names
    names = [f"{p}.{projection}.{scale_name}" for p in prefixes for projection in projection_names]
    encodings = []
    for name in names:
        native = name in loader._sources
        choices = []
        for suffixes in (("mxfp4_csf_fixed", "mxfp4_csf_exceptions"),
                         ("csf32_bases", "csf32_codes", "csf32_page_bases", "csf32_offsets", "csf32_exceptions")):
            present = [f"{name}.{suffix}" in loader._sources for suffix in suffixes]
            if any(present):
                if not all(present):
                    raise ValueError(f"incomplete MXFP4 scale encoding: {name}")
                choices.append(suffixes[0])
        if len(choices) + int(native) != 1:
            raise ValueError(f"MXFP4 source needs exactly one scale representation: {name}")
        encodings.append(choices[0] if choices else "native")
    if len(set(encodings)) != 1:
        raise ValueError("MegaMoE source planes require one scale encoding per expert group")

    def empty(shape):
        return torch.empty(shape, dtype=torch.uint8, device=loader.device)

    planes = Mxfp4Planes(empty((count, 2 * local, hidden_size // 2)),
                         empty((count, 2 * local, hidden_size // 32)),
                         empty((count, hidden_size, local // 2)),
                         empty((count, hidden_size, local // 32)))
    for index, prefix in enumerate(prefixes):
        for projection, target, scale_target, rows, columns in (
            (gate, planes.w13[index, :local], planes.s13[index, :local], intermediate_size, hidden_size),
            (up, planes.w13[index, local:], planes.s13[index, local:], intermediate_size, hidden_size),
            (down, planes.w2[index], planes.s2[index], hidden_size, intermediate_size),
        ):
            name = f"{prefix}.{projection}"
            source = loader._sources[f"{name}.weight"]
            if source.dtype not in (torch.uint8, torch.int8) or source.shape != (rows, columns // 2):
                raise ValueError(f"invalid packed MXFP4 source geometry: {name}")
            source = source.view(torch.uint8)
            loader._copy(target, source[:, first // 2:last // 2] if projection == down else source[first:last])
            if encodings[0] == "native":
                scales = loader._sources[f"{name}.{scale_name}"]
                if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu) or scales.shape != (rows, columns // 32):
                    raise ValueError(f"invalid native MXFP4 scale geometry: {name}")
                scales = scales.view(torch.uint8)
                loader._copy(scale_target, scales[:, first // 32:last // 32]
                             if projection == down else scales[first:last])
    sources = ()
    if encodings[0] != "native":
        sources = (
            loader._queue_csf_sources(
                [f"{p}.{projection}.{scale_name}" for p in prefixes for projection in (gate, up)],
                rows=intermediate_size, columns=hidden_size // 32, quantization="mxfp4",
                temporary=True, join=2, row_range=(first, last)),
            loader._queue_csf_sources(
                [f"{p}.{down}.{scale_name}" for p in prefixes], rows=hidden_size,
                columns=intermediate_size // 32, quantization="mxfp4", temporary=True,
                column_range=(first // 32, last // 32)),
        )
    loader._session.flush()
    for source, target in zip(sources, (planes.s13, planes.s2)):
        expand_source_scales(source, target, swizzled=False)
    return planes


def load_shared_fp8_planes(loader, prefix, *, hidden_size, intermediate_size,
                           block_size, projection_names=("w1", "w3", "w2"), scale_name="scale"):
    """Retain shared FP8 weights and broadcast block scales to native 1x32 groups.

    Broadcasting the checkpoint's scale bytes preserves their numerical values;
    no shared weight is converted to FP4 to enable the fused kernel.
    """
    loader._require_open()
    block_m, block_k = block_size
    if (block_m <= 0 or block_k <= 0 or block_k % 32 or hidden_size <= 0
            or intermediate_size <= 0 or hidden_size % 128 or intermediate_size % 128
            or len(projection_names) != 3 or len(set(projection_names)) != 3):
        raise ValueError("shared MegaMoE weights require 128-aligned widths and native block-FP8 scales")
    specs, names = [], []
    for index, projection in enumerate(projection_names):
        rows, columns = (hidden_size, intermediate_size) if index == 2 else (intermediate_size, hidden_size)
        name = prefix + "." + projection
        weight_name = name + ".weight"
        scale_key = name + "." + scale_name
        weight_src = loader._sources[weight_name]
        scale_src = loader._sources[scale_key]
        if (weight_src.dtype != torch.float8_e4m3fn or weight_src.shape != (rows, columns)
                or scale_src.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                or scale_src.shape != ((rows + block_m - 1) // block_m, (columns + block_k - 1) // block_k)):
            raise ValueError(f"shared FP8 checkpoint geometry or scale format mismatch: {name}")
        specs.append((rows, columns))
        names.extend((weight_name, scale_key))
    loaded = loader.load_tensors(tuple(names), temporary=True)
    weights = loaded[0::2]
    scales = [
        scale.view(torch.uint8).repeat_interleave(block_m, dim=0)[:rows]
        .repeat_interleave(block_k // 32, dim=1)[:, :columns // 32].contiguous()
        for scale, (rows, columns) in zip(loaded[1::2], specs, strict=True)
    ]
    return SharedFp8Planes(torch.cat(weights[:2]), torch.cat(scales[:2]), weights[2], scales[2])


def pack_shared_fp8_planes(planes, *, gated=True):
    """Pack shared FP8 matrices for the same MegaMoE launch as routed MXFP4 experts."""
    import deep_gemm
    from ignition.preparation.persistent import persistent_copy

    rows, hidden = planes.w13.shape
    if gated and rows % 2:
        raise ValueError("gated shared MegaMoE packing requires even gate/up row count")
    intermediate = rows // 2 if gated else rows
    if (intermediate % 128 or hidden % 128
            or planes.w2.shape != (hidden, intermediate)
            or planes.s13.shape != (rows, hidden // 32) or planes.s2.shape != (hidden, intermediate // 32)
            or any(t.dtype != torch.float8_e4m3fn for t in (planes.w13, planes.w2))
            or any(t.dtype != torch.uint8 for t in (planes.s13, planes.s2))
            or any(t.device != planes.w13.device or not t.is_contiguous()
                   for t in (planes.w13, planes.s13, planes.w2, planes.s2))):
        raise ValueError("shared MegaMoE packing requires matched FP8 matrices and native 1x32 scale bytes")
    gate_up, down = deep_gemm.transform_weights_for_mega_moe(
        (planes.w13, _pack_scales(planes.s13[None], rows, hidden, 1).squeeze(0)),
        (planes.w2, _pack_scales(planes.s2[None], hidden, intermediate, 1).squeeze(0)),
        activation="swiglu" if gated else "relu2",
    )
    return MegaMoeWeights(tuple(persistent_copy(t) for t in gate_up),
                          tuple(persistent_copy(t) for t in down))


def mxfp4_weight_layouts(count, hidden, intermediate, *, gated=True):
    """Physical value/scale layouts for transformed routed weights in either tier."""
    if (any(type(v) is not int or v <= 0 for v in (count, hidden, intermediate))
            or hidden % 128 or intermediate % 128):
        raise ValueError("MegaMoE weight storage requires positive rows and 128-aligned widths")
    l1_rows = 2 * intermediate if gated else intermediate
    result = []
    for rows, columns in ((l1_rows, hidden), (hidden, intermediate)):
        result.append(((count, rows, columns // 2), torch.int8,
                       (rows * (columns // 2), columns // 2, 1)))
        result.append(((count, rows, columns // 128), torch.int32,
                       (rows * (columns // 128), 1, rows)))
    return tuple(result)


def allocate_mxfp4_weights(count, hidden, intermediate, *, device, gated=True):
    """Allocate only the physical HBM expert rows, ready for bounded loading."""
    from ignition.preparation.persistent import persistent_empty
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    values = tuple(persistent_empty(shape, dtype, device, stride=stride)
                   for shape, dtype, stride in mxfp4_weight_layouts(count, hidden, intermediate, gated=gated))
    for value in values:
        record_numeric_tensor(value)
    return MegaMoeWeights(values[:2], values[2:])


def load_mxfp4_weights_into(loader, prefixes, destination, *, hidden_size, intermediate_size,
                            batch_experts=8, intermediate_range=None,
                            projection_names=("w1", "w3", "w2"), scale_name="scale",
                            tiled_weights=False):
    """Load and transform bounded batches directly into final physical tier rows.

    Destination tensors may be HBM tensors or registered CPU host views. Scale
    layout and native bytes are preserved. The caller owns placement order;
    this function neither chooses experts nor changes routing mappings.
    """
    from hyperflare_recipes.components.weights import _aligned_range

    loader._require_open()
    prefixes = tuple(prefixes)
    if (not prefixes or len(set(prefixes)) != len(prefixes)
            or type(batch_experts) is not int or batch_experts <= 0):
        raise ValueError("MegaMoE bounded loading requires unique expert prefixes and a positive batch size")
    first, last = _aligned_range(intermediate_range, intermediate_size, 32)
    targets = (*destination.gate_up, *destination.down)
    layouts = mxfp4_weight_layouts(len(prefixes), hidden_size, last - first)
    for target, (shape, dtype, stride) in zip(targets, layouts, strict=True):
        if target.shape != shape or target.dtype != dtype or target.stride() != stride:
            raise ValueError("MegaMoE bounded loading requires destination geometry and packed scale layout to match")
        if target.device.type != "cpu" and target.device != loader.device:
            raise ValueError("MegaMoE destinations must be host views or use the loader's CUDA device")
    if len({t.device for t in targets}) != 1:
        raise ValueError("MegaMoE physical weight planes must occupy one tier")
    for start in range(0, len(prefixes), batch_experts):
        stop = min(start + batch_experts, len(prefixes))
        planes = load_mxfp4_planes(loader, prefixes[start:stop], hidden_size=hidden_size,
            intermediate_size=intermediate_size, intermediate_range=(first, last),
            projection_names=projection_names, scale_name=scale_name)
        packed = pack_mxfp4_planes(planes, temporary=True, tiled_weights=tiled_weights)
        for target, source in zip(targets, (*packed.gate_up, *packed.down), strict=True):
            target[start:stop].copy_(source)
        # Release this batch before allocating the next source/transform planes.
        del source, packed, planes
    return destination


@dataclass(frozen=True)
class MegaMoeCsfScales:
    """Compact per-layer 1-bit MXFP4-CSF scale packets permanently resident in HBM for inline 1D-TMA MegaMoE decode."""

    l1_packets: torch.Tensor
    l1_overflow: torch.Tensor
    l2_packets: torch.Tensor
    l2_overflow: torch.Tensor


def build_csf_descriptor(csf: MegaMoeCsfScales, *, device) -> torch.Tensor:
    """Build the 64-byte CsfLayerDescriptor struct holding device pointers (not marked numeric so export relocates it)."""
    from ignition.preparation.persistent import persistent_copy

    ptrs = torch.tensor(
        [
            int(csf.l1_packets.data_ptr()),
            int(csf.l1_overflow.data_ptr()),
            int(csf.l2_packets.data_ptr()),
            int(csf.l2_overflow.data_ptr()),
            0, 0, 0, 0,
        ],
        dtype=torch.int64,
        device=device,
    )
    return persistent_copy(ptrs)


def _detect_mxfp4_scale_encoding(loader, prefixes, *, projection_names=("w1", "w3", "w2"), scale_name="scale") -> str | None:
    """Identify the uniform MXFP4 scale representation across all prefixes ('legacy_csf', 'csf_32x2_v1', 'native', or None)."""
    loader._require_open()
    prefixes = tuple(prefixes)
    if not prefixes:
        return None
    csf32_suffixes = ("csf32_bases", "csf32_codes", "csf32_page_bases", "csf32_offsets", "csf32_exceptions")
    legacy_suffixes = ("mxfp4_csf_fixed", "mxfp4_csf_exceptions")
    detected = None
    for prefix in prefixes:
        for projection in projection_names:
            base = f"{prefix}.{projection}.{scale_name}"
            has_legacy = all(f"{base}.{s}" in loader._sources for s in legacy_suffixes)
            has_csf32 = all(f"{base}.{s}" in loader._sources for s in csf32_suffixes)
            has_native = base in loader._sources
            matches = [
                kind for kind, present in (("legacy_csf", has_legacy), ("csf_32x2_v1", has_csf32), ("native", has_native))
                if present
            ]
            if len(matches) != 1:
                return None
            if detected is None:
                detected = matches[0]
            elif detected != matches[0]:
                return None
    return detected


def has_mxfp4_csf_scales(loader, prefixes, *, projection_names=("w1", "w3", "w2"), scale_name="scale") -> bool:
    """Return True iff every expert projection in ``prefixes`` has a uniform inline-CSF-packable MXFP4 scale source."""
    return _detect_mxfp4_scale_encoding(
        loader, prefixes, projection_names=projection_names, scale_name=scale_name,
    ) is not None


def mxfp4_weight_layouts_csf(count, hidden, intermediate, *, gated=True):
    """Physical value-only layouts for inline-CSF routed weights (scale planes are 0-element placeholders)."""
    if (any(type(v) is not int or v <= 0 for v in (count, hidden, intermediate))
            or hidden % 128 or intermediate % 128):
        raise ValueError("MegaMoE weight storage requires positive rows and 128-aligned widths")
    l1_rows = 2 * intermediate if gated else intermediate
    return (
        ((count, l1_rows, hidden // 2), torch.int8, (l1_rows * (hidden // 2), hidden // 2, 1)),
        ((0,), torch.int32, (1,)),
        ((count, hidden, intermediate // 2), torch.int8, (hidden * (intermediate // 2), intermediate // 2, 1)),
        ((0,), torch.int32, (1,)),
    )


def allocate_mxfp4_l1_weights(count, hidden, intermediate, *, device, gated=True, w2_placeholder=None):
    """Allocate HBM L1-only payload and MN-major native UTCCP scale rows with minimal L2 placeholders."""
    from ignition.preparation.persistent import persistent_empty, persistent_zeros
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    layouts = mxfp4_weight_layouts(count, hidden, intermediate, gated=gated)
    w13 = persistent_empty(layouts[0][0], layouts[0][1], device, stride=layouts[0][2])
    s13 = persistent_empty(layouts[1][0], layouts[1][1], device, stride=layouts[1][2])
    # Minimal 1-row L2 placeholder satisfies TMA descriptor validation without allocating full L2 HBM.
    if w2_placeholder is not None:
        if w2_placeholder.shape != (1, hidden, intermediate // 2) or w2_placeholder.dtype != torch.int8:
            raise ValueError(f"invalid w2_placeholder shape/dtype: {tuple(w2_placeholder.shape)} {w2_placeholder.dtype}")
        w2 = w2_placeholder
    else:
        w2 = persistent_zeros((1, hidden, intermediate // 2), torch.int8, device)
    s2 = persistent_zeros((0,), torch.int32, device)
    for value in (w13, s13, w2):
        record_numeric_tensor(value)
    return MegaMoeWeights((w13, s13), (w2, s2))


def pack_mxfp4_l1_scales_utccp(scales_u8: torch.Tensor) -> torch.Tensor:
    """Pack native UE8M0 L1 scales [E, N, K//32] uint8 into MN-major UTCCP [E, N, K//128] int32."""
    from deep_gemm.mega import _transpose_sf_for_utccp

    if scales_u8.ndim != 3 or scales_u8.dtype != torch.uint8 or scales_u8.shape[2] % 4 != 0:
        raise ValueError(f"pack_mxfp4_l1_scales_utccp expects [E, N, K//32] uint8, got {tuple(scales_u8.shape)} {scales_u8.dtype}")
    count, rows, groups = scales_u8.shape
    packed = scales_u8.contiguous().view(count, rows, groups // 4, 4)
    words = (
        packed[..., 0].to(torch.int32)
        | (packed[..., 1].to(torch.int32) << 8)
        | (packed[..., 2].to(torch.int32) << 16)
        | (packed[..., 3].to(torch.int32) << 24)
    )
    transposed = _transpose_sf_for_utccp(words)
    return transposed.transpose(1, 2).contiguous().transpose(1, 2)


def allocate_mxfp4_l1_weights_csf(count, hidden, intermediate, *, device, gated=True, w2_placeholder=None):
    """Allocate HBM L1-only payload rows with empty scale/L2 placeholders for split-tier sparse MoE."""
    from ignition.preparation.persistent import persistent_empty, persistent_zeros
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    layouts = mxfp4_weight_layouts_csf(count, hidden, intermediate, gated=gated)
    w13 = persistent_empty(layouts[0][0], layouts[0][1], device, stride=layouts[0][2])
    s13 = persistent_zeros((0,), torch.int32, device)
    # Minimal 1-row L2 placeholder satisfies TMA descriptor validation without allocating full L2 HBM.
    if w2_placeholder is not None:
        if w2_placeholder.shape != (1, hidden, intermediate // 2) or w2_placeholder.dtype != torch.int8:
            raise ValueError(f"invalid w2_placeholder shape/dtype: {tuple(w2_placeholder.shape)} {w2_placeholder.dtype}")
        w2 = w2_placeholder
    else:
        w2 = persistent_zeros((1, hidden, intermediate // 2), torch.int8, device)
    s2 = persistent_zeros((0,), torch.int32, device)
    for value in (w13, w2):
        record_numeric_tensor(value)
    return MegaMoeWeights((w13, s13), (w2, s2))


def allocate_mxfp4_weights_csf(count, hidden, intermediate, *, device, gated=True):
    """Allocate HBM payload-only expert rows with empty scale placeholders for inline 1-bit CSF."""
    from ignition.preparation.persistent import persistent_empty, persistent_zeros
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    layouts = mxfp4_weight_layouts_csf(count, hidden, intermediate, gated=gated)
    w13 = persistent_empty(layouts[0][0], layouts[0][1], device, stride=layouts[0][2])
    s13 = persistent_zeros((0,), torch.int32, device)
    w2 = persistent_empty(layouts[2][0], layouts[2][1], device, stride=layouts[2][2])
    s2 = persistent_zeros((0,), torch.int32, device)
    for value in (w13, w2):
        record_numeric_tensor(value)
    return MegaMoeWeights((w13, s13), (w2, s2))


def load_mxfp4_weights_only_into(loader, prefixes, destination, *, hidden_size, intermediate_size,
                                 batch_experts=16, projection_names=("w1", "w3", "w2"),
                                 tiled_weights=False):
    """Load and 8-row-interleave packed MXFP4 weight payloads directly without expanding scales."""
    loader._require_open()
    prefixes = tuple(prefixes)
    if (not prefixes or len(set(prefixes)) != len(prefixes) or hidden_size % 128 or intermediate_size % 128
            or type(batch_experts) is not int or batch_experts <= 0):
        raise ValueError("MegaMoE payload-only loading requires unique prefixes and 128-aligned widths")
    w13_dst, s13_dst = destination.gate_up
    w2_dst, s2_dst = destination.down
    if s13_dst.numel() != 0 or s2_dst.numel() != 0:
        raise ValueError("MegaMoE payload-only loading expects empty scale placeholders")
    count = len(prefixes)
    if (w13_dst.shape != (count, 2 * intermediate_size, hidden_size // 2) or w13_dst.dtype != torch.int8
            or not w13_dst.is_contiguous()
            or w2_dst.shape != (count, hidden_size, intermediate_size // 2) or w2_dst.dtype != torch.int8
            or not w2_dst.is_contiguous()):
        raise ValueError("MegaMoE payload-only destination geometry mismatch")
    gate, up, down = projection_names
    half_groups = intermediate_size // 8
    for start in range(0, count, batch_experts):
        stop = min(start + batch_experts, count)
        chunk = stop - start
        w1_buf = torch.empty((chunk, intermediate_size, hidden_size // 2), dtype=torch.uint8, device=loader.device)
        w3_buf = torch.empty((chunk, intermediate_size, hidden_size // 2), dtype=torch.uint8, device=loader.device)
        w2_buf = torch.empty((chunk, hidden_size, intermediate_size // 2), dtype=torch.uint8, device=loader.device)
        for local_i, prefix in enumerate(prefixes[start:stop]):
            for proj, buf, expected_shape in (
                (gate, w1_buf[local_i], (intermediate_size, hidden_size // 2)),
                (up, w3_buf[local_i], (intermediate_size, hidden_size // 2)),
                (down, w2_buf[local_i], (hidden_size, intermediate_size // 2)),
            ):
                src = loader._sources[f"{prefix}.{proj}.weight"]
                if src.dtype not in (torch.uint8, torch.int8) or src.shape != expected_shape:
                    raise ValueError(f"invalid packed MXFP4 source geometry: {prefix}.{proj}")
                loader._copy(buf, src.view(torch.uint8))
        loader._session.flush()
        # 8-row gate/up interleave matching deep_gemm.transform_weights_for_mega_moe
        interleaved = torch.stack(
            (w1_buf.view(chunk, half_groups, 8, hidden_size // 2),
             w3_buf.view(chunk, half_groups, 8, hidden_size // 2)),
            dim=2,
        ).reshape(chunk, 2 * intermediate_size, hidden_size // 2).view(torch.int8)
        down_vals = w2_buf.view(torch.int8)
        if tiled_weights:
            interleaved = tile_mxfp4_weights(interleaved)
            down_vals = tile_mxfp4_weights(down_vals)
        w13_dst[start:stop].copy_(interleaved)
        w2_dst[start:stop].copy_(down_vals)
        del interleaved, down_vals, w1_buf, w3_buf, w2_buf
    return destination


def _build_mxfp4_csf_packets(bases_u8, sel_u8, ntile_chunks, kb_chunks, rec_chunks,
                             *, experts: int, shape_n: int, shape_k: int):
    """Assemble 16B-aligned per-N-tile 1-bit CSF packets and overflow exception arrays."""
    import numpy as np

    n_tiles = shape_n // 128
    k_tiles = shape_k // 128
    if k_tiles > 64:
        raise ValueError(f"Inline 1-bit CSF requires K/128 <= 64, got {k_tiles}")
    total_ntiles = experts * n_tiles
    hdr_off = 128 + k_tiles * 64
    inline_cap = 64
    pkt_bytes = hdr_off + 16 + inline_cap * 4  # 16B header + 64 * 4B inline exceptions (always 16B-aligned)
    pkts = np.zeros((total_ntiles, pkt_bytes), dtype=np.uint8)

    # 1. Bases: [total_ntiles, 32] uint32 packing rows lane+{0,32,64,96}
    pkts[:, :128] = (
        bases_u8.reshape(total_ntiles, 4, 32).transpose(0, 2, 1).reshape(total_ntiles, 128)
    )

    # 2. Bits: [total_ntiles, k_tiles, 32] uint16 (lane l gets 4 nibbles for rows l+{0,32,64,96})
    lo = sel_u8 & np.uint8(0x0F)
    hi = (sel_u8 >> np.uint8(4)) & np.uint8(0x0F)
    nibs = np.stack((lo, hi), axis=-1).reshape(total_ntiles, 4, 32, -1)[:, :, :, :k_tiles].astype(np.uint16)
    bits16 = (
        nibs[:, 0]
        | (nibs[:, 1] << np.uint16(4))
        | (nibs[:, 2] << np.uint16(8))
        | (nibs[:, 3] << np.uint16(12))
    )  # [total_ntiles, 32, k_tiles] uint16
    bits_u8 = np.ascontiguousarray(bits16.transpose(0, 2, 1)).view(np.uint8).reshape(total_ntiles, k_tiles * 64)
    pkts[:, 128:hdr_off] = bits_u8

    # 3. Exceptions: sorted by (ntile, k_block); first 64 inline per N-tile, remainder 16B-aligned in overflow.
    if not rec_chunks:
        return pkts, np.zeros(4, dtype=np.uint32)

    all_nt = np.concatenate(ntile_chunks).astype(np.int64)
    all_kb = np.concatenate(kb_chunks).astype(np.int64)
    all_rec = np.concatenate(rec_chunks).astype(np.uint32)
    sort_key = all_nt * k_tiles + all_kb
    order = np.argsort(sort_key, kind="stable")
    all_nt = all_nt[order]
    all_kb = all_kb[order]
    all_rec = all_rec[order]

    nt_counts = np.bincount(all_nt, minlength=total_ntiles)
    nt_starts = np.empty(total_ntiles + 1, dtype=np.int64)
    nt_starts[0] = 0
    np.cumsum(nt_counts, out=nt_starts[1:])

    # Build 64-bit exc_mask per N-tile cleanly via bincount over (ntile * k_tiles + kb).
    tile_kb_counts = np.bincount(sort_key[order], minlength=total_ntiles * k_tiles)
    nz = (tile_kb_counts.reshape(total_ntiles, k_tiles) > 0).astype(np.uint64)
    exc_mask = (nz << np.arange(k_tiles, dtype=np.uint64)).sum(axis=-1, dtype=np.uint64)

    ovf_chunks = []
    ovf_cursor = 0
    ovf_offs = np.zeros(total_ntiles, dtype=np.uint32)
    inline_view = pkts[:, hdr_off + 16:pkt_bytes].view(np.uint32)  # [total_ntiles, 64]
    nonzero_ntiles = np.flatnonzero(nt_counts)
    for nt in nonzero_ntiles:
        s = int(nt_starts[nt])
        c = int(nt_counts[nt])
        n_in = min(c, inline_cap)
        inline_view[nt, :n_in] = all_rec[s:s + n_in]
        if c > inline_cap:
            ovf_offs[nt] = ovf_cursor
            rem = all_rec[s + inline_cap:s + c]
            pad = (-rem.size) & 3  # pad to multiple of 4 uint32s = 16 bytes
            if pad:
                rem = np.pad(rem, (0, pad), mode="constant")
            ovf_chunks.append(rem)
            ovf_cursor += int(rem.size)

    hdr_view = pkts[:, hdr_off:hdr_off + 16].view(np.uint32)  # [total_ntiles, 4]
    hdr_view[:, 0] = (exc_mask & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    hdr_view[:, 1] = (exc_mask >> np.uint64(32)).astype(np.uint32)
    hdr_view[:, 2] = nt_counts.astype(np.uint32)
    hdr_view[:, 3] = ovf_offs

    overflow = np.ascontiguousarray(np.concatenate(ovf_chunks), dtype=np.uint32) if ovf_chunks else np.zeros(4, dtype=np.uint32)
    return pkts, overflow


def _pack_mxfp4_csf_components_numpy(
    w1_bases_list, w1_sel_list, w1_exc_pos_list, w1_exc_val_list,
    w3_bases_list, w3_sel_list, w3_exc_pos_list, w3_exc_val_list,
    w2_bases_list, w2_sel_list, w2_exc_pos_list, w2_exc_val_list,
    *, hidden_size: int, intermediate_size: int,
):
    """Pack per-expert 1-bit bases, bit-packed selectors, and sparse exceptions into MegaMoE CSF packets."""
    import numpy as np

    experts = len(w1_bases_list)
    if experts == 0 or hidden_size % 128 or intermediate_size % 128:
        raise ValueError("CSF layer packing requires nonempty experts and 128-aligned dimensions")

    l1_n = 2 * intermediate_size
    l1_k = hidden_size
    l1_cols = l1_k // 32
    l1_bit_bytes = (l1_cols + 7) // 8
    l1_n_tiles = l1_n // 128
    half_groups = intermediate_size // 8
    l1_bases_u8 = np.empty((experts, l1_n), dtype=np.uint8)
    l1_sel_u8 = np.empty((experts, l1_n, l1_bit_bytes), dtype=np.uint8)
    l1_nt_chunks, l1_kb_chunks, l1_rec_chunks = [], [], []

    for e in range(experts):
        b1 = np.asarray(w1_bases_list[e], dtype=np.uint8).reshape(half_groups, 8)
        b3 = np.asarray(w3_bases_list[e], dtype=np.uint8).reshape(half_groups, 8)
        l1_bases_u8[e] = np.concatenate([b1, b3], axis=1).reshape(l1_n)
        s1 = np.asarray(w1_sel_list[e], dtype=np.uint8).reshape(half_groups, 8, l1_bit_bytes)
        s3 = np.asarray(w3_sel_list[e], dtype=np.uint8).reshape(half_groups, 8, l1_bit_bytes)
        l1_sel_u8[e] = np.concatenate([s1, s3], axis=1).reshape(l1_n, l1_bit_bytes)

        for is_up, pos_arr, val_arr in ((0, w1_exc_pos_list[e], w1_exc_val_list[e]),
                                        (1, w3_exc_pos_list[e], w3_exc_val_list[e])):
            pos = np.asarray(pos_arr, dtype=np.int64).reshape(-1)
            if pos.size == 0:
                continue
            val = np.asarray(val_arr, dtype=np.uint32).reshape(-1) & np.uint32(0xFF)
            src_row = pos // l1_cols
            col = pos % l1_cols
            dst_row = (src_row // 8) * 16 + is_up * 8 + (src_row % 8)
            ntile = e * l1_n_tiles + (dst_row // 128)
            kb = col // 4
            local = ((dst_row & 31) << 4) | (((dst_row & 127) >> 5) << 2) | (col & 3)
            rec = (kb.astype(np.uint32) << np.uint32(24)) | (val << np.uint32(16)) | local.astype(np.uint32)
            l1_nt_chunks.append(ntile)
            l1_kb_chunks.append(kb)
            l1_rec_chunks.append(rec)

    l1_packets, l1_overflow = _build_mxfp4_csf_packets(
        l1_bases_u8, l1_sel_u8, l1_nt_chunks, l1_kb_chunks, l1_rec_chunks,
        experts=experts, shape_n=l1_n, shape_k=l1_k,
    )

    l2_n = hidden_size
    l2_k = intermediate_size
    l2_cols = l2_k // 32
    l2_bit_bytes = (l2_cols + 7) // 8
    l2_n_tiles = l2_n // 128
    l2_bases_u8 = np.empty((experts, l2_n), dtype=np.uint8)
    l2_sel_u8 = np.empty((experts, l2_n, l2_bit_bytes), dtype=np.uint8)
    l2_nt_chunks, l2_kb_chunks, l2_rec_chunks = [], [], []

    for e in range(experts):
        l2_bases_u8[e] = np.asarray(w2_bases_list[e], dtype=np.uint8).reshape(l2_n)
        l2_sel_u8[e] = np.asarray(w2_sel_list[e], dtype=np.uint8).reshape(l2_n, l2_bit_bytes)
        pos = np.asarray(w2_exc_pos_list[e], dtype=np.int64).reshape(-1)
        if pos.size == 0:
            continue
        val = np.asarray(w2_exc_val_list[e], dtype=np.uint32).reshape(-1) & np.uint32(0xFF)
        row = pos // l2_cols
        col = pos % l2_cols
        ntile = e * l2_n_tiles + (row // 128)
        kb = col // 4
        local = ((row & 31) << 4) | (((row & 127) >> 5) << 2) | (col & 3)
        rec = (kb.astype(np.uint32) << np.uint32(24)) | (val << np.uint32(16)) | local.astype(np.uint32)
        l2_nt_chunks.append(ntile)
        l2_kb_chunks.append(kb)
        l2_rec_chunks.append(rec)

    l2_packets, l2_overflow = _build_mxfp4_csf_packets(
        l2_bases_u8, l2_sel_u8, l2_nt_chunks, l2_kb_chunks, l2_rec_chunks,
        experts=experts, shape_n=l2_n, shape_k=l2_k,
    )
    return l1_packets, l1_overflow, l2_packets, l2_overflow


def _pack_1bit_csf_native_matrix_numpy(scales_u8):
    """Compress raw [E, N, K // 32] uint8 UE8M0 scales into 16B-aligned per-N-tile 1-bit CSF packets + overflow."""
    import numpy as np

    arr = np.ascontiguousarray(scales_u8, dtype=np.uint8)
    if arr.ndim != 3:
        raise ValueError(f"native CSF scale packing expects 3D [E, N, K//32] uint8 tensor, got shape {arr.shape}")
    experts, shape_n, k32 = arr.shape
    if experts <= 0 or shape_n % 128 != 0 or k32 % 4 != 0:
        raise ValueError(f"native CSF scale packing requires 128-aligned N and K, got shape {arr.shape}")
    k_tiles = k32 // 4
    if k_tiles > 64:
        raise ValueError(f"Inline 1-bit CSF requires K/128 <= 64, got {k_tiles}")
    n_tiles = shape_n // 128
    total_ntiles = experts * n_tiles

    hdr_off = 128 + k_tiles * 64
    inline_cap = 64
    pkt_bytes = hdr_off + 16 + inline_cap * 4
    pkts = np.zeros((total_ntiles, pkt_bytes), dtype=np.uint8)
    idx_dtype = np.int32 if shape_n * 256 < (1 << 31) else np.int64
    row_indices = np.arange(shape_n, dtype=idx_dtype)[:, None]

    nt_chunks = []
    kb_chunks = []
    rec_chunks = []

    for e in range(experts):
        sub = arr[e]  # [N, K//32] uint8
        min_v = int(sub.min())
        max_v = int(sub.max())
        if min_v == max_v:
            best_base = np.full((shape_n,), min_v, dtype=np.uint8)
        else:
            # Single-pass per-row histogram over [min_v, max_v]. For span >= 2,
            # cov(max_v - 1) = hist[max_v - 1] + hist[max_v] >= hist[max_v] = cov(max_v),
            # so smallest-b tie-breaking never selects max_v; argmax over adjacent pairs
            # in [min_v, max_v - 1] is bit-identical to scanning b in range(min_v, max_v + 1).
            span = max_v - min_v + 1
            flat = (row_indices * span + (sub.astype(idx_dtype) - min_v)).ravel()
            hist = np.bincount(flat, minlength=shape_n * span).reshape(shape_n, span)
            pair_cov = hist[:, :-1] + hist[:, 1:]
            best_base = (min_v + np.argmax(pair_cov, axis=-1)).astype(np.uint8)

        base_col = best_base[:, None]
        is_base = sub == base_col
        is_plus1 = (base_col < np.uint8(255)) & (sub == (base_col + np.uint8(1)))
        is_exc = ~(is_base | is_plus1)

        nt_start = e * n_tiles
        nt_stop = nt_start + n_tiles
        pkts[nt_start:nt_stop, :128] = (
            best_base.reshape(n_tiles, 4, 32).transpose(0, 2, 1).reshape(n_tiles, 128)
        )
        sel_kb = is_plus1.view(np.uint8).reshape(n_tiles, 4, 32, k_tiles, 4)
        nibs = (
            sel_kb[..., 0]
            | (sel_kb[..., 1] << np.uint8(1))
            | (sel_kb[..., 2] << np.uint8(2))
            | (sel_kb[..., 3] << np.uint8(3))
        )
        lo_bytes = nibs[:, 0] | (nibs[:, 1] << np.uint8(4))
        hi_bytes = nibs[:, 2] | (nibs[:, 3] << np.uint8(4))
        bits_view = pkts[nt_start:nt_stop, 128:hdr_off].reshape(n_tiles, k_tiles, 32, 2)
        bits_view[..., 0] = lo_bytes.transpose(0, 2, 1)
        bits_view[..., 1] = hi_bytes.transpose(0, 2, 1)

        flat_exc = np.flatnonzero(is_exc)
        if flat_exc.size > 0:
            exc_row = flat_exc // k32
            exc_col = flat_exc % k32
            ntile = nt_start + (exc_row // 128)
            kb = exc_col // 4
            local = ((exc_row & 31) << 4) | (((exc_row & 127) >> 5) << 2) | (exc_col & 3)
            vals = sub.ravel()[flat_exc].astype(np.uint32)
            rec = (kb.astype(np.uint32) << np.uint32(24)) | (vals << np.uint32(16)) | local.astype(np.uint32)
            nt_chunks.append(ntile)
            kb_chunks.append(kb)
            rec_chunks.append(rec)

    if not rec_chunks:
        return pkts, np.zeros(4, dtype=np.uint32)

    all_nt = np.concatenate(nt_chunks).astype(np.int64)
    all_kb = np.concatenate(kb_chunks).astype(np.int64)
    all_rec = np.concatenate(rec_chunks).astype(np.uint32)
    sort_key = all_nt * k_tiles + all_kb
    order = np.argsort(sort_key, kind="stable")
    all_nt = all_nt[order]
    all_rec = all_rec[order]
    sort_key = sort_key[order]

    nt_counts = np.bincount(all_nt, minlength=total_ntiles)
    nt_starts = np.empty(total_ntiles + 1, dtype=np.int64)
    nt_starts[0] = 0
    np.cumsum(nt_counts, out=nt_starts[1:])

    tile_kb_counts = np.bincount(sort_key, minlength=total_ntiles * k_tiles)
    nz = (tile_kb_counts.reshape(total_ntiles, k_tiles) > 0).astype(np.uint64)
    exc_mask = (nz << np.arange(k_tiles, dtype=np.uint64)).sum(axis=-1, dtype=np.uint64)

    ovf_chunks = []
    ovf_cursor = 0
    ovf_offs = np.zeros(total_ntiles, dtype=np.uint32)
    inline_view = pkts[:, hdr_off + 16:pkt_bytes].view(np.uint32)
    for nt in np.flatnonzero(nt_counts):
        s = int(nt_starts[nt])
        c = int(nt_counts[nt])
        n_in = min(c, inline_cap)
        inline_view[nt, :n_in] = all_rec[s:s + n_in]
        if c > inline_cap:
            ovf_offs[nt] = ovf_cursor
            rem = all_rec[s + inline_cap:s + c]
            pad = (-rem.size) & 3
            if pad:
                rem = np.pad(rem, (0, pad), mode="constant")
            ovf_chunks.append(rem)
            ovf_cursor += int(rem.size)

    hdr_view = pkts[:, hdr_off:hdr_off + 16].view(np.uint32)
    hdr_view[:, 0] = (exc_mask & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    hdr_view[:, 1] = (exc_mask >> np.uint64(32)).astype(np.uint32)
    hdr_view[:, 2] = nt_counts.astype(np.uint32)
    hdr_view[:, 3] = ovf_offs

    overflow = (
        np.ascontiguousarray(np.concatenate(ovf_chunks), dtype=np.uint32)
        if ovf_chunks
        else np.zeros(4, dtype=np.uint32)
    )
    return pkts, overflow


def pack_mxfp4_csf_native_numpy(l1_scales_u8, l2_scales_u8, *, hidden_size: int, intermediate_size: int,
                                gated: bool = False):
    """Pack native row-major [E, L1_N, H//32] and [E, H, I//32] UE8M0 scales into 1-bit MegaMoE CSF packets."""
    import numpy as np

    l1_arr = np.asarray(l1_scales_u8, dtype=np.uint8)
    l2_arr = np.asarray(l2_scales_u8, dtype=np.uint8)
    expected_l1_n = 2 * intermediate_size if gated else intermediate_size
    if (hidden_size % 128 != 0 or intermediate_size % 128 != 0
            or l1_arr.ndim != 3 or l2_arr.ndim != 3
            or l1_arr.shape[0] != l2_arr.shape[0] or l1_arr.shape[0] <= 0
            or l1_arr.shape[1:] != (expected_l1_n, hidden_size // 32)
            or l2_arr.shape[1:] != (hidden_size, intermediate_size // 32)):
        raise ValueError("native CSF layer packing requires matched [E, L1_N, H//32] and [E, H, I//32] uint8 arrays")
    l1_packets, l1_overflow = _pack_1bit_csf_native_matrix_numpy(l1_arr)
    l2_packets, l2_overflow = _pack_1bit_csf_native_matrix_numpy(l2_arr)
    return l1_packets, l1_overflow, l2_packets, l2_overflow


def build_mxfp4_csf_from_native(l1_scales_u8, l2_scales_u8, *, hidden_size: int, intermediate_size: int,
                                device, gated: bool = False, l1_only: bool = False):
    """Compress native UE8M0 scale arrays into persistent HBM 1-bit CSF packets plus a 64B descriptor."""
    import numpy as np
    from ignition.preparation.persistent import persistent_copy, persistent_zeros
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    if l1_only:
        l1_arr = np.asarray(l1_scales_u8, dtype=np.uint8)
        expected_l1_n = 2 * intermediate_size if gated else intermediate_size
        if (hidden_size % 128 != 0 or intermediate_size % 128 != 0
                or l1_arr.ndim != 3 or l1_arr.shape[0] <= 0
                or l1_arr.shape[1:] != (expected_l1_n, hidden_size // 32)):
            raise ValueError("native L1 CSF packing requires [E, L1_N, H//32] uint8 array")
        l1_pkt, l1_ovf = _pack_1bit_csf_native_matrix_numpy(l1_arr)
        csf = MegaMoeCsfScales(
            l1_packets=persistent_copy(torch.from_numpy(l1_pkt).to(device)),
            l1_overflow=persistent_copy(torch.from_numpy(l1_ovf.view(np.int32)).to(device).view(torch.uint32)),
            l2_packets=persistent_zeros((16,), dtype=torch.uint8, device=device),
            l2_overflow=persistent_zeros((4,), dtype=torch.uint32, device=device),
        )
    else:
        l1_pkt, l1_ovf, l2_pkt, l2_ovf = pack_mxfp4_csf_native_numpy(
            l1_scales_u8, l2_scales_u8,
            hidden_size=hidden_size, intermediate_size=intermediate_size, gated=gated,
        )
        csf = MegaMoeCsfScales(
            l1_packets=persistent_copy(torch.from_numpy(l1_pkt).to(device)),
            l1_overflow=persistent_copy(torch.from_numpy(l1_ovf.view(np.int32)).to(device).view(torch.uint32)),
            l2_packets=persistent_copy(torch.from_numpy(l2_pkt).to(device)),
            l2_overflow=persistent_copy(torch.from_numpy(l2_ovf.view(np.int32)).to(device).view(torch.uint32)),
        )
    for t in (csf.l1_packets, csf.l1_overflow, csf.l2_packets, csf.l2_overflow):
        record_numeric_tensor(t)
    desc = build_csf_descriptor(csf, device=device)
    return csf, desc

def encode_native_mxfp4_scales_to_csf_components_numpy(scales_u8):
    """Losslessly compress one ``[rows, cols]`` uint8 UE8M0 matrix into optimal 1-bit base + bits + exceptions."""
    import numpy as np

    arr = np.asarray(scales_u8, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError("native MXFP4 scale compression requires a nonempty 2D uint8 matrix")
    rows, cols = arr.shape
    hist = np.zeros((rows, 256), dtype=np.int32)
    np.add.at(hist, (np.arange(rows)[:, None], arr), 1)
    bases = np.argmax(hist[:, :-1] + hist[:, 1:], axis=1).astype(np.uint8)
    b16 = bases[:, None].astype(np.uint16)
    a16 = arr.astype(np.uint16)
    sel_bits = (a16 == (b16 + 1)).astype(np.uint8)
    exc_mask = (a16 != b16) & (sel_bits == 0)
    exc_pos = np.flatnonzero(exc_mask.reshape(-1)).astype(np.int64)
    exc_val = arr.reshape(-1)[exc_pos]
    sel_packed = np.packbits(sel_bits, axis=1, bitorder="little")
    return bases, sel_packed, exc_pos, exc_val


def pack_mxfp4_csf_layer_from_native_numpy(w1_scales_list, w3_scales_list, w2_scales_list,
                                           *, hidden_size: int, intermediate_size: int):
    """Compress native ``[rows, cols]`` uint8 UE8M0 scale matrices into MegaMoE 1-bit inline CSF packets."""
    experts = len(w1_scales_list)
    if experts == 0 or len(w3_scales_list) != experts or len(w2_scales_list) != experts:
        raise ValueError("native CSF packing requires matched nonempty expert scale lists")
    lists = ([], [], [], [], [], [], [], [], [], [], [], [])
    for w1, w3, w2 in zip(w1_scales_list, w3_scales_list, w2_scales_list, strict=True):
        for offset, mat in ((0, w1), (4, w3), (8, w2)):
            b, s, p, v = encode_native_mxfp4_scales_to_csf_components_numpy(mat)
            lists[offset].append(b)
            lists[offset + 1].append(s)
            lists[offset + 2].append(p)
            lists[offset + 3].append(v)
    return _pack_mxfp4_csf_components_numpy(
        *lists, hidden_size=hidden_size, intermediate_size=intermediate_size,
    )


def pack_mxfp4_csf_layer_from_csf32_numpy(w1_planes, w3_planes, w2_planes,
                                          *, hidden_size: int, intermediate_size: int):
    """Repack validated ``csf_32x2_v1`` MXFP4 ``CsfBlockPlane`` objects directly into MegaMoE inline CSF packets."""
    import numpy as np
    from b12x.loader._csf_blocks import logical_csf_components

    experts = len(w1_planes)
    if experts == 0 or len(w3_planes) != experts or len(w2_planes) != experts:
        raise ValueError("csf32 packing requires matched nonempty expert plane lists")
    lists = ([], [], [], [], [], [], [], [], [], [], [], [])
    for p1, p3, p2 in zip(w1_planes, w3_planes, w2_planes, strict=True):
        for offset, plane in ((0, p1), (4, p3), (8, p2)):
            plane.validate()
            b, sel_bits, pos, val = logical_csf_components(plane)
            lists[offset].append(b)
            lists[offset + 1].append(np.packbits(sel_bits, axis=1, bitorder="little"))
            lists[offset + 2].append(pos)
            lists[offset + 3].append(val)
    return _pack_mxfp4_csf_components_numpy(
        *lists, hidden_size=hidden_size, intermediate_size=intermediate_size,
    )


def pack_mxfp4_csf_layer_numpy(w1_fixed_list, w1_exc_list, w3_fixed_list, w3_exc_list,
                               w2_fixed_list, w2_exc_list, *, hidden_size: int, intermediate_size: int):
    """Build 16B-aligned per-N-tile 1-bit CSF packets + overflow arrays for 1D-TMA inline decode on CPU."""
    import numpy as np

    experts = len(w1_fixed_list)
    if (experts == 0 or hidden_size % 128 or intermediate_size % 128
            or any(len(lst) != experts for lst in (w1_exc_list, w3_fixed_list, w3_exc_list, w2_fixed_list, w2_exc_list))):
        raise ValueError("CSF layer packing requires matched expert lists and 128-aligned dimensions")

    l1_cols = hidden_size // 32
    l1_bit_bytes = (l1_cols + 7) // 8
    l1_slab_w = 16 + 16 * l1_bit_bytes
    l1_slabs = intermediate_size // 16

    l2_cols = intermediate_size // 32
    l2_bit_bytes = (l2_cols + 7) // 8
    l2_slab_w = 16 + 16 * l2_bit_bytes
    l2_slabs = hidden_size // 16

    lists = ([], [], [], [], [], [], [], [], [], [], [], [])
    for e in range(experts):
        for offset, fixed_arr, exc_arr, slabs, slab_w, rows, bit_bytes in (
            (0, w1_fixed_list[e], w1_exc_list[e], l1_slabs, l1_slab_w, intermediate_size, l1_bit_bytes),
            (4, w3_fixed_list[e], w3_exc_list[e], l1_slabs, l1_slab_w, intermediate_size, l1_bit_bytes),
            (8, w2_fixed_list[e], w2_exc_list[e], l2_slabs, l2_slab_w, hidden_size, l2_bit_bytes),
        ):
            f = np.asarray(fixed_arr, dtype=np.uint8).reshape(slabs, slab_w)
            words = np.asarray(exc_arr, dtype=np.uint32).reshape(-1)
            lists[offset].append(f[:, :16].reshape(rows))
            lists[offset + 1].append(f[:, 16:].reshape(rows, bit_bytes))
            lists[offset + 2].append((words & np.uint32(0xFFFFFF)).astype(np.int64))
            lists[offset + 3].append(((words >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8))

    return _pack_mxfp4_csf_components_numpy(
        *lists, hidden_size=hidden_size, intermediate_size=intermediate_size,
    )


def load_mxfp4_csf_scales(loader, prefixes, *, hidden_size: int, intermediate_size: int, device,
                          projection_names=("w1", "w3", "w2"), scale_name="scale"):
    """Load one layer's 1-bit MXFP4-CSF scale packets directly into persistent HBM storage without 8-bit expansion.

    Supports legacy 1-bit ``mxfp4_csf``, ``csf_32x2_v1``, and native UE8M0 scale checkpoints losslessly.
    """
    from contextlib import ExitStack
    import numpy as np
    from safetensors import safe_open
    from ignition.preparation.persistent import persistent_copy
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    loader._require_open()
    prefixes = tuple(prefixes)
    encoding = _detect_mxfp4_scale_encoding(
        loader, prefixes, projection_names=projection_names, scale_name=scale_name,
    )
    if encoding is None:
        raise ValueError("inline MXFP4 CSF requires a complete uniform scale encoding across every expert")
    gate, up, down = projection_names
    root = loader.manifest.metadata_path
    tensors_meta = loader.manifest.tensors
    with ExitStack() as stack:
        opened = {}

        def read_cpu(key: str):
            shard = tensors_meta[key].shard
            handle = opened.get(shard)
            if handle is None:
                handle = stack.enter_context(safe_open(root / shard, framework="pt", device="cpu"))
                opened[shard] = handle
            return handle.get_tensor(key)

        if encoding == "legacy_csf":
            w1_f, w1_e, w3_f, w3_e, w2_f, w2_e = [], [], [], [], [], []
            for p in prefixes:
                w1_f.append(read_cpu(f"{p}.{gate}.{scale_name}.mxfp4_csf_fixed").view(torch.uint8).numpy())
                w1_e.append(read_cpu(f"{p}.{gate}.{scale_name}.mxfp4_csf_exceptions").view(torch.int32).numpy().view(np.uint32))
                w3_f.append(read_cpu(f"{p}.{up}.{scale_name}.mxfp4_csf_fixed").view(torch.uint8).numpy())
                w3_e.append(read_cpu(f"{p}.{up}.{scale_name}.mxfp4_csf_exceptions").view(torch.int32).numpy().view(np.uint32))
                w2_f.append(read_cpu(f"{p}.{down}.{scale_name}.mxfp4_csf_fixed").view(torch.uint8).numpy())
                w2_e.append(read_cpu(f"{p}.{down}.{scale_name}.mxfp4_csf_exceptions").view(torch.int32).numpy().view(np.uint32))
            l1_pkt, l1_ovf, l2_pkt, l2_ovf = pack_mxfp4_csf_layer_numpy(
                w1_f, w1_e, w3_f, w3_e, w2_f, w2_e,
                hidden_size=hidden_size, intermediate_size=intermediate_size,
            )
        elif encoding == "csf_32x2_v1":
            from b12x.loader._csf_blocks import CsfBlockPlane

            def read_plane(base: str, rows: int, cols: int) -> CsfBlockPlane:
                return CsfBlockPlane(
                    rows=rows,
                    columns=cols,
                    quantization="mxfp4",
                    bases=read_cpu(f"{base}.csf32_bases").view(torch.uint8).numpy(),
                    codes=read_cpu(f"{base}.csf32_codes").view(torch.uint8).numpy(),
                    page_bases=read_cpu(f"{base}.csf32_page_bases").view(torch.int32).numpy().view("<u4"),
                    offsets=read_cpu(f"{base}.csf32_offsets").view(torch.int16).numpy().view("<u2"),
                    exceptions=read_cpu(f"{base}.csf32_exceptions").view(torch.int16).numpy().view("<u2"),
                )

            w1_p, w3_p, w2_p = [], [], []
            for p in prefixes:
                w1_p.append(read_plane(f"{p}.{gate}.{scale_name}", intermediate_size, hidden_size // 32))
                w3_p.append(read_plane(f"{p}.{up}.{scale_name}", intermediate_size, hidden_size // 32))
                w2_p.append(read_plane(f"{p}.{down}.{scale_name}", hidden_size, intermediate_size // 32))
            l1_pkt, l1_ovf, l2_pkt, l2_ovf = pack_mxfp4_csf_layer_from_csf32_numpy(
                w1_p, w3_p, w2_p, hidden_size=hidden_size, intermediate_size=intermediate_size,
            )
        else:
            w1_s, w3_s, w2_s = [], [], []
            for p in prefixes:
                w1_s.append(read_cpu(f"{p}.{gate}.{scale_name}").view(torch.uint8).numpy())
                w3_s.append(read_cpu(f"{p}.{up}.{scale_name}").view(torch.uint8).numpy())
                w2_s.append(read_cpu(f"{p}.{down}.{scale_name}").view(torch.uint8).numpy())
            l1_pkt, l1_ovf, l2_pkt, l2_ovf = pack_mxfp4_csf_layer_from_native_numpy(
                w1_s, w3_s, w2_s, hidden_size=hidden_size, intermediate_size=intermediate_size,
            )

    csf = MegaMoeCsfScales(
        l1_packets=persistent_copy(torch.from_numpy(l1_pkt).to(device)),
        l1_overflow=persistent_copy(torch.from_numpy(l1_ovf.view(np.int32)).to(device).view(torch.uint32)),
        l2_packets=persistent_copy(torch.from_numpy(l2_pkt).to(device)),
        l2_overflow=persistent_copy(torch.from_numpy(l2_ovf.view(np.int32)).to(device).view(torch.uint32)),
    )
    for t in (csf.l1_packets, csf.l1_overflow, csf.l2_packets, csf.l2_overflow):
        record_numeric_tensor(t)
    desc = build_csf_descriptor(csf, device=device)
    return csf, desc
