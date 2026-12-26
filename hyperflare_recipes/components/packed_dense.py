# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lossless scaled E4M3 storage for SM12x dense projections."""

from dataclasses import dataclass, replace
from functools import cache
from hashlib import sha256
from pathlib import Path

import torch
from ignition.preparation.rebuild_manifest import weight_container

from .packed_dense_options import selection as selection


@dataclass(frozen=True)
class Layout:
    outputs: int
    inputs: int
    segment: int
    capacity: int = 256

    @property
    def blocks(self):
        return (self.outputs // 16) * (self.inputs // self.segment)

    @property
    def size(self):
        # 7 bits per value, 4 per group scale, one list per 16-row segment.
        return self.blocks * (self.segment * 14 + self.segment // 4 + self.capacity)


# Keep the indices in sync with dispatch() in csrc/packed_dense.cu.
LAYOUTS = (
    Layout(1792, 5120, 1024),       # Q/KV down
    Layout(32768, 1280, 1280, 384),  # Q up
    Layout(8192, 4096, 512),       # grouped output down
    Layout(5120, 8192, 1024),      # output up
    Layout(4608, 5120, 640),       # shared gate and up
    Layout(16384, 1280, 1280, 384),  # TP2 Q up
    Layout(4096, 4096, 512),       # TP2 grouped output down
    Layout(5120, 4096, 512),       # TP2 output up
    Layout(2304, 5120, 640),       # TP2 shared gate and up
)


@cache
def _build(major: int, minor: int):
    from torch.utils.cpp_extension import load

    if (major, minor) not in ((12, 0), (12, 1)):
        raise ValueError("packed MXFP8 projections require SM120 or SM121")
    arch = f"{major}{minor}a"
    # Archives can preserve an older timestamp than a cached CUDA object.
    # Include both local headers even when the translation unit is unchanged.
    root = Path(__file__).parent / "csrc"
    source = root / "packed_dense.cu"
    digest = sha256()
    for path in (source, root / "packed_query.cuh", root / "packed_bf16.cuh"):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    load(
        name=f"flare_packed_dense_{arch}_{digest.hexdigest()[:16]}",
        sources=[str(source)],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        is_python_module=False,
    )

    @torch.library.register_fake("flare::dense_decode")
    def decode_meta(stored, kind):
        layout = LAYOUTS[kind]
        shape = (layout.outputs, layout.inputs)
        return stored.new_empty(shape), stored.new_empty((layout.outputs * layout.inputs // 32,))

    @torch.library.register_fake("flare::dense_decode_into")
    def decode_into_meta(stored, kind, values, scales):
        return None

    @torch.library.register_fake("flare::packed_query_out")
    def query_meta(values, scales, stored, angles, output, short_rows=False):
        return None

    @torch.library.register_fake("flare::packed_qkv_out")
    def qkv_meta(values, scales, stored, partials, short_rows=False):
        return None

    @torch.library.register_fake("flare::packed_bf16_out")
    def bf16_meta(values, stored, kind, angles, scratch, output, short_rows=False, positions=None, counts=None):
        return None


@weight_container(("stored",))
@dataclass(frozen=True)
class PackedMXFP8:
    stored: torch.Tensor
    kind: int

    @property
    def values(self):
        """The prefetcher reads the payload, lists and scales in one pass."""
        return self.stored

    def __post_init__(self):
        x = self.stored
        if (not 0 <= self.kind < len(LAYOUTS) or x.shape != (LAYOUTS[self.kind].size,)
                or x.dtype != torch.uint8 or not x.is_contiguous() or x.storage_offset() % 32):
            raise ValueError("invalid packed MXFP8 storage")

    def __setstate__(self, state):
        # Compile workers unpickle a forward without having packed a matrix themselves.
        # Load the operators here, since tracing cannot. Restored guards carry
        # placeholders for the fields they do not check.
        self.__dict__.update(state)
        stored = state.get("stored")
        if isinstance(stored, torch.Tensor) and stored.device.type == "cuda":
            _build(*torch.cuda.get_device_capability(stored.device))


def accepts(kind, counts):
    faults, overflow, invalid, longest, total, packed, checked = counts
    layout = LAYOUTS[kind]
    return (faults == overflow == invalid == 0 and packed == checked == layout.blocks
            and 0 <= longest <= layout.capacity and longest <= total <= longest * packed)


@torch.no_grad()
def pack_mxfp8(values: torch.Tensor, scales: torch.Tensor):
    """Accept contiguous E4M3FN rows and F8_128x4 physical scale bytes.

    Reject the entire matrix on overflow, non-finite input, or any mismatch
    in the scaled values. The source planes are read-only and remain usable.
    """
    if (values.ndim != 2 or values.dtype != torch.float8_e4m3fn or not values.is_contiguous()
            or scales.dtype not in (torch.uint8, torch.float8_e8m0fnu) or not scales.is_contiguous()
            or scales.device != values.device or scales.numel() * 32 != values.numel()):
        raise ValueError("expected contiguous E4M3FN weights and F8_128x4 scales on one device")
    for kind, layout in enumerate(LAYOUTS):
        if values.shape == (layout.outputs, layout.inputs):
            if not values.is_cuda or torch.cuda.get_device_capability(values.device) not in ((12, 0), (12, 1)):
                return None
            with torch.cuda.device(values.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("dense packing must finish before capture")
                _build(*torch.cuda.get_device_capability(values.device))
                stored, counts = torch.ops.flare.dense_encode(
                    values.view(torch.uint8), scales.view(torch.uint8), kind
                )
                return PackedMXFP8(stored, kind) if accepts(kind, counts.tolist()) else None
    return None


def unpack_mxfp8(weight: PackedMXFP8):
    """Restore normalized E4M3FN rows and flat F8_128x4 scale bytes."""
    values, scales = torch.ops.flare.dense_decode(weight.stored, weight.kind)
    return values.view(torch.float8_e4m3fn), scales


def project_bf16(source, weight, angles=None, *, positions=None, counts=None, out=None, short_rows=False):
    """Project BF16 rows in passes of up to 64, reusing the same scratch for each pass."""
    rows = source.shape[0]
    columns = LAYOUTS[weight.kind].outputs
    words = (columns // 16) * (1 + 128 * (4 if rows <= 8 else 14))
    scratch = torch.empty((words,), dtype=torch.float32, device=source.device)
    if out is None:
        out = torch.empty((rows, columns), dtype=torch.bfloat16, device=source.device)
    torch.ops.flare.packed_bf16_out(
        source, weight.stored, weight.kind, angles, scratch, out, short_rows, positions, counts
    )
    return out


def _persist_rows(rhs):
    from ignition.preparation.persistent import persistent_copy

    fields = ("values", "scale_mma", "scale_rows", "values_tiled")
    copies = {name: persistent_copy(getattr(rhs, name)) for name in fields if getattr(rhs, name) is not None}
    return replace(rhs, **copies)


def persist_linear(linear, kind):
    """Publish only the verified representation, preserving the source planes on rejection."""
    from b12x.quantization import mxfp8
    from ignition.preparation.persistent import persistent_copy

    rhs = linear.weight
    packed = None
    layout = LAYOUTS[kind]
    if (linear.in_features == linear.padded_in_features == layout.inputs and linear.out_features == layout.outputs
            and rhs.values_tiled is None):
        packed = pack_mxfp8(rhs.values.view(layout.outputs, layout.inputs), mxfp8.dense_scale_storage(rhs.scale_mma))
    if packed is not None:
        return replace(packed, stored=persistent_copy(packed.stored))
    return replace(linear, weight=_persist_rows(rhs))


def persist_query(linear):
    return persist_linear(linear, 5 if linear.out_features == LAYOUTS[5].outputs else 1)


def linear_weight(values, scales):
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8

    # Inverse of dense_scale_storage. The functional forward may only inspect metadata.
    n, k = values.shape
    physical = scales.view(1, n // 128, k // 128, 32, 4, 4)
    mma = physical.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    return MXFP8LinearWeight(mxfp8.MXFP8Rows(values, None, mma), k, k, n)


def _example(weight, examples):
    """Share one real tuning operand in the declaration pool. Never bind it to a forward."""
    from ignition.preparation.examples import declaration_tensor
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    device = weight.stored.device
    _build(*torch.cuda.get_device_capability(device))
    record_numeric_tensor(weight.stored)
    role = f"dense.packed.{weight.kind}."
    layout = LAYOUTS[weight.kind]
    shape = (layout.outputs, layout.inputs)
    scale_shape = (layout.outputs * layout.inputs // 32,)
    # The declaration pool can retire its tensors between groups of graphs.
    initialize = (
        examples is None
        or (role + "values", shape, torch.float8_e4m3fn, device) not in examples
        or (role + "scales", scale_shape, torch.uint8, device) not in examples
    )
    values = declaration_tensor(examples, role + "values", shape, torch.float8_e4m3fn, device)
    scales = declaration_tensor(examples, role + "scales", scale_shape, torch.uint8, device)
    if initialize:
        v, s = unpack_mxfp8(weight)
        values.copy_(v)
        scales.copy_(s)
    return values, scales


def query_example(weight, examples):
    if weight.kind not in (1, 5):
        raise ValueError("expected the packed Q up projection")
    return linear_weight(*_example(weight, examples))


def expanded_query(weight):
    """Restore one projection in forward-local storage for the tuned prefill plan."""
    return linear_weight(*unpack_mxfp8(weight))


def project_query(projection, source, bases, weight, angles):
    """Use the existing activation quantizer when the norm did not supply encoded rows."""
    if bases is None:
        from b12x.quantization import mxfp8
        from hyperflare_recipes.components.linear import mxfp8_dense_bases

        if projection.quantizer_plan is None:
            raise ValueError("packed query requires encoded activations")
        bases = mxfp8_dense_bases(projection.encoded_layout, source.device)
        mxfp8.quantize_dense_rows(source, *bases, plan=projection.quantizer_plan)
    output = torch.empty((source.shape[0], LAYOUTS[weight.kind].outputs), dtype=torch.bfloat16, device=source.device)
    torch.ops.flare.packed_query_out(
        bases[0], bases[2], weight.stored, angles, output, getattr(projection, "short_attention", False)
    )
    return output
