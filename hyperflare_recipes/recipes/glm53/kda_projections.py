# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two BF16 projection launches beside head-sharded GLM KDA decode QKV."""

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.projection_overlap import join_projection_chain
from hyperflare_recipes.components.weights import GroupedLinearWeights
from ignition.preparation.tensor_metadata import record_numeric_tensor


def decode_fusion_max_rows(heads: int) -> int:
    """Maximum decode token rows where fused SM120/SM121 gate projections outperform four GEMMs."""
    if heads in (16, 32, 64):
        return 4
    return 0


def should_fuse_decode_projections(mode: str, tokens: int, heads: int, device: torch.device) -> bool:
    return (
        mode == "decode"
        and 0 < tokens <= decode_fusion_max_rows(heads)
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
    )


def decode_projection_weights(source, weights, heads):
    """Keep QKV in its checkpoint format and bind the BF16 gates without repacking."""
    width = heads * 128
    inp = weights["input_proj"]
    if isinstance(inp, GroupedLinearWeights) and inp.widths == (3 * width, heads + 128):
        qkv, beta_forget = inp.parts
    elif isinstance(inp, torch.Tensor) and inp.shape == (3 * width + heads + 128, 4096):
        qkv, beta_forget = inp[:3 * width], inp[3 * width:]
    else:
        return None
    gates = (beta_forget, weights["g_a_proj"], weights["f_b_proj"], weights["g_b_proj"])
    shapes = ((heads + 128, 4096), (128, 4096), (width, 128), (width, 128))
    if (
        source.ndim != 2
        or source.shape[1] != 4096
        or source.dtype != torch.bfloat16
        or not source.is_contiguous()
        or any(
            not isinstance(w, torch.Tensor) or w.shape != shape or w.dtype != torch.bfloat16
            or w.device != source.device or not w.is_contiguous()
            for w, shape in zip(gates, shapes, strict=True)
        )
    ):
        return None
    return qkv, gates


@triton.jit
def _gate_inputs(X, BetaForget, Gate, Projected, HEADS: tl.constexpr, ROWS: tl.constexpr):
    # One CTA per output column reuses the 4096-wide weight row across all decode rows.
    col = tl.program_id(0)
    if col < HEADS + 128:
        w_ptr = BetaForget + col * 4096
    else:
        w_ptr = Gate + (col - HEADS - 128) * 4096
    k = tl.arange(0, 4096)
    w = tl.load(w_ptr + k).to(tl.float32)
    for row in tl.static_range(ROWS):
        x = tl.load(X + row * 4096 + k).to(tl.float32)
        value = tl.sum(x * w, axis=0)
        tl.store(Projected + row * (HEADS + 256) + col, value)


@triton.jit
def _gate_outputs(Projected, Forget, Gate, RawG, Z, HEADS: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    # Each CTA loads a [BLOCK, 128] weight tile once and applies it across all decode rows.
    plane = tl.program_id(1)
    if plane == 0:
        w = Forget
        dst = RawG
    else:
        w = Gate
        dst = Z
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, 128)
    tile = tl.load(w + cols[:, None] * 128 + k[None, :]).to(tl.float32)
    for row in tl.static_range(ROWS):
        src = Projected + row * (HEADS + 256) + HEADS + plane * 128
        x = tl.load(src + k).to(tl.float32)
        tl.store(dst + row * (HEADS * 128) + cols, tl.sum(tile * x[None, :], axis=1))


def _run_gates(source, weights, outputs):
    beta_forget, g_a, f_b, g_b = weights
    projected, raw_g, z = outputs
    rows, width = raw_g.shape
    heads = width // 128
    _gate_inputs[(heads + 256,)](source, beta_forget, g_a, projected, heads, rows)
    _gate_outputs[(width // 64, 2)](projected, f_b, g_b, raw_g, z, heads, rows, 64)


@torch.library.custom_op("flare::start_glm_kda_gates", mutates_args=("outputs",))
def _start_gates(source: torch.Tensor, weights: list[torch.Tensor], outputs: list[torch.Tensor],
                 stream: int | None) -> None:
    if stream is None:
        if source.is_cuda:
            with torch.cuda.device(source.device):
                _run_gates(source, weights, outputs)
        else:
            _run_gates(source, weights, outputs)
        return
    auxiliary = torch.cuda.ExternalStream(stream, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        _run_gates(source, weights, outputs)


@_start_gates.register_fake
def _fake_start_gates(source, weights, outputs, stream):
    pass


class DecodeGates:
    """Keep both gate intermediates live through the QKV join, including the strided beta rows."""

    def __init__(self, weights, outputs, stream_handle):
        weights = list(weights)
        outputs = list(outputs)
        if len(weights) != 4 or len(outputs) != 3:
            raise ValueError("DecodeGates expects 4 weight tensors and 3 output tensors")
        beta_forget, g_a, f_b, g_b = weights
        projected, raw_g, z = outputs
        if raw_g.ndim != 2 or raw_g.shape[0] <= 0 or raw_g.shape[1] <= 0 or raw_g.shape[1] % 128 != 0:
            raise ValueError(f"DecodeGates raw_g must have shape (rows, heads * 128), got {tuple(raw_g.shape)}")
        rows, width = raw_g.shape
        heads = width // 128
        expected_weights = ((heads + 128, 4096), (128, 4096), (width, 128), (width, 128))
        expected_outputs = ((rows, heads + 256), (rows, width), (rows, width))
        if (
            tuple(tuple(w.shape) for w in weights) != expected_weights
            or tuple(tuple(o.shape) for o in outputs) != expected_outputs
        ):
            raise ValueError(
                f"DecodeGates weight/output shapes do not match heads={heads}, rows={rows}: "
                f"weights={[tuple(w.shape) for w in weights]}, outputs={[tuple(o.shape) for o in outputs]}"
            )
        device = weights[0].device
        if not all(w.is_contiguous() and w.dtype == torch.bfloat16 and w.device == device for w in weights):
            raise ValueError("DecodeGates weights must be contiguous BF16 tensors on one device")
        if not all(o.is_contiguous() and o.dtype == torch.bfloat16 and o.device == device for o in outputs):
            raise ValueError("DecodeGates outputs must be contiguous BF16 tensors on the weight device")
        if device.type != "meta":
            spans = sorted((o.data_ptr(), o.data_ptr() + o.nbytes) for o in outputs)
            if any(prev_end > next_start for (_, prev_end), (next_start, _) in zip(spans, spans[1:])):
                raise ValueError("DecodeGates outputs must not overlap in storage")
        self.weights = weights
        self.outputs = outputs
        self.shapes = tuple(tuple(out.shape) for out in outputs)
        self.stream_handle = stream_handle
        for weight in weights:
            record_numeric_tensor(weight)

    def functional(self, *, session):
        self.outputs = None

    def start(self, source):
        if (source.shape != (self.shapes[0][0], 4096) or source.dtype != torch.bfloat16
                or source.device != self.weights[0].device or not source.is_contiguous()):
            raise ValueError("GLM KDA decode gates require the prepared contiguous BF16 input layout")
        outputs = self.outputs
        if outputs is None:
            outputs = [torch.empty(shape, dtype=source.dtype, device=source.device) for shape in self.shapes]
        _start_gates(source, self.weights, outputs, self.stream_handle)
        if self.stream_handle is not None:
            order_barrier(source, [outputs[-1]])
        return source, outputs

    def finish(self, pending, dependency):
        source, outputs = pending
        projected, raw_g, z = outputs
        if self.stream_handle is not None:
            join_projection_chain(source, dependency, [projected, raw_g, z], None, self.stream_handle)
        return projected[:, :-128], raw_g, projected[:, -128:], z
