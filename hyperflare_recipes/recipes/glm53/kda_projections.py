# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two BF16 projection launches beside head-sharded GLM KDA decode QKV."""

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.projection_overlap import join_auxiliary_stream
from hyperflare_recipes.components.weights import GroupedLinearWeights
from ignition.preparation.tensor_metadata import record_numeric_tensor


def decode_fusion_max_rows(heads: int) -> int:
    """Maximum decode token rows where fused SM120 gate projections outperform four GEMMs."""
    if heads == 16:
        return 4
    if heads in (32, 64):
        return 2
    return 0


def should_fuse_decode_projections(mode: str, tokens: int, heads: int, device: torch.device) -> bool:
    return (
        mode == "decode"
        and 0 < tokens <= decode_fusion_max_rows(heads)
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (12, 0)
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
    if not source.is_contiguous() or any(
        not isinstance(w, torch.Tensor) or w.shape != shape or w.dtype != torch.bfloat16
        or w.device != source.device or not w.is_contiguous()
        for w, shape in zip(gates, shapes, strict=True)
    ):
        return None
    return qkv, gates


@triton.jit
def _gate_inputs(X, BetaForget, Gate, Projected, HEADS: tl.constexpr):
    # One output grid over [beta | f_a | g_a], with the two checkpoint owners kept separate.
    col = tl.program_id(0)
    row = tl.program_id(1)
    if col < HEADS + 128:
        w = BetaForget + col * 4096
    else:
        w = Gate + (col - HEADS - 128) * 4096
    k = tl.arange(0, 4096)
    x = tl.load(X + row * 4096 + k).to(tl.float32)
    value = tl.sum(x * tl.load(w + k).to(tl.float32), axis=0)
    tl.store(Projected + row * (HEADS + 256) + col, value)


@triton.jit
def _gate_outputs(Projected, Forget, Gate, RawG, Z, HEADS: tl.constexpr, BLOCK: tl.constexpr):
    # f_b and g_b consume different BF16 rows. Each grid plane uses its own input and weight.
    row = tl.program_id(1)
    plane = tl.program_id(2)
    src = Projected + row * (HEADS + 256) + HEADS + plane * 128
    if plane == 0:
        w = Forget
        dst = RawG
    else:
        w = Gate
        dst = Z
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, 128)
    x = tl.load(src + k).to(tl.float32)
    tile = tl.load(w + cols[:, None] * 128 + k[None, :]).to(tl.float32)
    tl.store(dst + row * (HEADS * 128) + cols, tl.sum(tile * x[None, :], axis=1))


def _run_gates(source, weights, outputs):
    beta_forget, g_a, f_b, g_b = weights
    projected, raw_g, z = outputs
    rows, width = raw_g.shape
    heads = width // 128
    _gate_inputs[(heads + 256, rows)](source, beta_forget, g_a, projected, heads)
    _gate_outputs[(width // 16, rows, 2)](projected, f_b, g_b, raw_g, z, heads, 16)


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
        self.weights = list(weights)
        self.outputs = list(outputs)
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
            outputs = [source.new_empty(shape) for shape in self.shapes]
        _start_gates(source, self.weights, outputs, self.stream_handle)
        if self.stream_handle is not None:
            order_barrier(source, [outputs[-1]])
        return source, outputs

    def finish(self, pending, dependency):
        source, outputs = pending
        projected, raw_g, z = outputs
        if self.stream_handle is not None:
            join_auxiliary_stream(source, dependency, [projected, raw_g, z], self.stream_handle)
        return projected[:, :-128], raw_g, projected[:, -128:], z
