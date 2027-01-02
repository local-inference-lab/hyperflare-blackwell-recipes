# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared FP32 attention-residual mixtures with fused downstream RMSNorm."""

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
import triton
import triton.language as tl

from hyperflare_recipes.components.inkling2_vec_residual import (
    PreparedVecResidualMix,
    supports_vec_residual_mix,
)
from hyperflare_recipes.components.sm103 import is_sm103
from hyperflare_recipes.components.sm103_inkling2_seams_kernel import prepare as prepare_sm103_seams
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

_SM103_MAX_HIDDEN = 4608


@triton.jit
def _accum_stream(value, inverse, query, maximum, denominator, mixture):
    score = tl.sum(value * query, 0) * inverse
    peak = tl.maximum(maximum, score)
    rescale = tl.exp(maximum - peak)
    probability = tl.exp(score - peak)
    denominator = denominator * rescale + probability
    mixture = mixture * rescale + value * (inverse * probability)
    return peak, denominator, mixture


@triton.jit
def _store_rms_stream(
    mixture,
    denominator,
    Norm,
    Output,
    row,
    columns,
    valid,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
):
    mixed = mixture / denominator
    out_inv = tl.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
    gamma = tl.load(Norm + columns, valid, other=0.).to(tl.float32)
    tl.store(Output + row * HIDDEN + columns, (mixed * out_inv * gamma).to(tl.bfloat16), valid)


@triton.jit
def _mixture(
    Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
    Queries, Output0, Output1, Output2, Addend,
    STRIDES: tl.constexpr, HIDDEN: tl.constexpr, SOURCES: tl.constexpr, STREAMS: tl.constexpr,
    ADD: tl.constexpr, ADD_STRIDE: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    Outputs = (Output0, Output1, Output2)
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < HIDDEN
    for stream in tl.static_range(STREAMS):
        query = tl.load(Queries + stream * HIDDEN + columns, valid, other=0.)
        maximum = tl.full((), -float("inf"), tl.float32)
        denominator = tl.full((), 0., tl.float32)
        mixture = tl.full((BLOCK,), 0., tl.float32)
        for source in tl.static_range(SOURCES):
            value = tl.load(Sources[source] + row * STRIDES[source] + columns, valid, other=0.).to(tl.float32)
            if ADD and source == SOURCES - 1:
                value += tl.load(Addend + row * ADD_STRIDE + columns, valid, other=0.).to(tl.float32)
            inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN + EPS)
            maximum, denominator, mixture = _accum_stream(value, inverse, query, maximum, denominator, mixture)
        tl.store(Outputs[stream] + row * HIDDEN + columns, mixture / denominator, valid)


@triton.jit
def _mixture_norm(
    Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
    Queries, Norm0, Norm1, Norm2, Output0, Output1, Output2, Addend,
    STRIDES: tl.constexpr, HIDDEN: tl.constexpr, SOURCES: tl.constexpr, STREAMS: tl.constexpr,
    ADD: tl.constexpr, ADD_STRIDE: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < HIDDEN
    q0 = tl.load(Queries + columns, valid, other=0.)
    max0 = tl.full((), -float("inf"), tl.float32)
    den0 = tl.full((), 0., tl.float32)
    mix0 = tl.full((BLOCK,), 0., tl.float32)
    if STREAMS >= 2:
        q1 = tl.load(Queries + HIDDEN + columns, valid, other=0.)
        max1 = tl.full((), -float("inf"), tl.float32)
        den1 = tl.full((), 0., tl.float32)
        mix1 = tl.full((BLOCK,), 0., tl.float32)
    if STREAMS >= 3:
        q2 = tl.load(Queries + 2 * HIDDEN + columns, valid, other=0.)
        max2 = tl.full((), -float("inf"), tl.float32)
        den2 = tl.full((), 0., tl.float32)
        mix2 = tl.full((BLOCK,), 0., tl.float32)
    for source in tl.static_range(SOURCES):
        value = tl.load(Sources[source] + row * STRIDES[source] + columns, valid, other=0.).to(tl.float32)
        if ADD and source == SOURCES - 1:
            value += tl.load(Addend + row * ADD_STRIDE + columns, valid, other=0.).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN + EPS)
        max0, den0, mix0 = _accum_stream(value, inverse, q0, max0, den0, mix0)
        if STREAMS >= 2:
            max1, den1, mix1 = _accum_stream(value, inverse, q1, max1, den1, mix1)
        if STREAMS >= 3:
            max2, den2, mix2 = _accum_stream(value, inverse, q2, max2, den2, mix2)
    _store_rms_stream(mix0, den0, Norm0, Output0, row, columns, valid, HIDDEN, EPS)
    if STREAMS >= 2:
        _store_rms_stream(mix1, den1, Norm1, Output1, row, columns, valid, HIDDEN, EPS)
    if STREAMS >= 3:
        _store_rms_stream(mix2, den2, Norm2, Output2, row, columns, valid, HIDDEN, EPS)


@triton.jit
def _mixture_norm_split(
    Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
    Queries, Norm0, Norm1, Norm2, Output0, Output1, Output2, Addend,
    STRIDES: tl.constexpr, HIDDEN: tl.constexpr, SOURCES: tl.constexpr, STREAMS: tl.constexpr,
    ADD: tl.constexpr, ADD_STRIDE: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    row = tl.program_id(0).to(tl.int64)
    stream_idx = tl.program_id(1).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    valid = columns < HIDDEN
    query = tl.load(Queries + stream_idx * HIDDEN + columns, valid, other=0.)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0., tl.float32)
    mixture = tl.full((BLOCK,), 0., tl.float32)
    for source in tl.static_range(SOURCES):
        value = tl.load(Sources[source] + row * STRIDES[source] + columns, valid, other=0.).to(tl.float32)
        if ADD and source == SOURCES - 1:
            value += tl.load(Addend + row * ADD_STRIDE + columns, valid, other=0.).to(tl.float32)
        inverse = tl.rsqrt(tl.sum(value * value, 0) / HIDDEN + EPS)
        maximum, denominator, mixture = _accum_stream(value, inverse, query, maximum, denominator, mixture)
    if stream_idx == 0:
        _store_rms_stream(mixture, denominator, Norm0, Output0, row, columns, valid, HIDDEN, EPS)
    elif stream_idx == 1:
        _store_rms_stream(mixture, denominator, Norm1, Output1, row, columns, valid, HIDDEN, EPS)
    elif STREAMS >= 3:
        _store_rms_stream(mixture, denominator, Norm2, Output2, row, columns, valid, HIDDEN, EPS)


@triton.jit
def _mixture_norm_4096_512(
    Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8,
    Queries, Norm0, Norm1, Norm2, Output0, Output1, Output2, Addend,
    STRIDES: tl.constexpr, HIDDEN: tl.constexpr, SOURCES: tl.constexpr, STREAMS: tl.constexpr,
    ADD: tl.constexpr, ADD_STRIDE: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Exact 4096+512 split for H=4608 3-stream prefill, eliminating BLOCK=8192 padding and reg=255 pressure."""
    Sources = (Source0, Source1, Source2, Source3, Source4, Source5, Source6, Source7, Source8)
    row = tl.program_id(0).to(tl.int64)
    c_lo = tl.arange(0, 4096)
    c_hi = 4096 + tl.arange(0, 512)

    q0_lo = tl.load(Queries + c_lo)
    q0_hi = tl.load(Queries + c_hi)
    max0 = tl.full((), -float("inf"), tl.float32)
    den0 = tl.full((), 0., tl.float32)
    m0_lo = tl.full((4096,), 0., tl.float32)
    m0_hi = tl.full((512,), 0., tl.float32)
    if STREAMS >= 2:
        q1_lo = tl.load(Queries + HIDDEN + c_lo)
        q1_hi = tl.load(Queries + HIDDEN + c_hi)
        max1 = tl.full((), -float("inf"), tl.float32)
        den1 = tl.full((), 0., tl.float32)
        m1_lo = tl.full((4096,), 0., tl.float32)
        m1_hi = tl.full((512,), 0., tl.float32)
    if STREAMS >= 3:
        q2_lo = tl.load(Queries + 2 * HIDDEN + c_lo)
        q2_hi = tl.load(Queries + 2 * HIDDEN + c_hi)
        max2 = tl.full((), -float("inf"), tl.float32)
        den2 = tl.full((), 0., tl.float32)
        m2_lo = tl.full((4096,), 0., tl.float32)
        m2_hi = tl.full((512,), 0., tl.float32)

    for source in tl.static_range(SOURCES):
        base = Sources[source] + row * STRIDES[source]
        v_lo = tl.load(base + c_lo).to(tl.float32)
        v_hi = tl.load(base + c_hi).to(tl.float32)
        if ADD and source == SOURCES - 1:
            ab = Addend + row * ADD_STRIDE
            v_lo += tl.load(ab + c_lo).to(tl.float32)
            v_hi += tl.load(ab + c_hi).to(tl.float32)
        inv = tl.rsqrt((tl.sum(v_lo * v_lo, 0) + tl.sum(v_hi * v_hi, 0)) / HIDDEN + EPS)

        s0 = (tl.sum(v_lo * q0_lo, 0) + tl.sum(v_hi * q0_hi, 0)) * inv
        p0 = tl.maximum(max0, s0)
        r0 = tl.exp(max0 - p0)
        pr0 = tl.exp(s0 - p0)
        den0 = den0 * r0 + pr0
        k0 = inv * pr0
        m0_lo = m0_lo * r0 + v_lo * k0
        m0_hi = m0_hi * r0 + v_hi * k0
        max0 = p0

        if STREAMS >= 2:
            s1 = (tl.sum(v_lo * q1_lo, 0) + tl.sum(v_hi * q1_hi, 0)) * inv
            p1 = tl.maximum(max1, s1)
            r1 = tl.exp(max1 - p1)
            pr1 = tl.exp(s1 - p1)
            den1 = den1 * r1 + pr1
            k1 = inv * pr1
            m1_lo = m1_lo * r1 + v_lo * k1
            m1_hi = m1_hi * r1 + v_hi * k1
            max1 = p1
        if STREAMS >= 3:
            s2 = (tl.sum(v_lo * q2_lo, 0) + tl.sum(v_hi * q2_hi, 0)) * inv
            p2 = tl.maximum(max2, s2)
            r2 = tl.exp(max2 - p2)
            pr2 = tl.exp(s2 - p2)
            den2 = den2 * r2 + pr2
            k2 = inv * pr2
            m2_lo = m2_lo * r2 + v_lo * k2
            m2_hi = m2_hi * r2 + v_hi * k2
            max2 = p2

    x_lo = m0_lo / den0
    x_hi = m0_hi / den0
    oi = tl.rsqrt((tl.sum(x_lo * x_lo, 0) + tl.sum(x_hi * x_hi, 0)) / HIDDEN + EPS)
    tl.store(Output0 + row * HIDDEN + c_lo, (x_lo * oi * tl.load(Norm0 + c_lo).to(tl.float32)).to(tl.bfloat16))
    tl.store(Output0 + row * HIDDEN + c_hi, (x_hi * oi * tl.load(Norm0 + c_hi).to(tl.float32)).to(tl.bfloat16))
    if STREAMS >= 2:
        x_lo = m1_lo / den1
        x_hi = m1_hi / den1
        oi = tl.rsqrt((tl.sum(x_lo * x_lo, 0) + tl.sum(x_hi * x_hi, 0)) / HIDDEN + EPS)
        tl.store(Output1 + row * HIDDEN + c_lo, (x_lo * oi * tl.load(Norm1 + c_lo).to(tl.float32)).to(tl.bfloat16))
        tl.store(Output1 + row * HIDDEN + c_hi, (x_hi * oi * tl.load(Norm1 + c_hi).to(tl.float32)).to(tl.bfloat16))
    if STREAMS >= 3:
        x_lo = m2_lo / den2
        x_hi = m2_hi / den2
        oi = tl.rsqrt((tl.sum(x_lo * x_lo, 0) + tl.sum(x_hi * x_hi, 0)) / HIDDEN + EPS)
        tl.store(Output2 + row * HIDDEN + c_lo, (x_lo * oi * tl.load(Norm2 + c_lo).to(tl.float32)).to(tl.bfloat16))
        tl.store(Output2 + row * HIDDEN + c_hi, (x_hi * oi * tl.load(Norm2 + c_hi).to(tl.float32)).to(tl.bfloat16))


def _is_aligned_bf16_row_tensor(tensor: torch.Tensor, tokens: int, hidden: int, device: torch.device) -> bool:
    return (
        tensor.is_cuda
        and tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.shape == (tokens, hidden)
        and tensor.stride(1) == 1
        and (tensor.stride(0) % 8) == 0
        and (tensor.data_ptr() % 16) == 0
    )


class PreparedResidualMix:
    _session = None
    _vec_mix = None
    use_split_4608 = False

    def __init__(self, source, queries, norms, *, sources, eps, session, name, addend=False, examples=None):
        self._session = session
        self._name = name
        if not 1 <= sources <= 9 or not 1 <= len(norms) <= 3:
            raise ValueError("attention-residual mixtures require one to nine sources and one to three output streams")
        if queries.dtype != torch.float32 or queries.shape != (len(norms), source.shape[1]):
            raise ValueError("attention-residual queries must contain one FP32 row per output stream")
        self.queries, self.norms, self.sources = queries, tuple(norms), sources
        self.eps, self.streams, self.addend = eps, len(norms), addend
        self.tokens, self.hidden = source.shape
        self.split_streams = self.tokens <= 64 and self.streams > 1
        self.use_split_4608 = (not self.split_streams) and self.hidden == 4608 and self.streams == 3
        self.options = dict(
            HIDDEN=self.hidden,
            SOURCES=sources,
            STREAMS=self.streams,
            ADD=addend,
            ADD_STRIDE=source.stride(0),
            EPS=eps,
            BLOCK=triton.next_power_of_2(self.hidden),
            STRIDES=(source.stride(0),) * sources,
            num_warps=8,
            enable_fp_fusion=False,
        )
        self._example_device = source.device
        self._examples = {} if examples is None else examples
        self._sm103_ext = None
        self.use_sm103_cuda = (
            is_sm103(source.device)
            and 0 < self.hidden <= _SM103_MAX_HIDDEN
            and (self.hidden % 8) == 0
            and _is_aligned_bf16_row_tensor(source, self.tokens, self.hidden, source.device)
            and queries.is_cuda
            and queries.device == source.device
            and queries.is_contiguous()
            and (queries.data_ptr() % 16) == 0
            and all(
                n.is_cuda
                and n.device == source.device
                and n.is_contiguous()
                and n.dtype == torch.bfloat16
                and n.shape == (self.hidden,)
                and (n.data_ptr() % 16) == 0
                for n in self.norms
            )
        )
        if self.use_sm103_cuda:
            kernel_cache = getattr(session, "kernel_cache", None) if session is not None else None
            self._sm103_ext = prepare_sm103_seams(kernel_cache, device=source.device)
            self.compiled = None
            self.fused_compiled = None
            self.triton_prepared = False
        else:
            self._prepare_triton_kernels(source)

    def _prepare_triton_kernels(self, source):
        declarations = self._examples
        mixtures = tuple(
            declaration_tensor(
                declarations, f"inkling.residual.mixture{index}", tuple(source.shape), torch.float32, source.device
            )
            for index in range(self.streams)
        )
        arguments = (source,) * 9 + (self.queries,) + mixtures + (mixtures[0],) * (3 - self.streams) + (source,)
        self.compiled = prepare_triton(_mixture, arguments, (self.tokens, 1, 1), **self.options).compiled
        self._vec_mix = None
        self.fused_compiled = None
        if (
            self._session is not None
            and supports_vec_residual_mix(self.tokens, self.hidden, self.sources, source.device)
            and source.dtype == torch.bfloat16
            and source.is_contiguous()
            and source.data_ptr() % 16 == 0
            and self.queries.device == source.device
            and self.queries.is_contiguous()
            and self.queries.data_ptr() % 16 == 0
            and all(n.device == source.device for n in self.norms)
        ):
            self._vec_mix = PreparedVecResidualMix(
                source, self.queries, self.norms, sources=self.sources, eps=self.eps,
                addend=self.addend, session=self._session, name=self._name,
                examples=self._examples,
            )
            self.triton_prepared = True
            return
        outputs = tuple(
            declaration_tensor(
                declarations, f"inkling.residual.output{index}", tuple(source.shape), torch.bfloat16, source.device
            )
            for index in range(self.streams)
        )
        norm_args = self.norms + (self.norms[0],) * (3 - self.streams)
        out_args = outputs + (outputs[0],) * (3 - self.streams)
        fused_args = (source,) * 9 + (self.queries,) + norm_args + out_args + (source,)
        fused_kernel = (
            _mixture_norm_split
            if self.split_streams
            else (_mixture_norm_4096_512 if self.use_split_4608 else _mixture_norm)
        )
        fused_grid = (self.tokens, self.streams, 1) if self.split_streams else (self.tokens, 1, 1)
        self.fused_compiled = prepare_triton(fused_kernel, fused_args, fused_grid, **self.options).compiled
        self.triton_prepared = True

    def _can_use_sm103_cuda(self, sources, addend) -> bool:
        if not self.use_sm103_cuda or self._sm103_ext is None:
            return False
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            return False
        device = self.queries.device
        if not all(_is_aligned_bf16_row_tensor(src, self.tokens, self.hidden, device) for src in sources):
            return False
        if addend is not None and not _is_aligned_bf16_row_tensor(addend, self.tokens, self.hidden, device):
            return False
        return True

    def mix(self, sources, *, addend=None):
        if len(sources) != self.sources:
            raise ValueError("attention-residual source count differs from the prepared layer")
        if (addend is not None) != self.addend:
            raise ValueError("attention-residual addend differs from the prepared layer")
        output = tuple(
            torch.empty((self.tokens, self.hidden), dtype=torch.float32, device=sources[0].device)
            for _ in range(self.streams)
        )
        if self._can_use_sm103_cuda(sources, addend):
            self._sm103_ext.launch_residual_mix_pdl(
                list(sources), self.queries, [], list(output), addend, float(self.eps), True
            )
            return output
        arguments = (
            sources
            + (sources[0],) * (9 - self.sources)
            + (self.queries,)
            + output
            + (output[0],) * (3 - self.streams)
            + (sources[0] if addend is None else addend,)
        )
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            launch_triton(_mixture, None, arguments, (self.tokens, 1, 1), **self.options)
            return output
        if not self.triton_prepared:
            self._prepare_triton_kernels(sources[0])
        launch_triton(_mixture, self.compiled, arguments, (self.tokens, 1, 1), **self.options)
        return output

    def __call__(self, sources, *, addend=None):
        if len(sources) != self.sources:
            raise ValueError("attention-residual source count differs from the prepared layer")
        if (addend is not None) != self.addend:
            raise ValueError("attention-residual addend differs from the prepared layer")
        if self._can_use_sm103_cuda(sources, addend):
            outputs = tuple(
                torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=sources[0].device)
                for _ in range(self.streams)
            )
            self._sm103_ext.launch_residual_mix_pdl(
                list(sources), self.queries, list(self.norms), list(outputs), addend, float(self.eps), False
            )
            return outputs
        tracing = torch.compiler.is_compiling() or get_proxy_mode() is not None
        if not tracing and not self.triton_prepared:
            self._prepare_triton_kernels(sources[0])
        if self._vec_mix is not None:
            return self._vec_mix(sources, addend=addend)
        outputs = tuple(
            torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=sources[0].device)
            for _ in range(self.streams)
        )
        norm_args = self.norms + (self.norms[0],) * (3 - self.streams)
        out_args = outputs + (outputs[0],) * (3 - self.streams)
        arguments = (
            sources
            + (sources[0],) * (9 - self.sources)
            + (self.queries,)
            + norm_args
            + out_args
            + (sources[0] if addend is None else addend,)
        )
        fused_kernel = (
            _mixture_norm_split
            if self.split_streams
            else (_mixture_norm_4096_512 if self.use_split_4608 else _mixture_norm)
        )
        fused_grid = (self.tokens, self.streams, 1) if self.split_streams else (self.tokens, 1, 1)
        if tracing:
            launch_triton(fused_kernel, None, arguments, fused_grid, **self.options)
            return outputs
        launch_triton(fused_kernel, self.fused_compiled, arguments, fused_grid, **self.options)
        return outputs

    def call_mxfp8_stream0(self, sources, aq0, asf0, *, addend=None):
        """Run fused ResidualMix+RMSNorm emitting stream 0 directly as MXFP8 ``(aq0, asf0)`` and remaining streams as BF16."""
        if (
            self.tokens > 64
            or (self.hidden % 256) != 0
            or not self._can_use_sm103_cuda(sources, addend)
            or not hasattr(self._sm103_ext, "launch_residual_mix_mxfp8_pdl")
        ):
            return None
        if len(sources) != self.sources:
            raise ValueError("attention-residual source count differs from the prepared layer")
        if (addend is not None) != self.addend:
            raise ValueError("attention-residual addend differs from the prepared layer")
        rest = tuple(
            torch.empty((self.tokens, self.hidden), dtype=torch.bfloat16, device=sources[0].device)
            for _ in range(self.streams - 1)
        )
        self._sm103_ext.launch_residual_mix_mxfp8_pdl(
            list(sources), self.queries, list(self.norms), list(rest), aq0, asf0, addend, float(self.eps)
        )
        return ((aq0, asf0), *rest)
