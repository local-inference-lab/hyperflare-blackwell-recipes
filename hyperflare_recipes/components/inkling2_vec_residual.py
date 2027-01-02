# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM120/SM121 vectorized attention-residual mix with fused RMSNorm."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare

from .native_operator import is_sm120, load_b12x_symbol, native_contract, native_plan


_SM121_MAX_TOKENS = 16


def _is_sm121(device) -> bool:
    """Whether ``device`` is a CUDA device of compute capability 12.1."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return torch.cuda.get_device_capability(index) == (12, 1)


def supports_vec_residual_mix(tokens: int, hidden: int, sources: int, device) -> bool:
    """Whether SM120/SM121 single-launch ``VecResidualMixKernel`` supports this residual mixture geometry."""
    sm120 = is_sm120(device)
    sm121 = False if sm120 else _is_sm121(device)
    if not (sm120 or sm121):
        return False
    max_tokens = _SM121_MAX_TOKENS if sm121 else 32
    return (
        load_b12x_symbol("b12x.norm.inkling2_residual", "VecResidualMixKernel") is not None
        and sources == 2
        and 1 <= tokens <= max_tokens
        and 0 < hidden <= 2304
        and hidden % 256 == 0
    )


@dataclass(frozen=True)
class VecResidualMixQuery:
    hidden: int
    sources: int
    has_addend: bool
    normalize: bool
    eps: float
    norm_eps: float


VEC_RESIDUAL_MIX_CONTRACT = native_contract(
    component_id="flare.inkling2_vec_residual_mix",
    query_type=VecResidualMixQuery,
    tactics=lambda q: (("vec",),),
    semantic_version=1,
)


@program_cache(scope="preparation")
def compile_vec_residual_mix(payload, tactic, ordinal):
    del tactic
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64
    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x._lib.utils.pointers import make_ptr
    from b12x.norm.inkling2_residual import VecResidualMixKernel

    query = VecResidualMixQuery(**dict(payload))
    kernel = VecResidualMixKernel(
        query.hidden,
        query.sources,
        query.has_addend,
        query.normalize,
        query.eps,
        query.norm_eps,
    )
    p_bf16 = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    p_f32 = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    key = (query.hidden, query.sources, query.has_addend, query.normalize, query.eps, query.norm_eps)
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            p_bf16,
            p_bf16,
            p_bf16,
            p_f32,
            p_f32,
            p_bf16,
            Int64(query.hidden),
            Int64(query.hidden),
            Int64(query.hidden),
            Int64(query.hidden),
            Int64(query.hidden),
            Int64(query.hidden),
            Int32(1),
            Int32(1),
            current_cuda_stream(ordinal),
            compile_spec=KernelCompileSpec.from_key("flare.inkling2_vec_residual_mix", 3, key),
        )
    return dict(vec=raw)


@dataclass(frozen=True)
class VecResidualMixState:
    query: VecResidualMixQuery
    programs: dict

    def run(self, blocks, last, addend, queries, weight, output):
        import cutlass.cute as cute
        from cutlass import BFloat16, Float32, Int32, Int64
        from b12x._lib.compiler import run_compiled
        from b12x._lib.utils.device import current_cuda_stream
        from b12x._lib.utils.pointers import make_ptr

        tokens = int(last.shape[0])
        query_rows = int(queries.shape[0])
        target = torch.device(output.device)
        if target.type != "cuda":
            raise ValueError(f"inkling2_vec_residual_mix requires CUDA tensors, got {target!r}")
        with torch.cuda.device(target):
            run_compiled(
                self.programs["vec"],
                (
                    make_ptr(BFloat16, blocks.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(BFloat16, last.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(BFloat16, addend.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Float32, queries.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(Float32, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    make_ptr(BFloat16, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                    Int64(blocks.stride(0)),
                    Int64(blocks.stride(1)),
                    Int64(last.stride(0)),
                    Int64(addend.stride(0)),
                    Int64(output.stride(0)),
                    Int64(output.stride(1)),
                    Int32(tokens),
                    Int32(query_rows),
                    current_cuda_stream(target),
                ),
            )


@torch.library.custom_op("flare::inkling2_vec_residual_mix", mutates_args=("output",))
def _execute_vec_residual_mix(
    blocks: torch.Tensor,
    last: torch.Tensor,
    addend: torch.Tensor,
    queries: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    require_prepared(plan, plan.component_id, output.device).run(
        blocks, last, addend, queries, weight, output
    )


@_execute_vec_residual_mix.register_fake
def _fake_vec_residual_mix(blocks, last, addend, queries, weight, output, handle):
    pass


class PreparedVecResidualMix:
    """Single-pass SM120/SM121 vectorized residual mix with fused output RMSNorm."""

    def __init__(self, source, queries, norms, *, sources, eps, addend, session, name, examples=None):
        if session is None:
            raise ValueError("vectorized residual mix requires a preparation session")
        tokens, hidden = source.shape
        norms = tuple(norms)
        streams = len(norms)
        device = torch.device(source.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if not supports_vec_residual_mix(tokens, hidden, sources, device):
            raise ValueError(
                "vectorized residual mix requires SM120 (1 <= tokens <= 32) or SM121 "
                "(1 <= tokens <= 16) with sources == 2 and 0 < hidden <= 2304 divisible by 256"
            )
        if (
            source.dtype != torch.bfloat16
            or not source.is_contiguous()
            or source.data_ptr() % 16 != 0
        ):
            raise ValueError("vectorized residual mix requires contiguous 16-byte aligned BF16 source activations")
        if (
            queries.dtype != torch.float32
            or queries.device != device
            or tuple(queries.shape) != (streams, hidden)
            or not queries.is_contiguous()
            or queries.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"vectorized residual mix requires contiguous 16-byte aligned FP32 queries [{streams}, {hidden}] on {device}"
            )
        if not norms or not all(tuple(n.shape) == (hidden,) and n.device == device for n in norms):
            raise ValueError(
                f"vectorized residual mix requires non-empty 1-D norm weights of shape ({hidden},) on {device}"
            )
        self.tokens = tokens
        self.hidden = hidden
        self.sources = sources
        self.streams = streams
        self.addend = bool(addend)
        self.queries = queries
        record_numeric_tensor(self.queries)
        if examples is not None:
            weight_key = ("inkling.vec_residual.weight", tuple(id(n) for n in norms), device)
            cached = examples.get(weight_key)
            if cached is None:
                weight = persistent_copy(torch.stack([n.float() for n in norms], dim=0).contiguous())
                record_numeric_tensor(weight)
                examples[weight_key] = (norms, weight)
            else:
                _, weight = cached
        else:
            weight = persistent_copy(torch.stack([n.float() for n in norms], dim=0).contiguous())
            record_numeric_tensor(weight)
        self.weight = weight

        self.query = VecResidualMixQuery(
            hidden=hidden,
            sources=sources,
            has_addend=self.addend,
            normalize=True,
            eps=float(eps),
            norm_eps=float(eps),
        )
        payload = VEC_RESIDUAL_MIX_CONTRACT.encode_query(self.query)

        def materialize(tactic):
            programs = compile_vec_residual_mix(payload, tactic, device.index)
            load_programs(programs)
            return attach_programs(VecResidualMixState(self.query, programs), *programs.values())

        self.plan = native_plan(
            contract=VEC_RESIDUAL_MIX_CONTRACT,
            query=self.query,
            device=device,
            scratch_bytes=lambda tactic: 0,
            materialize=materialize,
            compile_jobs=lambda tactic, detected: (
                CompileJob.create(
                    "hyperflare_recipes.components.inkling2_vec_residual:compile_vec_residual_mix",
                    payload,
                    tactic,
                    CompileJob.DEVICE_ORDINAL,
                ),
            ),
        )
        blocks_ex = declaration_tensor(
            examples,
            "inkling.vec_residual.blocks",
            (1, tokens, hidden),
            torch.bfloat16,
            device,
        )
        out_ex = declaration_tensor(
            examples,
            "inkling.vec_residual.output",
            (streams, tokens, hidden),
            torch.bfloat16,
            device,
        )
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(blocks_ex, source, source, self.queries, self.weight, out_ex),
                        owners=(),
                    ),
                ),
            ),
        )

    def _validate_runtime_tensor(self, tensor: torch.Tensor, label: str) -> None:
        if (
            tensor.dtype != torch.bfloat16
            or tensor.shape != (self.tokens, self.hidden)
            or tensor.device != self.weight.device
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16 != 0
        ):
            raise ValueError(
                f"vectorized residual mix {label} must be contiguous 16-byte aligned BF16 "
                f"[{self.tokens}, {self.hidden}] on {self.weight.device}"
            )

    def __call__(self, sources, *, addend=None):
        if not torch.compiler.is_compiling() and get_proxy_mode() is None:
            if len(sources) != self.sources:
                raise ValueError(
                    f"vectorized residual mix expected {self.sources} sources, got {len(sources)}"
                )
            if (addend is not None) != self.addend:
                raise ValueError(
                    "vectorized residual mix expected an addend tensor"
                    if self.addend
                    else "vectorized residual mix does not accept an addend tensor"
                )
            for tensor in sources:
                self._validate_runtime_tensor(tensor, "source")
            if addend is not None:
                self._validate_runtime_tensor(addend, "addend")
        last = sources[-1]
        blocks = sources[0].unsqueeze(0)
        extra = last if addend is None else addend
        output = torch.empty((self.streams, self.tokens, self.hidden), dtype=torch.bfloat16, device=last.device)
        _execute_vec_residual_mix(blocks, last, extra, self.queries, self.weight, output, self.plan.handle)
        return tuple(output[i] for i in range(self.streams))
