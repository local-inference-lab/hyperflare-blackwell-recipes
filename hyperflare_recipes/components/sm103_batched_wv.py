# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Batched L=8 Swap-AB Wv absorption and F8_128x4 out_proj handoff on SM103.

Attention decode kernels (``MegaAttentionDecoder`` and ``fused_mla_decode``) emit
per-group FP8 contexts ``(M, 8, 4096)`` and packed UE8M0 scales ``(M, 8, 32)``
int32 with token-major inner stride. For ``1 <= M <= 32``, ``LowLatencyFP8BatchedWv``
runs ``Wv`` ``(8, 1024, 4096)`` via FlashInfer's batched CuTe-DSL Swap-AB kernel
(``LowLatencyBlockscaledGemmKernel`` with ``problem_mnkl=(1024, M, 4096, 8)``)
using pre-swizzled ``F8_128x4`` weight scales stored in ``attn.__dict__`` outside
``_parameters`` and ``_buffers`` so ``declared_views`` remains unchanged for
``--reuse-weights``. A single post-GEMM Triton kernel transposes ``(8, M, 1024)``
BF16 outputs into ``(M, 8192)`` MXFP8 with pre-swizzled ``F8_128x4`` scales so
``out_proj`` (``LowLatencyFP8Linear``) executes without an intermediate BF16
quantization launch.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl
from b12x._lib.compile_plan import _NATIVE_JITS, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare

from ._cuda_device import resolve_cuda_target
from .native_operator import native_contract, native_plan

BATCHED_WV_COMPONENT = "flare.sm103.low_latency_batched_wv"
BATCHED_WV_MAX_ROWS = 32
_LOW_LATENCY_BACKEND = "cutedsl_low_latency"
_BATCHED_WV_KERNEL_CACHE: dict[tuple, object] = {}


def _is_sm103(device) -> bool:
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (10, 3)


def _f8_128x4_scale_int32_numel(rows: int, cols: int) -> int:
    """Return int32 element count for FlashInfer F8_128x4 UE8M0 scales across ``rows``."""
    return ((rows + 127) // 128) * 128 * (cols // 128)


@torch.no_grad()
def batched_wv_weight_sf_to_f8_128x4(
    wv_sf_int32: torch.Tensor,
    groups: int,
    out_head_dim: int,
    group_in_dim: int,
) -> torch.Tensor:
    """Convert batched DeepGEMM int32 UE8M0 Wv scales ``(L, N, K//128)`` to FlashInfer F8_128x4 uint8."""
    if (
        wv_sf_int32.dtype != torch.int32
        or wv_sf_int32.ndim != 3
        or tuple(wv_sf_int32.shape) != (groups, out_head_dim, group_in_dim // 128)
        or out_head_dim % 128
        or group_in_dim % 128
    ):
        raise ValueError(
            "batched Wv scales require int32 (L, N, K // 128) with 128-aligned N and K"
        )
    k_blk = group_in_dim // 32
    raw = wv_sf_int32.contiguous().view(torch.uint8).reshape(groups, out_head_dim, k_blk)
    swizzled = (
        raw.view(groups, out_head_dim // 128, 4, 32, k_blk // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )
    return swizzled.view(-1)


@triton.jit
def _swizzle_batched_wv_sfb(
    Src,
    Dst,
    src_stride_m,
    src_stride_l,
    src_stride_k,
    M: tl.constexpr,
    REST_N: tl.constexpr,
    K_TILES: tl.constexpr,
):
    l = tl.program_id(0).to(tl.int64)
    tn = tl.program_id(1).to(tl.int64)
    kt = tl.program_id(2).to(tl.int64)
    r_out = tl.arange(0, 128)
    is_active = (r_out < 32) & ((r_out % 4) == 0)
    tok = tn * 8 + (r_out // 4)
    mask = is_active & (tok < M)
    val = tl.load(
        Src + tok * src_stride_m + l * src_stride_l + kt * src_stride_k,
        mask=mask,
        other=0x7F7F7F7F,
    )
    dst_off = ((l * REST_N + tn) * K_TILES + kt) * 128 + r_out
    tl.store(Dst + dst_off, val)


@triton.jit
def _transpose_batched_wv_fp8(
    Src,
    Dst,
    L: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    l = tl.program_id(1).to(tl.int64)
    kb = tl.program_id(2).to(tl.int64)
    col = kb * CHUNK + tl.arange(0, CHUNK)
    val = tl.load(Src + (m * L + l) * K + col)
    tl.store(Dst + (l * M + m) * K + col, val)


@triton.jit
def _quantize_batched_wv_to_f8_128x4(
    C,
    YFp8,
    YSf,
    L: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    l = tl.program_id(1).to(tl.int64)
    kt_l = tl.program_id(2).to(tl.int64)
    g = tl.arange(0, 4)
    e = tl.arange(0, 32)
    col_l = kt_l * 128 + g[:, None] * 32 + e[None, :]
    xf = tl.load(C + (l * M + m) * N + col_l).to(tl.float32)
    amax = tl.max(tl.abs(xf), axis=1)
    raw_sf = tl.maximum(amax * (1.0 / 448.0), 1e-30)
    bits = raw_sf.to(tl.int32, bitcast=True)
    exp_u8 = ((bits + 0x7FFFFF) >> 23) & 0xFF
    scale_f = (exp_u8 << 23).to(tl.float32, bitcast=True)
    q = (xf / scale_f[:, None]).to(tl.float8e4nv)
    h = L * N
    col_out = l * N + col_l
    tl.store(YFp8 + m * h + col_out, q)
    shifts = tl.arange(0, 4) * 8
    packed = tl.sum(exp_u8 << shifts, axis=0)
    n_tiles_per_l = N // 128
    kt = l * n_tiles_per_l + kt_l
    k_tiles_total = L * n_tiles_per_l
    m_tile_stride = k_tiles_total * 128
    dst_off = (m // 128) * m_tile_stride + kt * 128 + (m % 32) * 4 + ((m % 128) // 32)
    tl.store(YSf + dst_off, packed)
    if M % 128 != 0:
        if m == 0:
            in_tile = tl.arange(0, 128)
            tail_off = (M // 128) * m_tile_stride + kt * 128 + (in_tile % 32) * 4 + (in_tile // 32)
            tl.store(YSf + tail_off, 0x7F7F7F7F, mask=in_tile >= (M % 128))


@triton.jit
def _transpose_batched_wv_bf16(
    C,
    Out,
    L: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    CHUNK: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    l = tl.program_id(1).to(tl.int64)
    nb = tl.program_id(2).to(tl.int64)
    col = nb * CHUNK + tl.arange(0, CHUNK)
    val = tl.load(C + (l * M + m) * N + col)
    tl.store(Out + m * (L * N) + l * N + col, val)


_NATIVE_JITS.update((
    _swizzle_batched_wv_sfb,
    _transpose_batched_wv_fp8,
    _quantize_batched_wv_to_f8_128x4,
    _transpose_batched_wv_bf16,
))


@dataclass(frozen=True)
class LowLatencyFP8BatchedWvQuery:
    rows: int
    groups: int = 8
    out_head_dim: int = 1024
    group_in_dim: int = 4096
    quantize_output: bool = True

    def __post_init__(self):
        if (
            type(self.rows) is not int
            or not 1 <= self.rows <= BATCHED_WV_MAX_ROWS
            or type(self.groups) is not int
            or self.groups <= 0
            or type(self.out_head_dim) is not int
            or self.out_head_dim <= 0
            or self.out_head_dim % 128
            or type(self.group_in_dim) is not int
            or self.group_in_dim <= 0
            or self.group_in_dim % 128
            or type(self.quantize_output) is not bool
        ):
            raise ValueError(
                f"SM103 batched Wv requires 1..{BATCHED_WV_MAX_ROWS} rows and 128-aligned N, K"
            )


@lru_cache(maxsize=None)
def _batched_wv_tactics(query: LowLatencyFP8BatchedWvQuery) -> tuple:
    if (
        query.groups == 8
        and query.out_head_dim == 1024
        and query.group_in_dim == 4096
        and 1 <= query.rows <= BATCHED_WV_MAX_ROWS
    ):
        if query.rows <= 8:
            return (
                ("sm103_tcgen05_v2", 2),
                ("sm103_tcgen05_v2", 4),
                ("sm103_tcgen05_v2", 1),
                ("deep_gemm", None),
            )
        return (
            ("sm103_tcgen05_v2", 2),
            ("sm103_tcgen05_v2", 1),
            ("deep_gemm", None),
        )

    import cutlass
    from flashinfer.gemm.kernels.cute_dsl.low_latency_blockscaled_gemm import autotune_tactics

    mnkl = (query.out_head_dim, query.rows, query.group_in_dim, query.groups)
    valid = tuple(
        autotune_tactics(
            mnkl,
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
        )
    )
    allowed_splits = (1, 2, 4) if query.rows <= 8 else (1, 2)
    preferred = (
        (128, 8, 1, 2),
        (128, 8, 1, 1),
        (256, 5, 1, 2),
        (256, 6, 1, 1),
        (128, 6, 1, 2),
        (128, 8, 1, 4),
    )
    curated = [
        t for t in valid
        if t[0] in (128, 256) and t[1] in (4, 5, 6, 8) and t[2] == 1 and t[3] in allowed_splits
    ]
    ordered = [t for t in preferred if t in valid] + [t for t in curated if t not in preferred]
    candidates = [(_LOW_LATENCY_BACKEND, t) for t in (ordered or valid)]
    candidates.append(("deep_gemm", None))
    return tuple(dict.fromkeys(candidates))


LOW_LATENCY_BATCHED_WV_CONTRACT = native_contract(
    component_id=BATCHED_WV_COMPONENT,
    query_type=LowLatencyFP8BatchedWvQuery,
    tactics=_batched_wv_tactics,
    semantic_version=2,
)


@program_cache(scope="preparation")
def compile_batched_wv_programs(payload, ordinal):
    query = LowLatencyFP8BatchedWvQuery(**payload["query"])
    rest_n = (query.rows + 7) // 8
    k_tiles = query.group_in_dim // 128
    with torch.cuda.device(ordinal):
        swizzle_sfb = _swizzle_batched_wv_sfb.warmup(
            torch.int32,
            torch.int32,
            1,
            32 * ((query.rows + 3) // 4 * 4),
            (query.rows + 3) // 4 * 4,
            M=query.rows,
            REST_N=rest_n,
            K_TILES=k_tiles,
            grid=(query.groups, rest_n, k_tiles),
            num_warps=4,
        )
        transpose_fp8 = None
        if query.rows > 1:
            chunk_k = 1024
            transpose_fp8 = _transpose_batched_wv_fp8.warmup(
                torch.float8_e4m3fn,
                torch.float8_e4m3fn,
                L=query.groups,
                M=query.rows,
                K=query.group_in_dim,
                CHUNK=chunk_k,
                grid=(query.rows, query.groups, query.group_in_dim // chunk_k),
                num_warps=4,
            )
        if query.quantize_output:
            out_kernel = _quantize_batched_wv_to_f8_128x4.warmup(
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.int32,
                L=query.groups,
                M=query.rows,
                N=query.out_head_dim,
                grid=(query.rows, query.groups, query.out_head_dim // 128),
                num_warps=4,
            )
        else:
            chunk_n = 512 if query.out_head_dim % 512 == 0 else 128
            out_kernel = _transpose_batched_wv_bf16.warmup(
                torch.bfloat16,
                torch.bfloat16,
                L=query.groups,
                M=query.rows,
                N=query.out_head_dim,
                CHUNK=chunk_n,
                grid=(query.rows, query.groups, query.out_head_dim // chunk_n),
                num_warps=4,
            )
        return tuple(k for k in (swizzle_sfb, transpose_fp8, out_kernel) if k is not None)


def _compile_batched_wv_gemm(device_index: int, tactic: tuple[int, int, int, int]):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_ptr
    from flashinfer.gemm.kernels.cute_dsl.low_latency_blockscaled_gemm import (
        LowLatencyBlockscaledGemmKernel,
    )

    key = (device_index, tactic)
    compiled = _BATCHED_WV_KERNEL_CACHE.get(key)
    if compiled is not None:
        return compiled
    cta_k, num_ab_stage, num_sfb_tmem_stage, split_k = tactic
    fake_a_ptr = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_sfa_ptr = make_ptr(cutlass.Float8E8M0FNU, 32, cute.AddressSpace.gmem, assumed_align=32)
    fake_b_ptr = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_sfb_ptr = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_c_ptr = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    dummy_mnkl = tuple(cutlass.Int32(x) for x in (128, 8, cta_k, 1))
    gemm = LowLatencyBlockscaledGemmKernel(
        acc_dtype=cutlass.Float32,
        mma_tiler_mnk=(128, 8, cta_k),
        num_ab_stage=num_ab_stage,
        num_sfb_tmem_stage=num_sfb_tmem_stage,
        sf_vec_size=32,
        use_pdl=True,
        split_k=split_k,
        sfb_tmem_store=False,
        use_scale=False,
        use_bias=False,
    )
    with torch.cuda.device(device_index):
        compiled = cute.compile(
            gemm,
            fake_a_ptr,
            fake_sfa_ptr,
            fake_b_ptr,
            fake_sfb_ptr,
            fake_c_ptr,
            None,
            None,
            dummy_mnkl,
            make_fake_stream(),
        )
    _BATCHED_WV_KERNEL_CACHE[key] = compiled
    return compiled


class PreparedLowLatencyFP8BatchedWv:
    def __init__(self, query: LowLatencyFP8BatchedWvQuery, tactic, device, kernel_cache=None):
        self.query = query
        self.backend, self.tactic = tactic
        resolved = torch.device(device)
        if resolved.type == "cuda" and resolved.index is None:
            resolved = torch.device("cuda", torch.cuda.current_device())
        self.device = resolved
        self.rest_n = (query.rows + 7) // 8
        self.k_tiles = query.group_in_dim // 128
        self.chunk_k = 1024
        self.chunk_n = 512 if query.out_head_dim % 512 == 0 else 128
        if self.backend == "sm103_tcgen05_v2":
            from .sm103_swizzle_kernel import prepare as prepare_swizzle

            with torch.cuda.device(self.device):
                self.pdl_lib = prepare_swizzle(kernel_cache)
            self.swizzle_sfb_kernel = None
            self.transpose_fp8_kernel = None
            self.out_kernel = None
            self.compiled_gemm = None
        elif self.backend == "deep_gemm":
            self.pdl_lib = None
            self.swizzle_sfb_kernel = None
            self.transpose_fp8_kernel = None
            self.out_kernel = None
            self.compiled_gemm = None
        else:
            self.pdl_lib = None
            with torch.cuda.device(self.device):
                loaded = load_programs(
                    compile_batched_wv_programs(
                        dict(query=LOW_LATENCY_BATCHED_WV_CONTRACT.encode_query(query)),
                        self.device.index,
                    )
                )
                if query.rows > 1:
                    self.swizzle_sfb_kernel, self.transpose_fp8_kernel, self.out_kernel = loaded
                else:
                    self.swizzle_sfb_kernel, self.out_kernel = loaded
                    self.transpose_fp8_kernel = None
                self.compiled_gemm = _compile_batched_wv_gemm(self.device.index, self.tactic)

    def run(
        self,
        x_fp8,
        x_sf,
        wv_weight,
        wv_sf_f8,
        wv_sf_dg,
        out_fp8_or_bf16,
        out_sf,
    ):
        q = self.query
        _, target = resolve_cuda_target(
            x_fp8.device,
            x_sf,
            wv_weight,
            wv_sf_f8,
            wv_sf_dg,
            out_fp8_or_bf16,
            out_sf,
            op_name="PreparedLowLatencyFP8BatchedWv",
        )
        with torch.cuda.device(target):
            if self.backend == "sm103_tcgen05_v2":
                self.pdl_lib.run_batched_wv(
                    x_fp8,
                    x_sf,
                    wv_weight,
                    wv_sf_f8,
                    out_fp8_or_bf16,
                    out_sf,
                    int(self.tactic),
                    bool(q.quantize_output),
                )
                return
            if self.backend == "deep_gemm":
                import deep_gemm

                if q.quantize_output:
                    wv_3d = out_fp8_or_bf16.view(q.rows, q.groups, q.out_head_dim)
                    deep_gemm.fp8_einsum(
                        "bhr,hdr->bhd",
                        (x_fp8, x_sf),
                        (wv_weight, wv_sf_dg),
                        (wv_3d, out_sf),
                        recipe=(1, 1, 32),
                    )
                else:
                    wv_3d = out_fp8_or_bf16.view(q.rows, q.groups, q.out_head_dim)
                    deep_gemm.fp8_einsum(
                        "bhr,hdr->bhd",
                        (x_fp8, x_sf),
                        (wv_weight, wv_sf_dg),
                        wv_3d,
                        recipe=(1, 1, 32),
                    )
                return

            import cuda.bindings.driver as cuda_driver
            import cutlass
            import cutlass.cute as cute
            from cutlass.cute.runtime import make_ptr

            sfb = torch.empty((q.groups, self.rest_n, self.k_tiles, 128), dtype=torch.int32, device=target)
            self.swizzle_sfb_kernel[(q.groups, self.rest_n, self.k_tiles)](
                x_sf,
                sfb,
                x_sf.stride(0),
                x_sf.stride(1),
                x_sf.stride(2),
                q.rows,
                self.rest_n,
                self.k_tiles,
            )
            if q.rows > 1:
                b_fp8 = torch.empty((q.groups, q.rows, q.group_in_dim), dtype=torch.float8_e4m3fn, device=target)
                self.transpose_fp8_kernel[(q.rows, q.groups, q.group_in_dim // self.chunk_k)](
                    x_fp8,
                    b_fp8,
                    q.groups,
                    q.rows,
                    q.group_in_dim,
                    self.chunk_k,
                )
            else:
                b_fp8 = x_fp8

            c_bf16 = torch.empty((q.groups, q.rows, q.out_head_dim), dtype=torch.bfloat16, device=target)
            a_ptr = make_ptr(cutlass.Float8E4M3FN, wv_weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            sfa_ptr = make_ptr(cutlass.Float8E8M0FNU, wv_sf_f8.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)
            b_ptr = make_ptr(cutlass.Float8E4M3FN, b_fp8.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            sfb_ptr = make_ptr(cutlass.Float8E8M0FNU, sfb.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            c_ptr = make_ptr(cutlass.BFloat16, c_bf16.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            problem_mnkl = (
                cutlass.Int32(q.out_head_dim),
                cutlass.Int32(q.rows),
                cutlass.Int32(q.group_in_dim),
                cutlass.Int32(q.groups),
            )
            stream = cuda_driver.CUstream(torch.cuda.current_stream(target).cuda_stream)
            self.compiled_gemm(
                a_ptr,
                sfa_ptr,
                b_ptr,
                sfb_ptr,
                c_ptr,
                None,
                None,
                problem_mnkl,
                stream,
            )
            if q.quantize_output:
                self.out_kernel[(q.rows, q.groups, q.out_head_dim // 128)](
                    c_bf16,
                    out_fp8_or_bf16,
                    out_sf,
                    q.groups,
                    q.rows,
                    q.out_head_dim,
                )
            else:
                self.out_kernel[(q.rows, q.groups, q.out_head_dim // self.chunk_n)](
                    c_bf16,
                    out_fp8_or_bf16,
                    q.groups,
                    q.rows,
                    q.out_head_dim,
                    self.chunk_n,
                )


def low_latency_batched_wv_plan(query: LowLatencyFP8BatchedWvQuery, device, *, kernel_cache=None):
    resolved = torch.device(device)

    def compile_jobs(tactic, detected):
        backend, _ = tactic
        if backend in ("deep_gemm", "sm103_tcgen05_v2"):
            return ()
        return (
            CompileJob.create(
                "hyperflare_recipes.components.sm103_batched_wv:compile_batched_wv_programs",
                dict(query=LOW_LATENCY_BATCHED_WV_CONTRACT.encode_query(query)),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    return native_plan(
        contract=LOW_LATENCY_BATCHED_WV_CONTRACT,
        query=query,
        device=resolved,
        scratch_bytes=lambda tactic: 0,
        compile_jobs=compile_jobs,
        materialize=lambda tactic: PreparedLowLatencyFP8BatchedWv(
            query, tactic, resolved, kernel_cache=kernel_cache
        ),
    )


@torch.library.custom_op("flare::sm103_low_latency_batched_wv", mutates_args=("out", "out_sf"))
def _low_latency_batched_wv(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    wv_weight: torch.Tensor,
    wv_sf_f8: torch.Tensor,
    wv_sf_dg: torch.Tensor,
    out: torch.Tensor,
    out_sf: torch.Tensor | None,
    plan_handle: int,
) -> None:
    require_prepared(plan_from_handle(plan_handle), BATCHED_WV_COMPONENT, x_fp8.device).run(
        x_fp8,
        x_sf,
        wv_weight,
        wv_sf_f8,
        wv_sf_dg,
        out,
        out_sf,
    )


@_low_latency_batched_wv.register_fake
def _fake_low_latency_batched_wv(x_fp8, x_sf, wv_weight, wv_sf_f8, wv_sf_dg, out, out_sf, plan_handle):
    pass


class LowLatencyFP8BatchedWv:
    """Prepared SM103 batched Wv (L=8) dispatcher wrapping ``attn._wv_and_o_proj``."""

    def __init__(self, attn, rows_list, *, session, name: str, kernel_cache=None):
        self.attn = attn
        self.groups = int(attn.n_wv_group)
        self.out_head_dim = int(attn.o_head_dim)
        self.group_in_dim = int(attn.wv_group_dim)
        self.hidden_out = self.groups * self.out_head_dim
        device = attn.wv_weight.device
        sf_f8 = persistent_copy(
            batched_wv_weight_sf_to_f8_128x4(
                attn.wv_weight.sf,
                self.groups,
                self.out_head_dim,
                self.group_in_dim,
            )
        )
        # Store outside _parameters/_buffers so declared_views for --reuse-weights stays unchanged.
        attn.__dict__["_batched_wv_sf_f8"] = sf_f8
        record_numeric_tensor(sf_f8)
        self.wv_sf_f8 = sf_f8
        self._plans = {}
        requests = []
        eligible_rows = sorted({int(r) for r in rows_list if 1 <= int(r) <= BATCHED_WV_MAX_ROWS})
        for rows in eligible_rows:
            out_proj = attn.out_proj
            quantize_output = bool(
                hasattr(out_proj, "prefers_f8_128x4_scales")
                and rows in getattr(out_proj, "_plans", {})
            )
            query = LowLatencyFP8BatchedWvQuery(
                rows=rows,
                groups=self.groups,
                out_head_dim=self.out_head_dim,
                group_in_dim=self.group_in_dim,
                quantize_output=quantize_output,
            )
            op_plan = low_latency_batched_wv_plan(query, device, kernel_cache=kernel_cache)
            self._plans[rows] = op_plan

            def make_prepare(
                rows=rows,
                groups=self.groups,
                k=self.group_in_dim,
                n=self.out_head_dim,
                h=self.hidden_out,
                q_out=quantize_output,
            ):
                def prepare(state):
                    x_fp8 = torch.zeros((rows, groups, k), dtype=torch.float8_e4m3fn, device=device)
                    padded_m = (rows + 3) // 4 * 4
                    x_sf_raw = torch.full((groups, k // 128, padded_m), 0x7F7F7F7F, dtype=torch.int32, device=device)
                    x_sf = x_sf_raw.permute(2, 0, 1)[:rows]
                    if q_out:
                        out = torch.empty((rows, h), dtype=torch.float8_e4m3fn, device=device)
                        if state.backend == "deep_gemm":
                            out_sf = torch.empty_strided(
                                (rows, h // 128),
                                (1, ((rows * 4 + 15) // 16) * 16 // 4),
                                dtype=torch.int32,
                                device=device,
                            )
                        else:
                            out_sf = torch.empty((_f8_128x4_scale_int32_numel(rows, h),), dtype=torch.int32, device=device)
                    else:
                        out = torch.empty((rows, h), dtype=torch.bfloat16, device=device)
                        out_sf = None

                    def produce():
                        x_fp8.zero_()
                        x_sf_raw.fill_(0x7F7F7F7F)

                    return PreparedCall(
                        run=lambda: state.run(
                            x_fp8,
                            x_sf,
                            attn.wv_weight,
                            sf_f8,
                            attn.wv_weight.sf,
                            out,
                            out_sf,
                        ),
                        produce=produce,
                        output=out,
                        owners=(attn.wv_weight, attn.wv_weight.sf, sf_f8),
                    )

                return prepare

            prep = make_prepare()
            requests.append(op_plan.request(name=f"{name}.m{rows}", prepare_call=prep, benchmark_call=prep))
        if requests:
            declare(session, tuple(requests))

    def __call__(self, context, positions):
        attn = self.attn
        if (
            isinstance(context, tuple)
            and attn.use_fused_norm_rope_attn_rope_cast
            and attn.einsum_out_clamp_value is None
            and attn.use_fp8_einsum_output
        ):
            context_fp8, context_sf = context
            rows = context_fp8.shape[0]
            op_plan = self._plans.get(rows)
            if (
                op_plan is not None
                and context_fp8.ndim == 3
                and tuple(context_fp8.shape) == (rows, self.groups, self.group_in_dim)
                and context_fp8.dtype == torch.float8_e4m3fn
                and context_fp8.is_contiguous()
                and context_sf.ndim == 3
                and tuple(context_sf.shape) == (rows, self.groups, self.group_in_dim // 128)
                and context_sf.dtype == torch.int32
            ):
                state = require_prepared(op_plan, BATCHED_WV_COMPONENT, context_fp8.device)
                if state.query.quantize_output:
                    prefers_f8 = attn.out_proj.prefers_f8_128x4_scales(rows)
                    if state.backend == "deep_gemm" or prefers_f8:
                        wv_fp8 = torch.empty((rows, self.hidden_out), dtype=torch.float8_e4m3fn, device=context_fp8.device)
                        if state.backend == "deep_gemm":
                            sf_elem_bytes = 4
                            aligned_m = ((rows * sf_elem_bytes + 15) // 16) * 16 // sf_elem_bytes
                            wv_sf = torch.empty_strided(
                                (rows, self.hidden_out // 128),
                                (1, aligned_m),
                                dtype=torch.int32,
                                device=context_fp8.device,
                            )
                            _low_latency_batched_wv(
                                context_fp8,
                                context_sf,
                                attn.wv_weight,
                                self.wv_sf_f8,
                                attn.wv_weight.sf,
                                wv_fp8,
                                wv_sf,
                                op_plan.handle,
                            )
                            return attn.out_proj((wv_fp8, wv_sf))
                        wv_sf = torch.empty(
                            (_f8_128x4_scale_int32_numel(rows, self.hidden_out),),
                            dtype=torch.int32,
                            device=context_fp8.device,
                        )
                        _low_latency_batched_wv(
                            context_fp8,
                            context_sf,
                            attn.wv_weight,
                            self.wv_sf_f8,
                            attn.wv_weight.sf,
                            wv_fp8,
                            wv_sf,
                            op_plan.handle,
                        )
                        return attn.out_proj((wv_fp8, wv_sf.view(torch.uint8)))
                else:
                    wv_bf16 = torch.empty((rows, self.hidden_out), dtype=torch.bfloat16, device=context_fp8.device)
                    _low_latency_batched_wv(
                        context_fp8,
                        context_sf,
                        attn.wv_weight,
                        self.wv_sf_f8,
                        attn.wv_weight.sf,
                        wv_bf16,
                        None,
                        op_plan.handle,
                    )
                    return attn.out_proj(wv_bf16)
        return type(attn)._wv_and_o_proj(attn, context, positions)


def bind_sm103_batched_wv(attn, rows_list, *, session, name: str, kernel_cache=None):
    """Bind SM103 batched L=8 Swap-AB Wv onto a target or DFlash attention module."""
    rows = tuple(sorted({int(r) for r in rows_list if 1 <= int(r) <= BATCHED_WV_MAX_ROWS}))
    if not rows:
        return None
    wv = getattr(attn, "wv_weight", None)
    if (
        wv is None
        or not _is_sm103(wv.device)
        or not getattr(attn, "use_fused_norm_rope_attn_rope_cast", False)
        or not getattr(attn, "use_fp8_einsum_output", False)
        or getattr(attn, "einsum_out_clamp_value", None) is not None
        or wv.dtype != torch.float8_e4m3fn
        or not wv.is_contiguous()
        or getattr(wv, "sf", None) is None
        or wv.sf.dtype != torch.int32
        or int(attn.n_wv_group) * int(attn.o_head_dim) != int(attn.out_proj.input_size)
        or int(attn.o_head_dim) % 128 != 0
        or int(attn.wv_group_dim) % 128 != 0
    ):
        return None
    dispatcher = LowLatencyFP8BatchedWv(
        attn, rows, session=session, name=name, kernel_cache=kernel_cache
    )
    attn._wv_and_o_proj = dispatcher
    return dispatcher
