# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch 10-layer persistent SM120 cooperative decode megakernel for Nemotron-3.5-Parse.

Architecture (Nemotron-3.5-Parse, 10-layer NoPE GQA decoder):
  - ``hidden_size = 1024``, ``intermediate_size = 4096`` (exact erf-GELU), ``num_hidden_layers = 10``.
  - 16 Q heads, 8 KV heads, ``head_dim = 64``, no RoPE, no QK-Norm, ``scale = 1 / sqrt(64) = 0.125``.
  - All linear projections (``qkv``, ``out_proj``, ``fc1``, ``fc2``) include learned BF16 biases.
  - Pre-LN ``LayerNorm(eps=1e-5)`` with weight and bias (``layernorm_embedding``,
    ``self_attn_layer_norm``, ``final_layer_norm``, and final ``layer_norm``).
  - Supports BF16 and block-scaled MXFP8 (UE8M0, group=32, 128x4 swizzled scales) weights,
    BF16 and FP8 E4M3FN paged KV caches (``[num_pages, 128, 8, 64]``), and both ``W=1`` decode
    (``B=1..8``, ``T <= 8``) and ``W=2`` 1-step MTP verification (``B=1, 2, 4``, ``T = B * 2 <= 8``)
    with causal masking (``tok_kv_len = seq_len - q_len + w + 1``).

Cooperative grid portability:
  - Launched with ``CU_LAUNCH_ATTRIBUTE_COOPERATIVE`` and registered under
    ``COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS`` with ``min_compute_sms = 1``.
  - All barriers and grid-stride work loops read ``gridDim.x`` at runtime via
    ``cute.arch.grid_dim()[0]`` so a single compiled cubin executes accurately under any
    clamped CTA count from 1 up to resident cooperative capacity.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

import torch
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import red_add_global_f32, red_add_global_release_i32
from b12x._lib.intrinsics.conversion import cvt_f32_to_e4m3
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_cg_f32,
    ld_global_cg_v4_u32,
    ld_global_nc_evict_v8_u32,
    ld_global_nc_u8,
    ld_global_nc_v4_u32,
    ld_global_u32,
    st_global_f32,
    st_global_u8,
    st_global_u16,
    st_global_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.sync import spin_wait_global_ge_i32, st_global_release_i32
from b12x._lib.utils.device import (
    current_cuda_stream,
    get_active_sm_count,
    require_min_compute_sms,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _e4m3x4_scaled_to_bf16x2x2_sm120,
    _f8_128x4_offset,
    _ue8m0_to_bf16x2_sm120,
)
from b12x.quantization.mxfp8._fused_act_mxfp8 import (
    _pack_f32x2_to_bf16x2_exact,
    _shfl_xor_f32,
    _unpack_bf16x2_to_f32x2,
)

# Nemotron-3.5-Parse decoder constants
HIDDEN = 1024
INTER = 4096
NUM_LAYERS = 10
Q_HEADS = 16
KV_HEADS = 8
HEAD_DIM = 64
Q_DIM = 1024
KV_DIM = 512
QKV_OUT = 2048
PAGE_TOKENS = 128
VOCAB_SIZE = 72512
LN_EPS = 1e-5
ATTN_SCALE = 0.125          # 1 / sqrt(64)
EMBED_SCALE = 32.0          # sqrt(1024)
LOG2E = 1.4426950408889634
INV_SQRT2 = 0.7071067811865475

# Serving cutoff (total tokens T = B * W) for routing decode/verify to the persistent megakernel.
MEGAKERNEL_SERVE_MAX_TOKENS = 8
MEGAKERNEL_MIN_COMPUTE_SMS = 1
COOPERATIVE_GRID_POLICY = "clamp_largest_axis"

# Per-layer byte strides for stacked weights
NORM_BYTES = HIDDEN * 2                        # 2,048 B
W_QKV_BYTES_BF16 = QKV_OUT * HIDDEN * 2       # 4,194,304 B
W_QKV_BYTES_F8 = QKV_OUT * HIDDEN             # 2,097,152 B
S_QKV_BYTES = QKV_OUT * (HIDDEN // 32)        # 65,536 B
B_QKV_BYTES = QKV_OUT * 2                      # 4,096 B

W_O_BYTES_BF16 = HIDDEN * HIDDEN * 2           # 2,097,152 B
W_O_BYTES_F8 = HIDDEN * HIDDEN                 # 1,048,576 B
S_O_BYTES = HIDDEN * (HIDDEN // 32)            # 32,768 B
B_O_BYTES = HIDDEN * 2                         # 2,048 B

W_FC1_BYTES_BF16 = INTER * HIDDEN * 2          # 8,388,608 B
W_FC1_BYTES_F8 = INTER * HIDDEN                # 4,194,304 B
S_FC1_BYTES = INTER * (HIDDEN // 32)           # 131,072 B
B_FC1_BYTES = INTER * 2                        # 8,192 B

W_FC2_BYTES_BF16 = HIDDEN * INTER * 2          # 8,388,608 B
W_FC2_BYTES_F8 = HIDDEN * INTER                # 4,194,304 B
S_FC2_BYTES = HIDDEN * (INTER // 32)           # 131,072 B
B_FC2_BYTES = HIDDEN * 2                       # 2,048 B

_LOCK = threading.Lock()
_CACHE: dict[tuple, object] = {}


# ---------------------------------------------------------------------------
# Extra PTX helpers (SM120a Blackwell)
# ---------------------------------------------------------------------------


@dsl_user_op
def _fast_exp2_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fast_rcp_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_to_bf16_bits(val: Float32, *, loc=None, ip=None) -> Uint16:
    return Uint16(
        llvm.inline_asm(
            T.i16(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16.f32 $0, $1;",
            "=h,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x4_to_bf16x2x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 lo_b, hi_b, h0, h1, h2, h3;
            .reg .b32 r0, r1;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 {lo_b, hi_b}, $2;
            cvt.rn.f16x2.e4m3x2 r0, lo_b;
            cvt.rn.f16x2.e4m3x2 r1, hi_b;
            mov.b32 {h0, h1}, r0;
            mov.b32 {h2, h3}, r1;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def ld_global_cg_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.u32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cg_v2_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def ld_global_cg_v2_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def st_global_v2_f32(addr: Int64, a: Float32, b: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_nc_u16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 h; .reg .u32 u; ld.global.nc.u16 h, [$1]; cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_acquire_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _gelu_exact_f32(x: Float32) -> Float32:
    """Exact erf-GELU: 0.5 * x * (1 + erf(x / sqrt(2))), A&S 7.1.26 (error < 1.5e-7)."""
    z = x * Float32(INV_SQRT2)
    az = z
    if az < Float32(0.0):
        az = -az
    t = _fast_rcp_f32(Float32(1.0) + Float32(0.3275911) * az)
    poly = t * (
        Float32(0.254829592)
        + t * (
            Float32(-0.284496736)
            + t * (
                Float32(1.421413741)
                + t * (Float32(-1.453152027) + t * Float32(1.061405429))
            )
        )
    )
    erfa = Float32(1.0) - poly * cute.math.exp(-az * az, fastmath=False)
    erf_z = erfa if z >= Float32(0.0) else -erfa
    return Float32(0.5) * x * (Float32(1.0) + erf_z)


# ---------------------------------------------------------------------------
# Stacked 10-layer decoder weights & scratch layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StackedNemotron10LWeights:
    """Contiguous stacked 10-layer decoder weights for single-launch persistent decode/verify."""

    is_mxfp8: bool
    # Entry & exit norms (each [1024] BF16)
    ln_emb_w: torch.Tensor
    ln_emb_b: torch.Tensor
    final_ln_w: torch.Tensor
    final_ln_b: torch.Tensor
    # Per-layer norms (each [10, 1024] BF16)
    ln1_w_all: torch.Tensor
    ln1_b_all: torch.Tensor
    ln2_w_all: torch.Tensor
    ln2_b_all: torch.Tensor
    # Per-layer linear weights & biases
    w_qkv_all: torch.Tensor
    s_qkv_all: torch.Tensor | None
    b_qkv_all: torch.Tensor
    w_o_all: torch.Tensor
    s_o_all: torch.Tensor | None
    b_o_all: torch.Tensor
    w_fc1_all: torch.Tensor
    s_fc1_all: torch.Tensor | None
    b_fc1_all: torch.Tensor
    w_fc2_all: torch.Tensor
    s_fc2_all: torch.Tensor | None
    b_fc2_all: torch.Tensor

    @classmethod
    def build(cls, layers: tuple, ln_emb_w, ln_emb_b, final_ln_w, final_ln_b) -> StackedNemotron10LWeights:
        assert len(layers) == NUM_LAYERS
        is_mxfp8 = isinstance(layers[0].qkv_proj, MXFP8LinearWeight)

        def _stack_w(attr: str):
            ws = [getattr(ly, attr) for ly in layers]
            if is_mxfp8:
                w = torch.stack([x.weight.view(torch.uint8).contiguous() for x in ws], dim=0).contiguous()
                s = torch.stack([x.scales.view(torch.uint8).contiguous() for x in ws], dim=0).contiguous()
                return w, s
            return torch.stack([x.contiguous() for x in ws], dim=0).contiguous(), None

        w_qkv, s_qkv = _stack_w("qkv_proj")
        w_o, s_o = _stack_w("out_proj")
        w_fc1, s_fc1 = _stack_w("fc1")
        w_fc2, s_fc2 = _stack_w("fc2")

        return cls(
            is_mxfp8=is_mxfp8,
            ln_emb_w=ln_emb_w.contiguous(),
            ln_emb_b=ln_emb_b.contiguous(),
            final_ln_w=final_ln_w.contiguous(),
            final_ln_b=final_ln_b.contiguous(),
            ln1_w_all=torch.stack([ly.self_attn_ln_w for ly in layers], dim=0).contiguous(),
            ln1_b_all=torch.stack([ly.self_attn_ln_b for ly in layers], dim=0).contiguous(),
            ln2_w_all=torch.stack([ly.final_ln_w for ly in layers], dim=0).contiguous(),
            ln2_b_all=torch.stack([ly.final_ln_b for ly in layers], dim=0).contiguous(),
            w_qkv_all=w_qkv,
            s_qkv_all=s_qkv,
            b_qkv_all=torch.stack([ly.qkv_bias for ly in layers], dim=0).contiguous(),
            w_o_all=w_o,
            s_o_all=s_o,
            b_o_all=torch.stack([ly.out_bias for ly in layers], dim=0).contiguous(),
            w_fc1_all=w_fc1,
            s_fc1_all=s_fc1,
            b_fc1_all=torch.stack([ly.fc1_bias for ly in layers], dim=0).contiguous(),
            w_fc2_all=w_fc2,
            s_fc2_all=s_fc2,
            b_fc2_all=torch.stack([ly.fc2_bias for ly in layers], dim=0).contiguous(),
        )


def _compiled_cu_function_handle(compiled: object) -> int:
    from b12x._lib.utils.dsmem import _resolve_cu_function

    func = _resolve_cu_function(compiled)
    return int(func) if func is not None else 0


_BLOCKS_PER_SM_CACHE: dict[int, int] = {}
_DEFAULT_CTAS_CACHE: dict[tuple[int, int], int] = {}


def _compiled_blocks_per_sm(compiled: object, *, block_threads: int = 128) -> int:
    cache_key = id(compiled)
    cached = _BLOCKS_PER_SM_CACHE.get(cache_key)
    if cached is not None:
        return cached
    fn_handle = _compiled_cu_function_handle(compiled)
    if fn_handle <= 0:
        return 0
    err, blocks_per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        cuda.CUfunction(fn_handle),
        int(block_threads),
        0,
    )
    if err != cuda.CUresult.CUDA_SUCCESS or int(blocks_per_sm) <= 0:
        return 0
    result = int(blocks_per_sm)
    _BLOCKS_PER_SM_CACHE[cache_key] = result
    return result


def _validate_megakernel_active_sms(
    device: torch.device,
    total_ctas: int,
    *,
    stream: cuda.CUstream | None = None,
    compiled: object | None = None,
    blocks_per_sm: int | None = None,
) -> int:
    """Validate active SM residency before cooperative launch without pinning capture to full SMs."""
    from b12x._lib.utils import device as b12x_device

    if getattr(b12x_device, "_compile_only_launches_active", lambda: False)():
        return 1
    bps = blocks_per_sm
    if bps is None and compiled is not None:
        bps = _compiled_blocks_per_sm(compiled, block_threads=128)
    resolved_bps = max(1, int(bps) if bps is not None and int(bps) > 0 else 1)
    required_sms = max(
        int(MEGAKERNEL_MIN_COMPUTE_SMS),
        (int(total_ctas) + resolved_bps - 1) // resolved_bps,
    )
    active_sms = int(get_active_sm_count(device, stream=stream))
    if required_sms > active_sms:
        raise ValueError(
            f"NemotronParseDecodeMegakernel requires {required_sms} co-resident SMs "
            f"(grid={total_ctas}, blocks_per_sm={resolved_bps}), "
            f"but active SM partition exposes {active_sms}"
        )
    require_min_compute_sms(
        int(MEGAKERNEL_MIN_COMPUTE_SMS),
        device=device,
        stream=stream,
        owner="NemotronParseDecodeMegakernel",
    )
    return required_sms


def _record_megakernel_cooperative_capture(
    compiled: object,
    total_ctas: int,
    *,
    min_compute_sms: int = MEGAKERNEL_MIN_COMPUTE_SMS,
    blocks_per_sm: int | None = None,
    stream: cuda.CUstream | None = None,
) -> None:
    """Record cooperative grid-clamping policy and minimum SM floor during CUDA graph capture."""
    from b12x._lib.utils import device as b12x_device

    min_sms_local = getattr(b12x_device, "_CAPTURE_MIN_COMPUTE_SMS_LOCAL", None)
    min_sms_active = bool(getattr(min_sms_local, "stack", None))
    record_policy = None
    policy_active = False
    binding_active = False
    record_capture = None
    try:
        from ignition.runtime_patches import static_triton as _static_triton

        policy_local = getattr(_static_triton, "_CAPTURE_COOPERATIVE_POLICIES_LOCAL", None)
        policy_active = bool(getattr(policy_local, "stack", None))
        binding_active = getattr(
            _static_triton, "_has_active_kernel_sm_binding_tracker", lambda: False
        )()
        record_policy = getattr(_static_triton, "record_cooperative_grid_policy", None)
        record_capture = getattr(_static_triton, "record_cooperative_kernel_capture", None)
    except ImportError:
        pass
    can_record_policy = (policy_active and callable(record_policy)) or (
        binding_active and callable(record_capture)
    )
    if not min_sms_active and not can_record_policy:
        return
    if binding_active and callable(record_capture):
        fn_handle = _compiled_cu_function_handle(compiled)
        if fn_handle <= 0:
            raise ValueError(f"cooperative function handle must be a positive integer, got {fn_handle!r}")
        record_capture(
            fn_handle,
            policy=COOPERATIVE_GRID_POLICY,
            min_compute_sms=int(min_compute_sms),
            total_ctas=int(total_ctas),
            blocks_per_sm=blocks_per_sm,
            stream=stream,
        )
    elif policy_active and callable(record_policy):
        fn_handle = _compiled_cu_function_handle(compiled)
        if fn_handle <= 0:
            raise ValueError(f"cooperative function handle must be a positive integer, got {fn_handle!r}")
        record_policy(fn_handle, COOPERATIVE_GRID_POLICY)
        if min_sms_active:
            b12x_device.record_min_compute_sms(int(min_compute_sms))
    elif min_sms_active:
        bps = blocks_per_sm if blocks_per_sm is not None else _compiled_blocks_per_sm(compiled)
        if bps <= 0:
            raise RuntimeError(f"cooperative decode megakernel has invalid occupancy blocks_per_sm={bps}")
        required_sms = (int(total_ctas) + bps - 1) // bps
        b12x_device.record_min_compute_sms(required_sms)


def optimal_num_ctas(
    device: torch.device,
    compiled: object | None = None,
    *,
    stream: object | None = None,
) -> int:
    """Size the cooperative grid to resident capacity on the active SM partition (up to 2 CTAs/SM)."""
    active_sms = max(1, int(get_active_sm_count(device, stream=stream)))
    bps = 2
    if compiled is not None:
        queried = _compiled_blocks_per_sm(compiled, block_threads=128)
        if queried > 0:
            bps = min(2, queried)
    return max(1, active_sms * bps)


def attention_splits_for_batch(batch_size: int) -> int:
    if batch_size <= 2:
        return 32
    if batch_size <= 4:
        return 16
    return 8


def megakernel_scratch_layout(batch_size: int, width: int) -> dict[str, int]:
    """256-byte-aligned byte offsets inside the single persistent uint8 scratch buffer."""
    total_tokens = batch_size * width
    splits = attention_splits_for_batch(batch_size)
    off = 0

    def alloc(nbytes: int) -> int:
        nonlocal off
        off = (off + 255) & ~255
        cur = off
        off += nbytes
        return cur

    # 3-slot ring barrier [0..2] + persisted next slot [3]
    barrier = alloc(16)
    res_buf = alloc(total_tokens * HIDDEN * 2)
    res_tmp = alloc(total_tokens * HIDDEN * 2)
    q_buf = alloc(total_tokens * Q_DIM * 2)
    attn_out_in = alloc(total_tokens * Q_DIM * 2)
    act_buf = alloc(total_tokens * INTER * 2)
    o_fp32 = alloc(total_tokens * HIDDEN * 4)
    down_fp32 = alloc(total_tokens * HIDDEN * 4)
    split_o = alloc(total_tokens * Q_HEADS * splits * HEAD_DIM * 4)
    split_ml = alloc(total_tokens * Q_HEADS * splits * 2 * 4)
    return {
        "barrier": barrier,
        "res_buf": res_buf,
        "res_tmp": res_tmp,
        "q_buf": q_buf,
        "attn_out_in": attn_out_in,
        "act_buf": act_buf,
        "o_fp32": o_fp32,
        "down_fp32": down_fp32,
        "split_o": split_o,
        "split_ml": split_ml,
        "splits": splits,
        "total_bytes": (off + 255) & ~255,
    }


# ---------------------------------------------------------------------------
# Persistent 10-Layer SM120 Cooperative Decode / Verify Megakernel
# ---------------------------------------------------------------------------


class _PersistentNemotronDecodeMegakernel10L:
    def __init__(
        self,
        batch_size: int,
        width: int,
        is_mxfp8: bool,
        kv_fp8: bool,
        page_table_stride: int,
    ):
        self.batch_size = int(batch_size)
        self.width = int(width)
        self.total_tokens = int(batch_size * width)
        self.is_mxfp8 = bool(is_mxfp8)
        self.kv_fp8 = bool(kv_fp8)
        self.page_table_stride = int(page_table_stride)
        self.layout = megakernel_scratch_layout(self.batch_size, self.width)
        self.splits = int(self.layout["splits"])
        self.o_split_k = 2       # 64 N-tiles * 2 = 128 CTAs (K=1024 -> 512 K/split = 4 warps * 128)
        self.fc2_split_k = 4     # 64 N-tiles * 4 = 256 CTAs (K=4096 -> 1024 K/split = 4 warps * 256)

    @cute.jit
    def _grid_barrier(self, bar_addr: Int64, bar_slot: Int32, bid: Int32, tid: Int32, gdim: Int32) -> Int32:
        """Race-free 3-slot ring cooperative grid barrier sized from runtime gridDim.x."""
        cute.arch.sync_threads()
        if tid == Int32(0):
            cur = bar_addr + Int64(bar_slot) * Int64(4)
            red_add_global_release_i32(cur, Int32(1))
            spin_wait_global_ge_i32(cur, gdim)
            if bid == Int32(0):
                prev_slot = bar_slot + Int32(2)
                if prev_slot >= Int32(3):
                    prev_slot = prev_slot - Int32(3)
                st_global_release_i32(bar_addr + Int64(prev_slot) * Int64(4), Int32(0))
        cute.arch.sync_threads()
        nxt = bar_slot + Int32(1)
        if nxt >= Int32(3):
            nxt = Int32(0)
        return nxt

    @cute.jit
    def _layernorm_reg8(self, vals, w_ptr: Int64, b_ptr: Int64, warp_smem, tid: Int32, warp: Int32, lane: Int32):
        """Exact two-pass LayerNorm(1024, eps=1e-5) on 8 regs/thread across 4 warps -> BF16x2x4 tuple."""
        s = Float32(0.0)
        for i in cutlass.range_constexpr(8):
            s = s + vals[i]
        for off in (16, 8, 4, 2, 1):
            s = s + _shfl_xor_f32(s, Int32(off))
        if lane == Int32(0):
            warp_smem[warp] = s
        cute.arch.sync_threads()
        mean = (warp_smem[0] + warp_smem[1] + warp_smem[2] + warp_smem[3]) * Float32(1.0 / 1024.0)

        var_s = Float32(0.0)
        for i in cutlass.range_constexpr(8):
            d = vals[i] - mean
            var_s = var_s + d * d
        for off in (16, 8, 4, 2, 1):
            var_s = var_s + _shfl_xor_f32(var_s, Int32(off))
        if lane == Int32(0):
            warp_smem[Int32(4) + warp] = var_s
        cute.arch.sync_threads()
        var = (warp_smem[4] + warp_smem[5] + warp_smem[6] + warp_smem[7]) * Float32(1.0 / 1024.0)
        inv_std = cute.math.rsqrt(var + Float32(LN_EPS), fastmath=False)

        w0, w1, w2, w3 = ld_global_nc_v4_u32(w_ptr + Int64(tid * 16))
        b0, b1, b2, b3 = ld_global_nc_v4_u32(b_ptr + Int64(tid * 16))
        w_p = (w0, w1, w2, w3)
        b_p = (b0, b1, b2, b3)
        out_p = cute.make_rmem_tensor((4,), Uint32)
        for i in cutlass.range_constexpr(4):
            g0, g1 = _unpack_bf16x2_to_f32x2(w_p[i])
            bt0, bt1 = _unpack_bf16x2_to_f32x2(b_p[i])
            y0 = (vals[2 * i] - mean) * inv_std * g0 + bt0
            y1 = (vals[2 * i + 1] - mean) * inv_std * g1 + bt1
            out_p[i] = _pack_f32x2_to_bf16x2_exact(y0, y1)
        return out_p[0], out_p[1], out_p[2], out_p[3]

    @cute.jit
    def _embed_and_layer0_ln_into_smem(
        self,
        tok_ids_base: Int64,
        emb_w_base: Int64,
        ln_emb_w: Int64,
        ln_emb_b: Int64,
        ln0_w: Int64,
        ln0_b: Int64,
        res_base: Int64,
        xn_smem,
        warp_smem,
        bid: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        gdim: Int32,
    ):
        """Zero-barrier entry: embed[id]*32 -> layernorm_embedding -> res_base & Layer 0 LN -> xn_smem."""
        vals = cute.make_rmem_tensor((8,), Float32)
        for tok in cutlass.range_constexpr(self.total_tokens):
            tid_val = _ld_global_nc_i64(tok_ids_base + Int64(tok * 8))
            if tid_val < Int64(0):
                tid_val = Int64(0)
            if tid_val >= Int64(VOCAB_SIZE):
                tid_val = Int64(VOCAB_SIZE - 1)
            e_off = emb_w_base + tid_val * Int64(HIDDEN * 2) + Int64(tid * 16)
            e0, e1, e2, e3 = ld_global_nc_v4_u32(e_off)
            e_p = (e0, e1, e2, e3)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(e_p[i])
                vals[2 * i] = a0 * Float32(EMBED_SCALE)
                vals[2 * i + 1] = a1 * Float32(EMBED_SCALE)

            # 1) layernorm_embedding (eps=1e-5) -> rounded BF16 residual
            r0, r1, r2, r3 = self._layernorm_reg8(vals, ln_emb_w, ln_emb_b, warp_smem, tid, warp, lane)
            if (Int32(tok) % gdim) == bid:
                st_global_v4_u32(res_base + Int64(tok) * Int64(HIDDEN * 2) + Int64(tid * 16), r0, r1, r2, r3)

            # 2) Unpack BF16 residual back to FP32 and compute Layer 0 self_attn_layer_norm into xn_smem
            r_p = (r0, r1, r2, r3)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                vals[2 * i] = a0
                vals[2 * i + 1] = a1
            n0, n1, n2, n3 = self._layernorm_reg8(vals, ln0_w, ln0_b, warp_smem, tid, warp, lane)
            sm_row = Int32(tok * 512) + tid * Int32(4)
            xn_smem[sm_row + Int32(0)] = n0
            xn_smem[sm_row + Int32(1)] = n1
            xn_smem[sm_row + Int32(2)] = n2
            xn_smem[sm_row + Int32(3)] = n3
            cute.arch.sync_threads()

    @cute.jit
    def _res_add_layernorm_into_smem(
        self,
        res_base: Int64,
        res_tmp_base: Int64,
        upd_fp32_base: Int64,
        upd_bias_ptr: Int64,
        ln_w_ptr: Int64,
        ln_b_ptr: Int64,
        xn_smem,
        warp_smem,
        bid: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        gdim: Int32,
    ):
        """In-SMEM residual + BF16(upd_fp32 + upd_bias) -> res_tmp & LayerNorm(1024, 1e-5) -> xn_smem."""
        vals = cute.make_rmem_tensor((8,), Float32)
        ub0, ub1, ub2, ub3 = ld_global_nc_v4_u32(upd_bias_ptr + Int64(tid * 16))
        ub_p = (ub0, ub1, ub2, ub3)
        for tok in cutlass.range_constexpr(self.total_tokens):
            r_off = Int64(tok) * Int64(HIDDEN * 2) + Int64(tid * 16)
            u_off = upd_fp32_base + Int64(tok) * Int64(HIDDEN * 4) + Int64(tid * 32)
            r0, r1, r2, r3 = ld_global_cg_v4_u32(res_base + r_off)
            r_p = (r0, r1, r2, r3)
            rt_p = cute.make_rmem_tensor((4,), Uint32)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                b0, b1 = _unpack_bf16x2_to_f32x2(ub_p[i])
                d0 = ld_global_cg_f32(u_off + Int64(i * 8)) + b0
                d1 = ld_global_cg_f32(u_off + Int64(i * 8 + 4)) + b1
                pk = _pack_f32x2_to_bf16x2_exact(a0 + Float32(BFloat16(d0)), a1 + Float32(BFloat16(d1)))
                rt_p[i] = pk
                v0, v1 = _unpack_bf16x2_to_f32x2(pk)
                vals[2 * i] = v0
                vals[2 * i + 1] = v1
            if (Int32(tok) % gdim) == bid:
                st_global_v4_u32(res_tmp_base + r_off, rt_p[0], rt_p[1], rt_p[2], rt_p[3])
            n0, n1, n2, n3 = self._layernorm_reg8(vals, ln_w_ptr, ln_b_ptr, warp_smem, tid, warp, lane)
            sm_row = Int32(tok * 512) + tid * Int32(4)
            xn_smem[sm_row + Int32(0)] = n0
            xn_smem[sm_row + Int32(1)] = n1
            xn_smem[sm_row + Int32(2)] = n2
            xn_smem[sm_row + Int32(3)] = n3
            cute.arch.sync_threads()

    @cute.jit
    def _commit_res_and_zero_upd(
        self, res_base: Int64, res_tmp_base: Int64, upd_fp32_base: Int64, bid: Int32, tid: Int32, gdim: Int32
    ):
        tok_c = bid
        while tok_c < Int32(self.total_tokens):
            r_off = Int64(tok_c) * Int64(HIDDEN * 2) + Int64(tid * 16)
            v0, v1, v2, v3 = ld_global_cg_v4_u32(res_tmp_base + r_off)
            st_global_v4_u32(res_base + r_off, v0, v1, v2, v3)
            u_off = upd_fp32_base + Int64(tok_c) * Int64(HIDDEN * 4) + Int64(tid * 32)
            for i in cutlass.range_constexpr(8):
                st_global_f32(u_off + Int64(i * 4), Float32(0.0))
            tok_c = tok_c + gdim

    @cute.jit
    def _mma_k1024_smem(
        self,
        xn_smem,
        w_base: Int64,
        s_base: Int64,
        row_a: Int32,
        row_b: Int32,
        warp: Int32,
        group: Int32,
        quad: Int32,
        acc,
    ):
        """Accumulate K=1024 (2 chunks of 128 per warp x 4 warps) reading x from SMEM."""
        tok = cutlass.min(group, Int32(self.total_tokens - 1))
        sm_tok_base = tok * Int32(512)
        for step in cutlass.range_constexpr(2):
            chunk128 = warp * Int32(2) + Int32(step)
            k_col = chunk128 * Int32(128) + quad * Int32(32)
            sm_k = sm_tok_base + (k_col >> Int32(1))

            if cutlass.const_expr(self.is_mxfp8):
                g = chunk128 * Int32(4) + quad
                w_off = Int64(k_col)
                pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7 = ld_global_nc_evict_v8_u32(
                    w_base + Int64(row_a) * Int64(HIDDEN) + w_off
                )
                pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7 = ld_global_nc_evict_v8_u32(
                    w_base + Int64(row_b) * Int64(HIDDEN) + w_off
                )
                sa = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_a, g, 8))))
                sb = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_b, g, 8))))
                pa_w = (pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7)
                pb_w = (pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
                for qtr in cutlass.range_constexpr(4):
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2], sa)
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2 + 1], sa)
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2], sb)
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2 + 1], sb)
                    s_idx = sm_k + Int32(qtr * 4)
                    x0 = xn_smem[s_idx]
                    x1 = xn_smem[s_idx + Int32(1)]
                    x2 = xn_smem[s_idx + Int32(2)]
                    x3 = xn_smem[s_idx + Int32(3)]
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        acc[0], acc[1], acc[2], acc[3], wa0, wb0, wa1, wb1, x0, x1
                    )
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3
                    )
                    acc[0], acc[1], acc[2], acc[3] = c0, c1, c2, c3
            else:
                ra_base = w_base + (Int64(row_a) * Int64(HIDDEN) + Int64(k_col)) * Int64(2)
                rb_base = w_base + (Int64(row_b) * Int64(HIDDEN) + Int64(k_col)) * Int64(2)
                for qtr in cutlass.range_constexpr(4):
                    q_bytes = Int64(qtr * 16)
                    wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(ra_base + q_bytes)
                    wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32(rb_base + q_bytes)
                    s_idx = sm_k + Int32(qtr * 4)
                    x0 = xn_smem[s_idx]
                    x1 = xn_smem[s_idx + Int32(1)]
                    x2 = xn_smem[s_idx + Int32(2)]
                    x3 = xn_smem[s_idx + Int32(3)]
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        acc[0], acc[1], acc[2], acc[3], wa0, wb0, wa1, wb1, x0, x1
                    )
                    c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                        c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3
                    )
                    acc[0], acc[1], acc[2], acc[3] = c0, c1, c2, c3

    @cute.jit
    def _mma_k128_gmem(
        self,
        x_base: Int64,
        w_base: Int64,
        s_base: Int64,
        row_a: Int32,
        row_b: Int32,
        chunk128: Int32,
        group: Int32,
        quad: Int32,
        acc,
        k_dim: cutlass.Constexpr[int],
        k_tiles: cutlass.Constexpr[int],
    ):
        """Accumulate 1 chunk of 128 K-elements reading x from L2/GMEM."""
        k_col = chunk128 * Int32(128) + quad * Int32(32)
        tok = cutlass.min(group, Int32(self.total_tokens - 1))
        x_tok_base = x_base + (Int64(tok) * Int64(k_dim) + Int64(k_col)) * Int64(2)

        if cutlass.const_expr(self.is_mxfp8):
            g = chunk128 * Int32(4) + quad
            w_off = Int64(k_col)
            pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7 = ld_global_nc_evict_v8_u32(
                w_base + Int64(row_a) * Int64(k_dim) + w_off
            )
            pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7 = ld_global_nc_evict_v8_u32(
                w_base + Int64(row_b) * Int64(k_dim) + w_off
            )
            sa = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_a, g, k_tiles))))
            sb = _ue8m0_to_bf16x2_sm120(Uint32(ld_global_nc_u8(s_base + _f8_128x4_offset(row_b, g, k_tiles))))
            pa_w = (pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7)
            pb_w = (pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7)
            for qtr in cutlass.range_constexpr(4):
                wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2], sa)
                wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa_w[qtr * 2 + 1], sa)
                wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2], sb)
                wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb_w[qtr * 2 + 1], sb)
                x0, x1, x2, x3 = ld_global_cg_v4_u32(x_tok_base + Int64(qtr * 16))
                c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                    acc[0], acc[1], acc[2], acc[3], wa0, wb0, wa1, wb1, x0, x1
                )
                c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                    c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3
                )
                acc[0], acc[1], acc[2], acc[3] = c0, c1, c2, c3
        else:
            ra_base = w_base + (Int64(row_a) * Int64(k_dim) + Int64(k_col)) * Int64(2)
            rb_base = w_base + (Int64(row_b) * Int64(k_dim) + Int64(k_col)) * Int64(2)
            for qtr in cutlass.range_constexpr(4):
                q_bytes = Int64(qtr * 16)
                wa0, wa1, wa2, wa3 = ld_global_nc_v4_u32(ra_base + q_bytes)
                wb0, wb1, wb2, wb3 = ld_global_nc_v4_u32(rb_base + q_bytes)
                x0, x1, x2, x3 = ld_global_cg_v4_u32(x_tok_base + q_bytes)
                c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                    acc[0], acc[1], acc[2], acc[3], wa0, wb0, wa1, wb1, x0, x1
                )
                c0, c1, c2, c3 = bf16_mma_m16n8k16_f32(
                    c0, c1, c2, c3, wa2, wb2, wa3, wb3, x2, x3
                )
                acc[0], acc[1], acc[2], acc[3] = c0, c1, c2, c3

    @cute.jit
    def _reduce_4warps_smem(self, acc, warp: Int32, lane: Int32, red_smem):
        if warp > Int32(0):
            base = (warp - Int32(1)) * Int32(128) + lane * Int32(4)
            red_smem[base] = acc[0]
            red_smem[base + Int32(1)] = acc[1]
            red_smem[base + Int32(2)] = acc[2]
            red_smem[base + Int32(3)] = acc[3]
        cute.arch.sync_threads()
        v0, v1, v2, v3 = acc[0], acc[1], acc[2], acc[3]
        if warp == Int32(0):
            for w in cutlass.range_constexpr(3):
                base = Int32(w * 128) + lane * Int32(4)
                v0 = v0 + red_smem[base]
                v1 = v1 + red_smem[base + Int32(1)]
                v2 = v2 + red_smem[base + Int32(2)]
                v3 = v3 + red_smem[base + Int32(3)]
        cute.arch.sync_threads()
        return v0, v1, v2, v3

    @cute.jit
    def __call__(
        self,
        token_ids: cute.Pointer,
        sample_indices: cute.Pointer,
        out_hidden: cute.Pointer,
        slots: cute.Pointer,
        page_table: cute.Pointer,
        lengths: cute.Pointer,
        query_start_loc: cute.Pointer,
        live_counts: cute.Pointer,
        embed_w: cute.Pointer,
        ln_emb_w: cute.Pointer,
        ln_emb_b: cute.Pointer,
        final_ln_w: cute.Pointer,
        final_ln_b: cute.Pointer,
        ln1_w_all: cute.Pointer,
        ln1_b_all: cute.Pointer,
        ln2_w_all: cute.Pointer,
        ln2_b_all: cute.Pointer,
        w_qkv_all: cute.Pointer,
        s_qkv_all: cute.Pointer,
        b_qkv_all: cute.Pointer,
        w_o_all: cute.Pointer,
        s_o_all: cute.Pointer,
        b_o_all: cute.Pointer,
        w_fc1_all: cute.Pointer,
        s_fc1_all: cute.Pointer,
        b_fc1_all: cute.Pointer,
        w_fc2_all: cute.Pointer,
        s_fc2_all: cute.Pointer,
        b_fc2_all: cute.Pointer,
        scratch: cute.Pointer,
        k0: cute.Pointer, k1: cute.Pointer, k2: cute.Pointer, k3: cute.Pointer, k4: cute.Pointer,
        k5: cute.Pointer, k6: cute.Pointer, k7: cute.Pointer, k8: cute.Pointer, k9: cute.Pointer,
        v0: cute.Pointer, v1: cute.Pointer, v2: cute.Pointer, v3: cute.Pointer, v4: cute.Pointer,
        v5: cute.Pointer, v6: cute.Pointer, v7: cute.Pointer, v8: cute.Pointer, v9: cute.Pointer,
        num_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            token_ids, sample_indices, out_hidden, slots, page_table, lengths, query_start_loc, live_counts,
            embed_w, ln_emb_w, ln_emb_b, final_ln_w, final_ln_b,
            ln1_w_all, ln1_b_all, ln2_w_all, ln2_b_all,
            w_qkv_all, s_qkv_all, b_qkv_all,
            w_o_all, s_o_all, b_o_all,
            w_fc1_all, s_fc1_all, b_fc1_all,
            w_fc2_all, s_fc2_all, b_fc2_all,
            scratch,
            k0, k1, k2, k3, k4, k5, k6, k7, k8, k9,
            v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
        ).launch(grid=(num_ctas, 1, 1), block=(128, 1, 1), stream=stream, cooperative=True, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        token_ids: cute.Pointer,
        sample_indices: cute.Pointer,
        out_hidden: cute.Pointer,
        slots: cute.Pointer,
        page_table: cute.Pointer,
        lengths: cute.Pointer,
        query_start_loc: cute.Pointer,
        live_counts: cute.Pointer,
        embed_w: cute.Pointer,
        ln_emb_w: cute.Pointer,
        ln_emb_b: cute.Pointer,
        final_ln_w: cute.Pointer,
        final_ln_b: cute.Pointer,
        ln1_w_all: cute.Pointer,
        ln1_b_all: cute.Pointer,
        ln2_w_all: cute.Pointer,
        ln2_b_all: cute.Pointer,
        w_qkv_all: cute.Pointer,
        s_qkv_all: cute.Pointer,
        b_qkv_all: cute.Pointer,
        w_o_all: cute.Pointer,
        s_o_all: cute.Pointer,
        b_o_all: cute.Pointer,
        w_fc1_all: cute.Pointer,
        s_fc1_all: cute.Pointer,
        b_fc1_all: cute.Pointer,
        w_fc2_all: cute.Pointer,
        s_fc2_all: cute.Pointer,
        b_fc2_all: cute.Pointer,
        scratch: cute.Pointer,
        k0: cute.Pointer, k1: cute.Pointer, k2: cute.Pointer, k3: cute.Pointer, k4: cute.Pointer,
        k5: cute.Pointer, k6: cute.Pointer, k7: cute.Pointer, k8: cute.Pointer, k9: cute.Pointer,
        v0: cute.Pointer, v1: cute.Pointer, v2: cute.Pointer, v3: cute.Pointer, v4: cute.Pointer,
        v5: cute.Pointer, v6: cute.Pointer, v7: cute.Pointer, v8: cute.Pointer, v9: cute.Pointer,
    ):
        cute.arch.griddepcontrol_wait()
        bid, _, _ = cute.arch.block_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        gdim = Int32(gdim_x)
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)

        smem = cutlass.utils.SmemAllocator()
        kv_ptrs = smem.allocate_tensor(Int64, cute.make_layout((20,)), byte_alignment=16)
        warp_smem = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_smem = smem.allocate_tensor(Float32, cute.make_layout((384,)), byte_alignment=16)
        # 16 K/V tokens x 64 dims (= 32 Uint32/tok) = 512 Uint32 = 2 KB each (4 KB total)
        k_smem = smem.allocate_tensor(Uint32, cute.make_layout((512,)), byte_alignment=16)
        v_smem = smem.allocate_tensor(Uint32, cute.make_layout((512,)), byte_alignment=16)
        xn_smem = smem.allocate_tensor(Uint32, cute.make_layout((self.total_tokens * 512,)), byte_alignment=16)

        if tid == Int32(0):
            k_tuple = (k0, k1, k2, k3, k4, k5, k6, k7, k8, k9)
            v_tuple = (v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
            for li_c in cutlass.range_constexpr(NUM_LAYERS):
                kv_ptrs[li_c] = Int64(k_tuple[li_c].toint())
                kv_ptrs[NUM_LAYERS + li_c] = Int64(v_tuple[li_c].toint())
        cute.arch.sync_threads()

        tok_ids_base = Int64(token_ids.toint())
        sidx_base = Int64(sample_indices.toint())
        out_hid_base = Int64(out_hidden.toint())
        slots_base = Int64(slots.toint())
        pt_base = Int64(page_table.toint())
        len_base = Int64(lengths.toint())
        qsl_base = Int64(query_start_loc.toint())

        live_tokens = _ld_global_nc_i32(Int64(live_counts.toint()))
        live_seqs = _ld_global_nc_i32(Int64(live_counts.toint()) + Int64(4))

        scr_base = Int64(scratch.toint())
        bar_addr = scr_base + Int64(self.layout["barrier"])
        res_base = scr_base + Int64(self.layout["res_buf"])
        res_tmp_base = scr_base + Int64(self.layout["res_tmp"])
        q_buf_base = scr_base + Int64(self.layout["q_buf"])
        attn_in_base = scr_base + Int64(self.layout["attn_out_in"])
        act_base = scr_base + Int64(self.layout["act_buf"])
        ofp32_base = scr_base + Int64(self.layout["o_fp32"])
        down_base = scr_base + Int64(self.layout["down_fp32"])
        so_base = scr_base + Int64(self.layout["split_o"])
        sml_base = scr_base + Int64(self.layout["split_ml"])

        bar_slot = _ld_global_acquire_i32(bar_addr + Int64(12))
        acc = cute.make_rmem_tensor((4,), Float32)

        w_qkv_stride = W_QKV_BYTES_F8 if self.is_mxfp8 else W_QKV_BYTES_BF16
        w_o_stride = W_O_BYTES_F8 if self.is_mxfp8 else W_O_BYTES_BF16
        w_fc1_stride = W_FC1_BYTES_F8 if self.is_mxfp8 else W_FC1_BYTES_BF16
        w_fc2_stride = W_FC2_BYTES_F8 if self.is_mxfp8 else W_FC2_BYTES_BF16

        for layer in range(NUM_LAYERS):
            li = Int64(layer)
            ln1_w = Int64(ln1_w_all.toint()) + li * Int64(NORM_BYTES)
            ln1_b = Int64(ln1_b_all.toint()) + li * Int64(NORM_BYTES)
            ln2_w = Int64(ln2_w_all.toint()) + li * Int64(NORM_BYTES)
            ln2_b = Int64(ln2_b_all.toint()) + li * Int64(NORM_BYTES)
            wqkv_ptr = Int64(w_qkv_all.toint()) + li * Int64(w_qkv_stride)
            sqkv_ptr = Int64(s_qkv_all.toint()) + li * Int64(S_QKV_BYTES)
            bqkv_ptr = Int64(b_qkv_all.toint()) + li * Int64(B_QKV_BYTES)
            wo_ptr = Int64(w_o_all.toint()) + li * Int64(w_o_stride)
            so_w_ptr = Int64(s_o_all.toint()) + li * Int64(S_O_BYTES)
            bo_ptr = Int64(b_o_all.toint()) + li * Int64(B_O_BYTES)
            wfc1_ptr = Int64(w_fc1_all.toint()) + li * Int64(w_fc1_stride)
            sfc1_ptr = Int64(s_fc1_all.toint()) + li * Int64(S_FC1_BYTES)
            bfc1_ptr = Int64(b_fc1_all.toint()) + li * Int64(B_FC1_BYTES)
            wfc2_ptr = Int64(w_fc2_all.toint()) + li * Int64(w_fc2_stride)
            sfc2_ptr = Int64(s_fc2_all.toint()) + li * Int64(S_FC2_BYTES)
            bfc2_prev = Int64(b_fc2_all.toint()) + (li - Int64(1)) * Int64(B_FC2_BYTES)
            k_cache_ptr = kv_ptrs[Int32(layer)]
            v_cache_ptr = kv_ptrs[Int32(NUM_LAYERS + layer)]

            # Prologue: Layer 0 fuses embed*32 + layernorm_embedding + self_attn_layer_norm;
            # Layer l>0 fuses residual + BF16(prev_fc2 + prev_fc2_bias) + self_attn_layer_norm (0 barriers!)
            if layer == Int32(0):
                self._embed_and_layer0_ln_into_smem(
                    tok_ids_base, Int64(embed_w.toint()),
                    Int64(ln_emb_w.toint()), Int64(ln_emb_b.toint()),
                    ln1_w, ln1_b, res_base, xn_smem, warp_smem, bid, tid, warp, lane, gdim,
                )
            else:
                self._res_add_layernorm_into_smem(
                    res_base, res_tmp_base, down_base, bfc2_prev,
                    ln1_w, ln1_b, xn_smem, warp_smem, bid, tid, warp, lane, gdim,
                )

            # Stage 1: Fused qkv_proj [2048, 1024] + bias + direct Q store + direct BF16/FP8 KV scatter
            t_q = bid
            while t_q < Int32(QKV_OUT // 16):
                row_a = t_q * Int32(16) + group
                row_b = row_a + Int32(8)
                acc[0] = Float32(0.0)
                acc[1] = Float32(0.0)
                acc[2] = Float32(0.0)
                acc[3] = Float32(0.0)
                self._mma_k1024_smem(xn_smem, wqkv_ptr, sqkv_ptr, row_a, row_b, warp, group, quad, acc)
                v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                if warp == Int32(0):
                    ba = _ld_global_nc_u16_to_f32(bqkv_ptr + Int64(row_a * 2))
                    bb = _ld_global_nc_u16_to_f32(bqkv_ptr + Int64(row_b * 2))
                    for sub_t in cutlass.range_constexpr(2):
                        tok = quad * Int32(2) + Int32(sub_t)
                        if tok < Int32(self.total_tokens):
                            va = (v0_s if cutlass.const_expr(sub_t == 0) else v1_s) + ba
                            vb = (v2_s if cutlass.const_expr(sub_t == 0) else v3_s) + bb
                            if t_q < Int32(64):
                                # Q: rows 0..1023 -> q_buf[tok, row]
                                dst_q = q_buf_base + Int64(tok) * Int64(Q_DIM * 2)
                                st_global_u16(dst_q + Int64(row_a * 2), _f32_to_bf16_bits(va))
                                st_global_u16(dst_q + Int64(row_b * 2), _f32_to_bf16_bits(vb))
                            else:
                                sl = _ld_global_nc_i64(slots_base + Int64(tok * 8))
                                if sl >= Int64(0):
                                    if t_q < Int32(96):
                                        # K: rows 1024..1535 -> k_cache[slot, kh, d]
                                        ka = row_a - Int32(1024)
                                        kb = row_b - Int32(1024)
                                        if cutlass.const_expr(self.kv_fp8):
                                            base_k = k_cache_ptr + sl * Int64(KV_DIM)
                                            st_global_u8(base_k + Int64(ka), Uint8(cvt_f32_to_e4m3(va)))
                                            st_global_u8(base_k + Int64(kb), Uint8(cvt_f32_to_e4m3(vb)))
                                        else:
                                            base_k = k_cache_ptr + sl * Int64(KV_DIM * 2)
                                            st_global_u16(base_k + Int64(ka * 2), _f32_to_bf16_bits(va))
                                            st_global_u16(base_k + Int64(kb * 2), _f32_to_bf16_bits(vb))
                                    else:
                                        # V: rows 1536..2047 -> v_cache[slot, kh, d]
                                        va_i = row_a - Int32(1536)
                                        vb_i = row_b - Int32(1536)
                                        if cutlass.const_expr(self.kv_fp8):
                                            base_v = v_cache_ptr + sl * Int64(KV_DIM)
                                            st_global_u8(base_v + Int64(va_i), Uint8(cvt_f32_to_e4m3(va)))
                                            st_global_u8(base_v + Int64(vb_i), Uint8(cvt_f32_to_e4m3(vb)))
                                        else:
                                            base_v = v_cache_ptr + sl * Int64(KV_DIM * 2)
                                            st_global_u16(base_v + Int64(va_i * 2), _f32_to_bf16_bits(va))
                                            st_global_u16(base_v + Int64(vb_i * 2), _f32_to_bf16_bits(vb))
                t_q = t_q + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            if layer > Int32(0):
                self._commit_res_and_zero_upd(res_base, res_tmp_base, down_base, bid, tid, gdim)

            # Stage 2: Split-KV Causal NoPE Paged GQA Attention (16Q/8KV, d=64, scale=0.125)
            # Supports BOTH W=1 (warps 0,1 = 2 Q heads/KV head) AND W=2 (warps 0,1 = tok0; warps 2,3 = tok1)!
            total_attn_tasks = Int32(self.batch_size * KV_HEADS * self.splits)
            a_task = bid
            while a_task < total_attn_tasks:
                s_id = a_task % Int32(self.splits)
                grp_id = a_task // Int32(self.splits)
                kv_h = grp_id & Int32(7)
                seq = grp_id >> Int32(3)

                tok_start = _ld_global_nc_i32(qsl_base + Int64(seq * 4))
                tok_end = _ld_global_nc_i32(qsl_base + Int64((seq + Int32(1)) * 4))
                q_len = tok_end - tok_start
                seq_len = _ld_global_nc_i32(len_base + Int64(seq * 4))
                act_splits = cutlass.min(
                    Int32(self.splits), cutlass.max(Int32(1), (seq_len + Int32(31)) // Int32(32))
                )

                if (seq < live_seqs) & (q_len > Int32(0)) & (s_id < act_splits):
                    w_idx = (warp >> Int32(1)) if cutlass.const_expr(self.width == 2) else Int32(0)
                    q_h = kv_h * Int32(2) + (warp & Int32(1))
                    w_active = (w_idx < q_len) if cutlass.const_expr(self.width == 2) else (warp < Int32(2))
                    tok = tok_start + w_idx
                    tok_kv_len = seq_len - q_len + w_idx + Int32(1)

                    q0 = Float32(0.0)
                    q1 = Float32(0.0)
                    if w_active:
                        q_addr = q_buf_base + (Int64(tok) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2) + Int64(lane * 4)
                        q_pk = ld_global_cg_u32(q_addr)
                        q0, q1 = _unpack_bf16x2_to_f32x2(q_pk)
                        q0 = q0 * Float32(ATTN_SCALE)
                        q1 = q1 * Float32(ATTN_SCALE)

                    m_val = Float32(-1e30)
                    l_val = Float32(0.0)
                    o0 = Float32(0.0)
                    o1 = Float32(0.0)

                    if seq_len > Int32(0):
                        tps = (seq_len + act_splits - Int32(1)) // act_splits
                        t_start = s_id * tps
                        t_end = cutlass.min(seq_len, t_start + tps)
                        pt_row = pt_base + Int64(seq) * Int64(self.page_table_stride * 4)

                        t_cur = t_start
                        while t_cur < t_end:
                            tile_n = cutlass.min(Int32(16), t_end - t_cur)
                            # All 128 threads cooperate to load 16 KV tokens x 64 dims (8 dims/thread)
                            ti = tid >> Int32(3)   # 0..15
                            ch = tid & Int32(7)    # 0..7
                            if ti < tile_n:
                                t_pos = t_cur + ti
                                pg_idx = t_pos // Int32(PAGE_TOKENS)
                                pg_off = t_pos % Int32(PAGE_TOKENS)
                                phys_pg = Int64(ld_global_u32(pt_row + Int64(pg_idx * 4)))
                                sl_idx = phys_pg * Int64(PAGE_TOKENS) + Int64(pg_off)
                                sm_off = ti * Int32(32) + ch * Int32(4)
                                if cutlass.const_expr(self.kv_fp8):
                                    kv_b = (sl_idx * Int64(KV_HEADS) + Int64(kv_h)) * Int64(HEAD_DIM) + Int64(ch * 8)
                                    kp0, kp1 = ld_global_cg_v2_u32(k_cache_ptr + kv_b)
                                    vp0, vp1 = ld_global_cg_v2_u32(v_cache_ptr + kv_b)
                                    k_smem[sm_off + Int32(0)], k_smem[sm_off + Int32(1)] = _e4m3x4_to_bf16x2x2(kp0)
                                    k_smem[sm_off + Int32(2)], k_smem[sm_off + Int32(3)] = _e4m3x4_to_bf16x2x2(kp1)
                                    v_smem[sm_off + Int32(0)], v_smem[sm_off + Int32(1)] = _e4m3x4_to_bf16x2x2(vp0)
                                    v_smem[sm_off + Int32(2)], v_smem[sm_off + Int32(3)] = _e4m3x4_to_bf16x2x2(vp1)
                                else:
                                    kv_b = (sl_idx * Int64(KV_HEADS) + Int64(kv_h)) * Int64(HEAD_DIM * 2) + Int64(ch * 16)
                                    ka0, ka1, ka2, ka3 = ld_global_cg_v4_u32(k_cache_ptr + kv_b)
                                    va0, va1, va2, va3 = ld_global_cg_v4_u32(v_cache_ptr + kv_b)
                                    k_smem[sm_off + Int32(0)] = ka0
                                    k_smem[sm_off + Int32(1)] = ka1
                                    k_smem[sm_off + Int32(2)] = ka2
                                    k_smem[sm_off + Int32(3)] = ka3
                                    v_smem[sm_off + Int32(0)] = va0
                                    v_smem[sm_off + Int32(1)] = va1
                                    v_smem[sm_off + Int32(2)] = va2
                                    v_smem[sm_off + Int32(3)] = va3
                            cute.arch.sync_threads()

                            if w_active:
                                eff_n = cutlass.min(tile_n, cutlass.max(Int32(0), tok_kv_len - t_cur))
                                if eff_n == Int32(16):
                                    # Fast unrolled 4x4 group online softmax
                                    for grp4 in cutlass.range_constexpr(4):
                                        t0_i = Int32(grp4 * 4)
                                        s_dots = cute.make_rmem_tensor((4,), Float32)
                                        for j in cutlass.range_constexpr(4):
                                            kk0, kk1 = _unpack_bf16x2_to_f32x2(k_smem[(t0_i + Int32(j)) * Int32(32) + lane])
                                            d_v = q0 * kk0 + q1 * kk1
                                            for off in (16, 8, 4, 2, 1):
                                                d_v = d_v + _shfl_xor_f32(d_v, Int32(off))
                                            s_dots[j] = d_v
                                        m4 = fmax_f32(fmax_f32(s_dots[0], s_dots[1]), fmax_f32(s_dots[2], s_dots[3]))
                                        m_new = fmax_f32(m_val, m4)
                                        alpha = _fast_exp2_f32((m_val - m_new) * Float32(LOG2E))
                                        o0 = o0 * alpha
                                        o1 = o1 * alpha
                                        l_val = l_val * alpha
                                        m_val = m_new
                                        for j in cutlass.range_constexpr(4):
                                            p_w = _fast_exp2_f32((s_dots[j] - m_new) * Float32(LOG2E))
                                            l_val = l_val + p_w
                                            vv0, vv1 = _unpack_bf16x2_to_f32x2(v_smem[(t0_i + Int32(j)) * Int32(32) + lane])
                                            o0 = o0 + p_w * vv0
                                            o1 = o1 + p_w * vv1
                                else:
                                    ti_l = Int32(0)
                                    while ti_l < eff_n:
                                        sm_idx = ti_l * Int32(32) + lane
                                        kk0, kk1 = _unpack_bf16x2_to_f32x2(k_smem[sm_idx])
                                        dot = q0 * kk0 + q1 * kk1
                                        for off in (16, 8, 4, 2, 1):
                                            dot = dot + _shfl_xor_f32(dot, Int32(off))
                                        m_new = fmax_f32(m_val, dot)
                                        alpha = _fast_exp2_f32((m_val - m_new) * Float32(LOG2E))
                                        p_w = _fast_exp2_f32((dot - m_new) * Float32(LOG2E))
                                        l_val = l_val * alpha + p_w
                                        vv0, vv1 = _unpack_bf16x2_to_f32x2(v_smem[sm_idx])
                                        o0 = o0 * alpha + p_w * vv0
                                        o1 = o1 * alpha + p_w * vv1
                                        m_val = m_new
                                        ti_l = ti_l + Int32(1)
                            cute.arch.sync_threads()
                            t_cur = t_cur + Int32(16)

                    if w_active:
                        if act_splits == Int32(1):
                            inv_l = _fast_rcp_f32(l_val) if l_val > Float32(0.0) else Float32(0.0)
                            dst_a = attn_in_base + (Int64(tok) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2) + Int64(lane * 4)
                            st_global_u32(dst_a, _pack_f32x2_to_bf16x2_exact(o0 * inv_l, o1 * inv_l))
                        else:
                            so_off = (
                                (Int64(tok) * Int64(Q_HEADS) + Int64(q_h)) * Int64(self.splits) + Int64(s_id)
                            ) * Int64(HEAD_DIM * 4) + Int64(lane * 8)
                            st_global_v2_f32(so_base + so_off, o0, o1)
                            if lane == Int32(0):
                                ml_off = (
                                    (Int64(tok) * Int64(Q_HEADS) + Int64(q_h)) * Int64(self.splits) + Int64(s_id)
                                ) * Int64(8)
                                st_global_f32(sml_base + ml_off, m_val)
                                st_global_f32(sml_base + ml_off + Int64(4), l_val)
                cute.arch.sync_threads()
                a_task = a_task + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            # Stage 2b: Split-KV Combine + Inactive Token Tail Zeroing
            c_task = bid * Int32(4) + warp
            total_c_tasks = Int32(self.total_tokens * Q_HEADS)
            while c_task < total_c_tasks:
                q_h = c_task & Int32(15)
                sw = c_task >> Int32(4)
                w_idx = (sw & Int32(1)) if cutlass.const_expr(self.width == 2) else Int32(0)
                seq = (sw >> Int32(1)) if cutlass.const_expr(self.width == 2) else sw

                tok_start = _ld_global_nc_i32(qsl_base + Int64(seq * 4))
                tok_end = _ld_global_nc_i32(qsl_base + Int64((seq + Int32(1)) * 4))
                q_len = tok_end - tok_start
                seq_len = _ld_global_nc_i32(len_base + Int64(seq * 4))
                act_splits = cutlass.min(
                    Int32(self.splits), cutlass.max(Int32(1), (seq_len + Int32(31)) // Int32(32))
                )

                if (seq < live_seqs) & (w_idx < q_len) & (act_splits > Int32(1)):
                    tok = tok_start + w_idx
                    bh_idx = Int64(tok) * Int64(Q_HEADS) + Int64(q_h)
                    m_glob = Float32(-1e30)
                    s_i = Int32(0)
                    while s_i < act_splits:
                        ml_off = (bh_idx * Int64(self.splits) + Int64(s_i)) * Int64(8)
                        m_s = ld_global_cg_f32(sml_base + ml_off)
                        m_glob = fmax_f32(m_glob, m_s)
                        s_i = s_i + Int32(1)
                    l_tot = Float32(0.0)
                    c0 = Float32(0.0)
                    c1 = Float32(0.0)
                    s_i = Int32(0)
                    while s_i < act_splits:
                        ml_off = (bh_idx * Int64(self.splits) + Int64(s_i)) * Int64(8)
                        m_s = ld_global_cg_f32(sml_base + ml_off)
                        l_s = ld_global_cg_f32(sml_base + ml_off + Int64(4))
                        w_s = _fast_exp2_f32((m_s - m_glob) * Float32(LOG2E)) if l_s > Float32(0.0) else Float32(0.0)
                        l_tot = l_tot + l_s * w_s
                        so_off = (bh_idx * Int64(self.splits) + Int64(s_i)) * Int64(HEAD_DIM * 4) + Int64(lane * 8)
                        p0, p1 = ld_global_cg_v2_f32(so_base + so_off)
                        c0 = c0 + p0 * w_s
                        c1 = c1 + p1 * w_s
                        s_i = s_i + Int32(1)
                    inv_l = _fast_rcp_f32(l_tot) if l_tot > Float32(0.0) else Float32(0.0)
                    dst_a = attn_in_base + bh_idx * Int64(HEAD_DIM * 2) + Int64(lane * 4)
                    st_global_u32(dst_a, _pack_f32x2_to_bf16x2_exact(c0 * inv_l, c1 * inv_l))

                if sw >= live_tokens and sw < Int32(self.total_tokens):
                    t_dst = attn_in_base + (Int64(sw) * Int64(Q_HEADS) + Int64(q_h)) * Int64(HEAD_DIM * 2) + Int64(lane * 4)
                    st_global_u32(t_dst, Uint32(0))
                c_task = c_task + gdim * Int32(4)
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            # Stage 3: out_proj [1024, 1024] (split_k=2 -> 128 tiles)
            ot = bid
            while ot < Int32(64 * self.o_split_k):
                n_tile = ot >> Int32(1)
                ks = ot & Int32(1)
                row_a = n_tile * Int32(16) + group
                row_b = row_a + Int32(8)
                acc[0] = Float32(0.0)
                acc[1] = Float32(0.0)
                acc[2] = Float32(0.0)
                acc[3] = Float32(0.0)
                chunk128 = ks * Int32(4) + warp
                self._mma_k128_gmem(attn_in_base, wo_ptr, so_w_ptr, row_a, row_b, chunk128, group, quad, acc, Q_DIM, 8)
                v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                if warp == Int32(0):
                    for sub_t in cutlass.range_constexpr(2):
                        tok = quad * Int32(2) + Int32(sub_t)
                        if tok < Int32(self.total_tokens):
                            oa = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                            ob = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                            dst_o = ofp32_base + Int64(tok) * Int64(HIDDEN * 4)
                            red_add_global_f32(dst_o + Int64(row_a * 4), oa)
                            red_add_global_f32(dst_o + Int64(row_b * 4), ob)
                ot = ot + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            # MLP Prologue: In-SMEM residual + BF16(o_fp32 + out_bias) + final_layer_norm(1024, 1e-5)
            self._res_add_layernorm_into_smem(
                res_base, res_tmp_base, ofp32_base, bo_ptr,
                ln2_w, ln2_b, xn_smem, warp_smem, bid, tid, warp, lane, gdim,
            )

            # Stage 4: fc1 [4096, 1024] + bias + exact erf-GELU (256 tiles)
            t_f1 = bid
            while t_f1 < Int32(INTER // 16):
                row_a = t_f1 * Int32(16) + group
                row_b = row_a + Int32(8)
                acc[0] = Float32(0.0)
                acc[1] = Float32(0.0)
                acc[2] = Float32(0.0)
                acc[3] = Float32(0.0)
                self._mma_k1024_smem(xn_smem, wfc1_ptr, sfc1_ptr, row_a, row_b, warp, group, quad, acc)
                v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                if warp == Int32(0):
                    ba = _ld_global_nc_u16_to_f32(bfc1_ptr + Int64(row_a * 2))
                    bb = _ld_global_nc_u16_to_f32(bfc1_ptr + Int64(row_b * 2))
                    for sub_t in cutlass.range_constexpr(2):
                        tok = quad * Int32(2) + Int32(sub_t)
                        if tok < Int32(self.total_tokens):
                            xa = (v0_s if cutlass.const_expr(sub_t == 0) else v1_s) + ba
                            xb = (v2_s if cutlass.const_expr(sub_t == 0) else v3_s) + bb
                            ga = _gelu_exact_f32(Float32(BFloat16(xa)))
                            gb = _gelu_exact_f32(Float32(BFloat16(xb)))
                            dst_act = act_base + Int64(tok) * Int64(INTER * 2)
                            st_global_u16(dst_act + Int64(row_a * 2), _f32_to_bf16_bits(ga))
                            st_global_u16(dst_act + Int64(row_b * 2), _f32_to_bf16_bits(gb))
                t_f1 = t_f1 + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

            self._commit_res_and_zero_upd(res_base, res_tmp_base, ofp32_base, bid, tid, gdim)

            # Stage 5: fc2 [1024, 4096] (split_k=4 -> 256 tiles; 2 k128 chunks/warp = 1024 K/split)
            dt = bid
            while dt < Int32(64 * self.fc2_split_k):
                n_tile = dt >> Int32(2)
                ks = dt & Int32(3)
                row_a = n_tile * Int32(16) + group
                row_b = row_a + Int32(8)
                acc[0] = Float32(0.0)
                acc[1] = Float32(0.0)
                acc[2] = Float32(0.0)
                acc[3] = Float32(0.0)
                for step in cutlass.range_constexpr(2):
                    chunk128 = ks * Int32(8) + warp * Int32(2) + Int32(step)
                    self._mma_k128_gmem(act_base, wfc2_ptr, sfc2_ptr, row_a, row_b, chunk128, group, quad, acc, INTER, 32)
                v0_s, v1_s, v2_s, v3_s = self._reduce_4warps_smem(acc, warp, lane, red_smem)
                if warp == Int32(0):
                    for sub_t in cutlass.range_constexpr(2):
                        tok = quad * Int32(2) + Int32(sub_t)
                        if tok < Int32(self.total_tokens):
                            da = v0_s if cutlass.const_expr(sub_t == 0) else v1_s
                            db = v2_s if cutlass.const_expr(sub_t == 0) else v3_s
                            dst_d = down_base + Int64(tok) * Int64(HIDDEN * 4)
                            red_add_global_f32(dst_d + Int64(row_a * 4), da)
                            red_add_global_f32(dst_d + Int64(row_b * 4), db)
                dt = dt + gdim
            bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

        # Final Epilogue:
        # 1) res[tok] += BF16(down_fp32[tok] + fc2_bias[9]); zero down_fp32[tok];
        #    compute final layer_norm(res[tok]) -> res_tmp[tok]
        bfc2_last = Int64(b_fc2_all.toint()) + Int64((NUM_LAYERS - 1) * B_FC2_BYTES)
        tok_e = bid
        while tok_e < Int32(self.total_tokens):
            r_off = Int64(tok_e) * Int64(HIDDEN * 2) + Int64(tid * 16)
            u_off = down_base + Int64(tok_e) * Int64(HIDDEN * 4) + Int64(tid * 32)
            r0, r1, r2, r3 = ld_global_cg_v4_u32(res_base + r_off)
            ub0, ub1, ub2, ub3 = ld_global_nc_v4_u32(bfc2_last + Int64(tid * 16))
            r_p = (r0, r1, r2, r3)
            ub_p = (ub0, ub1, ub2, ub3)
            vals = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(4):
                a0, a1 = _unpack_bf16x2_to_f32x2(r_p[i])
                b0, b1 = _unpack_bf16x2_to_f32x2(ub_p[i])
                d0 = ld_global_cg_f32(u_off + Int64(i * 8)) + b0
                d1 = ld_global_cg_f32(u_off + Int64(i * 8 + 4)) + b1
                st_global_f32(u_off + Int64(i * 8), Float32(0.0))
                st_global_f32(u_off + Int64(i * 8 + 4), Float32(0.0))
                pk = _pack_f32x2_to_bf16x2_exact(a0 + Float32(BFloat16(d0)), a1 + Float32(BFloat16(d1)))
                rv0, rv1 = _unpack_bf16x2_to_f32x2(pk)
                vals[2 * i] = rv0
                vals[2 * i + 1] = rv1
            fn0, fn1, fn2, fn3 = self._layernorm_reg8(
                vals, Int64(final_ln_w.toint()), Int64(final_ln_b.toint()), warp_smem, tid, warp, lane
            )
            st_global_v4_u32(res_tmp_base + r_off, fn0, fn1, fn2, fn3)
            tok_e = tok_e + gdim
        bar_slot = self._grid_barrier(bar_addr, bar_slot, bid, tid, gdim)

        # 2) Gather out_hidden[tok] = res_tmp[sample_indices[tok]] and persist next bar_slot
        tok_g = bid
        while tok_g < Int32(self.total_tokens):
            src_tok = _ld_global_nc_i64(sidx_base + Int64(tok_g * 8))
            if src_tok < Int64(0):
                src_tok = Int64(0)
            if src_tok >= Int64(self.total_tokens):
                src_tok = Int64(self.total_tokens - 1)
            src_off = res_tmp_base + src_tok * Int64(HIDDEN * 2) + Int64(tid * 16)
            dst_off = out_hid_base + Int64(tok_g) * Int64(HIDDEN * 2) + Int64(tid * 16)
            f0, f1, f2, f3 = ld_global_cg_v4_u32(src_off)
            st_global_v4_u32(dst_off, f0, f1, f2, f3)
            tok_g = tok_g + gdim
        if bid == Int32(0) and tid == Int32(0):
            st_global_release_i32(bar_addr + Int64(12), bar_slot)

        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


def _ptr(t: torch.Tensor, ctype, align: int = 16):
    return make_ptr(ctype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _dummy_ptr(ctype, align: int = 16):
    return make_ptr(ctype, 256, cute.AddressSpace.gmem, assumed_align=align)


def get_compiled_megakernel(
    device: torch.device,
    batch_size: int,
    width: int,
    is_mxfp8: bool,
    kv_fp8: bool,
    page_table_stride: int,
):
    key = (
        "nemotron_parse_decode_megakernel_10l_clampable",
        torch.cuda.get_device_capability(device),
        int(batch_size),
        int(width),
        bool(is_mxfp8),
        bool(kv_fp8),
        int(page_table_stride),
    )
    with _LOCK:
        compiled = _CACHE.get(key)
        if compiled is None:
            w_t = Uint8 if is_mxfp8 else BFloat16
            kv_t = Uint8 if kv_fp8 else BFloat16
            with torch.cuda.device(device):
                compiled = b12x_compile(
                    _PersistentNemotronDecodeMegakernel10L(
                        batch_size, width, is_mxfp8, kv_fp8, page_table_stride
                    ),
                    _dummy_ptr(Int64, 8),      # token_ids
                    _dummy_ptr(Int64, 8),      # sample_indices
                    _dummy_ptr(BFloat16, 16),  # out_hidden
                    _dummy_ptr(Int64, 8),      # slots
                    _dummy_ptr(Int32, 4),      # page_table
                    _dummy_ptr(Int32, 4),      # lengths
                    _dummy_ptr(Int32, 4),      # query_start_loc
                    _dummy_ptr(Int32, 4),      # live_counts
                    _dummy_ptr(BFloat16, 16),  # embed_w
                    _dummy_ptr(BFloat16, 16),  # ln_emb_w
                    _dummy_ptr(BFloat16, 16),  # ln_emb_b
                    _dummy_ptr(BFloat16, 16),  # final_ln_w
                    _dummy_ptr(BFloat16, 16),  # final_ln_b
                    _dummy_ptr(BFloat16, 16),  # ln1_w_all
                    _dummy_ptr(BFloat16, 16),  # ln1_b_all
                    _dummy_ptr(BFloat16, 16),  # ln2_w_all
                    _dummy_ptr(BFloat16, 16),  # ln2_b_all
                    _dummy_ptr(w_t, 16),       # w_qkv_all
                    _dummy_ptr(Uint8, 16),     # s_qkv_all
                    _dummy_ptr(BFloat16, 16),  # b_qkv_all
                    _dummy_ptr(w_t, 16),       # w_o_all
                    _dummy_ptr(Uint8, 16),     # s_o_all
                    _dummy_ptr(BFloat16, 16),  # b_o_all
                    _dummy_ptr(w_t, 16),       # w_fc1_all
                    _dummy_ptr(Uint8, 16),     # s_fc1_all
                    _dummy_ptr(BFloat16, 16),  # b_fc1_all
                    _dummy_ptr(w_t, 16),       # w_fc2_all
                    _dummy_ptr(Uint8, 16),     # s_fc2_all
                    _dummy_ptr(BFloat16, 16),  # b_fc2_all
                    _dummy_ptr(Uint8, 16),     # scratch
                    *[_dummy_ptr(kv_t, 16) for _ in range(20)],
                    Int32(1),                  # runtime cooperative grid_x
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key("nemotron_parse.decode_megakernel_10l", 2, key),
                )
            _CACHE[key] = compiled
        return compiled


@torch.library.custom_op(
    "flare_nemotron::decode_megakernel_10l",
    mutates_args=(
        "out_hidden",
        "scratch",
        "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9",
        "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
    ),
)
def _op_decode_megakernel_10l(
    token_ids: torch.Tensor,
    sample_indices: torch.Tensor,
    out_hidden: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    live_counts: torch.Tensor,
    embed_w: torch.Tensor,
    ln_emb_w: torch.Tensor,
    ln_emb_b: torch.Tensor,
    final_ln_w: torch.Tensor,
    final_ln_b: torch.Tensor,
    ln1_w_all: torch.Tensor,
    ln1_b_all: torch.Tensor,
    ln2_w_all: torch.Tensor,
    ln2_b_all: torch.Tensor,
    w_qkv_all: torch.Tensor,
    s_qkv_all: torch.Tensor,
    b_qkv_all: torch.Tensor,
    w_o_all: torch.Tensor,
    s_o_all: torch.Tensor,
    b_o_all: torch.Tensor,
    w_fc1_all: torch.Tensor,
    s_fc1_all: torch.Tensor,
    b_fc1_all: torch.Tensor,
    w_fc2_all: torch.Tensor,
    s_fc2_all: torch.Tensor,
    b_fc2_all: torch.Tensor,
    scratch: torch.Tensor,
    k0: torch.Tensor, k1: torch.Tensor, k2: torch.Tensor, k3: torch.Tensor, k4: torch.Tensor,
    k5: torch.Tensor, k6: torch.Tensor, k7: torch.Tensor, k8: torch.Tensor, k9: torch.Tensor,
    v0: torch.Tensor, v1: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, v4: torch.Tensor,
    v5: torch.Tensor, v6: torch.Tensor, v7: torch.Tensor, v8: torch.Tensor, v9: torch.Tensor,
    batch_size: int,
    width: int,
    is_mxfp8: bool,
    kv_fp8: bool,
    num_ctas: int = 0,
) -> None:
    if num_ctas < 0:
        raise ValueError(f"num_ctas must be nonnegative (0 = auto), got {num_ctas}")
    pt_stride = int(page_table.stride(0))
    compiled = get_compiled_megakernel(out_hidden.device, batch_size, width, is_mxfp8, kv_fp8, pt_stride)
    w_t = Uint8 if is_mxfp8 else BFloat16
    kv_t = Uint8 if kv_fp8 else BFloat16
    with torch.cuda.device(out_hidden.device):
        stream = current_cuda_stream()
        if num_ctas == 0:
            dev_idx = out_hidden.device.index if out_hidden.device.index is not None else torch.cuda.current_device()
            active_sms = max(1, int(get_active_sm_count(out_hidden.device, stream=stream)))
            ctas_key = (dev_idx, id(compiled), active_sms)
            launch_ctas = _DEFAULT_CTAS_CACHE.get(ctas_key)
            if launch_ctas is None:
                launch_ctas = optimal_num_ctas(out_hidden.device, compiled, stream=stream)
                _DEFAULT_CTAS_CACHE[ctas_key] = launch_ctas
        else:
            launch_ctas = int(num_ctas)
        _validate_megakernel_active_sms(
            out_hidden.device,
            launch_ctas,
            stream=stream,
            compiled=compiled,
        )
        run_compiled(
            compiled,
            (
                _ptr(token_ids, Int64, 8),
                _ptr(sample_indices, Int64, 8),
                _ptr(out_hidden, BFloat16, 16),
                _ptr(slots, Int64, 8),
                _ptr(page_table, Int32, 4),
                _ptr(lengths, Int32, 4),
                _ptr(query_start_loc, Int32, 4),
                _ptr(live_counts, Int32, 4),
                _ptr(embed_w, BFloat16, 16),
                _ptr(ln_emb_w, BFloat16, 16),
                _ptr(ln_emb_b, BFloat16, 16),
                _ptr(final_ln_w, BFloat16, 16),
                _ptr(final_ln_b, BFloat16, 16),
                _ptr(ln1_w_all, BFloat16, 16),
                _ptr(ln1_b_all, BFloat16, 16),
                _ptr(ln2_w_all, BFloat16, 16),
                _ptr(ln2_b_all, BFloat16, 16),
                _ptr(w_qkv_all, w_t, 16),
                _ptr(s_qkv_all, Uint8, 16),
                _ptr(b_qkv_all, BFloat16, 16),
                _ptr(w_o_all, w_t, 16),
                _ptr(s_o_all, Uint8, 16),
                _ptr(b_o_all, BFloat16, 16),
                _ptr(w_fc1_all, w_t, 16),
                _ptr(s_fc1_all, Uint8, 16),
                _ptr(b_fc1_all, BFloat16, 16),
                _ptr(w_fc2_all, w_t, 16),
                _ptr(s_fc2_all, Uint8, 16),
                _ptr(b_fc2_all, BFloat16, 16),
                _ptr(scratch, Uint8, 16),
                _ptr(k0, kv_t, 16), _ptr(k1, kv_t, 16), _ptr(k2, kv_t, 16), _ptr(k3, kv_t, 16), _ptr(k4, kv_t, 16),
                _ptr(k5, kv_t, 16), _ptr(k6, kv_t, 16), _ptr(k7, kv_t, 16), _ptr(k8, kv_t, 16), _ptr(k9, kv_t, 16),
                _ptr(v0, kv_t, 16), _ptr(v1, kv_t, 16), _ptr(v2, kv_t, 16), _ptr(v3, kv_t, 16), _ptr(v4, kv_t, 16),
                _ptr(v5, kv_t, 16), _ptr(v6, kv_t, 16), _ptr(v7, kv_t, 16), _ptr(v8, kv_t, 16), _ptr(v9, kv_t, 16),
                Int32(launch_ctas),
                stream,
            ),
        )
        _record_megakernel_cooperative_capture(
            compiled,
            launch_ctas,
            min_compute_sms=MEGAKERNEL_MIN_COMPUTE_SMS,
            stream=stream,
        )


@_op_decode_megakernel_10l.register_fake
def _fake_decode_megakernel_10l(
    token_ids, sample_indices, out_hidden, slots, page_table, lengths, query_start_loc, live_counts,
    embed_w, ln_emb_w, ln_emb_b, final_ln_w, final_ln_b,
    ln1_w_all, ln1_b_all, ln2_w_all, ln2_b_all,
    w_qkv_all, s_qkv_all, b_qkv_all,
    w_o_all, s_o_all, b_o_all,
    w_fc1_all, s_fc1_all, b_fc1_all,
    w_fc2_all, s_fc2_all, b_fc2_all,
    scratch,
    k0, k1, k2, k3, k4, k5, k6, k7, k8, k9,
    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
    batch_size, width, is_mxfp8, kv_fp8, num_ctas=0,
) -> None:
    pass


def cute_decode_megakernel_10l(
    token_ids: torch.Tensor,
    sample_indices: torch.Tensor,
    out_hidden: torch.Tensor,
    slots: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    query_start_loc: torch.Tensor,
    live_counts: torch.Tensor,
    embed_w: torch.Tensor,
    stacked: StackedNemotron10LWeights,
    scratch: torch.Tensor,
    k_caches: list[torch.Tensor] | tuple[torch.Tensor, ...],
    v_caches: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    batch_size: int,
    width: int,
    num_ctas: int = 0,
) -> None:
    """Invoke the single-launch persistent 10-layer SM120 cooperative decode/verify megakernel."""
    is_mxfp8 = bool(stacked.is_mxfp8)
    kv_fp8 = k_caches[0].dtype == torch.float8_e4m3fn
    dummy_s = stacked.ln1_w_all
    _op_decode_megakernel_10l(
        token_ids.reshape(-1).contiguous(),
        sample_indices.reshape(-1).contiguous(),
        out_hidden,
        slots.reshape(-1).contiguous(),
        page_table,
        lengths.reshape(-1).contiguous(),
        query_start_loc.reshape(-1).contiguous(),
        live_counts.reshape(-1).contiguous(),
        embed_w,
        stacked.ln_emb_w,
        stacked.ln_emb_b,
        stacked.final_ln_w,
        stacked.final_ln_b,
        stacked.ln1_w_all,
        stacked.ln1_b_all,
        stacked.ln2_w_all,
        stacked.ln2_b_all,
        stacked.w_qkv_all,
        stacked.s_qkv_all if is_mxfp8 else dummy_s,
        stacked.b_qkv_all,
        stacked.w_o_all,
        stacked.s_o_all if is_mxfp8 else dummy_s,
        stacked.b_o_all,
        stacked.w_fc1_all,
        stacked.s_fc1_all if is_mxfp8 else dummy_s,
        stacked.b_fc1_all,
        stacked.w_fc2_all,
        stacked.s_fc2_all if is_mxfp8 else dummy_s,
        stacked.b_fc2_all,
        scratch,
        k_caches[0], k_caches[1], k_caches[2], k_caches[3], k_caches[4],
        k_caches[5], k_caches[6], k_caches[7], k_caches[8], k_caches[9],
        v_caches[0], v_caches[1], v_caches[2], v_caches[3], v_caches[4],
        v_caches[5], v_caches[6], v_caches[7], v_caches[8], v_caches[9],
        int(batch_size),
        int(width),
        is_mxfp8,
        kv_fp8,
        int(num_ctas),
    )
