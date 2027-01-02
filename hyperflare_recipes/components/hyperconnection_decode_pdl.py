# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 3-kernel PDL decode chain for hyperconnection combine-norm-down-silu-gate.

For decode capacities up to 64 tokens (default heuristic caps: 1..32 on SM120,
1..64 on SM121; preparation-time ``DECODE_COMBINE_MIX_PDL_CONTRACT`` supports
1..64 on any SM120+ device), executes three PDL-overlapped CuTe DSL kernels
with early HBM weight prefetching before ``griddepcontrol.wait``:

1. ``CombineNormMlpPdl`` (with optional inline Schema-v2 attention steering
   when ``steer_rank in (1, 2, 3)``): residual injection (optionally fused with
   MoE ``routed + shared_proj * sigmoid(shared_gate)`` or rank-1..3 orthogonal
   / oblique subspace steering) and grouped RMSNorm, with tunable CTA warp
   count (for example, 8 warps = 2 passes vs 10 warps = 1 pass at
   ``hidden_size=2560``).
2. ``DownM1Pdl`` (for ``M == 1``), ``DownDsmemPdl`` (8 output rows/CTA,
   ``M in 2..32``), or ``DownDsmem16Pdl`` (16 output rows/CTA, ``M in 2..64``):
   down projection fused with scaled SiLU into bottleneck and next-layer
   injection logits, prefetching initial ``w_down`` vectors before PDL wait,
   with active-SM-safe ``split_k in (1, 2, 4)`` (``split_k=1`` omits CTA
   clusters and DSMEM barriers) and tunable warp counts.
3. ``GateNoSyncPdl``: BF16 tensor-core up projection, sigmoid stream gating,
   and 4-stream mean into the next block input, prefetching the first two
   ``w_up`` vectors before PDL wait, with tunable CTA warp counts.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from hyperflare_recipes.components._cuda_device import (
    concrete_data_ptr,
    cuda_device_context,
)
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.blockscaled._mxfp8_tc_gemv import _ld_global_nc_evict_v8_u32
from b12x.preparation import (
    current_cuda_stream,
    get_active_sm_count,
    AutotuneEffort,
    CompileJob,
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterBinding,
    ParameterSpace,
    Plan,
    PreparedCall,
    TuningContract,
    attach_programs,
    custom_plan,
    load_programs,
    plan_from_handle,
    program_cache,
    require_prepared,
)


_LANES = 32
_MAX_DECODE_TOKENS = 32
_MAX_DECODE_TOKENS_SM121 = 64
_MAX_DECODE_TOKENS_TUNABLE = 64
_MIN_TUNABLE_HIDDEN_SIZE = 1024
_MAX_TUNABLE_HIDDEN_SIZE = 4096
# Geometries measured on GB10 SM121 where gate_warps=4 matches/beats gate_warps=8
# and dsmem16 split_k=default_sk beats split_k=1 across M in 1..64.
_SM121_DEFAULT_PRUNED_GEOMETRIES = frozenset(((2048, 256), (2560, 320)))


def decode_combine_mix_pdl_max_tokens(device: torch.device) -> int:
    """Default heuristic token cap for the 3-stage PDL combine+mix path.

    Preserves the qualified SM121 cap (64) and conservative SM120 cap (32) for
    untuned / ``--autotune-effort off`` callers. Preparation-time tuning via
    ``DECODE_COMBINE_MIX_PDL_CONTRACT`` supports up to 64 tokens on any SM120+
    device.
    """
    if device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 1):
        return _MAX_DECODE_TOKENS_SM121
    return _MAX_DECODE_TOKENS


def _default_down_split_k(active_sms: int | None) -> int:
    """Largest default cluster ``split_k`` in ``(4, 2, 1)`` fitting ``active_sms`` (4 when unknown)."""
    if active_sms is None:
        return 4
    sms = int(active_sms)
    if sms >= 4:
        return 4
    if sms >= 2:
        return 2
    return 1


def _unwrap_device_identity(
    device: DeviceIdentity | DetectedDevice | None,
) -> DeviceIdentity | None:
    if isinstance(device, DetectedDevice):
        return device.identity
    return device


def _default_m1_warps(k: int) -> int:
    return 5 if (k // 512) % 5 == 0 else 4


def _device_identity_for_decode_pdl(device: torch.device | None) -> DeviceIdentity | None:
    if device is None:
        return None
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    try:
        cap = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
    except (RuntimeError, AssertionError, ValueError):
        return None
    try:
        sm_count = int(get_active_sm_count(dev))
    except (RuntimeError, AssertionError, ValueError):
        return None
    return DeviceIdentity("nvidia", cap, sm_count, "cuda")


@dsl_user_op
def _shfl_xor_f32(val: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pdl_wait(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [], "griddepcontrol.wait;", "",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _pdl_launch(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [], "griddepcontrol.launch_dependents;", "",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@cute.jit
def _sigmoid(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + cute.math.exp(-x, fastmath=True))


@cute.jit
def _add(a: Float32, b: Float32) -> Float32:
    return a + b


@cute.jit
def _flat(p: cute.Pointer):
    return cute.make_tensor(p, cute.make_layout((Int64(1) << Int64(50),)))


class CombineNormMlpPdl:
    """Residual combine + optional MLP/Schema-v2 steering fusion + grouped RMSNorm with PDL."""

    def __init__(
        self,
        hidden_size: int = 2560,
        streams: int = 4,
        fuse_mlp: bool = False,
        use_pdl: bool = True,
        warps: int = 8,
        steer_rank: int = 0,
        steer_oblique: bool = False,
    ):
        assert hidden_size % 8 == 0 and hidden_size // 8 <= 512 and streams == 4
        assert type(steer_rank) is int and steer_rank in (0, 1, 2, 3)
        assert not (fuse_mlp and steer_rank > 0)
        assert 1 <= warps <= 16
        self.hidden_size = int(hidden_size)
        self.streams = int(streams)
        self.fuse_mlp = bool(fuse_mlp)
        self.steer_rank = steer_rank
        self.steer_oblique = bool(steer_oblique) if steer_rank > 0 else False
        self.warps = int(warps)
        self.threads = self.warps * _LANES
        self.packs = self.hidden_size // 8
        self.iters = (self.packs + self.threads - 1) // self.threads
        self._warp_slots = max(8, self.warps)
        self._red_slots = max(1, self.steer_rank) * self._warp_slots
        self.use_pdl = bool(use_pdl)

    def _smem_cls(self):
        class S:
            pass

        # Up to max(1, steer_rank) x max(8, warps) FP32 slots; reused for RMSNorm.
        S.__annotations__ = {
            "red": cute.struct.Align[cute.struct.MemRange[Float32, self._red_slots], 16]
        }
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        block_out: cute.Pointer,
        shared_proj: cute.Pointer,
        shared_gate: cute.Pointer,
        inj_logits: cute.Pointer,
        norm_gain: cute.Pointer,
        steer_basis: cute.Pointer,
        steer_read_basis: cute.Pointer,
        steer_strength: cute.Pointer,
        steer_token_scale: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        rows: Int32,
        inj_stride: Int64,
        sg_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            state,
            block_out,
            shared_proj,
            shared_gate,
            inj_logits,
            norm_gain,
            steer_basis,
            steer_read_basis,
            steer_strength,
            steer_token_scale,
            combined,
            normalized,
            eps,
            inj_stride,
            sg_stride,
        ).launch(
            grid=(rows, self.streams, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        block_out: cute.Pointer,
        shared_proj: cute.Pointer,
        shared_gate: cute.Pointer,
        inj_logits: cute.Pointer,
        norm_gain: cute.Pointer,
        steer_basis: cute.Pointer,
        steer_read_basis: cute.Pointer,
        steer_strength: cute.Pointer,
        steer_token_scale: cute.Pointer,
        combined: cute.Pointer,
        normalized: cute.Pointer,
        eps: Float32,
        inj_stride: Int64,
        sg_stride: Int64,
    ):
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()
            _pdl_launch()

        tok_x, s_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        tok = Int32(tok_x)
        s = Int32(s_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES

        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        smem_red = storage.red.get_tensor(cute.make_layout((self._red_slots,)))

        inj_t = _flat(inj_logits)
        sg_t = _flat(shared_gate)
        scale = Float32(0.0)
        sg = Float32(0.0)
        ts = Float32(0.0)
        if lane == Int32(0):
            scale = Float32(2.0) * _sigmoid(Float32(inj_t[Int64(tok) * inj_stride + Int64(s)]) * Float32(0.25))
            if cutlass.const_expr(self.fuse_mlp):
                sg = Float32(BFloat16(_sigmoid(Float32(sg_t[Int64(tok) * sg_stride]))))
            if cutlass.const_expr(self.steer_rank > 0):
                ts = Float32(_flat(steer_token_scale)[Int64(tok)])
        scale = Float32(cute.arch.shuffle_sync(scale, Int32(0)))
        if cutlass.const_expr(self.fuse_mlp):
            sg = Float32(cute.arch.shuffle_sync(sg, Int32(0)))
        if cutlass.const_expr(self.steer_rank > 0):
            ts = Float32(cute.arch.shuffle_sync(ts, Int32(0)))

        row_off = (Int64(tok) * Int64(self.streams) + Int64(s)) * Int64(self.hidden_size * 2)
        blk_off = Int64(tok) * Int64(self.hidden_size * 2)
        wt_off = Int64(s) * Int64(self.hidden_size * 4)

        vals = cute.make_rmem_tensor((self.iters, 8), Float32)
        sq = Float32(0.0)
        if cutlass.const_expr(self.steer_rank > 0):
            str_t = _flat(steer_strength)
            b_vals = cute.make_rmem_tensor((self.iters, 8), Float32)
            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * self.threads)
                if pack < Int32(self.packs):
                    boff = Int64(pack) * Int64(16)
                    bl_w = ld_global_v4_u32(Int64(block_out.toint()) + blk_off + boff)
                    for w in cutlass.range_constexpr(4):
                        b0, b1 = bfloat2_to_float2_scaled(bl_w[w], Float32(1.0))
                        b_vals[it, w * 2] = b0
                        b_vals[it, w * 2 + 1] = b1
            if ts != Float32(0.0):
                basis_stride = Int64(self.hidden_size * 4)
                rb_ptr = steer_read_basis if cutlass.const_expr(self.steer_oblique) else steer_basis
                for r in cutlass.range_constexpr(self.steer_rank):
                    dot_r = Float32(0.0)
                    r_off = Int64(r) * basis_stride
                    for it in cutlass.range_constexpr(self.iters):
                        pack = tid + Int32(it * self.threads)
                        if pack < Int32(self.packs):
                            boff = Int64(pack) * Int64(16)
                            rb0 = ld_global_nc_v4_u32(Int64(rb_ptr.toint()) + r_off + boff * Int64(2))
                            rb1 = ld_global_nc_v4_u32(Int64(rb_ptr.toint()) + r_off + boff * Int64(2) + Int64(16))
                            rbs = (
                                u32_as_f32(rb0[0]), u32_as_f32(rb0[1]), u32_as_f32(rb0[2]), u32_as_f32(rb0[3]),
                                u32_as_f32(rb1[0]), u32_as_f32(rb1[1]), u32_as_f32(rb1[2]), u32_as_f32(rb1[3]),
                            )
                            for i in cutlass.range_constexpr(8):
                                dot_r += b_vals[it, i] * rbs[i]
                    wdot = warp_reduce(dot_r, _add)
                    if lane == Int32(0):
                        smem_red[Int32(r * self._warp_slots) + warp] = wdot
                cute.arch.sync_threads()
                alphas = cute.make_rmem_tensor((self.steer_rank,), Float32)
                for r in cutlass.range_constexpr(self.steer_rank):
                    tot_r = Float32(0.0)
                    for ww in cutlass.range_constexpr(self.warps):
                        tot_r += smem_red[Int32(r * self._warp_slots) + Int32(ww)]
                    alphas[r] = tot_r * ts * Float32(str_t[Int64(r)])
                for it in cutlass.range_constexpr(self.iters):
                    pack = tid + Int32(it * self.threads)
                    if pack < Int32(self.packs):
                        boff = Int64(pack) * Int64(16)
                        for r in cutlass.range_constexpr(self.steer_rank):
                            r_off = Int64(r) * basis_stride
                            wb0 = ld_global_nc_v4_u32(Int64(steer_basis.toint()) + r_off + boff * Int64(2))
                            wb1 = ld_global_nc_v4_u32(Int64(steer_basis.toint()) + r_off + boff * Int64(2) + Int64(16))
                            wbs = (
                                u32_as_f32(wb0[0]), u32_as_f32(wb0[1]), u32_as_f32(wb0[2]), u32_as_f32(wb0[3]),
                                u32_as_f32(wb1[0]), u32_as_f32(wb1[1]), u32_as_f32(wb1[2]), u32_as_f32(wb1[3]),
                            )
                            a_r = alphas[r]
                            for i in cutlass.range_constexpr(8):
                                b_vals[it, i] = b_vals[it, i] - a_r * wbs[i]
                        for i in cutlass.range_constexpr(8):
                            b_vals[it, i] = Float32(BFloat16(b_vals[it, i]))
                cute.arch.sync_threads()
            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * self.threads)
                if pack < Int32(self.packs):
                    boff = Int64(pack) * Int64(16)
                    st_w = ld_global_v4_u32(Int64(state.toint()) + row_off + boff)
                    comb_w = cute.make_rmem_tensor((4,), Uint32)
                    for w in cutlass.range_constexpr(4):
                        s0, s1 = bfloat2_to_float2_scaled(st_w[w], Float32(1.0))
                        cw = pack_f32x2_to_bfloat2(s0 + scale * b_vals[it, w * 2], s1 + scale * b_vals[it, w * 2 + 1])
                        comb_w[w] = cw
                        c0, c1 = bfloat2_to_float2_scaled(cw, Float32(1.0))
                        vals[it, w * 2] = c0
                        vals[it, w * 2 + 1] = c1
                        sq += c0 * c0 + c1 * c1
                    st_global_v4_u32(Int64(combined.toint()) + row_off + boff, comb_w[0], comb_w[1], comb_w[2], comb_w[3])
        else:
            for it in cutlass.range_constexpr(self.iters):
                pack = tid + Int32(it * self.threads)
                if pack < Int32(self.packs):
                    boff = Int64(pack) * Int64(16)
                    st_w = ld_global_v4_u32(Int64(state.toint()) + row_off + boff)
                    bl_w = ld_global_v4_u32(Int64(block_out.toint()) + blk_off + boff)
                    if cutlass.const_expr(self.fuse_mlp):
                        sh_w = ld_global_v4_u32(Int64(shared_proj.toint()) + blk_off + boff)
                    comb_w = cute.make_rmem_tensor((4,), Uint32)
                    for w in cutlass.range_constexpr(4):
                        s0, s1 = bfloat2_to_float2_scaled(st_w[w], Float32(1.0))
                        b0, b1 = bfloat2_to_float2_scaled(bl_w[w], Float32(1.0))
                        if cutlass.const_expr(self.fuse_mlp):
                            p0, p1 = bfloat2_to_float2_scaled(sh_w[w], Float32(1.0))
                            b0 = Float32(BFloat16(b0 + Float32(BFloat16(p0 * sg))))
                            b1 = Float32(BFloat16(b1 + Float32(BFloat16(p1 * sg))))
                        cw = pack_f32x2_to_bfloat2(s0 + scale * b0, s1 + scale * b1)
                        comb_w[w] = cw
                        c0, c1 = bfloat2_to_float2_scaled(cw, Float32(1.0))
                        vals[it, w * 2] = c0
                        vals[it, w * 2 + 1] = c1
                        sq += c0 * c0 + c1 * c1
                    st_global_v4_u32(Int64(combined.toint()) + row_off + boff, comb_w[0], comb_w[1], comb_w[2], comb_w[3])

        wsq = warp_reduce(sq, _add)
        if lane == Int32(0):
            smem_red[warp] = wsq
        cute.arch.sync_threads()
        total = Float32(0.0)
        for ww in cutlass.range_constexpr(self.warps):
            total += smem_red[ww]
        inv_rms = cute.math.rsqrt(total / Float32(self.hidden_size) + eps, fastmath=True)

        for it in cutlass.range_constexpr(self.iters):
            pack = tid + Int32(it * self.threads)
            if pack < Int32(self.packs):
                boff = Int64(pack) * Int64(16)
                g0 = ld_global_nc_v4_u32(Int64(norm_gain.toint()) + wt_off + boff * Int64(2))
                g1 = ld_global_nc_v4_u32(Int64(norm_gain.toint()) + wt_off + boff * Int64(2) + Int64(16))
                gs = (
                    u32_as_f32(g0[0]), u32_as_f32(g0[1]), u32_as_f32(g0[2]), u32_as_f32(g0[3]),
                    u32_as_f32(g1[0]), u32_as_f32(g1[1]), u32_as_f32(g1[2]), u32_as_f32(g1[3]),
                )
                nw = cute.make_rmem_tensor((4,), Uint32)
                for w in cutlass.range_constexpr(4):
                    nw[w] = pack_f32x2_to_bfloat2(
                        vals[it, w * 2] * inv_rms * gs[w * 2],
                        vals[it, w * 2 + 1] * inv_rms * gs[w * 2 + 1],
                    )
                st_global_v4_u32(Int64(normalized.toint()) + row_off + boff, nw[0], nw[1], nw[2], nw[3])


class DownM1Pdl:
    """M=1 down projection + fused ScaledSilu with 2-step w_down prefetch before PDL wait."""

    def __init__(
        self,
        k: int = 10240,
        lowrank: int = 320,
        has_next_inj: bool = True,
        use_pdl: bool = True,
        warps: int | None = None,
    ):
        resolved_warps = _default_m1_warps(int(k)) if warps is None else int(warps)
        assert 1 <= resolved_warps <= 16
        assert k % (resolved_warps * 512) == 0
        steps = (int(k) // 512) // resolved_warps
        assert steps >= 2
        self.k = int(k)
        self.lowrank = int(lowrank)
        self.has_next_inj = bool(has_next_inj)
        self.n_down = self.lowrank + (4 if self.has_next_inj else 0)
        self.warps = resolved_warps
        self.threads = self.warps * _LANES
        self.steps = steps
        self._red_slots = max(8, self.warps)
        self.use_pdl = bool(use_pdl)

    def _smem_cls(self):
        class S:
            pass

        S.__annotations__ = {
            "red": cute.struct.Align[cute.struct.MemRange[Float32, self._red_slots], 16]
        }
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        w_down_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(normalized, w_down, bottleneck, next_inj, w_down_stride).launch(
            grid=(self.n_down, 1, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        w_down_stride: Int64,
    ):
        feat_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        feat = Int32(feat_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        w_row_addr = Int64(w_down.toint()) + Int64(feat) * w_down_stride * Int64(2)
        norm_base = Int64(normalized.toint())

        b0 = Int64((warp * Int32(self.steps) + Int32(0)) * Int32(1024)) + Int64(lane) * Int64(32)
        b1 = Int64((warp * Int32(self.steps) + Int32(1)) * Int32(1024)) + Int64(lane) * Int64(32)
        wp0 = _ld_global_nc_evict_v8_u32(w_row_addr + b0)
        wp1 = _ld_global_nc_evict_v8_u32(w_row_addr + b1)
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        acc = Float32(0.0)
        for st in cutlass.range_constexpr(self.steps):
            boff = Int64((warp * Int32(self.steps) + Int32(st)) * Int32(1024)) + Int64(lane) * Int64(32)
            if cutlass.const_expr(st == 0):
                wv = wp0
            elif cutlass.const_expr(st == 1):
                wv = wp1
            else:
                wv = _ld_global_nc_evict_v8_u32(w_row_addr + boff)
            x0, x1, x2, x3 = ld_global_v4_u32(norm_base + boff)
            x4, x5, x6, x7 = ld_global_v4_u32(norm_base + boff + Int64(16))
            xs = (x0, x1, x2, x3, x4, x5, x6, x7)
            for u in cutlass.range_constexpr(8):
                a0, a1 = bfloat2_to_float2_scaled(wv[u], Float32(1.0))
                xf0, xf1 = bfloat2_to_float2_scaled(xs[u], Float32(1.0))
                acc = acc + a0 * xf0 + a1 * xf1

        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()

        wsum = warp_reduce(acc, _add)
        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        smem_red = storage.red.get_tensor(cute.make_layout((self._red_slots,)))
        if lane == Int32(0):
            smem_red[warp] = wsum
        cute.arch.sync_threads()
        if tid == Int32(0):
            tot = Float32(0.0)
            for ww in cutlass.range_constexpr(self.warps):
                tot += smem_red[ww]
            rb = BFloat16(tot)
            if feat < Int32(self.lowrank):
                sc = Float32(BFloat16(Float32(rb) * Float32(0.25)))
                _flat(bottleneck)[Int64(feat)] = BFloat16(sc * _sigmoid(sc))
            elif cutlass.const_expr(self.has_next_inj):
                _flat(next_inj)[Int64(feat - Int32(self.lowrank))] = rb


class DownDsmemPdl:
    """M=2..32 split-K down projection (8 output rows/CTA) + fused ScaledSilu."""

    def __init__(
        self,
        k: int = 10240,
        lowrank: int = 320,
        has_next_inj: bool = True,
        max_rows: int = 8,
        split_k: int = 4,
        warps: int = 8,
        use_pdl: bool = True,
    ):
        assert 1 <= max_rows <= _MAX_DECODE_TOKENS
        assert split_k in (1, 2, 4)
        assert warps in (4, 8)
        assert k % (split_k * warps * 64) == 0
        assert (k // (split_k * warps * 64)) >= 2
        self.k = int(k)
        self.lowrank = int(lowrank)
        self.has_next_inj = bool(has_next_inj)
        self.n_down = self.lowrank + (4 if self.has_next_inj else 0)
        self.n_tiles = (self.n_down + 7) // 8
        self.max_rows = int(max_rows)
        self.max_m_tiles = (self.max_rows + 7) // 8
        self.split_k = int(split_k)
        self.warps = int(warps)
        self.threads = self.warps * _LANES
        assert self.max_m_tiles * 64 <= self.threads
        self.use_pdl = bool(use_pdl)

    def _smem_cls(self):
        class S:
            pass

        annotations = {
            "red": cute.struct.Align[cute.struct.MemRange[Float32, self.warps * self.max_m_tiles * 64], 16],
        }
        if self.split_k > 1:
            annotations["part"] = cute.struct.Align[cute.struct.MemRange[Float32, self.max_m_tiles * 64], 16]
        S.__annotations__ = annotations
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        rows: Int32,
        w_down_stride: Int64,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.split_k > 1):
            self.kernel(normalized, w_down, bottleneck, next_inj, rows, w_down_stride).launch(
                grid=(self.split_k, self.n_tiles, 1),
                block=(self.threads, 1, 1),
                cluster=(self.split_k, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )
        else:
            self.kernel(normalized, w_down, bottleneck, next_inj, rows, w_down_stride).launch(
                grid=(1, self.n_tiles, 1),
                block=(self.threads, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        rows: Int32,
        w_down_stride: Int64,
    ):
        sk_x, n_tile_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        sk = Int32(sk_x)
        n_tile = Int32(n_tile_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        group = lane // 4
        quad = lane % 4

        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        smem_red = storage.red.get_tensor(cute.make_layout((self.warps * self.max_m_tiles * 64,)))

        w_row = cutlass.min(n_tile * Int32(8) + group, Int32(self.n_down - 1))
        w_row_addr = Int64(w_down.toint()) + Int64(w_row) * w_down_stride * Int64(2)
        norm_base = Int64(normalized.toint())
        k_chunk = self.k // self.split_k
        warp_k = k_chunk // self.warps
        k_steps = warp_k // 64
        k_base = sk * Int32(k_chunk) + warp * Int32(warp_k)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 2), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            acc[mt, 0] = Float32(0.0)
            acc[mt, 1] = Float32(0.0)

        wp0 = _ld_global_nc_evict_v8_u32(w_row_addr + Int64(k_base + quad * Int32(16)) * Int64(2))
        wp1 = _ld_global_nc_evict_v8_u32(w_row_addr + Int64(k_base + Int32(64) + quad * Int32(16)) * Int64(2))
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        for step in cutlass.range_constexpr(k_steps):
            k_byte = Int64(k_base + Int32(step * 64) + quad * Int32(16)) * Int64(2)
            if cutlass.const_expr(step == 0):
                w = wp0
            elif cutlass.const_expr(step == 1):
                w = wp1
            else:
                w = _ld_global_nc_evict_v8_u32(w_row_addr + k_byte)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                tok = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                px = norm_base + Int64(tok) * Int64(self.k * 2) + k_byte
                x0, x1, x2, x3 = ld_global_v4_u32(px)
                x4, x5, x6, x7 = ld_global_v4_u32(px + Int64(16))
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                a0, a1 = acc[mt, 0], acc[mt, 1]
                z0, z1 = Float32(0.0), Float32(0.0)
                for s in cutlass.range_constexpr(4):
                    a0, a1, z0, z1 = bf16_mma_m16n8k16_f32(
                        a0, a1, z0, z1, w[2 * s], Uint32(0), w[2 * s + 1], Uint32(0), xs[2 * s], xs[2 * s + 1]
                    )
                acc[mt, 0], acc[mt, 1] = a0, a1

        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()

        for mt in cutlass.range_constexpr(self.max_m_tiles):
            bidx = (warp * Int32(self.max_m_tiles) + Int32(mt)) * Int32(64)
            smem_red[bidx + group * Int32(8) + quad * Int32(2)] = acc[mt, 0]
            smem_red[bidx + group * Int32(8) + quad * Int32(2) + Int32(1)] = acc[mt, 1]
        cute.arch.sync_threads()

        n_vals = self.max_m_tiles * 64
        if cutlass.const_expr(self.split_k == 1):
            if tid < Int32(n_vals):
                tot = Float32(0.0)
                for ww in cutlass.range_constexpr(self.warps):
                    tot += smem_red[Int32(ww * n_vals) + tid]
                mt = tid // Int32(64)
                rem = tid % Int32(64)
                n_loc = rem // Int32(8)
                m_loc = rem % Int32(8)
                m_idx = mt * Int32(8) + m_loc
                feat = n_tile * Int32(8) + n_loc
                if m_idx < rows and feat < Int32(self.n_down):
                    rb = BFloat16(tot)
                    if feat < Int32(self.lowrank):
                        sc = Float32(BFloat16(Float32(rb) * Float32(0.25)))
                        _flat(bottleneck)[Int64(m_idx) * Int64(self.lowrank) + Int64(feat)] = BFloat16(sc * _sigmoid(sc))
                    elif cutlass.const_expr(self.has_next_inj):
                        _flat(next_inj)[Int64(m_idx) * Int64(4) + Int64(feat - Int32(self.lowrank))] = rb
        else:
            smem_part = storage.part.get_tensor(cute.make_layout((self.max_m_tiles * 64,)))
            if tid < Int32(n_vals):
                s_sum = Float32(0.0)
                for ww in cutlass.range_constexpr(self.warps):
                    s_sum += smem_red[Int32(ww * n_vals) + tid]
                smem_part[tid] = s_sum

            part_addr = shared_ptr_to_u32(storage.part.data_ptr())
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if sk == Int32(0) and tid < Int32(n_vals):
                mt = tid // Int32(64)
                rem = tid % Int32(64)
                n_loc = rem // Int32(8)
                m_loc = rem % Int32(8)
                m_idx = mt * Int32(8) + m_loc
                feat = n_tile * Int32(8) + n_loc
                if m_idx < rows and feat < Int32(self.n_down):
                    aligned_tid = tid & Int32(-4)
                    sub = tid & Int32(3)
                    dsm_off = part_addr + aligned_tid * Int32(4)
                    tot = Float32(0.0)
                    for peer in cutlass.range_constexpr(self.split_k):
                        v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(peer))
                        tot += v0 if sub == Int32(0) else (v1 if sub == Int32(1) else (v2 if sub == Int32(2) else v3))
                    rb = BFloat16(tot)
                    if feat < Int32(self.lowrank):
                        sc = Float32(BFloat16(Float32(rb) * Float32(0.25)))
                        _flat(bottleneck)[Int64(m_idx) * Int64(self.lowrank) + Int64(feat)] = BFloat16(sc * _sigmoid(sc))
                    elif cutlass.const_expr(self.has_next_inj):
                        _flat(next_inj)[Int64(m_idx) * Int64(4) + Int64(feat - Int32(self.lowrank))] = rb
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()


class DownDsmem16Pdl:
    """M=2..64 split-K down projection (16 output rows/CTA) + fused ScaledSilu."""

    def __init__(
        self,
        k: int = 10240,
        lowrank: int = 320,
        has_next_inj: bool = True,
        max_rows: int = 40,
        split_k: int = 4,
        warps: int = 8,
        use_pdl: bool = True,
    ):
        assert 1 <= max_rows <= _MAX_DECODE_TOKENS_TUNABLE
        assert split_k in (1, 2, 4)
        assert warps in (4, 8)
        assert k % (split_k * warps * 64) == 0
        assert (k // (split_k * warps * 64)) >= 1
        self.k = int(k)
        self.lowrank = int(lowrank)
        self.has_next_inj = bool(has_next_inj)
        self.n_down = self.lowrank + (4 if self.has_next_inj else 0)
        self.n_tiles = (self.n_down + 15) // 16
        self.max_rows = int(max_rows)
        self.max_m_tiles = (self.max_rows + 7) // 8
        self.split_k = int(split_k)
        self.warps = int(warps)
        self.threads = self.warps * _LANES
        self.use_pdl = bool(use_pdl)

    def _smem_cls(self):
        class S:
            pass

        annotations = {
            "red": cute.struct.Align[cute.struct.MemRange[Float32, self.warps * self.max_m_tiles * 128], 16],
        }
        if self.split_k > 1:
            annotations["part"] = cute.struct.Align[cute.struct.MemRange[Float32, self.max_m_tiles * 128], 16]
        S.__annotations__ = annotations
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        rows: Int32,
        w_down_stride: Int64,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.split_k > 1):
            self.kernel(normalized, w_down, bottleneck, next_inj, rows, w_down_stride).launch(
                grid=(self.split_k, self.n_tiles, 1),
                block=(self.threads, 1, 1),
                cluster=(self.split_k, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )
        else:
            self.kernel(normalized, w_down, bottleneck, next_inj, rows, w_down_stride).launch(
                grid=(1, self.n_tiles, 1),
                block=(self.threads, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        normalized: cute.Pointer,
        w_down: cute.Pointer,
        bottleneck: cute.Pointer,
        next_inj: cute.Pointer,
        rows: Int32,
        w_down_stride: Int64,
    ):
        sk_x, n_tile_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        sk = Int32(sk_x)
        n_tile = Int32(n_tile_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        group = lane // 4
        quad = lane % 4

        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        smem_red = storage.red.get_tensor(cute.make_layout((self.warps * self.max_m_tiles * 128,)))

        w_row_a = cutlass.min(n_tile * Int32(16) + group, Int32(self.n_down - 1))
        w_row_b = cutlass.min(n_tile * Int32(16) + Int32(8) + group, Int32(self.n_down - 1))
        w_addr_a = Int64(w_down.toint()) + Int64(w_row_a) * w_down_stride * Int64(2)
        w_addr_b = Int64(w_down.toint()) + Int64(w_row_b) * w_down_stride * Int64(2)
        norm_base = Int64(normalized.toint())
        k_chunk = self.k // self.split_k
        warp_k = k_chunk // self.warps
        k_steps = warp_k // 64
        k_base = sk * Int32(k_chunk) + warp * Int32(warp_k)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        wa0 = _ld_global_nc_evict_v8_u32(w_addr_a + Int64(k_base + quad * Int32(16)) * Int64(2))
        wb0 = _ld_global_nc_evict_v8_u32(w_addr_b + Int64(k_base + quad * Int32(16)) * Int64(2))
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        for step in cutlass.range_constexpr(k_steps):
            k_byte = Int64(k_base + Int32(step * 64) + quad * Int32(16)) * Int64(2)
            if cutlass.const_expr(step == 0):
                wa, wb = wa0, wb0
            else:
                wa = _ld_global_nc_evict_v8_u32(w_addr_a + k_byte)
                wb = _ld_global_nc_evict_v8_u32(w_addr_b + k_byte)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                tok = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                px = norm_base + Int64(tok) * Int64(self.k * 2) + k_byte
                x0, x1, x2, x3 = ld_global_v4_u32(px)
                x4, x5, x6, x7 = ld_global_v4_u32(px + Int64(16))
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                for s in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa[2 * s], wb[2 * s], wa[2 * s + 1], wb[2 * s + 1], xs[2 * s], xs[2 * s + 1]
                    )
                acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()

        for mt in cutlass.range_constexpr(self.max_m_tiles):
            bidx = (warp * Int32(self.max_m_tiles) + Int32(mt)) * Int32(128)
            smem_red[bidx + group * Int32(8) + quad * Int32(2)] = acc[mt, 0]
            smem_red[bidx + group * Int32(8) + quad * Int32(2) + Int32(1)] = acc[mt, 1]
            smem_red[bidx + Int32(64) + group * Int32(8) + quad * Int32(2)] = acc[mt, 2]
            smem_red[bidx + Int32(64) + group * Int32(8) + quad * Int32(2) + Int32(1)] = acc[mt, 3]
        cute.arch.sync_threads()

        n_vals = self.max_m_tiles * 128
        iters = (n_vals + self.threads - 1) // self.threads
        if cutlass.const_expr(self.split_k == 1):
            for it in cutlass.range_constexpr(iters):
                idx = tid + Int32(it * self.threads)
                if idx < Int32(n_vals):
                    tot = Float32(0.0)
                    for ww in cutlass.range_constexpr(self.warps):
                        tot += smem_red[Int32(ww * n_vals) + idx]
                    mt = idx // Int32(128)
                    rem = idx % Int32(128)
                    n_loc = rem // Int32(8)
                    m_loc = rem % Int32(8)
                    m_idx = mt * Int32(8) + m_loc
                    feat = n_tile * Int32(16) + n_loc
                    if m_idx < rows and feat < Int32(self.n_down):
                        rb = BFloat16(tot)
                        if feat < Int32(self.lowrank):
                            sc = Float32(BFloat16(Float32(rb) * Float32(0.25)))
                            _flat(bottleneck)[Int64(m_idx) * Int64(self.lowrank) + Int64(feat)] = BFloat16(sc * _sigmoid(sc))
                        elif cutlass.const_expr(self.has_next_inj):
                            _flat(next_inj)[Int64(m_idx) * Int64(4) + Int64(feat - Int32(self.lowrank))] = rb
        else:
            smem_part = storage.part.get_tensor(cute.make_layout((self.max_m_tiles * 128,)))
            for it in cutlass.range_constexpr(iters):
                idx = tid + Int32(it * self.threads)
                if idx < Int32(n_vals):
                    s_sum = Float32(0.0)
                    for ww in cutlass.range_constexpr(self.warps):
                        s_sum += smem_red[Int32(ww * n_vals) + idx]
                    smem_part[idx] = s_sum

            part_addr = shared_ptr_to_u32(storage.part.data_ptr())
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if sk == Int32(0):
                for it in cutlass.range_constexpr(iters):
                    idx = tid + Int32(it * self.threads)
                    if idx < Int32(n_vals):
                        mt = idx // Int32(128)
                        rem = idx % Int32(128)
                        n_loc = rem // Int32(8)
                        m_loc = rem % Int32(8)
                        m_idx = mt * Int32(8) + m_loc
                        feat = n_tile * Int32(16) + n_loc
                        if m_idx < rows and feat < Int32(self.n_down):
                            aligned_idx = idx & Int32(-4)
                            sub = idx & Int32(3)
                            dsm_off = part_addr + aligned_idx * Int32(4)
                            tot = Float32(0.0)
                            for peer in cutlass.range_constexpr(self.split_k):
                                v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(peer))
                                tot += v0 if sub == Int32(0) else (v1 if sub == Int32(1) else (v2 if sub == Int32(2) else v3))
                            rb = BFloat16(tot)
                            if feat < Int32(self.lowrank):
                                sc = Float32(BFloat16(Float32(rb) * Float32(0.25)))
                                _flat(bottleneck)[Int64(m_idx) * Int64(self.lowrank) + Int64(feat)] = BFloat16(sc * _sigmoid(sc))
                            elif cutlass.const_expr(self.has_next_inj):
                                _flat(next_inj)[Int64(m_idx) * Int64(4) + Int64(feat - Int32(self.lowrank))] = rb
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()


class GateNoSyncPdl:
    """BF16 tensor-core hyperconnection gate and 4-stream mean with early w_up prefetch."""

    def __init__(
        self,
        hidden_size: int = 2560,
        streams: int = 4,
        lowrank: int = 320,
        max_rows: int = 8,
        warps: int = 4,
        use_pdl: bool = True,
    ):
        assert lowrank % 64 == 0 and lowrank >= 128 and streams == 4
        assert 1 <= max_rows <= _MAX_DECODE_TOKENS_TUNABLE
        assert warps in (2, 4, 8)
        assert (hidden_size // 4) % warps == 0
        self.hidden_size = int(hidden_size)
        self.streams = int(streams)
        self.residual_width = self.streams * self.hidden_size
        self.lowrank = int(lowrank)
        self.k_steps = self.lowrank // 64
        self.max_rows = int(max_rows)
        self.max_m_tiles = (self.max_rows + 7) // 8
        self.warps = int(warps)
        self.threads = self.warps * _LANES
        self.grid_x = (self.hidden_size // 4) // self.warps
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        bottleneck: cute.Pointer,
        w_up: cute.Pointer,
        normalized: cute.Pointer,
        out_block_in: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(bottleneck, w_up, normalized, out_block_in, rows).launch(
            grid=(self.grid_x, 1, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        bottleneck: cute.Pointer,
        w_up: cute.Pointer,
        normalized: cute.Pointer,
        out_block_in: cute.Pointer,
        rows: Int32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        group = lane // 4
        quad = lane % 4
        s_a = group // 4
        s_b = s_a + Int32(2)
        dh = group % 4
        col = (Int32(cta_x) * Int32(self.warps) + warp) * Int32(4) + dh
        w_up_base = Int64(w_up.toint())
        bn_base = Int64(bottleneck.toint())
        norm_t = _flat(normalized)
        out_t = _flat(out_block_in)
        row_a_base = w_up_base + (Int64(s_a) * Int64(self.hidden_size) + Int64(col)) * Int64(self.lowrank * 2)
        row_b_base = w_up_base + (Int64(s_b) * Int64(self.hidden_size) + Int64(col)) * Int64(self.lowrank * 2)

        gacc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                gacc[mt, e] = Float32(0.0)

        wa0 = _ld_global_nc_evict_v8_u32(row_a_base + Int64(quad * 32))
        wb0 = _ld_global_nc_evict_v8_u32(row_b_base + Int64(quad * 32))
        wa1 = _ld_global_nc_evict_v8_u32(row_a_base + Int64(128 + quad * 32))
        wb1 = _ld_global_nc_evict_v8_u32(row_b_base + Int64(128 + quad * 32))
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        for kstep in cutlass.range_constexpr(self.k_steps):
            k_off = Int64(kstep * 128 + quad * 32)
            if cutlass.const_expr(kstep == 0):
                wa, wb = wa0, wb0
            elif cutlass.const_expr(kstep == 1):
                wa, wb = wa1, wb1
            else:
                wa = _ld_global_nc_evict_v8_u32(row_a_base + k_off)
                wb = _ld_global_nc_evict_v8_u32(row_b_base + k_off)
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                tok = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                px = bn_base + Int64(tok) * Int64(self.lowrank * 2) + k_off
                x0, x1, x2, x3 = ld_global_v4_u32(px)
                x4, x5, x6, x7 = ld_global_v4_u32(px + Int64(16))
                xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                a0, a1, a2, a3 = gacc[mt, 0], gacc[mt, 1], gacc[mt, 2], gacc[mt, 3]
                for s in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa[2 * s], wb[2 * s], wa[2 * s + 1], wb[2 * s + 1], xs[2 * s], xs[2 * s + 1]
                    )
                gacc[mt, 0], gacc[mt, 1], gacc[mt, 2], gacc[mt, 3] = a0, a1, a2, a3

        for mt in cutlass.range_constexpr(self.max_m_tiles):
            r0 = Int32(mt * 8) + quad * Int32(2)
            r1 = r0 + Int32(1)
            r0c = cutlass.min(r0, rows - Int32(1))
            r1c = cutlass.min(r1, rows - Int32(1))
            ga0 = Float32(BFloat16(_sigmoid(Float32(BFloat16(gacc[mt, 0])))))
            ga1 = Float32(BFloat16(_sigmoid(Float32(BFloat16(gacc[mt, 1])))))
            gb0 = Float32(BFloat16(_sigmoid(Float32(BFloat16(gacc[mt, 2])))))
            gb1 = Float32(BFloat16(_sigmoid(Float32(BFloat16(gacc[mt, 3])))))
            na0 = Float32(norm_t[Int64(r0c) * Int64(self.residual_width) + Int64(s_a) * Int64(self.hidden_size) + Int64(col)])
            na1 = Float32(norm_t[Int64(r1c) * Int64(self.residual_width) + Int64(s_a) * Int64(self.hidden_size) + Int64(col)])
            nb0 = Float32(norm_t[Int64(r0c) * Int64(self.residual_width) + Int64(s_b) * Int64(self.hidden_size) + Int64(col)])
            nb1 = Float32(norm_t[Int64(r1c) * Int64(self.residual_width) + Int64(s_b) * Int64(self.hidden_size) + Int64(col)])
            p0 = Float32(BFloat16(ga0 * na0)) + Float32(BFloat16(gb0 * nb0))
            p1 = Float32(BFloat16(ga1 * na1)) + Float32(BFloat16(gb1 * nb1))
            s0 = p0 + _shfl_xor_f32(p0, 16)
            s1 = p1 + _shfl_xor_f32(p1, 16)
            if s_a == Int32(0):
                if r0 < rows:
                    out_t[Int64(r0) * Int64(self.hidden_size) + Int64(col)] = BFloat16(s0 * Float32(0.25))
                if r1 < rows:
                    out_t[Int64(r1) * Int64(self.hidden_size) + Int64(col)] = BFloat16(s1 * Float32(0.25))


@dataclass(frozen=True, kw_only=True)
class DecodeCombineMixPdlQuery:
    """Problem geometry for preparation-time 3-stage PDL decode hyperconnection tuning."""

    tokens: int
    hidden_size: int
    lowrank: int
    has_next_injection: bool = True
    fuse_mlp: bool = False
    use_pdl: bool = True
    autotune_effort: str = "default"
    steer_rank: int = 0
    steer_oblique: bool = False


@dataclass(frozen=True, kw_only=True)
class DecodeCombineMixPdlConfig:
    """Schedule selection for the 3-stage PDL decode hyperconnection chain."""

    cn_warps: int
    down_variant: str
    down_split_k: int
    down_warps: int
    gate_warps: int

    def to_dict(self) -> dict[str, object]:
        return {
            "cn_warps": int(self.cn_warps),
            "down_variant": str(self.down_variant),
            "down_split_k": int(self.down_split_k),
            "down_warps": int(self.down_warps),
            "gate_warps": int(self.gate_warps),
        }

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> DecodeCombineMixPdlConfig:
        expected = {
            "cn_warps",
            "down_variant",
            "down_split_k",
            "down_warps",
            "gate_warps",
        }
        if set(payload) != expected:
            raise ValueError(f"decode PDL config fields must be {expected}")
        for key in ("cn_warps", "down_split_k", "down_warps", "gate_warps"):
            if type(payload[key]) is not int:
                raise TypeError(f"decode PDL config {key} must be an int, got {payload[key]!r}")
        if type(payload["down_variant"]) is not str:
            raise TypeError(f"decode PDL config down_variant must be a str, got {payload["down_variant"]!r}")
        return cls(
            cn_warps=payload["cn_warps"],
            down_variant=payload["down_variant"],
            down_split_k=payload["down_split_k"],
            down_warps=payload["down_warps"],
            gate_warps=payload["gate_warps"],
        )


def _validate_steer_rank(steer_rank: int, fuse_mlp: bool) -> None:
    if type(steer_rank) is not int or steer_rank not in (0, 1, 2, 3):
        raise ValueError(f"decode PDL combine_mix supports steer_rank in (0, 1, 2, 3), got {steer_rank!r}")
    if steer_rank > 0 and fuse_mlp:
        raise ValueError("decode PDL combine_mix cannot combine inline steering with fuse_mlp")


def make_decode_combine_mix_pdl_query(
    *,
    tokens: int,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool = True,
    fuse_mlp: bool = False,
    device: torch.device | None = None,
    use_pdl: bool | None = None,
    autotune_effort: AutotuneEffort | str = "default",
    steer_rank: int = 0,
    steer_oblique: bool = False,
) -> DecodeCombineMixPdlQuery:
    """Build a ``DecodeCombineMixPdlQuery`` resolving PDL override and effort."""
    _validate_steer_rank(steer_rank, fuse_mlp)
    resolved_pdl = (
        sm120_consumer_pdl_enabled(device, default=True)
        if use_pdl is None and device is not None
        else bool(True if use_pdl is None else use_pdl)
    )
    resolved_effort = AutotuneEffort(autotune_effort).value
    return DecodeCombineMixPdlQuery(
        tokens=int(tokens),
        hidden_size=int(hidden_size),
        lowrank=int(lowrank),
        has_next_injection=bool(has_next_injection),
        fuse_mlp=bool(fuse_mlp),
        use_pdl=resolved_pdl,
        autotune_effort=resolved_effort,
        steer_rank=steer_rank,
        steer_oblique=bool(steer_oblique) if steer_rank > 0 else False,
    )


def _max_rows_for_tokens(tokens: int) -> int:
    return 1 if tokens == 1 else ((tokens + 7) // 8) * 8


def _validate_decode_pdl_query(
    query: object,
    device: DeviceIdentity | DetectedDevice | None,
) -> None:
    if not isinstance(query, DecodeCombineMixPdlQuery):
        raise TypeError("flare.hyperconnection_decode_pdl queries must be DecodeCombineMixPdlQuery")
    if type(query.tokens) is not int or not 1 <= query.tokens <= _MAX_DECODE_TOKENS_TUNABLE:
        raise ValueError(f"decode PDL tokens must be an int in 1..{_MAX_DECODE_TOKENS_TUNABLE}, got {query.tokens!r}")
    if (
        type(query.hidden_size) is not int
        or not _MIN_TUNABLE_HIDDEN_SIZE <= query.hidden_size <= _MAX_TUNABLE_HIDDEN_SIZE
        or query.hidden_size % 512 != 0
    ):
        raise ValueError(
            f"decode PDL hidden_size must be a multiple of 512 in "
            f"{_MIN_TUNABLE_HIDDEN_SIZE}..{_MAX_TUNABLE_HIDDEN_SIZE}, got {query.hidden_size!r}"
        )
    if type(query.lowrank) is not int or query.lowrank < 128 or query.lowrank % 64 != 0:
        raise ValueError(f"decode PDL lowrank must be a multiple of 64 >= 128, got {query.lowrank!r}")
    for flag_name in ("has_next_injection", "fuse_mlp", "use_pdl", "steer_oblique"):
        if type(getattr(query, flag_name)) is not bool:
            raise TypeError(f"decode PDL {flag_name} must be a bool")
    _validate_steer_rank(query.steer_rank, query.fuse_mlp)
    if query.steer_rank == 0 and query.steer_oblique:
        raise ValueError("decode PDL steer_oblique requires a positive steer_rank")
    if type(query.autotune_effort) is not str or query.autotune_effort not in ("off", "default", "audit"):
        raise ValueError(
            f"decode PDL autotune_effort must be one of 'off', 'default', 'audit', got {query.autotune_effort!r}"
        )
    identity = _unwrap_device_identity(device)
    if identity is not None:
        if identity.compute_capability[0] < 12:
            raise ValueError(
                f"flare.hyperconnection_decode_pdl requires SM120+, got {identity.compute_capability}"
            )
        if identity.sm_count < 1:
            raise ValueError(f"decode PDL requires active sm_count >= 1, got {identity.sm_count}")


def _cn_warps_values(hidden_size: int) -> tuple[int, ...]:
    packs = hidden_size // 8
    one_pass = packs // _LANES
    if one_pass > 8 and one_pass <= 16:
        return (4, 8, one_pass)
    return (4, 8)


def _m1_down_warps_values(k: int) -> tuple[int, ...]:
    blocks = k // 512
    return tuple(w for w in (2, 4, 5, 8, 10) if blocks % w == 0 and (blocks // w) >= 2)


def _default_decode_pdl_config(
    query: DecodeCombineMixPdlQuery,
    device: DeviceIdentity | DetectedDevice | None,
) -> DecodeCombineMixPdlConfig:
    k = 4 * query.hidden_size
    max_rows = _max_rows_for_tokens(query.tokens)
    identity = _unwrap_device_identity(device)
    active_sms = None if identity is None else int(identity.sm_count)
    if query.tokens == 1:
        return DecodeCombineMixPdlConfig(
            cn_warps=8,
            down_variant="m1",
            down_split_k=1,
            down_warps=_default_m1_warps(k),
            gate_warps=4,
        )
    return DecodeCombineMixPdlConfig(
        cn_warps=8,
        down_variant="dsmem16" if max_rows > _MAX_DECODE_TOKENS else "dsmem8",
        down_split_k=_default_down_split_k(active_sms),
        down_warps=8,
        gate_warps=4,
    )


def _decode_pdl_parameter_space(
    query: DecodeCombineMixPdlQuery,
    device: DeviceIdentity | DetectedDevice | None,
) -> ParameterSpace:
    k = 4 * query.hidden_size
    max_rows = _max_rows_for_tokens(query.tokens)
    max_m_tiles = (max_rows + 7) // 8
    identity = _unwrap_device_identity(device)
    active_sms = None if identity is None else int(identity.sm_count)
    default_sk = _default_down_split_k(active_sms)
    default_m1_w = _default_m1_warps(k)
    alt_m1_w = 4 if default_m1_w == 5 else 8
    is_sm121_measured = (
        identity is not None
        and identity.compute_capability == (12, 1)
        and (query.hidden_size, query.lowrank) in _SM121_DEFAULT_PRUNED_GEOMETRIES
    )

    if query.tokens == 1:
        down_variants: tuple[str, ...] = ("m1",)
        split_k_values: tuple[int, ...] = (1,)
        down_warps_values = _m1_down_warps_values(k)
    else:
        down_variants = ("dsmem8", "dsmem16") if max_rows <= _MAX_DECODE_TOKENS else ("dsmem16",)
        split_k_values = tuple(sk for sk in (1, 2, 4) if active_sms is None or sk <= active_sms)
        down_warps_values = (4, 8)

    gate_warps_values = tuple(w for w in (2, 4, 8) if (query.hidden_size // 4) % w == 0)

    def _is_legal(assignment) -> bool:
        dv = assignment["down_variant"]
        sk = int(assignment["down_split_k"])
        dw = int(assignment["down_warps"])
        if active_sms is not None and sk > active_sms:
            return False
        if dv == "m1":
            return sk == 1 and k % (dw * 512) == 0 and (k // 512) // dw >= 2
        if dv == "dsmem8":
            return (
                max_rows <= _MAX_DECODE_TOKENS
                and max_m_tiles * 64 <= dw * _LANES
                and k % (sk * dw * 64) == 0
                and (k // (sk * dw * 64)) >= 2
            )
        if dv == "dsmem16":
            return (
                max_rows <= _MAX_DECODE_TOKENS_TUNABLE
                and k % (sk * dw * 64) == 0
                and (k // (sk * dw * 64)) >= 1
            )
        return False

    def _is_default_efficient(assignment) -> bool:
        if int(assignment["cn_warps"]) < 8:
            return False
        if is_sm121_measured:
            if int(assignment["gate_warps"]) != 4:
                return False
        elif int(assignment["gate_warps"]) < 4:
            return False
        dv = assignment["down_variant"]
        sk = int(assignment["down_split_k"])
        dw = int(assignment["down_warps"])
        if dv == "m1":
            return dw in (default_m1_w, alt_m1_w)
        if dv == "dsmem8":
            return dw == 8 and sk == default_sk
        if is_sm121_measured:
            return dw == 8 and sk == default_sk
        return dw == 8 and sk in (default_sk, 1)

    return ParameterSpace.create(
        _DECODE_PDL_KNOBS,
        values={
            "cn_warps": _cn_warps_values(query.hidden_size),
            "down_variant": down_variants,
            "down_split_k": split_k_values,
            "down_warps": down_warps_values,
            "gate_warps": gate_warps_values,
        },
        predicates=(_is_legal,),
        efficiency_predicates=(_is_default_efficient,),
        autotune_effort=query.autotune_effort,
    )


def _validate_decode_pdl_config(
    query: object,
    config: object,
    device: DeviceIdentity | DetectedDevice | None,
) -> None:
    if not isinstance(config, DecodeCombineMixPdlConfig):
        raise TypeError("flare.hyperconnection_decode_pdl configs must be DecodeCombineMixPdlConfig")
    for key in ("cn_warps", "down_split_k", "down_warps", "gate_warps"):
        if type(getattr(config, key)) is not int:
            raise TypeError(f"decode PDL config {key} must be an int, got {getattr(config, key)!r}")
    if type(config.down_variant) is not str:
        raise TypeError(f"decode PDL config down_variant must be a str, got {config.down_variant!r}")
    # Validate against the full legal space (ignoring efficiency predicates) so
    # explicit pins and audit selections always pass.
    audit_query = replace(query, autotune_effort=AutotuneEffort.AUDIT.value)
    space = _decode_pdl_parameter_space(audit_query, device)
    space.validate(config.to_dict())


_DECODE_PDL_KNOBS = (
    Knob(name="cn_warps", values=None, binding=ParameterBinding.COMPILE),
    Knob(name="down_variant", values=None, binding=ParameterBinding.COMPILE),
    Knob(name="down_split_k", values=None, binding=ParameterBinding.COMPILE),
    Knob(name="down_warps", values=None, binding=ParameterBinding.COMPILE),
    Knob(name="gate_warps", values=None, binding=ParameterBinding.COMPILE),
)
_DECODE_PDL_QUERY_FIELDS = frozenset(field.name for field in fields(DecodeCombineMixPdlQuery))
_DECODE_PDL_CONFIG_FIELDS = frozenset(
    ("cn_warps", "down_variant", "down_split_k", "down_warps", "gate_warps")
)

DECODE_COMBINE_MIX_PDL_CONTRACT = TuningContract(
    component_id="flare.hyperconnection_decode_pdl",
    query_schema_version=2,
    config_schema_version=1,
    query_fields=_DECODE_PDL_QUERY_FIELDS,
    config_fields=_DECODE_PDL_CONFIG_FIELDS,
    encode_query=lambda query: {name: getattr(query, name) for name in _DECODE_PDL_QUERY_FIELDS},
    encode_config=DecodeCombineMixPdlConfig.to_dict,
    decode_config=DecodeCombineMixPdlConfig.from_config,
    validate_query=_validate_decode_pdl_query,
    validate_config=_validate_decode_pdl_config,
    default_config=_default_decode_pdl_config,
    knobs=_DECODE_PDL_KNOBS,
    parameters=_decode_pdl_parameter_space,
    materialize=lambda _query, _device, assignment: DecodeCombineMixPdlConfig.from_config(assignment),
    semantic_version=1,
    candidate_contract_version=2,
)


def _resolve_down_schedule(
    *,
    tokens: int,
    k: int,
    use_m1: bool,
    down_variant: str | None,
    down_split_k: int,
    down_warps: int | None,
) -> tuple[str, int, int]:
    use_m1_b = bool(use_m1)
    if use_m1_b and int(tokens) != 1:
        raise ValueError(f"decode PDL use_m1=True requires tokens == 1, got {tokens}")
    if use_m1_b:
        resolved_variant = "m1" if down_variant is None else str(down_variant)
        resolved_split_k = 1
        resolved_down_warps = _default_m1_warps(k) if down_warps is None else int(down_warps)
    else:
        max_rows = _max_rows_for_tokens(int(tokens))
        resolved_variant = (
            ("dsmem16" if max_rows > _MAX_DECODE_TOKENS else "dsmem8")
            if down_variant is None
            else str(down_variant)
        )
        resolved_split_k = int(down_split_k)
        resolved_down_warps = 8 if down_warps is None else int(down_warps)
    if (resolved_variant == "m1") != use_m1_b:
        raise ValueError(
            f"decode PDL down_variant={resolved_variant!r} is inconsistent with use_m1={use_m1_b}"
        )
    return resolved_variant, resolved_split_k, resolved_down_warps


@dataclass(frozen=True)
class DecodeCombineMixPdlSpec:
    tokens: int
    hidden_size: int
    lowrank: int
    has_next_injection: bool
    fuse_mlp: bool
    eps: float
    use_m1: bool
    use_pdl: bool
    cn_warps: int = 8
    down_variant: str | None = None
    down_split_k: int = 4
    down_warps: int | None = None
    gate_warps: int = 4
    steer_rank: int = 0
    steer_oblique: bool = False

    def resolved_config(self) -> DecodeCombineMixPdlConfig:
        dv, sk, dw = _resolve_down_schedule(
            tokens=int(self.tokens),
            k=4 * int(self.hidden_size),
            use_m1=bool(self.use_m1),
            down_variant=self.down_variant,
            down_split_k=int(self.down_split_k),
            down_warps=self.down_warps,
        )
        return DecodeCombineMixPdlConfig(
            cn_warps=int(self.cn_warps),
            down_variant=dv,
            down_split_k=sk,
            down_warps=dw,
            gate_warps=int(self.gate_warps),
        )


@dataclass(frozen=True)
class DecodeCombineMixPdlState:
    """Materialized 3-stage PDL decode hyperconnection state bound to a ``Plan``."""

    query: DecodeCombineMixPdlQuery
    config: DecodeCombineMixPdlConfig
    spec: DecodeCombineMixPdlSpec
    k_cn: object
    k_dn: object
    k_gt: object


_CACHE: dict[tuple[object, ...], object] = {}
register_program_cache(_CACHE)


def _cn_spec_key(
    hidden_size: int,
    fuse_mlp: bool,
    use_pdl: bool,
    cn_warps: int,
    steer_rank: int = 0,
    steer_oblique: bool = False,
) -> tuple[object, ...]:
    if steer_rank > 0:
        return ("cn", int(hidden_size), int(steer_rank), bool(steer_oblique), bool(use_pdl), int(cn_warps))
    return ("cn", int(hidden_size), bool(fuse_mlp), bool(use_pdl), int(cn_warps))


def _cn_cache_key(
    ordinal: int,
    hidden_size: int,
    fuse_mlp: bool,
    use_pdl: bool,
    cn_warps: int,
    steer_rank: int = 0,
    steer_oblique: bool = False,
) -> tuple[object, ...]:
    spec = _cn_spec_key(hidden_size, fuse_mlp, use_pdl, cn_warps, steer_rank, steer_oblique)
    return (spec[0], int(ordinal), *spec[1:])


def _dn_spec_key(
    k: int,
    lowrank: int,
    has_next_injection: bool,
    down_variant: str,
    max_rows: int,
    down_split_k: int,
    down_warps: int,
    use_pdl: bool,
) -> tuple[object, ...]:
    return (
        "dn",
        int(k),
        int(lowrank),
        bool(has_next_injection),
        str(down_variant),
        int(max_rows),
        int(down_split_k),
        int(down_warps),
        bool(use_pdl),
    )


def _dn_cache_key(
    ordinal: int,
    k: int,
    lowrank: int,
    has_next_injection: bool,
    down_variant: str,
    max_rows: int,
    down_split_k: int,
    down_warps: int,
    use_pdl: bool,
) -> tuple[object, ...]:
    spec = _dn_spec_key(
        k, lowrank, has_next_injection, down_variant, max_rows, down_split_k, down_warps, use_pdl
    )
    return (spec[0], int(ordinal), *spec[1:])


def _gt_spec_key(
    hidden_size: int,
    lowrank: int,
    max_rows: int,
    gate_warps: int,
    use_pdl: bool,
) -> tuple[object, ...]:
    return ("gt", int(hidden_size), int(lowrank), int(max_rows), int(gate_warps), bool(use_pdl))


def _gt_cache_key(
    ordinal: int,
    hidden_size: int,
    lowrank: int,
    max_rows: int,
    gate_warps: int,
    use_pdl: bool,
) -> tuple[object, ...]:
    spec = _gt_spec_key(hidden_size, lowrank, max_rows, gate_warps, use_pdl)
    return (spec[0], int(ordinal), *spec[1:])


@program_cache(scope="preparation")
def compile_decode_combine_norm_pdl(
    hidden_size: int,
    fuse_mlp: bool,
    use_pdl: bool,
    cn_warps: int,
    ordinal: int,
    steer_rank: int = 0,
    steer_oblique: bool = False,
):
    """Compile or load Stage 1 (``CombineNormMlpPdl``) without allocating tensors."""
    dev_idx = int(ordinal)
    spec_cn = _cn_spec_key(hidden_size, fuse_mlp, use_pdl, cn_warps, steer_rank, steer_oblique)
    G = cute.AddressSpace.gmem
    p_bf = make_ptr(BFloat16, 16, G, assumed_align=16)
    p_bf_2 = make_ptr(BFloat16, 2, G, assumed_align=2)
    p_f32 = make_ptr(Float32, 16, G, assumed_align=16)
    p_f32_4 = make_ptr(Float32, 4, G, assumed_align=4)
    with torch.cuda.device(dev_idx):
        return b12x_compile(
            CombineNormMlpPdl(
                hidden_size, 4, fuse_mlp, use_pdl, warps=cn_warps,
                steer_rank=steer_rank, steer_oblique=steer_oblique,
            ),
            p_bf, p_bf, p_bf, p_bf_2, p_bf_2, p_f32, p_f32, p_f32, p_f32_4, p_f32_4, p_bf, p_bf,
            Float32(1e-6), Int32(1), Int64(4), Int64(1), current_cuda_stream(dev_idx),
            compile_spec=KernelCompileSpec.from_key("recipes.mhc_pdl.combine_norm", 5, spec_cn),
        )


@program_cache(scope="preparation")
def compile_decode_down_pdl(
    k: int,
    lowrank: int,
    has_next_injection: bool,
    down_variant: str,
    max_rows: int,
    down_split_k: int,
    down_warps: int,
    use_pdl: bool,
    ordinal: int,
):
    """Compile or load Stage 2 (``DownM1Pdl`` / ``DownDsmemPdl`` / ``DownDsmem16Pdl``)."""
    dev_idx = int(ordinal)
    spec_dn = _dn_spec_key(
        k, lowrank, has_next_injection, down_variant, max_rows, down_split_k, down_warps, use_pdl
    )
    G = cute.AddressSpace.gmem
    p_bf = make_ptr(BFloat16, 16, G, assumed_align=16)
    with torch.cuda.device(dev_idx):
        if down_variant == "m1":
            return b12x_compile(
                DownM1Pdl(k, lowrank, has_next_injection, use_pdl, warps=down_warps),
                p_bf, p_bf, p_bf, p_bf, Int64(k), current_cuda_stream(dev_idx),
                compile_spec=KernelCompileSpec.from_key("recipes.mhc_pdl.down_m1", 3, spec_dn),
            )
        if down_variant == "dsmem16":
            return b12x_compile(
                DownDsmem16Pdl(
                    k, lowrank, has_next_injection,
                    max_rows=max_rows, split_k=down_split_k, warps=down_warps, use_pdl=use_pdl,
                ),
                p_bf, p_bf, p_bf, p_bf, Int32(max_rows), Int64(k), current_cuda_stream(dev_idx),
                compile_spec=KernelCompileSpec.from_key("recipes.mhc_pdl.down_dsmem_n16", 2, spec_dn),
            )
        if down_variant == "dsmem8":
            return b12x_compile(
                DownDsmemPdl(
                    k, lowrank, has_next_injection,
                    max_rows=max_rows, split_k=down_split_k, warps=down_warps, use_pdl=use_pdl,
                ),
                p_bf, p_bf, p_bf, p_bf, Int32(max_rows), Int64(k), current_cuda_stream(dev_idx),
                compile_spec=KernelCompileSpec.from_key("recipes.mhc_pdl.down_dsmem", 3, spec_dn),
            )
        raise ValueError(f"unknown decode PDL down_variant {down_variant!r}")


@program_cache(scope="preparation")
def compile_decode_gate_pdl(
    hidden_size: int,
    lowrank: int,
    max_rows: int,
    gate_warps: int,
    use_pdl: bool,
    ordinal: int,
):
    """Compile or load Stage 3 (``GateNoSyncPdl``) without allocating tensors."""
    dev_idx = int(ordinal)
    spec_gt = _gt_spec_key(hidden_size, lowrank, max_rows, gate_warps, use_pdl)
    G = cute.AddressSpace.gmem
    p_bf = make_ptr(BFloat16, 16, G, assumed_align=16)
    with torch.cuda.device(dev_idx):
        return b12x_compile(
            GateNoSyncPdl(hidden_size, 4, lowrank, max_rows=max_rows, warps=gate_warps, use_pdl=use_pdl),
            p_bf, p_bf, p_bf, p_bf, Int32(max_rows), current_cuda_stream(dev_idx),
            compile_spec=KernelCompileSpec.from_key("recipes.mhc_pdl.gate", 3, spec_gt),
        )


def _decode_pdl_weight_layout_error(
    hidden_size: int,
    lowrank: int,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    has_next_injection: bool,
) -> str | None:
    width = 4 * hidden_size
    rows = lowrank + (4 if has_next_injection else 0)
    # Packed mixers pad the projection and injection rows together to a multiple of 16.
    padded_rows = (rows + 15) // 16 * 16
    if (
        w_down.shape not in ((rows, width), (padded_rows, width))
        or w_down.dtype != torch.bfloat16
        or not w_down.is_contiguous()
    ):
        return f"w_down must be contiguous BF16 [{rows}, {width}] with optional 16-row padding"
    if w_up.shape != (width, lowrank) or w_up.dtype != torch.bfloat16 or not w_up.is_contiguous():
        return f"w_up must be contiguous BF16 [{width}, {lowrank}]"
    return None


def supports_decode_combine_mix_pdl(
    tokens: int,
    following_tokens: int,
    hidden_size: int,
    lowrank: int,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    device: torch.device,
    *,
    has_next_injection: bool = True,
) -> bool:
    """Default heuristic eligibility for the 3-stage PDL decode combine+mix path."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 12:
        return False
    if tokens != following_tokens or not 1 <= tokens <= decode_combine_mix_pdl_max_tokens(device):
        return False
    if hidden_size not in (2048, 2560) or lowrank not in (256, 320):
        return False
    return _decode_pdl_weight_layout_error(
        hidden_size, lowrank, w_down, w_up, has_next_injection=has_next_injection
    ) is None and get_active_sm_count(device) >= 1


def supports_tunable_decode_combine_mix_pdl(
    tokens: int,
    following_tokens: int,
    hidden_size: int,
    lowrank: int,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    device: torch.device,
    *,
    has_next_injection: bool = True,
) -> bool:
    """Structural eligibility for preparation-time ``DECODE_COMBINE_MIX_PDL_CONTRACT`` tuning."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 12:
        return False
    if tokens != following_tokens or not 1 <= tokens <= _MAX_DECODE_TOKENS_TUNABLE:
        return False
    if (
        not _MIN_TUNABLE_HIDDEN_SIZE <= hidden_size <= _MAX_TUNABLE_HIDDEN_SIZE
        or hidden_size % 512 != 0
        or lowrank < 128
        or lowrank % 64 != 0
    ):
        return False
    return _decode_pdl_weight_layout_error(
        hidden_size, lowrank, w_down, w_up, has_next_injection=has_next_injection
    ) is None and get_active_sm_count(device) >= 1


def _get_compiled(
    *,
    device: torch.device,
    tokens: int,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    eps: float,
    use_m1: bool,
    use_pdl: bool,
    cn_warps: int = 8,
    down_variant: str | None = None,
    down_split_k: int = 4,
    down_warps: int | None = None,
    gate_warps: int = 4,
    enforce_arch_cap: bool = True,
    steer_rank: int = 0,
    steer_oblique: bool = False,
):
    del eps
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    k = 4 * hidden_size
    max_rows = 1 if use_m1 else _max_rows_for_tokens(tokens)
    if enforce_arch_cap and not use_m1 and max_rows > _MAX_DECODE_TOKENS:
        max_cap = decode_combine_mix_pdl_max_tokens(device)
        if max_rows > max_cap:
            raise ValueError(
                f"decode_combine_mix_pdl supports at most {max_cap} tokens "
                f"on cuda:{dev_idx}, got {tokens}"
            )
    resolved_variant, resolved_split_k, resolved_down_warps = _resolve_down_schedule(
        tokens=tokens,
        k=k,
        use_m1=use_m1,
        down_variant=down_variant,
        down_split_k=down_split_k,
        down_warps=down_warps,
    )

    if steer_rank > 0 and fuse_mlp:
        raise ValueError("inline steering cannot be combined with fuse_mlp in CombineNormMlpPdl")
    key_cn = _cn_cache_key(dev_idx, hidden_size, fuse_mlp, use_pdl, cn_warps, steer_rank, steer_oblique)
    k_cn = _CACHE.get(key_cn)
    if k_cn is None:
        k_cn = compile_decode_combine_norm_pdl(
            hidden_size, fuse_mlp, use_pdl, cn_warps, dev_idx,
            steer_rank=int(steer_rank), steer_oblique=bool(steer_oblique),
        )
        _CACHE[key_cn] = k_cn

    key_dn = _dn_cache_key(
        dev_idx, k, lowrank, has_next_injection, resolved_variant,
        max_rows, resolved_split_k, resolved_down_warps, use_pdl,
    )
    k_dn = _CACHE.get(key_dn)
    if k_dn is None:
        k_dn = compile_decode_down_pdl(
            k, lowrank, has_next_injection, resolved_variant,
            max_rows, resolved_split_k, resolved_down_warps, use_pdl, dev_idx,
        )
        _CACHE[key_dn] = k_dn

    key_gt = _gt_cache_key(dev_idx, hidden_size, lowrank, max_rows, gate_warps, use_pdl)
    k_gt = _CACHE.get(key_gt)
    if k_gt is None:
        k_gt = compile_decode_gate_pdl(hidden_size, lowrank, max_rows, gate_warps, use_pdl, dev_idx)
        _CACHE[key_gt] = k_gt

    return k_cn, k_dn, k_gt


def _launch_compiled_trio(
    k_cn,
    k_dn,
    k_gt,
    *,
    residual: torch.Tensor,
    block_out: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    block_input: torch.Tensor,
    eps: float,
    use_m1: bool,
) -> None:
    rows = int(residual.shape[0])
    target = torch.device(residual.device)
    G = cute.AddressSpace.gmem
    with cuda_device_context(target, tensor=residual):
        st = current_cuda_stream(target)
        p_norm_gain = make_ptr(Float32, norm_gain.data_ptr(), G, assumed_align=16)
        p_f32_dummy = make_ptr(Float32, norm_gain.data_ptr(), G, assumed_align=4)
        run_compiled(
            k_cn,
            (
                make_ptr(BFloat16, residual.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, block_out.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, shared_projected.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, shared_gate.data_ptr(), G, assumed_align=2),
                make_ptr(BFloat16, injection.data_ptr(), G, assumed_align=2),
                p_norm_gain,
                p_norm_gain,
                p_norm_gain,
                p_f32_dummy,
                p_f32_dummy,
                make_ptr(BFloat16, combined.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, normalized.data_ptr(), G, assumed_align=16),
                Float32(eps),
                Int32(rows),
                Int64(injection.stride(0)),
                Int64(shared_gate.stride(0)),
                st,
            ),
        )
        _launch_compiled_down_gate(
            k_dn,
            k_gt,
            rows=rows,
            normalized=normalized,
            w_down=w_down,
            w_up=w_up,
            bottleneck=bottleneck,
            next_injection=next_injection,
            block_input=block_input,
            use_m1=use_m1,
            stream=st,
        )


def _launch_compiled_down_gate(
    k_dn,
    k_gt,
    *,
    rows: int,
    normalized: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    block_input: torch.Tensor,
    use_m1: bool,
    stream,
) -> None:
    G = cute.AddressSpace.gmem
    if use_m1:
        run_compiled(
            k_dn,
            (
                make_ptr(BFloat16, normalized.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, w_down.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, bottleneck.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, next_injection.data_ptr(), G, assumed_align=2),
                Int64(w_down.stride(0)),
                stream,
            ),
        )
    else:
        run_compiled(
            k_dn,
            (
                make_ptr(BFloat16, normalized.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, w_down.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, bottleneck.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, next_injection.data_ptr(), G, assumed_align=2),
                Int32(rows),
                Int64(w_down.stride(0)),
                stream,
            ),
        )
    run_compiled(
        k_gt,
        (
            make_ptr(BFloat16, bottleneck.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, w_up.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, normalized.data_ptr(), G, assumed_align=16),
            make_ptr(BFloat16, block_input.data_ptr(), G, assumed_align=16),
            Int32(rows),
            stream,
        ),
    )


def plan_decode_combine_mix_pdl(
    query: DecodeCombineMixPdlQuery,
    *,
    device: torch.device | int | str,
    eps: float = 1e-6,
    override: DecodeCombineMixPdlConfig | None = None,
) -> Plan:
    """Declare a session-managed ``Plan`` for the 3-stage PDL decode hyperconnection."""
    dev = torch.device(device)
    max_rows = _max_rows_for_tokens(query.tokens)
    k = 4 * query.hidden_size
    eps_f = float(eps)

    def compile_jobs(config: DecodeCombineMixPdlConfig, _detected) -> tuple[CompileJob, ...]:
        return (
            CompileJob.create(
                "hyperflare_recipes.components.hyperconnection_decode_pdl:compile_decode_combine_norm_pdl",
                query.hidden_size,
                query.fuse_mlp,
                query.use_pdl,
                config.cn_warps,
                CompileJob.DEVICE_ORDINAL,
                query.steer_rank,
                query.steer_oblique,
            ),
            CompileJob.create(
                "hyperflare_recipes.components.hyperconnection_decode_pdl:compile_decode_down_pdl",
                k,
                query.lowrank,
                query.has_next_injection,
                config.down_variant,
                max_rows,
                config.down_split_k,
                config.down_warps,
                query.use_pdl,
                CompileJob.DEVICE_ORDINAL,
            ),
            CompileJob.create(
                "hyperflare_recipes.components.hyperconnection_decode_pdl:compile_decode_gate_pdl",
                query.hidden_size,
                query.lowrank,
                max_rows,
                config.gate_warps,
                query.use_pdl,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected) -> DecodeCombineMixPdlState:
        cfg: DecodeCombineMixPdlConfig = selection.config
        ordinal = 0 if detected.ordinal is None else int(detected.ordinal)
        k_cn = compile_decode_combine_norm_pdl(
            query.hidden_size, query.fuse_mlp, query.use_pdl, cfg.cn_warps, ordinal,
            query.steer_rank, query.steer_oblique,
        )
        k_dn = compile_decode_down_pdl(
            k, query.lowrank, query.has_next_injection, cfg.down_variant,
            max_rows, cfg.down_split_k, cfg.down_warps, query.use_pdl, ordinal,
        )
        k_gt = compile_decode_gate_pdl(
            query.hidden_size, query.lowrank, max_rows, cfg.gate_warps, query.use_pdl, ordinal
        )
        load_programs((k_cn, k_dn, k_gt))
        spec = DecodeCombineMixPdlSpec(
            tokens=query.tokens,
            hidden_size=query.hidden_size,
            lowrank=query.lowrank,
            has_next_injection=query.has_next_injection,
            fuse_mlp=query.fuse_mlp,
            eps=eps_f,
            use_m1=(query.tokens == 1),
            use_pdl=query.use_pdl,
            cn_warps=cfg.cn_warps,
            down_variant=cfg.down_variant,
            down_split_k=cfg.down_split_k,
            down_warps=cfg.down_warps,
            gate_warps=cfg.gate_warps,
            steer_rank=query.steer_rank,
            steer_oblique=query.steer_oblique,
        )
        state = DecodeCombineMixPdlState(
            query=query,
            config=cfg,
            spec=spec,
            k_cn=k_cn,
            k_dn=k_dn,
            k_gt=k_gt,
        )
        return attach_programs(state, k_cn, k_dn, k_gt)

    return custom_plan(
        contract=DECODE_COMBINE_MIX_PDL_CONTRACT,
        query=query,
        compile_jobs=compile_jobs,
        memory_requirements=lambda _config, _detected: MemoryRequirements(),
        materialize=materialize,
        override=override,
        device=dev,
    )


def prepare_decode_combine_mix_pdl_call(
    state: DecodeCombineMixPdlState,
    *,
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> PreparedCall:
    """Build an owner-free priming ``PreparedCall`` over caller-owned scratch tensors."""
    sp = block_out if shared_projected is None else shared_projected
    sg = injection if shared_gate is None else shared_gate
    spec = state.spec

    def run() -> None:
        combined, normalized, bottleneck, next_inj, block_input = _allocate_launch_outputs(
            residual, hidden_size=spec.hidden_size, lowrank=spec.lowrank, has_next_injection=spec.has_next_injection,
        )
        if spec.steer_rank > 0:
            device = residual.device
            basis = torch.zeros((spec.steer_rank, spec.hidden_size), dtype=torch.float32, device=device)
            strength = torch.ones(spec.steer_rank, dtype=torch.float32, device=device)
            scale = torch.ones(spec.tokens, dtype=torch.float32, device=device)
            steering = _validate_steering_tensors(spec, residual, basis, basis, strength, scale)
            _launch_compiled_steered_trio(
                state.k_cn, state.k_dn, state.k_gt, residual, block_out, injection, norm_gain, w_down, w_up,
                *steering, combined, normalized, bottleneck, next_inj, block_input,
                eps=spec.eps, use_m1=spec.use_m1,
            )
            return
        _launch_compiled_trio(
            state.k_cn,
            state.k_dn,
            state.k_gt,
            residual=residual,
            block_out=block_out,
            shared_projected=sp,
            shared_gate=sg,
            injection=injection,
            norm_gain=norm_gain,
            w_down=w_down,
            w_up=w_up,
            combined=combined,
            normalized=normalized,
            bottleneck=bottleneck,
            next_injection=next_inj,
            block_input=block_input,
            eps=spec.eps,
            use_m1=spec.use_m1,
        )

    return PreparedCall(run=run, owners=())


class DecodeCombineMixPdlBenchmarkInputs:
    """Transient GPU tensors used strictly during ``PreparationSession`` candidate racing."""

    def __init__(
        self,
        query: DecodeCombineMixPdlQuery,
        device: torch.device,
        *,
        norm_gain: torch.Tensor | None = None,
        w_down: torch.Tensor | None = None,
        w_up: torch.Tensor | None = None,
    ) -> None:
        dev = torch.device(device)
        rows = query.tokens
        k = 4 * query.hidden_size
        n_down = query.lowrank + (4 if query.has_next_injection else 0)
        w_down_rows = ((n_down + 15) // 16 * 16) if query.has_next_injection else query.lowrank
        g = torch.Generator(device=dev).manual_seed(1701 + rows * 31 + query.hidden_size)
        self.residual = torch.randn((rows, k), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
        self.block_out = torch.randn((rows, query.hidden_size), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
        self.injection = torch.randn((rows, 4), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
        if query.fuse_mlp:
            self.shared_projected = (
                torch.randn((rows, query.hidden_size), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
            )
            self.shared_gate = torch.randn((rows, 1), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
        else:
            self.shared_projected = self.block_out
            self.shared_gate = self.injection
        self.steer_basis = self.steer_read_basis = self.steer_strength = self.steer_token_scale = None
        if query.steer_rank > 0:
            rank = query.steer_rank
            directions = torch.randn((query.hidden_size, rank), dtype=torch.float32, device=dev, generator=g)
            self.steer_basis = torch.linalg.qr(directions).Q.T.contiguous()
            self.steer_read_basis = self.steer_basis
            if query.steer_oblique:
                read = torch.randn((rank, query.hidden_size), dtype=torch.float32, device=dev, generator=g)
                self.steer_read_basis = torch.nn.functional.normalize(read, dim=1)
            self.steer_strength = torch.linspace(0.6, 1.4, rank, dtype=torch.float32, device=dev)
            self.steer_token_scale = torch.ones(rows, dtype=torch.float32, device=dev)
            self.steer_token_scale[1::3] = 0.0
            self.steer_token_scale[2::3] = 0.5
        self.norm_gain = (
            (1.0 + torch.randn((k,), dtype=torch.float32, device=dev, generator=g) * 0.1).contiguous()
            if norm_gain is None
            else norm_gain
        )
        self.w_down = (
            torch.randn((w_down_rows, k), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
            if w_down is None
            else w_down
        )
        self.w_up = (
            torch.randn((k, query.lowrank), dtype=torch.bfloat16, device=dev, generator=g) * 0.05
            if w_up is None
            else w_up
        )
        self.combined = torch.empty_like(self.residual)
        self.normalized = torch.empty_like(self.residual)
        self.bottleneck = torch.empty((rows, query.lowrank), dtype=torch.bfloat16, device=dev)
        self.next_injection = (
            torch.empty((rows, 4), dtype=torch.bfloat16, device=dev)
            if query.has_next_injection
            else torch.empty((1,), dtype=torch.bfloat16, device=dev)
        )
        self.block_input = torch.empty((rows, query.hidden_size), dtype=torch.bfloat16, device=dev)

    def call(
        self,
        state: DecodeCombineMixPdlState,
        *,
        norm_gain: torch.Tensor | None = None,
        w_down: torch.Tensor | None = None,
        w_up: torch.Tensor | None = None,
    ) -> PreparedCall:
        ng = self.norm_gain if norm_gain is None else norm_gain
        wd = self.w_down if w_down is None else w_down
        wu = self.w_up if w_up is None else w_up
        spec = state.spec
        steering = _validate_steering_tensors(
            spec, self.residual, self.steer_basis, self.steer_read_basis, self.steer_strength, self.steer_token_scale,
        )

        def run() -> None:
            if steering is not None:
                _launch_compiled_steered_trio(
                    state.k_cn, state.k_dn, state.k_gt, self.residual, self.block_out, self.injection, ng, wd, wu,
                    *steering, self.combined, self.normalized, self.bottleneck, self.next_injection, self.block_input,
                    eps=spec.eps, use_m1=spec.use_m1,
                )
                return
            _launch_compiled_trio(
                state.k_cn,
                state.k_dn,
                state.k_gt,
                residual=self.residual,
                block_out=self.block_out,
                shared_projected=self.shared_projected,
                shared_gate=self.shared_gate,
                injection=self.injection,
                norm_gain=ng,
                w_down=wd,
                w_up=wu,
                combined=self.combined,
                normalized=self.normalized,
                bottleneck=self.bottleneck,
                next_injection=self.next_injection,
                block_input=self.block_input,
                eps=spec.eps,
                use_m1=spec.use_m1,
            )

        output = (
            (self.combined, self.block_input, self.next_injection)
            if spec.has_next_injection
            else (self.combined, self.block_input)
        )
        return PreparedCall(run=run, output=output, produce=self._produce, owners=(self,))

    def _produce(self) -> None:
        self.combined.zero_()
        self.block_input.zero_()
        self.next_injection.zero_()


@torch.library.custom_op(
    "flare::mhc_decode_combine_mix_pdl",
    mutates_args=("combined", "normalized", "bottleneck", "next_injection", "block_input"),
)
def _mhc_decode_combine_mix_pdl(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    block_input: torch.Tensor,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    eps: float,
    use_m1: bool,
    use_pdl: bool,
    cn_warps: int,
    down_variant: str,
    down_split_k: int,
    down_warps: int,
    gate_warps: int,
) -> None:
    _check_cuda_operands_aligned(
        (residual, block_out, norm_gain, w_down, w_up, *((shared_projected,) if fuse_mlp else ()))
    )
    rows = int(residual.shape[0])
    k_cn, k_dn, k_gt = _get_compiled(
        device=residual.device,
        tokens=rows,
        hidden_size=hidden_size,
        lowrank=lowrank,
        has_next_injection=has_next_injection,
        fuse_mlp=fuse_mlp,
        eps=eps,
        use_m1=use_m1,
        use_pdl=use_pdl,
        cn_warps=cn_warps,
        down_variant=down_variant,
        down_split_k=down_split_k,
        down_warps=down_warps,
        gate_warps=gate_warps,
    )
    _launch_compiled_trio(
        k_cn,
        k_dn,
        k_gt,
        residual=residual,
        block_out=block_out,
        shared_projected=shared_projected,
        shared_gate=shared_gate,
        injection=injection,
        norm_gain=norm_gain,
        w_down=w_down,
        w_up=w_up,
        combined=combined,
        normalized=normalized,
        bottleneck=bottleneck,
        next_injection=next_injection,
        block_input=block_input,
        eps=eps,
        use_m1=use_m1,
    )


@_mhc_decode_combine_mix_pdl.register_fake
def _fake_mhc_decode_combine_mix_pdl(
    residual,
    block_out,
    shared_projected,
    shared_gate,
    injection,
    norm_gain,
    w_down,
    w_up,
    combined,
    normalized,
    bottleneck,
    next_injection,
    block_input,
    hidden_size,
    lowrank,
    has_next_injection,
    fuse_mlp,
    eps,
    use_m1,
    use_pdl,
    cn_warps,
    down_variant,
    down_split_k,
    down_warps,
    gate_warps,
) -> None:
    pass


def _require_decode_pdl_state(
    plan_handle: int,
    residual: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    block_input: torch.Tensor,
    *,
    fuse_mlp: bool = False,
    steer_oblique: bool = False,
) -> DecodeCombineMixPdlState:
    """Check the traced buffers and modes independently of the rebound schedule."""
    state = require_prepared(
        plan_from_handle(plan_handle), DECODE_COMBINE_MIX_PDL_CONTRACT.component_id, residual.device,
    )
    spec = state.spec
    if spec.fuse_mlp != fuse_mlp:
        raise ValueError("decode PDL plan fuse_mlp does not match the traced operation")
    if spec.steer_oblique != steer_oblique:
        raise ValueError("decode PDL plan steer_oblique does not match the traced operation")
    if bottleneck.shape != (spec.tokens, spec.lowrank):
        raise ValueError(f"decode PDL plan bottleneck must have shape ({spec.tokens}, {spec.lowrank})")
    if block_input.shape != (spec.tokens, spec.hidden_size):
        raise ValueError(f"decode PDL plan block_input must have shape ({spec.tokens}, {spec.hidden_size})")
    injection_shape = (spec.tokens, 4) if spec.has_next_injection else (1,)
    if next_injection.shape != injection_shape:
        raise ValueError(f"decode PDL plan next_injection must have shape {injection_shape}")
    return state


@torch.library.custom_op(
    "flare::mhc_decode_combine_mix_pdl_plan",
    mutates_args=("combined", "normalized", "bottleneck", "next_injection", "block_input"),
)
def _mhc_decode_combine_mix_pdl_plan(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    shared_projected: torch.Tensor,
    shared_gate: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    block_input: torch.Tensor,
    fuse_mlp: bool,
    plan_handle: int,
) -> None:
    state = _require_decode_pdl_state(
        plan_handle, residual, bottleneck, next_injection, block_input, fuse_mlp=fuse_mlp,
    )
    if state.spec.steer_rank != 0:
        raise ValueError("steered decode PDL plan requires steering tensors")
    _validate_launch_tensors(
        residual, block_out, injection, norm_gain, w_down, w_up, spec=state.spec,
        shared_projected=shared_projected, shared_gate=shared_gate,
    )
    _launch_compiled_trio(
        state.k_cn,
        state.k_dn,
        state.k_gt,
        residual=residual,
        block_out=block_out,
        shared_projected=shared_projected,
        shared_gate=shared_gate,
        injection=injection,
        norm_gain=norm_gain,
        w_down=w_down,
        w_up=w_up,
        combined=combined,
        normalized=normalized,
        bottleneck=bottleneck,
        next_injection=next_injection,
        block_input=block_input,
        eps=state.spec.eps,
        use_m1=state.spec.use_m1,
    )


@_mhc_decode_combine_mix_pdl_plan.register_fake
def _fake_mhc_decode_combine_mix_pdl_plan(
    residual,
    block_out,
    shared_projected,
    shared_gate,
    injection,
    norm_gain,
    w_down,
    w_up,
    combined,
    normalized,
    bottleneck,
    next_injection,
    block_input,
    fuse_mlp,
    plan_handle,
) -> None:
    pass


@torch.library.custom_op(
    "flare::mhc_decode_combine_mix_steer_pdl",
    mutates_args=("combined", "normalized", "bottleneck", "next_injection", "block_input"),
)
def _mhc_decode_combine_mix_steer_pdl(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    steer_basis: torch.Tensor,
    steer_read_basis: torch.Tensor,
    steer_strength: torch.Tensor,
    steer_token_scale: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    block_input: torch.Tensor,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
    eps: float,
    use_m1: bool,
    use_pdl: bool,
    cn_warps: int,
    down_variant: str,
    down_split_k: int,
    down_warps: int,
    gate_warps: int,
    steer_rank: int,
    steer_oblique: bool,
) -> None:
    _check_cuda_operands_aligned(
        (residual, block_out, norm_gain, w_down, w_up, steer_basis, steer_read_basis)
    )
    k_cn, k_dn, k_gt = _get_compiled(
        device=residual.device,
        tokens=int(residual.shape[0]),
        hidden_size=hidden_size,
        lowrank=lowrank,
        has_next_injection=has_next_injection,
        fuse_mlp=False,
        eps=eps,
        use_m1=use_m1,
        use_pdl=use_pdl,
        cn_warps=cn_warps,
        down_variant=down_variant,
        down_split_k=down_split_k,
        down_warps=down_warps,
        gate_warps=gate_warps,
        steer_rank=steer_rank,
        steer_oblique=steer_oblique,
    )
    _launch_compiled_steered_trio(
        k_cn, k_dn, k_gt, residual, block_out, injection, norm_gain, w_down, w_up,
        steer_basis, steer_read_basis, steer_strength, steer_token_scale,
        combined, normalized, bottleneck, next_injection, block_input, eps=eps, use_m1=use_m1,
    )


def _launch_compiled_steered_trio(
    k_cn,
    k_dn,
    k_gt,
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    steer_basis: torch.Tensor,
    steer_read_basis: torch.Tensor,
    steer_strength: torch.Tensor,
    steer_token_scale: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    block_input: torch.Tensor,
    *,
    eps: float,
    use_m1: bool,
) -> None:
    rows = int(residual.shape[0])
    target = torch.device(residual.device)
    G = cute.AddressSpace.gmem
    with cuda_device_context(target, tensor=residual):
        st = current_cuda_stream(target)
        run_compiled(
            k_cn,
            (
                make_ptr(BFloat16, residual.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, block_out.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, block_out.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, injection.data_ptr(), G, assumed_align=2),
                make_ptr(BFloat16, injection.data_ptr(), G, assumed_align=2),
                make_ptr(Float32, norm_gain.data_ptr(), G, assumed_align=16),
                make_ptr(Float32, steer_basis.data_ptr(), G, assumed_align=16),
                make_ptr(Float32, steer_read_basis.data_ptr(), G, assumed_align=16),
                make_ptr(Float32, steer_strength.data_ptr(), G, assumed_align=4),
                make_ptr(Float32, steer_token_scale.data_ptr(), G, assumed_align=4),
                make_ptr(BFloat16, combined.data_ptr(), G, assumed_align=16),
                make_ptr(BFloat16, normalized.data_ptr(), G, assumed_align=16),
                Float32(eps),
                Int32(rows),
                Int64(injection.stride(0)),
                Int64(injection.stride(0)),
                st,
            ),
        )
        _launch_compiled_down_gate(
            k_dn,
            k_gt,
            rows=rows,
            normalized=normalized,
            w_down=w_down,
            w_up=w_up,
            bottleneck=bottleneck,
            next_injection=next_injection,
            block_input=block_input,
            use_m1=use_m1,
            stream=st,
        )


@_mhc_decode_combine_mix_steer_pdl.register_fake
def _fake_mhc_decode_combine_mix_steer_pdl(
    residual,
    block_out,
    injection,
    norm_gain,
    w_down,
    w_up,
    steer_basis,
    steer_read_basis,
    steer_strength,
    steer_token_scale,
    combined,
    normalized,
    bottleneck,
    next_injection,
    block_input,
    hidden_size,
    lowrank,
    has_next_injection,
    eps,
    use_m1,
    use_pdl,
    cn_warps,
    down_variant,
    down_split_k,
    down_warps,
    gate_warps,
    steer_rank,
    steer_oblique,
) -> None:
    pass


@torch.library.custom_op(
    "flare::mhc_decode_combine_mix_steer_pdl_plan",
    mutates_args=("combined", "normalized", "bottleneck", "next_injection", "block_input"),
)
def _mhc_decode_combine_mix_steer_pdl_plan(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    steer_basis: torch.Tensor,
    steer_read_basis: torch.Tensor,
    steer_strength: torch.Tensor,
    steer_token_scale: torch.Tensor,
    combined: torch.Tensor,
    normalized: torch.Tensor,
    bottleneck: torch.Tensor,
    next_injection: torch.Tensor,
    block_input: torch.Tensor,
    steer_oblique: bool,
    plan_handle: int,
) -> None:
    state = _require_decode_pdl_state(
        plan_handle, residual, bottleneck, next_injection, block_input, steer_oblique=steer_oblique,
    )
    if state.spec.steer_rank <= 0:
        raise ValueError("unsteered decode PDL plan does not accept steering tensors")
    _validate_launch_tensors(residual, block_out, injection, norm_gain, w_down, w_up, spec=state.spec)
    _validate_steering_tensors(
        state.spec,
        residual,
        steer_basis,
        steer_read_basis,
        steer_strength,
        steer_token_scale,
    )
    _launch_compiled_steered_trio(
        state.k_cn, state.k_dn, state.k_gt, residual, block_out, injection, norm_gain, w_down, w_up,
        steer_basis, steer_read_basis, steer_strength, steer_token_scale,
        combined, normalized, bottleneck, next_injection, block_input,
        eps=state.spec.eps, use_m1=state.spec.use_m1,
    )


@_mhc_decode_combine_mix_steer_pdl_plan.register_fake
def _fake_mhc_decode_combine_mix_steer_pdl_plan(
    residual, block_out, injection, norm_gain, w_down, w_up,
    steer_basis, steer_read_basis, steer_strength, steer_token_scale,
    combined, normalized, bottleneck, next_injection, block_input, steer_oblique, plan_handle,
) -> None:
    pass


def warmup_decode_combine_mix_pdl(
    *,
    tokens: int,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
    fuse_mlp: bool,
    eps: float,
    device: torch.device,
    config: DecodeCombineMixPdlConfig | None = None,
    steer_rank: int = 0,
    steer_oblique: bool = False,
) -> DecodeCombineMixPdlSpec:
    max_tokens = decode_combine_mix_pdl_max_tokens(device)
    if not 1 <= int(tokens) <= max_tokens:
        raise ValueError(
            f"decode PDL combine_mix supports 1..{max_tokens} tokens on {device}, got {tokens}"
        )
    query = make_decode_combine_mix_pdl_query(
        tokens=tokens,
        hidden_size=hidden_size,
        lowrank=lowrank,
        has_next_injection=has_next_injection,
        fuse_mlp=fuse_mlp,
        device=device,
        autotune_effort=AutotuneEffort.OFF,
        steer_rank=steer_rank,
        steer_oblique=steer_oblique,
    )
    identity = _device_identity_for_decode_pdl(device)
    DECODE_COMBINE_MIX_PDL_CONTRACT.validate_query(query, identity)
    if config is None:
        cfg = DECODE_COMBINE_MIX_PDL_CONTRACT.default_config(query, identity)
    else:
        DECODE_COMBINE_MIX_PDL_CONTRACT.validate_config(query, config, identity)
        cfg = config
    spec = DecodeCombineMixPdlSpec(
        tokens=int(tokens),
        hidden_size=int(hidden_size),
        lowrank=int(lowrank),
        has_next_injection=bool(has_next_injection),
        fuse_mlp=bool(fuse_mlp),
        eps=float(eps),
        use_m1=(int(tokens) == 1),
        use_pdl=query.use_pdl,
        cn_warps=cfg.cn_warps,
        down_variant=cfg.down_variant,
        down_split_k=cfg.down_split_k,
        down_warps=cfg.down_warps,
        gate_warps=cfg.gate_warps,
        steer_rank=query.steer_rank,
        steer_oblique=query.steer_oblique,
    )
    _get_compiled(
        device=device,
        tokens=spec.tokens,
        hidden_size=spec.hidden_size,
        lowrank=spec.lowrank,
        has_next_injection=spec.has_next_injection,
        fuse_mlp=spec.fuse_mlp,
        eps=spec.eps,
        use_m1=spec.use_m1,
        use_pdl=spec.use_pdl,
        cn_warps=cfg.cn_warps,
        down_variant=cfg.down_variant,
        down_split_k=cfg.down_split_k,
        down_warps=cfg.down_warps,
        gate_warps=cfg.gate_warps,
        steer_rank=spec.steer_rank,
        steer_oblique=spec.steer_oblique,
    )
    return spec


def _check_cuda_operands_aligned(tensors: tuple[torch.Tensor, ...]) -> None:
    for tensor in tensors:
        if tensor.device.type == "cuda":
            ptr = concrete_data_ptr(tensor)
            if ptr is not None and (ptr % 16) != 0:
                raise ValueError("decode PDL combine_mix requires 16-byte aligned CUDA operands")


def _validate_launch_tensors(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    spec: DecodeCombineMixPdlSpec | DecodeCombineMixPdlQuery,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
) -> None:
    tokens, hidden_size, fuse_mlp = spec.tokens, spec.hidden_size, spec.fuse_mlp
    residual_width = 4 * hidden_size
    if residual.shape != (tokens, residual_width) or residual.dtype != torch.bfloat16 or not residual.is_contiguous():
        raise ValueError(
            f"decode PDL combine_mix requires contiguous BF16 [{tokens}, {residual_width}] residual, "
            f"got {tuple(residual.shape)} {residual.dtype}"
        )
    if block_out.shape != (tokens, hidden_size) or block_out.dtype != torch.bfloat16 or not block_out.is_contiguous():
        raise ValueError(
            f"decode PDL combine_mix requires contiguous BF16 [{tokens}, {hidden_size}] block_out, "
            f"got {tuple(block_out.shape)} {block_out.dtype}"
        )
    if injection.ndim != 2 or injection.shape != (tokens, 4) or injection.dtype != torch.bfloat16 or injection.stride(1) != 1:
        raise ValueError(
            f"decode PDL combine_mix requires row-contiguous BF16 [{tokens}, 4] injection, "
            f"got {tuple(injection.shape)} {injection.dtype}"
        )
    if norm_gain.shape != (residual_width,) or norm_gain.dtype != torch.float32 or not norm_gain.is_contiguous():
        raise ValueError(
            f"decode PDL combine_mix requires contiguous FP32 [{residual_width}] norm_gain, "
            f"got {tuple(norm_gain.shape)} {norm_gain.dtype}"
        )
    if w_down.device != residual.device or w_up.device != residual.device:
        raise ValueError(f"decode PDL combine_mix requires w_down and w_up on {residual.device}")
    error = _decode_pdl_weight_layout_error(
        hidden_size, spec.lowrank, w_down, w_up, has_next_injection=spec.has_next_injection,
    )
    if error is not None:
        raise ValueError(f"decode PDL combine_mix: {error}")
    if fuse_mlp:
        if shared_projected is None or shared_gate is None:
            raise ValueError("fused MLP decode PDL combine_mix requires shared_projected and shared_gate")
        if shared_projected.shape != block_out.shape or shared_projected.dtype != torch.bfloat16 or not shared_projected.is_contiguous():
            raise ValueError("fused MLP decode PDL combine_mix requires contiguous BF16 shared_projected")
        if shared_gate.ndim != 2 or shared_gate.shape != (tokens, 1) or shared_gate.dtype != torch.bfloat16:
            raise ValueError("fused MLP decode PDL combine_mix requires BF16 [tokens, 1] shared_gate")
    aligned = (
        residual,
        block_out,
        norm_gain,
        w_down,
        w_up,
        *((shared_projected,) if fuse_mlp and shared_projected is not None else ()),
    )
    _check_cuda_operands_aligned(aligned)


def _allocate_launch_outputs(
    residual: torch.Tensor,
    *,
    hidden_size: int,
    lowrank: int,
    has_next_injection: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = int(residual.shape[0])
    device = residual.device
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    bottleneck = torch.empty((rows, lowrank), dtype=torch.bfloat16, device=device)
    next_inj = (
        torch.empty((rows, 4), dtype=torch.bfloat16, device=device)
        if has_next_injection
        else torch.empty((1,), dtype=torch.bfloat16, device=device)
    )
    block_input = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=device)
    return combined, normalized, bottleneck, next_inj, block_input


def _validate_steering_tensors(
    spec: DecodeCombineMixPdlSpec | DecodeCombineMixPdlQuery,
    residual: torch.Tensor,
    steer_basis: torch.Tensor | None,
    steer_read_basis: torch.Tensor | None,
    steer_strength: torch.Tensor | None,
    steer_token_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    _validate_steer_rank(spec.steer_rank, spec.fuse_mlp)
    if spec.steer_rank == 0:
        if any(t is not None for t in (steer_basis, steer_read_basis, steer_strength, steer_token_scale)):
            raise ValueError("unsteered decode PDL combine_mix does not accept steering tensors")
        return None
    if steer_basis is None or steer_strength is None or steer_token_scale is None:
        raise ValueError("steered decode PDL combine_mix requires steer_basis, steer_strength, and steer_token_scale")
    if not spec.steer_oblique and steer_read_basis is not None and steer_read_basis is not steer_basis:
        raise ValueError("orthogonal steered decode PDL combine_mix does not accept a distinct steer_read_basis")
    if spec.steer_oblique and steer_read_basis is None:
        raise ValueError("oblique steered decode PDL combine_mix requires steer_read_basis")
    rb = steer_basis if steer_read_basis is None else steer_read_basis
    for label, tensor in (
        ("steer_basis", steer_basis),
        ("steer_read_basis", rb),
        ("steer_strength", steer_strength),
        ("steer_token_scale", steer_token_scale),
    ):
        if tensor.device != residual.device:
            raise ValueError(f"{label} must reside on {residual.device}, got {tensor.device}")
    for label, basis in (("steer_basis", steer_basis), ("steer_read_basis", rb)):
        if basis.shape != (spec.steer_rank, spec.hidden_size) or basis.dtype != torch.float32 or not basis.is_contiguous():
            raise ValueError(f"{label} must be contiguous FP32 [{spec.steer_rank}, {spec.hidden_size}]")
    if steer_strength.shape != (spec.steer_rank,) or steer_strength.dtype != torch.float32 or not steer_strength.is_contiguous():
        raise ValueError(f"steer_strength must be contiguous FP32 [{spec.steer_rank}]")
    if (
        steer_token_scale.shape not in ((spec.tokens,), (spec.tokens, 1))
        or steer_token_scale.dtype != torch.float32
        or not steer_token_scale.is_contiguous()
    ):
        raise ValueError(f"steer_token_scale must be contiguous FP32 [{spec.tokens}] or [{spec.tokens}, 1]")
    _check_cuda_operands_aligned((steer_basis, rb))
    return steer_basis, rb, steer_strength, steer_token_scale.view(-1)


def launch_decode_combine_mix_pdl(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    spec: DecodeCombineMixPdlSpec,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    steer_basis: torch.Tensor | None = None,
    steer_read_basis: torch.Tensor | None = None,
    steer_strength: torch.Tensor | None = None,
    steer_token_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    _validate_launch_tensors(
        residual, block_out, injection, norm_gain, w_down, w_up, spec=spec,
        shared_projected=shared_projected, shared_gate=shared_gate,
    )
    steering = _validate_steering_tensors(
        spec, residual, steer_basis, steer_read_basis, steer_strength, steer_token_scale,
    )
    cfg = spec.resolved_config()
    combined, normalized, bottleneck, next_inj, block_input = _allocate_launch_outputs(
        residual,
        hidden_size=spec.hidden_size,
        lowrank=spec.lowrank,
        has_next_injection=spec.has_next_injection,
    )
    if steering is not None:
        _mhc_decode_combine_mix_steer_pdl(
            residual, block_out, injection, norm_gain, w_down, w_up, *steering,
            combined, normalized, bottleneck, next_inj, block_input,
            spec.hidden_size, spec.lowrank, spec.has_next_injection,
            spec.eps, spec.use_m1, spec.use_pdl,
            cfg.cn_warps, cfg.down_variant, cfg.down_split_k, cfg.down_warps, cfg.gate_warps,
            spec.steer_rank, spec.steer_oblique,
        )
        return combined, block_input, (next_inj if spec.has_next_injection else None)
    sp = block_out if shared_projected is None else shared_projected
    sg = injection if shared_gate is None else shared_gate
    _mhc_decode_combine_mix_pdl(
        residual, block_out, sp, sg, injection, norm_gain, w_down, w_up,
        combined, normalized, bottleneck, next_inj, block_input,
        spec.hidden_size, spec.lowrank, spec.has_next_injection, spec.fuse_mlp,
        spec.eps, spec.use_m1, spec.use_pdl,
        cfg.cn_warps, cfg.down_variant, cfg.down_split_k, cfg.down_warps, cfg.gate_warps,
    )
    return combined, block_input, (next_inj if spec.has_next_injection else None)


def launch_decode_combine_mix_pdl_plan(
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor,
    norm_gain: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    plan: Plan,
    shared_projected: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    steer_basis: torch.Tensor | None = None,
    steer_read_basis: torch.Tensor | None = None,
    steer_strength: torch.Tensor | None = None,
    steer_token_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Launch a session-prepared ``plan_decode_combine_mix_pdl`` plan (CUDA-graph & Inductor safe)."""
    if not isinstance(plan, Plan):
        raise TypeError(
            f"{DECODE_COMBINE_MIX_PDL_CONTRACT.component_id} requires a Plan, got {type(plan).__name__}"
        )
    if plan.component_id != DECODE_COMBINE_MIX_PDL_CONTRACT.component_id:
        raise ValueError(
            f"plan belongs to {plan.component_id}, not {DECODE_COMBINE_MIX_PDL_CONTRACT.component_id}"
        )
    query = plan.query
    if not isinstance(query, DecodeCombineMixPdlQuery):
        raise TypeError(
            f"{DECODE_COMBINE_MIX_PDL_CONTRACT.component_id} plan query must be DecodeCombineMixPdlQuery"
        )
    _validate_launch_tensors(
        residual, block_out, injection, norm_gain, w_down, w_up, spec=query,
        shared_projected=shared_projected, shared_gate=shared_gate,
    )
    steering = _validate_steering_tensors(
        query, residual, steer_basis, steer_read_basis, steer_strength, steer_token_scale,
    )
    combined, normalized, bottleneck, next_inj, block_input = _allocate_launch_outputs(
        residual,
        hidden_size=query.hidden_size,
        lowrank=query.lowrank,
        has_next_injection=query.has_next_injection,
    )
    if steering is not None:
        _mhc_decode_combine_mix_steer_pdl_plan(
            residual, block_out, injection, norm_gain, w_down, w_up, *steering,
            combined, normalized, bottleneck, next_inj, block_input, query.steer_oblique, plan.handle,
        )
        return combined, block_input, (next_inj if query.has_next_injection else None)
    sp = block_out if shared_projected is None else shared_projected
    sg = injection if shared_gate is None else shared_gate
    _mhc_decode_combine_mix_pdl_plan(
        residual, block_out, sp, sg, injection, norm_gain, w_down, w_up,
        combined, normalized, bottleneck, next_inj, block_input,
        query.fuse_mlp, plan.handle,
    )
    return combined, block_input, (next_inj if query.has_next_injection else None)
