# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
#
# Portions of Sm103InlineCsfGroupedGemmKernel and Sm100BlockScaledMoeEpilogue
# are adapted from FlashInfer / CUTLASS moe_swap_ab_kernel.py (BSD-3-Clause):
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software
#    without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""SM103 inline 1-bit MXFP4-CSF block-scaled swap-AB grouped GEMM and MoE wrapper.

Decompresses HBM-resident 1-bit palette+delta-exception UE8M0 weight scales
(``Sm103Mxfp4CsfPlane``) inline inside the Blackwell swap-AB block-scaled
grouped GEMM directly into ``sSFA`` shared memory:

- Eliminates both the standalone scale-expansion kernel launch and all external
  uncompressed scale scratch buffers.
- Decouples CSF decoding onto a dedicated warp (Warp 3 when the CLC scheduler
  is inactive, or Warp 1 alongside gather relay when CLC owns Warp 3) so Warp 0
  issues weight TMA transfers without blocking on CSF loads.
- Uses 2-slot double-buffered ``cp.async.bulk.shared::cta.global`` staging in
  free SMEM headroom (zero loss of operand pipeline stages) to prefetch the
  next tile's ``bases``, ``codes``, ``tile_exc_offsets``, and ``exc_u16``
  asynchronously while the current tile's K-loop executes, hoisting 4x-splatted
  per-row palette bases in registers outside the K-loop.
- Decodes 64-byte bitmasks into 512-byte ``[32, 4, 4]`` CuTe MMA scale tiles
  via 128-bit ``st.shared::cta.v4.u32`` stores across all 32 lanes of the CSF
  warp, and patches sparse near exceptions in-place in shared memory using
  ``ld.shared::cta.u8`` + signed delta + ``st.shared::cta.u8`` without global
  base reloads (every exception has 1-bit code 0, so the vectorized store
  already placed the exact row base at ``dst_tile[pos]``). Tiles whose
  exception payload exceeds the SMEM staging cap fall back transparently to
  global loads, and far exceptions are gated by a compile-time constant so
  zero-far-exception planes emit zero extra instructions.
- Synchronizes ``sSFA`` completion via dedicated per-stage ``sfa_barriers``
  using 1-CTA ``mbarrier_arrive`` or 2-CTA cluster release/acquire barriers,
  leaving the ``tcgen05.cp`` (``sSFA -> tSFA``) and ``tcgen05.mma`` paths
  unchanged.
- Uses ``cute.arch.griddepcontrol_wait`` and
  ``cute.arch.griddepcontrol_launch_dependents`` (with ``~{memory}`` clobbers)
  for sound Programmatic Dependent Launch (PDL) overlap.
- Supports compile-time ``split_k`` (1 or 2) on FC2 with atomic fused finalize
  so low-batch FC2 fills both SM waves without extra reduction buffers.
"""

from __future__ import annotations

from copy import copy
from math import lcm
from typing import Any, Dict, Optional, Tuple, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass._mlir import ir
from cutlass._mlir.dialects import builtin, llvm
from cutlass._mlir.dialects import cute as _cute_ir
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import dsl_user_op
from flashinfer.cute_dsl.utils import (
    current_cuda_stream,
    cutlass_to_torch_dtype,
    get_cutlass_dtype,
    get_num_sm,
    make_ptr,
    torch_to_cutlass_dtype,
)
from flashinfer.fused_moe.cute_dsl.blackwell.custom_pipeline import PipelineUmmaAsync
from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_tuner import (
    canonicalize_swap_ab_tactic,
)
from flashinfer.fused_moe.cute_dsl.blackwell.utils import (
    release_gpu,
    tma_gather4 as _blockscaled_tma_gather4,
)
from flashinfer.fused_moe.cute_dsl.common.kernel_utils import (
    f32_reciprocal,
    fmin,
    gelu_tanh_f32,
    situ_f32,
    tanh_f32,
    vectorized_atomic_add_fp32x2,
)
from flashinfer.fused_moe.cute_dsl.moe_utils import (
    normalize_cute_dsl_moe_activation_type,
    validate_cute_dsl_moe_clamped_relu2_config,
    validate_cute_dsl_moe_situ_config,
)
from flashinfer.quantization.quantization_cute_dsl_utils import (
    _nvfp4_standard_quant_from_amax,
    float_to_ue8m0_fast,
    ue8m0_to_inv_scale_fast,
)
from flashinfer.tllm_enums import (
    ActivationType,
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
)
from flashinfer.utils import get_compute_capability

from hyperflare_recipes.components.sm103_mxfp4_csf import Sm103Mxfp4CsfPlane
from hyperflare_recipes.components.sm103_mxfp4_csf_lowm import (
    load_lowm_csf_ext,
    moe_unpermute_rmsnorm,
    rmsnorm_bf16_inplace,
    run_lowm_mxfp4_csf_moe,
)
from hyperflare_recipes.components.sm103_mxfp4_moe import default_sm103_mxfp4_tactic


_CUDA_GRID_Y_MAX = 65_535

_inline_csf_kernel_cache: Dict[Tuple, Any] = {}


# ---------------------------------------------------------------------------
# Low-level PTX primitives for inline 1-bit MXFP4-CSF decoding and MMA
# ---------------------------------------------------------------------------


@dsl_user_op
def _cp_async_bulk_g2s(smem_dst, gmem_src, nbytes, mbar, loc=None, ip=None):
    """Copy a 16-byte-aligned global byte range into CTA SMEM via 1D TMA bulk copy."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_dst).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_src).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[$0], [$1], $2, [$3];",
        "r,l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_u8(smem_addr, loc=None, ip=None):
    """Load one uint8 from CTA SMEM zero-extended to Uint32."""
    val = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared::cta.u8 $0, [$1];",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(val)


@dsl_user_op
def _ld_shared_u16(smem_addr, loc=None, ip=None):
    """Load one uint16 from CTA SMEM zero-extended to Uint32."""
    val = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared::cta.u16 $0, [$1];",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(val)


@dsl_user_op
def _ld_shared_s32(smem_addr, loc=None, ip=None):
    """Load one int32 from CTA SMEM."""
    val = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared::cta.s32 $0, [$1];",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(val)


@dsl_user_op
def _ld_global_nc_u8(addr, loc=None, ip=None):
    """Read-only cached global uint8 load zero-extended to Uint32."""
    val = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.u8 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(val)


@dsl_user_op
def _ld_global_nc_u16(addr, loc=None, ip=None):
    """Read-only cached global uint16 load zero-extended to Uint32."""
    val = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.u16 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(val)


@dsl_user_op
def _ld_global_nc_s32(addr, loc=None, ip=None):
    """Read-only cached global int32 load."""
    val = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.s32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(val)


@dsl_user_op
def _ld_global_nc_u32(addr, loc=None, ip=None):
    """Read-only cached global uint32 load."""
    val = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.u32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(val)


@dsl_user_op
def _st_shared_v4_u32(smem_addr, w0, w1, w2, w3, loc=None, ip=None):
    """Issue a 128-bit vectorized store of 16 decoded UE8M0 scale bytes to SMEM."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared::cta.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _patch_smem_u8_add(smem_addr, delta, loc=None, ip=None):
    """Patch one near-exception scale byte in SMEM: smem[addr] += delta.

    Every exception has 1-bit offset 0 in ``codes``, so the preceding
    ``st.shared::cta.v4.u32`` already wrote the exact row base ``b`` at
    ``smem_addr``. Reading ``b`` back from SMEM avoids any global base reload.
    """
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(delta).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 old_val, new_val; "
        "ld.shared::cta.u8 old_val, [$0]; "
        "add.s32 new_val, old_val, $1; "
        "st.shared::cta.u8 [$0], new_val; }",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_smem_u8(smem_addr, val, loc=None, ip=None):
    """Store one far-exception scale byte directly to SMEM."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared::cta.u8 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _pack_four_scales_splat(base_splat, mask4):
    """Expand 4 1-bit offsets into 4 packed UE8M0 bytes added to 4x-splatted base.

    For ``mask4 in [0, 15]``, multiplying by ``0x00204081`` places bit ``i`` at
    byte ``i`` bit 0 without inter-bit carries; masking with ``0x01010101``
    yields the four byte-wise +0/+1 increments. Because ``base <= 254``,
    ``base_splat + bits`` never carries across byte lanes.
    """
    bits = (mask4 * cutlass.Uint32(0x00204081)) & cutlass.Uint32(0x01010101)
    return base_splat + bits


@dsl_user_op
def _copy_gather_sf(destination, source, issue, load, loc=None, ip=None):
    """Copy one SF word, zeroing MMA padding and skipping unused rows."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(destination.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int64(source.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int32(issue).ir_value(loc=loc, ip=ip),
            cutlass.Int32(load).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred issue, ignore_source; "
        "setp.ne.b32 issue, $2, 0; setp.eq.b32 ignore_source, $3, 0; "
        "@issue cp.async.ca.shared.global [$0], [$1], 4, ignore_source; }",
        "r,l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _gather_mbarrier_arrive(mbarrier, cta_group_size, loc=None, ip=None):
    """Publish this CTA's completed shared-memory inputs to the MMA leader."""
    if cta_group_size == 1:
        cute.arch.mbarrier_arrive(mbarrier, loc=loc, ip=ip)
        return
    elif cta_group_size != 2:
        raise ValueError("Gather publication requires one or two CTAs")
    llvm.inline_asm(
        None,
        [cutlass.Int32(mbarrier.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 leader_bar; "
        "mapa.shared::cluster.u32 leader_bar, $0, 0; "
        "fence.release.sync_restrict::shared::cta.cluster; "
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [leader_bar]; }",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _gather_mbarrier_wait(mbarrier, phase, cta_group_size, loc=None, ip=None):
    """Acquire the shared-memory inputs after the gathered phase."""
    if cta_group_size == 1:
        cute.arch.mbarrier_wait(mbarrier, phase, loc=loc, ip=ip)
        return
    elif cta_group_size != 2:
        raise ValueError("Gather publication requires one or two CTAs")
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(mbarrier.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred complete; "
        "wait_loop: "
        "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 "
        "complete, [$0], $1, 10000000; "
        "@complete bra.uni wait_done; "
        "bra.uni wait_loop; "
        "wait_done: "
        "fence.acquire.sync_restrict::shared::cluster.cluster; }",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _blockscaled_tma_sfb(
    atom,
    destination,
    mbarrier,
    k_block,
    row_block,
    cta_group,
    cache_policy,
    loc=None,
    ip=None,
):
    """Load one canonical 128-row SF block, replicated in each CTA."""
    executable = _cute_nvgpu_ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    descriptor_type = _cute_ir.PtrType.get(
        _cute_nvgpu_ir.TmaDescriptorTiledType.get(), AddressSpace.generic, 64
    )
    descriptor = _cute_nvgpu_ir.get_tma_desc_addr(
        descriptor_type, executable, loc=loc, ip=ip
    )
    barrier = cutlass.Int32(mbarrier.toint())
    if cta_group == 2:
        # Both CTAs contribute their full local SFB tile to the leader barrier.
        barrier = barrier & cutlass.Int32(-16777217)
    elif cta_group != 1:
        raise ValueError("Unsupported TMA CTA group")
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(destination.toint()).ir_value(loc=loc, ip=ip),
            descriptor.toint().ir_value(loc=loc, ip=ip),
            barrier.ir_value(loc=loc, ip=ip),
            cutlass.Int32(k_block).ir_value(loc=loc, ip=ip),
            cutlass.Int32(row_block).ir_value(loc=loc, ip=ip),
            cutlass.Int64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.3d.shared::cta.global."
        f"mbarrier::complete_tx::bytes.cta_group::{cta_group}.L2::cache_hint "
        "[$0], [$1, {0, $3, $4}], [$2], $5;",
        "r,l,r,r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _blockscaled_dynamic_mma(
    acc,
    a,
    b,
    sfa,
    sfb,
    valid_tokens,
    k_tile,
    k_start,
    instruction,
    descriptor,
    tiled_mma,
    stage_k,
    native_mma_k,
    loc=None,
    ip=None,
):
    """Issue native blockscaled MMAs with a runtime token-width descriptor."""
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    cta_group = cute.size(tiled_mma.thr_id.shape)
    atom_k = cute.size(tiled_mma.shape_mnk, mode=[2])
    padded_stage_k = cute.ceil_div(stage_k, atom_k) * atom_k
    group_k = lcm(atom_k, native_mma_k)
    # Blockscaled MMA requires eight columns per CTA in the group.
    n_alignment = 8 * cta_group
    n_bits = (
        ((cutlass.Int32(valid_tokens) + n_alignment - 1) & -n_alignment) >> 3
    ) << 17
    widths = (native_mma_k,) * (
        padded_stage_k // group_k * (group_k // native_mma_k)
    ) + (atom_k,) * ((padded_stage_k % group_k) // atom_k)
    if native_mma_k == 96:
        stage_descriptors = []
        for operand in (a, b):
            value = tcgen05.make_umma_smem_desc(
                operand.iterator, operand[(None, 0, 0)].layout, "k"
            )
            value = cutlass.Uint64(builtin.unrealized_conversion_cast([i64], [value]))
            stage_descriptors.append(
                (cutlass.Uint32(value), cutlass.Uint32(value >> 32))
            )
    start = 0
    for inner_k, width in enumerate(widths):
        if native_mma_k == 96:
            values = []
            for operand, (lo, hi) in zip((a, b), stage_descriptors, strict=True):
                offset = cute.crd2idx(((0, start % 64), 0, start // 64), operand.layout)
                assert offset % 32 == 0 and (offset // 32) & 0x38 == 0
                if width == 96:
                    next_k = ((start + width - 1) // 256) * 256
                    next_offset = cute.crd2idx(
                        ((0, 0), 0, next_k // 64), operand.layout
                    )
                    assert next_offset % 32 == 0 and (next_offset // 32) & 0x38 == 0
                    address = lo & 0x3FFF
                    lo = address | ((address + next_offset // 32) << 16)
                    hi = hi | (1 << 20)
                values.append(
                    (
                        cutlass.Uint64(lo + offset // 32) | (cutlass.Uint64(hi) << 32)
                    ).ir_value()
                )
            a_value, b_value = values
            sfa_atom = sfa[(None, 0, start // 16)]
            sfb_atom = sfb[(None, 0, start // 16)]
        else:
            a_atom = a[(None, 0, inner_k)]
            b_atom = b[(None, 0, inner_k)]
            sfa_atom = sfa[(None, 0, inner_k)]
            sfb_atom = sfb[(None, 0, inner_k)]
            a_value = (
                a_atom.iterator.value
                if hasattr(a_atom.iterator, "value")
                else a_atom.iterator
            )
            b_value = (
                b_atom.iterator.value
                if hasattr(b_atom.iterator, "value")
                else b_atom.iterator
            )
        acc_atom = acc[(None, 0, 0)]
        a_desc = builtin.unrealized_conversion_cast([i64], [a_value])
        b_desc = builtin.unrealized_conversion_cast([i64], [b_value])
        a_sf = builtin.unrealized_conversion_cast([i32], [sfa_atom.iterator.value])
        b_sf = builtin.unrealized_conversion_cast([i32], [sfb_atom.iterator.value])
        dst = builtin.unrealized_conversion_cast([i32], [acc_atom.iterator.value])
        sf_id = (start // tiled_mma.op.sf_vec_size) % 4
        desc = descriptor | ((1 << 31) if width == 96 else 0)
        desc = cutlass.Int32(desc | (sf_id << 29) | (sf_id << 4)) | n_bits
        start += width
        accumulate = (k_tile != k_start) if inner_k == 0 else True
        with cute.arch.elect_one():
            llvm.inline_asm(
                None,
                [
                    dst,
                    a_desc,
                    b_desc,
                    desc.ir_value(),
                    cutlass.Int32(cutlass.Boolean(accumulate)).ir_value(),
                    a_sf,
                    b_sf,
                ],
                "{ .reg .pred p; setp.ne.b32 p, $4, 0; "
                f"tcgen05.mma.cta_group::{cta_group}.kind::{instruction} "
                "[$0], $1, $2, $3, [$5], [$6], p; }",
                "r,l,l,r,r,r,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )


@dsl_user_op
def _bulk_tensor_store(atom, source, channel, row, loc=None, ip=None):
    executable = _cute_nvgpu_ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    descriptor_type = _cute_ir.PtrType.get(
        _cute_nvgpu_ir.TmaDescriptorTiledType.get(), AddressSpace.generic, 64
    )
    descriptor = _cute_nvgpu_ir.get_tma_desc_addr(
        descriptor_type, executable, loc=loc, ip=ip
    )
    llvm.inline_asm(
        None,
        [
            descriptor.toint().ir_value(loc=loc, ip=ip),
            cutlass.Int32(source.toint()).ir_value(loc=loc, ip=ip),
            cutlass.Int32(channel).ir_value(loc=loc, ip=ip),
            cutlass.Int32(row).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
        "[$0, {$2, $3}], [$1];",
        "l,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_stmatrix4(destination, word0, word1, word2, word3, loc=None, ip=None):
    """Transpose four 8x8 BF16/FP16 fragments into token-major shared rows."""
    address = cutlass.Int32(destination.toint(loc=loc, ip=ip))
    address = address ^ ((address >> 3) & 0x70)
    llvm.inline_asm(
        None,
        [
            address.ir_value(loc=loc, ip=ip),
            word0.ir_value(loc=loc, ip=ip),
            word1.ir_value(loc=loc, ip=ip),
            word2.ir_value(loc=loc, ip=ip),
            word3.ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


def _blockscaled_tmem_view(ptr, rows, cols):
    return cute.make_tensor(
        ptr,
        cute.make_layout((((rows, cols), 1),), stride=((((1 << 16), 1), 0),)),
    )


def _blockscaled_rmem_view(values, count, offset=0):
    return cute.make_tensor(
        values.iterator + offset,
        cute.make_layout((((count,), 1),), stride=(((1,), 0),)),
    )


@cute.jit
def _blockscaled_load16x32(ptr):
    values = cute.make_rmem_tensor((16,), cutlass.Float32)
    cute.copy(
        cute.make_copy_atom(
            tcgen05.Ld16x64bOp(tcgen05.Repetition.x16), cutlass.Float32
        ),
        _blockscaled_tmem_view(ptr, 16, 32),
        _blockscaled_rmem_view(values, 16),
    )
    return values


@cute.jit
def _blockscaled_transpose16x32(values, scratch_ptr):
    """Transpose loaded values into lane=token, register=channel order."""
    perm1 = (0, 8, 2, 10, 4, 12, 6, 14, 1, 9, 3, 11, 5, 13, 7, 15)
    perm3 = (0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15)
    fragments = len(values)
    work = cute.make_rmem_tensor((16, fragments), cutlass.Float32)
    result = cute.make_rmem_tensor((16, fragments), cutlass.Float32)
    cute.arch.fence_view_async_tmem_load()
    for fragment in cutlass.range_constexpr(fragments):
        for i in cutlass.range_constexpr(16):
            result[i, fragment] = values[fragment][perm1[i]]
        cute.copy(
            cute.make_copy_atom(
                tcgen05.St16x128bOp(tcgen05.Repetition.x8), cutlass.Float32
            ),
            _blockscaled_rmem_view(result[None, fragment], 16),
            _blockscaled_tmem_view(scratch_ptr + fragment * (16 << 16), 16, 32),
        )
    cute.arch.fence_view_async_tmem_store()
    for fragment in cutlass.range_constexpr(fragments):
        cute.copy(
            cute.make_copy_atom(
                tcgen05.Ld16x64bOp(tcgen05.Repetition.x16), cutlass.Float32
            ),
            _blockscaled_tmem_view(scratch_ptr + fragment * (16 << 16), 16, 32),
            _blockscaled_rmem_view(work[None, fragment], 16),
        )
    cute.arch.fence_view_async_tmem_load()
    atom_store = cute.make_copy_atom(
        tcgen05.St32x32bOp(tcgen05.Repetition.x16), cutlass.Float32
    )
    for fragment in cutlass.range_constexpr(fragments):
        cute.copy(
            atom_store,
            _blockscaled_rmem_view(work[None, fragment], 16),
            _blockscaled_tmem_view(scratch_ptr + fragment * 16, 32, 16),
        )
    cute.arch.fence_view_async_tmem_store()
    atom_load3 = cute.make_copy_atom(
        tcgen05.Ld16x256bOp(tcgen05.Repetition.x2), cutlass.Float32
    )
    for fragment in cutlass.range_constexpr(fragments):
        for half in cutlass.range_constexpr(2):
            cute.copy(
                atom_load3,
                _blockscaled_tmem_view(
                    scratch_ptr + fragment * 16 + half * (16 << 16), 16, 16
                ),
                _blockscaled_rmem_view(work[None, fragment], 8, half * 8),
            )
    cute.arch.fence_view_async_tmem_load()
    for fragment in cutlass.range_constexpr(fragments):
        for i in cutlass.range_constexpr(16):
            result[i, fragment] = work[perm3[i], fragment]
        cute.copy(
            atom_store,
            _blockscaled_rmem_view(result[None, fragment], 16),
            _blockscaled_tmem_view(scratch_ptr + fragment * 16, 32, 16),
        )
    cute.arch.fence_view_async_tmem_store()
    atom_load4 = cute.make_copy_atom(
        tcgen05.Ld16x128bOp(tcgen05.Repetition.x4), cutlass.Float32
    )
    for fragment in cutlass.range_constexpr(fragments):
        for half in cutlass.range_constexpr(2):
            cute.copy(
                atom_load4,
                _blockscaled_tmem_view(
                    scratch_ptr + fragment * 16 + half * (16 << 16), 16, 16
                ),
                _blockscaled_rmem_view(work[None, fragment], 8, half * 8),
            )
        for i in cutlass.range_constexpr(16):
            result[i, fragment] = work[perm1[i], fragment]
    return result


@dsl_user_op
def _blockscaled_atomic_add_pair(values, output, loc=None, ip=None):
    if values.element_type == cutlass.BFloat16:
        instruction = "red.global.add.noftz.bf16x2"
    elif values.element_type == cutlass.Float16:
        instruction = "red.global.add.noftz.f16x2"
    elif values.element_type == cutlass.Float32:
        vectorized_atomic_add_fp32x2(values, output, loc=loc, ip=ip)
        return
    else:
        raise ValueError("The split MoE fused output must be BF16, FP16, or FP32")
    llvm.inline_asm(
        None,
        [
            output.iterator.llvm_ptr,
            llvm.bitcast(ir.IntegerType.get_signless(32), values.load().ir_value()),
        ],
        f"{instruction} [$0], $1;",
        "l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Epilogue (shared across FC1 ClampedRelu2+MXFP8 quant and FC2 finalize)
# ---------------------------------------------------------------------------


class Sm100BlockScaledMoeEpilogue:
    """Process each CTA's 128-channel slice of a one/two-CTA GEMM."""

    def __init__(
        self,
        mma_tiler_mnk,
        activation_type,
        scatter_output,
        per_token_scale_is_routed,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        situ_beta,
        situ_linear_beta,
        use_per_token_scale,
        use_fused_finalize,
        top_k,
        output_dtype,
        final_scale_dtype,
        sf_vec_size,
        sf_dtype,
        generate_sfc,
    ):
        if mma_tiler_mnk[0] != 128:
            raise ValueError(
                "The split block-scaled epilogue requires 128 channels per CTA"
            )
        if activation_type not in (
            None,
            ActivationType.Swiglu.value,
            ActivationType.GegluTanh.value,
            ActivationType.Relu2.value,
            ActivationType.ClampedRelu2.value,
        ):
            raise ValueError(
                f"Unsupported split block-scaled activation: {activation_type}"
            )
        if output_dtype not in (
            cutlass.Float4E2M1FN,
            cutlass.BFloat16,
            cutlass.Float16,
            cutlass.Float32,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
        ):
            raise ValueError(f"Unsupported split block-scaled output: {output_dtype}")
        if sf_vec_size not in (16, 32):
            raise ValueError("Block-scaled MoE requires SF16 or SF32")
        if sf_dtype not in (cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU):
            raise ValueError("Block-scaled MoE requires E4M3 or E8M0 scales")
        if generate_sfc and output_dtype not in (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
        ):
            raise ValueError("Scale generation requires FP4 or E4M3 output")
        if use_fused_finalize and output_dtype not in (
            cutlass.BFloat16,
            cutlass.Float16,
            cutlass.Float32,
        ):
            raise ValueError("Fused combine requires BF16, FP16, or FP32 output")
        self.bulk_tokens = 0
        self.overlap_acc = False
        self.overlap_activation_steps = 0
        self.bulk_stages = 0
        self.tile_n = mma_tiler_mnk[1]
        self.activation_type = activation_type
        self.scatter_output = scatter_output
        self.per_token_scale_is_routed = per_token_scale_is_routed
        self.gated = activation_type in (
            ActivationType.Swiglu.value,
            ActivationType.GegluTanh.value,
        )
        self.nongated = activation_type in (
            ActivationType.Relu2.value,
            ActivationType.ClampedRelu2.value,
        )
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        self.swiglu_limit = swiglu_limit
        self.situ_beta = situ_beta
        self.situ_linear_beta = situ_linear_beta
        self.use_per_token_scale = use_per_token_scale
        self.use_fused_finalize = use_fused_finalize
        self.top_k = top_k
        self.output_dtype = output_dtype
        self.final_scale_dtype = final_scale_dtype
        self.sf_vec_size = sf_vec_size
        self.sf_dtype = sf_dtype
        self.generate_sfc = generate_sfc
        self.is_mxfp8_output = (
            generate_sfc
            and output_dtype is cutlass.Float8E4M3FN
            and sf_dtype is cutlass.Float8E8M0FNU
            and sf_vec_size == 32
        )
        self.transpose_barrier = pipeline.NamedBarrier(6, 128)

    @cute.jit
    def _activate(self, up, gate, alpha):
        result = cute.make_rmem_tensor((16,), cutlass.Float32)
        for i in cutlass.range_constexpr(0, 16, 2):
            u = cute.arch.mul_packed_f32x2((up[i], up[i + 1]), (alpha, alpha))
            if cutlass.const_expr(self.nongated):
                if cutlass.const_expr(
                    self.activation_type == ActivationType.ClampedRelu2.value
                ):
                    limit = self.clamped_relu2_limit
                    inv_limit = self.clamped_relu2_inv_limit
                    u = cute.arch.mul_packed_f32x2(u, (inv_limit, inv_limit))
                    u = cute.arch.mul_packed_f32x2(
                        (
                            tanh_f32(u[0], fastmath=True),
                            tanh_f32(u[1], fastmath=True),
                        ),
                        (limit, limit),
                    )
                relu = (
                    cute.arch.fmax(u[0], cutlass.Float32(0.0)),
                    cute.arch.fmax(u[1], cutlass.Float32(0.0)),
                )
                result[i], result[i + 1] = cute.arch.mul_packed_f32x2(relu, relu)
            elif cutlass.const_expr(self.gated):
                g = cute.arch.mul_packed_f32x2((gate[i], gate[i + 1]), (alpha, alpha))
                if cutlass.const_expr(self.situ_beta is not None):
                    if cutlass.const_expr(self.situ_linear_beta is not None):
                        linear_beta = cutlass.Float32(self.situ_linear_beta)
                        inv_beta = cutlass.Float32(
                            f32_reciprocal(self.situ_linear_beta)
                        )
                        u = (
                            linear_beta * tanh_f32(u[0] * inv_beta, fastmath=True),
                            linear_beta * tanh_f32(u[1] * inv_beta, fastmath=True),
                        )
                    g = (
                        situ_f32(g[0], self.situ_beta, fastmath=True),
                        situ_f32(g[1], self.situ_beta, fastmath=True),
                    )
                elif cutlass.const_expr(
                    self.activation_type == ActivationType.GegluTanh.value
                ):
                    g = (
                        gelu_tanh_f32(g[0], fastmath=True),
                        gelu_tanh_f32(g[1], fastmath=True),
                    )
                elif cutlass.const_expr(
                    self.activation_type == ActivationType.Swiglu.value
                ):
                    limit = cutlass.Float32(self.swiglu_limit)
                    g = (fmin(g[0], limit, nan=True), fmin(g[1], limit, nan=True))
                    u = (
                        -fmin(-fmin(u[0], limit, nan=True), limit, nan=True),
                        -fmin(-fmin(u[1], limit, nan=True), limit, nan=True),
                    )
                    neg_alpha_log2e = -(
                        cutlass.Float32(self.swiglu_alpha)
                        * cutlass.Float32(1.4426950408889634)
                    )
                    arg = cute.arch.mul_packed_f32x2(
                        g,
                        (neg_alpha_log2e, neg_alpha_log2e),
                    )
                    exp = cute.arch.add_packed_f32x2(
                        (
                            cute.math.exp2(arg[0], fastmath=True),
                            cute.math.exp2(arg[1], fastmath=True),
                        ),
                        (cutlass.Float32(1.0), cutlass.Float32(1.0)),
                    )
                    g = cute.arch.mul_packed_f32x2(
                        g, (cute.arch.rcp_approx(exp[0]), cute.arch.rcp_approx(exp[1]))
                    )
                    u = cute.arch.add_packed_f32x2(
                        u,
                        (
                            cutlass.Float32(self.swiglu_beta),
                            cutlass.Float32(self.swiglu_beta),
                        ),
                    )
                result[i], result[i + 1] = cute.arch.mul_packed_f32x2(u, g)
        return result

    @cute.jit
    def _absmax(self, values):
        result = cutlass.Float32(0.0)
        for i in cutlass.range_constexpr(16):
            result = cute.arch.fmax(result, cute.arch.fmax(values[i], -values[i]))
        return result

    @cute.jit
    def _gated_sf32_absmax(self, values, scratch_ptr, warp, lane):
        """Join adjacent warps' 16-channel fragments for each token's SF32."""
        shared = cute.make_tensor(
            scratch_ptr, cute.make_layout((4, 32), stride=(32, 1))
        )
        local = self._absmax(values)
        shared[warp, lane] = local
        self.transpose_barrier.arrive_and_wait()
        result = cute.arch.fmax(local, shared[warp ^ 1, lane])
        self.transpose_barrier.arrive_and_wait()
        return result

    @cute.jit
    def _quantization_params(self, absmax, norm_const):
        if cutlass.const_expr(self.is_mxfp8_output):
            sf = float_to_ue8m0_fast(absmax * cutlass.Float32(1.0 / 448.0))
            scale = ue8m0_to_inv_scale_fast(sf)
            sf = sf.to(cutlass.Uint8)
        elif cutlass.const_expr(
            self.output_dtype == cutlass.Float4E2M1FN
            and self.sf_dtype == cutlass.Float8E4M3FN
            and self.sf_vec_size == 16
        ):
            sf, scale = _nvfp4_standard_quant_from_amax(absmax, norm_const, False)
            sf = sf.bitcast(cutlass.Float8E4M3FN)
        elif cutlass.const_expr(self.output_dtype == cutlass.Float4E2M1FN):
            sf = (absmax * cutlass.Float32(1.0 / 6.0) * norm_const).to(self.sf_dtype)
            scale = fmin(
                norm_const * cute.arch.rcp_approx(cutlass.Float32(sf)),
                cutlass.Float32(3.40282346638528859812e38),
                nan=True,
            )
        elif cutlass.const_expr(self.output_dtype == cutlass.Float8E4M3FN):
            sf = (absmax * cutlass.Float32(1.0 / 448.0) * norm_const).to(self.sf_dtype)
            scale = fmin(
                norm_const * cute.arch.rcp_approx(cutlass.Float32(sf)),
                cutlass.Float32(3.40282346638528859812e38),
                nan=True,
            )
        return sf, scale

    @cute.jit
    def _convert(self, values, output_sf, row, channel, quantization):
        converted = cute.make_rmem_tensor((16,), self.output_dtype)
        if cutlass.const_expr(self.generate_sfc):
            sf, scale = quantization
            sf_row = row + row // self.tile_n * (
                cute.ceil_div(self.tile_n, 128) * 128 - self.tile_n
            )
            if channel % self.sf_vec_size == 0:
                output_sf[sf_row, channel] = sf
            for i in cutlass.range_constexpr(0, 16, 2):
                values[i], values[i + 1] = cute.arch.mul_packed_f32x2(
                    (values[i], values[i + 1]), (scale, scale)
                )
        converted.store(values.load().to(self.output_dtype))
        return converted

    @cute.jit
    def _store_converted(self, converted, output, row, channel):
        count = (
            cute.size(converted)
            * converted.element_type.width
            // self.output_dtype.width
        )
        target = cute.recast_tensor(
            cute.coalesce(cute.local_tile(output, (1, count), (row, channel // count))),
            converted.element_type,
        )
        if cutlass.const_expr(self.use_fused_finalize):
            converted = cute.recast_tensor(converted, self.output_dtype)
            target = cute.recast_tensor(target, self.output_dtype)
            for i in cutlass.range_constexpr(0, count, 2):
                pair = cute.make_tensor(converted.iterator + i, cute.make_layout((2,)))
                target_pair = cute.make_tensor(
                    target.iterator + i, cute.make_layout((2,))
                )
                _blockscaled_atomic_add_pair(pair, target_pair)
        else:
            cute.copy(
                cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(),
                    converted.element_type,
                    num_bits_per_copy=min(256, self.output_dtype.width * count),
                ),
                converted,
                cute.coalesce(target),
            )

    @cute.jit
    def _scale_pack_transpose(self, top, bottom, scratch, alpha, token_scale, lane):
        """Transpose pairs of rounded half outputs in one 32-bit TMEM pass."""
        scaled_values = cute.make_rmem_tensor((32,), cutlass.Float32)
        scale = alpha
        if cutlass.const_expr(
            self.scatter_output
            and self.final_scale_dtype in (cutlass.BFloat16, cutlass.Float16)
        ):
            scale = cutlass.Float32(self.final_scale_dtype(scale))
        for i in cutlass.range_constexpr(16):
            if cutlass.const_expr(
                self.scatter_output
                and (self.use_per_token_scale or self.use_fused_finalize)
            ):
                native_token = 2 * i + (lane // 2) % 2
                scale = cute.arch.shuffle_sync(token_scale, native_token)
            scaled = cute.arch.mul_packed_f32x2((top[i], bottom[i]), (scale, scale))
            scaled_values[2 * i], scaled_values[2 * i + 1] = scaled
        packed = cute.make_rmem_tensor((16,), cutlass.Float32)
        packed.store(
            scaled_values.load().to(self.output_dtype).bitcast(cutlass.Float32)
        )
        words = _blockscaled_transpose16x32((packed,), scratch)[None, 0]
        halves = cute.make_rmem_tensor((32,), self.output_dtype)
        halves.store(words.load().bitcast(self.output_dtype))
        result = cute.make_rmem_tensor((32,), self.output_dtype)
        cute.autovec_copy(
            cute.composition(halves, cute.make_layout(((16, 2),), stride=((2, 1),))),
            result,
        )
        return result

    @cute.jit
    def _run_token_group(
        self,
        acc_tensor,
        output_tensor,
        output_sf_tensor,
        alpha,
        norm_const,
        per_token_scale,
        token_mapping,
        channel_start,
        route_start,
        valid_tokens,
        tidx,
        smem_scratch,
        token_start,
        fc2_output_row,
        fc2_scale,
        release_acc: cutlass.Constexpr = False,
        acc_pipeline=None,
        acc_state=None,
    ):
        warp = (tidx // 32) % 4
        lane = tidx % 32
        ptr = acc_tensor.iterator + cute.assume(token_start, divby=32)
        scratch = ptr + cute.assume(warp * (32 << 16), divby=32)
        if cutlass.const_expr(self.gated):
            up = _blockscaled_load16x32(scratch)
            gate = _blockscaled_load16x32(scratch + (16 << 16))
            if cutlass.const_expr(self.use_per_token_scale):
                transposed = _blockscaled_transpose16x32((up, gate), scratch)
                up, gate = transposed[None, 0], transposed[None, 1]
                if cutlass.const_expr(release_acc):
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipeline.consumer_release(acc_state)
                row = route_start + token_start + lane
                token_alpha = alpha
                if token_start + lane < valid_tokens:
                    token_alpha = (
                        alpha
                        * per_token_scale[
                            row
                            if self.per_token_scale_is_routed
                            else token_mapping[row] // self.top_k
                        ]
                    )
                values = self._activate(up, gate, token_alpha)
            else:
                values = self._activate(up, gate, alpha)
                values = _blockscaled_transpose16x32((values,), scratch)[None, 0]
            if cutlass.const_expr(release_acc and not self.use_per_token_scale):
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_state)
            absmax = cutlass.Float32(0.0)
            if cutlass.const_expr(self.generate_sfc):
                if cutlass.const_expr(self.sf_vec_size == 32):
                    absmax = self._gated_sf32_absmax(values, smem_scratch, warp, lane)
                elif cutlass.const_expr(self.sf_vec_size == 16):
                    absmax = self._absmax(values)
            channel = channel_start // 2 + warp * 16
            if token_start + lane < valid_tokens:
                if channel < output_tensor.shape[1]:
                    quantization = None
                    if cutlass.const_expr(self.generate_sfc):
                        quantization = self._quantization_params(absmax, norm_const)
                    converted = self._convert(
                        values,
                        output_sf_tensor,
                        route_start + token_start + lane,
                        channel,
                        quantization,
                    )
                    self._store_converted(
                        converted,
                        output_tensor,
                        route_start + token_start + lane,
                        channel,
                    )
        elif cutlass.const_expr(
            self.activation_type is None
            and self.output_dtype in (cutlass.BFloat16, cutlass.Float16)
        ):
            top = _blockscaled_load16x32(scratch)
            bottom = _blockscaled_load16x32(scratch + (16 << 16))
            converted = self._scale_pack_transpose(
                top, bottom, scratch, alpha, fc2_scale, lane
            )
            if cutlass.const_expr(release_acc):
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_state)
            if token_start + lane < valid_tokens:
                output_row = route_start + token_start + lane
                if cutlass.const_expr(self.scatter_output):
                    output_row = fc2_output_row
                for half in cutlass.range_constexpr(2):
                    channel = channel_start + warp * 32 + half * 16
                    if channel < output_tensor.shape[1]:
                        values = cute.make_tensor(
                            converted.iterator + half * 16, cute.make_layout((16,))
                        )
                        self._store_converted(
                            values, output_tensor, output_row, channel
                        )
        elif cutlass.const_expr(self.nongated or self.activation_type is None):
            top = _blockscaled_load16x32(scratch)
            bottom = _blockscaled_load16x32(scratch + (16 << 16))
            transposed = _blockscaled_transpose16x32((top, bottom), scratch)
            top, bottom = transposed[None, 0], transposed[None, 1]
            if cutlass.const_expr(release_acc):
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_state)
            row = route_start + token_start + lane
            scale = alpha
            output_row = row
            if token_start + lane < valid_tokens:
                if cutlass.const_expr(self.use_per_token_scale and self.nongated):
                    scale = (
                        scale
                        * per_token_scale[
                            row
                            if self.per_token_scale_is_routed
                            else token_mapping[row] // self.top_k
                        ]
                    )
                if cutlass.const_expr(self.scatter_output):
                    output_row = fc2_output_row
                    scale = fc2_scale
            if cutlass.const_expr(self.nongated):
                top = self._activate(top, None, scale)
                bottom = self._activate(bottom, None, scale)
            elif cutlass.const_expr(self.activation_type is None):
                for i in cutlass.range_constexpr(0, 16, 2):
                    top[i], top[i + 1] = cute.arch.mul_packed_f32x2(
                        (top[i], top[i + 1]), (scale, scale)
                    )
                    bottom[i], bottom[i + 1] = cute.arch.mul_packed_f32x2(
                        (bottom[i], bottom[i + 1]), (scale, scale)
                    )
            shared_quantization = None
            if cutlass.const_expr(self.generate_sfc and self.sf_vec_size == 32):
                absmax = cute.arch.fmax(self._absmax(top), self._absmax(bottom))
                shared_quantization = self._quantization_params(absmax, norm_const)
            channel = channel_start + warp * 32
            if token_start + lane < valid_tokens:
                if channel < output_tensor.shape[1]:
                    words_per_half = 16 * self.output_dtype.width // 32
                    converted = cute.make_rmem_tensor(
                        (2 * words_per_half,), cutlass.Uint32
                    )
                    for half in cutlass.range_constexpr(2):
                        values = top if half == 0 else bottom
                        quantization = shared_quantization
                        if cutlass.const_expr(
                            self.generate_sfc and self.sf_vec_size == 16
                        ):
                            quantization = self._quantization_params(
                                self._absmax(values), norm_const
                            )
                        fragment = self._convert(
                            values,
                            output_sf_tensor,
                            output_row,
                            channel + half * 16,
                            quantization,
                        )
                        target = cute.make_tensor(
                            converted.iterator + half * words_per_half,
                            cute.make_layout((words_per_half,)),
                        )
                        target.store(fragment.load().bitcast(cutlass.Uint32))
                    self._store_converted(converted, output_tensor, output_row, channel)

    @cute.jit
    def run_overlapping_fc1(
        self,
        acc_tensor,
        output_tensor,
        output_sf_tensor,
        alpha,
        norm_const,
        per_token_scale,
        token_mapping,
        channel_start,
        route_start,
        valid_tokens,
        tidx,
        smem_scratch,
        acc_pipeline,
        acc_state,
        channel_stride: cutlass.Constexpr,
        channel_tiles: cutlass.Constexpr,
    ):
        groups = self.tile_n // 32
        slabs = channel_tiles * groups
        for step in cutlass.range_constexpr(slabs):
            slab = (
                step + (1 - acc_state.phase) * (slabs - self.overlap_activation_steps)
            ) % slabs
            channel_tile = slab // groups
            token_start = (slab % groups) * 32
            tile = cute.make_tensor(
                acc_tensor.iterator + cute.assume(channel_tile * self.tile_n, divby=32),
                acc_tensor.layout,
            )
            if token_start < valid_tokens:
                self._run_token_group(
                    tile,
                    output_tensor,
                    output_sf_tensor,
                    alpha,
                    norm_const,
                    per_token_scale,
                    token_mapping,
                    channel_start + channel_tile * channel_stride,
                    route_start,
                    valid_tokens,
                    tidx,
                    smem_scratch,
                    token_start,
                    cutlass.Int32(0),
                    alpha,
                    step + 1 == self.overlap_activation_steps,
                    acc_pipeline,
                    acc_state,
                )
            elif cutlass.const_expr(step + 1 == self.overlap_activation_steps):
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_state)

    @cute.jit
    def _scatter_metadata(
        self,
        alpha,
        per_token_scale,
        token_mapping,
        token_final_scales,
        route_start,
        valid_tokens,
        lane,
    ):
        groups = max(1, self.tile_n // 32)
        output_rows = None
        if cutlass.const_expr(self.use_fused_finalize):
            output_rows = cute.make_rmem_tensor((groups,), cutlass.Int32)
        output_scales = cute.make_rmem_tensor((groups,), cutlass.Float32)
        for group in cutlass.range_constexpr(groups):
            if cutlass.const_expr(self.use_fused_finalize):
                output_rows[group] = 0
            output_scales[group] = alpha
            row = route_start + group * 32 + lane
            if group * 32 + lane < valid_tokens:
                route_scale = cutlass.Float32(1.0)
                if cutlass.const_expr(self.use_fused_finalize):
                    expanded = token_mapping[row]
                    output_row = expanded // self.top_k
                    route_scale = cutlass.Float32(
                        token_final_scales[output_row, expanded % self.top_k]
                    )
                if cutlass.const_expr(self.use_per_token_scale):
                    route_scale = (
                        route_scale
                        * per_token_scale[
                            row
                            if self.per_token_scale_is_routed
                            else token_mapping[row] // self.top_k
                        ]
                    )
                scale = alpha * route_scale
                if cutlass.const_expr(
                    self.final_scale_dtype in (cutlass.BFloat16, cutlass.Float16)
                ):
                    scale = cutlass.Float32(self.final_scale_dtype(scale))
                if cutlass.const_expr(self.use_fused_finalize):
                    output_rows[group] = output_row
                output_scales[group] = scale
        return output_rows, output_scales

    @cute.jit
    def _run_bulk(
        self,
        acc_tensor,
        output_tensor,
        tma_output,
        alpha,
        per_token_scale,
        token_mapping,
        channel_start,
        route_start,
        valid_tokens,
        tidx,
        smem_scratch,
        acc_pipeline,
        acc_state,
    ):
        warp = (tidx // 32) % 4
        lane = tidx % 32
        tokens = self.bulk_tokens
        stages = self.bulk_stages
        if cutlass.const_expr(tokens not in (32, 64)):
            raise ValueError("Unsupported FC2 bulk token slab")
        uniform_scale = alpha
        if cutlass.const_expr(
            self.final_scale_dtype in (cutlass.BFloat16, cutlass.Float16)
        ):
            uniform_scale = cutlass.Float32(self.final_scale_dtype(uniform_scale))
        scales = None
        if cutlass.const_expr(self.use_per_token_scale):
            _, scales = self._scatter_metadata(
                alpha,
                per_token_scale,
                token_mapping,
                None,
                route_start,
                valid_tokens,
                lane,
            )
        shared_all = cute.make_tensor(
            cute.recast_ptr(smem_scratch, dtype=self.output_dtype),
            cute.make_layout((tokens * 128, stages), stride=(1, tokens * 128)),
        )
        groups = self.tile_n // tokens
        for step in cutlass.range_constexpr(groups):
            group = step
            if cutlass.const_expr(self.overlap_acc):
                rotated_group = (step + groups - 64 // tokens) % groups
                group = (
                    step + (1 - acc_state.phase) * (groups - 64 // tokens)
                ) % groups
            if (group + 1) * tokens <= valid_tokens:
                shared = shared_all[None, step % stages]
                ptr = (
                    acc_tensor.iterator
                    + cute.assume(group * tokens, divby=32)
                    + cute.assume(warp * (32 << 16), divby=32)
                )
                packed = cute.make_rmem_tensor((tokens,), self.output_dtype)
                for half in cutlass.range_constexpr(2):
                    values = cute.make_rmem_tensor((tokens // 2,), cutlass.Float32)
                    cute.copy(
                        cute.make_copy_atom(
                            tcgen05.Ld16x256bOp(tcgen05.Repetition(tokens // 8)),
                            cutlass.Float32,
                        ),
                        _blockscaled_tmem_view(ptr + (half * 16 << 16), 16, tokens),
                        _blockscaled_rmem_view(values, tokens // 2),
                    )
                    if cutlass.const_expr(
                        self.overlap_acc and (step + 1) * tokens == 64 and half == 1
                    ):
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipeline.consumer_release(acc_state)
                    if cutlass.const_expr(self.use_per_token_scale):
                        for i in cutlass.range_constexpr(0, tokens // 2, 2):
                            token = (i // 4) * 8 + (lane % 4) * 2
                            scale = scales[step * (tokens // 32) + i // 16]
                            if cutlass.const_expr(self.overlap_acc):
                                scale = cutlass.select_(
                                    acc_state.phase == 0,
                                    scales[rotated_group * (tokens // 32) + i // 16],
                                    scale,
                                )
                            scale_pair = (
                                cute.arch.shuffle_sync(scale, token % 32),
                                cute.arch.shuffle_sync(scale, (token + 1) % 32),
                            )
                            values[i], values[i + 1] = cute.arch.mul_packed_f32x2(
                                (values[i], values[i + 1]), scale_pair
                            )
                    else:
                        for i in cutlass.range_constexpr(0, tokens // 2, 2):
                            values[i], values[i + 1] = cute.arch.mul_packed_f32x2(
                                (values[i], values[i + 1]),
                                (uniform_scale, uniform_scale),
                            )
                    converted = cute.make_tensor(
                        packed.iterator + half * (tokens // 2),
                        cute.make_layout((tokens // 2,)),
                    )
                    converted.store(values.load().to(self.output_dtype))
                words = cute.recast_tensor(packed, cutlass.Uint32)
                if cutlass.const_expr(step >= stages):
                    cute.arch.cp_async_bulk_wait_group(stages - 1, read=True)
                    self.transpose_barrier.arrive_and_wait()
                for token8 in cutlass.range_constexpr(tokens // 8):
                    address = (
                        shared.iterator
                        + (warp // 2) * tokens * 64
                        + (token8 * 8 + lane % 8) * 64
                        + (warp % 2) * 32
                        + (lane // 8) * 8
                    )
                    _bulk_stmatrix4(
                        address,
                        words[token8 * 2],
                        words[token8 * 2 + 1],
                        words[tokens // 4 + token8 * 2],
                        words[tokens // 4 + token8 * 2 + 1],
                    )
                cute.arch.fence_proxy("async.shared", space="cta")
                self.transpose_barrier.arrive_and_wait()
                if warp < 2:
                    with cute.arch.elect_one():
                        _bulk_tensor_store(
                            tma_output,
                            shared.iterator + warp * tokens * 64,
                            channel_start + warp * 64,
                            route_start + group * tokens,
                        )
                    cute.arch.cp_async_bulk_commit_group()
            elif group * tokens < valid_tokens:
                for sub in cutlass.range_constexpr(tokens // 32):
                    token_start = group * tokens + sub * 32
                    if token_start < valid_tokens:
                        scale = uniform_scale
                        if cutlass.const_expr(self.use_per_token_scale):
                            scale = scales[step * (tokens // 32) + sub]
                            if cutlass.const_expr(self.overlap_acc):
                                scale = cutlass.select_(
                                    acc_state.phase == 0,
                                    scales[rotated_group * (tokens // 32) + sub],
                                    scale,
                                )
                        self._run_token_group(
                            acc_tensor,
                            output_tensor,
                            None,
                            alpha,
                            None,
                            per_token_scale,
                            token_mapping,
                            channel_start,
                            route_start,
                            valid_tokens,
                            tidx,
                            smem_scratch,
                            token_start,
                            route_start + token_start + lane,
                            scale,
                            self.overlap_acc
                            and (step + 1) * tokens == 64
                            and sub + 1 == tokens // 32,
                            acc_pipeline,
                            acc_state,
                        )
                    elif cutlass.const_expr(
                        self.overlap_acc
                        and (step + 1) * tokens == 64
                        and sub + 1 == tokens // 32
                    ):
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipeline.consumer_release(acc_state)
            elif cutlass.const_expr(self.overlap_acc and (step + 1) * tokens == 64):
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_state)
        if valid_tokens >= tokens:
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            self.transpose_barrier.arrive_and_wait()

    @cute.jit
    def run(
        self,
        acc_tensor,
        output_tensor,
        output_sf_tensor,
        alpha,
        norm_const,
        per_token_scale,
        token_mapping,
        token_final_scales,
        channel_start,
        route_start,
        valid_tokens,
        tidx,
        smem_scratch,
        acc_pipeline=None,
        acc_state=None,
        tma_output=None,
    ):
        lane = tidx % 32
        if cutlass.const_expr(self.bulk_tokens > 0):
            if channel_start < output_tensor.shape[1]:
                self._run_bulk(
                    acc_tensor,
                    output_tensor,
                    tma_output,
                    alpha,
                    per_token_scale,
                    token_mapping,
                    channel_start,
                    route_start,
                    valid_tokens,
                    tidx,
                    smem_scratch,
                    acc_pipeline,
                    acc_state,
                )
            elif cutlass.const_expr(self.overlap_acc):
                acc_pipeline.consumer_release(acc_state)
        elif cutlass.const_expr(self.scatter_output):
            groups = max(1, self.tile_n // 32)
            output_rows = None
            output_scales = None
            if cutlass.const_expr(self.use_per_token_scale or self.use_fused_finalize):
                output_rows, output_scales = self._scatter_metadata(
                    alpha,
                    per_token_scale,
                    token_mapping,
                    token_final_scales,
                    route_start,
                    valid_tokens,
                    lane,
                )
            uniform_scale = alpha
            if cutlass.const_expr(
                self.final_scale_dtype in (cutlass.BFloat16, cutlass.Float16)
            ):
                uniform_scale = cutlass.Float32(self.final_scale_dtype(uniform_scale))
            for group in cutlass.range_constexpr(groups):
                if group * 32 < valid_tokens:
                    self._run_token_group(
                        acc_tensor,
                        output_tensor,
                        output_sf_tensor,
                        alpha,
                        norm_const,
                        per_token_scale,
                        token_mapping,
                        channel_start,
                        route_start,
                        valid_tokens,
                        tidx,
                        smem_scratch,
                        group * 32,
                        (
                            output_rows[group]
                            if cutlass.const_expr(self.use_fused_finalize)
                            else route_start + group * 32 + lane
                        ),
                        (
                            output_scales[group]
                            if cutlass.const_expr(
                                self.use_per_token_scale or self.use_fused_finalize
                            )
                            else uniform_scale
                        ),
                    )
        elif cutlass.const_expr(self.gated or self.nongated):
            for token_start in cutlass.range(0, self.tile_n, 32, unroll=1):
                if token_start < valid_tokens:
                    self._run_token_group(
                        acc_tensor,
                        output_tensor,
                        output_sf_tensor,
                        alpha,
                        norm_const,
                        per_token_scale,
                        token_mapping,
                        channel_start,
                        route_start,
                        valid_tokens,
                        tidx,
                        smem_scratch,
                        token_start,
                        cutlass.Int32(0),
                        alpha,
                    )


# ---------------------------------------------------------------------------
# Inline 1-bit MXFP4-CSF Grouped GEMM Kernel (1-CTA & 2-CTA, PDL-safe, split-K)
# ---------------------------------------------------------------------------


class Sm103InlineCsfGroupedGemmKernel:
    """Persistent one/two-CTA swap-AB grouped GEMM with inline 1-bit CSF scale decode."""

    def __init__(
        self,
        activation_dtype,
        weight_dtype,
        sf_dtype,
        sf_vec_size,
        native_mma_k,
        scatter_output,
        gather_input,
        per_token_scale_is_routed,
        k_steps,
        num_stages,
        overlap_activation_accumulators,
        pdl_signal_at,
        use_clc_scheduler,
        num_tile_info_stages,
        mma_tiler_mnk=(128, 128, 128),
        activation_type=None,
        top_k=1,
        swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
        swiglu_beta=DEFAULT_SWIGLU_BETA,
        swiglu_limit=DEFAULT_SWIGLU_LIMIT,
        situ_beta=None,
        situ_linear_beta=None,
        use_per_token_scale=False,
        use_fused_finalize=False,
        enable_pdl=False,
        output_dtype=cutlass.BFloat16,
        final_scale_dtype=cutlass.Float32,
        max_active_clusters=1,
        generate_sfc=False,
        prefetch_weights_before_wait=False,
        publish_routing_before_signal=False,
        activation_cache_policy=0,
        has_far_exceptions=False,
        split_k=1,
    ):
        if not self.is_valid_dtypes(
            activation_dtype, weight_dtype, sf_dtype, sf_vec_size
        ):
            raise ValueError(
                "Inline MXFP4-CSF grouped GEMM requires UE8M0 block-32 scales with supported operand types"
            )
        if (
            k_steps is not None and (type(k_steps) is not int or k_steps not in (4, 8))
        ) or (num_stages is not None and num_stages < 1):
            raise ValueError("Invalid block-scaled pipeline depth or K steps")
        if pdl_signal_at not in ("startup", "producer_exit"):
            raise ValueError("Unsupported PDL signal boundary")
        if use_fused_finalize and not scatter_output:
            raise ValueError("Fused finalization requires output scattering")
        if num_tile_info_stages < 1:
            raise ValueError("Tile metadata needs at least one pipeline stage")
        if split_k not in (1, 2):
            raise ValueError(f"split_k must be 1 or 2, got {split_k}")
        if split_k > 1:
            if not (use_fused_finalize and scatter_output and not gather_input):
                raise ValueError(
                    "split_k > 1 is supported only on FC2 with use_fused_finalize=True"
                )
            if use_clc_scheduler:
                raise ValueError("split_k > 1 requires use_clc_scheduler=False")
        if use_clc_scheduler and not gather_input:
            raise ValueError(
                "Inline-CSF CLC scheduling requires gather_input=True"
            )

        self.has_far_exceptions = bool(has_far_exceptions)
        self.split_k = int(split_k)
        self.use_clc_scheduler = use_clc_scheduler
        self.num_tile_info_stages = num_tile_info_stages
        self.scatter_output = scatter_output
        self.gather_input = gather_input
        self.per_token_scale_is_routed = per_token_scale_is_routed
        self.pdl_signal_at = pdl_signal_at
        self.prefetch_weights_before_wait = prefetch_weights_before_wait
        self.publish_routing_before_signal = publish_routing_before_signal
        self.activation_cache_policy = activation_cache_policy
        self.activation_dtype = activation_dtype
        self.weight_dtype = weight_dtype
        self.sf_dtype = sf_dtype
        self.sf_vec_size = sf_vec_size
        both_fp4 = (
            activation_dtype is cutlass.Float4E2M1FN
            and weight_dtype is cutlass.Float4E2M1FN
        )
        if mma_tiler_mnk[0] not in (128, 256, 512):
            raise ValueError("Unsupported logical output-channel tile")
        self.channel_tiles = max(1, mma_tiler_mnk[0] // 256)
        self.gather_k, atom_k = (256, 64) if both_fp4 else (128, 32)
        if type(native_mma_k) is not int or (
            native_mma_k != atom_k
            and not (native_mma_k == 96 and both_fp4 and sf_vec_size == 16)
        ):
            raise ValueError("Unsupported native blockscaled MMA K")
        self.native_mma_k = native_mma_k
        self.operand_alignment = 1024 if native_mma_k == 96 else 128
        if mma_tiler_mnk[2] != self.gather_k:
            raise ValueError("Unsupported public blockscaled K tile")
        self.bulk_output_bytes = self.bulk_output_element_bytes(
            mma_tiler_mnk[1],
            output_dtype,
            scatter_output,
            use_fused_finalize,
            generate_sfc,
        )
        max_release_cols = (
            cute.arch.get_max_tmem_alloc_cols("sm_100") // 2
            if overlap_activation_accumulators is not False
            else 64
        )
        if k_steps is None:
            k_steps = self._select_k_steps(
                mma_tiler_mnk,
                activation_dtype,
                weight_dtype,
                sf_vec_size,
                num_stages,
                overlap_activation_accumulators,
                max_release_cols,
                self.bulk_output_bytes,
                use_clc_scheduler,
                num_tile_info_stages,
                self.operand_alignment,
                self.gather_input,
            )
        self.k_steps = k_steps
        self.tile_k = self.gather_k * self.k_steps // 4
        mma_tiler_mnk = (
            mma_tiler_mnk[0] // self.channel_tiles,
            mma_tiler_mnk[1],
            self.tile_k,
        )
        self.unpack_weights = weight_dtype.width < activation_dtype.width
        self.a_storage_dtype = cutlass.Int8 if self.unpack_weights else weight_dtype
        self.mma_m = mma_tiler_mnk[0]
        if mma_tiler_mnk[1] not in (16, 32, 64, 128, 256):
            raise ValueError("Unsupported routed-token tile")
        self.cta_group_size = self.mma_m // 128
        self.cta_group = (
            tcgen05.CtaGroup.ONE if self.cta_group_size == 1 else tcgen05.CtaGroup.TWO
        )
        if both_fp4:
            self.instruction = "mxf4.block_scale.block32"
            self.descriptor = (self.mma_m << 20) | 0x480
        else:
            formats = {
                cutlass.Float8E4M3FN: 0,
                cutlass.Float8E5M2: 1,
                cutlass.Float4E2M1FN: 5,
            }
            self.instruction = "mxf8f6f4.block_scale.block32"
            self.descriptor = (
                (self.mma_m << 20)
                | (formats[weight_dtype] << 7)
                | (formats[activation_dtype] << 10)
            )
        if sf_dtype is cutlass.Float8E8M0FNU:
            self.descriptor |= 1 << 23
        if publish_routing_before_signal and pdl_signal_at != "startup":
            raise ValueError("Routing publication requires a startup signal")
        self.route_tile = mma_tiler_mnk[1]
        self.allocated_n = max(32, self.route_tile)
        self.physical_tiler = (self.mma_m, self.allocated_n, self.tile_k)
        self.b_rows = self.allocated_n // self.cta_group_size
        self.b_copy_rows = self.route_tile // self.cta_group_size
        self.sf_block_k = 4 * sf_vec_size
        self.sf_stage_bytes = 128 * self.tile_k // sf_vec_size
        self.sfb_row_blocks = max(1, self.allocated_n // 128)
        self.sfb_stage_bytes = self.sfb_row_blocks * self.sf_stage_bytes
        self.top_k = top_k
        self.use_fused_finalize = use_fused_finalize
        self.enable_pdl = enable_pdl
        self.max_active_clusters = max_active_clusters
        if max_active_clusters < self.cta_group_size:
            raise ValueError("The launch needs at least one complete CTA group")
        self.requested_num_stages = num_stages
        self.num_stages = num_stages
        self.threads_per_cta = 384 if gather_input else 256
        self.weight_warp = 0
        self.activation_warp = 1
        self.mma_warp = 2
        self.schedule_warp = 3
        self.overlap_acc = False
        self.acc_cols = self.allocated_n * self.channel_tiles
        self.sf_cols = self.tile_k // self.sf_vec_size
        self.sfb_cols = self.sf_cols * self.sfb_row_blocks
        scale_cols = self.sf_cols * self.channel_tiles + self.sfb_cols
        self.acc_stages, self.can_overlap_accumulators = self._accumulator_storage(
            self.acc_cols, scale_cols, max_release_cols
        )
        self.overlap_activation_accumulators = (
            self.can_overlap_accumulators
            if overlap_activation_accumulators is None
            else overlap_activation_accumulators
        )
        if self.overlap_activation_accumulators and not self.can_overlap_accumulators:
            raise ValueError("Unsupported overlapping activation accumulator geometry")
        self.tmem_cols = (
            1 << (self.acc_stages * self.acc_cols + scale_cols - 1).bit_length()
        )
        self.epilogue = Sm100BlockScaledMoeEpilogue(
            mma_tiler_mnk=(128, mma_tiler_mnk[1], mma_tiler_mnk[2]),
            activation_type=activation_type,
            scatter_output=scatter_output,
            per_token_scale_is_routed=per_token_scale_is_routed,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_per_token_scale=use_per_token_scale,
            use_fused_finalize=use_fused_finalize,
            top_k=top_k,
            output_dtype=output_dtype,
            final_scale_dtype=final_scale_dtype,
            sf_vec_size=sf_vec_size,
            sf_dtype=sf_dtype,
            generate_sfc=generate_sfc,
        )

    @staticmethod
    def bulk_output_element_bytes(
        route_tile, output_dtype, scatter_output, use_fused_finalize, generate_sfc
    ):
        return (
            output_dtype.width // 8
            if (
                scatter_output
                and not use_fused_finalize
                and output_dtype in (cutlass.BFloat16, cutlass.Float16)
                and not generate_sfc
                and route_tile >= 128
            )
            else 0
        )

    @staticmethod
    def _accumulator_storage(acc_cols, scale_cols, max_release_cols):
        capacity = cute.arch.get_max_tmem_alloc_cols("sm_100")
        stages = min(2, (capacity - scale_cols) // acc_cols)
        if stages < 1:
            raise ValueError("Not enough SM100 tensor memory for one accumulator tile")
        can_overlap = 2 * acc_cols == capacity and scale_cols <= max_release_cols
        return stages, can_overlap

    @staticmethod
    def _stage_storage_bytes(
        tile_k,
        allocated_n,
        cta_group_size,
        channel_tiles,
        activation_dtype,
        weight_dtype,
        sf_vec_size,
    ):
        return (
            128
            * tile_k
            * max(weight_dtype.width, activation_dtype.width)
            // 8
            * channel_tiles
            + allocated_n // cta_group_size * tile_k * activation_dtype.width // 8
            + 128 * tile_k // sf_vec_size * (channel_tiles + max(1, allocated_n // 128))
        )

    @staticmethod
    def _pipeline_metadata_bytes(
        num_stages,
        acc_stages,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
    ):
        # Include num_stages barriers for inline-CSF sfa_barriers in addition to operand_barriers.
        scheduler_bytes = 32 * num_tile_info_stages + 48 if use_clc_scheduler else 0
        return (
            (
                (num_stages * (3 + 2 * gather_input) + acc_stages * 2) * 8
                + 4
                + scheduler_bytes
                + 127
            )
            // 128
        ) * 128 + operand_alignment

    @staticmethod
    def _epilogue_storage(available_bytes, element_bytes):
        if element_bytes:
            for tokens, stages in ((64, 2), (32, 1)):
                scratch_bytes = tokens * 128 * stages * element_bytes
                if scratch_bytes <= available_bytes:
                    return tokens, stages, scratch_bytes
        return 0, 0, 128 * 4

    @classmethod
    def _operand_stage_capacity(
        cls,
        stage_bytes,
        bulk_output_bytes,
        acc_stages,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
    ):
        capacity = utils.get_smem_capacity_in_bytes("sm_100")
        available = (
            capacity
            - stage_bytes
            - cls._pipeline_metadata_bytes(
                1,
                acc_stages,
                use_clc_scheduler,
                num_tile_info_stages,
                operand_alignment,
                gather_input,
            )
        )
        _, _, scratch_bytes = cls._epilogue_storage(available, bulk_output_bytes)
        stages = (capacity - scratch_bytes) // stage_bytes
        while stages > 0 and (
            stages * stage_bytes
            + scratch_bytes
            + cls._pipeline_metadata_bytes(
                stages,
                acc_stages,
                use_clc_scheduler,
                num_tile_info_stages,
                operand_alignment,
                gather_input,
            )
            > capacity
        ):
            stages -= 1
        return stages

    @classmethod
    def _k_stage_capacity(
        cls,
        mma_tiler_mnk,
        activation_dtype,
        weight_dtype,
        sf_vec_size,
        max_release_cols,
        bulk_output_bytes,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
    ):
        logical_m, route_tile, tile_k = mma_tiler_mnk
        channel_tiles = max(1, logical_m // 256)
        cta_group_size = logical_m // channel_tiles // 128
        allocated_n = max(32, route_tile)
        acc_cols = allocated_n * channel_tiles
        scale_cols = (
            tile_k // sf_vec_size * (channel_tiles + max(1, allocated_n // 128))
        )
        if acc_cols + scale_cols > cute.arch.get_max_tmem_alloc_cols("sm_100"):
            return 0, False
        acc_stages, can_overlap = cls._accumulator_storage(
            acc_cols, scale_cols, max_release_cols
        )
        stage_bytes = cls._stage_storage_bytes(
            tile_k,
            allocated_n,
            cta_group_size,
            channel_tiles,
            activation_dtype,
            weight_dtype,
            sf_vec_size,
        )
        return cls._operand_stage_capacity(
            stage_bytes,
            bulk_output_bytes,
            acc_stages,
            use_clc_scheduler,
            num_tile_info_stages,
            operand_alignment,
            gather_input,
        ), can_overlap

    @classmethod
    def _select_k_steps(
        cls,
        mma_tiler_mnk,
        activation_dtype,
        weight_dtype,
        sf_vec_size,
        num_stages,
        overlap_activation_accumulators,
        max_release_cols,
        bulk_output_bytes,
        use_clc_scheduler,
        num_tile_info_stages,
        operand_alignment=128,
        gather_input=False,
    ):
        logical_m, route_tile, base_k = mma_tiler_mnk
        channel_tiles = max(1, logical_m // 256)
        allocated_n = max(32, route_tile)
        acc_cols = allocated_n * channel_tiles
        tmem_capacity = cute.arch.get_max_tmem_alloc_cols("sm_100")
        preserve_overlap = 2 * acc_cols == tmem_capacity and (
            overlap_activation_accumulators is not False
            or (bulk_output_bytes > 0 and channel_tiles == 1)
        )
        minimum_stages = 2 if num_stages is None else num_stages
        selected_steps = None
        queued_k = 0
        for steps in (8, 4):
            tile_k = base_k * steps // 4
            stage_capacity, can_overlap = cls._k_stage_capacity(
                (logical_m, route_tile, tile_k),
                activation_dtype,
                weight_dtype,
                sf_vec_size,
                max_release_cols,
                bulk_output_bytes,
                use_clc_scheduler,
                num_tile_info_stages,
                operand_alignment,
                gather_input,
            )
            if preserve_overlap and not can_overlap:
                continue
            if minimum_stages <= stage_capacity:
                stages = stage_capacity if num_stages is None else num_stages
                if stages * tile_k > queued_k:
                    selected_steps = steps
                    queued_k = stages * tile_k
        if selected_steps is not None:
            return selected_steps
        raise ValueError(
            "No supported K tile fits the requested SM100 pipeline storage"
        )

    def _operand_layouts(self, tiled_mma, num_stages):
        return (
            sm100_utils.make_smem_layout_a(
                tiled_mma,
                self.physical_tiler,
                self.a_storage_dtype,
                num_stages * self.channel_tiles,
            ),
            sm100_utils.make_smem_layout_b(
                tiled_mma, self.physical_tiler, self.activation_dtype, num_stages
            ),
            blockscaled_utils.make_smem_layout_sfa(
                tiled_mma,
                self.physical_tiler,
                self.sf_vec_size,
                num_stages * self.channel_tiles,
            ),
            blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.physical_tiler, self.sf_vec_size, num_stages
            ),
        )

    def _operand_bytes(self, layouts):
        a, b, sfa, sfb = layouts
        return (
            cute.cosize(a.outer) * self.a_storage_dtype.width // 8
            + cute.cosize(b.outer) * self.activation_dtype.width // 8
            + cute.cosize(sfa) * self.sf_dtype.width // 8
            + cute.cosize(sfb) * self.sf_dtype.width // 8
        )

    def _configure_pipeline_storage(self, tiled_mma, reduction_size):
        capacity = utils.get_smem_capacity_in_bytes("sm_100")
        stage_bytes = self._operand_bytes(self._operand_layouts(tiled_mma, 1))
        if stage_bytes != self._stage_storage_bytes(
            self.tile_k,
            self.allocated_n,
            self.cta_group_size,
            self.channel_tiles,
            self.activation_dtype,
            self.weight_dtype,
            self.sf_vec_size,
        ):
            raise ValueError(
                "SM100 operand layout no longer matches the storage planner"
            )
        num_stages = self.requested_num_stages
        if num_stages is None:
            num_stages = self._operand_stage_capacity(
                stage_bytes,
                self.bulk_output_bytes,
                self.acc_stages,
                self.use_clc_scheduler,
                self.num_tile_info_stages,
                self.operand_alignment,
                self.gather_input,
            )
            if num_stages < 1:
                raise ValueError("Not enough SM100 shared memory for one operand stage")
        self.num_stages = num_stages

        layouts = self._operand_layouts(tiled_mma, self.num_stages)
        available = (
            capacity
            - self._operand_bytes(layouts)
            - self._pipeline_metadata_bytes(
                self.num_stages,
                self.acc_stages,
                self.use_clc_scheduler,
                self.num_tile_info_stages,
                self.operand_alignment,
                self.gather_input,
            )
        )
        (self.epilogue.bulk_tokens, self.epilogue.bulk_stages, scratch_bytes) = (
            self._epilogue_storage(available, self.bulk_output_bytes)
        )
        self.epilogue_scratch_floats = scratch_bytes // 4
        if available < scratch_bytes:
            raise ValueError(
                "Blockscaled pipeline exceeds SM100 shared memory capacity"
            )
        self.a_layout, self.b_layout, self.sfa_layout, self.sfb_layout = layouts

        # Allocate 2-slot double-buffered per-tile CSF SMEM staging so tile t+1's
        # Shot #1 and Shot #2 bulk transfers overlap with tile t's K-loop. When the
        # maximum operand pipeline stage count leaves insufficient headroom for
        # 2-slot staging, trade one operand stage (keeping at least 2 stages) to
        # avoid uncoalesced global CSF loads inside the K-loop.
        free_smem = available - scratch_bytes
        tiles_c = int(reduction_size) // 128
        slice_tc = (tiles_c + self.split_k - 1) // self.split_k
        codes_bytes_ch = slice_tc * 64
        offs_bytes_ch = ((slice_tc + 1) * 4 + 31) & ~15
        bases_bytes_ch = 128
        base_need_ch = bases_bytes_ch + codes_bytes_ch + offs_bytes_ch
        exc_cap_2slot = (
            (free_smem - 256) // (2 * self.channel_tiles) - base_need_ch
        ) & ~15
        exc_cap_1slot = ((free_smem - 256) // self.channel_tiles - base_need_ch) & ~15
        if (
            self.requested_num_stages is None
            and exc_cap_2slot < 512
            and self.num_stages > 2
        ):
            self.num_stages -= 1
            layouts = self._operand_layouts(tiled_mma, self.num_stages)
            available = (
                capacity
                - self._operand_bytes(layouts)
                - self._pipeline_metadata_bytes(
                    self.num_stages,
                    self.acc_stages,
                    self.use_clc_scheduler,
                    self.num_tile_info_stages,
                    self.operand_alignment,
                    self.gather_input,
                )
            )
            (self.epilogue.bulk_tokens, self.epilogue.bulk_stages, scratch_bytes) = (
                self._epilogue_storage(available, self.bulk_output_bytes)
            )
            self.epilogue_scratch_floats = scratch_bytes // 4
            self.a_layout, self.b_layout, self.sfa_layout, self.sfb_layout = layouts
            free_smem = available - scratch_bytes
            exc_cap_2slot = (
                (free_smem - 256) // (2 * self.channel_tiles) - base_need_ch
            ) & ~15
            exc_cap_1slot = (
                (free_smem - 256) // self.channel_tiles - base_need_ch
            ) & ~15
        if exc_cap_2slot >= 512:
            exc_cap = min(4128, exc_cap_2slot)
            self.csf_smem_staged = True
            self.csf_num_slots = 2
            self.csf_bases_off_ch = 0
            self.csf_codes_off_ch = bases_bytes_ch
            self.csf_offs_off_ch = bases_bytes_ch + codes_bytes_ch
            self.csf_exc_off_ch = base_need_ch
            self.csf_exc_cap_bytes = exc_cap
            self.csf_ch_stride = base_need_ch + exc_cap
            self.csf_slot_stride = self.channel_tiles * self.csf_ch_stride
            self.csf_stage_total_bytes = 2 * self.csf_slot_stride
        elif exc_cap_1slot >= 512:
            exc_cap = min(4128, exc_cap_1slot)
            self.csf_smem_staged = True
            self.csf_num_slots = 1
            self.csf_bases_off_ch = 0
            self.csf_codes_off_ch = bases_bytes_ch
            self.csf_offs_off_ch = bases_bytes_ch + codes_bytes_ch
            self.csf_exc_off_ch = base_need_ch
            self.csf_exc_cap_bytes = exc_cap
            self.csf_ch_stride = base_need_ch + exc_cap
            self.csf_slot_stride = self.channel_tiles * self.csf_ch_stride
            self.csf_stage_total_bytes = self.csf_slot_stride
        else:
            self.csf_smem_staged = False
            self.csf_num_slots = 0
            self.csf_bases_off_ch = 0
            self.csf_codes_off_ch = 0
            self.csf_offs_off_ch = 0
            self.csf_exc_off_ch = 0
            self.csf_exc_cap_bytes = 0
            self.csf_ch_stride = 0
            self.csf_slot_stride = 0
            self.csf_stage_total_bytes = 0

    @staticmethod
    def is_valid_dtypes(activation_dtype, weight_dtype, sf_dtype, sf_vec_size):
        if sf_vec_size != 32 or sf_dtype is not cutlass.Float8E8M0FNU:
            return False
        supported = (cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, cutlass.Float8E5M2)
        if activation_dtype not in supported or weight_dtype not in supported:
            return False
        if activation_dtype is not weight_dtype:
            return (
                activation_dtype is cutlass.Float8E4M3FN
                and weight_dtype is cutlass.Float4E2M1FN
            )
        return True

    @staticmethod
    def can_implement(
        m,
        n,
        k,
        output_dtype,
        mma_tiler_mn,
        cluster_shape_mn,
        activation_dtype,
        weight_dtype,
        sf_dtype,
        sf_vec_size,
        k_steps=None,
    ):
        if k_steps is not None and (type(k_steps) is not int or k_steps not in (4, 8)):
            return False
        if not Sm103InlineCsfGroupedGemmKernel.is_valid_dtypes(
            activation_dtype, weight_dtype, sf_dtype, sf_vec_size
        ):
            return False
        if output_dtype not in (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
            cutlass.Float32,
            cutlass.BFloat16,
            cutlass.Float16,
        ):
            return False
        if len(mma_tiler_mn) != 2:
            return False
        tile_m, tile_n = mma_tiler_mn
        if tile_m not in (128, 256, 512) or tile_n not in (16, 32, 64, 128, 256):
            return False
        channel_tiles = max(1, tile_m // 256)
        cta_group_size = tile_m // channel_tiles // 128
        if cluster_shape_mn != (cta_group_size, 1):
            return False
        base_k = (
            256 if activation_dtype is weight_dtype is cutlass.Float4E2M1FN else 128
        )
        steps = 4 if k_steps is None else k_steps
        stage_capacity, _ = Sm103InlineCsfGroupedGemmKernel._k_stage_capacity(
            (tile_m, tile_n, base_k * steps // 4),
            activation_dtype,
            weight_dtype,
            sf_vec_size,
            64,
            0,
            False,
            1,
        )
        if stage_capacity < 1:
            return False
        if m <= 0 or n <= 0 or k <= 0:
            return False
        return m % 128 == 0 and k % (4 * sf_vec_size) == 0 and n % tile_n == 0

    @cute.jit
    def wrapper(
        self,
        weight_ptr: cute.Pointer,
        csf_bases_ptr: cute.Pointer,
        csf_codes_ptr: cute.Pointer,
        csf_exc_offsets_ptr: cute.Pointer,
        csf_exc_u16_ptr: cute.Pointer,
        csf_far_offsets_ptr: Optional[cute.Pointer],
        csf_exc_far_ptr: Optional[cute.Pointer],
        activation_ptr: cute.Pointer,
        activation_sf_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        output_sf_ptr: Optional[cute.Pointer],
        alpha_ptr: cute.Pointer,
        norm_const_ptr: Optional[cute.Pointer],
        token_mapping_ptr: cute.Pointer,
        expert_idx_ptr: cute.Pointer,
        mn_limit_ptr: cute.Pointer,
        num_tiles_ptr: cute.Pointer,
        token_final_scales_ptr: Optional[cute.Pointer],
        per_token_scale_ptr: Optional[cute.Pointer],
        clamped_relu2_limit_ptr: Optional[cute.Pointer],
        num_channels: cutlass.Constexpr,
        num_routes: cutlass.Int64,
        reduction_size: cutlass.Constexpr,
        num_experts: cutlass.Constexpr,
        num_tokens: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        num_channels = cute.assume(num_channels, divby=128)
        reduction_size = cute.assume(reduction_size, divby=self.sf_block_k)
        out_channels = cute.assume(
            num_channels // (2 if self.epilogue.gated else 1), divby=16
        )
        source_rows = num_tokens if self.gather_input else num_routes
        per_token_scale_rows = (
            num_routes if self.per_token_scale_is_routed else num_tokens
        )
        output_rows = num_routes
        if cutlass.const_expr(self.use_fused_finalize):
            output_rows = num_tokens
        weights = cute.make_tensor(
            weight_ptr,
            cute.make_layout(
                (num_channels, reduction_size, num_experts),
                stride=(reduction_size, 1, num_channels * reduction_size),
            ),
        )
        tiles_r = num_channels // 128
        tiles_c = reduction_size // 128
        total_csf_tiles = num_experts * tiles_r * tiles_c
        csf_bases = cute.make_tensor(
            csf_bases_ptr, cute.make_layout((num_experts * num_channels,))
        )
        csf_codes = cute.make_tensor(
            csf_codes_ptr, cute.make_layout((total_csf_tiles * 64,))
        )
        csf_exc_offsets = cute.make_tensor(
            csf_exc_offsets_ptr, cute.make_layout((total_csf_tiles + 1,))
        )
        csf_exc_u16 = cute.make_tensor(csf_exc_u16_ptr, cute.make_layout((1,)))
        csf_far_offsets = None
        csf_exc_far = None
        if cutlass.const_expr(self.has_far_exceptions):
            csf_far_offsets = cute.make_tensor(
                csf_far_offsets_ptr, cute.make_layout((total_csf_tiles + 1,))
            )
            csf_exc_far = cute.make_tensor(csf_exc_far_ptr, cute.make_layout((1,)))
        activations = cute.make_tensor(
            activation_ptr,
            cute.make_layout((source_rows, reduction_size), stride=(reduction_size, 1)),
        )
        activation_sf_size = (
            source_rows * reduction_size // self.sf_vec_size
            if self.gather_input
            else cute.ceil_div(source_rows, self.route_tile)
            * self.sfb_row_blocks
            * 128
            * cute.ceil_div(reduction_size, self.sf_block_k)
            * 4
        )
        activations_sf = cute.make_tensor(
            activation_sf_ptr, cute.make_layout((activation_sf_size,))
        )
        output = cute.make_tensor(
            output_ptr,
            cute.make_layout((output_rows, out_channels), stride=(out_channels, 1)),
        )
        output_sf = None
        if cutlass.const_expr(output_sf_ptr is not None):
            sf_layout = blockscaled_utils.tile_atom_to_shape_SF(
                (
                    cute.ceil_div(num_routes, self.route_tile)
                    * self.sfb_row_blocks
                    * 128,
                    out_channels,
                    1,
                ),
                self.sf_vec_size,
            )
            output_sf = cute.make_tensor(output_sf_ptr, sf_layout)[(None, None, 0)]
        alpha = cute.make_tensor(alpha_ptr, cute.make_layout((num_experts,)))
        norm_const = None
        if cutlass.const_expr(norm_const_ptr is not None):
            norm_const = cute.make_tensor(norm_const_ptr, cute.make_layout((1,)))
        token_mapping = cute.make_tensor(
            token_mapping_ptr, cute.make_layout((num_routes,))
        )
        expert_idx = cute.make_tensor(
            expert_idx_ptr, cute.make_layout((num_routes // self.route_tile,))
        )
        mn_limit = cute.make_tensor(mn_limit_ptr, expert_idx.layout)
        num_tiles = cute.make_tensor(num_tiles_ptr, cute.make_layout((1,)))
        token_final_scales = None
        if cutlass.const_expr(token_final_scales_ptr is not None):
            token_final_scales = cute.make_tensor(
                token_final_scales_ptr,
                cute.make_layout((num_tokens, self.top_k), stride=(self.top_k, 1)),
            )
        per_token_scale = None
        if cutlass.const_expr(per_token_scale_ptr is not None):
            per_token_scale = cute.make_tensor(
                per_token_scale_ptr, cute.make_layout((per_token_scale_rows,))
            )
        clamped_relu2_limit = None
        if cutlass.const_expr(clamped_relu2_limit_ptr is not None):
            clamped_relu2_limit = cute.make_tensor(
                clamped_relu2_limit_ptr, cute.make_layout((1,))
            )
        self(
            weights,
            csf_bases,
            csf_codes,
            csf_exc_offsets,
            csf_exc_u16,
            csf_far_offsets,
            csf_exc_far,
            activations,
            activations_sf,
            output,
            output_sf,
            alpha,
            norm_const,
            token_mapping,
            expert_idx,
            mn_limit,
            num_tiles,
            token_final_scales,
            per_token_scale,
            clamped_relu2_limit,
            stream,
        )

    @cute.jit
    def __call__(
        self,
        weights,
        csf_bases,
        csf_codes,
        csf_exc_offsets,
        csf_exc_u16,
        csf_far_offsets,
        csf_exc_far,
        activations,
        activations_sf,
        output,
        output_sf,
        alpha,
        norm_const,
        token_mapping,
        expert_idx,
        mn_limit,
        num_tiles,
        token_final_scales,
        per_token_scale,
        clamped_relu2_limit,
        stream,
    ):
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.weight_dtype,
            self.activation_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            (self.mma_m, self.allocated_n),
        )
        cluster_layout = cute.tiled_divide(
            cute.make_layout((self.cta_group_size, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        self._configure_pipeline_storage(tiled_mma, weights.shape[1])
        acc_layout = tiled_mma.make_fragment_C(
            tiled_mma.partition_shape_C((self.mma_m, self.allocated_n))
        ).layout

        tma_output = None
        if cutlass.const_expr(self.epilogue.bulk_tokens > 0):
            output_smem_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((self.epilogue.bulk_tokens, 64), stride=(64, 1)),
            )
            tma_output, _ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                output,
                output_smem_layout,
                (self.epilogue.bulk_tokens, 64),
            )

        tma_atom_a, tma_weights = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
            weights,
            cute.slice_(self.a_layout, (None, None, None, 0)),
            self.physical_tiler,
            tiled_mma,
            cluster_layout.shape,
            internal_type=self.a_storage_dtype if self.unpack_weights else None,
        )

        # Copy the logical route extent while retaining the MMA allocation's
        # K-slab and stage strides, including any epilogue row padding.
        b_copy_layout = cute.composition(
            self.b_layout,
            cute.make_layout(
                (self.b_copy_rows, self.tile_k, self.num_stages),
                stride=(1, self.b_rows, self.b_rows * self.tile_k),
            ),
        )
        tma_atom_sfb = None
        if cutlass.const_expr(self.gather_input):
            tma_activations = cute.make_tensor(
                activations.iterator,
                cute.make_layout(
                    (
                        cutlass.Int32(activations.shape[0]),
                        cutlass.Int32(activations.shape[1]),
                    ),
                    stride=activations.stride,
                ),
            )
            gather_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout((1, self.gather_k), stride=(self.gather_k, 1)),
            )
            tma_atom_b, _ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                tma_activations,
                gather_layout,
                (1, self.gather_k),
            )
        else:
            tma_atom_b, tma_activations = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(self.cta_group),
                activations,
                cute.slice_(b_copy_layout, (None, None, 0)),
                (self.b_copy_rows, self.tile_k),
            )

            sf_k_blocks = cute.ceil_div(weights.shape[1], self.sf_block_k)
            sf_row_blocks = (
                cute.ceil_div(activations.shape[0], self.route_tile)
                * self.sfb_row_blocks
            )
            sf_source = cute.make_tensor(
                cute.recast_ptr(activations_sf.iterator, dtype=cutlass.Int16),
                cute.make_layout(
                    (256, cutlass.Int32(sf_k_blocks), cutlass.Int32(sf_row_blocks)),
                    stride=(1, 256, sf_k_blocks * 256),
                ),
            )
            sf_tile = (256, self.tile_k // self.sf_block_k, 1)
            sf_destination = cute.make_layout(
                sf_tile, stride=(1, 256, self.tile_k // self.sf_block_k * 256)
            )
            tma_atom_sfb, _ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                sf_source,
                sf_destination,
                sf_tile,
            )

        self.overlap_acc = (
            self.can_overlap_accumulators
            and self.channel_tiles == 1
            and self.epilogue.bulk_tokens > 0
        ) or self.overlap_activation_accumulators
        sf_footprint = self.sf_cols * self.channel_tiles + self.sfb_cols
        self.protected_acc_cols = (
            ((sf_footprint + 31) // 32) * 32
            if self.overlap_activation_accumulators
            else 64
        )
        self.acc_window_stride = self.acc_cols - self.protected_acc_cols
        self.acc_reserved_cols = (
            self.acc_cols + self.acc_window_stride
            if self.overlap_acc
            else self.acc_stages * self.acc_cols
        )
        self.epilogue.overlap_acc = self.overlap_acc
        self.epilogue.overlap_activation_steps = self.protected_acc_cols // 32

        @cute.struct
        class SharedStorage:
            operand_barriers: cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            sfa_barriers: cute.struct.MemRange[cutlass.Int64, self.num_stages]
            csf_bulk_mbar: cutlass.Int64
            gather_barriers: cute.struct.MemRange[
                cutlass.Int64, self.num_stages if self.gather_input else 0
            ]
            gather_local_barriers: cute.struct.MemRange[
                cutlass.Int64, self.num_stages if self.gather_input else 0
            ]
            acc_barriers: cute.struct.MemRange[cutlass.Int64, 2 * self.acc_stages]
            tmem_holding: cutlass.Int32
            tile_info_barriers: cute.struct.MemRange[
                cutlass.Int64,
                2 * self.num_tile_info_stages if self.use_clc_scheduler else 0,
            ]
            tile_info: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Int32,
                    4 * self.num_tile_info_stages if self.use_clc_scheduler else 0,
                ],
                16,
            ]
            clc_barriers: cute.struct.MemRange[
                cutlass.Int64, 2 if self.use_clc_scheduler else 0
            ]
            clc_response: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, 4 if self.use_clc_scheduler else 0],
                16,
            ]
            epilogue_scratch: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.epilogue_scratch_floats], 128
            ]
            tmem_dealloc_mbar: cutlass.Int64
            a: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_storage_dtype, cute.cosize(self.a_layout.outer)
                ],
                self.operand_alignment,
            ]
            b: cute.struct.Align[
                cute.struct.MemRange[
                    self.activation_dtype, cute.cosize(self.b_layout.outer)
                ],
                self.operand_alignment,
            ]
            sfa: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_layout)],
                128,
            ]
            sfb: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_layout)],
                128,
            ]
            csf_stage: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, self.csf_stage_total_bytes], 128
            ]

        self.storage_type = SharedStorage
        if cutlass.const_expr(
            SharedStorage.size_in_bytes() > utils.get_smem_capacity_in_bytes("sm_100")
        ):
            raise ValueError("SharedStorage exceeds SM100 shared memory capacity")
        sched_params = None
        work_clusters = (
            cute.ceil_div(weights.shape[0], self.mma_m * self.channel_tiles)
            * expert_idx.shape[0]
            * self.split_k
        )
        launch_grid = (
            cutlass.max(
                1,
                cutlass.min(
                    self.max_active_clusters // self.cta_group_size, work_clusters
                ),
            )
            * self.cta_group_size,
            1,
            1,
        )
        if cutlass.const_expr(self.use_clc_scheduler):
            sched_params = utils.ClcDynamicPersistentTileSchedulerParams(
                (
                    cute.ceil_div(weights.shape[0], self.mma_m * self.channel_tiles)
                    * self.cta_group_size,
                    expert_idx.shape[0],
                    1,
                ),
                (self.cta_group_size, 1, 1),
            )
            launch_grid = utils.ClcDynamicPersistentTileScheduler.get_grid_shape(
                sched_params
            )
        self.kernel(
            tiled_mma,
            cluster_layout,
            self.a_layout,
            self.b_layout,
            b_copy_layout,
            self.sfa_layout,
            self.sfb_layout,
            acc_layout,
            tma_atom_a,
            tma_weights,
            csf_bases,
            csf_codes,
            csf_exc_offsets,
            csf_exc_u16,
            csf_far_offsets,
            csf_exc_far,
            tma_atom_b,
            tma_activations,
            tma_atom_sfb,
            activations_sf if self.gather_input else None,
            output,
            output_sf,
            tma_output,
            alpha,
            norm_const,
            token_mapping,
            expert_idx,
            mn_limit,
            num_tiles,
            token_final_scales,
            per_token_scale,
            clamped_relu2_limit,
            sched_params,
        ).launch(
            grid=launch_grid,
            cluster=(self.cta_group_size, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.enable_pdl,
        )

    def _s2t_partition(self, source, target):
        source = cute.filter_zeros(source)
        target = cute.filter_zeros(target)
        atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        copy = tcgen05.make_s2t_copy(atom, target)
        thr = copy.get_slice(0)
        source = tcgen05.get_s2t_smem_desc_tensor(copy, thr.partition_S(source))
        return copy, source, thr.partition_D(target)

    @cute.jit
    def _copy_sf(self, copy, source, target, stage_k: cutlass.Constexpr):
        words = cute.ceil_div(stage_k, self.sf_block_k)
        if cutlass.const_expr(words < target.shape[3]):
            source = cute.make_tensor(
                source.iterator,
                cute.make_layout((*source.shape[:3], words), stride=source.stride),
            )
            target = cute.make_tensor(
                target.iterator,
                cute.make_layout((*target.shape[:3], words), stride=target.stride),
            )
        cute.copy(copy, source, target)

    @cute.jit
    def next_work(self, info_pipe, state, info, static_tile, total_tiles):
        tile = cutlass.Int32(static_tile)
        expert = cutlass.Int32(0)
        valid = cutlass.Int32(0)
        if cutlass.const_expr(self.use_clc_scheduler):
            info_pipe.consumer_wait(state)
            tile = info[0, state.index]
            expert = info[1, state.index]
            valid = info[2, state.index]
            info_pipe.consumer_release(state)
            state.advance()
        else:
            if tile >= total_tiles:
                tile = cutlass.Int32(-1)
        return tile, expert, valid, state

    @cute.jit
    def weight_cache_hint(self, route, expert, expert_idx, num_routes):
        has_next = (route + 1 < num_routes) & (
            expert_idx[cutlass.min(route + 1, num_routes - 1)] == expert
        )
        has_previous = (route > 0) & (expert_idx[cutlass.max(route - 1, 0)] == expert)
        return (
            cutlass.Int64(0)
            if has_next | has_previous
            else cutlass.Int64(0x12F0000000000000)
        )

    @cute.jit
    def load_weight_a_stage(
        self,
        operand_pipe,
        producer,
        tma_atom_a,
        tAgA,
        tAsA,
        m_tile,
        k_tile,
        expert,
        weight_cache_hint,
    ):
        # SFA is decoded inline into sSFA by the dedicated CSF warp rather than
        # transferred via TMA, so expected_tx excludes sf_stage_bytes * channel_tiles.
        operand_pipe.producer_acquire(
            producer,
            expected_tx=self.cta_group_size
            * (
                (128 * self.tile_k * self.weight_dtype.width // 8) * self.channel_tiles
                + (
                    0
                    if self.gather_input
                    else self.b_copy_rows
                    * self.tile_k
                    * self.activation_dtype.width
                    // 8
                )
                + (0 if self.gather_input else self.sfb_stage_bytes)
            ),
        )
        for channel_tile in cutlass.range_constexpr(self.channel_tiles):
            cute.copy(
                tma_atom_a,
                tAgA[
                    (
                        None,
                        m_tile * self.channel_tiles + channel_tile,
                        k_tile,
                        expert,
                    )
                ],
                tAsA[
                    (
                        None,
                        producer.index * self.channel_tiles + channel_tile,
                    )
                ],
                tma_bar_ptr=operand_pipe.producer_get_barrier(producer),
                cache_policy=weight_cache_hint,
            )

    @cute.jit
    def decode_csf_sfa_tile(
        self,
        sfa_stage_addr,
        tr,
        tiles_r,
        tiles_c,
        base_flat_tile,
        tc_start,
        k_tile,
        sf_blocks_per_stage: cutlass.Constexpr,
        lane,
        bs0,
        bs1,
        bs2,
        bs3,
        codes_smem_base,
        offs_smem_base,
        exc_smem_base,
        exc_first,
        exc_in_smem,
        codes_addr,
        exc_off_addr,
        exc_u16_addr,
        far_off_addr,
        exc_far_addr,
    ):
        """Decode one channel_tile's 1-bit CSF scales for a K-stage directly into sSFA.

        When ``self.csf_smem_staged`` is True, ``codes``, ``tile_exc_offsets``, and
        ``exc_u16`` are read from the tile-wide SMEM staging buffer (zero global
        loads inside the K-loop). Pathological tiles whose exception payload
        exceeds ``self.csf_exc_cap_bytes`` fall back transparently to global loads.
        """
        if tr < tiles_r:
            if cutlass.const_expr(sf_blocks_per_stage == 2):
                tc0 = k_tile * cutlass.Int32(2)
                tc1 = tc0 + cutlass.Int32(1)
                has1 = tc1 < tiles_c
                flat0 = base_flat_tile + cutlass.Int64(tc0)
                if cutlass.const_expr(self.csf_smem_staged):
                    rel0 = tc0 - tc_start
                    mask0 = _ld_shared_u16(
                        codes_smem_base
                        + rel0 * cutlass.Int32(64)
                        + lane * cutlass.Int32(2)
                    )
                    mask1 = cutlass.Uint32(0)
                    if has1:
                        mask1 = _ld_shared_u16(
                            codes_smem_base
                            + (rel0 + cutlass.Int32(1)) * cutlass.Int32(64)
                            + lane * cutlass.Int32(2)
                        )
                    exc0 = _ld_shared_s32(offs_smem_base + rel0 * cutlass.Int32(4))
                    exc1 = _ld_shared_s32(
                        offs_smem_base + (rel0 + cutlass.Int32(1)) * cutlass.Int32(4)
                    )
                    exc2 = exc1
                    if has1:
                        exc2 = _ld_shared_s32(
                            offs_smem_base
                            + (rel0 + cutlass.Int32(2)) * cutlass.Int32(4)
                        )
                else:
                    mask0 = _ld_global_nc_u16(
                        codes_addr
                        + flat0 * cutlass.Int64(64)
                        + cutlass.Int64(lane * cutlass.Int32(2))
                    )
                    mask1 = cutlass.Uint32(0)
                    if has1:
                        mask1 = _ld_global_nc_u16(
                            codes_addr
                            + (flat0 + cutlass.Int64(1)) * cutlass.Int64(64)
                            + cutlass.Int64(lane * cutlass.Int32(2))
                        )
                    exc0 = _ld_global_nc_s32(exc_off_addr + flat0 * cutlass.Int64(4))
                    exc1 = _ld_global_nc_s32(
                        exc_off_addr + (flat0 + cutlass.Int64(1)) * cutlass.Int64(4)
                    )
                    exc2 = exc1
                    if has1:
                        exc2 = _ld_global_nc_s32(
                            exc_off_addr + (flat0 + cutlass.Int64(2)) * cutlass.Int64(4)
                        )
                w0_0 = _pack_four_scales_splat(bs0, mask0 & cutlass.Uint32(0xF))
                w1_0 = _pack_four_scales_splat(
                    bs1, (mask0 >> cutlass.Uint32(4)) & cutlass.Uint32(0xF)
                )
                w2_0 = _pack_four_scales_splat(
                    bs2, (mask0 >> cutlass.Uint32(8)) & cutlass.Uint32(0xF)
                )
                w3_0 = _pack_four_scales_splat(bs3, mask0 >> cutlass.Uint32(12))
                dst0 = sfa_stage_addr
                dst1 = sfa_stage_addr + cutlass.Int32(512)
                _st_shared_v4_u32(
                    dst0 + lane * cutlass.Int32(16), w0_0, w1_0, w2_0, w3_0
                )
                if has1:
                    w0_1 = _pack_four_scales_splat(bs0, mask1 & cutlass.Uint32(0xF))
                    w1_1 = _pack_four_scales_splat(
                        bs1, (mask1 >> cutlass.Uint32(4)) & cutlass.Uint32(0xF)
                    )
                    w2_1 = _pack_four_scales_splat(
                        bs2, (mask1 >> cutlass.Uint32(8)) & cutlass.Uint32(0xF)
                    )
                    w3_1 = _pack_four_scales_splat(bs3, mask1 >> cutlass.Uint32(12))
                    _st_shared_v4_u32(
                        dst1 + lane * cutlass.Int32(16), w0_1, w1_1, w2_1, w3_1
                    )
                if cutlass.const_expr(self.has_far_exceptions):
                    far0 = _ld_global_nc_s32(far_off_addr + flat0 * cutlass.Int64(4))
                    far1 = _ld_global_nc_s32(
                        far_off_addr + (flat0 + cutlass.Int64(1)) * cutlass.Int64(4)
                    )
                    far2 = far1
                    if has1:
                        far2 = _ld_global_nc_s32(
                            far_off_addr
                            + (flat0 + cutlass.Int64(2)) * cutlass.Int64(4)
                        )
                    if (exc0 < exc2) | (far0 < far2):
                        cute.arch.sync_warp()
                        idx = exc0 + lane
                        while idx < exc1:
                            rec = cutlass.Uint32(0)
                            if cutlass.const_expr(self.csf_smem_staged):
                                if exc_in_smem:
                                    rec = _ld_shared_u16(
                                        exc_smem_base
                                        + (idx - exc_first) * cutlass.Int32(2)
                                    )
                                else:
                                    rec = _ld_global_nc_u16(
                                        exc_u16_addr
                                        + cutlass.Int64(idx) * cutlass.Int64(2)
                                    )
                            else:
                                rec = _ld_global_nc_u16(
                                    exc_u16_addr + cutlass.Int64(idx) * cutlass.Int64(2)
                                )
                            pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                            delta = cutlass.Int32(
                                rec >> cutlass.Uint32(9)
                            ) - cutlass.Int32(63)
                            _patch_smem_u8_add(dst0 + pos, delta)
                            idx = idx + cutlass.Int32(32)
                        idx = exc1 + lane
                        while idx < exc2:
                            rec = cutlass.Uint32(0)
                            if cutlass.const_expr(self.csf_smem_staged):
                                if exc_in_smem:
                                    rec = _ld_shared_u16(
                                        exc_smem_base
                                        + (idx - exc_first) * cutlass.Int32(2)
                                    )
                                else:
                                    rec = _ld_global_nc_u16(
                                        exc_u16_addr
                                        + cutlass.Int64(idx) * cutlass.Int64(2)
                                    )
                            else:
                                rec = _ld_global_nc_u16(
                                    exc_u16_addr + cutlass.Int64(idx) * cutlass.Int64(2)
                                )
                            pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                            delta = cutlass.Int32(
                                rec >> cutlass.Uint32(9)
                            ) - cutlass.Int32(63)
                            _patch_smem_u8_add(dst1 + pos, delta)
                            idx = idx + cutlass.Int32(32)
                        fidx = far0 + lane
                        while fidx < far1:
                            frec = _ld_global_nc_u32(
                                exc_far_addr + cutlass.Int64(fidx) * cutlass.Int64(4)
                            )
                            _st_smem_u8(
                                dst0 + cutlass.Int32(frec & cutlass.Uint32(0xFFFF)),
                                frec >> cutlass.Uint32(16),
                            )
                            fidx = fidx + cutlass.Int32(32)
                        fidx = far1 + lane
                        while fidx < far2:
                            frec = _ld_global_nc_u32(
                                exc_far_addr + cutlass.Int64(fidx) * cutlass.Int64(4)
                            )
                            _st_smem_u8(
                                dst1 + cutlass.Int32(frec & cutlass.Uint32(0xFFFF)),
                                frec >> cutlass.Uint32(16),
                            )
                            fidx = fidx + cutlass.Int32(32)
                else:
                    if exc0 < exc2:
                        cute.arch.sync_warp()
                        if cutlass.const_expr(self.csf_smem_staged):
                            if exc_in_smem:
                                idx = exc0 + lane
                                while idx < exc1:
                                    rec = _ld_shared_u16(
                                        exc_smem_base
                                        + (idx - exc_first) * cutlass.Int32(2)
                                    )
                                    pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                                    delta = cutlass.Int32(
                                        rec >> cutlass.Uint32(9)
                                    ) - cutlass.Int32(63)
                                    _patch_smem_u8_add(dst0 + pos, delta)
                                    idx = idx + cutlass.Int32(32)
                                idx = exc1 + lane
                                while idx < exc2:
                                    rec = _ld_shared_u16(
                                        exc_smem_base
                                        + (idx - exc_first) * cutlass.Int32(2)
                                    )
                                    pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                                    delta = cutlass.Int32(
                                        rec >> cutlass.Uint32(9)
                                    ) - cutlass.Int32(63)
                                    _patch_smem_u8_add(dst1 + pos, delta)
                                    idx = idx + cutlass.Int32(32)
                            else:
                                idx = exc0 + lane
                                while idx < exc1:
                                    rec = _ld_global_nc_u16(
                                        exc_u16_addr
                                        + cutlass.Int64(idx) * cutlass.Int64(2)
                                    )
                                    pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                                    delta = cutlass.Int32(
                                        rec >> cutlass.Uint32(9)
                                    ) - cutlass.Int32(63)
                                    _patch_smem_u8_add(dst0 + pos, delta)
                                    idx = idx + cutlass.Int32(32)
                                idx = exc1 + lane
                                while idx < exc2:
                                    rec = _ld_global_nc_u16(
                                        exc_u16_addr
                                        + cutlass.Int64(idx) * cutlass.Int64(2)
                                    )
                                    pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                                    delta = cutlass.Int32(
                                        rec >> cutlass.Uint32(9)
                                    ) - cutlass.Int32(63)
                                    _patch_smem_u8_add(dst1 + pos, delta)
                                    idx = idx + cutlass.Int32(32)
                        else:
                            idx = exc0 + lane
                            while idx < exc1:
                                rec = _ld_global_nc_u16(
                                    exc_u16_addr + cutlass.Int64(idx) * cutlass.Int64(2)
                                )
                                pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                                delta = cutlass.Int32(
                                    rec >> cutlass.Uint32(9)
                                ) - cutlass.Int32(63)
                                _patch_smem_u8_add(dst0 + pos, delta)
                                idx = idx + cutlass.Int32(32)
                            idx = exc1 + lane
                            while idx < exc2:
                                rec = _ld_global_nc_u16(
                                    exc_u16_addr + cutlass.Int64(idx) * cutlass.Int64(2)
                                )
                                pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                                delta = cutlass.Int32(
                                    rec >> cutlass.Uint32(9)
                                ) - cutlass.Int32(63)
                                _patch_smem_u8_add(dst1 + pos, delta)
                                idx = idx + cutlass.Int32(32)
            else:
                for sf_block in cutlass.range_constexpr(sf_blocks_per_stage):
                    tc = k_tile * sf_blocks_per_stage + sf_block
                    if tc < tiles_c:
                        flat_tile = base_flat_tile + cutlass.Int64(tc)
                        if cutlass.const_expr(self.csf_smem_staged):
                            rel = tc - tc_start
                            mask16 = _ld_shared_u16(
                                codes_smem_base
                                + rel * cutlass.Int32(64)
                                + lane * cutlass.Int32(2)
                            )
                            exc_start = _ld_shared_s32(
                                offs_smem_base + rel * cutlass.Int32(4)
                            )
                            exc_end = _ld_shared_s32(
                                offs_smem_base
                                + (rel + cutlass.Int32(1)) * cutlass.Int32(4)
                            )
                        else:
                            code_addr = (
                                codes_addr
                                + flat_tile * cutlass.Int64(64)
                                + cutlass.Int64(lane * cutlass.Int32(2))
                            )
                            mask16 = _ld_global_nc_u16(code_addr)
                            exc_start = _ld_global_nc_s32(
                                exc_off_addr + flat_tile * cutlass.Int64(4)
                            )
                            exc_end = _ld_global_nc_s32(
                                exc_off_addr
                                + (flat_tile + cutlass.Int64(1)) * cutlass.Int64(4)
                            )
                        w0 = _pack_four_scales_splat(bs0, mask16 & cutlass.Uint32(0xF))
                        w1 = _pack_four_scales_splat(
                            bs1, (mask16 >> cutlass.Uint32(4)) & cutlass.Uint32(0xF)
                        )
                        w2 = _pack_four_scales_splat(
                            bs2, (mask16 >> cutlass.Uint32(8)) & cutlass.Uint32(0xF)
                        )
                        w3 = _pack_four_scales_splat(bs3, mask16 >> cutlass.Uint32(12))
                        dst_tile_addr = sfa_stage_addr + cutlass.Int32(sf_block * 512)
                        _st_shared_v4_u32(
                            dst_tile_addr + lane * cutlass.Int32(16), w0, w1, w2, w3
                        )
                        if cutlass.const_expr(self.has_far_exceptions):
                            far_start = _ld_global_nc_s32(
                                far_off_addr + flat_tile * cutlass.Int64(4)
                            )
                            far_end = _ld_global_nc_s32(
                                far_off_addr
                                + (flat_tile + cutlass.Int64(1)) * cutlass.Int64(4)
                            )
                            if (exc_start < exc_end) | (far_start < far_end):
                                cute.arch.sync_warp()
                                idx = exc_start + lane
                                while idx < exc_end:
                                    rec = cutlass.Uint32(0)
                                    if cutlass.const_expr(self.csf_smem_staged):
                                        if exc_in_smem:
                                            rec = _ld_shared_u16(
                                                exc_smem_base
                                                + (idx - exc_first) * cutlass.Int32(2)
                                            )
                                        else:
                                            rec = _ld_global_nc_u16(
                                                exc_u16_addr
                                                + cutlass.Int64(idx) * cutlass.Int64(2)
                                            )
                                    else:
                                        rec = _ld_global_nc_u16(
                                            exc_u16_addr
                                            + cutlass.Int64(idx) * cutlass.Int64(2)
                                        )
                                    pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                                    delta = cutlass.Int32(
                                        rec >> cutlass.Uint32(9)
                                    ) - cutlass.Int32(63)
                                    _patch_smem_u8_add(dst_tile_addr + pos, delta)
                                    idx = idx + cutlass.Int32(32)
                                fidx = far_start + lane
                                while fidx < far_end:
                                    frec = _ld_global_nc_u32(
                                        exc_far_addr
                                        + cutlass.Int64(fidx) * cutlass.Int64(4)
                                    )
                                    fpos = cutlass.Int32(frec & cutlass.Uint32(0xFFFF))
                                    fval = frec >> cutlass.Uint32(16)
                                    _st_smem_u8(dst_tile_addr + fpos, fval)
                                    fidx = fidx + cutlass.Int32(32)
                        else:
                            if exc_start < exc_end:
                                cute.arch.sync_warp()
                                if cutlass.const_expr(self.csf_smem_staged):
                                    if exc_in_smem:
                                        idx = exc_start + lane
                                        while idx < exc_end:
                                            rec = _ld_shared_u16(
                                                exc_smem_base
                                                + (idx - exc_first) * cutlass.Int32(2)
                                            )
                                            pos = cutlass.Int32(
                                                rec & cutlass.Uint32(0x1FF)
                                            )
                                            delta = cutlass.Int32(
                                                rec >> cutlass.Uint32(9)
                                            ) - cutlass.Int32(63)
                                            _patch_smem_u8_add(
                                                dst_tile_addr + pos, delta
                                            )
                                            idx = idx + cutlass.Int32(32)
                                    else:
                                        idx = exc_start + lane
                                        while idx < exc_end:
                                            rec = _ld_global_nc_u16(
                                                exc_u16_addr
                                                + cutlass.Int64(idx) * cutlass.Int64(2)
                                            )
                                            pos = cutlass.Int32(
                                                rec & cutlass.Uint32(0x1FF)
                                            )
                                            delta = cutlass.Int32(
                                                rec >> cutlass.Uint32(9)
                                            ) - cutlass.Int32(63)
                                            _patch_smem_u8_add(
                                                dst_tile_addr + pos, delta
                                            )
                                            idx = idx + cutlass.Int32(32)
                                else:
                                    idx = exc_start + lane
                                    while idx < exc_end:
                                        rec = _ld_global_nc_u16(
                                            exc_u16_addr
                                            + cutlass.Int64(idx) * cutlass.Int64(2)
                                        )
                                        pos = cutlass.Int32(rec & cutlass.Uint32(0x1FF))
                                        delta = cutlass.Int32(
                                            rec >> cutlass.Uint32(9)
                                        ) - cutlass.Int32(63)
                                        _patch_smem_u8_add(dst_tile_addr + pos, delta)
                                        idx = idx + cutlass.Int32(32)

    @cute.jit
    def _issue_shot1_csf(
        self,
        expert,
        m_tile,
        cta_rank,
        num_channels,
        tiles_r,
        tiles_c,
        tiles_per_e,
        tc_start,
        tc_end,
        slot_addr,
        csf_bulk_mbar,
        bases_addr,
        codes_addr,
        exc_off_addr,
    ):
        """Issue non-blocking Shot #1 bulk G2S copy of bases, codes, and exc_offsets."""
        num_tc = cutlass.Int32(tc_end - tc_start)
        tr0 = (m_tile * self.channel_tiles) * self.cta_group_size + cta_rank
        base_flat0 = cutlass.Int64(expert) * cutlass.Int64(
            tiles_per_e
        ) + cutlass.Int64(tr0) * cutlass.Int64(tiles_c)
        tr1 = cutlass.Int32(0)
        base_flat1 = cutlass.Int64(0)
        if cutlass.const_expr(self.channel_tiles == 2):
            tr1 = (m_tile * self.channel_tiles + 1) * self.cta_group_size + cta_rank
            base_flat1 = cutlass.Int64(expert) * cutlass.Int64(
                tiles_per_e
            ) + cutlass.Int64(tr1) * cutlass.Int64(tiles_c)

        tx1 = cutlass.Int32(0)
        off_lead0 = cutlass.Int32(0)
        off_lead1 = cutlass.Int32(0)
        if cutlass.const_expr(self.csf_smem_staged):
            ch0_base = slot_addr
            ch1_base = slot_addr + cutlass.Int32(self.csf_ch_stride)
            codes_nbytes = num_tc * cutlass.Int32(64)

            off_src_al0 = cutlass.Int64(0)
            off_nbytes0 = cutlass.Int32(0)
            if tr0 < tiles_r:
                off_src0 = exc_off_addr + (
                    base_flat0 + cutlass.Int64(tc_start)
                ) * cutlass.Int64(4)
                off_lead0 = cutlass.Int32(off_src0 & cutlass.Int64(15))
                off_src_al0 = off_src0 - cutlass.Int64(off_lead0)
                off_nbytes0 = (
                    (num_tc + cutlass.Int32(1)) * cutlass.Int32(4)
                    + off_lead0
                    + cutlass.Int32(15)
                ) & cutlass.Int32(-16)
                tx1 = tx1 + cutlass.Int32(128) + codes_nbytes + off_nbytes0

            off_src_al1 = cutlass.Int64(0)
            off_nbytes1 = cutlass.Int32(0)
            if cutlass.const_expr(self.channel_tiles == 2):
                if tr1 < tiles_r:
                    off_src1 = exc_off_addr + (
                        base_flat1 + cutlass.Int64(tc_start)
                    ) * cutlass.Int64(4)
                    off_lead1 = cutlass.Int32(off_src1 & cutlass.Int64(15))
                    off_src_al1 = off_src1 - cutlass.Int64(off_lead1)
                    off_nbytes1 = (
                        (num_tc + cutlass.Int32(1)) * cutlass.Int32(4)
                        + off_lead1
                        + cutlass.Int32(15)
                    ) & cutlass.Int32(-16)
                    tx1 = tx1 + cutlass.Int32(128) + codes_nbytes + off_nbytes1

            if tx1 > cutlass.Int32(0):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(csf_bulk_mbar, tx1)
                    if tr0 < tiles_r:
                        _cp_async_bulk_g2s(
                            ch0_base + cutlass.Int32(self.csf_bases_off_ch),
                            bases_addr
                            + cutlass.Int64(expert) * cutlass.Int64(num_channels)
                            + cutlass.Int64(tr0) * cutlass.Int64(128),
                            cutlass.Int32(128),
                            csf_bulk_mbar,
                        )
                        _cp_async_bulk_g2s(
                            ch0_base + cutlass.Int32(self.csf_codes_off_ch),
                            codes_addr
                            + (base_flat0 + cutlass.Int64(tc_start))
                            * cutlass.Int64(64),
                            codes_nbytes,
                            csf_bulk_mbar,
                        )
                        _cp_async_bulk_g2s(
                            ch0_base + cutlass.Int32(self.csf_offs_off_ch),
                            off_src_al0,
                            off_nbytes0,
                            csf_bulk_mbar,
                        )
                    if cutlass.const_expr(self.channel_tiles == 2):
                        if tr1 < tiles_r:
                            _cp_async_bulk_g2s(
                                ch1_base + cutlass.Int32(self.csf_bases_off_ch),
                                bases_addr
                                + cutlass.Int64(expert) * cutlass.Int64(num_channels)
                                + cutlass.Int64(tr1) * cutlass.Int64(128),
                                cutlass.Int32(128),
                                csf_bulk_mbar,
                            )
                            _cp_async_bulk_g2s(
                                ch1_base + cutlass.Int32(self.csf_codes_off_ch),
                                codes_addr
                                + (base_flat1 + cutlass.Int64(tc_start))
                                * cutlass.Int64(64),
                                codes_nbytes,
                                csf_bulk_mbar,
                            )
                            _cp_async_bulk_g2s(
                                ch1_base + cutlass.Int32(self.csf_offs_off_ch),
                                off_src_al1,
                                off_nbytes1,
                                csf_bulk_mbar,
                            )
        return tx1, tr0, base_flat0, off_lead0, tr1, base_flat1, off_lead1

    @cute.jit
    def _finish_shot1_issue_shot2_csf(
        self,
        expert,
        num_channels,
        tiles_r,
        tc_start,
        tc_end,
        lane,
        slot_addr,
        csf_bulk_mbar,
        bulk_phase,
        tx1,
        tr0,
        off_lead0,
        tr1,
        off_lead1,
        bases_addr,
        exc_u16_addr,
    ):
        """Wait for Shot #1, hoist bases from SMEM, and issue non-blocking Shot #2 exc_u16 copy."""
        num_tc = cutlass.Int32(tc_end - tc_start)
        bs0_0 = cutlass.Uint32(0)
        bs1_0 = cutlass.Uint32(0)
        bs2_0 = cutlass.Uint32(0)
        bs3_0 = cutlass.Uint32(0)
        bs0_1 = cutlass.Uint32(0)
        bs1_1 = cutlass.Uint32(0)
        bs2_1 = cutlass.Uint32(0)
        bs3_1 = cutlass.Uint32(0)
        codes_smem0 = cutlass.Int32(0)
        offs_smem0 = cutlass.Int32(0)
        exc_smem0 = cutlass.Int32(0)
        exc_first0 = cutlass.Int32(0)
        exc_in_smem0 = cutlass.Boolean(False)
        codes_smem1 = cutlass.Int32(0)
        offs_smem1 = cutlass.Int32(0)
        exc_smem1 = cutlass.Int32(0)
        exc_first1 = cutlass.Int32(0)
        exc_in_smem1 = cutlass.Boolean(False)
        tx2 = cutlass.Int32(0)

        if cutlass.const_expr(self.csf_smem_staged):
            ch0_base = slot_addr
            ch1_base = slot_addr + cutlass.Int32(self.csf_ch_stride)
            if tx1 > cutlass.Int32(0):
                cute.arch.mbarrier_wait(csf_bulk_mbar, bulk_phase)
                bulk_phase = bulk_phase ^ cutlass.Int32(1)

            exc_src_al0 = cutlass.Int64(0)
            exc_tx0 = cutlass.Int32(0)
            if tr0 < tiles_r:
                b_smem0 = ch0_base + cutlass.Int32(self.csf_bases_off_ch)
                bs0_0 = _ld_shared_u8(b_smem0 + lane) * cutlass.Uint32(0x01010101)
                bs1_0 = _ld_shared_u8(
                    b_smem0 + lane + cutlass.Int32(32)
                ) * cutlass.Uint32(0x01010101)
                bs2_0 = _ld_shared_u8(
                    b_smem0 + lane + cutlass.Int32(64)
                ) * cutlass.Uint32(0x01010101)
                bs3_0 = _ld_shared_u8(
                    b_smem0 + lane + cutlass.Int32(96)
                ) * cutlass.Uint32(0x01010101)
                codes_smem0 = ch0_base + cutlass.Int32(self.csf_codes_off_ch)
                offs_smem0 = ch0_base + cutlass.Int32(self.csf_offs_off_ch) + off_lead0
                exc_first0 = _ld_shared_s32(offs_smem0)
                exc_last0 = _ld_shared_s32(offs_smem0 + num_tc * cutlass.Int32(4))
                exc_bytes0 = (exc_last0 - exc_first0) * cutlass.Int32(2)
                if exc_bytes0 > cutlass.Int32(0):
                    exc_src0 = exc_u16_addr + cutlass.Int64(exc_first0) * cutlass.Int64(
                        2
                    )
                    exc_lead0 = cutlass.Int32(exc_src0 & cutlass.Int64(15))
                    exc_src_al0 = exc_src0 - cutlass.Int64(exc_lead0)
                    exc_tx0 = (
                        exc_bytes0 + exc_lead0 + cutlass.Int32(15)
                    ) & cutlass.Int32(-16)
                    if exc_tx0 <= cutlass.Int32(self.csf_exc_cap_bytes):
                        exc_in_smem0 = cutlass.Boolean(True)
                        exc_smem0 = (
                            ch0_base + cutlass.Int32(self.csf_exc_off_ch) + exc_lead0
                        )
                        tx2 = tx2 + exc_tx0

            exc_src_al1 = cutlass.Int64(0)
            exc_tx1 = cutlass.Int32(0)
            if cutlass.const_expr(self.channel_tiles == 2):
                if tr1 < tiles_r:
                    b_smem1 = ch1_base + cutlass.Int32(self.csf_bases_off_ch)
                    bs0_1 = _ld_shared_u8(b_smem1 + lane) * cutlass.Uint32(0x01010101)
                    bs1_1 = _ld_shared_u8(
                        b_smem1 + lane + cutlass.Int32(32)
                    ) * cutlass.Uint32(0x01010101)
                    bs2_1 = _ld_shared_u8(
                        b_smem1 + lane + cutlass.Int32(64)
                    ) * cutlass.Uint32(0x01010101)
                    bs3_1 = _ld_shared_u8(
                        b_smem1 + lane + cutlass.Int32(96)
                    ) * cutlass.Uint32(0x01010101)
                    codes_smem1 = ch1_base + cutlass.Int32(self.csf_codes_off_ch)
                    offs_smem1 = (
                        ch1_base + cutlass.Int32(self.csf_offs_off_ch) + off_lead1
                    )
                    exc_first1 = _ld_shared_s32(offs_smem1)
                    exc_last1 = _ld_shared_s32(offs_smem1 + num_tc * cutlass.Int32(4))
                    exc_bytes1 = (exc_last1 - exc_first1) * cutlass.Int32(2)
                    if exc_bytes1 > cutlass.Int32(0):
                        exc_src1 = exc_u16_addr + cutlass.Int64(
                            exc_first1
                        ) * cutlass.Int64(2)
                        exc_lead1 = cutlass.Int32(exc_src1 & cutlass.Int64(15))
                        exc_src_al1 = exc_src1 - cutlass.Int64(exc_lead1)
                        exc_tx1 = (
                            exc_bytes1 + exc_lead1 + cutlass.Int32(15)
                        ) & cutlass.Int32(-16)
                        if exc_tx1 <= cutlass.Int32(self.csf_exc_cap_bytes):
                            exc_in_smem1 = cutlass.Boolean(True)
                            exc_smem1 = (
                                ch1_base
                                + cutlass.Int32(self.csf_exc_off_ch)
                                + exc_lead1
                            )
                            tx2 = tx2 + exc_tx1

            if tx2 > cutlass.Int32(0):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(csf_bulk_mbar, tx2)
                    if exc_in_smem0:
                        _cp_async_bulk_g2s(
                            ch0_base + cutlass.Int32(self.csf_exc_off_ch),
                            exc_src_al0,
                            exc_tx0,
                            csf_bulk_mbar,
                        )
                    if cutlass.const_expr(self.channel_tiles == 2):
                        if exc_in_smem1:
                            _cp_async_bulk_g2s(
                                ch1_base + cutlass.Int32(self.csf_exc_off_ch),
                                exc_src_al1,
                                exc_tx1,
                                csf_bulk_mbar,
                            )
        else:
            if tr0 < tiles_r:
                row_base0 = bases_addr + (
                    cutlass.Int64(expert) * cutlass.Int64(num_channels)
                    + cutlass.Int64(tr0) * cutlass.Int64(128)
                )
                bs0_0 = _ld_global_nc_u8(
                    row_base0 + cutlass.Int64(lane)
                ) * cutlass.Uint32(0x01010101)
                bs1_0 = _ld_global_nc_u8(
                    row_base0 + cutlass.Int64(lane + cutlass.Int32(32))
                ) * cutlass.Uint32(0x01010101)
                bs2_0 = _ld_global_nc_u8(
                    row_base0 + cutlass.Int64(lane + cutlass.Int32(64))
                ) * cutlass.Uint32(0x01010101)
                bs3_0 = _ld_global_nc_u8(
                    row_base0 + cutlass.Int64(lane + cutlass.Int32(96))
                ) * cutlass.Uint32(0x01010101)
            if cutlass.const_expr(self.channel_tiles == 2):
                if tr1 < tiles_r:
                    row_base1 = bases_addr + (
                        cutlass.Int64(expert) * cutlass.Int64(num_channels)
                        + cutlass.Int64(tr1) * cutlass.Int64(128)
                    )
                    bs0_1 = _ld_global_nc_u8(
                        row_base1 + cutlass.Int64(lane)
                    ) * cutlass.Uint32(0x01010101)
                    bs1_1 = _ld_global_nc_u8(
                        row_base1 + cutlass.Int64(lane + cutlass.Int32(32))
                    ) * cutlass.Uint32(0x01010101)
                    bs2_1 = _ld_global_nc_u8(
                        row_base1 + cutlass.Int64(lane + cutlass.Int32(64))
                    ) * cutlass.Uint32(0x01010101)
                    bs3_1 = _ld_global_nc_u8(
                        row_base1 + cutlass.Int64(lane + cutlass.Int32(96))
                    ) * cutlass.Uint32(0x01010101)

        return (
            bulk_phase,
            tx2,
            bs0_0,
            bs1_0,
            bs2_0,
            bs3_0,
            codes_smem0,
            offs_smem0,
            exc_smem0,
            exc_first0,
            exc_in_smem0,
            bs0_1,
            bs1_1,
            bs2_1,
            bs3_1,
            codes_smem1,
            offs_smem1,
            exc_smem1,
            exc_first1,
            exc_in_smem1,
        )

    @cute.jit
    def _stage_tile_csf(
        self,
        expert,
        m_tile,
        cta_rank,
        num_channels,
        tiles_r,
        tiles_c,
        tiles_per_e,
        tc_start,
        tc_end,
        lane,
        csf_stage_addr,
        csf_bulk_mbar,
        bulk_phase,
        bases_addr,
        codes_addr,
        exc_off_addr,
        exc_u16_addr,
    ):
        """Synchronous 2-shot bulk-stage helper used for prologue / 1-slot fallback."""
        (tx1, tr0, base_flat0, off_lead0, tr1, base_flat1, off_lead1) = (
            self._issue_shot1_csf(
                expert,
                m_tile,
                cta_rank,
                num_channels,
                tiles_r,
                tiles_c,
                tiles_per_e,
                tc_start,
                tc_end,
                csf_stage_addr,
                csf_bulk_mbar,
                bases_addr,
                codes_addr,
                exc_off_addr,
            )
        )
        (
            bulk_phase,
            tx2,
            bs0_0,
            bs1_0,
            bs2_0,
            bs3_0,
            codes_smem0,
            offs_smem0,
            exc_smem0,
            exc_first0,
            exc_in_smem0,
            bs0_1,
            bs1_1,
            bs2_1,
            bs3_1,
            codes_smem1,
            offs_smem1,
            exc_smem1,
            exc_first1,
            exc_in_smem1,
        ) = self._finish_shot1_issue_shot2_csf(
            expert,
            num_channels,
            tiles_r,
            tc_start,
            tc_end,
            lane,
            csf_stage_addr,
            csf_bulk_mbar,
            bulk_phase,
            tx1,
            tr0,
            off_lead0,
            tr1,
            off_lead1,
            bases_addr,
            exc_u16_addr,
        )
        if tx2 > cutlass.Int32(0):
            cute.arch.mbarrier_wait(csf_bulk_mbar, bulk_phase)
            bulk_phase = bulk_phase ^ cutlass.Int32(1)
        return (
            bulk_phase,
            tr0,
            base_flat0,
            bs0_0,
            bs1_0,
            bs2_0,
            bs3_0,
            codes_smem0,
            offs_smem0,
            exc_smem0,
            exc_first0,
            exc_in_smem0,
            tr1,
            base_flat1,
            bs0_1,
            bs1_1,
            bs2_1,
            bs3_1,
            codes_smem1,
            offs_smem1,
            exc_smem1,
            exc_first1,
            exc_in_smem1,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma,
        cluster_layout,
        a_layout,
        b_layout,
        b_copy_layout,
        sfa_layout,
        sfb_layout,
        acc_layout,
        tma_atom_a,
        weights,
        csf_bases,
        csf_codes,
        csf_exc_offsets,
        csf_exc_u16,
        csf_far_offsets,
        csf_exc_far,
        tma_atom_b,
        tma_activations,
        tma_atom_sfb,
        gather_activations_sf,
        output,
        output_sf,
        tma_output,
        alpha,
        norm_const,
        token_mapping,
        expert_idx,
        mn_limit,
        num_tiles,
        token_final_scales,
        per_token_scale,
        clamped_relu2_limit,
        sched_params,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        block, block_y, block_z = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        cta_rank = (
            cutlass.Int32(0)
            if cutlass.const_expr(self.cta_group_size == 1)
            else cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        )
        publishes_ancestors = (block == 0) and (block_y == 0) and (block_z == 0)
        if cutlass.const_expr(self.use_clc_scheduler):
            publishes_ancestors = (self.cta_group_size == 1) or (cta_rank == 0)
        block = block // self.cta_group_size
        grid = grid // self.cta_group_size
        storage = utils.SmemAllocator().allocate(self.storage_type)
        operand_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.operand_barriers.data_ptr(),
            defer_sync=True,
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            cta_layout_vmnk=cluster_layout,
            tx_count=0,
        )
        acc_pipe = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_barriers.data_ptr(),
            defer_sync=True,
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 128 * self.cta_group_size
            ),
            cta_layout_vmnk=cluster_layout,
        )
        info_pipe = None
        clc_pipe = None
        if cutlass.const_expr(self.use_clc_scheduler):
            info_pipe = pipeline.PipelineAsync.create(
                barrier_storage=storage.tile_info_barriers.data_ptr(),
                num_stages=self.num_tile_info_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * (6 + 4 * self.gather_input + cutlass.Int32(cta_rank == 0)),
                ),
                defer_sync=True,
            )
            clc_pipe = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_barriers.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * self.cta_group_size
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout,
                defer_sync=True,
            )
        tmem = utils.TmemAllocator(
            storage.tmem_holding.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(
                barrier_id=3, num_threads=self.threads_per_cta
            ),
            allocator_warp_id=0,
            is_two_cta=self.cta_group_size == 2,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr
            if self.cta_group_size == 2
            else None,
        )
        if tidx == 0:
            cute.arch.mbarrier_init(storage.csf_bulk_mbar.ptr, 1)
            for stage in cutlass.range_constexpr(self.num_stages):
                cute.arch.mbarrier_init(
                    storage.sfa_barriers.data_ptr() + stage,
                    self.cta_group_size,
                )
                if cutlass.const_expr(self.gather_input):
                    cute.arch.mbarrier_init(
                        storage.gather_barriers.data_ptr() + stage,
                        self.cta_group_size,
                    )
                    cute.arch.mbarrier_init(
                        storage.gather_local_barriers.data_ptr() + stage,
                        1 + min(self.route_tile, 128),
                    )
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.cta_group_size == 2):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
        sA = storage.a.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.b.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        sB_copy = storage.b.get_tensor(b_copy_layout.outer, swizzle=b_copy_layout.inner)
        sSFA = storage.sfa.get_tensor(sfa_layout)
        sSFB = storage.sfb.get_tensor(sfb_layout)
        total_m_tiles = cute.ceil_div(weights.shape[0], self.mma_m * self.channel_tiles)
        k_tiles = cute.ceil_div(weights.shape[1], self.tile_k)
        k_per_slice = cute.ceil_div(k_tiles, self.split_k)
        if cutlass.const_expr(self.enable_pdl):
            waits_for_payload = cutlass.Boolean(True)
            if cutlass.const_expr(self.prefetch_weights_before_wait):
                waits_for_payload = (warp == self.activation_warp) | (warp >= 4)
            if waits_for_payload:
                cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.enable_pdl and self.pdl_signal_at == "startup"):
            if warp == self.activation_warp:
                if cutlass.const_expr(
                    self.publish_routing_before_signal
                    or (self.scatter_output and not self.use_fused_finalize)
                ):
                    if publishes_ancestors:
                        release_gpu()
                cute.arch.griddepcontrol_launch_dependents()
        num_routed_tiles = num_tiles[0]
        total_tiles = num_routed_tiles * total_m_tiles * self.split_k
        sInfo = None
        if cutlass.const_expr(self.use_clc_scheduler):
            sInfo = storage.tile_info.get_tensor(
                cute.make_layout((4, self.num_tile_info_stages), stride=(1, 4))
            )
        if warp < 4:
            if cutlass.const_expr(self.gather_input):
                cute.arch.setmaxregister_decrease(128)
            if warp == self.schedule_warp:
                if cutlass.const_expr(self.use_clc_scheduler):
                    sched = utils.ClcDynamicPersistentTileScheduler.create(
                        sched_params,
                        cute.arch.block_idx(),
                        cute.arch.grid_dim(),
                        storage.clc_response.data_ptr(),
                    )
                    work = sched.initial_work_tile_info()
                    info_producer = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_tile_info_stages
                    )
                    clc_producer = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.ProducerConsumer, 1
                    )
                    clc_consumer = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, 1
                    )
                    while work.is_valid_tile:
                        route = work.tile_idx[1]
                        is_routed = route < num_routed_tiles
                        if is_routed:
                            info_pipe.producer_acquire(info_producer)
                        if cta_rank == 0:
                            clc_pipe.producer_acquire(clc_producer)
                            sched.advance_to_next_work(
                                clc_pipe.producer_get_barrier(clc_producer)
                            )
                            clc_producer.advance()
                        if is_routed:
                            next_tile = (
                                route * total_m_tiles
                                + work.tile_idx[0] // self.cta_group_size
                            )
                            next_expert = expert_idx[route]
                            next_valid = cutlass.min(
                                self.route_tile,
                                mn_limit[route] - route * self.route_tile,
                            )
                            with cute.arch.elect_one():
                                sInfo[0, info_producer.index] = next_tile
                                sInfo[1, info_producer.index] = next_expert
                                sInfo[2, info_producer.index] = next_valid
                                info_pipe.producer_commit(info_producer)
                            info_producer.advance()
                        clc_pipe.consumer_wait(clc_consumer)
                        work = sched.get_current_work()
                        clc_pipe.consumer_release(clc_consumer)
                        clc_consumer.advance()
                    info_pipe.producer_acquire(info_producer)
                    with cute.arch.elect_one():
                        sInfo[0, info_producer.index] = cutlass.Int32(-1)
                        sInfo[1, info_producer.index] = cutlass.Int32(0)
                        sInfo[2, info_producer.index] = cutlass.Int32(0)
                        info_pipe.producer_commit(info_producer)
                    info_producer.advance()
                    if cta_rank == 0:
                        clc_pipe.producer_tail(clc_producer)
                else:
                    # Dedicated inline-CSF decoder warp when CLC scheduler is inactive (all FC2 & non-CLC FC1).
                    lane = cutlass.Int32(tidx & 31)
                    csf_producer = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    bases_addr = cutlass.Int64(csf_bases.iterator.toint())
                    codes_addr = cutlass.Int64(csf_codes.iterator.toint())
                    exc_off_addr = cutlass.Int64(csf_exc_offsets.iterator.toint())
                    exc_u16_addr = cutlass.Int64(csf_exc_u16.iterator.toint())
                    far_off_addr = (
                        cutlass.Int64(csf_far_offsets.iterator.toint())
                        if cutlass.const_expr(self.has_far_exceptions)
                        else cutlass.Int64(0)
                    )
                    exc_far_addr = (
                        cutlass.Int64(csf_exc_far.iterator.toint())
                        if cutlass.const_expr(self.has_far_exceptions)
                        else cutlass.Int64(0)
                    )
                    sfa_base_addr = cutlass.Int32(sSFA.iterator.toint())
                    csf_stage_addr = (
                        cutlass.Int32(storage.csf_stage.data_ptr().toint())
                        if cutlass.const_expr(self.csf_smem_staged)
                        else cutlass.Int32(0)
                    )
                    bulk_phase = cutlass.Int32(0)
                    tiles_r = weights.shape[0] // 128
                    tiles_c = weights.shape[1] // 128
                    tiles_per_e = tiles_r * tiles_c
                    sf_blocks_per_stage = self.tile_k // 128
                    tile = cutlass.Int32(block)
                    if tile >= total_tiles:
                        tile = cutlass.Int32(-1)
                    if cutlass.const_expr(self.csf_num_slots == 2):
                        cur_slot = cutlass.Int32(0)
                        k_start = cutlass.Int32(0)
                        k_end = cutlass.Int32(0)
                        tc_start = cutlass.Int32(0)
                        tr0 = cutlass.Int32(0)
                        base_flat0 = cutlass.Int64(0)
                        bs0_0 = cutlass.Uint32(0)
                        bs1_0 = cutlass.Uint32(0)
                        bs2_0 = cutlass.Uint32(0)
                        bs3_0 = cutlass.Uint32(0)
                        codes_smem0 = cutlass.Int32(0)
                        offs_smem0 = cutlass.Int32(0)
                        exc_smem0 = cutlass.Int32(0)
                        exc_first0 = cutlass.Int32(0)
                        exc_in_smem0 = cutlass.Boolean(False)
                        tr1 = cutlass.Int32(0)
                        base_flat1 = cutlass.Int64(0)
                        bs0_1 = cutlass.Uint32(0)
                        bs1_1 = cutlass.Uint32(0)
                        bs2_1 = cutlass.Uint32(0)
                        bs3_1 = cutlass.Uint32(0)
                        codes_smem1 = cutlass.Int32(0)
                        offs_smem1 = cutlass.Int32(0)
                        exc_smem1 = cutlass.Int32(0)
                        exc_first1 = cutlass.Int32(0)
                        exc_in_smem1 = cutlass.Boolean(False)
                        if tile >= 0:
                            work_tile = (
                                tile // self.split_k
                                if cutlass.const_expr(self.split_k > 1)
                                else tile
                            )
                            k_slice = (
                                tile % self.split_k
                                if cutlass.const_expr(self.split_k > 1)
                                else cutlass.Int32(0)
                            )
                            m_tile = work_tile % total_m_tiles
                            route_idx = work_tile // total_m_tiles
                            expert = expert_idx[route_idx]
                            k_start = (
                                k_slice * k_per_slice
                                if cutlass.const_expr(self.split_k > 1)
                                else cutlass.Int32(0)
                            )
                            k_end = (
                                cutlass.min(k_tiles, k_start + k_per_slice)
                                if cutlass.const_expr(self.split_k > 1)
                                else k_tiles
                            )
                            tc_start = k_start * cutlass.Int32(sf_blocks_per_stage)
                            tc_end = cutlass.min(
                                cutlass.Int32(tiles_c),
                                k_end * cutlass.Int32(sf_blocks_per_stage),
                            )
                            (
                                bulk_phase,
                                tr0,
                                base_flat0,
                                bs0_0,
                                bs1_0,
                                bs2_0,
                                bs3_0,
                                codes_smem0,
                                offs_smem0,
                                exc_smem0,
                                exc_first0,
                                exc_in_smem0,
                                tr1,
                                base_flat1,
                                bs0_1,
                                bs1_1,
                                bs2_1,
                                bs3_1,
                                codes_smem1,
                                offs_smem1,
                                exc_smem1,
                                exc_first1,
                                exc_in_smem1,
                            ) = self._stage_tile_csf(
                                expert,
                                m_tile,
                                cta_rank,
                                weights.shape[0],
                                tiles_r,
                                tiles_c,
                                tiles_per_e,
                                tc_start,
                                tc_end,
                                lane,
                                csf_stage_addr,
                                storage.csf_bulk_mbar.ptr,
                                bulk_phase,
                                bases_addr,
                                codes_addr,
                                exc_off_addr,
                                exc_u16_addr,
                            )
                        while tile >= 0:
                            next_slot = cur_slot ^ cutlass.Int32(1)
                            next_slot_addr = csf_stage_addr + next_slot * cutlass.Int32(
                                self.csf_slot_stride
                            )
                            next_tile = tile + grid
                            if next_tile >= total_tiles:
                                next_tile = cutlass.Int32(-1)
                            next_expert = cutlass.Int32(0)
                            next_m_tile = cutlass.Int32(0)
                            next_k_start = cutlass.Int32(0)
                            next_k_end = cutlass.Int32(0)
                            next_tc_start = cutlass.Int32(0)
                            next_tc_end = cutlass.Int32(0)
                            if next_tile >= 0:
                                n_work = (
                                    next_tile // self.split_k
                                    if cutlass.const_expr(self.split_k > 1)
                                    else next_tile
                                )
                                n_k_slice = (
                                    next_tile % self.split_k
                                    if cutlass.const_expr(self.split_k > 1)
                                    else cutlass.Int32(0)
                                )
                                next_m_tile = n_work % total_m_tiles
                                next_expert = expert_idx[n_work // total_m_tiles]
                                next_k_start = (
                                    n_k_slice * k_per_slice
                                    if cutlass.const_expr(self.split_k > 1)
                                    else cutlass.Int32(0)
                                )
                                next_k_end = (
                                    cutlass.min(k_tiles, next_k_start + k_per_slice)
                                    if cutlass.const_expr(self.split_k > 1)
                                    else k_tiles
                                )
                                next_tc_start = next_k_start * cutlass.Int32(
                                    sf_blocks_per_stage
                                )
                                next_tc_end = cutlass.min(
                                    cutlass.Int32(tiles_c),
                                    next_k_end * cutlass.Int32(sf_blocks_per_stage),
                                )
                            mid_k = k_start + ((k_end - k_start) // cutlass.Int32(2))
                            n_tx1 = cutlass.Int32(0)
                            n_tx2 = cutlass.Int32(0)
                            n_tr0 = cutlass.Int32(0)
                            n_base_flat0 = cutlass.Int64(0)
                            n_off_lead0 = cutlass.Int32(0)
                            n_tr1 = cutlass.Int32(0)
                            n_base_flat1 = cutlass.Int64(0)
                            n_off_lead1 = cutlass.Int32(0)
                            n_bs0_0 = cutlass.Uint32(0)
                            n_bs1_0 = cutlass.Uint32(0)
                            n_bs2_0 = cutlass.Uint32(0)
                            n_bs3_0 = cutlass.Uint32(0)
                            n_codes_smem0 = cutlass.Int32(0)
                            n_offs_smem0 = cutlass.Int32(0)
                            n_exc_smem0 = cutlass.Int32(0)
                            n_exc_first0 = cutlass.Int32(0)
                            n_exc_in_smem0 = cutlass.Boolean(False)
                            n_bs0_1 = cutlass.Uint32(0)
                            n_bs1_1 = cutlass.Uint32(0)
                            n_bs2_1 = cutlass.Uint32(0)
                            n_bs3_1 = cutlass.Uint32(0)
                            n_codes_smem1 = cutlass.Int32(0)
                            n_offs_smem1 = cutlass.Int32(0)
                            n_exc_smem1 = cutlass.Int32(0)
                            n_exc_first1 = cutlass.Int32(0)
                            n_exc_in_smem1 = cutlass.Boolean(False)
                            if k_start < k_end:
                                for k_tile in cutlass.range(k_start, k_end):
                                    operand_pipe.sync_object_empty.wait(
                                        csf_producer.index, csf_producer.phase
                                    )
                                    self.decode_csf_sfa_tile(
                                        sfa_base_addr
                                        + (csf_producer.index * self.channel_tiles)
                                        * self.sf_stage_bytes,
                                        tr0,
                                        tiles_r,
                                        tiles_c,
                                        base_flat0,
                                        tc_start,
                                        k_tile,
                                        sf_blocks_per_stage,
                                        lane,
                                        bs0_0,
                                        bs1_0,
                                        bs2_0,
                                        bs3_0,
                                        codes_smem0,
                                        offs_smem0,
                                        exc_smem0,
                                        exc_first0,
                                        exc_in_smem0,
                                        codes_addr,
                                        exc_off_addr,
                                        exc_u16_addr,
                                        far_off_addr,
                                        exc_far_addr,
                                    )
                                    if cutlass.const_expr(self.channel_tiles == 2):
                                        self.decode_csf_sfa_tile(
                                            sfa_base_addr
                                            + (
                                                csf_producer.index * self.channel_tiles
                                                + 1
                                            )
                                            * self.sf_stage_bytes,
                                            tr1,
                                            tiles_r,
                                            tiles_c,
                                            base_flat1,
                                            tc_start,
                                            k_tile,
                                            sf_blocks_per_stage,
                                            lane,
                                            bs0_1,
                                            bs1_1,
                                            bs2_1,
                                            bs3_1,
                                            codes_smem1,
                                            offs_smem1,
                                            exc_smem1,
                                            exc_first1,
                                            exc_in_smem1,
                                            codes_addr,
                                            exc_off_addr,
                                            exc_u16_addr,
                                            far_off_addr,
                                            exc_far_addr,
                                        )
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.sync_warp()
                                    with cute.arch.elect_one():
                                        _gather_mbarrier_arrive(
                                            storage.sfa_barriers.data_ptr()
                                            + csf_producer.index,
                                            self.cta_group_size,
                                        )
                                    csf_producer.advance()
                                    if (k_tile == k_start) & (next_tile >= 0):
                                        (
                                            n_tx1,
                                            n_tr0,
                                            n_base_flat0,
                                            n_off_lead0,
                                            n_tr1,
                                            n_base_flat1,
                                            n_off_lead1,
                                        ) = self._issue_shot1_csf(
                                            next_expert,
                                            next_m_tile,
                                            cta_rank,
                                            weights.shape[0],
                                            tiles_r,
                                            tiles_c,
                                            tiles_per_e,
                                            next_tc_start,
                                            next_tc_end,
                                            next_slot_addr,
                                            storage.csf_bulk_mbar.ptr,
                                            bases_addr,
                                            codes_addr,
                                            exc_off_addr,
                                        )
                                    if (k_tile == mid_k) & (next_tile >= 0):
                                        (
                                            bulk_phase,
                                            n_tx2,
                                            n_bs0_0,
                                            n_bs1_0,
                                            n_bs2_0,
                                            n_bs3_0,
                                            n_codes_smem0,
                                            n_offs_smem0,
                                            n_exc_smem0,
                                            n_exc_first0,
                                            n_exc_in_smem0,
                                            n_bs0_1,
                                            n_bs1_1,
                                            n_bs2_1,
                                            n_bs3_1,
                                            n_codes_smem1,
                                            n_offs_smem1,
                                            n_exc_smem1,
                                            n_exc_first1,
                                            n_exc_in_smem1,
                                        ) = self._finish_shot1_issue_shot2_csf(
                                            next_expert,
                                            weights.shape[0],
                                            tiles_r,
                                            next_tc_start,
                                            next_tc_end,
                                            lane,
                                            next_slot_addr,
                                            storage.csf_bulk_mbar.ptr,
                                            bulk_phase,
                                            n_tx1,
                                            n_tr0,
                                            n_off_lead0,
                                            n_tr1,
                                            n_off_lead1,
                                            bases_addr,
                                            exc_u16_addr,
                                        )
                                if (next_tile >= 0) & (n_tx2 > cutlass.Int32(0)):
                                    cute.arch.mbarrier_wait(
                                        storage.csf_bulk_mbar.ptr, bulk_phase
                                    )
                                    bulk_phase = bulk_phase ^ cutlass.Int32(1)
                            elif next_tile >= 0:
                                (
                                    bulk_phase,
                                    n_tr0,
                                    n_base_flat0,
                                    n_bs0_0,
                                    n_bs1_0,
                                    n_bs2_0,
                                    n_bs3_0,
                                    n_codes_smem0,
                                    n_offs_smem0,
                                    n_exc_smem0,
                                    n_exc_first0,
                                    n_exc_in_smem0,
                                    n_tr1,
                                    n_base_flat1,
                                    n_bs0_1,
                                    n_bs1_1,
                                    n_bs2_1,
                                    n_bs3_1,
                                    n_codes_smem1,
                                    n_offs_smem1,
                                    n_exc_smem1,
                                    n_exc_first1,
                                    n_exc_in_smem1,
                                ) = self._stage_tile_csf(
                                    next_expert,
                                    next_m_tile,
                                    cta_rank,
                                    weights.shape[0],
                                    tiles_r,
                                    tiles_c,
                                    tiles_per_e,
                                    next_tc_start,
                                    next_tc_end,
                                    lane,
                                    next_slot_addr,
                                    storage.csf_bulk_mbar.ptr,
                                    bulk_phase,
                                    bases_addr,
                                    codes_addr,
                                    exc_off_addr,
                                    exc_u16_addr,
                                )
                            tile = next_tile
                            cur_slot = next_slot
                            k_start = next_k_start
                            k_end = next_k_end
                            tc_start = next_tc_start
                            tr0 = n_tr0
                            base_flat0 = n_base_flat0
                            bs0_0 = n_bs0_0
                            bs1_0 = n_bs1_0
                            bs2_0 = n_bs2_0
                            bs3_0 = n_bs3_0
                            codes_smem0 = n_codes_smem0
                            offs_smem0 = n_offs_smem0
                            exc_smem0 = n_exc_smem0
                            exc_first0 = n_exc_first0
                            exc_in_smem0 = n_exc_in_smem0
                            tr1 = n_tr1
                            base_flat1 = n_base_flat1
                            bs0_1 = n_bs0_1
                            bs1_1 = n_bs1_1
                            bs2_1 = n_bs2_1
                            bs3_1 = n_bs3_1
                            codes_smem1 = n_codes_smem1
                            offs_smem1 = n_offs_smem1
                            exc_smem1 = n_exc_smem1
                            exc_first1 = n_exc_first1
                            exc_in_smem1 = n_exc_in_smem1
                    else:
                        while tile >= 0:
                            work_tile = (
                                tile // self.split_k
                                if cutlass.const_expr(self.split_k > 1)
                                else tile
                            )
                            k_slice = (
                                tile % self.split_k
                                if cutlass.const_expr(self.split_k > 1)
                                else cutlass.Int32(0)
                            )
                            m_tile = work_tile % total_m_tiles
                            route_idx = work_tile // total_m_tiles
                            expert = expert_idx[route_idx]
                            k_start = (
                                k_slice * k_per_slice
                                if cutlass.const_expr(self.split_k > 1)
                                else cutlass.Int32(0)
                            )
                            k_end = (
                                cutlass.min(k_tiles, k_start + k_per_slice)
                                if cutlass.const_expr(self.split_k > 1)
                                else k_tiles
                            )
                            tc_start = k_start * cutlass.Int32(sf_blocks_per_stage)
                            tc_end = cutlass.min(
                                cutlass.Int32(tiles_c),
                                k_end * cutlass.Int32(sf_blocks_per_stage),
                            )
                            (
                                bulk_phase,
                                tr0,
                                base_flat0,
                                bs0_0,
                                bs1_0,
                                bs2_0,
                                bs3_0,
                                codes_smem0,
                                offs_smem0,
                                exc_smem0,
                                exc_first0,
                                exc_in_smem0,
                                tr1,
                                base_flat1,
                                bs0_1,
                                bs1_1,
                                bs2_1,
                                bs3_1,
                                codes_smem1,
                                offs_smem1,
                                exc_smem1,
                                exc_first1,
                                exc_in_smem1,
                            ) = self._stage_tile_csf(
                                expert,
                                m_tile,
                                cta_rank,
                                weights.shape[0],
                                tiles_r,
                                tiles_c,
                                tiles_per_e,
                                tc_start,
                                tc_end,
                                lane,
                                csf_stage_addr,
                                storage.csf_bulk_mbar.ptr,
                                bulk_phase,
                                bases_addr,
                                codes_addr,
                                exc_off_addr,
                                exc_u16_addr,
                            )
                            for k_tile in cutlass.range(k_start, k_end):
                                operand_pipe.sync_object_empty.wait(
                                    csf_producer.index, csf_producer.phase
                                )
                                self.decode_csf_sfa_tile(
                                    sfa_base_addr
                                    + (csf_producer.index * self.channel_tiles)
                                    * self.sf_stage_bytes,
                                    tr0,
                                    tiles_r,
                                    tiles_c,
                                    base_flat0,
                                    tc_start,
                                    k_tile,
                                    sf_blocks_per_stage,
                                    lane,
                                    bs0_0,
                                    bs1_0,
                                    bs2_0,
                                    bs3_0,
                                    codes_smem0,
                                    offs_smem0,
                                    exc_smem0,
                                    exc_first0,
                                    exc_in_smem0,
                                    codes_addr,
                                    exc_off_addr,
                                    exc_u16_addr,
                                    far_off_addr,
                                    exc_far_addr,
                                )
                                if cutlass.const_expr(self.channel_tiles == 2):
                                    self.decode_csf_sfa_tile(
                                        sfa_base_addr
                                        + (csf_producer.index * self.channel_tiles + 1)
                                        * self.sf_stage_bytes,
                                        tr1,
                                        tiles_r,
                                        tiles_c,
                                        base_flat1,
                                        tc_start,
                                        k_tile,
                                        sf_blocks_per_stage,
                                        lane,
                                        bs0_1,
                                        bs1_1,
                                        bs2_1,
                                        bs3_1,
                                        codes_smem1,
                                        offs_smem1,
                                        exc_smem1,
                                        exc_first1,
                                        exc_in_smem1,
                                        codes_addr,
                                        exc_off_addr,
                                        exc_u16_addr,
                                        far_off_addr,
                                        exc_far_addr,
                                    )
                                cute.arch.fence_view_async_shared()
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    _gather_mbarrier_arrive(
                                        storage.sfa_barriers.data_ptr()
                                        + csf_producer.index,
                                        self.cta_group_size,
                                    )
                                csf_producer.advance()
                            tile = tile + grid
                            if tile >= total_tiles:
                                tile = cutlass.Int32(-1)
            elif warp == self.weight_warp:
                gA = cute.local_tile(
                    weights, (self.mma_m, self.tile_k), (None, None, None)
                )
                tCgA = tiled_mma.get_slice(cta_rank).partition_A(gA)
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(tCgA, 0, 3),
                )
                producer = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_stages
                )
                info_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_tile_info_stages
                )
                tile, scheduled_expert, _, info_state = self.next_work(
                    info_pipe, info_state, sInfo, block, total_tiles
                )
                while tile >= 0:
                    work_tile = (
                        tile // self.split_k
                        if cutlass.const_expr(self.split_k > 1)
                        else tile
                    )
                    k_slice = (
                        tile % self.split_k
                        if cutlass.const_expr(self.split_k > 1)
                        else cutlass.Int32(0)
                    )
                    m_tile = work_tile % total_m_tiles
                    route_idx = work_tile // total_m_tiles
                    expert = (
                        scheduled_expert
                        if cutlass.const_expr(self.use_clc_scheduler)
                        else expert_idx[route_idx]
                    )
                    weight_hint = self.weight_cache_hint(
                        route_idx, expert, expert_idx, num_routed_tiles
                    )
                    k_start = (
                        k_slice * k_per_slice
                        if cutlass.const_expr(self.split_k > 1)
                        else cutlass.Int32(0)
                    )
                    k_end = (
                        cutlass.min(k_tiles, k_start + k_per_slice)
                        if cutlass.const_expr(self.split_k > 1)
                        else k_tiles
                    )
                    for k_tile in cutlass.range(k_start, k_end):
                        self.load_weight_a_stage(
                            operand_pipe,
                            producer,
                            tma_atom_a,
                            tAgA,
                            tAsA,
                            m_tile,
                            k_tile,
                            expert,
                            weight_hint,
                        )
                        producer.advance()
                    tile, scheduled_expert, _, info_state = self.next_work(
                        info_pipe, info_state, sInfo, tile + grid, total_tiles
                    )
                if cutlass.const_expr(
                    self.enable_pdl and self.prefetch_weights_before_wait
                ):
                    cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(
                    self.enable_pdl and self.pdl_signal_at == "producer_exit"
                ):
                    if cutlass.const_expr(
                        self.scatter_output and not self.use_fused_finalize
                    ):
                        if publishes_ancestors:
                            release_gpu()
                    cute.arch.griddepcontrol_launch_dependents()
                operand_pipe.producer_tail(producer.clone())
            elif warp == self.activation_warp:
                if cutlass.const_expr(not self.gather_input):
                    producer = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_stages
                    )
                    info_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.num_tile_info_stages
                    )
                    tile, _, scheduled_valid, info_state = self.next_work(
                        info_pipe, info_state, sInfo, block, total_tiles
                    )
                    while tile >= 0:
                        work_tile = (
                            tile // self.split_k
                            if cutlass.const_expr(self.split_k > 1)
                            else tile
                        )
                        k_slice = (
                            tile % self.split_k
                            if cutlass.const_expr(self.split_k > 1)
                            else cutlass.Int32(0)
                        )
                        route_idx = work_tile // total_m_tiles
                        route_start = route_idx * self.route_tile
                        valid = (
                            scheduled_valid
                            if cutlass.const_expr(self.use_clc_scheduler)
                            else cutlass.min(
                                self.route_tile, mn_limit[route_idx] - route_start
                            )
                        )
                        gB = cute.local_tile(
                            cute.domain_offset(
                                (
                                    route_start
                                    + cta_rank
                                    * (((valid + 15) & -16) // self.cta_group_size),
                                    0,
                                ),
                                tma_activations,
                            ),
                            (self.b_copy_rows, self.tile_k),
                            (0, None),
                        )
                        tBsB, tBgB = cpasync.tma_partition(
                            tma_atom_b,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sB_copy, 0, 2),
                            cute.group_modes(gB, 0, 2),
                        )
                        k_start = (
                            k_slice * k_per_slice
                            if cutlass.const_expr(self.split_k > 1)
                            else cutlass.Int32(0)
                        )
                        k_end = (
                            cutlass.min(k_tiles, k_start + k_per_slice)
                            if cutlass.const_expr(self.split_k > 1)
                            else k_tiles
                        )
                        for k_tile in cutlass.range(k_start, k_end):
                            operand_pipe.sync_object_empty.wait(
                                producer.index, producer.phase
                            )
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, k_tile)],
                                tBsB[(None, producer.index)],
                                tma_bar_ptr=operand_pipe.producer_get_barrier(producer),
                                cache_policy=cutlass.Int64(
                                    self.activation_cache_policy
                                ),
                            )
                            for row_block in cutlass.range_constexpr(
                                self.sfb_row_blocks
                            ):
                                with cute.arch.elect_one():
                                    _blockscaled_tma_sfb(
                                        tma_atom_sfb,
                                        sSFB.iterator
                                        + producer.index * self.sfb_stage_bytes
                                        + row_block * self.sf_stage_bytes,
                                        operand_pipe.producer_get_barrier(producer),
                                        k_tile * (self.tile_k // self.sf_block_k),
                                        route_idx * self.sfb_row_blocks + row_block,
                                        self.cta_group_size,
                                        self.activation_cache_policy,
                                    )
                            producer.advance()
                        tile, _, scheduled_valid, info_state = self.next_work(
                            info_pipe, info_state, sInfo, tile + grid, total_tiles
                        )
                else:
                    gather_consumer = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.num_stages
                    )
                    info_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.num_tile_info_stages
                    )
                    if cutlass.const_expr(self.use_clc_scheduler):
                        # When CLC owns Warp 3, Warp 1 decodes inline CSF in parallel
                        # with Gather4 (Warps 8..11) and relays gather completion.
                        lane = cutlass.Int32(tidx & 31)
                        csf_producer = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer, self.num_stages
                        )
                        bases_addr = cutlass.Int64(csf_bases.iterator.toint())
                        codes_addr = cutlass.Int64(csf_codes.iterator.toint())
                        exc_off_addr = cutlass.Int64(csf_exc_offsets.iterator.toint())
                        exc_u16_addr = cutlass.Int64(csf_exc_u16.iterator.toint())
                        far_off_addr = (
                            cutlass.Int64(csf_far_offsets.iterator.toint())
                            if cutlass.const_expr(self.has_far_exceptions)
                            else cutlass.Int64(0)
                        )
                        exc_far_addr = (
                            cutlass.Int64(csf_exc_far.iterator.toint())
                            if cutlass.const_expr(self.has_far_exceptions)
                            else cutlass.Int64(0)
                        )
                        sfa_base_addr = cutlass.Int32(sSFA.iterator.toint())
                        csf_stage_addr = (
                            cutlass.Int32(storage.csf_stage.data_ptr().toint())
                            if cutlass.const_expr(self.csf_smem_staged)
                            else cutlass.Int32(0)
                        )
                        bulk_phase = cutlass.Int32(0)
                        tiles_r = weights.shape[0] // 128
                        tiles_c = weights.shape[1] // 128
                        tiles_per_e = tiles_r * tiles_c
                        sf_blocks_per_stage = self.tile_k // 128
                        tile, scheduled_expert, _, info_state = self.next_work(
                            info_pipe, info_state, sInfo, block, total_tiles
                        )
                        if cutlass.const_expr(self.csf_num_slots == 2):
                            cur_slot = cutlass.Int32(0)
                            tr0 = cutlass.Int32(0)
                            base_flat0 = cutlass.Int64(0)
                            bs0_0 = cutlass.Uint32(0)
                            bs1_0 = cutlass.Uint32(0)
                            bs2_0 = cutlass.Uint32(0)
                            bs3_0 = cutlass.Uint32(0)
                            codes_smem0 = cutlass.Int32(0)
                            offs_smem0 = cutlass.Int32(0)
                            exc_smem0 = cutlass.Int32(0)
                            exc_first0 = cutlass.Int32(0)
                            exc_in_smem0 = cutlass.Boolean(False)
                            tr1 = cutlass.Int32(0)
                            base_flat1 = cutlass.Int64(0)
                            bs0_1 = cutlass.Uint32(0)
                            bs1_1 = cutlass.Uint32(0)
                            bs2_1 = cutlass.Uint32(0)
                            bs3_1 = cutlass.Uint32(0)
                            codes_smem1 = cutlass.Int32(0)
                            offs_smem1 = cutlass.Int32(0)
                            exc_smem1 = cutlass.Int32(0)
                            exc_first1 = cutlass.Int32(0)
                            exc_in_smem1 = cutlass.Boolean(False)
                            if tile >= 0:
                                (
                                    bulk_phase,
                                    tr0,
                                    base_flat0,
                                    bs0_0,
                                    bs1_0,
                                    bs2_0,
                                    bs3_0,
                                    codes_smem0,
                                    offs_smem0,
                                    exc_smem0,
                                    exc_first0,
                                    exc_in_smem0,
                                    tr1,
                                    base_flat1,
                                    bs0_1,
                                    bs1_1,
                                    bs2_1,
                                    bs3_1,
                                    codes_smem1,
                                    offs_smem1,
                                    exc_smem1,
                                    exc_first1,
                                    exc_in_smem1,
                                ) = self._stage_tile_csf(
                                    scheduled_expert,
                                    tile % total_m_tiles,
                                    cta_rank,
                                    weights.shape[0],
                                    tiles_r,
                                    tiles_c,
                                    tiles_per_e,
                                    cutlass.Int32(0),
                                    cutlass.Int32(tiles_c),
                                    lane,
                                    csf_stage_addr,
                                    storage.csf_bulk_mbar.ptr,
                                    bulk_phase,
                                    bases_addr,
                                    codes_addr,
                                    exc_off_addr,
                                    exc_u16_addr,
                                )
                            mid_k = k_tiles // cutlass.Int32(2)
                            while tile >= 0:
                                next_slot = cur_slot ^ cutlass.Int32(1)
                                next_slot_addr = (
                                    csf_stage_addr
                                    + next_slot * cutlass.Int32(self.csf_slot_stride)
                                )
                                next_tile = cutlass.Int32(-1)
                                next_expert = cutlass.Int32(0)
                                n_tx1 = cutlass.Int32(0)
                                n_tx2 = cutlass.Int32(0)
                                n_tr0 = cutlass.Int32(0)
                                n_base_flat0 = cutlass.Int64(0)
                                n_off_lead0 = cutlass.Int32(0)
                                n_tr1 = cutlass.Int32(0)
                                n_base_flat1 = cutlass.Int64(0)
                                n_off_lead1 = cutlass.Int32(0)
                                n_bs0_0 = cutlass.Uint32(0)
                                n_bs1_0 = cutlass.Uint32(0)
                                n_bs2_0 = cutlass.Uint32(0)
                                n_bs3_0 = cutlass.Uint32(0)
                                n_codes_smem0 = cutlass.Int32(0)
                                n_offs_smem0 = cutlass.Int32(0)
                                n_exc_smem0 = cutlass.Int32(0)
                                n_exc_first0 = cutlass.Int32(0)
                                n_exc_in_smem0 = cutlass.Boolean(False)
                                n_bs0_1 = cutlass.Uint32(0)
                                n_bs1_1 = cutlass.Uint32(0)
                                n_bs2_1 = cutlass.Uint32(0)
                                n_bs3_1 = cutlass.Uint32(0)
                                n_codes_smem1 = cutlass.Int32(0)
                                n_offs_smem1 = cutlass.Int32(0)
                                n_exc_smem1 = cutlass.Int32(0)
                                n_exc_first1 = cutlass.Int32(0)
                                n_exc_in_smem1 = cutlass.Boolean(False)
                                for k_tile in cutlass.range(k_tiles):
                                    operand_pipe.sync_object_empty.wait(
                                        csf_producer.index, csf_producer.phase
                                    )
                                    self.decode_csf_sfa_tile(
                                        sfa_base_addr
                                        + (csf_producer.index * self.channel_tiles)
                                        * self.sf_stage_bytes,
                                        tr0,
                                        tiles_r,
                                        tiles_c,
                                        base_flat0,
                                        cutlass.Int32(0),
                                        k_tile,
                                        sf_blocks_per_stage,
                                        lane,
                                        bs0_0,
                                        bs1_0,
                                        bs2_0,
                                        bs3_0,
                                        codes_smem0,
                                        offs_smem0,
                                        exc_smem0,
                                        exc_first0,
                                        exc_in_smem0,
                                        codes_addr,
                                        exc_off_addr,
                                        exc_u16_addr,
                                        far_off_addr,
                                        exc_far_addr,
                                    )
                                    if cutlass.const_expr(self.channel_tiles == 2):
                                        self.decode_csf_sfa_tile(
                                            sfa_base_addr
                                            + (
                                                csf_producer.index * self.channel_tiles
                                                + 1
                                            )
                                            * self.sf_stage_bytes,
                                            tr1,
                                            tiles_r,
                                            tiles_c,
                                            base_flat1,
                                            cutlass.Int32(0),
                                            k_tile,
                                            sf_blocks_per_stage,
                                            lane,
                                            bs0_1,
                                            bs1_1,
                                            bs2_1,
                                            bs3_1,
                                            codes_smem1,
                                            offs_smem1,
                                            exc_smem1,
                                            exc_first1,
                                            exc_in_smem1,
                                            codes_addr,
                                            exc_off_addr,
                                            exc_u16_addr,
                                            far_off_addr,
                                            exc_far_addr,
                                        )
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.sync_warp()
                                    with cute.arch.elect_one():
                                        _gather_mbarrier_arrive(
                                            storage.sfa_barriers.data_ptr()
                                            + csf_producer.index,
                                            self.cta_group_size,
                                        )
                                    if k_tile == cutlass.Int32(0):
                                        next_tile, next_expert, _, info_state = (
                                            self.next_work(
                                                info_pipe,
                                                info_state,
                                                sInfo,
                                                tile + grid,
                                                total_tiles,
                                            )
                                        )
                                        if next_tile >= 0:
                                            (
                                                n_tx1,
                                                n_tr0,
                                                n_base_flat0,
                                                n_off_lead0,
                                                n_tr1,
                                                n_base_flat1,
                                                n_off_lead1,
                                            ) = self._issue_shot1_csf(
                                                next_expert,
                                                next_tile % total_m_tiles,
                                                cta_rank,
                                                weights.shape[0],
                                                tiles_r,
                                                tiles_c,
                                                tiles_per_e,
                                                cutlass.Int32(0),
                                                cutlass.Int32(tiles_c),
                                                next_slot_addr,
                                                storage.csf_bulk_mbar.ptr,
                                                bases_addr,
                                                codes_addr,
                                                exc_off_addr,
                                            )
                                    cute.arch.mbarrier_wait(
                                        storage.gather_local_barriers.data_ptr()
                                        + gather_consumer.index,
                                        gather_consumer.phase,
                                    )
                                    cute.arch.fence_view_async_shared()
                                    with cute.arch.elect_one():
                                        _gather_mbarrier_arrive(
                                            storage.gather_barriers.data_ptr()
                                            + gather_consumer.index,
                                            self.cta_group_size,
                                        )
                                    if (k_tile == mid_k) & (next_tile >= 0):
                                        (
                                            bulk_phase,
                                            n_tx2,
                                            n_bs0_0,
                                            n_bs1_0,
                                            n_bs2_0,
                                            n_bs3_0,
                                            n_codes_smem0,
                                            n_offs_smem0,
                                            n_exc_smem0,
                                            n_exc_first0,
                                            n_exc_in_smem0,
                                            n_bs0_1,
                                            n_bs1_1,
                                            n_bs2_1,
                                            n_bs3_1,
                                            n_codes_smem1,
                                            n_offs_smem1,
                                            n_exc_smem1,
                                            n_exc_first1,
                                            n_exc_in_smem1,
                                        ) = self._finish_shot1_issue_shot2_csf(
                                            next_expert,
                                            weights.shape[0],
                                            tiles_r,
                                            cutlass.Int32(0),
                                            cutlass.Int32(tiles_c),
                                            lane,
                                            next_slot_addr,
                                            storage.csf_bulk_mbar.ptr,
                                            bulk_phase,
                                            n_tx1,
                                            n_tr0,
                                            n_off_lead0,
                                            n_tr1,
                                            n_off_lead1,
                                            bases_addr,
                                            exc_u16_addr,
                                        )
                                    csf_producer.advance()
                                    gather_consumer.advance()
                                if (next_tile >= 0) & (n_tx2 > cutlass.Int32(0)):
                                    cute.arch.mbarrier_wait(
                                        storage.csf_bulk_mbar.ptr, bulk_phase
                                    )
                                    bulk_phase = bulk_phase ^ cutlass.Int32(1)
                                tile = next_tile
                                scheduled_expert = next_expert
                                cur_slot = next_slot
                                tr0 = n_tr0
                                base_flat0 = n_base_flat0
                                bs0_0 = n_bs0_0
                                bs1_0 = n_bs1_0
                                bs2_0 = n_bs2_0
                                bs3_0 = n_bs3_0
                                codes_smem0 = n_codes_smem0
                                offs_smem0 = n_offs_smem0
                                exc_smem0 = n_exc_smem0
                                exc_first0 = n_exc_first0
                                exc_in_smem0 = n_exc_in_smem0
                                tr1 = n_tr1
                                base_flat1 = n_base_flat1
                                bs0_1 = n_bs0_1
                                bs1_1 = n_bs1_1
                                bs2_1 = n_bs2_1
                                bs3_1 = n_bs3_1
                                codes_smem1 = n_codes_smem1
                                offs_smem1 = n_offs_smem1
                                exc_smem1 = n_exc_smem1
                                exc_first1 = n_exc_first1
                                exc_in_smem1 = n_exc_in_smem1
                        else:
                            while tile >= 0:
                                m_tile = tile % total_m_tiles
                                (
                                    bulk_phase,
                                    tr0,
                                    base_flat0,
                                    bs0_0,
                                    bs1_0,
                                    bs2_0,
                                    bs3_0,
                                    codes_smem0,
                                    offs_smem0,
                                    exc_smem0,
                                    exc_first0,
                                    exc_in_smem0,
                                    tr1,
                                    base_flat1,
                                    bs0_1,
                                    bs1_1,
                                    bs2_1,
                                    bs3_1,
                                    codes_smem1,
                                    offs_smem1,
                                    exc_smem1,
                                    exc_first1,
                                    exc_in_smem1,
                                ) = self._stage_tile_csf(
                                    scheduled_expert,
                                    m_tile,
                                    cta_rank,
                                    weights.shape[0],
                                    tiles_r,
                                    tiles_c,
                                    tiles_per_e,
                                    cutlass.Int32(0),
                                    cutlass.Int32(tiles_c),
                                    lane,
                                    csf_stage_addr,
                                    storage.csf_bulk_mbar.ptr,
                                    bulk_phase,
                                    bases_addr,
                                    codes_addr,
                                    exc_off_addr,
                                    exc_u16_addr,
                                )
                                for k_tile in cutlass.range(k_tiles):
                                    operand_pipe.sync_object_empty.wait(
                                        csf_producer.index, csf_producer.phase
                                    )
                                    self.decode_csf_sfa_tile(
                                        sfa_base_addr
                                        + (csf_producer.index * self.channel_tiles)
                                        * self.sf_stage_bytes,
                                        tr0,
                                        tiles_r,
                                        tiles_c,
                                        base_flat0,
                                        cutlass.Int32(0),
                                        k_tile,
                                        sf_blocks_per_stage,
                                        lane,
                                        bs0_0,
                                        bs1_0,
                                        bs2_0,
                                        bs3_0,
                                        codes_smem0,
                                        offs_smem0,
                                        exc_smem0,
                                        exc_first0,
                                        exc_in_smem0,
                                        codes_addr,
                                        exc_off_addr,
                                        exc_u16_addr,
                                        far_off_addr,
                                        exc_far_addr,
                                    )
                                    if cutlass.const_expr(self.channel_tiles == 2):
                                        self.decode_csf_sfa_tile(
                                            sfa_base_addr
                                            + (
                                                csf_producer.index * self.channel_tiles
                                                + 1
                                            )
                                            * self.sf_stage_bytes,
                                            tr1,
                                            tiles_r,
                                            tiles_c,
                                            base_flat1,
                                            cutlass.Int32(0),
                                            k_tile,
                                            sf_blocks_per_stage,
                                            lane,
                                            bs0_1,
                                            bs1_1,
                                            bs2_1,
                                            bs3_1,
                                            codes_smem1,
                                            offs_smem1,
                                            exc_smem1,
                                            exc_first1,
                                            exc_in_smem1,
                                            codes_addr,
                                            exc_off_addr,
                                            exc_u16_addr,
                                            far_off_addr,
                                            exc_far_addr,
                                        )
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.sync_warp()
                                    with cute.arch.elect_one():
                                        _gather_mbarrier_arrive(
                                            storage.sfa_barriers.data_ptr()
                                            + csf_producer.index,
                                            self.cta_group_size,
                                        )
                                    cute.arch.mbarrier_wait(
                                        storage.gather_local_barriers.data_ptr()
                                        + gather_consumer.index,
                                        gather_consumer.phase,
                                    )
                                    cute.arch.fence_view_async_shared()
                                    with cute.arch.elect_one():
                                        _gather_mbarrier_arrive(
                                            storage.gather_barriers.data_ptr()
                                            + gather_consumer.index,
                                            self.cta_group_size,
                                        )
                                    csf_producer.advance()
                                    gather_consumer.advance()
                                tile, scheduled_expert, _, info_state = self.next_work(
                                    info_pipe, info_state, sInfo, tile + grid, total_tiles
                                )
                    else:
                        tile, _, _, info_state = self.next_work(
                            info_pipe, info_state, sInfo, block, total_tiles
                        )
                        while tile >= 0:
                            for _k_tile in cutlass.range(k_tiles):
                                cute.arch.mbarrier_wait(
                                    storage.gather_local_barriers.data_ptr()
                                    + gather_consumer.index,
                                    gather_consumer.phase,
                                )
                                cute.arch.fence_view_async_shared()
                                with cute.arch.elect_one():
                                    _gather_mbarrier_arrive(
                                        storage.gather_barriers.data_ptr()
                                        + gather_consumer.index,
                                        self.cta_group_size,
                                    )
                                gather_consumer.advance()
                            tile, _, _, info_state = self.next_work(
                                info_pipe, info_state, sInfo, tile + grid, total_tiles
                            )
            elif (warp == self.mma_warp) & (cta_rank == 0):
                tSFA = cute.make_tensor(
                    cute.recast_ptr(
                        tmem_ptr + self.acc_reserved_cols, dtype=self.sf_dtype
                    ),
                    blockscaled_utils.make_tmem_layout_sfa(
                        tiled_mma,
                        self.physical_tiler,
                        self.sf_vec_size,
                        cute.slice_(sfa_layout, (None, None, None, 0)),
                    ),
                )
                tSFB = cute.make_tensor(
                    cute.recast_ptr(
                        tmem_ptr
                        + self.acc_reserved_cols
                        + self.sf_cols * self.channel_tiles,
                        dtype=self.sf_dtype,
                    ),
                    blockscaled_utils.make_tmem_layout_sfb(
                        tiled_mma,
                        self.physical_tiler,
                        self.sf_vec_size,
                        cute.slice_(sfb_layout, (None, None, None, 0)),
                    ),
                )
                copy_a, source_a, target_a = self._s2t_partition(sSFA, tSFA)
                copy_b, source_b, target_b = self._s2t_partition(sSFB, tSFB)
                if cutlass.const_expr(self.channel_tiles == 2):
                    tSFA1 = cute.make_tensor(
                        cute.recast_ptr(
                            tmem_ptr + self.acc_reserved_cols + self.sf_cols,
                            dtype=self.sf_dtype,
                        ),
                        tSFA.layout,
                    )
                    copy_a1, source_a1, target_a1 = self._s2t_partition(sSFA, tSFA1)
                fragment_a = tiled_mma.make_fragment_A(sA)
                fragment_b = tiled_mma.make_fragment_B(sB)
                consumer = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_stages
                )
                producer = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.acc_stages
                )
                info_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_tile_info_stages
                )
                tile, _, scheduled_valid, info_state = self.next_work(
                    info_pipe, info_state, sInfo, block, total_tiles
                )
                while tile >= 0:
                    work_tile = (
                        tile // self.split_k
                        if cutlass.const_expr(self.split_k > 1)
                        else tile
                    )
                    k_slice = (
                        tile % self.split_k
                        if cutlass.const_expr(self.split_k > 1)
                        else cutlass.Int32(0)
                    )
                    route_idx = work_tile // total_m_tiles
                    route_start = route_idx * self.route_tile
                    valid = (
                        scheduled_valid
                        if cutlass.const_expr(self.use_clc_scheduler)
                        else cutlass.min(
                            self.route_tile, mn_limit[route_idx] - route_start
                        )
                    )
                    mma_accumulator = cute.make_tensor(
                        tmem_ptr
                        + cute.assume(
                            (producer.phase ^ 1) * self.acc_window_stride
                            if self.overlap_acc
                            else producer.index * self.acc_cols,
                            divby=32,
                        ),
                        acc_layout,
                    )
                    acc_pipe.producer_acquire(producer)
                    full_k_tiles = weights.shape[1] // self.tile_k
                    tail_k = weights.shape[1] % self.tile_k
                    k_start = (
                        k_slice * k_per_slice
                        if cutlass.const_expr(self.split_k > 1)
                        else cutlass.Int32(0)
                    )
                    k_end = (
                        cutlass.min(k_tiles, k_start + k_per_slice)
                        if cutlass.const_expr(self.split_k > 1)
                        else k_tiles
                    )
                    for section in cutlass.range_constexpr(1 + (tail_k != 0)):
                        sec_first = 0 if section == 0 else full_k_tiles
                        sec_last = full_k_tiles if section == 0 else k_tiles
                        first_stage = (
                            cutlass.max(cutlass.Int32(sec_first), k_start)
                            if cutlass.const_expr(self.split_k > 1)
                            else sec_first
                        )
                        last_stage = (
                            cutlass.min(cutlass.Int32(sec_last), k_end)
                            if cutlass.const_expr(self.split_k > 1)
                            else sec_last
                        )
                        stage_k = self.tile_k if section == 0 else tail_k
                        for k_tile in cutlass.range(
                            first_stage, last_stage, unroll_full=(section == 1)
                        ):
                            # Wait for inline-CSF sSFA decode and issue tcgen05.cp(sSFA -> tSFA)
                            # while weight TMA A / activation TMA B finish arriving.
                            _gather_mbarrier_wait(
                                storage.sfa_barriers.data_ptr() + consumer.index,
                                consumer.phase,
                                self.cta_group_size,
                            )
                            sf_stage = (None, None, None, None, consumer.index)
                            sf_stage_a = (
                                None,
                                None,
                                None,
                                None,
                                consumer.index * self.channel_tiles,
                            )
                            self._copy_sf(
                                copy_a, source_a[sf_stage_a], target_a, stage_k
                            )
                            if cutlass.const_expr(self.channel_tiles == 2):
                                sf_stage_a1 = (
                                    None,
                                    None,
                                    None,
                                    None,
                                    consumer.index * self.channel_tiles + 1,
                                )
                                self._copy_sf(
                                    copy_a1, source_a1[sf_stage_a1], target_a1, stage_k
                                )
                            operand_pipe.consumer_wait(consumer)
                            if cutlass.const_expr(self.gather_input):
                                _gather_mbarrier_wait(
                                    storage.gather_barriers.data_ptr() + consumer.index,
                                    consumer.phase,
                                    self.cta_group_size,
                                )
                            self._copy_sf(copy_b, source_b[sf_stage], target_b, stage_k)
                            for channel_tile in cutlass.range_constexpr(
                                self.channel_tiles
                            ):
                                tile_accumulator = mma_accumulator
                                tile_sfa = tSFA
                                if cutlass.const_expr(channel_tile > 0):
                                    tile_accumulator = cute.make_tensor(
                                        mma_accumulator.iterator
                                        + cute.assume(
                                            channel_tile * self.allocated_n, divby=32
                                        ),
                                        acc_layout,
                                    )
                                    tile_sfa = tSFA1
                                _blockscaled_dynamic_mma(
                                    tile_accumulator,
                                    fragment_a[
                                        (
                                            None,
                                            None,
                                            None,
                                            consumer.index * self.channel_tiles
                                            + channel_tile,
                                        )
                                    ],
                                    fragment_b[(None, None, None, consumer.index)],
                                    tile_sfa,
                                    tSFB,
                                    valid,
                                    k_tile,
                                    k_start,
                                    self.instruction,
                                    self.descriptor,
                                    tiled_mma,
                                    stage_k,
                                    self.native_mma_k,
                                )
                            operand_pipe.consumer_release(consumer)
                            consumer.advance()
                    acc_pipe.producer_commit(producer)
                    producer.advance()
                    tile, _, scheduled_valid, info_state = self.next_work(
                        info_pipe, info_state, sInfo, tile + grid, total_tiles
                    )
        elif warp < 8:
            if cutlass.const_expr(self.gather_input):
                cute.arch.setmaxregister_increase(248)
            norm = cutlass.Float32(1.0)
            if cutlass.const_expr(norm_const is not None):
                norm = norm_const[0]
            epilogue = copy(self.epilogue)
            if cutlass.const_expr(
                epilogue.activation_type == ActivationType.ClampedRelu2.value
            ):
                epilogue.clamped_relu2_limit = clamped_relu2_limit[0]
                epilogue.clamped_relu2_inv_limit = (
                    cutlass.Float32(1.0) / epilogue.clamped_relu2_limit
                )
            consumer = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.acc_stages
            )
            info_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_info_stages
            )
            tile, scheduled_expert, scheduled_valid, info_state = self.next_work(
                info_pipe, info_state, sInfo, block, total_tiles
            )
            while tile >= 0:
                work_tile = (
                    tile // self.split_k
                    if cutlass.const_expr(self.split_k > 1)
                    else tile
                )
                route_idx = work_tile // total_m_tiles
                channel_start = (
                    work_tile % total_m_tiles
                ) * self.mma_m * self.channel_tiles + cta_rank * 128
                route_start = route_idx * self.route_tile
                expert = (
                    scheduled_expert
                    if cutlass.const_expr(self.use_clc_scheduler)
                    else expert_idx[route_idx]
                )
                valid = (
                    scheduled_valid
                    if cutlass.const_expr(self.use_clc_scheduler)
                    else cutlass.min(self.route_tile, mn_limit[route_idx] - route_start)
                )
                acc_pipe.consumer_wait(consumer)
                if cutlass.const_expr(self.overlap_activation_accumulators):
                    epi_accumulator = cute.make_tensor(
                        tmem_ptr
                        + cute.assume(
                            consumer.phase * self.acc_window_stride, divby=32
                        ),
                        acc_layout,
                    )
                    Sm100BlockScaledMoeEpilogue.run_overlapping_fc1(
                        epilogue,
                        epi_accumulator,
                        output,
                        output_sf,
                        alpha[expert],
                        norm,
                        per_token_scale,
                        token_mapping,
                        channel_start,
                        route_start,
                        valid,
                        tidx - 128,
                        storage.epilogue_scratch.data_ptr(),
                        acc_pipe,
                        consumer,
                        self.mma_m,
                        self.channel_tiles,
                    )
                else:
                    for channel_tile in cutlass.range_constexpr(self.channel_tiles):
                        epi_accumulator = cute.make_tensor(
                            tmem_ptr
                            + cute.assume(
                                (
                                    consumer.phase * self.acc_window_stride
                                    if self.overlap_acc
                                    else consumer.index * self.acc_cols
                                )
                                + channel_tile * self.allocated_n,
                                divby=32,
                            ),
                            acc_layout,
                        )
                        Sm100BlockScaledMoeEpilogue.run(
                            epilogue,
                            epi_accumulator,
                            output,
                            output_sf,
                            alpha[expert],
                            norm,
                            per_token_scale,
                            token_mapping,
                            token_final_scales,
                            channel_start + channel_tile * self.mma_m,
                            route_start,
                            valid,
                            tidx - 128,
                            storage.epilogue_scratch.data_ptr(),
                            acc_pipe,
                            consumer,
                            tma_output,
                        )
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(not self.overlap_acc):
                    acc_pipe.consumer_release(consumer)
                consumer.advance()
                tile, scheduled_expert, scheduled_valid, info_state = self.next_work(
                    info_pipe, info_state, sInfo, tile + grid, total_tiles
                )
        else:
            if cutlass.const_expr(self.gather_input):
                cute.arch.setmaxregister_decrease(128)
                gather_warp = warp - 8
                gather_thread = tidx - 256
                producer = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_stages
                )
                info_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_tile_info_stages
                )
                tile, _, scheduled_valid, info_state = self.next_work(
                    info_pipe, info_state, sInfo, block, total_tiles
                )
                while tile >= 0:
                    route_idx = tile // total_m_tiles
                    route_start = route_idx * self.route_tile
                    valid = (
                        scheduled_valid
                        if cutlass.const_expr(self.use_clc_scheduler)
                        else cutlass.min(
                            self.route_tile, mn_limit[route_idx] - route_start
                        )
                    )
                    groups_per_warp = cute.ceil_div(self.b_copy_rows, 16)
                    groups_per_load = min(8, 1 << (groups_per_warp - 1).bit_length())
                    row_ids = cute.make_rmem_tensor(
                        (4 * groups_per_warp,), cutlass.Int32
                    )
                    for batch in cutlass.range_constexpr(
                        cute.ceil_div(groups_per_warp, groups_per_load)
                    ):
                        group = batch * groups_per_load + (
                            (gather_thread >> 2) & (groups_per_load - 1)
                        )
                        row_base = (
                            (gather_warp + group * 4) % (self.b_copy_rows // 4)
                        ) * 4
                        source_row = (
                            row_base
                            + cta_rank * (((valid + 15) & -16) // self.cta_group_size)
                            + (gather_thread & 3)
                        )
                        row_id = cutlass.Int32(tma_activations.shape[0])
                        if source_row < valid:
                            row_id = cutlass.Int32(
                                cutlass.Uint32(token_mapping[route_start + source_row])
                                // self.top_k
                            )
                        for i in cutlass.range_constexpr(
                            min(
                                groups_per_load,
                                groups_per_warp - batch * groups_per_load,
                            )
                        ):
                            for j in cutlass.range_constexpr(4):
                                row_ids[4 * (batch * groups_per_load + i) + j] = (
                                    cute.arch.shuffle_sync(row_id, 4 * i + j)
                                )
                    sf_row = (
                        8 * gather_warp
                        + 32 * ((gather_thread & 31) >> 3)
                        + (gather_thread & 7)
                    )
                    sf_offsets = cute.make_rmem_tensor(
                        (self.sfb_row_blocks,), cutlass.Int64
                    )
                    for row_block in cutlass.range_constexpr(self.sfb_row_blocks):
                        row = sf_row + row_block * 128
                        source_row = cutlass.Int32(0)
                        if row < valid:
                            source_row = cutlass.Int32(
                                cutlass.Uint32(token_mapping[route_start + row])
                                // self.top_k
                            )
                        sf_offsets[row_block] = cutlass.Int64(source_row) * (
                            weights.shape[1] // self.sf_vec_size
                        )
                    shared_sf_offset = (sf_row & 31) * 16 + (sf_row >> 5) * 4
                    mma_n_alignment = 8 * self.cta_group_size
                    mma_n = (valid + mma_n_alignment - 1) & -mma_n_alignment
                    for k_tile in cutlass.range(k_tiles):
                        operand_pipe.sync_object_empty.wait(
                            producer.index, producer.phase
                        )
                        if gather_thread == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                storage.gather_local_barriers.data_ptr()
                                + producer.index,
                                self.b_copy_rows
                                * self.tile_k
                                * self.activation_dtype.width
                                // 8,
                            )
                        for row_block in cutlass.range_constexpr(self.sfb_row_blocks):
                            row = sf_row + row_block * 128
                            for sf_block in cutlass.range_constexpr(
                                self.tile_k // self.sf_block_k
                            ):
                                channel = (
                                    k_tile * self.tile_k + sf_block * self.sf_block_k
                                )
                                source = gather_activations_sf.iterator + cute.assume(
                                    sf_offsets[row_block] + channel // self.sf_vec_size,
                                    divby=4,
                                )
                                destination = sSFB.iterator + cute.assume(
                                    producer.index * self.sfb_stage_bytes
                                    + row_block * self.sf_stage_bytes
                                    + sf_block * 512
                                    + shared_sf_offset,
                                    divby=4,
                                )
                                _copy_gather_sf(
                                    destination,
                                    source,
                                    row < mma_n,
                                    (row < valid) & (channel < weights.shape[1]),
                                )
                        if sf_row < self.route_tile:
                            cute.arch.cp_async_mbarrier_arrive_noinc(
                                storage.gather_local_barriers.data_ptr()
                                + producer.index
                            )
                        row_groups = self.b_copy_rows // 4
                        tasks = row_groups * (self.k_steps // 4)
                        for task_group in cutlass.range_constexpr(
                            cute.ceil_div(tasks, 4)
                        ):
                            task = gather_warp + task_group * 4
                            row_base = (task % row_groups) * 4
                            k_chunk = task // row_groups
                            if task < tasks:
                                offset = cute.assume(
                                    producer.index * self.b_rows * self.tile_k
                                    + k_chunk * self.b_rows * self.gather_k
                                    + row_base * self.gather_k,
                                    divby=4 * self.gather_k,
                                )
                                first = (task_group % cute.ceil_div(row_groups, 4)) * 4
                                with cute.arch.elect_one():
                                    _blockscaled_tma_gather4(
                                        tma_atom_b,
                                        sB.iterator + offset,
                                        storage.gather_local_barriers.data_ptr()
                                        + producer.index,
                                        k_tile * self.tile_k + k_chunk * self.gather_k,
                                        row_ids[first],
                                        row_ids[first + 1],
                                        row_ids[first + 2],
                                        row_ids[first + 3],
                                        1,
                                        self.activation_cache_policy,
                                    )
                        producer.advance()
                    tile, _, scheduled_valid, info_state = self.next_work(
                        info_pipe, info_state, sInfo, tile + grid, total_tiles
                    )
        if cutlass.const_expr(self.enable_pdl and self.prefetch_weights_before_wait):
            if (warp == self.mma_warp) | (warp == self.schedule_warp):
                cute.arch.griddepcontrol_wait()
        pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.threads_per_cta
        ).arrive_and_wait()
        if warp == 0:
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr, num_columns=self.tmem_cols)


# ---------------------------------------------------------------------------
# Host launchers & zero-allocation CUDA-graph wrapper
# ---------------------------------------------------------------------------


def _blockscaled_ptr(tensor: Optional[torch.Tensor], dtype, alignment: int = 16):
    if tensor is None:
        return None
    return make_ptr(
        dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=alignment
    )


def _run_inline_csf_blockscaled_gemm(
    weight: torch.Tensor,
    weight_csf: Sm103Mxfp4CsfPlane,
    dummy_exc_u16: torch.Tensor,
    activation: torch.Tensor,
    activation_sf: torch.Tensor,
    output: torch.Tensor,
    output_sf: Optional[torch.Tensor],
    alpha: torch.Tensor,
    norm_const: Optional[torch.Tensor],
    token_mapping: torch.Tensor,
    expert_idx: torch.Tensor,
    mn_limit: torch.Tensor,
    num_tiles: torch.Tensor,
    token_final_scales: Optional[torch.Tensor],
    per_token_scale: Optional[torch.Tensor],
    num_tokens: int,
    top_k: int,
    mma_tiler_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    activation_type: Optional[int],
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_limit: float,
    situ_beta: Optional[float],
    situ_linear_beta: Optional[float],
    clamped_relu2_limit: Optional[torch.Tensor],
    use_fused_finalize: bool,
    enable_pdl: bool,
    activation_dtype,
    weight_dtype,
    sf_dtype,
    sf_vec_size: int,
    gather_input: bool,
    scatter_output: bool,
    per_token_scale_is_routed: bool,
    k_steps: Optional[int],
    overlap_activation_accumulators: Optional[bool],
    pdl_signal_at: str,
    use_clc_scheduler: bool,
    split_k: int = 1,
    sm_count: Optional[int] = None,
    publish_routing_before_signal: bool = False,
    activation_cache_policy: str = "normal",
) -> None:
    cache_policies = {
        "normal": 0,
        "evict_first": 0x12F0000000000000,
        "evict_last": 0x14F0000000000000,
    }
    if activation_cache_policy not in cache_policies:
        raise ValueError(
            f"Unsupported block-scaled cache policy: {activation_cache_policy!r}"
        )
    activation_cache_hint = cache_policies[activation_cache_policy]
    if output.dtype == torch.uint8:
        output_dtype = cutlass.Float4E2M1FN
    else:
        output_dtype = torch_to_cutlass_dtype(output.dtype)
    if token_final_scales is None:
        scale_dtype = cutlass.Float32
    else:
        scale_dtype = torch_to_cutlass_dtype(token_final_scales.dtype)
    channels = weight.shape[1]
    reduction = weight.shape[2] * (2 if weight_dtype is cutlass.Float4E2M1FN else 1)
    experts = weight.shape[0]
    routes = token_mapping.numel()
    if (
        weight_csf.num_experts != experts
        or weight_csf.rows != channels
        or weight_csf.scale_cols != reduction // 32
    ):
        raise ValueError(
            f"CSF plane {(weight_csf.num_experts, weight_csf.rows, weight_csf.scale_cols)} "
            f"does not match weight {(experts, channels, reduction)}"
        )
    if not Sm103InlineCsfGroupedGemmKernel.can_implement(
        m=channels,
        n=routes,
        k=reduction,
        output_dtype=output_dtype,
        activation_dtype=activation_dtype,
        weight_dtype=weight_dtype,
        sf_dtype=sf_dtype,
        sf_vec_size=sf_vec_size,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        k_steps=k_steps,
    ):
        raise ValueError(
            "Unsupported inline-CSF block-scaled GEMM shape, output dtype, or K steps"
        )
    mma_m, route_tile = mma_tiler_mn
    has_far_exceptions = weight_csf.exc_far.numel() > 0
    exc_u16_tensor = (
        weight_csf.exc_u16 if weight_csf.exc_u16.numel() > 0 else dummy_exc_u16
    )

    tile_k_resolved = (
        (256 if k_steps == 8 else 128)
        if k_steps is not None
        else 256
    )
    effective_split_k = split_k
    if effective_split_k > 1:
        if (reduction + tile_k_resolved - 1) // tile_k_resolved < effective_split_k:
            effective_split_k = 1

    stream = current_cuda_stream()
    pointers = (
        _blockscaled_ptr(weight, weight_dtype, 32),
        _blockscaled_ptr(weight_csf.bases, cutlass.Uint8, 16),
        _blockscaled_ptr(weight_csf.codes, cutlass.Uint8, 16),
        _blockscaled_ptr(weight_csf.tile_exc_offsets, cutlass.Int32, 4),
        _blockscaled_ptr(exc_u16_tensor, cutlass.Uint16, 2),
        _blockscaled_ptr(weight_csf.tile_far_offsets, cutlass.Int32, 4)
        if has_far_exceptions
        else None,
        _blockscaled_ptr(weight_csf.exc_far, cutlass.Uint32, 4)
        if has_far_exceptions
        else None,
        _blockscaled_ptr(activation, activation_dtype, 32),
        _blockscaled_ptr(activation_sf, sf_dtype, 4 if gather_input else 16),
        _blockscaled_ptr(output, output_dtype, 32),
        _blockscaled_ptr(
            output_sf,
            cutlass.Uint8
            if output_dtype is cutlass.Float8E4M3FN
            and sf_dtype is cutlass.Float8E8M0FNU
            and sf_vec_size == 32
            else sf_dtype,
        ),
        _blockscaled_ptr(alpha, cutlass.Float32),
        _blockscaled_ptr(norm_const, cutlass.Float32),
        _blockscaled_ptr(token_mapping, cutlass.Int32),
        _blockscaled_ptr(expert_idx, cutlass.Int32),
        _blockscaled_ptr(mn_limit, cutlass.Int32),
        _blockscaled_ptr(num_tiles, cutlass.Int32),
        _blockscaled_ptr(token_final_scales, scale_dtype),
        _blockscaled_ptr(per_token_scale, cutlass.Float32),
        _blockscaled_ptr(clamped_relu2_limit, cutlass.Float32, 4),
    )
    device_sms = get_num_sm(activation.device)
    num_sms = device_sms if sm_count is None else sm_count
    work_clusters = (
        ((channels + mma_m - 1) // mma_m) * (routes // route_tile) * effective_split_k
    )
    use_clc_scheduler = (
        use_clc_scheduler
        and gather_input
        and effective_split_k == 1
        and num_sms >= device_sms
        and work_clusters > num_sms // cluster_shape_mn[0]
        and routes // route_tile <= _CUDA_GRID_Y_MAX
    )
    key = (
        activation.device.index,
        mma_tiler_mn,
        cluster_shape_mn,
        output_dtype,
        activation_dtype,
        weight_dtype,
        sf_dtype,
        sf_vec_size,
        output_sf is not None,
        norm_const is not None,
        scale_dtype,
        channels,
        reduction,
        experts,
        num_sms,
        top_k,
        gather_input,
        scatter_output,
        per_token_scale_is_routed,
        k_steps,
        overlap_activation_accumulators,
        pdl_signal_at,
        use_clc_scheduler,
        publish_routing_before_signal,
        activation_cache_hint,
        activation_type,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        situ_beta,
        situ_linear_beta,
        per_token_scale is not None,
        use_fused_finalize,
        enable_pdl,
        has_far_exceptions,
        effective_split_k,
    )
    compiled = _inline_csf_kernel_cache.get(key)
    if compiled is None:
        tile_k, native_mma_k = (
            (256, 64)
            if activation_dtype is cutlass.Float4E2M1FN
            and weight_dtype is cutlass.Float4E2M1FN
            else (128, 32)
        )
        kernel = Sm103InlineCsfGroupedGemmKernel(
            mma_tiler_mnk=(mma_m, route_tile, tile_k),
            activation_type=activation_type,
            activation_dtype=activation_dtype,
            weight_dtype=weight_dtype,
            sf_dtype=sf_dtype,
            sf_vec_size=sf_vec_size,
            native_mma_k=native_mma_k,
            gather_input=gather_input,
            scatter_output=scatter_output,
            per_token_scale_is_routed=per_token_scale_is_routed,
            k_steps=k_steps,
            num_stages=None,
            overlap_activation_accumulators=overlap_activation_accumulators,
            pdl_signal_at=pdl_signal_at,
            use_clc_scheduler=use_clc_scheduler,
            num_tile_info_stages=2 if use_clc_scheduler else 1,
            prefetch_weights_before_wait=enable_pdl and not gather_input,
            publish_routing_before_signal=publish_routing_before_signal,
            activation_cache_policy=activation_cache_hint,
            generate_sfc=output_sf is not None,
            output_dtype=output_dtype,
            final_scale_dtype=scale_dtype,
            top_k=top_k,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_per_token_scale=per_token_scale is not None,
            use_fused_finalize=use_fused_finalize,
            enable_pdl=enable_pdl,
            max_active_clusters=num_sms,
            has_far_exceptions=has_far_exceptions,
            split_k=effective_split_k,
        )
        args = (*pointers, channels, routes, reduction, experts, num_tokens)
        compiled = cute.compile(kernel.wrapper, *args, stream=stream)
        _inline_csf_kernel_cache[key] = compiled
    compiled(*pointers, routes, num_tokens, stream=stream)


class InlineCsfMoeScratch:
    """Reusable zero-allocation scratch arena shared across ``Sm103InlineCsfMxfp4Experts`` layers and graphs.

    Separates mutable per-launch routing and FC1/FC2 scratch tensors (safe to include in
    ``export_zero_ranges``) from constant persistent operands (``alpha``, ``clamped_relu2_limit``)
    and shared async-memset synchronization handles.
    """

    @staticmethod
    def _layout_specs(
        *,
        num_experts: int,
        num_local_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        max_num_tokens: int,
        use_fused_finalize: bool = True,
        allocate_output: bool = True,
    ) -> tuple[int, int, list[tuple[str, tuple[int, ...], torch.dtype]]]:
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            get_max_num_permuted_tokens,
            get_max_num_tiles,
        )

        tile_candidates = (8, 16, 32, 64, 128)
        max_num_tiles = max(
            get_max_num_tiles(max_num_tokens, top_k, num_local_experts, ts)
            for ts in tile_candidates
        )
        max_num_permuted = max(
            get_max_num_permuted_tokens(max_num_tokens, top_k, num_local_experts, ts)
            for ts in tile_candidates
        )
        scale_rest_n = intermediate_size // 128
        max_scale_rest_m = max(
            ((get_max_num_permuted_tokens(max_num_tokens, top_k, num_local_experts, ts) + ts - 1) // ts)
            * ((ts + 127) // 128)
            for ts in tile_candidates
        )
        specs: list[tuple[str, tuple[int, ...], torch.dtype]] = [
            ("tile_idx_to_expert_idx", (max_num_tiles,), torch.int32),
            ("tile_idx_to_mn_limit", (max_num_tiles,), torch.int32),
            ("expanded_idx_to_permuted_idx", (max_num_tokens, top_k), torch.int32),
            ("permuted_idx_to_expanded_idx", (max_num_permuted,), torch.int32),
            ("total_num_padded_tokens", (1,), torch.int32),
            ("num_non_exiting_tiles", (1,), torch.int32),
            ("expert_counts", (2 * num_experts,), torch.int32),
            ("gemm1_out", (max_num_permuted, intermediate_size), torch.float8_e4m3fn),
            ("gemm1_out_scale_flat", (max_scale_rest_m * scale_rest_n * 512,), torch.uint8),
            ("lowm_fc2_acc", (min(max_num_tokens, 8), hidden_size), torch.float32),
        ]
        if not use_fused_finalize:
            specs.append(("gemm2_unfused", (max_num_permuted, hidden_size), torch.bfloat16))
        if allocate_output:
            specs.append(("moe_output", (max_num_tokens, hidden_size), torch.bfloat16))
        return max_num_tiles, max_num_permuted, specs

    @classmethod
    def required_bytes(
        cls,
        *,
        num_experts: int,
        num_local_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        max_num_tokens: int,
        use_fused_finalize: bool = True,
        allocate_output: bool = True,
        alignment: int = 256,
    ) -> int:
        """Return total aligned bytes required when carving mutable scratch from a shared arena."""
        _, _, specs = cls._layout_specs(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            max_num_tokens=max_num_tokens,
            use_fused_finalize=use_fused_finalize,
            allocate_output=allocate_output,
        )
        offset = 0
        for _, shape, dtype in specs:
            offset = (offset + alignment - 1) & ~(alignment - 1)
            numel = 1
            for d in shape:
                numel *= d
            offset += numel * torch.empty((), dtype=dtype).element_size()
        return (offset + alignment - 1) & ~(alignment - 1)

    def __init__(
        self,
        *,
        num_experts: int,
        num_local_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        max_num_tokens: int,
        clamp_scale: float,
        device: torch.device,
        use_fused_finalize: bool = True,
        backing: torch.Tensor | None = None,
        allocate_output: bool = True,
    ) -> None:
        from ignition.preparation.persistent import persistent_copy

        self.device = device
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_num_tokens = max_num_tokens
        self.clamp_scale = float(clamp_scale)
        self.use_fused_finalize = use_fused_finalize

        self.max_num_tiles, self.max_num_permuted, specs = self._layout_specs(
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            max_num_tokens=max_num_tokens,
            use_fused_finalize=use_fused_finalize,
            allocate_output=allocate_output,
        )

        # Constant read-only tensors (must NOT be placed in export_zero_ranges).
        self.alpha = persistent_copy(
            torch.ones(num_local_experts, dtype=torch.float32, device=device)
        )
        self.clamped_relu2_limit = persistent_copy(
            torch.tensor([clamp_scale], dtype=torch.float32, device=device)
        )
        self.dummy_exc_u16 = persistent_copy(
            torch.zeros(1, dtype=torch.uint16, device=device)
        )

        # Mutable scratch tensors (safe for export_zero_ranges).
        self.gemm2_unfused: torch.Tensor | None = None
        self.moe_output: torch.Tensor | None = None
        if backing is not None:
            if backing.dtype != torch.uint8 or backing.ndim != 1 or not backing.is_contiguous():
                raise ValueError("InlineCsfMoeScratch backing must be a contiguous 1-D uint8 tensor")
            offset = 0
            for name, shape, dtype in specs:
                offset = (offset + 255) & ~255
                numel = 1
                for d in shape:
                    numel *= d
                nbytes = numel * torch.empty((), dtype=dtype).element_size()
                if offset + nbytes > backing.numel():
                    raise ValueError(
                        f"InlineCsfMoeScratch backing too small: need {offset + nbytes}, got {backing.numel()}"
                    )
                setattr(self, name, backing[offset : offset + nbytes].view(dtype).view(shape))
                offset += nbytes
        else:
            for name, shape, dtype in specs:
                setattr(self, name, torch.empty(shape, dtype=dtype, device=device))

        self.aux_stream = torch.cuda.Stream(device=device)
        self.main_event = torch.cuda.Event()
        self.memset_event = torch.cuda.Event()

    def zeroable_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return only mutable scratch tensors safe for ``export_zero_ranges``."""
        tensors = [
            self.tile_idx_to_expert_idx,
            self.tile_idx_to_mn_limit,
            self.expanded_idx_to_permuted_idx,
            self.permuted_idx_to_expanded_idx,
            self.total_num_padded_tokens,
            self.num_non_exiting_tiles,
            self.expert_counts,
            self.gemm1_out,
            self.gemm1_out_scale_flat,
            self.lowm_fc2_acc,
        ]
        if self.moe_output is not None:
            tensors.append(self.moe_output)
        if self.gemm2_unfused is not None:
            tensors.append(self.gemm2_unfused)
        return tuple(tensors)


class Sm103InlineCsfMxfp4Experts:
    """Prepared SM103 MXFP4 x MXFP8 routed experts with inline 1-bit CSF scale decoding.

    Replaces uncompressed expert scale buffers and separate scale-expansion
    launches with inline CSF decompression straight into ``sSFA`` shared
    memory for both FC1 (ClampedReLU2 + MXFP8 quantization) and FC2 (fused
    atomic or deterministic finalize). All routing and intermediate buffers are
    pre-allocated in ``__init__`` so CUDA graph capture and replay perform zero
    GPU allocations.
    """

    def __init__(
        self,
        w1_weight: torch.Tensor,
        w1_csf: Sm103Mxfp4CsfPlane,
        w2_weight: torch.Tensor,
        w2_csf: Sm103Mxfp4CsfPlane,
        *,
        num_experts: int,
        top_k: int,
        max_num_tokens: int,
        clamp_scale: float = 16.0,
        local_expert_offset: int = 0,
        tile_size: int | None = None,
        default_tactic: tuple | None = None,
        use_fused_finalize: bool = True,
        enable_pdl: bool = True,
        fc2_split_k: int = 1,
        use_async_memset: bool = True,
        scratch: InlineCsfMoeScratch | None = None,
        post_norm_weight: torch.Tensor | None = None,
        post_norm_eps: float = 1e-5,
        low_m_threshold: int | None = None,
    ) -> None:
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            get_max_num_permuted_tokens,
            get_max_num_tiles,
        )

        if w1_weight.ndim != 3 or w2_weight.ndim != 3:
            raise ValueError("Expected 3D packed MXFP4 weights [E_local, N, K // 2]")
        if w1_weight.dtype != torch.uint8 or w2_weight.dtype != torch.uint8:
            raise ValueError("Expected uint8 packed MXFP4 expert weights")
        if w1_weight.device.type != "cuda" or w2_weight.device != w1_weight.device:
            raise ValueError("Expert weights must reside on the same CUDA device")
        arch = get_compute_capability(w1_weight.device)
        if arch not in ((10, 0), (10, 3)):
            raise ValueError(
                f"Inline CSF swap-AB MoE requires SM100 or SM103, got SM{arch[0]}{arch[1]}"
            )
        num_local_experts, intermediate_size, half_hidden = w1_weight.shape
        hidden_size = half_hidden * 2
        if w2_weight.shape != (num_local_experts, hidden_size, intermediate_size // 2):
            raise ValueError(
                f"w2_weight shape {tuple(w2_weight.shape)} does not match "
                f"({num_local_experts}, {hidden_size}, {intermediate_size // 2})"
            )
        if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
            raise ValueError(
                f"SM103 inline-CSF MXFP4 MoE requires hidden ({hidden_size}) and "
                f"intermediate ({intermediate_size}) divisible by 128"
            )
        if (
            w1_csf.num_experts != num_local_experts
            or w1_csf.rows != intermediate_size
            or w1_csf.scale_cols != hidden_size // 32
        ):
            raise ValueError("w1_csf geometry does not match w1_weight")
        if (
            w2_csf.num_experts != num_local_experts
            or w2_csf.rows != hidden_size
            or w2_csf.scale_cols != intermediate_size // 32
        ):
            raise ValueError("w2_csf geometry does not match w2_weight")
        if clamp_scale <= 0.0:
            raise ValueError(f"clamp_scale must be positive, got {clamp_scale}")
        if max_num_tokens <= 0:
            raise ValueError(f"max_num_tokens must be positive, got {max_num_tokens}")
        if fc2_split_k not in (1, 2):
            raise ValueError(f"fc2_split_k must be 1 or 2, got {fc2_split_k}")
        if fc2_split_k > 1 and not use_fused_finalize:
            raise ValueError("fc2_split_k > 1 requires use_fused_finalize=True")
        if post_norm_weight is not None:
            if (
                post_norm_weight.ndim != 1
                or post_norm_weight.shape != (hidden_size,)
                or post_norm_weight.dtype not in (torch.bfloat16, torch.float32)
                or not post_norm_weight.is_contiguous()
                or post_norm_weight.device != w1_weight.device
            ):
                raise ValueError(
                    f"post_norm_weight must be contiguous bfloat16/float32 [{hidden_size}] on {w1_weight.device}"
                )
        if low_m_threshold is not None and (low_m_threshold < 0 or low_m_threshold > 8):
            raise ValueError(f"low_m_threshold must be in [0, 8], got {low_m_threshold}")

        resolved_tile, resolved_tactic = default_sm103_mxfp4_tactic(
            hidden_size, intermediate_size, max_num_tokens
        )
        if default_tactic is not None:
            resolved_tactic = canonicalize_swap_ab_tactic(default_tactic)
            resolved_tile = resolved_tactic[0]
            if tile_size is not None and tile_size != resolved_tile:
                raise ValueError(
                    f"tile_size={tile_size} conflicts with default_tactic tile_size={resolved_tile}"
                )
        elif tile_size is not None:
            resolved_tile = tile_size
            resolved_tactic = (
                resolved_tile,
                ((128, resolved_tile), (1, 1), False),
                ((128, resolved_tile), (1, 1), False),
                (8, 4),
                True,
            )

        device = w1_weight.device
        self.device = device
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_num_tokens = max_num_tokens
        self.tile_size = resolved_tile
        self.default_tactic = resolved_tactic
        self.use_fused_finalize = use_fused_finalize
        self.enable_pdl = enable_pdl
        self.fc2_split_k = fc2_split_k
        self.use_async_memset = use_async_memset
        self.clamp_scale = float(clamp_scale)
        self.post_norm_weight = post_norm_weight
        self.post_norm_eps = float(post_norm_eps)
        if low_m_threshold is None:
            # SM103 tcgen05 inline-CSF grouped GEMM (tile_size=16) outperforms
            # the scalar FP32-accumulating direct low-M kernel at all M >= 1 on
            # GB300 for both Nano and Flash shapes; keep low-M opt-in via
            # explicit low_m_threshold.
            self.low_m_threshold = 0
        else:
            self.low_m_threshold = int(low_m_threshold)
            if not (0 <= self.low_m_threshold <= 8):
                raise ValueError(
                    f"low_m_threshold must be in [0, 8], got {self.low_m_threshold}"
                )
        if self.low_m_threshold > 0 or self.post_norm_weight is not None:
            # Compile/load the CUDA extension outside CUDA graph capture.
            load_lowm_csf_ext()

        self.w1_weight = w1_weight.contiguous()
        self.w2_weight = w2_weight.contiguous()
        self.w1_csf = w1_csf
        self.w2_csf = w2_csf

        # Pre-allocate or bind shared routing, intermediate, and output workspace buffers
        # once at preparation time for zero-allocation CUDA graph capture/replay.
        max_num_tiles = get_max_num_tiles(
            max_num_tokens, top_k, num_local_experts, resolved_tile
        )
        max_num_permuted = get_max_num_permuted_tokens(
            max_num_tokens, top_k, num_local_experts, resolved_tile
        )
        self._scale_rest_n = intermediate_size // 128
        max_scale_rest_m = ((max_num_permuted + resolved_tile - 1) // resolved_tile) * (
            (resolved_tile + 127) // 128
        )
        req_scale_bytes = max_scale_rest_m * self._scale_rest_n * 512

        if scratch is not None:
            if (
                scratch.device != device
                or scratch.hidden_size != hidden_size
                or scratch.intermediate_size != intermediate_size
                or scratch.num_experts != num_experts
                or scratch.num_local_experts != num_local_experts
                or scratch.top_k != top_k
                or scratch.max_num_tokens < max_num_tokens
                or scratch.max_num_tiles < max_num_tiles
                or scratch.max_num_permuted < max_num_permuted
                or scratch.gemm1_out_scale_flat.numel() < req_scale_bytes
                or scratch.clamp_scale != float(clamp_scale)
            ):
                raise ValueError("shared InlineCsfMoeScratch geometry does not cover this layer")
            if not use_fused_finalize and scratch.gemm2_unfused is None:
                raise ValueError("unfused finalize requires scratch allocated with use_fused_finalize=False")
            self.alpha = scratch.alpha
            self.clamped_relu2_limit = scratch.clamped_relu2_limit
            self._dummy_exc_u16 = scratch.dummy_exc_u16
            self._tile_idx_to_expert_idx = scratch.tile_idx_to_expert_idx[:max_num_tiles]
            self._tile_idx_to_mn_limit = scratch.tile_idx_to_mn_limit[:max_num_tiles]
            self._expanded_idx_to_permuted_idx = scratch.expanded_idx_to_permuted_idx[:max_num_tokens]
            self._permuted_idx_to_expanded_idx = scratch.permuted_idx_to_expanded_idx[:max_num_permuted]
            self._total_num_padded_tokens = scratch.total_num_padded_tokens
            self._num_non_exiting_tiles = scratch.num_non_exiting_tiles
            self._expert_counts = scratch.expert_counts
            self._gemm1_out = scratch.gemm1_out[:max_num_permuted]
            self._gemm1_out_scale_flat = scratch.gemm1_out_scale_flat[:req_scale_bytes]
            self._lowm_fc2_acc = scratch.lowm_fc2_acc[: min(max_num_tokens, 8)]
            self._gemm2_unfused = (
                None if use_fused_finalize else scratch.gemm2_unfused[:max_num_permuted]
            )
            self._moe_output = (
                None if scratch.moe_output is None else scratch.moe_output[:max_num_tokens]
            )
            self._aux_stream = scratch.aux_stream if (use_fused_finalize and use_async_memset) else None
            self._main_event = scratch.main_event if (use_fused_finalize and use_async_memset) else None
            self._memset_event = scratch.memset_event if (use_fused_finalize and use_async_memset) else None
        else:
            from ignition.preparation.persistent import persistent_copy

            self.alpha = persistent_copy(
                torch.ones(num_local_experts, dtype=torch.float32, device=device)
            )
            self.clamped_relu2_limit = persistent_copy(
                torch.tensor([clamp_scale], dtype=torch.float32, device=device)
            )
            self._dummy_exc_u16 = persistent_copy(
                torch.zeros(1, dtype=torch.uint16, device=device)
            )
            self._tile_idx_to_expert_idx = torch.empty(
                (max_num_tiles,), dtype=torch.int32, device=device
            )
            self._tile_idx_to_mn_limit = torch.empty(
                (max_num_tiles,), dtype=torch.int32, device=device
            )
            self._expanded_idx_to_permuted_idx = torch.empty(
                (max_num_tokens, top_k), dtype=torch.int32, device=device
            )
            self._permuted_idx_to_expanded_idx = torch.empty(
                (max_num_permuted,), dtype=torch.int32, device=device
            )
            self._total_num_padded_tokens = torch.empty(
                (1,), dtype=torch.int32, device=device
            )
            self._num_non_exiting_tiles = torch.empty(
                (1,), dtype=torch.int32, device=device
            )
            self._expert_counts = torch.empty(
                (2 * num_experts,), dtype=torch.int32, device=device
            )

            self._gemm1_out = torch.empty(
                (max_num_permuted, intermediate_size),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            self._gemm1_out_scale_flat = torch.empty(
                (req_scale_bytes,),
                dtype=torch.uint8,
                device=device,
            )
            self._lowm_fc2_acc = torch.empty(
                (min(max_num_tokens, 8), hidden_size),
                dtype=torch.float32,
                device=device,
            )
            self._gemm2_unfused = (
                None
                if use_fused_finalize
                else torch.empty(
                    (max_num_permuted, hidden_size), dtype=torch.bfloat16, device=device
                )
            )
            self._moe_output = torch.empty(
                (max_num_tokens, hidden_size), dtype=torch.bfloat16, device=device
            )

            self._aux_stream: Optional[torch.cuda.Stream] = None
            self._main_event: Optional[torch.cuda.Event] = None
            self._memset_event: Optional[torch.cuda.Event] = None
            if use_fused_finalize and use_async_memset:
                self._aux_stream = torch.cuda.Stream(device=device)
                self._main_event = torch.cuda.Event()
                self._memset_event = torch.cuda.Event()

    def _run_moe_sort(
        self,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        num_tokens: int,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            _get_cuda_stream_ptr,
            _get_moe_utils_module,
            get_max_num_permuted_tokens,
            get_max_num_tiles,
        )

        cur_max_tiles = get_max_num_tiles(
            num_tokens, self.top_k, self.num_local_experts, self.tile_size
        )
        cur_max_permuted = get_max_num_permuted_tokens(
            num_tokens, self.top_k, self.num_local_experts, self.tile_size
        )
        tile_idx_to_expert_idx = self._tile_idx_to_expert_idx[:cur_max_tiles]
        tile_idx_to_mn_limit = self._tile_idx_to_mn_limit[:cur_max_tiles]
        expanded_idx_to_permuted_idx = self._expanded_idx_to_permuted_idx[:num_tokens]
        permuted_idx_to_expanded_idx = self._permuted_idx_to_expanded_idx[
            :cur_max_permuted
        ]
        total_num_padded_tokens = self._total_num_padded_tokens
        num_non_exiting_tiles = self._num_non_exiting_tiles

        # Call flashinfer_moe_sort directly with pre-allocated expert_counts so
        # even num_tokens > 1024 performs zero GPU allocations during replay.
        expert_counts_ptr = (
            self._expert_counts.data_ptr() if num_tokens > 1024 else 0
        )
        module = _get_moe_utils_module()
        module["flashinfer_moe_sort"](
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            num_tokens,
            self.num_experts,
            self.top_k,
            self.local_expert_offset,
            self.num_local_experts,
            self.tile_size,
            self.enable_pdl,
            tile_idx_to_expert_idx.data_ptr(),
            tile_idx_to_mn_limit.data_ptr(),
            expanded_idx_to_permuted_idx.data_ptr(),
            permuted_idx_to_expanded_idx.data_ptr(),
            total_num_padded_tokens.data_ptr(),
            num_non_exiting_tiles.data_ptr(),
            expert_counts_ptr,
            _get_cuda_stream_ptr(),
        )
        return (
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            expanded_idx_to_permuted_idx,
            permuted_idx_to_expanded_idx,
            total_num_padded_tokens,
            num_non_exiting_tiles,
        )

    def run_mxfp8(
        self,
        x_fp8: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        tactic: tuple | None = None,
        out: torch.Tensor | None = None,
        post_norm_weight: torch.Tensor | None = None,
        post_norm_eps: float | None = None,
    ) -> torch.Tensor:
        """Execute inline-CSF W4A8 MoE on pre-quantized row-major MXFP8 activations."""
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize import moe_unpermute
        from flashinfer.fused_moe.cute_dsl.moe_utils import moe_output_memset_inplace

        num_tokens = topk_ids.size(0)
        if num_tokens > self.max_num_tokens:
            raise ValueError(
                f"num_tokens={num_tokens} exceeds prepared max_num_tokens={self.max_num_tokens}"
            )
        if x_fp8.dtype != torch.float8_e4m3fn or not x_fp8.is_contiguous():
            raise ValueError("x_fp8 must be contiguous float8_e4m3fn [num_tokens, hidden]")
        if x_sf.dtype != torch.uint8 or not x_sf.is_contiguous():
            raise ValueError("x_sf must be contiguous uint8 [num_tokens, hidden // 32]")
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be contiguous int32 [num_tokens, top_k]")
        if not topk_weights.is_contiguous():
            raise ValueError("topk_weights must be contiguous [num_tokens, top_k]")

        eff_norm_weight = (
            self.post_norm_weight if post_norm_weight is None else post_norm_weight
        )
        eff_norm_eps = (
            self.post_norm_eps if post_norm_eps is None else float(post_norm_eps)
        )
        if eff_norm_weight is not None and (
            eff_norm_weight.ndim != 1
            or eff_norm_weight.shape != (self.hidden_size,)
            or eff_norm_weight.dtype not in (torch.bfloat16, torch.float32)
            or not eff_norm_weight.is_contiguous()
            or eff_norm_weight.device != self.device
        ):
            raise ValueError(
                f"post_norm_weight must be contiguous bfloat16/float32 [{self.hidden_size}] on {self.device}"
            )

        if out is None:
            if self._moe_output is None:
                raise ValueError(
                    "out must be provided when scratch was created with allocate_output=False"
                )
            moe_output = self._moe_output[:num_tokens]
        else:
            if (
                out.shape != (num_tokens, self.hidden_size)
                or out.dtype != torch.bfloat16
                or not out.is_contiguous()
                or out.device != self.device
            ):
                raise ValueError(
                    f"out must be contiguous bfloat16 ({num_tokens}, {self.hidden_size}) on {self.device}"
                )
            moe_output = out

        # Zero-permute low-M direct W4A8-CSF path (skips moe_sort and Memset).
        if (
            tactic is None
            and self.low_m_threshold > 0
            and num_tokens <= self.low_m_threshold
            and topk_weights.dtype == torch.float32
        ):
            n_routes = num_tokens * self.top_k
            mid_fp8 = self._gemm1_out[:n_routes]
            mid_sf = self._gemm1_out_scale_flat[
                : n_routes * (self.intermediate_size // 32)
            ].view(n_routes, self.intermediate_size // 32)
            fc2_acc = self._lowm_fc2_acc[:num_tokens]
            run_lowm_mxfp4_csf_moe(
                x_fp8=x_fp8,
                x_sf=x_sf,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                w1_weight=self.w1_weight,
                w1_bases=self.w1_csf.bases,
                w1_codes=self.w1_csf.codes,
                w1_exc_offsets=self.w1_csf.tile_exc_offsets,
                w1_exc_u16=self.w1_csf.exc_u16,
                w1_far_offsets=self.w1_csf.tile_far_offsets,
                w1_exc_far=self.w1_csf.exc_far,
                w2_weight=self.w2_weight,
                w2_bases=self.w2_csf.bases,
                w2_codes=self.w2_csf.codes,
                w2_exc_offsets=self.w2_csf.tile_exc_offsets,
                w2_exc_u16=self.w2_csf.exc_u16,
                w2_far_offsets=self.w2_csf.tile_far_offsets,
                w2_exc_far=self.w2_csf.exc_far,
                mid_fp8=mid_fp8,
                mid_sf=mid_sf,
                fc2_acc_f32=fc2_acc,
                output=moe_output,
                post_norm_weight=eff_norm_weight,
                post_norm_eps=eff_norm_eps,
                clamp_scale=self.clamp_scale,
                local_expert_offset=self.local_expert_offset,
                enable_pdl=self.enable_pdl,
            )
            return moe_output

        resolved = (
            self.default_tactic
            if tactic is None
            else canonicalize_swap_ab_tactic(tactic)
        )
        tile_size, gemm1_cfg, gemm2_cfg, k_steps_pair, use_clc = resolved
        if tile_size != self.tile_size:
            raise ValueError(
                f"tactic tile_size={tile_size} does not match prepared tile_size={self.tile_size}"
            )
        gemm1_mma_tiler_mn, gemm1_cluster_shape_mn, _ = gemm1_cfg
        gemm2_mma_tiler_mn, gemm2_cluster_shape_mn, _ = gemm2_cfg
        gemm1_k_steps, gemm2_k_steps = k_steps_pair

        # Step 1: Routing sort into pre-allocated buffers.
        (
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            expanded_idx_to_permuted_idx,
            permuted_idx_to_expanded_idx,
            _total_num_padded_tokens,
            num_non_exiting_tiles,
        ) = self._run_moe_sort(topk_ids, topk_weights, num_tokens)

        permuted_m = permuted_idx_to_expanded_idx.numel()
        gemm1_out = self._gemm1_out[:permuted_m]
        scale_rest_m = ((permuted_m + tile_size - 1) // tile_size) * (
            (tile_size + 127) // 128
        )
        gemm1_out_scale = self._gemm1_out_scale_flat[
            : scale_rest_m * self._scale_rest_n * 512
        ].view(32, 4, scale_rest_m, 4, self._scale_rest_n, 1)

        # Overlap atomic-finalize output zeroing with FC1 when enabled.
        if self.use_fused_finalize and self.use_async_memset:
            assert self._aux_stream is not None
            assert self._main_event is not None
            assert self._memset_event is not None
            self._main_event.record()
            with torch.cuda.stream(self._aux_stream):
                self._main_event.wait()
                moe_output_memset_inplace(moe_output)
                self._memset_event.record()
        elif self.use_fused_finalize:
            moe_output_memset_inplace(moe_output)

        # Step 2: FC1 (gather + ClampedRelu2 + MXFP8 output quant + inline CSF W1 scales).
        _run_inline_csf_blockscaled_gemm(
            weight=self.w1_weight,
            weight_csf=self.w1_csf,
            dummy_exc_u16=self._dummy_exc_u16,
            activation=x_fp8,
            activation_sf=x_sf,
            output=gemm1_out,
            output_sf=gemm1_out_scale,
            alpha=self.alpha,
            norm_const=None,
            token_mapping=permuted_idx_to_expanded_idx,
            expert_idx=tile_idx_to_expert_idx,
            mn_limit=tile_idx_to_mn_limit,
            num_tiles=num_non_exiting_tiles,
            token_final_scales=None,
            per_token_scale=None,
            num_tokens=num_tokens,
            top_k=self.top_k,
            mma_tiler_mn=gemm1_mma_tiler_mn,
            cluster_shape_mn=gemm1_cluster_shape_mn,
            activation_type=ActivationType.ClampedRelu2.value,
            swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
            swiglu_beta=DEFAULT_SWIGLU_BETA,
            swiglu_limit=DEFAULT_SWIGLU_LIMIT,
            situ_beta=None,
            situ_linear_beta=None,
            clamped_relu2_limit=self.clamped_relu2_limit,
            use_fused_finalize=False,
            enable_pdl=self.enable_pdl,
            activation_dtype=cutlass.Float8E4M3FN,
            weight_dtype=cutlass.Float4E2M1FN,
            sf_dtype=cutlass.Float8E8M0FNU,
            sf_vec_size=32,
            gather_input=True,
            scatter_output=False,
            per_token_scale_is_routed=False,
            k_steps=gemm1_k_steps,
            overlap_activation_accumulators=None,
            pdl_signal_at="startup",
            use_clc_scheduler=use_clc,
            split_k=1,
            publish_routing_before_signal=self.enable_pdl,
            activation_cache_policy="evict_last",
        )

        if self.use_fused_finalize:
            if self.use_async_memset:
                assert self._memset_event is not None
                self._memset_event.wait()
            gemm2_output = moe_output
        else:
            assert self._gemm2_unfused is not None
            gemm2_output = self._gemm2_unfused[:permuted_m]

        # Step 3: FC2 (inline CSF W2 scales + optional split_k + fused or deterministic finalize).
        _run_inline_csf_blockscaled_gemm(
            weight=self.w2_weight,
            weight_csf=self.w2_csf,
            dummy_exc_u16=self._dummy_exc_u16,
            activation=gemm1_out,
            activation_sf=gemm1_out_scale,
            output=gemm2_output,
            output_sf=None,
            alpha=self.alpha,
            norm_const=None,
            token_mapping=permuted_idx_to_expanded_idx,
            expert_idx=tile_idx_to_expert_idx,
            mn_limit=tile_idx_to_mn_limit,
            num_tiles=num_non_exiting_tiles,
            token_final_scales=topk_weights,
            per_token_scale=None,
            num_tokens=num_tokens,
            top_k=self.top_k,
            mma_tiler_mn=gemm2_mma_tiler_mn,
            cluster_shape_mn=gemm2_cluster_shape_mn,
            activation_type=None,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            swiglu_limit=0.0,
            situ_beta=None,
            situ_linear_beta=None,
            clamped_relu2_limit=None,
            use_fused_finalize=self.use_fused_finalize,
            enable_pdl=self.enable_pdl,
            activation_dtype=cutlass.Float8E4M3FN,
            weight_dtype=cutlass.Float4E2M1FN,
            sf_dtype=cutlass.Float8E8M0FNU,
            sf_vec_size=32,
            gather_input=False,
            scatter_output=True,
            per_token_scale_is_routed=True,
            k_steps=gemm2_k_steps,
            overlap_activation_accumulators=False,
            pdl_signal_at="producer_exit",
            use_clc_scheduler=False,
            split_k=self.fc2_split_k if self.use_fused_finalize else 1,
            activation_cache_policy="evict_last",
        )

        # Step 4: Deterministic weighted reduction (optionally fused with post-RMSNorm).
        if not self.use_fused_finalize:
            if eff_norm_weight is not None:
                moe_unpermute_rmsnorm(
                    permuted_input=gemm2_output,
                    output=moe_output,
                    expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
                    topk_scales=topk_weights,
                    norm_weight=eff_norm_weight,
                    num_tokens=num_tokens,
                    top_k=self.top_k,
                    eps=eff_norm_eps,
                    enable_pdl=self.enable_pdl,
                )
            else:
                moe_unpermute(
                    permuted_input=gemm2_output,
                    output=moe_output,
                    expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
                    topk_scales=topk_weights,
                    num_tokens=num_tokens,
                    top_k=self.top_k,
                    input_is_expanded=False,
                    enable_pdl=self.enable_pdl,
                )
        elif eff_norm_weight is not None:
            rmsnorm_bf16_inplace(
                moe_output,
                eff_norm_weight,
                eps=eff_norm_eps,
                enable_pdl=self.enable_pdl,
            )

        return moe_output
