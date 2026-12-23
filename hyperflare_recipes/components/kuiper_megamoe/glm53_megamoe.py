# SPDX-FileCopyrightText: Copyright (c) 2026 chronarion
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: MIT

"""HyperFlare SM103/SM100 NVFP4 2-Tier MegaMoE JIT loader, custom_op registry, and integration seam.

Ports `chronarion/ink2`'s MIT DeepGEMM SM103 MegaMoE (`sm100_glm53_nvfp4_mega.cuh`) and fused
router/quantizer/task-table kernel (`glm53_route_mega.cu`) to HyperFlare's single-GPU TP1
SM103 Parallax stack (`ignition export` + `flare run`, zero vLLM dependency).

Key features:
  * Explicit configuration via `Glm5Parameters` / `PreparedKuiperMegaLayer` (`mega_moe`,
    `mega_lane_clusters`, `mega_steal`, `wait_timeout_ns`, `trap_on_timeout`)
    with no hidden environment-variable switches.
  * Zero duplicate weight copy: encodes TMA descriptors directly over HyperFlare's existing
    TRT-LLM `MajorK` + `R128c4` HBM weights (`TrtllmNvfp4Experts`) and mapped Grace C2C weights.
  * Dynamic live tier indirection: supports both direct `expert_to_slot`/`slot_tier` device arrays
    AND live `sm103_expert_mover` RCU (`global_to_r0_map`, `live_slot_map`,
    `layer_epoch`, `mover_queue_hdr`) with Dekker enter in `glm53_route_mega` and Dekker exit on
    the last CTA finishing GEMM in `sm100_glm53_nvfp4_mega_impl`.
  * 100% `FakeTensorMode` & CUDA Graph capture compatible via `torch.library.custom_op`:
      - `flare::glm53_nvfp4_megamoe` (fused route + SM103 MegaMoE for one MoE layer)
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperflare_recipes.components.handle_registry import WeakHandleRegistry

try:
    import torch
except ImportError:  # Allow offline CPU math/layout/ABI verification on torch-less workstations
    torch = None  # type: ignore[assignment]

try:
    from b12x._lib.utils import device as _b12x_device
except ImportError:  # Allow offline CPU math/layout/ABI verification without b12x installed
    _b12x_device = None


COOPERATIVE_GRID_POLICY = "fixed"


def _cu_function_handle(fn: Any) -> int:
    """Resolve a positive integer CUfunction handle when available."""
    if isinstance(fn, int):
        return fn if fn > 0 else 0
    try:
        handle = int(fn)
    except (TypeError, ValueError):
        return 0
    return handle if handle > 0 else 0


def _record_fixed_grid_policy(fn: Any) -> None:
    """Record explicit ``fixed`` grid policy when Ignition's cooperative policy tracker is active."""
    try:
        from ignition.runtime_patches import static_triton as _static_triton
    except ImportError:
        return
    has_tracker = getattr(_static_triton, "_has_active_cooperative_policy_tracker", None)
    if callable(has_tracker):
        policy_active = bool(has_tracker())
    else:
        policy_local = getattr(_static_triton, "_CAPTURE_COOPERATIVE_POLICIES_LOCAL", None)
        policy_active = bool(getattr(policy_local, "stack", None))
    if not policy_active:
        return
    record_policy = getattr(_static_triton, "record_cooperative_grid_policy", None)
    if not callable(record_policy):
        return
    fn_handle = _cu_function_handle(fn)
    if fn_handle <= 0:
        raise ValueError(f"fixed-grid CUfunction handle must be a positive integer, got {fn!r}")
    record_policy(fn_handle, COOPERATIVE_GRID_POLICY)


def require_min_compute_sms(
    required_sms: int,
    *,
    device: Any = None,
    stream: Any = None,
    available_sms: int | None = None,
    owner: str = "Glm53MegaMoE",
) -> None:
    """Enforce active SM co-residency and record ``min_compute_sms`` during CUDA graph capture.

    Fails closed whenever ``b12x._lib.utils.device`` is unavailable during a CUDA launch,
    active graph capture, or explicit SM co-residency check.
    """
    mod = _b12x_device
    if mod is None:
        try:
            from b12x._lib.utils import device as mod
        except ImportError as exc:
            raise RuntimeError(
                f"{owner} requires b12x._lib.utils.device.require_min_compute_sms to enforce "
                f"active SM co-residency and record min_compute_sms={int(required_sms)}"
            ) from exc
    mod.require_min_compute_sms(
        required_sms,
        device=device,
        stream=stream,
        available_sms=available_sms,
        owner=owner,
    )

HERE = Path(__file__).resolve().parent

# ---- GLM-5.3 Geometry & ABI Constants ---------------------------------------------------------------
GLM53_HIDDEN = 6144
GLM53_INTER = 2048
GLM53_EXPERTS = 256
GLM53_TOPK = 8
GLM53_MAX_TOKENS = 64
GLM53_BLOCK_M = 16
GLM53_BLOCK_N = 128
GLM53_BLOCK_K = 128
GLM53_MAX_TILES = 288  # exact worst-case bound for M<=64, top_k=8, E<=256, MT=16 is 272 <= 288
GLM53_TASK_COUNTS_WORDS = 192
GLM53_ROUTE_NR = 48  # 6 K-groups x 8 expert tiles (matches kuiper_route::NR)

# Tier codes matching glm53_route_mega.cu
TIER_HBM = 0
TIER_GRACE = 2
TIER_NONE = -1

# RouteArgs.flags matching glm53_route_mega.cu
ROUTE_F_MEGA = 1 << 1
ROUTE_F_DYNAMIC_MOVER = 1 << 4
ROUTE_F_TRAP_ON_TIMEOUT = 1 << 6

# MegaArgs.flags matching sm100_glm53_nvfp4_mega.cuh
MEGA_F_STEAL = 1 << 0
MEGA_F_TRAP_ON_TIMEOUT = 1 << 1

# Error flag bits across MegaMoE & Route kernels
ERR_L1_WAIT_TIMEOUT = 1 << 1
ERR_L2_WAIT_TIMEOUT = 1 << 2
ERR_BAD_LANE_CONFIG = 1 << 3
ERR_ROUTE_RDONE_TIMEOUT = 1 << 8
ERR_ROUTE_SDONE_TIMEOUT = 1 << 9
ERR_ROUTE_RCU_TIMEOUT = 1 << 10
ERR_ROUTE_TILE_OVERFLOW = 1 << 11

# Explicit default runtime settings (configured through Glm5Parameters / PreparedKuiperMegaLayer).
DEFAULT_MEGA_LANE = 4
DEFAULT_MEGA_STEAL = False
DEFAULT_MEGA_WAIT_TIMEOUT_MS = 10000
DEFAULT_MEGA_TRAP_ON_TIMEOUT = True

# Compile flags (SM103a/SM100a, no FMA contraction so exact rounding matches reference)
MEGA_NVCC_FLAGS = (
    "--cubin",
    "-O3",
    "--compiler-options=-O3",
    "--fmad=false",
    "--ptxas-options=--register-usage-level=10",
    "-std=c++20",
    "--compiler-options=-fPIC",
    "--compiler-options=-fconcepts",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--diag-suppress=39,161,174,177,186,940",
    "--compiler-options=-Wno-deprecated-declarations,-Wno-abi",
)

ROUTE_NVCC_FLAGS = (
    "--cubin",
    "-O3",
    "--fmad=false",
    "-std=c++20",
    "--expt-relaxed-constexpr",
    "--diag-suppress=177,186,940",
)

MEGA_WRAPPER_SOURCE = """
#include <sm100_glm53_nvfp4_mega.cuh>

using namespace kuiper_mega;

using Config = Glm53MegaConfig<{cfg_params}>;

extern "C" __global__ void glm53_mega_info(uint32_t* out) {{
    if (blockIdx.x == 0 and threadIdx.x == 0) {{
        out[0] = Config::kSmemBytes;
        out[1] = Config::kThreads;
        out[2] = Config::kNumTmemCols;
        out[3] = static_cast<uint32_t>(sizeof(MegaArgs));
        out[4] = static_cast<uint32_t>(sizeof(cute::TmaDescriptor));
    }}
}}

static void __instantiate_glm53_mega() {{
    auto ptr = reinterpret_cast<void*>(&sm100_glm53_nvfp4_mega_impl<{impl_params}>);
    (void)ptr;
}}
"""


# ---- C ABI Structs (must match sm100_glm53_nvfp4_mega.cuh & glm53_route_mega.cu byte-for-byte) --------------
class MegaArgs(ctypes.Structure):
    """Exact mirror of `kuiper_mega::MegaArgs` in `sm100_glm53_nvfp4_mega.cuh`."""

    _fields_ = [
        ("tile_expert", ctypes.c_void_p),
        ("tile_end", ctypes.c_void_p),
        ("num_tiles", ctypes.c_void_p),
        ("task_counts", ctypes.c_void_p),
        ("tile_words", ctypes.c_void_p),
        ("row_pick", ctypes.c_void_p),
        ("src2dst", ctypes.c_void_p),
        ("slot_gammas", ctypes.c_void_p),
        ("output1_scale", ctypes.c_void_p),
        ("output1_gate_scale", ctypes.c_void_p),
        ("output2_scale", ctypes.c_void_p),
        ("output1_scale_host", ctypes.c_void_p),
        ("output1_gate_scale_host", ctypes.c_void_p),
        ("output2_scale_host", ctypes.c_void_p),
        ("l2_acts", ctypes.c_void_p),
        ("l2_sf", ctypes.c_void_p),
        ("down", ctypes.c_void_p),
        ("shared_out", ctypes.c_void_p),
        ("error_flag", ctypes.c_void_p),
        ("layer_epoch", ctypes.c_void_p),
        ("wait_timeout_ns", ctypes.c_uint64),
        ("num_tokens", ctypes.c_uint32),
        ("lane_clusters", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class MegaOut(ctypes.Structure):
    """Exact mirror of `kuiper_route::MegaOut` in `glm53_route_mega.cu`."""

    _fields_ = [
        ("qval", ctypes.c_void_p),
        ("qsca", ctypes.c_void_p),
        ("slot_gammas", ctypes.c_void_p),
        ("row_pick", ctypes.c_void_p),
        ("src2dst", ctypes.c_void_p),
        ("tile_expert", ctypes.c_void_p),
        ("tile_end", ctypes.c_void_p),
        ("num_tiles", ctypes.c_void_p),
        ("task_counts", ctypes.c_void_p),
        ("tile_words", ctypes.c_void_p),
    ]


class RouteArgs(ctypes.Structure):
    """Exact mirror of `kuiper_route::RouteArgs` in `glm53_route_mega.cu`."""

    _fields_ = [
        ("x", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("bias", ctypes.c_void_p),
        ("a1_gscale", ctypes.c_void_p),
        ("padding", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("expert_to_slot", ctypes.c_void_p),
        ("slot_tier", ctypes.c_void_p),
        ("global_to_r0_map", ctypes.c_void_p),
        ("live_slot_map", ctypes.c_void_p),
        ("layer_epoch", ctypes.c_void_p),
        ("mover_queue_hdr", ctypes.c_void_p),
        ("error_flag", ctypes.c_void_p),
        ("wait_timeout_ns", ctypes.c_uint64),
        ("m", MegaOut),
        ("T", ctypes.c_int32),
        ("layer", ctypes.c_int32),
        ("num_r0_experts", ctypes.c_int32),
        ("max_predict_rows", ctypes.c_int32),
        ("route_scale", ctypes.c_float),
        ("flags", ctypes.c_uint32),
    ]


def validate_route_coresidency_sms(
    compute_sms: int,
    *,
    route_nr: int = GLM53_ROUTE_NR,
    max_tokens: int = GLM53_MAX_TOKENS,
) -> int:
    """Validate that available even compute SMs guarantee full CTA co-residency for `glm53_route_mega`.

    `glm53_route_mega_kernel` launches `route_nr + T` CTAs (up to 1 CTA/SM at 192 KiB SMEM) with
    cross-CTA barriers (`OFF_RDONE`, `OFF_RCU_DONE`, `OFF_SDONE`), requiring `even_sms >= route_nr + max_tokens`.
    """
    even_sms = int(compute_sms) - (int(compute_sms) & 1)
    required = int(route_nr) + int(max_tokens)
    if even_sms < 4:
        raise ValueError(f"Glm53MegaRuntime requires >= 4 even compute SMs, got {even_sms}")
    if even_sms < required:
        raise ValueError(
            f"Glm53MegaRuntime requires >= {required} even compute SMs for full route CTA co-residency "
            f"(route_nr={route_nr} + max_tokens={max_tokens}), got {even_sms}"
        )
    return even_sms


def validate_mega_lane_clusters(lane_clusters: int, sms: int) -> int:
    """Validate that `lane_clusters` satisfies `1 <= lane_clusters < sms // 2`.

    Called during layer construction and before `launch_route` so an invalid lane configuration
    raises `ValueError` before Dekker `layer_epoch` is mutated.
    """
    lane = int(lane_clusters)
    num_clusters = int(sms) // 2
    if num_clusters < 2:
        raise ValueError(f"Glm53MegaRuntime requires >= 4 compute SMs (>= 2 clusters), got sms={sms}")
    if not (1 <= lane < num_clusters):
        raise ValueError(
            f"MegaMoE lane_clusters must satisfy 1 <= lane_clusters < sms // 2 "
            f"(got lane_clusters={lane}, sms={sms}, max_lane_clusters={num_clusters - 1})"
        )
    return lane


# ---- Pure-CPU Reference & Verification Math Helpers (used by CPU pytest & GPU gate) -------------------------
def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _to_nested_list(x: Any) -> list[Any]:
    if _is_torch_tensor(x):
        return x.detach().cpu().tolist()
    if hasattr(x, "tolist"):
        return x.tolist()
    return list(x)


def compute_modelopt_nvfp4_scales(
    a1_gscale: Any,
    w13_gscale: Any,
    a2_gscale: Any,
    w2_gscale: Any,
) -> tuple[Any, Any, Any]:
    """Compute FlashInfer / MegaMoE per-expert global scale vectors from ModelOpt NVFP4 scalars.

    Exact contract matching `TrtllmNvfp4Experts` and `glm53_exact_swiglu.cuh`:
      * `output1_gate_scale[e] = w13_gscale[e] / a1_gscale`
      * `output1_scale[e]      = a2_gscale[e] * (w13_gscale[e] / a1_gscale)`
      * `output2_scale[e]      = w2_gscale[e] / a2_gscale[e]`
    Supports both `torch.Tensor` and `numpy.ndarray`.
    """
    if _is_torch_tensor(w13_gscale):
        a1 = torch.as_tensor(a1_gscale, dtype=torch.float32, device=w13_gscale.device)
        w13 = w13_gscale.to(torch.float32)
        a2 = a2_gscale.to(torch.float32)
        w2 = w2_gscale.to(torch.float32)
        output1_gate_scale = w13 / a1
        output1_scale = a2 * output1_gate_scale
        output2_scale = w2 / a2
        return output1_gate_scale, output1_scale, output2_scale

    import numpy as np

    a1_np = np.asarray(a1_gscale, dtype=np.float32)
    w13_np = np.asarray(w13_gscale, dtype=np.float32)
    a2_np = np.asarray(a2_gscale, dtype=np.float32)
    w2_np = np.asarray(w2_gscale, dtype=np.float32)
    o1g = (w13_np / a1_np).astype(np.float32)
    o1 = (a2_np * o1g).astype(np.float32)
    o2 = (w2_np / a2_np).astype(np.float32)
    return o1g, o1, o2


def trtllm_src_to_dst_blk32_row(old_row: int) -> int:
    """FlashInfer `srcToDstBlk32RowMap`: within each 32-row block, `old = 4*g + k -> new = 8*k + g`."""
    blk = old_row // 32
    r = old_row % 32
    g = r // 4
    k = r % 4
    return blk * 32 + 8 * k + g


def trtllm_w3_w1_row_permutation(inter: int) -> list[int]:
    """Exact row permutation `dst_row -> src_row` applied by FlashInfer `TrtllmNvfp4Experts` on `[up; gate]`.

    Step 1 (`reorder_rows_for_gated_act_gemm`): interleave `[up[0], gate[0], up[1], gate[1], ...]`.
    Step 2 (`get_shuffle_matrix_a_row_indices(..., epilogue_tile_m=128)`): apply `srcToDstBlk32RowMap`
    on every 32-row sub-block so TMEM lane `(g = lane // 4)` reads `(up[2g], gate[2g])` and
    `(up[2g+1], gate[2g+1])` with `kUpFirst = True`.
    """
    n_rows = 2 * inter
    # Step 1: interleaved[2*i] = up[i] = i; interleaved[2*i + 1] = gate[i] = inter + i
    interleaved = [0] * n_rows
    for i in range(inter):
        interleaved[2 * i] = i
        interleaved[2 * i + 1] = inter + i
    # Step 2: dst[srcToDstBlk32(old)] = interleaved[old]
    dst_to_src = [0] * n_rows
    for old_r in range(n_rows):
        dst_r = trtllm_src_to_dst_blk32_row(old_r)
        dst_to_src[dst_r] = interleaved[old_r]
    return dst_to_src


def r128c4_tile_scale_offset(row: int, block_col: int, num_scale_cols: int, block_m: int = GLM53_BLOCK_M) -> int:
    """Exact byte offset of scale `(row, block_col)` in `Layout.scales` (`[tiles, num_scale_cols // 4, 512]`)."""
    tile = row // block_m
    r = row % block_m
    sc_chunks = num_scale_cols // 4
    return (tile * sc_chunks + (block_col >> 2)) * 512 + 16 * r + (block_col & 3)


def r128c4_l2_scale_offset(
    tile: int,
    tile_row: int,
    n_block_idx: int,
    warp_idx_in_wg: int,
    max_tiles: int = GLM53_MAX_TILES,
) -> int:
    """Exact byte offset written by GEMM-1 inline SwiGLU epilogue into `Workspace.l2_sf` (`[I//64, max_tiles*128]`)."""
    num_sf_tokens = max_tiles * 128
    return (n_block_idx * num_sf_tokens + tile * 128 + tile_row * 4) * 4 + warp_idx_in_wg


def reference_glm53_router_cpu(
    x_bf16: Any,
    router_w_bf16: Any,
    correction_bias: Any | None,
    *,
    route_scale: float = 2.5,
    top_k: int = GLM53_TOPK,
) -> tuple[Any, Any]:
    """Exact CPU reference for GLM-5.3 `sigmoid + e_score_correction_bias` Top-8 router (torch or numpy)."""
    if _is_torch_tensor(x_bf16):
        x_f = x_bf16.to(torch.float32)
        w_f = router_w_bf16.to(torch.float32)
        logits = x_f @ w_f.T
        scores = torch.sigmoid(logits)
        sel = scores if correction_bias is None else (scores + correction_bias.to(torch.float32)[None, :])
        T, E = sel.shape
        topk_ids = torch.empty((T, top_k), dtype=torch.int32)
        topk_weights = torch.empty((T, top_k), dtype=torch.float32)
        for t in range(T):
            order = sorted(range(E), key=lambda e: (-float(sel[t, e].item()), e))
            chosen = order[:top_k]
            sc_vals = torch.tensor([float(scores[t, e].item()) for e in chosen], dtype=torch.float32)
            denom = sc_vals.sum() + 1e-20
            topk_ids[t] = torch.tensor(chosen, dtype=torch.int32)
            topk_weights[t] = (sc_vals / denom) * float(route_scale)
        return topk_ids, topk_weights

    import numpy as np

    x_f = np.asarray(x_bf16, dtype=np.float32)
    w_f = np.asarray(router_w_bf16, dtype=np.float32)
    logits = (x_f @ w_f.T).astype(np.float32)
    scores = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    sel = scores if correction_bias is None else (scores + np.asarray(correction_bias, dtype=np.float32)[None, :])
    T, E = sel.shape
    topk_ids_np = np.empty((T, top_k), dtype=np.int32)
    topk_weights_np = np.empty((T, top_k), dtype=np.float32)
    for t in range(T):
        order = sorted(range(E), key=lambda e: (-float(sel[t, e]), e))
        chosen = order[:top_k]
        sc_vals = np.array([float(scores[t, e]) for e in chosen], dtype=np.float32)
        denom = np.float32(sc_vals.sum() + np.float32(1e-20))
        topk_ids_np[t] = np.array(chosen, dtype=np.int32)
        topk_weights_np[t] = (sc_vals / denom) * np.float32(route_scale)
    return topk_ids_np, topk_weights_np


def build_dynamic_two_part_task_table(
    topk_ids: Any,
    expert_to_slot: Any,
    slot_tier: Any,
    *,
    padding: Any | None = None,
    block_m: int = GLM53_BLOCK_M,
    max_tiles: int = GLM53_MAX_TILES,
) -> dict[str, Any]:
    """Pure-CPU reference matching `glm53_route_mega.cu`'s dynamic 2-part task-table builder.

    Arbitrarily interleaved HBM (tier 0) and Grace (tier 2) global experts are partitioned so that
    ALL active HBM tiles occupy `[0, nh)` and ALL active Grace tiles occupy `[nh, nh + ng)`, with
    `tile_expert[t] = expert_to_slot[global_e]` (live slot indirection). Disabled and padded
    picks receive `src2dst = -1`. Supports torch tensors, numpy arrays, or Python lists.
    """
    ids_list = _to_nested_list(topk_ids)
    e2s = [int(v) for v in _to_nested_list(expert_to_slot)]
    tiers = [int(v) for v in _to_nested_list(slot_tier)]
    T = len(ids_list)
    top_k = len(ids_list[0]) if T > 0 else GLM53_TOPK
    E = len(e2s)
    assert T <= GLM53_MAX_TOKENS and top_k == GLM53_TOPK
    pad_list = [False] * T if padding is None else [bool(v) for v in _to_nested_list(padding)]

    # Build 64-bit token masks per global expert
    masks = [0] * E
    for tok in range(T):
        if pad_list[tok]:
            continue
        for k in range(top_k):
            g = ids_list[tok][k]
            if 0 <= g < E and tiers[g] in (TIER_HBM, TIER_GRACE) and e2s[g] >= 0:
                masks[g] |= 1 << tok

    # Packed dual-tier prefix sum: HBM tiles first, Grace tiles second
    hbm_tiles_per_e = [0] * E
    grace_tiles_per_e = [0] * E
    for g in range(E):
        cnt = masks[g].bit_count()
        nt = (cnt + block_m - 1) // block_m
        if tiers[g] == TIER_HBM:
            hbm_tiles_per_e[g] = nt
        elif tiers[g] == TIER_GRACE:
            grace_tiles_per_e[g] = nt

    nh = sum(hbm_tiles_per_e)
    ng = sum(grace_tiles_per_e)
    if nh + ng > max_tiles:
        raise ValueError(f"tile overflow: nh={nh} + ng={ng} > max_tiles={max_tiles}")

    pre_t = [0] * E
    cur_hbm = 0
    cur_grace = nh
    for g in range(E):
        if tiers[g] == TIER_HBM:
            pre_t[g] = cur_hbm
            cur_hbm += hbm_tiles_per_e[g]
        elif tiers[g] == TIER_GRACE:
            pre_t[g] = cur_grace
            cur_grace += grace_tiles_per_e[g]

    tile_expert = [0] * (nh + ng)
    tile_end = [0] * (nh + ng)
    row_pick = [-1] * ((nh + ng) * block_m)
    src2dst = [-1] * (T * top_k)

    for tok in range(T):
        if pad_list[tok]:
            continue
        below = (1 << tok) - 1
        for k in range(top_k):
            g = ids_list[tok][k]
            if 0 <= g < E and tiers[g] in (TIER_HBM, TIER_GRACE) and e2s[g] >= 0:
                mm = masks[g]
                rank = (mm & below).bit_count()
                total_e = mm.bit_count()
                tile = pre_t[g] + rank // block_m
                d = tile * block_m + (rank % block_m)
                if rank % block_m == 0:
                    tile_expert[tile] = e2s[g]
                    tile_end[tile] = tile * block_m + min(block_m, total_e - rank)
                row_pick[d] = tok * top_k + k
                src2dst[tok * top_k + k] = d

    return {
        "num_tiles": (nh, ng),
        "tile_expert": tile_expert,
        "tile_end": tile_end,
        "row_pick": row_pick,
        "src2dst": src2dst,
        "masks": masks,
        "pre_t": pre_t,
    }


# ---- CUDA Driver & DeepGEMM Include Discovery (zero vLLM dependency!) --------------------------------------
def _load_cu_driver() -> Any:
    try:
        from cuda.bindings import driver as cu  # CUDA Python 12.8+ / 13.x
        return cu
    except ImportError:
        from cuda import cuda as cu  # type: ignore[no-redef]
        return cu


def _cu_ok(cu: Any, res: Any) -> Any:
    err = res[0] if isinstance(res, tuple) else res
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {err!r}")
    if isinstance(res, tuple):
        return res[1] if len(res) == 2 else res[1:]
    return None


class _CuDevResource(ctypes.Structure):
    """Minimal ABI layout of CUDA 12.8+/13.x `CUdevResource` for `CU_DEV_RESOURCE_TYPE_SM` (1)."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("_internal_padding", ctypes.c_ubyte * 92),
        ("sm_count", ctypes.c_uint32),
        ("min_sm_partition_size", ctypes.c_uint32),
        ("sm_coscheduled_alignment", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_tail", ctypes.c_ubyte * 32),
    ]


def query_green_context_compute_sms(device_ordinal: int, worker_sm_count: int) -> tuple[int, int]:
    """Query CUDA driver SM green-context split `(worker_sms, compute_sms)` for a persistent mover."""
    if type(worker_sm_count) is not int or worker_sm_count <= 0:
        raise ValueError("worker_sm_count must be a positive integer")
    if torch is not None:
        torch.cuda.init()
    lib = ctypes.CDLL("libcuda.so.1")

    def _call(name: str, *args: Any) -> None:
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        rc = fn(*args)
        if rc != 0:
            msg = ctypes.c_char_p()
            lib.cuGetErrorString(ctypes.c_int(rc), ctypes.byref(msg))
            raise RuntimeError(f"{name} failed with CUDA {rc}: {msg.value!r}")

    sm_res = _CuDevResource()
    w_res = _CuDevResource()
    c_res = _CuDevResource()
    nb = ctypes.c_uint(1)
    _call("cuDeviceGetDevResource", ctypes.c_int(device_ordinal), ctypes.byref(sm_res), ctypes.c_int(1))
    _call(
        "cuDevSmResourceSplitByCount",
        ctypes.byref(w_res),
        ctypes.byref(nb),
        ctypes.byref(sm_res),
        ctypes.byref(c_res),
        ctypes.c_uint(0),
        ctypes.c_uint(worker_sm_count),
    )
    w_sms, c_sms = int(w_res.sm_count), int(c_res.sm_count)
    if w_sms == 0 or c_sms == 0:
        raise ValueError(f"invalid green context SM split for worker_sm_count={worker_sm_count}: ({w_sms}, {c_sms})")
    return w_sms, c_sms


def _query_active_context_sms(device_ordinal: int) -> int | None:
    """Return active CUDA (green) context SM count via `cuCtxGetDevResource` if supported, else None."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        ctx = ctypes.c_void_p()
        if lib.cuCtxGetCurrent(ctypes.byref(ctx)) != 0 or not ctx.value:
            return None
        res = _CuDevResource()
        if lib.cuCtxGetDevResource(ctx, ctypes.byref(res), ctypes.c_int(1)) == 0 and res.sm_count > 0:
            return int(res.sm_count)
    except Exception:
        return None
    return None


def resolve_nvcc(nvcc: str | None = None) -> str:
    """Resolve the nvcc compiler via explicit path, CUDA_HOME/CUDA_PATH, PATH, or default install."""
    if nvcc:
        return str(nvcc)
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        cuda_root = os.environ.get(env_key, "").strip()
        if cuda_root:
            candidate = Path(cuda_root) / "bin" / "nvcc"
            if candidate.is_file():
                return str(candidate)
    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        return which_nvcc
    return "/usr/local/cuda/bin/nvcc"


def discover_deepgemm_includes() -> list[str]:
    """Locate DeepGEMM + CUTLASS/CuTe header directories WITHOUT importing vLLM."""
    candidates: list[Path] = []

    # Prefer DeepGEMM's self-contained include tree (bundles matching deep_gemm + cute + cutlass headers)
    try:
        mod = __import__("deep_gemm")
        candidates.append(Path(mod.__file__).resolve().parent / "include")
    except Exception:
        pass

    for fallback in (
        Path("/opt/deep_gemm/include"),
        Path("/usr/local/include/deep_gemm"),
        Path("/opt/cutlass/include"),
    ):
        candidates.append(fallback)

    for pkg_name, rels in (
        ("flashinfer", ("data/cutlass/include", "data/csrc", "include")),
        ("cutlass_library", ("source/include",)),
    ):
        try:
            mod = __import__(pkg_name)
            base = Path(mod.__file__).resolve().parent
            for rel in rels:
                candidates.append(base / rel)
        except Exception:
            pass

    found: list[str] = []
    seen: set[str] = set()
    for path in candidates:
        resolved = str(path.resolve()) if path.exists() else ""
        if resolved and resolved not in seen:
            seen.add(resolved)
            found.append(resolved)
    return found


def _detect_sm10x_arch(device: torch.device) -> str:
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) >= (10, 3):
        return "sm_103a"
    if (props.major, props.minor) >= (10, 0):
        return "sm_100a"
    raise RuntimeError(f"sm100_glm53_nvfp4_mega requires SM100/SM103, got SM{props.major}{props.minor}")


def _build_cubin(
    *,
    tag: str,
    src_path: Path,
    hash_inputs: list[bytes],
    nvcc_flags: tuple[str, ...],
    arch: str,
    includes: list[str],
    build_dir: Path,
    nvcc: str | None = None,
    extra_flags: tuple[str, ...] = (),
) -> Path:
    nvcc_bin = resolve_nvcc(nvcc)
    h = hashlib.sha256()
    for b in hash_inputs:
        h.update(b)
    h.update(arch.encode())
    h.update(" ".join(nvcc_flags).encode())
    h.update(" ".join(extra_flags).encode())
    h.update(" ".join(includes).encode())

    out_dir = build_dir / f"{tag}_{h.hexdigest()[:16]}"
    cubin = out_dir / f"{tag}.cubin"
    if cubin.is_file():
        return cubin

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = cubin.with_name(f"{cubin.name}.{os.getpid()}.tmp")
    cmd = [
        nvcc_bin,
        str(src_path),
        "--output-file",
        str(tmp),
        f"--gpu-architecture={arch}",
        *nvcc_flags,
        *extra_flags,
        "--include-path",
        str(HERE),
    ]
    for inc in includes:
        cmd += ["--include-path", inc]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"nvcc failed for {tag}:\n{res.stdout[-4000:]}\n{res.stderr[-4000:]}")
    os.replace(tmp, cubin)
    return cubin


def _encode_tensor_map(
    cu: Any,
    dtype: Any,
    ptr: int,
    dims: tuple[int, ...],
    strides: tuple[int, ...],
    box: tuple[int, ...],
    swizzle_bytes: int,
    promotion: int = 256,
) -> Any:
    sw_map = {
        0: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
        32: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B,
        64: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        128: cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
    }
    pr_map = {
        0: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
        64: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_64B,
        128: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        256: cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
    }
    return _cu_ok(
        cu,
        cu.cuTensorMapEncodeTiled(
            dtype,
            len(dims),
            ptr,
            [cu.cuuint64_t(int(d)) for d in dims],
            [cu.cuuint64_t(int(s)) for s in strides],
            [cu.cuuint32_t(int(b)) for b in box],
            [cu.cuuint32_t(1)] * len(dims),
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            sw_map[swizzle_bytes],
            pr_map[promotion],
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
    )


def _check_dense(t: torch.Tensor, expected_shape: tuple[int, ...], itemsize: int = 1) -> int:
    assert t.is_contiguous() and tuple(t.shape) == expected_shape and t.element_size() == itemsize, (
        f"tensor mismatch: got shape={tuple(t.shape)} dtype={t.dtype}, expected shape={expected_shape} itemsize={itemsize}"
    )
    ptr = t.data_ptr()
    assert ptr % 16 == 0, f"TMA base pointer must be 16B aligned, got {hex(ptr)}"
    return ptr


# ---- Compiled SM103 MegaMoE + Route Runtime Objects ---------------------------------------------------------
class MegaWeightsView:
    """Zero-copy TMA descriptor bundle over one layer's HBM and Grace TRT-LLM NVFP4 weight tensors."""

    def __init__(
        self,
        runtime: Glm53MegaRuntime,
        *,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        output1_scale: torch.Tensor,
        output1_gate_scale: torch.Tensor,
        output2_scale: torch.Tensor,
        host: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        host_promotion: int = 256,
    ) -> None:
        self.runtime = runtime
        self.num_hbm = int(w13.shape[0])
        self.output1_scale = output1_scale.contiguous()
        self.output1_gate_scale = output1_gate_scale.contiguous()
        self.output2_scale = output2_scale.contiguous()
        self._keep: list[torch.Tensor] = [w13, s13, w2, s2, self.output1_scale, self.output1_gate_scale, self.output2_scale]

        self.map_w13, self.map_s13, self.map_w2, self.map_s2 = self._encode_part(runtime, w13, s13, w2, s2, 256)
        if host is not None and int(host[0].shape[0]) > 0:
            hw13, hs13, hw2, hs2, ho1, ho1g, ho2 = host
            self.num_host = int(hw13.shape[0])
            self.output1_scale_host = ho1.contiguous()
            self.output1_gate_scale_host = ho1g.contiguous()
            self.output2_scale_host = ho2.contiguous()
            self.map_w13_host, self.map_s13_host, self.map_w2_host, self.map_s2_host = self._encode_part(
                runtime, hw13, hs13, hw2, hs2, host_promotion
            )
            self._keep.extend([hw13, hs13, hw2, hs2, self.output1_scale_host, self.output1_gate_scale_host, self.output2_scale_host])
        else:
            self.num_host = 0
            self.output1_scale_host = self.output1_scale
            self.output1_gate_scale_host = self.output1_gate_scale
            self.output2_scale_host = self.output2_scale
            self.map_w13_host, self.map_s13_host, self.map_w2_host, self.map_s2_host = (
                self.map_w13,
                self.map_s13,
                self.map_w2,
                self.map_s2,
            )

    @staticmethod
    def _encode_part(
        runtime: Glm53MegaRuntime,
        w13: torch.Tensor,
        s13: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        promotion: int,
    ) -> tuple[Any, Any, Any, Any]:
        cu = runtime.cu
        H, I = runtime.H, runtime.I
        E = int(w13.shape[0])
        fp4_dt = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B
        u32_dt = cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32
        wk = 256  # 256 FP4 inputs = 128 B/row dual-cacheline TMA fetch
        with torch.cuda.device(runtime.device):
            m_w13 = _encode_tensor_map(cu, fp4_dt, _check_dense(w13, (E, 2 * I, H // 2)), (H, E * 2 * I), (H // 2,), (wk, 128), 128, promotion)
            m_w2 = _encode_tensor_map(cu, fp4_dt, _check_dense(w2, (E, H, I // 2)), (I, E * H), (I // 2,), (wk, 128), 128, promotion)
            m_s13 = _encode_tensor_map(cu, u32_dt, _check_dense(s13, (E, 2 * I, H // 16)), (128, H // 64, E * 2 * I // 128), (512, (H // 64) * 512), (128, wk // 64, 1), 0, promotion)
            m_s2 = _encode_tensor_map(cu, u32_dt, _check_dense(s2, (E, H, I // 16)), (128, I // 64, E * H // 128), (512, (I // 64) * 512), (128, wk // 64, 1), 0, promotion)
        return m_w13, m_s13, m_w2, m_s2


class Glm53MegaRuntime:
    """Per-device Rank-0 runtime owning compiled SM103 MegaMoE + Route cubins and shared scratch buffers."""

    _ZERO_RANGE_ATTRS: tuple[str, ...] = (
        "route_scratch",
        "values",
        "scales",
        "slot_gammas",
        "row_pick",
        "tile_expert",
        "tile_end",
        "num_tiles",
        "task_counts",
        "tile_words",
        "error_flag",
        "l2_acts",
        "l2_sf",
        "down",
    )

    def __init__(
        self,
        device: torch.device | str,
        *,
        hidden: int = GLM53_HIDDEN,
        inter: int = GLM53_INTER,
        topk: int = GLM53_TOPK,
        block_m: int = GLM53_BLOCK_M,
        max_tiles: int = GLM53_MAX_TILES,
        max_tokens: int = GLM53_MAX_TOKENS,
        stages: int = 9,
        hbm_stages: int = 6,
        sms: int | None = None,
        compute_sms: int | None = None,
        worker_sm_count: int | None = None,
        up_first: bool = True,
        static_first_wave: bool = True,
        build_dir: str | Path | None = None,
        extra_includes: list[str] | None = None,
        nvcc: str | None = None,
    ) -> None:
        if build_dir is None or not str(build_dir).strip():
            raise ValueError(
                "Glm53MegaRuntime requires an explicit build_dir (e.g. config.kernel_cache / 'kuiper-megamoe')"
            )
        self.device = torch.device(device)
        self.H = hidden
        self.I = inter
        self.topk = topk
        self.block_m = block_m
        self.max_tiles = max_tiles
        self.max_tokens = max_tokens
        self.stages = stages
        self.hbm_stages = hbm_stages
        self.up_first = up_first
        self.static_first_wave = static_first_wave
        self.cu = _load_cu_driver()

        build_root = Path(build_dir)
        includes = discover_deepgemm_includes() + list(extra_includes or [])

        with torch.cuda.device(self.device):
            torch.zeros(1, device=self.device)
            dev_ord = self.device.index if self.device.index is not None else torch.cuda.current_device()
            props = torch.cuda.get_device_properties(self.device)
            # Query green-context compute SMs (e.g. 144 or 152 even SMs, NEVER raw 160 when mover is active!)
            if compute_sms is not None:
                raw_sms = int(compute_sms)
            elif sms is not None:
                raw_sms = int(sms)
            elif worker_sm_count is not None and worker_sm_count > 0:
                _, raw_sms = query_green_context_compute_sms(dev_ord, int(worker_sm_count))
            else:
                ctx_sms = _query_active_context_sms(dev_ord)
                raw_sms = ctx_sms if ctx_sms is not None else props.multi_processor_count
            self.sms = validate_route_coresidency_sms(raw_sms, route_nr=GLM53_ROUTE_NR, max_tokens=max_tokens)
            arch = _detect_sm10x_arch(self.device)

            # 1. Build & load sm100_glm53_nvfp4_mega cubin (SM-count independent; gridDim.x derived at runtime)
            cfg_params = (
                f"{hidden}, {inter}, {topk}, {block_m}, 128, 128, {max_tiles}, {stages}, "
                f"{'true' if static_first_wave else 'false'}, {'true' if up_first else 'false'}"
            )
            impl_params = (
                f"{hidden}, {inter}, {topk}, {block_m}, 128, 128, {max_tiles}, {stages}, "
                f"{'true' if static_first_wave else 'false'}, {hbm_stages}, {'true' if up_first else 'false'}"
            )
            wrapper_src = MEGA_WRAPPER_SOURCE.format(cfg_params=cfg_params, impl_params=impl_params)
            wrapper_dir = build_root / "src"
            wrapper_dir.mkdir(parents=True, exist_ok=True)
            wrapper_cu = wrapper_dir / f"glm53_mega_{hashlib.sha256(wrapper_src.encode()).hexdigest()[:12]}.cu"
            if not wrapper_cu.is_file():
                wrapper_cu.write_text(wrapper_src)

            self.mega_cubin = _build_cubin(
                tag="glm53_mega",
                src_path=wrapper_cu,
                hash_inputs=[
                    wrapper_src.encode(),
                    (HERE / "sm100_glm53_nvfp4_mega.cuh").read_bytes(),
                    (HERE / "glm53_exact_swiglu.cuh").read_bytes(),
                ],
                nvcc_flags=MEGA_NVCC_FLAGS,
                arch=arch,
                includes=includes,
                build_dir=build_root,
                nvcc=nvcc,
            )
            self.mega_mod = _cu_ok(self.cu, self.cu.cuModuleLoadData(self.mega_cubin.read_bytes()))
            n_fn = _cu_ok(self.cu, self.cu.cuModuleGetFunctionCount(self.mega_mod))
            funcs = {
                _cu_ok(self.cu, self.cu.cuFuncGetName(f)).decode(): f
                for f in _cu_ok(self.cu, self.cu.cuModuleEnumerateFunctions(n_fn, self.mega_mod))
            }
            self.fn_mega_info = funcs["glm53_mega_info"]
            self.fn_mega = next(f for name, f in funcs.items() if "sm100_glm53_nvfp4_mega_impl" in name)

            info = torch.zeros(8, dtype=torch.int32, device=self.device)
            p_info = ctypes.c_void_p(info.data_ptr())
            arr = (ctypes.c_void_p * 1)(ctypes.addressof(p_info))
            _cu_ok(self.cu, self.cu.cuLaunchKernel(self.fn_mega_info, 1, 1, 1, 1, 1, 1, 0, self._stream(), ctypes.addressof(arr), 0))
            torch.cuda.current_stream(self.device).synchronize()
            self.mega_smem, self.mega_threads, self.mega_tmem_cols, mega_args_sz, tma_sz = info[:5].tolist()
            assert mega_args_sz == ctypes.sizeof(MegaArgs), f"MegaArgs ABI mismatch: cuda={mega_args_sz} py={ctypes.sizeof(MegaArgs)}"
            assert tma_sz == 128, f"unexpected TmaDescriptor size {tma_sz}"
            _cu_ok(
                self.cu,
                self.cu.cuFuncSetAttribute(
                    self.fn_mega,
                    self.cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    self.mega_smem,
                ),
            )

            # 2. Build & load glm53_route_mega cubin
            route_src = HERE / "glm53_route_mega.cu"
            self.route_cubin = _build_cubin(
                tag="glm53_route_mega",
                src_path=route_src,
                hash_inputs=[route_src.read_bytes(), (HERE / "glm53_exact_swiglu.cuh").read_bytes()],
                nvcc_flags=ROUTE_NVCC_FLAGS,
                arch=arch,
                includes=[],
                build_dir=build_root,
                nvcc=nvcc,
            )
            self.route_mod = _cu_ok(self.cu, self.cu.cuModuleLoadData(self.route_cubin.read_bytes()))
            self.fn_route = _cu_ok(self.cu, self.cu.cuModuleGetFunction(self.route_mod, b"glm53_route_mega_kernel"))
            self.fn_route_info = _cu_ok(self.cu, self.cu.cuModuleGetFunction(self.route_mod, b"glm53_route_info_kernel"))

            rinfo = torch.zeros(8, dtype=torch.int32, device=self.device)
            p_rinfo = ctypes.c_void_p(rinfo.data_ptr())
            rarr = (ctypes.c_void_p * 1)(ctypes.addressof(p_rinfo))
            _cu_ok(self.cu, self.cu.cuLaunchKernel(self.fn_route_info, 1, 1, 1, 1, 1, 1, 0, self._stream(), ctypes.addressof(rarr), 0))
            torch.cuda.current_stream(self.device).synchronize()
            rv = rinfo.tolist()
            assert rv[0] == ctypes.sizeof(RouteArgs), f"RouteArgs ABI mismatch: cuda={rv[0]} py={ctypes.sizeof(RouteArgs)}"
            assert rv[1] == ctypes.sizeof(MegaOut), f"MegaOut ABI mismatch: cuda={rv[1]} py={ctypes.sizeof(MegaOut)}"
            self.route_scratch_bytes = int(rv[2])
            self.route_nr = int(rv[3])
            self.route_threads = int(rv[4])
            self.route_w_smem = int(rv[5])
            self.route_rowb = int(rv[6])
            assert rv[7] == max_tiles, f"glm53_route_mega.cu max_tiles ABI mismatch: cuda={rv[7]} py={max_tiles}"
            validate_route_coresidency_sms(self.sms, route_nr=self.route_nr, max_tokens=max_tokens)

            aligned_max_tokens = ((max_tokens + 7) // 8) * 8
            max_route_smem = self.route_w_smem + aligned_max_tokens * self.route_rowb
            _cu_ok(
                self.cu,
                self.cu.cuFuncSetAttribute(
                    self.fn_route,
                    self.cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    max_route_smem,
                ),
            )

            # 3. Allocate shared Layout + Workspace + Route scratch (~44 MiB total across all 75 layers!)
            rows = max_tiles * block_m
            picks = max_tokens * topk
            self.route_scratch = torch.zeros(self.route_scratch_bytes, dtype=torch.uint8, device=self.device)
            self.values = torch.zeros((rows, hidden // 2), dtype=torch.uint8, device=self.device)
            self.scales = torch.zeros((max_tiles, hidden // 64, 512), dtype=torch.uint8, device=self.device)
            self.slot_gammas = torch.zeros((picks,), dtype=torch.float32, device=self.device)
            self.row_pick = torch.zeros((rows,), dtype=torch.int32, device=self.device)
            self.src2dst = torch.full((picks,), -1, dtype=torch.int32, device=self.device)
            self.tile_expert = torch.zeros((max_tiles,), dtype=torch.int32, device=self.device)
            self.tile_end = torch.zeros((max_tiles,), dtype=torch.int32, device=self.device)
            self.num_tiles = torch.zeros((2,), dtype=torch.int32, device=self.device)
            self.task_counts = torch.zeros((GLM53_TASK_COUNTS_WORDS,), dtype=torch.int32, device=self.device)
            self.tile_words = torch.zeros((2 * max_tiles,), dtype=torch.int64, device=self.device)
            self.error_flag = torch.zeros((1,), dtype=torch.int32, device=self.device)

            self.l2_acts = torch.zeros((rows, inter // 2), dtype=torch.uint8, device=self.device)
            self.l2_sf = torch.zeros((inter // 64, max_tiles * 128), dtype=torch.int32, device=self.device)
            self.down = torch.zeros((picks, hidden), dtype=torch.bfloat16, device=self.device)

            fp4_dt = self.cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B
            u32_dt = self.cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32
            self.map_values = _encode_tensor_map(self.cu, fp4_dt, _check_dense(self.values, (rows, hidden // 2)), (hidden, rows), (hidden // 2,), (128, block_m // 2), 64)
            self.map_scales = _encode_tensor_map(self.cu, u32_dt, _check_dense(self.scales, (max_tiles, hidden // 64, 512)), (128, hidden // 64, max_tiles), (512, (hidden // 64) * 512), (128, 2, 1), 0)
            self.map_l2_acts = _encode_tensor_map(self.cu, fp4_dt, _check_dense(self.l2_acts, (rows, inter // 2)), (inter, rows), (inter // 2,), (128, block_m // 2), 64)
            self.map_l2_sf = _encode_tensor_map(self.cu, u32_dt, _check_dense(self.l2_sf, (inter // 64, max_tiles * 128), 4), (max_tiles * 128, inter // 64), (max_tiles * 128 * 4,), (128, 2), 0)

    def export_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return zero-initialized GPU scratch byte ranges owned by this runtime for ``.core`` export."""
        ranges: list[tuple[int, int]] = []
        for name in self._ZERO_RANGE_ATTRS:
            t = getattr(self, name, None)
            if _is_torch_tensor(t) and t.device.type == "cuda":
                ranges.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
        return tuple(ranges)

    def _stream(self) -> Any:
        return self.cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream)

    def launch_route(
        self,
        *,
        x: torch.Tensor,
        router_w: torch.Tensor,
        correction_bias: torch.Tensor | None,
        a1_gscale: torch.Tensor,
        layer: int,
        route_scale: float,
        flags: int,
        expert_to_slot: torch.Tensor | None = None,
        slot_tier: torch.Tensor | None = None,
        global_to_r0_map: torch.Tensor | None = None,
        live_slot_map: torch.Tensor | None = None,
        layer_epoch: torch.Tensor | None = None,
        mover_queue_hdr: torch.Tensor | None = None,
        error_flag: torch.Tensor | None = None,
        padding: torch.Tensor | None = None,
        num_r0_experts: int = GLM53_EXPERTS,
        max_predict_rows: int = GLM53_MAX_TOKENS,
        wait_timeout_ns: int = 10_000_000_000,
        pdl: bool = True,
    ) -> None:
        rflags = int(flags)
        if (rflags & ROUTE_F_DYNAMIC_MOVER) and not (rflags & ROUTE_F_MEGA):
            raise ValueError(
                "launch_route: ROUTE_F_DYNAMIC_MOVER requires ROUTE_F_MEGA "
                "(Dekker layer_epoch is closed by the paired MegaMoE launch)"
            )
        T = int(x.shape[0])
        assert 1 <= T <= self.max_tokens and x.shape[1] == self.H and x.dtype == torch.bfloat16 and x.is_contiguous()
        mega_out = MegaOut(
            qval=self.values.data_ptr(),
            qsca=self.scales.data_ptr(),
            slot_gammas=self.slot_gammas.data_ptr(),
            row_pick=self.row_pick.data_ptr(),
            src2dst=self.src2dst.data_ptr(),
            tile_expert=self.tile_expert.data_ptr(),
            tile_end=self.tile_end.data_ptr(),
            num_tiles=self.num_tiles.data_ptr(),
            task_counts=self.task_counts.data_ptr(),
            tile_words=self.tile_words.data_ptr(),
        )
        rargs = RouteArgs(
            x=x.data_ptr(),
            w=router_w.data_ptr(),
            bias=0 if correction_bias is None else correction_bias.data_ptr(),
            a1_gscale=a1_gscale.data_ptr(),
            padding=0 if padding is None else padding.data_ptr(),
            scratch=self.route_scratch.data_ptr(),
            expert_to_slot=0 if expert_to_slot is None else expert_to_slot.data_ptr(),
            slot_tier=0 if slot_tier is None else slot_tier.data_ptr(),
            global_to_r0_map=0 if global_to_r0_map is None else global_to_r0_map.data_ptr(),
            live_slot_map=0 if live_slot_map is None else live_slot_map.data_ptr(),
            layer_epoch=0 if layer_epoch is None else layer_epoch.data_ptr(),
            mover_queue_hdr=0 if mover_queue_hdr is None else mover_queue_hdr.data_ptr(),
            error_flag=0 if error_flag is None else error_flag.data_ptr(),
            wait_timeout_ns=wait_timeout_ns,
            m=mega_out,
            T=T,
            layer=layer,
            num_r0_experts=num_r0_experts,
            max_predict_rows=max_predict_rows,
            route_scale=float(route_scale),
            flags=rflags,
        )
        params = (ctypes.c_void_p * 1)(ctypes.addressof(rargs))
        smem = self.route_w_smem + ((T + 7) & ~7) * self.route_rowb
        launch_stream = self._stream()
        require_min_compute_sms(
            self.route_nr + T,
            device=self.device,
            stream=launch_stream,
            owner="Glm53RouteMega",
        )
        _record_fixed_grid_policy(self.fn_route)
        attrs = []
        if pdl:
            a = self.cu.CUlaunchAttribute()
            a.id = self.cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            a.value.programmaticStreamSerializationAllowed = 1
            attrs.append(a)
        cfg = self.cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = self.route_nr + T, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.route_threads, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = launch_stream
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        with torch.cuda.device(self.device):
            _cu_ok(self.cu, self.cu.cuLaunchKernelEx(cfg, self.fn_route, ctypes.addressof(params), 0))

    def launch_mega(
        self,
        weights: MegaWeightsView,
        y: torch.Tensor,
        *,
        tokens: int,
        shared_out: torch.Tensor | None = None,
        error_flag: torch.Tensor | None = None,
        layer_epoch: torch.Tensor | None = None,
        lane: int = DEFAULT_MEGA_LANE,
        steal: bool = DEFAULT_MEGA_STEAL,
        trap_on_timeout: bool = DEFAULT_MEGA_TRAP_ON_TIMEOUT,
        wait_timeout_ns: int = DEFAULT_MEGA_WAIT_TIMEOUT_MS * 1_000_000,
        pdl: bool = True,
    ) -> None:
        assert y.dtype == torch.bfloat16 and y.is_contiguous() and y.shape == (tokens, self.H)
        lane = validate_mega_lane_clusters(lane, self.sms)

        mflags = (MEGA_F_STEAL if steal else 0) | (MEGA_F_TRAP_ON_TIMEOUT if trap_on_timeout else 0)
        margs = MegaArgs(
            tile_expert=self.tile_expert.data_ptr(),
            tile_end=self.tile_end.data_ptr(),
            num_tiles=self.num_tiles.data_ptr(),
            task_counts=self.task_counts.data_ptr(),
            tile_words=self.tile_words.data_ptr(),
            row_pick=self.row_pick.data_ptr(),
            src2dst=self.src2dst.data_ptr(),
            slot_gammas=self.slot_gammas.data_ptr(),
            output1_scale=weights.output1_scale.data_ptr(),
            output1_gate_scale=weights.output1_gate_scale.data_ptr(),
            output2_scale=weights.output2_scale.data_ptr(),
            output1_scale_host=weights.output1_scale_host.data_ptr(),
            output1_gate_scale_host=weights.output1_gate_scale_host.data_ptr(),
            output2_scale_host=weights.output2_scale_host.data_ptr(),
            l2_acts=self.l2_acts.data_ptr(),
            l2_sf=self.l2_sf.data_ptr(),
            down=self.down.data_ptr(),
            shared_out=0 if shared_out is None else shared_out.data_ptr(),
            error_flag=0 if error_flag is None else error_flag.data_ptr(),
            layer_epoch=0 if layer_epoch is None else layer_epoch.data_ptr(),
            wait_timeout_ns=int(wait_timeout_ns),
            num_tokens=int(tokens),
            lane_clusters=int(lane),
            flags=int(mflags),
            reserved=0,
        )
        y_ptr = ctypes.c_void_p(y.data_ptr())
        maps = (
            self.map_values,
            self.map_scales,
            weights.map_w13,
            weights.map_s13,
            self.map_l2_acts,
            self.map_l2_sf,
            weights.map_w2,
            weights.map_s2,
            weights.map_w13_host,
            weights.map_s13_host,
            weights.map_w2_host,
            weights.map_s2_host,
        )
        params = (ctypes.c_void_p * 14)(
            ctypes.addressof(y_ptr),
            ctypes.addressof(margs),
            *[m.getPtr() for m in maps],
        )
        launch_stream = self._stream()
        # launch_mega uses a fixed 2-CTA-cluster grid (gridDimX == self.sms, clusterDim.x == 2)
        # where static first-wave task claims and done_ctas == num_sms - 1 require full grid
        # co-residency. Record the exact fixed-grid floor (self.sms) and explicit "fixed" policy
        # so exported cores fail closed on smaller SM103 partitions instead of deadlocking/trapping.
        require_min_compute_sms(
            self.sms,
            device=self.device,
            stream=launch_stream,
            owner="Glm53Nvfp4MegaMoE",
        )
        _record_fixed_grid_policy(self.fn_mega)
        attrs = []
        a_cl = self.cu.CUlaunchAttribute()
        a_cl.id = self.cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a_cl.value.clusterDim.x, a_cl.value.clusterDim.y, a_cl.value.clusterDim.z = 2, 1, 1
        attrs.append(a_cl)
        if pdl:
            a_pdl = self.cu.CUlaunchAttribute()
            a_pdl.id = self.cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            a_pdl.value.programmaticStreamSerializationAllowed = 1
            attrs.append(a_pdl)
        cfg = self.cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = self.sms, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.mega_threads, 1, 1
        cfg.sharedMemBytes = self.mega_smem
        cfg.hStream = launch_stream
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        with torch.cuda.device(self.device):
            _cu_ok(self.cu, self.cu.cuLaunchKernelEx(cfg, self.fn_mega, ctypes.addressof(params), 0))


# ---- Handle Registry + torch.library.custom_op (100% FakeTensorMode & Flare CUDA Graph Safe) ----------------
_LAYER_HANDLES: WeakHandleRegistry[PreparedKuiperMegaLayer] = WeakHandleRegistry("kuiper_mega layer")


@dataclass
class PreparedKuiperMegaLayer:
    """Handle-backed binding of one MoE layer's runtime + zero-copy TMA weights for custom_op dispatch."""

    runtime: Glm53MegaRuntime | None
    weights: MegaWeightsView | None
    layer_idx: int = 0
    moe_step_idx: int | None = None
    route_scale: float = 2.5
    lane_clusters: int = DEFAULT_MEGA_LANE
    steal: bool = DEFAULT_MEGA_STEAL
    wait_timeout_ns: int = DEFAULT_MEGA_WAIT_TIMEOUT_MS * 1_000_000
    trap_on_timeout: bool = DEFAULT_MEGA_TRAP_ON_TIMEOUT
    num_r0_experts: int = GLM53_EXPERTS
    max_predict_rows: int = GLM53_MAX_TOKENS
    handle: int = 0

    def __post_init__(self) -> None:
        if self.moe_step_idx is None:
            self.moe_step_idx = self.layer_idx
        if self.runtime is not None:
            validate_mega_lane_clusters(self.lane_clusters, self.runtime.sms)
        if self.handle == 0:
            self.handle = _LAYER_HANDLES.register(self)
        else:
            _LAYER_HANDLES.rebind(self.handle, self)


if torch is not None:
    @torch.library.custom_op(
        "flare::glm53_nvfp4_megamoe",
        mutates_args=("error_flag", "layer_epoch", "mover_queue_hdr"),
    )
    def _glm53_nvfp4_megamoe(
        layer_handle: int,
        x: torch.Tensor,
        router_w: torch.Tensor,
        correction_bias: torch.Tensor | None,
        a1_gscale: torch.Tensor,
        expert_to_slot: torch.Tensor | None,
        slot_tier: torch.Tensor | None,
        global_to_r0_map: torch.Tensor | None,
        live_slot_map: torch.Tensor | None,
        shared_out: torch.Tensor | None,
        error_flag: torch.Tensor | None,
        layer_epoch: torch.Tensor | None,
        mover_queue_hdr: torch.Tensor | None,
        padding: torch.Tensor | None,
        use_dynamic_mover: bool,
    ) -> torch.Tensor:
        bound = _LAYER_HANDLES.get(layer_handle)
        if bound is None or bound.runtime is None or bound.weights is None:
            raise RuntimeError(f"flare::glm53_nvfp4_megamoe: unregistered layer_handle={layer_handle}")

        rt = bound.runtime
        lane = validate_mega_lane_clusters(bound.lane_clusters, rt.sms)
        tokens = int(x.shape[0])
        y = torch.empty((tokens, rt.H), dtype=torch.bfloat16, device=x.device)

        padding_u8: torch.Tensor | None = None
        if padding is not None:
            if padding.ndim != 1 or int(padding.shape[0]) != tokens:
                raise ValueError(
                    f"padding must be 1D with length {tokens}, got shape={tuple(padding.shape)}"
                )
            if padding.dtype not in (torch.uint8, torch.bool):
                raise ValueError(f"padding must be uint8 or bool, got {padding.dtype}")
            padding_u8 = (
                padding.to(dtype=torch.uint8).contiguous()
                if padding.dtype != torch.uint8 or not padding.is_contiguous()
                else padding
            )

        rflags = ROUTE_F_MEGA
        if use_dynamic_mover:
            rflags |= ROUTE_F_DYNAMIC_MOVER
        if bound.trap_on_timeout:
            rflags |= ROUTE_F_TRAP_ON_TIMEOUT

        step_layer = int(bound.moe_step_idx if bound.moe_step_idx is not None else bound.layer_idx)

        rt.launch_route(
            x=x,
            router_w=router_w,
            correction_bias=correction_bias,
            a1_gscale=a1_gscale,
            layer=step_layer,
            route_scale=bound.route_scale,
            flags=rflags,
            expert_to_slot=expert_to_slot,
            slot_tier=slot_tier,
            global_to_r0_map=global_to_r0_map,
            live_slot_map=live_slot_map,
            layer_epoch=layer_epoch,
            mover_queue_hdr=mover_queue_hdr,
            error_flag=error_flag,
            padding=padding_u8,
            num_r0_experts=bound.num_r0_experts,
            max_predict_rows=bound.max_predict_rows,
            wait_timeout_ns=bound.wait_timeout_ns,
            pdl=True,
        )
        rt.launch_mega(
            bound.weights,
            y,
            tokens=tokens,
            shared_out=shared_out,
            error_flag=error_flag,
            layer_epoch=layer_epoch if use_dynamic_mover else None,
            lane=lane,
            steal=bound.steal,
            trap_on_timeout=bound.trap_on_timeout,
            wait_timeout_ns=bound.wait_timeout_ns,
            pdl=True,
        )
        return y

    @_glm53_nvfp4_megamoe.register_fake
    def _glm53_nvfp4_megamoe_fake(
        layer_handle: int,
        x: torch.Tensor,
        router_w: torch.Tensor,
        correction_bias: torch.Tensor | None,
        a1_gscale: torch.Tensor,
        expert_to_slot: torch.Tensor | None,
        slot_tier: torch.Tensor | None,
        global_to_r0_map: torch.Tensor | None,
        live_slot_map: torch.Tensor | None,
        shared_out: torch.Tensor | None,
        error_flag: torch.Tensor | None,
        layer_epoch: torch.Tensor | None,
        mover_queue_hdr: torch.Tensor | None,
        padding: torch.Tensor | None,
        use_dynamic_mover: bool,
    ) -> torch.Tensor:
        if x.ndim != 2 or x.dtype != torch.bfloat16:
            raise ValueError(f"x must be 2D bfloat16, got shape={tuple(x.shape)} dtype={x.dtype}")
        if x.shape[1] != GLM53_HIDDEN:
            raise ValueError(f"x.shape[1] must be {GLM53_HIDDEN}, got {x.shape[1]}")
        if router_w.shape != (GLM53_EXPERTS, GLM53_HIDDEN) or router_w.dtype != torch.bfloat16:
            raise ValueError(f"router_w must be bfloat16 [{GLM53_EXPERTS}, {GLM53_HIDDEN}], got {tuple(router_w.shape)} {router_w.dtype}")
        if shared_out is not None and (shared_out.shape != x.shape or shared_out.dtype != torch.bfloat16):
            raise ValueError("shared_out must match x shape and bfloat16 dtype")
        if padding is not None:
            if padding.ndim != 1 or int(padding.shape[0]) != int(x.shape[0]):
                raise ValueError(f"padding must be 1D with length {x.shape[0]}, got shape={tuple(padding.shape)}")
            if padding.dtype not in (torch.uint8, torch.bool):
                raise ValueError(f"padding must be uint8 or bool, got {padding.dtype}")
        if use_dynamic_mover and (global_to_r0_map is None or live_slot_map is None):
            raise ValueError("use_dynamic_mover=True requires global_to_r0_map and live_slot_map")
        if not use_dynamic_mover and (expert_to_slot is None or slot_tier is None):
            raise ValueError("direct indirection mode requires expert_to_slot and slot_tier")
        return torch.empty_like(x)


# ---- Clean HyperFlare Integration Seam for three_tier_moe.py ------------------------------------------------
class PreparedKuiperMegaMoE:
    """Drop-in decode/verify (`M <= 64`) replacement seam for `PreparedThreeTierMoE`.

    Usage in `three_tier_moe.py` (when MegaMoE is enabled via explicit recipe parameters and `tokens <= 64`):
      Each MoE layer calls `mega_moe.forward(...)`, emitting 1 fused
      `flare::glm53_nvfp4_megamoe` custom op (fused router + NVFP4 quant + dynamic RCU
      task table + SM103 2-tier HBM/Grace MegaMoE + shared-expert combine, with `padding`
      masking inactive rows out of routing, predictor offload, and GEMM tiles).
    """

    def __init__(
        self,
        bound_layer: PreparedKuiperMegaLayer,
        *,
        use_dynamic_mover: bool,
    ) -> None:
        self.bound = bound_layer
        self.use_dynamic_mover = use_dynamic_mover

    def forward(
        self,
        x: torch.Tensor,
        router_w: torch.Tensor,
        correction_bias: torch.Tensor | None,
        a1_gscale: torch.Tensor,
        *,
        expert_to_slot: torch.Tensor | None = None,
        slot_tier: torch.Tensor | None = None,
        global_to_r0_map: torch.Tensor | None = None,
        live_slot_map: torch.Tensor | None = None,
        shared_out: torch.Tensor | None = None,
        error_flag: torch.Tensor | None = None,
        layer_epoch: torch.Tensor | None = None,
        mover_queue_hdr: torch.Tensor | None = None,
        padding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eff_error_flag = error_flag
        if eff_error_flag is None and self.bound.runtime is not None:
            eff_error_flag = getattr(self.bound.runtime, "error_flag", None)
        return torch.ops.flare.glm53_nvfp4_megamoe(
            self.bound.handle,
            x,
            router_w,
            correction_bias,
            a1_gscale,
            expert_to_slot,
            slot_tier,
            global_to_r0_map,
            live_slot_map,
            shared_out,
            eff_error_flag,
            layer_epoch,
            mover_queue_hdr,
            padding,
            self.use_dynamic_mover,
        )
