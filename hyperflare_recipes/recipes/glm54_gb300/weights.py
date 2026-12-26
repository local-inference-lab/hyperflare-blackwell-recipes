# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU GB300 SM103 + Grace Parallax inline-4-bit-CSF weight loader for GLM-5.4.

Memory placement policy (Adaptive VMM FP8 KV budget, zero FP4 KV):
  - All 75 routed MoE layers (L3..77) + MTP Layer 78 stored in lossless 4-bit inline
    ``csf_tma_v2`` (zero uncompressed scale buffers in VRAM or Grace RAM).
  - All 28 looped MoE layers (L26..53, 2x execution weight) pinned 100% full-HBM
    (7,168 experts = 134.14 GiB) via 2x-weighted Knapsack placement.
  - Remaining HBM budget (~3,137 slots = ~67 experts/layer across 47 prelude/coda MoE
    layers) allocated via ``plan_knapsack_layer_placements`` backed by Grace HOST_NUMA
    canonical 3-plane tiers managed by ``SM103ExpertMoverRuntime``.
  - MTP Layer 78's 256 BF16 routed experts are quantized to NVFP4 + 4-bit inline CSF
    at load time (18.0 GiB -> 4.79 GiB, 100% HBM).
  - Dense/MLA projections (``qkv_a``, ``q_b_proj``, ``o_proj``, ``shared_experts``,
    dense L0..2, MTP ``eh_proj``) can be quantized to SM103 MXFP8 at load time;
    ``lm_head`` defaults to BF16 and has an independent MXFP8 toggle;
    ``kv_b_proj``, ``indexer.wq_b``, and ``indexer.weights_proj`` stay BF16/FP32.
  - ``embed_tokens`` placed in mapped Grace HOST RAM when ``host_embed_tokens=True``.
  - Vision tower (``model.visual.*``, 347 BF16 tensors, 1.22 GiB 2D matrices) placed in
    mapped Grace HOST RAM when ``host_vision=True`` (1D norms/biases stay on GPU).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch
import flashinfer

from hyperflare_recipes.components.expert_placement import (
    ExpertPlacement,
    plan_knapsack_layer_placements,
)
from hyperflare_recipes.components.sm103_cutedsl_moe import (
    CuteDslDynamicHostTier,
    CuteDslLayerWeights,
    NVFP4_4O6_GSCALE_INV,
    pack_up_gate_block16_pair,
)
from hyperflare_recipes.components.sm103_fused_csf_moe_kernel import pack_csf_tma_v2_pair_rows
from hyperflare_recipes.components.sm103_nvfp4_csf_moe import IndexedShardReader as _ShardReader
from hyperflare_recipes.components.sm103_shadow_lookahead import fit_residual_ridge_shadow_head
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import Glm54Config, TEXT_PREFIX
from .linear import LinearWeight, Mxfp8Weight
from .sm103_ops import (
    make_glm54_rope_tables,
    make_hadamard_matrix_128,
)
from .vision import Glm54VisionWeights


class _PinnedHostRegion:
    """Lightweight mapped Grace pinned-memory fallback for standalone tests without ``CoreStorage``."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device):
        self.closed = False
        self.host_view = torch.empty(shape, dtype=dtype, pin_memory=True)
        cudart = ctypes.CDLL("libcudart.so")
        dev_ptr = ctypes.c_void_p()
        rc = cudart.cudaHostGetDevicePointer(
            ctypes.byref(dev_ptr),
            ctypes.c_void_p(self.host_view.data_ptr()),
            ctypes.c_uint(0),
        )
        if rc != 0:
            raise RuntimeError(f"cudaHostGetDevicePointer failed rc={rc}")
        typestr_map = {
            torch.uint8: "|u1",
            torch.int32: "<i4",
            torch.float32: "<f4",
            torch.float16: "<f2",
        }
        if dtype == torch.bfloat16:
            raw_u16 = self._wrap_cuda(dev_ptr.value, shape, "<u2", device)
            self.device_view = raw_u16.view(torch.bfloat16)
        else:
            self.device_view = self._wrap_cuda(dev_ptr.value, shape, typestr_map[dtype], device)

    @staticmethod
    def _wrap_cuda(ptr: int, shape: tuple[int, ...], typestr: str, device: torch.device) -> torch.Tensor:
        class _CudaArray:
            def __init__(self):
                self.__cuda_array_interface__ = {
                    "shape": tuple(shape),
                    "typestr": typestr,
                    "data": (int(ptr), False),
                    "version": 3,
                }

        return torch.as_tensor(_CudaArray(), device=device)

    def close(self) -> None:
        self.closed = True


class _StandaloneMappedStorage:
    """Minimal ``storage.host_allocate(...)`` adapter for standalone GB300 validation outside Helios."""

    def __init__(self, device: torch.device):
        self._torch_device = device
        self.device = int(device.index or 0)
        self._regions: list[_PinnedHostRegion] = []

    def host_allocate(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> _PinnedHostRegion:
        del name
        region = _PinnedHostRegion(tuple(shape), dtype, self._torch_device)
        self._regions.append(region)
        return region


@dataclass(frozen=True)
class Glm54ParallaxConfig:
    """Single-GPU GB300 HBM + Grace LPDDR5X Parallax parameters for GLM-5.4."""

    # 11,136 total expert slots = 7,168 pinned looped (28 * 256) + 3,968 dynamic prelude/coda
    # across 2 balanced global elastic pools (2 x 1,984 = 62 * 32 slots; zero-initialized on disk
    # and warm-filled from canonical Grace HOST_NUMA tiers at boot), paired with mapped Grace HOST
    # RAM vision weights to preserve ~204K pure-VRAM KV tokens alongside the 2x86 prefill stager.
    total_hbm_expert_slots: int = 11_136
    spare_slots: int = 2
    min_slots_per_dynamic_layer: int = 16
    pin_loop_layers: bool = True
    global_pool: bool = True
    max_slots_per_global_pool: int = 2_560
    elastic_reserved_spares: int = 16
    elastic_slot_granularity: int = 32
    min_resident_slots: int = 16
    shadow_lookahead: bool = True
    shadow_next_lookahead: bool = True
    shadow_top_k: int = 8
    shadow_max_prefetch: int = 4
    shadow_admit: bool = True
    shadow_ridge_lambda: float = 50.0
    mxfp8_dense: bool = True
    mxfp8_shared_dense: bool = True
    mxfp8_lm_head: bool = False
    moe_quant_format: str = "nvfp4_static"
    prefill_stager_rows: int = 86
    host_embed_tokens: bool = True
    host_vision: bool = True
    quantize_mtp_experts_nvfp4: bool = True
    worker_sm_count: int = 8
    queue_capacity: int = 1024
    decay_shift: int = 5
    promote_threshold: int = 1024
    min_age_steps: int = 4
    interval_steps: int = 16
    cooldown_steps: int = 4
    max_enqueues: int = 0
    max_predict_rows: int = 128
    max_score_multiplier: int = 0

    def predictor_config(self, **overrides):
        from hyperflare_recipes.components.sm103_expert_mover import PredictorConfig

        params = {
            "decay_shift": self.decay_shift,
            "promote_threshold": self.promote_threshold,
            "min_age_steps": self.min_age_steps,
            "interval_steps": self.interval_steps,
            "cooldown_steps": self.cooldown_steps,
            "max_enqueues": self.max_enqueues,
            "max_predict_rows": self.max_predict_rows,
            "max_score_multiplier": self.max_score_multiplier,
        }
        params.update(overrides)
        return PredictorConfig(**params)


def plan_glm54_expert_placements(
    config: Glm54Config,
    router_biases: dict[int, torch.Tensor],
    *,
    total_hbm_expert_slots: int,
    spare_slots: int = 2,
    min_slots_per_layer: int = 16,
    pin_loop_layers: bool = True,
    global_pool: bool = False,
) -> dict[int, ExpertPlacement]:
    """Build LoopLM 2x-weighted Knapsack HBM/Host placements for GLM-5.4 MoE layers.

    Looped layers (L26..53) run twice per token and carry 2x execution weight; when
    ``pin_loop_layers=True`` and budget permits, all 28 looped layers are pinned 100%
    HBM-resident (0% miss rate on 54.4% of MoE calls). Non-loop prelude/coda layers
    are ranked by zero-mean-normalized sigmoid router correction bias; when
    ``global_pool=True`` and the budget does not fit every layer full-HBM, all non-loop
    layers remain dynamic members of the shared global elastic HBM pool so offline
    calibration and runtime TinyLFU/shadow-lookahead can allocate every slot globally
    without pinning cold tail experts.
    """
    moe_indices = sorted(router_biases.keys())
    if not moe_indices:
        return {}
    route_counts: dict[str, list[float]] = {}
    pinned_names: list[str] = []
    for idx in moe_indices:
        bias = router_biases[idx].detach().cpu().float()
        # Center per-layer router bias before sigmoid so layer-mean bias offsets cannot
        # starve other layers before empirical calibration.
        centered = bias - bias.mean()
        weight_mult = 2.0 if config.is_loop_layer(idx) else 1.0
        scores = torch.sigmoid(centered) * weight_mult
        name = f"layer{idx}"
        route_counts[name] = [float(v) for v in scores.tolist()]
        if pin_loop_layers and config.is_loop_layer(idx):
            pinned_names.append(name)

    max_possible = len(moe_indices) * config.n_routed_experts
    budget = min(int(total_hbm_expert_slots), max_possible)
    # Only pin loop layers if budget can satisfy them + min_slots_per_layer for dynamic layers.
    n_pinned = len(pinned_names)
    n_dyn = len(moe_indices) - n_pinned
    min_needed_pinned = n_pinned * config.n_routed_experts + n_dyn * (min_slots_per_layer + spare_slots)
    effective_pinned = tuple(pinned_names) if budget >= min_needed_pinned else ()

    if global_pool and budget < max_possible and n_dyn > 0 and effective_pinned:
        # Pin the 28 looped layers full-HBM and seed all dynamic prelude/coda layers evenly
        # inside the shared global elastic pool (strictly < n_routed_experts each so every
        # prelude/coda layer participates in empirical calibration and live elastic TinyLFU).
        out: dict[int, ExpertPlacement] = {}
        for idx in moe_indices:
            if f"layer{idx}" in effective_pinned:
                all_e = tuple(range(config.n_routed_experts))
                out[idx] = ExpertPlacement(
                    experts=config.n_routed_experts,
                    host=(),
                    hbm=all_e,
                )
        dyn_indices = [idx for idx in moe_indices if idx not in out]
        dyn_budget = max(len(dyn_indices), budget - len(out) * config.n_routed_experts)
        max_seed_per_layer = config.n_routed_experts - 1
        base = min(max_seed_per_layer, dyn_budget // len(dyn_indices))
        rem = max(0, dyn_budget - base * len(dyn_indices))
        for pos, idx in enumerate(dyn_indices):
            k = min(max_seed_per_layer, base + (1 if pos < rem else 0))
            bias = router_biases[idx].detach().cpu().float()
            order = torch.argsort(bias, descending=True).tolist()
            hbm_e = tuple(sorted(int(e) for e in order[:k]))
            host_e = tuple(sorted(int(e) for e in order[k:]))
            out[idx] = ExpertPlacement(
                experts=config.n_routed_experts,
                host=host_e,
                hbm=hbm_e,
            )
        return out

    planned = plan_knapsack_layer_placements(
        route_counts,
        total_hbm_slots=budget,
        min_slots_per_layer=min(min_slots_per_layer, config.n_routed_experts),
        spare_slots=spare_slots,
        all_movable=True,
        pinned_full_layers=effective_pinned,
        require_dynamic_layer=False,
    )
    return {int(name.removeprefix("layer")): pl for name, pl in planned}


@weight_container(("q_norm", "kv_norm", "qkv_a", "q_b", "w_uk", "w_uv", "o_proj", "idx_wq_b", "idx_k_norm_w", "idx_k_norm_b", "idx_weights_proj"))
@dataclass(frozen=True)
class Glm54AttentionWeights:
    """MLA + optional full GlmLoopIndexer weights for one decoder layer."""

    is_full_indexer: bool
    q_norm: torch.Tensor  # [2048] bf16
    kv_norm: torch.Tensor  # [512] bf16
    qkv_a: LinearWeight  # fused [2048 + 576 (+ 128 if full), 6144]
    q_b: LinearWeight  # [16384, 2048]
    w_uk: torch.Tensor  # [64, 192, 512] bf16 (absorb BMM)
    w_uv: torch.Tensor  # [64, 512, 256] bf16 (expand BMM)
    o_proj: LinearWeight  # [6144, 16384]
    idx_wq_b: torch.Tensor | None = None  # [4096, 2048] bf16
    idx_k_norm_w: torch.Tensor | None = None  # [128] fp32
    idx_k_norm_b: torch.Tensor | None = None  # [128] fp32
    idx_weights_proj: torch.Tensor | None = None  # [32, 6144] bf16 (or fp32)


@weight_container(("gate_up", "down"))
@dataclass(frozen=True)
class Glm54SwiGluWeights:
    """Fused ``[gate, up]`` + ``down`` SwiGLU weights (dense L0..2 or MoE shared expert)."""

    gate_up: LinearWeight  # [2*I, H]
    down: LinearWeight  # [H, I]
    intermediate_size: int


@weight_container(
    ("w13_hbm", "w2_hbm", "csf_hbm", "slot_owner"),
    tuned=("w13_hbm", "w2_hbm", "csf_hbm"),
)
@dataclass(frozen=True)
class Glm54GlobalMoePool:
    """Shared global elastic HBM expert pool backing a contiguous group of dynamic MoE layers."""

    w13_hbm: torch.Tensor  # [total_slots, 4096, 3072] uint8
    w2_hbm: torch.Tensor  # [total_slots, 6144, 1024] uint8
    csf_hbm: torch.Tensor  # [total_slots, csf_row_bytes] uint8 (64 KiB aligned rows)
    slot_owner: torch.Tensor  # [total_slots] int32 packed (mover_layer_idx << 16) | expert
    total_slots: int
    base_slots: int
    slot_granularity: int
    reserved_spares: int
    csf_row_bytes: int
    layer_indices: tuple[int, ...] = ()


@weight_container(
    (
        "input_norm",
        "post_attn_norm",
        "attention",
        "dense_mlp",
        "shared_mlp",
        "experts",
        "router",
        "correction",
        "warm_order",
        "shadow_weight",
        "shadow_logit_bias",
        "shadow_next_weight",
        "shadow_next_logit_bias",
    )
)
@dataclass(frozen=True)
class Glm54LayerWeights:
    """One GLM-5.4 physical decoder layer (L0..2 dense, L3..77 MoE)."""

    layer_idx: int
    input_norm: torch.Tensor  # [6144] bf16
    post_attn_norm: torch.Tensor  # [6144] bf16
    attention: Glm54AttentionWeights
    dense_mlp: Glm54SwiGluWeights | None = None
    shared_mlp: Glm54SwiGluWeights | None = None
    experts: CuteDslLayerWeights | None = None
    router: torch.Tensor | None = None  # [256, 6144] bf16
    correction: torch.Tensor | None = None  # [256] fp32
    warm_order: torch.Tensor | None = None  # [256] int32 descending bias order for idle elastic warm-fill
    shadow_weight: torch.Tensor | None = None  # optional calibrated pre-MLA residual-ridge [256, 6144] bf16
    shadow_logit_bias: torch.Tensor | None = None  # optional calibrated pre-MLA residual-ridge [256] bf16
    shadow_next_weight: torch.Tensor | None = None  # optional calibrated post-MLA L->L+1 residual-ridge [256, 6144] bf16
    shadow_next_logit_bias: torch.Tensor | None = None  # optional calibrated post-MLA L->L+1 residual-ridge [256] bf16
    initial_score: torch.Tensor | None = None  # optional calibrated TinyLFU prior [256] int32 (host CPU)


@weight_container(("enorm", "hnorm", "eh_proj", "layer", "shared_head_norm"))
@dataclass(frozen=True)
class Glm54MtpWeights:
    """GLM-5.4 Layer-78 Multi-Token Prediction (MTP) drafter weights."""

    enorm: torch.Tensor  # [6144] bf16
    hnorm: torch.Tensor  # [6144] bf16
    eh_proj: LinearWeight  # [6144, 12288]
    layer: Glm54LayerWeights
    shared_head_norm: torch.Tensor  # [6144] bf16


@dataclass(frozen=True)
class Glm54ModelWeights:
    """Complete GB300 SM103 + Grace Parallax weight container for GLM-5.4."""

    config: Glm54Config
    parallax: Glm54ParallaxConfig
    embedding: torch.Tensor  # [154880, 6144] bf16 (mapped Grace RAM or HBM)
    layers: tuple[Glm54LayerWeights, ...]
    loop_damp_weights: tuple[torch.Tensor, torch.Tensor]  # each [1, 6144] bf16
    loop_damp_biases: tuple[torch.Tensor, torch.Tensor]  # each [1] bf16
    final_norm: torch.Tensor  # [6144] bf16
    lm_head: LinearWeight  # [154880, 6144] MXFP8 or BF16
    inv_freq: torch.Tensor  # [32] fp32
    mrope_axes: torch.Tensor  # [32] int32
    hadamard_128: torch.Tensor  # [128, 128] fp32
    allocated_bytes: int
    global_moe_pools: tuple[Glm54GlobalMoePool, ...] = ()
    mtp: Glm54MtpWeights | None = None
    dflash: object | None = None
    vision: Glm54VisionWeights | None = None
    embedding_host_region: object | None = None
    standalone_storage: object | None = None

    @property
    def global_moe_pool(self) -> Glm54GlobalMoePool | None:
        return self.global_moe_pools[0] if self.global_moe_pools else None

    @property
    def head(self) -> LinearWeight:
        return self.lm_head


def _maybe_quantize_linear(
    w_bf16: torch.Tensor,
    *,
    use_mxfp8: bool,
    use_persistent: bool,
) -> LinearWeight:
    if use_mxfp8:
        return Mxfp8Weight.from_bf16(w_bf16, use_persistent=use_persistent)
    out = w_bf16.contiguous()
    if use_persistent:
        out = persistent_copy(out)
        record_numeric_tensor(out)
    return out


def _quantize_bf16_experts_to_nvfp4(
    up_w: torch.Tensor,
    gate_w: torch.Tensor,
    down_w: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor, np.ndarray, float, float, float, float]:
    """Quantize one BF16 MTP routed expert to NVFP4 block16 + exact ModelOpt scaling factors."""
    # Compute global scales from per-weight amax so FP8 block scales stay inside [0, 448].
    w13_bf = pack_up_gate_block16_pair(up_w.to(device=device, dtype=torch.bfloat16), gate_w.to(device=device, dtype=torch.bfloat16))
    w2_bf = down_w.to(device=device, dtype=torch.bfloat16).contiguous()

    def _quant_mat(mat: torch.Tensor):
        amax = float(mat.abs().max().item())
        gs = max(amax / (6.0 * 448.0), 1e-12)
        gs_inv_t = torch.tensor([1.0 / gs], dtype=torch.float32, device=device)
        q, sf = flashinfer.fp4_quantize(mat, gs_inv_t, sf_vec_size=16, is_sf_swizzled_layout=False)
        return q.view(torch.uint8).cpu(), sf.view(torch.uint8).cpu().numpy(), gs

    w13_q, s13_np, w13_gs = _quant_mat(w13_bf)
    w2_q, s2_np, w2_gs = _quant_mat(w2_bf)
    # Match ModelOpt NVFP4 activation global scale conventions (amax / (6 * 448)) so FP8 E4M3
    # per-16-element activation scales stay in normal range instead of subnormal underflow.
    a1_gs = 16.0 / (6.0 * 448.0)
    a2_gs = 32.0 / (6.0 * 448.0)
    return w13_q, s13_np, w2_q, s2_np, w13_gs, w2_gs, a1_gs, a2_gs


def _pack_layer_csf_only(
    reader: _ShardReader,
    layer_idx: int,
    config: Glm54Config,
    *,
    row_align: int = 65536,
) -> tuple[np.ndarray, int, object]:
    """Pack one NVFP4 MoE layer's 256 expert scales into ``csf_tma_v2`` without loading weights."""
    E = config.n_routed_experts
    prefix = f"{TEXT_PREFIX}.layers.{layer_idx}.mlp.experts"
    scale_shards: set[str] = set()
    for e in range(E):
        for proj in ("up_proj", "gate_proj", "down_proj"):
            k = f"{prefix}.{e}.{proj}.weight_scale"
            if k in reader.weight_map:
                scale_shards.add(reader.weight_map[k])
    shard_handles = {
        s: safe_open(str(reader.snapshot / s), framework="pt", device="cpu").__enter__()
        for s in scale_shards
    }
    s13_list: list[np.ndarray] = [None] * E  # type: ignore[list-item]
    s2_list: list[np.ndarray] = [None] * E  # type: ignore[list-item]
    try:
        def _read_one(e: int) -> None:
            ep = f"{prefix}.{e}"
            up_s = shard_handles[reader.weight_map[f"{ep}.up_proj.weight_scale"]].get_tensor(
                f"{ep}.up_proj.weight_scale"
            ).view(torch.uint8)
            gate_s = shard_handles[reader.weight_map[f"{ep}.gate_proj.weight_scale"]].get_tensor(
                f"{ep}.gate_proj.weight_scale"
            ).view(torch.uint8)
            s13_list[e] = pack_up_gate_block16_pair(up_s, gate_s).numpy()
            s2_list[e] = shard_handles[reader.weight_map[f"{ep}.down_proj.weight_scale"]].get_tensor(
                f"{ep}.down_proj.weight_scale"
            ).view(torch.uint8).numpy()

        host_workers = min(32, os.cpu_count() or 16)
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with ThreadPoolExecutor(max_workers=host_workers) as ex:
                list(ex.map(_read_one, range(E)))
        finally:
            torch.set_num_threads(prev_threads)
    finally:
        for h in shard_handles.values():
            h.__exit__(None, None, None)
    csf_workers = min(32, os.cpu_count() or 16)
    return pack_csf_tma_v2_pair_rows(
        s13_list, None, s2_list, None, bits=4, workers=csf_workers, row_align=row_align
    )


def _moe_quant_scale_tensors(
    w13_gs: np.ndarray,
    w2_gs: np.ndarray,
    a1_arr: np.ndarray,
    a2_arr: np.ndarray,
    quant_format: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Build CuteDSL scales without mixing static activation scales into dynamic 4-over-6."""
    if quant_format == "nvfp4_static":
        a1_scalar = float(a1_arr[0])
        return (
            torch.from_numpy(w13_gs * a1_scalar),
            torch.from_numpy(w2_gs * a2_arr),
            torch.from_numpy(1.0 / np.maximum(a2_arr, 1e-12)),
            torch.tensor([1.0 / max(a1_scalar, 1e-12)], dtype=torch.float32),
        )
    if quant_format == "nvfp4":
        return (
            torch.from_numpy(w13_gs),
            torch.from_numpy(w2_gs),
            None,
            torch.tensor([NVFP4_4O6_GSCALE_INV], dtype=torch.float32),
        )
    raise ValueError(f"unsupported GLM-5.4 MoE quant_format={quant_format!r}")


def load_glm54_moe_layer_experts(
    *,
    reader: _ShardReader,
    layer_idx: int,
    config: Glm54Config,
    placement: ExpertPlacement,
    storage,
    device: torch.device,
    mover_layer_idx: int = -1,
    use_persistent: bool = False,
    from_bf16: bool = False,
    global_pool: Glm54GlobalMoePool | None = None,
    global_slot_assignments: tuple[tuple[int, int], ...] | None = None,
    prepacked_csf: tuple[np.ndarray, int, object] | None = None,
    quant_format: str = "nvfp4_static",
) -> CuteDslLayerWeights:
    """Load one GLM-5.4 256-expert layer into 4-bit inline ``csf_tma_v2`` ``CuteDslLayerWeights``."""
    E = config.n_routed_experts
    H = config.hidden_size
    I = config.moe_intermediate_size
    prefix = f"{TEXT_PREFIX}.layers.{layer_idx}.mlp.experts"
    is_full_hbm = len(placement.host) == 0 and len(placement.hbm) == E
    use_global = global_pool is not None and not is_full_hbm
    hbm_experts = placement.hbm
    layer_hbm_slots = (
        E
        if is_full_hbm
        else (global_pool.total_slots if use_global else len(hbm_experts) + 2)
    )

    # Collect distinct shard files touched by this layer
    layer_shards: set[str] = set()
    for e in range(E):
        for proj in ("up_proj", "gate_proj", "down_proj"):
            sufs = (".weight", ".weight_scale_2", ".input_scale") if prepacked_csf is not None else (
                ".weight", ".weight_scale", ".weight_scale_2", ".input_scale"
            )
            for suf in sufs:
                k = f"{prefix}.{e}.{proj}{suf}"
                if k in reader.weight_map:
                    layer_shards.add(reader.weight_map[k])
    shard_handles = {
        s: safe_open(str(reader.snapshot / s), framework="pt", device="cpu").__enter__()
        for s in layer_shards
    }

    def get_t(name: str) -> torch.Tensor:
        return shard_handles[reader.weight_map[name]].get_tensor(name)

    w13_cpu = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8)
    w2_cpu = torch.empty((E, H, I // 2), dtype=torch.uint8)
    w13_gs = np.empty((E,), dtype=np.float32)
    w2_gs = np.empty((E,), dtype=np.float32)
    a1_arr = np.empty((E,), dtype=np.float32)
    a2_arr = np.empty((E,), dtype=np.float32)
    s13_list: list[np.ndarray] = [None] * E  # type: ignore[list-item]
    s2_list: list[np.ndarray] = [None] * E  # type: ignore[list-item]

    try:
        if from_bf16:
            for e in range(E):
                ep = f"{prefix}.{e}"
                w13_q, s13_np, w2_q, s2_np, g13, g2, a1, a2 = _quantize_bf16_experts_to_nvfp4(
                    get_t(f"{ep}.up_proj.weight"),
                    get_t(f"{ep}.gate_proj.weight"),
                    get_t(f"{ep}.down_proj.weight"),
                    device,
                )
                w13_cpu[e].copy_(w13_q)
                w2_cpu[e].copy_(w2_q)
                s13_list[e] = s13_np
                s2_list[e] = s2_np
                w13_gs[e] = g13
                w2_gs[e] = g2
                a1_arr[e] = a1
                a2_arr[e] = a2
        else:
            def _load_one(
                e: int,
                _w13=w13_cpu,
                _w2=w2_cpu,
                _s13=s13_list,
                _s2=s2_list,
            ):
                ep = f"{prefix}.{e}"
                up_w = get_t(f"{ep}.up_proj.weight").view(torch.uint8)
                gate_w = get_t(f"{ep}.gate_proj.weight").view(torch.uint8)
                _w13[e].copy_(pack_up_gate_block16_pair(up_w, gate_w))
                _w2[e].copy_(get_t(f"{ep}.down_proj.weight").view(torch.uint8))

                if prepacked_csf is None:
                    up_s = get_t(f"{ep}.up_proj.weight_scale").view(torch.uint8)
                    gate_s = get_t(f"{ep}.gate_proj.weight_scale").view(torch.uint8)
                    _s13[e] = pack_up_gate_block16_pair(up_s, gate_s).numpy()
                    _s2[e] = get_t(f"{ep}.down_proj.weight_scale").view(torch.uint8).numpy()

                w13_gs[e] = float(get_t(f"{ep}.up_proj.weight_scale_2").item())
                w2_gs[e] = float(get_t(f"{ep}.down_proj.weight_scale_2").item())
                a1_arr[e] = float(get_t(f"{ep}.up_proj.input_scale").item())
                a2_arr[e] = float(get_t(f"{ep}.down_proj.input_scale").item())

            host_workers = min(32, os.cpu_count() or 16)
            prev_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                with ThreadPoolExecutor(max_workers=host_workers) as pool_ex:
                    list(pool_ex.map(_load_one, range(E)))
            finally:
                torch.set_num_threads(prev_threads)
    finally:
        for h in shard_handles.values():
            h.__exit__(None, None, None)

    # Lossless 4-bit inline csf_tma_v2 scale compression (64 KiB aligned for global elastic bands, 256 B otherwise)
    if prepacked_csf is not None:
        csf_np, csf_row_bytes, csf_layout = prepacked_csf
    else:
        csf_workers = min(32, os.cpu_count() or 16)
        csf_np, csf_row_bytes, csf_layout = pack_csf_tma_v2_pair_rows(
            s13_list, None, s2_list, None, bits=4, workers=csf_workers, row_align=65536 if use_global else 256
        )
    del s13_list, s2_list

    target_csf_bytes = global_pool.csf_row_bytes if use_global else csf_row_bytes
    if target_csf_bytes < csf_row_bytes:
        raise ValueError(f"global_pool csf_row_bytes={target_csf_bytes} < layer {layer_idx} csf_row_bytes={csf_row_bytes}")
    if target_csf_bytes > csf_row_bytes:
        padded = np.zeros((E, target_csf_bytes), dtype=np.uint8)
        padded[:, :csf_row_bytes] = csf_np
        csf_np = padded
        csf_row_bytes = target_csf_bytes
    csf_cpu = torch.from_numpy(csf_np)

    # Static ModelOpt folds activation scales into weights; dynamic 4-over-6 uses weight-only scales.
    w13_alpha_cpu, w2_alpha_cpu, w13_norm_const_cpu, gscale_inv_cpu = _moe_quant_scale_tensors(
        w13_gs, w2_gs, a1_arr, a2_arr, quant_format
    )

    def _alloc_dev(shape, dtype):
        t = persistent_zeros(shape, dtype=dtype, device=device) if use_persistent else torch.empty(shape, dtype=dtype, device=device)
        if use_persistent:
            record_numeric_tensor(t)
        return t

    def _copy_dev(t_cpu: torch.Tensor) -> torch.Tensor:
        out = t_cpu.to(device=device).contiguous()
        if use_persistent:
            out = persistent_copy(out)
            record_numeric_tensor(out)
        return out

    if is_full_hbm:
        w13_hbm = _copy_dev(w13_cpu)
        w2_hbm = _copy_dev(w2_cpu)
        csf_hbm = _copy_dev(csf_cpu)
        host_tier = None
        tier_slot_map = _copy_dev(torch.arange(E, dtype=torch.int32))
    elif use_global:
        assert global_pool is not None and global_slot_assignments is not None
        host_tier = CuteDslDynamicHostTier(
            quant_format=quant_format,
            num_experts=E,
            hidden_size=H,
            intermediate_size=I,
            hbm_slots=global_pool.total_slots,
            csf_row_bytes=csf_row_bytes,
            initial_hbm_experts=hbm_experts,
            storage=storage,
            name=f"layer{layer_idx}.experts",
            num_host_experts=E,
            shared_slot_owner=global_pool.slot_owner,
            initial_slot_assignments=global_slot_assignments,
            mover_layer_idx=mover_layer_idx,
        )
        host_tier.w13_host.copy_(w13_cpu)
        host_tier.w2_host.copy_(w2_cpu)
        host_tier.csf_host.copy_(csf_cpu)

        w13_hbm = global_pool.w13_hbm
        w2_hbm = global_pool.w2_hbm
        csf_hbm = global_pool.csf_hbm
        if global_slot_assignments:
            src_idx = torch.tensor([e for e, _ in global_slot_assignments], dtype=torch.long)
            dst_idx = torch.tensor([s for _, s in global_slot_assignments], dtype=torch.long, device=device)
            w13_hbm.index_copy_(0, dst_idx, w13_cpu[src_idx].to(device=device, non_blocking=True))
            w2_hbm.index_copy_(0, dst_idx, w2_cpu[src_idx].to(device=device, non_blocking=True))
            csf_hbm.index_copy_(0, dst_idx, csf_cpu[src_idx].to(device=device, non_blocking=True))
        tier_slot_map = None
    else:
        host_tier = CuteDslDynamicHostTier(
            quant_format=quant_format,
            num_experts=E,
            hidden_size=H,
            intermediate_size=I,
            hbm_slots=layer_hbm_slots,
            csf_row_bytes=csf_row_bytes,
            initial_hbm_experts=hbm_experts,
            storage=storage,
            name=f"layer{layer_idx}.experts",
            num_host_experts=E,
        )
        host_tier.w13_host.copy_(w13_cpu)
        host_tier.w2_host.copy_(w2_cpu)
        host_tier.csf_host.copy_(csf_cpu)

        hot_idx = torch.tensor(list(hbm_experts), dtype=torch.long)
        w13_hbm = _alloc_dev((layer_hbm_slots, 2 * I, H // 2), torch.uint8)
        w2_hbm = _alloc_dev((layer_hbm_slots, H, I // 2), torch.uint8)
        csf_hbm = _alloc_dev((layer_hbm_slots, csf_row_bytes), torch.uint8)
        w13_hbm[: len(hbm_experts)].copy_(w13_cpu[hot_idx], non_blocking=True)
        w2_hbm[: len(hbm_experts)].copy_(w2_cpu[hot_idx], non_blocking=True)
        csf_hbm[: len(hbm_experts)].copy_(csf_cpu[hot_idx], non_blocking=True)
        tier_slot_map = None

    del w13_cpu, w2_cpu, csf_cpu, csf_np

    return CuteDslLayerWeights(
        layer_idx=layer_idx,
        quant_format=quant_format,
        num_experts=E,
        hbm_slots=layer_hbm_slots,
        hidden_size=H,
        intermediate_size=I,
        w13_hbm=w13_hbm,
        w2_hbm=w2_hbm,
        csf_hbm=csf_hbm,
        csf_row_bytes=csf_row_bytes,
        csf_layout=csf_layout,
        w13_alpha_all=_copy_dev(w13_alpha_cpu),
        w2_alpha_all=_copy_dev(w2_alpha_cpu),
        w13_norm_const_all=None if w13_norm_const_cpu is None else _copy_dev(w13_norm_const_cpu),
        gscale_inv=_copy_dev(gscale_inv_cpu),
        host_tier=host_tier,
        tier_slot_map=tier_slot_map,
        mover_layer_idx=-1 if is_full_hbm else mover_layer_idx,
        situ_beta=None,
        situ_linear_beta=None,
    )


def _load_attention_weights(
    reader: _ShardReader,
    prefix: str,
    config: Glm54Config,
    *,
    is_full_indexer: bool,
    device: torch.device,
    use_mxfp8: bool,
    use_persistent: bool,
) -> Glm54AttentionWeights:
    a = f"{prefix}.self_attn"

    def _load_dev(name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        out = reader.tensor(name).to(device=device, dtype=dtype).contiguous()
        if use_persistent:
            out = persistent_copy(out)
            record_numeric_tensor(out)
        return out

    q_a = reader.tensor(f"{a}.q_a_proj.weight").to(device=device, dtype=torch.bfloat16)
    kv_a = reader.tensor(f"{a}.kv_a_proj_with_mqa.weight").to(device=device, dtype=torch.bfloat16)
    if is_full_indexer:
        wk = reader.tensor(f"{a}.indexer.wk.weight").to(device=device, dtype=torch.bfloat16)
        qkv_a_cat = torch.cat((q_a, kv_a, wk), dim=0)
        del wk
    else:
        qkv_a_cat = torch.cat((q_a, kv_a), dim=0)
    del q_a, kv_a
    qkv_a_w = _maybe_quantize_linear(qkv_a_cat, use_mxfp8=use_mxfp8, use_persistent=use_persistent)
    del qkv_a_cat

    q_b_bf = reader.tensor(f"{a}.q_b_proj.weight").to(device=device, dtype=torch.bfloat16)
    q_b_w = _maybe_quantize_linear(q_b_bf, use_mxfp8=use_mxfp8, use_persistent=use_persistent)
    del q_b_bf

    # Split kv_b_proj [H * (192 + 256), 512] into absorb w_uk [H, 192, 512] and expand w_uv [H, 512, 256].
    kv_b = reader.tensor(f"{a}.kv_b_proj.weight").to(device=device, dtype=torch.bfloat16)
    kv_b_h = kv_b.view(config.num_attention_heads, config.qk_nope_head_dim + config.v_head_dim, config.kv_lora_rank)
    w_uk = kv_b_h[:, : config.qk_nope_head_dim, :].contiguous()
    w_uv = kv_b_h[:, config.qk_nope_head_dim :, :].transpose(1, 2).contiguous()
    del kv_b, kv_b_h
    if use_persistent:
        w_uk = persistent_copy(w_uk)
        w_uv = persistent_copy(w_uv)
        record_numeric_tensor(w_uk)
        record_numeric_tensor(w_uv)

    o_bf = reader.tensor(f"{a}.o_proj.weight").to(device=device, dtype=torch.bfloat16)
    o_w = _maybe_quantize_linear(o_bf, use_mxfp8=use_mxfp8, use_persistent=use_persistent)
    del o_bf

    idx_wq_b = idx_kn_w = idx_kn_b = idx_wp = None
    if is_full_indexer:
        idx_wq_b = _load_dev(f"{a}.indexer.wq_b.weight", torch.bfloat16)
        idx_kn_w = _load_dev(f"{a}.indexer.k_norm.weight", torch.float32)
        idx_kn_b = _load_dev(f"{a}.indexer.k_norm.bias", torch.float32)
        idx_wp = _load_dev(f"{a}.indexer.weights_proj.weight", torch.bfloat16)

    return Glm54AttentionWeights(
        is_full_indexer=is_full_indexer,
        q_norm=_load_dev(f"{a}.q_a_layernorm.weight", torch.bfloat16),
        kv_norm=_load_dev(f"{a}.kv_a_layernorm.weight", torch.bfloat16),
        qkv_a=qkv_a_w,
        q_b=q_b_w,
        w_uk=w_uk,
        w_uv=w_uv,
        o_proj=o_w,
        idx_wq_b=idx_wq_b,
        idx_k_norm_w=idx_kn_w,
        idx_k_norm_b=idx_kn_b,
        idx_weights_proj=idx_wp,
    )


def _load_swiglu_weights(
    reader: _ShardReader,
    prefix: str,
    *,
    device: torch.device,
    use_mxfp8: bool,
    use_persistent: bool,
) -> Glm54SwiGluWeights:
    gate = reader.tensor(f"{prefix}.gate_proj.weight").to(device=device, dtype=torch.bfloat16)
    up = reader.tensor(f"{prefix}.up_proj.weight").to(device=device, dtype=torch.bfloat16)
    inter = int(gate.shape[0])
    gate_up = torch.cat((gate, up), dim=0)
    del gate, up
    gu_w = _maybe_quantize_linear(gate_up, use_mxfp8=use_mxfp8, use_persistent=use_persistent)
    del gate_up
    down_bf = reader.tensor(f"{prefix}.down_proj.weight").to(device=device, dtype=torch.bfloat16)
    down_w = _maybe_quantize_linear(down_bf, use_mxfp8=use_mxfp8, use_persistent=use_persistent)
    del down_bf
    return Glm54SwiGluWeights(gate_up=gu_w, down=down_w, intermediate_size=inter)


def load_glm54_weights(
    snapshot: Path | str,
    device: torch.device | str,
    *,
    parallax: Glm54ParallaxConfig | None = None,
    storage=None,
    load_mtp: bool = True,
    load_dflash: bool = False,
    dflash_snapshot: Path | str | None = None,
    load_vision: bool = True,
    layer_indices: tuple[int, ...] | None = None,
    use_persistent: bool = False,
    progress=None,
) -> Glm54ModelWeights:
    """Load GLM-5.4 weights onto GB300 SM103 + mapped Grace HOST RAM."""
    snapshot = Path(snapshot).resolve()
    dev = torch.device(device)
    config = Glm54Config.load(snapshot)
    parallax = parallax or Glm54ParallaxConfig()
    standalone_storage = None
    if storage is None:
        standalone_storage = _StandaloneMappedStorage(dev)
        storage = standalone_storage

    before = allocated_tensor_bytes(dev)
    reader = _ShardReader(snapshot)
    target_layers = tuple(range(config.num_hidden_layers)) if layer_indices is None else tuple(int(i) for i in layer_indices)

    def _load_dev(name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        out = reader.tensor(name).to(device=dev, dtype=dtype).contiguous()
        if use_persistent:
            out = persistent_copy(out)
            record_numeric_tensor(out)
        return out

    embed_host_region = None
    try:
        # 1. Token embeddings (mapped Grace HOST RAM by default to save 1.77 GiB VRAM)
        if parallax.host_embed_tokens:
            embed_host_region = storage.host_allocate(
                "model.language_model.embed_tokens",
                (config.vocab_size * config.hidden_size,),
                torch.bfloat16,
            )
            embed_hv = embed_host_region.host_view.view(config.vocab_size, config.hidden_size)
            embed_hv.copy_(reader.tensor(f"{TEXT_PREFIX}.embed_tokens.weight").to(dtype=torch.bfloat16))
            embedding = embed_host_region.device_view.view(config.vocab_size, config.hidden_size)
            if use_persistent:
                record_numeric_tensor(embedding)
        else:
            embedding = _load_dev(f"{TEXT_PREFIX}.embed_tokens.weight", torch.bfloat16)

        # 2. Final norm, LM head, and top-level LoopLM damp gates (no model.language_model prefix!)
        final_norm = _load_dev(f"{TEXT_PREFIX}.norm.weight", torch.bfloat16)
        lm_head_bf = reader.tensor("lm_head.weight").to(device=dev, dtype=torch.bfloat16)
        lm_head = _maybe_quantize_linear(lm_head_bf, use_mxfp8=parallax.mxfp8_lm_head, use_persistent=use_persistent)
        del lm_head_bf

        damp_w0 = _load_dev("loop_region_gate_1_0.weight", torch.bfloat16)
        damp_b0 = _load_dev("loop_region_gate_1_0.bias", torch.bfloat16)
        damp_w1 = _load_dev("loop_region_gate_1_1.weight", torch.bfloat16)
        damp_b1 = _load_dev("loop_region_gate_1_1.bias", torch.bfloat16)

        # 3. Collect router correction biases across target MoE layers for 2x-weighted Knapsack placement
        router_biases: dict[int, torch.Tensor] = {}
        for idx in target_layers:
            if config.is_moe_layer(idx):
                router_biases[idx] = reader.tensor(
                    f"{TEXT_PREFIX}.layers.{idx}.mlp.gate.e_score_correction_bias"
                ).float()
        # In global elastic pool mode, reserve one shared spare block instead of per-layer spares.
        plan_budget = parallax.total_hbm_expert_slots
        plan_spares = parallax.spare_slots
        if parallax.global_pool and router_biases:
            max_all = len(router_biases) * config.n_routed_experts
            if plan_budget < max_all:
                res_spares = min(parallax.elastic_reserved_spares, max(2, plan_budget // 8))
                plan_budget = max(1, plan_budget - res_spares)
                plan_spares = 0
        placements = plan_glm54_expert_placements(
            config,
            router_biases,
            total_hbm_expert_slots=plan_budget,
            spare_slots=plan_spares,
            min_slots_per_layer=parallax.min_slots_per_dynamic_layer,
            pin_loop_layers=parallax.pin_loop_layers,
            global_pool=parallax.global_pool,
        )

        # 3b. When global_pool is active, partition dynamic layers across 1..N global elastic
        # pools so each pool stays below CoreStorage.MAX_PERSISTENT_ARENA_BYTES (32 GiB) and
        # each exported shard stays well below 64 GB while respecting total_hbm_expert_slots exactly.
        dyn_layer_indices = [
            idx for idx in target_layers if config.is_moe_layer(idx) and len(placements[idx].host) > 0
        ]
        global_moe_pools: list[Glm54GlobalMoePool] = []
        layer_to_global_pool: dict[int, Glm54GlobalMoePool] = {}
        dyn_csf_cache: dict[int, tuple[np.ndarray, int, object]] = {}
        dyn_slot_assignments: dict[int, tuple[tuple[int, int], ...]] = {}
        if parallax.global_pool and dyn_layer_indices:
            for idx in dyn_layer_indices:
                dyn_csf_cache[idx] = _pack_layer_csf_only(reader, idx, config, row_align=65536)
            global_csf_bytes = max(rb for _, rb, _ in dyn_csf_cache.values())
            n_pinned_layers = sum(
                1 for idx in target_layers if config.is_moe_layer(idx) and len(placements[idx].host) == 0
            )
            dyn_slot_budget = max(
                len(dyn_layer_indices) + 2,
                int(parallax.total_hbm_expert_slots) - n_pinned_layers * config.n_routed_experts,
            )
            gran = max(1, int(parallax.elastic_slot_granularity))
            max_per_pool = max(gran, int(parallax.max_slots_per_global_pool))
            n_pools = 1
            while (dyn_slot_budget + n_pools - 1) // n_pools > max_per_pool and n_pools < len(dyn_layer_indices):
                n_pools += 1

            # Partition dynamic layers into n_pools contiguous groups; for 2 pools spanning prelude
            # and coda, split cleanly at the loop boundary (L3..25 vs L54..77).
            pool_groups: list[list[int]] = []
            if n_pools == 2:
                pre_grp = [idx for idx in dyn_layer_indices if idx < config.loop_start]
                coda_grp = [idx for idx in dyn_layer_indices if idx >= config.loop_start]
                if pre_grp and coda_grp:
                    pool_groups = [pre_grp, coda_grp]
            if not pool_groups:
                base_n = len(dyn_layer_indices) // n_pools
                rem_n = len(dyn_layer_indices) % n_pools
                pos = 0
                for p_i in range(n_pools):
                    cnt = base_n + (1 if p_i < rem_n else 0)
                    pool_groups.append(dyn_layer_indices[pos : pos + cnt])
                    pos += cnt

            per_pool_budget = dyn_slot_budget // len(pool_groups)
            if gran > 1 and per_pool_budget >= gran:
                pool_total_slots = (per_pool_budget // gran) * gran
            else:
                pool_total_slots = max(2, per_pool_budget)
            res_spares = min(parallax.elastic_reserved_spares, max(2, pool_total_slots // 8))
            active_cap_per_pool = max(1, pool_total_slots - res_spares)
            min_res = min(parallax.min_resident_slots, config.n_routed_experts)
            max_grp_layers = max(len(grp) for grp in pool_groups)
            raw_base = max_grp_layers * min_res + res_spares
            if gran > 1 and pool_total_slots >= gran:
                base_slots = min(pool_total_slots, ((raw_base + gran - 1) // gran) * gran)
            else:
                base_slots = min(pool_total_slots, raw_base)

            def _alloc_pool(shape, dtype):
                return persistent_zeros(shape, dtype=dtype, device=dev) if use_persistent else torch.empty(shape, dtype=dtype, device=dev)

            for grp in pool_groups:
                w13_global = _alloc_pool((pool_total_slots, 2 * config.moe_intermediate_size, config.hidden_size // 2), torch.uint8)
                w2_global = _alloc_pool((pool_total_slots, config.hidden_size, config.moe_intermediate_size // 2), torch.uint8)
                csf_global = _alloc_pool((pool_total_slots, global_csf_bytes), torch.uint8)
                slot_owner_global = persistent_copy(
                    torch.full((pool_total_slots,), -1, dtype=torch.int32, device=dev)
                )
                record_numeric_tensor(slot_owner_global)

                gp = Glm54GlobalMoePool(
                    w13_hbm=w13_global,
                    w2_hbm=w2_global,
                    csf_hbm=csf_global,
                    slot_owner=slot_owner_global,
                    total_slots=pool_total_slots,
                    base_slots=base_slots,
                    slot_granularity=gran,
                    reserved_spares=res_spares,
                    csf_row_bytes=global_csf_bytes,
                    layer_indices=tuple(grp),
                )
                global_moe_pools.append(gp)
                # Distribute active_cap_per_pool evenly across this pool's layers for initial seed.
                n_g = len(grp)
                base_k = min(config.n_routed_experts - 1, active_cap_per_pool // n_g)
                rem_k = max(0, active_cap_per_pool - base_k * n_g)
                cursor = 0
                for g_pos, idx in enumerate(grp):
                    layer_to_global_pool[idx] = gp
                    k_i = min(config.n_routed_experts - 1, base_k + (1 if g_pos < rem_k else 0))
                    order = torch.argsort(router_biases[idx].detach().cpu().float(), descending=True).tolist()
                    hbm_exps = tuple(sorted(int(e) for e in order[:k_i]))
                    host_exps = tuple(sorted(int(e) for e in order[k_i:]))
                    placements[idx] = ExpertPlacement(
                        experts=config.n_routed_experts,
                        host=host_exps,
                        hbm=hbm_exps,
                    )
                    dyn_slot_assignments[idx] = tuple((int(e), cursor + i) for i, e in enumerate(hbm_exps))
                    cursor += len(hbm_exps)
                assert cursor + res_spares <= pool_total_slots

        # 4. Load physical decoder layers
        layers: list[Glm54LayerWeights] = []
        mover_idx = 0
        for idx in target_layers:
            t0 = time.monotonic()
            prefix = f"{TEXT_PREFIX}.layers.{idx}"
            attn = _load_attention_weights(
                reader,
                prefix,
                config,
                is_full_indexer=config.is_full_indexer(idx),
                device=dev,
                use_mxfp8=parallax.mxfp8_dense,
                use_persistent=use_persistent,
            )
            in_norm = _load_dev(f"{prefix}.input_layernorm.weight", torch.bfloat16)
            post_norm = _load_dev(f"{prefix}.post_attention_layernorm.weight", torch.bfloat16)

            if config.is_moe_layer(idx):
                pl = placements[idx]
                is_full = len(pl.host) == 0
                l_mover = -1 if is_full else mover_idx
                if not is_full:
                    mover_idx += 1
                experts = load_glm54_moe_layer_experts(
                    reader=reader,
                    layer_idx=idx,
                    config=config,
                    placement=pl,
                    storage=storage,
                    device=dev,
                    mover_layer_idx=l_mover,
                    use_persistent=use_persistent,
                    from_bf16=False,
                    quant_format=parallax.moe_quant_format,
                    global_pool=None if is_full else layer_to_global_pool.get(idx),
                    global_slot_assignments=None if is_full else dyn_slot_assignments.get(idx),
                    prepacked_csf=dyn_csf_cache.pop(idx, None),
                )
                shared_mlp = _load_swiglu_weights(
                    reader,
                    f"{prefix}.mlp.shared_experts",
                    device=dev,
                    use_mxfp8=parallax.mxfp8_shared_dense,
                    use_persistent=use_persistent,
                )
                router_w = _load_dev(f"{prefix}.mlp.gate.weight", torch.bfloat16)
                corr = router_biases[idx].to(device=dev, dtype=torch.float32).contiguous()
                if use_persistent:
                    corr = persistent_copy(corr)
                    record_numeric_tensor(corr)
                warm_order = None
                if not is_full:
                    order_idx = torch.argsort(router_biases[idx], descending=True).to(device=dev, dtype=torch.int32).contiguous()
                    warm_order = persistent_copy(order_idx) if use_persistent else order_idx
                    if use_persistent:
                        record_numeric_tensor(warm_order)
                layers.append(
                    Glm54LayerWeights(
                        layer_idx=idx,
                        input_norm=in_norm,
                        post_attn_norm=post_norm,
                        attention=attn,
                        shared_mlp=shared_mlp,
                        experts=experts,
                        router=router_w,
                        correction=corr,
                        warm_order=warm_order,
                    )
                )
            else:
                dense_mlp = _load_swiglu_weights(
                    reader,
                    f"{prefix}.mlp",
                    device=dev,
                    use_mxfp8=parallax.mxfp8_shared_dense,
                    use_persistent=use_persistent,
                )
                layers.append(
                    Glm54LayerWeights(
                        layer_idx=idx,
                        input_norm=in_norm,
                        post_attn_norm=post_norm,
                        attention=attn,
                        dense_mlp=dense_mlp,
                    )
                )

            if progress is not None and (idx == target_layers[0] or (idx + 1) % 10 == 0 or idx == target_layers[-1]):
                tag = "dense" if not config.is_moe_layer(idx) else (
                    "FULL-256" if layers[-1].experts.is_full_hbm else f"dyn-{layers[-1].experts.hbm_slots}"
                )
                progress(f"Loaded GLM-5.4 layer {idx}/{config.num_hidden_layers - 1} ({tag}, {time.monotonic() - t0:.1f}s)")

        # 5. Load MTP Layer 78 (100% HBM inline-4-bit-CSF, quantized from BF16 at load time)
        mtp_weights = None
        mtp_idx = config.num_hidden_layers
        if load_mtp and reader.has(f"{TEXT_PREFIX}.layers.{mtp_idx}.eh_proj.weight"):
            t_mtp = time.monotonic()
            mp = f"{TEXT_PREFIX}.layers.{mtp_idx}"
            enorm = _load_dev(f"{mp}.enorm.weight", torch.bfloat16)
            hnorm = _load_dev(f"{mp}.hnorm.weight", torch.bfloat16)
            eh_bf = reader.tensor(f"{mp}.eh_proj.weight").to(device=dev, dtype=torch.bfloat16)
            eh_proj = _maybe_quantize_linear(eh_bf, use_mxfp8=parallax.mxfp8_dense, use_persistent=use_persistent)
            del eh_bf
            shared_head_norm = _load_dev(f"{mp}.shared_head.norm.weight", torch.bfloat16)
            mtp_attn = _load_attention_weights(
                reader,
                mp,
                config,
                is_full_indexer=True,
                device=dev,
                use_mxfp8=parallax.mxfp8_dense,
                use_persistent=use_persistent,
            )
            mtp_shared = _load_swiglu_weights(
                reader,
                f"{mp}.mlp.shared_experts",
                device=dev,
                use_mxfp8=parallax.mxfp8_shared_dense,
                use_persistent=use_persistent,
            )
            mtp_full_pl = ExpertPlacement(
                experts=config.n_routed_experts,
                host=(),
                hbm=tuple(range(config.n_routed_experts)),
            )
            mtp_experts = load_glm54_moe_layer_experts(
                reader=reader,
                layer_idx=mtp_idx,
                config=config,
                placement=mtp_full_pl,
                storage=storage,
                device=dev,
                mover_layer_idx=-1,
                use_persistent=use_persistent,
                from_bf16=parallax.quantize_mtp_experts_nvfp4,
                quant_format=parallax.moe_quant_format,
            )
            mtp_layer = Glm54LayerWeights(
                layer_idx=mtp_idx,
                input_norm=_load_dev(f"{mp}.input_layernorm.weight", torch.bfloat16),
                post_attn_norm=_load_dev(f"{mp}.post_attention_layernorm.weight", torch.bfloat16),
                attention=mtp_attn,
                shared_mlp=mtp_shared,
                experts=mtp_experts,
                router=_load_dev(f"{mp}.mlp.gate.weight", torch.bfloat16),
                correction=_load_dev(f"{mp}.mlp.gate.e_score_correction_bias", torch.float32),
            )
            mtp_weights = Glm54MtpWeights(
                enorm=enorm,
                hnorm=hnorm,
                eh_proj=eh_proj,
                layer=mtp_layer,
                shared_head_norm=shared_head_norm,
            )
            if progress is not None:
                progress(f"Loaded GLM-5.4 MTP layer 78 (NVFP4 inline-CSF 100% HBM, {time.monotonic() - t_mtp:.1f}s)")

        # 5b. Optional SM103-native DFlash2 draft model (~2.02 GiB MXFP8; mutually exclusive with MTP-78)
        dflash_weights = None
        if load_dflash:
            from .dflash import Glm54DFlash2Weights

            if dflash_snapshot is None:
                raise ValueError("--speculative-method dflash2 requires --draft-snapshot PATH")
            dflash_path = Path(dflash_snapshot).expanduser()
            if not dflash_path.is_dir():
                raise ValueError(f"--draft-snapshot directory does not exist: {dflash_path}")
            dflash_weights = Glm54DFlash2Weights.load(
                dflash_path,
                config,
                dev,
                use_mxfp8=parallax.mxfp8_dense,
                use_persistent=use_persistent,
                progress=progress,
            )

        # 6. Load 24L BF16 Vision tower (images + video intact; 2D matrices in Grace HOST RAM by default)
        vision_weights = None
        if load_vision and config.has_vision and reader.has("model.visual.patch_embed.proj.weight"):
            t_vis = time.monotonic()
            vision_weights = Glm54VisionWeights.from_checkpoint_dir(
                snapshot,
                device=dev,
                use_persistent=use_persistent,
                host_storage=storage if parallax.host_vision else None,
            )
            if progress is not None:
                loc = "mapped Grace HOST RAM" if parallax.host_vision else "GPU HBM"
                progress(f"Loaded GLM-5.4 24L BF16 vision tower ({loc}, {time.monotonic() - t_vis:.1f}s)")
    finally:
        reader.close()

    inv_freq, mrope_axes = make_glm54_rope_tables(dev, rope_theta=config.rope_theta, mrope_section=config.mrope_section)
    hadamard_128 = make_hadamard_matrix_128(dev)
    if use_persistent:
        inv_freq = persistent_copy(inv_freq)
        mrope_axes = persistent_copy(mrope_axes)
        hadamard_128 = persistent_copy(hadamard_128)
        for t in (inv_freq, mrope_axes, hadamard_128):
            record_numeric_tensor(t)

    return Glm54ModelWeights(
        config=config,
        parallax=parallax,
        embedding=embedding,
        layers=tuple(layers),
        loop_damp_weights=(damp_w0, damp_w1),
        loop_damp_biases=(damp_b0, damp_b1),
        final_norm=final_norm,
        lm_head=lm_head,
        inv_freq=inv_freq,
        mrope_axes=mrope_axes,
        hadamard_128=hadamard_128,
        allocated_bytes=allocated_tensor_bytes(dev) - before,
        global_moe_pools=tuple(global_moe_pools),
        mtp=mtp_weights,
        dflash=dflash_weights,
        vision=vision_weights,
        embedding_host_region=embed_host_region,
        standalone_storage=standalone_storage,
    )


def calibrate_glm54_shadow_heads(
    pre_mla_normed: dict[int, torch.Tensor],
    post_mla_normed: dict[int, torch.Tensor],
    layers: tuple[Glm54LayerWeights, ...],
    *,
    ridge_lambda: float = 50.0,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Fit folded single-GEMV residual-ridge shadow router heads for dynamic GLM-5.4 MoE layers.

    Given calibration samples ``pre_mla_normed[l] = RMSNorm(h_pre_mla, post_attn_norm)`` and
    ``post_mla_normed[l] = RMSNorm(h_post_mla, post_attn_norm)``, returns ``{layer_idx: (W_eff, b_eff)}``.
    """
    calibrated: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer in layers:
        idx = layer.layer_idx
        if layer.experts is None or layer.experts.is_full_hbm or layer.router is None:
            continue
        if idx not in pre_mla_normed or idx not in post_mla_normed:
            continue
        w_eff, b_eff = fit_residual_ridge_shadow_head(
            pre_mla_normed[idx],
            post_mla_normed[idx],
            layer.router,
            ridge_lambda=ridge_lambda,
        )
        calibrated[idx] = (w_eff, b_eff.to(dtype=torch.bfloat16).contiguous())
    return calibrated
