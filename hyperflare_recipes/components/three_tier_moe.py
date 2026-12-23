# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two-tier GB300 SM103 HBM + Grace LPDDR5X C2C NVFP4 routed MoE for single-GPU TP1 Parallax.

* **Tier 1 (GB300 HBM)**: ``TrtllmNvfp4Experts`` (W4A4, ``shared_input_scale=True``).
* **Tier 3 (Grace LPDDR5X C2C)**: ``CoreStorage.host_allocate(..., shared=False)`` holding
  preformatted ``TrtllmNvfp4Experts`` (``MajorK + F8_128x4``) for movable + cold experts
  (or ``CuteW4A16Experts`` fallback for uncalibrated BF16 L=78 MTP checkpoints).
  - Decode / verification (``M <= 64``): standalone SM103 NVFP4 MegaMoE reading HBM and
    Grace C2C directly via 128 B/row TMA (or ``PreparedTrtllmTierRunner`` when disabled).
  - Prefill (``M > 64``): 1-buffer selective pre-attention TMA stager (``ParallaxPrefillStager``)
    overlapping 8-SM mover staging with MLA attention.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.handle_registry import WeakHandleRegistry
from hyperflare_recipes.components.sm103_nvfp4_csf_moe import PreparedTrtllmTierRunner
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

DEFAULT_TP1_PARALLAX_COUNTS = (134, 0, 122)  # Single-GPU GB300 TP1 Parallax: 134 HBM + 122 Grace C2C
# DFlash2 adds ~4.58 GiB BF16 draft weights (vs 2.95 GiB L=78 MTP) + 24 MiB/row context rings;
# shifting 4 routed experts/layer to Grace C2C (~5.85 GiB net HBM relief) fits max_concurrency=16 on 256 GiB GB300.
DEFAULT_TP1_PARALLAX_DFLASH2_COUNTS = (130, 0, 126)
DECODE_DIRECT_C2C_MAX_TOKENS = 64


def _trtllm_max_tokens_for_experts(num_experts: int) -> int:
    """FlashInfer routingPrecomputed::maxTokensMultiTileCluster(numExperts) = 8 * tier(numExperts)."""
    if num_experts <= 128:
        return 1024
    if num_experts <= 256:
        return 2048
    return 4096


_TRTLLM_RUNNERS: WeakHandleRegistry[PreparedTrtllmTierRunner] = WeakHandleRegistry("TRT-LLM tier runner")
_PARALLAX_STAGERS: WeakHandleRegistry[ParallaxPrefillStager] = WeakHandleRegistry("Parallax prefill stager")

PARALLAX_PREFILL_PRE_ATTN_MIN_TOKENS = 1024
PARALLAX_PREFILL_PRE_ATTN_SAMPLE_TOKENS = 512
PARALLAX_BODY_ARENA_BYTES = 128 * 1024 * 1024  # 128 MiB shared FlashInfer DA + pre-attn scratch arena


def compute_trtllm_sentinel_config(
    num_local_experts: int,
    num_tokens: int,
    *,
    max_da_tokens: int | None = None,
) -> tuple[int, int, bool]:
    """Compute FlashInfer ``PreparedTrtllmTierRunner`` sentinel geometry & DA routing flag.

    Returns ``(num_global_experts, sentinel_id, use_da)`` where:
      * ``num_global_experts = num_local_experts + 1`` (extra sentinel expert handles ``hbm_slots > 128``
        such as 135 or 127 without hitting FlashInfer's ``<= 128`` static assumption).
      * ``sentinel_id = num_local_experts`` (masked routes use ``sentinel_id`` with weight ``0.0``).
      * ``use_da = (num_tokens <= max_da_tokens)`` when ``max_da_tokens`` is known (> 0), else ``False``
        so large prefill capacities fall back cleanly to FlashInfer native routing.
    """
    n_local = int(num_local_experts)
    if n_local < 1:
        raise ValueError(f"num_local_experts must be >= 1, got {n_local}")
    n_global = n_local + 1
    sentinel_id = n_local
    da_limit = 0 if max_da_tokens is None else int(max_da_tokens)
    use_da = int(num_tokens) <= da_limit
    return n_global, sentinel_id, use_da


def trtllm_sentinel_mask(
    ids: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map out-of-range / ``-1`` route IDs to sentinel ``num_local_experts`` with weight ``0.0``."""
    valid = (ids >= 0) & (ids < int(num_local_experts))
    masked_ids = torch.where(valid, ids, int(num_local_experts)).to(torch.int32).contiguous()
    masked_w = torch.where(valid, weights, torch.zeros_like(weights)).to(torch.float32).contiguous()
    return masked_ids, masked_w


def parallax_prefill_stager_rows(
    max_cold: int,
    max_host_experts: int,
    *,
    spare_slots: int = 1,
) -> int:
    """Compute 1-buffer selective prefill stager row capacity (``min(max_host, max_cold + headroom)``)."""
    headroom = max(4, int(spare_slots) + 2)
    return min(int(max_host_experts), int(max_cold) + headroom)


def parallax_prefill_stager_bytes(
    max_staged_rows: int,
    *,
    hidden_size: int = 6144,
    intermediate_size: int = 2048,
) -> int:
    """Exact 256B-aligned HBM footprint of one 4-plane ``TrtllmNvfp4Experts`` selective prefill buffer."""
    rows = int(max_staged_rows)
    if rows <= 0:
        return 0

    def aligned(n: int) -> int:
        return (n + 255) // 256 * 256

    b_w13 = rows * (2 * intermediate_size) * (hidden_size // 2)
    b_s13 = rows * (2 * intermediate_size) * (hidden_size // 16)
    b_w2 = rows * hidden_size * (intermediate_size // 2)
    b_s2 = rows * hidden_size * (intermediate_size // 16)
    return aligned(b_w13) + aligned(b_s13) + aligned(b_w2) + aligned(b_s2)


def kuiper_mega_enabled(world_size: int, *, enabled: bool = True) -> bool:
    """Return True when standalone 1-GPU SM103 MegaMoE decode is enabled."""
    return bool(enabled) and int(world_size) == 1


def _import_kuiper_megamoe():
    """Import standalone in-tree ``kuiper_megamoe`` symbols."""
    from hyperflare_recipes.components.kuiper_megamoe import glm53_megamoe as mod

    return mod


def create_kuiper_mega_runtime(
    device: torch.device,
    *,
    build_dir: Path,
    compute_sms: int | None = None,
    worker_sm_count: int = 8,
    max_tokens: int = DECODE_DIRECT_C2C_MAX_TOKENS,
):
    """Instantiate ONE shared ``Glm53MegaRuntime`` (~44 MiB scratch) reused across all 75 MoE layers."""
    mod = _import_kuiper_megamoe()
    cap_tokens = min(int(mod.GLM53_MAX_TOKENS), max(16, int(max_tokens)))
    return mod.Glm53MegaRuntime(
        device=device,
        sms=compute_sms,
        compute_sms=compute_sms,
        worker_sm_count=int(worker_sm_count),
        max_tiles=int(mod.GLM53_MAX_TILES),
        max_tokens=cap_tokens,
        build_dir=build_dir,
    )


def kuiper_mega_zero_ranges(runtime) -> tuple[tuple[int, int], ...]:
    """Return zero-initialized GPU scratch byte ranges owned by ``Glm53MegaRuntime`` for ``.core`` export."""
    if runtime is None:
        return ()
    if hasattr(runtime, "export_zero_ranges"):
        return tuple(runtime.export_zero_ranges())
    names = (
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
    ranges: list[tuple[int, int]] = []
    for name in names:
        t = getattr(runtime, name, None)
        if isinstance(t, torch.Tensor) and t.device.type == "cuda":
            ranges.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
    return tuple(ranges)


# ---------------------------------------------------------------------------
# Tier Placement Map (--tier-placement-json) & Dynamic Mover Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DynamicMoverConfig:
    """Optional Stage 2 / TP1 Parallax SM103 background expert mover configuration.

    ``max_score_multiplier == 0`` selects Uncapped TinyLFU (``fb = sc >> 9``,
    recommended default for 1-GPU TP1 Parallax); ``> 0`` selects bounded decayed-LRU.
    ``None`` resolves to ``0`` for TP1 Parallax (``tier2_rtx == 0``) and ``16`` for TP2.
    """

    enabled: bool = False
    worker_sm_count: int = 8
    movable_slots: int = 32
    spare_slots: int = 1
    queue_capacity: int = 1024
    decay_shift: int = 7
    promote_threshold: int = 256
    min_age_steps: int = 48
    interval_steps: int = 8
    cooldown_steps: int = 16
    max_enqueues: int = 1
    max_predict_rows: int = 64
    max_score_multiplier: int | None = None

    def resolved_max_score_multiplier(self, *, is_tp1_parallax: bool = False) -> int:
        if self.max_score_multiplier is not None:
            return int(self.max_score_multiplier)
        return 0 if is_tp1_parallax else 16

    def __post_init__(self):
        if self.enabled:
            if self.worker_sm_count < 1:
                raise ValueError("dynamic_mover.worker_sm_count must be >= 1")
            if self.movable_slots < 1:
                raise ValueError("dynamic_mover.movable_slots must be >= 1")
            if self.spare_slots < 1:
                raise ValueError("dynamic_mover.spare_slots must be >= 1")
            if self.queue_capacity < 16 or (self.queue_capacity & (self.queue_capacity - 1)) != 0:
                raise ValueError("dynamic_mover.queue_capacity must be a power of two >= 16")
            if self.max_predict_rows < 1 or self.max_predict_rows > 256:
                raise ValueError("dynamic_mover.max_predict_rows must be in [1, 256] (<= 2048 routes / 8 topk)")
            if self.max_score_multiplier is not None and not 0 <= int(self.max_score_multiplier) <= 1024:
                raise ValueError("dynamic_mover.max_score_multiplier must be in [0, 1024]")

    @classmethod
    def from_dict(cls, raw: dict | None) -> DynamicMoverConfig:
        if not raw:
            return cls(enabled=False)
        if not isinstance(raw, dict):
            raise ValueError("dynamic_mover config must be a JSON object")
        enabled = bool(raw.get("enabled", True))
        if not enabled:
            return cls(enabled=False)
        raw_mult = raw.get("max_score_multiplier", None)
        return cls(
            enabled=True,
            worker_sm_count=int(raw.get("worker_sm_count", 8)),
            movable_slots=int(raw.get("movable_slots", 32)),
            spare_slots=int(raw.get("spare_slots", 1)),
            queue_capacity=int(raw.get("queue_capacity", 1024)),
            decay_shift=int(raw.get("decay_shift", 7)),
            promote_threshold=int(raw.get("promote_threshold", 256)),
            min_age_steps=int(raw.get("min_age_steps", 48)),
            interval_steps=int(raw.get("interval_steps", 8)),
            cooldown_steps=int(raw.get("cooldown_steps", 16)),
            max_enqueues=int(raw.get("max_enqueues", 1)),
            max_predict_rows=int(raw.get("max_predict_rows", 64)),
            max_score_multiplier=None if raw_mult is None else int(raw_mult),
        )


DEFAULT_TP1_PARALLAX_MOVER = DynamicMoverConfig(
    enabled=True,
    worker_sm_count=8,
    movable_slots=32,
    spare_slots=1,
    max_score_multiplier=0,
)


@dataclass(frozen=True)
class LayerTierPlacement:
    """Disjoint partition of ``0..num_experts-1`` into Tier 1 (HBM), Tier 2 (RTX), Tier 3 (Grace)."""

    layer_idx: int
    num_experts: int
    tier1_hbm: tuple[int, ...]
    tier2_rtx: tuple[int, ...]
    tier3_grace: tuple[int, ...]

    def __post_init__(self):
        all_ids = (*self.tier1_hbm, *self.tier2_rtx, *self.tier3_grace)
        if len(all_ids) != self.num_experts or set(all_ids) != set(range(self.num_experts)):
            raise ValueError(
                f"layer {self.layer_idx}: tier placement must partition 0..{self.num_experts - 1} "
                f"disjointly (got counts {len(self.tier1_hbm)}+{len(self.tier2_rtx)}+{len(self.tier3_grace)})"
            )

    def remap_tables(self, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(tier1_map, tier2_map, tier3_map)`` int32 ``[num_experts]`` (-1 if absent)."""
        out = []
        for ids in (self.tier1_hbm, self.tier2_rtx, self.tier3_grace):
            table = torch.full((self.num_experts,), -1, dtype=torch.int32)
            for local_idx, global_idx in enumerate(ids):
                table[global_idx] = local_idx
            out.append(table.to(device))
        return out[0], out[1], out[2]


@dataclass(frozen=True)
class ModelTierPlacement:
    """Complete MoE expert placement across target sparse layers and optional MTP layer."""

    layers: dict[int, LayerTierPlacement]
    num_experts: int = 256
    dynamic_mover: DynamicMoverConfig = DynamicMoverConfig()

    def for_layer(self, layer_idx: int) -> LayerTierPlacement:
        if layer_idx not in self.layers:
            raise KeyError(f"layer {layer_idx} has no routed MoE tier placement")
        return self.layers[layer_idx]

    @property
    def max_tier1_experts(self) -> int:
        return max((len(p.tier1_hbm) for p in self.layers.values()), default=0)

    @property
    def max_tier2_experts(self) -> int:
        return max((len(p.tier2_rtx) for p in self.layers.values()), default=0)

    @property
    def max_tier3_experts(self) -> int:
        return max((len(p.tier3_grace) for p in self.layers.values()), default=0)

    @property
    def max_r0_experts(self) -> int:
        return max((len(p.tier1_hbm) + len(p.tier3_grace) for p in self.layers.values()), default=0)

    @property
    def max_host_experts(self) -> int:
        if not self.dynamic_mover.enabled:
            return self.max_tier3_experts
        m = self.dynamic_mover.movable_slots
        return max((len(p.tier3_grace) + min(m, len(p.tier1_hbm)) for p in self.layers.values()), default=0)

    @property
    def total_tier1_experts(self) -> int:
        return sum(len(p.tier1_hbm) for p in self.layers.values())

    @property
    def total_tier2_experts(self) -> int:
        return sum(len(p.tier2_rtx) for p in self.layers.values())

    @property
    def total_tier3_experts(self) -> int:
        return sum(len(p.tier3_grace) for p in self.layers.values())


def _parse_single_layer_spec(layer_idx: int, spec: dict, num_experts: int) -> LayerTierPlacement:
    if "counts" in spec:
        c1, c2, c3 = (int(v) for v in spec["counts"])
        if c1 < 0 or c2 < 0 or c3 < 0 or c1 + c2 + c3 != num_experts:
            raise ValueError(f"layer {layer_idx}: counts {spec['counts']!r} must sum to {num_experts}")
        return LayerTierPlacement(
            layer_idx=layer_idx,
            num_experts=num_experts,
            tier1_hbm=tuple(range(0, c1)),
            tier2_rtx=tuple(range(c1, c1 + c2)),
            tier3_grace=tuple(range(c1 + c2, num_experts)),
        )
    k1 = next((k for k in ("tier1_hbm", "hbm", "tier1", "gb300") if k in spec), None)
    k2 = next((k for k in ("tier2_rtx", "rtx", "tier2", "sm120") if k in spec), None)
    k3 = next((k for k in ("tier3_grace", "grace", "tier3", "c2c", "host") if k in spec), None)
    if k1 is None or k2 is None or k3 is None:
        raise ValueError(
            f"layer {layer_idx}: placement spec must provide tier1_hbm/tier2_rtx/tier3_grace lists or integers"
        )
    v1, v2, v3 = spec[k1], spec[k2], spec[k3]
    if all(isinstance(v, int) and not isinstance(v, bool) for v in (v1, v2, v3)):
        if v1 < 0 or v2 < 0 or v3 < 0 or v1 + v2 + v3 != num_experts:
            raise ValueError(f"layer {layer_idx}: integer tier counts {(v1, v2, v3)} must sum to {num_experts}")
        return LayerTierPlacement(
            layer_idx=layer_idx,
            num_experts=num_experts,
            tier1_hbm=tuple(range(0, v1)),
            tier2_rtx=tuple(range(v1, v1 + v2)),
            tier3_grace=tuple(range(v1 + v2, num_experts)),
        )
    return LayerTierPlacement(
        layer_idx=layer_idx,
        num_experts=num_experts,
        tier1_hbm=tuple(int(i) for i in v1),
        tier2_rtx=tuple(int(i) for i in v2),
        tier3_grace=tuple(int(i) for i in v3),
    )


def resolve_tier_placement(
    spec_or_path: str | Path | dict | None = None,
    *,
    moe_layer_indices: tuple[int, ...] = (*range(3, 78), 78),
    num_experts: int = 256,
    default_counts: tuple[int, int, int] = DEFAULT_TP1_PARALLAX_COUNTS,
    default_dynamic_mover: DynamicMoverConfig | None = None,
) -> ModelTierPlacement:
    """Parse ``--tier-placement-json`` (JSON string, file path, dict, or None for recipe defaults)."""
    c1, c2, c3 = default_counts
    if c1 + c2 + c3 != num_experts:
        raise ValueError(f"default_counts {default_counts} must sum to {num_experts}")
    default_spec = {"counts": [c1, c2, c3]}

    if spec_or_path is None or (isinstance(spec_or_path, str) and not spec_or_path.strip()):
        dm_cfg = DynamicMoverConfig() if default_dynamic_mover is None else default_dynamic_mover
        placements: dict[int, LayerTierPlacement] = {}
        for idx in moe_layer_indices:
            layer_place = _parse_single_layer_spec(idx, default_spec, num_experts)
            if dm_cfg.enabled:
                if len(layer_place.tier1_hbm) < dm_cfg.movable_slots:
                    raise ValueError(
                        f"layer {idx}: dynamic_mover.movable_slots={dm_cfg.movable_slots} exceeds "
                        f"tier1_hbm count {len(layer_place.tier1_hbm)}"
                    )
                if len(layer_place.tier3_grace) == 0:
                    raise ValueError(f"layer {idx}: dynamic_mover requires >= 1 initially cold tier3_grace expert")
            placements[idx] = layer_place
        return ModelTierPlacement(layers=placements, num_experts=num_experts, dynamic_mover=dm_cfg)

    if isinstance(spec_or_path, dict):
        raw = spec_or_path
    else:
        text = str(spec_or_path).strip()
        if text.startswith("{"):
            raw = json.loads(text)
        else:
            path = Path(text).expanduser()
            if not path.is_file():
                raise ValueError(f"--tier-placement-json: file not found and not inline JSON: {text!r}")
            raw = json.loads(path.read_text())

    if not isinstance(raw, dict):
        raise ValueError("--tier-placement-json must decode to a JSON object")

    # Uniform count/list spec at top level if no per-layer mapping is present.
    if any(k in raw for k in ("counts", "tier1_hbm", "hbm", "tier1")):
        base_spec = raw
        layer_map = raw.get("layers", {})
    else:
        base_spec = raw.get("default", default_spec)
        layer_map = raw.get("layers", raw)

    dm_cfg = DynamicMoverConfig.from_dict(raw.get("dynamic_mover"))

    placements: dict[int, LayerTierPlacement] = {}
    for idx in moe_layer_indices:
        entry = layer_map.get(str(idx), layer_map.get(idx, base_spec))
        if not isinstance(entry, dict):
            raise ValueError(f"layer {idx}: tier placement entry must be an object")
        layer_place = _parse_single_layer_spec(idx, entry, num_experts)
        if dm_cfg.enabled:
            if len(layer_place.tier1_hbm) < dm_cfg.movable_slots:
                raise ValueError(
                    f"layer {idx}: dynamic_mover.movable_slots={dm_cfg.movable_slots} exceeds "
                    f"tier1_hbm count {len(layer_place.tier1_hbm)}"
                )
            if len(layer_place.tier3_grace) == 0:
                raise ValueError(f"layer {idx}: dynamic_mover requires >= 1 initially cold tier3_grace expert")
        placements[idx] = layer_place
    return ModelTierPlacement(layers=placements, num_experts=num_experts, dynamic_mover=dm_cfg)


# ---------------------------------------------------------------------------
# 2D BF16 -> NVFP4 On-the-Fly Quantization (GPU FlashInfer + CPU Reference)
# ---------------------------------------------------------------------------


_E2M1_POSITIVE_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def quantize_bf16_matrix_to_nvfp4_cpu(
    matrix: torch.Tensor,
    *,
    global_scale: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact IEEE round-to-nearest-even FP4 E2M1 + row-major E4M3 group-16 quantizer on CPU.

    Matches ``cvt.rn.satfinite.e2m1x2.f32`` nibble order (even column in low nibble,
    odd column in high nibble) and ModelOpt ``weight_scale_2`` multiplier semantics.
    Returns ``(packed_u8 [R, C//2], scales_e4m3 [R, C//16], weight_scale_2_fp32_scalar)``.
    """
    if matrix.ndim != 2 or matrix.shape[1] % 16:
        raise ValueError(f"NVFP4 quantization requires 2D matrix with 16-aligned columns, got {tuple(matrix.shape)}")
    if matrix.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"expected floating matrix for NVFP4 quantization, got {matrix.dtype}")
    x = matrix.to(torch.float32)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("cannot quantize non-finite BF16 weights to NVFP4")
    rows, cols = x.shape

    if global_scale is None:
        amax = x.abs().amax()
        w_scale_2 = torch.where(
            amax > 0,
            (amax / (448.0 * 6.0)).clamp_min(torch.finfo(torch.float32).tiny),
            torch.ones((), dtype=torch.float32, device=x.device),
        )
    else:
        w_scale_2 = torch.as_tensor(global_scale, dtype=torch.float32, device=x.device).reshape(())
        if not bool(torch.isfinite(w_scale_2) & (w_scale_2 > 0)):
            raise ValueError("NVFP4 weight_scale_2 must be finite and positive")

    blocks = x.view(rows, cols // 16, 16)
    block_max = blocks.abs().amax(dim=-1)
    raw_block_scale = (block_max / (6.0 * w_scale_2)).clamp(max=448.0)
    scales_e4m3 = raw_block_scale.to(torch.float8_e4m3fn)
    effective_scale = scales_e4m3.to(torch.float32) * w_scale_2
    scaled = torch.where(
        effective_scale[:, :, None] > 0,
        blocks / effective_scale[:, :, None],
        torch.zeros_like(blocks),
    )

    mag = scaled.abs()
    sign_bit = torch.where(scaled < 0, torch.full_like(mag, 8, dtype=torch.uint8), torch.zeros_like(mag, dtype=torch.uint8))
    # Round-to-nearest-even (ties to even codes 0, 2, 4, 6):
    # midpoints: 0.25(->0), 0.75(->2), 1.25(->2), 1.75(->4), 2.5(->4), 3.5(->6), 5.0(->6)
    code = torch.zeros_like(sign_bit)
    code = torch.where(mag > 0.25, torch.ones_like(code), code)
    code = torch.where(mag >= 0.75, torch.full_like(code, 2), code)
    code = torch.where(mag > 1.25, torch.full_like(code, 3), code)
    code = torch.where(mag >= 1.75, torch.full_like(code, 4), code)
    code = torch.where(mag > 2.50, torch.full_like(code, 5), code)
    code = torch.where(mag >= 3.50, torch.full_like(code, 6), code)
    code = torch.where(mag > 5.00, torch.full_like(code, 7), code)
    nibbles = (sign_bit | code).view(rows, cols)
    packed = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).contiguous()
    return packed, scales_e4m3.contiguous(), w_scale_2


def dequantize_nvfp4_matrix_cpu(
    packed: torch.Tensor,
    scales_e4m3: torch.Tensor,
    weight_scale_2: torch.Tensor | float,
) -> torch.Tensor:
    """Reference CPU dequantizer for packed NVFP4 ``[R, C//2]`` + row-major E4M3 ``[R, C//16]``."""
    rows, half_cols = packed.shape
    cols = half_cols * 2
    lut = torch.tensor(
        [*_E2M1_POSITIVE_VALUES, *(-v for v in _E2M1_POSITIVE_VALUES)],
        dtype=torch.float32,
        device=packed.device,
    )
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    vals = torch.stack((lut[lo.long()], lut[hi.long()]), dim=-1).reshape(rows, cols // 16, 16)
    w_s2 = torch.as_tensor(weight_scale_2, dtype=torch.float32, device=packed.device).reshape(())
    deq = vals * (scales_e4m3.to(torch.float32)[:, :, None] * w_s2)
    return deq.reshape(rows, cols).to(torch.bfloat16)


def quantize_bf16_expert_2d(
    up_bf16: torch.Tensor,
    gate_bf16: torch.Tensor,
    down_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Quantize one expert's 2D BF16 ``(up_proj, gate_proj, down_proj)`` to row-major NVFP4.

    ``up_proj`` and ``gate_proj`` share a single ``w13_global`` multiplier so
    ``gate_proj.weight_scale_2 == up_proj.weight_scale_2`` holds identically.
    Uses ``flashinfer.fp4_quantize(..., is_sf_swizzled_layout=False)`` on CUDA and
    ``quantize_bf16_matrix_to_nvfp4_cpu`` on CPU.
    """
    inter, hidden = up_bf16.shape
    if gate_bf16.shape != (inter, hidden) or down_bf16.shape != (hidden, inter):
        raise ValueError("2D BF16 expert shapes disagree with (inter, hidden) / (hidden, inter)")

    up_gate = torch.cat((up_bf16, gate_bf16), dim=0).contiguous()
    down = down_bf16.contiguous()

    if up_gate.device.type == "cuda":
        from flashinfer import fp4_quantize

        outputs = []
        for mat in (up_gate, down):
            amax = mat.abs().amax().float()
            if not bool(torch.isfinite(amax)):
                raise ValueError("L=78 MTP BF16 expert contains non-finite weights")
            gain = torch.where(
                amax > 0,
                (amax / (448.0 * 6.0)).clamp_min(torch.finfo(torch.float32).tiny),
                torch.ones_like(amax),
            )
            packed, blocks = fp4_quantize(
                mat,
                gain.reciprocal().reshape(1),
                sf_vec_size=16,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=False,
                nvfp4_4over6=None,
            )
            outputs.append((packed, blocks.view(torch.float8_e4m3fn).reshape(mat.shape[0], mat.shape[1] // 16), float(gain.item())))
        (w13, s13, g13), (w2, s2, g2) = outputs
        return w13, s13, w2, s2, g13, g2

    w13, s13, g13 = quantize_bf16_matrix_to_nvfp4_cpu(up_gate)
    w2, s2, g2 = quantize_bf16_matrix_to_nvfp4_cpu(down)
    return w13, s13, w2, s2, float(g13.item()), float(g2.item())


# ---------------------------------------------------------------------------
# Grace LPDDR5X C2C Backing & TP1 Parallax Prefill Staging
# ---------------------------------------------------------------------------


def _block_scale_interleave_cpu(scales_u8: torch.Tensor) -> torch.Tensor:
    """Reference CPU 128x4 scale-factor swizzle matching ``flashinfer.fp4_quantization.block_scale_interleave``."""
    *batch, rows, cols = scales_u8.shape
    if rows % 128 or cols % 4:
        raise ValueError(f"128x4 block_scale_interleave requires (128, 4)-aligned shape, got {(rows, cols)}")
    reshaped = scales_u8.view(*batch, rows // 128, 4, 32, cols // 4, 4)
    return reshaped.permute(*range(len(batch)), len(batch), len(batch) + 3, len(batch) + 2, len(batch) + 1, len(batch) + 4).contiguous().view(*batch, rows, cols)


def _trtllm_row_permutation_cpu(rows: int, *, gated: bool, is_scale: bool = False) -> torch.Tensor:
    """Reference CPU row permutation matching ``_maybe_get_cached_w3_w1_permute_indices`` / ``get_w2_permute_indices_with_cache``."""
    # Each 128-row epilogue tile permutes rows in [0..127] (and for gated w3_w1 interleaves w3/up and w1/gate halves).
    if gated:
        half = rows // 2
        idx = torch.arange(rows, dtype=torch.int64)
        # Split into 64-row chunks from up [0..half) and gate [half..rows)
        up_chunks = idx[:half].view(-1, 2, 32)
        gate_chunks = idx[half:].view(-1, 2, 32)
        # Within each 128-row tile, interleave 8-row/4-row groups per Blackwell MMA epilogue
        paired = torch.cat((up_chunks, gate_chunks), dim=1)  # [half//64, 4, 32]
        if is_scale:
            return paired.reshape(-1)
        return paired.view(-1, 4, 4, 8).permute(0, 2, 1, 3).reshape(-1)
    idx = torch.arange(rows, dtype=torch.int64)
    if is_scale:
        return idx
    return idx.view(-1, 4, 32).view(-1, 4, 4, 8).permute(0, 2, 1, 3).reshape(-1)


@triton.jit
def _parallax_mark_pred_cold_kernel(
    PredIdsPtr,
    GlobalToR0Ptr,
    LiveSlotPtr,
    ColdFlagsPtr,
    TOTAL,
    NUM_GLOBAL: tl.constexpr,
    NUM_R0: tl.constexpr,
    NUM_HOST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    g = tl.load(PredIdsPtr + offs, mask=mask, other=-1)
    g_ok = mask & (g >= 0) & (g < NUM_GLOBAL)
    r0 = tl.load(GlobalToR0Ptr + tl.where(g_ok, g, 0), mask=g_ok, other=-1)
    r0_ok = g_ok & (r0 >= 0) & (r0 < NUM_R0)
    hbm_slot = tl.load(LiveSlotPtr + tl.where(r0_ok, r0, 0), mask=r0_ok, other=-1)
    is_cold = r0_ok & (hbm_slot < 0) & (r0 < NUM_HOST)
    tl.store(ColdFlagsPtr + tl.where(is_cold, r0, 0), 1, mask=is_cold)


@triton.jit
def _parallax_compact_pred_list_kernel(
    ColdFlagsPtr,
    PredSrcPtr,
    AllSrcPtr,
    R0ToSlotPtr,
    PredCountPtr,
    NUM_HOST: tl.constexpr,
    MAX_STAGED: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    e = tl.arange(0, BLOCK_E)
    mask = e < NUM_HOST
    flag = tl.load(ColdFlagsPtr + e, mask=mask, other=0)
    is_cold = (flag != 0).to(tl.int32)
    slot = tl.cumsum(is_cold, axis=0) - 1
    take = mask & (is_cold != 0) & (slot < MAX_STAGED)
    tl.store(R0ToSlotPtr + e, tl.where(take, slot, -1), mask=mask)
    tl.store(PredSrcPtr + tl.where(take, slot, 0), e, mask=take)
    tl.store(AllSrcPtr + tl.where(take, slot, 0), e, mask=take)
    total = tl.sum(is_cold, axis=0)
    capped = tl.minimum(total, MAX_STAGED)
    tl.store(PredCountPtr, capped.to(tl.int32))


@triton.jit
def _parallax_mark_and_split_hbm_kernel(
    IdsPtr,
    WeightsPtr,
    GlobalToR0Ptr,
    LiveSnapPtr,
    ColdFlagsPtr,
    T1IdsPtr,
    T1WPtr,
    TOTAL,
    NUM_GLOBAL: tl.constexpr,
    NUM_R0: tl.constexpr,
    NUM_HOST: tl.constexpr,
    HBM_SENTINEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    g = tl.load(IdsPtr + offs, mask=mask, other=-1)
    w = tl.load(WeightsPtr + offs, mask=mask, other=0.0)
    g_ok = mask & (g >= 0) & (g < NUM_GLOBAL)
    r0 = tl.load(GlobalToR0Ptr + tl.where(g_ok, g, 0), mask=g_ok, other=-1)
    r0_ok = g_ok & (r0 >= 0) & (r0 < NUM_R0)
    hbm_slot = tl.load(LiveSnapPtr + tl.where(r0_ok, r0, 0), mask=r0_ok, other=-1)
    in_hbm = r0_ok & (hbm_slot >= 0) & (hbm_slot < HBM_SENTINEL)
    in_cold = r0_ok & (hbm_slot < 0) & (r0 < NUM_HOST)
    tl.store(T1IdsPtr + offs, tl.where(in_hbm, hbm_slot, HBM_SENTINEL), mask=mask)
    tl.store(T1WPtr + offs, tl.where(in_hbm, w, 0.0), mask=mask)
    tl.store(ColdFlagsPtr + tl.where(in_cold, r0, 0), 1, mask=in_cold)


@triton.jit
def _parallax_compact_delta_and_scalars_kernel(
    ColdFlagsPtr,
    R0ToSlotPtr,
    PredCountPtr,
    DeltaSrcPtr,
    AllSrcPtr,
    DeltaCountPtr,
    TotalCountPtr,
    HostScalarsPtr,
    DstO1Ptr,
    DstO1GPtr,
    DstO2Ptr,
    DstGaPtr,
    NUM_HOST: tl.constexpr,
    MAX_STAGED: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_PRE_ATTN: tl.constexpr,
):
    e = tl.arange(0, BLOCK_E)
    mask = e < NUM_HOST
    flag = tl.load(ColdFlagsPtr + e, mask=mask, other=0)
    if USE_PRE_ATTN:
        prev_slot = tl.load(R0ToSlotPtr + e, mask=mask, other=-1)
        base_off = tl.load(PredCountPtr)
    else:
        prev_slot = tl.full((BLOCK_E,), -1, dtype=tl.int32)
        base_off = 0
    is_delta = ((flag != 0) & (prev_slot < 0)).to(tl.int32)
    d_idx = tl.cumsum(is_delta, axis=0) - 1
    new_slot = base_off + d_idx
    take = mask & (is_delta != 0) & (new_slot < MAX_STAGED)
    final_slot = tl.where(take, new_slot, prev_slot)
    tl.store(R0ToSlotPtr + e, final_slot, mask=mask)
    tl.store(DeltaSrcPtr + tl.where(take, d_idx, 0), e, mask=take)
    tl.store(AllSrcPtr + tl.where(take, new_slot, 0), e, mask=take)

    has_slot = mask & (final_slot >= 0) & (final_slot < MAX_STAGED)
    sc_base = e * 4
    o1 = tl.load(HostScalarsPtr + sc_base + 0, mask=has_slot, other=1.0)
    o1g = tl.load(HostScalarsPtr + sc_base + 1, mask=has_slot, other=1.0)
    o2 = tl.load(HostScalarsPtr + sc_base + 2, mask=has_slot, other=1.0)
    ga = tl.load(HostScalarsPtr + sc_base + 3, mask=has_slot, other=1.0)
    safe_s = tl.where(has_slot, final_slot, 0)
    tl.store(DstO1Ptr + safe_s, o1, mask=has_slot)
    tl.store(DstO1GPtr + safe_s, o1g, mask=has_slot)
    tl.store(DstO2Ptr + safe_s, o2, mask=has_slot)
    tl.store(DstGaPtr + safe_s, ga, mask=has_slot)

    rem = tl.maximum(MAX_STAGED - base_off, 0)
    d_cnt = tl.minimum(tl.sum(is_delta, axis=0), rem)
    tl.store(DeltaCountPtr, d_cnt.to(tl.int32))
    tl.store(TotalCountPtr, (base_off + d_cnt).to(tl.int32))


@triton.jit
def _parallax_remap_cold_routes_kernel(
    IdsPtr,
    WeightsPtr,
    GlobalToR0Ptr,
    LiveSnapPtr,
    R0ToSlotPtr,
    T3IdsPtr,
    T3WPtr,
    TOTAL,
    NUM_GLOBAL: tl.constexpr,
    NUM_R0: tl.constexpr,
    NUM_HOST: tl.constexpr,
    COLD_SENTINEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    g = tl.load(IdsPtr + offs, mask=mask, other=-1)
    w = tl.load(WeightsPtr + offs, mask=mask, other=0.0)
    g_ok = mask & (g >= 0) & (g < NUM_GLOBAL)
    r0 = tl.load(GlobalToR0Ptr + tl.where(g_ok, g, 0), mask=g_ok, other=-1)
    r0_ok = g_ok & (r0 >= 0) & (r0 < NUM_R0)
    hbm_slot = tl.load(LiveSnapPtr + tl.where(r0_ok, r0, 0), mask=r0_ok, other=-1)
    in_cold = r0_ok & (hbm_slot < 0) & (r0 < NUM_HOST)
    c_slot = tl.load(R0ToSlotPtr + tl.where(in_cold, r0, 0), mask=in_cold, other=-1)
    cold_ok = in_cold & (c_slot >= 0) & (c_slot < COLD_SENTINEL)
    tl.store(T3IdsPtr + offs, tl.where(cold_ok, c_slot, COLD_SENTINEL), mask=mask)
    tl.store(T3WPtr + offs, tl.where(cold_ok, w, 0.0), mask=mask)


@dataclass(frozen=True)
class SparseHostRowMapping:
    """Sparse ``[pinned_count:]`` Grace host backing layout for one Rank-0 MoE layer.

    Allocates Grace host rows ONLY for movable + initially cold experts
    (``num_host = movable_count + cold_count``, e.g., ``32 + 122 = 154`` for 134/0/122):
      * ``r0 in [0, movable_count)``          -> movable experts initially in HBM slots ``[pinned_count, num_t1)``, ``host_row = r0``
      * ``r0 in [movable_count, num_host)``   -> initially cold Grace experts (``live_slot = -1``), ``host_row = r0``
      * ``r0 in [num_host, num_r0)``          -> pinned HBM-only experts in HBM slots ``[0, pinned_count)``, ``host_row = -1`` (never evicted)
    """

    pinned_globals: tuple[int, ...]
    movable_globals: tuple[int, ...]
    cold_globals: tuple[int, ...]
    host_globals: tuple[int, ...]
    global_to_r0: tuple[int, ...]
    live_slot_map: tuple[int, ...]
    slot_owner: tuple[int, ...]
    r0_to_host_row: tuple[int, ...]
    host_row_to_r0: tuple[int, ...]
    num_r0_experts: int
    num_hbm_slots: int
    num_host_experts: int
    pinned_count: int
    movable_count: int
    max_cold: int


def build_sparse_host_row_mapping(
    layer_place: LayerTierPlacement,
    *,
    movable_slots: int,
    spare_slots: int = 1,
) -> SparseHostRowMapping:
    """Build exact sparse Grace host row & HBM slot mappings without allocating pinned rows on Grace."""
    t1_all = layer_place.tier1_hbm
    t3_cold = layer_place.tier3_grace
    num_t1 = len(t1_all)
    num_movable = min(int(movable_slots), num_t1)
    num_pinned = num_t1 - num_movable
    pinned_globals = tuple(t1_all[:num_pinned])
    movable_globals = tuple(t1_all[num_pinned:])
    host_globals = (*movable_globals, *t3_cold)
    num_host = len(host_globals)
    num_r0 = num_host + num_pinned
    num_hbm_slots = num_t1 + int(spare_slots)

    g2r0 = [-1] * layer_place.num_experts
    for r0_idx, g_id in enumerate(host_globals):
        g2r0[g_id] = r0_idx
    for p_idx, g_id in enumerate(pinned_globals):
        g2r0[g_id] = num_host + p_idx

    live = [-1] * num_r0
    for i in range(num_movable):
        live[i] = num_pinned + i
    for p_idx in range(num_pinned):
        live[num_host + p_idx] = p_idx

    owner = [-1] * num_hbm_slots
    for p_idx in range(num_pinned):
        owner[p_idx] = num_host + p_idx
    for i in range(num_movable):
        owner[num_pinned + i] = i

    r0_to_host_row = tuple(list(range(num_host)) + [-1] * num_pinned)
    host_row_to_r0 = tuple(range(num_host))
    return SparseHostRowMapping(
        pinned_globals=pinned_globals,
        movable_globals=movable_globals,
        cold_globals=tuple(t3_cold),
        host_globals=host_globals,
        global_to_r0=tuple(g2r0),
        live_slot_map=tuple(live),
        slot_owner=tuple(owner),
        r0_to_host_row=r0_to_host_row,
        host_row_to_r0=host_row_to_r0,
        num_r0_experts=num_r0,
        num_hbm_slots=num_hbm_slots,
        num_host_experts=num_host,
        pinned_count=num_pinned,
        movable_count=num_movable,
        max_cold=len(t3_cold),
    )


@weight_container(("host_scalars",))
@dataclass(eq=False)
class KuiperDynamicTier:
    """Per-layer Stage 2 / TP1 Parallax dynamic HBM/Grace residency tables for one Rank-0 MoE layer.

    Rank-0 local expert indices ``0..num_r0_experts-1`` are split into:
      * ``0..num_host_experts-1``: movable + initially cold experts backed once in Grace
        (``TrtllmNvfp4Experts`` ``MajorK + F8_128x4`` when ``grace_preformatted_trtllm=True``,
        else ``CuteW4A16Experts`` for legacy TP2).
      * ``num_host_experts..num_r0_experts-1``: pinned HBM-only hot experts (``host_row = -1``, never evicted).
    """

    global_to_r0_map: torch.Tensor
    live_slot_map: torch.Tensor
    slot_owner: torch.Tensor
    layer_epoch: torch.Tensor
    host_scalars: torch.Tensor
    host_planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    plane_row_bytes: tuple[int, int, int, int]
    num_r0_experts: int
    num_hbm_slots: int
    num_host_experts: int
    max_cold: int
    max_predict_rows: int = 64
    mover_layer_idx: int = -1
    mover_binding_handle: int = 0
    queue_header: torch.Tensor | None = None
    predictor_binding: object | None = None
    grace_preformatted_trtllm: bool = False
    pinned_count: int = 0
    movable_count: int = 0
    r0_to_host_row: tuple[int, ...] = ()
    host_row_to_r0: tuple[int, ...] = ()

    @property
    def device_views(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.host_planes

    @property
    def experts(self) -> int:
        return self.num_r0_experts

    @property
    def hbm_slots(self) -> int:
        return self.num_hbm_slots

    @property
    def rows(self) -> int:
        return self.num_host_experts

    def bind_mover(self, dense_layer_idx: int, binding_handle: int, queue_header: torch.Tensor) -> None:
        self.mover_layer_idx = int(dense_layer_idx)
        self.mover_binding_handle = int(binding_handle)
        self.queue_header = queue_header


@weight_container((
    "cute",
    "trtllm",
    "trtllm_input_global_scale",
    "trtllm_output1_scale",
    "trtllm_output1_gate_scale",
    "trtllm_output2_scale",
    "trtllm_gate_alpha",
))
@dataclass(frozen=True, eq=False)
class GraceTier3Experts:
    """Single-copy Grace LPDDR5X C2C backing + HBM scalars.

    * Calibrated NVFP4 TP1 Parallax (``grace_preformatted_trtllm=True``): ``trtllm`` holds
      ``TrtllmNvfp4Experts`` stored directly in ``MajorK + F8_128x4`` layout on Grace HOST_NUMA.
    * Uncalibrated BF16 L=78 MTP fallback (``grace_preformatted_trtllm=False``): ``cute`` holds
      ``CuteW4A16Experts``.
    """

    cute: object | None  # CuteW4A16Experts backed by CoreStorage.host_allocate(..., shared=False)
    trtllm_input_global_scale: torch.Tensor | None = None
    trtllm_output1_scale: torch.Tensor | None = None
    trtllm_output1_gate_scale: torch.Tensor | None = None
    trtllm_output2_scale: torch.Tensor | None = None
    trtllm_gate_alpha: torch.Tensor | None = None
    trtllm: object | None = None  # TrtllmNvfp4Experts backed directly by CoreStorage.host_allocate(..., shared=False)
    grace_preformatted_trtllm: bool = False

    @property
    def num_experts(self) -> int:
        if self.trtllm is not None:
            return int(self.trtllm.num_experts)
        assert self.cute is not None
        return int(self.cute.num_experts)


# ---------------------------------------------------------------------------
# Route Remapping & Prepared 3-Tier / Peer MoE Execution
# ---------------------------------------------------------------------------


def remap_routes_for_tier(
    ids: torch.Tensor,
    weights: torch.Tensor,
    tier_map: torch.Tensor,
    *,
    num_experts: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remap global expert IDs ``0..255`` to tier-local IDs ``0..E_tier-1`` (-1 with weight 0 outside)."""
    valid = (ids >= 0) & (ids < num_experts)
    safe = torch.where(valid, ids, 0).to(torch.int64)
    local_ids = torch.where(valid, tier_map[safe], -1).to(torch.int32)
    local_weights = torch.where(local_ids >= 0, weights, torch.zeros_like(weights))
    return local_ids.contiguous(), local_weights.contiguous()


def build_grace_cute_w4a16_experts(
    w13_gpu: torch.Tensor,
    s13_gpu: torch.Tensor,
    w2_gpu: torch.Tensor,
    s2_gpu: torch.Tensor,
    scale_vectors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    host_allocator,
    layer_name: str,
    device: torch.device,
    shared_a1: torch.Tensor | None = None,
) -> GraceTier3Experts:
    """Prepare ``CuteW4A16Experts`` on GPU, move bulk planes into Grace C2C MappedHost, and keep HBM scalars."""
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
    from hyperflare_recipes.components.moe_sm103 import CuteW4A16Experts, prepare_cute_w4a16_experts

    w13_g, w2_g, a1, a2 = scale_vectors
    temp_cute = prepare_cute_w4a16_experts(w13_gpu, s13_gpu, w2_gpu, s2_gpu, w13_g, w2_g, persistent=False)
    storage13_gpu, storage2_gpu = temp_cute.scale_storage
    experts, rows13, cols13 = temp_cute.w13.shape
    hidden = temp_cute.w2.shape[1]
    intermediate = rows13 // 2

    def aligned(n: int) -> int:
        return (n + 255) // 256 * 256

    b_w13 = temp_cute.w13.numel()
    b_w2 = temp_cute.w2.numel()
    b_s13 = storage13_gpu.numel()
    b_s2 = storage2_gpu.numel()
    off_w13 = 0
    off_w2 = aligned(off_w13 + b_w13)
    off_s13 = aligned(off_w2 + b_w2)
    off_s2 = aligned(off_s13 + b_s13)
    total_bytes = aligned(off_s2 + b_s2)

    if host_allocator is not None:
        region = host_allocator(f"{layer_name}.grace_experts", (total_bytes,), torch.uint8)
        buf = region.device_view
    elif torch.device(device).type == "cuda":
        raise ValueError(
            f"{layer_name}: Grace Tier-3 expert backing on CUDA requires a CoreStorage host_allocator "
            "(refusing to fall back to GPU HBM allocation)"
        )
    else:
        buf = persistent_empty((total_bytes,), dtype=torch.uint8, device=device)

    c2c_w13 = buf[off_w13 : off_w13 + b_w13].view(temp_cute.w13.shape)
    c2c_w2 = buf[off_w2 : off_w2 + b_w2].view(temp_cute.w2.shape)
    c2c_s13 = buf[off_s13 : off_s13 + b_s13].view(storage13_gpu.shape)
    c2c_s2 = buf[off_s2 : off_s2 + b_s2].view(storage2_gpu.shape)

    c2c_w13.copy_(temp_cute.w13)
    c2c_w2.copy_(temp_cute.w2)
    c2c_s13.copy_(storage13_gpu)
    c2c_s2.copy_(storage2_gpu)
    torch.cuda.synchronize(device)

    w13_alpha_hbm = persistent_copy(temp_cute.w13_alpha)
    w2_alpha_hbm = persistent_copy(temp_cute.w2_alpha)
    for t in (c2c_w13, c2c_w2, c2c_s13, c2c_s2, w13_alpha_hbm, w2_alpha_hbm):
        record_numeric_tensor(t)

    grace_cute = CuteW4A16Experts(
        w13=c2c_w13,
        w13_scale=convert_sf_to_mma_layout(
            c2c_s13.view(-1), m=2 * intermediate, k=hidden, num_groups=experts, sf_vec_size=16
        ),
        w13_alpha=w13_alpha_hbm,
        w2=c2c_w2,
        w2_scale=convert_sf_to_mma_layout(
            c2c_s2.view(-1), m=hidden, k=intermediate, num_groups=experts, sf_vec_size=16
        ),
        w2_alpha=w2_alpha_hbm,
        scale_storage=(c2c_s13, c2c_s2),
        swiglu_limit=None,
    )

    # Compute exact TrtllmNvfp4Experts HBM scalars with shared_input_scale=True.
    a1_shared = a1.min().reshape(1) if shared_a1 is None else shared_a1.reshape(1)
    gate = w13_g.to(torch.float64) / a1_shared.to(torch.float64)
    a2_f64 = a2.to(torch.float64)
    w2_f64 = w2_g.to(torch.float64)

    def hbm_vec(vals: torch.Tensor) -> torch.Tensor:
        t = persistent_copy(vals.to(dtype=torch.float32, device=device))
        record_numeric_tensor(t)
        return t

    return GraceTier3Experts(
        cute=grace_cute,
        trtllm_input_global_scale=hbm_vec(a1_shared),
        trtllm_output1_scale=hbm_vec(a2_f64 * gate),
        trtllm_output1_gate_scale=hbm_vec(gate),
        trtllm_output2_scale=hbm_vec(w2_f64 / a2_f64),
        trtllm_gate_alpha=hbm_vec(torch.ones((experts,), dtype=torch.float32)),
        trtllm=None,
        grace_preformatted_trtllm=False,
    )


def build_grace_trtllm_nvfp4_experts_from_parts(
    *,
    movable_trtllm=None,
    movable_slice: slice | None = None,
    cold_trtllm,
    host_allocator,
    layer_name: str,
    device: torch.device,
) -> GraceTier3Experts:
    """Pack preformatted ``TrtllmNvfp4Experts`` (``MajorK + F8_128x4``) movable + cold slices into Grace HOST_NUMA.

    Avoids allocating a redundant ``[num_host]`` transient HBM buffer during weight load by
    copying ``movable_trtllm[movable_slice]`` into host rows ``[0:num_movable]`` and
    ``cold_trtllm`` into host rows ``[num_movable:num_host]``.
    """
    from hyperflare_recipes.components.moe_sm103 import TrtllmNvfp4Experts

    n_mov = 0
    if movable_trtllm is not None and movable_slice is not None:
        m_w13 = movable_trtllm.w13[movable_slice]
        m_s13 = movable_trtllm.w13_scale[movable_slice]
        m_w2 = movable_trtllm.w2[movable_slice]
        m_s2 = movable_trtllm.w2_scale[movable_slice]
        m_o1 = movable_trtllm.output1_scale[movable_slice]
        m_o1g = movable_trtllm.output1_gate_scale[movable_slice]
        m_o2 = movable_trtllm.output2_scale[movable_slice]
        m_ga = movable_trtllm.gate_alpha[movable_slice]
        n_mov = int(m_w13.shape[0])
    else:
        m_w13 = m_s13 = m_w2 = m_s2 = m_o1 = m_o1g = m_o2 = m_ga = None

    n_cold = int(cold_trtllm.w13.shape[0])
    num_host = n_mov + n_cold
    if num_host <= 0:
        raise ValueError(f"{layer_name}: Grace TrtllmNvfp4 backing requires at least one host expert")

    w13_shape = (num_host, *cold_trtllm.w13.shape[1:])
    s13_shape = (num_host, *cold_trtllm.w13_scale.shape[1:])
    w2_shape = (num_host, *cold_trtllm.w2.shape[1:])
    s2_shape = (num_host, *cold_trtllm.w2_scale.shape[1:])

    def aligned(n: int) -> int:
        return (n + 255) // 256 * 256

    b_w13 = int(torch.Size(w13_shape).numel()) * cold_trtllm.w13.element_size()
    b_s13 = int(torch.Size(s13_shape).numel()) * cold_trtllm.w13_scale.element_size()
    b_w2 = int(torch.Size(w2_shape).numel()) * cold_trtllm.w2.element_size()
    b_s2 = int(torch.Size(s2_shape).numel()) * cold_trtllm.w2_scale.element_size()

    off_w13 = 0
    off_s13 = aligned(off_w13 + b_w13)
    off_w2 = aligned(off_s13 + b_s13)
    off_s2 = aligned(off_w2 + b_w2)
    total_bytes = aligned(off_s2 + b_s2)

    if host_allocator is not None:
        region = host_allocator(f"{layer_name}.grace_trtllm_experts", (total_bytes,), torch.uint8)
        buf = region.device_view
    elif torch.device(device).type == "cuda":
        raise ValueError(
            f"{layer_name}: Grace Tier-3 expert backing on CUDA requires a CoreStorage host_allocator "
            "(refusing to fall back to GPU HBM allocation)"
        )
    else:
        buf = persistent_empty((total_bytes,), dtype=torch.uint8, device=device)

    c2c_w13 = buf[off_w13 : off_w13 + b_w13].view(cold_trtllm.w13.dtype).view(w13_shape)
    c2c_s13 = buf[off_s13 : off_s13 + b_s13].view(cold_trtllm.w13_scale.dtype).view(s13_shape)
    c2c_w2 = buf[off_w2 : off_w2 + b_w2].view(cold_trtllm.w2.dtype).view(w2_shape)
    c2c_s2 = buf[off_s2 : off_s2 + b_s2].view(cold_trtllm.w2_scale.dtype).view(s2_shape)

    if n_mov > 0:
        c2c_w13[:n_mov].copy_(m_w13)
        c2c_s13[:n_mov].copy_(m_s13)
        c2c_w2[:n_mov].copy_(m_w2)
        c2c_s2[:n_mov].copy_(m_s2)
    if n_cold > 0:
        c2c_w13[n_mov:].copy_(cold_trtllm.w13)
        c2c_s13[n_mov:].copy_(cold_trtllm.w13_scale)
        c2c_w2[n_mov:].copy_(cold_trtllm.w2)
        c2c_s2[n_mov:].copy_(cold_trtllm.w2_scale)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    def _cat_hbm(mov_t: torch.Tensor | None, cold_t: torch.Tensor) -> torch.Tensor:
        if mov_t is not None and n_mov > 0:
            merged = torch.cat((mov_t, cold_t), dim=0).contiguous()
        else:
            merged = cold_t.contiguous()
        out = persistent_copy(merged.to(dtype=torch.float32, device=device))
        record_numeric_tensor(out)
        return out

    a1_shared = persistent_copy(cold_trtllm.input_global_scale.reshape(1).to(dtype=torch.float32, device=device))
    record_numeric_tensor(a1_shared)
    o1 = _cat_hbm(m_o1, cold_trtllm.output1_scale)
    o1g = _cat_hbm(m_o1g, cold_trtllm.output1_gate_scale)
    o2 = _cat_hbm(m_o2, cold_trtllm.output2_scale)
    ga = _cat_hbm(m_ga, cold_trtllm.gate_alpha)

    for t in (c2c_w13, c2c_s13, c2c_w2, c2c_s2):
        record_numeric_tensor(t)

    grace_trtllm = TrtllmNvfp4Experts(
        w13=c2c_w13,
        w13_scale=c2c_s13,
        w2=c2c_w2,
        w2_scale=c2c_s2,
        input_global_scale=a1_shared,
        output1_scale=o1,
        output1_gate_scale=o1g,
        output2_scale=o2,
        gate_alpha=ga,
    )
    return GraceTier3Experts(
        cute=None,
        trtllm=grace_trtllm,
        grace_preformatted_trtllm=True,
    )


def build_grace_trtllm_nvfp4_experts(
    w13_gpu: torch.Tensor,
    s13_gpu: torch.Tensor,
    w2_gpu: torch.Tensor,
    s2_gpu: torch.Tensor,
    scale_vectors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    host_allocator,
    layer_name: str,
    device: torch.device,
    shared_a1: torch.Tensor | None = None,
) -> GraceTier3Experts:
    """Prepare ``TrtllmNvfp4Experts`` (``MajorK + F8_128x4``) on GPU and copy directly into Grace HOST_NUMA."""
    from hyperflare_recipes.components.moe_sm103 import prepare_trtllm_nvfp4_experts

    w13_g, w2_g, a1, a2 = scale_vectors
    if shared_a1 is not None:
        a1 = torch.full_like(a1, float(shared_a1.reshape(-1)[0].item()))
    temp_trtllm = prepare_trtllm_nvfp4_experts(
        w13_gpu, s13_gpu, w2_gpu, s2_gpu, (w13_g, w2_g, a1, a2), persistent=False
    )
    return build_grace_trtllm_nvfp4_experts_from_parts(
        movable_trtllm=None,
        movable_slice=None,
        cold_trtllm=temp_trtllm,
        host_allocator=host_allocator,
        layer_name=layer_name,
        device=device,
    )


@cache
def _fp4_quantizer_module():
    from flashinfer.jit.fp4_quantization import gen_fp4_quantization_sm103_module

    return gen_fp4_quantization_sm103_module().build_and_load()


@torch.library.custom_op("flare::fp4_quantize_sm103", mutates_args=("x_fp4", "x_sf_raw"))
def _fp4_quantize_sm103_op(
    x_bf16: torch.Tensor,
    input_global_scale: torch.Tensor,
    x_fp4: torch.Tensor,
    x_sf_raw: torch.Tensor,
) -> None:
    _fp4_quantizer_module().fp4_quantize(
        x_bf16.contiguous(),
        input_global_scale,
        x_fp4,
        x_sf_raw,
        16,
        False,
        False,
        False,
        False,
        True,
        0,
    )


@_fp4_quantize_sm103_op.register_fake
def _fake_fp4_quantize_sm103_op(x_bf16, input_global_scale, x_fp4, x_sf_raw) -> None:
    pass


def quantize_bf16_activations_nvfp4(
    x_bf16: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 ``[M, H]`` activations to SM103 FlashInfer ``(x_fp4, x_sf)``."""
    tokens, hidden = x_bf16.shape
    x_fp4 = torch.empty((tokens, hidden // 2), dtype=torch.uint8, device=x_bf16.device)
    padded_rows = ((tokens + 127) // 128) * 128
    x_sf_raw = torch.empty((padded_rows, hidden // 16), dtype=torch.uint8, device=x_bf16.device)
    _fp4_quantize_sm103_op(x_bf16, input_global_scale, x_fp4, x_sf_raw)
    return x_fp4, x_sf_raw[:tokens].view(torch.float8_e4m3fn)


def register_trtllm_runner(runner: PreparedTrtllmTierRunner) -> int:
    """Register (or retrieve the existing) WeakHandleRegistry handle for ``runner``."""
    handle = getattr(runner, "_three_tier_handle", None)
    if handle is None or _TRTLLM_RUNNERS.get(handle) is not runner:
        handle = _TRTLLM_RUNNERS.register(runner)
        runner._three_tier_handle = handle
    return handle


def get_or_create_trtllm_runner(
    runner_cache: dict[tuple, PreparedTrtllmTierRunner],
    *,
    role: str,
    num_tokens: int,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    device: torch.device,
    template_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    body_arena: torch.Tensor | None = None,
    activation: str = "swiglu",
) -> PreparedTrtllmTierRunner:
    """Return a cached ``PreparedTrtllmTierRunner`` keyed by ``(role, num_tokens, num_local_experts)``."""
    key = (role, int(num_tokens), int(num_local_experts))
    runner = runner_cache.get(key)
    if runner is None:
        runner = PreparedTrtllmTierRunner(
            num_tokens=int(num_tokens),
            num_local_experts=int(num_local_experts),
            hidden_size=int(hidden_size),
            intermediate_size=int(intermediate_size),
            top_k=int(top_k),
            device=device,
            template_weights=template_weights,
            body_arena=body_arena,
            activation=activation,
        )
        runner_cache[key] = runner
    register_trtllm_runner(runner)
    return runner


@torch.library.custom_op("flare::trtllm_tier_run", mutates_args=("output",))
def trtllm_tier_run(
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    output1_scale: torch.Tensor,
    output1_gate_scale: torch.Tensor,
    output2_scale: torch.Tensor,
    gate_alpha: torch.Tensor,
    output: torch.Tensor,
    runner_handle: int,
) -> None:
    _TRTLLM_RUNNERS[int(runner_handle)].run(
        x_fp4,
        x_sf,
        topk_ids,
        topk_weights,
        w13,
        w13_scale,
        w2,
        w2_scale,
        output1_scale,
        output1_gate_scale,
        output2_scale,
        gate_alpha,
        output,
    )


@trtllm_tier_run.register_fake
def _fake_trtllm_tier_run(
    x_fp4,
    x_sf,
    topk_ids,
    topk_weights,
    w13,
    w13_scale,
    w2,
    w2_scale,
    output1_scale,
    output1_gate_scale,
    output2_scale,
    gate_alpha,
    output,
    runner_handle,
) -> None:
    pass


class ParallaxPrefillStager:
    """1-buffer pre-attention selective raw 4-plane 1D TMA prefill stager (zero CSF, ~2.5 GiB).

    Built for single-GPU GB300 TP1 Parallax where Grace backing experts are stored directly in
    ``TrtllmNvfp4Experts`` ``MajorK + F8_128x4`` layout.

    * Pre-attention (``M >= 1024``): subsamples up to 512 rows, predicts cold experts, and
      dispatches selective TMA staging to the 8-SM mover while MLA attention runs.
    * Post-attention: snapshots ``live_slot_map`` under Dekker RCU, compacts only unpredicted
      delta cold experts into ``[pred_count..total_count-1]``, dispatches delta TMA overlapping
      Shared MLP + HBM MoE, waits on pred+delta TMA, and executes staged Cold ``PreparedTrtllmTierRunner``.
    * 100% static-shape & CUDA-graph-capturable (zero ``.item()``, zero ``torch.nonzero``).
    """

    def __init__(
        self,
        *,
        max_staged_rows: int,
        hidden_size: int,
        intermediate_size: int,
        max_r0_experts: int,
        max_host_experts: int,
        device: torch.device,
        body_arena: torch.Tensor | None = None,
    ):
        self.num_buffers = 1
        self.max_staged_rows = int(max_staged_rows)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.max_r0_experts = int(max_r0_experts)
        self.max_host_experts = int(max_host_experts)
        self.device = torch.device(device)
        self.body_arena = body_arena

        def aligned(n: int) -> int:
            return (n + 255) // 256 * 256

        w13_shape = (self.max_staged_rows, 2 * self.intermediate_size, self.hidden_size // 2)
        s13_shape = (self.max_staged_rows, 2 * self.intermediate_size, self.hidden_size // 16)
        w2_shape = (self.max_staged_rows, self.hidden_size, self.intermediate_size // 2)
        s2_shape = (self.max_staged_rows, self.hidden_size, self.intermediate_size // 16)

        b_w13 = int(torch.Size(w13_shape).numel())
        b_s13 = int(torch.Size(s13_shape).numel())
        b_w2 = int(torch.Size(w2_shape).numel())
        b_s2 = int(torch.Size(s2_shape).numel())
        off_w13 = 0
        off_s13 = aligned(off_w13 + b_w13)
        off_w2 = aligned(off_s13 + b_s13)
        off_s2 = aligned(off_w2 + b_w2)
        total_bytes = aligned(off_s2 + b_s2)
        self.arena_bytes = total_bytes

        self.arena = torch.zeros((total_bytes,), dtype=torch.uint8, device=self.device)
        self.w13 = self.arena[off_w13 : off_w13 + b_w13].view(w13_shape)
        self.w13_scale = self.arena[off_s13 : off_s13 + b_s13].view(torch.float8_e4m3fn).view(s13_shape)
        self.w2 = self.arena[off_w2 : off_w2 + b_w2].view(w2_shape)
        self.w2_scale = self.arena[off_s2 : off_s2 + b_s2].view(torch.float8_e4m3fn).view(s2_shape)

        self.output1_scale = torch.ones((self.max_staged_rows,), dtype=torch.float32, device=self.device)
        self.output1_gate_scale = torch.ones((self.max_staged_rows,), dtype=torch.float32, device=self.device)
        self.output2_scale = torch.ones((self.max_staged_rows,), dtype=torch.float32, device=self.device)
        self.gate_alpha = torch.ones((self.max_staged_rows,), dtype=torch.float32, device=self.device)

        self.cold_hit_flags = torch.zeros((max(1, self.max_host_experts),), dtype=torch.int32, device=self.device)
        self.r0_to_staged_slot = torch.full((max(1, self.max_host_experts),), -1, dtype=torch.int32, device=self.device)
        self.pred_src_experts = torch.zeros((self.max_staged_rows,), dtype=torch.int32, device=self.device)
        self.delta_src_experts = torch.zeros((self.max_staged_rows,), dtype=torch.int32, device=self.device)
        self.all_src_experts = torch.zeros((self.max_staged_rows,), dtype=torch.int32, device=self.device)
        self.pred_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.delta_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.total_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.pred_req_seq = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.delta_req_seq = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.live_snapshot = torch.full((max(1, self.max_r0_experts),), -1, dtype=torch.int32, device=self.device)
        self.order_token = torch.zeros((1,), dtype=torch.int32, device=self.device)

        self.layers: dict[int, tuple[GraceTier3Experts, KuiperDynamicTier]] = {}
        self.handle = _PARALLAX_STAGERS.register(self)

    def register_layer(self, layer_idx: int, tier3: GraceTier3Experts, dynamic_tier: KuiperDynamicTier) -> None:
        if not tier3.grace_preformatted_trtllm or tier3.trtllm is None:
            raise ValueError(f"layer {layer_idx}: ParallaxPrefillStager requires preformatted TrtllmNvfp4Experts Grace storage")
        if dynamic_tier.max_cold > self.max_staged_rows:
            raise ValueError(
                f"layer {layer_idx}: max_cold={dynamic_tier.max_cold} exceeds stager max_staged_rows={self.max_staged_rows}"
            )
        if dynamic_tier.num_host_experts > self.max_host_experts:
            raise ValueError(
                f"layer {layer_idx}: num_host_experts={dynamic_tier.num_host_experts} "
                f"exceeds stager max_host_experts={self.max_host_experts}"
            )
        if dynamic_tier.num_r0_experts > self.max_r0_experts:
            raise ValueError(
                f"layer {layer_idx}: num_r0_experts={dynamic_tier.num_r0_experts} "
                f"exceeds stager max_r0_experts={self.max_r0_experts}"
            )
        self.layers[int(layer_idx)] = (tier3, dynamic_tier)

    def template_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.w13, self.w13_scale, self.w2, self.w2_scale, self.output1_scale)

    def export_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        all_t = (
            self.arena,
            self.output1_scale,
            self.output1_gate_scale,
            self.output2_scale,
            self.gate_alpha,
            self.cold_hit_flags,
            self.r0_to_staged_slot,
            self.pred_src_experts,
            self.delta_src_experts,
            self.all_src_experts,
            self.pred_count,
            self.delta_count,
            self.total_count,
            self.pred_req_seq,
            self.delta_req_seq,
            self.live_snapshot,
            self.order_token,
        )
        return tuple(
            (int(t.data_ptr()), int(t.numel() * t.element_size()))
            for t in all_t
            if t.device.type == "cuda"
        )

    def _eager_fallback_copy_all(self, tier3: GraceTier3Experts, total_count: int) -> None:
        """Direct GPU copy fallback when persistent mover worker is unbound (e.g. unit tests)."""
        if total_count <= 0 or tier3.trtllm is None:
            return
        sel = self.all_src_experts[:total_count].long()
        self.w13[:total_count].copy_(tier3.trtllm.w13.index_select(0, sel))
        self.w13_scale[:total_count].copy_(tier3.trtllm.w13_scale.index_select(0, sel))
        self.w2[:total_count].copy_(tier3.trtllm.w2.index_select(0, sel))
        self.w2_scale[:total_count].copy_(tier3.trtllm.w2_scale.index_select(0, sel))

    def do_pre_attn_prefetch(
        self,
        layer_idx: int,
        pred_ids: torch.Tensor,
        num_global_experts: int,
    ) -> None:
        _, dyn = self.layers[int(layer_idx)]
        self.cold_hit_flags[: dyn.num_host_experts].zero_()
        self.r0_to_staged_slot[: dyn.num_host_experts].fill_(-1)
        self.pred_req_seq.zero_()
        self.pred_count.zero_()

        if pred_ids.device.type != "cuda":
            valid = (pred_ids >= 0) & (pred_ids < num_global_experts)
            r0 = torch.where(valid, dyn.global_to_r0_map[torch.where(valid, pred_ids, 0).long()], -1)
            r0_ok = valid & (r0 >= 0) & (r0 < dyn.num_host_experts)
            live = torch.where(r0_ok, dyn.live_slot_map[torch.where(r0_ok, r0, 0).long()], 0)
            cold_r0 = torch.unique(r0[r0_ok & (live < 0)], sorted=True)
            cnt = min(int(cold_r0.numel()), self.max_staged_rows)
            if cnt > 0:
                self.pred_src_experts[:cnt].copy_(cold_r0[:cnt].to(torch.int32))
                self.all_src_experts[:cnt].copy_(cold_r0[:cnt].to(torch.int32))
                self.r0_to_staged_slot[cold_r0[:cnt].long()] = torch.arange(cnt, dtype=torch.int32, device=self.device)
            self.pred_count[0] = cnt
            return

        # Latch stage_in_flight BEFORE scanning live_slot_map so background decode swaps pause
        # before _parallax_mark_pred_cold_kernel runs (eliminating the pre-attention swap window).
        # Balanced by launch_kuiper_prefill_exit in do_exit_hbm_and_wait_stage.
        binding = None
        if dyn.mover_binding_handle > 0 and dyn.queue_header is not None:
            from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

            binding = _resolve_mover_binding(dyn.mover_binding_handle)
            binding.launch_stage_in_flight_latch(dyn.queue_header)

        total = int(pred_ids.numel())
        block = 256
        _parallax_mark_pred_cold_kernel[(triton.cdiv(total, block),)](
            pred_ids,
            dyn.global_to_r0_map,
            dyn.live_slot_map,
            self.cold_hit_flags,
            TOTAL=total,
            NUM_GLOBAL=int(num_global_experts),
            NUM_R0=int(dyn.num_r0_experts),
            NUM_HOST=int(dyn.num_host_experts),
            BLOCK=block,
            num_warps=4,
        )
        block_e = triton.next_power_of_2(max(32, int(dyn.num_host_experts)))
        _parallax_compact_pred_list_kernel[(1,)](
            self.cold_hit_flags,
            self.pred_src_experts,
            self.all_src_experts,
            self.r0_to_staged_slot,
            self.pred_count,
            NUM_HOST=int(dyn.num_host_experts),
            MAX_STAGED=self.max_staged_rows,
            BLOCK_E=block_e,
            num_warps=4,
        )
        if binding is not None:
            binding.launch_selective_stage_request(
                dyn.queue_header,
                int(dyn.mover_layer_idx),
                self.w13,
                self.w13_scale,
                self.w2,
                self.w2_scale,
                self.pred_src_experts,
                self.pred_count,
                self.pred_req_seq,
                self.max_staged_rows,
                None,
                host_plane0=dyn.host_planes[0],
                host_plane1=dyn.host_planes[1],
                host_plane2=dyn.host_planes[2],
                host_plane3=dyn.host_planes[3],
            )

    def do_delta_and_remap(
        self,
        layer_idx: int,
        ids: torch.Tensor,
        route_w: torch.Tensor,
        t1_ids: torch.Tensor,
        t1_w: torch.Tensor,
        t3_ids: torch.Tensor,
        t3_w: torch.Tensor,
        num_global_experts: int,
        use_pre_attn: bool,
    ) -> None:
        tier3, dyn = self.layers[int(layer_idx)]
        self.delta_req_seq.zero_()
        self.delta_count.zero_()
        self.cold_hit_flags[: dyn.num_host_experts].zero_()
        if not use_pre_attn:
            self.r0_to_staged_slot[: dyn.num_host_experts].fill_(-1)
            self.pred_count.zero_()
            self.pred_req_seq.zero_()

        # 1. Enter Dekker RCU and snapshot live_slot_map (pauses background decode swaps).
        #    When use_pre_attn=True, stage_in_flight was already latched in do_pre_attn_prefetch
        #    before _parallax_mark_pred_cold_kernel, so pass an empty queue_header here to keep
        #    stage_in_flight +1/-1 balanced with do_exit_hbm_and_wait_stage.
        if ids.device.type == "cuda" and dyn.mover_binding_handle > 0:
            from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

            qhdr = (
                dyn.queue_header
                if (not use_pre_attn and dyn.queue_header is not None)
                else torch.empty((0,), dtype=torch.uint8, device=self.device)
            )
            _resolve_mover_binding(dyn.mover_binding_handle).launch_kuiper_prefill_snapshot(
                dyn.live_slot_map,
                dyn.layer_epoch,
                qhdr,
                self.live_snapshot,
            )
        else:
            self.live_snapshot[: dyn.num_r0_experts].copy_(dyn.live_slot_map)

        # 2. Split HBM routes (with sentinel num_hbm_slots), compact delta cold list, gather scalars, remap cold routes.
        if ids.device.type != "cuda":
            valid = (ids >= 0) & (ids < num_global_experts)
            r0 = torch.where(valid, dyn.global_to_r0_map[torch.where(valid, ids, 0).long()], -1)
            r0_ok = valid & (r0 >= 0) & (r0 < dyn.num_r0_experts)
            hbm = torch.where(r0_ok, self.live_snapshot[torch.where(r0_ok, r0, 0).long()], -1)
            in_hbm = r0_ok & (hbm >= 0) & (hbm < dyn.num_hbm_slots)
            in_cold = r0_ok & (hbm < 0) & (r0 < dyn.num_host_experts)
            t1_ids.copy_(torch.where(in_hbm, hbm, dyn.num_hbm_slots).to(torch.int32))
            t1_w.copy_(torch.where(in_hbm, route_w, torch.zeros_like(route_w)))

            base_off = int(self.pred_count[0].item()) if use_pre_attn else 0
            cold_unique = torch.unique(r0[in_cold], sorted=True)
            delta_list = [int(e.item()) for e in cold_unique if int(self.r0_to_staged_slot[int(e.item())].item()) < 0]
            rem = max(0, self.max_staged_rows - base_off)
            delta_list = delta_list[:rem]
            for d_idx, e_id in enumerate(delta_list):
                slot = base_off + d_idx
                self.delta_src_experts[d_idx] = e_id
                self.all_src_experts[slot] = e_id
                self.r0_to_staged_slot[e_id] = slot
            d_cnt = len(delta_list)
            tot_cnt = base_off + d_cnt
            self.delta_count[0] = d_cnt
            self.total_count[0] = tot_cnt
            if tot_cnt > 0:
                sel = self.all_src_experts[:tot_cnt].long()
                sc = dyn.host_scalars.index_select(0, sel)
                self.output1_scale[:tot_cnt].copy_(sc[:, 0])
                self.output1_gate_scale[:tot_cnt].copy_(sc[:, 1])
                self.output2_scale[:tot_cnt].copy_(sc[:, 2])
                self.gate_alpha[:tot_cnt].copy_(sc[:, 3])
                self._eager_fallback_copy_all(tier3, tot_cnt)
            c_slot = torch.where(in_cold, self.r0_to_staged_slot[torch.where(in_cold, r0, 0).long()], -1)
            cold_ok = in_cold & (c_slot >= 0) & (c_slot < self.max_staged_rows)
            t3_ids.copy_(torch.where(cold_ok, c_slot, self.max_staged_rows).to(torch.int32))
            t3_w.copy_(torch.where(cold_ok, route_w, torch.zeros_like(route_w)))
            return

        total = int(ids.numel())
        block = 256
        _parallax_mark_and_split_hbm_kernel[(triton.cdiv(total, block),)](
            ids,
            route_w,
            dyn.global_to_r0_map,
            self.live_snapshot,
            self.cold_hit_flags,
            t1_ids,
            t1_w,
            TOTAL=total,
            NUM_GLOBAL=int(num_global_experts),
            NUM_R0=int(dyn.num_r0_experts),
            NUM_HOST=int(dyn.num_host_experts),
            HBM_SENTINEL=int(dyn.num_hbm_slots),
            BLOCK=block,
            num_warps=4,
        )
        block_e = triton.next_power_of_2(max(32, int(dyn.num_host_experts)))
        _parallax_compact_delta_and_scalars_kernel[(1,)](
            self.cold_hit_flags,
            self.r0_to_staged_slot,
            self.pred_count,
            self.delta_src_experts,
            self.all_src_experts,
            self.delta_count,
            self.total_count,
            dyn.host_scalars,
            self.output1_scale,
            self.output1_gate_scale,
            self.output2_scale,
            self.gate_alpha,
            NUM_HOST=int(dyn.num_host_experts),
            MAX_STAGED=self.max_staged_rows,
            BLOCK_E=block_e,
            USE_PRE_ATTN=bool(use_pre_attn),
            num_warps=4,
        )
        _parallax_remap_cold_routes_kernel[(triton.cdiv(total, block),)](
            ids,
            route_w,
            dyn.global_to_r0_map,
            self.live_snapshot,
            self.r0_to_staged_slot,
            t3_ids,
            t3_w,
            TOTAL=total,
            NUM_GLOBAL=int(num_global_experts),
            NUM_R0=int(dyn.num_r0_experts),
            NUM_HOST=int(dyn.num_host_experts),
            COLD_SENTINEL=self.max_staged_rows,
            BLOCK=block,
            num_warps=4,
        )
        if dyn.mover_binding_handle > 0 and dyn.queue_header is not None:
            from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

            _resolve_mover_binding(dyn.mover_binding_handle).launch_selective_stage_request(
                dyn.queue_header,
                int(dyn.mover_layer_idx),
                self.w13,
                self.w13_scale,
                self.w2,
                self.w2_scale,
                self.delta_src_experts,
                self.delta_count,
                self.delta_req_seq,
                self.max_staged_rows,
                self.pred_count if use_pre_attn else None,
                host_plane0=dyn.host_planes[0],
                host_plane1=dyn.host_planes[1],
                host_plane2=dyn.host_planes[2],
                host_plane3=dyn.host_planes[3],
            )
        else:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "ParallaxPrefillStager requires an active mover binding during CUDA graph capture"
                )
            self._eager_fallback_copy_all(tier3, int(self.total_count[0].item()))

    def do_exit_hbm_and_wait_stage(self, layer_idx: int, use_pre_attn: bool) -> None:
        _, dyn = self.layers[int(layer_idx)]
        if self.device.type == "cuda" and dyn.mover_binding_handle > 0:
            from hyperflare_recipes.components.sm103_expert_mover import _resolve_mover_binding

            binding = _resolve_mover_binding(dyn.mover_binding_handle)
            qhdr = dyn.queue_header if dyn.queue_header is not None else torch.empty((0,), dtype=torch.uint8, device=self.device)
            # Release Dekker epoch-RCU right after HBM MoE finishes (Cold reads stager arena only).
            binding.launch_kuiper_prefill_exit(dyn.layer_epoch, qhdr)
            if dyn.queue_header is not None:
                if use_pre_attn:
                    binding.launch_wait_stage_complete(dyn.queue_header, self.pred_req_seq)
                binding.launch_wait_stage_complete(dyn.queue_header, self.delta_req_seq)


@torch.library.custom_op(
    "flare::parallax_prefill_pre_attn",
    mutates_args=("w13", "w13_scale", "w2", "w2_scale", "queue_header", "order_token"),
)
def parallax_prefill_pre_attn(
    pred_ids: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    queue_header: torch.Tensor | None,
    order_token: torch.Tensor,
    stager_handle: int,
    layer_idx: int,
    num_global_experts: int,
) -> None:
    del w13, w13_scale, w2, w2_scale, queue_header, order_token
    _PARALLAX_STAGERS[int(stager_handle)].do_pre_attn_prefetch(
        int(layer_idx),
        pred_ids,
        int(num_global_experts),
    )


@parallax_prefill_pre_attn.register_fake
def _fake_parallax_prefill_pre_attn(
    pred_ids, w13, w13_scale, w2, w2_scale, queue_header, order_token, stager_handle, layer_idx, num_global_experts
) -> None:
    pass


@torch.library.custom_op(
    "flare::parallax_prefill_delta_remap",
    mutates_args=(
        "w13",
        "w13_scale",
        "w2",
        "w2_scale",
        "output1_scale",
        "output1_gate_scale",
        "output2_scale",
        "gate_alpha",
        "layer_epoch",
        "queue_header",
        "order_token",
        "t1_ids",
        "t1_w",
        "t3_ids",
        "t3_w",
    ),
)
def parallax_prefill_delta_remap(
    ids: torch.Tensor,
    route_w: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    output1_scale: torch.Tensor,
    output1_gate_scale: torch.Tensor,
    output2_scale: torch.Tensor,
    gate_alpha: torch.Tensor,
    layer_epoch: torch.Tensor,
    queue_header: torch.Tensor | None,
    order_token: torch.Tensor,
    t1_ids: torch.Tensor,
    t1_w: torch.Tensor,
    t3_ids: torch.Tensor,
    t3_w: torch.Tensor,
    stager_handle: int,
    layer_idx: int,
    num_global_experts: int,
    use_pre_attn: bool,
) -> None:
    del (
        w13,
        w13_scale,
        w2,
        w2_scale,
        output1_scale,
        output1_gate_scale,
        output2_scale,
        gate_alpha,
        layer_epoch,
        queue_header,
        order_token,
    )
    _PARALLAX_STAGERS[int(stager_handle)].do_delta_and_remap(
        int(layer_idx),
        ids,
        route_w,
        t1_ids,
        t1_w,
        t3_ids,
        t3_w,
        int(num_global_experts),
        bool(use_pre_attn),
    )


@parallax_prefill_delta_remap.register_fake
def _fake_parallax_prefill_delta_remap(
    ids,
    route_w,
    w13,
    w13_scale,
    w2,
    w2_scale,
    output1_scale,
    output1_gate_scale,
    output2_scale,
    gate_alpha,
    layer_epoch,
    queue_header,
    order_token,
    t1_ids,
    t1_w,
    t3_ids,
    t3_w,
    stager_handle,
    layer_idx,
    num_global_experts,
    use_pre_attn,
) -> None:
    pass


@torch.library.custom_op(
    "flare::parallax_prefill_exit_and_wait",
    mutates_args=("w13", "w13_scale", "w2", "w2_scale", "layer_epoch", "queue_header", "order_token"),
)
def parallax_prefill_exit_and_wait(
    hbm_dependency: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    layer_epoch: torch.Tensor,
    queue_header: torch.Tensor | None,
    order_token: torch.Tensor,
    stager_handle: int,
    layer_idx: int,
    use_pre_attn: bool,
) -> None:
    del hbm_dependency, w13, w13_scale, w2, w2_scale, layer_epoch, queue_header, order_token
    _PARALLAX_STAGERS[int(stager_handle)].do_exit_hbm_and_wait_stage(int(layer_idx), bool(use_pre_attn))


@parallax_prefill_exit_and_wait.register_fake
def _fake_parallax_prefill_exit_and_wait(
    hbm_dependency,
    w13,
    w13_scale,
    w2,
    w2_scale,
    layer_epoch,
    queue_header,
    order_token,
    stager_handle,
    layer_idx,
    use_pre_attn,
) -> None:
    pass


class PreparedThreeTierMoE:
    """Single-GPU TP1 GB300 SM103 Parallax MoE block (MegaMoE decode + 1-buffer TMA prefill + fallback)."""

    def __init__(
        self,
        *,
        layer_idx: int,
        moe_step_idx: int,
        source: torch.Tensor,
        weights,
        parallax_stager: ParallaxPrefillStager | None = None,
        mega_runtime=None,
        mega_lane_clusters: int = 4,
        mega_steal: bool = False,
        trtllm_hbm_runner: PreparedTrtllmTierRunner | None = None,
        trtllm_cold_runner: PreparedTrtllmTierRunner | None = None,
        trtllm_grace_direct_runner: PreparedTrtllmTierRunner | None = None,
        routed_scaling_factor: float = 2.5,
        top_k: int = 8,
        num_experts: int = 256,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
        from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
        from hyperflare_recipes.components.moe_sm103 import Sm103Experts, Sm103RoutedExperts, TrtllmNvfp4Experts

        tokens, hidden = source.shape
        device = source.device
        self.layer_idx = int(layer_idx)
        self.moe_step_idx = int(moe_step_idx)
        self.tokens = int(tokens)
        self.hidden_size = int(hidden)
        self.top_k = int(top_k)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.num_experts = int(num_experts)
        self.parallax_stager = parallax_stager
        self.trtllm_hbm_runner = trtllm_hbm_runner
        self.trtllm_cold_runner = trtllm_cold_runner
        self.trtllm_grace_direct_runner = trtllm_grace_direct_runner
        self._trtllm_hbm_handle = register_trtllm_runner(trtllm_hbm_runner) if trtllm_hbm_runner is not None else 0
        self._trtllm_cold_handle = register_trtllm_runner(trtllm_cold_runner) if trtllm_cold_runner is not None else 0
        self._trtllm_grace_direct_handle = (
            register_trtllm_runner(trtllm_grace_direct_runner) if trtllm_grace_direct_runner is not None else 0
        )
        self.weights = weights
        self.router_weight = weights.router
        self.correction_bias = weights.correction_bias
        self.dynamic_tier: KuiperDynamicTier | None = getattr(weights, "dynamic_tier", None)
        self.grace_preformatted_trtllm = bool(
            weights.tier3_grace is not None and getattr(weights.tier3_grace, "grace_preformatted_trtllm", False)
        )
        self.use_parallax_prefill = bool(
            tokens > DECODE_DIRECT_C2C_MAX_TOKENS
            and parallax_stager is not None
            and self.dynamic_tier is not None
            and self.grace_preformatted_trtllm
        )
        self.use_pre_attn_prefetch = bool(
            self.use_parallax_prefill and tokens >= PARALLAX_PREFILL_PRE_ATTN_MIN_TOKENS
        )
        self.tier1_map, self.tier3_map = weights.tier_maps

        # Shared MLP is used across ALL modes (including MegaMoE fused epilogue!).
        if examples is not None:
            shared_scratch = MLPScratch(
                gate_up=declaration_tensor(examples, "glm5.moe.sh_gu", (tokens, 2 * weights.shared_intermediate_size), torch.bfloat16, device),
                intermediate=declaration_tensor(examples, "glm5.moe.sh_int", (tokens, weights.shared_intermediate_size), torch.bfloat16, device),
                output=declaration_tensor(examples, "glm5.moe.sh_out", (tokens, hidden), torch.bfloat16, device),
            )
        else:
            shared_scratch = MLPScratch.allocate(tokens, hidden, weights.shared_intermediate_size, device)
        self.shared_mlp = PreparedMLP(
            source,
            weights.shared,
            shared_scratch.gate_up,
            shared_scratch.intermediate,
            shared_scratch.output,
            session=session,
            name=f"{name}.shared",
            workspace=workspace,
            swiglu_limit=float("inf"),
            round_silu=False,
            activation_mode="auto",
        ).functional(session=session)

        # Mode 1: Standalone 1-GPU SM103 MegaMoE for TP1 decode (M <= 64).
        self.mega_moe = None
        self.mega_layer = None
        self.mega_error_flag: torch.Tensor | None = None
        self.a1_gscale = (
            weights.tier1_hbm.input_global_scale
            if isinstance(weights.tier1_hbm, TrtllmNvfp4Experts)
            else None
        )
        if (
            mega_runtime is not None
            and self.dynamic_tier is not None
            and self.grace_preformatted_trtllm
            and tokens <= DECODE_DIRECT_C2C_MAX_TOKENS
            and weights.tier1_hbm is not None
            and weights.tier3_grace is not None
            and weights.tier3_grace.trtllm is not None
        ):
            mod = _import_kuiper_megamoe()
            hbm = weights.tier1_hbm
            t3 = weights.tier3_grace.trtllm
            mv = mod.MegaWeightsView(
                mega_runtime,
                w13=hbm.w13,
                s13=hbm.w13_scale,
                w2=hbm.w2,
                s2=hbm.w2_scale,
                output1_scale=hbm.output1_scale,
                output1_gate_scale=hbm.output1_gate_scale,
                output2_scale=hbm.output2_scale,
                host=(
                    t3.w13,
                    t3.w13_scale,
                    t3.w2,
                    t3.w2_scale,
                    t3.output1_scale,
                    t3.output1_gate_scale,
                    t3.output2_scale,
                ),
            )
            mover_layer_idx = int(self.dynamic_tier.mover_layer_idx)
            if mover_layer_idx < 0:
                raise ValueError(
                    f"layer {self.layer_idx}: Mode 1 MegaMoE requires dynamic_tier.mover_layer_idx >= 0, "
                    f"got {mover_layer_idx}"
                )
            self.mega_layer = mod.PreparedKuiperMegaLayer(
                runtime=mega_runtime,
                weights=mv,
                layer_idx=self.layer_idx,
                moe_step_idx=mover_layer_idx,
                route_scale=self.routed_scaling_factor,
                lane_clusters=int(mega_lane_clusters),
                steal=bool(mega_steal),
                num_r0_experts=int(self.dynamic_tier.num_r0_experts),
                max_predict_rows=int(self.dynamic_tier.max_predict_rows),
            )
            self.mega_moe = mod.PreparedKuiperMegaMoE(
                self.mega_layer,
                use_dynamic_mover=True,
            )
            self.mega_error_flag = getattr(mega_runtime, "error_flag", None)
            self.router_proj = None
            self.router = None
            self.tier1 = None
            self.tier1_slices = ()
            self.tier1_by_size = {}
            self.tier3 = None
            self.tier3_slices = ()
            self.tier3_by_size = {}
            return

        router_logits = declaration_tensor(examples, "glm5.moe.router_logits", (tokens, num_experts), torch.float32, device)
        if examples is not None:
            r_weights = declaration_tensor(examples, "glm5.moe.r_weights", (tokens, top_k), torch.float32, device)
            r_weights.fill_(1.0 / top_k)
            router_scratch = RouterScratch(
                selected_logits=declaration_tensor(examples, "glm5.moe.r_logits", (tokens, top_k), torch.float32, device),
                ids=declaration_tensor(examples, "glm5.moe.r_ids", (tokens, top_k), torch.int32, device),
                weights=r_weights,
            )
        else:
            router_scratch = RouterScratch.allocate(tokens, device, experts=num_experts, top_k=top_k)
        self.router_proj = UnquantizedProjection(
            source,
            weights.router,
            router_logits,
            session=session,
            name=f"{name}.router_proj",
        ).functional(session=session)
        self.router = PreparedRouter(
            router_logits,
            router_scratch,
            session=session,
            name=f"{name}.router",
            score_func="sigmoid",
            renormalize=True,
            routed_scaling_factor=float(routed_scaling_factor),
            correction_bias=weights.correction_bias,
        ).functional(session=session)

        self.tier1 = None
        self.tier1_slices: tuple[tuple[int, int], ...] = ()
        self.tier1_by_size: dict[int, object] = {}
        self.use_trtllm_tier_runners = bool(
            self.trtllm_hbm_runner is not None
            and (self.use_parallax_prefill or self.grace_preformatted_trtllm)
        )
        if weights.tier1_hbm is not None and not self.use_trtllm_tier_runners:
            t1_out = declaration_tensor(examples, "glm5.moe.t1_out", (tokens, hidden), torch.bfloat16, device)
            t1_limit = _trtllm_max_tokens_for_experts(weights.tier1_hbm.num_experts)
            self.tier1_slices = tuple((s, min(s + t1_limit, tokens)) for s in range(0, tokens, t1_limit))
            for cnt in sorted({e - s for s, e in self.tier1_slices}):
                suffix = "" if cnt == tokens else f".chunk{cnt}"
                self.tier1_by_size[cnt] = PreparedRoutedExperts(
                    source[:cnt],
                    weights.tier1_hbm,
                    router_scratch.ids[:cnt],
                    router_scratch.weights[:cnt],
                    t1_out[:cnt],
                    session=session,
                    name=f"{name}.tier1_hbm{suffix}",
                    workspace=workspace,
                ).functional(session=session)
            self.tier1 = self.tier1_by_size[self.tier1_slices[0][1] - self.tier1_slices[0][0]]

        self.tier3 = None
        self.tier3_slices: tuple[tuple[int, int], ...] = ()
        self.tier3_by_size: dict[int, object] = {}
        if weights.tier3_grace is not None and not self.use_trtllm_tier_runners:
            t3_out = declaration_tensor(examples, "glm5.moe.t3_out", (tokens, hidden), torch.bfloat16, device)
            self.tier3_slices = ((0, tokens),)
            if isinstance(weights.tier3_grace.cute, Sm103Experts):
                self.tier3 = Sm103RoutedExperts(
                    source,
                    weights.tier3_grace.cute,
                    router_scratch.ids,
                    router_scratch.weights,
                    t3_out,
                    session=session,
                    name=f"{name}.tier3_c2c",
                    workspace=workspace,
                ).functional(session=session)
            else:
                self.tier3 = PreparedRoutedExperts(
                    source,
                    weights.tier3_grace.cute,
                    router_scratch.ids,
                    router_scratch.weights,
                    t3_out,
                    session=session,
                    name=f"{name}.tier3_c2c",
                    workspace=workspace,
                ).functional(session=session)
            self.tier3_by_size[tokens] = self.tier3

    def prefetch_pre_attn(
        self,
        hidden_pre_attn: torch.Tensor,
        post_attn_norm_weight: torch.Tensor,
        rms_norm_eps: float,
    ) -> None:
        """TP1 Parallax pre-attention selective TMA prefetch (overlaps 8-SM mover with MLA attention)."""
        if not self.use_pre_attn_prefetch or self.parallax_stager is None:
            return
        m = int(hidden_pre_attn.shape[0])
        sample_rows = min(m, PARALLAX_PREFILL_PRE_ATTN_SAMPLE_TOKENS)
        stride = max(1, m // sample_rows)
        sub = hidden_pre_attn[::stride][:sample_rows]
        sub_f = sub.to(torch.float32)
        inv_rms = torch.rsqrt(sub_f.pow(2).mean(dim=-1, keepdim=True) + float(rms_norm_eps))
        normed = (sub_f * inv_rms).to(torch.bfloat16) * post_attn_norm_weight
        pred_logits = torch.matmul(normed, self.router_weight.t()).to(torch.float32)
        scores = torch.sigmoid(pred_logits)
        biased = scores + self.correction_bias.unsqueeze(0)
        pred_ids = torch.topk(biased, k=self.top_k, dim=-1, sorted=False).indices.to(torch.int32).contiguous()
        stager = self.parallax_stager
        dyn = self.dynamic_tier
        parallax_prefill_pre_attn(
            pred_ids,
            stager.w13,
            stager.w13_scale,
            stager.w2,
            stager.w2_scale,
            None if dyn is None else dyn.queue_header,
            stager.order_token,
            stager.handle,
            self.layer_idx,
            self.num_experts,
        )

    def _run_tier1(self, hidden_states: torch.Tensor, t1_ids: torch.Tensor, t1_w: torch.Tensor) -> torch.Tensor:
        if len(self.tier1_slices) == 1:
            return self.tier1(hidden_states, t1_ids, t1_w)
        parts = [
            self.tier1_by_size[end - start](hidden_states[start:end], t1_ids[start:end], t1_w[start:end])
            for start, end in self.tier1_slices
        ]
        return torch.cat(parts, dim=0)

    def __call__(self, hidden_states: torch.Tensor, *, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        dyn = self.dynamic_tier

        # Mode 1: Standalone 1-GPU SM103 MegaMoE decode (M <= 64).
        if self.mega_moe is not None and dyn is not None:
            shared_out = self.shared_mlp(hidden_states)
            if valid_mask is not None:
                # Inactive rows carry finite embeddings (decoder.py embeds token 0) and glm53_route_mega.cu
                # masks padded rows out of routing, predict_ring, and GEMM tiles so routed acc stays 0.0f.
                # Mask shared_out once so fused combine writes exact 0.0 for inactive rows.
                padding_mask = ~valid_mask
                sh_in = shared_out.masked_fill(padding_mask[:, None], 0).contiguous()
                padding = padding_mask.to(torch.uint8).contiguous()
            else:
                sh_in = shared_out.contiguous()
                padding = None
            return self.mega_moe.forward(
                hidden_states.contiguous(),
                self.router_weight,
                self.correction_bias,
                self.a1_gscale,
                global_to_r0_map=dyn.global_to_r0_map,
                live_slot_map=dyn.live_slot_map,
                shared_out=sh_in,
                error_flag=self.mega_error_flag,
                layer_epoch=dyn.layer_epoch,
                mover_queue_hdr=dyn.queue_header,
                padding=padding,
            )

        logits = self.router_proj(hidden_states).to(torch.float32)
        routes = self.router(logits)
        ids, route_w = routes.ids, routes.weights
        if valid_mask is not None:
            ids = torch.where(valid_mask[:, None], ids, -1)
            route_w = torch.where(valid_mask[:, None], route_w, torch.zeros_like(route_w))

        # Mode 2: TP1 Parallax Prefill (M > 64) with 1-buffer selective TMA stager + PreparedTrtllmTierRunner (>128 slots)
        if self.use_parallax_prefill and self.parallax_stager is not None and dyn is not None:
            assert self.trtllm_hbm_runner is not None and self.trtllm_cold_runner is not None
            hbm = self.weights.tier1_hbm
            stager = self.parallax_stager
            t1_ids = torch.empty_like(ids)
            t1_w = torch.empty_like(route_w)
            t3_ids = torch.empty_like(ids)
            t3_w = torch.empty_like(route_w)
            parallax_prefill_delta_remap(
                ids,
                route_w,
                stager.w13,
                stager.w13_scale,
                stager.w2,
                stager.w2_scale,
                stager.output1_scale,
                stager.output1_gate_scale,
                stager.output2_scale,
                stager.gate_alpha,
                dyn.layer_epoch,
                dyn.queue_header,
                stager.order_token,
                t1_ids,
                t1_w,
                t3_ids,
                t3_w,
                stager.handle,
                self.layer_idx,
                self.num_experts,
                self.use_pre_attn_prefetch,
            )
            x_fp4, x_sf = quantize_bf16_activations_nvfp4(hidden_states, hbm.input_global_scale)
            out = self.shared_mlp(hidden_states)
            t1_out = torch.empty_like(hidden_states)
            trtllm_tier_run(
                x_fp4,
                x_sf,
                t1_ids,
                t1_w,
                hbm.w13,
                hbm.w13_scale,
                hbm.w2,
                hbm.w2_scale,
                hbm.output1_scale,
                hbm.output1_gate_scale,
                hbm.output2_scale,
                hbm.gate_alpha,
                t1_out,
                self._trtllm_hbm_handle,
            )
            parallax_prefill_exit_and_wait(
                t1_out,
                stager.w13,
                stager.w13_scale,
                stager.w2,
                stager.w2_scale,
                dyn.layer_epoch,
                dyn.queue_header,
                stager.order_token,
                stager.handle,
                self.layer_idx,
                self.use_pre_attn_prefetch,
            )
            t3_out = torch.empty_like(hidden_states)
            trtllm_tier_run(
                x_fp4,
                x_sf,
                t3_ids,
                t3_w,
                stager.w13,
                stager.w13_scale,
                stager.w2,
                stager.w2_scale,
                stager.output1_scale,
                stager.output1_gate_scale,
                stager.output2_scale,
                stager.gate_alpha,
                t3_out,
                self._trtllm_cold_handle,
            )
            return out + t1_out + t3_out

        # Mode 3: TP1 Parallax Decode Fallback (M <= 64, mega_moe=False) via PreparedTrtllmTierRunner (>128 slots)
        if self.use_trtllm_tier_runners and self.trtllm_hbm_runner is not None:
            hbm = self.weights.tier1_hbm
            t3_trtllm = self.weights.tier3_grace.trtllm if self.weights.tier3_grace is not None else None
            dynamic_rcu_active = False
            if dyn is not None:
                if dyn.mover_binding_handle > 0:
                    from hyperflare_recipes.components.sm103_expert_mover import (
                        kuiper_dynamic_dispatch,
                        kuiper_epoch_exit,
                    )

                    t1_ids = torch.empty_like(ids)
                    t1_w = torch.empty_like(route_w)
                    t3_ids = torch.empty_like(ids)
                    t3_w = torch.empty_like(route_w)
                    qhdr = (
                        dyn.queue_header
                        if dyn.queue_header is not None
                        else torch.empty((0,), dtype=torch.uint8, device=ids.device)
                    )
                    kuiper_dynamic_dispatch(
                        ids,
                        route_w,
                        dyn.global_to_r0_map,
                        dyn.live_slot_map,
                        dyn.layer_epoch,
                        qhdr,
                        t1_ids,
                        t1_w,
                        t3_ids,
                        t3_w,
                        dyn.mover_layer_idx,
                        dyn.max_predict_rows,
                        dyn.mover_binding_handle,
                    )
                    dynamic_rcu_active = True
                else:
                    valid = (ids >= 0) & (ids < self.num_experts)
                    r0 = torch.where(valid, dyn.global_to_r0_map[torch.where(valid, ids, 0).long()], -1)
                    r0_ok = valid & (r0 >= 0) & (r0 < dyn.num_r0_experts)
                    hbm_s = torch.where(r0_ok, dyn.live_slot_map[torch.where(r0_ok, r0, 0).long()], -1)
                    in_hbm = r0_ok & (hbm_s >= 0)
                    in_cold = r0_ok & (hbm_s < 0) & (r0 < dyn.num_host_experts)
                    t1_ids = torch.where(in_hbm, hbm_s, -1).to(torch.int32).contiguous()
                    t1_w = torch.where(in_hbm, route_w, torch.zeros_like(route_w)).contiguous()
                    t3_ids = torch.where(in_cold, r0, -1).to(torch.int32).contiguous()
                    t3_w = torch.where(in_cold, route_w, torch.zeros_like(route_w)).contiguous()
            else:
                t1_ids, t1_w = remap_routes_for_tier(ids, route_w, self.tier1_map, num_experts=self.num_experts)
                t3_ids, t3_w = (
                    remap_routes_for_tier(ids, route_w, self.tier3_map, num_experts=self.num_experts)
                    if t3_trtllm is not None
                    else (None, None)
                )

            x_fp4, x_sf = quantize_bf16_activations_nvfp4(hidden_states, hbm.input_global_scale)
            out = self.shared_mlp(hidden_states)
            t1_ids_m, t1_w_m = trtllm_sentinel_mask(t1_ids, t1_w, self.trtllm_hbm_runner.num_local_experts)
            t1_out = torch.empty_like(hidden_states)
            trtllm_tier_run(
                x_fp4,
                x_sf,
                t1_ids_m,
                t1_w_m,
                hbm.w13,
                hbm.w13_scale,
                hbm.w2,
                hbm.w2_scale,
                hbm.output1_scale,
                hbm.output1_gate_scale,
                hbm.output2_scale,
                hbm.gate_alpha,
                t1_out,
                self._trtllm_hbm_handle,
            )
            if dynamic_rcu_active:
                kuiper_epoch_exit(t1_out, dyn.layer_epoch, dyn.mover_binding_handle)
            out = out + t1_out
            if t3_trtllm is not None and self.trtllm_grace_direct_runner is not None and t3_ids is not None:
                t3_ids_m, t3_w_m = trtllm_sentinel_mask(t3_ids, t3_w, self.trtllm_grace_direct_runner.num_local_experts)
                t3_out = torch.empty_like(hidden_states)
                trtllm_tier_run(
                    x_fp4,
                    x_sf,
                    t3_ids_m,
                    t3_w_m,
                    t3_trtllm.w13,
                    t3_trtllm.w13_scale,
                    t3_trtllm.w2,
                    t3_trtllm.w2_scale,
                    t3_trtllm.output1_scale,
                    t3_trtllm.output1_gate_scale,
                    t3_trtllm.output2_scale,
                    t3_trtllm.gate_alpha,
                    t3_out,
                    self._trtllm_grace_direct_handle,
                )
                out = out + t3_out
            return out

        # Mode 4: W4A16 CuTe-DSL fallback (used for uncalibrated BF16 L=78 MTP checkpoints).
        out = self.shared_mlp(hidden_states)
        if self.tier1_by_size:
            t1_ids, t1_w = remap_routes_for_tier(ids, route_w, self.tier1_map, num_experts=self.num_experts)
            out = out + self._run_tier1(hidden_states, t1_ids, t1_w)
        if self.tier3 is not None:
            t3_ids, t3_w = remap_routes_for_tier(ids, route_w, self.tier3_map, num_experts=self.num_experts)
            out = out + self.tier3(hidden_states, t3_ids, t3_w)
        return out
