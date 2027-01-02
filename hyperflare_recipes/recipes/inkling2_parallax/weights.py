# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU GB300 SM103 + Grace Parallax NVFP4-CSF SiTU weight loader for Inkling-2-Small."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from hyperflare_recipes.components.inkling2_sm103_attention import shift_rel_proj
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.sm103_nvfp4_csf_moe import (
    IndexedShardReader as _ShardReader,
    Nvfp4CsfDynamicHostTier,
    Nvfp4CsfLayerWeights,
    decode_csf32_numpy as _decode_csf32_numpy,
    pack_expert_csf_pair_rows,
)
from hyperflare_recipes.recipes.inkling2.attention import Columns, fuse_projections
from hyperflare_recipes.recipes.inkling2.config import ModelConfig, TEXT_PREFIX
from hyperflare_recipes.recipes.inkling2.dspark_weights import DraftWeights
from hyperflare_recipes.recipes.inkling2.weights import scaled_query
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor


from .vision import Sm103VisionWeights


@weight_container((
    "projections",
    "query_clip_scale",
    "relative_clip_scale",
    "shifted_rel_proj",
    "key_convolution",
    "value_convolution",
    "output",
))
@dataclass(frozen=True)
class Sm103AttentionWeights:
    projections: tuple[object, ...]
    query_clip_scale: torch.Tensor
    relative_clip_scale: torch.Tensor
    shifted_rel_proj: torch.Tensor
    key_convolution: torch.Tensor
    value_convolution: torch.Tensor
    output: object


@dataclass(frozen=True)
class Inkling2ParallaxConfig:
    """Dynamic HBM + Grace LPDDR5X Parallax parameters for 384-expert Inkling-2-Small."""

    hbm_active_slots: int = 230
    spare_slots: int = 2
    full_hbm_layers: tuple[int, ...] = ()
    pre_expanded_hbm_scales: bool = True
    pre_expanded_host_scales: bool = True
    mxfp8_attention: bool = True
    mxfp8_lm_head: bool = True
    host_embed_tokens: bool = True
    worker_sm_count: int = 8
    queue_capacity: int = 1024
    decay_shift: int = 6
    promote_threshold: int = 512
    min_age_steps: int = 64
    interval_steps: int = 8
    cooldown_steps: int = 16
    max_enqueues: int = 1
    max_predict_rows: int = 128
    max_score_multiplier: int = 0

    @property
    def hbm_slots(self) -> int:
        return self.hbm_active_slots + self.spare_slots

    def is_full_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.full_hbm_layers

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


@weight_container((
    "attention", "experts", "router", "correction",
    "attention_convolution", "mlp_convolution", "input_norms", "mlp_norm",
    "attention_query", "mlp_query",
))
@dataclass(frozen=True)
class ParallaxLayerWeights:
    attention: Sm103AttentionWeights
    experts: Nvfp4CsfLayerWeights
    router: torch.Tensor
    correction: torch.Tensor
    attention_convolution: torch.Tensor
    mlp_convolution: torch.Tensor
    input_norms: tuple[torch.Tensor, ...]
    mlp_norm: torch.Tensor
    attention_query: torch.Tensor | None
    mlp_query: torch.Tensor


@dataclass(frozen=True)
class ParallaxModelWeights:
    config: ModelConfig
    parallax: Inkling2ParallaxConfig
    shard: TensorParallelShard
    layers: tuple[ParallaxLayerWeights, ...]
    embedding: torch.Tensor
    embedding_norm: torch.Tensor
    final_norm: torch.Tensor
    output_query: torch.Tensor
    unembedding: object
    allocated_bytes: int
    draft: DraftWeights | None = None
    vision: Sm103VisionWeights | None = None
    embedding_host_region: object | None = None

    @property
    def rank(self) -> int:
        return 0

    @property
    def world(self) -> int:
        return 1

    @property
    def head(self) -> object:
        return self.unembedding

    @property
    def embed_norm(self) -> torch.Tensor:
        return self.embedding_norm


def maybe_exact_bf16_router(router: torch.Tensor) -> torch.Tensor:
    """Convert an FP32 router weight tensor to BF16 only when every value is exact in BF16.

    Keep the exact value check unchanged so exported STABLE weight shards preserve SHA-256 deduplication across builds.
    """
    if router.dtype == torch.float32 and bool((router.to(torch.bfloat16).float() == router).all()):
        return router.to(torch.bfloat16)
    return router


def select_initial_hbm_experts(
    num_experts: int,
    hbm_active_slots: int,
    correction_bias: torch.Tensor | None = None,
) -> tuple[int, ...]:
    """Select sorted initial HBM-resident expert IDs, ranked by router ``e_score_correction_bias`` when supplied."""
    if not 1 <= hbm_active_slots <= num_experts:
        raise ValueError(f"hbm_active_slots={hbm_active_slots} must be in [1, {num_experts}]")
    if correction_bias is None:
        return tuple(range(hbm_active_slots))
    if correction_bias.ndim != 1 or correction_bias.numel() != num_experts:
        raise ValueError(
            f"correction_bias shape {tuple(correction_bias.shape)} must match ({num_experts},)"
        )
    top_indices = torch.topk(correction_bias.detach().cpu().float(), hbm_active_slots, largest=True).indices
    return tuple(sorted(int(i) for i in top_indices.tolist()))


def _trtllm_row_permutations(hidden: int, intermediate: int):
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    cache: dict = {}
    w13_dummy = torch.empty((2 * intermediate, hidden // 2), dtype=torch.uint8)
    s13_dummy = torch.empty((2 * intermediate, hidden // 16), dtype=torch.uint8)
    w2_dummy = torch.empty((hidden, intermediate // 2), dtype=torch.uint8)
    s2_dummy = torch.empty((hidden, intermediate // 16), dtype=torch.uint8)
    w13_perm = _maybe_get_cached_w3_w1_permute_indices(cache, w13_dummy, 128, is_gated_act_gemm=True).long().cpu()
    s13_perm = _maybe_get_cached_w3_w1_permute_indices(
        cache, s13_dummy, 128, num_elts_per_sf=16, is_gated_act_gemm=True
    ).long().cpu().numpy()
    w2_perm = get_w2_permute_indices_with_cache(cache, w2_dummy, 128, is_gated_act_gemm=True).long().cpu()
    s2_perm = get_w2_permute_indices_with_cache(
        cache, s2_dummy, 128, num_elts_per_sf=16, is_gated_act_gemm=True
    ).long().cpu().numpy()
    return w13_perm, s13_perm, w2_perm, s2_perm


def load_inkling2_parallax_layer_experts(
    *,
    reader: _ShardReader,
    layer_idx: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    parallax: Inkling2ParallaxConfig,
    storage,
    device: torch.device,
    w13_perm: torch.Tensor,
    s13_perm_np: np.ndarray,
    w2_perm: torch.Tensor,
    s2_perm_np: np.ndarray,
    correction_bias: torch.Tensor | None = None,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
    kernel_cache: Path | None = None,
    is_full_hbm: bool = False,
    mover_layer_idx: int = -1,
) -> Nvfp4CsfLayerWeights:
    """Load all 384 Inkling-2 NVFP4-CSF SiTU experts into HBM (full or dynamic hot pool + Grace HOST_NUMA)."""
    E, H, I = int(num_experts), int(hidden_size), int(intermediate_size)
    layer_hbm_slots = E if is_full_hbm else parallax.hbm_slots
    initial_hbm = tuple(range(E)) if is_full_hbm else select_initial_hbm_experts(E, parallax.hbm_active_slots, correction_bias)
    prefix = f"{TEXT_PREFIX}.layers.{layer_idx}.mlp.experts"

    if is_full_hbm:
        tier = None
        w13_stage = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8)
        w2_stage = torch.empty((E, H, I // 2), dtype=torch.uint8)
        scalars_stage = torch.empty((E, 4), dtype=torch.float32)
    else:
        tier = Nvfp4CsfDynamicHostTier(
            num_experts=E,
            hidden_size=H,
            intermediate_size=I,
            hbm_slots=layer_hbm_slots,
            initial_hbm_experts=initial_hbm,
            storage=storage,
            name=f"layer{layer_idx}.experts",
            num_host_experts=E,
        )
        w13_stage = tier.w13_host
        w2_stage = tier.w2_host
        scalars_stage = tier.scalars_host
    w13_hbm = persistent_empty((layer_hbm_slots, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w2_hbm = persistent_empty((layer_hbm_slots, H, I // 2), dtype=torch.uint8, device=device)
    scalars_hbm = persistent_empty((layer_hbm_slots, 4), dtype=torch.float32, device=device)
    scalars_hbm.zero_()
    scalars_hbm[:, 3].fill_(float(gate_softcap))
    for t in (w13_hbm, w2_hbm, scalars_hbm):
        record_numeric_tensor(t)

    is_csf = reader.has(f"{prefix}.0.up_proj.weight_scale.csf32_bases")
    scale_suffix = ".weight_scale.csf32_bases" if is_csf else ".weight_scale"
    layer_shards: set[str] = set()
    for e in range(E):
        for proj in ("up_proj", "gate_proj", "down_proj"):
            for suf in (".weight", scale_suffix, ".input_scale", ".weight_scale_2"):
                k = f"{prefix}.{e}.{proj}{suf}"
                if k in reader.weight_map:
                    layer_shards.add(reader.weight_map[k])
    shard_handles = {
        s: safe_open(str(reader.snapshot / s), framework="pt", device="cpu").__enter__()
        for s in layer_shards
    }

    def get_t(name: str) -> torch.Tensor:
        return shard_handles[reader.weight_map[name]].get_tensor(name)

    def get_np(name: str) -> np.ndarray:
        t = get_t(name)
        return t.view(torch.uint8).numpy() if t.dtype == torch.float8_e4m3fn else t.numpy()

    csf_suffixes = ("bases", "codes", "page_bases", "offsets", "exceptions")

    def process_expert(e: int):
        ep = f"{prefix}.{e}"
        up_w = get_t(f"{ep}.up_proj.weight").view(torch.uint8)
        gate_w = get_t(f"{ep}.gate_proj.weight").view(torch.uint8)
        w13_e = torch.cat((up_w, gate_w), dim=0).index_select(0, w13_perm)
        w2_e = get_t(f"{ep}.down_proj.weight").view(torch.uint8).index_select(0, w2_perm)

        w13_gs = float(get_t(f"{ep}.up_proj.weight_scale_2").item())
        w2_gs = float(get_t(f"{ep}.down_proj.weight_scale_2").item())
        a1_inv = 1.0 / float(get_t(f"{ep}.up_proj.input_scale").item())
        a2_inv = 1.0 / float(get_t(f"{ep}.down_proj.input_scale").item())
        gate_sc = w13_gs / a1_inv
        o1_sc = a2_inv
        o2_sc = w2_gs / a2_inv

        w13_stage[e].copy_(w13_e)
        w2_stage[e].copy_(w2_e)
        scalars_stage[e, 0] = o1_sc
        scalars_stage[e, 1] = gate_sc
        scalars_stage[e, 2] = o2_sc
        scalars_stage[e, 3] = float(gate_softcap)

        if is_csf:
            up_p = {c: get_np(f"{ep}.up_proj.weight_scale.csf32_{c}") for c in csf_suffixes}
            gate_p = {c: get_np(f"{ep}.gate_proj.weight_scale.csf32_{c}") for c in csf_suffixes}
            dn_p = {c: get_np(f"{ep}.down_proj.weight_scale.csf32_{c}") for c in csf_suffixes}
            up_s = _decode_csf32_numpy(up_p, I, H // 16)
            gate_s = _decode_csf32_numpy(gate_p, I, H // 16)
            dn_s = _decode_csf32_numpy(dn_p, H, I // 16)
        else:
            up_s = get_np(f"{ep}.up_proj.weight_scale")
            gate_s = get_np(f"{ep}.gate_proj.weight_scale")
            dn_s = get_np(f"{ep}.down_proj.weight_scale")
        s13_raw = np.concatenate((up_s, gate_s), axis=0)
        return a1_inv, s13_raw, dn_s

    host_workers = min(64, os.cpu_count() or 16)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=host_workers) as pool_ex:
            results = list(pool_ex.map(process_expert, range(E)))
    finally:
        torch.set_num_threads(prev_threads)
        for h in shard_handles.values():
            h.__exit__(None, None, None)

    a1_shared = results[0][0]
    s13_raw_list = [r[1] for r in results]
    s2_raw_list = [r[2] for r in results]
    csf_rows_np, csf_row_bytes = pack_expert_csf_pair_rows(
        s13_raw_list, s13_perm_np, s2_raw_list, s2_perm_np, workers=host_workers
    )
    del s13_raw_list, s2_raw_list
    csf_rows_cpu = torch.from_numpy(csf_rows_np)

    if is_full_hbm:
        w13_hbm.copy_(w13_stage, non_blocking=True)
        w2_hbm.copy_(w2_stage, non_blocking=True)
        scalars_hbm.copy_(scalars_stage, non_blocking=True)
        from hyperflare_recipes.components.sm103_nvfp4_csf_kernel import prepare as prepare_csf_kernels

        csf_hbm = None
        w13_scale_hbm = persistent_zeros((E, 2 * I, H // 16), dtype=torch.float8_e4m3fn, device=device)
        w2_scale_hbm = persistent_zeros((E, H, I // 16), dtype=torch.float8_e4m3fn, device=device)
        for t in (w13_scale_hbm, w2_scale_hbm):
            record_numeric_tensor(t)
        kcache = kernel_cache or (Path.home() / ".cache" / "flare" / "kernels-sm103")
        csf_ext = prepare_csf_kernels(kcache, device=device)
        tmp_csf_dev = csf_rows_cpu.to(device=device)
        hot_src = torch.arange(E, dtype=torch.int32, device=device)
        hot_cnt = torch.tensor([E], dtype=torch.int32, device=device)
        csf_ext.launch_expand_nvfp4_csf_rows(
            tmp_csf_dev,
            csf_row_bytes,
            w13_scale_hbm,
            2 * I,
            H // 16,
            w2_scale_hbm,
            H,
            I // 16,
            hot_cnt,
            hot_src,
            hot_src,
            E,
            True,
        )
        torch.cuda.synchronize(device)
        del tmp_csf_dev, w13_stage, w2_stage, csf_rows_cpu, csf_rows_np
        tier_slot_map = persistent_copy(torch.arange(E, dtype=torch.int32, device=device))
        record_numeric_tensor(tier_slot_map)
        csf_row_bytes_out = 0
    else:
        assert tier is not None
        tier.attach_csf_plane(csf_row_bytes, storage)
        assert tier.csf_host is not None
        tier.csf_host.copy_(csf_rows_cpu)

        if parallax.pre_expanded_host_scales:
            from hyperflare_recipes.components.sm103_nvfp4_csf_kernel import prepare as prepare_csf_kernels

            tier.attach_expanded_scale_planes(storage)
            kcache = kernel_cache or (Path.home() / ".cache" / "flare" / "kernels-sm103")
            csf_ext = prepare_csf_kernels(kcache, device=device)
            all_idx = torch.arange(E, dtype=torch.int32, device=device)
            all_cnt = torch.tensor([E], dtype=torch.int32, device=device)
            assert tier.csf_device is not None and tier.w13_scale_device is not None and tier.w2_scale_device is not None
            csf_ext.launch_expand_nvfp4_csf_rows(
                tier.csf_device,
                csf_row_bytes,
                tier.w13_scale_device,
                2 * I,
                H // 16,
                tier.w2_scale_device,
                H,
                I // 16,
                all_cnt,
                all_idx,
                all_idx,
                E,
                False,
            )
            torch.cuda.synchronize(device)

        hot_indices = torch.tensor(list(initial_hbm), dtype=torch.long)
        w13_hbm[: len(initial_hbm)].copy_(tier.w13_host[hot_indices], non_blocking=True)
        w2_hbm[: len(initial_hbm)].copy_(tier.w2_host[hot_indices], non_blocking=True)
        scalars_hbm[: len(initial_hbm)].copy_(tier.scalars_host[hot_indices], non_blocking=True)
        if parallax.pre_expanded_hbm_scales:
            csf_hbm = None
            w13_scale_hbm = persistent_zeros(
                (layer_hbm_slots, 2 * I, H // 16), dtype=torch.float8_e4m3fn, device=device
            )
            w2_scale_hbm = persistent_zeros(
                (layer_hbm_slots, H, I // 16), dtype=torch.float8_e4m3fn, device=device
            )
            for t in (w13_scale_hbm, w2_scale_hbm):
                record_numeric_tensor(t)
            if tier.w13_scale_host is not None and tier.w2_scale_host is not None:
                w13_scale_hbm[: len(initial_hbm)].copy_(tier.w13_scale_host[hot_indices], non_blocking=True)
                w2_scale_hbm[: len(initial_hbm)].copy_(tier.w2_scale_host[hot_indices], non_blocking=True)
            else:
                from hyperflare_recipes.components.sm103_nvfp4_csf_kernel import prepare as prepare_csf_kernels

                kcache = kernel_cache or (Path.home() / ".cache" / "flare" / "kernels-sm103")
                csf_ext = prepare_csf_kernels(kcache, device=device)
                hot_src = torch.tensor(list(initial_hbm), dtype=torch.int32, device=device)
                hot_dst = torch.arange(len(initial_hbm), dtype=torch.int32, device=device)
                hot_cnt = torch.tensor([len(initial_hbm)], dtype=torch.int32, device=device)
                assert tier.csf_device is not None
                csf_ext.launch_expand_nvfp4_csf_rows(
                    tier.csf_device,
                    csf_row_bytes,
                    w13_scale_hbm,
                    2 * I,
                    H // 16,
                    w2_scale_hbm,
                    H,
                    I // 16,
                    hot_cnt,
                    hot_src,
                    hot_dst,
                    len(initial_hbm),
                    False,
                )
        else:
            w13_scale_hbm = None
            w2_scale_hbm = None
            csf_hbm = persistent_empty((layer_hbm_slots, csf_row_bytes), dtype=torch.uint8, device=device)
            record_numeric_tensor(csf_hbm)
            csf_hbm[: len(initial_hbm)].copy_(csf_rows_cpu[hot_indices], non_blocking=True)
        tier_slot_map = None
        csf_row_bytes_out = csf_row_bytes

    cold_o1 = persistent_copy(scalars_stage[:, 0].to(device=device).contiguous())
    cold_o1g = persistent_copy(scalars_stage[:, 1].to(device=device).contiguous())
    cold_o2 = persistent_copy(scalars_stage[:, 2].to(device=device).contiguous())
    gate_alpha_hbm = persistent_empty((layer_hbm_slots,), dtype=torch.float32, device=device).fill_(float(gate_softcap))
    gate_alpha_cold = persistent_empty((E,), dtype=torch.float32, device=device).fill_(float(gate_softcap))
    gate_beta_hbm = persistent_empty((layer_hbm_slots,), dtype=torch.float32, device=device).fill_(float(up_softcap))
    gate_beta_cold = persistent_empty((E,), dtype=torch.float32, device=device).fill_(float(up_softcap))
    input_global_scale = persistent_empty((1,), dtype=torch.float32, device=device).fill_(float(a1_shared))
    for t in (cold_o1, cold_o1g, cold_o2, gate_alpha_hbm, gate_alpha_cold, gate_beta_hbm, gate_beta_cold, input_global_scale):
        record_numeric_tensor(t)

    return Nvfp4CsfLayerWeights(
        layer_idx=layer_idx,
        num_experts=E,
        hbm_slots=layer_hbm_slots,
        hidden_size=H,
        intermediate_size=I,
        w13_hbm=w13_hbm,
        w2_hbm=w2_hbm,
        scalars_hbm=scalars_hbm,
        cold_o1=cold_o1,
        cold_o1g=cold_o1g,
        cold_o2=cold_o2,
        gate_alpha_hbm=gate_alpha_hbm,
        gate_alpha_cold=gate_alpha_cold,
        gate_beta_hbm=gate_beta_hbm,
        gate_beta_cold=gate_beta_cold,
        input_global_scale=input_global_scale,
        csf_hbm=csf_hbm,
        csf_row_bytes=csf_row_bytes_out,
        host_tier=tier,
        tier_slot_map=tier_slot_map,
        w13_scale_hbm=w13_scale_hbm,
        w2_scale_hbm=w2_scale_hbm,
        mover_layer_idx=-1 if is_full_hbm else mover_layer_idx,
    )


def _quantize_mxfp8_projection(weight_bf16: torch.Tensor):
    """Quantize a temporary BF16 [N, K] projection into persistent 128-aligned MXFP8LinearWeight."""
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head

    rows, cols = weight_bf16.shape
    rows_pad = ((rows + 127) // 128) * 128
    if rows_pad != rows:
        padded = torch.zeros((rows_pad, cols), dtype=torch.bfloat16, device=weight_bf16.device)
        padded[:rows].copy_(weight_bf16)
        return mxfp8_draft_head(padded)
    return mxfp8_draft_head(weight_bf16.contiguous())


def _fuse_qkv_projections_parallax(placed, columns: Columns, *, local: bool, mxfp8_first: bool):
    """Fuse attention QKV projections; quantize stream 0 (QKV0) to MXFP8 without pinning BF16 storage."""
    if not mxfp8_first:
        return fuse_projections(placed, columns, local=local)
    names = {
        "query": "query",
        "gate": "output_gate",
        "key": "key",
        "value": "value",
        "relative": "relative_query",
        "sink": "sink",
        "key_lags": "key_convolution_dynamic",
        "value_lags": "value_convolution_dynamic",
    }
    hidden = placed["query"].shape[1]
    device = placed["query"].device
    fused: list[object] = []
    for s_idx, (stream, width) in enumerate(zip(columns.streams, columns.widths(), strict=True)):
        if s_idx == 0:
            rows_pad = ((width + 127) // 128) * 128
            tmp = torch.zeros((rows_pad, hidden), dtype=torch.bfloat16, device=device)
            offset = 0
            for name, rows in stream:
                source = placed[names[name]]
                if source.shape != (rows, hidden):
                    raise ValueError(f"{names[name]} has {tuple(source.shape)} rows, the fused projection requires {rows}")
                tmp[offset : offset + rows].copy_(source)
                offset += rows
            fused.append(_quantize_mxfp8_projection(tmp))
            del tmp
        else:
            weight = persistent_zeros((width, hidden), dtype=torch.bfloat16, device=device)
            offset = 0
            for name, rows in stream:
                source = placed[names[name]]
                if source.shape != (rows, hidden):
                    raise ValueError(f"{names[name]} has {tuple(source.shape)} rows, the fused projection requires {rows}")
                weight[offset : offset + rows].copy_(source)
                offset += rows
            fused.append(weight)
    return tuple(fused)


def load_inkling2_parallax_weights(
    snapshot: Path,
    device: torch.device,
    *,
    parallax: Inkling2ParallaxConfig,
    storage,
    drafting: bool = True,
    vision: bool = True,
    decoder_layers: int | None = None,
    draft_head_quantization: str | None = "mxfp8",
    markov_head_quantization: str | None = "nvfp4",
    kernel_cache: Path | None = None,
    progress=None,
) -> ParallaxModelWeights:
    """Load Inkling-2-Small onto GB300 HBM + Grace HOST_NUMA for single-GPU Parallax."""
    snapshot = Path(snapshot).resolve()
    config = ModelConfig.load(snapshot)
    if config.quantization.get("quant_algo") != "NVFP4":
        raise ValueError("Inkling-2 Parallax requires an NVFP4 checkpoint")
    c = config.text
    shard = TensorParallelShard(0, 1)
    count = c.layers if decoder_layers is None else int(decoder_layers)
    before = allocated_tensor_bytes(device)
    w13_perm, s13_perm_np, w2_perm, s2_perm_np = _trtllm_row_permutations(c.hidden, c.intermediate)

    reader = _ShardReader(snapshot)
    embed_host_region = None
    try:
        def load_dev(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
            t = reader.tensor(name)
            if dtype is not None and t.dtype != dtype:
                t = t.to(dtype)
            return persistent_copy(t.to(device=device, non_blocking=True).contiguous())

        first, last = shard.padded_partition(c.vocabulary, alignment=64)
        stop = min(last, c.vocabulary)

        def load_vocab(name: str, *, persistent: bool = True) -> torch.Tensor:
            buf = (
                persistent_zeros((last - first, c.hidden), dtype=torch.bfloat16, device=device)
                if persistent
                else torch.zeros((last - first, c.hidden), dtype=torch.bfloat16, device=device)
            )
            src = reader.tensor(name)[first:stop].to(device=device, dtype=torch.bfloat16)
            buf[: stop - first].copy_(src)
            return buf

        if parallax.host_embed_tokens:
            embed_host_region = storage.host_allocate(
                "model.embed_tokens", ((last - first) * c.hidden,), torch.bfloat16
            )
            embed_hv = embed_host_region.host_view.view(last - first, c.hidden)
            embed_hv.zero_()
            embed_hv[: stop - first].copy_(
                reader.tensor(TEXT_PREFIX + ".embed_tokens.weight")[first:stop].to(dtype=torch.bfloat16)
            )
            embedding = embed_host_region.device_view.view(last - first, c.hidden)
            record_numeric_tensor(embedding)
        else:
            embedding = load_vocab(TEXT_PREFIX + ".embed_tokens.weight", persistent=True)

        lm_head_bf16 = load_vocab("lm_head.weight", persistent=not parallax.mxfp8_lm_head)
        final_norm = load_dev(TEXT_PREFIX + ".norm.weight")
        embedding_norm = load_dev(TEXT_PREFIX + ".embed_norm.weight")
        output_query = scaled_query(reader.tensor(TEXT_PREFIX + ".final_input.query").to(device), c.hidden)

        layers: list[ParallaxLayerWeights] = []
        mover_idx = 0
        for idx in range(count):
            t0 = time.monotonic()
            prefix = f"{TEXT_PREFIX}.layers.{idx}"
            a = prefix + ".self_attn"
            local = c.local(idx)

            placed = {
                "query": reader.tensor(a + ".q_proj.weight").to(device=device, dtype=torch.bfloat16),
                "output_gate": reader.tensor(a + ".gate_proj.weight").to(device=device, dtype=torch.bfloat16),
                "key": reader.tensor(a + ".k_proj.weight").to(device=device, dtype=torch.bfloat16),
                "value": reader.tensor(a + ".v_proj.weight").to(device=device, dtype=torch.bfloat16),
                "relative_query": reader.tensor(a + ".r_proj.weight").to(device=device, dtype=torch.bfloat16),
                "sink": reader.tensor(a + ".sink_proj.weight").to(device=device, dtype=torch.bfloat16),
            }
            if local:
                key_conv = load_dev(a + ".k_sconv.conv1d.weight")
                val_conv = load_dev(a + ".v_sconv.conv1d.weight")
                norms = (load_dev(prefix + ".input_layernorm.weight"),)
            else:
                key_conv = load_dev(a + ".k_sconv.static_weight")
                val_conv = load_dev(a + ".v_sconv.static_weight")
                placed["key_convolution_dynamic"] = reader.tensor(a + ".k_sconv.weight_proj").to(
                    device=device, dtype=torch.bfloat16
                )
                placed["value_convolution_dynamic"] = reader.tensor(a + ".v_sconv.weight_proj").to(
                    device=device, dtype=torch.bfloat16
                )
                norms = tuple(load_dev(prefix + f".{n}_input_layernorm.weight") for n in ("q", "k", "v"))

            cols = Columns.of(local, c.heads, c.kv_heads, c.head_dim, c.convolution_width, separate_inputs=False)
            fused_projs = _fuse_qkv_projections_parallax(
                placed, cols, local=local, mxfp8_first=parallax.mxfp8_attention
            )
            del placed

            rel_proj = reader.tensor(a + ".rel_logits_proj.proj").to(device=device, dtype=torch.bfloat16)
            shifted_rel = persistent_copy(shift_rel_proj(rel_proj, is_local=local))
            del rel_proj

            if parallax.mxfp8_attention:
                o_tmp = reader.tensor(a + ".o_proj.weight").to(device=device, dtype=torch.bfloat16).contiguous()
                o_proj = _quantize_mxfp8_projection(o_tmp)
                del o_tmp
            else:
                o_proj = load_dev(a + ".o_proj.weight", torch.bfloat16)

            attn_w = Sm103AttentionWeights(
                projections=fused_projs,
                query_clip_scale=load_dev(a + ".q_l2_clip.scale"),
                relative_clip_scale=load_dev(a + ".rel_l2_clip.scale"),
                shifted_rel_proj=shifted_rel,
                key_convolution=key_conv,
                value_convolution=val_conv,
                output=o_proj,
            )
            correction_cpu = reader.tensor(f"{prefix}.mlp.gate.e_score_correction_bias").float()
            is_full = parallax.is_full_layer(idx)
            layer_mover_idx = -1 if is_full else mover_idx
            if not is_full:
                mover_idx += 1
            experts = load_inkling2_parallax_layer_experts(
                reader=reader,
                layer_idx=idx,
                num_experts=c.experts,
                hidden_size=c.hidden,
                intermediate_size=c.intermediate,
                parallax=parallax,
                storage=storage,
                device=device,
                w13_perm=w13_perm,
                s13_perm_np=s13_perm_np,
                w2_perm=w2_perm,
                s2_perm_np=s2_perm_np,
                correction_bias=correction_cpu,
                kernel_cache=kernel_cache,
                is_full_hbm=is_full,
                mover_layer_idx=layer_mover_idx,
            )
            router_cpu = maybe_exact_bf16_router(reader.tensor(prefix + ".mlp.gate.weight"))
            router = persistent_copy(router_cpu.to(device=device, non_blocking=True).contiguous())
            correction = persistent_copy(correction_cpu.to(device=device, non_blocking=True).contiguous())
            del correction_cpu
            attn_conv = load_dev(prefix + ".post_attention_convolution.conv1d.weight")
            mlp_conv = load_dev(prefix + ".post_mlp_convolution.conv1d.weight")
            mlp_norm = load_dev(prefix + ".post_attention_layernorm.weight")
            attn_query = (
                None
                if idx == 0
                else scaled_query(reader.tensor(prefix + ".attention_input.query").to(device), c.hidden)
            )
            mlp_query = scaled_query(reader.tensor(prefix + ".mlp_input.query").to(device), c.hidden)
            layers.append(
                ParallaxLayerWeights(
                    attention=attn_w,
                    experts=experts,
                    router=router,
                    correction=correction,
                    attention_convolution=attn_conv,
                    mlp_convolution=mlp_conv,
                    input_norms=norms,
                    mlp_norm=mlp_norm,
                    attention_query=attn_query,
                    mlp_query=mlp_query,
                )
            )
            if progress is not None and ((idx + 1) % 8 == 0 or idx == 0 or idx + 1 == count):
                tag = "FULL-384" if is_full else f"dyn-{experts.hbm_slots}"
                progress(
                    f"Loaded Parallax layer {idx + 1}/{count} ({tag}, {time.monotonic() - t0:.1f}s, "
                    f"csf_row={experts.csf_row_bytes}B)"
                )

        vision_weights = None
        if vision and getattr(reader, "has", lambda _: False)("model.vision_tower.embeddings.patch_embedding.weight"):
            import json

            t_vis = time.monotonic()
            raw_cfg = json.loads((snapshot / "config.json").read_text())
            vcfg = raw_cfg.get("vision_config", {})
            vision_weights = Sm103VisionWeights.load(
                reader,
                text_hidden=c.hidden,
                device=device,
                num_layers=int(vcfg.get("num_hidden_layers", 23)),
                layer_norm_eps=float(vcfg.get("layer_norm_eps", 1e-5)),
            )
            if progress is not None:
                progress(f"Loaded SM103 23-layer BF16 vision tower ({time.monotonic() - t_vis:.1f}s)")
    finally:
        reader.close()

    draft = None
    if drafting:
        # When lm_head itself is MXFP8, DSpark shares weights.unembedding directly (no duplicate draft_head).
        draft = DraftWeights.load(
            snapshot,
            config,
            device,
            shard,
            target_head=lm_head_bf16,
            progress=progress,
            draft_head_quantization=None if parallax.mxfp8_lm_head else draft_head_quantization,
            markov_head_quantization=markov_head_quantization,
        )

    if parallax.mxfp8_lm_head:
        from hyperflare_recipes.components.vocabulary import mxfp8_draft_head

        unembedding = mxfp8_draft_head(lm_head_bf16)
        del lm_head_bf16
    else:
        unembedding = lm_head_bf16

    return ParallaxModelWeights(
        config=config,
        parallax=parallax,
        shard=shard,
        layers=tuple(layers),
        embedding=embedding,
        embedding_norm=embedding_norm,
        final_norm=final_norm,
        output_query=output_query,
        unembedding=unembedding,
        allocated_bytes=allocated_tensor_bytes(device) - before,
        draft=draft,
        vision=vision_weights,
        embedding_host_region=embed_host_region,
    )
