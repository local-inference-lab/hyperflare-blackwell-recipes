# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA end-to-end regression suite for the GLM-5.4 looped text and MTP stack.

Verifies the synthetic 6-physical / 8-effective-layer GLM-5.4 decoder tree
(``prelude=2, loop=2x2, coda=2``, ``hidden_size=6144``, ``first_k_dense_replace=1``,
``indexer_types=("full", "shared", "full", "shared", "shared", "full")``,
``loop_swa_window=128``, two ``PreparedLoopDampGate`` cycles, and one MTP layer)
without requiring the 434 GiB checkpoint on disk:

- Looped stack numerical parity against a self-contained PyTorch reference across
  ring-SWA (``paged_swa=False``) and paged-SWA (``paged_swa=True``) modes,
  single-chunk and multi-chunk prefill spanning the 128-token SWA window,
  multi-step decode, and inactive-row sentinel safety.
- 4,096-token ring-SWA chunked prefill staging and wrap-around decode at
  ``pos=4096`` on a 4-layer (``prelude=1, loop=2x2, coda=1``) stack.
- Weight-diet execution (NVFP4 W4A16 with CSF ``Nvfp4CompactBlockPlane`` scales,
  online MXFP8 linear projections, ``HostRowGather`` mapped host embeddings, and
  NVFP4 W4A16+CSF MTP) under ``PreparationSession`` and ``torch.compile(fullgraph=True)``.
- CUDA graph capture (prefill, decode, and ``B=2, W=4`` speculative decode with
  mixed limits and deferred ring-SWA commits on rejected candidates), disposable
  scratch poisoning, and zero steady-state CUDA allocator delta.
- Continuation maintenance (``init``, ``snapshot``, two-way branch ``restore``,
  and atomic fault rejection) preserving cycle-1 ``SWA=128`` rings and partial pages.
- Four-rank tensor-parallel collective parity matching single-rank TP1 outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import gc
import hashlib
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from b12x._lib.quant.csf_blocks import Nvfp4CompactBlockPlane
from b12x.attention._shared.mrope import compute_inv_freq
from b12x.moe import fused_moe as moe
from b12x.preparation import PreparationSession
from b12x.quantization import encode_csf_source

from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import nvfp4_draft_head, nvfp4_draft_projection
from hyperflare_recipes.components.weights import (
    MLPWeights,
    prepare_experts_weights,
    quantize_bf16_linear_as_mxfp8,
)
from hyperflare_recipes.recipes.glm54.batch import (
    BatchInputs,
    PreparedBatch,
    compute_swa_block_table,
    compute_swa_token_slots,
    compute_token_slots,
)
from hyperflare_recipes.recipes.glm54.contract import (
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    LOOP_SWA_WINDOW,
    PAGE_RECORDS,
    VOCABULARY,
)
from hyperflare_recipes.recipes.glm54.generation import PreparedGeneration
from hyperflare_recipes.recipes.glm54.indexer import (
    INDEX_HEAD_DIM,
    INDEX_K_NORM_EPS,
    INDEX_NUM_HEADS,
    INDEX_ROPE_DIM,
    INDEX_TOPK,
)
from hyperflare_recipes.recipes.glm54.maintenance import PreparedMaintenance
from hyperflare_recipes.recipes.glm54.mla import (
    HIDDEN_SIZE,
    KV_LORA_RANK,
    NUM_HEADS,
    QK_HEAD_DIM,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    Q_LORA_RANK,
    V_HEAD_DIM,
)
from hyperflare_recipes.recipes.glm54.model import (
    DEFAULT_MROPE_SECTION,
    DEFAULT_TEXT_ROPE_THETA,
    Glm54Config,
    Glm54ForConditionalGeneration,
    Glm54TextConfig,
    is_full_indexer_layer,
)
from hyperflare_recipes.recipes.glm54.moe import (
    MOE_INTERMEDIATE_SIZE,
    NUM_EXPERTS,
    ROUTED_SCALING_FACTOR,
    TOP_K,
)
from hyperflare_recipes.recipes.glm54.mtp import DraftMetadata, PreparedGlm54MTP
from hyperflare_recipes.recipes.glm54.pool import ContinuationPool
from hyperflare_recipes.recipes.glm54.speculative import (
    PreparedPrefill,
    PreparedSpeculativeDecode,
    SpeculativePreparation,
)
from hyperflare_recipes.recipes.glm54.stack import DecoderScratch, PreparedGlm54Stack
from hyperflare_recipes.recipes.glm54.state import (
    MROPE_DELTA_REGION,
    DecoderMetadata,
    DecoderState,
    MLAState,
)
from hyperflare_recipes.recipes.glm54.weights import (
    LayerWeights,
    LoopGateWeights,
    MTPWeights,
    ModelWeights,
    MoEWeights,
    allocate_expert_scale_scratch,
)
from ignition.components.sampling import (
    AdmissionBuffers,
    DeviceRequestState,
    RequestAdmission,
)
from ignition.components.state_transfer import StateCommands
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.storage_views import MappedHostAllocation
from ignition.preparation.tuning import RecordedPreparationSession
from tests.components.completion_support import completion_outputs

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned SM120/SM121 CUDA device and FLARE_RUN_CUDA_TESTS=1",
)

_ALLOCATOR_KEYS = (
    "allocation.all.allocated",
    "allocation.all.freed",
    "segment.all.allocated",
    "segment.all.freed",
)

_CANONICAL_6L_INDEXERS = ("full", "shared", "full", "shared", "shared", "full")
_MINI_4L_INDEXERS = ("full", "full", "shared", "shared")

_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# Single-slot weight cache so sequential single-GPU tests sharing identical synthetic
# weights reuse them while evicting previous configurations to bound GPU memory.
_ACTIVE_BUNDLE_KEY: tuple[Any, ...] | None = None
_ACTIVE_BUNDLE_VALUE: tuple[ModelWeights, "_SyntheticWeightSpec"] | None = None


def _release_cached_bundle() -> None:
    global _ACTIVE_BUNDLE_KEY, _ACTIVE_BUNDLE_VALUE
    _ACTIVE_BUNDLE_KEY = None
    _ACTIVE_BUNDLE_VALUE = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _seed_for(base_seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _randn_bf16(
    shape: tuple[int, ...],
    *,
    base_seed: int,
    tag: str,
    std: float,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(_seed_for(base_seed, tag))
    return (torch.randn(shape, generator=gen, device=device, dtype=torch.bfloat16) * std).contiguous()


def _randn_fp32(
    shape: tuple[int, ...],
    *,
    base_seed: int,
    tag: str,
    std: float,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(_seed_for(base_seed, tag))
    return (torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std).contiguous()


def _norm_weight(
    width: int,
    *,
    base_seed: int,
    tag: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(_seed_for(base_seed, tag))
    return (1.0 + torch.randn((width,), generator=gen, device=device, dtype=dtype) * 0.05).contiguous()


def _dequantize_glm_nsa_records(records: torch.Tensor) -> torch.Tensor:
    """Dequantize 656-byte GLM-NSA FP8+RoPE cache records into FP32 [..., 576].

    Each record stores 512 E4M3 latent bytes in [0, 512), four FP32 group-128
    scales in [512, 528), and 64 BF16 RoPE values in [528, 656).
    """
    flat = records.contiguous()
    latent_fp8 = flat[..., :512].view(torch.float8_e4m3fn).float().reshape(*flat.shape[:-1], 4, 128)
    scales = flat[..., 512:528].view(torch.float32).unsqueeze(-1)
    latent = (latent_fp8 * scales).reshape(*flat.shape[:-1], 512)
    rope = flat[..., 528:656].view(torch.bfloat16).float()
    return torch.cat((latent, rope), dim=-1)


def _dequantize_nvfp4(
    packed_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    gain_f32: torch.Tensor,
    lut: torch.Tensor,
) -> torch.Tensor:
    rows, half_cols = packed_u8.shape
    cols = half_cols * 2
    lo = (packed_u8 & 0xF).to(torch.long)
    hi = ((packed_u8 >> 4) & 0xF).to(torch.long)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).view(rows, cols // 16, 16)
    scales = scales_u8.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    return (vals * scales * gain_f32).reshape(rows, cols).to(torch.bfloat16)


def _quantize_nvfp4_with_gain(
    src: torch.Tensor,
    gain: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from flashinfer import fp4_quantize

    packed, blocks = fp4_quantize(
        src,
        gain.reciprocal().reshape(1),
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=False,
        nvfp4_4over6=None,
    )
    scales_u8 = blocks.view(torch.uint8).view(src.shape[0], src.shape[1] // 16)
    return packed, scales_u8


def _random_tokens(length: int, *, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(10, VOCABULARY - 10, (length,), generator=gen, dtype=torch.int64).to(device)


def _make_glm54_config(
    *,
    num_layers: int = 6,
    prelude: int = 2,
    loop_layers: int = 2,
    coda: int = 2,
    first_k_dense_replace: int = 1,
    indexer_types: tuple[str, ...] = _CANONICAL_6L_INDEXERS,
    loop_swa_window: int = LOOP_SWA_WINDOW,
    num_nextn_predict_layers: int = 1,
) -> Glm54Config:
    mlp_types = ("dense",) * first_k_dense_replace + ("sparse",) * (num_layers - first_k_dense_replace)
    text_config = Glm54TextConfig(
        num_hidden_layers=num_layers,
        first_k_dense_replace=first_k_dense_replace,
        loop_prelude_layers=prelude,
        loop_layers=loop_layers,
        loop_cycles=2,
        loop_coda_layers=coda,
        loop_swa_window=loop_swa_window,
        num_nextn_predict_layers=num_nextn_predict_layers,
        index_share_for_mtp_iteration=True,
        indexer_types=indexer_types,
        layer_types=("indexed_attention",) * num_layers,
        mlp_layer_types=mlp_types,
    )
    return Glm54Config(text_config=text_config)


def _cosine_similarity(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float(F.cosine_similarity(actual.float().reshape(-1), expected.float().reshape(-1), dim=0).item())


def _assert_zero_allocator_delta(before: dict[str, int], after: dict[str, int], label: str = "") -> None:
    for key in _ALLOCATOR_KEYS:
        assert before[key] == after[key], (
            f"{label}: CUDA allocator counter {key} changed from {before[key]} to {after[key]}"
        )


def _poison_disposable_scratch(
    arena: ScratchArena,
    weights: ModelWeights,
    byte_value: int,
    *,
    graph_pool: tuple[int, int] | None = None,
    device: torch.device | None = None,
) -> int:
    """Overwrite shared operator scratch, CSF scale buffers, and graph-pool segments with a sentinel byte."""
    from qualify.disposable_replay import fill_disposable_ranges

    ranges: list[tuple[int, int]] = []
    if arena.nbytes > 0:
        ranges.append((int(arena.tensor.data_ptr()), int(arena.nbytes)))
    if weights.expert_scale_scratch is not None:
        for buf in weights.expert_scale_scratch:
            ranges.append((int(buf.data_ptr()), int(buf.nbytes)))
    if graph_pool is not None:
        for seg in torch.cuda.memory_snapshot():
            if seg.get("segment_pool_id") == graph_pool and int(seg.get("total_size", 0)) > 0:
                ranges.append((int(seg["address"]), int(seg["total_size"])))
    if not ranges:
        return 0
    summary = fill_disposable_ranges(ranges, fill_byte=byte_value, device=device)
    return int(summary.filled_bytes)


# ---------------------------------------------------------------------------
# Deterministic synthetic GLM-5.4 weight builder (TP1 and TP4 bit-consistent).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SyntheticWeightSpec:
    """Deterministic global weight generator shared by prepared stacks and PyTorch references."""

    config: Glm54Config
    base_seed: int
    device: torch.device

    @property
    def text(self) -> Glm54TextConfig:
        return self.config.text_config

    def embedding(self) -> torch.Tensor:
        # Pair dense random embeddings with 32 orthogonal semantic feature blocks so
        # synthetic tokens route dynamically across all 256 experts without 1-ULP boundary ties.
        emb = _randn_bf16((VOCABULARY, HIDDEN_SIZE), base_seed=self.base_seed, tag="embed_tokens", std=0.2, device=self.device)
        clusters = NUM_EXPERTS // TOP_K
        block = HIDDEN_SIZE // clusters
        token_clusters = torch.arange(VOCABULARY, device=self.device) % clusters
        # Add +0.45 along each token's semantic block across all 192 channels.
        block_ids = torch.arange(HIDDEN_SIZE, device=self.device) // block
        emb = emb + (token_clusters[:, None] == block_ids[None, :]).to(torch.bfloat16) * 0.45
        return emb.contiguous()

    def final_norm(self) -> torch.Tensor:
        return _norm_weight(HIDDEN_SIZE, base_seed=self.base_seed, tag="final_norm", device=self.device)

    def lm_head_full(self) -> torch.Tensor:
        # Boost a deterministic subset of 512 tokens spread across the 154,880 vocabulary so
        # synthetic logits exhibit realistic peaked top-1 margins instead of 154,880-way Gaussian ties.
        head = _randn_bf16(
            (VOCABULARY, HIDDEN_SIZE),
            base_seed=self.base_seed,
            tag="lm_head",
            std=(HIDDEN_SIZE**-0.5) * 0.8,
            device=self.device,
        )
        stride = VOCABULARY // 512
        boost_idx = torch.arange(0, 512, device=self.device, dtype=torch.long) * stride + 17
        head[boost_idx] *= 2.5
        return head.contiguous()

    def loop_gate(self, cycle: int) -> tuple[torch.Tensor, torch.Tensor]:
        weight = _randn_bf16((1, HIDDEN_SIZE), base_seed=self.base_seed, tag=f"loop_gate.{cycle}.weight", std=0.03, device=self.device)
        bias_val = -0.35 if cycle == 0 else 0.25
        bias = torch.tensor([bias_val], dtype=torch.bfloat16, device=self.device)
        return weight, bias

    def layer_norms(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        in_norm = _norm_weight(HIDDEN_SIZE, base_seed=self.base_seed, tag=f"l{layer_idx}.in_norm", device=self.device)
        post_norm = _norm_weight(HIDDEN_SIZE, base_seed=self.base_seed, tag=f"l{layer_idx}.post_norm", device=self.device)
        return in_norm, post_norm

    def attention_full(self, layer_idx: int, *, full_indexer: bool) -> dict[str, torch.Tensor]:
        kv_head_width = QK_NOPE_HEAD_DIM + V_HEAD_DIM
        q_a = _randn_bf16((Q_LORA_RANK, HIDDEN_SIZE), base_seed=self.base_seed, tag=f"l{layer_idx}.q_a", std=HIDDEN_SIZE**-0.5, device=self.device)
        kv_a = _randn_bf16(
            (KV_LORA_RANK + QK_ROPE_HEAD_DIM, HIDDEN_SIZE),
            base_seed=self.base_seed,
            tag=f"l{layer_idx}.kv_a",
            std=HIDDEN_SIZE**-0.5,
            device=self.device,
        )
        q_b = _randn_bf16(
            (NUM_HEADS * QK_HEAD_DIM, Q_LORA_RANK),
            base_seed=self.base_seed,
            tag=f"l{layer_idx}.q_b",
            std=Q_LORA_RANK**-0.5,
            device=self.device,
        )
        kv_b = _randn_bf16(
            (NUM_HEADS * kv_head_width, KV_LORA_RANK),
            base_seed=self.base_seed,
            tag=f"l{layer_idx}.kv_b",
            std=KV_LORA_RANK**-0.5,
            device=self.device,
        )
        o_proj = _randn_bf16(
            (HIDDEN_SIZE, NUM_HEADS * V_HEAD_DIM),
            base_seed=self.base_seed,
            tag=f"l{layer_idx}.o_proj",
            std=((NUM_HEADS * V_HEAD_DIM) ** -0.5) * 0.5,
            device=self.device,
        )
        result: dict[str, torch.Tensor] = {
            "q_a_proj": q_a,
            "kv_a_proj_with_mqa": kv_a,
            "qkv_a_proj": torch.cat((q_a, kv_a), dim=0).contiguous(),
            "q_b_proj": q_b,
            "kv_b_proj": kv_b.view(NUM_HEADS, kv_head_width, KV_LORA_RANK),
            "o_proj": o_proj,
            "q_a_layernorm.weight": _norm_weight(Q_LORA_RANK, base_seed=self.base_seed, tag=f"l{layer_idx}.q_a_ln", device=self.device),
            "kv_a_layernorm.weight": _norm_weight(KV_LORA_RANK, base_seed=self.base_seed, tag=f"l{layer_idx}.kv_a_ln", device=self.device),
        }
        if full_indexer:
            result["indexer.wk"] = _randn_bf16(
                (INDEX_HEAD_DIM, HIDDEN_SIZE),
                base_seed=self.base_seed,
                tag=f"l{layer_idx}.idx_wk",
                std=HIDDEN_SIZE**-0.5,
                device=self.device,
            )
            result["indexer.wq_b"] = _randn_bf16(
                (INDEX_NUM_HEADS * INDEX_HEAD_DIM, Q_LORA_RANK),
                base_seed=self.base_seed,
                tag=f"l{layer_idx}.idx_wq_b",
                std=Q_LORA_RANK**-0.5,
                device=self.device,
            )
            result["indexer.weights_proj"] = _randn_bf16(
                (INDEX_NUM_HEADS, HIDDEN_SIZE),
                base_seed=self.base_seed,
                tag=f"l{layer_idx}.idx_wp",
                std=HIDDEN_SIZE**-0.5,
                device=self.device,
            )
            result["indexer.k_norm.weight"] = _norm_weight(
                INDEX_HEAD_DIM,
                base_seed=self.base_seed,
                tag=f"l{layer_idx}.idx_kn_w",
                device=self.device,
                dtype=torch.float32,
            )
            result["indexer.k_norm.bias"] = _randn_fp32(
                (INDEX_HEAD_DIM,),
                base_seed=self.base_seed,
                tag=f"l{layer_idx}.idx_kn_b",
                std=0.05,
                device=self.device,
            )
        return result

    def dense_mlp_full(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inter = self.text.intermediate_size
        gate = _randn_bf16((inter, HIDDEN_SIZE), base_seed=self.base_seed, tag=f"l{layer_idx}.dense_gate", std=HIDDEN_SIZE**-0.5, device=self.device)
        up = _randn_bf16((inter, HIDDEN_SIZE), base_seed=self.base_seed, tag=f"l{layer_idx}.dense_up", std=HIDDEN_SIZE**-0.5, device=self.device)
        down = _randn_bf16((HIDDEN_SIZE, inter), base_seed=self.base_seed, tag=f"l{layer_idx}.dense_down", std=(inter**-0.5) * 0.5, device=self.device)
        return gate, up, down

    def shared_mlp_full(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inter = MOE_INTERMEDIATE_SIZE
        gate = _randn_bf16((inter, HIDDEN_SIZE), base_seed=self.base_seed, tag=f"l{layer_idx}.sh_gate", std=HIDDEN_SIZE**-0.5, device=self.device)
        up = _randn_bf16((inter, HIDDEN_SIZE), base_seed=self.base_seed, tag=f"l{layer_idx}.sh_up", std=HIDDEN_SIZE**-0.5, device=self.device)
        down = _randn_bf16((HIDDEN_SIZE, inter), base_seed=self.base_seed, tag=f"l{layer_idx}.sh_down", std=(inter**-0.5) * 0.35, device=self.device)
        return gate, up, down

    def router_full(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Structured 32-cluster x 8-expert router aligned with a per-layer permutation of
        # the 32 semantic feature blocks: distinct tokens exercise all 256 experts while
        # preserving a wide top-8 vs rank-9 margin in sigmoid's active region.
        clusters = NUM_EXPERTS // TOP_K
        block = HIDDEN_SIZE // clusters
        perm = torch.randperm(
            clusters,
            generator=torch.Generator(device="cpu").manual_seed(_seed_for(self.base_seed, f"l{layer_idx}.rperm")),
        ).to(self.device)
        centers = _randn_bf16(
            (clusters, HIDDEN_SIZE),
            base_seed=self.base_seed,
            tag=f"l{layer_idx}.router_centers",
            std=(HIDDEN_SIZE**-0.5) * 0.35,
            device=self.device,
        )
        # Positive weight on each cluster's assigned 192-channel semantic block gives logit ~+2.0 vs ~0.0.
        for c in range(clusters):
            blk = int(perm[c].item())
            centers[c, blk * block : (blk + 1) * block] += 0.025
        jitter = _randn_bf16(
            (NUM_EXPERTS, HIDDEN_SIZE),
            base_seed=self.base_seed,
            tag=f"l{layer_idx}.router_jitter",
            std=(HIDDEN_SIZE**-0.5) * 0.02,
            device=self.device,
        )
        router = (centers.repeat_interleave(TOP_K, dim=0) + jitter).contiguous()
        cluster_corr = _randn_fp32(
            (clusters,),
            base_seed=self.base_seed,
            tag=f"l{layer_idx}.corr_centers",
            std=0.05,
            device=self.device,
        )
        expert_corr = _randn_fp32(
            (NUM_EXPERTS,),
            base_seed=self.base_seed,
            tag=f"l{layer_idx}.corr_jitter",
            std=0.003,
            device=self.device,
        )
        correction = (cluster_corr.repeat_interleave(TOP_K, dim=0) + expert_corr).contiguous()
        return router, correction

    def expert_bf16(self, layer_idx: int, expert_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate one routed expert's unquantized global BF16 ``(up, gate, down)`` matrices."""
        inter = MOE_INTERMEDIATE_SIZE
        tag = f"l{layer_idx}.e{expert_idx}"
        up = _randn_bf16((inter, HIDDEN_SIZE), base_seed=self.base_seed, tag=f"{tag}.up", std=HIDDEN_SIZE**-0.5, device=self.device)
        gate = _randn_bf16((inter, HIDDEN_SIZE), base_seed=self.base_seed, tag=f"{tag}.gate", std=HIDDEN_SIZE**-0.5, device=self.device)
        down = _randn_bf16((HIDDEN_SIZE, inter), base_seed=self.base_seed, tag=f"{tag}.down", std=(inter**-0.5) * 0.25, device=self.device)
        return up, gate, down

    def expert_quantized_or_dequant(
        self,
        layer_idx: int,
        expert_idx: int,
        *,
        lut: torch.Tensor,
        snap_to_nvfp4: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        up, gate, down = self.expert_bf16(layer_idx, expert_idx)
        if not snap_to_nvfp4:
            return up, gate, down
        ug = torch.cat((up, gate), dim=0)
        gain13 = (ug.abs().amax().float() / (448.0 * 6.0)).clamp_min(1e-30)
        gain2 = (down.abs().amax().float() / (448.0 * 6.0)).clamp_min(1e-30)
        p13, s13 = _quantize_nvfp4_with_gain(ug, gain13)
        p2, s2 = _quantize_nvfp4_with_gain(down, gain2)
        dq_ug = _dequantize_nvfp4(p13, s13, gain13, lut)
        dq_down = _dequantize_nvfp4(p2, s2, gain2, lut)
        return dq_ug[:MOE_INTERMEDIATE_SIZE], dq_ug[MOE_INTERMEDIATE_SIZE:], dq_down

    def mtp_tensors_full(self) -> dict[str, torch.Tensor]:
        mtp_idx = self.text.num_hidden_layers
        return {
            "eh_proj": _randn_bf16(
                (HIDDEN_SIZE, 2 * HIDDEN_SIZE),
                base_seed=self.base_seed,
                tag=f"l{mtp_idx}.eh_proj",
                std=(2 * HIDDEN_SIZE) ** -0.5,
                device=self.device,
            ),
            "enorm": _norm_weight(HIDDEN_SIZE, base_seed=self.base_seed, tag=f"l{mtp_idx}.enorm", device=self.device),
            "hnorm": _norm_weight(HIDDEN_SIZE, base_seed=self.base_seed, tag=f"l{mtp_idx}.hnorm", device=self.device),
            "input_layernorm": _norm_weight(HIDDEN_SIZE, base_seed=self.base_seed, tag=f"l{mtp_idx}.in_norm", device=self.device),
            "post_attention_layernorm": _norm_weight(HIDDEN_SIZE, base_seed=self.base_seed, tag=f"l{mtp_idx}.post_norm", device=self.device),
            "shared_head.norm": _norm_weight(HIDDEN_SIZE, base_seed=self.base_seed, tag=f"l{mtp_idx}.head_norm", device=self.device),
        }


def _convert_linear(weight: torch.Tensor, mode: str | None) -> object:
    if mode is None:
        return weight.contiguous()
    if mode == "mxfp8":
        return quantize_bf16_linear_as_mxfp8(weight.contiguous(), retain_scale_rows=False)
    if mode == "nvfp4":
        return nvfp4_draft_projection(weight.contiguous())
    raise ValueError(f"unsupported linear mode: {mode!r}")


def _build_nvfp4_csf_experts(
    spec: _SyntheticWeightSpec,
    layer_idx: int,
    *,
    shard: TensorParallelShard,
    scale_scratch: tuple[torch.Tensor, torch.Tensor],
) -> object:
    """Quantize 256 routed experts on the rank's shard to NVFP4 W4A16 with CSF block planes."""
    first, last = shard.partition(MOE_INTERMEDIATE_SIZE, alignment=32)
    local = last - first
    device = spec.device

    w13 = torch.empty((NUM_EXPERTS, 2 * local, HIDDEN_SIZE // 2), dtype=torch.uint8, device=device)
    w2 = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, local // 2), dtype=torch.uint8, device=device)
    s13_logical = torch.empty((NUM_EXPERTS, 2 * local, HIDDEN_SIZE // 16), dtype=torch.uint8, device=device)
    s2_logical = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, local // 16), dtype=torch.uint8, device=device)
    g13 = torch.empty((NUM_EXPERTS,), dtype=torch.float32, device=device)
    g2 = torch.empty((NUM_EXPERTS,), dtype=torch.float32, device=device)

    for e in range(NUM_EXPERTS):
        up_full, gate_full, down_full = spec.expert_bf16(layer_idx, e)
        # Compute per-expert global gains over the unsharded expert matrices so TP1 and TP4
        # quantize matching shards to identical NVFP4 bytes and scales.
        amax13 = torch.maximum(up_full.abs().amax(), gate_full.abs().amax()).float()
        gain13 = (amax13 / (448.0 * 6.0)).clamp_min(1e-30)
        amax2 = down_full.abs().amax().float()
        gain2 = (amax2 / (448.0 * 6.0)).clamp_min(1e-30)

        ug_shard = torch.cat((up_full[first:last], gate_full[first:last]), dim=0).contiguous()
        down_shard = down_full[:, first:last].contiguous()
        p13, b13 = _quantize_nvfp4_with_gain(ug_shard, gain13)
        p2, b2 = _quantize_nvfp4_with_gain(down_shard, gain2)
        w13[e].copy_(p13)
        s13_logical[e].copy_(b13)
        g13[e].copy_(gain13)
        w2[e].copy_(p2)
        s2_logical[e].copy_(b2)
        g2[e].copy_(gain2)

    csf13 = encode_csf_source(s13_logical, quantization="nvfp4")
    csf2 = encode_csf_source(s2_logical, quantization="nvfp4")
    del s13_logical, s2_logical

    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=NUM_EXPERTS, hidden_size=HIDDEN_SIZE, intermediate_size=local),
    )
    packed = moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=scale_scratch[0],
        w2_block_scales=scale_scratch[1],
        w13_global_scales=g13,
        w2_global_scales=g2,
    )
    return prepare_experts_weights(
        plan=plan,
        weights=moe.Nvfp4CsfWeights(packed=packed, w13_scales=csf13, w2_scales=csf2),
    )


def _build_synthetic_model_weights(
    config: Glm54Config,
    device: torch.device,
    *,
    shard: TensorParallelShard,
    base_seed: int = 5400,
    online_mxfp8: bool = False,
    host_embedding: bool = False,
    include_mtp: bool = False,
    quantize_draft: bool = False,
) -> tuple[ModelWeights, _SyntheticWeightSpec]:
    """Assemble one rank's ``ModelWeights`` directly in CUDA (and optional mapped host) memory."""
    spec = _SyntheticWeightSpec(config=config, base_seed=base_seed, device=device)
    text = config.text_config
    with torch.device("meta"):
        tree = Glm54ForConditionalGeneration(config).eval().requires_grad_(False)

    proj_mode = "mxfp8" if online_mxfp8 else None
    draft_proj_mode = "nvfp4" if quantize_draft else None

    raw_embed = spec.embedding()
    host_owner = None
    if host_embedding:
        host_owner = MappedHostAllocation(tuple(raw_embed.shape), raw_embed.dtype, device)
        host_owner.device_view.copy_(raw_embed)
        embedding = host_owner.device_view
        del raw_embed
    else:
        embedding = raw_embed
        tree.model.language_model.embed_tokens.weight = torch.nn.Parameter(embedding, requires_grad=False)

    norm = spec.final_norm()
    tree.model.language_model.norm.weight = torch.nn.Parameter(norm, requires_grad=False)

    loop_gates = tuple(LoopGateWeights(*spec.loop_gate(c)) for c in range(text.loop_cycles))
    for gate_mod, gate_w in zip(tree.model.language_model.loop_damp_gates, loop_gates, strict=True):
        gate_mod.weight = torch.nn.Parameter(gate_w.weight, requires_grad=False)
        gate_mod.bias = torch.nn.Parameter(gate_w.bias, requires_grad=False)

    v0, v1 = shard.padded_partition(VOCABULARY, alignment=64)
    head_bf16 = spec.lm_head_full()[v0:v1].contiguous()
    if online_mxfp8:
        head: object = quantize_bf16_linear_as_mxfp8(head_bf16, retain_scale_rows=False, rows_per_chunk=1024)
    else:
        head = head_bf16
        tree.lm_head.weight = torch.nn.Parameter(head_bf16, requires_grad=False)
    tree.lm_head.out_features = v1 - v0

    draft_head = None
    if include_mtp and quantize_draft:
        draft_head = nvfp4_draft_head(head_bf16)
    if online_mxfp8:
        del head_bf16

    has_moe = text.first_k_dense_replace < text.num_hidden_layers or include_mtp
    scale_scratch = allocate_expert_scale_scratch(device, shard=shard) if has_moe else None

    h0, h1 = shard.partition(NUM_HEADS)
    d0, d1 = shard.partition(text.intermediate_size, alignment=32)
    s0, s1 = shard.partition(MOE_INTERMEDIATE_SIZE, alignment=32)

    def shard_attention(layer_idx: int, *, full_indexer: bool, mode: str | None) -> dict[str, object]:
        full = spec.attention_full(layer_idx, full_indexer=full_indexer)
        attn: dict[str, object] = {
            "qkv_a_proj": _convert_linear(full["qkv_a_proj"], mode),
            "q_b_proj": _convert_linear(full["q_b_proj"][h0 * QK_HEAD_DIM : h1 * QK_HEAD_DIM], mode),
            "kv_b_proj": full["kv_b_proj"][h0:h1].contiguous(),
            "o_proj": _convert_linear(full["o_proj"][:, h0 * V_HEAD_DIM : h1 * V_HEAD_DIM], mode),
            "q_a_layernorm.weight": full["q_a_layernorm.weight"],
            "kv_a_layernorm.weight": full["kv_a_layernorm.weight"],
        }
        if full_indexer:
            for key in (
                "indexer.wk",
                "indexer.wq_b",
                "indexer.weights_proj",
                "indexer.k_norm.weight",
                "indexer.k_norm.bias",
            ):
                attn[key] = full[key]
        return attn

    layers: list[LayerWeights] = []
    for layer_idx in range(text.num_hidden_layers):
        attn = shard_attention(
            layer_idx,
            full_indexer=is_full_indexer_layer(text, layer_idx),
            mode=proj_mode,
        )
        if layer_idx < text.first_k_dense_replace:
            gate, up, down = spec.dense_mlp_full(layer_idx)
            mlp: MLPWeights | MoEWeights = MLPWeights(
                gate_up=_convert_linear(torch.cat((gate[d0:d1], up[d0:d1]), dim=0), proj_mode),
                down=_convert_linear(down[:, d0:d1], proj_mode),
            )
        else:
            assert scale_scratch is not None
            sh_gate, sh_up, sh_down = spec.shared_mlp_full(layer_idx)
            router, correction = spec.router_full(layer_idx)
            experts = _build_nvfp4_csf_experts(spec, layer_idx, shard=shard, scale_scratch=scale_scratch)
            mlp = MoEWeights(
                router=router,
                correction=correction,
                experts=experts,
                shared=MLPWeights(
                    gate_up=_convert_linear(torch.cat((sh_gate[s0:s1], sh_up[s0:s1]), dim=0), proj_mode),
                    down=_convert_linear(sh_down[:, s0:s1], proj_mode),
                ),
                experts_a4_prefill=False,
            )
        in_norm, post_norm = spec.layer_norms(layer_idx)
        layers.append(
            LayerWeights(
                attention=attn,
                mlp=mlp,
                input_layernorm=in_norm,
                post_attention_layernorm=post_norm,
            )
        )

    mtp_weights: MTPWeights | None = None
    if include_mtp:
        assert scale_scratch is not None
        mtp_idx = text.num_hidden_layers
        mtp_attn = shard_attention(mtp_idx, full_indexer=True, mode=draft_proj_mode)
        sh_gate, sh_up, sh_down = spec.shared_mlp_full(mtp_idx)
        router, correction = spec.router_full(mtp_idx)
        mtp_experts = _build_nvfp4_csf_experts(spec, mtp_idx, shard=shard, scale_scratch=scale_scratch)
        mtp_mlp = MoEWeights(
            router=router,
            correction=correction,
            experts=mtp_experts,
            shared=MLPWeights(
                gate_up=_convert_linear(torch.cat((sh_gate[s0:s1], sh_up[s0:s1]), dim=0), draft_proj_mode),
                down=_convert_linear(sh_down[:, s0:s1], draft_proj_mode),
            ),
            experts_a4_prefill=False,
        )
        raw_mtp_tensors = spec.mtp_tensors_full()
        mtp_tensors: dict[str, object] = {
            **raw_mtp_tensors,
            "eh_proj": _convert_linear(raw_mtp_tensors["eh_proj"], draft_proj_mode),
        }
        mtp_weights = MTPWeights(
            attention=mtp_attn,
            mlp=mtp_mlp,
            tensors=mtp_tensors,
            draft_head=draft_head,
        )

    torch.cuda.synchronize(device)
    weights = ModelWeights(
        tree=tree,
        config=config,
        shard=shard,
        embedding=embedding,
        norm=norm,
        head=head,
        layers=tuple(layers),
        loop_gates=loop_gates,
        expert_scale_scratch=scale_scratch,
        allocated_bytes=0,
        mtp=mtp_weights,
        host_embedding=host_embedding,
        host_embedding_owner=host_owner,
    )
    return weights, spec


def _get_cached_bundle(
    *,
    config: Glm54Config,
    device: torch.device,
    base_seed: int = 5400,
    online_mxfp8: bool = False,
    host_embedding: bool = False,
    include_mtp: bool = False,
    quantize_draft: bool = False,
) -> tuple[ModelWeights, _SyntheticWeightSpec]:
    global _ACTIVE_BUNDLE_KEY, _ACTIVE_BUNDLE_VALUE
    text = config.text_config
    key = (
        text.num_hidden_layers,
        text.loop_prelude_layers,
        text.loop_layers,
        text.loop_coda_layers,
        text.first_k_dense_replace,
        text.indexer_types,
        base_seed,
        online_mxfp8,
        host_embedding,
        include_mtp,
        quantize_draft,
    )
    if _ACTIVE_BUNDLE_KEY != key or _ACTIVE_BUNDLE_VALUE is None:
        _release_cached_bundle()
        _ACTIVE_BUNDLE_VALUE = _build_synthetic_model_weights(
            config,
            device,
            shard=TensorParallelShard(0, 1),
            base_seed=base_seed,
            online_mxfp8=online_mxfp8,
            host_embedding=host_embedding,
            include_mtp=include_mtp,
            quantize_draft=quantize_draft,
        )
        _ACTIVE_BUNDLE_KEY = key
    return _ACTIVE_BUNDLE_VALUE


# ---------------------------------------------------------------------------
# Self-contained PyTorch reference implementing GLM-5.4 looped text and MTP math.
# ---------------------------------------------------------------------------


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm matching GLM-5.4 precision: FP32 variance, cast normalized values before gain."""
    dtype = x.dtype
    vals = x.float()
    vals = vals * torch.rsqrt(vals.pow(2).mean(dim=-1, keepdim=True) + eps)
    return weight * vals.to(dtype)


def _ref_compute_mrope_axes(mrope_section: tuple[int, int, int]) -> torch.Tensor:
    remaining = list(mrope_section)
    axes: list[int] = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return torch.tensor(axes, dtype=torch.long)


def _ref_mrope_cos_sin(
    position_ids_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_axes: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute interleaved 3D MRoPE ``(cos, sin)`` of shape ``[seq, 64]``."""
    freqs = position_ids_3d[..., None].float() * inv_freq.to(device=position_ids_3d.device, dtype=torch.float32)
    axes = mrope_axes.to(device=position_ids_3d.device).view(1, 1, -1).expand(1, position_ids_3d.shape[1], -1)
    cos_half = freqs.cos().gather(0, axes).squeeze(0)
    sin_half = freqs.sin().gather(0, axes).squeeze(0)
    cos = torch.cat((cos_half, cos_half), dim=-1).to(dtype)
    sin = torch.cat((sin_half, sin_half), dim=-1).to(dtype)
    return cos, sin


def _ref_apply_rotary_interleave(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    unsqueeze_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = cos.shape[-1] // 2
    c = cos[..., :half].unsqueeze(unsqueeze_dim)
    s = sin[..., :half].unsqueeze(unsqueeze_dim)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    q_rot = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1)
    k_rot = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1)
    return q_rot, k_rot


def _ref_normalized_hadamard(x: torch.Tensor) -> torch.Tensor:
    width = x.shape[-1]
    vals = x.float()
    stride = 1
    while stride < width:
        pairs = vals.reshape(*x.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        vals = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return (vals * (width**-0.5)).to(x.dtype)


class _ReferenceGlmLoopTextModel:
    """Self-contained stateful PyTorch reference for GLM-5.4 prelude, 2-cycle loop, and coda."""

    def __init__(self, spec: _SyntheticWeightSpec, *, snap_experts_to_nvfp4: bool) -> None:
        self.spec = spec
        self.text = spec.text
        self.device = spec.device
        self.snap_experts_to_nvfp4 = snap_experts_to_nvfp4
        self.lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=self.device)
        self.inv_freq = compute_inv_freq(QK_ROPE_HEAD_DIM, self.text.rope_theta, device=self.device)
        self.mrope_axes = _ref_compute_mrope_axes(self.text.mrope_section)
        self.embed = spec.embedding()
        self.norm = spec.final_norm()
        self.lm_head = spec.lm_head_full()
        self.loop_gates = [spec.loop_gate(c) for c in range(self.text.loop_cycles)]
        self.layers = []
        for idx in range(self.text.num_hidden_layers):
            in_norm, post_norm = spec.layer_norms(idx)
            attn = spec.attention_full(idx, full_indexer=is_full_indexer_layer(self.text, idx))
            if idx < self.text.first_k_dense_replace:
                mlp_info: dict[str, Any] = {"kind": "dense", "weights": spec.dense_mlp_full(idx)}
            else:
                router, correction = spec.router_full(idx)
                mlp_info = {
                    "kind": "moe",
                    "router": router,
                    "correction": correction,
                    "shared": spec.shared_mlp_full(idx),
                }
            self.layers.append(
                {
                    "idx": idx,
                    "in_norm": in_norm,
                    "post_norm": post_norm,
                    "attn": attn,
                    "mlp": mlp_info,
                }
            )
        self.reset_cache()

    def reset_cache(self) -> None:
        self.kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.idx_cache: dict[int, torch.Tensor] = {}
        self.seen_tokens = 0

    def _run_indexer(
        self,
        layer_idx: int,
        attn: dict[str, torch.Tensor],
        hidden: torch.Tensor,
        q_resid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = hidden.shape[0]
        q = F.linear(q_resid, attn["indexer.wq_b"]).view(seq_len, INDEX_NUM_HEADS, INDEX_HEAD_DIM)
        q_rot, q_pass = torch.split(q, [INDEX_ROPE_DIM, INDEX_HEAD_DIM - INDEX_ROPE_DIM], dim=-1)
        k_raw = F.linear(hidden, attn["indexer.wk"])
        k_norm = F.layer_norm(
            k_raw.float(),
            (INDEX_HEAD_DIM,),
            attn["indexer.k_norm.weight"].float(),
            attn["indexer.k_norm.bias"].float(),
            INDEX_K_NORM_EPS,
        ).to(hidden.dtype)
        k_rot, k_pass = torch.split(k_norm.unsqueeze(1), [INDEX_ROPE_DIM, INDEX_HEAD_DIM - INDEX_ROPE_DIM], dim=-1)
        q_rot, k_rot = _ref_apply_rotary_interleave(q_rot, k_rot, cos, sin, unsqueeze_dim=1)
        q_had = _ref_normalized_hadamard(torch.cat((q_rot, q_pass), dim=-1))
        k_had = _ref_normalized_hadamard(torch.cat((k_rot, k_pass), dim=-1).squeeze(1))
        if layer_idx in self.idx_cache:
            k_all = torch.cat((self.idx_cache[layer_idx], k_had), dim=0)
        else:
            k_all = k_had
        self.idx_cache[layer_idx] = k_all
        scores = F.relu(torch.einsum("shd,td->sht", q_had.float(), k_all.float()) * (INDEX_HEAD_DIM**-0.5))
        weights = F.linear(hidden.float(), attn["indexer.weights_proj"].float()) * (INDEX_NUM_HEADS**-0.5)
        index_scores = torch.einsum("sh,sht->st", weights, scores) + causal_mask.float()
        k_select = min(INDEX_TOPK, k_all.shape[0])
        return index_scores.topk(k_select, dim=-1).indices.to(torch.int64)

    def _expand_kv(
        self,
        k_pass: torch.Tensor,
        k_rot: torch.Tensor,
        kv_b_proj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # kv_b_proj: [64, 192 + 256, 512]; k_pass: [T, 512]; k_rot: [T, 64].
        k_nope = torch.einsum("tc,hdc->htd", k_pass.float(), kv_b_proj[:, :QK_NOPE_HEAD_DIM, :].float())
        values = torch.einsum("tc,hvc->htv", k_pass.float(), kv_b_proj[:, QK_NOPE_HEAD_DIM:, :].float())
        k_pe = k_rot.float().unsqueeze(0).expand(NUM_HEADS, -1, -1)
        return torch.cat((k_nope, k_pe), dim=-1), values

    def _run_attention(
        self,
        layer_idx: int,
        cache_idx: int,
        attn: dict[str, torch.Tensor],
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
        window_mask: torch.Tensor,
        *,
        prev_topk: torch.Tensor | None,
        cycle0_kv: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        seq_len = hidden.shape[0]
        q_resid = _ref_rms_norm(F.linear(hidden, attn["q_a_proj"]), attn["q_a_layernorm.weight"], self.text.rms_norm_eps)
        q_states = F.linear(q_resid, attn["q_b_proj"]).view(seq_len, NUM_HEADS, QK_HEAD_DIM).transpose(0, 1)
        q_pass, q_rot = torch.split(q_states, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)
        kv_proj = F.linear(hidden, attn["kv_a_proj_with_mqa"])
        kv_pass, k_rot = torch.split(kv_proj, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
        k_pass = _ref_rms_norm(kv_pass, attn["kv_a_layernorm.weight"], self.text.rms_norm_eps)
        q_rot, k_rot = _ref_apply_rotary_interleave(q_rot, k_rot.unsqueeze(0), cos, sin, unsqueeze_dim=0)
        k_rot = k_rot.squeeze(0)

        if cache_idx in self.kv_cache:
            prev_p, prev_r = self.kv_cache[cache_idx]
            k_pass_all = torch.cat((prev_p, k_pass), dim=0)
            k_rot_all = torch.cat((prev_r, k_rot), dim=0)
        else:
            k_pass_all, k_rot_all = k_pass, k_rot
        self.kv_cache[cache_idx] = (k_pass_all, k_rot_all)

        if cycle0_kv is None and "indexer.wk" in attn:
            topk = self._run_indexer(layer_idx, attn, hidden, q_resid, cos, sin, causal_mask)
        else:
            assert prev_topk is not None
            topk = prev_topk

        total_len = k_pass_all.shape[0]
        query = torch.cat((q_pass.float(), q_rot.float()), dim=-1)  # [64, S, 256]
        keys, values = self._expand_kv(k_pass_all, k_rot_all, attn["kv_b_proj"])

        index_excluded = torch.ones((seq_len, total_len), dtype=torch.bool, device=self.device)
        index_excluded.scatter_(1, topk, False)
        neg_inf = float("-inf")
        prefix_mask = causal_mask.float().masked_fill(index_excluded, neg_inf)

        if cycle0_kv is not None:
            prefix_keys, prefix_values = self._expand_kv(cycle0_kv[0], cycle0_kv[1], attn["kv_b_proj"])
            keys = torch.cat((prefix_keys, keys), dim=1)
            values = torch.cat((prefix_values, values), dim=1)
            mask = torch.cat((prefix_mask, window_mask.float()), dim=1)
        else:
            mask = prefix_mask

        logits = torch.matmul(query, keys.transpose(-1, -2)) * (QK_HEAD_DIM**-0.5)
        logits = logits + mask.unsqueeze(0)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        attended = torch.matmul(probs, values).transpose(0, 1).reshape(seq_len, NUM_HEADS * V_HEAD_DIM).to(hidden.dtype)
        return F.linear(attended, attn["o_proj"]), topk, (k_pass_all, k_rot_all)

    def _run_mlp(self, layer_idx: int, mlp: dict[str, Any], hidden: torch.Tensor) -> torch.Tensor:
        if mlp["kind"] == "dense":
            gate, up, down = mlp["weights"]
            return F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up), down)

        logits = F.linear(hidden.float(), mlp["router"].float())
        scores = logits.sigmoid()
        topk_idx = (scores + mlp["correction"].float()).topk(TOP_K, dim=-1, sorted=False).indices
        topk_w = scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALING_FACTOR

        routed = torch.zeros_like(hidden, dtype=torch.float32)
        for e in topk_idx.unique().tolist():
            up, gate, down = self.spec.expert_quantized_or_dequant(
                layer_idx,
                e,
                lut=self.lut,
                snap_to_nvfp4=self.snap_experts_to_nvfp4,
            )
            mask = topk_idx == e
            toks, slots = mask.nonzero(as_tuple=True)
            xe = hidden[toks]
            inter = F.silu(F.linear(xe, gate)) * F.linear(xe, up)
            ye = F.linear(inter, down)
            routed.index_add_(0, toks, ye.float() * topk_w[toks, slots].unsqueeze(-1))

        sh_gate, sh_up, sh_down = mlp["shared"]
        shared = F.linear(F.silu(F.linear(hidden, sh_gate)) * F.linear(hidden, sh_up), sh_down)
        return (routed + shared.float()).to(hidden.dtype)

    def _run_layer(
        self,
        layer: dict[str, Any],
        cache_idx: int,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
        window_mask: torch.Tensor,
        *,
        prev_topk: torch.Tensor | None,
        cycle0_kv: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        norm_in = _ref_rms_norm(hidden, layer["in_norm"], self.text.rms_norm_eps)
        attn_out, topk, kv = self._run_attention(
            layer["idx"],
            cache_idx,
            layer["attn"],
            norm_in,
            cos,
            sin,
            causal_mask,
            window_mask,
            prev_topk=prev_topk,
            cycle0_kv=cycle0_kv,
        )
        hidden = hidden + attn_out
        mlp_in = _ref_rms_norm(hidden, layer["post_norm"], self.text.rms_norm_eps)
        hidden = hidden + self._run_mlp(layer["idx"], layer["mlp"], mlp_in)
        return hidden, topk, kv

    @torch.no_grad()
    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one prefill chunk or decode step, returning ``(normalized_hidden, logits)``."""
        seq_len = int(token_ids.numel())
        start = self.seen_tokens
        total = start + seq_len
        q_pos = torch.arange(start, total, dtype=torch.int64, device=self.device)
        k_pos = torch.arange(0, total, dtype=torch.int64, device=self.device)
        pos_3d = q_pos.unsqueeze(0).expand(3, seq_len)
        cos, sin = _ref_mrope_cos_sin(pos_3d, self.inv_freq, self.mrope_axes, torch.bfloat16)

        causal_allowed = k_pos[None, :] <= q_pos[:, None]
        window_allowed = causal_allowed & (k_pos[None, :] >= (q_pos[:, None] - self.text.loop_swa_window + 1))
        neg_inf = float("-inf")
        causal_mask = torch.zeros((seq_len, total), dtype=torch.float32, device=self.device).masked_fill(~causal_allowed, neg_inf)
        window_mask = torch.zeros((seq_len, total), dtype=torch.float32, device=self.device).masked_fill(~window_allowed, neg_inf)

        hidden = self.embed[token_ids]
        prelude_end = self.text.loop_prelude_layers
        loop_end = prelude_end + self.text.loop_layers

        topk: torch.Tensor | None = None
        for idx in range(prelude_end):
            hidden, topk, _ = self._run_layer(
                self.layers[idx],
                idx,
                hidden,
                cos,
                sin,
                causal_mask,
                window_mask,
                prev_topk=topk,
                cycle0_kv=None,
            )

        first_cycle_topk: list[torch.Tensor] = []
        first_cycle_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for cycle in range(self.text.loop_cycles):
            cycle_in = hidden
            gate_w, gate_b = self.loop_gates[cycle]
            gate_in = F.rms_norm(cycle_in, (HIDDEN_SIZE,))
            beta = torch.sigmoid(F.linear(gate_in.float(), gate_w.float(), gate_b.float()))
            for offset, idx in enumerate(range(prelude_end, loop_end)):
                hidden, cur_topk, kv = self._run_layer(
                    self.layers[idx],
                    idx + cycle * self.text.loop_layers,
                    hidden,
                    cos,
                    sin,
                    causal_mask,
                    window_mask,
                    prev_topk=topk if cycle == 0 else first_cycle_topk[offset],
                    cycle0_kv=None if cycle == 0 else first_cycle_kv[offset],
                )
                if cycle == 0:
                    topk = cur_topk
                    first_cycle_topk.append(cur_topk)
                    first_cycle_kv.append(kv)
            hidden = (cycle_in.float() + beta * (hidden.float() - cycle_in.float())).to(torch.bfloat16)

        topk = first_cycle_topk[-1]
        for idx in range(loop_end, self.text.num_hidden_layers):
            hidden, topk, _ = self._run_layer(
                self.layers[idx],
                idx + (self.text.loop_cycles - 1) * self.text.loop_layers,
                hidden,
                cos,
                sin,
                causal_mask,
                window_mask,
                prev_topk=topk,
                cycle0_kv=None,
            )

        self.seen_tokens = total
        normalized = _ref_rms_norm(hidden, self.norm, self.text.rms_norm_eps)
        logits = F.linear(normalized, self.lm_head)
        return normalized, logits


class _ReferenceGlmLoopMTP:
    """Self-contained PyTorch reference for GLM-5.4 MTP layer absorption and drafting."""

    def __init__(self, spec: _SyntheticWeightSpec, *, snap_experts_to_nvfp4: bool) -> None:
        self.spec = spec
        self.text = spec.text
        self.mtp_idx = self.text.num_hidden_layers
        self.device = spec.device
        self.snap_experts_to_nvfp4 = snap_experts_to_nvfp4
        self.lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=self.device)
        self.inv_freq = compute_inv_freq(QK_ROPE_HEAD_DIM, self.text.rope_theta, device=self.device)
        self.mrope_axes = _ref_compute_mrope_axes(self.text.mrope_section)
        self.embed = spec.embedding()
        self.lm_head = spec.lm_head_full()
        self.tensors = spec.mtp_tensors_full()
        self.attn = spec.attention_full(self.mtp_idx, full_indexer=True)
        router, correction = spec.router_full(self.mtp_idx)
        self.mlp = {
            "kind": "moe",
            "router": router,
            "correction": correction,
            "shared": spec.shared_mlp_full(self.mtp_idx),
        }
        self.kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self.idx_cache: torch.Tensor | None = None

    def _embed_and_project(
        self,
        token_ids: torch.Tensor,
        prev_hidden: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embed[token_ids]
        embedded = embedded.masked_fill((positions == 0)[:, None], 0)
        e_norm = _ref_rms_norm(embedded, self.tensors["enorm"], self.text.rms_norm_eps)
        h_norm = _ref_rms_norm(prev_hidden, self.tensors["hnorm"], self.text.rms_norm_eps)
        residual = F.linear(torch.cat((e_norm, h_norm), dim=-1), self.tensors["eh_proj"])
        normalized = _ref_rms_norm(residual, self.tensors["input_layernorm"], self.text.rms_norm_eps)
        return residual, normalized

    @torch.no_grad()
    def absorb(self, token_ids: torch.Tensor, prev_hidden: torch.Tensor, positions: torch.Tensor) -> None:
        _, norm_in = self._embed_and_project(token_ids, prev_hidden, positions)
        pos_3d = positions.unsqueeze(0).expand(3, positions.numel())
        cos, sin = _ref_mrope_cos_sin(pos_3d, self.inv_freq, self.mrope_axes, torch.bfloat16)
        kv_proj = F.linear(norm_in, self.attn["kv_a_proj_with_mqa"])
        kv_pass, k_rot = torch.split(kv_proj, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
        k_pass = _ref_rms_norm(kv_pass, self.attn["kv_a_layernorm.weight"], self.text.rms_norm_eps)
        _, k_rot = _ref_apply_rotary_interleave(k_rot.unsqueeze(0), k_rot.unsqueeze(0), cos, sin, unsqueeze_dim=0)
        k_rot = k_rot.squeeze(0)
        if self.kv_cache is None:
            self.kv_cache = (k_pass, k_rot)
        else:
            self.kv_cache = (
                torch.cat((self.kv_cache[0], k_pass), dim=0),
                torch.cat((self.kv_cache[1], k_rot), dim=0),
            )
        k_raw = F.linear(norm_in, self.attn["indexer.wk"])
        k_norm = F.layer_norm(
            k_raw.float(),
            (INDEX_HEAD_DIM,),
            self.attn["indexer.k_norm.weight"].float(),
            self.attn["indexer.k_norm.bias"].float(),
            INDEX_K_NORM_EPS,
        ).to(norm_in.dtype)
        k_r, k_p = torch.split(k_norm.unsqueeze(1), [INDEX_ROPE_DIM, INDEX_HEAD_DIM - INDEX_ROPE_DIM], dim=-1)
        _, k_r = _ref_apply_rotary_interleave(k_r, k_r, cos, sin, unsqueeze_dim=1)
        k_had = _ref_normalized_hadamard(torch.cat((k_r, k_p), dim=-1).squeeze(1))
        self.idx_cache = k_had if self.idx_cache is None else torch.cat((self.idx_cache, k_had), dim=0)

    @torch.no_grad()
    def step(
        self,
        token_ids: torch.Tensor,
        prev_hidden: torch.Tensor,
        positions: torch.Tensor,
        *,
        reuse_topk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, norm_in = self._embed_and_project(token_ids, prev_hidden, positions)
        seq_len = int(token_ids.numel())
        pos_3d = positions.unsqueeze(0).expand(3, seq_len)
        cos, sin = _ref_mrope_cos_sin(pos_3d, self.inv_freq, self.mrope_axes, torch.bfloat16)

        q_resid = _ref_rms_norm(
            F.linear(norm_in, self.attn["q_a_proj"]),
            self.attn["q_a_layernorm.weight"],
            self.text.rms_norm_eps,
        )
        q_states = F.linear(q_resid, self.attn["q_b_proj"]).view(seq_len, NUM_HEADS, QK_HEAD_DIM).transpose(0, 1)
        q_pass, q_rot = torch.split(q_states, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)
        kv_proj = F.linear(norm_in, self.attn["kv_a_proj_with_mqa"])
        kv_pass, k_rot = torch.split(kv_proj, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
        k_pass = _ref_rms_norm(kv_pass, self.attn["kv_a_layernorm.weight"], self.text.rms_norm_eps)
        q_rot, k_rot = _ref_apply_rotary_interleave(q_rot, k_rot.unsqueeze(0), cos, sin, unsqueeze_dim=0)
        k_rot = k_rot.squeeze(0)
        if self.kv_cache is None:
            k_pass_all, k_rot_all = k_pass, k_rot
        else:
            k_pass_all = torch.cat((self.kv_cache[0], k_pass), dim=0)
            k_rot_all = torch.cat((self.kv_cache[1], k_rot), dim=0)
        self.kv_cache = (k_pass_all, k_rot_all)

        total = k_pass_all.shape[0]
        k_pos = torch.arange(0, total, dtype=torch.int64, device=self.device)
        causal_mask = torch.zeros((seq_len, total), dtype=torch.float32, device=self.device).masked_fill(
            k_pos[None, :] > positions[:, None], float("-inf")
        )
        if reuse_topk is None:
            q_i = F.linear(q_resid, self.attn["indexer.wq_b"]).view(seq_len, INDEX_NUM_HEADS, INDEX_HEAD_DIM)
            qi_r, qi_p = torch.split(q_i, [INDEX_ROPE_DIM, INDEX_HEAD_DIM - INDEX_ROPE_DIM], dim=-1)
            k_raw = F.linear(norm_in, self.attn["indexer.wk"])
            k_norm = F.layer_norm(
                k_raw.float(),
                (INDEX_HEAD_DIM,),
                self.attn["indexer.k_norm.weight"].float(),
                self.attn["indexer.k_norm.bias"].float(),
                INDEX_K_NORM_EPS,
            ).to(norm_in.dtype)
            ki_r, ki_p = torch.split(k_norm.unsqueeze(1), [INDEX_ROPE_DIM, INDEX_HEAD_DIM - INDEX_ROPE_DIM], dim=-1)
            qi_r, ki_r = _ref_apply_rotary_interleave(qi_r, ki_r, cos, sin, unsqueeze_dim=1)
            q_had = _ref_normalized_hadamard(torch.cat((qi_r, qi_p), dim=-1))
            k_had = _ref_normalized_hadamard(torch.cat((ki_r, ki_p), dim=-1).squeeze(1))
            self.idx_cache = k_had if self.idx_cache is None else torch.cat((self.idx_cache, k_had), dim=0)
            scores = F.relu(torch.einsum("shd,td->sht", q_had.float(), self.idx_cache.float()) * (INDEX_HEAD_DIM**-0.5))
            weights = F.linear(norm_in.float(), self.attn["indexer.weights_proj"].float()) * (INDEX_NUM_HEADS**-0.5)
            index_scores = torch.einsum("sh,sht->st", weights, scores) + causal_mask
            topk = index_scores.topk(min(INDEX_TOPK, total), dim=-1).indices.to(torch.int64)
        else:
            topk = reuse_topk

        kv_b = self.attn["kv_b_proj"]
        k_nope = torch.einsum("tc,hdc->htd", k_pass_all.float(), kv_b[:, :QK_NOPE_HEAD_DIM, :].float())
        values = torch.einsum("tc,hvc->htv", k_pass_all.float(), kv_b[:, QK_NOPE_HEAD_DIM:, :].float())
        keys = torch.cat((k_nope, k_rot_all.float().unsqueeze(0).expand(NUM_HEADS, -1, -1)), dim=-1)
        query = torch.cat((q_pass.float(), q_rot.float()), dim=-1)

        excluded = torch.ones((seq_len, total), dtype=torch.bool, device=self.device).scatter_(1, topk, False)
        logits = torch.matmul(query, keys.transpose(-1, -2)) * (QK_HEAD_DIM**-0.5)
        logits = logits + causal_mask.masked_fill(excluded, float("-inf")).unsqueeze(0)
        attended = torch.matmul(F.softmax(logits, dim=-1), values).transpose(0, 1).reshape(seq_len, NUM_HEADS * V_HEAD_DIM).to(norm_in.dtype)
        residual = residual + F.linear(attended, self.attn["o_proj"])

        mlp_in = _ref_rms_norm(residual, self.tensors["post_attention_layernorm"], self.text.rms_norm_eps)
        router_logits = F.linear(mlp_in.float(), self.mlp["router"].float())
        scores = router_logits.sigmoid()
        e_idx = (scores + self.mlp["correction"].float()).topk(TOP_K, dim=-1, sorted=False).indices
        e_w = scores.gather(1, e_idx)
        e_w = (e_w / (e_w.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALING_FACTOR
        routed = torch.zeros_like(mlp_in, dtype=torch.float32)
        for e in e_idx.unique().tolist():
            up, gate, down = self.spec.expert_quantized_or_dequant(
                self.mtp_idx,
                e,
                lut=self.lut,
                snap_to_nvfp4=self.snap_experts_to_nvfp4,
            )
            mask = e_idx == e
            toks, slots = mask.nonzero(as_tuple=True)
            xe = mlp_in[toks]
            ye = F.linear(F.silu(F.linear(xe, gate)) * F.linear(xe, up), down)
            routed.index_add_(0, toks, ye.float() * e_w[toks, slots].unsqueeze(-1))
        sh_gate, sh_up, sh_down = self.mlp["shared"]
        shared = F.linear(F.silu(F.linear(mlp_in, sh_gate)) * F.linear(mlp_in, sh_up), sh_down)
        residual = residual + (routed + shared.float()).to(mlp_in.dtype)
        hidden = _ref_rms_norm(residual, self.tensors["shared_head.norm"], self.text.rms_norm_eps)
        return hidden, F.linear(hidden, self.lm_head), topk


# ---------------------------------------------------------------------------
# Metadata population helper for direct stack invocations.
# ---------------------------------------------------------------------------


def _populate_single_seq_metadata(
    metadata: DecoderMetadata,
    tokens: torch.Tensor,
    *,
    start_pos: int,
    block_table: torch.Tensor,
    state_slot: int,
    paged_swa: bool,
    sample_index: int | None = None,
) -> None:
    """Fill ``DecoderMetadata`` for one active sequence with trailing inactive rows when ``len < cap``."""
    device = metadata.token_ids.device
    cap = int(metadata.token_ids.numel())
    count = int(tokens.numel())
    assert 0 <= count <= cap
    idx = metadata.indexed

    metadata.token_ids.zero_()
    if count > 0:
        metadata.token_ids[:count].copy_(tokens.to(device=device, dtype=torch.int64))
    metadata.sample_indices.fill_(count - 1 if sample_index is None and count > 0 else (sample_index or 0))

    idx.block_table.fill_(-1)
    idx.block_table[0].copy_(block_table.to(device=device, dtype=torch.int32))
    idx.state_slots.fill_(-1)
    idx.state_slots[0] = state_slot if count > 0 else -1
    idx.num_tokens.fill_(count)
    idx.num_seqs.fill_(1 if count > 0 else 0)
    idx.query_start_loc.zero_()
    idx.query_start_loc[1:].fill_(count)

    idx.positions.fill_(-1)
    idx.mrope_positions.fill_(-1)
    idx.requests.zero_()
    if count > 0:
        pos = torch.arange(start_pos, start_pos + count, dtype=torch.int64, device=device)
        idx.positions[:count].copy_(pos)
        idx.mrope_positions[:, :count].copy_(pos.unsqueeze(0).expand(3, count))

    idx.token_slots.copy_(compute_token_slots(idx.positions, idx.block_table, idx.requests))
    if paged_swa:
        idx.swa_token_slots.copy_(idx.token_slots)
        idx.swa_block_table.copy_(idx.block_table)
    else:
        idx.swa_token_slots.copy_(compute_swa_token_slots(idx.positions, idx.requests, idx.state_slots))
        idx.swa_block_table.copy_(compute_swa_block_table(idx.state_slots, swa_blocks_per_slot=1))


def _permuted_block_table(blocks: int, *, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randperm(blocks, generator=gen, dtype=torch.int32).to(device)


# ---------------------------------------------------------------------------
# Looped stack numerical parity (ring-SWA, paged-SWA, multi-chunk, inactive rows).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("paged_swa", [False, True], ids=["ring_swa", "paged_swa"])
@torch.no_grad()
def test_looped_stack_parity_and_inactive_rows(paged_swa: bool):
    """Single-chunk prefill (192 > SWA=128), 5 decode steps, and inactive-row sentinel checks."""
    device = torch.device("cuda:0")
    config = _make_glm54_config()
    weights, spec = _get_cached_bundle(config=config, device=device, base_seed=5401)
    ref = _ReferenceGlmLoopTextModel(spec, snap_experts_to_nvfp4=True)

    seq_len = 192
    decode_steps = 5
    blocks = 8
    swa_blocks = blocks if paged_swa else 1
    state = DecoderState.allocate(config, pages=blocks, device=device, slots=4, paged_swa=paged_swa)
    block_table = _permuted_block_table(blocks, seed=77, device=device)

    prompt = _random_tokens(seq_len, seed=5402, device=device)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-synthetic-parity",
        workload_schema=f"glm54-parity-paged{int(paged_swa)}",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        meta_prefill = DecoderMetadata.allocate(seq_len, 1, blocks, device, samples=1, swa_blocks=swa_blocks)
        meta_decode = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=swa_blocks)
        meta_inactive = DecoderMetadata.allocate(2, 2, blocks, device, samples=2, swa_blocks=swa_blocks)
        scratch_prefill = DecoderScratch.allocate(seq_len, blocks, "prefill", device, shard=weights.shard, sample_rows=1)
        scratch_decode = DecoderScratch.allocate(1, blocks, "decode", device, shard=weights.shard, sample_rows=1)
        scratch_inactive = DecoderScratch.allocate(2, blocks, "decode", device, shard=weights.shard, sample_rows=2)

        prefill_stack = PreparedGlm54Stack(
            weights, scratch_prefill, state, meta_prefill, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="prefill", workspace=arena,
        )
        decode_stack = PreparedGlm54Stack(
            weights, scratch_decode, state, meta_decode, mode="decode",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="decode", workspace=arena,
        )
        inactive_stack = PreparedGlm54Stack(
            weights, scratch_inactive, state, meta_inactive, mode="decode",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="decode_b2", workspace=arena,
        )
        prefill_stack.functional(session=session)
        decode_stack.functional(session=session)
        inactive_stack.functional(session=session)
        session.tune()
        arena.release_preparation()
        session.freeze()

        state.clear_for_preparation()
        _populate_single_seq_metadata(
            meta_prefill, prompt, start_pos=0, block_table=block_table, state_slot=1, paged_swa=paged_swa
        )
        actual_hidden, actual_logits, _, _ = prefill_stack(meta_prefill)
        ref_hidden_all, ref_logits_all = ref.forward(prompt)
        ref_hidden = ref_hidden_all[-1:]
        ref_logits = ref_logits_all[-1:]

        assert actual_hidden is not None and actual_logits is not None
        assert torch.isfinite(actual_hidden).all() and torch.isfinite(actual_logits).all()
        assert _cosine_similarity(actual_hidden, ref_hidden) >= 0.998
        assert _cosine_similarity(actual_logits, ref_logits) >= 0.998
        assert int(actual_logits.argmax(dim=-1).item()) == int(ref_logits.argmax(dim=-1).item())

        next_token = int(ref_logits.argmax(dim=-1).item())
        for step in range(decode_steps):
            pos = seq_len + step
            tok_tensor = torch.tensor([next_token], dtype=torch.int64, device=device)
            _populate_single_seq_metadata(
                meta_decode, tok_tensor, start_pos=pos, block_table=block_table, state_slot=1, paged_swa=paged_swa
            )
            step_hidden, step_logits, _, _ = decode_stack(meta_decode)
            ref_step_hidden, ref_step_logits = ref.forward(tok_tensor)
            assert step_hidden is not None and step_logits is not None
            assert torch.isfinite(step_hidden).all() and torch.isfinite(step_logits).all()
            cos_h = _cosine_similarity(step_hidden, ref_step_hidden)
            cos_l = _cosine_similarity(step_logits, ref_step_logits)
            assert cos_h >= 0.998, f"decode step {step} (pos={pos}) hidden cos={cos_h:.6f}"
            assert cos_l >= 0.998, f"decode step {step} (pos={pos}) logits cos={cos_l:.6f}"
            actual_top1 = int(step_logits.argmax(dim=-1).item())
            ref_top1 = int(ref_step_logits.argmax(dim=-1).item())
            assert actual_top1 == ref_top1, f"decode step {step} (pos={pos}) top-1 mismatch: {actual_top1} vs {ref_top1}"
            next_token = ref_top1

        # Verify inactive rows (pos=-1) produce finite outputs and zero cache/state mutation.
        meta_inactive.token_ids.zero_()
        meta_inactive.sample_indices.copy_(torch.tensor([0, 1], dtype=torch.int64, device=device))
        meta_inactive.indexed.positions.fill_(-1)
        meta_inactive.indexed.mrope_positions.fill_(-1)
        meta_inactive.indexed.token_slots.fill_(-1)
        meta_inactive.indexed.swa_token_slots.fill_(-1)
        meta_inactive.indexed.requests.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
        meta_inactive.indexed.state_slots.fill_(-1)
        meta_inactive.indexed.block_table.fill_(-1)
        meta_inactive.indexed.swa_block_table.fill_(-1)
        meta_inactive.indexed.query_start_loc.zero_()
        meta_inactive.indexed.num_tokens.zero_()
        meta_inactive.indexed.num_seqs.zero_()

        snapshot = {name: tensor.clone() for name, tensor in state.named_tensors()}
        inact_hidden, inact_logits, _, _ = inactive_stack(meta_inactive)
        assert inact_hidden is not None and inact_logits is not None
        assert torch.isfinite(inact_hidden).all() and torch.isfinite(inact_logits).all()
        for name, tensor in state.named_tensors():
            assert torch.equal(tensor, snapshot[name]), f"inactive decode mutated {name}"

        # Mixed active row 0 + inactive row 1: row 0 matches single-row decode, unused pages/slots untouched.
        pos = seq_len + decode_steps
        tok_tensor = torch.tensor([next_token], dtype=torch.int64, device=device)
        meta_inactive.token_ids[0] = next_token
        meta_inactive.indexed.positions[0] = pos
        meta_inactive.indexed.mrope_positions[:, 0] = pos
        meta_inactive.indexed.state_slots[0] = 1
        meta_inactive.indexed.block_table[0].copy_(block_table)
        meta_inactive.indexed.query_start_loc.copy_(torch.tensor([0, 1, 1], dtype=torch.int32, device=device))
        meta_inactive.indexed.num_tokens.fill_(1)
        meta_inactive.indexed.num_seqs.fill_(1)
        meta_inactive.indexed.token_slots.copy_(
            compute_token_slots(meta_inactive.indexed.positions, meta_inactive.indexed.block_table, meta_inactive.indexed.requests)
        )
        if paged_swa:
            meta_inactive.indexed.swa_token_slots.copy_(meta_inactive.indexed.token_slots)
            meta_inactive.indexed.swa_block_table.copy_(meta_inactive.indexed.block_table)
        else:
            meta_inactive.indexed.swa_token_slots.copy_(
                compute_swa_token_slots(meta_inactive.indexed.positions, meta_inactive.indexed.requests, meta_inactive.indexed.state_slots)
            )
            meta_inactive.indexed.swa_block_table.copy_(
                compute_swa_block_table(meta_inactive.indexed.state_slots, swa_blocks_per_slot=1)
            )

        mixed_hidden, mixed_logits, _, _ = inactive_stack(meta_inactive)
        ref_mix_h, ref_mix_l = ref.forward(tok_tensor)
        assert mixed_hidden is not None and mixed_logits is not None
        assert torch.isfinite(mixed_hidden).all() and torch.isfinite(mixed_logits).all()
        assert _cosine_similarity(mixed_hidden[:1], ref_mix_h) >= 0.998
        assert int(mixed_logits[0].argmax().item()) == int(ref_mix_l[0].argmax().item())
        if not paged_swa:
            for layer_idx in range(config.text_config.loop_start_layer, config.text_config.loop_end_layer):
                loop_cache = state.layers[layer_idx].loop.cache
                # Null slot 0 and unused slots 2..3 remain bit-identical to pre-step snapshot.
                assert torch.equal(loop_cache[:1], snapshot[f"layer{layer_idx}.loop1_latent_cache"][:1])
                assert torch.equal(loop_cache[2:], snapshot[f"layer{layer_idx}.loop1_latent_cache"][2:])


@pytest.mark.parametrize("paged_swa", [False, True], ids=["ring_swa", "paged_swa"])
@torch.no_grad()
def test_looped_stack_multichunk_prefill_continuity(paged_swa: bool):
    """Multi-chunk prefill (100 + 92 tokens across SWA=128) matches single-chunk prefill and decode."""
    device = torch.device("cuda:0")
    config = _make_glm54_config()
    weights, spec = _get_cached_bundle(config=config, device=device, base_seed=5401)
    ref = _ReferenceGlmLoopTextModel(spec, snap_experts_to_nvfp4=True)

    chunk_a, chunk_b = 100, 92
    total_len = chunk_a + chunk_b
    blocks = 8
    swa_blocks = blocks if paged_swa else 1
    block_table = _permuted_block_table(blocks, seed=88, device=device)

    prompt = _random_tokens(total_len, seed=5403, device=device)

    state_single = DecoderState.allocate(config, pages=blocks, device=device, slots=3, paged_swa=paged_swa)
    state_chunked = DecoderState.allocate(config, pages=blocks, device=device, slots=3, paged_swa=paged_swa)
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-synthetic-multichunk",
        workload_schema=f"glm54-multichunk-paged{int(paged_swa)}",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        meta_full = DecoderMetadata.allocate(total_len, 1, blocks, device, samples=1, swa_blocks=swa_blocks)
        meta_a = DecoderMetadata.allocate(chunk_a, 1, blocks, device, samples=1, swa_blocks=swa_blocks)
        meta_b = DecoderMetadata.allocate(chunk_b, 1, blocks, device, samples=1, swa_blocks=swa_blocks)
        meta_dec_s = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=swa_blocks)
        meta_dec_c = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=swa_blocks)

        full_op = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(total_len, blocks, "prefill", device, shard=weights.shard, sample_rows=1),
            state_single, meta_full, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="full", workspace=arena,
        )
        chunk_a_op = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(chunk_a, blocks, "prefill", device, shard=weights.shard, sample_rows=1),
            state_chunked, meta_a, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="chunk_a", workspace=arena,
        )
        chunk_b_op = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(chunk_b, blocks, "prefill", device, shard=weights.shard, sample_rows=1),
            state_chunked, meta_b, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="chunk_b", workspace=arena,
        )
        dec_s_op = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(1, blocks, "decode", device, shard=weights.shard, sample_rows=1),
            state_single, meta_dec_s, mode="decode",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="dec_s", workspace=arena,
        )
        dec_c_op = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(1, blocks, "decode", device, shard=weights.shard, sample_rows=1),
            state_chunked, meta_dec_c, mode="decode",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="dec_c", workspace=arena,
        )
        for op in (full_op, chunk_a_op, chunk_b_op, dec_s_op, dec_c_op):
            op.functional(session=session)
        session.tune()
        arena.release_preparation()
        session.freeze()

        state_single.clear_for_preparation()
        state_chunked.clear_for_preparation()

        _populate_single_seq_metadata(meta_full, prompt, start_pos=0, block_table=block_table, state_slot=1, paged_swa=paged_swa)
        h_single, l_single, _, _ = full_op(meta_full)

        _populate_single_seq_metadata(meta_a, prompt[:chunk_a], start_pos=0, block_table=block_table, state_slot=1, paged_swa=paged_swa)
        chunk_a_op(meta_a)
        _populate_single_seq_metadata(meta_b, prompt[chunk_a:], start_pos=chunk_a, block_table=block_table, state_slot=1, paged_swa=paged_swa)
        h_chunked, l_chunked, _, _ = chunk_b_op(meta_b)

        ref_h_all, ref_l_all = ref.forward(prompt)
        assert h_single is not None and l_single is not None and h_chunked is not None and l_chunked is not None
        assert _cosine_similarity(h_chunked, h_single) >= 0.999
        assert _cosine_similarity(l_chunked, l_single) >= 0.999
        assert _cosine_similarity(h_chunked, ref_h_all[-1:]) >= 0.998
        assert int(l_chunked.argmax().item()) == int(l_single.argmax().item()) == int(ref_l_all[-1:].argmax().item())

        next_token = int(l_single.argmax().item())
        for step in range(3):
            pos = total_len + step
            tok = torch.tensor([next_token], dtype=torch.int64, device=device)
            _populate_single_seq_metadata(meta_dec_s, tok, start_pos=pos, block_table=block_table, state_slot=1, paged_swa=paged_swa)
            _populate_single_seq_metadata(meta_dec_c, tok, start_pos=pos, block_table=block_table, state_slot=1, paged_swa=paged_swa)
            hs, ls, _, _ = dec_s_op(meta_dec_s)
            hc, lc, _, _ = dec_c_op(meta_dec_c)
            ref_h, ref_l = ref.forward(tok)
            assert hs is not None and ls is not None and hc is not None and lc is not None
            assert _cosine_similarity(hc, hs) >= 0.999
            assert _cosine_similarity(lc, ls) >= 0.999
            assert _cosine_similarity(hc, ref_h) >= 0.998
            assert int(lc.argmax().item()) == int(ls.argmax().item()) == int(ref_l.argmax().item())
            next_token = int(ls.argmax().item())


# ---------------------------------------------------------------------------
# 4,096-token ring-SWA chunked prefill staging and wrap-around pos=4096 decode.
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_looped_stack_4096_token_ring_swa_prefill_and_decode():
    """4,096-token ring-SWA chunked prefill and pos=4096/4097 wrap-around decode match paged-SWA."""
    device = torch.device("cuda:0")
    config = _make_glm54_config(
        num_layers=4,
        prelude=1,
        loop_layers=2,
        coda=1,
        first_k_dense_replace=1,
        indexer_types=_MINI_4L_INDEXERS,
        loop_swa_window=LOOP_SWA_WINDOW,
        num_nextn_predict_layers=0,
    )
    weights, _ = _get_cached_bundle(config=config, device=device, base_seed=5410)

    prefill_len = 4096
    blocks = 72
    block_table = _permuted_block_table(blocks, seed=4096, device=device)
    prompt = _random_tokens(prefill_len, seed=4096, device=device)

    state_ring = DecoderState.allocate(config, pages=blocks, device=device, slots=3, paged_swa=False)
    state_paged = DecoderState.allocate(config, pages=blocks, device=device, slots=3, paged_swa=True)
    arena = ScratchArena(device)

    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-synthetic-4096",
        workload_schema="glm54-4096-ring-vs-paged",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        meta_ring_p = DecoderMetadata.allocate(prefill_len, 1, blocks, device, samples=1, swa_blocks=1)
        meta_ring_d = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=1)
        meta_paged_p = DecoderMetadata.allocate(prefill_len, 1, blocks, device, samples=1, swa_blocks=blocks)
        meta_paged_d = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=blocks)

        ring_prefill = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(prefill_len, blocks, "prefill", device, shard=weights.shard, sample_rows=1),
            state_ring, meta_ring_p, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="ring_p4096", workspace=arena,
        )
        ring_decode = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(1, blocks, "decode", device, shard=weights.shard, sample_rows=1),
            state_ring, meta_ring_d, mode="decode",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="ring_d1", workspace=arena,
        )
        paged_prefill = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(prefill_len, blocks, "prefill", device, shard=weights.shard, sample_rows=1),
            state_paged, meta_paged_p, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="paged_p4096", workspace=arena,
        )
        paged_decode = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(1, blocks, "decode", device, shard=weights.shard, sample_rows=1),
            state_paged, meta_paged_d, mode="decode",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="paged_d1", workspace=arena,
        )
        assert ring_prefill._use_ring_swa_staging is True
        assert ring_prefill._chunk_swa_blocks == (128 + prefill_len + LOOP_SWA_WINDOW - 1) // LOOP_SWA_WINDOW
        assert paged_prefill._use_ring_swa_staging is False

        for op in (ring_prefill, ring_decode, paged_prefill, paged_decode):
            op.functional(session=session)
        session.tune()
        arena.release_preparation()
        session.freeze()

        state_ring.clear_for_preparation()
        state_paged.clear_for_preparation()

        _populate_single_seq_metadata(meta_ring_p, prompt, start_pos=0, block_table=block_table, state_slot=1, paged_swa=False)
        _populate_single_seq_metadata(meta_paged_p, prompt, start_pos=0, block_table=block_table, state_slot=1, paged_swa=True)

        h_ring, l_ring, _, _ = ring_prefill(meta_ring_p)
        h_paged, l_paged, _, _ = paged_prefill(meta_paged_p)
        assert h_ring is not None and l_ring is not None and h_paged is not None and l_paged is not None
        assert torch.isfinite(h_ring).all() and torch.isfinite(l_ring).all()
        assert _cosine_similarity(h_ring, h_paged) >= 0.9995
        assert _cosine_similarity(l_ring, l_paged) >= 0.9995
        assert int(l_ring.argmax().item()) == int(l_paged.argmax().item())

        # Untouched ring slots (reserved null slot 0 and idle slot 2) must stay zero.
        for loop_idx in range(config.text_config.loop_start_layer, config.text_config.loop_end_layer):
            ring_cache = state_ring.layers[loop_idx].loop.cache
            assert not ring_cache[:1].count_nonzero(), f"layer {loop_idx} null SWA ring slot mutated"
            assert not ring_cache[2:].count_nonzero(), f"layer {loop_idx} idle SWA ring slot mutated"

        # Decode across pos=4096 (4096 % 128 == 0 ring wrap) and pos=4097.
        next_token = int(l_paged.argmax().item())
        for step in range(2):
            pos = prefill_len + step
            tok = torch.tensor([next_token], dtype=torch.int64, device=device)
            _populate_single_seq_metadata(meta_ring_d, tok, start_pos=pos, block_table=block_table, state_slot=1, paged_swa=False)
            _populate_single_seq_metadata(meta_paged_d, tok, start_pos=pos, block_table=block_table, state_slot=1, paged_swa=True)
            hr, lr, _, _ = ring_decode(meta_ring_d)
            hp, lp, _, _ = paged_decode(meta_paged_d)
            assert hr is not None and lr is not None and hp is not None and lp is not None
            assert torch.isfinite(hr).all() and torch.isfinite(lr).all()
            assert _cosine_similarity(hr, hp) >= 0.9995
            assert _cosine_similarity(lr, lp) >= 0.9995
            assert int(lr.argmax().item()) == int(lp.argmax().item())
            next_token = int(lp.argmax().item())

        # Confirm the committed 128-token ring at state_slot=1 matches paged-SWA records for pos 3970..4097.
        # Independent W4A16 MoE atomicAdd passes can shift quantized cache entries by 1 FP8/BF16 ULP,
        # so verify dequantized latent and RoPE vectors rather than raw quantized bytes.
        positions = list(range(prefill_len + 2 - LOOP_SWA_WINDOW, prefill_len + 2))
        ring_slots = torch.tensor(
            [1 * 128 + (p % LOOP_SWA_WINDOW) for p in positions],
            dtype=torch.int64,
            device=device,
        )
        paged_slots = torch.tensor(
            [int(block_table[p // PAGE_RECORDS].item()) * PAGE_RECORDS + (p % PAGE_RECORDS) for p in positions],
            dtype=torch.int64,
            device=device,
        )
        for loop_idx in range(config.text_config.loop_start_layer, config.text_config.loop_end_layer):
            ring_flat = state_ring.layers[loop_idx].loop.cache.view(-1, LATENT_RECORD_BYTES)
            paged_flat = state_paged.layers[loop_idx].loop.cache.view(-1, LATENT_RECORD_BYTES)
            ring_records = ring_flat[ring_slots]
            paged_records = paged_flat[paged_slots]
            assert (ring_records.count_nonzero(dim=-1) > 0).all(), (
                f"layer {loop_idx} cycle-1 SWA ring contains empty slots across pos 3970..4097"
            )
            ring_deq = _dequantize_glm_nsa_records(ring_records)
            paged_deq = _dequantize_glm_nsa_records(paged_records)
            per_pos_cos = F.cosine_similarity(ring_deq, paged_deq, dim=-1)
            mean_cos = float(per_pos_cos.mean().item())
            min_cos = float(per_pos_cos.min().item())
            assert mean_cos >= 0.999, (
                f"layer {loop_idx} cycle-1 SWA dequantized parity mean_cos={mean_cos:.6f} across pos 3970..4097"
            )
            assert min_cos >= 0.99, (
                f"layer {loop_idx} cycle-1 SWA dequantized parity min_cos={min_cos:.6f} across pos 3970..4097"
            )


# ---------------------------------------------------------------------------
# Weight-diet execution (CSF NVFP4 W4A16, online MXFP8, HostRowGather, NVFP4 MTP) with torch.compile(fullgraph=True).
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_weight_diet_csf_mxfp8_host_embed_and_mtp_fullgraph_parity():
    """Full GLM-5.4 weight diet compiles with fullgraph=True and matches unquantized BF16 reference."""
    device = torch.device("cuda:0")
    config = _make_glm54_config()
    weights, spec = _get_cached_bundle(
        config=config,
        device=device,
        base_seed=5420,
        online_mxfp8=True,
        host_embedding=True,
        include_mtp=True,
        quantize_draft=True,
    )

    # Confirm CSF Nvfp4CompactBlockPlane scales on every target MoE layer and MTP layer.
    for idx in range(config.text_config.first_k_dense_replace, config.text_config.num_hidden_layers):
        moe_w = weights.layers[idx].mlp
        assert isinstance(moe_w, MoEWeights)
        csf_decoder = moe_w.experts._impl.nvfp4_csf
        assert csf_decoder is not None
        assert isinstance(csf_decoder.first, Nvfp4CompactBlockPlane)
        assert isinstance(csf_decoder.second, Nvfp4CompactBlockPlane)
    assert weights.mtp is not None
    assert weights.mtp.draft_head is not None
    mtp_csf = weights.mtp.mlp.experts._impl.nvfp4_csf
    assert mtp_csf is not None
    assert isinstance(mtp_csf.first, Nvfp4CompactBlockPlane)
    assert isinstance(mtp_csf.second, Nvfp4CompactBlockPlane)
    assert weights.host_embedding is True and isinstance(weights.host_embedding_owner, MappedHostAllocation)

    # Unquantized continuous BF16 references (no NVFP4 snapping, no MXFP8 conversion).
    ref_target = _ReferenceGlmLoopTextModel(spec, snap_experts_to_nvfp4=False)
    ref_mtp = _ReferenceGlmLoopMTP(spec, snap_experts_to_nvfp4=False)

    seq_len = 160
    blocks = 8
    block_table = _permuted_block_table(blocks, seed=5421, device=device)
    draft_table = _permuted_block_table(blocks, seed=5422, device=device)
    prompt = _random_tokens(seq_len, seed=5423, device=device)

    state = DecoderState.allocate(config, pages=blocks, device=device, slots=3, paged_swa=False)
    draft_state = MLAState.allocate(blocks, device, full_indexer=True)
    arena = ScratchArena(device)

    with PreparationSession(device=device, autotune=False) as session:
        meta_prefill = DecoderMetadata.allocate(seq_len, 1, blocks, device, samples=1, swa_blocks=1)
        meta_decode = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=1)
        feedback_buf = torch.empty((seq_len, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

        prefill_stack = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(seq_len, blocks, "prefill", device, shard=weights.shard, sample_rows=1),
            state, meta_prefill, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="diet_prefill", workspace=arena, feedback=feedback_buf,
        )
        decode_stack = PreparedGlm54Stack(
            weights,
            DecoderScratch.allocate(1, blocks, "decode", device, shard=weights.shard, sample_rows=1),
            state, meta_decode, mode="decode",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="diet_decode", workspace=arena,
        )

        absorb_meta = DraftMetadata(seq_len, 1, blocks, device)
        draft_meta = DraftMetadata(1, 1, blocks, device)
        mtp_absorb = PreparedGlm54MTP(
            weights, draft_state, absorb_meta, mode="prefill",
            session=session, name="diet_mtp_absorb", workspace=arena, cache_only=True,
        )
        mtp_draft = PreparedGlm54MTP(
            weights, draft_state, draft_meta, mode="decode",
            session=session, name="diet_mtp_draft", workspace=arena,
            runtime=None, vocabulary_runtime=None, coordinator=None,
        )

        assert prefill_stack.host_embedding is not None and prefill_stack.embedding is None
        assert decode_stack.host_embedding is not None and decode_stack.embedding is None
        assert mtp_absorb.host_embedding is not None and mtp_absorb.embedding is None
        assert mtp_draft.host_embedding is not None and mtp_draft.embedding is None

        prefill_stack.functional(session=session)
        decode_stack.functional(session=session)
        mtp_absorb.functional(session=session)
        mtp_draft.functional(session=session)
        arena.finalize()
        arena.freeze()
        arena.release_preparation()
        session.freeze()

        compiled_prefill = torch.compile(lambda: prefill_stack(meta_prefill), fullgraph=True)
        compiled_decode = torch.compile(lambda: decode_stack(meta_decode), fullgraph=True)
        compiled_mtp_absorb = torch.compile(lambda: mtp_absorb.absorb(absorb_meta), fullgraph=True)
        compiled_mtp_step0 = torch.compile(lambda: mtp_draft(draft_meta, return_topk=True), fullgraph=True)
        compiled_mtp_step1 = torch.compile(
            lambda topk_idx, topk_len: mtp_draft(draft_meta, reuse_topk=(topk_idx, topk_len)),
            fullgraph=True,
        )

        state.clear_for_preparation()
        draft_state.cache.zero_()
        assert draft_state.index is not None
        draft_state.index.cache.zero_()

        _populate_single_seq_metadata(meta_prefill, prompt, start_pos=0, block_table=block_table, state_slot=1, paged_swa=False)
        h_prefill, l_prefill, full_hidden, _ = compiled_prefill()
        ref_h_all, ref_l_all = ref_target.forward(prompt)
        assert h_prefill is not None and l_prefill is not None and full_hidden is not None
        assert torch.isfinite(h_prefill).all() and torch.isfinite(l_prefill).all() and torch.isfinite(full_hidden).all()
        assert _cosine_similarity(h_prefill, ref_h_all[-1:]) >= 0.98
        assert _cosine_similarity(l_prefill, ref_l_all[-1:]) >= 0.98
        assert int(l_prefill.argmax().item()) == int(ref_l_all[-1:].argmax().item())

        # Two decode steps through compiled weight-diet stack.
        next_tok = int(ref_l_all[-1:].argmax().item())
        last_target_hidden = h_prefill
        for step in range(2):
            pos = seq_len + step
            tok = torch.tensor([next_tok], dtype=torch.int64, device=device)
            _populate_single_seq_metadata(meta_decode, tok, start_pos=pos, block_table=block_table, state_slot=1, paged_swa=False)
            hd, ld, _, _ = compiled_decode()
            ref_hd, ref_ld = ref_target.forward(tok)
            assert hd is not None and ld is not None
            assert torch.isfinite(hd).all() and torch.isfinite(ld).all()
            assert _cosine_similarity(hd, ref_hd) >= 0.985
            assert _cosine_similarity(ld, ref_ld) >= 0.985
            assert int(ld.argmax().item()) == int(ref_ld.argmax().item())
            next_tok = int(ref_ld.argmax().item())
            last_target_hidden = hd

        # Absorb prompt prefix [1..seq_len-1] paired with feedback[0..seq_len-2] into the MTP layer.
        absorb_tokens = torch.zeros((1, seq_len), dtype=torch.int64, device=device)
        absorb_tokens[0, : seq_len - 1].copy_(prompt[1:])
        absorb_hidden = torch.zeros((1, seq_len, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        absorb_hidden[0, : seq_len - 1].copy_(full_hidden[:-1])
        state_rows = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int64, device=device)
        absorb_meta.set(
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.tensor([seq_len - 1], dtype=torch.int64, device=device),
            torch.tensor([0], dtype=torch.int64, device=device),
            absorb_tokens,
            absorb_hidden,
            draft_table.unsqueeze(0),
            capacity=seq_len,
            state_rows=state_rows,
        )
        compiled_mtp_absorb()
        ref_mtp.absorb(prompt[1:], ref_h_all[:-1], torch.arange(0, seq_len - 1, dtype=torch.int64, device=device))

        # Two sequential MTP draft steps using IndexShare top-k reuse.
        step0_tok = int(ref_l_all[-1:].argmax().item())
        draft_meta.set(
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.tensor([1], dtype=torch.int64, device=device),
            torch.tensor([seq_len - 1], dtype=torch.int64, device=device),
            torch.tensor([[step0_tok]], dtype=torch.int64, device=device),
            ref_h_all[-1:].unsqueeze(0),
            draft_table.unsqueeze(0),
            capacity=1,
            state_rows=state_rows,
        )
        mtp_h0, mtp_l0, (topk_idx0, topk_len0) = compiled_mtp_step0()
        ref_mtp_h0, ref_mtp_l0, ref_topk0 = ref_mtp.step(
            torch.tensor([step0_tok], dtype=torch.int64, device=device),
            ref_h_all[-1:],
            torch.tensor([seq_len - 1], dtype=torch.int64, device=device),
        )
        assert torch.isfinite(mtp_h0).all() and torch.isfinite(mtp_l0).all()
        assert _cosine_similarity(mtp_h0, ref_mtp_h0) >= 0.99
        assert _cosine_similarity(mtp_l0, ref_mtp_l0) >= 0.985

        step1_tok = int(ref_mtp_l0.argmax().item())
        draft_meta.set(
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.tensor([1], dtype=torch.int64, device=device),
            torch.tensor([seq_len], dtype=torch.int64, device=device),
            torch.tensor([[step1_tok]], dtype=torch.int64, device=device),
            mtp_h0.unsqueeze(0),
            draft_table.unsqueeze(0),
            capacity=1,
            state_rows=state_rows,
        )
        # Append newly drafted physical slot to iteration-0 top-k indices.
        new_slot = draft_meta.indexed.token_slots[0].to(torch.int32)
        idx1 = topk_idx0.clone()
        idx1[0, int(topk_len0[0].item())] = new_slot
        len1 = topk_len0 + 1
        mtp_h1, mtp_l1 = compiled_mtp_step1(idx1, len1)
        ref_topk1 = torch.cat((ref_topk0, torch.tensor([[seq_len]], dtype=torch.int64, device=device)), dim=1)
        ref_mtp_h1, ref_mtp_l1, _ = ref_mtp.step(
            torch.tensor([step1_tok], dtype=torch.int64, device=device),
            ref_mtp_h0,
            torch.tensor([seq_len], dtype=torch.int64, device=device),
            reuse_topk=ref_topk1,
        )
        assert torch.isfinite(mtp_h1).all() and torch.isfinite(mtp_l1).all()
        assert _cosine_similarity(mtp_h1, ref_mtp_h1) >= 0.98
        assert _cosine_similarity(mtp_l1, ref_mtp_l1) >= 0.975
        assert last_target_hidden.shape == (1, HIDDEN_SIZE)


# ---------------------------------------------------------------------------
# CUDA graph capture, disposable scratch poisoning, zero allocation, and speculative decode (B=2, W=4).
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_graph_capture_scratch_poisoning_zero_alloc_and_speculative_b2_w4():
    """Captured prefill, decode, and speculative (B=2, W=4) graphs survive scratch poisoning with 0 allocator delta."""
    device = torch.device("cuda:0")
    config = _make_glm54_config()
    weights, _ = _get_cached_bundle(
        config=config,
        device=device,
        base_seed=5420,
        online_mxfp8=True,
        host_embedding=True,
        include_mtp=True,
        quantize_draft=True,
    )

    prefill_cap = 160
    spec_batch, spec_width = 2, 4
    blocks = 8
    pages = 16
    slots = 6
    pool = ContinuationPool.allocate(config, slots=slots, pages=pages, device=device, mtp=True, paged_swa=False)
    requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=4, consumed_tokens=pool.consumed_tokens[1:5, 0])
    inputs = BatchInputs.allocate(prefill_cap, blocks, device, capacity=4)
    inputs.request_state_rows[:, 0].copy_(torch.arange(1, 5, dtype=torch.int64, device=device))
    records = torch.zeros((2, 4, 32), dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    completion = completion_outputs(records)

    arena = ScratchArena(device)
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-synthetic-graphs",
        workload_schema="glm54-graphs-spec-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        try:
            session.register_scratch(arena)
            prefill_scratch = DecoderScratch.allocate(prefill_cap, blocks, "prefill", device, shard=weights.shard, sample_rows=1)
            decode_scratch = DecoderScratch.allocate(spec_batch * spec_width, blocks, "decode", device, shard=weights.shard, sample_rows=spec_batch * spec_width)

            spec_prep = SpeculativePreparation(
                weights, pool, requests, inputs, decode_scratch, prefill_scratch,
                session=session, workspace=arena, completion=completion,
                frame=frame, sequence=sequence,
                runtime=None, vocabulary_runtime=None, coordinator=None,
                prefill_tokens=prefill_cap, decode_tokens=spec_batch * spec_width,
            )

            meta_prefill = DecoderMetadata.allocate(prefill_cap, 1, blocks, device, samples=1, swa_blocks=1)
            prefill_feedback = torch.empty((prefill_cap, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            prefill_decoder = PreparedGlm54Stack(
                weights, prefill_scratch, pool.decoder, meta_prefill, mode="prefill",
                runtime=None, vocabulary_runtime=None, coordinator=None,
                session=session, name="prefill160", workspace=arena, feedback=prefill_feedback,
                memory_capacity=pool.memory_capacity,
            )
            prefill_batch = PreparedBatch(inputs, requests, meta_prefill, mode="prefill", shard=weights.shard, pool=pool)
            prefill_gen = PreparedGeneration(
                prefill_decoder, prefill_batch, completion, frame, sequence,
                pool=pool, runtime=None, coordinator=None, session=session, name="prefill160.gen",
            )
            prefill_op = PreparedPrefill(spec_prep, prefill_gen, "prefill160")

            meta_decode = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=1)
            decode_decoder = PreparedGlm54Stack(
                weights, decode_scratch.rows(1, "decode", sample_rows=1), pool.decoder, meta_decode, mode="decode",
                runtime=None, vocabulary_runtime=None, coordinator=None,
                session=session, name="decode1", workspace=arena,
                memory_capacity=pool.memory_capacity,
            )
            decode_batch = PreparedBatch(inputs, requests, meta_decode, mode="decode", shard=weights.shard, pool=pool)
            decode_op = PreparedGeneration(
                decode_decoder, decode_batch, completion, frame, sequence,
                pool=pool, runtime=None, coordinator=None, session=session, name="decode1.gen",
            )

            spec_op = PreparedSpeculativeDecode(spec_prep, batch=spec_batch, width=spec_width, name="spec2x4")
            spec_op.prepare()
            spec_prep.release_examples()

            session.tune()
            arena.release_preparation()

            readback_prefill_h = torch.empty((1, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            readback_prefill_l = torch.empty((1, VOCABULARY), dtype=torch.bfloat16, device=device)
            readback_decode_h = torch.empty((1, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            readback_decode_l = torch.empty((1, VOCABULARY), dtype=torch.bfloat16, device=device)

            def _prefill_fn():
                out = prefill_op.forward()
                readback_prefill_h.copy_(out.hidden)
                readback_prefill_l.copy_(out.logits)

            def _decode_fn():
                out = decode_op.forward()
                readback_decode_h.copy_(out.hidden)
                readback_decode_l.copy_(out.logits)

            def _spec_fn():
                spec_op.forward()

            compiled = {
                "prefill": compile_forward(_prefill_fn),
                "decode": compile_forward(_decode_fn),
                "spec": compile_forward(_spec_fn),
            }
            stream = torch.cuda.Stream(device=device)
            graph_pool = torch.cuda.graph_pool_handle()
            for name, fn in compiled.items():
                fn()
                torch.cuda.synchronize(device)
                stream.wait_stream(torch.cuda.current_stream(device))
                g = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(g, pool=graph_pool, stream=stream):
                    fn()
                torch.cuda.synchronize(device)
                graphs[name] = g
            session.freeze()

            # Helper to replay a captured graph after poisoning disposable scratch and assert 0 allocator delta.
            def _replay_poisoned(name: str, sentinel: int) -> None:
                filled_bytes = _poison_disposable_scratch(
                    arena, weights, sentinel, graph_pool=graph_pool, device=device
                )
                assert filled_bytes > 0, "expected non-empty disposable scratch and graph pool ranges"
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                graphs[name].replay()
                torch.cuda.synchronize(device)
                after = torch.cuda.memory_stats(device)
                _assert_zero_allocator_delta(before, after, label=f"{name}(0x{sentinel:02x})")

            # Distinct page tables for request 0 (pages 0..7) and request 1 (pages 8..15).
            page_tables = torch.tensor(
                [
                    [3, 1, 7, 2, 0, 5, 4, 6],
                    [11, 9, 15, 10, 8, 13, 12, 14],
                    [-1] * blocks,
                    [-1] * blocks,
                ],
                dtype=torch.int32,
                device=device,
            )
            draft_tables = torch.tensor(
                [
                    [4, 2, 6, 0, 3, 1, 5, 7],
                    [12, 10, 14, 8, 11, 9, 13, 15],
                    [-1] * blocks,
                    [-1] * blocks,
                ],
                dtype=torch.int32,
                device=device,
            )
            prompt0 = torch.randint(
                10, VOCABULARY - 10, (134,),
                generator=torch.Generator(device="cpu").manual_seed(6001),
                dtype=torch.int64,
            ).tolist()
            prompt1 = torch.randint(
                10, VOCABULARY - 10, (70,),
                generator=torch.Generator(device="cpu").manual_seed(6002),
                dtype=torch.int64,
            ).tolist()

            def _reset_live_state() -> None:
                pool.clear_for_preparation()
                requests.generation.zero_()
                requests.status.zero_()
                requests.error_code.zero_()
                requests.consumed_tokens.zero_()
                requests.generated_tokens.zero_()
                requests.pending_token.fill_(-1)
                requests.histogram.zero_()
                requests.rng_counter.zero_()
                spec_prep.draft_generation.zero_()
                spec_prep.draft_offset.zero_()
                spec_prep.rng.generation.zero_()
                spec_prep.rng.target_offset.zero_()
                records.zero_()
                frame.zero_()
                sequence.fill_(1)
                inputs.page_tables.copy_(page_tables)
                spec_prep.draft_tables.copy_(draft_tables)
                inputs.sample_enabled.zero_()

            # Part A: Alternating prefill / decode replays under 0x5A (twice for atomicAdd repeatability)
            # and 0xFF (universal NaN sentinel) must stay finite and match within the MoE atomicAdd envelope.
            def _run_alternating_sequence(sentinel: int) -> dict[str, torch.Tensor]:
                _reset_live_state()
                requests.admit(0, RequestAdmission(generation=1, seed=11, temperature=1.0, top_k=1, max_new_tokens=32), prompt0)
                requests.admit(1, RequestAdmission(generation=1, seed=22, temperature=1.0, top_k=1, max_new_tokens=32), prompt1)

                # Prefill request 0 (134 tokens > SWA=128).
                inputs.row_slot_ids.fill_(-1)
                inputs.row_slot_ids[0] = 0
                inputs.row_generations[0] = 1
                inputs.live_rows.fill_(1)
                inputs.sample_enabled[0] = 1
                inputs.query_lengths.zero_()
                inputs.query_lengths[0] = len(prompt0)
                inputs.token_ids.zero_()
                inputs.token_ids[: len(prompt0)].copy_(torch.tensor(prompt0, dtype=torch.int64, device=device))
                _replay_poisoned("prefill", sentinel)
                assert requests.consumed_tokens[0].item() == len(prompt0)
                prefill0_h = readback_prefill_h.clone()
                prefill0_l = readback_prefill_l.clone()
                assert torch.isfinite(prefill0_h).all() and torch.isfinite(prefill0_l).all()

                # Interleave decode on request 0.
                sequence.add_(1)
                _replay_poisoned("decode", sentinel)
                assert requests.consumed_tokens[0].item() == len(prompt0) + 1
                decode0_h = readback_decode_h.clone()
                decode0_l = readback_decode_l.clone()
                assert torch.isfinite(decode0_h).all() and torch.isfinite(decode0_l).all()

                # Prefill request 1 (70 tokens).
                sequence.add_(1)
                inputs.row_slot_ids[0] = 1
                inputs.row_generations[0] = 1
                inputs.query_lengths[0] = len(prompt1)
                inputs.token_ids.zero_()
                inputs.token_ids[: len(prompt1)].copy_(torch.tensor(prompt1, dtype=torch.int64, device=device))
                _replay_poisoned("prefill", sentinel)
                assert requests.consumed_tokens[1].item() == len(prompt1)

                # Decode request 0 again after intervening request-1 prefill.
                sequence.add_(1)
                inputs.row_slot_ids[0] = 0
                inputs.row_generations[0] = 1
                _replay_poisoned("decode", sentinel)
                assert requests.consumed_tokens[0].item() == len(prompt0) + 2
                decode0_step2_h = readback_decode_h.clone()
                decode0_step2_l = readback_decode_l.clone()
                assert torch.isfinite(decode0_step2_h).all() and torch.isfinite(decode0_step2_l).all()

                return {
                    "prefill0_h": prefill0_h,
                    "prefill0_l": prefill0_l,
                    "decode0_h": decode0_h,
                    "decode0_l": decode0_l,
                    "decode0_step2_h": decode0_step2_h,
                    "decode0_step2_l": decode0_step2_l,
                    "pending": requests.pending_token[:2].clone(),
                }

            run_5a_a = _run_alternating_sequence(0x5A)
            run_5a_b = _run_alternating_sequence(0x5A)
            run_ff = _run_alternating_sequence(0xFF)
            assert torch.equal(run_5a_a["pending"], run_5a_b["pending"])
            assert torch.equal(run_5a_a["pending"], run_ff["pending"])
            for key in ("prefill0_h", "prefill0_l", "decode0_h", "decode0_l", "decode0_step2_h", "decode0_step2_l"):
                repeat_diff = (run_5a_a[key].float() - run_5a_b[key].float()).abs().max().item()
                sentinel_diff = (run_5a_a[key].float() - run_ff[key].float()).abs().max().item()
                cos_val = _cosine_similarity(run_5a_a[key], run_ff[key])
                assert cos_val >= 0.9998, f"{key}: 0x5A vs 0xFF cos={cos_val:.6f}"
                assert sentinel_diff <= max(0.06, 4.0 * repeat_diff), (
                    f"{key}: sentinel diff {sentinel_diff:.5f} exceeded repeatability envelope {repeat_diff:.5f}"
                )
                if key.endswith("_l"):
                    assert int(run_5a_a[key].argmax().item()) == int(run_ff[key].argmax().item())

            # Part B: Speculative decode (B=2, W=4) with mixed limits [4, 2] and deferred ring-SWA commit.
            def _run_speculative_round(sentinel: int) -> dict[str, torch.Tensor]:
                _reset_live_state()
                requests.admit(0, RequestAdmission(generation=1, seed=101, temperature=1.0, top_k=1, max_new_tokens=32), prompt0)
                requests.admit(1, RequestAdmission(generation=1, seed=202, temperature=1.0, top_k=1, max_new_tokens=32), prompt1)

                # Prefill both requests so pool.last_hidden and draft caches are populated.
                for req_slot, prompt_ids in ((0, prompt0), (1, prompt1)):
                    inputs.row_slot_ids.fill_(-1)
                    inputs.row_slot_ids[0] = req_slot
                    inputs.row_generations[0] = 1
                    inputs.live_rows.fill_(1)
                    inputs.sample_enabled[0] = 1
                    inputs.query_lengths.zero_()
                    inputs.query_lengths[0] = len(prompt_ids)
                    inputs.token_ids.zero_()
                    inputs.token_ids[: len(prompt_ids)].copy_(torch.tensor(prompt_ids, dtype=torch.int64, device=device))
                    _replay_poisoned("prefill", sentinel)
                    sequence.add_(1)

                before_consumed = requests.consumed_tokens[:2].clone()
                assert before_consumed.tolist() == [len(prompt0), len(prompt1)]
                before_rings = {
                    idx: pool.decoder.layers[idx].loop.cache.clone()
                    for idx in range(config.text_config.loop_start_layer, config.text_config.loop_end_layer)
                }

                # Configure B=2, W=4 speculative round with mixed per-request limits [4, 2].
                limits = (4, 2)
                inputs.row_slot_ids.fill_(-1)
                inputs.row_slot_ids[0] = 0
                inputs.row_slot_ids[1] = 1
                inputs.row_generations[0] = 1
                inputs.row_generations[1] = 1
                inputs.live_rows.fill_(2)
                inputs.query_lengths.zero_()
                inputs.query_lengths[0] = limits[0]
                inputs.query_lengths[1] = limits[1]
                inputs.sample_enabled[:2].fill_(1)

                _replay_poisoned("spec", sentinel)

                after_consumed = requests.consumed_tokens[:2].clone()
                emitted = (after_consumed - before_consumed).tolist()
                assert 1 <= emitted[0] <= limits[0], f"unexpected emitted count for req 0: {emitted[0]}"
                assert 1 <= emitted[1] <= limits[1], f"unexpected emitted count for req 1: {emitted[1]}"
                # Independent random MTP weights vs 6-layer target stack yield rejected draft candidates.
                assert emitted[0] < limits[0] or emitted[1] < limits[1], (
                    f"expected at least one rejected candidate across limits {limits}, got emitted={emitted}"
                )

                # Verify deferred ring-SWA commit: accepted slots updated, rejected slots & unused slots untouched.
                for idx, before_ring in before_rings.items():
                    after_ring = pool.decoder.layers[idx].loop.cache
                    # Null slot 0 and idle slots 3..5 remain bit-exact untouched.
                    assert torch.equal(after_ring[:1], before_ring[:1]), f"layer {idx} null SWA ring mutated"
                    assert torch.equal(after_ring[3:], before_ring[3:]), f"layer {idx} idle SWA rings mutated"
                    for req_idx in range(2):
                        state_slot = req_idx + 1
                        start_pos = int(before_consumed[req_idx].item())
                        em = int(emitted[req_idx])
                        lim = limits[req_idx]
                        for col in range(em):
                            ring_off = (start_pos + col) % LOOP_SWA_WINDOW
                            assert after_ring[state_slot, ring_off].count_nonzero() > 0, (
                                f"layer {idx} req {req_idx} accepted col {col} did not commit to SWA ring"
                            )
                        for col in range(em, lim):
                            ring_off = (start_pos + col) % LOOP_SWA_WINDOW
                            assert torch.equal(after_ring[state_slot, ring_off], before_ring[state_slot, ring_off]), (
                                f"layer {idx} req {req_idx} rejected candidate col {col} corrupted live SWA ring"
                            )

                assert torch.isfinite(pool.last_hidden[1:3]).all()
                return {
                    "after_consumed": after_consumed,
                    "pending": requests.pending_token[:2].clone(),
                    "last_hidden": pool.last_hidden[1:3].clone(),
                }

            spec_5a_a = _run_speculative_round(0x5A)
            spec_5a_b = _run_speculative_round(0x5A)
            spec_ff = _run_speculative_round(0xFF)
            assert torch.equal(spec_5a_a["after_consumed"], spec_5a_b["after_consumed"])
            assert torch.equal(spec_5a_a["after_consumed"], spec_ff["after_consumed"])
            assert torch.equal(spec_5a_a["pending"], spec_5a_b["pending"])
            assert torch.equal(spec_5a_a["pending"], spec_ff["pending"])
            spec_repeat_diff = (spec_5a_a["last_hidden"].float() - spec_5a_b["last_hidden"].float()).abs().max().item()
            spec_sentinel_diff = (spec_5a_a["last_hidden"].float() - spec_ff["last_hidden"].float()).abs().max().item()
            assert _cosine_similarity(spec_5a_a["last_hidden"], spec_ff["last_hidden"]) >= 0.9998
            assert spec_sentinel_diff <= max(0.06, 4.0 * spec_repeat_diff)
        finally:
            for g in graphs.values():
                g.reset()


# ---------------------------------------------------------------------------
# Continuation maintenance (init, snapshot, two-way branch restore, and fault rejection).
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_maintenance_init_snapshot_two_way_restore_and_fault_rejection():
    """PreparedMaintenance transfers cycle-1 SWA=128 rings and partial pages across dynamic STATE_ROWS growth."""
    device = torch.device("cuda:0")
    config = _make_glm54_config()
    blocks = 4
    pages = 16
    # Allocate 64 total rows in state_pool, capture graphs with initial memory_capacity[0]=8,
    # then grow memory_capacity[0] to 48 to simulate Helios dynamic STATE_ROWS expansion at load time.
    slots = 64
    pool = ContinuationPool.allocate(
        config,
        slots=slots,
        pages=pages,
        device=device,
        mtp=True,
        paged_swa=False,
    )
    pool.memory_capacity[0] = 8
    requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=4)
    inputs = BatchInputs.allocate(1, blocks, device, capacity=4)
    inputs.request_state_rows[:, 0].copy_(torch.tensor([40, 41, 42, 43], dtype=torch.int64, device=device))
    draft_tables = torch.tensor(
        [
            [0, 1, 2, 3],
            [0, 4, 5, 6],
            [0, 7, 8, 9],
            [0, 10, 11, 12],
        ],
        dtype=torch.int32,
        device=device,
    )
    commands = StateCommands.allocate(device, capacity=4)
    admission = AdmissionBuffers.allocate(device, vocab_size=VOCABULARY, capacity=4)
    records = torch.zeros((2, 4, 32), dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)

    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    with PreparationSession(device=device, autotune=False) as session:
        try:
            ops = {
                mode: PreparedMaintenance(
                    mode,
                    requests,
                    pool,
                    commands,
                    inputs,
                    completion_outputs(records),
                    frame,
                    sequence,
                    runtime=None,
                    coordinator=None,
                    session=session,
                    name=f"maint_{mode}",
                    capacity=4,
                    admission_buffers=admission,
                    draft_tables=draft_tables,
                    page_tokens=PAGE_RECORDS,
                )
                for mode in ("init", "restore", "snapshot")
            }
            stream = torch.cuda.Stream(device=device)
            for mode, op in ops.items():
                torch.cuda.synchronize(device)
                stream.wait_stream(torch.cuda.current_stream(device))
                g = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(g, stream=stream):
                    op()
                torch.cuda.synchronize(device)
                graphs[mode] = g
            session.freeze()

            # Simulate Helios dynamically growing STATE_ROWS from 8 to 48 after graph capture.
            pool.memory_capacity[0] = 48

            def _replay(mode: str) -> None:
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                graphs[mode].replay()
                torch.cuda.synchronize(device)
                after = torch.cuda.memory_stats(device)
                _assert_zero_allocator_delta(before, after, label=f"maintenance.{mode}")

            def _set_cmd(slot: int, source: int, dest: int, endpoint: int, op: int = 0) -> None:
                commands.num_ops.fill_(1)
                commands.request_slots[0] = slot
                commands.source_slots[0] = source
                commands.destination_slots[0] = dest
                commands.expected_consumed[0] = endpoint
                commands.operation[0] = op

            inputs.page_tables.copy_(
                torch.tensor(
                    [
                        [0, 1, 2, 3],
                        [0, 1, 4, 5],
                        [0, 1, 6, 7],
                        [0, 1, 8, 9],
                    ],
                    dtype=torch.int32,
                    device=device,
                )
            )

            # 1. Init request slot 0 (dynamically grown state_row=40): clears backing row including SWA rings.
            pool.backing[40].fill_(0xAB)
            for idx in (2, 3):
                assert pool.decoder.layers[idx].loop.cache[40].count_nonzero() > 0
            admission.admission_count.fill_(1)
            admission.stage(0, 0, RequestAdmission(generation=1, seed=13, max_new_tokens=16), [5, 7, 9])
            _set_cmd(0, -1, 40, 0, op=1)
            _replay("init")
            assert not commands.errors.count_nonzero()
            assert requests.generation[0].item() == 1
            assert not pool.backing[40].count_nonzero()
            for idx in (2, 3):
                assert not pool.decoder.layers[idx].loop.cache[40].count_nonzero()

            # 2. Populate live slot 0 (state_row=40) at non-page-aligned endpoint 135 (page 2, offset 7, > SWA=128).
            endpoint = 135
            requests.consumed_tokens[0] = endpoint
            pool.consumed_tokens[40] = endpoint
            pool.mrope_delta[40] = 17
            gen_state = torch.Generator(device=device).manual_seed(5450)
            pool.last_hidden[40].copy_(torch.randn((HIDDEN_SIZE,), generator=gen_state, device=device, dtype=torch.bfloat16))
            expected_last_hidden = pool.last_hidden[40].clone()

            # Distinct random bytes in partial page 2 (full MLA + full indexers), draft pages 1 & 2, and SWA rings.
            expected_partial: dict[str, torch.Tensor] = {}
            for name, plane in pool.partial_pages():
                plane.zero_()
                data = torch.randint(1, 250, (plane.shape[1],), generator=gen_state, device=device, dtype=torch.uint8)
                plane[2].copy_(data)
                expected_partial[name] = data
            expected_draft: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for name, plane in pool.draft_pages():
                plane.zero_()
                d1 = torch.randint(1, 250, (plane.shape[1],), generator=gen_state, device=device, dtype=torch.uint8)
                d2 = torch.randint(1, 250, (plane.shape[1],), generator=gen_state, device=device, dtype=torch.uint8)
                plane[1].copy_(d1)
                plane[2].copy_(d2)
                expected_draft[name] = (d1, d2)
            expected_rings: dict[int, torch.Tensor] = {}
            for idx in (2, 3):
                ring = torch.randint(1, 250, (LOOP_SWA_WINDOW, LATENT_RECORD_BYTES), generator=gen_state, device=device, dtype=torch.uint8)
                pool.decoder.layers[idx].loop.cache[40].copy_(ring)
                expected_rings[idx] = ring

            # 3. Snapshot live slot 40 -> immutable snapshot slot 45 (both past initial capacity 8).
            inputs.row_slot_ids[0] = 0
            inputs.row_generations[0] = 1
            inputs.live_rows.fill_(1)
            _set_cmd(0, 40, 45, endpoint, op=0)
            _replay("snapshot")
            assert not commands.errors.count_nonzero()
            assert records[0, 0, 2].item() == endpoint and records[0, 0, 5].item() == 1
            immutable_snapshot = pool.backing[45].clone()

            # 4. Two-way branch restore from snapshot slot 45 into branch A (slot 1, state 41) and branch B (slot 2, state 42).
            for branch_slot, state_row, seed, page_id, draft_ids in (
                (1, 41, 101, 4, (4, 5)),
                (2, 42, 202, 6, (7, 8)),
            ):
                admission.admission_count.fill_(1)
                admission.stage(0, branch_slot, RequestAdmission(generation=1, seed=seed, max_new_tokens=16), [11] * endpoint)
                _set_cmd(branch_slot, 45, state_row, endpoint, op=0)
                _replay("restore")
                assert not commands.errors.count_nonzero()
                assert requests.consumed_tokens[branch_slot].item() == endpoint
                assert requests.seed[branch_slot].item() == seed
                assert pool.consumed_tokens[state_row].item() == endpoint
                assert pool.mrope_delta[state_row].item() == 17
                assert torch.equal(pool.last_hidden[state_row], expected_last_hidden)
                for idx in (2, 3):
                    restored_ring = pool.decoder.layers[idx].loop.cache[state_row]
                    assert torch.equal(restored_ring, expected_rings[idx]), (
                        f"branch {branch_slot} layer {idx} cycle-1 SWA ring restore mismatch"
                    )
                for name, plane in pool.partial_pages():
                    assert torch.equal(plane[page_id], expected_partial[name]), (
                        f"branch {branch_slot} partial page {name} restore mismatch"
                    )
                for name, plane in pool.draft_pages():
                    assert torch.equal(plane[draft_ids[0]], expected_draft[name][0]), (
                        f"branch {branch_slot} draft boundary page {name} mismatch"
                    )
                    assert torch.equal(plane[draft_ids[1]], expected_draft[name][1]), (
                        f"branch {branch_slot} draft current page {name} mismatch"
                    )

            # Mutating branch A's SWA ring does not affect branch B or snapshot slot 45.
            pool.decoder.layers[2].loop.cache[41].fill_(0xEE)
            assert torch.equal(pool.decoder.layers[2].loop.cache[42], expected_rings[2])
            assert torch.equal(pool.backing[45], immutable_snapshot)

            # 5. Fault rejection: every faulted transition leaves all state, partial pages, and SWA rings untouched.
            for fault in ("epoch", "endpoint", "page", "admission", "state_row_oob"):
                admission.admission_count.fill_(1)
                admission.stage(0, 3, RequestAdmission(generation=1, seed=303, max_new_tokens=16), [11] * endpoint)
                inputs.row_slot_ids[0] = 0
                inputs.row_generations[0] = 1
                mode = "snapshot" if fault == "epoch" else "restore"
                if mode == "snapshot":
                    _set_cmd(0, 40, 46, endpoint, op=0)
                else:
                    _set_cmd(3, 45, 43, endpoint, op=0)

                saved_state_row_3 = int(inputs.request_state_rows[3, 0].item())
                if fault == "epoch":
                    requests.generation[0] = 2
                elif fault == "endpoint":
                    pool.consumed_tokens[45] = endpoint + 1
                elif fault == "page":
                    inputs.page_tables[3, 2] = -1
                elif fault == "admission":
                    admission.admission_parameters[0, 0] = -1
                elif fault == "state_row_oob":
                    # Row 50 is within backing allocation (64 rows) but outside live memory_capacity[0] (48).
                    inputs.request_state_rows[3, 0] = 50
                    _set_cmd(3, 45, 50, endpoint, op=0)

                before_backing = pool.backing.clone()
                before_partials = {n: p.clone() for n, p in pool.partial_pages()}
                before_drafts = {n: p.clone() for n, p in pool.draft_pages()}
                before_rings = {idx: pool.decoder.layers[idx].loop.cache.clone() for idx in (2, 3)}
                before_req = {
                    f: getattr(requests, f).clone()
                    for f in requests.__dataclass_fields__
                    if isinstance(getattr(requests, f), torch.Tensor)
                }

                _replay(mode)
                assert commands.errors[0].item() != 0, f"fault {fault} was not rejected"
                assert torch.equal(pool.backing, before_backing), f"fault {fault} mutated pool.backing"
                for n, p in pool.partial_pages():
                    assert torch.equal(p, before_partials[n]), f"fault {fault} mutated partial page {n}"
                for n, p in pool.draft_pages():
                    assert torch.equal(p, before_drafts[n]), f"fault {fault} mutated draft page {n}"
                for idx in (2, 3):
                    assert torch.equal(pool.decoder.layers[idx].loop.cache, before_rings[idx]), (
                        f"fault {fault} mutated layer {idx} SWA ring"
                    )
                for f, val in before_req.items():
                    assert torch.equal(getattr(requests, f), val), f"fault {fault} mutated requests.{f}"

                # Restore faulted precondition before the next fault case.
                requests.generation[0] = 1
                pool.consumed_tokens[45] = endpoint
                inputs.page_tables[3, 2] = 8
                inputs.request_state_rows[3, 0] = saved_state_row_3
            assert torch.equal(pool.backing[45], immutable_snapshot)
        finally:
            for g in graphs.values():
                g.reset()


@torch.no_grad()
def test_dynamic_state_rows_growth_ring_swa_prefill_decode_and_speculative():
    """Captured ring-SWA prefill, decode, and speculative graphs work at high state slots after STATE_ROWS grows."""
    device = torch.device("cuda:0")
    config = _make_glm54_config()
    weights, _ = _get_cached_bundle(
        config=config,
        device=device,
        base_seed=5420,
        online_mxfp8=True,
        host_embedding=True,
        include_mtp=True,
        quantize_draft=True,
    )

    prefill_cap = 160
    blocks = 8
    pages = 16
    pool = ContinuationPool.allocate(config, slots=64, pages=pages, device=device, mtp=True, paged_swa=False)
    # Capture graphs while memory_capacity[0] reflects a small initial preparation budget (6 rows).
    pool.memory_capacity[0] = 6
    requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=4)
    inputs = BatchInputs.allocate(prefill_cap, blocks, device, capacity=4)
    records = torch.zeros((2, 4, 32), dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)
    completion = completion_outputs(records)

    arena = ScratchArena(device)
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-synthetic-dynamic-state-rows",
        workload_schema="glm54-dynamic-state-rows-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        try:
            session.register_scratch(arena)
            prefill_scratch = DecoderScratch.allocate(prefill_cap, blocks, "prefill", device, shard=weights.shard, sample_rows=1)
            decode_scratch = DecoderScratch.allocate(4, blocks, "decode", device, shard=weights.shard, sample_rows=4)
            spec_prep = SpeculativePreparation(
                weights, pool, requests, inputs, decode_scratch, prefill_scratch,
                session=session, workspace=arena, completion=completion,
                frame=frame, sequence=sequence,
                runtime=None, vocabulary_runtime=None, coordinator=None,
                prefill_tokens=prefill_cap, decode_tokens=4,
            )

            meta_prefill = DecoderMetadata.allocate(prefill_cap, 1, blocks, device, samples=1, swa_blocks=1)
            prefill_decoder = PreparedGlm54Stack(
                weights, prefill_scratch, pool.decoder, meta_prefill, mode="prefill",
                runtime=None, vocabulary_runtime=None, coordinator=None,
                session=session, name="dyn_prefill", workspace=arena,
                feedback=torch.empty((prefill_cap, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
                memory_capacity=pool.memory_capacity,
            )
            prefill_batch = PreparedBatch(inputs, requests, meta_prefill, mode="prefill", shard=weights.shard, pool=pool)
            prefill_gen = PreparedGeneration(
                prefill_decoder, prefill_batch, completion, frame, sequence,
                pool=pool, runtime=None, coordinator=None, session=session, name="dyn_prefill.gen",
            )
            prefill_op = PreparedPrefill(spec_prep, prefill_gen, "dyn_prefill")

            meta_decode = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=1)
            decode_decoder = PreparedGlm54Stack(
                weights, decode_scratch.rows(1, "decode", sample_rows=1), pool.decoder, meta_decode, mode="decode",
                runtime=None, vocabulary_runtime=None, coordinator=None,
                session=session, name="dyn_decode", workspace=arena,
                memory_capacity=pool.memory_capacity,
            )
            decode_batch = PreparedBatch(inputs, requests, meta_decode, mode="decode", shard=weights.shard, pool=pool)
            decode_op = PreparedGeneration(
                decode_decoder, decode_batch, completion, frame, sequence,
                pool=pool, runtime=None, coordinator=None, session=session, name="dyn_decode.gen",
            )

            spec_op = PreparedSpeculativeDecode(spec_prep, batch=1, width=4, name="dyn_spec1x4")
            spec_op.prepare()
            spec_prep.release_examples()

            session.tune()
            arena.release_preparation()

            readback_decode_l = torch.empty((1, VOCABULARY), dtype=torch.bfloat16, device=device)

            def _decode_fn():
                out = decode_op.forward()
                readback_decode_l.copy_(out.logits)

            compiled = {
                "prefill": compile_forward(prefill_op),
                "decode": compile_forward(_decode_fn),
                "spec": compile_forward(spec_op),
            }
            stream = torch.cuda.Stream(device=device)
            for name, fn in compiled.items():
                fn()
                torch.cuda.synchronize(device)
                stream.wait_stream(torch.cuda.current_stream(device))
                g = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(g, stream=stream):
                    fn()
                torch.cuda.synchronize(device)
                graphs[name] = g
            session.freeze()

            # Simulate Helios dynamically growing STATE_ROWS from 6 to 48 at load time.
            pool.memory_capacity[0] = 48
            pool.clear_for_preparation()

            prompt = torch.randint(
                10, VOCABULARY - 10, (135,),
                generator=torch.Generator(device="cpu").manual_seed(6401),
                dtype=torch.int64,
            ).tolist()
            page_table = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32, device=device)
            draft_table = torch.tensor([8, 9, 10, 11, 12, 13, 14, 15], dtype=torch.int32, device=device)

            def _run_at_state_slot(state_slot: int) -> tuple[torch.Tensor, int, torch.Tensor]:
                pool.clear_for_preparation()
                requests.generation.zero_()
                requests.status.zero_()
                requests.error_code.zero_()
                requests.consumed_tokens.zero_()
                requests.generated_tokens.zero_()
                requests.pending_token.fill_(-1)
                requests.histogram.zero_()
                requests.rng_counter.zero_()
                spec_prep.draft_generation.zero_()
                spec_prep.draft_offset.zero_()
                spec_prep.rng.generation.zero_()
                spec_prep.rng.target_offset.zero_()
                records.zero_()
                frame.zero_()
                sequence.fill_(1)

                inputs.request_state_rows.zero_()
                inputs.request_state_rows[0, 0] = state_slot
                inputs.page_tables.fill_(-1)
                inputs.page_tables[0].copy_(page_table)
                spec_prep.draft_tables.fill_(-1)
                spec_prep.draft_tables[0].copy_(draft_table)

                requests.admit(0, RequestAdmission(generation=1, seed=77, temperature=1.0, top_k=1, max_new_tokens=32), prompt)
                inputs.row_slot_ids.fill_(-1)
                inputs.row_slot_ids[0] = 0
                inputs.row_generations[0] = 1
                inputs.live_rows.fill_(1)
                inputs.sample_enabled[0] = 1
                inputs.query_lengths.zero_()
                inputs.query_lengths[0] = len(prompt)
                inputs.token_ids.zero_()
                inputs.token_ids[: len(prompt)].copy_(torch.tensor(prompt, dtype=torch.int64, device=device))

                graphs["prefill"].replay()
                torch.cuda.synchronize(device)
                assert requests.status[0].item() == 1
                assert requests.consumed_tokens[0].item() == len(prompt)

                # Decode directly against strided state_pool[state_slot] ring.
                sequence.add_(1)
                graphs["decode"].replay()
                torch.cuda.synchronize(device)
                assert requests.status[0].item() == 1
                assert requests.consumed_tokens[0].item() == len(prompt) + 1
                decode_logits = readback_decode_l.clone()
                decode_hidden = pool.last_hidden[state_slot].clone()
                assert torch.isfinite(decode_logits).all() and torch.isfinite(decode_hidden).all()

                # Pin the next pending token before speculative verification so near-tied synthetic
                # argmax flips across W4A16 MoE atomicAdd runs do not feed different inputs into spec.
                requests.pending_token[0] = 1234
                sequence.add_(1)
                inputs.query_lengths[0] = 4
                graphs["spec"].replay()
                torch.cuda.synchronize(device)
                assert requests.status[0].item() == 1
                after_spec = int(requests.consumed_tokens[0].item())
                assert after_spec >= len(prompt) + 2

                # Verify ring data lives exclusively at state_slot (neighbors untouched).
                rings: dict[int, torch.Tensor] = {}
                for loop_idx in (2, 3):
                    ring = pool.decoder.layers[loop_idx].loop.cache
                    assert ring[state_slot].count_nonzero() > 0
                    assert not ring[state_slot - 1].count_nonzero()
                    assert not ring[state_slot + 1].count_nonzero()
                    rings[loop_idx] = ring[state_slot].clone()
                return decode_logits, decode_hidden, after_spec, pool.last_hidden[state_slot].clone(), rings

            low_a_logits, low_a_dec_h, low_a_consumed, low_a_spec_h, low_a_rings = _run_at_state_slot(2)
            low_b_logits, low_b_dec_h, _, low_b_spec_h, _ = _run_at_state_slot(2)
            high_logits, high_dec_h, high_consumed, high_spec_h, high_rings = _run_at_state_slot(42)

            for label, ref_a, ref_b, actual in (
                ("decode_logits", low_a_logits, low_b_logits, high_logits),
                ("decode_hidden", low_a_dec_h, low_b_dec_h, high_dec_h),
                ("spec_hidden", low_a_spec_h, low_b_spec_h, high_spec_h),
            ):
                repeat_diff = (ref_a.float() - ref_b.float()).abs().max().item()
                high_diff = (ref_a.float() - actual.float()).abs().max().item()
                assert _cosine_similarity(actual, ref_a) >= 0.9998, f"{label}: high-slot cosine too low"
                assert high_diff <= max(0.06, 4.0 * repeat_diff), (
                    f"{label}: high-slot diff {high_diff:.5f} exceeded repeatability envelope {repeat_diff:.5f}"
                )
            assert high_consumed == low_a_consumed
            for loop_idx in (2, 3):
                deq_low = _dequantize_glm_nsa_records(low_a_rings[loop_idx])
                deq_high = _dequantize_glm_nsa_records(high_rings[loop_idx])
                assert _cosine_similarity(deq_high, deq_low) >= 0.9998, (
                    f"layer {loop_idx} cycle-1 SWA ring at state_slot=42 diverged from state_slot=2"
                )

            # Verify out-of-bounds state_slot >= memory_capacity[0] (50 >= 48) is rejected cleanly.
            pool.clear_for_preparation()
            requests.generation.zero_()
            requests.status.zero_()
            requests.error_code.zero_()
            requests.consumed_tokens.zero_()
            requests.pending_token.fill_(-1)
            inputs.request_state_rows[0, 0] = 50
            requests.admit(0, RequestAdmission(generation=1, seed=77, temperature=1.0, top_k=1, max_new_tokens=32), prompt)
            inputs.query_lengths[0] = len(prompt)
            inputs.token_ids[: len(prompt)].copy_(torch.tensor(prompt, dtype=torch.int64, device=device))
            graphs["prefill"].replay()
            torch.cuda.synchronize(device)
            assert requests.error_code[0].item() == 32
            assert not pool.backing[50].count_nonzero()
        finally:
            for g in graphs.values():
                g.reset()


# ---------------------------------------------------------------------------
# Four-rank tensor-parallel collective parity vs single-rank TP1 reference.
# ---------------------------------------------------------------------------


def _tp4_worker(rank: int, world: int, rendezvous: str, ref_path: str, base_seed: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    config = _make_glm54_config()
    shard = TensorParallelShard(rank, world)
    weights, _ = _build_synthetic_model_weights(config, device, shard=shard, base_seed=base_seed)

    # Confirm TP4 sharding geometry (16 heads, 512 intermediate width).
    assert weights.layers[0].attention["kv_b_proj"].shape[0] == NUM_HEADS // world == 16
    assert weights.layers[1].mlp.experts.intermediate_size == MOE_INTERMEDIATE_SIZE // world == 512

    seq_len = 160
    decode_steps = 3
    blocks = 8
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(minutes=5),
    )
    group = dist.group.WORLD
    coordinator = CollectivePreparation(group, timeout=timedelta(minutes=5))
    runtime = create_all_reduce_runtime(group, device, max_tokens=seq_len, hidden_size=HIDDEN_SIZE)
    vocab_runtime = create_all_gather_runtime(group, device, max_rows=1, columns=VOCABULARY)
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    try:
        state = DecoderState.allocate(config, pages=blocks, device=device, slots=3, paged_swa=False)
        arena = ScratchArena(device)
        with RecordedPreparationSession(
            device=device,
            checkpoint="glm54-synthetic-tp4",
            workload_schema="glm54-tp4-parity-v1",
            numerical_policy="default",
            coordinator=coordinator,
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            meta_prefill = DecoderMetadata.allocate(seq_len, 1, blocks, device, samples=1, swa_blocks=1)
            meta_decode = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=1)
            scratch_prefill = DecoderScratch.allocate(seq_len, blocks, "prefill", device, shard=shard, sample_rows=1)
            scratch_decode = DecoderScratch.allocate(1, blocks, "decode", device, shard=shard, sample_rows=1)

            prefill_stack = PreparedGlm54Stack(
                weights, scratch_prefill, state, meta_prefill, mode="prefill",
                runtime=runtime, vocabulary_runtime=vocab_runtime, coordinator=coordinator,
                session=session, name="tp4_prefill", workspace=arena,
            )
            decode_stack = PreparedGlm54Stack(
                weights, scratch_decode, state, meta_decode, mode="decode",
                runtime=runtime, vocabulary_runtime=vocab_runtime, coordinator=coordinator,
                session=session, name="tp4_decode", workspace=arena,
            )
            prefill_stack.functional(session=session)
            decode_stack.functional(session=session)
            session.tune()
            arena.release_preparation()

            readback = {
                "prefill": (
                    torch.empty((1, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
                    torch.empty((1, VOCABULARY), dtype=torch.bfloat16, device=device),
                ),
                "decode": (
                    torch.empty((1, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
                    torch.empty((1, VOCABULARY), dtype=torch.bfloat16, device=device),
                ),
            }

            def _prefill_fn():
                h, l, _, _ = prefill_stack(meta_prefill)
                readback["prefill"][0].copy_(h)
                readback["prefill"][1].copy_(l)

            def _decode_fn():
                h, l, _, _ = decode_stack(meta_decode)
                readback["decode"][0].copy_(h)
                readback["decode"][1].copy_(l)

            compiled = {
                "prefill": compile_forward(_prefill_fn),
                "decode": compile_forward(_decode_fn),
            }
            stream = torch.cuda.Stream(device=device)
            for mode, fn in compiled.items():
                fn()
                torch.cuda.synchronize(device)
                stream.wait_stream(torch.cuda.current_stream(device))
                g = torch.cuda.CUDAGraph()
                with runtime.capture(stream=stream), session.capture(), torch.cuda.graph(g, stream=stream):
                    fn()
                torch.cuda.synchronize(device)
                graphs[mode] = g
            session.freeze()

            ref_data = torch.load(ref_path, map_location="cpu", weights_only=True)
            prompt = ref_data["prompt"].to(device)
            decode_tokens = ref_data["decode_tokens"].to(device)
            block_table = _permuted_block_table(blocks, seed=5490, device=device)

            state.clear_for_preparation()
            _populate_single_seq_metadata(meta_prefill, prompt, start_pos=0, block_table=block_table, state_slot=1, paged_swa=False)
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            before = torch.cuda.memory_stats(device)
            graphs["prefill"].replay()
            torch.cuda.synchronize(device)
            after = torch.cuda.memory_stats(device)
            _assert_zero_allocator_delta(before, after, label=f"rank{rank}.prefill")

            prefill_h = readback["prefill"][0].cpu()
            prefill_l = readback["prefill"][1].cpu()
            assert torch.isfinite(prefill_h).all() and torch.isfinite(prefill_l).all()
            gathered_h: list[Any] = [None] * world
            gathered_l: list[Any] = [None] * world
            dist.all_gather_object(gathered_h, prefill_h, group=group)
            dist.all_gather_object(gathered_l, prefill_l, group=group)
            for peer_h in gathered_h:
                assert torch.equal(peer_h, prefill_h), f"rank {rank} prefill hidden disagreed across TP4 ranks"
            for peer_l in gathered_l:
                assert torch.equal(peer_l, prefill_l), f"rank {rank} prefill logits disagreed across TP4 ranks"

            if rank == 0:
                assert _cosine_similarity(prefill_h, ref_data["prefill_hidden"]) >= 0.999
                assert _cosine_similarity(prefill_l, ref_data["prefill_logits"]) >= 0.999
                assert int(prefill_l.argmax().item()) == int(ref_data["prefill_logits"].argmax().item())

            for step in range(decode_steps):
                pos = seq_len + step
                tok = decode_tokens[step : step + 1]
                _populate_single_seq_metadata(meta_decode, tok, start_pos=pos, block_table=block_table, state_slot=1, paged_swa=False)
                torch.cuda.synchronize(device)
                dist.barrier(group=group)
                before = torch.cuda.memory_stats(device)
                graphs["decode"].replay()
                torch.cuda.synchronize(device)
                after = torch.cuda.memory_stats(device)
                _assert_zero_allocator_delta(before, after, label=f"rank{rank}.decode{step}")

                dec_h = readback["decode"][0].cpu()
                dec_l = readback["decode"][1].cpu()
                assert torch.isfinite(dec_h).all() and torch.isfinite(dec_l).all()
                dist.all_gather_object(gathered_h, dec_h, group=group)
                dist.all_gather_object(gathered_l, dec_l, group=group)
                for peer_h in gathered_h:
                    assert torch.equal(peer_h, dec_h), f"rank {rank} decode step {step} hidden disagreed across TP4"
                for peer_l in gathered_l:
                    assert torch.equal(peer_l, dec_l), f"rank {rank} decode step {step} logits disagreed across TP4"

                if rank == 0:
                    assert _cosine_similarity(dec_h, ref_data["decode_hiddens"][step]) >= 0.999
                    assert _cosine_similarity(dec_l, ref_data["decode_logits"][step]) >= 0.999
                    assert int(dec_l.argmax().item()) == int(ref_data["decode_logits"][step].argmax().item())
    finally:
        for g in graphs.values():
            g.reset()
        vocab_runtime.close()
        runtime.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires four assigned CUDA devices with FLARE_RUN_CUDA_TESTS=1 and FLARE_RUN_TP_CUDA_TESTS=1",
)
@torch.no_grad()
def test_tp4_looped_stack_collective_parity(tmp_path: Path):
    """Four-rank TP4 looped stack agrees bit-for-bit across ranks and matches single-rank TP1 reference."""
    if torch.cuda.device_count() < 4:
        pytest.skip(f"TP4 collective parity requires at least 4 visible GPUs, found {torch.cuda.device_count()}")

    _release_cached_bundle()
    base_seed = 5490
    seq_len = 160
    decode_steps = 3
    blocks = 8
    device = torch.device("cuda:0")
    config = _make_glm54_config()

    # Produce single-rank TP1 reference hidden states and logits on GPU 0.
    prompt = _random_tokens(seq_len, seed=5491, device=device)
    block_table = _permuted_block_table(blocks, seed=5490, device=device)

    weights_tp1, _ = _build_synthetic_model_weights(config, device, shard=TensorParallelShard(0, 1), base_seed=base_seed)
    state_tp1 = DecoderState.allocate(config, pages=blocks, device=device, slots=3, paged_swa=False)
    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-synthetic-tp1-ref",
        workload_schema="glm54-tp1-ref-v1",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena)
        meta_p = DecoderMetadata.allocate(seq_len, 1, blocks, device, samples=1, swa_blocks=1)
        meta_d = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=1)
        op_p = PreparedGlm54Stack(
            weights_tp1,
            DecoderScratch.allocate(seq_len, blocks, "prefill", device, shard=weights_tp1.shard, sample_rows=1),
            state_tp1, meta_p, mode="prefill",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="tp1_p", workspace=arena,
        )
        op_d = PreparedGlm54Stack(
            weights_tp1,
            DecoderScratch.allocate(1, blocks, "decode", device, shard=weights_tp1.shard, sample_rows=1),
            state_tp1, meta_d, mode="decode",
            runtime=None, vocabulary_runtime=None, coordinator=None,
            session=session, name="tp1_d", workspace=arena,
        )
        op_p.functional(session=session)
        op_d.functional(session=session)
        session.tune()
        arena.release_preparation()
        session.freeze()

        state_tp1.clear_for_preparation()
        _populate_single_seq_metadata(meta_p, prompt, start_pos=0, block_table=block_table, state_slot=1, paged_swa=False)
        prefill_h, prefill_l, _, _ = op_p(meta_p)
        assert prefill_h is not None and prefill_l is not None

        decode_tokens_list: list[int] = []
        decode_hiddens: list[torch.Tensor] = []
        decode_logits: list[torch.Tensor] = []
        next_tok = int(prefill_l.argmax().item())
        for step in range(decode_steps):
            decode_tokens_list.append(next_tok)
            tok = torch.tensor([next_tok], dtype=torch.int64, device=device)
            _populate_single_seq_metadata(meta_d, tok, start_pos=seq_len + step, block_table=block_table, state_slot=1, paged_swa=False)
            dh, dl, _, _ = op_d(meta_d)
            assert dh is not None and dl is not None
            decode_hiddens.append(dh.cpu())
            decode_logits.append(dl.cpu())
            next_tok = int(dl.argmax().item())

        ref_path = tmp_path / "tp1_reference.pt"
        torch.save(
            {
                "prompt": prompt.cpu(),
                "decode_tokens": torch.tensor(decode_tokens_list, dtype=torch.int64),
                "prefill_hidden": prefill_h.cpu(),
                "prefill_logits": prefill_l.cpu(),
                "decode_hiddens": decode_hiddens,
                "decode_logits": decode_logits,
            },
            ref_path,
        )

    del weights_tp1, state_tp1, arena, op_p, op_d, meta_p, meta_d
    gc.collect()
    torch.cuda.empty_cache()

    mp.spawn(
        _tp4_worker,
        args=(4, (tmp_path / "rendezvous").as_uri(), str(ref_path), base_seed),
        nprocs=4,
        join=True,
    )


def _quantize_mxfp8_pair(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D BF16 matrix into CPU (float8_e4m3fn values, uint8 UE8M0 weight_scale_inv)."""
    rows, cols = weight_bf16.shape
    packed = quantize_bf16_linear_as_mxfp8(weight_bf16.contiguous(), retain_scale_rows=True)
    vals = packed.weight.values.cpu().contiguous()
    scales = packed.weight.scale_rows.view(torch.uint8).reshape(rows, cols // 32).cpu().contiguous()
    return vals, scales


def _build_mxfp8_experts(
    spec: _SyntheticWeightSpec,
    layer_idx: int,
    *,
    shard: TensorParallelShard,
) -> object:
    """Quantize 256 routed experts on the rank's shard into native b12x W8A8 MXFP8 PreparedExperts."""
    first, last = shard.partition(MOE_INTERMEDIATE_SIZE, alignment=32)
    local = last - first
    device = spec.device

    w13 = torch.empty((NUM_EXPERTS, 2 * local, HIDDEN_SIZE), dtype=torch.float8_e4m3fn, device=device)
    w2 = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, local), dtype=torch.float8_e4m3fn, device=device)
    s13 = torch.empty((NUM_EXPERTS, 2 * local, HIDDEN_SIZE // 32), dtype=torch.uint8, device=device)
    s2 = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, local // 32), dtype=torch.uint8, device=device)

    for e in range(NUM_EXPERTS):
        up_full, gate_full, down_full = spec.expert_bf16(layer_idx, e)
        q_up = quantize_bf16_linear_as_mxfp8(up_full[first:last].contiguous(), retain_scale_rows=True)
        q_gate = quantize_bf16_linear_as_mxfp8(gate_full[first:last].contiguous(), retain_scale_rows=True)
        q_down = quantize_bf16_linear_as_mxfp8(down_full[:, first:last].contiguous(), retain_scale_rows=True)
        w13[e, :local].copy_(q_up.weight.values)
        s13[e, :local].copy_(q_up.weight.scale_rows.view(torch.uint8).reshape(local, HIDDEN_SIZE // 32))
        w13[e, local:].copy_(q_gate.weight.values)
        s13[e, local:].copy_(q_gate.weight.scale_rows.view(torch.uint8).reshape(local, HIDDEN_SIZE // 32))
        w2[e].copy_(q_down.weight.values)
        s2[e].copy_(q_down.weight.scale_rows.view(torch.uint8).reshape(HIDDEN_SIZE, local // 32))

    plan = moe.plan_weights(
        source=moe.PackedSource(format="mxfp8_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=NUM_EXPERTS, hidden_size=HIDDEN_SIZE, intermediate_size=local),
    )
    ones = torch.ones((NUM_EXPERTS,), dtype=torch.float32, device=device)
    return prepare_experts_weights(
        plan=plan,
        weights=moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=ones,
            w2_global_scales=ones,
        ),
    )


@torch.no_grad()
def test_native_mxfp8_glm54_loader_stack_and_mtp_cuda_parity(tmp_path: Path):
    """Exercise real Glm54WeightLoader (quant_method='mxfp8', weight_scale_inv, retain_scale_rows=False,
    CUDA kv_b_proj dequant, MXFP8 indexer/experts) through PreparedGlm54Stack and PreparedGlm54MTP."""
    import json
    from safetensors.torch import save_file

    from hyperflare_recipes.parameters import mxfp8_linear_bytes
    from hyperflare_recipes.recipes.glm54.weights import (
        Glm54WeightLoader,
        TEXT_PREFIX,
        _dequantize_mxfp8_to_bf16,
    )
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.persistent import allocated_tensor_bytes

    _release_cached_bundle()
    device = torch.device("cuda:0")
    config = _make_glm54_config(
        num_layers=2,
        prelude=1,
        loop_layers=1,
        coda=0,
        first_k_dense_replace=1,
        indexer_types=("full", "shared"),
        num_nextn_predict_layers=1,
    )
    spec = _SyntheticWeightSpec(config=config, base_seed=5474, device=device)
    shard = TensorParallelShard(0, 1)

    tensors: dict[str, torch.Tensor] = {}

    def add_mxfp8(prefix: str, weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vals, scales = _quantize_mxfp8_pair(weight_bf16)
        tensors[f"{prefix}.weight"] = vals
        tensors[f"{prefix}.weight_scale_inv"] = scales
        return vals, scales

    def save_attention(
        spec_layer: int,
        ckpt_layer: int,
        *,
        full_indexer: bool,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        attn = spec.attention_full(spec_layer, full_indexer=full_indexer)
        lp = f"{TEXT_PREFIX}.layers.{ckpt_layer}.self_attn"
        add_mxfp8(f"{lp}.q_a_proj", attn["q_a_proj"])
        add_mxfp8(f"{lp}.kv_a_proj_with_mqa", attn["kv_a_proj_with_mqa"])
        add_mxfp8(f"{lp}.q_b_proj", attn["q_b_proj"])
        kv_pair = add_mxfp8(f"{lp}.kv_b_proj", attn["kv_b_proj"].reshape(-1, KV_LORA_RANK))
        add_mxfp8(f"{lp}.o_proj", attn["o_proj"])
        tensors[f"{lp}.q_a_layernorm.weight"] = attn["q_a_layernorm.weight"].cpu()
        tensors[f"{lp}.kv_a_layernorm.weight"] = attn["kv_a_layernorm.weight"].cpu()
        if full_indexer:
            add_mxfp8(f"{lp}.indexer.wk", attn["indexer.wk"])
            add_mxfp8(f"{lp}.indexer.wq_b", attn["indexer.wq_b"])
            tensors[f"{lp}.indexer.weights_proj.weight"] = attn["indexer.weights_proj"].cpu()
            tensors[f"{lp}.indexer.k_norm.weight"] = attn["indexer.k_norm.weight"].to(torch.bfloat16).cpu()
            tensors[f"{lp}.indexer.k_norm.bias"] = attn["indexer.k_norm.bias"].to(torch.bfloat16).cpu()
        return {"kv_b": kv_pair}

    # Save canonical checkpoint indices: layer 0 (dense + full indexer), layer 3 (MoE + shared indexer),
    # and layer 78 (MTP + full indexer) under the canonical 78-layer Glm54Config expected by Glm54WeightLoader.
    l0_pairs = save_attention(0, 0, full_indexer=True)
    in0, post0 = spec.layer_norms(0)
    tensors[f"{TEXT_PREFIX}.layers.0.input_layernorm.weight"] = in0.cpu()
    tensors[f"{TEXT_PREFIX}.layers.0.post_attention_layernorm.weight"] = post0.cpu()
    d_gate, d_up, d_down = spec.dense_mlp_full(0)
    add_mxfp8(f"{TEXT_PREFIX}.layers.0.mlp.gate_proj", d_gate)
    add_mxfp8(f"{TEXT_PREFIX}.layers.0.mlp.up_proj", d_up)
    add_mxfp8(f"{TEXT_PREFIX}.layers.0.mlp.down_proj", d_down)

    save_attention(1, 3, full_indexer=False)
    in1, post1 = spec.layer_norms(1)
    tensors[f"{TEXT_PREFIX}.layers.3.input_layernorm.weight"] = in1.cpu()
    tensors[f"{TEXT_PREFIX}.layers.3.post_attention_layernorm.weight"] = post1.cpu()
    sh1_g, sh1_u, sh1_d = spec.shared_mlp_full(1)
    add_mxfp8(f"{TEXT_PREFIX}.layers.3.mlp.shared_experts.gate_proj", sh1_g)
    add_mxfp8(f"{TEXT_PREFIX}.layers.3.mlp.shared_experts.up_proj", sh1_u)
    add_mxfp8(f"{TEXT_PREFIX}.layers.3.mlp.shared_experts.down_proj", sh1_d)
    r1, c1 = spec.router_full(1)
    tensors[f"{TEXT_PREFIX}.layers.3.mlp.gate.weight"] = r1.cpu()
    tensors[f"{TEXT_PREFIX}.layers.3.mlp.gate.e_score_correction_bias"] = c1.cpu()
    for e_idx in range(4):
        up_e, gate_e, down_e = spec.expert_bf16(1, e_idx)
        add_mxfp8(f"{TEXT_PREFIX}.layers.3.mlp.experts.{e_idx}.up_proj", up_e)
        add_mxfp8(f"{TEXT_PREFIX}.layers.3.mlp.experts.{e_idx}.gate_proj", gate_e)
        add_mxfp8(f"{TEXT_PREFIX}.layers.3.mlp.experts.{e_idx}.down_proj", down_e)

    save_attention(2, 78, full_indexer=True)
    sh2_g, sh2_u, sh2_d = spec.shared_mlp_full(2)
    add_mxfp8(f"{TEXT_PREFIX}.layers.78.mlp.shared_experts.gate_proj", sh2_g)
    add_mxfp8(f"{TEXT_PREFIX}.layers.78.mlp.shared_experts.up_proj", sh2_u)
    add_mxfp8(f"{TEXT_PREFIX}.layers.78.mlp.shared_experts.down_proj", sh2_d)
    r2, c2 = spec.router_full(2)
    tensors[f"{TEXT_PREFIX}.layers.78.mlp.gate.weight"] = r2.cpu()
    tensors[f"{TEXT_PREFIX}.layers.78.mlp.gate.e_score_correction_bias"] = c2.cpu()
    mtp_raw = spec.mtp_tensors_full()
    tensors[f"{TEXT_PREFIX}.layers.78.eh_proj.weight"] = mtp_raw["eh_proj"].cpu()
    for norm_name in ("enorm", "hnorm", "input_layernorm", "post_attention_layernorm", "shared_head.norm"):
        tensors[f"{TEXT_PREFIX}.layers.78.{norm_name}.weight"] = mtp_raw[norm_name].cpu()

    for cycle in range(2):
        gw, gb = spec.loop_gate(cycle)
        tensors[f"{TEXT_PREFIX}.loop_damp_gates.{cycle}.weight"] = gw.cpu()
        tensors[f"{TEXT_PREFIX}.loop_damp_gates.{cycle}.bias"] = gb.cpu()
    tensors[f"{TEXT_PREFIX}.norm.weight"] = spec.final_norm().cpu()

    cfg_dict = Glm54Config().to_dict()
    cfg_dict["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "mxfp8",
        "scale_fmt": "ue8m0",
        "weight_block_size": [1, 32],
        "modules_to_not_convert": [
            "lm_head",
            f"{TEXT_PREFIX}.embed_tokens",
            f"{TEXT_PREFIX}.layers.78.eh_proj",
            f"{TEXT_PREFIX}.layers.0.self_attn.indexer.weights_proj",
            f"{TEXT_PREFIX}.layers.78.self_attn.indexer.weights_proj",
            f"{TEXT_PREFIX}.layers.3.mlp.gate",
            f"{TEXT_PREFIX}.layers.3.mlp.gate.e_score_correction_bias",
            f"{TEXT_PREFIX}.layers.78.mlp.gate",
            f"{TEXT_PREFIX}.layers.78.mlp.gate.e_score_correction_bias",
            f"{TEXT_PREFIX}.norm",
            "model.visual",
            f"{TEXT_PREFIX}.loop_damp_gates.0",
            f"{TEXT_PREFIX}.loop_damp_gates.1",
        ],
    }
    save_file(tensors, str(tmp_path / "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {name: "weights.safetensors" for name in tensors},
    }))
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict))
    manifest = inspect_indexed_checkpoint(tmp_path)

    with Glm54WeightLoader(
        manifest,
        device,
        shard=shard,
        mtp=True,
        draft_projection_quantization="nvfp4",
    ) as loader:
        # Warm session staging state on a small norm tensor before measuring layer deltas.
        final_norm = loader.load_tensor(f"{TEXT_PREFIX}.norm.weight")
        torch.cuda.synchronize(device)
        before_attn0 = allocated_tensor_bytes(device)
        attn0 = loader.load_attention(0)
        torch.cuda.synchronize(device)
        attn0_bytes = allocated_tensor_bytes(device) - before_attn0

        before_mlp0 = allocated_tensor_bytes(device)
        mlp0 = loader.load_mlp(0)
        torch.cuda.synchronize(device)
        mlp0_bytes = allocated_tensor_bytes(device) - before_mlp0

        # Verify real safetensors load_experts path on native MXFP8 weight_scale_inv tensors.
        sample_experts = loader.load_experts(3, expert_ids=(0, 1, 2, 3))
        assert sample_experts.num_experts == 4
        del sample_experts

        attn1 = loader.load_attention(3)
        sh1_loaded = MLPWeights(
            gate_up=loader._load_projection_group(
                (f"{TEXT_PREFIX}.layers.3.mlp.shared_experts.gate_proj", f"{TEXT_PREFIX}.layers.3.mlp.shared_experts.up_proj"),
                convert="mxfp8",
            ),
            down=loader._load_projection(f"{TEXT_PREFIX}.layers.3.mlp.shared_experts.down_proj", convert="mxfp8"),
        )
        router1 = loader.load_tensor(f"{TEXT_PREFIX}.layers.3.mlp.gate.weight")
        corr1 = loader.load_tensor(f"{TEXT_PREFIX}.layers.3.mlp.gate.e_score_correction_bias", dtype=torch.float32)

        mtp_attn = loader.load_attention(78, projection_conversion="nvfp4")
        mtp_sh_loaded = MLPWeights(
            gate_up=loader._load_projection_group(
                (f"{TEXT_PREFIX}.layers.78.mlp.shared_experts.gate_proj", f"{TEXT_PREFIX}.layers.78.mlp.shared_experts.up_proj"),
                convert="nvfp4",
            ),
            down=loader._load_projection(f"{TEXT_PREFIX}.layers.78.mlp.shared_experts.down_proj", convert="nvfp4"),
        )
        mtp_router = loader.load_tensor(f"{TEXT_PREFIX}.layers.78.mlp.gate.weight")
        mtp_corr = loader.load_tensor(f"{TEXT_PREFIX}.layers.78.mlp.gate.e_score_correction_bias", dtype=torch.float32)
        mtp_tensors: dict[str, object] = {
            "eh_proj": loader._load_projection(f"{TEXT_PREFIX}.layers.78.eh_proj", convert="nvfp4"),
        }
        for norm_name in ("enorm", "hnorm", "input_layernorm", "post_attention_layernorm", "shared_head.norm"):
            mtp_tensors[norm_name] = loader.load_tensor(f"{TEXT_PREFIX}.layers.78.{norm_name}.weight")

        in0_dev = loader.load_tensor(f"{TEXT_PREFIX}.layers.0.input_layernorm.weight")
        post0_dev = loader.load_tensor(f"{TEXT_PREFIX}.layers.0.post_attention_layernorm.weight")
        in1_dev = loader.load_tensor(f"{TEXT_PREFIX}.layers.3.input_layernorm.weight")
        post1_dev = loader.load_tensor(f"{TEXT_PREFIX}.layers.3.post_attention_layernorm.weight")
        loop_gates = loader.load_loop_gates()
        assert loader._session.torch_copy_bytes == 0

    # Verify retain_scale_rows=False on every MXFP8 projection and exact allocated_bytes agreement.
    for key in ("qkv_a_proj", "q_b_proj", "o_proj", "indexer.wk", "indexer.wq_b"):
        assert attn0[key].weight.scale_rows is None, f"attn0[{key}] unexpectedly retained scale_rows"
    assert mlp0.gate_up.weight.scale_rows is None
    assert mlp0.down.weight.scale_rows is None
    for key in ("qkv_a_proj", "q_b_proj", "o_proj", "indexer.wk", "indexer.wq_b"):
        assert mtp_attn[key].weight.scale_rows is None

    def _live_weight_bytes(obj: object) -> int:
        if isinstance(obj, torch.Tensor):
            return int(obj.numel() * obj.element_size())
        inner = getattr(obj, "weight", obj)
        return sum(
            int(p.numel() * p.element_size())
            for p in (
                getattr(inner, "values", None),
                getattr(inner, "scale_rows", None),
                getattr(inner, "scale_mma", None),
            )
            if p is not None
        )

    expected_attn0_bytes = (
        mxfp8_linear_bytes(Q_LORA_RANK + KV_LORA_RANK + QK_ROPE_HEAD_DIM, HIDDEN_SIZE, retain_scale_rows=False)
        + mxfp8_linear_bytes(NUM_HEADS * QK_HEAD_DIM, Q_LORA_RANK, retain_scale_rows=False)
        + mxfp8_linear_bytes(HIDDEN_SIZE, NUM_HEADS * V_HEAD_DIM, retain_scale_rows=False)
        + mxfp8_linear_bytes(INDEX_HEAD_DIM, HIDDEN_SIZE, retain_scale_rows=False)
        + mxfp8_linear_bytes(INDEX_NUM_HEADS * INDEX_HEAD_DIM, Q_LORA_RANK, retain_scale_rows=False)
        + Q_LORA_RANK * 2
        + KV_LORA_RANK * 2
        + NUM_HEADS * (QK_NOPE_HEAD_DIM + V_HEAD_DIM) * KV_LORA_RANK * 2
        + INDEX_NUM_HEADS * HIDDEN_SIZE * 2
        + 2 * INDEX_HEAD_DIM * 4
    )
    actual_attn0_bytes = sum(_live_weight_bytes(v) for v in attn0.values())
    assert actual_attn0_bytes == expected_attn0_bytes
    # torch.cuda.memory_allocated rounds 16,121,856 B (qkv_a values) up to a 16 MiB allocator block (+655,360 B).
    assert attn0_bytes >= expected_attn0_bytes and attn0_bytes - expected_attn0_bytes <= 1 << 20

    expected_mlp0_bytes = (
        mxfp8_linear_bytes(2 * config.text_config.intermediate_size, HIDDEN_SIZE, retain_scale_rows=False)
        + mxfp8_linear_bytes(HIDDEN_SIZE, config.text_config.intermediate_size, retain_scale_rows=False)
    )
    assert _live_weight_bytes(mlp0.gate_up) + _live_weight_bytes(mlp0.down) == expected_mlp0_bytes
    assert mlp0_bytes == expected_mlp0_bytes

    # Bit-exact CUDA kv_b_proj dequantization parity against CPU reference.
    expected_kv0 = _dequantize_mxfp8_to_bf16(l0_pairs["kv_b"][0], l0_pairs["kv_b"][1], name="ref_kv0").view(
        NUM_HEADS, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK
    )
    assert torch.equal(attn0["kv_b_proj"].cpu(), expected_kv0)

    # Assemble full 2-layer looped stack + MTP with 256 native MXFP8 routed experts and run parity.
    experts1 = _build_mxfp8_experts(spec, 1, shard=shard)
    experts_mtp = _build_mxfp8_experts(spec, 2, shard=shard)
    embed_dev = spec.embedding()
    lm_head_bf16 = spec.lm_head_full()
    lm_head_mxfp8 = quantize_bf16_linear_as_mxfp8(lm_head_bf16, retain_scale_rows=False)
    draft_head = nvfp4_draft_head(lm_head_bf16)
    del lm_head_bf16

    with torch.device("meta"):
        tree = Glm54ForConditionalGeneration(config).eval()

    weights = ModelWeights(
        tree=tree,
        config=config,
        shard=shard,
        embedding=embed_dev,
        norm=final_norm,
        head=lm_head_mxfp8,
        loop_gates=loop_gates,
        allocated_bytes=0,
        layers=(
            LayerWeights(
                input_layernorm=in0_dev,
                post_attention_layernorm=post0_dev,
                attention=attn0,
                mlp=mlp0,
            ),
            LayerWeights(
                input_layernorm=in1_dev,
                post_attention_layernorm=post1_dev,
                attention=attn1,
                mlp=MoEWeights(
                    router=router1,
                    correction=corr1,
                    experts=experts1,
                    shared=sh1_loaded,
                    experts_a4_prefill=False,
                ),
            ),
        ),
        mtp=MTPWeights(
            attention=mtp_attn,
            mlp=MoEWeights(
                router=mtp_router,
                correction=mtp_corr,
                experts=experts_mtp,
                shared=mtp_sh_loaded,
                experts_a4_prefill=False,
            ),
            tensors=mtp_tensors,
            draft_head=draft_head,
        ),
        vision=None,
        expert_scale_scratch=None,
        host_embedding=False,
        host_embedding_owner=None,
    )

    ref_target = _ReferenceGlmLoopTextModel(spec, snap_experts_to_nvfp4=False)
    ref_mtp = _ReferenceGlmLoopMTP(spec, snap_experts_to_nvfp4=False)

    seq_len = 160
    blocks = 8
    block_table = _permuted_block_table(blocks, seed=5475, device=device)
    draft_table = _permuted_block_table(blocks, seed=5476, device=device)
    prompt = _random_tokens(seq_len, seed=5477, device=device)

    state = DecoderState.allocate(config, pages=blocks, device=device, slots=3, paged_swa=False)
    draft_state = MLAState.allocate(blocks, device, full_indexer=True)
    arena = ScratchArena(device)
    graphs: dict[str, torch.cuda.CUDAGraph] = {}

    try:
        with PreparationSession(device=device, autotune=False) as session:
            meta_prefill = DecoderMetadata.allocate(seq_len, 1, blocks, device, samples=1, swa_blocks=1)
            meta_decode = DecoderMetadata.allocate(1, 1, blocks, device, samples=1, swa_blocks=1)
            feedback_buf = torch.empty((seq_len, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

            prefill_stack = PreparedGlm54Stack(
                weights,
                DecoderScratch.allocate(seq_len, blocks, "prefill", device, shard=shard, sample_rows=1),
                state, meta_prefill, mode="prefill",
                runtime=None, vocabulary_runtime=None, coordinator=None,
                session=session, name="mxfp8_prefill", workspace=arena, feedback=feedback_buf,
            )
            decode_stack = PreparedGlm54Stack(
                weights,
                DecoderScratch.allocate(1, blocks, "decode", device, shard=shard, sample_rows=1),
                state, meta_decode, mode="decode",
                runtime=None, vocabulary_runtime=None, coordinator=None,
                session=session, name="mxfp8_decode", workspace=arena,
            )

            absorb_meta = DraftMetadata(seq_len, 1, blocks, device)
            draft_meta = DraftMetadata(1, 1, blocks, device)
            mtp_absorb = PreparedGlm54MTP(
                weights, draft_state, absorb_meta, mode="prefill",
                session=session, name="mxfp8_mtp_absorb", workspace=arena, cache_only=True,
            )
            mtp_draft = PreparedGlm54MTP(
                weights, draft_state, draft_meta, mode="decode",
                session=session, name="mxfp8_mtp_draft", workspace=arena,
                runtime=None, vocabulary_runtime=None, coordinator=None,
            )

            prefill_stack.functional(session=session)
            decode_stack.functional(session=session)
            mtp_absorb.functional(session=session)
            mtp_draft.functional(session=session)
            arena.finalize()
            arena.freeze()
            arena.release_preparation()
            session.freeze()

            # Warm and capture prefill + decode graphs, checking zero steady-state allocator delta.
            state.clear_for_preparation()
            _populate_single_seq_metadata(meta_prefill, prompt, start_pos=0, block_table=block_table, state_slot=1, paged_swa=False)
            h_prefill_out, l_prefill_out, full_hidden_out, _ = prefill_stack(meta_prefill)
            torch.cuda.synchronize(device)
            g_prefill = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(g_prefill):
                h_prefill_out, l_prefill_out, full_hidden_out, _ = prefill_stack(meta_prefill)
            graphs["prefill"] = g_prefill

            dummy_tok = torch.tensor([10], dtype=torch.int64, device=device)
            _populate_single_seq_metadata(meta_decode, dummy_tok, start_pos=seq_len, block_table=block_table, state_slot=1, paged_swa=False)
            h_dec_out, l_dec_out, _, _ = decode_stack(meta_decode)
            torch.cuda.synchronize(device)
            g_decode = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(g_decode):
                h_dec_out, l_dec_out, _, _ = decode_stack(meta_decode)
            graphs["decode"] = g_decode

            state.clear_for_preparation()
            draft_state.cache.zero_()
            assert draft_state.index is not None
            draft_state.index.cache.zero_()

            _populate_single_seq_metadata(meta_prefill, prompt, start_pos=0, block_table=block_table, state_slot=1, paged_swa=False)
            before = torch.cuda.memory_stats(device)
            g_prefill.replay()
            torch.cuda.synchronize(device)
            after = torch.cuda.memory_stats(device)
            _assert_zero_allocator_delta(before, after, label="mxfp8_prefill")

            ref_h_all, ref_l_all = ref_target.forward(prompt)
            assert h_prefill_out is not None and l_prefill_out is not None and full_hidden_out is not None
            assert torch.isfinite(h_prefill_out).all() and torch.isfinite(l_prefill_out).all()
            assert _cosine_similarity(h_prefill_out, ref_h_all[-1:]) >= 0.985
            assert _cosine_similarity(l_prefill_out, ref_l_all[-1:]) >= 0.985
            assert int(l_prefill_out.argmax().item()) == int(ref_l_all[-1:].argmax().item())

            next_tok = int(ref_l_all[-1:].argmax().item())
            for step in range(2):
                pos = seq_len + step
                tok = torch.tensor([next_tok], dtype=torch.int64, device=device)
                _populate_single_seq_metadata(meta_decode, tok, start_pos=pos, block_table=block_table, state_slot=1, paged_swa=False)
                before = torch.cuda.memory_stats(device)
                g_decode.replay()
                torch.cuda.synchronize(device)
                after = torch.cuda.memory_stats(device)
                _assert_zero_allocator_delta(before, after, label=f"mxfp8_decode{step}")
                ref_hd, ref_ld = ref_target.forward(tok)
                assert h_dec_out is not None and l_dec_out is not None
                assert torch.isfinite(h_dec_out).all() and torch.isfinite(l_dec_out).all()
                assert _cosine_similarity(h_dec_out, ref_hd) >= 0.985
                assert _cosine_similarity(l_dec_out, ref_ld) >= 0.985
                assert int(l_dec_out.argmax().item()) == int(ref_ld.argmax().item())
                next_tok = int(ref_ld.argmax().item())

            # MTP absorb + 2 draft steps with native MXFP8 attention/indexer/experts + NVFP4 eh_proj/draft_head.
            absorb_tokens = torch.zeros((1, seq_len), dtype=torch.int64, device=device)
            absorb_tokens[0, : seq_len - 1].copy_(prompt[1:])
            absorb_hidden = torch.zeros((1, seq_len, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            absorb_hidden[0, : seq_len - 1].copy_(full_hidden_out[:-1])
            state_rows = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int64, device=device)
            absorb_meta.set(
                torch.tensor([0], dtype=torch.int32, device=device),
                torch.tensor([seq_len - 1], dtype=torch.int64, device=device),
                torch.tensor([0], dtype=torch.int64, device=device),
                absorb_tokens,
                absorb_hidden,
                draft_table.unsqueeze(0),
                capacity=seq_len,
                state_rows=state_rows,
            )
            mtp_absorb.absorb(absorb_meta)
            ref_mtp.absorb(prompt[1:], ref_h_all[:-1], torch.arange(0, seq_len - 1, dtype=torch.int64, device=device))

            step0_tok = int(ref_l_all[-1:].argmax().item())
            draft_meta.set(
                torch.tensor([0], dtype=torch.int32, device=device),
                torch.tensor([1], dtype=torch.int64, device=device),
                torch.tensor([seq_len - 1], dtype=torch.int64, device=device),
                torch.tensor([[step0_tok]], dtype=torch.int64, device=device),
                ref_h_all[-1:].unsqueeze(0),
                draft_table.unsqueeze(0),
                capacity=1,
                state_rows=state_rows,
            )
            mtp_h0, mtp_l0, (topk_idx0, topk_len0) = mtp_draft(draft_meta, return_topk=True)
            ref_mtp_h0, ref_mtp_l0, ref_topk0 = ref_mtp.step(
                torch.tensor([step0_tok], dtype=torch.int64, device=device),
                ref_h_all[-1:],
                torch.tensor([seq_len - 1], dtype=torch.int64, device=device),
            )
            assert torch.isfinite(mtp_h0).all() and torch.isfinite(mtp_l0).all()
            assert _cosine_similarity(mtp_h0, ref_mtp_h0) >= 0.985
            assert _cosine_similarity(mtp_l0, ref_mtp_l0) >= 0.98

            step1_tok = int(ref_mtp_l0.argmax().item())
            draft_meta.set(
                torch.tensor([0], dtype=torch.int32, device=device),
                torch.tensor([1], dtype=torch.int64, device=device),
                torch.tensor([seq_len], dtype=torch.int64, device=device),
                torch.tensor([[step1_tok]], dtype=torch.int64, device=device),
                mtp_h0.unsqueeze(0),
                draft_table.unsqueeze(0),
                capacity=1,
                state_rows=state_rows,
            )
            new_slot = draft_meta.indexed.token_slots[0].to(torch.int32)
            idx1 = topk_idx0.clone()
            idx1[0, int(topk_len0[0].item())] = new_slot
            len1 = topk_len0 + 1
            mtp_h1, mtp_l1 = mtp_draft(draft_meta, reuse_topk=(idx1, len1))
            ref_topk1 = torch.cat((ref_topk0, torch.tensor([[seq_len]], dtype=torch.int64, device=device)), dim=1)
            ref_mtp_h1, ref_mtp_l1, _ = ref_mtp.step(
                torch.tensor([step1_tok], dtype=torch.int64, device=device),
                ref_mtp_h0,
                torch.tensor([seq_len], dtype=torch.int64, device=device),
                reuse_topk=ref_topk1,
            )
            assert torch.isfinite(mtp_h1).all() and torch.isfinite(mtp_l1).all()
            assert _cosine_similarity(mtp_h1, ref_mtp_h1) >= 0.98
            assert _cosine_similarity(mtp_l1, ref_mtp_l1) >= 0.975
    finally:
        for g in graphs.values():
            g.reset()
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def test_glm54_indexer_32h_prefill_fused_and_fallback_cuda_graph_replay(monkeypatch) -> None:
    """PreparedGlm54Indexer matches exact physical-slot reference across fused and fallback CUDA graph replay."""
    from b12x.attention.dsa_indexer.reference import paged_decode_logits_reference

    from hyperflare_recipes.recipes.glm54 import indexer as glm54_indexer
    from hyperflare_recipes.recipes.glm54.indexer import (
        IndexMetadata,
        IndexScratch,
        IndexState,
        PreparedGlm54Indexer,
    )
    from hyperflare_recipes.recipes.glm54.model import Glm54Indexer

    device = torch.device("cuda:0")
    rows = 4096
    blocks = 80  # 5,120 tokens (> topk=2048 and > 4,096)
    block_table = _permuted_block_table(blocks, seed=54785, device=device)

    gen = torch.Generator(device="cpu").manual_seed(54785)
    weights = {
        "indexer.wk": (torch.randn((INDEX_HEAD_DIM, HIDDEN_SIZE), generator=gen) * (HIDDEN_SIZE**-0.5))
        .to(torch.bfloat16)
        .to(device),
        "indexer.wq_b": (
            torch.randn((INDEX_NUM_HEADS * INDEX_HEAD_DIM, Q_LORA_RANK), generator=gen) * (Q_LORA_RANK**-0.5)
        )
        .to(torch.bfloat16)
        .to(device),
        "indexer.weights_proj": (torch.randn((INDEX_NUM_HEADS, HIDDEN_SIZE), generator=gen) * (HIDDEN_SIZE**-0.5))
        .to(torch.bfloat16)
        .to(device),
        "indexer.k_norm.weight": torch.ones((INDEX_HEAD_DIM,), dtype=torch.float32, device=device),
        "indexer.k_norm.bias": (torch.randn((INDEX_HEAD_DIM,), generator=gen) * 0.05).to(device),
    }
    config = _make_glm54_config()
    with torch.device("meta"):
        idx_module = Glm54Indexer(config.text_config, layer_idx=0)

    source_all = (torch.randn((rows + 512, HIDDEN_SIZE), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    q_resid_all = (torch.randn((rows + 512, Q_LORA_RANK), generator=gen) * 0.5).to(torch.bfloat16).to(device)

    phys_to_log: dict[int, int] = {}
    for p_i in range(blocks):
        pid = int(block_table[p_i].item())
        for off in range(PAGE_RECORDS):
            phys_to_log[pid * PAGE_RECORDS + off] = p_i * PAGE_RECORDS + off

    def _run_mode(use_fused: bool) -> dict[str, torch.Tensor]:
        monkeypatch.setattr(glm54_indexer, "_supports_32h_prefill_fused", lambda: use_fused)
        state = IndexState.allocate(blocks, device)
        scratch = IndexScratch.allocate(rows, blocks, "prefill", device)
        meta = IndexMetadata.allocate(rows, 1, blocks, device)
        source_buf = torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        q_resid_buf = torch.empty((rows, Q_LORA_RANK), dtype=torch.bfloat16, device=device)
        arena = ScratchArena(device)
        saved_scores: dict[str, torch.Tensor] = {}

        with RecordedPreparationSession(
            device=device,
            checkpoint="glm54-indexer-32h-replay",
            workload_schema=f"glm54-indexer-fused-{int(use_fused)}",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            session.register_scratch(arena)
            op = PreparedGlm54Indexer(
                idx_module,
                weights,
                source_buf,
                q_resid_buf,
                scratch,
                state,
                meta,
                mode="prefill",
                session=session,
                name=f"idx_32h_{int(use_fused)}",
                workspace=arena,
            )
            if use_fused:
                assert len(op.selectors) == 1
                assert op.select_step == rows
            else:
                assert len(op.selectors) == 8
                assert op.select_step == 512

            session.tune()
            arena.release_preparation()

            if use_fused:
                assert op.selectors[0].plan.prepared.state.layout.caps.route == "prefill_fused"
                assert op.selectors[0].plan.prepared.state.layout.layout.route == "prefill_fused"
            else:
                if hasattr(op.selectors[0].plan.prepared.state.layout.caps, "route"):
                    assert all(sel.plan.prepared.state.layout.caps.route == "auto" for sel in op.selectors)
                if hasattr(op.selectors[0].plan.prepared.state.layout.layout, "route"):
                    assert all(sel.plan.prepared.state.layout.layout.route == "packed_contiguous" for sel in op.selectors)

            # Warmup + capture bound forward into a single static CUDA graph.
            meta.block_table[0].copy_(block_table)
            meta.state_slots.fill_(0)
            meta.requests.zero_()
            meta.positions.fill_(-1)
            meta.mrope_positions.fill_(-1)
            meta.token_slots.fill_(-1)
            meta.positions[:64].copy_(torch.arange(64, dtype=torch.int64, device=device))
            meta.mrope_positions[:, :64].copy_(meta.positions[:64].unsqueeze(0).expand(3, -1))
            meta.token_slots[:64].copy_(
                compute_token_slots(
                    meta.positions[:64],
                    block_table.unsqueeze(0),
                    torch.zeros(64, dtype=torch.int32, device=device),
                    page_tokens=PAGE_RECORDS,
                )
            )
            source_buf.copy_(source_all[:rows])
            q_resid_buf.copy_(q_resid_all[:rows])
            op(source_buf, q_resid_buf, meta)
            torch.cuda.synchronize(device)

            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                op(source_buf, q_resid_buf, meta)
            torch.cuda.synchronize(device)
            session.freeze()

            # Reset cache cleanly before verifying 3 dynamic-length / padded-row replays.
            # Note: trial 2 (0..2559) populates prefix keys 0..511 in state.cache, so trial 3
            # (positions 512..4607) exercises chunked continuation across 4,608 visible tokens.
            state.cache.zero_()
            trials = [
                ("all_padded_0", 0, 0, []),
                ("short_padded_300", 0, 300, [0, 1, 63, 150, 299]),
                ("mid_padded_2560", 0, 2560, [0, 511, 512, 2048, 2559]),
                ("full_4096_offset512", 512, 4096, [0, 511, 512, 2047, 3072, 4095]),
            ]
            for label, start_pos, active_rows, sample_rows in trials:
                source_buf.zero_()
                q_resid_buf.zero_()
                meta.positions.fill_(-1)
                meta.mrope_positions.fill_(-1)
                meta.token_slots.fill_(-1)
                if active_rows > 0:
                    source_buf[:active_rows].copy_(source_all[start_pos : start_pos + active_rows])
                    q_resid_buf[:active_rows].copy_(q_resid_all[start_pos : start_pos + active_rows])
                    active_pos = torch.arange(start_pos, start_pos + active_rows, dtype=torch.int64, device=device)
                    meta.positions[:active_rows].copy_(active_pos)
                    meta.mrope_positions[:, :active_rows].copy_(active_pos.unsqueeze(0).expand(3, -1))
                    meta.token_slots[:active_rows].copy_(
                        compute_token_slots(
                            active_pos,
                            block_table.unsqueeze(0),
                            torch.zeros(active_rows, dtype=torch.int32, device=device),
                            page_tokens=PAGE_RECORDS,
                        )
                    )

                graph.replay()
                torch.cuda.synchronize(device)

                # Verify active_width and selected_lengths contracts, including padded rows (position == -1).
                expected_lengths = (meta.positions + 1).clamp_min(0).to(torch.int32)
                assert int(op._active_width.item()) == int(expected_lengths.amax().item())
                assert torch.equal(scratch.selected_lengths, expected_lengths.clamp_max(INDEX_TOPK))
                if active_rows < rows:
                    assert bool((scratch.topk_indices[active_rows:] == -1).all().item()), (
                        f"{label} (fused={use_fused}): padded rows must emit all -1"
                    )

                if not sample_rows:
                    assert int(op._active_width.item()) == 0
                    continue

                # Verify exact physical-slot reference parity on sampled active rows spanning selector slices.
                row_idx = torch.tensor(sample_rows, dtype=torch.long, device=device)
                flat_cache = state.cache.view(state.cache.shape[0], -1)
                ref_logits = paged_decode_logits_reference(
                    q_fp8=scratch.query_fp8[row_idx],
                    weights=scratch.weights[row_idx].to(torch.float32),
                    index_k_cache=flat_cache,
                    real_page_table=block_table.unsqueeze(0).contiguous(),
                    query_row_to_batch=torch.zeros(len(sample_rows), dtype=torch.int32, device=device),
                    seqlens_per_query=expected_lengths[row_idx],
                    page_size=PAGE_RECORDS,
                )
                ref_k = min(INDEX_TOPK, int(ref_logits.shape[1]))
                ref_vals, _ = torch.topk(ref_logits, k=ref_k, dim=1, largest=True, sorted=True)

                trial_sorted = []
                for i, r in enumerate(sample_rows):
                    n_valid = int((ref_vals[i] > -1e30).sum().item())
                    got_i = scratch.topk_indices[r]
                    assert bool((got_i[n_valid:] == -1).all().item())
                    got_valid = got_i[:n_valid]
                    assert bool((got_valid >= 0).all().item())
                    assert got_valid.unique().numel() == n_valid
                    got_log = torch.tensor(
                        [phys_to_log[int(x.item())] for x in got_valid],
                        dtype=torch.long,
                        device=device,
                    )
                    got_ref = ref_logits[i, got_log]
                    assert bool((got_ref > -1e30).all().item())
                    got_s, _ = torch.sort(got_ref, descending=True)
                    exp_s = ref_vals[i, :n_valid]
                    assert (got_s - exp_s).abs().max().item() <= 1e-3, (
                        f"{label} (fused={use_fused}) row={r}: max score err {(got_s - exp_s).abs().max().item():.4g}"
                    )
                    trial_sorted.append(got_s.cpu())
                saved_scores[label] = torch.cat(trial_sorted)
        return saved_scores

    supports_fused = glm54_indexer._supports_32h_prefill_fused()
    fallback_scores = _run_mode(False)
    if supports_fused:
        fused_scores = _run_mode(True)
        for label in fused_scores:
            assert (fused_scores[label] - fallback_scores[label]).abs().max().item() <= 1e-3


def test_glm54_stack_prefill_active_width_computed_once_cuda() -> None:
    """Multi-layer PreparedGlm54Stack computes prefill active_width once across bound graph capture and functional runs."""
    from dataclasses import replace

    from torch.utils._python_dispatch import TorchDispatchMode

    from hyperflare_recipes.recipes.glm54.indexer import compute_active_width

    device = torch.device("cuda:0")
    config = _make_glm54_config()  # _CANONICAL_6L_INDEXERS: 3 full-indexer layers (prelude, loop0, coda)
    weights, _ = _get_cached_bundle(config=config, device=device, base_seed=54786)

    tokens = 256
    blocks = 8
    block_table = _permuted_block_table(blocks, seed=54786, device=device)
    prompt = _random_tokens(tokens, seed=54787, device=device)

    class _StackActiveWidthTrace(TorchDispatchMode):
        def __init__(self, target_aw: torch.Tensor | None = None):
            super().__init__()
            self.target_aw = target_aw
            self.int_amax_count = 0
            self.aw_copy_count = 0
            self.sparse_indexer_active_widths: list[torch.Tensor | None] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else kwargs
            if func is torch.ops.aten.amax.default and args and isinstance(args[0], torch.Tensor):
                if args[0].dtype in (torch.int32, torch.int64):
                    self.int_amax_count += 1
            if (
                self.target_aw is not None
                and func is torch.ops.aten.copy_.default
                and args
                and args[0] is self.target_aw
            ):
                self.aw_copy_count += 1
            if func is torch.ops.flare.sparse_indexer.default:
                self.sparse_indexer_active_widths.append(args[5])
            return func(*args, **kwargs)

    def _fill_chunk(meta: DecoderMetadata, *, start_pos: int, active_rows: int) -> None:
        meta.token_ids.zero_()
        meta.sample_indices.zero_()
        meta.indexed.block_table.fill_(-1)
        meta.indexed.block_table[0].copy_(block_table)
        meta.indexed.swa_block_table.fill_(-1)
        meta.indexed.swa_block_table[0].copy_(block_table)
        meta.indexed.requests.zero_()
        meta.indexed.state_slots.fill_(1 if active_rows > 0 else -1)
        meta.indexed.query_start_loc.zero_()
        meta.indexed.query_start_loc[1] = active_rows
        meta.indexed.num_tokens.fill_(active_rows)
        meta.indexed.num_seqs.fill_(1 if active_rows > 0 else 0)
        meta.indexed.positions.fill_(-1)
        meta.indexed.mrope_positions.fill_(-1)
        meta.indexed.token_slots.fill_(-1)
        meta.indexed.swa_token_slots.fill_(-1)
        if active_rows > 0:
            meta.token_ids[:active_rows].copy_(prompt[:active_rows])
            meta.sample_indices[0] = active_rows - 1
            active_pos = torch.arange(start_pos, start_pos + active_rows, dtype=torch.int64, device=device)
            meta.indexed.positions[:active_rows].copy_(active_pos)
            meta.indexed.mrope_positions[:, :active_rows].copy_(active_pos.unsqueeze(0).expand(3, -1))
            slots = compute_token_slots(
                active_pos,
                block_table.unsqueeze(0),
                torch.zeros(active_rows, dtype=torch.int32, device=device),
                page_tokens=PAGE_RECORDS,
            )
            meta.indexed.token_slots[:active_rows].copy_(slots)
            meta.indexed.swa_token_slots[:active_rows].copy_(slots)

    # 1. Bound multi-layer CUDA graph capture & replay (paged_swa=True supports bound prefill directly).
    state_bound = DecoderState.allocate(config, pages=blocks, device=device, slots=4, paged_swa=True)
    arena_bound = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-stack-active-width-bound",
        workload_schema="glm54-stack-aw-bound",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena_bound)
        meta_bound = DecoderMetadata.allocate(tokens, 1, blocks, device, samples=1, swa_blocks=blocks)
        scratch_bound = DecoderScratch.allocate(
            tokens, blocks, "prefill", device, shard=weights.shard, sample_rows=1
        )
        stack_bound = PreparedGlm54Stack(
            weights,
            scratch_bound,
            state_bound,
            meta_bound,
            mode="prefill",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="prefill_bound_aw",
            workspace=arena_bound,
        )
        full_indexers = [layer.attention.indexer for layer in stack_bound.layers if layer.attention.indexer is not None]
        assert len(full_indexers) == 3
        shared_aw = scratch_bound.mla.index.active_width
        assert shared_aw is not None
        assert stack_bound._index_active_width is shared_aw
        assert stack_bound._use_index_active_width is True
        assert all(op._active_width is shared_aw for op in full_indexers)
        assert all(sel.inputs["active_width"] is shared_aw for op in full_indexers for sel in op.selectors)

        session.tune()
        arena_bound.release_preparation()

        state_bound.clear_for_preparation()
        _fill_chunk(meta_bound, start_pos=0, active_rows=64)
        stack_bound(meta_bound)
        torch.cuda.synchronize(device)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        with _StackActiveWidthTrace(shared_aw) as capture_trace:
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                out_h, out_l, _, _ = stack_bound(meta_bound)
        torch.cuda.synchronize(device)
        session.freeze()

        # Across 3 full-indexer layers (prelude, loop cycle 0, coda), active_width is reduced and copied ONCE.
        assert capture_trace.int_amax_count == 1, (
            f"expected 1 integer amax in bound 3-full-indexer capture, got {capture_trace.int_amax_count}"
        )
        assert capture_trace.aw_copy_count == 1, (
            f"expected 1 active_width copy in bound 3-full-indexer capture, got {capture_trace.aw_copy_count}"
        )

        # Replay changing lengths including an all-padded (-1) chunk -> active_width == 0.
        state_bound.clear_for_preparation()
        for start_pos, active_rows, expected_aw in (
            (0, 64, 64),
            (64, 192, 256),
            (0, 0, 0),
        ):
            _fill_chunk(meta_bound, start_pos=start_pos, active_rows=active_rows)
            graph.replay()
            torch.cuda.synchronize(device)
            assert int(shared_aw.item()) == expected_aw
            assert out_h is not None and out_l is not None
            assert torch.isfinite(out_h).all() and torch.isfinite(out_l).all()

    # 2. Functional multi-layer trace: active_width computed once and shared by all 3 full-indexer layers.
    state_func = DecoderState.allocate(config, pages=blocks, device=device, slots=4, paged_swa=True)
    arena_func = ScratchArena(device)
    with RecordedPreparationSession(
        device=device,
        checkpoint="glm54-stack-active-width-func",
        workload_schema="glm54-stack-aw-func",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        session.register_scratch(arena_func)
        meta_func = DecoderMetadata.allocate(tokens, 1, blocks, device, samples=1, swa_blocks=blocks)
        scratch_func = DecoderScratch.allocate(
            tokens, blocks, "prefill", device, shard=weights.shard, sample_rows=1
        )
        stack_func = PreparedGlm54Stack(
            weights,
            scratch_func,
            state_func,
            meta_func,
            mode="prefill",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="prefill_func_aw",
            workspace=arena_func,
        )
        stack_func.functional(session=session)
        assert stack_func._index_active_width is None
        assert stack_func._use_index_active_width is True
        session.tune()
        arena_func.release_preparation()
        session.freeze()

        state_func.clear_for_preparation()
        for start_pos, active_rows, expected_aw in ((0, 96, 96), (0, 0, 0)):
            _fill_chunk(meta_func, start_pos=start_pos, active_rows=active_rows)
            with _StackActiveWidthTrace() as func_trace:
                h_f, l_f, _, _ = stack_func(meta_func)
            torch.cuda.synchronize(device)
            assert func_trace.int_amax_count == 1, (
                f"expected 1 integer amax in functional 3-full-indexer pass, got {func_trace.int_amax_count}"
            )
            assert len(func_trace.sparse_indexer_active_widths) >= 3
            first_aw = func_trace.sparse_indexer_active_widths[0]
            assert first_aw is not None
            assert all(aw is first_aw for aw in func_trace.sparse_indexer_active_widths)
            assert int(first_aw.item()) == expected_aw
            assert h_f is not None and l_f is not None
            assert torch.isfinite(h_f).all() and torch.isfinite(l_f).all()

        # Precomputed metadata.indexed.active_width (as produced by PreparedBatch.begin): 0 amax inside stack.
        _fill_chunk(meta_func, start_pos=0, active_rows=128)
        precomputed_aw = compute_active_width(meta_func.indexed.positions)
        meta_pre = replace(meta_func, indexed=replace(meta_func.indexed, active_width=precomputed_aw))
        with _StackActiveWidthTrace() as pre_trace:
            h_p, l_p, _, _ = stack_func(meta_pre)
        torch.cuda.synchronize(device)
        assert pre_trace.int_amax_count == 0
        assert len(pre_trace.sparse_indexer_active_widths) >= 3
        assert all(aw is precomputed_aw for aw in pre_trace.sparse_indexer_active_widths)
        assert int(precomputed_aw.item()) == 128
        assert h_p is not None and l_p is not None
        assert torch.isfinite(h_p).all() and torch.isfinite(l_p).all()
