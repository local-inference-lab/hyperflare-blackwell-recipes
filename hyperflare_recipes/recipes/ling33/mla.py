# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Ling-3.3-flash CSA Sparse Multi-Head Latent Attention (MLA) with general DCP."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from b12x.attention import sparse_mla

from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
from hyperflare_recipes.components.collectives import PreparedAllGather
from hyperflare_recipes.components.head_exchange import (
    PreparedLseReduceScatter,
    pack_width,
)
from hyperflare_recipes.components.linear import (
    UnquantizedProjection,
    prepare_projection,
)
from hyperflare_recipes.components.sparse_mla import (
    PreparedGlmNsaLatentCacheWriter,
    PreparedSparseMLA,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena

from .dcp import (
    GROUP,
    POOL_TOPK,
    ContextParallel,
    ContextShards,
    merge_two_attention_lse,
    split_selected_blocks_and_tail,
)
from .indexer import CSAIndexerWeights, PreparedLingCSAIndexer, StepMetadata
from .rotary import BailingRotary, apply_interleaved_rope
from .state import LATENT_RECORD_BYTES, MLAState, shared_decl


def dequantize_glm_nsa_records(raw_records: torch.Tensor) -> torch.Tensor:
    """Dequantize ``[..., 656]`` uint8 GLM_NSA records to ``[..., 576]`` float32 ``[latent(512), rope(64)]``."""
    prefix = raw_records.shape[:-1]
    lat_fp8 = (
        raw_records[..., :512]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .float()
        .view(*prefix, 4, 128)
    )
    lat_scale = raw_records[..., 512:528].contiguous().view(torch.float32).unsqueeze(-1)
    latent = (lat_fp8 * lat_scale).reshape(*prefix, 512)
    rope = (
        raw_records[..., 528:LATENT_RECORD_BYTES]
        .contiguous()
        .view(torch.bfloat16)
        .float()
    )
    return torch.cat((latent, rope), dim=-1)


@weight_container(
    (
        "q_a_proj",
        "q_a_layernorm",
        "q_b_proj",
        "kv_a_proj",
        "kv_a_layernorm",
        "w_kc",
        "w_vc",
        "g_proj",
        "dense",
        "indexer",
    )
)
@dataclass(frozen=True)
class MLALayerWeights:
    """Weights for one Ling-3.3-flash CSA Sparse MLA layer (TP-sharded across heads)."""

    q_a_proj: BlockFP8Weight | torch.Tensor  # [1536, 4096]
    q_a_layernorm: torch.Tensor  # [1536] BF16
    q_b_proj: BlockFP8Weight | torch.Tensor  # [H_local * 192, 1536]
    kv_a_proj: BlockFP8Weight | torch.Tensor  # [640 or 576, 4096]
    kv_a_layernorm: torch.Tensor  # [512] BF16
    w_kc: torch.Tensor  # [H_local, 128, 512] BF16
    w_vc: torch.Tensor  # [H_local, 512, 128] BF16
    g_proj: torch.Tensor | None  # [H_local, 4096] BF16
    dense: BlockFP8Weight | torch.Tensor  # [4096, H_local * 128]
    indexer: CSAIndexerWeights


class PreparedLingMLA:
    """Prepared Ling-3.3-flash CSA Sparse MLA layer.

    Stores packed 656-byte GLM_NSA ``[FP8 latent(512), 4xFP32 scales(16), BF16 k_rope(128)]``
    records in paged ``[pages*4, 64, 656]`` uint8 cache via ``PreparedGlmNsaLatentCacheWriter``.
    Under ``DCP > 1``, gathers absorbed query heads across DCP ranks via
    ``PreparedAllGather`` on ``dcp.heads``, attends all ``H_local * dcp_world``
    heads over this rank's local KV shard with natural-log LSE, and reduces
    partial outputs back to ``H_local`` heads via ``PreparedLseReduceScatter``.
    """

    def __init__(
        self,
        weights: MLALayerWeights,
        source: torch.Tensor,
        state: MLAState,
        metadata: StepMetadata,
        rotary: BailingRotary,
        *,
        mode: str,
        shards: ContextShards,
        dcp: ContextParallel | None = None,
        pool_topk: int = POOL_TOPK,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        kv_lora_rank: int = 512,
        eps: float = 1e-6,
        index_k_norm_eps: float | None = None,
        return_lse: bool | None = None,
        session,
        name: str,
        workspace: ScratchArena | None = None,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(
                f"PreparedLingMLA mode must be 'prefill' or 'decode', got {mode!r}"
            )
        rows, hidden = source.shape
        device = source.device
        local_heads = int(weights.w_kc.shape[0])
        q_lora_rank = int(weights.q_a_layernorm.numel())
        dcp_world = shards.world
        uses_dcp_collectives = (
            dcp is not None and dcp_world > 1 and dcp.heads is not None
        )
        attn_heads = local_heads * dcp_world if uses_dcp_collectives else local_heads

        self.weights = weights
        self.state = state
        self.rotary = rotary
        self.mode = mode
        self.shards = shards
        self.dcp = dcp
        self.heads = local_heads
        self.attn_heads = attn_heads
        self.pool_topk = int(pool_topk)
        self.qk_nope_head_dim = int(qk_nope_head_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(v_head_dim)
        self.kv_lora_rank = int(kv_lora_rank)
        self.eps = float(eps)
        self.softmax_scale = float(self.qk_head_dim) ** -0.5

        kv_proj_out = (
            weights.kv_a_proj.shape[0]
            if isinstance(weights.kv_a_proj, torch.Tensor)
            else weights.kv_a_proj.out_features
        )
        q_a_decl = shared_decl(
            session, "mla.0", (rows, q_lora_rank), torch.bfloat16, device
        )
        q_b_decl = shared_decl(
            session,
            "mla.1",
            (rows, local_heads * self.qk_head_dim),
            torch.bfloat16,
            device,
        )
        kv_a_decl = shared_decl(
            session, "mla.2", (rows, kv_proj_out), torch.bfloat16, device
        )
        dense_in_decl = shared_decl(
            session,
            "mla.3",
            (rows, local_heads * self.v_head_dim),
            torch.bfloat16,
            device,
        )
        out_decl = shared_decl(session, "mla.4", (rows, hidden), torch.bfloat16, device)

        self.q_a_proj = prepare_projection(
            source,
            weights.q_a_proj,
            q_a_decl,
            session=session,
            name=f"{name}.q_a",
            workspace=workspace,
        ).functional(session=session)
        self.q_b_proj = prepare_projection(
            q_a_decl,
            weights.q_b_proj,
            q_b_decl,
            session=session,
            name=f"{name}.q_b",
            workspace=workspace,
        ).functional(session=session)
        self.kv_a_proj = prepare_projection(
            source,
            weights.kv_a_proj,
            kv_a_decl,
            session=session,
            name=f"{name}.kv_a",
            workspace=workspace,
        ).functional(session=session)
        self.g_proj = (
            UnquantizedProjection(
                source,
                weights.g_proj,
                shared_decl(
                    session, "mla.5", (rows, local_heads), torch.bfloat16, device
                ),
                session=session,
                name=f"{name}.g_proj",
            ).functional(session=session)
            if weights.g_proj is not None
            else None
        )
        self.dense = prepare_projection(
            dense_in_decl,
            weights.dense,
            out_decl,
            session=session,
            name=f"{name}.dense",
            workspace=workspace,
        ).functional(session=session)

        self.indexer = PreparedLingCSAIndexer(
            weights.indexer,
            source,
            q_a_decl,
            state.index,
            metadata,
            rotary,
            mode=mode,
            shards=shards,
            dcp=dcp,
            pool_topk=self.pool_topk,
            eps=self.eps if index_k_norm_eps is None else float(index_k_norm_eps),
            session=session,
            name=f"{name}.indexer",
            workspace=workspace,
        )

        latent_decl = shared_decl(
            session, "mla.6", (rows, self.kv_lora_rank), torch.bfloat16, device
        )
        k_rope_decl = shared_decl(
            session, "mla.7", (rows, self.qk_rope_head_dim), torch.bfloat16, device
        )
        slot_decl = shared_decl(session, "mla.8", (rows,), torch.int64, device)
        self.kv_writer = PreparedGlmNsaLatentCacheWriter(
            latent_decl,
            k_rope_decl,
            state.cache,
            slot_decl,
            session=session,
            name=f"{name}.kv_write",
        ).functional(session=session)

        self.max_width = (
            self.pool_topk * GROUP + (GROUP - 1)
            if mode == "decode"
            else self.pool_topk * GROUP
        )
        attn_mode = "decode" if mode == "decode" else "extend"
        effective_return_lse = (
            ((mode == "prefill") or uses_dcp_collectives)
            if return_lse is None
            else bool(return_lse)
        )
        self._return_lse = effective_return_lse
        # PreparedLseReduceScatter requires natural-log LSE (is_lse_base_on_e=True).
        self.lse_scale = (
            "natural"
            if (uses_dcp_collectives or (mode == "decode" and effective_return_lse))
            else "base2"
        )

        q_dim = self.kv_lora_rank + self.qk_rope_head_dim
        q_local_decl = shared_decl(
            session, "mla.9", (rows, local_heads, q_dim), torch.bfloat16, device
        )
        q_abs_decl = shared_decl(
            session, "mla.10", (rows, attn_heads, q_dim), torch.bfloat16, device
        )
        sel_decl = shared_decl(
            session, "mla.sel", (rows, self.max_width), torch.int32, device
        )
        len_decl = shared_decl(session, "mla.11", (rows,), torch.int32, device)
        sel_len_decl = shared_decl(session, "mla.12", (rows,), torch.int32, device)
        attn_out_decl = shared_decl(
            session,
            "mla.13",
            (rows, attn_heads, self.kv_lora_rank),
            torch.bfloat16,
            device,
        )
        lse_decl = (
            shared_decl(session, "mla.14", (rows, attn_heads), torch.float32, device)
            if effective_return_lse
            else None
        )

        caps = sparse_mla.Caps(
            device=device,
            num_q_heads=attn_heads,
            max_q_rows=rows,
            max_width=self.max_width,
            softmax_scale=self.softmax_scale,
            dtype=torch.bfloat16,
            kv_dtype=torch.uint8,
            head_dim=q_dim,
            v_head_dim=self.kv_lora_rank,
            model_type=sparse_mla.ModelType.GLM_NSA,
            cache_record_bytes=LATENT_RECORD_BYTES,
            mode=attn_mode,
            max_batch=rows,
            page_size=64,
            return_lse=effective_return_lse,
            lse_scale=self.lse_scale,
        )
        self.attention = PreparedSparseMLA(
            q_abs_decl,
            state.cache,
            sel_decl,
            len_decl,
            sel_len_decl,
            attn_out_decl,
            lse=lse_decl,
            caps=caps,
            session=session,
            name=f"{name}.mla",
            workspace=workspace,
        ).functional(session=session)

        self.gather_heads = None
        self.combine_heads = None
        self._head_transport_world = dcp_world
        self._head_subgroup_ranks = None
        if uses_dcp_collectives:
            assert dcp is not None
            transport_world = getattr(dcp.heads, "world_size", dcp_world)
            if dcp.remote and transport_world > dcp_world:
                if (
                    dcp.subgroup_ranks is None
                    or dcp.subgroup_ranks.shape != (dcp_world,)
                    or dcp.subgroup_ranks.dtype != torch.int64
                ):
                    raise ValueError(
                        "multi-host subgroup DCP requires a 1D int64 subgroup_ranks tensor"
                    )
                self._head_transport_world = int(transport_world)
                self._head_subgroup_ranks = dcp.subgroup_ranks
                gather_out_decl = shared_decl(
                    session,
                    "mla.10.world",
                    (rows, self._head_transport_world * local_heads * q_dim),
                    torch.bfloat16,
                    device,
                )
            else:
                gather_out_decl = q_abs_decl.view(rows, -1)
            self.gather_heads = PreparedAllGather(
                q_local_decl.view(rows, -1),
                gather_out_decl,
                runtime=dcp.heads,
                session=session,
                coordinator=dcp.coordinator,
                name=f"{name}.gather_heads",
            ).functional(session=session)
            reduced_decl = shared_decl(
                session,
                "mla.15",
                (rows, local_heads, self.kv_lora_rank),
                torch.bfloat16,
                device,
            )
            remote_kwargs: dict = {}
            if dcp.remote:
                pw = pack_width(dcp_world, attn_heads, self.kv_lora_rank)
                remote_kwargs = {
                    "rank": shards.index,
                    "staging": (
                        shared_decl(
                            session, "mla.16", (rows, pw), torch.bfloat16, device
                        ),
                        shared_decl(
                            session,
                            "mla.17",
                            (rows, self._head_transport_world * pw),
                            torch.bfloat16,
                            device,
                        ),
                    ),
                }
                if self._head_subgroup_ranks is not None:
                    remote_kwargs["group_world"] = dcp_world
                    remote_kwargs["subgroup_ranks"] = self._head_subgroup_ranks
            self.combine_heads = PreparedLseReduceScatter(
                attn_out_decl,
                lse_decl,
                reduced_decl,
                runtime=dcp.heads,
                session=session,
                coordinator=dcp.coordinator,
                name=f"{name}.combine_heads",
                **remote_kwargs,
            ).functional(session=session)

    def _write_kv_cache(
        self, latent: torch.Tensor, k_rope: torch.Tensor, metadata: StepMetadata
    ) -> None:
        """Write packed 656-byte GLM_NSA records into rank-local physical paged slots (zero host sync)."""
        slots = self.shards.token_slots(
            metadata.positions, metadata.block_table, requests=metadata.requests
        ).contiguous()
        self.kv_writer(latent.contiguous(), k_rope.contiguous(), slots)

    def __call__(self, source: torch.Tensor, metadata: StepMetadata) -> torch.Tensor:
        rows = source.shape[0]
        cos, sin = self.rotary.cos_sin(metadata.positions, dtype=source.dtype)

        q_lora = F.rms_norm(
            self.q_a_proj(source),
            (self.weights.q_a_layernorm.numel(),),
            self.weights.q_a_layernorm,
            self.eps,
        )
        q_states = self.q_b_proj(q_lora).view(rows, self.heads, self.qk_head_dim)
        q_nope, q_rope = q_states.split(
            (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        q_rope = apply_interleaved_rope(q_rope, cos, sin)

        kv_raw = self.kv_a_proj(source)[:, : self.kv_lora_rank + self.qk_rope_head_dim]
        k_pass, k_rope = kv_raw.split(
            (self.kv_lora_rank, self.qk_rope_head_dim), dim=-1
        )
        latent = F.rms_norm(
            k_pass.contiguous(),
            (self.weights.kv_a_layernorm.numel(),),
            self.weights.kv_a_layernorm,
            self.eps,
        )
        k_rope = apply_interleaved_rope(k_rope.unsqueeze(1), cos, sin).squeeze(1)

        self._write_kv_cache(latent, k_rope, metadata)

        # Absorb q_nope via w_kc [H_local, 128, 512] -> [T, H_local, 512].
        q_absorbed = torch.einsum("thd,hdr->thr", q_nope, self.weights.w_kc)
        query = torch.cat((q_absorbed, q_rope), dim=-1).contiguous()
        if self.gather_heads is not None:
            gathered_q = self.gather_heads(query.view(rows, -1))
            if self._head_subgroup_ranks is not None:
                gathered_q = (
                    gathered_q.view(
                        rows,
                        self._head_transport_world,
                        self.heads,
                        self.kv_lora_rank + self.qk_rope_head_dim,
                    )
                    .index_select(1, self._head_subgroup_ranks)
                    .reshape(
                        rows,
                        self.attn_heads,
                        self.kv_lora_rank + self.qk_rope_head_dim,
                    )
                )
            else:
                gathered_q = gathered_q.view(
                    rows, self.attn_heads, self.kv_lora_rank + self.qk_rope_head_dim
                )
            query = gathered_q

        local_lengths = self.shards.local_tokens(
            (metadata.positions + 1).clamp_min(0)
        ).to(torch.int32)
        local_lengths = torch.where(metadata.positions >= 0, local_lengths, 0)

        lse_base2 = self.lse_scale == "base2"
        if self.mode == "prefill":
            selected_pools = self.indexer.select_pools(
                source, q_lora, cos, sin, metadata
            )
            blk_slots, blk_counts, tail_slots, tail_valid = (
                split_selected_blocks_and_tail(
                    selected_pools,
                    metadata.positions,
                    metadata.block_table,
                    self.shards,
                    pool_topk=self.pool_topk,
                    requests=metadata.requests,
                )
            )
            blk_out, blk_lse = self.attention(
                query, blk_slots, local_lengths, blk_counts
            )
            has_blk = (blk_counts > 0)[:, None]
            blk_lse = torch.where(
                has_blk, blk_lse, torch.full_like(blk_lse, float("-inf"))
            )

            flat_cache = self.state.cache.view(-1, LATENT_RECORD_BYTES)
            safe_tail = tail_slots.clamp_min(0).long()
            tail_kv = dequantize_glm_nsa_records(flat_cache[safe_tail])  # [T, 3, 576]
            tail_kv = torch.where(tail_valid.unsqueeze(-1), tail_kv, 0.0)
            tail_logits = (
                torch.einsum("thd,tkd->thk", query.float(), tail_kv)
                * self.softmax_scale
            )
            tail_logits = tail_logits.masked_fill(
                ~tail_valid[:, None, :], float("-inf")
            )
            tail_pos_inf = torch.isposinf(tail_logits) & tail_valid[:, None, :]
            has_pos_inf = tail_pos_inf.any(dim=-1, keepdim=True)
            tail_max = tail_logits.max(dim=-1, keepdim=True).values
            tail_has = torch.isfinite(tail_max)
            tail_safe_max = torch.where(tail_has, tail_max, torch.zeros_like(tail_max))
            tail_exp = torch.where(
                has_pos_inf,
                tail_pos_inf.to(tail_logits.dtype),
                torch.where(
                    tail_valid[:, None, :] & tail_has,
                    torch.exp(tail_logits - tail_safe_max),
                    0.0,
                ),
            )
            tail_sum = tail_exp.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            tail_probs = tail_exp / tail_sum
            tail_out = torch.einsum(
                "thk,tkd->thd", tail_probs, tail_kv[..., : self.kv_lora_rank]
            ).to(query.dtype)
            tail_lse_nat = torch.where(
                has_pos_inf.squeeze(-1),
                float("inf"),
                torch.where(
                    tail_has.squeeze(-1),
                    tail_safe_max.squeeze(-1) + torch.log(tail_sum.squeeze(-1)),
                    float("-inf"),
                ),
            )
            tail_lse = tail_lse_nat / math.log(2.0) if lse_base2 else tail_lse_nat

            merged_out, merged_lse = merge_two_attention_lse(
                blk_out, blk_lse, tail_out, tail_lse, lse_base2=lse_base2
            )
            if self.combine_heads is not None:
                context = self.combine_heads(merged_out, merged_lse)
            else:
                context = merged_out
        else:
            selected_slots, selected_lengths = self.indexer(
                source, q_lora, cos, sin, metadata
            )
            attended = self.attention(
                query, selected_slots, local_lengths, selected_lengths
            )
            if self.combine_heads is not None:
                partial_out, partial_lse = attended
                context = self.combine_heads(partial_out, partial_lse)
            elif self._return_lse:
                context, _ = attended
            else:
                context = attended

        # Expand context [T, H_local, 512] via w_vc [H_local, 512, 128] -> [T, H_local, 128].
        attn_out = torch.einsum("thr,hrd->thd", context, self.weights.w_vc)

        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(source).float()).to(source.dtype)
            attn_out = attn_out * gate.unsqueeze(-1)

        return self.dense(attn_out.reshape(rows, self.heads * self.v_head_dim))
