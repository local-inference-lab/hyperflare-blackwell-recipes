# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ling-3.3-flash DSpark 3-layer BF16 SWA-MLA + 128-expert MoE + Markov + confidence drafter.

Matches ``inclusionAI/Ling-3.3-flash-dspark`` (``LingV3ForCausalLMDSparkMLA``,
``dspark_bundle_format = "namespaced_safetensors"``):
  - ``dspark.target_proj.weight`` ``[4096, 12288]`` + ``dspark.target_norm.weight`` ``[4096]``
    fuse hidden states tapped from target CSA layers ``[55, 63, 71]``.
  - 3 BF16 SWA (``swa_window_size = 2048``) MLA layers with head-wise ``g_proj``,
    ``kv_b_proj`` ``[16384, 512]`` split into absorbed ``w_kc [H_local, 128, 512]`` and
    ``w_vc [H_local, 512, 128]``, and 128-expert BF16 MoE (``top_k = 4``,
    ``n_group = 8``, ``topk_group = 4``) + 1 TP-sharded BF16 shared expert.
  - ``dspark.final_layernorm.weight`` ``[4096]`` precedes shared target ``lm_head``.
  - Low-rank Markov transition head: ``dspark.markov_head.markov_w1.weight`` ``[V, 256]``
    (token embedding lookup) and ``dspark.markov_head.markov_w2.weight`` ``[V_local, 256]``
    (vocabulary-sharded logit transition residual added to ``lm_head`` logits).
  - Pre-norm Markov-augmented confidence head: ``dspark.confidence_head.proj.weight``
    ``[1, 4352]`` + ``bias`` ``[1]`` consuming ``cat([pre_norm_hidden, markov_feat])``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import (
    PreparedAllGather,
    PreparedAllReduce,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import (
    active_core_storage,
    persistent_cat,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena

from .config import DSparkConfig
from .moe import (
    BF16ExpertsWeights,
    DenseMLPWeights,
    MoELayerWeights,
    PreparedLingMoE,
)
from .rotary import BailingRotary, apply_interleaved_rope
from .state import DSparkState, shared_decl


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
    )
)
@dataclass(frozen=True)
class DSparkAttentionWeights:
    """TP-sharded BF16 SWA MLA weights for one DSpark draft layer."""

    q_a_proj: torch.Tensor  # [1536, 4096]
    q_a_layernorm: torch.Tensor  # [1536]
    q_b_proj: torch.Tensor  # [H_local * 192, 1536]
    kv_a_proj: torch.Tensor  # [576, 4096]
    kv_a_layernorm: torch.Tensor  # [512]
    w_kc: torch.Tensor  # [H_local, 128, 512]
    w_vc: torch.Tensor  # [H_local, 512, 128]
    g_proj: torch.Tensor  # [H_local, 4096]
    dense: torch.Tensor  # [4096, H_local * 128]


@weight_container(("input_layernorm", "post_attention_layernorm", "attention", "mlp"))
@dataclass(frozen=True)
class DSparkLayerWeights:
    """One BF16 SWA-MLA + 128-expert MoE + shared-expert layer of the DSpark drafter."""

    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    attention: DSparkAttentionWeights
    mlp: MoELayerWeights


_SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _read_safetensors_shard(path: Path, shard_name: str):
    import hashlib
    import json
    import math
    import struct
    from ignition.preparation.checkpoint import (
        CheckpointError,
        ShardMetadata,
        TensorMetadata,
    )

    size = path.stat().st_size
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise CheckpointError(f"{shard_name}: truncated safetensors header")
        header_len = struct.unpack("<Q", raw_len)[0]
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise CheckpointError(f"{shard_name}: truncated safetensors metadata")
    data_start = 8 + header_len
    header = json.loads(raw_header.decode("utf-8"))
    tensors: dict[str, TensorMetadata] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        shape = tuple(int(d) for d in entry["shape"])
        dtype = str(entry["dtype"])
        start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        nbytes = math.prod(shape) * _SAFETENSORS_DTYPE_BYTES[dtype]
        if end - start != nbytes or data_start + end > size:
            raise CheckpointError(f"{shard_name}: invalid byte range for {name}")
        tensors[name] = TensorMetadata(
            name, shard_name, data_start + start, nbytes, shape, dtype
        )
    meta = ShardMetadata(
        shard_name,
        size,
        header_len,
        hashlib.sha256(raw_header).hexdigest(),
        len(tensors),
    )
    return meta, tensors


def _inspect_dspark_checkpoint(root: Path):
    """Inspect ``draft_model.safetensors.index.json``, ``draft_model.safetensors``, or standard HF checkpoints using public Ignition APIs."""
    import json
    from types import MappingProxyType
    from ignition.preparation.checkpoint import (
        IndexedCheckpoint,
        parse_safetensors_index,
    )

    draft_index = root / "draft_model.safetensors.index.json"
    if draft_index.is_file():
        index_obj = json.loads(draft_index.read_text())
        _, shard_names = parse_safetensors_index(
            index_obj,
            "draft_model.safetensors.index.json",
            require_shards=True,
        )
        weight_map = index_obj["weight_map"]
        shards = []
        tensors = {}
        for shard_name in shard_names:
            shard_meta, shard_tensors = _read_safetensors_shard(
                root / shard_name, shard_name
            )
            shards.append(shard_meta)
            for tname, tmeta in shard_tensors.items():
                if weight_map.get(tname) == shard_name:
                    tensors[tname] = tmeta
        return IndexedCheckpoint(root, MappingProxyType(tensors), tuple(shards))
    draft_single = root / "draft_model.safetensors"
    if draft_single.is_file():
        shard_meta, shard_tensors = _read_safetensors_shard(
            draft_single, draft_single.name
        )
        return IndexedCheckpoint(root, MappingProxyType(shard_tensors), (shard_meta,))
    return inspect_indexed_checkpoint(root)


@weight_container(
    (
        "target_proj",
        "target_norm",
        "final_layernorm",
        "markov_w1",
        "markov_w2",
        "confidence_proj_weight",
        "confidence_proj_bias",
        "layers",
    )
)
@dataclass(frozen=True)
class DSparkWeights:
    """Complete weights of ``inclusionAI/Ling-3.3-flash-dspark`` (reuses target embedding & lm_head)."""

    config: DSparkConfig
    target_proj: torch.Tensor  # [4096, 12288] BF16
    target_norm: torch.Tensor  # [4096] BF16
    final_layernorm: torch.Tensor  # [4096] BF16
    markov_w1: torch.Tensor  # [V, 256] BF16 (replicated embedding table)
    markov_w2: torch.Tensor  # [V_local, 256] BF16 (vocabulary-sharded projection)
    confidence_proj_weight: torch.Tensor  # [1, 4352] or [1, 4096] BF16
    confidence_proj_bias: torch.Tensor | None  # [1] BF16
    layers: tuple[DSparkLayerWeights, ...]

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        config: DSparkConfig,
        shard: TensorParallelShard,
        device: torch.device | str,
    ) -> DSparkWeights:
        """Load ``inclusionAI/Ling-3.3-flash-dspark`` from indexed or single-file safetensors."""
        device = torch.device(device)
        from .weights import _CheckpointReader

        root = Path(snapshot).expanduser().absolute()
        manifest = _inspect_dspark_checkpoint(root)

        world = shard.world_size
        heads_total = config.num_attention_heads
        if heads_total % world != 0:
            raise ValueError(
                f"DSpark num_attention_heads={heads_total} not divisible by world_size={world}"
            )
        h_local = heads_total // world
        h_start = shard.rank * h_local
        h_end = h_start + h_local
        e_total = config.num_experts
        if e_total % world != 0:
            raise ValueError(
                f"DSpark num_experts={e_total} not divisible by world_size={world}"
            )
        e_local = e_total // world
        e_start = shard.rank * e_local

        shared_total = (
            config.moe_shared_expert_intermediate_size * config.num_shared_experts
        )
        if shared_total > 0 and shared_total % world != 0:
            raise ValueError(
                f"DSpark shared_expert intermediate={shared_total} not divisible by world_size={world}"
            )
        sh_local = shared_total // world
        sh_r0, sh_r1 = shard.rank * sh_local, (shard.rank + 1) * sh_local

        qk_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        kv_head_dim = config.qk_nope_head_dim + config.v_head_dim
        v0, v1 = shard.padded_partition(config.vocab_size, alignment=64)
        v_local = v1 - v0

        with _CheckpointReader(manifest, device) as loader:

            def _load_full(
                key: str, *, dtype: torch.dtype | None = None
            ) -> torch.Tensor:
                with transient_storage_context(active_core_storage()):
                    t = loader.load(key)
                    if dtype is not None:
                        t = t.to(dtype)
                return persistent_copy(t.contiguous())

            def _load_rows(key: str, start: int, end: int) -> torch.Tensor:
                with transient_storage_context(active_core_storage()):
                    t = loader.load_rows(key, start, end).to(torch.bfloat16)
                return persistent_copy(t.contiguous())

            def _load_cols(key: str, start: int, end: int) -> torch.Tensor:
                with transient_storage_context(active_core_storage()):
                    t = loader.load_cols(key, start, end).to(torch.bfloat16)
                return persistent_copy(t.contiguous())

            target_proj = _load_full("dspark.target_proj.weight", dtype=torch.bfloat16)
            target_norm = _load_full("dspark.target_norm.weight", dtype=torch.bfloat16)
            final_layernorm = _load_full(
                "dspark.final_layernorm.weight", dtype=torch.bfloat16
            )
            markov_w1 = _load_full(
                "dspark.markov_head.markov_w1.weight", dtype=torch.bfloat16
            )
            with transient_storage_context(active_core_storage()):
                raw_w2 = loader.load_rows(
                    "dspark.markov_head.markov_w2.weight",
                    v0,
                    min(v1, config.vocab_size),
                ).to(torch.bfloat16)
            markov_w2 = persistent_zeros(
                (v_local, raw_w2.shape[1]), torch.bfloat16, device
            )
            markov_w2[: raw_w2.shape[0]].copy_(raw_w2)
            del raw_w2

            conf_w = _load_full(
                "dspark.confidence_head.proj.weight", dtype=torch.bfloat16
            )
            conf_b = (
                _load_full("dspark.confidence_head.proj.bias", dtype=torch.bfloat16)
                if loader.has("dspark.confidence_head.proj.bias")
                else None
            )

            layers: list[DSparkLayerWeights] = []
            for idx in range(config.num_hidden_layers):
                p = f"dspark.layers.{idx}"
                attn_p = f"{p}.attention"
                with transient_storage_context(active_core_storage()):
                    kv_b = loader.load_rows(
                        f"{attn_p}.kv_b_proj.weight",
                        h_start * kv_head_dim,
                        h_end * kv_head_dim,
                    ).to(torch.bfloat16)
                    kv_b_view = kv_b.view(h_local, kv_head_dim, config.kv_lora_rank)
                    w_kc_tmp = kv_b_view[:, : config.qk_nope_head_dim, :].contiguous()
                    w_vc_tmp = (
                        kv_b_view[:, config.qk_nope_head_dim :, :]
                        .transpose(1, 2)
                        .contiguous()
                    )
                w_kc = persistent_copy(w_kc_tmp)
                w_vc = persistent_copy(w_vc_tmp)

                attn = DSparkAttentionWeights(
                    q_a_proj=_load_full(
                        f"{attn_p}.q_a_proj.weight", dtype=torch.bfloat16
                    ),
                    q_a_layernorm=_load_full(
                        f"{attn_p}.q_a_layernorm.weight", dtype=torch.bfloat16
                    ),
                    q_b_proj=_load_rows(
                        f"{attn_p}.q_b_proj.weight",
                        h_start * qk_dim,
                        h_end * qk_dim,
                    ),
                    kv_a_proj=_load_full(
                        f"{attn_p}.kv_a_proj_with_mqa.weight", dtype=torch.bfloat16
                    ),
                    kv_a_layernorm=_load_full(
                        f"{attn_p}.kv_a_layernorm.weight", dtype=torch.bfloat16
                    ),
                    w_kc=w_kc,
                    w_vc=w_vc,
                    g_proj=_load_rows(f"{attn_p}.g_proj.weight", h_start, h_end),
                    dense=_load_cols(
                        f"{attn_p}.dense.weight",
                        h_start * config.v_head_dim,
                        h_end * config.v_head_dim,
                    ),
                )

                mlp_p = f"{p}.mlp"
                router_w = _load_full(f"{mlp_p}.gate.weight", dtype=torch.bfloat16)
                expert_bias = (
                    _load_full(f"{mlp_p}.gate.expert_bias", dtype=torch.float32)
                    if loader.has(f"{mlp_p}.gate.expert_bias")
                    else None
                )
                shared_expert: DenseMLPWeights | None = None
                if loader.has(f"{mlp_p}.shared_experts.gate_proj.weight"):
                    with transient_storage_context(active_core_storage()):
                        sg = loader.load_rows(
                            f"{mlp_p}.shared_experts.gate_proj.weight", sh_r0, sh_r1
                        ).to(torch.bfloat16)
                        su = loader.load_rows(
                            f"{mlp_p}.shared_experts.up_proj.weight", sh_r0, sh_r1
                        ).to(torch.bfloat16)
                    shared_expert = DenseMLPWeights(
                        gate_up_proj=persistent_cat((sg, su), dim=0),
                        down_proj=_load_cols(
                            f"{mlp_p}.shared_experts.down_proj.weight", sh_r0, sh_r1
                        ),
                    )

                inter = config.moe_intermediate_size
                hidden = config.hidden_size
                w1_all = persistent_empty(
                    (e_local, 2 * inter, hidden), torch.bfloat16, device
                )
                w2_all = persistent_empty(
                    (e_local, hidden, inter), torch.bfloat16, device
                )
                for local_e in range(e_local):
                    ge = e_start + local_e
                    ep = f"{mlp_p}.experts.{ge}"
                    with transient_storage_context(active_core_storage()):
                        g = loader.load(f"{ep}.gate_proj.weight").to(torch.bfloat16)
                        u = loader.load(f"{ep}.up_proj.weight").to(torch.bfloat16)
                        d = loader.load(f"{ep}.down_proj.weight").to(torch.bfloat16)
                    w1_all[local_e, :inter].copy_(g)
                    w1_all[local_e, inter:].copy_(u)
                    w2_all[local_e].copy_(d)

                mlp = MoELayerWeights(
                    router_weight=router_w,
                    expert_bias=expert_bias,
                    experts=BF16ExpertsWeights(
                        w1_weight=w1_all,
                        w2_weight=w2_all,
                        expert_offset=e_start,
                        total_experts=e_total,
                    ),
                    shared_expert=shared_expert,
                )
                layers.append(
                    DSparkLayerWeights(
                        input_layernorm=_load_full(
                            f"{p}.input_layernorm.weight", dtype=torch.bfloat16
                        ),
                        post_attention_layernorm=_load_full(
                            f"{p}.post_attention_layernorm.weight", dtype=torch.bfloat16
                        ),
                        attention=attn,
                        mlp=mlp,
                    )
                )

        return cls(
            config=config,
            target_proj=target_proj,
            target_norm=target_norm,
            final_layernorm=final_layernorm,
            markov_w1=markov_w1,
            markov_w2=markov_w2,
            confidence_proj_weight=conf_w,
            confidence_proj_bias=conf_b,
            layers=tuple(layers),
        )


def _swa_ring_attention(
    query: torch.Tensor,
    ring_kv: torch.Tensor,
    ring_valid: torch.Tensor,
    kv_cur: torch.Tensor,
    *,
    softmax_scale: float,
    kv_lora_rank: int = 512,
) -> torch.Tensor:
    """Zero-branch, CUDA-graph-safe SWA attention over ``[SWA, 576]`` ring history + ``[B, 576]`` draft block."""
    block_len = kv_cur.shape[0]
    all_kv = torch.cat((ring_kv, kv_cur), dim=0)
    all_valid = torch.cat(
        (
            ring_valid,
            torch.ones((block_len,), dtype=torch.bool, device=query.device),
        ),
        dim=0,
    )
    scores = torch.einsum("bhd,kd->bhk", query.float(), all_kv.float()) * softmax_scale
    scores = scores.masked_fill(~all_valid[None, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bhk,kd->bhd", probs, all_kv[:, :kv_lora_rank].float()).to(
        query.dtype
    )


class PreparedDSparkLayer:
    """One prepared BF16 SWA-MLA + 128-expert MoE + shared-expert layer for the DSpark drafter."""

    def __init__(
        self,
        weights: DSparkLayerWeights,
        config: DSparkConfig,
        source: torch.Tensor,
        rotary: BailingRotary,
        *,
        collective=None,
        coordinator=None,
        session,
        name: str,
        workspace: ScratchArena | None = None,
    ) -> None:
        rows, hidden = source.shape
        device = source.device
        attn = weights.attention
        heads = int(attn.w_kc.shape[0])
        q_lora_rank = int(attn.q_a_layernorm.numel())
        qk_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        kv_dim = config.kv_lora_rank + config.qk_rope_head_dim

        self.weights = weights
        self.config = config
        self.rotary = rotary
        self.heads = heads
        self.softmax_scale = float(qk_dim) ** -0.5

        q_a_decl = shared_decl(
            session, "dspark.0", (rows, q_lora_rank), torch.bfloat16, device
        )
        q_b_decl = shared_decl(
            session, "dspark.1", (rows, heads * qk_dim), torch.bfloat16, device
        )
        kv_a_decl = shared_decl(
            session, "dspark.2", (rows, kv_dim), torch.bfloat16, device
        )
        g_decl = shared_decl(session, "dspark.3", (rows, heads), torch.bfloat16, device)
        dense_in_decl = shared_decl(
            session,
            "dspark.4",
            (rows, heads * config.v_head_dim),
            torch.bfloat16,
            device,
        )
        out_decl = shared_decl(
            session, "dspark.5", (rows, hidden), torch.bfloat16, device
        )

        self.q_a_proj = UnquantizedProjection(
            source, attn.q_a_proj, q_a_decl, session=session, name=f"{name}.q_a"
        ).functional(session=session)
        self.q_b_proj = UnquantizedProjection(
            q_a_decl, attn.q_b_proj, q_b_decl, session=session, name=f"{name}.q_b"
        ).functional(session=session)
        self.kv_a_proj = UnquantizedProjection(
            source, attn.kv_a_proj, kv_a_decl, session=session, name=f"{name}.kv_a"
        ).functional(session=session)
        self.g_proj = UnquantizedProjection(
            source, attn.g_proj, g_decl, session=session, name=f"{name}.g"
        ).functional(session=session)
        self.dense = UnquantizedProjection(
            dense_in_decl, attn.dense, out_decl, session=session, name=f"{name}.dense"
        ).functional(session=session)

        self.mlp = PreparedLingMoE(
            weights.mlp,
            source,
            num_experts_per_tok=config.num_experts_per_tok,
            n_group=config.n_group,
            topk_group=config.topk_group,
            routed_scaling_factor=config.routed_scaling_factor,
            norm_topk_prob=config.norm_topk_prob,
            expert_swiglu_limit=None,
            shared_swiglu_limit=None,
            session=session,
            name=f"{name}.mlp",
            workspace=workspace,
        )

        self.attn_reduce = None
        self.mlp_reduce = None
        if collective is not None and getattr(collective, "world_size", 1) > 1:
            self.attn_reduce = PreparedAllReduce(
                out_decl,
                out_decl,
                runtime=collective,
                session=session,
                coordinator=coordinator,
                name=f"{name}.attn_reduce",
            ).functional(session=session)
            self.mlp_reduce = PreparedAllReduce(
                out_decl,
                out_decl,
                runtime=collective,
                session=session,
                coordinator=coordinator,
                name=f"{name}.mlp_reduce",
            ).functional(session=session)

    def __call__(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ring_kv: torch.Tensor,
        ring_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one SWA-MLA + MoE draft layer; returns ``(hidden_out [B, H], kv_cur [B, 576])``."""
        rows = hidden.shape[0]
        cfg = self.config
        attn = self.weights.attention
        normed = F.rms_norm(
            hidden,
            (self.weights.input_layernorm.numel(),),
            self.weights.input_layernorm,
            cfg.rms_norm_eps,
        )
        q_lora = F.rms_norm(
            self.q_a_proj(normed),
            (attn.q_a_layernorm.numel(),),
            attn.q_a_layernorm,
            cfg.rms_norm_eps,
        )
        q_states = self.q_b_proj(q_lora).view(
            rows, self.heads, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        )
        q_nope, q_rope = q_states.split(
            (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim), dim=-1
        )
        q_rope = apply_interleaved_rope(q_rope, cos, sin)
        q_abs = torch.einsum("bhd,hdr->bhr", q_nope, attn.w_kc)
        query = torch.cat((q_abs, q_rope), dim=-1).contiguous()

        kv_raw = self.kv_a_proj(normed)
        k_pass, k_rope = kv_raw.split((cfg.kv_lora_rank, cfg.qk_rope_head_dim), dim=-1)
        latent = F.rms_norm(
            k_pass.contiguous(),
            (attn.kv_a_layernorm.numel(),),
            attn.kv_a_layernorm,
            cfg.rms_norm_eps,
        )
        k_rope = apply_interleaved_rope(k_rope.unsqueeze(1), cos, sin).squeeze(1)
        kv_cur = torch.cat((latent, k_rope), dim=-1).contiguous()

        context = _swa_ring_attention(
            query,
            ring_kv,
            ring_valid,
            kv_cur,
            softmax_scale=self.softmax_scale,
            kv_lora_rank=cfg.kv_lora_rank,
        )
        out = torch.einsum("bhr,hrd->bhd", context, attn.w_vc)
        gate = torch.sigmoid(self.g_proj(normed).float()).to(normed.dtype)
        out = out * gate.unsqueeze(-1)
        attn_out = self.dense(out.reshape(rows, self.heads * cfg.v_head_dim))
        if self.attn_reduce is not None:
            attn_out = self.attn_reduce(attn_out)
        hidden = hidden + attn_out

        post = F.rms_norm(
            hidden,
            (self.weights.post_attention_layernorm.numel(),),
            self.weights.post_attention_layernorm,
            cfg.rms_norm_eps,
        )
        mlp_out = self.mlp(post)
        if self.mlp_reduce is not None:
            mlp_out = self.mlp_reduce(mlp_out)
        return hidden + mlp_out, kv_cur


class PreparedDSparkModel:
    """Prepared Ling-3.3-flash DSpark drafter reusing target embedding, lm_head, and TP collectives."""

    def __init__(
        self,
        weights: DSparkWeights,
        target_embedding: torch.Tensor,
        target_lm_head: torch.Tensor,
        rotary: BailingRotary,
        *,
        block_size: int = 5,
        collective=None,
        vocabulary_collective=None,
        coordinator=None,
        session,
        name: str = "dspark",
        workspace: ScratchArena | None = None,
    ) -> None:
        device = target_embedding.device
        hidden = weights.config.hidden_size
        markov_rank = int(weights.markov_w1.shape[1])
        local_vocab = int(target_lm_head.shape[0])

        self.weights = weights
        self.config = weights.config
        self.target_embedding = target_embedding
        self.target_lm_head = target_lm_head
        self.rotary = rotary
        self.block_size = int(block_size)

        src_decl = shared_decl(
            session, "dspark.6", (self.block_size, hidden), torch.bfloat16, device
        )
        tapped_decl = shared_decl(
            session,
            "dspark.7",
            (1, weights.target_proj.shape[1]),
            torch.bfloat16,
            device,
        )
        fused_decl = shared_decl(
            session, "dspark.8", (1, hidden), torch.bfloat16, device
        )
        markov_feat_decl = shared_decl(
            session, "dspark.9", (self.block_size, markov_rank), torch.bfloat16, device
        )
        local_logits_decl = shared_decl(
            session, "dspark.10", (self.block_size, local_vocab), torch.bfloat16, device
        )

        self.target_proj = UnquantizedProjection(
            tapped_decl,
            weights.target_proj,
            fused_decl,
            session=session,
            name=f"{name}.target_proj",
        ).functional(session=session)
        self.lm_head_local = UnquantizedProjection(
            src_decl,
            target_lm_head,
            local_logits_decl,
            session=session,
            name=f"{name}.lm_head",
        ).functional(session=session)
        self.markov_w2_local = UnquantizedProjection(
            markov_feat_decl,
            weights.markov_w2,
            local_logits_decl,
            session=session,
            name=f"{name}.markov_w2",
        ).functional(session=session)

        world = (
            1
            if vocabulary_collective is None
            else getattr(vocabulary_collective, "world_size", 1)
        )
        self.logits_gather = None
        if vocabulary_collective is not None and world > 1:
            full_logits_decl = shared_decl(
                session,
                "dspark.11",
                (self.block_size, local_vocab * world),
                torch.bfloat16,
                device,
            )
            self.logits_gather = PreparedAllGather(
                local_logits_decl,
                full_logits_decl,
                runtime=vocabulary_collective,
                session=session,
                coordinator=coordinator,
                name=f"{name}.logits_gather",
            ).functional(session=session)

        self.layers = tuple(
            PreparedDSparkLayer(
                layer_w,
                weights.config,
                src_decl,
                rotary,
                collective=collective,
                coordinator=coordinator,
                session=session,
                name=f"{name}.layer{i}",
                workspace=workspace,
            )
            for i, layer_w in enumerate(weights.layers)
        )

    def fuse_target_hidden(
        self, tapped_hidden: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Fuse tapped hidden states from target CSA layers ``[55, 63, 71]`` via ``target_norm(target_proj(cat))``."""
        cat = torch.cat(tapped_hidden, dim=-1)
        projected = self.target_proj(cat)
        return F.rms_norm(
            projected,
            (self.weights.target_norm.numel(),),
            self.weights.target_norm,
            self.config.rms_norm_eps,
        )

    def commit_accepted(
        self,
        state: DSparkState,
        slot: int | torch.Tensor,
        accepted_kv: tuple[torch.Tensor, ...],
        start_pos: int | torch.Tensor,
    ) -> None:
        """Commit accepted target/draft KV latent records into the per-sequence SWA ring buffer."""
        window = state.swa_latent.shape[2]
        n = accepted_kv[0].shape[0]
        offsets = torch.arange(n, dtype=torch.int64, device=accepted_kv[0].device)
        ring_idx = (offsets + start_pos) % window
        for layer_idx, kv in enumerate(accepted_kv):
            state.swa_latent[slot, layer_idx, ring_idx] = kv

    def draft_step(
        self,
        block_token_ids: torch.Tensor,
        positions: torch.Tensor,
        fused_target_hidden: torch.Tensor,
        state: DSparkState,
        slot: int,
        ring_len: int | torch.Tensor,
        *,
        prev_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """Execute one zero-branch DSpark draft forward on ``block_size`` tokens (1 anchor + 4 masked).

        Returns ``(logits [B, V], confidence [B], hidden_out [B, H], kv_records_per_layer)``.
        """
        device = block_token_ids.device
        window = state.swa_latent.shape[2]
        ring_idx = torch.arange(window, dtype=torch.int64, device=device)
        ring_valid = ring_idx < ring_len

        hidden = F.embedding(block_token_ids.long(), self.target_embedding)
        anchor_pad = torch.zeros(
            (hidden.shape[0] - 1, hidden.shape[1]),
            dtype=hidden.dtype,
            device=device,
        )
        anchor_delta = torch.cat(
            (fused_target_hidden.reshape(1, -1), anchor_pad), dim=0
        )
        hidden = hidden + anchor_delta

        if isinstance(slot, torch.Tensor):
            slot_latent = state.swa_latent.index_select(
                0, slot.reshape(1).long()
            ).squeeze(0)
        else:
            slot_latent = state.swa_latent[slot]

        cos, sin = self.rotary.cos_sin(positions, dtype=hidden.dtype)
        kv_list: list[torch.Tensor] = []
        for layer_idx, layer in enumerate(self.layers):
            hidden, kv_cur = layer(
                hidden,
                cos,
                sin,
                slot_latent[layer_idx],
                ring_valid,
            )
            kv_list.append(kv_cur)

        pre_norm_hidden = hidden
        hidden_normed = F.rms_norm(
            pre_norm_hidden,
            (self.weights.final_layernorm.numel(),),
            self.weights.final_layernorm,
            self.config.rms_norm_eps,
        )

        # Low-rank Markov transition residual: W2 @ W1[prev_token_ids] added to local lm_head logits.
        markov_ids = block_token_ids if prev_token_ids is None else prev_token_ids
        markov_feat = F.embedding(markov_ids.long(), self.weights.markov_w1)  # [B, 256]
        local_logits = self.lm_head_local(hidden_normed) + self.markov_w2_local(
            markov_feat
        )
        logits = (
            self.logits_gather(local_logits)
            if self.logits_gather is not None
            else local_logits
        )[:, : self.config.vocab_size]

        conf_base = (
            pre_norm_hidden if self.config.confidence_head_pre_norm else hidden_normed
        )
        conf_in = (
            torch.cat((conf_base, markov_feat), dim=-1)
            if self.config.confidence_head_with_markov
            else conf_base
        )
        conf_logits = F.linear(
            conf_in,
            self.weights.confidence_proj_weight,
            self.weights.confidence_proj_bias,
        ).squeeze(-1)
        confidence = torch.sigmoid(conf_logits.float())
        return logits, confidence, hidden_normed, tuple(kv_list)
