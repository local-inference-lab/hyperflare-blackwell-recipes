# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared LLaDA3.0-Live matrix-absorbed Dense Multi-Head Latent Attention (MLA)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from b12x.attention import dense_mla

from hyperflare_recipes.components.dense_mla import PreparedDenseMLA
from hyperflare_recipes.components.linear import (
    BatchedUnquantizedProjection,
    UnquantizedProjection,
    prepare_projection,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import LATENT_DIM, PAGE_TOKENS
from .rotary import LLaDA3LiveRotary, apply_interleaved_rope
from .state import MLAState, StepMetadata, shared_decl


@triton.jit
def _write_latent_records_kernel(
    Latent,
    Indices,
    Table,
    latent_stride,
    page_stride,
    WIDTH: tl.constexpr,
    RECORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Write 576-wide BF16 latent+RoPE records into physical paged KV slots; skip negative indices."""
    row = tl.program_id(0)
    index = tl.load(Indices + row).to(tl.int64)
    if index >= 0:
        col = tl.arange(0, BLOCK)
        vals = tl.load(Latent + row * latent_stride + col, mask=col < WIDTH, other=0.0)
        dest = Table + (index // RECORDS) * page_stride + (index % RECORDS) * WIDTH
        tl.store(dest + col, vals, mask=col < WIDTH)


def write_latent_records(latent: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor) -> None:
    """Write ``[tokens, 576]`` BF16 latent records into ``[pages, 64, 576]`` paged KV storage."""
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if cache.ndim != 3 or cache.shape[1] != PAGE_TOKENS or cache.shape[2] != LATENT_DIM:
        raise ValueError(f"Expected paged MLA cache [pages, {PAGE_TOKENS}, {LATENT_DIM}], got {tuple(cache.shape)}")
    grid = (int(latent.shape[0]),)
    block = triton.next_power_of_2(LATENT_DIM)
    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(_write_latent_records_kernel)[grid](
            latent,
            slots,
            cache,
            latent.stride(0),
            cache.stride(0),
            WIDTH=LATENT_DIM,
            RECORDS=PAGE_TOKENS,
            BLOCK=block,
            num_warps=4,
        )
    else:
        _write_latent_records_kernel[grid](
            latent,
            slots,
            cache,
            latent.stride(0),
            cache.stride(0),
            WIDTH=LATENT_DIM,
            RECORDS=PAGE_TOKENS,
            BLOCK=block,
            num_warps=4,
        )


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
class MLALayerWeights:
    """Weights for one LLaDA3.0-Live matrix-absorbed Dense MLA layer."""

    q_a_proj: object  # BF16 Tensor or MXFP8LinearWeight [q_lora_rank, hidden]
    q_a_layernorm: torch.Tensor  # BF16 [q_lora_rank]
    q_b_proj: object  # BF16 Tensor or MXFP8LinearWeight [heads * 192, q_lora_rank]
    kv_a_proj: object  # BF16 Tensor or MXFP8LinearWeight [576, hidden]
    kv_a_layernorm: torch.Tensor  # BF16 [512]
    w_kc: torch.Tensor  # BF16 [heads, 128, 512]
    w_vc: torch.Tensor  # BF16 [heads, 512, 128]
    g_proj: torch.Tensor  # BF16 [heads, hidden]
    dense: object  # BF16 Tensor or MXFP8LinearWeight [hidden, heads * 128]


class PreparedLLaDA3LiveMLA:
    """Prepared LLaDA3.0-Live Dense MLA layer over BF16 ``LATENT_576`` 64-token pages."""

    def __init__(
        self,
        weights: MLALayerWeights,
        source: torch.Tensor,
        state: MLAState,
        metadata: StepMetadata,
        rotary: LLaDA3LiveRotary,
        *,
        mode: str,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        kv_lora_rank: int = 512,
        eps: float = 1e-6,
        session,
        name: str,
        workspace: ScratchArena | None = None,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"PreparedLLaDA3LiveMLA mode must be 'prefill' or 'decode', got {mode!r}")
        for tensor in (weights.q_a_layernorm, weights.kv_a_layernorm):
            record_numeric_tensor(tensor)

        rows, hidden = source.shape
        device = source.device
        heads = int(weights.w_kc.shape[0])
        q_lora_rank = int(weights.q_a_layernorm.numel())

        self.weights = weights
        self.state = state
        self.rotary = rotary
        self.mode = mode
        self.heads = heads
        self.qk_nope_head_dim = int(qk_nope_head_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(v_head_dim)
        self.kv_lora_rank = int(kv_lora_rank)
        self.eps = float(eps)
        self.softmax_scale = float(self.qk_head_dim) ** -0.5

        q_a_decl = shared_decl(session, "mla.0", (rows, q_lora_rank), torch.bfloat16, device)
        q_b_decl = shared_decl(session, "mla.1", (rows, heads * self.qk_head_dim), torch.bfloat16, device)
        kv_a_decl = shared_decl(session, "mla.2", (rows, LATENT_DIM), torch.bfloat16, device)
        g_decl = shared_decl(session, "mla.3", (rows, heads), torch.bfloat16, device)
        q_nope_t_decl = shared_decl(session, "mla.4", (heads, rows, self.qk_nope_head_dim), torch.bfloat16, device)
        q_abs_t_decl = shared_decl(session, "mla.5", (heads, rows, self.kv_lora_rank), torch.bfloat16, device)
        query_decl = shared_decl(session, "mla.6", (rows, heads, LATENT_DIM), torch.bfloat16, device)
        attended_decl = shared_decl(session, "mla.7", (rows, heads, self.kv_lora_rank), torch.bfloat16, device)
        att_t_decl = shared_decl(session, "mla.8", (heads, rows, self.kv_lora_rank), torch.bfloat16, device)
        val_t_decl = shared_decl(session, "mla.9", (heads, rows, self.v_head_dim), torch.bfloat16, device)
        dense_in_decl = shared_decl(session, "mla.10", (rows, heads * self.v_head_dim), torch.bfloat16, device)
        out_decl = shared_decl(session, "mla.11", (rows, hidden), torch.bfloat16, device)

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
        self.g_proj = UnquantizedProjection(
            source,
            weights.g_proj,
            g_decl,
            session=session,
            name=f"{name}.g_proj",
        ).functional(session=session)
        self.absorb = BatchedUnquantizedProjection(
            q_nope_t_decl,
            weights.w_kc,
            q_abs_t_decl,
            major="n",
            session=session,
            name=f"{name}.absorb",
        ).functional(session=session)
        self.expand = BatchedUnquantizedProjection(
            att_t_decl,
            weights.w_vc,
            val_t_decl,
            major="n",
            session=session,
            name=f"{name}.expand",
        ).functional(session=session)
        self.dense = prepare_projection(
            dense_in_decl,
            weights.dense,
            out_decl,
            session=session,
            name=f"{name}.dense",
            workspace=workspace,
        ).functional(session=session)

        max_batch = int(metadata.lengths.numel())
        max_pages = int(metadata.page_table.shape[1])
        caps = dense_mla.Caps(
            device=device,
            mode="decode" if mode == "decode" else "extend",
            kv_dtype=torch.bfloat16,
            q_dtype=torch.bfloat16,
            num_q_heads=heads,
            page_size=PAGE_TOKENS,
            max_total_q=rows,
            max_batch=max_batch,
            max_cache_tokens=max_pages * PAGE_TOKENS,
            max_page_table_width=max_pages,
            num_cache_pages=int(state.cache.shape[0]),
            use_cuda_graph=True,
            partial_dtype=torch.float32,
        )
        self.attention = PreparedDenseMLA(
            query_decl,
            state.cache,
            attended_decl,
            metadata.page_table,
            metadata.lengths,
            metadata.query_start_loc,
            caps=caps,
            scale=self.softmax_scale,
            session=session,
            name=f"{name}.attention",
            workspace=workspace,
        ).functional(session=session)

    @staticmethod
    def _token_slots(positions: torch.Tensor, token_page_table: torch.Tensor) -> torch.Tensor:
        cols = (positions.clamp_min(0) // PAGE_TOKENS).clamp(max=token_page_table.shape[1] - 1)
        pages = token_page_table.gather(1, cols[:, None]).squeeze(1).long()
        valid = (positions >= 0) & (pages >= 0)
        return torch.where(valid, pages * PAGE_TOKENS + positions.remainder(PAGE_TOKENS), -1)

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
        q_nope, q_rope = q_states.split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)
        q_rope = apply_interleaved_rope(q_rope, cos, sin)

        kv_raw = self.kv_a_proj(source)
        k_pass, k_rope = kv_raw.split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
        latent = F.rms_norm(
            k_pass.contiguous(),
            (self.weights.kv_a_layernorm.numel(),),
            self.weights.kv_a_layernorm,
            self.eps,
        )
        k_rope = apply_interleaved_rope(k_rope.unsqueeze(1), cos, sin).squeeze(1)
        kv_record = torch.cat((latent, k_rope), dim=-1).contiguous()

        slots = self._token_slots(metadata.positions, metadata.token_page_table).contiguous()
        write_latent_records(kv_record, slots, self.state.cache)

        q_absorbed = self.absorb(q_nope.transpose(0, 1).contiguous()).transpose(0, 1)
        query = torch.cat((q_absorbed, q_rope), dim=-1).contiguous()

        attended = self.attention(
            query,
            page_table=metadata.page_table,
            lengths=metadata.lengths,
            starts=metadata.query_start_loc,
        )
        expanded = self.expand(attended.transpose(0, 1).contiguous()).transpose(0, 1)
        gate = torch.sigmoid(self.g_proj(source).float()).to(source.dtype)
        gated = (expanded * gate.unsqueeze(-1)).reshape(rows, self.heads * self.v_head_dim)
        return self.dense(gated)
