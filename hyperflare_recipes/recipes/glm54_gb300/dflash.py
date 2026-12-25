# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM103-native DFlash2 block drafter, context absorber, and speculative round for GLM-5.4.

Targets ``Inferact/GLM-5.4-DFlash2`` (5-layer Qwen3 non-causal sliding-window drafter,
``H=6144``, ``I=12288``, ``Q=96x64``, ``KV=12x64``, ``SWA=2048``, ``block_size=8``,
``conv_kernel_size=2``, ``conv_group_size=16``, ``selector_rank=256``, ``selector_top_k=16``,
``mask_token_id=154856``, ``aux_hidden_state_layer_ids=[82, 88, 94, 100, 106]``).

All dense projections (``fc``, ``context_kv``, per-layer ``qkv`` / ``o_proj`` / SwiGLU, and
the shared target ``lm_head``) execute through GLM-5.4's SM103 ``Mxfp8Weight`` runner rather
than BF16 or generic block-scaled paths, keeping draft memory at ~2.02 GiB and 7-token
parallel proposal latency under 1 ms on GB300.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

from b12x.attention import paged_decode
from flashinfer.gemm import mm_bf16
from safetensors import safe_open
import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
from hyperflare_recipes.components.dflash2_weights import validate_metadata
from hyperflare_recipes.components.draft_sampling import fused_selector_draft_walk
from hyperflare_recipes.components.grouped_convolution import (
    _convolve_2d,
    _convolve_residual_norm,
    _qwen3_rmsnorm,
    _row_norm_launch_config,
)
from hyperflare_recipes.components.head_norm_rope import (
    _qkv_qwen3_norm_rope,
    _qkv_qwen3_norm_rope_config,
    context_kv_qwen3_norm_rope_scatter,
)
from hyperflare_recipes.components.paged_batch import (
    Metadata,
    gather_rotary_offset,
    prepare_batch,
)
from hyperflare_recipes.components.shortlist_topk import (
    _plan_stage1,
    _stage2_launch_config,
    _topk_stage1,
    _topk_stage2,
)
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from hyperflare_recipes.components.window_staging import _launch_window_stage
from ignition.components.grammar_delivery import publish_grammar_proposals
from ignition.components.state import save_hidden
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import Glm54Config, PAGE_TOKENS, VOCAB_SIZE
from .decoder import Glm54DecoderScratch, PreparedGlm54Decoder, glm54_silu_mul_into
from .generation import Glm54LmHeadScratch
from .linear import LinearWeight, Mxfp8Weight, run_linear_into, swizzled_mxfp8_scale_bytes
from .pool import ContinuationPool
from .weights import Glm54ModelWeights, Glm54SwiGluWeights

REPOSITORY = "Inferact/GLM-5.4-DFlash2"
DEFAULT_DFLASH2_SNAPSHOT = Path("/data/checkpoints/GLM-5.4-DFlash2")
DFLASH2_WINDOW_PAGE_TOKENS = 128

EXPECTED_GLM54_DFLASH2 = dict(
    hidden_size=6144,
    intermediate_size=12288,
    num_hidden_layers=5,
    num_attention_heads=96,
    num_key_value_heads=12,
    head_dim=64,
    vocab_size=VOCAB_SIZE,
    num_target_layers=106,
    rms_norm_eps=1e-5,
    sliding_window=2048,
    rope_parameters=dict(rope_type="default", rope_theta=8_000_000.0),
    is_causal=False,
    dflash_config=dict(
        block_size=8,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        mask_token_id=154856,
        target_layer_ids=[82, 88, 94, 100, 106],
    ),
)


# ---------------------------------------------------------------------------
# Speculators v0.10 config normalization & validation
# ---------------------------------------------------------------------------


def normalize_glm54_dflash2_dict(raw: dict, target_config: Glm54Config) -> dict:
    """Normalize Speculators v0.10 ``config.json`` into ``DFlash2Config`` format."""
    if "dflash_config" in raw and "hidden_size" in raw:
        normalized = dict(raw)
        normalized.setdefault("num_target_layers", target_config.effective_num_hidden_layers)
        normalized.setdefault("is_causal", False)
        return normalized

    tc = raw.get("transformer_layer_config")
    if not isinstance(tc, dict):
        raise ValueError("DFlash2 config.json requires either dflash_config or transformer_layer_config")

    out = dict(tc)
    out["architectures"] = list(raw.get("architectures", ["DFlash2DraftModel"]))
    out["dtype"] = raw.get("dtype", tc.get("dtype", "bfloat16"))
    out["tie_word_embeddings"] = bool(raw.get("tie_word_embeddings", tc.get("tie_word_embeddings", False)))
    out["is_causal"] = not bool(raw.get("sliding_window_non_causal", True))
    out["num_target_layers"] = target_config.effective_num_hidden_layers
    out["dflash_config"] = dict(
        block_size=int(raw["block_size"]),
        conv_kernel_size=int(raw["conv_kernel_size"]),
        conv_group_size=int(raw["conv_group_size"]),
        selector_rank=int(raw["selector_rank"]),
        selector_top_k=int(raw["selector_top_k"]),
        mask_token_id=int(raw["mask_token_id"]),
        target_layer_ids=[int(x) for x in raw["aux_hidden_state_layer_ids"]],
    )
    return out


def load_glm54_dflash2_config(
    snapshot: Path | str,
    target_config: Glm54Config | None = None,
) -> DFlash2Config:
    """Load and validate ``Inferact/GLM-5.4-DFlash2`` configuration against ``Glm54Config``."""
    target = Glm54Config() if target_config is None else target_config
    raw = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    normalized = normalize_glm54_dflash2_dict(raw, target)
    return DFlash2Config.from_dict(
        normalized,
        target_hidden=target.hidden_size,
        target_vocabulary=target.vocab_size,
        target_layers=target.effective_num_hidden_layers,
        expected=EXPECTED_GLM54_DFLASH2,
        allow_final_norm_tap=True,
    )


# ---------------------------------------------------------------------------
# Weight containers (SM103 MXFP8 linears + BF16 norms, convs, and selector)
# ---------------------------------------------------------------------------


@weight_container(("base", "projection"))
@dataclass(frozen=True)
class Glm54DFlash2ConvWeights:
    base: torch.Tensor  # [2, 2, 6144] bf16
    projection: torch.Tensor  # [1536, 6144] bf16


@weight_container(("projection", "predecessor", "successor"))
@dataclass(frozen=True)
class Glm54DFlash2SelectorWeights:
    projection: torch.Tensor  # [256, 6144] bf16
    predecessor: torch.Tensor  # [154880, 256] bf16
    successor: torch.Tensor  # [154880, 256] bf16

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {
            "projection": self.projection,
            "predecessor": self.predecessor,
            "successor": self.successor,
        }


@weight_container(
    (
        "qkv",
        "output",
        "query_norm",
        "key_norm",
        "input_norm",
        "post_attention_norm",
        "mlp",
        "attention_conv",
        "mlp_conv",
    )
)
@dataclass(frozen=True)
class Glm54DFlash2LayerWeights:
    qkv: LinearWeight  # [7680, 6144] MXFP8 or BF16
    output: LinearWeight  # [6144, 6144] MXFP8 or BF16
    query_norm: torch.Tensor  # [64] bf16
    key_norm: torch.Tensor  # [64] bf16
    input_norm: torch.Tensor  # [6144] bf16
    post_attention_norm: torch.Tensor  # [6144] bf16
    mlp: Glm54SwiGluWeights  # gate_up [24576, 6144], down [6144, 12288]
    attention_conv: Glm54DFlash2ConvWeights
    mlp_conv: Glm54DFlash2ConvWeights


@weight_container(
    ("projection", "hidden_norm", "context_kv", "norm", "layers", "selector", "stacked_key_norms", "inv_freq")
)
@dataclass(frozen=True)
class Glm54DFlash2Weights:
    """SM103-native GLM-5.4 DFlash2 draft model weights."""

    config: DFlash2Config
    projection: LinearWeight  # fc [6144, 30720]
    hidden_norm: torch.Tensor  # [6144] bf16
    context_kv: LinearWeight  # stacked per-layer [k, v] [7680, 6144]
    norm: torch.Tensor  # [6144] bf16
    layers: tuple[Glm54DFlash2LayerWeights, ...]
    selector: Glm54DFlash2SelectorWeights
    stacked_key_norms: torch.Tensor  # [5, 64] bf16
    inv_freq: torch.Tensor  # [32] fp32
    use_mxfp8: bool = True

    @classmethod
    def load(
        cls,
        snapshot: Path | str,
        target_config: Glm54Config,
        device: torch.device,
        *,
        use_mxfp8: bool = True,
        use_persistent: bool = False,
        progress=None,
    ) -> Glm54DFlash2Weights:
        t0 = time.monotonic()
        snap_path = Path(snapshot).resolve()
        draft_cfg = load_glm54_dflash2_config(snap_path, target_config)
        manifest = inspect_indexed_checkpoint(snap_path)
        validate_metadata(manifest, draft_cfg)

        def _persist(t: torch.Tensor) -> torch.Tensor:
            out = t.contiguous()
            if use_persistent:
                out = persistent_copy(out)
                record_numeric_tensor(out)
            return out

        def _pack_linear(w_bf16: torch.Tensor) -> LinearWeight:
            if use_mxfp8:
                return Mxfp8Weight.from_bf16(w_bf16, use_persistent=use_persistent)
            return _persist(w_bf16)

        # Open shard files once via safetensors
        handles: dict[str, object] = {}
        try:
            for shard in manifest.shard_paths:
                h = safe_open(str(shard), framework="pt", device="cpu")
                h.__enter__()
                handles[shard.name] = h

            def _get(name: str) -> torch.Tensor:
                entry = manifest.tensors[name]
                shard_name = Path(entry.shard).name
                return handles[shard_name].get_tensor(name).to(device=device, dtype=torch.bfloat16)

            fc_bf = _get("fc.weight")
            projection = _pack_linear(fc_bf)
            del fc_bf
            hidden_norm = _persist(_get("hidden_norm.weight"))
            norm = _persist(_get("norm.weight"))

            layers: list[Glm54DFlash2LayerWeights] = []
            context_parts: list[torch.Tensor] = []
            k_norms: list[torch.Tensor] = []
            for idx in range(draft_cfg.layers):
                p = f"layers.{idx}"
                q_w = _get(f"{p}.self_attn.q_proj.weight")
                k_w = _get(f"{p}.self_attn.k_proj.weight")
                v_w = _get(f"{p}.self_attn.v_proj.weight")
                kv_w = torch.cat((k_w, v_w), dim=0)
                context_parts.append(kv_w)
                qkv_bf = torch.cat((q_w, kv_w), dim=0)
                del q_w, k_w, v_w
                qkv = _pack_linear(qkv_bf)
                del qkv_bf

                o_bf = _get(f"{p}.self_attn.o_proj.weight")
                output = _pack_linear(o_bf)
                del o_bf

                qn = _persist(_get(f"{p}.self_attn.q_norm.weight"))
                kn = _persist(_get(f"{p}.self_attn.k_norm.weight"))
                k_norms.append(kn)
                inn = _persist(_get(f"{p}.input_layernorm.weight"))
                post = _persist(_get(f"{p}.post_attention_layernorm.weight"))

                g_w = _get(f"{p}.mlp.gate_proj.weight")
                u_w = _get(f"{p}.mlp.up_proj.weight")
                gu_bf = torch.cat((g_w, u_w), dim=0)
                del g_w, u_w
                gu = _pack_linear(gu_bf)
                del gu_bf
                dn_bf = _get(f"{p}.mlp.down_proj.weight")
                dn = _pack_linear(dn_bf)
                del dn_bf
                mlp = Glm54SwiGluWeights(
                    gate_up=gu,
                    down=dn,
                    intermediate_size=int(draft_cfg.text["intermediate_size"]),
                )

                def _load_conv(kind: str) -> Glm54DFlash2ConvWeights:
                    return Glm54DFlash2ConvWeights(
                        base=_persist(_get(f"{p}.{kind}.base_kernel")),
                        projection=_persist(_get(f"{p}.{kind}.kernel_projection.weight")),
                    )

                layers.append(
                    Glm54DFlash2LayerWeights(
                        qkv=qkv,
                        output=output,
                        query_norm=qn,
                        key_norm=kn,
                        input_norm=inn,
                        post_attention_norm=post,
                        mlp=mlp,
                        attention_conv=_load_conv("attention_conv"),
                        mlp_conv=_load_conv("mlp_conv"),
                    )
                )

            ctx_kv_bf = torch.cat(context_parts, dim=0)
            del context_parts
            context_kv = _pack_linear(ctx_kv_bf)
            del ctx_kv_bf

            selector = Glm54DFlash2SelectorWeights(
                projection=_persist(_get("candidate_selector.hidden_projection.weight")),
                predecessor=_persist(_get("candidate_selector.predecessor_codebook")),
                successor=_persist(_get("candidate_selector.successor_codebook")),
            )
        finally:
            for h in handles.values():
                h.__exit__(None, None, None)

        stacked_key_norms = _persist(torch.stack(k_norms, dim=0))
        a = draft_cfg.attention
        inv_freq = _persist(
            1.0 / (float(a.theta) ** (torch.arange(0, a.rotary_dim, 2, dtype=torch.float32, device=device) / a.rotary_dim))
        )
        if progress is not None:
            mode_str = "SM103 MXFP8" if use_mxfp8 else "BF16"
            progress(
                f"Loaded GLM-5.4 DFlash2 draft model ({draft_cfg.layers}L {mode_str}, "
                f"block={draft_cfg.block_size}, taps={draft_cfg.target_layers}, {time.monotonic() - t0:.1f}s)"
            )
        return cls(
            config=draft_cfg,
            projection=projection,
            hidden_norm=hidden_norm,
            context_kv=context_kv,
            norm=norm,
            layers=tuple(layers),
            selector=selector,
            stacked_key_norms=stacked_key_norms,
            inv_freq=inv_freq,
            use_mxfp8=use_mxfp8,
        )


# ---------------------------------------------------------------------------
# Zero-allocation Triton helpers (cos/sin, compact prefill, draft block pack)
# ---------------------------------------------------------------------------


@triton.jit
def _rotary_cos_sin_into_kernel(
    PosPtr,
    InvFreqPtr,
    OutPtr,
    NUM_TOKENS,
    HALF: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
):
    tok = tl.program_id(0)
    if tok >= NUM_TOKENS:
        return
    cols = tl.arange(0, HALF_BLOCK)
    mask = cols < HALF
    pos = tl.maximum(tl.load(PosPtr + tok).to(tl.int64), 0).to(tl.float32)
    inv = tl.load(InvFreqPtr + cols, mask=mask, other=0.0).to(tl.float32)
    ang = pos * inv
    c = tl.cos(ang).to(tl.bfloat16)
    s = tl.sin(ang).to(tl.bfloat16)
    base = tok.to(tl.int64) * (2 * HALF)
    tl.store(OutPtr + base + cols, c, mask=mask)
    tl.store(OutPtr + base + HALF + cols, s, mask=mask)


def rotary_cos_sin_into(positions: torch.Tensor, inv_freq: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m = int(positions.shape[0])
    half = int(inv_freq.shape[0])
    _rotary_cos_sin_into_kernel[(m,)](
        positions, inv_freq, out, m, HALF=half, HALF_BLOCK=max(16, triton.next_power_of_2(half)), num_warps=1
    )
    return out


@triton.jit
def _pack_prefill_dflash_ctx_kernel(
    PositionsPtr,
    RotaryPosPtr,
    StartsPtr,
    LengthsPtr,
    StateRowsPtr,
    SrcIdxOutPtr,
    LiveMaskOutPtr,
    SlotsOutPtr,
    RopePosOutPtr,
    OUT_ROWS,
    TOTAL_TOKENS,
    WINDOW: tl.constexpr,
    IS_3D: tl.constexpr,
    HAS_ROTARY: tl.constexpr,
):
    """Compute trailing compact-window indices, FP8 ring slots, and 1D RoPE positions for prefill."""
    i = tl.program_id(0)
    if i >= OUT_ROWS:
        return
    length = tl.load(LengthsPtr + 0).to(tl.int64)
    state_row = tl.load(StateRowsPtr + 0).to(tl.int64)
    kept = tl.minimum(length, OUT_ROWS)
    start_off = tl.maximum(length - kept, 0)
    src_idx = tl.minimum(start_off + i, TOTAL_TOKENS - 1)
    pos = tl.load(PositionsPtr + src_idx).to(tl.int64)
    live = (i < kept) & (pos >= 0) & (state_row >= 0)
    tl.store(SrcIdxOutPtr + i, src_idx.to(tl.int32))
    tl.store(LiveMaskOutPtr + i, live.to(tl.int8))
    ring_slot = state_row * WINDOW + (pos % WINDOW)
    tl.store(SlotsOutPtr + i, tl.where(live, ring_slot, -1))
    if HAS_ROTARY:
        if IS_3D:
            rp = tl.load(RotaryPosPtr + src_idx * 3, mask=live, other=0).to(tl.int64)
        else:
            rp = tl.load(RotaryPosPtr + src_idx, mask=live, other=0).to(tl.int64)
    else:
        rp = pos
    tl.store(RopePosOutPtr + i, tl.where(live & (rp >= 0), rp, 0))


@triton.jit
def _pack_verify_dflash_ctx_kernel(
    ActivePtr,
    CountsPtr,
    BeforePtr,
    RotaryOffsetPtr,
    StateRowsPtr,
    SlotsOutPtr,
    RopePosOutPtr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
):
    """Map accepted verification rows ``[0..counts[r])`` to DFlash2 FP8 ring slots (lag = 0)."""
    tid = tl.program_id(0)
    row = tid // WIDTH
    col = tid % WIDTH
    if row >= BATCH:
        return
    act = tl.load(ActivePtr + row) != 0
    cnt = tl.load(CountsPtr + row).to(tl.int64)
    before = tl.load(BeforePtr + row).to(tl.int64)
    delta = tl.load(RotaryOffsetPtr + row).to(tl.int64)
    state_row = tl.load(StateRowsPtr + row).to(tl.int64)
    pos = before + col
    live = act & (col < cnt) & (pos >= 0) & (state_row >= 0)
    slot = state_row * WINDOW + (pos % WINDOW)
    tl.store(SlotsOutPtr + tid, tl.where(live, slot, -1))
    tl.store(RopePosOutPtr + tid, tl.where(live, tl.maximum(pos + delta, 0), 0))


@triton.jit
def _pack_dflash_block_inputs_kernel(
    ActivePtr,
    BeforePtr,
    RotaryOffsetPtr,
    PendingPtr,
    TokIdsOutPtr,
    RopePosOutPtr,
    LengthsOutPtr,
    CacheSeqlensOutPtr,
    BATCH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    MASK_TOKEN: tl.constexpr,
):
    """Build ``[B * 8]`` DFlash2 proposal block tokens ``[anchor, mask, ..., mask]`` + RoPE + cache lengths."""
    tid = tl.program_id(0)
    row = tid // BLOCK_SIZE
    col = tid % BLOCK_SIZE
    if row >= BATCH:
        return
    act = tl.load(ActivePtr + row) != 0
    before = tl.load(BeforePtr + row).to(tl.int64)
    delta = tl.load(RotaryOffsetPtr + row).to(tl.int64)
    pend = tl.load(PendingPtr + row).to(tl.int64)
    tok = pend if col == 0 else tl.full((), MASK_TOKEN, dtype=tl.int64)
    tl.store(TokIdsOutPtr + tid, tl.where(act, tok, 0))
    rp = tl.maximum(before + col + delta, 0)
    tl.store(RopePosOutPtr + tid, tl.where(act, rp, 0))
    if col == 0:
        tl.store(LengthsOutPtr + row, tl.where(act, BLOCK_SIZE, 0).to(tl.int32))
        hist = tl.minimum(tl.maximum(before, 0), WINDOW)
        tl.store(CacheSeqlensOutPtr + row, tl.where(act, hist + BLOCK_SIZE, 0).to(tl.int32))


@triton.jit
def _pack_target_verify_kernel(
    ActivePtr,
    CountsPtr,
    BeforePtr,
    RotaryOffsetPtr,
    StateRowsPtr,
    PageTablePtr,
    SeqPosOutPtr,
    Pos1dOutPtr,
    SlotMapOutPtr,
    StateSlotOutPtr,
    ReqOutPtr,
    SeqLensOutPtr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Pack ``B x W`` candidate positions for GLM-5.4 106L target verification."""
    tid = tl.program_id(0)
    row = tid // WIDTH
    col = tid % WIDTH
    if row >= BATCH:
        return
    act = tl.load(ActivePtr + row) != 0
    cnt = tl.load(CountsPtr + row).to(tl.int64)
    before = tl.load(BeforePtr + row).to(tl.int64)
    delta = tl.load(RotaryOffsetPtr + row).to(tl.int64)
    state_row = tl.load(StateRowsPtr + row).to(tl.int32)
    if col == 0:
        end_len = tl.where(act & (cnt > 0), tl.maximum(before + cnt, 0), 0)
        tl.store(SeqLensOutPtr + row, end_len.to(tl.int32))
    pos = before + col
    live = act & (col < cnt) & (pos >= 0)
    tl.store(SeqPosOutPtr + tid, tl.where(live, pos, -1).to(tl.int32))
    tl.store(Pos1dOutPtr + tid, tl.where(live, tl.maximum(pos + delta, 0), 0))
    tl.store(StateSlotOutPtr + tid, tl.where(live, state_row, -1))
    tl.store(ReqOutPtr + tid, row.to(tl.int32))
    lpage = pos // PAGE_SIZE
    in_table = live & (lpage < TABLE_WIDTH)
    phys_page = tl.load(PageTablePtr + row * TABLE_WIDTH + lpage, mask=in_table, other=-1).to(tl.int64)
    slot_ok = in_table & (phys_page >= 0)
    slot = tl.where(slot_ok, phys_page * PAGE_SIZE + (pos - lpage * PAGE_SIZE), -1).to(tl.int32)
    tl.store(SlotMapOutPtr + tid, slot)


# ---------------------------------------------------------------------------
# Zero-allocation DFlash2 scratch (shared across prefill absorb + rounds)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Glm54DFlash2Scratch:
    """Reusable zero-allocation scratch for DFlash2 context absorption and block drafting."""

    max_ctx_tokens: int
    max_draft_tokens: int
    max_batch: int
    block_size: int
    # Context absorption scratch (shared across prefill + verify rounds)
    aux_hidden: torch.Tensor  # [max_ctx_tokens, 5 * 6144] bf16
    ctx_proj: torch.Tensor  # [max_ctx_tokens, 6144] bf16
    ctx_normed: torch.Tensor  # [max_ctx_tokens, 6144] bf16
    ctx_kv: torch.Tensor  # [max_ctx_tokens, 7680] bf16
    ctx_cos_sin: torch.Tensor  # [max_ctx_tokens, 64] bf16
    ctx_slots: torch.Tensor  # [max_ctx_tokens] int64
    ctx_rope_pos: torch.Tensor  # [max_ctx_tokens] int64
    ctx_src_idx: torch.Tensor  # [max_ctx_tokens] int32
    ctx_live_mask: torch.Tensor  # [max_ctx_tokens] int8
    ctx_act_q: torch.Tensor
    ctx_act_sf: torch.Tensor
    ctx_out_pad: torch.Tensor
    # Draft forward scratch (capacity max_batch * block_size)
    tok_idx: torch.Tensor  # [max_draft_tokens] int64
    rope_pos: torch.Tensor  # [max_draft_tokens] int64
    cos_sin: torch.Tensor  # [max_draft_tokens, 64] bf16
    hidden: torch.Tensor  # [max_draft_tokens, 6144] bf16
    residual_alt: torch.Tensor  # [max_draft_tokens, 6144] bf16
    normed: torch.Tensor  # [max_draft_tokens, 6144] bf16
    conv_coeff: torch.Tensor  # [max_draft_tokens, 1536] bf16
    conv_before: torch.Tensor  # [max_draft_tokens, 6144] bf16
    qkv: torch.Tensor  # [max_draft_tokens, 7680] bf16
    query: torch.Tensor  # [max_draft_tokens, 96, 64] bf16
    key: torch.Tensor  # [max_draft_tokens, 12, 64] bf16
    value: torch.Tensor  # [max_draft_tokens, 12, 64] bf16
    attended: torch.Tensor  # [max_draft_tokens, 96, 64] bf16
    attn_out: torch.Tensor  # [max_draft_tokens, 6144] bf16
    mlp_gu: torch.Tensor  # [max_draft_tokens, 24576] bf16
    mlp_act: torch.Tensor  # [max_draft_tokens, 12288] bf16
    mlp_out: torch.Tensor  # [max_draft_tokens, 6144] bf16
    head_hidden: torch.Tensor  # [max_draft_tokens, 6144] bf16
    draft_logits: torch.Tensor  # [max_draft_tokens, 154880] bf16
    selector_features: torch.Tensor  # [max_draft_tokens, 256] bf16
    window_key: torch.Tensor  # [max_batch * pages_per_row, 128, 12, 64] fp8
    window_value: torch.Tensor  # [max_batch * pages_per_row, 128, 12, 64] fp8
    stage1_keys: torch.Tensor  # [max_draft_tokens, 2048] int64
    shortlist_unary: torch.Tensor  # [max_draft_tokens, 16] fp32
    shortlist_ids: torch.Tensor  # [max_draft_tokens, 16] int64
    workspace: torch.Tensor

    @classmethod
    def allocate(
        cls,
        draft_config: DFlash2Config,
        *,
        max_batch: int,
        max_ctx_tokens: int,
        device: torch.device,
        workspace: torch.Tensor,
        shared_act_q: torch.Tensor | None = None,
        post_decoder_slab: torch.Tensor | None = None,
        aux_backing: torch.Tensor | None = None,
    ) -> Glm54DFlash2Scratch:
        c = draft_config.text
        a = draft_config.attention
        h = int(c["hidden_size"])
        inter = int(c["intermediate_size"])
        vocab = int(c["vocab_size"])
        block = int(draft_config.block_size)
        n_taps = len(draft_config.target_layers)
        n_layers = int(draft_config.layers)
        q_heads = int(a.heads)
        kv_heads = int(a.kv_heads)
        hd = int(a.key_dim)
        top_k = int(c["dflash_config"]["selector_top_k"])
        rank = int(c["dflash_config"]["selector_rank"])
        conv_ch = int(draft_config.conv_channels)

        mb = int(max_batch)
        mc = int(max_ctx_tokens)
        md = mb * block
        pages_per_row = (int(a.window) + block + DFLASH2_WINDOW_PAGE_TOKENS - 1) // DFLASH2_WINDOW_PAGE_TOKENS

        in_cols_ctx = n_taps * h
        kv_cols_ctx = n_layers * 2 * kv_heads * hd
        qkv_cols = (q_heads + 2 * kv_heads) * hd

        need_act_q = max(mc * in_cols_ctx, md * max(h, 2 * inter))
        if shared_act_q is not None and shared_act_q.numel() >= need_act_q:
            ctx_act_q = shared_act_q
        else:
            ctx_act_q = torch.empty((need_act_q,), dtype=torch.uint8, device=device)

        sf_bytes = max(
            swizzled_mxfp8_scale_bytes(mc, in_cols_ctx),
            swizzled_mxfp8_scale_bytes(md, max(h, inter)),
        )
        out_pad_elems = max(mc * max(h, kv_cols_ctx), md * max(2 * inter, vocab))
        max_stage1_cands = max(_plan_stage1(r, vocab, top_k)[2] * top_k for r in range(1, md + 1))

        # Coda-only aux taps (all >= visit 82) start strictly after Loop Cycle 0/1 finish using
        # loop_topk_backing and cur_topk copies last_c0_topk, so aux_hidden safely aliases it.
        aux_elems = mc * in_cols_ctx
        if (
            aux_backing is not None
            and min(draft_config.target_layers) >= 82
            and aux_backing.is_contiguous()
            and aux_backing.nbytes >= aux_elems * 2
        ):
            aux_hidden = aux_backing.view(torch.uint8).reshape(-1)[: aux_elems * 2].view(torch.bfloat16).view(mc, in_cols_ctx)
        else:
            aux_hidden = torch.empty((mc, in_cols_ctx), dtype=torch.bfloat16, device=device)

        # DFlash2 draft runs strictly before decoder.forward() and context absorb runs strictly
        # after decoder.forward(), so post-decoder buffers safely alias MLA slab_a.
        proj_elems = mc * h
        kv_elems = mc * kv_cols_ctx
        logits_elems = md * vocab
        total_post_elems = 2 * proj_elems + kv_elems + out_pad_elems + logits_elems
        if (
            post_decoder_slab is not None
            and post_decoder_slab.dtype == torch.bfloat16
            and post_decoder_slab.is_contiguous()
            and post_decoder_slab.numel() >= total_post_elems
        ):
            slab = post_decoder_slab.reshape(-1)
            off = 0
            ctx_proj = slab[off : off + proj_elems].view(mc, h); off += proj_elems
            ctx_normed = slab[off : off + proj_elems].view(mc, h); off += proj_elems
            ctx_kv = slab[off : off + kv_elems].view(mc, kv_cols_ctx); off += kv_elems
            ctx_out_pad = slab[off : off + out_pad_elems]; off += out_pad_elems
            draft_logits = slab[off : off + logits_elems].view(md, vocab)
        else:
            ctx_proj = torch.empty((mc, h), dtype=torch.bfloat16, device=device)
            ctx_normed = torch.empty((mc, h), dtype=torch.bfloat16, device=device)
            ctx_kv = torch.empty((mc, kv_cols_ctx), dtype=torch.bfloat16, device=device)
            ctx_out_pad = torch.empty((out_pad_elems,), dtype=torch.bfloat16, device=device)
            draft_logits = torch.empty((md, vocab), dtype=torch.bfloat16, device=device)

        return cls(
            max_ctx_tokens=mc,
            max_draft_tokens=md,
            max_batch=mb,
            block_size=block,
            aux_hidden=aux_hidden,
            ctx_proj=ctx_proj,
            ctx_normed=ctx_normed,
            ctx_kv=ctx_kv,
            ctx_cos_sin=torch.empty((mc, hd), dtype=torch.bfloat16, device=device),
            ctx_slots=torch.empty((mc,), dtype=torch.int64, device=device),
            ctx_rope_pos=torch.empty((mc,), dtype=torch.int64, device=device),
            ctx_src_idx=torch.empty((mc,), dtype=torch.int32, device=device),
            ctx_live_mask=torch.empty((mc,), dtype=torch.int8, device=device),
            ctx_act_q=ctx_act_q,
            ctx_act_sf=torch.empty((sf_bytes,), dtype=torch.uint8, device=device),
            ctx_out_pad=ctx_out_pad,
            tok_idx=torch.empty((md,), dtype=torch.int64, device=device),
            rope_pos=torch.empty((md,), dtype=torch.int64, device=device),
            cos_sin=torch.empty((md, hd), dtype=torch.bfloat16, device=device),
            hidden=torch.empty((md, h), dtype=torch.bfloat16, device=device),
            residual_alt=torch.empty((md, h), dtype=torch.bfloat16, device=device),
            normed=torch.empty((md, h), dtype=torch.bfloat16, device=device),
            conv_coeff=torch.empty((md, conv_ch), dtype=torch.bfloat16, device=device),
            conv_before=torch.empty((md, h), dtype=torch.bfloat16, device=device),
            qkv=torch.empty((md, qkv_cols), dtype=torch.bfloat16, device=device),
            query=torch.empty((md, q_heads, hd), dtype=torch.bfloat16, device=device),
            key=torch.empty((md, kv_heads, hd), dtype=torch.bfloat16, device=device),
            value=torch.empty((md, kv_heads, hd), dtype=torch.bfloat16, device=device),
            attended=torch.zeros((md, q_heads, hd), dtype=torch.bfloat16, device=device),
            attn_out=torch.empty((md, h), dtype=torch.bfloat16, device=device),
            mlp_gu=torch.empty((md, 2 * inter), dtype=torch.bfloat16, device=device),
            mlp_act=torch.empty((md, inter), dtype=torch.bfloat16, device=device),
            mlp_out=torch.empty((md, h), dtype=torch.bfloat16, device=device),
            head_hidden=torch.empty((md, h), dtype=torch.bfloat16, device=device),
            draft_logits=draft_logits,
            selector_features=torch.empty((md, rank), dtype=torch.bfloat16, device=device),
            window_key=torch.empty((mb * pages_per_row, DFLASH2_WINDOW_PAGE_TOKENS, kv_heads, hd), dtype=torch.float8_e4m3fn, device=device),
            window_value=torch.empty((mb * pages_per_row, DFLASH2_WINDOW_PAGE_TOKENS, kv_heads, hd), dtype=torch.float8_e4m3fn, device=device),
            stage1_keys=torch.empty((md, max_stage1_cands), dtype=torch.int64, device=device),
            shortlist_unary=torch.empty((md, top_k), dtype=torch.float32, device=device),
            shortlist_ids=torch.empty((md, top_k), dtype=torch.int64, device=device),
            workspace=workspace,
        )

    def disposable_tensors(self) -> list[torch.Tensor]:
        return [
            self.aux_hidden,
            self.ctx_proj,
            self.ctx_normed,
            self.ctx_kv,
            self.ctx_cos_sin,
            self.ctx_act_q,
            self.ctx_act_sf,
            self.ctx_out_pad,
            self.hidden,
            self.residual_alt,
            self.normed,
            self.conv_coeff,
            self.conv_before,
            self.qkv,
            self.query,
            self.key,
            self.value,
            self.attended,
            self.attn_out,
            self.mlp_gu,
            self.mlp_act,
            self.mlp_out,
            self.head_hidden,
            self.draft_logits,
            self.selector_features,
            self.window_key,
            self.window_value,
            self.stage1_keys,
            self.shortlist_unary,
            self.shortlist_ids,
        ]


# ---------------------------------------------------------------------------
# Zero-allocation DFlash2 Context Absorber (target aux taps -> FP8 KV rings)
# ---------------------------------------------------------------------------


class PreparedGlm54DFlash2Context:
    """Project target auxiliary hidden states into DFlash2's 5 FP8 sliding-window KV rings."""

    def __init__(
        self,
        dflash_weights: Glm54DFlash2Weights,
        pool: ContinuationPool,
        scratch: Glm54DFlash2Scratch,
        *,
        use_persistent: bool = False,
    ) -> None:
        self.weights = dflash_weights
        self.config = dflash_weights.config
        self.pool = pool
        self.scratch = scratch
        self.device = dflash_weights.hidden_norm.device

        a = self.config.attention
        self.window = int(a.window)
        self.kv_heads = int(a.kv_heads)
        self.head_dim = int(a.key_dim)
        self.eps = float(self.config.text["rms_norm_eps"])

        base = pool.reserved_backing
        base_ptr = base.data_ptr()
        offset_pairs: list[list[int]] = []
        tok_stride = head_stride = None
        for idx in range(self.config.layers):
            kc = pool.reserved_region(f"draft{idx}.key")
            vc = pool.reserved_region(f"draft{idx}.value")
            if tok_stride is None:
                tok_stride, head_stride = int(kc.stride(1)), int(kc.stride(2))
            offset_pairs.append([int(kc.data_ptr() - base_ptr), int(vc.data_ptr() - base_ptr)])
        assert tok_stride is not None and head_stride is not None
        self.tok_stride = tok_stride
        self.head_stride = head_stride
        kv_offsets = torch.tensor(offset_pairs, dtype=torch.int64, device=self.device)
        if use_persistent:
            kv_offsets = persistent_copy(kv_offsets)
            record_numeric_tensor(kv_offsets)
        self.kv_offsets = kv_offsets

    def prepare_prefill_capture(
        self,
        metadata: Metadata,
        *,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
        """Compute compact prefill capture window and slots before target decoder execution."""
        s = self.scratch
        m = int(num_tokens)
        out_rows = min(m, self.window)
        has_rotary = metadata.rotary_positions is not None
        is_3d = bool(has_rotary and metadata.rotary_positions.ndim == 2 and metadata.rotary_positions.shape[1] == 3)
        rotary_ptr = (
            metadata.rotary_positions.contiguous()
            if has_rotary
            else metadata.positions
        )
        _pack_prefill_dflash_ctx_kernel[(out_rows,)](
            metadata.positions,
            rotary_ptr,
            metadata.starts,
            metadata.lengths,
            metadata.state_rows,
            s.ctx_src_idx[:out_rows],
            s.ctx_live_mask[:out_rows],
            s.ctx_slots[:out_rows],
            s.ctx_rope_pos[:out_rows],
            out_rows,
            m,
            WINDOW=self.window,
            IS_3D=is_3d,
            HAS_ROTARY=has_rotary,
            num_warps=4,
        )
        aux_buf = s.aux_hidden[:out_rows]
        if m > self.window:
            return aux_buf, s.ctx_src_idx[:out_rows], s.ctx_live_mask[:out_rows], out_rows
        return aux_buf, None, None, out_rows

    def absorb_rows(
        self,
        aux_hidden: torch.Tensor,
        rope_positions: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        """Project ``aux_hidden [N, 5*6144]`` and scatter FP8 K/V into ``draft{0..4}.{key,value}``."""
        w = self.weights
        s = self.scratch
        n = int(aux_hidden.shape[0])
        h = int(self.config.text["hidden_size"])
        proj = s.ctx_proj[:n]
        normed = s.ctx_normed[:n]
        kv = s.ctx_kv[:n]
        cos_sin = s.ctx_cos_sin[:n]

        run_linear_into(
            aux_hidden,
            w.projection,
            proj,
            act_q=s.ctx_act_q,
            act_sf=s.ctx_act_sf,
            out_pad_buf=s.ctx_out_pad,
            workspace=s.workspace,
        )
        block_h, nw = _row_norm_launch_config(h)
        _qwen3_rmsnorm[(n,)](
            proj,
            w.hidden_norm,
            proj,
            normed,
            0,
            h,
            proj.stride(0),
            normed.stride(0),
            self.eps,
            block_h,
            False,
            num_warps=nw,
        )
        run_linear_into(
            normed,
            w.context_kv,
            kv,
            act_q=s.ctx_act_q,
            act_sf=s.ctx_act_sf,
            out_pad_buf=s.ctx_out_pad,
            workspace=s.workspace,
        )
        rotary_cos_sin_into(rope_positions, w.inv_freq, cos_sin)
        context_kv_qwen3_norm_rope_scatter(
            kv,
            w.stacked_key_norms,
            cos_sin,
            slots,
            self.pool.reserved_backing,
            self.kv_offsets,
            kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            window=self.window,
            cache_tok_stride=self.tok_stride,
            cache_head_stride=self.head_stride,
            eps=self.eps,
        )

    def absorb_prefill(self, out_rows: int) -> None:
        s = self.scratch
        self.absorb_rows(
            s.aux_hidden[:out_rows],
            s.ctx_rope_pos[:out_rows],
            s.ctx_slots[:out_rows],
        )


# ---------------------------------------------------------------------------
# Zero-allocation SM103 DFlash2 5-Layer Parallel Block Drafter
# ---------------------------------------------------------------------------


class PreparedGlm54DFlash2Draft:
    """Zero-allocation SM103 5-layer DFlash2 block forward + top-16 shortlist + selector features."""

    def __init__(
        self,
        model_weights: Glm54ModelWeights,
        dflash_weights: Glm54DFlash2Weights,
        pool: ContinuationPool,
        scratch: Glm54DFlash2Scratch,
        *,
        batch: int,
        width: int,
        use_persistent: bool = False,
    ) -> None:
        self.model_weights = model_weights
        self.weights = dflash_weights
        self.config = dflash_weights.config
        self.pool = pool
        self.scratch = scratch
        self.batch = int(batch)
        self.width = int(width)
        self.block_size = int(self.config.block_size)
        self.tokens = self.batch * self.block_size
        self.draft_steps = max(self.width - 1, 0)
        self.device = dflash_weights.norm.device

        c = self.config.text
        a = self.config.attention
        self.hidden_size = int(c["hidden_size"])
        self.vocab_size = int(c["vocab_size"])
        self.eps = float(c["rms_norm_eps"])
        self.q_heads = int(a.heads)
        self.kv_heads = int(a.kv_heads)
        self.head_dim = int(a.key_dim)
        self.window = int(a.window)
        self.conv_group = int(self.config.conv_group_size)
        self.conv_taps = int(self.config.conv_kernel_size)
        self.top_k = int(c["dflash_config"]["selector_top_k"])
        self.pages_per_row = (self.window + self.block_size + DFLASH2_WINDOW_PAGE_TOKENS - 1) // DFLASH2_WINDOW_PAGE_TOKENS

        self.history_keys = tuple(pool.reserved_region(f"draft{i}.key") for i in range(self.config.layers))
        self.history_values = tuple(pool.reserved_region(f"draft{i}.value") for i in range(self.config.layers))

        def _persist(t: torch.Tensor) -> torch.Tensor:
            out = t.contiguous()
            if use_persistent:
                out = persistent_copy(out)
                record_numeric_tensor(out)
            return out

        self.page_table = _persist(
            torch.arange(self.batch * self.pages_per_row, dtype=torch.int32, device=self.device).view(
                self.batch, self.pages_per_row
            )
        )
        self.cu_seqlens_q = _persist(
            torch.arange(0, (self.batch + 1) * self.block_size, self.block_size, dtype=torch.int32, device=self.device)
        )
        self.k_descale = _persist(torch.ones((1,), dtype=torch.float32, device=self.device))
        self.v_descale = _persist(torch.ones((1,), dtype=torch.float32, device=self.device))
        self.vocab_offset = _persist(torch.zeros((1,), dtype=torch.int32, device=self.device))

        # Slice indices selecting positions [1 .. draft_steps] of each 8-token proposal block
        # (sample_from_anchor=False -> logit_offset=1).
        slice_idx = []
        for r in range(self.batch):
            for step in range(self.draft_steps):
                slice_idx.append(r * self.block_size + 1 + step)
        self.head_indices = _persist(torch.tensor(slice_idx, dtype=torch.int32, device=self.device))
        self.head_rows = len(slice_idx)

        # Single shared b12x non-causal sliding-window paged_decode plan reused across all 5 layers
        caps = paged_decode.Caps(
            device=self.device,
            num_q_heads=self.q_heads,
            num_kv_heads=self.kv_heads,
            head_dim_qk=self.head_dim,
            head_dim_vo=self.head_dim,
            page_size=DFLASH2_WINDOW_PAGE_TOKENS,
            max_batch=self.batch,
            max_q_per_req=self.block_size,
            window_left=self.window - 1,
            has_sinks=False,
            causal=bool(self.config.is_causal),
            kv_dtype=torch.float8_e4m3fn,
            caller_owned_placeholders=True,
        )
        self.attn_plan = paged_decode.plan(caps)
        self.attn_scratch = [
            torch.empty(spec.shape, dtype=spec.dtype, device=self.device)
            for spec in self.attn_plan.scratch_specs()
        ]
        self.block_lengths = torch.full((self.batch,), self.block_size, dtype=torch.int32, device=self.device)
        self.cache_seqlens = torch.zeros((self.batch,), dtype=torch.int32, device=self.device)
        self._window_k_view = self.scratch.window_key[: self.batch * self.pages_per_row]
        self._window_v_view = self.scratch.window_value[: self.batch * self.pages_per_row]
        self._window_capacity = self.pages_per_row * DFLASH2_WINDOW_PAGE_TOKENS
        self._window_strides = (
            self._window_capacity * self.kv_heads * self.head_dim,
            self.kv_heads * self.head_dim,
            self.head_dim,
        )
        # Pre-bind b12x paged_decode to stable scratch tensors (zero-alloc in-graph replay)
        self._attn_binding = paged_decode.bind(
            self.attn_plan,
            q=self.scratch.query[: self.tokens],
            k_cache=self._window_k_view,
            v_cache=self._window_v_view,
            page_table=self.page_table,
            cache_seqlens=self.cache_seqlens,
            cu_seqlens_q=self.cu_seqlens_q,
            output=self.scratch.attended[: self.tokens],
            scratch=self.attn_scratch,
            k_descale=self.k_descale,
            v_descale=self.v_descale,
        )

    def disposable_tensors(self) -> list[torch.Tensor]:
        return list(self.attn_scratch)

    def _run_conv_prepare(
        self,
        normed: torch.Tensor,
        conv: Glm54DFlash2ConvWeights,
        coeff_buf: torch.Tensor,
        before_buf: torch.Tensor,
    ) -> None:
        mm_bf16(
            normed,
            conv.projection.T,
            out=coeff_buf,
            out_dtype=torch.bfloat16,
            backend="cublaslt",
            workspace_buffer=self.scratch.workspace,
        )
        m = self.tokens
        block_h = 256 if m * triton.cdiv(self.hidden_size, 512) < 128 else 512
        _convolve_2d[(m, triton.cdiv(self.hidden_size, block_h))](
            normed,
            coeff_buf,
            conv.base,
            before_buf,
            self.hidden_size,
            self.conv_group,
            self.block_size,
            self.conv_taps,
            normed.stride(0),
            coeff_buf.stride(0),
            before_buf.stride(0),
            0,
            block_h,
            num_warps=4,
        )

    def _run_conv_finish_residual_norm(
        self,
        branch_out: torch.Tensor,
        coeff_buf: torch.Tensor,
        conv: Glm54DFlash2ConvWeights,
        residual_in: torch.Tensor,
        norm_weight: torch.Tensor,
        residual_out: torch.Tensor,
        norm_out: torch.Tensor,
        *,
        indices: torch.Tensor | None = None,
    ) -> None:
        block_h, nw = _row_norm_launch_config(self.hidden_size)
        indexed = indices is not None
        out_rows = int(indices.numel()) if indexed else self.tokens
        index_arg = indices if indexed else branch_out
        _convolve_residual_norm[(out_rows,)](
            branch_out,
            coeff_buf,
            conv.base,
            residual_in,
            norm_weight,
            index_arg,
            residual_out,
            norm_out,
            self.tokens if indexed else 0,
            self.hidden_size,
            self.conv_group,
            self.block_size,
            self.conv_taps,
            branch_out.stride(0),
            coeff_buf.stride(0),
            residual_in.stride(0),
            0 if indexed else residual_out.stride(0),
            norm_out.stride(0),
            1,
            self.eps,
            block_h,
            indexed,
            num_warps=nw,
        )

    def forward(
        self,
        *,
        active: torch.Tensor,
        before: torch.Tensor,
        rotary_offset: torch.Tensor,
        pending: torch.Tensor,
        state_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 5-layer DFlash2 block forward and return ``(unary [B, D, 16], ids [B, D, 16], features [B, D, 256])``."""
        s = self.scratch
        w = self.weights
        m = self.tokens
        b = self.batch
        d = self.draft_steps

        tok_ids = s.tok_idx[:m]
        rope_pos = s.rope_pos[:m]
        cos_sin = s.cos_sin[:m]
        hidden = s.hidden[:m]
        res_alt = s.residual_alt[:m]
        normed = s.normed[:m]
        coeff = s.conv_coeff[:m]
        before_buf = s.conv_before[:m]
        qkv = s.qkv[:m]
        query = s.query[:m]
        key = s.key[:m]
        value = s.value[:m]
        attended = s.attended[:m]
        attn_out = s.attn_out[:m]
        mlp_gu = s.mlp_gu[:m]
        mlp_act = s.mlp_act[:m]
        mlp_out = s.mlp_out[:m]

        # 1. Pack [anchor, mask, ..., mask] + 1D temporal RoPE + staged cache lengths
        _pack_dflash_block_inputs_kernel[(m,)](
            active,
            before,
            rotary_offset,
            pending,
            tok_ids,
            rope_pos,
            self.block_lengths,
            self.cache_seqlens,
            BATCH=b,
            BLOCK_SIZE=self.block_size,
            WINDOW=self.window,
            MASK_TOKEN=int(self.config.noise_token),
            num_warps=1,
        )
        tok_ids.clamp_(0, self.vocab_size - 1)
        torch.index_select(self.model_weights.embedding, 0, tok_ids, out=hidden)
        rotary_cos_sin_into(rope_pos, w.inv_freq, cos_sin)

        # 2. Input RMSNorm for Layer 0
        block_h, nw = _row_norm_launch_config(self.hidden_size)
        _qwen3_rmsnorm[(m,)](
            hidden,
            w.layers[0].input_norm,
            hidden,
            normed,
            0,
            self.hidden_size,
            hidden.stride(0),
            normed.stride(0),
            self.eps,
            block_h,
            False,
            num_warps=nw,
        )

        # 3. Five Qwen3 non-causal sliding-window draft layers with SM103 MXFP8 GEMMs
        half = self.head_dim // 2
        half_block, heads_per_cta, qkv_nw = _qkv_qwen3_norm_rope_config(self.q_heads, self.kv_heads, self.head_dim)
        qkv_grid = ((self.q_heads + 2 * self.kv_heads) // heads_per_cta, m)
        cur_res = hidden
        next_res = res_alt
        num_layers = len(w.layers)

        for layer_idx, layer in enumerate(w.layers):
            # 3a. Pre-attention dynamic conv + MXFP8 QKV
            self._run_conv_prepare(normed, layer.attention_conv, coeff, before_buf)
            run_linear_into(
                before_buf,
                layer.qkv,
                qkv,
                act_q=s.ctx_act_q,
                act_sf=s.ctx_act_sf,
                out_pad_buf=s.ctx_out_pad,
                workspace=s.workspace,
            )
            # 3b. Fused Q/K Qwen3RMSNorm + NeoX RoPE + contiguous V
            _qkv_qwen3_norm_rope[qkv_grid](
                qkv,
                layer.query_norm,
                layer.key_norm,
                cos_sin,
                query,
                key,
                value,
                qkv.stride(0),
                cos_sin.stride(0),
                self.q_heads,
                self.kv_heads,
                self.head_dim,
                half,
                half_block,
                self.eps,
                heads_per_cta,
                num_warps=qkv_nw,
                enable_fp_fusion=False,
            )
            # 3c. Stage circular FP8 context ring + 8-token candidate block & run non-causal paged_decode
            _launch_window_stage(
                self.history_keys[layer_idx],
                self.history_values[layer_idx],
                key,
                value,
                self._window_k_view,
                self._window_v_view,
                before,
                state_rows,
                self.cu_seqlens_q[:b],
                self.block_lengths,
                self.block_lengths,
                rows=b,
                capacity=self._window_capacity,
                window=self.window,
                first_position=0,
                zero_pad=False,
                ok_strides=self._window_strides,
                ov_strides=self._window_strides,
            )
            paged_decode.run(self._attn_binding)

            # 3d. MXFP8 O-proj + fused post-attn dynamic conv / residual / post-attn RMSNorm
            run_linear_into(
                attended.reshape(m, self.q_heads * self.head_dim),
                layer.output,
                attn_out,
                act_q=s.ctx_act_q,
                act_sf=s.ctx_act_sf,
                out_pad_buf=s.ctx_out_pad,
                workspace=s.workspace,
            )
            self._run_conv_finish_residual_norm(
                attn_out,
                coeff,
                layer.attention_conv,
                cur_res,
                layer.post_attention_norm,
                next_res,
                normed,
            )
            cur_res, next_res = next_res, cur_res

            # 3e. Pre-MLP dynamic conv + MXFP8 SwiGLU
            self._run_conv_prepare(normed, layer.mlp_conv, coeff, before_buf)
            run_linear_into(
                before_buf,
                layer.mlp.gate_up,
                mlp_gu,
                act_q=s.ctx_act_q,
                act_sf=s.ctx_act_sf,
                out_pad_buf=s.ctx_out_pad,
                workspace=s.workspace,
            )
            glm54_silu_mul_into(mlp_gu, mlp_act)
            run_linear_into(
                mlp_act,
                layer.mlp.down,
                mlp_out,
                act_q=s.ctx_act_q,
                act_sf=s.ctx_act_sf,
                out_pad_buf=s.ctx_out_pad,
                workspace=s.workspace,
            )
            # 3f. Post-MLP fused conv + residual + next layer input_norm (or final indexed norm!)
            if layer_idx + 1 < num_layers:
                self._run_conv_finish_residual_norm(
                    mlp_out,
                    coeff,
                    layer.mlp_conv,
                    cur_res,
                    w.layers[layer_idx + 1].input_norm,
                    next_res,
                    normed,
                )
                cur_res, next_res = next_res, cur_res
            else:
                head_h = s.head_hidden[: self.head_rows]
                self._run_conv_finish_residual_norm(
                    mlp_out,
                    coeff,
                    layer.mlp_conv,
                    cur_res,
                    w.norm,
                    next_res,
                    head_h,
                    indices=self.head_indices,
                )

        # 4. Shared target MXFP8 lm_head over the B*(W-1) proposal positions only
        head_h = s.head_hidden[: self.head_rows]
        logits = s.draft_logits[: self.head_rows]
        run_linear_into(
            head_h,
            self.model_weights.lm_head,
            logits,
            act_q=s.ctx_act_q,
            act_sf=s.ctx_act_sf,
            out_pad_buf=s.ctx_out_pad,
            workspace=s.workspace,
        )

        # 5. Zero-alloc two-stage BF16 top-16 shortlist + candidate selector hidden projection
        tile, tpc, num_chunks, s1_nw = _plan_stage1(self.head_rows, self.vocab_size, self.top_k)
        k_pad = max(2, triton.next_power_of_2(self.top_k))
        total_cands = num_chunks * self.top_k
        s1_keys = s.stage1_keys[: self.head_rows, :total_cands]
        _topk_stage1[(self.head_rows, num_chunks)](
            logits,
            self.vocab_offset,
            s1_keys,
            logits.stride(0),
            self.vocab_size,
            self.vocab_size,
            self.top_k,
            k_pad,
            tile,
            tpc,
            num_chunks,
            False,
            num_warps=s1_nw,
        )
        block_s2, s2_nw = _stage2_launch_config(total_cands, k_pad)
        unary_2d = s.shortlist_unary[: self.head_rows]
        ids_2d = s.shortlist_ids[: self.head_rows]
        _topk_stage2[(self.head_rows,)](
            s1_keys,
            self.vocab_offset,
            unary_2d,
            ids_2d,
            total_cands,
            block_s2,
            self.top_k,
            k_pad,
            self.vocab_size,
            0,
            1.0,
            1.0,
            False,
            False,
            False,
            num_warps=s2_nw,
        )

        sel_feat_2d = s.selector_features[: self.head_rows]
        mm_bf16(
            head_h,
            w.selector.projection.T,
            out=sel_feat_2d,
            out_dtype=torch.bfloat16,
            backend="cublaslt",
            workspace_buffer=s.workspace,
        )
        return (
            unary_2d.view(b, d, self.top_k),
            ids_2d.view(b, d, self.top_k),
            sel_feat_2d.view(b, d, -1),
        )


# ---------------------------------------------------------------------------
# Speculative preparation & captured round (DFlash2 draft -> 106L verify -> commit -> absorb)
# ---------------------------------------------------------------------------


class Glm54DFlash2SpeculativePreparation:
    """Shared state and reusable scratch for GLM-5.4 DFlash2 speculative rounds."""

    def __init__(
        self,
        weights: Glm54ModelWeights,
        dflash_weights: Glm54DFlash2Weights,
        pool: ContinuationPool,
        requests,
        inputs,
        *,
        decode_scratch: Glm54DecoderScratch,
        dflash_scratch: Glm54DFlash2Scratch,
        dflash_context: PreparedGlm54DFlash2Context,
        lm_head_scratch: Glm54LmHeadScratch,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        session,
        shard,
        kernel_cache: Path,
        queue_header: torch.Tensor | None = None,
        shared_stream: torch.cuda.Stream | None = None,
        compute_sms: int | None = None,
        shadow_heads=None,
        shadow_next_heads=None,
        mla_workspace: torch.Tensor | None = None,
        max_batch: int = 4,
        max_width: int = 8,
        use_persistent: bool = False,
    ) -> None:
        self.weights = weights
        self.dflash_weights = dflash_weights
        self.config: Glm54Config = weights.config
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.decode_scratch = decode_scratch
        self.dflash_scratch = dflash_scratch
        self.dflash_context = dflash_context
        self.lm_head_scratch = lm_head_scratch
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.session = session
        self.shard = shard
        self.kernel_cache = kernel_cache
        self.queue_header = queue_header
        self.shared_stream = shared_stream
        self.compute_sms = compute_sms
        self.shadow_heads = shadow_heads
        self.shadow_next_heads = shadow_next_heads
        self.mla_workspace = mla_workspace
        self.use_persistent = bool(use_persistent)

        device = pool.backing.device
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

        mb = int(max_batch)
        mw = int(max_width)
        mbw = mb * mw
        h = self.config.hidden_size
        v = requests.vocab_size
        top_k = int(dflash_weights.config.text["dflash_config"]["selector_top_k"])
        self.shared_probabilities = torch.zeros((mb, max(mw - 1, 1), v), dtype=torch.float32, device=device)
        self.shared_support_ids = torch.zeros((mb, max(mw - 1, 1), top_k), dtype=torch.int64, device=device)
        self.shared_support_probs = torch.zeros((mb, max(mw - 1, 1), top_k), dtype=torch.float32, device=device)
        self.shared_target_embeds = torch.empty((mbw, h), dtype=torch.bfloat16, device=device)
        self.shared_target_hidden = torch.empty((mbw, h), dtype=torch.bfloat16, device=device)
        self.shared_target_ws = {
            k: torch.empty(shape, dtype=dtype, device=device)
            for k, (shape, dtype) in PreparedSpeculativeDistributions.scratch_layout(mb, mw, v).items()
        }
        self.shared_verify_ws = {
            k: torch.empty(shape, dtype=dtype, device=device)
            for k, (shape, dtype) in PreparedStochasticVerification.scratch_layout(mb, mw, v).items()
        }
        self._draft_owners: list[PreparedGlm54DFlash2Draft] = []

    def disposable_tensors(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = [
            self.shared_probabilities,
            self.shared_support_ids,
            self.shared_support_probs,
            self.shared_target_embeds,
            self.shared_target_hidden,
            *self.shared_target_ws.values(),
            *self.shared_verify_ws.values(),
        ]
        for d in self._draft_owners:
            out.extend(d.disposable_tensors())
        return out

    def build_target_decoder(self, batch: int, width: int) -> PreparedGlm54Decoder:
        tokens = batch * width
        scratch = self.decode_scratch.slice(tokens, self.config, batch_size=batch, is_prefill=False)
        return PreparedGlm54Decoder(
            self.weights,
            scratch,
            kernel_cache=self.kernel_cache,
            is_prefill=False,
            queue_header=self.queue_header,
            shared_stream=self.shared_stream,
            compute_sms=self.compute_sms,
            shadow_heads=self.shadow_heads,
            shadow_next_heads=self.shadow_next_heads,
            mla_workspace=self.mla_workspace,
        )

    def build_draft(self, batch: int, width: int) -> PreparedGlm54DFlash2Draft:
        draft = PreparedGlm54DFlash2Draft(
            self.weights,
            self.dflash_weights,
            self.pool,
            self.dflash_scratch,
            batch=batch,
            width=width,
            use_persistent=self.use_persistent,
        )
        self._draft_owners.append(draft)
        return draft


class PreparedGlm54DFlash2Round:
    """Captured single-GPU GLM-5.4 DFlash2 parallel block draft -> 106L verify -> commit -> absorb round."""

    def __init__(self, owner: Glm54DFlash2SpeculativePreparation, batch: int, width: int, name: str) -> None:
        self.owner = owner
        self.batch = int(batch)
        self.width = int(width)
        self.name = name

        o, b, w = owner, self.batch, self.width
        device = o.pool.backing.device
        blocks = int(o.inputs.page_tables.shape[1])
        v = o.requests.vocab_size
        bw = b * w
        d = max(w - 1, 1)
        top_k = int(o.dflash_weights.config.text["dflash_config"]["selector_top_k"])

        self.validator = prepare_batch(
            o.inputs,
            o.requests,
            Metadata.allocate(b, b, blocks, device, max_query_tokens=1),
            mode="decode",
            shard=o.shard,
            pool=o.pool,
            page_tokens=PAGE_TOKENS,
        )
        self.validation = PreparedAllReduce(
            self.validator.validation_input,
            self.validator.validation_sum,
            runtime=None,
            coordinator=None,
            session=o.session,
            name=f"{name}.validation",
        )
        self.decoder = o.build_target_decoder(b, w)
        self.draft = o.build_draft(b, w) if w > 1 else None

        self.drafts = torch.zeros((b, d), dtype=torch.int64, device=device)
        self.valid = torch.zeros((b, d), dtype=torch.bool, device=device)
        self.probabilities = o.shared_probabilities.reshape(-1)[: b * d * v].view(b, d, v)
        self.support_ids = o.shared_support_ids.reshape(-1)[: b * d * top_k].view(b, d, top_k)
        self.support_probs = o.shared_support_probs.reshape(-1)[: b * d * top_k].view(b, d, top_k)
        self.candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.target_tok_idx = torch.zeros((bw,), dtype=torch.int64, device=device)
        self.target_embeds = o.shared_target_embeds[:bw]
        self.target_hidden = o.shared_target_hidden[:bw]

        self.target_seq_pos = torch.empty((bw,), dtype=torch.int32, device=device)
        self.target_pos_1d = torch.empty((bw,), dtype=torch.int64, device=device)
        self.target_slot_map = torch.empty((bw,), dtype=torch.int32, device=device)
        self.target_state_slots = torch.empty((bw,), dtype=torch.int32, device=device)
        self.target_req = torch.empty((bw,), dtype=torch.int32, device=device)
        self.target_seq_lens = torch.empty((b,), dtype=torch.int32, device=device)
        self.target_block_table = torch.full((b, blocks), -1, dtype=torch.int32, device=device)

        def _slice_ws(shared_ws: dict[str, torch.Tensor], layout: dict[str, tuple[tuple[int, ...], torch.dtype]]):
            out = {}
            for k, (shape, dtype) in layout.items():
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                out[k] = shared_ws[k].reshape(-1)[:numel].view(*shape)
                assert out[k].dtype == dtype
            return out

        self.sampling_scratch = {
            "target": _slice_ws(o.shared_target_ws, PreparedSpeculativeDistributions.scratch_layout(b, w, v)),
            "verify": _slice_ws(o.shared_verify_ws, PreparedStochasticVerification.scratch_layout(b, w, v)),
        }

        row_args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        limits = o.inputs.query_lengths[:b]
        target_logits = o.lm_head_scratch.logits[:bw].view(b, w, v)
        draft_slice = self.drafts[:, : max(w - 1, 0)]
        prob_slice = self.probabilities[:, : max(w - 1, 0), :]
        valid_slice = self.valid[:, : max(w - 1, 0)]
        row_offsets = torch.arange(0, bw, w, dtype=torch.int32, device=device)
        if o.use_persistent:
            row_offsets = persistent_copy(row_offsets)
            record_numeric_tensor(row_offsets)
        self._row_offsets = row_offsets

        self.target_dist = PreparedSpeculativeDistributions(
            target_logits,
            *row_args,
            draft_slice,
            token_limits=limits,
            row_offsets=row_offsets,
            workspace=self.sampling_scratch["target"],
        )
        self.target_dist.prepare()

        self.verify = PreparedStochasticVerification(
            prob_slice,
            draft_slice,
            self.target_dist.probabilities,
            *row_args,
            rng=o.rng,
            draft_valid=valid_slice,
            target_valid=self.target_dist.valid,
            token_limits=limits,
            workspace=self.sampling_scratch["verify"],
        )
        self.verify.prepare()

        self.commit = PreparedSpeculativeCommit(
            o.requests,
            self.verify.output,
            self.candidates,
            *row_args[1:],
            o.completion,
            o.frame,
            o.sequence,
            logits=target_logits,
            rng=o.rng,
            draft_context_lag=0,
            token_limits=limits,
        )
        self.commit.prepare()

        self.target_dist.functional(session=o.session)
        self.verify.functional(session=o.session)
        self.commit.functional(session=o.session)
        self.validation.functional(session=o.session)
        self.validator.functional()

        self._selector_dict = o.dflash_weights.selector.as_dict()
        self.compilation_variant = (
            "grammar"
            if getattr(self.target_dist, "grammar_delivery", None) is not None
            or getattr(self.commit, "grammar_delivery", None) is not None
            else "shared"
        )

    def __call__(self) -> None:
        self.forward()

    def forward(self) -> None:
        o, b, w = self.owner, self.batch, self.width
        bw = b * w
        device = o.inputs.token_ids.device
        slots = o.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        limits = o.inputs.query_lengths[:b]

        # 1. Validate active rows & target page table bounds for [before, before + limits)
        validation, present = self.validator.validate()
        before = o.requests.consumed_tokens[safe]
        end = before + limits
        pages = o.inputs.page_tables[safe]
        block_ids = torch.arange(pages.shape[1], device=device)
        required = block_ids < (end[:, None] + PAGE_TOKENS - 1) // PAGE_TOKENS
        bad = (limits < 1) | (limits > w) | (end > pages.shape[1] * PAGE_TOKENS)
        bad |= (required & ((pages < 0) | (pages >= o.pool.memory_capacity[1]))).any(1)
        slot_ids = torch.arange(o.requests.capacity, device=device)
        bad_slots = ((slot_ids[:, None] == slots[None]) & bad[None]).any(1)
        validation[0, : o.requests.capacity].add_(bad_slots)

        validated = self.validator.begin(self.validation(validation), present=present)
        active = validated.lengths > 0
        state_rows = o.inputs.request_state_rows[safe, 0]
        pending = o.requests.pending_token[safe]
        rotary_offset = gather_rotary_offset(o.pool.rotary_offset, state_rows)

        # 2. Single-pass parallel DFlash2 block forward + fused candidate-selector sampling walk
        draft_slice = self.drafts[:, : max(w - 1, 0)]
        prob_slice = self.probabilities[:, : max(w - 1, 0), :]
        valid_slice = self.valid[:, : max(w - 1, 0)]
        if w > 1:
            assert self.draft is not None
            base_offset = torch.where(o.draft_generation[safe] == o.requests.generation[safe], o.draft_offset[safe], 0)
            seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
            unary, shortlist_ids, selector_features = self.draft.forward(
                active=active,
                before=before,
                rotary_offset=rotary_offset,
                pending=pending,
                state_rows=state_rows,
            )
            block_state = {
                "support_ids": self.support_ids,
                "support_probabilities": self.support_probs,
                "sampled": draft_slice,
                "valid": valid_slice,
            }
            initial_pred = torch.where(active, pending, 0)
            fused_selector_draft_walk(
                self._selector_dict,
                selector_features,
                unary,
                shortlist_ids,
                initial_pred,
                o.requests,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                o.inputs.live_rows,
                seed,
                base_offset,
                block_state,
                active=active,
                limits=limits,
                compact=True,
                valid_vocabulary=o.requests.vocab_size,
            )
            # Scatter exact 16-entry sparse draft support into dense [B, W-1, V] for exact verification
            # across all request policies including top_k=-1 (GLM-5.4 default) and grammar masks.
            prob_slice.zero_()
            prob_slice.scatter_add_(2, self.support_ids, self.support_probs)

            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            o.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), o.draft_offset))
            o.draft_generation.copy_(torch.where(matched, o.requests.generation, o.draft_generation))

        # 3. Target 106L LoopLM verification capturing 5 DFlash2 aux taps [82, 88, 94, 100, 106]
        self.candidates[:, 0].copy_(pending)
        if w > 1:
            self.candidates[:, 1:].copy_(draft_slice)

        gd = getattr(self.target_dist, "grammar_delivery", None)
        if gd is not None:
            row_counts = torch.where(active, limits, 0).to(torch.int32)
            num_tokens_t = row_counts.sum().view(1)
            publish_grammar_proposals(
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                self._row_offsets,
                row_counts,
                o.inputs.live_rows,
                num_tokens_t,
                draft_slice,
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )

        self.target_block_table.copy_(pages)
        _pack_target_verify_kernel[(bw,)](
            active,
            limits,
            before,
            rotary_offset,
            state_rows,
            self.target_block_table,
            self.target_seq_pos,
            self.target_pos_1d,
            self.target_slot_map,
            self.target_state_slots,
            self.target_req,
            self.target_seq_lens,
            BATCH=b,
            WIDTH=w,
            TABLE_WIDTH=int(self.target_block_table.shape[1]),
            PAGE_SIZE=PAGE_TOKENS,
            num_warps=4,
        )
        self.target_tok_idx.copy_(self.candidates.reshape(-1))
        self.target_tok_idx.clamp_(0, o.config.vocab_size - 1)
        torch.index_select(o.weights.embedding, 0, self.target_tok_idx, out=self.target_embeds)

        aux_buf = o.dflash_scratch.aux_hidden[:bw]
        self.decoder.forward(
            self.target_embeds,
            o.pool,
            positions=self.target_pos_1d,
            seq_positions=self.target_seq_pos,
            slot_mapping=self.target_slot_map,
            block_table=self.target_block_table,
            requests=self.target_req,
            state_slots=self.target_state_slots,
            seq_lens=self.target_seq_lens,
            out_hidden=self.target_hidden,
            apply_final_norm=True,
            dflash_aux=aux_buf,
            dflash_tap_ids=o.dflash_weights.config.target_layers,
        )
        target_logits = o.lm_head_scratch.project(self.target_hidden, o.weights.lm_head).view(b, w, -1)

        # 4. Lossless stochastic chain verification & request-state commit (draft_context_lag = 0)
        self.target_dist.run(
            self.sampling_scratch["target"],
            target_logits,
            candidates=draft_slice,
            **({"row_offsets": self._row_offsets} if gd is not None else {}),
        )
        acceptance = self.verify.run(
            self.sampling_scratch["verify"],
            prob_slice,
            self.sampling_scratch["target"]["probabilities"],
            self.sampling_scratch["target"]["valid"],
            drafts=draft_slice,
            draft_valid=valid_slice,
        )
        committed = self.commit(target_logits, acceptance=acceptance, inputs=self.candidates)
        counts = committed.emitted_count

        # Save endpoint normalized hidden state for resume sampling.
        row_arange = torch.arange(b, device=device)
        endpoint_idx = row_arange * w + (counts - 1).clamp(0, w - 1).long()
        selected_h = self.target_hidden.index_select(0, endpoint_idx)
        save_hidden(selected_h, o.pool.last_hidden, state_rows, (counts > 0).int())

        # 5. Absorb ONLY accepted target aux rows [0..counts[r]) into DFlash2 FP8 KV rings (lag = 0)
        ctx_slots = o.dflash_scratch.ctx_slots[:bw]
        ctx_rope = o.dflash_scratch.ctx_rope_pos[:bw]
        _pack_verify_dflash_ctx_kernel[(bw,)](
            active,
            counts,
            before,
            rotary_offset,
            state_rows,
            ctx_slots,
            ctx_rope,
            BATCH=b,
            WIDTH=w,
            WINDOW=o.dflash_context.window,
            num_warps=4,
        )
        o.dflash_context.absorb_rows(aux_buf, ctx_rope, ctx_slots)


__all__ = [
    "DEFAULT_DFLASH2_SNAPSHOT",
    "EXPECTED_GLM54_DFLASH2",
    "Glm54DFlash2ConvWeights",
    "Glm54DFlash2LayerWeights",
    "Glm54DFlash2Scratch",
    "Glm54DFlash2SelectorWeights",
    "Glm54DFlash2SpeculativePreparation",
    "Glm54DFlash2Weights",
    "PreparedGlm54DFlash2Context",
    "PreparedGlm54DFlash2Draft",
    "PreparedGlm54DFlash2Round",
    "REPOSITORY",
    "load_glm54_dflash2_config",
    "normalize_glm54_dflash2_dict",
]
