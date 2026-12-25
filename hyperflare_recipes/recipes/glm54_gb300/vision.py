# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured GLM-5.4 BF16 vision tower supporting both still images and multi-frame video clips.

Matches upstream ``GlmLoopVisionModel`` geometry:
  - 24 ViT blocks (``hidden_size=1024``, ``num_heads=16``, ``head_dim=64``, ``intermediate_size=4096``)
  - 3D temporal patch embedding (``patch_size=14``, ``temporal_patch_size=2``, ``in_channels=3`` -> ``1176``)
  - Axial 2D RoPE (``rope_theta=10000.0``), Q/K RMSNorm and block RMSNorm with ``rms_norm_eps=1e-5``
  - 2x2 spatial Conv2d downsample (``4096 -> 6144``) + LayerNorm/GELU/SwiGLU patch merger (``6144 <-> 10240``)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container

VISION_DEPTH = 24
VISION_HIDDEN = 1024
VISION_HEADS = 16
VISION_HEAD_DIM = 64
VISION_INTERMEDIATE = 4096
VISION_OUT_HIDDEN = 6144
VISION_MERGER_INTERMEDIATE = 10240
VISION_PATCH_SIZE = 14
VISION_TEMPORAL_PATCH_SIZE = 2
VISION_SPATIAL_MERGE_SIZE = 2
VISION_IN_CHANNELS = 3
VISION_PATCH_WIDTH = VISION_IN_CHANNELS * VISION_TEMPORAL_PATCH_SIZE * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 1176
VISION_RMS_NORM_EPS = 1e-5
VISION_ROPE_THETA = 10000.0


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = VISION_RMS_NORM_EPS) -> torch.Tensor:
    orig = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig) * weight


def compute_vision_axial_rope(
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute axial 2D RoPE ``(cos, sin)`` of shape ``[patches, 64]`` from ``position_ids [patches, 2]``."""
    freqs = position_ids[..., None].float() * inv_freq
    freqs = freqs.flatten(1)
    cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1)
    sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1)
    return cos, sin


@triton.jit
def _vision_rope_inplace_kernel(
    QPtr,
    KPtr,
    CosPtr,
    SinPtr,
    NPatches,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
):
    p = tl.program_id(0)
    if p >= NPatches:
        return
    d = tl.arange(0, HALF)
    h = tl.arange(0, HEADS)[:, None]
    cos_base = p.to(tl.int64) * (2 * HALF)
    c = tl.load(CosPtr + cos_base + d)[None, :]
    s = tl.load(SinPtr + cos_base + d)[None, :]
    tok_base = p.to(tl.int64) * (HEADS * 2 * HALF)
    off1 = tok_base + h * (2 * HALF) + d[None, :]
    off2 = off1 + HALF
    q1 = tl.load(QPtr + off1).to(tl.float32)
    q2 = tl.load(QPtr + off2).to(tl.float32)
    tl.store(QPtr + off1, (q1 * c - q2 * s).to(tl.bfloat16))
    tl.store(QPtr + off2, (q2 * c + q1 * s).to(tl.bfloat16))
    k1 = tl.load(KPtr + off1).to(tl.float32)
    k2 = tl.load(KPtr + off2).to(tl.float32)
    tl.store(KPtr + off1, (k1 * c - k2 * s).to(tl.bfloat16))
    tl.store(KPtr + off2, (k2 * c + k1 * s).to(tl.bfloat16))


def apply_vision_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    """Apply half-rotated 2D axial RoPE in FP32 in-place to contiguous BF16 ``q, k [P, 16, 64]``."""
    seq_len = int(q.shape[0])
    if seq_len == 0:
        return
    _vision_rope_inplace_kernel[(seq_len,)](
        q,
        k,
        cos,
        sin,
        seq_len,
        HEADS=VISION_HEADS,
        HALF=VISION_HEAD_DIM // 2,
        num_warps=4,
    )


def apply_vision_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply half-rotated 2D axial RoPE in FP32 to ``q, k [patches, 16, 64]``."""
    orig_q, orig_k = q.dtype, k.dtype
    qf, kf = q.float(), k.float()
    c = cos.unsqueeze(-2)
    s = sin.unsqueeze(-2)
    half = qf.shape[-1] // 2
    q_rot = torch.cat((-qf[..., half:], qf[..., :half]), dim=-1)
    k_rot = torch.cat((-kf[..., half:], kf[..., :half]), dim=-1)
    return (qf * c + q_rot * s).to(orig_q), (kf * c + k_rot * s).to(orig_k)


def build_vision_grid_metadata(
    grid_thw: torch.Tensor,
    *,
    spatial_merge_size: int = VISION_SPATIAL_MERGE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(position_ids [P, 2] int64, cu_seqlens [N+1] int32)`` for images or flattened video frame pairs.

    Matches upstream ``get_vision_position_ids`` and ``get_vision_attention_seqlens``:
    each ``(t, h, w)`` entry yields ``t`` independent ``(h, w)`` frames arranged in
    ``(h // merge, w // merge, merge, merge)`` spatial-merge order.
    """
    device = grid_thw.device
    pos_list: list[torch.Tensor] = []
    seqlens: list[int] = [0]
    m = int(spatial_merge_size)
    for row in grid_thw.tolist():
        t, h, w = int(row[0]), int(row[1]), int(row[2])
        hpos = torch.arange(h, dtype=torch.int64, device=device).unsqueeze(1).expand(-1, w)
        hpos = hpos.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
        wpos = torch.arange(w, dtype=torch.int64, device=device).unsqueeze(0).expand(h, -1)
        wpos = wpos.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
        frame_pos = torch.stack((hpos, wpos), dim=-1)
        if t > 1:
            pos_list.append(frame_pos.repeat(t, 1))
        else:
            pos_list.append(frame_pos)
        for _ in range(t):
            seqlens.append(seqlens[-1] + h * w)
    position_ids = torch.cat(pos_list, dim=0) if pos_list else torch.empty((0, 2), dtype=torch.int64, device=device)
    cu_seqlens = torch.tensor(seqlens, dtype=torch.int32, device=device)
    return position_ids, cu_seqlens


@dataclass(frozen=True)
class VisionMetadata:
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, grids: int, device: torch.device | str) -> VisionMetadata:
        if patches <= 0 or patches % 4 != 0 or grids <= 0:
            raise ValueError("GLM-5.4 vision requires positive grid count and patch capacity divisible by 4")
        return cls(
            torch.zeros((patches, 2), dtype=torch.int64, device=device),
            torch.zeros(grids + 1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class VisionScratch:
    """Shared zero-allocation scratch reused across all GLM-5.4 vision graph buckets."""

    max_patches: int
    hidden: torch.Tensor
    normed: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attention: torch.Tensor
    projected: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    merged: torch.Tensor
    merger_proj: torch.Tensor
    merger_gate: torch.Tensor
    merger_up: torch.Tensor
    output: torch.Tensor
    # Backing slabs kept alive for disposable_tensors tracking.
    _backing: tuple[torch.Tensor, ...]

    @classmethod
    def allocate(
        cls,
        patches: int,
        device: torch.device | str,
        *,
        workspace: torch.Tensor | None = None,
        backing_slabs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> VisionScratch:
        del workspace
        if patches <= 0 or patches % 4 != 0:
            raise ValueError("GLM-5.4 vision patch capacity must be positive and divisible by 4")

        tokens = patches // 4
        slab_ab_elems = max(patches * VISION_INTERMEDIATE, tokens * VISION_MERGER_INTERMEDIATE)
        hidden_elems = patches * VISION_HIDDEN
        slab_c_elems = max(patches * VISION_HIDDEN, tokens * VISION_OUT_HIDDEN)

        # Vision graphs execute strictly serialized with decoder graphs on Helios's single compute
        # stream, so backing_slabs safely aliases decoder MLA scratch (reclaiming ~736 MiB HBM).
        if (
            backing_slabs is not None
            and backing_slabs[0].dtype == torch.bfloat16
            and backing_slabs[1].dtype == torch.bfloat16
            and backing_slabs[0].numel() >= 2 * slab_ab_elems
            and backing_slabs[1].numel() >= 2 * hidden_elems + slab_c_elems
        ):
            ab_flat = backing_slabs[0].reshape(-1)
            hc_flat = backing_slabs[1].reshape(-1)
            slab_a = ab_flat[:slab_ab_elems]
            slab_b = ab_flat[slab_ab_elems : 2 * slab_ab_elems]
            hidden = hc_flat[:hidden_elems].view(patches, VISION_HIDDEN)
            normed = hc_flat[hidden_elems : 2 * hidden_elems].view(patches, VISION_HIDDEN)
            slab_c = hc_flat[2 * hidden_elems : 2 * hidden_elems + slab_c_elems]
        else:
            hidden = torch.zeros((patches, VISION_HIDDEN), dtype=torch.bfloat16, device=device)
            normed = torch.zeros((patches, VISION_HIDDEN), dtype=torch.bfloat16, device=device)
            slab_a = torch.zeros((slab_ab_elems,), dtype=torch.bfloat16, device=device)
            slab_b = torch.zeros((slab_ab_elems,), dtype=torch.bfloat16, device=device)
            slab_c = torch.zeros((slab_c_elems,), dtype=torch.bfloat16, device=device)

        qkv_elems = patches * 3 * VISION_HIDDEN
        attn_elems = patches * VISION_HIDDEN
        return cls(
            max_patches=patches,
            hidden=hidden,
            normed=normed,
            qkv=slab_a[:qkv_elems].view(patches, 3 * VISION_HIDDEN),
            query=slab_b[:attn_elems].view(patches, VISION_HEADS, VISION_HEAD_DIM),
            key=slab_b[attn_elems : 2 * attn_elems].view(patches, VISION_HEADS, VISION_HEAD_DIM),
            value=slab_b[2 * attn_elems : 3 * attn_elems].view(patches, VISION_HEADS, VISION_HEAD_DIM),
            attention=slab_a[:attn_elems].view(patches, VISION_HIDDEN),
            projected=slab_c[:attn_elems].view(patches, VISION_HIDDEN),
            gate=slab_a[: patches * VISION_INTERMEDIATE].view(patches, VISION_INTERMEDIATE),
            up=slab_b[: patches * VISION_INTERMEDIATE].view(patches, VISION_INTERMEDIATE),
            merged=slab_b[: tokens * VISION_OUT_HIDDEN].view(tokens, VISION_OUT_HIDDEN),
            merger_proj=slab_c[: tokens * VISION_OUT_HIDDEN].view(tokens, VISION_OUT_HIDDEN),
            merger_gate=slab_a[: tokens * VISION_MERGER_INTERMEDIATE].view(tokens, VISION_MERGER_INTERMEDIATE),
            merger_up=slab_b[: tokens * VISION_MERGER_INTERMEDIATE].view(tokens, VISION_MERGER_INTERMEDIATE),
            output=slab_c[: tokens * VISION_OUT_HIDDEN].view(tokens, VISION_OUT_HIDDEN),
            _backing=(hidden, normed, slab_a, slab_b, slab_c),
        )

    def rows(self, patches: int) -> VisionScratch:
        if patches <= 0 or patches % 4 != 0 or patches > self.max_patches:
            raise ValueError("GLM-5.4 vision view exceeds its patch capacity")
        tokens = patches // 4
        attn_elems = patches * VISION_HIDDEN
        slab_a = self._backing[2]
        slab_b = self._backing[3]
        slab_c = self._backing[4]
        return VisionScratch(
            max_patches=patches,
            hidden=self.hidden[:patches],
            normed=self.normed[:patches],
            qkv=slab_a[: patches * 3 * VISION_HIDDEN].view(patches, 3 * VISION_HIDDEN),
            query=slab_b[:attn_elems].view(patches, VISION_HEADS, VISION_HEAD_DIM),
            key=slab_b[attn_elems : 2 * attn_elems].view(patches, VISION_HEADS, VISION_HEAD_DIM),
            value=slab_b[2 * attn_elems : 3 * attn_elems].view(patches, VISION_HEADS, VISION_HEAD_DIM),
            attention=slab_a[:attn_elems].view(patches, VISION_HIDDEN),
            projected=slab_c[:attn_elems].view(patches, VISION_HIDDEN),
            gate=slab_a[: patches * VISION_INTERMEDIATE].view(patches, VISION_INTERMEDIATE),
            up=slab_b[: patches * VISION_INTERMEDIATE].view(patches, VISION_INTERMEDIATE),
            merged=slab_b[: tokens * VISION_OUT_HIDDEN].view(tokens, VISION_OUT_HIDDEN),
            merger_proj=slab_c[: tokens * VISION_OUT_HIDDEN].view(tokens, VISION_OUT_HIDDEN),
            merger_gate=slab_a[: tokens * VISION_MERGER_INTERMEDIATE].view(tokens, VISION_MERGER_INTERMEDIATE),
            merger_up=slab_b[: tokens * VISION_MERGER_INTERMEDIATE].view(tokens, VISION_MERGER_INTERMEDIATE),
            output=slab_c[: tokens * VISION_OUT_HIDDEN].view(tokens, VISION_OUT_HIDDEN),
            _backing=self._backing,
        )

    def disposable_tensors(self) -> tuple[torch.Tensor, ...]:
        return self._backing


@weight_container(
    (
        "norm1_weight",
        "norm2_weight",
        "qkv_weight",
        "qkv_bias",
        "q_norm_weight",
        "k_norm_weight",
        "proj_weight",
        "proj_bias",
        "gate_weight",
        "gate_bias",
        "up_weight",
        "up_bias",
        "down_weight",
        "down_bias",
    )
)
@dataclass(frozen=True)
class VisionBlockWeights:
    norm1_weight: torch.Tensor
    norm2_weight: torch.Tensor
    qkv_weight: torch.Tensor
    qkv_bias: torch.Tensor
    q_norm_weight: torch.Tensor
    k_norm_weight: torch.Tensor
    proj_weight: torch.Tensor
    proj_bias: torch.Tensor
    gate_weight: torch.Tensor
    gate_bias: torch.Tensor
    up_weight: torch.Tensor
    up_bias: torch.Tensor
    down_weight: torch.Tensor
    down_bias: torch.Tensor


@weight_container(
    (
        "patch_embed_weight",
        "patch_embed_bias",
        "post_layernorm_weight",
        "downsample_weight",
        "downsample_bias",
        "merger_proj_weight",
        "merger_norm_weight",
        "merger_norm_bias",
        "merger_gate_weight",
        "merger_up_weight",
        "merger_down_weight",
        "inv_freq",
        "blocks",
    )
)
@dataclass(frozen=True)
class Glm54VisionWeights:
    """All 347 BF16 tensors of ``model.visual.*`` (2D weights on GPU or mapped Grace HOST RAM)."""

    patch_embed_weight: torch.Tensor  # [1024, 1176]
    patch_embed_bias: torch.Tensor  # [1024]
    blocks: tuple[VisionBlockWeights, ...]
    post_layernorm_weight: torch.Tensor  # [1024]
    downsample_weight: torch.Tensor  # [6144, 4096] (transposed from Conv2d [6144, 1024, 2, 2])
    downsample_bias: torch.Tensor  # [6144]
    merger_proj_weight: torch.Tensor  # [6144, 6144]
    merger_norm_weight: torch.Tensor  # [6144]
    merger_norm_bias: torch.Tensor  # [6144]
    merger_gate_weight: torch.Tensor  # [10240, 6144]
    merger_up_weight: torch.Tensor  # [10240, 6144]
    merger_down_weight: torch.Tensor  # [6144, 10240]
    inv_freq: torch.Tensor  # [16] FP32
    host_region: object | None = None

    @classmethod
    def from_checkpoint_dir(
        cls,
        checkpoint_dir: Path | str,
        device: torch.device | str,
        *,
        use_persistent: bool = False,
        host_storage=None,
    ) -> Glm54VisionWeights:
        """Load all 347 ``model.visual.*`` BF16 weights from a GLM-5.4 checkpoint directory."""
        import json
        from safetensors import safe_open

        root = Path(checkpoint_dir)
        index = json.loads((root / "model.safetensors.index.json").read_text())
        weight_map: dict[str, str] = index["weight_map"]
        vis_keys = [k for k in weight_map if k.startswith("model.visual.")]
        if not vis_keys:
            raise ValueError(f"No model.visual.* tensors found in {root}")

        by_shard: dict[str, list[str]] = {}
        for k in vis_keys:
            by_shard.setdefault(weight_map[k], []).append(k)

        raw: dict[str, torch.Tensor] = {}
        for shard, keys in by_shard.items():
            with safe_open(str(root / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    raw[k.removeprefix("model.visual.")] = f.get_tensor(k)

        return cls.from_state_dict(raw, device=device, use_persistent=use_persistent, host_storage=host_storage)

    @classmethod
    def from_state_dict(
        cls,
        raw: dict[str, torch.Tensor],
        device: torch.device | str,
        *,
        use_persistent: bool = False,
        host_storage=None,
    ) -> Glm54VisionWeights:
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        dev = torch.device(device)

        def _move(t: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            out = t.to(device=dev, dtype=dtype).contiguous()
            if use_persistent:
                out = persistent_copy(out)
                record_numeric_tensor(out)
            return out

        pe_cpu = raw["patch_embed.proj.weight"].reshape(VISION_HIDDEN, VISION_PATCH_WIDTH).to(dtype=torch.bfloat16).contiguous()
        ds_cpu = (
            raw["downsample.weight"]
            .permute(0, 2, 3, 1)
            .reshape(VISION_OUT_HIDDEN, 4 * VISION_HIDDEN)
            .to(dtype=torch.bfloat16)
            .contiguous()
        )
        host_region = None
        if host_storage is not None:
            # Pack all 126 large 2D BF16 vision matrices (~1.22 GiB) into one 256-byte-aligned
            # mapped Grace HOST_NUMA region so text serving retains full HBM3e capacity while
            # image and video frames run bit-exact BF16 GEMMs directly over Grace NVLink-C2C.
            mat_list: list[torch.Tensor] = [pe_cpu]
            for idx in range(VISION_DEPTH):
                p = f"blocks.{idx}."
                for key in ("attn.qkv.weight", "attn.proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
                    mat_list.append(raw[p + key].to(dtype=torch.bfloat16).contiguous())
            mat_list.extend(
                (
                    ds_cpu,
                    raw["merger.proj.weight"].to(dtype=torch.bfloat16).contiguous(),
                    raw["merger.gate_proj.weight"].to(dtype=torch.bfloat16).contiguous(),
                    raw["merger.up_proj.weight"].to(dtype=torch.bfloat16).contiguous(),
                    raw["merger.down_proj.weight"].to(dtype=torch.bfloat16).contiguous(),
                )
            )
            offsets: list[tuple[int, int, tuple[int, ...]]] = []
            cursor = 0
            for t in mat_list:
                n = int(t.numel())
                offsets.append((cursor, n, tuple(int(d) for d in t.shape)))
                cursor += ((n + 127) // 128) * 128
            host_region = host_storage.host_allocate("model.visual.weights", (cursor,), torch.bfloat16)
            hv = host_region.host_view
            dv = host_region.device_view
            views: list[torch.Tensor] = []
            for t, (off, n, shape) in zip(mat_list, offsets, strict=True):
                hv[off : off + n].copy_(t.reshape(-1))
                v = dv[off : off + n].view(shape)
                if use_persistent:
                    record_numeric_tensor(v)
                views.append(v)
            mat_it = iter(views)

            def _next_mat(_cpu: torch.Tensor) -> torch.Tensor:
                return next(mat_it)
        else:
            def _next_mat(cpu_t: torch.Tensor) -> torch.Tensor:
                return _move(cpu_t)

        pe_w = _next_mat(pe_cpu)
        pe_b = _move(raw["patch_embed.proj.bias"])

        blocks: list[VisionBlockWeights] = []
        for idx in range(VISION_DEPTH):
            p = f"blocks.{idx}."
            blocks.append(
                VisionBlockWeights(
                    norm1_weight=_move(raw[p + "norm1.weight"]),
                    norm2_weight=_move(raw[p + "norm2.weight"]),
                    qkv_weight=_next_mat(raw[p + "attn.qkv.weight"]),
                    qkv_bias=_move(raw[p + "attn.qkv.bias"]),
                    q_norm_weight=_move(raw[p + "attn.q_norm.weight"]),
                    k_norm_weight=_move(raw[p + "attn.k_norm.weight"]),
                    proj_weight=_next_mat(raw[p + "attn.proj.weight"]),
                    proj_bias=_move(raw[p + "attn.proj.bias"]),
                    gate_weight=_next_mat(raw[p + "mlp.gate_proj.weight"]),
                    gate_bias=_move(raw[p + "mlp.gate_proj.bias"]),
                    up_weight=_next_mat(raw[p + "mlp.up_proj.weight"]),
                    up_bias=_move(raw[p + "mlp.up_proj.bias"]),
                    down_weight=_next_mat(raw[p + "mlp.down_proj.weight"]),
                    down_bias=_move(raw[p + "mlp.down_proj.bias"]),
                )
            )

        ds_w = _next_mat(ds_cpu)
        ds_b = _move(raw["downsample.bias"])

        spatial_dim = VISION_HEAD_DIM // 2
        inv_freq = (
            1.0 / (VISION_ROPE_THETA ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        ).to(device=dev).contiguous()
        if use_persistent:
            inv_freq = persistent_copy(inv_freq)
            record_numeric_tensor(inv_freq)

        return cls(
            patch_embed_weight=pe_w,
            patch_embed_bias=pe_b,
            blocks=tuple(blocks),
            post_layernorm_weight=_move(raw["post_layernorm.weight"]),
            downsample_weight=ds_w,
            downsample_bias=ds_b,
            merger_proj_weight=_next_mat(raw["merger.proj.weight"]),
            merger_norm_weight=_move(raw["merger.post_projection_norm.weight"]),
            merger_norm_bias=_move(raw["merger.post_projection_norm.bias"]),
            merger_gate_weight=_next_mat(raw["merger.gate_proj.weight"]),
            merger_up_weight=_next_mat(raw["merger.up_proj.weight"]),
            merger_down_weight=_next_mat(raw["merger.down_proj.weight"]),
            inv_freq=inv_freq,
            host_region=host_region,
        )


def _varlen_sdpa_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Variable-length non-causal FlashAttention (CUDA-graph safe on GPU, eager fallback on CPU)."""
    if q.is_cuda:
        try:
            from torch.nn.attention.varlen import varlen_attn_out

            seq_len = int(q.shape[0])
            dst = torch.empty_like(q) if out is None else out.view_as(q)
            varlen_attn_out(dst, q.contiguous(), k.contiguous(), v.contiguous(), cu_seqlens, cu_seqlens, seq_len, seq_len)
            return dst.view(seq_len, VISION_HIDDEN)
        except Exception:
            if torch.cuda.is_current_stream_capturing():
                raise
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    outs: list[torch.Tensor] = []
    offset = 0
    for seq_len in lengths:
        if seq_len <= 0:
            continue
        end = offset + seq_len
        qs = q[offset:end].transpose(0, 1).unsqueeze(0)
        ks = k[offset:end].transpose(0, 1).unsqueeze(0)
        vs = v[offset:end].transpose(0, 1).unsqueeze(0)
        attn = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)
        outs.append(attn.squeeze(0).transpose(0, 1).reshape(seq_len, VISION_HIDDEN))
        offset = end
    if offset < q.shape[0]:
        outs.append(torch.zeros((q.shape[0] - offset, VISION_HIDDEN), dtype=q.dtype, device=q.device))
    return torch.cat(outs, dim=0)


class PreparedGlm54Vision:
    """SM103 GLM-5.4 vision encoder supporting both captured CUDA graphs and eager image/video calls.

    In captured mode (``session`` provided), all 24 ViT blocks execute through a shared
    ``PreparedVarlenAttention`` operator over fixed-capacity ``VisionScratch`` buffers with zero
    dynamic allocations. In eager mode (``session is None``), arbitrary image or multi-frame video
    batches run directly against ``Glm54VisionWeights`` for verification and offline encoding.
    """

    def __init__(
        self,
        weights: Glm54VisionWeights,
        scratch: VisionScratch | None = None,
        metadata: VisionMetadata | None = None,
        *,
        session=None,
        name: str = "glm54_vision",
        attention_workspace=None,
        capacity: int = 0,
    ) -> None:
        self.weights = weights
        self.scratch = scratch
        self.metadata = metadata
        self.capacity = int(scratch.hidden.shape[0]) if scratch is not None else int(capacity)
        self.attention = None
        if session is not None:
            if scratch is None or metadata is None:
                raise ValueError("Captured PreparedGlm54Vision requires scratch and metadata")
            if metadata.position_ids.shape != (self.capacity, 2):
                raise ValueError("GLM-5.4 vision metadata and scratch capacities differ")
            self.attention = PreparedVarlenAttention(
                scratch.query,
                scratch.key,
                scratch.value,
                metadata.cu_seqlens,
                scratch.attention.view_as(scratch.query),
                session=session,
                workspace=attention_workspace,
                name=f"{name}.attn",
            )

    def functional(self, *, session):
        if self.attention is not None:
            self.attention.functional(session=session)
        self.scratch = None
        self.metadata = None
        return self

    def encode_eager(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Encode arbitrary image or video ``pixel_values [P, 1176]`` and ``grid_thw [N, 3]``."""
        position_ids, cu_seqlens = build_vision_grid_metadata(grid_thw)
        num_patches = torch.tensor([int(pixel_values.shape[0])], dtype=torch.int32, device=pixel_values.device)
        meta = VisionMetadata(position_ids=position_ids, cu_seqlens=cu_seqlens, num_patches=num_patches)
        return self(pixel_values.to(dtype=torch.bfloat16), meta)

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        w = self.weights
        seq_len = int(pixels.shape[0])
        tokens = seq_len // 4
        s_tmp = self.scratch

        def _lin(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, out: torch.Tensor | None) -> torch.Tensor:
            if out is not None:
                torch.matmul(x, weight.T, out=out)
                if bias is not None:
                    out.add_(bias)
                return out
            return F.linear(x, weight, bias)

        import flashinfer

        use_cuda_inplace = s_tmp is not None and pixels.is_cuda

        if s_tmp is not None:
            torch.matmul(pixels, w.patch_embed_weight.T, out=s_tmp.hidden)
            s_tmp.hidden.add_(w.patch_embed_bias)
            hidden = s_tmp.hidden
        else:
            hidden = F.linear(pixels, w.patch_embed_weight, w.patch_embed_bias)
        cos, sin = compute_vision_axial_rope(metadata.position_ids, w.inv_freq)

        for blk in w.blocks:
            if use_cuda_inplace:
                flashinfer.norm.rmsnorm(hidden, blk.norm1_weight, eps=VISION_RMS_NORM_EPS, out=s_tmp.normed)
                normed = s_tmp.normed
            else:
                normed = _rms_norm(hidden, blk.norm1_weight)
                if s_tmp is not None:
                    s_tmp.normed.copy_(normed)
                    normed = s_tmp.normed
            qkv = _lin(normed, blk.qkv_weight, blk.qkv_bias, s_tmp.qkv if s_tmp is not None else None).view(
                seq_len, 3, VISION_HEADS, VISION_HEAD_DIM
            )
            if use_cuda_inplace:
                s_tmp.query.copy_(qkv[:, 0])
                s_tmp.key.copy_(qkv[:, 1])
                s_tmp.value.copy_(qkv[:, 2])
                q_flat = s_tmp.query.view(-1, VISION_HEAD_DIM)
                k_flat = s_tmp.key.view(-1, VISION_HEAD_DIM)
                flashinfer.norm.rmsnorm(q_flat, blk.q_norm_weight, eps=VISION_RMS_NORM_EPS, out=q_flat)
                flashinfer.norm.rmsnorm(k_flat, blk.k_norm_weight, eps=VISION_RMS_NORM_EPS, out=k_flat)
                apply_vision_rope_inplace(s_tmp.query, s_tmp.key, cos, sin)
                q, k, v = s_tmp.query, s_tmp.key, s_tmp.value
            else:
                q = _rms_norm(qkv[:, 0], blk.q_norm_weight)
                k = _rms_norm(qkv[:, 1], blk.k_norm_weight)
                v = qkv[:, 2]
                q, k = apply_vision_rope(q, k, cos, sin)
                if s_tmp is not None:
                    s_tmp.query.copy_(q)
                    s_tmp.key.copy_(k)
                    s_tmp.value.copy_(v)
                    q, k, v = s_tmp.query, s_tmp.key, s_tmp.value
            if self.attention is not None:
                attn = self.attention(q, k, v, metadata.cu_seqlens).view(seq_len, VISION_HIDDEN)
            else:
                attn = _varlen_sdpa_eager(
                    q, k, v, metadata.cu_seqlens, out=s_tmp.attention if s_tmp is not None else None
                )
            if s_tmp is not None and attn.data_ptr() != s_tmp.attention.data_ptr():
                s_tmp.attention.copy_(attn)
                attn = s_tmp.attention
            proj_out = _lin(attn, blk.proj_weight, blk.proj_bias, s_tmp.projected if s_tmp is not None else None)
            hidden = hidden.add_(proj_out) if s_tmp is not None else (hidden + proj_out)

            if use_cuda_inplace:
                flashinfer.norm.rmsnorm(hidden, blk.norm2_weight, eps=VISION_RMS_NORM_EPS, out=s_tmp.normed)
                normed2 = s_tmp.normed
            else:
                normed2 = _rms_norm(hidden, blk.norm2_weight)
                if s_tmp is not None:
                    s_tmp.normed.copy_(normed2)
                    normed2 = s_tmp.normed
            gate = _lin(normed2, blk.gate_weight, blk.gate_bias, s_tmp.gate if s_tmp is not None else None)
            up = _lin(normed2, blk.up_weight, blk.up_bias, s_tmp.up if s_tmp is not None else None)
            if s_tmp is not None:
                # Compute silu(gate) * up in-place into s_tmp.gate with zero temporary allocation.
                F.silu(gate, inplace=True)
                gate.mul_(up)
                down_out = _lin(gate, blk.down_weight, blk.down_bias, s_tmp.projected)
                hidden.add_(down_out)
            else:
                hidden = hidden + _lin(F.silu(gate) * up, blk.down_weight, blk.down_bias, None)

        if use_cuda_inplace:
            flashinfer.norm.rmsnorm(hidden, w.post_layernorm_weight, eps=VISION_RMS_NORM_EPS, out=s_tmp.hidden)
            hidden_post = s_tmp.hidden
        else:
            hidden_post = _rms_norm(hidden, w.post_layernorm_weight)
            if s_tmp is not None:
                s_tmp.hidden.copy_(hidden_post)
                hidden_post = s_tmp.hidden
        merged = _lin(
            hidden_post.view(tokens, 4 * VISION_HIDDEN),
            w.downsample_weight,
            w.downsample_bias,
            s_tmp.merged if s_tmp is not None else None,
        )
        proj = _lin(merged, w.merger_proj_weight, None, s_tmp.merger_proj if s_tmp is not None else None)
        if s_tmp is not None:
            # Chunk LayerNorm + GELU in-place over 2048-token tiles to cap CUDA graph pool temp peak <= 24 MiB.
            for off in range(0, tokens, 2048):
                end = min(off + 2048, tokens)
                tile = F.layer_norm(
                    proj[off:end],
                    (VISION_OUT_HIDDEN,),
                    w.merger_norm_weight,
                    w.merger_norm_bias,
                    eps=VISION_RMS_NORM_EPS,
                )
                proj[off:end].copy_(F.gelu(tile))
            proj_norm = s_tmp.merger_proj
        else:
            proj_norm = F.gelu(
                F.layer_norm(proj, (VISION_OUT_HIDDEN,), w.merger_norm_weight, w.merger_norm_bias, eps=VISION_RMS_NORM_EPS)
            )
        mg = _lin(proj_norm, w.merger_gate_weight, None, s_tmp.merger_gate if s_tmp is not None else None)
        mu = _lin(proj_norm, w.merger_up_weight, None, s_tmp.merger_up if s_tmp is not None else None)
        if s_tmp is not None:
            F.silu(mg, inplace=True)
            mg.mul_(mu)
            output = _lin(mg, w.merger_down_weight, None, s_tmp.output)
        else:
            output = _lin(F.silu(mg) * mu, w.merger_down_weight, None, None)
        if self.capacity > 0:
            live_mask = (torch.arange(self.capacity // 4, device=pixels.device) >= metadata.num_patches // 4)[:, None]
            output.masked_fill_(live_mask, 0)
        return output


__all__ = [
    "Glm54VisionWeights",
    "PreparedGlm54Vision",
    "VISION_DEPTH",
    "VISION_HEADS",
    "VISION_HEAD_DIM",
    "VISION_HIDDEN",
    "VISION_INTERMEDIATE",
    "VISION_MERGER_INTERMEDIATE",
    "VISION_OUT_HIDDEN",
    "VISION_PATCH_SIZE",
    "VISION_PATCH_WIDTH",
    "VISION_RMS_NORM_EPS",
    "VISION_ROPE_THETA",
    "VISION_SPATIAL_MERGE_SIZE",
    "VISION_TEMPORAL_PATCH_SIZE",
    "VisionBlockWeights",
    "VisionMetadata",
    "VisionScratch",
    "apply_vision_rope",
    "build_vision_grid_metadata",
    "compute_vision_axial_rope",
]
