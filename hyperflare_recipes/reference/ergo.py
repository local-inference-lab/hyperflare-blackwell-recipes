# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Canonical PyTorch reference and synthetic checkpoint builder for Amazon-FMR/Ergo.

This reference implements the Ergo architecture from Transformers PR #51575
directly against the checkpoint tensor layout shared by ``Amazon-FMR/Ergo``
(MXFP4), ``Amazon-FMR/Ergo-mxfp8`` (MXFP8), and ``Amazon-FMR/Ergo-bf16``
(BF16): an FP32 residual stream with FP32 RMSNorm and learned gated residuals,
BF16 projections, interleaved FP64-angle RoPE with sliding-window attention on
local layers, unrotated full-context attention on every ``global_attention_every_n_layers``-th
layer, leading dense ReLU^2 MLP layers, and MoE layers combining sigmoid-topk
routed experts (with per-expert output RMSNorm before FP32 weighted summation)
and a normalized ReLU^2 shared expert.

No prepared Flare or b12x operators execute in this path.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from hyperflare_recipes.recipes.ergo.config import ModelConfig
from ignition.preparation.checkpoint import inspect_indexed_checkpoint


_FP4_E2M1_TABLE = (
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
_FP4_POS_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MX_BLOCK_SIZE = 32
_UE8M0_BIAS = 127


def _ue8m0_to_fp32(scales: torch.Tensor) -> torch.Tensor:
    if scales.dtype != torch.uint8:
        raise ValueError(f"UE8M0 scales must have dtype torch.uint8, got {scales.dtype}")
    exponents = scales.to(torch.int32) - _UE8M0_BIAS
    values = torch.ldexp(torch.ones(scales.shape, dtype=torch.float32, device=scales.device), exponents)
    return torch.where(scales == 255, torch.full_like(values, float("nan")), values)


def dequantize_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode OCP MXFP4 (E2M1 low-nibble-first, UE8M0 K/32 block scales) to FP32."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"MXFP4 packed weights must have dtype torch.uint8, got {packed.dtype}")
    if scales.dtype != torch.uint8:
        raise ValueError(f"MXFP4 scales must have dtype torch.uint8, got {scales.dtype}")
    if packed.ndim < 1 or scales.ndim != packed.ndim:
        raise ValueError("MXFP4 packed weights and scales must have the same rank >= 1")
    if packed.shape[:-1] != scales.shape[:-1]:
        raise ValueError(
            f"MXFP4 leading dimensions do not match: {tuple(packed.shape[:-1])} vs {tuple(scales.shape[:-1])}"
        )
    k = packed.shape[-1] * 2
    if k != scales.shape[-1] * _MX_BLOCK_SIZE:
        raise ValueError(
            f"MXFP4 last dimension mismatch: packed implies K={k}, scales imply K={scales.shape[-1] * _MX_BLOCK_SIZE}"
        )
    lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=packed.device)
    low = lut[(packed & 0x0F).to(torch.long)]
    high = lut[((packed >> 4) & 0x0F).to(torch.long)]
    unpacked = torch.stack((low, high), dim=-1).flatten(-2)
    scale_fp32 = _ue8m0_to_fp32(scales)
    blocks = unpacked.view(*packed.shape[:-1], scales.shape[-1], _MX_BLOCK_SIZE)
    return (blocks * scale_fp32.unsqueeze(-1)).reshape(*packed.shape[:-1], k)


def dequantize_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode OCP MXFP8 (E4M3FN codes, UE8M0 K/32 block scales) to FP32."""
    if codes.dtype == torch.uint8:
        codes = codes.view(torch.float8_e4m3fn)
    elif codes.dtype != torch.float8_e4m3fn:
        raise ValueError(f"MXFP8 codes must have dtype float8_e4m3fn or uint8, got {codes.dtype}")
    if scales.dtype != torch.uint8:
        raise ValueError(f"MXFP8 scales must have dtype torch.uint8, got {scales.dtype}")
    if codes.ndim < 1 or scales.ndim != codes.ndim:
        raise ValueError("MXFP8 codes and scales must have the same rank >= 1")
    if codes.shape[:-1] != scales.shape[:-1]:
        raise ValueError(
            f"MXFP8 leading dimensions do not match: {tuple(codes.shape[:-1])} vs {tuple(scales.shape[:-1])}"
        )
    k = codes.shape[-1]
    if k != scales.shape[-1] * _MX_BLOCK_SIZE:
        raise ValueError(
            f"MXFP8 last dimension mismatch: codes have K={k}, scales imply K={scales.shape[-1] * _MX_BLOCK_SIZE}"
        )
    scale_fp32 = _ue8m0_to_fp32(scales)
    blocks = codes.float().view(*codes.shape[:-1], scales.shape[-1], _MX_BLOCK_SIZE)
    return (blocks * scale_fp32.unsqueeze(-1)).reshape(*codes.shape[:-1], k)


def _compute_ue8m0_scales(blocks: torch.Tensor, max_representable: float) -> tuple[torch.Tensor, torch.Tensor]:
    max_abs = blocks.abs().amax(dim=-1)
    safe = torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))
    exponent = torch.ceil(torch.log2(safe / max_representable)).to(torch.int32)
    exponent = torch.where(max_abs > 0, exponent, torch.full_like(exponent, -_UE8M0_BIAS))
    exponent = exponent.clamp(-_UE8M0_BIAS, 127)
    scales_u8 = (exponent + _UE8M0_BIAS).to(torch.uint8)
    scale_fp32 = torch.ldexp(torch.ones(scales_u8.shape, dtype=torch.float32, device=blocks.device), exponent)
    return scales_u8, scale_fp32


def quantize_mxfp4(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode an FP32 tensor [..., K] (K % 32 == 0) into OCP MXFP4 packed bytes and UE8M0 scales."""
    if tensor.ndim < 1 or tensor.shape[-1] % _MX_BLOCK_SIZE != 0:
        raise ValueError("quantize_mxfp4 requires rank >= 1 and last dimension divisible by 32")
    blocks = tensor.float().view(*tensor.shape[:-1], -1, _MX_BLOCK_SIZE)
    scales_u8, scale_fp32 = _compute_ue8m0_scales(blocks, 6.0)
    normalized = blocks / scale_fp32.unsqueeze(-1)
    sign = (normalized < 0).to(torch.uint8) << 3
    mags = torch.tensor(_FP4_POS_MAGNITUDES, dtype=torch.float32, device=tensor.device)
    mag_idx = (normalized.abs().unsqueeze(-1) - mags).abs().argmin(dim=-1).to(torch.uint8)
    nibbles = (sign | mag_idx).reshape(*tensor.shape[:-1], -1, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
    return packed, scales_u8.contiguous()


def quantize_mxfp8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode an FP32 tensor [..., K] (K % 32 == 0) into OCP MXFP8 E4M3FN codes and UE8M0 scales."""
    if tensor.ndim < 1 or tensor.shape[-1] % _MX_BLOCK_SIZE != 0:
        raise ValueError("quantize_mxfp8 requires rank >= 1 and last dimension divisible by 32")
    blocks = tensor.float().view(*tensor.shape[:-1], -1, _MX_BLOCK_SIZE)
    scales_u8, scale_fp32 = _compute_ue8m0_scales(blocks, 448.0)
    codes = (blocks / scale_fp32.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.reshape(tensor.shape).contiguous(), scales_u8.contiguous()


class _CheckpointReader:
    def __init__(self, snapshot: Path, device: torch.device):
        self.snapshot = snapshot
        self.device = device
        index_path = snapshot / "model.safetensors.index.json"
        if index_path.is_file():
            manifest = inspect_indexed_checkpoint(snapshot)
            self._shards = {name: meta.shard for name, meta in manifest.tensors.items()}
        else:
            single = snapshot / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"no safetensors checkpoint found in {snapshot}")
            with safe_open(single, framework="pt", device="cpu") as handle:
                self._shards = {name: single.name for name in handle.keys()}

    def read(self, name: str, extent=None) -> torch.Tensor:
        shard = self._shards[name]
        with safe_open(self.snapshot / shard, framework="pt", device="cpu") as handle:
            tensor = handle.get_tensor(name) if extent is None else handle.get_slice(name)[extent]
            return tensor.to(self.device)


def _rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    output = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), weight.float(), eps)
    return output if out_dtype is None else output.to(out_dtype)


def _residual_gate(branch: torch.Tensor, residual: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    weight = scale.float()
    branch_gate = weight.sigmoid()
    residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(weight))
    return branch_gate * branch.float() + residual_gate * residual.float()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _rotary_cos_sin(
    position_ids: torch.Tensor,
    head_dim: int,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=position_ids.device) / head_dim)
    )
    # Compute rotary angles in float64 to preserve phase accuracy at long context positions.
    freqs = position_ids[..., None].double() * inv_freq.double()
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    return emb.cos().float(), emb.sin().float()


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    qf, kf = q.float(), k.float()
    q_rot = (qf * cos) + (_rotate_half(qf) * sin)
    k_rot = (kf * cos) + (_rotate_half(kf) * sin)
    return q_rot.to(dtype), k_rot.to(dtype)


def _causal_mask(
    seq_len: int,
    *,
    sliding_window: int | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    q_pos = torch.arange(seq_len, device=device)[:, None]
    k_pos = torch.arange(seq_len, device=device)[None, :]
    allowed = k_pos <= q_pos
    if sliding_window is not None:
        allowed = allowed & ((q_pos - k_pos) < sliding_window)
    mask = torch.full((1, 1, seq_len, seq_len), float("-inf"), dtype=dtype, device=device)
    return mask.masked_fill(allowed.view(1, 1, seq_len, seq_len), 0.0)


def _attention_forward(
    hidden_bf16: torch.Tensor,
    reader: _CheckpointReader,
    config: ModelConfig,
    layer: int,
    *,
    cos_sin: tuple[torch.Tensor, torch.Tensor],
    local_mask: torch.Tensor,
    global_mask: torch.Tensor,
) -> torch.Tensor:
    prefix = f"layers.{layer}.attention"
    geom = config.attention(layer)
    batch, seq_len, _ = hidden_bf16.shape
    wqkv = reader.read(f"{prefix}.wqkv.weight").to(torch.bfloat16)
    wo = reader.read(f"{prefix}.wo.weight").to(torch.bfloat16)
    q_norm = reader.read(f"{prefix}.q_norm.weight")
    k_norm = reader.read(f"{prefix}.k_norm.weight")

    qkv = F.linear(hidden_bf16, wqkv).view(batch, seq_len, geom.heads + 2 * geom.kv_heads, geom.key_dim)
    q, k, v = qkv.split((geom.heads, geom.kv_heads, geom.kv_heads), dim=-2)
    q = _rms_norm(q, q_norm, config.eps, out_dtype=torch.bfloat16).transpose(1, 2)
    k = _rms_norm(k, k_norm, config.eps, out_dtype=torch.bfloat16).transpose(1, 2)
    v = v.transpose(1, 2)

    is_local = config.is_local_layer(layer)
    if is_local:
        q, k = _apply_rotary_pos_emb(q, k, cos_sin[0], cos_sin[1])
    elif geom.global_attention_scale is not None:
        qk_scale = torch.tensor(geom.global_attention_scale**0.5, dtype=torch.bfloat16, device=q.device)
        q = q * qk_scale
        k = k * qk_scale

    groups = geom.heads // geom.kv_heads
    if groups > 1:
        k = k[:, :, None, :, :].expand(batch, geom.kv_heads, groups, seq_len, geom.key_dim).reshape(
            batch, geom.heads, seq_len, geom.key_dim
        )
        v = v[:, :, None, :, :].expand(batch, geom.kv_heads, groups, seq_len, geom.value_dim).reshape(
            batch, geom.heads, seq_len, geom.value_dim
        )

    mask = local_mask if is_local else global_mask
    attn_weights = torch.matmul(q, k.transpose(-2, -1)) * (geom.key_dim**-0.5)
    attn_weights = attn_weights + mask
    attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(torch.bfloat16)
    attn_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(batch, seq_len, geom.heads * geom.value_dim)
    return F.linear(attn_out, wo)


def _dense_ffn_forward(hidden_bf16: torch.Tensor, reader: _CheckpointReader, layer: int) -> torch.Tensor:
    prefix = f"layers.{layer}.feed_forward"
    up = reader.read(f"{prefix}.up.weight").to(torch.bfloat16)
    down = reader.read(f"{prefix}.down.weight").to(torch.bfloat16)
    return F.linear(F.relu(F.linear(hidden_bf16, up)).square(), down)


def _moe_ffn_forward(
    hidden_bf16: torch.Tensor,
    reader: _CheckpointReader,
    config: ModelConfig,
    layer: int,
) -> torch.Tensor:
    prefix = f"layers.{layer}.feed_forward"
    hidden = config.hidden
    flat = hidden_bf16.reshape(-1, hidden)

    # gate_kernel is stored [hidden_size, num_experts] in BF16.
    gate_kernel = reader.read(f"{prefix}.gate_kernel").to(torch.bfloat16)
    router_bias = reader.read(f"{prefix}.router_bias").float()
    router_logits = F.linear(flat.float(), gate_kernel.t().float())
    scores = router_logits.sigmoid()
    topk_indices = (scores + router_bias).topk(config.top_k, dim=-1, sorted=False).indices
    topk_weights = scores.gather(-1, topk_indices)
    topk_weights = (
        topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20) * config.routed_scaling_factor
    ).to(torch.bfloat16).float()

    expert_norm_scale = reader.read(f"{prefix}.expert_output_norm.scale").float()
    fmt = config.expert_quantization
    routed_acc = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)

    for expert_id in topk_indices.unique(sorted=True).tolist():
        rows, slots = torch.where(topk_indices == expert_id)
        x_e = flat[rows]
        if fmt == "mxfp4":
            up_w = dequantize_mxfp4(
                reader.read(f"{prefix}.up_proj", expert_id),
                reader.read(f"{prefix}.up_proj_scale", expert_id),
            ).to(torch.bfloat16)
            down_w = dequantize_mxfp4(
                reader.read(f"{prefix}.down_proj", expert_id),
                reader.read(f"{prefix}.down_proj_scale", expert_id),
            ).to(torch.bfloat16)
            projected = F.linear(F.relu(F.linear(x_e, up_w)).square(), down_w)
        elif fmt == "mxfp8":
            up_w = dequantize_mxfp8(
                reader.read(f"{prefix}.up_proj", expert_id),
                reader.read(f"{prefix}.up_proj_scale", expert_id),
            ).to(torch.bfloat16)
            down_w = dequantize_mxfp8(
                reader.read(f"{prefix}.down_proj", expert_id),
                reader.read(f"{prefix}.down_proj_scale", expert_id),
            ).to(torch.bfloat16)
            projected = F.linear(F.relu(F.linear(x_e, up_w)).square(), down_w)
        elif fmt == "bf16":
            # Unquantized Ergo checkpoints store routed experts as [E, in, out].
            up_w = reader.read(f"{prefix}.up_proj", expert_id).to(torch.bfloat16)
            down_w = reader.read(f"{prefix}.down_proj", expert_id).to(torch.bfloat16)
            projected = F.relu(x_e @ up_w).square() @ down_w
        else:
            raise ValueError(f"unsupported Ergo expert quantization: {fmt!r}")
        normed = _rms_norm(projected, expert_norm_scale[expert_id], config.eps, out_dtype=torch.bfloat16)
        routed_acc.index_add_(0, rows, normed.float() * topk_weights[rows, slots, None])

    routed_out = routed_acc.to(torch.bfloat16).view_as(hidden_bf16)

    # shared_up_proj and shared_down_proj are stored [in, out] in BF16.
    shared_up = reader.read(f"{prefix}.shared_up_proj").to(torch.bfloat16)
    shared_down = reader.read(f"{prefix}.shared_down_proj").to(torch.bfloat16)
    shared_norm_scale = reader.read(f"{prefix}.shared_expert_output_norm.scale")
    shared_out = F.linear(F.relu(F.linear(hidden_bf16, shared_up.t())).square(), shared_down.t())
    shared_out = _rms_norm(shared_out, shared_norm_scale, config.eps, out_dtype=torch.bfloat16)
    return routed_out + shared_out


@torch.no_grad()
def reference_forward(
    snapshot,
    input_ids,
    *,
    return_layer_outputs: bool = False,
    device: str | torch.device = "cpu",
):
    """Run canonical FP32-residual Ergo forward directly from a checkpoint snapshot.

    Accepts 1D ``[seq_len]`` or 2D ``[batch, seq_len]`` token IDs and returns
    FP32 logits with matching leading dimensions. When ``return_layer_outputs``
    is true, returns ``(logits, layer_outputs)`` where ``layer_outputs`` lists
    the FP32 residual tensor after each decoder layer.
    """
    snapshot = Path(snapshot)
    device = torch.device(device)
    config = ModelConfig.load(snapshot)

    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    if ids.ndim not in (1, 2) or ids.numel() == 0:
        raise ValueError("input_ids must be a nonempty 1D or 2D integer tensor or sequence")
    squeeze = ids.ndim == 1
    if squeeze:
        ids = ids.unsqueeze(0)
    if bool(((ids < 0) | (ids >= config.vocabulary)).any()):
        raise ValueError("input_ids contains token IDs outside the checkpoint vocabulary")

    reader = _CheckpointReader(snapshot, device)
    unique, inverse = ids.flatten().unique(sorted=True, return_inverse=True)
    unique_embeds = torch.stack([reader.read("tok_embeddings.weight", int(tok)).float() for tok in unique.tolist()])
    residual = unique_embeds[inverse].reshape(*ids.shape, config.hidden)

    seq_len = ids.shape[1]
    position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(ids.shape[0], -1)
    cos_sin = _rotary_cos_sin(position_ids, config.head_dim, config.rope_theta)
    local_mask = _causal_mask(seq_len, sliding_window=config.sliding_window, device=device, dtype=torch.bfloat16)
    global_mask = _causal_mask(seq_len, sliding_window=None, device=device, dtype=torch.bfloat16)

    layer_outputs: list[torch.Tensor] = []
    for layer in range(config.layers):
        prefix = f"layers.{layer}"
        attn_in = _rms_norm(residual, reader.read(f"{prefix}.attention_norm.weight"), config.eps, out_dtype=torch.bfloat16)
        attn_out = _attention_forward(
            attn_in,
            reader,
            config,
            layer,
            cos_sin=cos_sin,
            local_mask=local_mask,
            global_mask=global_mask,
        )
        attn_normed = _rms_norm(attn_out.float(), reader.read(f"{prefix}.post_attention_norm.weight"), config.eps)
        residual = _residual_gate(attn_normed, residual, reader.read(f"{prefix}.post_attention_residual.scale"))

        ffn_in = _rms_norm(residual, reader.read(f"{prefix}.ffn_norm.weight"), config.eps, out_dtype=torch.bfloat16)
        if config.is_moe_layer(layer):
            ffn_out = _moe_ffn_forward(ffn_in, reader, config, layer)
        else:
            ffn_out = _dense_ffn_forward(ffn_in, reader, layer)
        ffn_normed = _rms_norm(ffn_out.float(), reader.read(f"{prefix}.post_ffn_norm.weight"), config.eps)
        residual = _residual_gate(ffn_normed, residual, reader.read(f"{prefix}.post_ffn_residual.scale"))
        if return_layer_outputs:
            layer_outputs.append(residual.squeeze(0).clone() if squeeze else residual.clone())

    final_hidden = _rms_norm(residual, reader.read("norm.weight"), config.eps)
    lm_head = reader.read("output.weight").to(torch.bfloat16)
    logits = F.linear(final_hidden.to(torch.bfloat16).float(), lm_head.float())
    if squeeze:
        logits = logits.squeeze(0)
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Ergo reference forward produced nonfinite logits")
    if return_layer_outputs:
        return logits, layer_outputs
    return logits


def create_synthetic_checkpoint(
    directory,
    *,
    quantization: str = "mxfp4",
    layers: int = 4,
    hidden: int = 256,
    heads: int = 8,
    kv_heads: int = 2,
    head_dim: int = 128,
    dense_intermediate: int = 512,
    moe_intermediate: int = 256,
    shared_intermediate: int = 256,
    num_experts: int = 16,
    top_k: int = 8,
    vocab_size: int = 512,
    sliding_window: int = 128,
    global_attention_every_n_layers: int = 4,
    global_attention_scale: float | None = None,
    num_dense_blocks: int = 1,
    seed: int = 0,
) -> Path:
    """Write a synthetic Ergo checkpoint matching released tensor names, layouts, and dtypes."""
    if quantization not in ("mxfp4", "mxfp8", "bf16"):
        raise ValueError(f"unsupported synthetic Ergo quantization: {quantization!r}")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    config: dict = {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "first_dense_intermediate_size": dense_intermediate,
        "global_attention_every_n_layers": global_attention_every_n_layers,
        "global_attention_scale": global_attention_scale,
        "head_dim": head_dim,
        "hidden_size": hidden,
        "intermediate_size": moe_intermediate,
        "local_attention_window": sliding_window,
        "max_position_embeddings": 1_048_576,
        "model_type": "ergo",
        "moe_expert_output_rms_norm": True,
        "moe_intermediate_size": moe_intermediate,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": float(top_k**0.5),
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": heads,
        "num_dense_blocks": num_dense_blocks,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "num_hidden_layers": layers,
        "num_key_value_heads": kv_heads,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1_000_000.0,
        "shared_intermediate_size": shared_intermediate,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": vocab_size,
    }
    if quantization == "mxfp4":
        config["quantization_config"] = {"quant_method": "mxfp4"}
    elif quantization == "mxfp8":
        config["quantization_config"] = {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
        }

    # Validate generated config against ModelConfig before writing weights.
    parsed = ModelConfig.from_dict(config)

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn(shape, std=0.02, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(dtype)

    def norm_vec(shape):
        return (1.0 + 0.05 * torch.randn(shape, generator=gen, dtype=torch.float32)).contiguous()

    tensors: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": randn((vocab_size, hidden), std=0.05, dtype=torch.float32),
        "norm.weight": norm_vec((hidden,)),
        "output.weight": randn((vocab_size, hidden), std=0.02, dtype=torch.bfloat16),
    }

    qkv_out = (heads + 2 * kv_heads) * head_dim
    attn_out = heads * head_dim

    for layer in range(layers):
        prefix = f"layers.{layer}"
        tensors[f"{prefix}.attention_norm.weight"] = norm_vec((hidden,))
        tensors[f"{prefix}.attention.wqkv.weight"] = randn((qkv_out, hidden))
        tensors[f"{prefix}.attention.wo.weight"] = randn((hidden, attn_out))
        tensors[f"{prefix}.attention.q_norm.weight"] = norm_vec((head_dim,))
        tensors[f"{prefix}.attention.k_norm.weight"] = norm_vec((head_dim,))
        tensors[f"{prefix}.post_attention_norm.weight"] = norm_vec((hidden,))
        tensors[f"{prefix}.post_attention_residual.scale"] = randn((hidden,), std=0.1, dtype=torch.float32)
        tensors[f"{prefix}.ffn_norm.weight"] = norm_vec((hidden,))
        tensors[f"{prefix}.post_ffn_norm.weight"] = norm_vec((hidden,))
        tensors[f"{prefix}.post_ffn_residual.scale"] = randn((hidden,), std=0.1, dtype=torch.float32)

        ff = f"{prefix}.feed_forward"
        if not parsed.is_moe_layer(layer):
            tensors[f"{ff}.up.weight"] = randn((dense_intermediate, hidden))
            tensors[f"{ff}.down.weight"] = randn((hidden, dense_intermediate))
        else:
            # Transposed [in, out] projections matching Amazon-FMR/Ergo checkpoints.
            tensors[f"{ff}.gate_kernel"] = randn((hidden, num_experts))
            tensors[f"{ff}.router_bias"] = randn((num_experts,), std=0.05, dtype=torch.float32)
            tensors[f"{ff}.shared_up_proj"] = randn((hidden, shared_intermediate))
            tensors[f"{ff}.shared_down_proj"] = randn((shared_intermediate, hidden))
            tensors[f"{ff}.shared_expert_output_norm.scale"] = norm_vec((hidden,))
            tensors[f"{ff}.expert_output_norm.scale"] = norm_vec((num_experts, hidden))

            if quantization == "mxfp4":
                up_fp32 = torch.randn((num_experts, moe_intermediate, hidden), generator=gen, dtype=torch.float32) * 0.02
                down_fp32 = torch.randn((num_experts, hidden, moe_intermediate), generator=gen, dtype=torch.float32) * 0.02
                up_packed, up_scale = quantize_mxfp4(up_fp32)
                down_packed, down_scale = quantize_mxfp4(down_fp32)
                tensors[f"{ff}.up_proj"] = up_packed
                tensors[f"{ff}.up_proj_scale"] = up_scale
                tensors[f"{ff}.down_proj"] = down_packed
                tensors[f"{ff}.down_proj_scale"] = down_scale
            elif quantization == "mxfp8":
                up_fp32 = torch.randn((num_experts, moe_intermediate, hidden), generator=gen, dtype=torch.float32) * 0.02
                down_fp32 = torch.randn((num_experts, hidden, moe_intermediate), generator=gen, dtype=torch.float32) * 0.02
                up_codes, up_scale = quantize_mxfp8(up_fp32)
                down_codes, down_scale = quantize_mxfp8(down_fp32)
                tensors[f"{ff}.up_proj"] = up_codes
                tensors[f"{ff}.up_proj_scale"] = up_scale
                tensors[f"{ff}.down_proj"] = down_codes
                tensors[f"{ff}.down_proj_scale"] = down_scale
            else:
                # BF16 checkpoints store routed experts as [E, in, out].
                tensors[f"{ff}.up_proj"] = randn((num_experts, hidden, moe_intermediate))
                tensors[f"{ff}.down_proj"] = randn((num_experts, moe_intermediate, hidden))

    shard_name = "model.safetensors"
    save_file(tensors, str(directory / shard_name), metadata={"format": "pt"})
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": {name: shard_name for name in sorted(tensors)},
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (directory / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    return directory


def _qwen3_rotate_half(values: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    head_dim = values.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=values.device) / head_dim))
    freqs = positions.clamp_min(0).float()[:, None] * inv_freq[None]
    angles = torch.cat((freqs, freqs), dim=-1)
    cos = angles.cos().to(values.dtype)[:, None]
    sin = angles.sin().to(values.dtype)[:, None]
    left, right = values.chunk(2, dim=-1)
    return values * cos + torch.cat((-right, left), dim=-1) * sin


def _draft_matrix_weight(
    draft_tensors: dict[str, torch.Tensor],
    draft_cfg,
    prefix: str,
    *,
    cache=None,
) -> torch.Tensor:
    if draft_cfg.exl3_bits is None:
        return draft_tensors[f"{prefix}.weight"]
    from hyperflare_recipes.components.exl3_mul1 import dequantize_mul1_linear

    return dequantize_mul1_linear(
        draft_tensors[f"{prefix}.trellis"],
        draft_tensors[f"{prefix}.suh"],
        draft_tensors[f"{prefix}.svh"],
        mul1=draft_tensors[f"{prefix}.mul1"],
        name=prefix,
        cache=cache,
    )


def _draft_attention_weights(
    draft_tensors: dict[str, torch.Tensor],
    draft_cfg,
    prefix: str,
    *,
    cache=None,
    include_qkv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if draft_cfg.exl3_bits is None:
        wq = draft_tensors[f"{prefix}.self_attn.q_proj.weight"]
        wk = draft_tensors[f"{prefix}.self_attn.k_proj.weight"]
        wv = draft_tensors[f"{prefix}.self_attn.v_proj.weight"]
        combined = torch.cat((wq, wk, wv), dim=0) if include_qkv else None
        return wq, wk, wv, combined
    q_width = draft_cfg.heads * draft_cfg.head_dim
    kv_width = draft_cfg.kv_heads * draft_cfg.head_dim
    qkv = _draft_matrix_weight(draft_tensors, draft_cfg, f"{prefix}.self_attn.qkv_proj", cache=cache)
    wq, wk, wv = (segment.contiguous() for segment in qkv.split((q_width, kv_width, kv_width), dim=0))
    return wq, wk, wv, qkv if include_qkv else None


def _draft_attention(
    q: torch.Tensor,
    all_k: torch.Tensor,
    all_v: torch.Tensor,
    attn_mask: torch.Tensor,
    *,
    backend: str,
    blk_len: int,
    q_heads: int,
    head_dim: int,
) -> torch.Tensor:
    q_heads_first = q.transpose(0, 1).unsqueeze(0)
    k_heads_first = all_k.transpose(0, 1).unsqueeze(0)
    v_heads_first = all_v.transpose(0, 1).unsqueeze(0)
    if backend == "sdpa":
        attended = F.scaled_dot_product_attention(
            q_heads_first, k_heads_first, v_heads_first, attn_mask=attn_mask
        ).squeeze(0)
    else:
        scores = torch.matmul(q_heads_first, k_heads_first.transpose(-2, -1)) * (head_dim**-0.5)
        scores = scores + attn_mask[0, 0].to(scores.dtype)
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q_heads_first.dtype)
        attended = torch.matmul(probs, v_heads_first).squeeze(0)
    return attended.transpose(0, 1).reshape(blk_len, q_heads * head_dim)


@torch.no_grad()
def dspark_reference_forward(
    target_snapshot,
    draft_snapshot,
    context_ids,
    block_ids,
    *,
    device: str | torch.device = "cpu",
    attn_backend: str = "sdpa",
    return_stages: bool = False,
) -> dict[str, object]:
    """Canonical PyTorch reference for Amazon-FMR/Ergo-dspark conditioned on target context taps.

    ``attn_backend`` selects ``"sdpa"`` or ``"eager"`` attention math to calibrate
    canonical backend spread. When ``return_stages`` is true, the returned mapping
    also contains per-layer draft stage tensors for isolation checks.
    """
    from safetensors.torch import load_file

    from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig

    if attn_backend not in ("sdpa", "eager"):
        raise ValueError(f"unsupported draft attention backend: {attn_backend!r}")
    target_snapshot = Path(target_snapshot)
    draft_snapshot = Path(draft_snapshot)
    device = torch.device(device)
    target_cfg = ModelConfig.load(target_snapshot)
    draft_cfg = DSparkConfig.load(draft_snapshot, target_cfg)
    if draft_cfg.exl3_bits is not None:
        from hyperflare_recipes.components.exl3_mul1 import Exl3DequantCache

        dequant_cache = Exl3DequantCache()
    else:
        dequant_cache = None

    ctx_ids = torch.as_tensor(context_ids, dtype=torch.long, device=device)
    blk_ids = torch.as_tensor(block_ids, dtype=torch.long, device=device)
    if ctx_ids.ndim != 1 or blk_ids.ndim != 1 or ctx_ids.numel() == 0 or blk_ids.numel() == 0:
        raise ValueError("context_ids and block_ids must be nonempty 1D integer sequences")

    _, layer_outputs = reference_forward(target_snapshot, ctx_ids, device=device, return_layer_outputs=True)
    auxiliary = torch.cat([layer_outputs[i].to(torch.bfloat16) for i in draft_cfg.auxiliary_layers], dim=-1)

    target_reader = _CheckpointReader(target_snapshot, device)
    draft_tensors = {k: v.to(device) for k, v in load_file(str(draft_snapshot / "model.safetensors")).items()}
    stages: dict[str, object] | None = {"layers": []} if return_stages else None

    ctx_len = ctx_ids.numel()
    blk_len = blk_ids.numel()
    ctx_positions = torch.arange(ctx_len, dtype=torch.long, device=device)
    blk_positions = torch.arange(ctx_len, ctx_len + blk_len, dtype=torch.long, device=device)

    fc_weight = _draft_matrix_weight(draft_tensors, draft_cfg, "fc", cache=dequant_cache)
    projected = F.linear(auxiliary, fc_weight)
    context_hidden = _rms_norm(projected, draft_tensors["hidden_norm.weight"], draft_cfg.eps, out_dtype=torch.bfloat16)
    if stages is not None:
        stages["projected"] = projected
        stages["context_hidden"] = context_hidden
        stages["fc_weight"] = fc_weight

    unique, inverse = blk_ids.unique(sorted=True, return_inverse=True)
    unique_embeds = torch.stack([target_reader.read("tok_embeddings.weight", int(tok)).to(torch.bfloat16) for tok in unique.tolist()])
    hidden = unique_embeds[inverse]
    if stages is not None:
        stages["embedding"] = hidden

    q_heads = draft_cfg.heads
    kv_heads = draft_cfg.kv_heads
    head_dim = draft_cfg.head_dim
    groups = q_heads // kv_heads
    total_len = ctx_len + blk_len
    k_pos = torch.arange(total_len, dtype=torch.long, device=device)[None, :]
    q_pos = blk_positions[:, None]
    allowed = (k_pos <= q_pos) & ((q_pos - k_pos) < draft_cfg.window)
    attn_mask = torch.full((1, 1, blk_len, total_len), float("-inf"), dtype=torch.bfloat16, device=device)
    attn_mask = attn_mask.masked_fill(allowed.view(1, 1, blk_len, total_len), 0.0)

    for layer in range(draft_cfg.layers):
        prefix = f"layers.{layer}"
        layer_input = hidden
        normed = _rms_norm(hidden, draft_tensors[f"{prefix}.input_layernorm.weight"], draft_cfg.eps, out_dtype=torch.bfloat16)
        wq, wk, wv, full_qkv = _draft_attention_weights(
            draft_tensors, draft_cfg, prefix, cache=dequant_cache, include_qkv=stages is not None
        )
        qkv_proj = F.linear(normed, full_qkv) if stages is not None else None

        ctx_k = F.linear(context_hidden, wk).view(ctx_len, kv_heads, head_dim)
        ctx_v = F.linear(context_hidden, wv).view(ctx_len, kv_heads, head_dim)
        ctx_k = _rms_norm(ctx_k, draft_tensors[f"{prefix}.self_attn.k_norm.weight"], draft_cfg.eps, out_dtype=torch.bfloat16)
        ctx_k = _qwen3_rotate_half(ctx_k, ctx_positions, draft_cfg.theta)

        q = F.linear(normed, wq).view(blk_len, q_heads, head_dim)
        k = F.linear(normed, wk).view(blk_len, kv_heads, head_dim)
        v = F.linear(normed, wv).view(blk_len, kv_heads, head_dim)
        q = _rms_norm(q, draft_tensors[f"{prefix}.self_attn.q_norm.weight"], draft_cfg.eps, out_dtype=torch.bfloat16)
        k = _rms_norm(k, draft_tensors[f"{prefix}.self_attn.k_norm.weight"], draft_cfg.eps, out_dtype=torch.bfloat16)
        q = _qwen3_rotate_half(q, blk_positions, draft_cfg.theta)
        k = _qwen3_rotate_half(k, blk_positions, draft_cfg.theta)

        all_k = torch.cat((ctx_k, k), dim=0)
        all_v = torch.cat((ctx_v, v), dim=0)
        if groups > 1:
            all_k = all_k.repeat_interleave(groups, dim=1)
            all_v = all_v.repeat_interleave(groups, dim=1)

        attended = _draft_attention(
            q,
            all_k,
            all_v,
            attn_mask,
            backend=attn_backend,
            blk_len=blk_len,
            q_heads=q_heads,
            head_dim=head_dim,
        )
        output_weight = _draft_matrix_weight(
            draft_tensors, draft_cfg, f"{prefix}.self_attn.o_proj", cache=dequant_cache
        )
        attn_out = F.linear(attended, output_weight)
        hidden = hidden + attn_out
        after_attn = hidden

        mlp_in = _rms_norm(hidden, draft_tensors[f"{prefix}.post_attention_layernorm.weight"], draft_cfg.eps, out_dtype=torch.bfloat16)
        gate_weight = _draft_matrix_weight(
            draft_tensors, draft_cfg, f"{prefix}.mlp.gate_proj", cache=dequant_cache
        )
        up_weight = _draft_matrix_weight(
            draft_tensors, draft_cfg, f"{prefix}.mlp.up_proj", cache=dequant_cache
        )
        down_weight = _draft_matrix_weight(
            draft_tensors, draft_cfg, f"{prefix}.mlp.down_proj", cache=dequant_cache
        )
        gate = F.linear(mlp_in, gate_weight)
        up = F.linear(mlp_in, up_weight)
        mlp_out = F.linear((F.silu(gate.float()) * up.float()).to(torch.bfloat16), down_weight)
        hidden = hidden + mlp_out
        if stages is not None:
            stages["layers"].append(
                {
                    "input": layer_input,
                    "input_normed": normed,
                    "qkv_proj_weight": full_qkv,
                    "qkv_proj": qkv_proj,
                    "q": q,
                    "k": k,
                    "v": v,
                    "attended": attended,
                    "o_proj_weight": output_weight,
                    "attn_out": attn_out,
                    "after_attn": after_attn,
                    "mlp_in": mlp_in,
                    "gate_weight": gate_weight,
                    "up_weight": up_weight,
                    "down_weight": down_weight,
                    "gate": gate,
                    "up": up,
                    "mlp_out": mlp_out,
                    "output": hidden,
                }
            )

    head_hidden = _rms_norm(hidden, draft_tensors["norm.weight"], draft_cfg.eps, out_dtype=torch.bfloat16)
    if draft_cfg.exl3_bits is not None and "head" in draft_cfg.exl3_bits:
        head_weight = _draft_matrix_weight(draft_tensors, draft_cfg, "draft_head", cache=dequant_cache)
    else:
        head_weight = target_reader.read("output.weight").to(torch.bfloat16)
    draft_logits = F.linear(head_hidden, head_weight)
    if draft_cfg.has_pruned_vocab:
        d2t = draft_tensors["d2t"].to(device).long()
        if d2t.ndim != 1 or d2t.numel() != draft_cfg.draft_vocab_size:
            raise ValueError(f"Ergo DSpark d2t must be 1D int32[{draft_cfg.draft_vocab_size}]")
        base_logits = torch.full(
            (blk_len, draft_cfg.text["vocab_size"]), float("-inf"), dtype=draft_logits.dtype, device=device
        )
        base_logits[:, d2t] = draft_logits
    else:
        base_logits = draft_logits
    result: dict[str, object] = {"base_logits": base_logits, "head_hidden": head_hidden}
    if stages is not None:
        stages["head_hidden"] = head_hidden
        stages["draft_head_weight"] = head_weight
        result["stages"] = stages
    return result


def create_synthetic_dspark_checkpoint(
    directory,
    target_snapshot,
    *,
    layers: int = 2,
    intermediate: int = 512,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 128,
    sliding_window: int = 256,
    block_size: int = 4,
    markov_rank: int = 64,
    target_layer_ids: tuple[int, ...] = (0, 2, 3),
    mask_token_id: int = 4,
    enable_confidence_head: bool = True,
    confidence_head_with_markov: bool = True,
    seed: int = 100,
) -> Path:
    """Write a synthetic Ergo DSpark BF16 checkpoint matching Amazon-FMR/Ergo-dspark."""
    from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = ModelConfig.load(target_snapshot)

    raw = {
        "architectures": ["DSparkDraftModel"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "block_size": block_size,
        "bos_token_id": 2,
        "confidence_head_with_markov": confidence_head_with_markov,
        "dflash_config": {
            "attention_mode": "gqa",
            "confidence_head_alpha": 1.0,
            "confidence_head_with_markov": confidence_head_with_markov,
            "enable_confidence_head": enable_confidence_head,
            "markov_head_type": "vanilla",
            "markov_rank": markov_rank,
            "mask_token_id": mask_token_id,
            "projector_type": "dspark",
            "target_layer_ids": list(target_layer_ids),
        },
        "draft_vocab_size": target.vocabulary,
        "dtype": "bfloat16",
        "enable_confidence_head": enable_confidence_head,
        "eos_token_id": 1,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": target.hidden,
        "intermediate_size": intermediate,
        "layer_types": ["sliding_attention"] * layers,
        "markov_head_type": "vanilla",
        "markov_rank": markov_rank,
        "max_position_embeddings": target.max_position_embeddings,
        "max_window_layers": layers,
        "model_type": "qwen3",
        "num_attention_heads": heads,
        "num_hidden_layers": layers,
        "num_key_value_heads": kv_heads,
        "num_target_layers": target.layers,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-12,
        "rope_parameters": {"rope_theta": 1_000_000, "rope_type": "default"},
        "rope_theta": 1_000_000,
        "sliding_window": sliding_window,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": True,
        "vocab_size": target.vocabulary,
    }
    DSparkConfig.from_dict(raw, target)

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn(shape, std=0.02):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)

    def norm_vec(shape):
        return (1.0 + 0.05 * torch.randn(shape, generator=gen, dtype=torch.float32)).to(torch.bfloat16)

    hidden = target.hidden
    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    tensors: dict[str, torch.Tensor] = {
        "fc.weight": randn((hidden, len(target_layer_ids) * hidden)),
        "hidden_norm.weight": norm_vec((hidden,)),
        "norm.weight": norm_vec((hidden,)),
        "markov_head.markov_w1.weight": randn((target.vocabulary, markov_rank)),
        "markov_head.markov_w2.weight": randn((target.vocabulary, markov_rank)),
    }
    if enable_confidence_head:
        conf_in = hidden + (markov_rank if confidence_head_with_markov else 0)
        tensors["confidence_head.proj.weight"] = randn((1, conf_in))
        tensors["confidence_head.proj.bias"] = randn((1,))

    for i in range(layers):
        prefix = f"layers.{i}"
        tensors[f"{prefix}.self_attn.q_proj.weight"] = randn((q_width, hidden))
        tensors[f"{prefix}.self_attn.k_proj.weight"] = randn((kv_width, hidden))
        tensors[f"{prefix}.self_attn.v_proj.weight"] = randn((kv_width, hidden))
        tensors[f"{prefix}.self_attn.o_proj.weight"] = randn((hidden, q_width))
        tensors[f"{prefix}.self_attn.q_norm.weight"] = norm_vec((head_dim,))
        tensors[f"{prefix}.self_attn.k_norm.weight"] = norm_vec((head_dim,))
        tensors[f"{prefix}.input_layernorm.weight"] = norm_vec((hidden,))
        tensors[f"{prefix}.post_attention_layernorm.weight"] = norm_vec((hidden,))
        tensors[f"{prefix}.mlp.gate_proj.weight"] = randn((intermediate, hidden))
        tensors[f"{prefix}.mlp.up_proj.weight"] = randn((intermediate, hidden))
        tensors[f"{prefix}.mlp.down_proj.weight"] = randn((hidden, intermediate))

    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    (directory / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
    return directory


def create_synthetic_exl3_dspark_checkpoint(
    directory,
    target_snapshot,
    *,
    layers: int = 2,
    intermediate: int = 512,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 128,
    sliding_window: int = 256,
    block_size: int = 4,
    markov_rank: int = 64,
    target_layer_ids: tuple[int, ...] = (0, 2, 3),
    mask_token_id: int = 4,
    enable_confidence_head: bool = True,
    confidence_head_with_markov: bool = True,
    pruned_vocab_size: int | None = None,
    include_head: bool = True,
    seed: int = 200,
) -> Path:
    """Write a synthetic EXL3 MUL1 Ergo DSpark draft checkpoint with per-class bitrates.

    The ``exl3`` metadata assigns 4-bit rates to ``qkv``, ``o``, ``gate``, ``up``,
    and ``down`` with 6-bit ``fc``; ``include_head=True`` also assigns a 4-bit
    ``head``. ``include_head=False`` omits the ``head`` entry and ``draft_head``
    tensors for full-vocabulary drafts that reuse the target checkpoint head;
    pruned draft vocabularies require an EXL3 ``head``.
    """
    from hyperflare_recipes.components.exl3_mul1 import EXL3_MUL1_SENTINEL, _exl3_half_bits
    from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = ModelConfig.load(target_snapshot)
    draft_vocab = target.vocabulary if pruned_vocab_size is None else int(pruned_vocab_size)

    raw = {
        "architectures": ["DSparkDraftModel"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "block_size": block_size,
        "bos_token_id": 2,
        "confidence_head_with_markov": confidence_head_with_markov,
        "dflash_config": {
            "attention_mode": "gqa",
            "confidence_head_alpha": 1.0,
            "confidence_head_with_markov": confidence_head_with_markov,
            "enable_confidence_head": enable_confidence_head,
            "markov_head_type": "vanilla",
            "markov_rank": markov_rank,
            "mask_token_id": mask_token_id,
            "projector_type": "dspark",
            "target_layer_ids": list(target_layer_ids),
        },
        "draft_vocab_size": draft_vocab,
        "dtype": "bfloat16",
        "enable_confidence_head": enable_confidence_head,
        "eos_token_id": 1,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": target.hidden,
        "intermediate_size": intermediate,
        "layer_types": ["sliding_attention"] * layers,
        "markov_head_type": "vanilla",
        "markov_rank": markov_rank,
        "max_position_embeddings": target.max_position_embeddings,
        "max_window_layers": layers,
        "model_type": "qwen3",
        "num_attention_heads": heads,
        "num_hidden_layers": layers,
        "num_key_value_heads": kv_heads,
        "num_target_layers": target.layers,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-12,
        "rope_parameters": {"rope_theta": 1_000_000, "rope_type": "default"},
        "rope_theta": 1_000_000,
        "sliding_window": sliding_window,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": True,
        "vocab_size": target.vocabulary,
        "exl3": {
            "qkv": 4,
            "o": 4,
            "gate": 4,
            "up": 4,
            "down": 4,
            "fc": 6,
            **({"head": 4} if include_head else {}),
        },
    }
    DSparkConfig.from_dict(raw, target)

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn(shape, std=0.02):
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)

    def norm_vec(shape):
        return (1.0 + 0.05 * torch.randn(shape, generator=gen, dtype=torch.float32)).to(torch.bfloat16)

    def exl3_matrix(prefix: str, in_features: int, out_features: int, bits: int, scale: float) -> None:
        if in_features % 128 or out_features % 128:
            raise ValueError(f"{prefix}: synthetic EXL3 shape must align to 128 channels")
        tile_words = 8 * _exl3_half_bits(bits)
        tensors[f"{prefix}.trellis"] = torch.randint(
            -32768, 32767, (in_features // 16, out_features // 16, tile_words),
            generator=gen, dtype=torch.int16,
        )
        tensors[f"{prefix}.suh"] = (torch.randn((in_features,), generator=gen, dtype=torch.float32) * (scale * 0.25) + scale).half()
        tensors[f"{prefix}.svh"] = (torch.randn((out_features,), generator=gen, dtype=torch.float32) * (scale * 0.25) + scale).half()
        tensors[f"{prefix}.mul1"] = torch.tensor(EXL3_MUL1_SENTINEL - (1 << 32), dtype=torch.int32)

    hidden = target.hidden
    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    tensors: dict[str, torch.Tensor] = {
        "hidden_norm.weight": norm_vec((hidden,)),
        "norm.weight": norm_vec((hidden,)),
        "markov_head.markov_w1.weight": randn((target.vocabulary, markov_rank)),
        "markov_head.markov_w2.weight": randn((draft_vocab, markov_rank)),
    }
    exl3_matrix("fc", len(target_layer_ids) * hidden, hidden, 6, 0.06)
    if include_head:
        exl3_matrix("draft_head", hidden, draft_vocab, 4, 0.08)
    if draft_vocab != target.vocabulary:
        step = max(1, target.vocabulary // draft_vocab)
        tensors["d2t"] = torch.arange(0, draft_vocab * step, step, dtype=torch.int32)
    if enable_confidence_head:
        conf_in = hidden + (markov_rank if confidence_head_with_markov else 0)
        tensors["confidence_head.proj.weight"] = randn((1, conf_in))
        tensors["confidence_head.proj.bias"] = randn((1,))

    for i in range(layers):
        prefix = f"layers.{i}"
        exl3_matrix(f"{prefix}.self_attn.qkv_proj", hidden, q_width + 2 * kv_width, 4, 0.12)
        exl3_matrix(f"{prefix}.self_attn.o_proj", q_width, hidden, 4, 0.12)
        tensors[f"{prefix}.self_attn.q_norm.weight"] = norm_vec((head_dim,))
        tensors[f"{prefix}.self_attn.k_norm.weight"] = norm_vec((head_dim,))
        tensors[f"{prefix}.input_layernorm.weight"] = norm_vec((hidden,))
        tensors[f"{prefix}.post_attention_layernorm.weight"] = norm_vec((hidden,))
        exl3_matrix(f"{prefix}.mlp.gate_proj", hidden, intermediate, 4, 0.08)
        exl3_matrix(f"{prefix}.mlp.up_proj", hidden, intermediate, 4, 0.08)
        exl3_matrix(f"{prefix}.mlp.down_proj", intermediate, hidden, 4, 0.08)

    save_file(tensors, str(directory / "model.safetensors"), metadata={"format": "pt"})
    (directory / "config.json").write_text(json.dumps(raw, indent=2) + "\n")
    return directory
