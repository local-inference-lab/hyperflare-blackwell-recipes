# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""C-RADIO image encoding with prepared projections."""

from dataclasses import dataclass
import json

import torch
from torch import nn
import triton
import triton.language as tl
from transformers.models.radio.configuration_radio import RadioConfig
from transformers.models.radio.modeling_radio import RadioLayer

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor
from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.rebuild_manifest import weight_container

PATCH_CAPACITIES = (1024, 4096, 13312)
FEATURES = 13312
HIDDEN = 4096
VISION_HIDDEN = 1280
REGISTER_TOKENS = 10
PIXEL_WIDTH = 3 * 16 * 16
PREFIX = "vision_model.radio_model.model."


FINAL_NORM_PREFIX = "vision_projector.vision_final_layernorm."
_FP8_DEQUANT_BLOCK_SIZE = 2048
_FP8_BATCH_BUDGET_BYTES = 24 << 20


@triton.jit(do_not_specialize=["numel", "scale"])
def _dequant_fp8_e4m3_bf16_kernel(
    Src,
    Dst,
    numel,
    scale,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-pass streaming FP8 E4M3FN -> BF16 dequantizer (1 cubin across all shapes)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < numel
    x = tl.load(Src + offs, mask=mask, other=0.0, eviction_policy="evict_first")
    y = (x.to(tl.float32) * scale.to(tl.float32)).to(tl.bfloat16)
    tl.store(Dst + offs, y, mask=mask, eviction_policy="evict_first")


def _dequantize_fp8_e4m3_to_bf16(src: torch.Tensor, scale_value: float, dst: torch.Tensor) -> None:
    """Dequantize contiguous float8_e4m3fn tensor into matching contiguous bfloat16 storage."""
    if (
        src.dtype != torch.float8_e4m3fn
        or dst.dtype != torch.bfloat16
        or src.shape != dst.shape
        or src.device != dst.device
        or not src.is_contiguous()
        or not dst.is_contiguous()
    ):
        raise ValueError("invalid contiguous FP8 E4M3FN -> BF16 dequantization operands")
    numel = src.numel()
    if numel == 0:
        return
    if dst.device.type == "cuda":
        grid = (triton.cdiv(numel, _FP8_DEQUANT_BLOCK_SIZE),)
        with torch.cuda.device(dst.device):
            _dequant_fp8_e4m3_bf16_kernel[grid](
                src.reshape(-1),
                dst.reshape(-1),
                numel,
                float(scale_value),
                BLOCK_SIZE=_FP8_DEQUANT_BLOCK_SIZE,
                num_warps=4,
            )
        return
    dst.copy_((src.to(torch.float32) * scale_value).to(torch.bfloat16))


@dataclass(frozen=True)
class VisionConfig:
    radio: dict
    projector_hidden: int
    hidden: int
    final_layernorm: bool = False

    @classmethod
    def from_dict(cls, raw):
        required = dict(downsample_ratio=0.5, patch_size=16, ps_version="v2",
                        vit_hidden_size=1280)
        for key, expected in required.items():
            if raw.get(key) != expected:
                raise ValueError(f"unsupported C-RADIO {key}: {raw.get(key)!r}")
        final_norm = raw.get("vision_final_layernorm")
        if final_norm is None:
            final_norm = bool((raw["llm_config"].get("num_nextn_predict_layers") or 0) > 0)
        elif type(final_norm) is not bool:
            raise ValueError(f"unsupported C-RADIO vision_final_layernorm: {final_norm!r}")
        radio = raw["vision_config"]
        required = dict(hidden_size=1280, num_attention_heads=16, num_hidden_layers=32,
                        mlp_ratio=4.0, patch_size=16, num_channels=3, max_img_size=2048,
                        num_cls_tokens=3, num_registers=7, hidden_act="gelu", qkv_bias=True,
                        use_swiglu_ffn=False, layerscale_value=1.0, drop_path_rate=0.0,
                        layer_norm_eps=1e-6)
        for key, expected in required.items():
            if radio.get(key) != expected:
                raise ValueError(f"unsupported RADIO {key}: {radio.get(key)!r}")
        if raw.get("projector_hidden_size") != 20480 or raw["llm_config"]["hidden_size"] != HIDDEN:
            raise ValueError("C-RADIO projector requires widths 5120, 20480, and 4096")
        return cls(radio, raw["projector_hidden_size"], HIDDEN, final_layernorm=final_norm)


@weight_container(('tensors', 'patch'))
@dataclass(frozen=True)
class VisionWeights:
    config: VisionConfig
    tensors: dict[str, torch.Tensor]
    patch: torch.Tensor

    @classmethod
    def load(cls, manifest, device, progress=None):
        config = VisionConfig.from_dict(json.loads((manifest.snapshot / "config.json").read_text()))
        prefixes = (PREFIX, "mlp1.") + ((FINAL_NORM_PREFIX,) if config.final_layernorm else ())
        with DirectWeightLoader(manifest, device, prefixes=prefixes, progress=progress) as loader:
            names = sorted(name for name in loader._selected_names() if not name.endswith("video_embedder.weight"))
            fp8_weights = [
                name for name in names
                if name.endswith(".weight") and loader._sources[name].dtype == torch.float8_e4m3fn
            ]
            fp8_set = set(fp8_weights)
            scale_names = {}
            for weight_name in fp8_weights:
                scale_name = weight_name.removesuffix(".weight") + ".weight_scale"
                if scale_name not in loader._sources:
                    raise ValueError(f"{weight_name}: FP8_WO vision weight requires {scale_name}")
                scale = loader._sources[scale_name]
                if (scale.dtype != torch.float32 or scale.numel() != 1
                        or not bool((torch.isfinite(scale) & (scale > 0)).all())):
                    raise ValueError(f"{scale_name}: expected a positive finite FP32 scalar")
                scale_names[weight_name] = scale_name
            consumed_scales = set(scale_names.values())
            plain_names = [name for name in names if name not in fp8_set and name not in consumed_scales]
            tensors = dict(zip(plain_names, loader.load_tensors(plain_names), strict=True))

            # Batch FP8 weights within _FP8_BATCH_BUDGET_BYTES so a full RADIO block
            # commits in one DirectWeightLoader flush while capping transient FP8 staging.
            small_batches: list[list[str]] = []
            current_batch: list[str] = []
            current_bytes = 0
            large_weights: list[str] = []
            for weight_name in fp8_weights:
                source = loader._sources[weight_name]
                weight_bytes = int(source.numel()) * int(source.element_size())
                if source.ndim > 0 and weight_bytes > _FP8_BATCH_BUDGET_BYTES:
                    large_weights.append(weight_name)
                    continue
                if current_batch and current_bytes + weight_bytes > _FP8_BATCH_BUDGET_BYTES:
                    small_batches.append(current_batch)
                    current_batch = []
                    current_bytes = 0
                current_batch.append(weight_name)
                current_bytes += weight_bytes
            if current_batch:
                small_batches.append(current_batch)

            for batch_names in small_batches:
                loaded_fp8 = loader.load_tensors(tuple(batch_names), temporary=True)
                for weight_name, weight_fp8 in zip(batch_names, loaded_fp8, strict=True):
                    scale_value = float(loader._sources[scale_names[weight_name]].item())
                    dequantized = persistent_empty(weight_fp8.shape, dtype=torch.bfloat16, device=device)
                    _dequantize_fp8_e4m3_to_bf16(weight_fp8, scale_value, dequantized)
                    record_numeric_tensor(dequantized)
                    tensors[weight_name] = dequantized
                del loaded_fp8

            for weight_name in large_weights:
                scale_value = float(loader._sources[scale_names[weight_name]].item())
                source = loader._sources[weight_name]
                dequantized = persistent_empty(source.shape, dtype=torch.bfloat16, device=device)
                row_bytes = max(1, (int(source.numel()) // max(1, int(source.shape[0]))) * int(source.element_size()))
                chunk_rows = max(1, min(int(source.shape[0]), _FP8_BATCH_BUDGET_BYTES // row_bytes))
                chunk_buf = torch.empty((chunk_rows, *source.shape[1:]), dtype=torch.float8_e4m3fn, device=device)
                for start in range(0, source.shape[0], chunk_rows):
                    rows = min(chunk_rows, source.shape[0] - start)
                    chunk = chunk_buf[:rows]
                    loader._copy(chunk, source[start:start + rows], numeric=False)
                    loader._session.flush()
                    _dequantize_fp8_e4m3_to_bf16(chunk, scale_value, dequantized[start:start + rows])
                del chunk_buf
                record_numeric_tensor(dequantized)
                tensors[weight_name] = dequantized
        stem = PREFIX + "patch_generator."
        patch = tensors.pop(stem + "embedder.weight")
        if patch.shape != (VISION_HIDDEN, PIXEL_WIDTH):
            raise ValueError("RADIO image patch projection requires 16 by 16 RGB patches")
        if config.final_layernorm:
            for suffix in ("weight", "bias"):
                tensor = tensors.get(FINAL_NORM_PREFIX + suffix)
                if tensor is None or tensor.shape != (VISION_HIDDEN,):
                    raise ValueError(f"C-RADIO vision_final_layernorm.{suffix} requires width {VISION_HIDDEN}")
        if any(t.dtype != torch.bfloat16 for t in (*tensors.values(), patch)):
            raise ValueError("RADIO projections and normalization parameters require BF16 storage")
        return cls(config, tensors, patch)


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_merge_indices: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device):
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)
        n = PATCH_CAPACITIES[-1]
        return cls(zeros((n, PIXEL_WIDTH), torch.float32), zeros((n, 2), torch.int64),
                   zeros((n, 4), torch.int64), zeros((n, 4), torch.float32), zeros((n // 4, 4)),
                   zeros(2), zeros(1), zeros(1), zeros(1) - 1, zeros(1, torch.int64), zeros(1))

    def buffers(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    patch_hidden: torch.Tensor
    hidden: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    projected: torch.Tensor
    mlp_up: torch.Tensor
    merged: torch.Tensor
    activated: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, patches, device, *, examples=None):
        def zeros(role, shape):
            return declaration_tensor(examples, "nemotron.vision." + role, shape, torch.bfloat16, device)
        rows = patches + REGISTER_TOKENS
        pixels = zeros("pixels", (patches, PIXEL_WIDTH))
        patch_hidden = zeros("patch_hidden", (patches, VISION_HIDDEN))
        hidden, projected = (zeros(role, (rows, VISION_HIDDEN)) for role in ("hidden", "projected"))
        mlp_up = zeros("mlp_up", (rows, 4 * VISION_HIDDEN))
        qkv = zeros("qkv", (rows, 3 * VISION_HIDDEN))
        query, key, value = (zeros(role, (rows, 16, 80)) for role in ("query", "key", "value"))
        attended = zeros("attended", (rows, VISION_HIDDEN))
        merged = zeros("merged", (patches // 4, 4 * VISION_HIDDEN))
        activated = zeros("activated", (patches // 4, 20480))
        output = zeros("output", (patches // 4, HIDDEN))
        return cls(pixels, patch_hidden, hidden, qkv, query, key, value, attended, projected,
                   mlp_up, merged, activated, output)


class _Projection(nn.Module):
    def __init__(self, weight, source, output, *, session, name, bias=None, separate_bias=False):
        super().__init__()
        self.post_bias = None
        if separate_bias and bias is not None:
            record_numeric_tensor(bias)
            self.post_bias = bias
            bias = None
        self.operation = UnquantizedProjection(source, weight, output, session=session, name=name, bias=bias)

    def forward(self, source):
        value = self.operation(source)
        return value if self.post_bias is None else value + self.post_bias

    def functional(self, *, session):
        self.operation.functional(session=session)
        return self


class _Attention(nn.Module):
    def __init__(self, weights, scratch, cu, *, session, workspace, name):
        super().__init__()
        s = scratch
        self.qkv = _Projection(weights["attn.qkv.weight"], s.hidden, s.qkv, session=session,
                               name=name + ".qkv", bias=weights["attn.qkv.bias"])
        # Unbiased GEMM + residual-fused bias avoids cuBLASLt's fused-bias epilogue regression at 1024+10 rows.
        self.output = _Projection(weights["attn.proj.weight"], s.attended, s.projected, session=session,
                                  name=name + ".output", bias=weights["attn.proj.bias"],
                                  separate_bias=s.patches.shape[0] <= 1024)
        self.attend = PreparedVarlenAttention(s.query, s.key, s.value, cu, s.attended.view_as(s.query),
                                             session=session, workspace=workspace, name=name + ".attention")

    def functional(self, *, session):
        self.qkv.functional(session=session)
        self.output.functional(session=session)
        self.attend.functional(session=session)
        self.cu = None
        return self

    def forward(self, source, attention_mask=None, **kwargs):
        q, k, v = (value.contiguous() for value in self.qkv(source).view(-1, 3, 16, 80).unbind(1))
        attended = self.attend(q, k, v, attention_mask)
        return self.output(attended.reshape(source.shape[0], VISION_HIDDEN)), None


def _norm(weight, bias, eps):
    with torch.device("meta"):
        module = nn.LayerNorm(weight.numel(), eps=eps)
    module.weight = nn.Parameter(weight, requires_grad=False)
    module.bias = nn.Parameter(bias, requires_grad=False)
    return module


class PreparedVision:
    def __init__(self, weights, scratch, inputs, *, session, workspace, name):
        self.session = session
        self.scratch, self.inputs = scratch, inputs
        s = scratch
        tensors = weights.tensors
        n, device = s.patches.shape[0], s.patches.device
        self.patch_capacity = n
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)
        cu = zeros((2,))
        self.position_weight = tensors[PREFIX + "patch_generator.pos_embed"].reshape(-1, VISION_HIDDEN)
        self.registers = tensors[PREFIX + "patch_generator.cls_token.token"]
        self.patch = UnquantizedProjection(s.patches, weights.patch, s.patch_hidden,
                                          session=session, name=name + ".patch")
        config = RadioConfig(**weights.config.radio)
        self.blocks = []
        for layer in range(config.num_hidden_layers):
            prefix = PREFIX + f"blocks.{layer}."
            w = {key.removeprefix(prefix): value for key, value in tensors.items() if key.startswith(prefix)}
            with torch.device("meta"):
                block = RadioLayer(config)
            block.norm1 = _norm(w["norm1.weight"], w["norm1.bias"], config.layer_norm_eps)
            block.norm2 = _norm(w["norm2.weight"], w["norm2.bias"], config.layer_norm_eps)
            block.layer_scale1 = block.layer_scale2 = nn.Identity()
            block.attention = _Attention(w, s, cu, session=session, workspace=workspace, name=f"{name}.{layer}")
            block.mlp.fc1 = _Projection(w["mlp.fc1.weight"], s.hidden, s.mlp_up,
                session=session, name=f"{name}.{layer}.up", bias=w["mlp.fc1.bias"])
            # Unbiased fc2 avoids cuBLASLt's 4-5x fused-bias epilogue slowdown on [M, 5120] -> 1280.
            block.mlp.fc2 = _Projection(w["mlp.fc2.weight"], s.mlp_up, s.projected,
                session=session, name=f"{name}.{layer}.down", bias=w["mlp.fc2.bias"], separate_bias=True)
            block.eval()
            self.blocks.append(block)
        self.final_norm = (
            _norm(tensors[FINAL_NORM_PREFIX + "weight"], tensors[FINAL_NORM_PREFIX + "bias"], config.layer_norm_eps)
            if weights.config.final_layernorm else None
        )
        self.projector_norm = tensors["mlp1.0.weight"]
        self.up = UnquantizedProjection(s.merged, tensors["mlp1.1.weight"], s.activated,
                                       session=session, name=name + ".projector_up")
        self.down = UnquantizedProjection(s.activated, tensors["mlp1.3.weight"], s.output,
                                         session=session, name=name + ".projector_down")
        self.release_outputs()

    def release_outputs(self):
        self.patch.functional(session=self.session)
        for block in self.blocks:
            block.attention.functional(session=self.session)
            block.mlp.fc1.functional(session=self.session)
            block.mlp.fc2.functional(session=self.session)
        self.up.functional(session=self.session)
        self.down.functional(session=self.session)
        self.scratch = None
        return self

    def __call__(self, patches, interpolation_indices, interpolation_weights, merge_indices, cu):
        patches = patches.to(self.registers.dtype)
        positions = (self.position_weight[interpolation_indices].float()
                     * interpolation_weights[:, :, None]).sum(1).to(patches.dtype)
        hidden = torch.cat((self.registers, self.patch(patches) + positions), dim=0)
        for block in self.blocks:
            hidden = block(hidden, attention_mask=cu)
        features = hidden[REGISTER_TOKENS:]
        if self.final_norm is not None:
            features = self.final_norm(features)
        merged = features[merge_indices].flatten(1).float()
        merged = merged * torch.rsqrt(merged.square().mean(-1, keepdim=True) + 1e-5)
        merged = (merged * self.projector_norm.float()).to(torch.bfloat16)
        activated = torch.relu(self.up(merged))
        activated = activated * activated
        return self.down(activated)
