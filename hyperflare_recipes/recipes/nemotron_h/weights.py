# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-H checkpoint transfers preserving each declared weight format."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    _aligned_range,
    prepare_experts_weights,
    retained_storage_context,
)
from ignition.declaration import validate_relative_path
from ignition.preparation.checkpoint import (
    CheckpointError,
    IndexedCheckpoint,
    _parse_json,
    _read_header,
    inspect_indexed_checkpoint,
)
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_cat,
    persistent_copy,
    persistent_empty,
)
from ignition.preparation.quantization import expert_format, quantized_layers
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig

PREFIX = "language_model.backbone"
NRV2_MOCK_MODES = ("hybrid", "a16", "a4")
_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_EMBED_DEQUANT_BLOCK_ROWS = 4
_EMBED_DEQUANT_BLOCK_GROUPS = 32


@triton.jit
def _fp4_nibble_to_f32(q):
    """Decode 4-bit FP4 E2M1 nibble (including -0.0) into IEEE-754 FP32 bits."""
    q_u32 = q.to(tl.uint32)
    mag = q_u32 & 7
    sign = (q_u32 & 8) << 28
    normal = ((126 + (mag >> 1)) << 23) | ((mag & 1) << 22)
    bits = tl.where(mag == 0, 0, tl.where(mag == 1, 0x3F000000, normal)) | sign
    return bits.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["rows", "gain"])
def _dequant_nvfp4_g16_bf16_kernel(
    W,
    S,
    OutU32,
    rows,
    gain,
    w_stride,
    s_stride,
    out_stride,
    HALF_HIDDEN: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    """Single-pass streaming W4A16_NVFP4 G16 -> BF16 dequantizer (two BF16 outputs per packed byte)."""
    pid_r = tl.program_id(0)
    pid_g = tl.program_id(1)
    r_offs = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    r_mask = r_offs < rows
    r_i64 = r_offs.to(tl.int64)

    g_offs = pid_g * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    n_groups: tl.constexpr = HALF_HIDDEN // 8
    g_mask = g_offs < n_groups

    s_ptrs = S + r_i64[:, None] * s_stride + g_offs[None, :].to(tl.int64)
    s_f32 = tl.load(
        s_ptrs, mask=r_mask[:, None] & g_mask[None, :], other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    eff_scale = s_f32 * gain.to(tl.float32)

    BLOCK_BYTES: tl.constexpr = BLOCK_GROUPS * 8
    c_offs = pid_g * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
    c_mask = c_offs < HALF_HIDDEN
    full_mask = r_mask[:, None] & c_mask[None, :]

    w_ptrs = W + r_i64[:, None] * w_stride + c_offs[None, :].to(tl.int64)
    w_u8 = tl.load(w_ptrs, mask=full_mask, other=0, eviction_policy="evict_first")

    scale_bc = tl.broadcast_to(eff_scale[:, :, None], (BLOCK_ROWS, BLOCK_GROUPS, 8)).reshape(
        BLOCK_ROWS, BLOCK_BYTES
    )
    lo_f32 = _fp4_nibble_to_f32(w_u8 & 0x0F) * scale_bc
    hi_f32 = _fp4_nibble_to_f32((w_u8 >> 4) & 0x0F) * scale_bc

    lo_u16 = lo_f32.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    hi_u16 = hi_f32.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    packed_u32 = lo_u16 | (hi_u16 << 16)

    out_ptrs = OutU32 + r_i64[:, None] * out_stride + c_offs[None, :].to(tl.int64)
    tl.store(out_ptrs, packed_u32, mask=full_mask, eviction_policy="evict_first")


def _dequantize_nvfp4_g16_to_bf16(
    w: torch.Tensor,
    s: torch.Tensor,
    gain: float,
    out: torch.Tensor,
    *,
    lut: torch.Tensor | None = None,
) -> None:
    """Dequantize contiguous W4A16_NVFP4 G16 rows into contiguous BF16 output storage."""
    if w.ndim != 2 or s.ndim != 2 or out.ndim != 2:
        raise ValueError("NVFP4 G16 embedding dequantization requires 2D weight, scale, and output tensors")
    rows, hidden = out.shape
    if (
        hidden <= 0
        or hidden % 16 != 0
        or w.dtype != torch.uint8
        or s.dtype != torch.float8_e4m3fn
        or out.dtype != torch.bfloat16
        or w.shape != (rows, hidden // 2)
        or s.shape != (rows, hidden // 16)
        or w.device != out.device
        or s.device != out.device
        or not w.is_contiguous()
        or not s.is_contiguous()
        or not out.is_contiguous()
    ):
        raise ValueError("invalid contiguous W4A16_NVFP4 G16 dequantization operands")
    if rows == 0:
        return
    if out.device.type == "cuda" and out.data_ptr() % 4 == 0:
        out_u32 = out.view(torch.uint32)
        grid = (
            triton.cdiv(rows, _EMBED_DEQUANT_BLOCK_ROWS),
            triton.cdiv(hidden // 16, _EMBED_DEQUANT_BLOCK_GROUPS),
        )
        with torch.cuda.device(out.device):
            _dequant_nvfp4_g16_bf16_kernel[grid](
                w,
                s,
                out_u32,
                rows,
                float(gain),
                w.stride(0),
                s.stride(0),
                out_u32.stride(0),
                HALF_HIDDEN=hidden // 2,
                BLOCK_ROWS=_EMBED_DEQUANT_BLOCK_ROWS,
                BLOCK_GROUPS=_EMBED_DEQUANT_BLOCK_GROUPS,
                num_warps=4,
            )
        return
    table = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=out.device) if lut is None else lut
    lo = table[(w & 0x0F).to(torch.int64)]
    hi = table[((w >> 4) & 0x0F).to(torch.int64)]
    deq = torch.stack((lo, hi), dim=-1).view(rows, hidden // 16, 16)
    out.copy_((deq * (s.float() * gain).unsqueeze(-1)).reshape(rows, hidden).to(torch.bfloat16))


def inspect_nemotron_checkpoint(snapshot: str | Path) -> IndexedCheckpoint:
    """Inspect a Nemotron-H checkpoint, tolerating an omitted index metadata.total_size."""
    snapshot_path = Path(snapshot).expanduser().absolute()
    index_path = snapshot_path / "model.safetensors.index.json"
    if not index_path.is_file():
        return inspect_indexed_checkpoint(snapshot_path)
    index = _parse_json(index_path.read_bytes(), "model.safetensors.index.json")
    metadata = index.get("metadata")
    if isinstance(metadata, Mapping) and "total_size" in metadata:
        return inspect_indexed_checkpoint(snapshot_path)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise CheckpointError("model.safetensors.index.json: missing weight_map")
    shard_names = set()
    for name, shard in weight_map.items():
        if not name or not isinstance(shard, str):
            raise CheckpointError(f"invalid indexed shard for {name}: {shard!r}")
        if shard not in shard_names:
            try:
                validate_relative_path(shard, f"indexed shard for {name}")
            except ValueError as error:
                raise CheckpointError(f"invalid indexed shard for {name}: {shard!r}") from error
            if not shard.endswith(".safetensors"):
                raise CheckpointError(f"invalid indexed shard for {name}: {shard!r}")
            shard_names.add(shard)
    tensors, shards = {}, []
    for shard in sorted(shard_names):
        record, entries = _read_header(snapshot_path / shard, shard)
        for name in entries:
            if name in tensors:
                raise CheckpointError(f"duplicate tensor across shards: {name}")
            if weight_map.get(name) != shard:
                raise CheckpointError(f"index/shard mismatch for {name}: found in {shard}")
        tensors.update(entries)
        shards.append(record)
    missing = weight_map.keys() - tensors.keys()
    if missing:
        raise CheckpointError(f"indexed tensor missing from shards: {min(missing)}")
    return IndexedCheckpoint(snapshot_path, MappingProxyType(tensors), tuple(shards))


def _mock_nrv2_tensors(seed_key, shape, *, device):
    """Synthesize deterministic finite NRV2 seeds and signed E4M3 scales for engineering benchmarks."""
    rows_shape, cols = shape[:-1], shape[-1]
    if cols % 128:
        raise ValueError(f"{seed_key}: NRV2 G128 requires input width divisible by 128, got {cols}")
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    generator = torch.Generator(device=device).manual_seed(seed)
    seeds = torch.randint(0, 65536, (*rows_shape, cols // 8), dtype=torch.int32,
                          device=device, generator=generator).to(torch.uint16)
    scales = (torch.randn((*rows_shape, cols // 128), dtype=torch.float32,
                          device=device, generator=generator) * 0.02).clamp(-0.25, 0.25).to(torch.float8_e4m3fn)
    return seeds, scales


def _ungated_nvfp4_expert_scales(sources, prefixes):
    w1, w2, a1, a2 = [], [], [], []
    for prefix in prefixes:
        values = {}
        for projection in ("up_proj", "down_proj"):
            for suffix in ("weight_scale_2", "input_scale"):
                name = f"{prefix}.{projection}.{suffix}"
                value = sources[name]
                if (value.device.type != "cpu" or value.dtype != torch.float32 or value.numel() != 1
                        or not bool((torch.isfinite(value) & (value > 0)).all())):
                    raise ValueError(f"{name}: expected a finite positive FP32 scalar")
                values[projection, suffix] = value.item()
        w1.append(values["up_proj", "weight_scale_2"])
        w2.append(values["down_proj", "weight_scale_2"])
        a1.append(values["up_proj", "input_scale"])
        a2.append(values["down_proj", "input_scale"])
    return (torch.tensor(w1, dtype=torch.float32), torch.tensor(w2, dtype=torch.float32),
            torch.tensor(a1, dtype=torch.float32).reciprocal(), torch.tensor(a2, dtype=torch.float32).reciprocal())


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[dict, ...]
    allocated_bytes: int
    vision: object = None
    draft: object = None
    scale_scratch: tuple[torch.Tensor, ...] = ()

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, draft_checkpoint=None,
             nrv2_mock_mode=None, draft_body_quantization=None, expert_scale_compression=None):
        before = allocated_tensor_bytes(device)
        with NemotronWeightLoader(manifest, device, shard=shard, progress=progress,
                                  nrv2_mock_mode=nrv2_mock_mode,
                                  expert_scale_compression=expert_scale_compression) as loader:
            config = loader.config
            embedding = loader.load_embedding()
            norm = loader.load_tensor(PREFIX + ".norm_f.weight")
            head = loader.load_linear("language_model.lm_head", rows=shard.partition(config.vocabulary))
            layers = tuple(loader.load_layer(i) for i in range(len(config.layers)))
            scale_scratch = loader.scale_scratch
        from .vision import VisionWeights
        vision = VisionWeights.load(manifest, device, progress=progress)
        draft = None
        if draft_checkpoint is not None:
            from .draft_config import DraftConfig
            from .draft_weights import DraftWeights

            config = replace(config, draft=DraftConfig.load(draft_checkpoint, config))
            config.validate_shard(shard)
            draft = DraftWeights.load(
                draft_checkpoint, config.draft, device, shard=shard, progress=progress,
                draft_body_quantization=draft_body_quantization,
            )
        return cls(
            config, shard, embedding, norm, head, layers,
            allocated_tensor_bytes(device) - before,
            vision=vision, draft=draft, scale_scratch=scale_scratch,
        )


class NemotronWeightLoader(DirectWeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None,
                 nrv2_mock_mode=None, expert_scale_compression=None):
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)
        if nrv2_mock_mode is not None and nrv2_mock_mode not in NRV2_MOCK_MODES:
            raise ValueError(f"unsupported NRV2 mock mode: {nrv2_mock_mode!r}")
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("Nemotron-H expert scale compression must be None or 'csf'")
        if expert_scale_compression is not None and nrv2_mock_mode is not None:
            raise ValueError("Nemotron-H expert scale compression does not support NRV2 mock mode")
        self.nrv2_mock_mode = nrv2_mock_mode
        self.expert_scale_compression = expert_scale_compression
        self.expert_scale_scratch = {}
        self.config, self.shard = ModelConfig.load(manifest.snapshot), shard
        self.config.validate_shard(shard)

    @property
    def scale_scratch(self) -> tuple[torch.Tensor, ...]:
        return tuple(tensor for pair in self.expert_scale_scratch.values() for tensor in pair)

    @cached_property
    def quantization(self):
        config = json.loads((self.manifest.metadata_path / "config.json").read_text())
        if "quantization_config" in config:
            return quantized_layers(config)
        hf_quant_path = self.manifest.metadata_path / "hf_quant_config.json"
        if hf_quant_path.is_file():
            raw = json.loads(hf_quant_path.read_text())
            producer = raw.get("producer")
            quant = raw.get("quantization")
            if (not isinstance(producer, Mapping) or producer.get("name") != "modelopt"
                    or not isinstance(quant, Mapping)
                    or quant.get("quant_algo") != "MIXED_PRECISION"
                    or quant.get("kv_cache_quant_algo") is not None
                    or not isinstance(quant.get("quantized_layers"), Mapping)):
                raise ValueError("expected modelopt MIXED_PRECISION hf_quant_config.json with unquantized KV")
            return quant["quantized_layers"]
        return quantized_layers(config)

    def _selected_names(self):
        return {name for name in super()._selected_names()
                if name.startswith(("language_model.backbone.", "language_model.lm_head."))}

    def load_embedding(self):
        """Load BF16 embeddings directly or dequantize W4A16_NVFP4 G16 embeddings row-wise."""
        prefix = PREFIX + ".embeddings"
        vocab, hidden = self.config.vocabulary, self.config.hidden
        if prefix not in self.quantization:
            embedding = self.load_tensor(prefix + ".weight")
            if embedding.dtype != torch.bfloat16 or embedding.shape != (vocab, hidden):
                raise ValueError("Nemotron-H requires a BF16 embedding matching the configured vocabulary")
            return embedding
        fmt = self.linear_format(prefix)
        if fmt != "nvfp4" or self.quantization[prefix].get("quant_algo") != "W4A16_NVFP4":
            raise ValueError(f"{prefix}: unsupported embedding quantization {self.quantization[prefix]!r}")
        source = self._sources[f"{prefix}.weight"]
        scale = self._sources[f"{prefix}.weight_scale"]
        scale2 = self._sources[f"{prefix}.weight_scale_2"]
        if (hidden % 16 != 0 or source.dtype != torch.uint8 or source.shape != (vocab, hidden // 2)
                or scale.dtype != torch.float8_e4m3fn or scale.shape != (vocab, hidden // 16)
                or scale2.dtype != torch.float32 or scale2.numel() != 1
                or not bool((torch.isfinite(scale2) & (scale2 > 0)).all())):
            raise ValueError(f"{prefix}: invalid W4A16_NVFP4 embedding storage")
        gain = float(scale2.item())
        out = persistent_empty((vocab, hidden), dtype=torch.bfloat16, device=self.device)
        lut = None if self.device.type == "cuda" else torch.tensor(
            _FP4_E2M1_TABLE, dtype=torch.float32, device=self.device
        )
        chunk_rows = max(1, min(4096, vocab))
        w_buf = torch.empty((chunk_rows, hidden // 2), dtype=torch.uint8, device=self.device)
        s_buf = torch.empty((chunk_rows, hidden // 16), dtype=torch.float8_e4m3fn, device=self.device)
        for start in range(0, vocab, chunk_rows):
            rows = min(chunk_rows, vocab - start)
            w = w_buf[:rows]
            s = s_buf[:rows]
            self._copy(w, source[start:start + rows], numeric=False)
            self._copy(s, scale[start:start + rows], numeric=False)
            self._session.flush()
            _dequantize_nvfp4_g16_to_bf16(w, s, gain, out[start:start + rows], lut=lut)
        record_numeric_tensor(out)
        return out

    def _resolve_nrv_expert_spec(self, mixer, prefixes):
        entry = self.quantization.get(f"{mixer}.experts")
        if entry is None:
            entry = self.quantization.get(f"{prefixes[0]}.up_proj")
        if not isinstance(entry, Mapping):
            return None
        algo = entry.get("quant_algo")
        if algo not in ("NRV1", "NRV2", "PRQ1", "PRQ2", "PRQ3"):
            return None
        group_size = entry.get("group_size")
        if algo in ("NRV1", "PRQ1"):
            valid_groups = (128,)
        elif algo == "PRQ3":
            valid_groups = (16, 32, 128)
        else:
            valid_groups = (16, 32, 64, 128)
        if group_size not in valid_groups or entry.get("weight_scale_encoding") is not None:
            raise ValueError(f"{mixer}.experts: unsupported {algo} expert quantization {entry!r}")
        return algo.lower(), group_size

    def _load_prq_experts(self, prefixes, *, fmt, group_size, hidden_size, intermediate_size,
                          intermediate_range=None):
        from b12x.moe import fused_moe as moe

        if fmt not in ("prq1", "prq2"):
            raise ValueError(f"{prefixes[0]}: unsupported PRQ MoE format {fmt!r}")
        count = len(prefixes)
        alignment = max(group_size, 16)
        first, last = _aligned_range(intermediate_range, intermediate_size, alignment)
        local = last - first
        if hidden_size % alignment:
            raise ValueError(f"{fmt.upper()} experts require hidden width aligned to {alignment}")

        seed_bytes_div = 8 if fmt == "prq1" else 4
        w13_seeds_u8 = torch.empty((count, local, hidden_size // seed_bytes_div), dtype=torch.uint8, device=self.device)
        w13_scales = torch.empty((count, local, hidden_size // group_size), dtype=torch.float8_e4m3fn, device=self.device)
        w2_seeds_u8 = torch.empty((count, hidden_size, local // seed_bytes_div), dtype=torch.uint8, device=self.device)
        w2_scales = torch.empty((count, hidden_size, local // group_size), dtype=torch.float8_e4m3fn, device=self.device)
        ws2_present = [
            f"{prefix}.{proj}.weight_scale_2" in self._sources
            for prefix in prefixes
            for proj in ("up_proj", "down_proj")
        ]
        if any(ws2_present) and not all(ws2_present):
            raise ValueError(f"{prefixes[0]}: partial PRQ weight_scale_2 across experts")
        has_ws2 = all(ws2_present)
        in_scale_present = [
            f"{prefix}.{proj}.input_scale" in self._sources
            for prefix in prefixes
            for proj in ("up_proj", "down_proj")
        ]
        if fmt == "prq2" and group_size == 128 and any(in_scale_present) and not all(in_scale_present):
            raise ValueError(f"{prefixes[0]}: partial PRQ2 input_scale across experts")
        use_a4_hybrid = fmt == "prq2" and group_size == 128 and all(in_scale_present)
        w13_ws2_vals, w2_ws2_vals = [], []
        a1_in_vals, a2_in_vals = [], []
        for index, prefix in enumerate(prefixes):
            for projection, seed_dst, scale_dst, rows, cols, is_down in (
                ("up_proj", w13_seeds_u8[index], w13_scales[index], intermediate_size, hidden_size, False),
                ("down_proj", w2_seeds_u8[index], w2_scales[index], hidden_size, intermediate_size, True),
            ):
                w_src = self._sources[f"{prefix}.{projection}.weight"]
                s_src = self._sources[f"{prefix}.{projection}.weight_scale"]
                if w_src.dtype != torch.uint8 or w_src.shape != (rows, cols // seed_bytes_div):
                    raise ValueError(f"{prefix}.{projection}: invalid {fmt.upper()} seed geometry {w_src.dtype} {tuple(w_src.shape)}")
                if s_src.dtype != torch.float8_e4m3fn or s_src.shape != (rows, cols // group_size):
                    raise ValueError(f"{prefix}.{projection}: invalid {fmt.upper()} scale geometry")
                if is_down:
                    seed_slice = w_src[:, first // seed_bytes_div : last // seed_bytes_div]
                    scale_slice = s_src[:, first // group_size : last // group_size]
                else:
                    seed_slice = w_src[first:last]
                    scale_slice = s_src[first:last]
                self._copy(seed_dst, seed_slice, numeric=False)
                self._copy(scale_dst, scale_slice, numeric=False)
                if has_ws2:
                    val = self._sources[f"{prefix}.{projection}.weight_scale_2"]
                    if (val.device.type != "cpu" or val.dtype != torch.float32 or val.numel() != 1
                            or not bool((torch.isfinite(val) & (val > 0)).all())):
                        raise ValueError(f"{prefix}.{projection}.weight_scale_2: expected finite positive FP32 scalar")
                    (w2_ws2_vals if is_down else w13_ws2_vals).append(float(val.item()))
                if use_a4_hybrid:
                    val = self._sources[f"{prefix}.{projection}.input_scale"]
                    if (val.device.type != "cpu" or val.dtype != torch.float32 or val.numel() != 1
                            or not bool((torch.isfinite(val) & (val > 0)).all())):
                        raise ValueError(f"{prefix}.{projection}.input_scale: expected finite positive FP32 scalar")
                    (a2_in_vals if is_down else a1_in_vals).append(float(val.item()))
        self._session.flush()
        w13_seeds = w13_seeds_u8.view(torch.uint16)
        w2_seeds = w2_seeds_u8.view(torch.uint16)
        w13_ws2 = w2_ws2 = None
        if has_ws2:
            w13_ws2 = persistent_copy(torch.tensor(w13_ws2_vals, dtype=torch.float32, device=self.device))
            w2_ws2 = persistent_copy(torch.tensor(w2_ws2_vals, dtype=torch.float32, device=self.device))
            record_numeric_tensor(w13_ws2)
            record_numeric_tensor(w2_ws2)
        if fmt == "prq1":
            plan = moe.plan_weights(
                source=moe.PackedSource(format="nrv1", nrv2_group_size=128, nrv1_codebook="dual32"),
                activation=moe.ActivationSpec(mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16),
                geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local),
            )
            weights = moe.NRV1Weights(
                w13_seeds=w13_seeds, w13_scales=w13_scales,
                w2_seeds=w2_seeds, w2_scales=w2_scales,
                w13_global_scale=w13_ws2, w2_global_scale=w2_ws2,
            )
            return prepare_experts_weights(plan=plan, weights=weights, allocate=persistent_empty)
        if use_a4_hybrid:
            a1_cpu = torch.tensor(a1_in_vals, dtype=torch.float32).reciprocal()
            a2_cpu = torch.tensor(a2_in_vals, dtype=torch.float32).reciprocal()
            if not bool((torch.isfinite(a1_cpu) & (a1_cpu > 0)).all()) or not bool((torch.isfinite(a2_cpu) & (a2_cpu > 0)).all()):
                raise ValueError(f"{prefixes[0]}: nonfinite PRQ2 reciprocal input_scale")
            a1_gscale = persistent_copy(a1_cpu.to(self.device))
            a2_gscale = persistent_copy(a2_cpu.to(self.device))
            record_numeric_tensor(a1_gscale)
            record_numeric_tensor(a2_gscale)
            plan = moe.plan_weights(
                source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
                activation=moe.ActivationSpec(
                    mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16, a16_max_tokens=64,
                ),
                geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local),
            )
            weights = moe.NRV2Weights(
                w13_seeds=w13_seeds, w13_scales=w13_scales,
                w2_seeds=w2_seeds, w2_scales=w2_scales,
                a1_gscale=a1_gscale, a2_gscale=a2_gscale,
                w13_global_scale=w13_ws2, w2_global_scale=w2_ws2,
            )
            return prepare_experts_weights(plan=plan, weights=weights, allocate=persistent_empty)
        plan = moe.plan_weights(
            source=moe.PackedSource(format="nrv2", nrv2_group_size=group_size),
            activation=moe.ActivationSpec(mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16),
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local),
        )
        weights = moe.NRV2Weights(
            w13_seeds=w13_seeds, w13_scales=w13_scales,
            w2_seeds=w2_seeds, w2_scales=w2_scales,
            w13_global_scale=w13_ws2, w2_global_scale=w2_ws2,
        )
        return prepare_experts_weights(plan=plan, weights=weights, allocate=persistent_empty)

    def _load_nrv_experts(self, prefixes, *, fmt, group_size, hidden_size, intermediate_size,
                          intermediate_range=None):
        from b12x.moe import fused_moe as moe

        count = len(prefixes)
        weights_per_u16 = 16 if fmt == "nrv1" else 8
        alignment = max(group_size, weights_per_u16)
        first, last = _aligned_range(intermediate_range, intermediate_size, alignment)
        local = last - first
        if hidden_size % alignment:
            raise ValueError(f"{fmt.upper()} experts require hidden width aligned to {alignment}")
        w13_seeds = torch.empty((count, local, hidden_size // weights_per_u16),
                                dtype=torch.uint16, device=self.device)
        w13_scales = torch.empty((count, local, hidden_size // group_size),
                                 dtype=torch.float8_e4m3fn, device=self.device)
        w2_seeds = torch.empty((count, hidden_size, local // weights_per_u16),
                               dtype=torch.uint16, device=self.device)
        w2_scales = torch.empty((count, hidden_size, local // group_size),
                                dtype=torch.float8_e4m3fn, device=self.device)
        use_a4_hybrid = fmt == "nrv2" and group_size == 128
        w13_pg_vals, w2_pg_vals, a1_in_vals, a2_in_vals = [], [], [], []
        for index, prefix in enumerate(prefixes):
            for projection, seed_dst, scale_dst, rows, cols, is_down in (
                ("up_proj", w13_seeds[index], w13_scales[index], intermediate_size, hidden_size, False),
                ("down_proj", w2_seeds[index], w2_scales[index], hidden_size, intermediate_size, True),
            ):
                w_src = self._sources[f"{prefix}.{projection}.weight"]
                s_src = self._sources[f"{prefix}.{projection}.weight_scale"]
                if w_src.dtype != torch.uint16 or w_src.shape != (rows, cols // weights_per_u16):
                    raise ValueError(f"{prefix}.{projection}: invalid {fmt.upper()} seed geometry")
                if s_src.dtype != torch.float8_e4m3fn or s_src.shape != (rows, cols // group_size):
                    raise ValueError(f"{prefix}.{projection}: invalid {fmt.upper()} scale geometry")
                self._copy(
                    seed_dst,
                    w_src[:, first // weights_per_u16 : last // weights_per_u16] if is_down else w_src[first:last],
                    numeric=False,
                )
                self._copy(
                    scale_dst,
                    s_src[:, first // group_size : last // group_size] if is_down else s_src[first:last],
                    numeric=False,
                )
                if use_a4_hybrid:
                    for suffix, bucket in (
                        ("prefill_global", w2_pg_vals if is_down else w13_pg_vals),
                        ("input_scale", a2_in_vals if is_down else a1_in_vals),
                    ):
                        name = f"{prefix}.{projection}.{suffix}"
                        val = self._sources[name]
                        if (val.device.type != "cpu" or val.dtype != torch.float32 or val.numel() != 1
                                or not bool((torch.isfinite(val) & (val > 0)).all())):
                            raise ValueError(f"{name}: expected a finite positive FP32 scalar")
                        bucket.append(float(val.item()))
        self._session.flush()
        if fmt == "nrv1":
            plan = moe.plan_weights(
                source=moe.PackedSource(format="nrv1", nrv2_group_size=128, nrv1_codebook="dual32"),
                activation=moe.ActivationSpec(mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16),
                geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local),
            )
            weights = moe.NRV1Weights(
                w13_seeds=w13_seeds, w13_scales=w13_scales,
                w2_seeds=w2_seeds, w2_scales=w2_scales,
            )
        elif use_a4_hybrid:
            cpu_vecs = (
                torch.tensor(w13_pg_vals, dtype=torch.float32),
                torch.tensor(w2_pg_vals, dtype=torch.float32),
                torch.tensor(a1_in_vals, dtype=torch.float32).reciprocal(),
                torch.tensor(a2_in_vals, dtype=torch.float32).reciprocal(),
            )
            for vec in cpu_vecs:
                if not bool((torch.isfinite(vec) & (vec > 0)).all()):
                    raise ValueError(f"{prefixes[0]}: nonfinite NRV2 prefill calibration scale")
            w13_pg, w2_pg, a1_gscale, a2_gscale = (
                persistent_copy(vec.to(self.device)) for vec in cpu_vecs
            )
            for vec in (w13_pg, w2_pg, a1_gscale, a2_gscale):
                record_numeric_tensor(vec)
            plan = moe.plan_weights(
                source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
                activation=moe.ActivationSpec(
                    mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16, a16_max_tokens=64,
                ),
                geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local),
            )
            weights = moe.NRV2Weights(
                w13_seeds=w13_seeds, w13_scales=w13_scales,
                w2_seeds=w2_seeds, w2_scales=w2_scales,
                w13_prefill_global=w13_pg, w2_prefill_global=w2_pg,
                a1_gscale=a1_gscale, a2_gscale=a2_gscale,
            )
        else:
            plan = moe.plan_weights(
                source=moe.PackedSource(format="nrv2", nrv2_group_size=group_size),
                activation=moe.ActivationSpec(mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16),
                geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=local),
            )
            weights = moe.NRV2Weights(
                w13_seeds=w13_seeds, w13_scales=w13_scales,
                w2_seeds=w2_seeds, w2_scales=w2_scales,
            )
        return prepare_experts_weights(plan=plan, weights=weights, allocate=persistent_empty)

    def _optional_input_scale_reciprocal(self, prefix):
        name = f"{prefix}.input_scale"
        if name not in self._sources:
            return None
        val = self._sources[name]
        if (val.device.type != "cpu" or val.dtype != torch.float32 or val.numel() != 1
                or not bool((torch.isfinite(val) & (val > 0)).all())):
            raise ValueError(f"{name}: expected a finite positive FP32 scalar")
        reciprocal = val.reshape(1).reciprocal()
        if not bool((torch.isfinite(reciprocal) & (reciprocal > 0)).all()):
            raise ValueError(f"{name}: reciprocal must remain finite and positive")
        tensor = persistent_copy(reciprocal.to(self.device))
        record_numeric_tensor(tensor)
        return tensor

    def _load_mock_nrv2_linear(self, prefix, *, rows, cols):
        from b12x.gemm.blockscaled import pack_weight

        if self.linear_format(prefix) != "iq2_xxs":
            raise ValueError(f"{prefix}: mock NRV2 substitution requires an IQ2_XXS checkpoint projection")
        source = self._sources[f"{prefix}.weight"]
        if source.dtype != torch.uint8 or source.shape != (rows, cols // 256, 66):
            raise ValueError(f"{prefix}: unexpected IQ2_XXS projection shape {tuple(source.shape)}")
        seeds, scales = _mock_nrv2_tensors(f"nrv2-mock:{prefix}", (rows, cols), device=self.device)
        return pack_weight(seeds, scales, recipe="nrv2", allocate=persistent_empty)

    def _load_mock_nrv2_experts(self, prefixes, *, hidden_size, intermediate_size, mixer):
        from b12x.moe import fused_moe as moe
        from ignition.preparation.quantization import expert_format

        count = len(prefixes)
        for prefix in prefixes:
            for proj, rows, cols in (("up_proj", intermediate_size, hidden_size),
                                     ("down_proj", hidden_size, intermediate_size)):
                fmt, _ = expert_format(self.quantization, f"{prefix}.{proj}")
                if fmt != "iq2_xxs":
                    raise ValueError(f"{prefix}.{proj}: mock NRV2 substitution requires IQ2_XXS experts")
                source = self._sources[f"{prefix}.{proj}.weight"]
                if source.dtype != torch.uint8 or source.shape != (rows, cols // 256, 66):
                    raise ValueError(f"{prefix}.{proj}: unexpected IQ2_XXS expert shape {tuple(source.shape)}")
        w13_seeds, w13_scales = _mock_nrv2_tensors(
            f"nrv2-mock:{mixer}.experts.up_proj", (count, intermediate_size, hidden_size), device=self.device)
        w2_seeds, w2_scales = _mock_nrv2_tensors(
            f"nrv2-mock:{mixer}.experts.down_proj", (count, hidden_size, intermediate_size), device=self.device)
        mode = "a16" if self.nrv2_mock_mode == "a16" else "a4"
        a16_max_tokens = 64 if self.nrv2_mock_mode == "hybrid" else 0
        plan = moe.plan_weights(
            source=moe.PackedSource(format="nrv2", nrv2_group_size=128),
            activation=moe.ActivationSpec(
                mode=mode, nonlinearity="relu2", io_dtype=torch.bfloat16, a16_max_tokens=a16_max_tokens),
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=intermediate_size),
        )
        return prepare_experts_weights(
            plan=plan,
            weights=moe.NRV2Weights(w13_seeds=w13_seeds, w13_scales=w13_scales,
                                    w2_seeds=w2_seeds, w2_scales=w2_scales),
            allocate=persistent_empty,
        )

    def load_layer(self, index):
        c, shard = self.config.text, self.shard
        prefix = f"{PREFIX}.layers.{index}"
        mixer = prefix + ".mixer"
        kind = self.config.layers[index]
        if kind == "mamba":
            heads, channels = c["mamba_num_heads"], self.config.convolution_width
            width = self.config.mamba_width
            group_width = c["n_groups"] * c["ssm_state_size"]
            head_range = shard.partition(heads)
            width_range = shard.partition(width)
            if (self._sources[mixer + ".A_log"].shape != (heads,)
                    or self._sources[mixer + ".D"].shape != (heads,)
                    or self._sources[mixer + ".dt_bias"].shape != (heads,)
                    or self._sources[mixer + ".conv1d.weight"].shape != (channels, 1, c["conv_kernel"])
                    or self._sources[mixer + ".conv1d.bias"].shape != (channels,)
                    or self._sources[mixer + ".norm.weight"].shape != (width,)):
                raise ValueError(f"{mixer}: Mamba parameter geometry differs from configuration")
            split_in_proj = (mixer + ".in_proj.weight") not in self._sources
            if split_in_proj:
                xbc_dt_prefixes = tuple(f"{mixer}.{name}" for name in ("x_proj", "B_proj", "C_proj", "dt_proj"))
                if (mixer + ".z_proj.weight") not in self._sources or any(
                    f"{p}.weight" not in self._sources for p in xbc_dt_prefixes
                ):
                    raise ValueError(f"{mixer}: split Mamba input requires z_proj, x_proj, B_proj, C_proj, and dt_proj")
            head_slice = slice(*head_range)
            width_slice = slice(*width_range)
            self._require_open()
            a = self._queue_tensor(mixer + ".A_log", dtype=torch.float32, extent=head_slice, temporary=True)
            layer_norm = self._queue_tensor(prefix + ".norm.weight")
            d = self._queue_tensor(mixer + ".D", extent=head_slice)
            bias = self._queue_tensor(mixer + ".dt_bias", extent=head_slice)
            norm = self._queue_tensor(mixer + ".norm.weight", extent=width_slice)
            if shard.world_size == 1:
                conv_weight = self._queue_tensor(mixer + ".conv1d.weight")
                conv_bias = self._queue_tensor(mixer + ".conv1d.bias")
                self._session.flush()
                convolution = conv_weight.squeeze(1)
            else:
                conv_ranges = shard.fused_partitions((width, group_width, group_width))
                conv_slices = tuple(slice(*part) for part in conv_ranges)
                conv_parts = tuple(
                    self._queue_tensor(mixer + ".conv1d.weight", extent=part, temporary=True)
                    for part in conv_slices
                )
                bias_parts = tuple(
                    self._queue_tensor(mixer + ".conv1d.bias", extent=part, temporary=True)
                    for part in conv_slices
                )
                self._session.flush()
                convolution = persistent_cat(conv_parts, dim=0).squeeze(1)
                conv_bias = persistent_cat(bias_parts, dim=0)
                del conv_parts, bias_parts
            a_exp = persistent_copy(-a.exp())
            del a
            if shard.world_size == 1:
                if split_in_proj:
                    inp = dict(
                        gate=self.load_linear(mixer + ".z_proj"),
                        xbc_dt=self.load_linear_group(xbc_dt_prefixes),
                    )
                else:
                    inp = self.load_linear(mixer + ".in_proj")
            else:
                if split_in_proj:
                    group_range = shard.partition(group_width)
                    inp = dict(
                        gate=self.load_linear(mixer + ".z_proj", rows=width_range),
                        xbc_dt=self.load_linear_group(
                            xbc_dt_prefixes,
                            row_ranges=(width_range, group_range, group_range, head_range),
                        ),
                    )
                else:
                    in_ranges = shard.fused_partitions((width, width, group_width, group_width, heads))
                    inp = self.load_linear_group((mixer + ".in_proj",) * 5, row_ranges=in_ranges)
            return dict(
                norm=layer_norm, input=inp, output=self.load_linear(mixer + ".out_proj", columns=width_range),
                A=a_exp, D=d, dt_bias=bias,
                convolution=convolution, convolution_bias=conv_bias, output_norm=norm,
            )
        if kind == "attention":
            result = dict(norm=self.load_tensor(prefix + ".norm.weight"))
            dim = c["head_dim"]
            q_range = shard.partition(c["num_attention_heads"] * dim, alignment=dim)
            kv_heads = shard.replicated_partition(c["num_key_value_heads"])
            kv_range = (kv_heads[0] * dim, kv_heads[1] * dim)
            result.update(
                qkv=self.load_mixed_linear_group(
                    tuple(mixer + "." + name for name in ("q_proj", "k_proj", "v_proj")),
                    row_ranges=(q_range, kv_range, kv_range),
                ),
                output=self.load_linear(mixer + ".o_proj", columns=q_range),
            )
            return result
        else:
            block = self.config.block_config(index)
            count = block["n_routed_experts"]
            inter = block["moe_intermediate_size"]
            latent = c["moe_latent_size"]
            if (self._sources[mixer + ".gate.weight"].shape != (count, self.config.hidden)
                    or self._sources[mixer + ".gate.e_score_correction_bias"].shape != (count,)):
                raise ValueError(f"{mixer}: router geometry differs from block configuration")
            layer_norm, router, correction = self.load_tensors((
                prefix + ".norm.weight",
                mixer + ".gate.weight",
                mixer + ".gate.e_score_correction_bias",
            ))
            result = dict(norm=layer_norm)
            shared_range = shard.partition(c["moe_shared_expert_intermediate_size"], alignment=16)
            prefixes = tuple(f"{mixer}.experts.{i}" for i in range(count))
            shared_up_scale = shared_down_scale = None
            if self.nrv2_mock_mode is not None:
                if shard.world_size != 1:
                    raise ValueError("NRV2 mock mode supports single-GPU preparation only")
                shared_width = c["moe_shared_expert_intermediate_size"]
                shared_up = self._load_mock_nrv2_linear(
                    mixer + ".shared_experts.up_proj", rows=shared_width, cols=self.config.hidden)
                shared_down = self._load_mock_nrv2_linear(
                    mixer + ".shared_experts.down_proj", rows=self.config.hidden, cols=shared_width)
                if self.nrv2_mock_mode != "a16":
                    shared_up_scale = persistent_copy(torch.ones(1, dtype=torch.float32, device=self.device))
                    shared_down_scale = persistent_copy(torch.ones(1, dtype=torch.float32, device=self.device))
                    record_numeric_tensor(shared_up_scale)
                    record_numeric_tensor(shared_down_scale)
                experts = self._load_mock_nrv2_experts(
                    prefixes, hidden_size=latent, intermediate_size=inter, mixer=mixer)
            else:
                nrv_spec = self._resolve_nrv_expert_spec(mixer, prefixes)
                if nrv_spec is not None:
                    if self.expert_scale_compression is not None:
                        raise ValueError(
                            f"{mixer}: expert scale compression requires NVFP4 A4 routed experts, got {nrv_spec[0].upper()}"
                        )
                    nrv_fmt, nrv_group = nrv_spec
                    if nrv_fmt.startswith("prq"):
                        experts = self._load_prq_experts(
                            prefixes, fmt=nrv_fmt, group_size=nrv_group,
                            hidden_size=latent, intermediate_size=inter,
                            intermediate_range=shard.partition(inter, alignment=max(nrv_group, 64)),
                        )
                    else:
                        experts = self._load_nrv_experts(
                            prefixes, fmt=nrv_fmt, group_size=nrv_group,
                            hidden_size=latent, intermediate_size=inter,
                            intermediate_range=shard.partition(inter, alignment=max(nrv_group, 16)),
                        )
                else:
                    fmt, mode = expert_format(self.quantization, f"{prefixes[0]}.up_proj")
                    if fmt in ("iq2_xxs", "q8_0"):
                        if self.expert_scale_compression is not None:
                            raise ValueError(
                                f"{mixer}: expert scale compression requires NVFP4 A4 routed experts, got {fmt.upper()}"
                            )
                        experts = self.load_block_quant_experts(
                            prefixes, hidden_size=latent, intermediate_size=inter,
                            intermediate_range=shard.partition(inter, alignment=256 if fmt == "iq2_xxs" else 32),
                        )
                    else:
                        if self.expert_scale_compression is not None and (fmt != "nvfp4" or mode != "a4"):
                            raise ValueError(
                                f"{mixer}: expert scale compression requires NVFP4 A4 routed experts, "
                                f"got {fmt.upper()} {mode.upper()}"
                            )
                        extent = shard.partition(inter, alignment=16 if fmt == "nvfp4" else 32)
                        scale_scratch = None
                        if self.expert_scale_compression is not None:
                            padded_local = (extent[1] - extent[0] + 127) // 128 * 128
                            key = count, latent, padded_local
                            if key not in self.expert_scale_scratch:
                                w1_cols = ((latent // 16) + 3) // 4 * 4
                                w2_rows = (latent + 127) // 128 * 128
                                w2_cols = ((padded_local // 16) + 3) // 4 * 4
                                with retained_storage_context():
                                    self.expert_scale_scratch[key] = tuple(
                                        torch.empty(shape, dtype=torch.float8_e4m3fn, device=self.device)
                                        for shape in ((count, padded_local, w1_cols), (count, w2_rows, w2_cols))
                                    )
                            scale_scratch = self.expert_scale_scratch[key]
                        scales = _ungated_nvfp4_expert_scales(self._sources, prefixes) if fmt == "nvfp4" and mode == "a4" else None
                        experts = self.load_fp4_experts(
                            prefixes, hidden_size=latent, intermediate_size=inter,
                            intermediate_range=extent,
                            format=fmt, activation_mode=mode,
                            scale_compression=self.expert_scale_compression,
                            scale_scratch=scale_scratch,
                            projection_names=("up_proj", "down_proj"),
                            activation="relu2", scale_vectors=scales,
                        )
                shared_up_prefix = mixer + ".shared_experts.up_proj"
                shared_down_prefix = mixer + ".shared_experts.down_proj"
                shared_up = self.load_linear(shared_up_prefix, rows=shared_range)
                shared_down = self.load_linear(shared_down_prefix, columns=shared_range)
                if (getattr(shared_up, "codec", None) == "nrv2" and getattr(shared_up, "group_size", None) == 128
                        and getattr(shared_down, "codec", None) == "nrv2" and getattr(shared_down, "group_size", None) == 128):
                    shared_up_scale = self._optional_input_scale_reciprocal(shared_up_prefix)
                    shared_down_scale = self._optional_input_scale_reciprocal(shared_down_prefix)
            result.update(router=router, correction=correction,
                latent_down=self.load_linear(mixer + ".fc1_latent_proj"),
                latent_up=self.load_linear(mixer + ".fc2_latent_proj"),
                shared_up=shared_up, shared_down=shared_down, experts=experts)
            if shared_up_scale is not None and shared_down_scale is not None:
                result["shared_up_activation_scale"] = shared_up_scale
                result["shared_down_activation_scale"] = shared_down_scale
        return result
