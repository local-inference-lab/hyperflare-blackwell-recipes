# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MoonViT image execution with learned positions, axial RoPE, and spatial merging."""

from dataclasses import dataclass
from math import prod
from types import SimpleNamespace

import torch
from torch import nn
from transformers.models.kimi_k25.modeling_kimi_k25 import Kimi_K25VisionEncoderLayer

from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from hyperflare_recipes.components.rotary import apply_cached_rotary, prepare_cached_rotary
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from hyperflare_recipes.components.weights import DirectWeightLoader, quantize_bf16_linear_as_mxfp8
from .examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container

from .projections import prepare_projection

PATCH_CAPACITIES = (256, 1024, 4096, 16384, 65536)
FEATURES = 16384
HIDDEN = 7168


@weight_container(('tensors',))
@dataclass(frozen=True)
class VisionWeights:
    tensors: dict[str, object]
    tp_size: int = 1
    local_heads: int = 12

    @classmethod
    def load(cls, manifest, device, *, shard=None, tp_enabled=False, online_mxfp8=False, progress=None):
        tp_enabled = bool(tp_enabled and shard is not None and shard.world_size in (8, 16))
        tp_size = shard.world_size if tp_enabled else 1
        local_heads = 16 // tp_size if tp_enabled else 12
        h0 = shard.rank * local_heads if tp_enabled else 0
        h1 = h0 + local_heads
        mlp_range = shard.partition(4096, alignment=32) if tp_enabled else (0, 4096)

        def finalize_linear(weight):
            if online_mxfp8:
                return quantize_bf16_linear_as_mxfp8(weight, retain_scale_rows=False)
            return persistent_copy(weight)

        tensors = {}
        with DirectWeightLoader(manifest, device, prefixes=('vision_tower.', 'mm_projector.'), progress=progress) as loader:
            names = sorted(loader._selected_names())
            if not tp_enabled and not online_mxfp8:
                tensors = dict(zip(names, loader.load_tensors(names), strict=True))
                return cls(tensors, tp_size=1, local_heads=12)

            persistent_names = []
            linear_groups: dict[str, list[tuple[str, str, object | None]]] = {}
            for name in names:
                if name.endswith('.wqkv.weight'):
                    if tp_enabled and h0 >= 12:
                        tensors[name] = finalize_linear(
                            torch.zeros((3 * local_heads * 128, 1024), dtype=torch.bfloat16, device=device)
                        )
                        continue
                    kind, extent = ('wqkv_tp' if tp_enabled else 'direct'), None
                elif name.endswith('.wo.weight'):
                    if tp_enabled and h0 >= 12:
                        tensors[name] = finalize_linear(
                            torch.zeros((1024, local_heads * 128), dtype=torch.bfloat16, device=device)
                        )
                        continue
                    kind = 'direct'
                    extent = (slice(None), slice(h0 * 128, h1 * 128)) if tp_enabled else None
                elif name.endswith('.mlp.fc0.weight') or name == 'mm_projector.proj.0.weight':
                    kind, extent = 'direct', (slice(*mlp_range), slice(None))
                elif name.endswith('.mlp.fc1.weight') or name == 'mm_projector.proj.2.weight':
                    kind, extent = 'direct', (slice(None), slice(*mlp_range))
                else:
                    persistent_names.append(name)
                    continue
                group_key = (
                    '.'.join(name.split('.')[:4])
                    if name.startswith('vision_tower.encoder.blocks.')
                    else name.split('.')[0]
                )
                linear_groups.setdefault(group_key, []).append((name, kind, extent))

            if persistent_names:
                tensors.update(zip(persistent_names, loader.load_tensors(persistent_names), strict=True))
            for group in linear_groups.values():
                loaded = loader.load_tensors(
                    tuple(name for name, _, _ in group),
                    extents=tuple(extent for _, _, extent in group),
                    temporary=True,
                )
                for (name, kind, _), w in zip(group, loaded, strict=True):
                    if kind == 'wqkv_tp':
                        w = w.view(3, 12, 128, 1024)[:, h0:h1, :, :].reshape(
                            3 * local_heads * 128, 1024
                        ).contiguous()
                    else:
                        w = w.contiguous()
                    tensors[name] = finalize_linear(w)
                del loaded
        return cls(tensors, tp_size=tp_size, local_heads=local_heads)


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
    def allocate(cls, device, *, max_patches=PATCH_CAPACITIES[-1]):
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)
        n = max_patches
        return cls(zeros((n, 588), torch.float32), zeros((n, 2), torch.int64),
            zeros((n, 4), torch.int64), zeros((n, 4), torch.float32), zeros((n // 4, 4)),
            zeros(2), zeros(1), zeros(1), zeros(1) - 1, zeros(1, torch.int64), zeros(1))

    def buffers(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class VisionScratch:
    patches: torch.Tensor
    hidden: torch.Tensor
    qkv: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    attended: torch.Tensor
    projected: torch.Tensor
    mlp_up: torch.Tensor
    mlp_down: torch.Tensor
    merged: torch.Tensor
    activated: torch.Tensor
    output: torch.Tensor
    normalized: torch.Tensor
    post_normalized: torch.Tensor

    @classmethod
    def allocate(cls, patches, device, *, examples=None, tp_size=1, local_heads=12):
        examples = {} if examples is None else examples
        mlp_width = 4096 // tp_size
        attn_width = local_heads * 128
        shapes = dict(zip(cls.__dataclass_fields__, (
            (patches, 588), (patches, 1024), (patches, 3 * attn_width),
            *((patches, local_heads, 128),) * 3, (patches, attn_width), (patches, 1024),
            (patches, mlp_width), (patches, 1024), (patches // 4, 4096),
            (patches // 4, mlp_width), (patches // 4, HIDDEN), (patches, 1024),
            (patches // 4, HIDDEN)), strict=True))
        # Each prepared kernel has disjoint operands; serving forwards allocate their own tensors.
        roles = dict.fromkeys(("patches", "qkv", "projected", "mlp_up",
                               "activated", "normalized", "post_normalized"), "projection_output")
        roles.update(dict.fromkeys(("hidden", "attended", "mlp_down", "merged", "output"), "projection_input"))
        tensors = {name: declaration_tensor(examples, f"vision.{roles[name]}", shapes[name],
                                            torch.bfloat16, device)
                   for name in sorted(roles, key=lambda name: prod(shapes[name]), reverse=True)}
        # Attention reads disjoint Q/K/V heads within each packed projection row.
        tensors.update(zip(("query", "key", "value"),
                           tensors["qkv"].view(patches, 3, local_heads, 128).unbind(1), strict=True))
        return cls(*(tensors[name] for name in cls.__dataclass_fields__))

    def rows(self, patches):
        return type(self)(*(getattr(self, name)[:patches // 4 if name in ('merged', 'activated', 'output', 'post_normalized') else patches]
                           for name in self.__dataclass_fields__))


class _Projection(nn.Module):
    def __init__(self, weight, source, output, *, session, workspace, name,
                 reduce_output=None, runtime=None, coordinator=None):
        super().__init__()
        self.operation = prepare_projection(
            source, weight, output, session=session, name=name, workspace=workspace
        ).functional(session=session)
        self.reduce = (
            None
            if runtime is None
            else PreparedChunkedAllReduce(
                output, reduce_output, runtime=runtime, coordinator=coordinator,
                session=session, name=name + '.reduce',
            ).functional(session=session)
        )

    def forward(self, source):
        result = self.operation(source)
        return result if self.reduce is None else self.reduce(result)


class _InplaceGELU(nn.Module):
    def forward(self, source):
        return torch.ops.aten.gelu.out(source, approximate="tanh", out=source)


class _RMSNorm(nn.Module):
    def __init__(self, weight, source, output, eps=None, *, session, name):
        super().__init__()
        self.operation = PreparedTorchRMSNorm(source, weight, output, eps=eps, session=session, name=name).functional(session=session)

    def forward(self, source):
        return self.operation(source)


def interpolate_positions(weight, indices, factors, output):
    for start in range(0, indices.shape[0], 4096):
        end = start + 4096
        output[start:end].copy_((weight[indices[start:end]].float()
            * factors[start:end, :, None]).sum(1).to(output.dtype))


@torch.library.custom_op("flare::vision_rotary_qkv", mutates_args=("qkv",))
def _apply_rotary_qkv(qkv: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor) -> None:
    query, key, _ = qkv.unbind(1)
    apply_cached_rotary(query, key, cache, positions, query, key, True)


@_apply_rotary_qkv.register_fake
def _fake_rotary_qkv(qkv, cache, positions):
    pass


class _Attention(nn.Module):
    def __init__(self, weights, scratch, cu, positions, *, local_heads, session, workspace, name,
                 runtime=None, coordinator=None):
        super().__init__()
        s = scratch
        self.local_heads = local_heads
        self.positions = positions
        self.qkv = _Projection(weights['wqkv.weight'], s.hidden, s.qkv,
                               session=session, workspace=workspace, name=name + '.qkv')
        self.output = _Projection(weights['wo.weight'], s.attended, s.projected,
                                  session=session, workspace=workspace, name=name + '.output',
                                  reduce_output=s.hidden, runtime=runtime, coordinator=coordinator)
        self.attend = PreparedVarlenAttention(s.query, s.key, s.value, cu, s.attended.view_as(s.query),
            session=session, workspace=workspace, name=name + '.attention').functional(session=session)

    def forward(self, source, *, cu_seqlens, position_embeddings):
        qkv = self.qkv(source).view(-1, 3, self.local_heads, 128)
        _apply_rotary_qkv(qkv, position_embeddings, self.positions)
        query, key, value = qkv.unbind(1)
        attended = self.attend(query, key, value, cu_seqlens)
        return self.output(attended.view(-1, self.local_heads * 128))


class PreparedVision:
    def __init__(self, weights, scratch, inputs, *, session, workspace, name,
                 runtime=None, coordinator=None):
        self.inputs = inputs
        s, tensors = scratch, weights.tensors
        tp_runtime = runtime if weights.tp_size > 1 else None
        local_heads = weights.local_heads
        n, device = s.patches.shape[0], s.patches.device
        self.capacity = n
        cu = torch.zeros((2,), dtype=torch.int32, device=device)
        frequencies = 1. / (10000 ** (torch.arange(0, 128, 4, dtype=torch.float32, device=device) / 128))
        angles = torch.arange(512, dtype=torch.float32, device=device)[:, None] * frequencies
        self.rotary = persistent_copy(torch.view_as_real(torch.polar(torch.ones_like(angles), angles)))
        rotary_positions = persistent_copy(torch.arange(n, dtype=torch.int32, device=device))
        prepare_cached_rotary(session)
        self.position_weight = tensors['vision_tower.patch_embed.pos_emb.weight'].reshape(-1, 1024)
        self.patch = UnquantizedProjection(s.patches, tensors['vision_tower.patch_embed.proj.weight'].flatten(1),
            s.hidden, session=session, name=name + '.patch').functional(session=session)
        self.blocks = []
        config = SimpleNamespace(hidden_size=1024, num_attention_heads=local_heads,
                                 intermediate_size=4096 // weights.tp_size, hidden_act='gelu_pytorch_tanh')
        for layer in range(27):
            prefix = f'vision_tower.encoder.blocks.{layer}.'
            w = {key.removeprefix(prefix): value for key, value in tensors.items() if key.startswith(prefix)}
            with torch.device('meta'):
                block = Kimi_K25VisionEncoderLayer(config)
            block.norm1 = _RMSNorm(w['norm0.weight'], s.hidden, s.normalized,
                                  session=session, name=f'{name}.{layer}.norm1')
            block.norm2 = _RMSNorm(w['norm1.weight'], s.hidden, s.normalized,
                                  session=session, name=f'{name}.{layer}.norm2')
            block.attn = _Attention(w, s, cu, rotary_positions, local_heads=local_heads,
                session=session, workspace=workspace, name=f'{name}.{layer}',
                runtime=tp_runtime, coordinator=coordinator)
            block.mlp.fc1 = _Projection(w['mlp.fc0.weight'], s.hidden, s.mlp_up,
                                        session=session, workspace=workspace, name=f'{name}.{layer}.up')
            # The activation is the only consumer of the up projection's output.
            block.mlp.act = _InplaceGELU()
            block.mlp.fc2 = _Projection(w['mlp.fc1.weight'], s.mlp_up, s.mlp_down,
                                        session=session, workspace=workspace, name=f'{name}.{layer}.down',
                                        reduce_output=s.projected, runtime=tp_runtime, coordinator=coordinator)
            block.eval()
            self.blocks.append(block)
        self.norm = _RMSNorm(tensors['vision_tower.encoder.final_layernorm.weight'], s.hidden, s.normalized,
                             session=session, name=name + '.norm')
        self.up = _Projection(tensors['mm_projector.proj.0.weight'], s.merged, s.activated,
                             session=session, workspace=workspace, name=name + '.merge_up')
        self.down = _Projection(tensors['mm_projector.proj.2.weight'], s.activated, s.output,
                               session=session, workspace=workspace, name=name + '.merge_down',
                               reduce_output=s.post_normalized, runtime=tp_runtime, coordinator=coordinator)
        self.post_norm = _RMSNorm(tensors['mm_projector.post_norm.weight'], s.output, s.post_normalized, 1e-5,
                                  session=session, name=name + '.post_norm')

    def rotary_embeddings(self, positions):
        rotary = self.rotary[positions.flip((1,))].transpose(1, 2).flatten(1, 2)
        return torch.cat((rotary[..., 0], rotary[..., 1]), dim=-1)

    def __call__(self, patches, positions, interpolation_indices, interpolation_weights, merge_indices, cu):
        position_embedding = torch.empty((self.capacity, 1024), dtype=patches.dtype, device=patches.device)
        interpolate_positions(self.position_weight, interpolation_indices, interpolation_weights, position_embedding)
        hidden = self.patch(patches) + position_embedding
        embeddings = self.rotary_embeddings(positions)
        for block in self.blocks:
            hidden = block(hidden, cu, position_embeddings=embeddings)
        hidden = self.norm(hidden)
        merged = hidden[merge_indices].flatten(1)
        return self.post_norm(self.down(torch.nn.functional.gelu(self.up(merged))))
