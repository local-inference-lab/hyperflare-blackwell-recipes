# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured MiniCPM-o 5.5 27-layer SigLIP/NaViT vision encoder, 2x2 window merger, and 2x2 downsample MLP."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    VISION_HEAD_DIM,
    VISION_HEADS,
    VISION_HIDDEN_SIZE,
    VISION_INSERT_LAYER_ID,
    VISION_INTERMEDIATE_SIZE,
    VISION_LAYER_NORM_EPS,
    VISION_LAYERS,
    VISION_MAX_VIEWS,
    VISION_MERGE_KERNEL_SIZE,
    VISION_MERGED_HIDDEN_SIZE,
    VISION_MERGER_TIMES,
    VISION_NUM_POSITIONS,
    VISION_PATCHES_PER_FEATURE,
    VISION_PATCH_FEATURES,
    VISION_WINDOW_INTERMEDIATE_SIZE,
    matches_supported_vision_contract,
    supports_vision_config,
)

__all__ = [
    "PreparedVision",
    "VisionMetadata",
    "VisionScratch",
    "VisionWeights",
    "matches_supported_vision_contract",
    "supports_vision_config",
]


@dataclass(frozen=True)
class VisionMetadata:
    """Device-resident patch position indices, per-patch view IDs, and live patch count."""

    pos_ids: torch.Tensor
    view_ids: torch.Tensor
    num_patches: torch.Tensor

    @classmethod
    def allocate(cls, patches: int, device: torch.device) -> VisionMetadata:
        if patches <= 0 or patches % VISION_PATCHES_PER_FEATURE != 0:
            raise ValueError(
                f"MiniCPM-o vision patch capacity must be positive and divisible by {VISION_PATCHES_PER_FEATURE}"
            )
        return cls(
            pos_ids=torch.zeros((patches,), dtype=torch.int64, device=device),
            view_ids=torch.full((patches,), -1, dtype=torch.int64, device=device),
            num_patches=torch.zeros((1,), dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class VisionScratch:
    """Fixed-capacity QKV, varlen-attention, and output buffers for one captured vision graph."""

    cu_full: torch.Tensor
    cu_down: torch.Tensor
    query_full: torch.Tensor
    key_full: torch.Tensor
    value_full: torch.Tensor
    attn_full: torch.Tensor
    query_down: torch.Tensor
    key_down: torch.Tensor
    value_down: torch.Tensor
    attn_down: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(
        cls,
        patches: int,
        device: torch.device,
        *,
        out_hidden_size: int = 2048,
        max_views: int = VISION_MAX_VIEWS,
    ) -> VisionScratch:
        if patches <= 0 or patches % VISION_PATCHES_PER_FEATURE != 0:
            raise ValueError(
                f"MiniCPM-o vision patch capacity must be positive and divisible by {VISION_PATCHES_PER_FEATURE}"
            )
        if max_views <= 0 or out_hidden_size <= 0:
            raise ValueError("MiniCPM-o vision scratch requires positive max_views and out_hidden_size")
        down = patches // 4
        features = patches // VISION_PATCHES_PER_FEATURE
        return cls(
            cu_full=torch.zeros((max_views + 1,), dtype=torch.int32, device=device),
            cu_down=torch.zeros((max_views + 1,), dtype=torch.int32, device=device),
            query_full=torch.zeros((patches, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=device),
            key_full=torch.zeros((patches, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=device),
            value_full=torch.zeros((patches, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=device),
            attn_full=torch.zeros((patches, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=device),
            query_down=torch.zeros((down, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=device),
            key_down=torch.zeros((down, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=device),
            value_down=torch.zeros((down, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=device),
            attn_down=torch.zeros((down, VISION_HEADS, VISION_HEAD_DIM), dtype=torch.bfloat16, device=device),
            output=torch.zeros((features, out_hidden_size), dtype=torch.bfloat16, device=device),
        )

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, field) for field in self.__dataclass_fields__)


@weight_container(("vpm_parameters", "res_norm_w", "res_norm_b", "res_w1", "res_b1", "res_w2", "res_b2"))
@dataclass(frozen=True)
class VisionWeights:
    """BF16 ``vpm.*`` MiniCPMV4.7 vision encoder weights and ``resampler.mlp.0.*`` downsample MLP weights."""

    vpm_parameters: dict[str, torch.Tensor]
    res_norm_w: torch.Tensor
    res_norm_b: torch.Tensor
    res_w1: torch.Tensor
    res_b1: torch.Tensor
    res_w2: torch.Tensor
    res_b2: torch.Tensor

    @classmethod
    def load(cls, module: torch.nn.Module, text_hidden: int, loader) -> VisionWeights:
        named_params = list(module.named_parameters())
        vpm_keys = tuple(f"vpm.{path}" for path, _ in named_params)
        res_keys = (
            "resampler.mlp.0.pre_norm.weight",
            "resampler.mlp.0.pre_norm.bias",
            "resampler.mlp.0.linear_1.weight",
            "resampler.mlp.0.linear_1.bias",
            "resampler.mlp.0.linear_2.weight",
            "resampler.mlp.0.linear_2.bias",
        )
        loaded = loader.load_tensors((*vpm_keys, *res_keys))
        loaded_vpm = loaded[: len(vpm_keys)]
        res_norm_w, res_norm_b, res_w1, res_b1, res_w2, res_b2 = loaded[len(vpm_keys) :]

        vpm_parameters: dict[str, torch.Tensor] = {}
        for (path, expected), tensor in zip(named_params, loaded_vpm, strict=True):
            if tensor.dtype != torch.bfloat16:
                raise ValueError(
                    f"MiniCPM-o vision requires BF16 vpm weights; parameter {path} has dtype {tensor.dtype}"
                )
            if tensor.shape != expected.shape:
                raise ValueError(
                    f"MiniCPM-o vision parameter {path} shape {tuple(tensor.shape)} != {tuple(expected.shape)}"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"MiniCPM-o vision parameter {path} contains non-finite values")
            vpm_parameters[path] = tensor

        m = VISION_MERGED_HIDDEN_SIZE
        expected_res = (
            ("pre_norm.weight", res_norm_w, (m,)),
            ("pre_norm.bias", res_norm_b, (m,)),
            ("linear_1.weight", res_w1, (m, m)),
            ("linear_1.bias", res_b1, (m,)),
            ("linear_2.weight", res_w2, (text_hidden, m)),
            ("linear_2.bias", res_b2, (text_hidden,)),
        )
        for label, tensor, shape in expected_res:
            if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
                raise ValueError(
                    f"MiniCPM-o resampler.mlp.0.{label} must be BF16 {shape}, "
                    f"got {tensor.dtype} {tuple(tensor.shape)}"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"MiniCPM-o resampler.mlp.0.{label} contains non-finite values")

        return cls(
            vpm_parameters=vpm_parameters,
            res_norm_w=res_norm_w,
            res_norm_b=res_norm_b,
            res_w1=res_w1,
            res_b1=res_b1,
            res_w2=res_w2,
            res_b2=res_b2,
        )

    @classmethod
    def from_checkpoint(
        cls,
        loader,
        vision_config,
        text_hidden: int,
        *,
        insert_layer_id: int = VISION_INSERT_LAYER_ID,
        merge_kernel_size: tuple[int, int] = VISION_MERGE_KERNEL_SIZE,
        merger_times: int = VISION_MERGER_TIMES,
        downsample_mode: str = "16x",
        drop_vision_last_layer: bool = False,
        mrope_mode: str = "canvas",
    ) -> VisionWeights:
        if not matches_supported_vision_contract(
            vision_config,
            insert_layer_id=insert_layer_id,
            merge_kernel_size=merge_kernel_size,
            merger_times=merger_times,
            downsample_mode=downsample_mode,
            drop_vision_last_layer=drop_vision_last_layer,
            mrope_mode=mrope_mode,
        ):
            raise ValueError("MiniCPM-o vision configuration differs from the supported MiniCPMV4.7 vision contract")
        from transformers.models.minicpmv4_7.configuration_minicpmv4_7 import MiniCPMV4_7VisionConfig
        from transformers.models.minicpmv4_7.modeling_minicpmv4_7 import MiniCPMV4_7VisionModel

        v_cfg = (
            vision_config
            if isinstance(vision_config, MiniCPMV4_7VisionConfig)
            else MiniCPMV4_7VisionConfig.from_dict(vision_config)
        )
        v_cfg.insert_layer_id = int(insert_layer_id)
        if not matches_supported_vision_contract(v_cfg):
            raise ValueError("MiniCPM-o vision configuration differs from the supported MiniCPMV4.7 vision contract")
        with torch.device("meta"):
            module = MiniCPMV4_7VisionModel(v_cfg)
        return cls.load(module, text_hidden, loader)


class PreparedVision:
    """Captured fixed-capacity MiniCPMV4.7 vision encoder + 2x2 window merger + 2x2 downsample MLP.

    Helios ``SlicedCanvas`` packs every view's patches in hierarchical 4x4
    ``(r, c, wy, wx, dy, dx)`` order and tags each patch with ``(pos_id, view_id)``.
    Because ``MiniCPMV4_7VisionAttention`` uses learned 2D ``position_embedding(pos_id)``
    with no rotary embeddings, attention within each view is permutation-equivariant:
    every four consecutive patches form an exact 2x2 ``vit_merger`` window and every
    four consecutive ``vit_merger`` outputs form an exact 2x2 ``resampler`` block in
    row-major ``(r, c)`` order with zero dynamic index gathers on GPU.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        scratch: VisionScratch,
        metadata: VisionMetadata,
        weights: VisionWeights,
        *,
        session,
        name: str = "vision",
        attention_workspace=None,
    ) -> None:
        if not matches_supported_vision_contract(module.config):
            raise ValueError("MiniCPM-o vision module configuration differs from the supported MiniCPMV4.7 contract")
        capacity = int(scratch.query_full.shape[0])
        device = scratch.query_full.device
        if (
            capacity <= 0
            or capacity % VISION_PATCHES_PER_FEATURE != 0
            or metadata.pos_ids.shape != (capacity,)
            or metadata.view_ids.shape != (capacity,)
        ):
            raise ValueError("MiniCPM-o vision metadata and scratch capacities do not match")
        if int(metadata.num_patches.item()) != 0 or bool(scratch.cu_full.any().item()) or bool(scratch.cu_down.any().item()):
            raise ValueError("MiniCPM-o vision preparation requires inactive metadata and cu_seqlens")

        expected_params = {path for path, _ in module.named_parameters()}
        if set(weights.vpm_parameters) != expected_params:
            raise ValueError("MiniCPM-o vision weights do not match expected MiniCPMV4_7VisionModel parameter keys")

        self.capacity = capacity
        self.device = device
        self.scratch = scratch
        self.metadata = metadata
        self.weights = weights
        self.text_hidden = int(weights.res_w2.shape[0])
        if scratch.output.shape != (capacity // VISION_PATCHES_PER_FEATURE, self.text_hidden):
            raise ValueError("MiniCPM-o vision scratch output shape differs from resampler output width")

        p = weights.vpm_parameters
        self._patch_w = p["embeddings.patch_embedding.weight"]
        self._patch_b = p["embeddings.patch_embedding.bias"]
        self._pos_emb = p["embeddings.position_embedding.weight"]
        if tuple(self._patch_w.shape) != (VISION_HIDDEN_SIZE, 3, 14, 14) or tuple(self._pos_emb.shape) != (
            VISION_NUM_POSITIONS,
            VISION_HIDDEN_SIZE,
        ):
            raise ValueError("MiniCPM-o patch or position embedding shapes differ from contract")

        self._layers: list[tuple[torch.Tensor, ...]] = []
        for idx in range(VISION_LAYERS):
            pfx = f"encoder.layers.{idx}"
            self._layers.append(
                (
                    p[f"{pfx}.layer_norm1.weight"],
                    p[f"{pfx}.layer_norm1.bias"],
                    p[f"{pfx}.self_attn.q_proj.weight"],
                    p[f"{pfx}.self_attn.q_proj.bias"],
                    p[f"{pfx}.self_attn.k_proj.weight"],
                    p[f"{pfx}.self_attn.k_proj.bias"],
                    p[f"{pfx}.self_attn.v_proj.weight"],
                    p[f"{pfx}.self_attn.v_proj.bias"],
                    p[f"{pfx}.self_attn.out_proj.weight"],
                    p[f"{pfx}.self_attn.out_proj.bias"],
                    p[f"{pfx}.layer_norm2.weight"],
                    p[f"{pfx}.layer_norm2.bias"],
                    p[f"{pfx}.mlp.fc1.weight"],
                    p[f"{pfx}.mlp.fc1.bias"],
                    p[f"{pfx}.mlp.fc2.weight"],
                    p[f"{pfx}.mlp.fc2.bias"],
                )
            )

        self._vm = (
            p["vit_merger.layer_norm1.weight"],
            p["vit_merger.layer_norm1.bias"],
            p["vit_merger.self_attn.q_proj.weight"],
            p["vit_merger.self_attn.q_proj.bias"],
            p["vit_merger.self_attn.k_proj.weight"],
            p["vit_merger.self_attn.k_proj.bias"],
            p["vit_merger.self_attn.v_proj.weight"],
            p["vit_merger.self_attn.v_proj.bias"],
            p["vit_merger.self_attn.out_proj.weight"],
            p["vit_merger.self_attn.out_proj.bias"],
            p["vit_merger.pre_norm.weight"],
            p["vit_merger.pre_norm.bias"],
            p["vit_merger.linear_1.weight"],
            p["vit_merger.linear_1.bias"],
            p["vit_merger.linear_2.weight"],
            p["vit_merger.linear_2.bias"],
        )
        if tuple(self._vm[12].shape) != (VISION_WINDOW_INTERMEDIATE_SIZE, VISION_MERGED_HIDDEN_SIZE):
            raise ValueError("MiniCPM-o vit_merger.linear_1 weight shape differs from contract")

        self._post_ln_w = p["post_layernorm.weight"]
        self._post_ln_b = p["post_layernorm.bias"]

        self.attn_full = PreparedVarlenAttention(
            scratch.query_full,
            scratch.key_full,
            scratch.value_full,
            scratch.cu_full,
            scratch.attn_full,
            session=session,
            workspace=attention_workspace,
            name=f"{name}.attn_full",
        )
        self.attn_down = PreparedVarlenAttention(
            scratch.query_down,
            scratch.key_down,
            scratch.value_down,
            scratch.cu_down,
            scratch.attn_down,
            session=session,
            workspace=attention_workspace,
            name=f"{name}.attn_down",
        )

        max_views = scratch.cu_full.shape[0] - 1
        self._view_ids = persistent_copy(torch.arange(max_views, dtype=torch.int64, device=device))
        self._output_rows = persistent_copy(
            torch.arange(capacity // VISION_PATCHES_PER_FEATURE, dtype=torch.int32, device=device)
        )
        for tensor in (self._view_ids, self._output_rows):
            record_numeric_tensor(tensor)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.scratch.tensors()

    def _run_block(
        self,
        hidden: torch.Tensor,
        layer_params: tuple[torch.Tensor, ...],
        *,
        q_buf: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        attn_buf: torch.Tensor,
        attn_op: PreparedVarlenAttention,
    ) -> torch.Tensor:
        (
            ln1_w,
            ln1_b,
            q_w,
            q_b,
            k_w,
            k_b,
            v_w,
            v_b,
            out_w,
            out_b,
            ln2_w,
            ln2_b,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
        ) = layer_params
        rows = hidden.shape[0]
        normed = F.layer_norm(hidden, (VISION_HIDDEN_SIZE,), ln1_w, ln1_b, eps=VISION_LAYER_NORM_EPS)
        q_buf.copy_(F.linear(normed, q_w, q_b).view(rows, VISION_HEADS, VISION_HEAD_DIM))
        k_buf.copy_(F.linear(normed, k_w, k_b).view(rows, VISION_HEADS, VISION_HEAD_DIM))
        v_buf.copy_(F.linear(normed, v_w, v_b).view(rows, VISION_HEADS, VISION_HEAD_DIM))
        attn_buf.zero_()
        attended = attn_op().view(rows, VISION_HIDDEN_SIZE)
        hidden = hidden + F.linear(attended, out_w, out_b)
        normed2 = F.layer_norm(hidden, (VISION_HIDDEN_SIZE,), ln2_w, ln2_b, eps=VISION_LAYER_NORM_EPS)
        mlp_hidden = F.gelu(F.linear(normed2, fc1_w, fc1_b), approximate="tanh")
        return hidden + F.linear(mlp_hidden, fc2_w, fc2_b)

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        s = self.scratch
        cap = self.capacity
        down = cap // 4
        features = cap // VISION_PATCHES_PER_FEATURE

        counts = (metadata.view_ids[None, :] == self._view_ids[:, None]).sum(dim=1, dtype=torch.int32)
        cu_full = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
        s.cu_full.copy_(cu_full)
        s.cu_down.copy_(cu_full // 4)

        patch_embeds = F.linear(pixels, self._patch_w.reshape(VISION_HIDDEN_SIZE, VISION_PATCH_FEATURES), self._patch_b)
        hidden = patch_embeds + F.embedding(metadata.pos_ids, self._pos_emb)

        for idx in range(VISION_INSERT_LAYER_ID + 1):
            hidden = self._run_block(
                hidden,
                self._layers[idx],
                q_buf=s.query_full,
                k_buf=s.key_full,
                v_buf=s.value_full,
                attn_buf=s.attn_full,
                attn_op=self.attn_full,
            )

        (
            vm_ln1_w,
            vm_ln1_b,
            vm_q_w,
            vm_q_b,
            vm_k_w,
            vm_k_b,
            vm_v_w,
            vm_v_b,
            vm_out_w,
            vm_out_b,
            vm_pre_w,
            vm_pre_b,
            vm_l1_w,
            vm_l1_b,
            vm_l2_w,
            vm_l2_b,
        ) = self._vm
        vm_normed = F.layer_norm(hidden, (VISION_HIDDEN_SIZE,), vm_ln1_w, vm_ln1_b, eps=VISION_LAYER_NORM_EPS)
        vm_q = F.linear(vm_normed, vm_q_w, vm_q_b).view(down, 4, VISION_HEADS, VISION_HEAD_DIM).transpose(1, 2)
        vm_k = F.linear(vm_normed, vm_k_w, vm_k_b).view(down, 4, VISION_HEADS, VISION_HEAD_DIM).transpose(1, 2)
        vm_v = F.linear(vm_normed, vm_v_w, vm_v_b).view(down, 4, VISION_HEADS, VISION_HEAD_DIM).transpose(1, 2)
        vm_attn = F.scaled_dot_product_attention(vm_q, vm_k, vm_v, is_causal=False).transpose(1, 2).reshape(
            cap, VISION_HIDDEN_SIZE
        )
        win_hidden = (hidden + F.linear(vm_attn, vm_out_w, vm_out_b)).view(down, 4, VISION_HIDDEN_SIZE)
        patch_residual = win_hidden.mean(dim=1)
        flat_win = F.layer_norm(
            win_hidden.reshape(down, VISION_MERGED_HIDDEN_SIZE),
            (VISION_MERGED_HIDDEN_SIZE,),
            vm_pre_w,
            vm_pre_b,
            eps=VISION_LAYER_NORM_EPS,
        )
        vm_act = F.gelu(F.linear(flat_win, vm_l1_w, vm_l1_b), approximate="tanh")
        hidden = F.linear(vm_act, vm_l2_w, vm_l2_b) + patch_residual

        for idx in range(VISION_INSERT_LAYER_ID + 1, VISION_LAYERS):
            hidden = self._run_block(
                hidden,
                self._layers[idx],
                q_buf=s.query_down,
                k_buf=s.key_down,
                v_buf=s.value_down,
                attn_buf=s.attn_down,
                attn_op=self.attn_down,
            )

        hidden = F.layer_norm(hidden, (VISION_HIDDEN_SIZE,), self._post_ln_w, self._post_ln_b, eps=VISION_LAYER_NORM_EPS)
        w = self.weights
        res_in = F.layer_norm(
            hidden.reshape(features, VISION_MERGED_HIDDEN_SIZE),
            (VISION_MERGED_HIDDEN_SIZE,),
            w.res_norm_w,
            w.res_norm_b,
            eps=VISION_LAYER_NORM_EPS,
        )
        projected = F.linear(F.gelu(F.linear(res_in, w.res_w1, w.res_b1)), w.res_w2, w.res_b2)
        valid_features = metadata.num_patches // VISION_PATCHES_PER_FEATURE
        s.output.copy_(torch.where((self._output_rows < valid_features)[:, None], projected, 0))
        return s.output
