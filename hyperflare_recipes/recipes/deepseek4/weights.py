# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block-128 FP8, native MXFP4 experts, vision, and checkpoint-integrated DSpark."""

from dataclasses import dataclass, replace

import torch
import torch.distributed as dist
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_cat,
    persistent_copy,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_recipes.components.block_fp8_weights import BlockFP8WeightLoader
from hyperflare_recipes.components.weights import MLPWeights

from .config import ModelConfig


@weight_container(('router', 'correction', 'vision_correction', 'token_experts', 'experts', 'shared'))
@dataclass(frozen=True)
class ExpertWeights:
    router: torch.Tensor
    correction: torch.Tensor
    vision_correction: torch.Tensor
    token_experts: torch.Tensor | None
    experts: object
    shared: MLPWeights


@weight_container(('attention', 'experts', 'residual'))
@dataclass(frozen=True)
class LayerWeights:
    attention: dict
    experts: ExpertWeights
    residual: dict


@weight_container(('layers', 'main_projection', 'context_kv', 'main_norm', 'norm', 'head_mix', 'markov_embedding', 'markov_head', 'draft_head'))
@dataclass(frozen=True)
class DSparkWeights:
    layers: tuple[LayerWeights, ...]
    main_projection: object
    context_kv: object
    main_norm: torch.Tensor
    norm: torch.Tensor
    head_mix: dict
    markov_embedding: torch.Tensor
    markov_head: object
    draft_head: object | None = None

    @classmethod
    def load(cls, loader, *, markov_head_quantization=None, calibrated_draft_norm=False):
        if markov_head_quantization not in (None, "nvfp4"):
            raise ValueError("DeepSeek V4 Markov head quantization must be omitted or nvfp4")
        c = loader.config.draft
        last = f"mtp.{c.layers - 1}"
        return cls(
            tuple(loader.load_layer(i, draft=True) for i in range(c.layers)),
            loader.load_linear("mtp.0.main_proj"),
            loader.load_linear_group(tuple(f"mtp.{i}.attn.wkv" for i in range(c.layers))),
            loader.load_tensor("mtp.0.main_norm.weight"),
            loader.load_tensor(last + ".norm.weight", temporary=calibrated_draft_norm),
            loader.load_head_mix(last + "."),
            loader.load_tensor(last + ".markov_head.markov_w1.weight"),
            # Replicate the full [129280, 256] Markov head on every rank to eliminate per-draft
            # FP32 vocabulary AllGathers and unlock fused Markov proposals / block proposal broadcast.
            loader.load_tensor(
                last + ".markov_head.markov_w2.weight",
                temporary=markov_head_quantization == "nvfp4",
            ),
        )


def _load_draft_head_calibration(path, *, device, group):
    """Agree on the calibration bytes before any rank starts loading weights."""
    from hyperflare_recipes.components.draft_wsp_realign import (
        load_draft_head_calibration,
    )

    if group is None:
        return load_draft_head_calibration(path, device=device)

    # Even a rank that cannot read its file must join the status exchange.
    try:
        calibration = load_draft_head_calibration(path, device=device)
        status = (calibration.sha256, None)
    except Exception as exc:
        detail = exc.strerror if isinstance(exc, OSError) else str(exc)
        status = (None, f"{type(exc).__name__}: {detail}")

    statuses = [None] * dist.get_world_size(group)
    dist.all_gather_object(statuses, status, group=group)
    for rank, (_, error) in enumerate(statuses):
        if error is not None:
            raise ValueError(f"draft head calibration failed on rank {rank}: {error}")
    if any(digest != calibration.sha256 for digest, _ in statuses):
        raise ValueError("draft head calibration SHA-256 mismatch across tensor-parallel ranks")
    return calibration


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    head_mix: dict
    layers: tuple[LayerWeights, ...]
    draft: DSparkWeights | None
    vision: dict
    allocated_bytes: int
    draft_head_calibration_sha256: str | None = None

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, dspark=True,
             draft_head_quantization=None, draft_head_calibration=None,
             markov_head_quantization=None, group=None):
        if markov_head_quantization not in (None, "nvfp4"):
            raise ValueError("DeepSeek V4 Markov head quantization must be omitted or nvfp4")
        from hyperflare_recipes.components.vocabulary import nvfp4_draft_head
        if draft_head_calibration is not None:
            if not dspark or draft_head_quantization != "nvfp4":
                raise ValueError(
                    "draft_head_calibration requires dspark=True and draft_head_quantization='nvfp4'"
                )
            if group is None and getattr(shard, "world_size", 1) > 1:
                raise ValueError("draft_head_calibration requires a process group for tensor-parallel loading")
        before = allocated_tensor_bytes(device)
        calibration = None
        if draft_head_calibration is not None:
            calibration = _load_draft_head_calibration(draft_head_calibration, device=device, group=group)
        config = ModelConfig.load(manifest.metadata_path)
        if calibration is not None and calibration.quantized.size(1) != config.text["hidden_size"]:
            raise ValueError("draft head calibration channels must match the model hidden size")
        calibration_sha256 = calibration.sha256 if calibration is not None else None
        with DeepSeekWeightLoader(manifest, device, shard=shard, progress=progress, dspark=dspark) as loader:
            embedding, norm = loader.load_tensors(("embed.weight", "norm.weight"))
            head = loader.load_tensor("head.weight", extent=slice(*shard.partition(129280, alignment=64)))
            head_mix = loader.load_head_mix("")
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
            draft = (
                DSparkWeights.load(
                    loader,
                    markov_head_quantization=markov_head_quantization,
                    calibrated_draft_norm=calibration is not None,
                )
                if dspark
                else None
            )
            if draft is not None:
                if draft_head_quantization == "nvfp4":
                    if calibration is not None:
                        from hyperflare_recipes.components.draft_wsp_realign import (
                            realign_nvfp4_draft_head,
                        )

                        folded_norm, draft_head = realign_nvfp4_draft_head(
                            draft.norm, head, calibration, group=group
                        )
                        # Store the SmoothQuant-folded gain in a fresh persistent unprovenanced
                        # tensor so declare_weights never attaches stale checkpoint provenance.
                        folded = persistent_copy(folded_norm.contiguous())
                        record_numeric_tensor(folded)
                        draft = replace(draft, norm=folded, draft_head=draft_head)
                        del calibration, folded_norm
                    else:
                        draft = replace(draft, draft_head=nvfp4_draft_head(head))
                if markov_head_quantization == "nvfp4":
                    draft = replace(draft, markov_head=nvfp4_draft_head(draft.markov_head))
            vision = {
                name: loader.load_tensor(name)
                for name in loader._sources
                if name.startswith(("vision.", "aligner.", "image_"))
            }
        return cls(
            config,
            shard,
            embedding,
            norm,
            head,
            head_mix,
            layers,
            draft,
            vision,
            allocated_tensor_bytes(device) - before,
            draft_head_calibration_sha256=calibration_sha256,
        )


class DeepSeekWeightLoader(BlockFP8WeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None, dspark=True):
        super().__init__(manifest, device, progress=progress, prefixes=prefixes)
        self.config, self.shard, self.dspark = ModelConfig.load(manifest.metadata_path), shard, dspark
        # Routed layers run serially; their overlapping dense shared experts use different scales.
        self._expert_scale_scratch = {}

    def _selected_names(self):
        return {name for name in super()._selected_names() if self.dspark or not name.startswith("mtp.")}

    def load_head_mix(self, prefix):
        return {name: self.load_tensor(prefix + "hc_head_" + name) for name in ("fn", "base", "scale")}

    def load_compressor(self, prefix):
        return {
            key: self.load_tensor(prefix + "." + suffix, temporary=key in ("values", "gates"))
            for key, suffix in (
                ("values", "wkv.weight"),
                ("gates", "wgate.weight"),
                ("norm", "norm.weight"),
                ("ape", "ape"),
            )
        }

    def load_attention(self, layer, *, draft=False):
        prefix = f"mtp.{layer}" if draft else f"layers.{layer}"
        text, shard = self.config.text, self.shard
        attn = prefix + ".attn"
        heads = shard.partition(64 * 512, alignment=512)
        groups = shard.partition(8 * 1024, alignment=1024)
        attention = {
            "qkv_a": self.load_linear_group((attn + ".wq_a", attn + ".wkv")),
            "q_b": self.load_linear(attn + ".wq_b", rows=heads),
            "output": self.load_attention_output(attn, groups),
            "q_norm": self.load_tensor(attn + ".q_norm.weight"),
            "kv_norm": self.load_tensor(attn + ".kv_norm.weight"),
            "sink": self.load_tensor(attn + ".attn_sink", extent=slice(*shard.partition(64))),
        }
        if not draft:
            ratio = text["compress_ratios"][layer]
            if ratio:
                attention["compressor"] = self.load_compressor(attn + ".compressor")
            if ratio == 4:
                attention["index_compressor"] = self.load_compressor(attn + ".indexer.compressor")
                # Replicated index heads avoid reducing a context-sized score matrix.
                attention["index_q"] = self.load_linear(attn + ".indexer.wq_b")
                attention["index_weights"] = self.load_tensor(attn + ".indexer.weights_proj.weight")
            if ratio:
                # Compressor value and gate projections share the attention input: pack them into one
                # BF16 matrix, main compressor first, so one GEMV produces every FP32 output.
                compressors = [attention[k] for k in ("compressor", "index_compressor") if k in attention]
                parts = [part for c in compressors for part in (c.pop("values"), c.pop("gates"))]
                if (parts[0].dtype not in (torch.bfloat16, torch.float32)
                        or any(part.dtype != parts[0].dtype or part.shape[1:] != parts[0].shape[1:]
                               for part in parts)):
                    raise ValueError("compressor projections require matching unquantized weight formats")
                attention["compression"] = persistent_cat(parts)
        return attention

    def load_layer(self, layer, *, draft=False):
        prefix = f"mtp.{layer}" if draft else f"layers.{layer}"
        text, shard = self.config.text, self.shard
        attention = self.load_attention(layer, draft=draft)
        ffn = prefix + ".ffn"
        interval = shard.partition(text["moe_intermediate_size"], alignment=128)
        experts = self.load_mxfp4_experts(
            [f"{ffn}.experts.{i}" for i in range(text["n_routed_experts"])],
            hidden_size=text["hidden_size"],
            intermediate_size=text["moe_intermediate_size"],
            scale_scratch=self._expert_scale_scratch,
            intermediate_range=interval,
            swiglu_limit=text["swiglu_limit"],
            projection_names=("w3", "w1", "w2"),
            scale_name="scale",
        )
        shared = MLPWeights(
            self.load_linear_group(
                (ffn + ".shared_experts.w1", ffn + ".shared_experts.w3"), row_ranges=(interval, interval)
            ),
            self.load_linear(ffn + ".shared_experts.w2", columns=interval),
        )
        routed = ExpertWeights(
            self.load_tensor(ffn + ".gate.weight"),
            self.load_tensor(ffn + ".gate.bias"),
            self.load_tensor(ffn + ".gate.bias_vl"),
            self.load_tensor(ffn + ".gate.tid2eid", dtype=torch.int32)
            if not draft and layer < text["num_hash_layers"]
            else None,
            experts,
            shared,
        )
        residual = {
            key: self.load_tensor(prefix + "." + key)
            for key in (
                "hc_attn_fn",
                "hc_attn_base",
                "hc_attn_scale",
                "hc_ffn_fn",
                "hc_ffn_base",
                "hc_ffn_scale",
                "attn_norm.weight",
                "ffn_norm.weight",
            )
        }
        return LayerWeights(attention, routed, residual)
