# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM checkpoint weights preserving per-projection precision across TP partitions."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.planning import SUPPORTED_ARCHITECTURES, SUPPORTED_CAPABILITIES
from hyperflare_recipes.components.weights import DirectWeightLoader, MLPWeights, retained_storage_context
from ignition.preparation.checkpoint import IndexedCheckpoint
from ignition.preparation.persistent import persistent_cat, allocated_tensor_bytes
from ignition.preparation.rebuild_manifest import weight_container

if TYPE_CHECKING:
    import torch
    from b12x.moe.fused_moe import PreparedExperts
    from hyperflare_recipes.components.tiered_moe_offload import OffloadedLayerScales
    from .steering import SteeringSidecar

    from .trellismx import TrellisMxRelease

TEXT_PREFIX = "model.language_model"


@weight_container(('router', 'correction', 'experts', 'shared'))
@dataclass(frozen=True)
class MoEWeights:
    router: torch.Tensor
    correction: torch.Tensor
    experts: PreparedExperts | OffloadedLayerScales
    shared: MLPWeights
    # A16 experts prepared with A4 capability: prefill may bind quantized activations.
    experts_a4_prefill: bool = False
    # The TrellisMX release whose sidecars supplied the routed experts, or None for the
    # carrier's own experts. A sidecar is one rank's contiguous slice of the
    # checkpoint-global intermediate axis, executed by the trellismx source format.
    trellismx_release: TrellisMxRelease | None = None


@weight_container(('attention', 'mlp', 'residual'))
@dataclass(frozen=True)
class LayerWeights:
    attention: dict[str, object]
    mlp: MLPWeights | MoEWeights
    residual: dict[str, torch.Tensor]


@weight_container(('attention', 'mlp', 'tensors', 'draft_head'))
@dataclass(frozen=True)
class MTPWeights:
    attention: dict[str, object]
    mlp: MoEWeights
    tensors: dict[str, object]
    # Proposal head; None uses the target vocabulary projection at checkpoint precision.
    draft_head: object | None = None


@dataclass(frozen=True)
class ModelWeights:
    """One text rank's canonical modules and all packed decoder weights.

    Embeddings and normalization are replicated. Vocabulary weights partition
    their output rows. Routed layers either share one scale-expansion workspace
    and execute serially, or hold their CSF block scales expanded once at load.
    Vision weights are replicated when image graphs are prepared.
    """

    tree: torch.nn.Module
    shard: TensorParallelShard
    layers: tuple[LayerWeights, ...]
    expert_scale_scratch: tuple[torch.Tensor, torch.Tensor] | None
    allocated_bytes: int
    head: object
    mtp: MTPWeights | None = None
    vision: object | None = None
    steering: SteeringSidecar | None = None

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, mtp=False, expert_activation="a4",
             expand_expert_scales=False, draft_head_quantization=None, draft_projection_quantization=None,
             language_model_only=False, tiered_packer=None, steering_sidecar=None, release=None, online_mxfp8=False):
        import torch

        from .model import create_model_tree

        if draft_head_quantization not in (None, "nvfp4"):
            raise ValueError(f"unsupported GLM draft_head_quantization: {draft_head_quantization!r}")
        if draft_projection_quantization not in (None, "nvfp4"):
            raise ValueError(f"unsupported GLM draft_projection_quantization: {draft_projection_quantization!r}")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("GLM model weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        if torch.cuda.get_device_capability(device) not in SUPPORTED_CAPABILITIES:
            raise ValueError(f"GLM prepared execution requires {SUPPORTED_ARCHITECTURES}")
        tree = create_model_tree(manifest.snapshot)
        before = allocated_tensor_bytes(device)
        layers = []
        with GlmWeightLoader(manifest, device, shard=shard,
                             progress=progress if shard.rank == 0 else None,
                             expert_activation=expert_activation, release=release,
                             online_mxfp8=online_mxfp8) as loader:
            if mtp and release is None:
                from hyperflare_recipes.components.sm103 import is_sm103

                require_draft_experts_supported(loader.quantization, sm103=is_sm103(device))
            names = (f"{TEXT_PREFIX}.embed_tokens.weight", f"{TEXT_PREFIX}.norm.weight")
            for name, tensor in zip(names, loader.load_tensors(names), strict=True):
                path, attribute = name.rsplit(".", 1)
                setattr(tree.get_submodule(path), attribute,
                        torch.nn.Parameter(tensor, requires_grad=False))
            head = loader.load_linear("lm_head", rows=shard.partition(tree.lm_head.out_features, alignment=64))
            if isinstance(head, torch.Tensor):
                tree.lm_head.weight = torch.nn.Parameter(head, requires_grad=False)
            tree.lm_head.out_features = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
            # TrellisMX experts carry UE8M0/K32 weight scales; they have no NVFP4 CSF planes to expand.
            scales = (None if expand_expert_scales or release is not None
                      or not loader.needs_expert_scale_scratch(len(tree.model.language_model.layers), mtp=mtp)
                      else loader.allocate_expert_scale_scratch())
            for index in range(len(tree.model.language_model.layers)):
                layers.append(LayerWeights(
                    loader.load_attention(index),
                    loader.load_mlp(index, scale_scratch=scales, tiered_packer=tiered_packer),
                    loader.load_residual(index),
                ))
            draft = (
                loader.load_mtp(scales, temporary_draft_proj=draft_projection_quantization is not None)
                if (mtp and (release is None or release.mtp_layer is not None)) else None
            )
            # Target verification retains checkpoint precision on the vocabulary head;
            # draft proposals can use an NVFP4 copy to reduce draft LM-head bandwidth.
            if draft is not None and (
                isinstance(head, torch.Tensor)
                or draft_head_quantization is not None
                or draft_projection_quantization is not None
            ):
                from hyperflare_recipes.components.vocabulary import nvfp4_draft_head, nvfp4_draft_projection

                if isinstance(head, torch.Tensor):
                    draft = replace(draft, draft_head=nvfp4_draft_head(head))
                elif draft_head_quantization == "nvfp4":
                    draft = replace(draft, draft_head=nvfp4_draft_projection(head))
                if draft_projection_quantization == "nvfp4":
                    tensors = dict(draft.tensors)
                    tensors["eh_proj"] = nvfp4_draft_projection(tensors["eh_proj"])
                    attn = dict(draft.attention)
                    attn["o_proj"] = nvfp4_draft_projection(attn["o_proj"])
                    draft = replace(draft, tensors=tensors, attention=attn)
        vision = None
        if not language_model_only:
            from .vision import VisionWeights

            with DirectWeightLoader(manifest, device, prefixes=("model.visual.",),
                                    progress=progress if shard.rank == 0 else None,
                                    progress_label="Load vision weights") as loader:
                vision = VisionWeights.load(tree.model.visual, loader)
        steering = None
        if steering_sidecar is not None:
            from .steering import SteeringSidecar, projection_input_widths

            steering = SteeringSidecar.load(
                steering_sidecar,
                device,
                hidden_size=int(tree.model.language_model.config.hidden_size),
                pre_o_proj_widths=projection_input_widths(tree.model.language_model),
                shard=shard,
            )
        torch.cuda.synchronize(device)
        return cls(
            tree,
            shard,
            tuple(layers),
            scales,
            allocated_tensor_bytes(device) - before,
            head,
            draft,
            vision,
            steering,
        )


def _validate_layer_types(
    layer_types, *, allowed=("linear_attention", "indexed_attention")
):
    if (
        not isinstance(layer_types, (list, tuple))
        or len(layer_types) != 45
        or any(kind not in allowed for kind in layer_types)
    ):
        raise ValueError(
            "GLM layer_types requires 45 entries of linear_attention or indexed_attention"
        )


class GlmWeightLoader(DirectWeightLoader):
    """Head and intermediate sharding with replicated latent attention and mHC.

    KDA and MLA output projections produce partial hidden vectors that require
    an all-reduce. Indexer projections, low-rank inputs, normalization and mHC
    remain replicated. Routed experts partition their intermediate dimension,
    preserving all 288 experts on every rank.
    """

    trellismx: TrellisMxRelease | None = None
    online_mxfp8: bool = False

    def __init__(self, manifest: IndexedCheckpoint, device, *, shard: TensorParallelShard,
                 prefixes=None, progress=None, expert_activation="a4", release=None, online_mxfp8=False):
        if type(online_mxfp8) is not bool:
            raise TypeError("online_mxfp8 must be a boolean")
        super().__init__(manifest, device, prefixes=prefixes,
                         progress=progress)
        self.shard = shard
        if expert_activation not in ("a4", "a16"):
            raise ValueError("GLM NVFP4-CSF experts execute with A4 or A16 activations")
        # A16 keeps calibrated activation scales so prefill can still bind A4 launches.
        self.expert_activation = expert_activation
        self.trellismx = release
        self.online_mxfp8 = online_mxfp8
        if release is not None:
            # The inspected manifest must be the carrier this release overlays, and the
            # sidecars describe exactly this many ranks' slices of the intermediate axis.
            if Path(manifest.snapshot).resolve() != release.carrier_root.resolve():
                raise ValueError(f"GLM TrellisMX release {release.root} overlays {release.carrier_root},"
                                 f" not the inspected checkpoint {manifest.snapshot}")
            supported_world_sizes = release.runtime_world_sizes
            if shard.world_size not in supported_world_sizes:
                raise ValueError(f"GLM TrellisMX release {release.root} ships {release.world_size}"
                                 f" tensor-parallel ranks (supported runtime TP: {supported_world_sizes}),"
                                 f" got {shard.world_size}")
        config = json.loads((manifest.snapshot / "config.json").read_text())
        if (config.get("model_type") != "glm5_next"
                or config.get("architectures") != ["Glm5NextForConditionalGeneration"]):
            raise ValueError("GLM weights require Glm5NextForConditionalGeneration")
        raw_text = config.get("text_config")
        if isinstance(raw_text, dict) and "layer_types" in raw_text:
            _validate_layer_types(
                raw_text["layer_types"],
                allowed=(
                    "linear_attention",
                    "indexed_attention",
                    "deepseek_sparse_attention",
                ),
            )
        from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig

        text = Glm5NextConfig.from_dict(config).text_config.to_dict()
        self.layer_types = text.get("layer_types")
        _validate_layer_types(self.layer_types)
        for key, expected in {
            "hidden_size": 4096, "num_hidden_layers": 45, "intermediate_size": 12288,
            "moe_intermediate_size": 2048, "n_routed_experts": 288, "n_shared_experts": 1,
            "first_k_dense_replace": 3, "num_attention_heads": 64, "q_lora_rank": 1536,
            "kv_lora_rank": 512, "qk_nope_head_dim": 256, "qk_rope_head_dim": 0,
            "v_head_dim": 256, "linear_num_heads": 64, "linear_head_dim": 128,
            "linear_conv_kernel_dim": 4, "index_n_heads": 32, "index_head_dim": 128,
            "swiglu_limit": 10.0, "hc_mult": 4,
        }.items():
            if text.get(key) != expected:
                raise ValueError(f"GLM {key} requires {expected}, got {text.get(key)}")

    def _selected_names(self):
        return {name for name in super()._selected_names()
                if name.startswith((TEXT_PREFIX + ".", "lm_head."))}

    def _layer(self, layer):
        if type(layer) is not int or not 0 <= layer <= 45:
            raise ValueError("GLM decoder layer must be in [0, 45]")
        return f"{TEXT_PREFIX}.layers.{layer}"

    def _maybe_mxfp8(self, weight, *, retain_scale_rows=False):
        if not self.online_mxfp8:
            return weight
        import torch
        from hyperflare_recipes.components.weights import GroupedLinearWeights, quantize_bf16_linear_as_mxfp8

        if isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16:
            return quantize_bf16_linear_as_mxfp8(weight, retain_scale_rows=retain_scale_rows)
        if isinstance(weight, GroupedLinearWeights):
            parts = tuple(
                quantize_bf16_linear_as_mxfp8(part, retain_scale_rows=retain_scale_rows)
                if isinstance(part, torch.Tensor) and part.dtype == torch.bfloat16 else part
                for part in weight.parts
            )
            return GroupedLinearWeights(parts, weight.widths)
        return weight

    def _projection(self, prefix, *, rows=None, columns=None, retain_scale_rows=False, temporary=False):
        if temporary:
            return self.load_linear(prefix, rows=rows, columns=columns, temporary=True)
        use_temporary = self.online_mxfp8 and self.linear_format(prefix) == "bfloat16"
        kwargs = {"rows": rows, "columns": columns}
        if use_temporary:
            kwargs["temporary"] = True
        return self._maybe_mxfp8(self.load_linear(prefix, **kwargs), retain_scale_rows=retain_scale_rows)

    def _load_group_projection(self, prefixes, *, row_ranges=None, column_range=None, retain_scale_rows=False):
        temporary = self.online_mxfp8 and all(self.linear_format(prefix) == "bfloat16" for prefix in prefixes)
        kwargs = {"row_ranges": row_ranges}
        if column_range is not None:
            kwargs["column_range"] = column_range
        if temporary:
            kwargs["temporary"] = True
        return self._maybe_mxfp8(self.load_linear_group(prefixes, **kwargs), retain_scale_rows=retain_scale_rows)

    def _load_mixed_projection(self, prefixes, *, row_ranges=None, column_range=None, retain_scale_rows=False):
        temporary = self.online_mxfp8 and all(self.linear_format(prefix) == "bfloat16" for prefix in prefixes)
        kwargs = {}
        if row_ranges is not None:
            kwargs["row_ranges"] = row_ranges
        if column_range is not None:
            kwargs["column_range"] = column_range
        if temporary:
            kwargs["temporary"] = True
        return self._maybe_mxfp8(self.load_mixed_linear_group(prefixes, **kwargs), retain_scale_rows=retain_scale_rows)

    def load_attention(self, layer, *, temporary_o_proj=False):
        prefix = self._layer(layer) + ".self_attn"
        if layer < len(self.layer_types) and self.layer_types[layer] == "linear_attention":
            return self._load_kda(prefix)
        head_channels = self.shard.partition(64 * 256, alignment=256)
        result = {"indexer.wq_b": self._projection(f"{prefix}.indexer.wq_b")}
        # Adjacent projections share a GEMM only when their stored precision is compatible.
        result["qkv_a_proj"] = self._load_mixed_projection(
            tuple(f"{prefix}.{name}" for name in ("q_a_proj", "kv_a_proj_with_mqa", "indexer.wk", "indexer.weights_proj")))
        result["q_b_proj"] = self._projection(f"{prefix}.q_b_proj", rows=head_channels)
        if self.linear_format(f"{prefix}.kv_b_proj") not in ("mxfp8", "bfloat16"):
            raise ValueError(f"{prefix}.kv_b_proj: MLA absorption requires BF16 or MXFP8 weights")
        # Batched MLA absorption and value expansion index packed.scale_rows directly.
        result["kv_b_proj"] = self._load_group_projection(
            (f"{prefix}.kv_b_proj",), row_ranges=(self.shard.partition(64 * 512, alignment=512),),
            retain_scale_rows=True)
        result["o_proj"] = self._projection(f"{prefix}.o_proj", columns=head_channels, temporary=temporary_o_proj)
        norm_names = (
            "q_a_layernorm.weight",
            "kv_a_layernorm.weight",
            "indexer.k_norm.weight",
            "indexer.k_norm.bias",
            "indexer.index_kpool_compress_ape",
            "indexer.index_kpool_compress_gate",
        )
        for name, tensor in zip(
            norm_names,
            self.load_tensors(tuple(f"{prefix}.{name}" for name in norm_names)),
            strict=True,
        ):
            result[name] = tensor
        return result

    def _load_kda(self, prefix):
        channels = self.shard.partition(8192, alignment=128)
        heads = self.shard.partition(64)
        if self.online_mxfp8:
            from hyperflare_recipes.components.weights import GroupedLinearWeights

            # Keep tiny 128-wide KDA gate/beta projections in BF16 and pack QKV as MXFP8,
            # matching the MXFP8 row-shard weight gather layout.
            result = {name: self.load_linear(f"{prefix}.{name}", rows=channels)
                      for name in ("f_b_proj", "g_b_proj")}
            qkv = self._load_group_projection(
                tuple(f"{prefix}.{name}" for name in ("q_proj", "k_proj", "v_proj")),
                row_ranges=(channels,) * 3)
            bf = self.load_linear_group(
                (f"{prefix}.b_proj", f"{prefix}.f_a_proj"),
                row_ranges=(heads, None))
            ch_width = channels[1] - channels[0]
            h_width = heads[1] - heads[0]
            result["input_proj"] = GroupedLinearWeights(
                parts=(qkv, bf), widths=(3 * ch_width, h_width + 128))
            result["g_a_proj"] = self.load_linear(f"{prefix}.g_a_proj")
        else:
            result = {name: self._projection(f"{prefix}.{name}", rows=channels)
                      for name in ("f_b_proj", "g_b_proj")}
            result["input_proj"] = self._load_mixed_projection(
                tuple(f"{prefix}.{name}" for name in ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj")),
                row_ranges=(channels,) * 3 + (heads, None))
            result["g_a_proj"] = self._projection(f"{prefix}.g_a_proj")
        result["o_proj"] = self._projection(f"{prefix}.o_proj", columns=channels)
        self._require_open()
        a_log = self._queue_tensor(f"{prefix}.A_log", extent=slice(*heads))
        dt_bias = self._queue_tensor(f"{prefix}.dt_bias", extent=slice(*channels))
        o_norm = self._queue_tensor(f"{prefix}.o_norm.weight")
        conv_parts = tuple(
            self._queue_tensor(f"{prefix}.{name}_conv1d.weight", extent=slice(*channels), temporary=True)
            for name in ("q", "k", "v")
        )
        self._session.flush()
        result["A_log"] = a_log
        result["dt_bias"] = dt_bias
        result["o_norm.weight"] = o_norm
        result["conv1d.weight"] = persistent_cat(conv_parts).squeeze(1)
        del conv_parts
        return result

    def _a4_prefill_enabled(self) -> bool:
        from hyperflare_recipes.components.sm103 import is_sm103

        return self.expert_activation == "a16" and not is_sm103(self.device)

    def load_mlp(self, layer, *, scale_scratch=None, tiered_packer=None):
        prefix = self._layer(layer) + ".mlp"
        if layer < 3:
            extent = self.shard.partition(12288)
            gate_up = self._load_group_projection(
                tuple(f"{prefix}.{name}" for name in ("gate_proj", "up_proj")),
                row_ranges=(extent, extent))
            down = self._projection(f"{prefix}.down_proj", columns=extent)
            return MLPWeights(gate_up, down)
        extent = self.shard.partition(2048, alignment=128)
        shared_prefix = prefix + ".shared_experts"
        shared = MLPWeights(
            self._load_group_projection(
                tuple(f"{shared_prefix}.{name}" for name in ("gate_proj", "up_proj")),
                row_ranges=(extent, extent)),
            self._projection(f"{shared_prefix}.down_proj", columns=extent),
        )
        from ignition.preparation.quantization import expert_format

        csf = (self.trellismx is None
               and expert_format(self.quantization, prefix + ".experts")[0] == "nvfp4_csf")
        router, correction = self.load_tensors((f"{prefix}.gate.weight", f"{prefix}.gate.e_score_correction_bias"))
        experts = (
            tiered_packer.load_or_ingest(
                layer - 3, lambda: self.load_experts(layer, scale_scratch=scale_scratch), device=self.device,
            )
            if tiered_packer is not None and 3 <= layer < 45
            else self.load_experts(layer, scale_scratch=scale_scratch)
        )
        return MoEWeights(
            router,
            correction,
            experts,
            shared,
            experts_a4_prefill=csf and self._a4_prefill_enabled(),
            trellismx_release=self.trellismx,
        )

    def load_experts(self, layer, *, expert_ids=None, scale_scratch=None):
        if layer < 3:
            raise ValueError("GLM routed experts begin at layer 3")
        prefix = self._layer(layer) + ".mlp.experts"
        ids = tuple(range(288)) if expert_ids is None else tuple(expert_ids)
        if (not ids or len(set(ids)) != len(ids)
                or any(type(i) is not int or not 0 <= i < 288 for i in ids)):
            raise ValueError("GLM expert IDs must be distinct integers in [0, 288)")
        if self.trellismx is not None:
            # The carrier omits the routed tensors its sidecars replace, so the sidecar
            # payloads are the only source for this layer's experts.
            if ids != tuple(range(288)):
                raise ValueError("GLM TrellisMX experts prepare all 288 experts together")
            import torch

            from .trellismx import load_trellis_experts

            return load_trellis_experts(
                self.trellismx, layer=layer, rank=self.shard.rank, world_size=self.shard.world_size,
                hidden_size=4096, global_intermediate_size=2048, num_experts=288, top_k=8,
                swiglu_limit=10.0, device=self.device, params_dtype=torch.bfloat16)
        prefixes = tuple(f"{prefix}.{i}" for i in ids)
        from ignition.preparation.quantization import expert_format

        extent = self.shard.partition(2048, alignment=128)
        fmt, mode = expert_format(self.quantization, prefix)
        if fmt == "mxfp8":
            return self.load_mxfp8_experts(prefixes, hidden_size=4096, intermediate_size=2048,
                intermediate_range=extent, swiglu_limit=10.0)
        if fmt != "nvfp4_csf":
            return self.load_fp4_experts(prefixes, hidden_size=4096, intermediate_size=2048,
                format=fmt, activation_mode=mode, intermediate_range=extent, swiglu_limit=10.0,
                scale_vectors=_expert_scales(self._sources, prefixes) if mode == "a4" else None)
        return self.load_nvfp4_experts(
            prefixes, hidden_size=4096, intermediate_size=2048, intermediate_range=extent,
            scale_vectors=_expert_scales(self._sources, prefixes), scale_scratch=scale_scratch,
            swiglu_limit=10.0, activation_mode=self.expert_activation,
            a4_prefill=True if self._a4_prefill_enabled() else None,
        )

    def needs_expert_scale_scratch(self, num_layers, *, mtp=False):
        """Return True only when at least one routed MoE or MTP layer uses NVFP4 CSF experts."""
        if self.trellismx is not None:
            return False
        from ignition.preparation.quantization import expert_format

        layers = list(range(3, num_layers)) + ([45] if mtp else [])
        return any(
            expert_format(self.quantization, f"{self._layer(layer)}.mlp.experts")[0] == "nvfp4_csf"
            for layer in layers
        )

    def allocate_expert_scale_scratch(self, expert_count=288):
        import torch

        if type(expert_count) is not int or not 1 <= expert_count <= 288:
            raise ValueError("GLM expert count must be in [1, 288]")
        local = 2048 // self.shard.world_size
        with retained_storage_context():
            return tuple(torch.empty(shape, dtype=torch.float8_e4m3fn, device=self.device) for shape in (
                (expert_count, 2 * local, 256), (expert_count, 4096, local // 16)))

    def load_mtp(self, scale_scratch, *, temporary_draft_proj=False):
        prefix = self._layer(45)
        attention = self.load_attention(45, temporary_o_proj=temporary_draft_proj)
        mlp = self.load_mlp(45, scale_scratch=scale_scratch)
        names = ("enorm", "hnorm", "eh_proj", "input_layernorm", "post_attention_layernorm", "shared_head.norm")
        self._require_open()
        tensors = {
            name: self._queue_tensor(f"{prefix}.{name}.weight", temporary=temporary_draft_proj and name == "eh_proj")
            for name in names
        }
        self._session.flush()
        return MTPWeights(attention, mlp, tensors)

    def load_residual(self, layer):
        import torch

        prefix = self._layer(layer)
        names = (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "hc_attn_base",
            "hc_attn_fn",
            "hc_attn_scale",
            "hc_ffn_base",
            "hc_ffn_fn",
            "hc_ffn_scale",
        )
        # mHC parameters execute in FP32; converting once lets every prepared graph variant share them.
        self._require_open()
        queued = {
            name: self._queue_tensor(f"{prefix}.{name}", dtype=torch.float32 if name.startswith("hc_") else None)
            for name in names
        }
        self._session.flush()
        return queued


def require_draft_experts_supported(quantization, *, sm103):
    """Refuse an unsupported draft layer before the target layers load."""
    from ignition.preparation.quantization import expert_format

    if sm103 and expert_format(quantization, f"{TEXT_PREFIX}.layers.45.mlp.experts")[0] == "mxfp8":
        raise ValueError("the draft layer stores MXFP8 experts, which need SM120 or SM121;"
                         " prepare with --no-mtp on this GPU")


def _expert_scales(sources, prefixes):
    import torch

    w13, w2, a1, a2 = [], [], [], []
    for prefix in prefixes:
        values = {}
        for projection in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight_scale_2", "input_scale"):
                name = f"{prefix}.{projection}.{suffix}"
                value = sources[name]
                if (value.device.type != "cpu" or value.dtype != torch.float32 or value.numel() != 1
                        or not bool((torch.isfinite(value) & (value > 0)).all())):
                    raise ValueError(f"{name}: expected a finite positive FP32 scalar")
                values[projection, suffix] = value.item()
        if values["gate_proj", "weight_scale_2"] != values["up_proj", "weight_scale_2"]:
            raise ValueError(f"{prefix}: gate/up weight global scales differ")
        w13.append(values["up_proj", "weight_scale_2"])
        w2.append(values["down_proj", "weight_scale_2"])
        a1.append(max(values["gate_proj", "input_scale"], values["up_proj", "input_scale"]))
        a2.append(values["down_proj", "input_scale"])
    return (torch.tensor(w13, dtype=torch.float32), torch.tensor(w2, dtype=torch.float32),
            torch.tensor(a1, dtype=torch.float32).reciprocal(), torch.tensor(a2, dtype=torch.float32).reciprocal())
