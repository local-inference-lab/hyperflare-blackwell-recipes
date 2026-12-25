# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 checkpoint weight loading, online MXFP8/CSF conversion, and TP partitioning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    DirectWeightLoader,
    MLPWeights,
    SharedColumnReads,
    _aligned_range,
    fp4_down_staging_bytes,
    prepare_experts_weights,
    quantize_bf16_linear_as_mxfp8,
    retained_storage_context,
    transient_storage_context,
)
from ignition.planning import SUPPORTED_ARCHITECTURES, SUPPORTED_CAPABILITIES
from ignition.preparation.checkpoint import IndexedCheckpoint
from ignition.preparation.persistent import (
    active_core_storage,
    allocated_tensor_bytes,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container

from .model import Glm54Config, create_model_tree, is_full_indexer_layer
from .parallel import (
    attention_head_partition,
    dense_intermediate_partition,
    local_moe_intermediate,
    moe_intermediate_partition,
)

if TYPE_CHECKING:
    import torch
    from b12x.moe.fused_moe import PreparedExperts
    from hyperflare_recipes.components.host_embedding import HostRowGather
    from hyperflare_recipes.components.tiered_moe_offload import OffloadedLayerScales

TEXT_PREFIX = "model.language_model"
LOOP_GATE_PREFIX = "loop_region_gate_1_"
_HF_LOOP_GATE_PREFIX = f"{TEXT_PREFIX}.loop_damp_gates."
_EXPERT_PROJECTIONS = ("up_proj", "gate_proj", "down_proj")


@weight_container(("weight", "bias"))
@dataclass(frozen=True)
class LoopGateWeights:
    """Per-cycle scalar damping gate parameters (``[1, 6144]`` weight and ``[1]`` bias)."""

    weight: torch.Tensor
    bias: torch.Tensor


@weight_container(("gate_up", "down"))
@dataclass(frozen=True)
class BF16ExpertWeights:
    """Contiguous BF16 routed-expert weights for ``PreparedBF16Experts`` execution.

    ``gate_up`` holds ``[E, 2 * local_intermediate, hidden]`` in ``[gate, up]``
    order and ``down`` holds ``[E, hidden, local_intermediate]``.
    """

    gate_up: torch.Tensor
    down: torch.Tensor


@weight_container(("router", "correction", "experts", "shared"))
@dataclass(frozen=True)
class MoEWeights:
    router: torch.Tensor
    correction: torch.Tensor
    experts: PreparedExperts | OffloadedLayerScales | BF16ExpertWeights
    shared: MLPWeights
    # A16 experts prepared with A4 capability: prefill may bind quantized activations.
    experts_a4_prefill: bool = False


@weight_container(("attention", "mlp", "input_layernorm", "post_attention_layernorm"))
@dataclass(frozen=True)
class LayerWeights:
    """One physical GLM-5.4 decoder layer's partitioned weights.

    ``attention`` keys:
      - ``qkv_a_proj``: fused ``[q_a_proj (2048); kv_a_proj_with_mqa (576)]`` (``[2624, 6144]``).
      - ``q_b_proj``: head-sharded ``[local_heads * 256, 2048]``.
      - ``kv_b_proj``: BF16 absorbed BMM weight ``[local_heads, 192 + 256, 512]``.
      - ``o_proj``: column-sharded ``[6144, local_heads * 256]``.
      - ``q_a_layernorm.weight`` (``[2048]``), ``kv_a_layernorm.weight`` (``[512]``).
      - On full-indexer layers only: ``indexer.wk`` (``[128, 6144]``),
        ``indexer.wq_b`` (``[4096, 2048]``), ``indexer.weights_proj`` (``[32, 6144]``),
        ``indexer.k_norm.weight`` (``[128]`` FP32), ``indexer.k_norm.bias`` (``[128]`` FP32).
    """

    attention: dict[str, object]
    mlp: MLPWeights | MoEWeights
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor


@weight_container(("attention", "mlp", "tensors", "draft_head"))
@dataclass(frozen=True)
class MTPWeights:
    """MTP layer-78 drafter weights and optional quantized proposal head."""

    attention: dict[str, object]
    mlp: MoEWeights
    tensors: dict[str, object]
    # Proposal head; None shares the target vocabulary head directly.
    draft_head: object | None = None


def allocate_expert_scale_scratch(
    device,
    *,
    shard: TensorParallelShard,
    expert_count: int = 256,
    hidden_size: int = 6144,
    intermediate_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate one shared 1-layer NVFP4 CSF scale-expansion workspace.

    Produces 144 MiB per rank at TP4 (96 MiB FC1 + 48 MiB FC2) and 72 MiB per
    rank at TP8 (48 MiB FC1 + 24 MiB FC2) for ``256`` experts at hidden 6144
    and intermediate 2048.
    """
    import torch

    if type(expert_count) is not int or expert_count <= 0:
        raise ValueError("expert_count must be a positive integer")
    if hidden_size <= 0 or hidden_size % 128 != 0:
        raise ValueError(f"NVFP4 CSF scale scratch requires 128-aligned hidden_size, got {hidden_size}")
    local = local_moe_intermediate(shard.world_size, intermediate_size)
    w13_rows = (2 * local + 127) // 128 * 128
    w2_cols = (local // 16 + 3) // 4 * 4
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("expert scale scratch requires a CUDA device")
    with retained_storage_context():
        return (
            torch.empty((expert_count, w13_rows, hidden_size // 16), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((expert_count, hidden_size, w2_cols), dtype=torch.float8_e4m3fn, device=device),
        )


def _normalize_draft_expert_quantization(value: str | None) -> str:
    if value is None or value == "bf16":
        return "bf16"
    if value in ("nvfp4_w4a16", "nvfp4"):
        return "nvfp4_w4a16"
    raise ValueError(
        f"unsupported GLM-5.4 draft_expert_quantization {value!r}; expected None, 'bf16', or 'nvfp4_w4a16'"
    )


def _normalize_draft_linear_quantization(value: str | None, *, name: str) -> str | None:
    if value is None or value == "bf16":
        return None
    if value in ("nvfp4", "mxfp8"):
        return value
    raise ValueError(f"unsupported GLM-5.4 {name} {value!r}; expected None, 'bf16', 'mxfp8', or 'nvfp4'")


def _park_embedding_on_host(
    tensor: torch.Tensor,
    device: torch.device,
    *,
    host_allocator=None,
) -> tuple[torch.Tensor, object]:
    """Copy a loaded BF16 embedding table into device-visible mapped host memory."""
    if host_allocator is not None:
        region = host_allocator("embed_tokens.weight", tuple(tensor.shape), tensor.dtype)
        region.device_view.copy_(tensor)
        return region.device_view, region
    from ignition.preparation.storage_views import MappedHostAllocation

    owner = MappedHostAllocation(tuple(tensor.shape), tensor.dtype, device)
    owner.device_view.copy_(tensor)
    return owner.device_view, owner


@dataclass(frozen=True)
class ModelWeights:
    """One tensor-parallel rank's GLM-5.4 module tree and packed decoder weights.

    Embeddings, layer norms, loop gates, low-rank attention projections,
    indexers, and routers are replicated. Attention heads, dense/shared MLP
    intermediates, routed expert intermediates, and vocabulary rows partition
    across ranks. When ``host_embedding`` is enabled, ``embedding`` is a
    device-visible mapped host view consumed via ``HostRowGather``.
    """

    tree: torch.nn.Module
    config: Glm54Config
    shard: TensorParallelShard
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[LayerWeights, ...]
    loop_gates: tuple[LoopGateWeights, ...]
    expert_scale_scratch: tuple[torch.Tensor, torch.Tensor] | None
    allocated_bytes: int
    mtp: MTPWeights | None = None
    draft: object | None = None
    draft_shard: TensorParallelShard | None = None
    vision: object | None = None
    host_embedding: bool = False
    host_embedding_owner: object | None = None
    embedding_sharded: bool = False

    def embedding_gather(self, *, rows: int, max_ctas: int | None = None) -> HostRowGather | None:
        """Return a ``HostRowGather`` for host-resident embeddings, or ``None`` when GPU-resident."""
        if not self.host_embedding:
            return None
        from hyperflare_recipes.components.host_embedding import (
            DEFAULT_HOST_EMBED_MAX_CTAS,
            HostRowGather,
        )

        return HostRowGather(
            self.embedding,
            rows=rows,
            max_ctas=DEFAULT_HOST_EMBED_MAX_CTAS if max_ctas is None else max_ctas,
        )

    @classmethod
    def load(
        cls,
        manifest: IndexedCheckpoint,
        device,
        *,
        shard: TensorParallelShard,
        progress=None,
        mtp: bool = False,
        expert_activation: str = "auto",
        compress_expert_scales: bool = True,
        expand_expert_scales: bool = False,
        online_mxfp8: bool = True,
        host_embedding: bool = False,
        host_allocator=None,
        draft_expert_quantization: str | None = "nvfp4_w4a16",
        draft_projection_quantization: str | None = "nvfp4",
        draft_head_quantization: str | None = "nvfp4",
        dflash_draft: str | Path | None = None,
        language_model_only: bool = False,
        tiered_packer=None,
        peers=None,
    ) -> ModelWeights:
        import torch
        from hyperflare_recipes.components.sm103 import is_sm103

        resolved_draft_experts = _normalize_draft_expert_quantization(draft_expert_quantization)
        resolved_draft_proj = _normalize_draft_linear_quantization(
            draft_projection_quantization, name="draft_projection_quantization"
        )
        resolved_draft_head = _normalize_draft_linear_quantization(
            draft_head_quantization, name="draft_head_quantization"
        )
        if expert_activation not in ("auto", "a4", "a16"):
            raise ValueError(f"unsupported GLM-5.4 expert_activation: {expert_activation!r}")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("GLM-5.4 model weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        if torch.cuda.get_device_capability(device) not in SUPPORTED_CAPABILITIES:
            raise ValueError(f"GLM-5.4 prepared execution requires {SUPPORTED_ARCHITECTURES}")
        sm103 = is_sm103(device)
        resolved_activation = ("a4" if sm103 else "a16") if expert_activation == "auto" else expert_activation
        use_csf = bool(compress_expert_scales and not expand_expert_scales and not sm103)

        tree = create_model_tree(manifest.snapshot)
        config = tree.config
        text = config.text_config
        before = allocated_tensor_bytes(device)
        layers: list[LayerWeights] = []
        host_embedding_owner = None

        with Glm54WeightLoader(
            manifest,
            device,
            shard=shard,
            progress=progress if shard.rank == 0 else None,
            mtp=mtp,
            expert_activation=resolved_activation,
            compress_expert_scales=use_csf,
            online_mxfp8=online_mxfp8,
            draft_expert_quantization=resolved_draft_experts,
            draft_projection_quantization=resolved_draft_proj,
            peers=peers,
        ) as loader:
            embed_name = f"{TEXT_PREFIX}.embed_tokens.weight"
            embedding_sharded = False
            if host_embedding:
                with transient_storage_context(active_core_storage()):
                    temp_embed = loader.load_tensor(embed_name, temporary=True)
                    embedding, host_embedding_owner = _park_embedding_on_host(
                        temp_embed, device, host_allocator=host_allocator
                    )
                    del temp_embed
                torch.cuda.empty_cache()
            elif shard.world_size > 1:
                col0, col1 = shard.padded_partition(text.hidden_size, alignment=64)
                padded_cols = col1 - col0
                real_col1 = min(col1, text.hidden_size)
                real_cols = max(0, real_col1 - col0)
                if real_cols == padded_cols:
                    embedding = loader.load_tensor(
                        embed_name,
                        extent=(slice(None), slice(col0, real_col1)),
                    )
                else:
                    embedding = persistent_zeros(
                        (text.vocab_size, padded_cols), dtype=torch.bfloat16, device=device
                    )
                    if real_cols > 0:
                        part = loader.load_tensor(
                            embed_name,
                            extent=(slice(None), slice(col0, real_col1)),
                            temporary=True,
                        )
                        embedding[:, :real_cols].copy_(part)
                        del part
                embedding_sharded = True
                tree.model.language_model.embed_tokens.weight = torch.nn.Parameter(embedding, requires_grad=False)
            else:
                embedding = loader.load_tensor(embed_name)
                tree.model.language_model.embed_tokens.weight = torch.nn.Parameter(embedding, requires_grad=False)

            norm = loader.load_tensor(f"{TEXT_PREFIX}.norm.weight")
            tree.model.language_model.norm.weight = torch.nn.Parameter(norm, requires_grad=False)

            loop_gates = loader.load_loop_gates()
            for gate_module, gate_weights in zip(tree.model.language_model.loop_damp_gates, loop_gates, strict=True):
                gate_module.weight = torch.nn.Parameter(gate_weights.weight, requires_grad=False)
                gate_module.bias = torch.nn.Parameter(gate_weights.bias, requires_grad=False)

            head, draft_head = loader.load_lm_head(
                mtp=mtp,
                draft_head_quantization=resolved_draft_head,
            )
            if isinstance(head, torch.Tensor):
                tree.lm_head.weight = torch.nn.Parameter(head, requires_grad=False)
            tree.lm_head.out_features = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features

            scales = (
                loader.allocate_expert_scale_scratch()
                if use_csf and loader.needs_expert_scale_scratch(mtp=mtp)
                else None
            )
            for index in range(text.num_hidden_layers):
                layers.append(
                    LayerWeights(
                        attention=loader.load_attention(index),
                        mlp=loader.load_mlp(index, scale_scratch=scales, tiered_packer=tiered_packer),
                        input_layernorm=loader.load_tensor(f"{TEXT_PREFIX}.layers.{index}.input_layernorm.weight"),
                        post_attention_layernorm=loader.load_tensor(
                            f"{TEXT_PREFIX}.layers.{index}.post_attention_layernorm.weight"
                        ),
                    )
                )
            draft = loader.load_mtp(scales, draft_head=draft_head) if mtp else None

        dflash_weights = None
        draft_shard = None
        if dflash_draft is not None:
            from dataclasses import replace as _replace
            from pathlib import Path as _Path
            from hyperflare_recipes.components.dflash2_weights import DraftWeights as DFlashWeights
            from .dflash import load_dflash_config

            dflash_path = _Path(dflash_draft).resolve()
            dflash_cfg = load_dflash_config(dflash_path, text)
            config = _replace(config, draft=dflash_cfg)
            draft_shard = shard
            dflash_weights = DFlashWeights.load(
                dflash_path,
                dflash_cfg,
                device,
                draft_shard,
                progress=progress if shard.rank == 0 else None,
                online_mxfp8=False,
            )

        vision = None
        if not language_model_only:
            from .vision import VisionWeights

            with DirectWeightLoader(
                manifest,
                device,
                prefixes=("model.visual.",),
                progress=progress if shard.rank == 0 else None,
                progress_label="Load vision weights",
            ) as vision_loader:
                vision = VisionWeights.load(tree.model.visual, vision_loader, shard=shard)

        torch.cuda.synchronize(device)
        return cls(
            tree=tree,
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=tuple(layers),
            loop_gates=loop_gates,
            expert_scale_scratch=scales,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            mtp=draft,
            draft=dflash_weights,
            draft_shard=draft_shard,
            vision=vision,
            host_embedding=bool(host_embedding),
            host_embedding_owner=host_embedding_owner,
            embedding_sharded=embedding_sharded,
        )


class Glm54WeightLoader(DirectWeightLoader):
    """Direct checkpoint transfers and load-time MXFP8/NVFP4-CSF conversion for GLM-5.4.

    Head-sharded MLA projections (``q_b_proj``, absorbed ``kv_b_proj``,
    ``o_proj``), intermediate-sharded dense and shared MLPs, intermediate-sharded
    routed experts, and row-sharded ``lm_head`` partition cleanly across TP1,
    TP2, TP4, and TP8. Replicated components (low-rank attention inputs,
    full-layer indexers, routers, norms, and loop damping gates) remain whole on
    each rank.
    """

    def __init__(
        self,
        manifest: IndexedCheckpoint,
        device,
        *,
        shard: TensorParallelShard,
        prefixes=None,
        progress=None,
        mtp: bool = False,
        expert_activation: str = "a16",
        compress_expert_scales: bool = True,
        online_mxfp8: bool = True,
        draft_expert_quantization: str = "nvfp4_w4a16",
        draft_projection_quantization: str | None = "nvfp4",
        peers=None,
    ):
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)
        self.shard = shard
        self.mtp = bool(mtp)
        if expert_activation not in ("a4", "a16"):
            raise ValueError("GLM-5.4 routed experts require expert_activation in ('a4', 'a16')")
        self.expert_activation = expert_activation
        self.compress_expert_scales = bool(compress_expert_scales)
        self.online_mxfp8 = bool(online_mxfp8)
        self.draft_expert_quantization = _normalize_draft_expert_quantization(draft_expert_quantization)
        self.draft_projection_quantization = _normalize_draft_linear_quantization(
            draft_projection_quantization, name="draft_projection_quantization"
        )
        self.peers = peers
        self.shared_columns: SharedColumnReads | None = None
        self.config = Glm54Config.load(manifest.snapshot)
        text = self.config.text_config
        for key, expected in (
            ("hidden_size", 6144),
            ("vocab_size", 154880),
            ("num_hidden_layers", 78),
            ("intermediate_size", 12288),
            ("moe_intermediate_size", 2048),
            ("n_routed_experts", 256),
            ("num_experts_per_tok", 8),
            ("n_shared_experts", 1),
            ("first_k_dense_replace", 3),
            ("num_attention_heads", 64),
            ("q_lora_rank", 2048),
            ("kv_lora_rank", 512),
            ("qk_nope_head_dim", 192),
            ("qk_rope_head_dim", 64),
            ("v_head_dim", 256),
            ("index_n_heads", 32),
            ("index_head_dim", 128),
            ("loop_prelude_layers", 26),
            ("loop_layers", 28),
            ("loop_cycles", 2),
            ("loop_coda_layers", 24),
            ("loop_swa_window", 128),
        ):
            actual = getattr(text, key)
            if actual != expected:
                raise ValueError(f"GLM-5.4 {key} requires {expected}, got {actual}")

    def __exit__(self, *exc):
        shared, self.shared_columns = self.shared_columns, None
        if shared is not None:
            if exc[0] is None:
                try:
                    shared.close()
                except BaseException:
                    shared.close_local()
                    super().__exit__(*sys.exc_info())
                    raise
            else:
                try:
                    shared.close_local()
                except Exception:
                    pass
        return super().__exit__(*exc)

    def _shared_reads(self) -> SharedColumnReads | None:
        """Read column-sharded projections once per host when peer storage is available."""
        if self.peers is None or self.shard.world_size < 2:
            return None
        if self.shared_columns is None:
            group, peer_storage = self.peers
            text = self.config.text_config
            expert_cap = -(-text.n_routed_experts // self.shard.world_size) * fp4_down_staging_bytes(
                text.hidden_size, text.moe_intermediate_size, 16
            )
            dense_cap = 32 << 20
            self.shared_columns = SharedColumnReads(group, peer_storage, self.device, max(expert_cap, dense_cap))
        return self.shared_columns

    def _selected_names(self):
        text = self.config.text_config
        mtp_prefix = f"{TEXT_PREFIX}.layers.{text.num_hidden_layers}."
        selected = set()
        for name in super()._selected_names():
            if name.startswith("model.visual."):
                continue
            if not self.mtp and name.startswith(mtp_prefix):
                continue
            if name.startswith((TEXT_PREFIX + ".", "lm_head.", LOOP_GATE_PREFIX, _HF_LOOP_GATE_PREFIX)):
                selected.add(name)
        return selected

    def _layer_prefix(self, layer: int) -> str:
        max_layer = self.config.text_config.num_hidden_layers
        if type(layer) is not int or not 0 <= layer <= max_layer:
            raise ValueError(f"GLM-5.4 decoder layer must be in [0, {max_layer}], got {layer!r}")
        return f"{TEXT_PREFIX}.layers.{layer}"

    def _a4_prefill_enabled(self) -> bool:
        # Pure W4A16 precision contract: retain BF16 activations in both prefill and decode.
        return False

    def _convert_bf16_linear(self, weight: torch.Tensor, *, mode: str | None) -> object:
        """Convert a temporary BF16 projection to MXFP8 or NVFP4 when requested."""
        if mode is None:
            return weight
        if mode == "mxfp8":
            return quantize_bf16_linear_as_mxfp8(weight, retain_scale_rows=False)
        if mode == "nvfp4":
            from hyperflare_recipes.components.vocabulary import nvfp4_draft_projection

            return nvfp4_draft_projection(weight)
        raise ValueError(f"unsupported linear conversion mode: {mode!r}")

    def _load_projection(
        self,
        prefix: str,
        *,
        rows: tuple[int, int] | None = None,
        columns: tuple[int, int] | None = None,
        padded_rows: int | None = None,
        padded_columns: int | None = None,
        convert: str | None = None,
    ) -> object:
        fmt = self.linear_format(prefix)
        will_convert = convert is not None and fmt == "bfloat16"
        loaded = self.load_linear(
            prefix,
            rows=rows,
            columns=columns,
            padded_rows=padded_rows,
            padded_columns=padded_columns,
            temporary=will_convert,
        )
        if not will_convert:
            return loaded
        result = self._convert_bf16_linear(loaded, mode=convert)
        del loaded
        return result

    def _load_projection_group(
        self,
        prefixes: Sequence[str],
        *,
        row_ranges: Sequence[tuple[int, int] | None] | None = None,
        column_range: tuple[int, int] | None = None,
        padded_rows: int | None = None,
        padded_columns: int | None = None,
        convert: str | None = None,
    ) -> object:
        prefixes = tuple(prefixes)
        will_convert = convert is not None and all(self.linear_format(p) == "bfloat16" for p in prefixes)
        loaded = self.load_linear_group(
            prefixes,
            row_ranges=row_ranges,
            column_range=column_range,
            padded_rows=padded_rows,
            padded_columns=padded_columns,
            temporary=will_convert,
        )
        if not will_convert:
            return loaded
        result = self._convert_bf16_linear(loaded, mode=convert)
        del loaded
        return result

    def load_loop_gates(self) -> tuple[LoopGateWeights, ...]:
        """Load per-cycle loop damping gates (``loop_region_gate_1_{0,1}.{weight,bias}``)."""
        import torch

        text = self.config.text_config
        gates = []
        for cycle in range(text.loop_cycles):
            native_prefix = f"{LOOP_GATE_PREFIX}{cycle}"
            hf_prefix = f"{_HF_LOOP_GATE_PREFIX}{cycle}"
            if f"{native_prefix}.weight" in self._sources:
                prefix = native_prefix
            elif f"{hf_prefix}.weight" in self._sources:
                prefix = hf_prefix
            else:
                raise ValueError(
                    f"missing GLM-5.4 loop damping gate for cycle {cycle} "
                    f"(expected {native_prefix}.weight or {hf_prefix}.weight)"
                )
            weight = self.load_tensor(f"{prefix}.weight")
            bias = self.load_tensor(f"{prefix}.bias")
            if weight.shape != (1, text.hidden_size) or weight.dtype != torch.bfloat16:
                raise ValueError(
                    f"{prefix}.weight: expected BF16 [1, {text.hidden_size}], "
                    f"got {tuple(weight.shape)} {weight.dtype}"
                )
            if bias.shape != (1,) or bias.dtype != torch.bfloat16:
                raise ValueError(f"{prefix}.bias: expected BF16 [1], got {tuple(bias.shape)} {bias.dtype}")
            gates.append(LoopGateWeights(weight=weight, bias=bias))
        return tuple(gates)

    def load_lm_head(
        self,
        *,
        mtp: bool = False,
        draft_head_quantization: str | None = None,
    ) -> tuple[object, object | None]:
        """Load padded vocabulary-sharded ``lm_head`` and optional quantized draft head.

        Uses 64-row-aligned padded partitions so TP8 (19,392 rows per rank,
        256 zero tail rows on rank 7) aligns with MXFP8 and NVFP4 kernels
        while TP1/TP2/TP4 remain exact with zero padding.
        """
        text = self.config.text_config
        rows = self.shard.padded_partition(text.vocab_size, alignment=64)
        fmt = self.linear_format("lm_head")
        if fmt != "bfloat16":
            head = self.load_linear("lm_head", rows=rows)
            draft_head = None
            if mtp and draft_head_quantization == "nvfp4":
                from hyperflare_recipes.components.vocabulary import nvfp4_draft_projection

                draft_head = nvfp4_draft_projection(head)
            return head, draft_head

        # Build the NVFP4 draft head directly from the BF16 shard before converting
        # the target head to MXFP8 so proposal weights avoid double quantization.
        head_bf16 = self.load_padded_tensor("lm_head.weight", rows=rows, temporary=self.online_mxfp8)
        draft_head = None
        if mtp:
            if draft_head_quantization == "nvfp4":
                from hyperflare_recipes.components.vocabulary import nvfp4_draft_head

                draft_head = nvfp4_draft_head(head_bf16)
            elif draft_head_quantization == "mxfp8" and not self.online_mxfp8:
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head

                draft_head = mxfp8_draft_head(head_bf16)
        if self.online_mxfp8:
            head = quantize_bf16_linear_as_mxfp8(head_bf16, retain_scale_rows=False, rows_per_chunk=1024)
            del head_bf16
        else:
            head = head_bf16
        return head, draft_head

    def load_attention(self, layer: int, *, projection_conversion: str | None = ...) -> dict[str, object]:
        """Load one physical or MTP layer's MLA projections and optional full DSA indexer."""
        import torch

        text = self.config.text_config
        prefix = self._layer_prefix(layer) + ".self_attn"
        convert = (
            ("mxfp8" if self.online_mxfp8 else None)
            if projection_conversion is ...
            else projection_conversion
        )
        h0, h1, local_heads = attention_head_partition(self.shard, text.num_attention_heads)
        actual_heads = h1 - h0
        padded_heads = actual_heads < local_heads
        q_rows = (h0 * text.qk_head_dim, h1 * text.qk_head_dim)
        v_cols = (h0 * text.v_head_dim, h1 * text.v_head_dim)
        kv_head_width = text.qk_nope_head_dim + text.v_head_dim
        kv_rows = (h0 * kv_head_width, h1 * kv_head_width)

        full_indexer = is_full_indexer_layer(self.config, layer)
        merge_qkv_wk = (
            full_indexer
            and not convert
            and self.linear_format(f"{prefix}.q_a_proj") == "bfloat16"
            and self.linear_format(f"{prefix}.kv_a_proj_with_mqa") == "bfloat16"
            and self.linear_format(f"{prefix}.indexer.wk") == "bfloat16"
        )
        qkv_group = (
            (f"{prefix}.q_a_proj", f"{prefix}.kv_a_proj_with_mqa", f"{prefix}.indexer.wk")
            if merge_qkv_wk
            else (f"{prefix}.q_a_proj", f"{prefix}.kv_a_proj_with_mqa")
        )
        result: dict[str, object] = {
            "qkv_a_proj": self._load_projection_group(
                qkv_group,
                convert=convert,
            ),
            "q_b_proj": self._load_projection(
                f"{prefix}.q_b_proj",
                rows=q_rows,
                padded_rows=local_heads * text.qk_head_dim if padded_heads else None,
                convert=convert,
            ),
            "o_proj": self._load_projection(
                f"{prefix}.o_proj",
                columns=v_cols,
                padded_columns=local_heads * text.v_head_dim if padded_heads else None,
                convert=convert,
            ),
            "q_a_layernorm.weight": self.load_tensor(f"{prefix}.q_a_layernorm.weight"),
            "kv_a_layernorm.weight": self.load_tensor(f"{prefix}.kv_a_layernorm.weight"),
        }
        # Absorbed kv_b_proj stays BF16 as [local_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank].
        if self.linear_format(f"{prefix}.kv_b_proj") != "bfloat16":
            raise ValueError(f"{prefix}.kv_b_proj: GLM-5.4 MLA absorption requires BF16 weights")
        expected_kv_shape = (local_heads * kv_head_width, text.kv_lora_rank)
        if padded_heads:
            kv_source = self._sources[f"{prefix}.kv_b_proj.weight"]
            if kv_source.dtype != torch.bfloat16:
                raise ValueError(f"{prefix}.kv_b_proj.weight: expected BF16, got {kv_source.dtype}")
            kv_b = persistent_zeros(expected_kv_shape, dtype=torch.bfloat16, device=self.device)
            self._copy(kv_b[: actual_heads * kv_head_width], kv_source[slice(*kv_rows)])
            self._session.flush()
        else:
            kv_b = self.load_tensor(f"{prefix}.kv_b_proj.weight", extent=slice(*kv_rows))
        if kv_b.shape != expected_kv_shape or kv_b.dtype != torch.bfloat16:
            raise ValueError(
                f"{prefix}.kv_b_proj.weight: expected BF16 {expected_kv_shape}, "
                f"got {tuple(kv_b.shape)} {kv_b.dtype}"
            )
        result["kv_b_proj"] = kv_b.view(local_heads, kv_head_width, text.kv_lora_rank)

        if full_indexer:
            if merge_qkv_wk:
                qkv_t = result["qkv_a_proj"]
                assert isinstance(qkv_t, torch.Tensor)
                wk_view = qkv_t[qkv_t.shape[0] - text.index_head_dim :]
                if wk_view.shape != (text.index_head_dim, text.hidden_size) or wk_view.dtype != torch.bfloat16:
                    raise ValueError(
                        f"{prefix}.indexer.wk merged view mismatch: got {tuple(wk_view.shape)} {wk_view.dtype}"
                    )
                result["indexer.wk"] = wk_view
            idx_specs = (
                (
                    ("indexer.wq_b", (text.index_n_heads * text.index_head_dim, text.q_lora_rank)),
                    ("indexer.weights_proj", (text.index_n_heads, text.hidden_size)),
                )
                if merge_qkv_wk
                else (
                    ("indexer.wk", (text.index_head_dim, text.hidden_size)),
                    ("indexer.wq_b", (text.index_n_heads * text.index_head_dim, text.q_lora_rank)),
                    ("indexer.weights_proj", (text.index_n_heads, text.hidden_size)),
                )
            )
            for key, expected_shape in idx_specs:
                weight = self.load_tensor(f"{prefix}.{key}.weight")
                if weight.shape != expected_shape or weight.dtype != torch.bfloat16:
                    raise ValueError(
                        f"{prefix}.{key}.weight: expected BF16 {expected_shape}, "
                        f"got {tuple(weight.shape)} {weight.dtype}"
                    )
                result[key] = weight
            for suffix in ("weight", "bias"):
                param_name = f"{prefix}.indexer.k_norm.{suffix}"
                # GLM-5.4 runs indexer k_norm in FP32 with eps=1e-6.
                tensor = self.load_tensor(param_name, dtype=torch.float32)
                if tensor.shape != (text.index_head_dim,):
                    raise ValueError(
                        f"{param_name}: expected shape ({text.index_head_dim},), got {tuple(tensor.shape)}"
                    )
                result[f"indexer.k_norm.{suffix}"] = tensor
        return result

    def _expert_format(self, prefix: str, expert_ids: tuple[int, ...]) -> tuple[str, str]:
        """Resolve expert quantization from either group-level or per-projection checkpoint metadata."""
        from ignition.preparation.quantization import expert_format

        if prefix in self.quantization:
            return expert_format(self.quantization, prefix)
        member_keys = tuple(f"{prefix}.{i}.{proj}" for i in expert_ids for proj in _EXPERT_PROJECTIONS)
        present = [key for key in member_keys if key in self.quantization]
        if len(present) == len(member_keys):
            formats = {expert_format(self.quantization, key) for key in present}
            if len(formats) != 1:
                raise ValueError(f"{prefix}: routed experts disagree on quantization format: {sorted(formats)}")
            return formats.pop()
        if present:
            raise ValueError(
                f"{prefix}: incomplete expert quantization metadata ({len(present)} of {len(member_keys)} projections)"
            )
        if (
            f"{prefix}.gate_up_proj" in self._sources
            and f"{prefix}.down_proj" in self._sources
        ) or all(f"{prefix}.{proj}.weight" in self._sources for proj in _EXPERT_PROJECTIONS) or all(
            f"{prefix}.{i}.{proj}.weight" in self._sources for i in expert_ids for proj in _EXPERT_PROJECTIONS
        ):
            return "bfloat16", "bf16"
        raise ValueError(f"{prefix}: missing routed-expert weights or quantization metadata")

    def needs_expert_scale_scratch(self, *, mtp: bool = False) -> bool:
        """Return True when any target routed layer or MTP layer will retain NVFP4 CSF scales."""
        if not self.compress_expert_scales:
            return False
        text = self.config.text_config
        first_moe = text.first_k_dense_replace
        if first_moe < text.num_hidden_layers:
            return True
        return bool(mtp and self.draft_expert_quantization == "nvfp4_w4a16")

    def allocate_expert_scale_scratch(self, expert_count: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        text = self.config.text_config
        count = text.n_routed_experts if expert_count is None else expert_count
        return allocate_expert_scale_scratch(
            self.device,
            shard=self.shard,
            expert_count=count,
            hidden_size=text.hidden_size,
            intermediate_size=text.moe_intermediate_size,
        )

    def load_mlp(
        self,
        layer: int,
        *,
        scale_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
        tiered_packer=None,
        projection_conversion: str | None = ...,
        draft: bool = False,
    ) -> MLPWeights | MoEWeights:
        """Load dense MLP (layers 0..2) or shared + routed MoE (layers 3..78)."""
        import torch

        text = self.config.text_config
        prefix = self._layer_prefix(layer) + ".mlp"
        convert = (
            ("mxfp8" if self.online_mxfp8 else None)
            if projection_conversion is ...
            else projection_conversion
        )
        if layer < text.first_k_dense_replace:
            d0, d1, local_dense = dense_intermediate_partition(self.shard, text.intermediate_size)
            extent = (d0, d1)
            pad_dense = local_dense if (d1 - d0) < local_dense else None
            gate_up = self._load_projection_group(
                (f"{prefix}.gate_proj", f"{prefix}.up_proj"),
                row_ranges=(extent, extent),
                padded_rows=pad_dense,
                convert=convert,
            )
            down = self._load_projection(
                f"{prefix}.down_proj",
                columns=extent,
                padded_columns=pad_dense,
                convert=convert,
            )
            return MLPWeights(gate_up=gate_up, down=down)

        shared_width = text.n_shared_experts * text.moe_intermediate_size
        s0, s1, local_shared = moe_intermediate_partition(self.shard, shared_width)
        extent = (s0, s1)
        pad_shared = local_shared if (s1 - s0) < local_shared else None
        shared_prefix = prefix + ".shared_experts"
        shared = MLPWeights(
            gate_up=self._load_projection_group(
                (f"{shared_prefix}.gate_proj", f"{shared_prefix}.up_proj"),
                row_ranges=(extent, extent),
                padded_rows=pad_shared,
                convert=convert,
            ),
            down=self._load_projection(
                f"{shared_prefix}.down_proj",
                columns=extent,
                padded_columns=pad_shared,
                convert=convert,
            ),
        )
        router = self.load_tensor(f"{prefix}.gate.weight")
        correction = self.load_tensor(f"{prefix}.gate.e_score_correction_bias", dtype=torch.float32)
        is_target_moe = text.first_k_dense_replace <= layer < text.num_hidden_layers
        if tiered_packer is not None and is_target_moe and not draft:
            experts = tiered_packer.load_or_ingest(
                layer - text.first_k_dense_replace,
                lambda: self.load_experts(
                    layer,
                    scale_scratch=scale_scratch,
                    draft=False,
                    use_shared_columns=False,
                ),
                device=self.device,
            )
        else:
            experts = self.load_experts(layer, scale_scratch=scale_scratch, draft=draft)

        fmt, mode = self._expert_format(prefix + ".experts", (0,))
        experts_a4_prefill = bool(
            not draft and fmt in ("nvfp4", "nvfp4_csf") and mode == "a4" and self._a4_prefill_enabled()
        )
        return MoEWeights(
            router=router,
            correction=correction,
            experts=experts,
            shared=shared,
            experts_a4_prefill=experts_a4_prefill,
        )

    def _load_per_expert_bf16_as_nvfp4(
        self,
        prefix: str,
        *,
        ids: tuple[int, ...],
        intermediate_range: tuple[int, int],
        scale_scratch: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> PreparedExperts:
        """Quantize per-expert BF16 weights into NVFP4 W4A16 (optionally with CSF scales)."""
        import torch
        from b12x.moe import fused_moe as moe
        from flashinfer import fp4_quantize
        from hyperflare_recipes.components.sm103 import is_sm103
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        text = self.config.text_config
        hidden_size = text.hidden_size
        intermediate_size = text.moe_intermediate_size
        if f"{prefix}.gate_up_proj" in self._sources or f"{prefix}.up_proj.weight" in self._sources:
            use_csf = self.compress_expert_scales and scale_scratch is not None and not is_sm103(self.device)
            return self.load_bf16_experts_as_nvfp4(
                prefix,
                num_experts=text.n_routed_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                intermediate_range=intermediate_range,
                scale_compression="csf" if use_csf else None,
                scale_scratch=scale_scratch if use_csf else None,
                expert_ids=ids,
            )

        sm103 = is_sm103(self.device)
        use_csf = self.compress_expert_scales and scale_scratch is not None and not sm103
        scale_compression = "csf" if use_csf else None
        first, last = _aligned_range(intermediate_range, intermediate_size, 16)
        local = last - first
        padded = (local + 127) // 128 * 128
        count = len(ids)

        if not sm103:
            plan = moe.plan_weights(
                source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
                activation=moe.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16),
                geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden_size, intermediate_size=padded),
                constraints=moe.WeightPlanConstraints(scale_compression=scale_compression),
            )
            scale_persistent = scale_compression is None and plan.prepared_format.packing.value == "source_native"
        else:
            plan = None
            scale_persistent = False

        w13 = persistent_empty((count, 2 * padded, hidden_size // 2), dtype=torch.uint8, device=self.device)
        w2 = persistent_empty((count, hidden_size, padded // 2), dtype=torch.uint8, device=self.device)
        scale_empty = persistent_empty if scale_persistent else torch.empty
        s13 = scale_empty((count, 2 * padded, hidden_size // 16), dtype=torch.float8_e4m3fn, device=self.device)
        s2 = scale_empty((count, hidden_size, padded // 16), dtype=torch.float8_e4m3fn, device=self.device)
        g13 = scale_empty((count,), dtype=torch.float32, device=self.device)
        g2 = scale_empty((count,), dtype=torch.float32, device=self.device)

        up_gate = torch.zeros((2 * padded, hidden_size), dtype=torch.bfloat16, device=self.device)
        down = torch.zeros((hidden_size, padded), dtype=torch.bfloat16, device=self.device)
        down_stage = torch.empty((hidden_size, local), dtype=torch.bfloat16, device=self.device)
        stream = torch.cuda.current_stream(self.device)
        stream.synchronize()

        for out_index, expert in enumerate(ids):
            up_src = self._sources[f"{prefix}.{expert}.up_proj.weight"]
            gate_src = self._sources[f"{prefix}.{expert}.gate_proj.weight"]
            down_src = self._sources[f"{prefix}.{expert}.down_proj.weight"]
            for src, expected_shape, tag in (
                (up_src, (intermediate_size, hidden_size), "up_proj"),
                (gate_src, (intermediate_size, hidden_size), "gate_proj"),
                (down_src, (hidden_size, intermediate_size), "down_proj"),
            ):
                if src.dtype != torch.bfloat16 or tuple(src.shape) != expected_shape:
                    raise ValueError(
                        f"{prefix}.{expert}.{tag}.weight: expected BF16 {expected_shape}, "
                        f"got {tuple(src.shape)} {src.dtype}"
                    )
            self._copy(up_gate[:local], up_src[first:last])
            self._copy(up_gate[padded : padded + local], gate_src[first:last])
            self._copy(down_stage, down_src[:, first:last])
            self._session.flush()
            down[:, :local].copy_(down_stage)
            for source, values, scales, gains in ((up_gate, w13, s13, g13), (down, w2, s2, g2)):
                amax = source.abs().amax().float()
                if not bool(torch.isfinite(amax)):
                    raise ValueError(f"{prefix}.{expert}: contains nonfinite BF16 weights")
                gain = torch.where(amax > 0, (amax / (448.0 * 6.0)).clamp_min(torch.finfo(torch.float32).tiny), 1.0)
                packed, blocks = fp4_quantize(
                    source,
                    gain.reciprocal().reshape(1),
                    sf_vec_size=16,
                    sf_use_ue8m0=False,
                    is_sf_swizzled_layout=not sm103,
                    nvfp4_4over6=None,
                )
                values[out_index].copy_(packed)
                scales[out_index].copy_(blocks.view(torch.float8_e4m3fn))
                gains[out_index].copy_(gain)
            stream.synchronize()

        del up_gate, down, down_stage, packed, blocks
        for tensor in (w13, w2, s13, s2, g13, g2):
            record_numeric_tensor(tensor)

        if sm103:
            from hyperflare_recipes.components.moe_sm103 import prepare_cute_w4a16_experts

            return prepare_cute_w4a16_experts(w13, s13.view(torch.uint8), w2, s2.view(torch.uint8), g13.cpu(), g2.cpu())

        return prepare_experts_weights(
            plan=plan,
            weights=moe.PackedWeights(
                w13=w13,
                w2=w2,
                w13_block_scales=s13,
                w2_block_scales=s2,
                w13_global_scales=g13,
                w2_global_scales=g2,
            ),
            scale_scratch=scale_scratch if use_csf else None,
            allocate=persistent_empty,
        )

    def _load_bf16_experts(
        self,
        prefix: str,
        *,
        ids: tuple[int, ...],
        intermediate_range: tuple[int, int],
        padded_intermediate_size: int | None = None,
    ) -> BF16ExpertWeights:
        """Load checkpoint-exact BF16 routed experts in ``[gate, up]`` order for ``PreparedBF16Experts``."""
        import torch

        text = self.config.text_config
        hidden_size = text.hidden_size
        intermediate_size = text.moe_intermediate_size
        first, last = _aligned_range(intermediate_range, intermediate_size, 16)
        actual_local = last - first
        local = actual_local if padded_intermediate_size is None else int(padded_intermediate_size)
        if local < actual_local or local % 16:
            raise ValueError(
                f"BF16 expert padded_intermediate_size ({local}) must be 16-aligned and >= {actual_local}"
            )
        count = len(ids)

        padded = local > actual_local
        alloc = persistent_zeros if padded else persistent_empty
        gate_up = alloc((count, 2 * local, hidden_size), dtype=torch.bfloat16, device=self.device)
        down = alloc((count, hidden_size, local), dtype=torch.bfloat16, device=self.device)
        down_stage = (
            torch.empty((count, hidden_size, actual_local), dtype=torch.bfloat16, device=self.device)
            if padded else None
        )
        fused_gu = self._sources.get(f"{prefix}.gate_up_proj")
        fused_dn = self._sources.get(f"{prefix}.down_proj")
        if fused_gu is not None and fused_dn is not None:
            for out_index, expert in enumerate(ids):
                self._copy(gate_up[out_index, :actual_local], fused_gu[expert, first:last])
                self._copy(
                    gate_up[out_index, local : local + actual_local],
                    fused_gu[expert, intermediate_size + first : intermediate_size + last],
                )
                self._copy(
                    down_stage[out_index] if padded else down[out_index],
                    fused_dn[expert, :, first:last],
                    numeric=not padded,
                )
        else:
            for out_index, expert in enumerate(ids):
                gate_src = self._sources[f"{prefix}.{expert}.gate_proj.weight"]
                up_src = self._sources[f"{prefix}.{expert}.up_proj.weight"]
                down_src = self._sources[f"{prefix}.{expert}.down_proj.weight"]
                self._copy(gate_up[out_index, :actual_local], gate_src[first:last])
                self._copy(gate_up[out_index, local : local + actual_local], up_src[first:last])
                self._copy(
                    down_stage[out_index] if padded else down[out_index],
                    down_src[:, first:last],
                    numeric=not padded,
                )
        self._session.flush()
        if down_stage is not None:
            from ignition.preparation.tensor_metadata import record_numeric_tensor

            down[:, :, :actual_local].copy_(down_stage)
            del down_stage
            record_numeric_tensor(gate_up)
            record_numeric_tensor(down)
        return BF16ExpertWeights(gate_up=gate_up, down=down)

    def load_experts(
        self,
        layer: int,
        *,
        expert_ids: Sequence[int] | None = None,
        scale_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
        draft: bool = False,
        use_shared_columns: bool = True,
    ):
        """Load one MoE layer's routed experts with optional load-time CSF scale compression."""
        text = self.config.text_config
        if layer < text.first_k_dense_replace:
            raise ValueError(f"GLM-5.4 routed experts begin at layer {text.first_k_dense_replace}")
        prefix = self._layer_prefix(layer) + ".mlp.experts"
        ids = tuple(range(text.n_routed_experts)) if expert_ids is None else tuple(expert_ids)
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(type(i) is not int or not 0 <= i < text.n_routed_experts for i in ids)
        ):
            raise ValueError(f"GLM-5.4 expert IDs must be distinct integers in [0, {text.n_routed_experts})")

        m0, m1, local_moe = moe_intermediate_partition(self.shard, text.moe_intermediate_size)
        extent = (m0, m1)
        pad_moe = local_moe if (m1 - m0) < local_moe else None
        fmt, mode = self._expert_format(prefix, ids)

        if fmt == "bfloat16":
            if draft and self.draft_expert_quantization == "bf16":
                return self._load_bf16_experts(
                    prefix, ids=ids, intermediate_range=extent, padded_intermediate_size=pad_moe
                )
            if not draft:
                return self._load_bf16_experts(
                    prefix, ids=ids, intermediate_range=extent, padded_intermediate_size=pad_moe
                )
            return self._load_per_expert_bf16_as_nvfp4(
                prefix,
                ids=ids,
                intermediate_range=extent,
                scale_scratch=scale_scratch,
            )

        prefixes = tuple(f"{prefix}.{i}" for i in ids)
        if fmt == "mxfp8":
            return self.load_mxfp8_experts(
                prefixes,
                hidden_size=text.hidden_size,
                intermediate_size=text.moe_intermediate_size,
                intermediate_range=extent,
            )
        if fmt == "nvfp4_csf":
            return self.load_nvfp4_experts(
                prefixes,
                hidden_size=text.hidden_size,
                intermediate_size=text.moe_intermediate_size,
                intermediate_range=extent,
                padded_intermediate_size=pad_moe,
                scale_vectors=_expert_scales(self._sources, prefixes),
                scale_scratch=scale_scratch,
                activation_mode=self.expert_activation,
                a4_prefill=bool(self._a4_prefill_enabled()),
            )

        from hyperflare_recipes.components.sm103 import is_sm103

        sm103 = is_sm103(self.device)
        use_csf = self.compress_expert_scales and scale_scratch is not None and not sm103
        a4_prefill = bool(mode == "a4" and self._a4_prefill_enabled())
        activation_mode = self.expert_activation if mode == "a4" else mode
        return self.load_fp4_experts(
            prefixes,
            hidden_size=text.hidden_size,
            intermediate_size=text.moe_intermediate_size,
            format=fmt,
            activation_mode=activation_mode,
            intermediate_range=extent,
            padded_intermediate_size=pad_moe,
            scale_vectors=_expert_scales(self._sources, prefixes) if fmt == "nvfp4" else None,
            scale_compression="csf" if use_csf else None,
            scale_scratch=scale_scratch if use_csf else None,
            shared_columns=self._shared_reads() if use_shared_columns else None,
            a4_prefill=a4_prefill,
        )

    def load_mtp(
        self,
        scale_scratch: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        draft_head: object | None = None,
    ) -> MTPWeights:
        """Load MTP layer 78 with configured draft expert, projection, and head quantization."""
        mtp_layer = self.config.text_config.num_hidden_layers
        prefix = self._layer_prefix(mtp_layer)
        proj_mode = self.draft_projection_quantization
        attention = self.load_attention(mtp_layer, projection_conversion=proj_mode)
        mlp = self.load_mlp(
            mtp_layer,
            scale_scratch=scale_scratch,
            projection_conversion=proj_mode,
            draft=True,
        )
        tensors: dict[str, object] = {
            "eh_proj": self._load_projection(f"{prefix}.eh_proj", convert=proj_mode),
        }
        for name in ("enorm", "hnorm", "input_layernorm", "post_attention_layernorm", "shared_head.norm"):
            tensors[name] = self.load_tensor(f"{prefix}.{name}.weight")
        return MTPWeights(
            attention=attention,
            mlp=mlp,
            tensors=tensors,
            draft_head=draft_head,
        )


def _expert_scales(sources, prefixes: Sequence[str]):
    import torch

    if prefixes and f"{prefixes[0]}.up_proj.weight_global_scale" in sources:
        # Inferact / compressed-tensors NVFP4 convention: both weight_global_scale
        # and input_global_scale store reciprocal global scales (448*6 / amax).
        # b12x expects (w13_mult, w2_mult, a1_recip, a2_recip), so invert only wgs
        # in FP64 -> FP32 and pass input_global_scale directly without re-inverting.
        w13, w2, a1, a2 = [], [], [], []
        for prefix in prefixes:
            values = {}
            for projection in ("gate_proj", "up_proj", "down_proj"):
                for suffix in ("weight_global_scale", "input_global_scale"):
                    name = f"{prefix}.{projection}.{suffix}"
                    value = sources[name]
                    if (
                        value.device.type != "cpu"
                        or value.dtype != torch.float32
                        or value.numel() != 1
                        or not isfinite(value.item())
                        or value.item() <= 0.0
                    ):
                        raise ValueError(f"{name}: expected a finite positive CPU FP32 scalar")
                    values[projection, suffix] = float(value.item())
            if values["gate_proj", "weight_global_scale"] != values["up_proj", "weight_global_scale"]:
                raise ValueError(f"{prefix}: gate_proj and up_proj weight_global_scale differ")
            w13.append(1.0 / values["up_proj", "weight_global_scale"])
            w2.append(1.0 / values["down_proj", "weight_global_scale"])
            a1.append(min(values["gate_proj", "input_global_scale"], values["up_proj", "input_global_scale"]))
            a2.append(values["down_proj", "input_global_scale"])
        return (
            torch.tensor(w13, dtype=torch.float64).to(torch.float32),
            torch.tensor(w2, dtype=torch.float64).to(torch.float32),
            torch.tensor(a1, dtype=torch.float32),
            torch.tensor(a2, dtype=torch.float32),
        )

    w13, w2, a1, a2 = [], [], [], []
    for prefix in prefixes:
        values = {}
        for projection in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight_scale_2", "input_scale"):
                name = f"{prefix}.{projection}.{suffix}"
                value = sources[name]
                if (
                    value.device.type != "cpu"
                    or value.dtype != torch.float32
                    or value.numel() != 1
                    or not isfinite(value.item())
                    or value.item() <= 0.0
                ):
                    raise ValueError(f"{name}: expected a finite positive CPU FP32 scalar")
                values[projection, suffix] = value.item()
        if values["gate_proj", "weight_scale_2"] != values["up_proj", "weight_scale_2"]:
            raise ValueError(f"{prefix}: gate_proj and up_proj weight_scale_2 differ")
        w13.append(values["up_proj", "weight_scale_2"])
        w2.append(values["down_proj", "weight_scale_2"])
        a1.append(max(values["gate_proj", "input_scale"], values["up_proj", "input_scale"]))
        a2.append(values["down_proj", "input_scale"])
    return (
        torch.tensor(w13, dtype=torch.float32),
        torch.tensor(w2, dtype=torch.float32),
        torch.tensor(a1, dtype=torch.float32).reciprocal(),
        torch.tensor(a2, dtype=torch.float32).reciprocal(),
    )
