# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact-checkpoint decoder weight ownership and canonical module parameters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import weakref

import torch

from hyperflare_recipes.components.moe import slice_valid_tokens
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.planning import SUPPORTED_ARCHITECTURES, SUPPORTED_CAPABILITIES
from hyperflare_recipes.recipes.qwen38.checkpoint import CheckpointManifest
from ignition.preparation.host_memory import device_memory_info
from ignition.preparation.persistent import allocated_tensor_bytes
from .checkpoint_schema import TEXT_PREFIX
from ignition.preparation.scratch import ScratchArena

from .geometry import QWEN38_GEOMETRY, QwenGeometry
from .hyperconnection import packed_down_projection, hyperconnection_extents
from .model import create_model_tree
from .moe import QwenMoeWeights
from .vision import VisionWeights
from hyperflare_recipes.components.steering import gather_token_steering_scale
from .weights import QwenWeightLoader, allocate_expert_scale_scratch, excluded_weight_components
from .steering import SteeringSidecar, steer_attention
from ignition.preparation.rebuild_manifest import weight_container


@weight_container(('attention', 'moe'))
@dataclass(frozen=True)
class DecoderLayerWeights:
    attention: dict[str, object]
    moe: QwenMoeWeights


@dataclass(frozen=True)
class DecoderAuxiliary:
    residual: torch.Tensor
    draft_features: torch.Tensor | None


torch.utils._pytree.register_dataclass(DecoderAuxiliary)


class PreparedDecoderForward:
    def __init__(self, decoder):
        self.decoder = decoder
        self.compilation_variant = "grammar" if getattr(decoder, "grammar_delivery", None) is not None else "shared"

    def _compiled_stages_with_pre_begin(self, pre_begin=None):
        from .staged import build_decoder_stages

        return build_decoder_stages(
            self.decoder,
            pre_begin=pre_begin,
            variant=getattr(self, "compilation_variant", "shared"),
        )

    def compiled_stages(self):
        return self._compiled_stages_with_pre_begin()

    def __call__(self):
        decoder = self.decoder
        errors = None if decoder.embedding_injection is None else decoder.embedding_injection.validate()
        runtime = decoder.state.begin_runtime()
        gd = getattr(decoder, "grammar_delivery", None)
        if gd is not None:
            from ignition.components.grammar_delivery import publish_single_token_grammar_proposals

            inputs = decoder.state.inputs
            rows = decoder.state.rows
            publish_single_token_grammar_proposals(
                decoder.state.requests,
                inputs.row_slot_ids[:rows],
                inputs.row_generations[:rows],
                inputs.live_rows,
                decoder._submission_sequence,
                grammar_delivery=gd,
            )
        runtime.injection_errors = errors
        decoder(runtime)


@dataclass(frozen=True)
class ModelWeights:
    """Own the canonical tree and every packed GPU weight used by its recipes.

    Canonical quantized Linear and expert parameters remain on meta storage;
    their prepared replacements own the checkpoint's packed representations.
    PLE table ownership is separate because those tables reside in mapped host
    memory. Expert layers expand their CSF block scales once at load unless
    ``expert_scale_compression='csf'`` retains compressed scales with
    shared per-layer scratch.
    """

    tree: torch.nn.Module
    layers: tuple[DecoderLayerWeights, ...]
    vision: VisionWeights | None
    allocated_bytes: int
    shard: TensorParallelShard = TensorParallelShard(0, 1)
    geometry: QwenGeometry = QWEN38_GEOMETRY
    steering: SteeringSidecar | None = None
    lm_head: object | None = None
    dense_activation_mode: str = "auto"

    @property
    def target_lm_head(self):
        return self.tree.lm_head.weight if self.lm_head is None else self.lm_head

    @classmethod
    def load(cls, manifest: CheckpointManifest, device: torch.device,
             *, progress: Callable[[str], None] | None = None,
             shard: TensorParallelShard = TensorParallelShard(0, 1),
             shard_hyperconnections: bool = False, force_moe_decode_a16: bool = False,
             moe_prefill_activation: str | None = None,
             force_dense_a16: bool = False,
             expert_scale_compression: str | None = None,
             tiered_packer=None, include_replicated_row_shard: bool | None = None,
             steering_sidecar: str | None = None,
             online_mxfp8: bool = False,
             target_head_quantization: str | None = None,
             language_model_only: bool = False) -> ModelWeights:
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("model weights require a CUDA device")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        capability = torch.cuda.get_device_capability(device)
        if capability not in SUPPORTED_CAPABILITIES:
            raise ValueError(f"the Qwen recipe requires {SUPPORTED_ARCHITECTURES}")
        if force_moe_decode_a16 and capability not in ((12, 0), (12, 1)):
            raise ValueError("force_moe_decode_a16 requires SM120/121 packed NVFP4 experts")
        if force_dense_a16 and capability not in ((12, 0), (12, 1)):
            raise ValueError("force_dense_a16 requires SM120/121 GPUs")
        if expert_scale_compression is not None:
            if capability not in ((12, 0), (12, 1)):
                raise ValueError("expert_scale_compression requires SM120/121 GPUs")
        free_bytes, _ = device_memory_info(device)
        excluded = excluded_weight_components(language_model_only=language_model_only)
        stored = sum(tensor.nbytes for tensor in manifest.tensors.values()
                     if tensor.component not in excluded)
        if tiered_packer is not None:
            # Routed experts stream one layer at a time to external extent segments; only resident
            # dense, attention, and embedding weights plus one layer of transient staging occupy VRAM.
            required_bytes = 16 << 30
        else:
            required_bytes = stored // shard.world_size + (8 << 30)
        # Additional layouts, state, graph memory, and cache pages are planned separately.
        if free_bytes < required_bytes:
            raise MemoryError(f"model weight loading requires at least {required_bytes} free CUDA bytes; found {free_bytes}")
        g = manifest.geometry
        tree = create_model_tree(manifest)
        before = allocated_tensor_bytes(device)
        load_replicated_row_shard = (
            not shard_hyperconnections
            if include_replicated_row_shard is None
            else (bool(include_replicated_row_shard) and not shard_hyperconnections)
        )
        layers = []
        with QwenWeightLoader(manifest, device, progress=progress, shard=shard,
                              force_moe_decode_a16=force_moe_decode_a16,
                              **({"moe_prefill_activation": moe_prefill_activation}
                                 if moe_prefill_activation is not None else {}),
                              expert_scale_compression=expert_scale_compression,
                              online_mxfp8=online_mxfp8,
                              language_model_only=language_model_only) as loader:
            if force_moe_decode_a16 or tiered_packer is not None:
                from .weights import (
                    has_force_moe_decode_a16_routed_experts,
                    require_uniform_decoder_routed_experts,
                )

                if force_moe_decode_a16 and not has_force_moe_decode_a16_routed_experts(
                    loader.quantization, loader.geometry, manifest.tensors
                ):
                    raise ValueError(
                        "force_moe_decode_a16 requires at least one calibrated W4A4 NVFP4 or "
                        "calibrated W4A16_NVFP4 routed-expert layer; checkpoint has none"
                    )
                if tiered_packer is not None:
                    require_uniform_decoder_routed_experts(loader.quantization, loader.geometry)
            scale_scratch = (
                allocate_expert_scale_scratch(device, shard=shard, geometry=g)
                if expert_scale_compression == "csf"
                else None
            )
            def parameters(paths, extents=None, *, temporary=False):
                for path, value in zip(paths, loader.load_tensors(paths, extents=extents, temporary=temporary), strict=True):
                    parent, _, attribute = path.rpartition(".")
                    setattr(tree.get_submodule(parent), attribute, torch.nn.Parameter(value, requires_grad=False))

            def hyperconnection(prefix: str):
                names = ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
                if tree.get_submodule(prefix).block_inject_weight is not None:
                    names += ("block_inject_weight",)
                extents = hyperconnection_extents(shard, shard_hyperconnections, full_lowrank=g.hc_lowrank)
                packed = tree.get_submodule(prefix).block_inject_weight is not None
                for temporary in (False, True):
                    selected = tuple(name for name in names
                        if (packed and name in ("input_mix_weight_down", "block_inject_weight")) == temporary)
                    if selected:
                        parameters(tuple(f"{prefix}.{name}.weight" for name in selected),
                                   tuple(extents.get(f"{name}.weight") for name in selected), temporary=temporary)
                packed_down_projection(tree.get_submodule(prefix))

            parameters((f"{TEXT_PREFIX}.embed_tokens.weight",))
            lm_head_is_quantized = "lm_head" in (getattr(manifest, "quantized_layers", None) or ())
            head = loader.load_linear(
                "lm_head",
                rows=shard.partition(g.vocab_size),
                temporary=(online_mxfp8 or target_head_quantization is not None) and not lm_head_is_quantized,
            )
            if isinstance(head, torch.Tensor):
                tree.get_submodule("lm_head").weight = torch.nn.Parameter(head, requires_grad=False)
                packed_head = None
            else:
                packed_head = head
            hyperconnection(f"{TEXT_PREFIX}.hyper_connection_mixer")
            for layer in range(g.num_hidden_layers):
                prefix = f"{TEXT_PREFIX}.layers.{layer}"
                hyperconnection(f"{prefix}.attn_hyper_connection")
                hyperconnection(f"{prefix}.mlp_hyper_connection")
                if layer % 4 == 3:
                    attention_prefix = f"{prefix}.self_attn"
                    names = ("q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight",
                             "indexer.k_layernorm.weight")
                else:
                    attention_prefix = f"{prefix}.linear_attn"
                    names = ("A_log", "dt_bias", "conv1d.weight", "norm.weight")
                if layer % 4 == 3:
                    parameters(tuple(f"{attention_prefix}.{name}" for name in names))
                else:
                    heads = slice(*shard.partition(g.linear_num_value_heads))
                    parameters(tuple(f"{attention_prefix}.{name}" for name in ("A_log", "dt_bias", "norm.weight")),
                               (heads, heads, None))
                    channels = shard.fused_partitions((g.gdn_k_dim, g.gdn_k_dim, g.gdn_v_dim))
                    from ignition.preparation.persistent import persistent_cat

                    convolution = persistent_cat(loader.load_tensors((f"{attention_prefix}.conv1d.weight",) * 3,
                        extents=tuple(slice(*part) for part in channels), temporary=True))
                    module = tree.get_submodule(attention_prefix)
                    module.conv1d.weight = torch.nn.Parameter(convolution, requires_grad=False)
                    module.num_k_heads //= shard.world_size
                    module.num_v_heads //= shard.world_size
                    module.conv_dim //= shard.world_size
                if layer % 4 == 3:
                    attention = loader.load_qsa_projections(attention_prefix)
                else:
                    attention = loader.load_gdn_projections(
                        attention_prefix,
                        include_replicated_ba=(layer >= 1 and load_replicated_row_shard),
                        pack_ba=True,
                    )
                moe = QwenMoeWeights.load(
                    loader,
                    layer,
                    scale_scratch=scale_scratch,
                    tiered_packer=tiered_packer,
                    include_replicated_shared=(layer >= 1 and load_replicated_row_shard),
                )
                module = tree.get_submodule(f"{prefix}.mlp")
                module.gate.weight = torch.nn.Parameter(moe.router, requires_grad=False)
                module.shared_expert_gate.weight = torch.nn.Parameter(moe.shared.gate, requires_grad=False)
                layers.append(DecoderLayerWeights(attention, moe))

            prefix = f"{TEXT_PREFIX}.layers.1.ple"
            parameters(tuple(f"{prefix}.{name}" for name in
                ("key_proj.weight", "value_proj.weight", "conv1d.weight", "norm_key.weight",
                 "norm_query.weight", "norm_conv.weight")))
            vision = None if language_model_only else VisionWeights.load(tree.model.visual, loader)
        torch.cuda.synchronize(device)
        steering = None if steering_sidecar is None else SteeringSidecar.load(
            steering_sidecar, device, hidden_size=g.hidden_size, layer_count=len(layers)
        )
        return cls(tree, tuple(layers), vision,
                   allocated_tensor_bytes(device) - before, shard, g, steering, packed_head,
                   "a16" if force_dense_a16 else "auto")


@dataclass(frozen=True)
class DecoderScratch:
    """Tensor examples used to declare and tune decoder operations."""

    embedding: torch.Tensor
    residual: torch.Tensor
    hidden: torch.Tensor
    sample_hidden: torch.Tensor
    logits: torch.Tensor
    hyperconnection: object
    gdn: object
    qsa: object
    ple: object
    moe: object
    local_logits: torch.Tensor | None = None

    @classmethod
    def allocate(cls, tokens: int, device, *, sample_rows: int = 4, world_size: int = 1,
                 hyperconnection_lowrank: int | None = None,
                 geometry: QwenGeometry = QWEN38_GEOMETRY,
                 pack_gdn_ba: bool = False, pack_router_and_gate: bool = False,
                 buffers=None):
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("decoder token capacity must be a positive integer")
        if type(sample_rows) is not int or sample_rows <= 0:
            raise ValueError("decoder sampling capacity must be positive")
        from .attention import QSAScratch
        from hyperflare_recipes.components.gated_delta import GDNScratch
        from .hyperconnection import HyperconnectionScratch
        from .moe import QwenMoeScratch
        from .ple import PLEScratch

        g = geometry
        if hyperconnection_lowrank is None:
            hyperconnection_lowrank = g.hc_lowrank

        def zeros(*shape):
            if buffers is not None:
                return buffers.zeros(shape, torch.bfloat16)
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)
        embedding = zeros(tokens, g.hidden_size)
        residual = zeros(tokens, g.residual_width)
        hidden = zeros(tokens, g.hidden_size)
        sample_hidden, logits = zeros(sample_rows, g.hidden_size), zeros(sample_rows, g.vocab_size)
        local_logits = zeros(sample_rows, g.vocab_size // world_size) if world_size > 1 else None
        block_input, block_output = zeros(tokens, g.hidden_size), zeros(tokens, g.hidden_size)
        projected = zeros(tokens, (hyperconnection_lowrank + 4 + 15) // 16 * 16)
        ple = PLEScratch.allocate(tokens, device, hidden_size=g.hidden_size, buffers=buffers)
        gdn = GDNScratch.allocate(
            tokens, device, world_size=world_size, output=block_output,
            hidden_size=g.hidden_size, key_heads=g.linear_num_key_heads, value_heads=g.linear_num_value_heads,
            pack_ba=pack_gdn_ba, buffers=buffers,
        )
        qsa = QSAScratch.allocate(
            tokens, device, world_size=world_size, output=block_output,
            q_heads=g.num_attention_heads, kv_heads=g.num_key_value_heads, hidden_size=g.hidden_size,
            buffers=buffers,
        )
        moe = QwenMoeScratch.allocate(
            tokens, device, intermediate=g.moe_intermediate_size // world_size,
            output=block_output, hidden_size=g.hidden_size,
            num_experts=g.num_experts, top_k=g.num_experts_per_tok,
            pack_router_and_gate=pack_router_and_gate, buffers=buffers,
        )
        hc = HyperconnectionScratch.allocate(
            tokens, device, projected=projected, block_input=block_input,
            lowrank=hyperconnection_lowrank, hidden_size=g.hidden_size, full_lowrank=g.hc_lowrank,
            buffers=buffers,
        )
        return cls(embedding, residual, hidden, sample_hidden, logits, hc, gdn, qsa, ple, moe, local_logits)

    def rows(self, tokens: int, sequences: int):
        if (type(tokens) is not int or type(sequences) is not int
                or not 0 < tokens <= self.embedding.shape[0]
                or not 1 <= sequences <= self.sample_hidden.shape[0]):
            raise ValueError("decoder view exceeds persistent scratch capacity")

        def rows(value):
            return type(value)(*(getattr(value, field)[:tokens] for field in value.__dataclass_fields__))

        return type(self)(self.embedding[:tokens], self.residual[:tokens], self.hidden[:tokens],
            self.sample_hidden[:sequences], self.logits[:sequences], self.hyperconnection.rows(tokens),
            self.gdn.rows(tokens), self.qsa.rows(tokens), rows(self.ple), self.moe.rows(tokens),
            None if self.local_logits is None else self.local_logits[:sequences])


# Minimum prefill chunk capacity for 2-microbatch DMA pipelining. Splitting 512
# routed experts into two halves doubles per-layer expert-weight reads, so
# overlapping copy-engine all-reduce latency requires chunks of at least 4096
# tokens.
_PIPELINED_PREFILL_MIN_TOKENS = 4096
_SINGLE_ROW_FINAL_MIXER_MIN_TOKENS = 2048


def _is_dma_runtime(runtime) -> bool:
    if runtime is None:
        return False
    from b12x.comm import pcie

    return isinstance(runtime, pcie.DmaAllReduce)


def _non_none(*plans) -> tuple:
    return tuple(plan for plan in plans if plan is not None)


def _add_local_shared_direct(
    mlp_shard: torch.Tensor,
    shared_shard: torch.Tensor | None,
) -> torch.Tensor:
    """Write the row-local expert sum directly into the fresh shared-expert shard temporary."""
    if shared_shard is None:
        return mlp_shard
    disjoint = (
        not torch.compiler.is_compiling()
        and shared_shard is not mlp_shard
        and shared_shard.untyped_storage() is not mlp_shard.untyped_storage()
    )
    if (
        disjoint
        and shared_shard.is_contiguous()
        and shared_shard.shape == mlp_shard.shape
        and shared_shard.dtype == mlp_shard.dtype
    ):
        return torch.add(mlp_shard, shared_shard, out=shared_shard)
    return mlp_shard + shared_shard


@dataclass(frozen=True)
class _RowShardAttPack:
    mode: str = "bf16"
    pack_cols: int = 0
    ba_local_cols: int = 0


def _ba_col_offset_i32(rank: int, world_size: int, ba_full_cols: int) -> int:
    """Validate and return the int32 column offset for one rank's in_proj_ba slice."""
    if (
        type(rank) is not int
        or type(world_size) is not int
        or type(ba_full_cols) is not int
        or world_size <= 0
        or ba_full_cols <= 0
        or ba_full_cols % world_size != 0
    ):
        raise ValueError(
            f"invalid in_proj_ba shard geometry: rank={rank!r}, world_size={world_size!r}, ba_full_cols={ba_full_cols!r}"
        )
    ba_local = ba_full_cols // world_size
    if ba_local % 2 != 0:
        raise ValueError(
            f"in_proj_ba local column width {ba_local} must be even (ba_full_cols={ba_full_cols}, world_size={world_size})"
        )
    ba_col_off_i32 = rank * (ba_local // 2)
    if ba_col_off_i32 < 0 or ba_col_off_i32 + (ba_local // 2) > ba_full_cols // 2:
        raise ValueError(
            f"in_proj_ba shard column offset {ba_col_off_i32 * 2} BF16 cols "
            f"with slice {ba_local} exceeds ba_full_cols={ba_full_cols}"
        )
    return ba_col_off_i32


def _hc_plans(hc) -> tuple:
    return _non_none(*hc.plans.values(), hc.down.plan, getattr(hc.gate, "plan", None))


def _attention_plans(attention, *, is_qsa: bool) -> tuple:
    plans = []
    for proj in attention.projections.values():
        plans.append(proj.plan)
        plans.append(getattr(proj, "quantizer_plan", None))
    if is_qsa:
        plans.extend((attention.plan, attention.writer, getattr(attention.sharded, "select_plan", None)))
    else:
        plans.extend((
            getattr(attention, "conv_plan", None),
            getattr(attention, "recurrent_plan", None),
            getattr(getattr(attention, "chunked", None), "plan", None),
        ))
    return _non_none(*plans)


def _moe_shard_plans(moe) -> tuple:
    return _non_none(
        moe.router_projection.plan,
        moe.routing.plan,
        getattr(moe.shared.gate_projection, "plan", None),
    )


def _shared_expert_plans(shared, *, include_gate: bool = False) -> tuple:
    if shared is None:
        return ()
    return _non_none(
        shared.up_projection.plan,
        getattr(shared.up_projection, "quantizer_plan", None),
        shared.activation_plan,
        shared.down_projection.plan,
        getattr(shared.down_projection, "quantizer_plan", None),
        getattr(shared.gate_projection, "plan", None) if include_gate else None,
    )


def _moe_compute_plans(moe) -> tuple:
    return (
        _non_none(moe.experts.plan, getattr(moe.experts, "scale_plan", None))
        + _shared_expert_plans(moe.shared)
    )


def _local_shared_plans(moe) -> tuple:
    return _shared_expert_plans(getattr(moe, "local_shared", None), include_gate=True)


def _moe_plans(moe) -> tuple:
    return _moe_shard_plans(moe) + _moe_compute_plans(moe)


def _allreduce_accepts(runtime, tensor: torch.Tensor) -> bool:
    """True when ``runtime`` can execute a lossless all-reduce on ``tensor``."""
    if runtime is None or getattr(runtime, "wire_mode", "bf16") != "bf16":
        return False
    if hasattr(runtime, "algorithm") and runtime.algorithm == "oneshot":
        accepts = runtime.for_stream().should_allreduce
    elif hasattr(runtime, "should_allreduce"):
        accepts = runtime.should_allreduce
    else:
        return True
    return bool(accepts(tensor))


def _chunked_allreduce_accepts(runtime, tensor: torch.Tensor) -> bool:
    """True when every chunk produced by ``PreparedChunkedAllReduce`` fits ``runtime`` losslessly."""
    if runtime is None or getattr(runtime, "wire_mode", "bf16") != "bf16":
        return False
    from b12x.comm import pcie

    rows = tensor.shape[0]
    row_bytes = tensor[0].numel() * tensor.element_size()
    if isinstance(runtime, pcie.DmaAllReduce):
        step = min(rows, runtime.max_bytes // row_bytes)
        if step < 1:
            return False
        while step > 1 and not runtime.should_allreduce(tensor[:step]):
            step -= 1
        accepts = runtime.should_allreduce
    elif hasattr(runtime, "algorithm") and runtime.algorithm == "oneshot":
        accepts = runtime.for_stream().should_allreduce
        step = rows
        while step > 1 and not accepts(tensor[:step]):
            step = (step + 1) // 2
    elif hasattr(runtime, "should_allreduce"):
        accepts = runtime.should_allreduce
        step = rows
        while step > 1 and not accepts(tensor[:step]):
            step = (step + 1) // 2
    else:
        return True
    return all(accepts(tensor[start:min(start + step, rows)]) for start in range(0, rows, step))


def _split_prefill_metadata(gdn, qsa, half: int):
    """Derive half-chunk GDN and QSA metadata for [0, half) and [half, 2 * half) on device."""
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from .attention import QSAMetadata

    total = gdn.num_tokens
    has_seq = gdn.num_seqs > 0
    one_i32 = torch.ones_like(total)
    len_a = total.clamp(max=half)
    len_b = (total - half).clamp(min=0)
    active_a = (len_a > 0) & has_seq
    active_b = (len_b > 0) & has_seq
    # Build [0, len] with a pointwise select rather than cat so Inductor does not
    # alias len_a/len_b into cu_a/cu_b storage that dies after cu_a/cu_b is snapshotted.
    cu_mask = torch.arange(2, dtype=torch.int32, device=total.device) == 1
    cu_a = torch.where(cu_mask, len_a, 0)
    cu_b = torch.where(cu_mask, len_b, 0)
    conv_a = torch.where(active_a, gdn.convolution_slots, -1)
    conv_b = torch.where(active_b, gdn.convolution_slots, -1)
    fresh_b = torch.zeros_like(gdn.fresh)
    init_a = torch.where(active_a, gdn.initial_state_indices, 0)
    final_a = torch.where(active_a, gdn.final_state_indices, 0)
    init_b = torch.where(active_b, gdn.final_state_indices, 0)
    final_b = torch.where(active_b, gdn.final_state_indices, 0)
    gdn_a = DeltaMetadata(
        cu_a, conv_a, gdn.fresh, gdn.accepted_tokens, gdn.state_indices,
        init_a, final_a, gdn.checkpoint_state_indices, gdn.checkpoint_offsets,
        active_a.to(torch.int32), len_a,
    )
    gdn_b = DeltaMetadata(
        cu_b, conv_b, fresh_b, one_i32, gdn.state_indices,
        init_b, final_b, gdn.checkpoint_state_indices, gdn.checkpoint_offsets,
        active_b.to(torch.int32), len_b,
    )
    seq_len_a = torch.where(active_a, qsa.sequence_lengths - len_b, 0).to(torch.int32)
    seq_len_b = torch.where(active_b, qsa.sequence_lengths, 0).to(torch.int32)
    qsa_a = QSAMetadata(
        qsa.main_block_table, qsa.compressed_block_table,
        torch.where(active_a, qsa.raw_state_slot_ids, -1),
        qsa.request_ids[:half], qsa.query_positions[:half], qsa.rope_positions[:half],
        seq_len_a, cu_a, qsa.num_accepted_tokens, qsa.is_prefilling & active_a,
        qsa.slot_mapping[:half],
    )
    qsa_b = QSAMetadata(
        qsa.main_block_table, qsa.compressed_block_table,
        torch.where(active_b, qsa.raw_state_slot_ids, -1),
        qsa.request_ids[half:], qsa.query_positions[half:], qsa.rope_positions[half:],
        seq_len_b, cu_b, one_i32, qsa.is_prefilling & active_b,
        qsa.slot_mapping[half:],
    )
    return gdn_a, gdn_b, qsa_a, qsa_b


_FUSED_STEERING_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = {}


def _fused_steering_spec(layer_st, hidden_size: int) -> tuple[int, bool]:
    """Return ``(steer_rank, steer_oblique)`` for inline decode PDL fusion, or ``(0, False)``."""
    if layer_st is None or (
        not isinstance(layer_st.strength, torch.Tensor) and float(layer_st.strength) == 0.0
    ):
        return 0, False
    b2d = layer_st.basis.unsqueeze(0) if layer_st.basis.ndim == 1 else layer_st.basis
    if b2d.shape[0] in (1, 2, 3) and b2d.shape[1] == hidden_size:
        return int(b2d.shape[0]), layer_st.read_basis is not None
    return 0, False


def _cached_fused_steering_tensors(steering, index: int, rank: int):
    """Return cached persistent contiguous FP32 ``(basis, read_basis, strength_vec)``."""
    layer_st = steering.layers[index]
    key = id(layer_st)
    cached = _FUSED_STEERING_CACHE.get(key)
    if cached is not None:
        return cached
    from ignition.preparation.persistent import persistent_copy
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    def _persist_numeric(tensor: torch.Tensor) -> torch.Tensor:
        out = persistent_copy(tensor)
        record_numeric_tensor(out)
        return out

    b2d = layer_st.basis.unsqueeze(0) if layer_st.basis.ndim == 1 else layer_st.basis
    sb = b2d if (b2d.dtype == torch.float32 and b2d.is_contiguous()) else _persist_numeric(b2d.float().contiguous())
    if layer_st.read_basis is None:
        srb = None
    else:
        rb2d = layer_st.read_basis.unsqueeze(0) if layer_st.read_basis.ndim == 1 else layer_st.read_basis
        srb = rb2d if (rb2d.dtype == torch.float32 and rb2d.is_contiguous()) else _persist_numeric(rb2d.float().contiguous())
    strength = layer_st.strength
    if isinstance(strength, torch.Tensor) and strength.ndim == 1 and strength.shape == (rank,):
        svec = strength if (strength.dtype == torch.float32 and strength.is_contiguous()) else _persist_numeric(strength.float().contiguous())
    else:
        val = float(strength.item()) if isinstance(strength, torch.Tensor) else float(strength)
        svec = _persist_numeric(torch.full((rank,), val, dtype=torch.float32, device=sb.device))
    result = (sb, srb, svec)
    _FUSED_STEERING_CACHE[key] = result
    weakref.finalize(layer_st, _FUSED_STEERING_CACHE.pop, key, None)
    return result


class PreparedDecoder:
    """Capture the canonical 48-layer residual composition with prepared operators.

    Weights, hybrid state, paged attention caches and all escaping tensors have
    explicit owners. Scratch and workspaces are shared across serialized layer
    calls and graph variants. Finalize scratch bindings before capture.
    Python executes this object
    only during preparation and capture.
    """

    tether_ple_inactive = None

    def __init__(self, weights: ModelWeights, scratch: DecoderScratch, state,
                 qsa_states, rotary, ple_table, workspaces: ScratchArena,
                 completion, frame_index, submission_sequence,
                 *, session, name: str, progress=None,
                 layer_outputs: torch.Tensor | None = None, embedding_injection=None,
                 max_cache_pages: int | None = None,
                 residual_output: torch.Tensor | None = None, verification: bool = False,
                 gdn_records=None, gdn_in_place: bool = False, runtime=None, barrier_runtime=None, vocabulary_runtime=None,
                 result_runtime=None, qsa_gather_runtime=None, qsa_shard_mode: str | None = None,
                 coordinator=None, sampling_workspace=None, scoring=None, sample: bool = True,
                 lookahead_inputs=None, vocabulary_parallel: bool = False,
                 tether_ple_inactive=None, grammar_delivery=None):
        from hyperflare_recipes.components.embedding import PreparedEmbedding
        from hyperflare_recipes.components.linear import UnquantizedProjection
        from hyperflare_recipes.components.recurrent import DeltaMetadata

        from .attention import PreparedAttention, QSAMetadata
        from hyperflare_recipes.components.gated_delta import PreparedGDN
        from .hyperconnection import PreparedHyperconnection
        from .moe import PreparedQwenMoe
        from .ple import PreparedPLE

        if not sample and (state.mode != "prefill" or verification or scoring is not None):
            raise ValueError("non-sampling decoders require unverified, unscored prefill state")
        from hyperflare_recipes.components.grammar_delivery import resolve_grammar_delivery

        self.sample = bool(sample)
        self.grammar_delivery = resolve_grammar_delivery(
            getattr(state, "requests", None), grammar_delivery, enabled=self.sample and not verification
        )
        self._submission_sequence = submission_sequence

        if verification and scratch.sample_hidden.shape == scratch.hidden.shape:
            scratch = replace(scratch, sample_hidden=scratch.hidden)
        self.weights, self.scratch, self.state = weights, scratch, state
        self.dense_activation_mode = dense_activation_mode = getattr(weights, "dense_activation_mode", "auto")
        self.tether_ple_inactive = tether_ple_inactive
        self.geometry = g = getattr(weights, "geometry", QWEN38_GEOMETRY)
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeRuntime

        self._tiered_moe = TieredMoeRuntime.from_weights(weights)
        self.record_layout = None if gdn_records is None else (
            gdn_records.layers, gdn_records.delta.shape[1], gdn_records.keys.shape[2],
            gdn_records.delta.shape[2], gdn_records.delta.shape[3])
        self.verification = verification
        if residual_output is not None and (
                residual_output.shape != scratch.residual.shape
                or residual_output.dtype != torch.bfloat16
                or residual_output.device != scratch.residual.device):
            raise ValueError(f"target feedback requires persistent BF16 [tokens,{g.residual_width}] storage")
        self.residual_output = residual_output
        if layer_outputs is not None and (layer_outputs.shape != (g.num_hidden_layers, state.tokens, g.residual_width)
                or layer_outputs.dtype != torch.bfloat16 or layer_outputs.device != scratch.hidden.device):
            raise ValueError(
                f"layer trace requires BF16 [{g.num_hidden_layers},token_capacity,{g.residual_width}] on the model device"
            )
        self.layer_outputs = layer_outputs
        self.context_capture, self.context_layers, self.capture_mixed_input = None, (), False
        self.embedding_injection = embedding_injection
        self.workspaces, self.ple_table, self.qsa_states = workspaces, ple_table, qsa_states
        language = weights.tree.model.language_model
        sharded_hc = language.layers[0].attn_hyper_connection.input_mix_weight_down.weight.shape[0] < g.hc_lowrank
        half = state.tokens // 2
        shard = getattr(weights, "shard", None)
        row_sharded_qsa_fits = (
            qsa_shard_mode is None
            or (qsa_shard_mode == "row" and shard is not None and half % (32 * shard.world_size) == 0)
        )
        self.pipelined_prefill = (
            state.mode == "prefill"
            and state.rows == 1
            and getattr(state, "gdn_partitions", None) is None
            and gdn_records is None
            and not sharded_hc
            and isinstance(workspaces, ScratchArena)
            and workspaces.overlap
            and _is_dma_runtime(runtime)
            and state.tokens >= _PIPELINED_PREFILL_MIN_TOKENS
            and state.tokens % 2 == 0
            and row_sharded_qsa_fits
            and runtime.should_allreduce(scratch.hidden[:half])
        )
        self.tokens = scratch.residual.shape[0]
        self.half_tokens = half if self.pipelined_prefill else 0
        self._name = name
        self._runtime = runtime
        self._barrier_runtime = barrier_runtime
        self._coordinator = coordinator
        from .decoder_state import PreparedDecoderState

        last_index = len(language.layers) - 1
        is_single_prefill_state = (
            isinstance(state, PreparedDecoderState)
            and state.mode == "prefill"
            and state.rows == 1
            and not verification
        )
        # On unscored single-sequence terminal prefill without classic MTP residual retention,
        # layer_outputs, or final-layer context taps, only the final live row enters post-attention
        # MLP/MoE and final_mixer; all other rows' final-layer KV and selector caches are written
        # before slicing to that single row.
        self.last_layer_single_row_tail = bool(
            self.sample
            and scoring is None
            and is_single_prefill_state
            and self.tokens > 1
            and not getattr(state, "maintain_draft_state", False)
            and residual_output is None
            and layer_outputs is None
            and last_index >= 1
            and last_index % 4 == 3
        )
        # When full final-layer residual must be preserved (maintain_draft_state=True), single-row
        # final_mixer only wins once tokens >= 2048 (below 2048, weight-bound final_mixer loses to
        # fused combine_norm + full final_mixer).
        self._single_row_final_mixer = bool(
            self.last_layer_single_row_tail
            or (
                self.sample
                and scoring is None
                and is_single_prefill_state
                and self.tokens >= _SINGLE_ROW_FINAL_MIXER_MIN_TOKENS
            )
        )
        needs_any_residual = bool(
            getattr(state, "maintain_draft_state", False)
            or residual_output is not None
            or verification
        )
        self._single_row_residual = False
        self._needs_full_residual = needs_any_residual
        self.row_shard_dma = False
        self.world_size = 1 if shard is None else shard.world_size
        self.shard_tokens = 0
        self.shard_rows_a = self.shard_rows_b = None
        self.shard_offset_a = self.shard_offset_b = None
        self.ba_col_offset_i32 = None
        self.final_res_gather_a = self.final_res_gather_b = None
        self.final_hidden_gather_a = self.final_hidden_gather_b = None
        self.final_row_reduce = None
        self.context_capture_reduce = None
        self.sharded_context_layers = ()
        self._tail_pack_cols = 0
        tail_runtime = barrier_runtime if barrier_runtime is not None else runtime
        ffn_local_packed = ffn_full_packed = None
        ffn_a4_buffers = None
        local_shared_scratch = None
        ba_full_cols = 2 * g.linear_num_value_heads
        att_mxfp8_buffers = att_mxfp8_ba_buffers = None
        mxfp8_pack_cols = mxfp8_ba_pack_cols = 0
        allow_triton_gate = state.mode == "prefill" and not verification
        from hyperflare_recipes.components.hyperconnection_gate import _is_sm121

        allow_hc_triton_gate = allow_triton_gate or (
            _is_sm121(scratch.hidden.device)
            and state.tokens >= 128
        )
        if (
            self.pipelined_prefill
            and shard is not None
            and shard.world_size > 1
            and layer_outputs is None
            and len(language.layers) > 1
        ):
            from hyperflare_recipes.components.collectives import (
                PreparedChunkedGatherShards,
                PreparedGatherShards,
                PreparedReduceScatter,
                row_shard_surfaces,
            )

            dev = scratch.hidden.device
            if (
                dev.type == "cuda"
                and torch.cuda.get_device_capability(dev) == (12, 0)
                and row_shard_surfaces(runtime)
                and half % shard.world_size == 0
            ):
                st = half // shard.world_size
                # Pack BF16 hidden + RouteRecord (4 * top_k BF16 cols) + padded shared gate
                # to a 32-element (64-byte) aligned row width so Inductor keeps rows strictly
                # contiguous without stride padding.
                ffn_pack_cols = ((g.hidden_size + 4 * g.num_experts_per_tok + 1 + 31) // 32) * 32
                cand_ffn_local = torch.zeros((st, ffn_pack_cols), dtype=torch.bfloat16, device=dev)
                cand_ffn_full = torch.zeros((half, ffn_pack_cols), dtype=torch.bfloat16, device=dev)
                will_single_row_residual = (
                    is_single_prefill_state
                    and residual_output is None
                    and getattr(state, "maintain_draft_state", False)
                )
                needs_full_residual_sharded = self._needs_full_residual and not will_single_row_residual
                tail_fits = True
                if self.last_layer_single_row_tail:
                    align = 64 * shard.world_size
                    cand_tail_cols = (g.hidden_size + g.residual_width + g.hc_count + align - 1) // align * align
                    cand_tail_in = torch.zeros((1, cand_tail_cols), dtype=torch.bfloat16, device=dev)
                    cand_moe_in = torch.zeros((1, g.hidden_size), dtype=torch.bfloat16, device=dev)
                    tail_fits = (
                        _allreduce_accepts(tail_runtime, cand_tail_in)
                        and _allreduce_accepts(tail_runtime, cand_moe_in)
                    )
                elif not needs_full_residual_sharded and (self._single_row_final_mixer or will_single_row_residual):
                    cand_row_in = torch.zeros((1, g.residual_width), dtype=torch.bfloat16, device=dev)
                    tail_fits = _allreduce_accepts(tail_runtime, cand_row_in)
                if (
                    PreparedReduceScatter.fits(runtime, scratch.hidden[:half], scratch.hidden[:st])
                    and PreparedGatherShards.fits(runtime, scratch.hidden[:st], scratch.hidden[:half])
                    and PreparedGatherShards.fits(runtime, cand_ffn_local, cand_ffn_full)
                    and (not self._needs_full_residual
                         or PreparedChunkedGatherShards.fits(runtime, scratch.residual[:st], scratch.residual[:half]))
                    and tail_fits
                ):
                    self.row_shard_dma = True
                    self.shard_tokens = st
                    ffn_local_packed, ffn_full_packed = cand_ffn_local, cand_ffn_full
                    from ignition.preparation.persistent import persistent_copy
                    from ignition.preparation.tensor_metadata import record_numeric_tensor

                    s0 = shard.rank * st
                    self.shard_rows_a = persistent_copy(torch.arange(s0, s0 + st, dtype=torch.int64, device=dev))
                    self.shard_rows_b = persistent_copy(torch.arange(half + s0, half + s0 + st, dtype=torch.int64, device=dev))
                    self.shard_offset_a = persistent_copy(torch.tensor([s0], dtype=torch.int64, device=dev))
                    self.shard_offset_b = persistent_copy(torch.tensor([half + s0], dtype=torch.int64, device=dev))
                    for tensor in (self.shard_rows_a, self.shard_rows_b, self.shard_offset_a, self.shard_offset_b):
                        record_numeric_tensor(tensor)
                    from hyperflare_recipes.components.row_shard_pack import (
                        packed_a4_route_columns,
                        packed_mxfp8_columns,
                    )

                    if allow_triton_gate:
                        if dense_activation_mode != "a16":
                            mxfp8_pack_cols = packed_mxfp8_columns(g.hidden_size)
                            cand_mxfp8_sh = torch.zeros((st, mxfp8_pack_cols), dtype=torch.bfloat16, device=dev)
                            cand_mxfp8_full = torch.zeros((half, mxfp8_pack_cols), dtype=torch.bfloat16, device=dev)
                            if PreparedGatherShards.fits(runtime, cand_mxfp8_sh, cand_mxfp8_full):
                                att_mxfp8_buffers = (cand_mxfp8_sh, cand_mxfp8_full)
                            mxfp8_ba_pack_cols = packed_mxfp8_columns(g.hidden_size, extra_bf16_cols=ba_full_cols)
                            cand_mxfp8_ba_sh = torch.zeros((st, mxfp8_ba_pack_cols), dtype=torch.bfloat16, device=dev)
                            cand_mxfp8_ba_full = torch.zeros((half, mxfp8_ba_pack_cols), dtype=torch.bfloat16, device=dev)
                            if (
                                att_mxfp8_buffers is not None
                                and ba_full_cols % shard.world_size == 0
                                and (ba_full_cols // shard.world_size) % 2 == 0
                                and PreparedGatherShards.fits(runtime, cand_mxfp8_ba_sh, cand_mxfp8_ba_full)
                            ):
                                att_mxfp8_ba_buffers = (cand_mxfp8_ba_sh, cand_mxfp8_ba_full)
                                ba_col_off_i32 = _ba_col_offset_i32(shard.rank, shard.world_size, ba_full_cols)
                                self.ba_col_offset_i32 = persistent_copy(
                                    torch.tensor([ba_col_off_i32], dtype=torch.int32, device=dev)
                                )
                                record_numeric_tensor(self.ba_col_offset_i32)
                        if any(
                            lw.moe is not None
                            and getattr(lw.moe, "experts_a4_prefill", False)
                            and getattr(lw.moe, "experts_a4_prefill_terms", None) in (None, 1)
                            and getattr(lw.moe, "shared_replicated", None) is not None
                            for lw in weights.layers[1:]
                        ):
                            a4_route_cols = packed_a4_route_columns(g.hidden_size, g.num_experts_per_tok)
                            cand_ffn_a4_sh = torch.zeros((st, a4_route_cols), dtype=torch.bfloat16, device=dev)
                            cand_ffn_a4_full = torch.zeros((half, a4_route_cols), dtype=torch.bfloat16, device=dev)
                            if PreparedGatherShards.fits(runtime, cand_ffn_a4_sh, cand_ffn_a4_full):
                                from .moe import SharedExpertScratch

                                ffn_a4_buffers = (cand_ffn_a4_sh, cand_ffn_a4_full)
                                local_shared_scratch = SharedExpertScratch.allocate(
                                    st,
                                    dev,
                                    intermediate=g.shared_expert_intermediate_size,
                                    hidden_size=g.hidden_size,
                                )
                    if will_single_row_residual:
                        self._single_row_residual = True
                        self._needs_full_residual = False
        tail_scratch = scratch.rows(1, 1) if self._single_row_final_mixer else None
        if self.pipelined_prefill:
            layer_scratch = scratch.rows(half, state.rows)
            shard_scratch = scratch.rows(self.shard_tokens, state.rows) if self.row_shard_dma else None
            layer_gdn_meta = DeltaMetadata.allocate(state.rows, scratch.hidden.device)
            layer_qsa_meta = QSAMetadata.allocate(
                tokens=half, batch=state.rows,
                context=state.qsa.main_block_table.shape[1] * 64,
                device=scratch.hidden.device,
            )
        else:
            layer_scratch = scratch
            shard_scratch = None
            layer_gdn_meta = state.gdn
            layer_qsa_meta = state.qsa
        source = layer_scratch.hyperconnection.block_input
        from hyperflare_recipes.components import sm103

        any_sharded_hc = any(
            layer.attn_hyper_connection.input_mix_weight_down.weight.shape[0] < g.hc_lowrank
            for layer in language.layers
        )
        att_input_encoded = None
        if (
            allow_triton_gate
            and self.row_shard_dma
            and att_mxfp8_buffers is not None
            and source.shape[0] > 28
            and not any_sharded_hc
            and source.is_cuda
            and not sm103.is_sm103(source.device)
        ):
            from b12x.quantization import mxfp8

            values_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(
                source.shape[0], source.shape[1]
            )
            att_input_encoded = mxfp8.dense_rows_from_bases(
                torch.zeros(values_shape, dtype=torch.float8_e4m3fn, device=source.device),
                torch.zeros(row_shape, dtype=torch.uint8, device=source.device),
                torch.zeros(mma_shape, dtype=torch.uint8, device=source.device),
            )
        self.embedding = PreparedEmbedding(language.embed_tokens.weight, state.ple.token_ids,
            scratch.embedding, num_rows=state.gdn.num_tokens, session=session, name=f"{name}.embedding")
        # A non-terminal chunk without classic MTP draft-residual retention never consumes the final
        # layer's residual stream. When the final layer is QSA and not a DFlash2 feature tap, only
        # its KV and selector-cache writes persist; sparse attention, o_proj, MLP, and final-layer
        # collectives are skipped.
        self.last_layer_cache_only = (
            not self.sample
            and not getattr(state, "maintain_draft_state", False)
            and residual_output is None
            and layer_outputs is None
            and last_index >= 0
            and last_index % 4 == 3
        )
        from b12x.gemm.blockscaled import MXFP8LinearWeight
        from b12x.quantization import mxfp8 as _mxfp8

        self.layers, self.reductions, self.pipelined_reductions = [], [], []
        self.row_shard_att_pack: list[_RowShardAttPack] = []
        self.row_shard_ffn_pack: list[str] = []
        warmed_mxfp8_pack_modes: set[str] = set()
        warmed_a4_route_pack = False
        self._tail_reductions = ()
        from .hyperconnection import supports_sm121_hc_mxfp8_layer01
        from hyperflare_recipes.components.hyperconnection_combine import SM121_NO_NORM_RANKS
        from hyperflare_recipes.components.hyperconnection_gate import _is_sm121
        from hyperflare_recipes.recipes.qwen38.ple import _supports_fused_ple_triton

        can_fuse_hc_mxfp8 = (
            allow_triton_gate
            and dense_activation_mode != "a16"
            and not self.pipelined_prefill
            and not self.row_shard_dma
            and runtime is None
            and self.tokens >= 4096
            and self.tokens % 128 == 0
            and g.hidden_size % 128 == 0
            and g.hc_lowrank in SM121_NO_NORM_RANKS
            and _is_sm121(source.device)
        )
        can_fuse_layer0_mxfp8 = can_fuse_hc_mxfp8 and supports_sm121_hc_mxfp8_layer01(
            self.tokens, g.hidden_size, g.hc_lowrank, source.device
        )
        can_fuse_layer1_mxfp8 = can_fuse_layer0_mxfp8 and _supports_fused_ple_triton(
            state.mode,
            source.device,
            state.ple.query_start_loc.numel() - 1,
            allow_fused_triton=allow_triton_gate,
            hidden_size=g.hidden_size,
        )
        hc_mxfp8_example = None
        if can_fuse_hc_mxfp8:
            shapes = _mxfp8.dense_rows_storage_shapes(self.tokens, g.hidden_size)
            bases = tuple(
                torch.zeros(shape, dtype=dtype, device=source.device)
                for shape, dtype in zip(shapes, (torch.float8_e4m3fn, torch.uint8, torch.uint8), strict=True)
            )
            bases[1].fill_(127)
            bases[2].fill_(127)
            hc_mxfp8_example = _mxfp8.dense_rows_from_bases(*bases)
        for index, (module, layer_weights) in enumerate(zip(language.layers, weights.layers, strict=True)):
            prefix = f"{name}.layer{index}"
            is_qsa = index % 4 == 3
            is_cache_only = self.last_layer_cache_only and index == last_index
            is_single_row_tail = self.last_layer_single_row_tail and index == last_index
            layer_sharded = self.row_shard_dma and index >= 1
            hc_scratch = shard_scratch if layer_sharded else layer_scratch
            attn_mxfp8_mode = None
            can_fuse_layer_mxfp8 = (
                (index >= 2 and can_fuse_hc_mxfp8)
                or (index == 0 and can_fuse_layer0_mxfp8)
                or (index == 1 and can_fuse_layer1_mxfp8)
            )
            if can_fuse_layer_mxfp8:
                if is_qsa:
                    attn_all_mx = (
                        isinstance(layer_weights.attention.get("qkv_proj"), MXFP8LinearWeight)
                        and isinstance(layer_weights.attention.get("indexer.index_qk_proj"), MXFP8LinearWeight)
                    )
                    attn_main_mx = attn_all_mx
                else:
                    input_weights = {
                        key: val for key, val in layer_weights.attention.items() if key != "out_proj"
                    }
                    attn_all_mx = bool(input_weights) and all(
                        isinstance(val, MXFP8LinearWeight) for val in input_weights.values()
                    )
                    if attn_all_mx:
                        attn_main_mx = True
                    else:
                        if "in_proj_qkvzba" in input_weights:
                            main_keys = ("in_proj_qkvzba",)
                        elif "in_proj_qkvz" in input_weights:
                            main_keys = ("in_proj_qkvz",)
                        else:
                            main_keys = ("in_proj_qkv", "in_proj_z")
                        attn_main_mx = all(
                            isinstance(input_weights.get(key), MXFP8LinearWeight)
                            for key in main_keys
                        )
                if attn_all_mx:
                    # Only the cache-only terminal layer joins pending tiered predictor work on the
                    # pre-attention mix; ordinary layers join on the post-attention (MLP) mix.
                    attn_mxfp8_mode = (
                        "bf16_and_mxfp8" if (is_cache_only and self._tiered_moe is not None) else "mxfp8_only"
                    )
                elif attn_main_mx:
                    # Mixed-precision GDN (MXFP8 in_proj_qkvz / in_proj_qkv+in_proj_z with BF16
                    # in_proj_ba) consumes fused MXFP8 for main projections and BF16 for in_proj_ba.
                    attn_mxfp8_mode = "bf16_and_mxfp8"
            layer_input_encoded = (
                att_input_encoded
                if layer_sharded
                else (hc_mxfp8_example if attn_mxfp8_mode is not None else None)
            )
            ba_shard_tokens = (
                self.shard_tokens if (layer_sharded and att_mxfp8_ba_buffers is not None) else None
            )
            ba_shard_cols = ba_full_cols if ba_shard_tokens is not None else None
            if is_cache_only:
                attention = PreparedAttention(module.self_attn, layer_weights.attention, source,
                    layer_scratch.qsa, qsa_states[index], layer_qsa_meta, rotary, session=session, name=f"{prefix}.qsa",
                    workspace=workspaces, projection_workspace=workspaces,
                    max_cache_pages=max_cache_pages, draft_tokens=state.pool.layout.speculative_tokens,
                    cache_only=True, shard=shard, coordinator=coordinator,
                    input_encoded=layer_input_encoded,
                    dense_activation_mode=dense_activation_mode)
            elif is_qsa:
                attention = PreparedAttention(module.self_attn, layer_weights.attention, source,
                    layer_scratch.qsa, qsa_states[index], layer_qsa_meta, rotary, session=session, name=f"{prefix}.qsa",
                    workspace=workspaces, projection_workspace=workspaces,
                    max_cache_pages=max_cache_pages, draft_tokens=state.pool.layout.speculative_tokens,
                    shard=shard, qsa_gather_runtime=qsa_gather_runtime,
                    qsa_shard_mode=qsa_shard_mode, coordinator=coordinator,
                    input_encoded=layer_input_encoded,
                    dense_activation_mode=dense_activation_mode)
            else:
                attention = PreparedGDN(module.linear_attn, layer_weights.attention, source,
                    layer_scratch.gdn, state.pool.gdn[index], layer_gdn_meta, mode=state.mode,
                    session=session, name=f"{prefix}.gdn", checkpoint_export=False,
                    workspace=workspaces, projection_workspace=workspaces,
                    records=None if gdn_records is None else gdn_records[index], in_place=gdn_in_place,
                    partitions=getattr(state, "gdn_partitions", None),
                    input_encoded=layer_input_encoded,
                    ba_shard_tokens=ba_shard_tokens,
                    ba_shard_cols=ba_shard_cols,
                    allow_partial_input_encoded=(attn_mxfp8_mode == "bf16_and_mxfp8"),
                    dense_activation_mode=dense_activation_mode)
            if layer_sharded and attention.all_inputs_encoded:
                att_pack_mode = "mxfp8"
                att_pack_cols = mxfp8_pack_cols
            elif layer_sharded and attention.accepts_input_encoded and getattr(attention, "ba_shard_projection", None) is not None:
                att_pack_mode = "mxfp8_ba"
                att_pack_cols = mxfp8_ba_pack_cols
            else:
                att_pack_mode = "bf16"
                att_pack_cols = 0
            if attn_mxfp8_mode == "mxfp8_only" and not attention.all_inputs_encoded:
                raise RuntimeError(
                    f"{prefix}: attn_mxfp8_mode={attn_mxfp8_mode!r} requires attention.all_inputs_encoded=True"
                )
            if attn_mxfp8_mode == "bf16_and_mxfp8" and not attention.accepts_input_encoded:
                raise RuntimeError(
                    f"{prefix}: attn_mxfp8_mode={attn_mxfp8_mode!r} requires attention.accepts_input_encoded=True"
                )
            attn_hc = PreparedHyperconnection(module.attn_hyper_connection, hc_scratch.hyperconnection,
                priming_state=hc_scratch.residual, session=session, name=f"{prefix}.attn_hc",
                runtime=runtime, coordinator=coordinator, allow_triton_gate=allow_hc_triton_gate,
                emit_mxfp8=(att_pack_mode != "bf16"), mxfp8_pack_bf16_cols=att_pack_cols,
                emit_bf16_with_mxfp8=(att_pack_mode == "mxfp8_ba"),
                mxfp8_output_mode=attn_mxfp8_mode,
                emit_mxfp8_scale_rows=False)
            if att_pack_mode != "bf16" and att_pack_mode not in warmed_mxfp8_pack_modes:
                from hyperflare_recipes.components.row_shard_pack import warmup_mxfp8_pack

                warmup_mxfp8_pack(
                    self.shard_tokens,
                    half,
                    hidden=g.hidden_size,
                    extra_bf16_cols=ba_full_cols if att_pack_mode == "mxfp8_ba" else 0,
                    extra_slice_cols=(ba_full_cols // self.world_size) if att_pack_mode == "mxfp8_ba" else 0,
                    device=source.device,
                )
                warmed_mxfp8_pack_modes.add(att_pack_mode)
            self.row_shard_att_pack.append(
                _RowShardAttPack(
                    mode=att_pack_mode,
                    pack_cols=att_pack_cols,
                    ba_local_cols=(ba_full_cols // self.world_size) if att_pack_mode == "mxfp8_ba" else 0,
                )
            )
            ba_shard_plan = getattr(getattr(attention, "ba_shard_projection", None), "plan", None)
            if att_pack_mode == "mxfp8_ba":
                ag_att_in, ag_att_out = att_mxfp8_ba_buffers
            elif att_pack_mode == "mxfp8":
                ag_att_in, ag_att_out = att_mxfp8_buffers
            else:
                ag_att_in = shard_scratch.hyperconnection.block_input if layer_sharded else None
                ag_att_out = source if layer_sharded else None
            if is_cache_only:
                self.layers.append((attn_hc, attention, None, None))
                self.row_shard_ffn_pack.append("bf16_routes")
                if layer_sharded:
                    from hyperflare_recipes.components.collectives import (
                        ConcurrentGatherShards,
                        PreparedGatherShards,
                    )

                    ag_0 = PreparedGatherShards(ag_att_in, ag_att_out, runtime=runtime, session=session,
                        coordinator=coordinator, name=f"{prefix}.attn_gather.0")
                    ag_1 = PreparedGatherShards(ag_att_in, ag_att_out, runtime=runtime, session=session,
                        coordinator=coordinator, name=f"{prefix}.attn_gather.1")
                    attn_hc_plans = _hc_plans(attn_hc) + _non_none(ba_shard_plan)
                    attn_plans = _attention_plans(attention, is_qsa=True)
                    self.pipelined_reductions.append((
                        ConcurrentGatherShards(ag_0, workspace=workspaces, session=session, parallel_plans=attn_hc_plans),
                        ConcurrentGatherShards(ag_1, workspace=workspaces, session=session, parallel_plans=attn_plans),
                        None, None, None, None, None, None,
                    ))
                elif self.pipelined_prefill:
                    self.pipelined_reductions.append((None, None, None, None))
                elif runtime is not None:
                    self.reductions.append((None, None))
                if progress is not None:
                    progress(f"prepared {name} layer {index + 1}/{g.num_hidden_layers}")
                continue
            mlp_hc_scratch = tail_scratch if is_single_row_tail else hc_scratch
            mlp_hc_runtime = tail_runtime if is_single_row_tail else runtime
            mlp_mxfp8_mode = None
            shared_encoding = None
            if (
                can_fuse_hc_mxfp8
                and not is_single_row_tail
                and layer_weights.moe is not None
                and isinstance(layer_weights.moe.shared.gate_up, MXFP8LinearWeight)
            ):
                mlp_mxfp8_mode = "bf16_and_mxfp8"
                shared_encoding = hc_mxfp8_example
            mlp_hc = PreparedHyperconnection(module.mlp_hyper_connection, mlp_hc_scratch.hyperconnection,
                priming_state=mlp_hc_scratch.residual, session=session, name=f"{prefix}.mlp_hc",
                runtime=mlp_hc_runtime, coordinator=coordinator, allow_triton_gate=allow_hc_triton_gate,
                mxfp8_output_mode=mlp_mxfp8_mode,
                emit_mxfp8_scale_rows=False)
            if is_single_row_tail:
                moe = PreparedQwenMoe(tail_scratch.hyperconnection.block_input, layer_weights.moe,
                    session=session, name=f"{prefix}.moe", scratch=tail_scratch.moe,
                    workspace=workspaces, projection_workspace=workspaces, prefill=False,
                    num_valid_tokens=None, dense_activation_mode=dense_activation_mode)
            else:
                # Pipelined prefill overlaps cooperative routed experts on the main
                # stream with auxiliary-stream collectives; reserving SMs keeps the
                # cooperative grid below the active SM count so concurrent collective
                # CTAs can dispatch without deadlocking the hardware scheduler.
                from hyperflare_recipes.components.collectives import _collective_reserve_sms

                moe_reserve_sms = _collective_reserve_sms(runtime) if self.pipelined_prefill else 0
                moe = PreparedQwenMoe(source, layer_weights.moe, session=session, name=f"{prefix}.moe",
                    scratch=layer_scratch.moe, workspace=workspaces,
                    projection_workspace=workspaces, prefill=state.mode == "prefill",
                    num_valid_tokens=state.gdn.num_tokens,
                    reserve_sms=moe_reserve_sms,
                    shard_source=shard_scratch.hyperconnection.block_input if layer_sharded else None,
                    allow_row_shard_a4=bool(layer_sharded and allow_triton_gate and ffn_a4_buffers is not None),
                    local_shared_scratch=local_shared_scratch if layer_sharded else None,
                    shared_encoding=shared_encoding, dense_activation_mode=dense_activation_mode)
            self.layers.append((attn_hc, attention, mlp_hc, moe))
            if is_single_row_tail:
                self.row_shard_ffn_pack.append("bf16_routes")
                if layer_sharded:
                    from hyperflare_recipes.components.collectives import (
                        ConcurrentGatherShards,
                        PreparedAllReduce,
                        PreparedGatherShards,
                    )

                    ag_0 = PreparedGatherShards(ag_att_in, ag_att_out, runtime=runtime, session=session,
                        coordinator=coordinator, name=f"{prefix}.attn_gather.0")
                    ag_1 = PreparedGatherShards(ag_att_in, ag_att_out, runtime=runtime, session=session,
                        coordinator=coordinator, name=f"{prefix}.attn_gather.1")
                    attn_hc_plans = _hc_plans(attn_hc) + _non_none(ba_shard_plan)
                    attn_plans = _attention_plans(attention, is_qsa=True)
                    self.pipelined_reductions.append((
                        ConcurrentGatherShards(ag_0, workspace=workspaces, session=session, parallel_plans=attn_hc_plans),
                        ConcurrentGatherShards(ag_1, workspace=workspaces, session=session, parallel_plans=attn_plans),
                        None, None, None, None, None, None,
                    ))
                    # Pack the final live row's partial attention output, owning-rank residual,
                    # and owning-rank injection logits into one aligned BF16 all-reduce so every
                    # rank enters the single-row MLP tail identically.
                    align = 64 * self.world_size
                    tail_cols = (g.hidden_size + g.residual_width + g.hc_count + align - 1) // align * align
                    self._tail_pack_cols = tail_cols
                    tail_in = torch.zeros((1, tail_cols), dtype=torch.bfloat16, device=tail_scratch.hidden.device)
                    tail_out = torch.empty_like(tail_in)
                    self._tail_reductions = (
                        PreparedAllReduce(tail_in, tail_out,
                            runtime=tail_runtime, session=session, coordinator=coordinator,
                            name=f"{prefix}.attention_reduce"),
                        PreparedAllReduce(moe.output, tail_scratch.hidden,
                            runtime=tail_runtime, session=session, coordinator=coordinator,
                            name=f"{prefix}.moe_reduce",
                            has_addend=not getattr(moe.experts, "reduces_into_shared", False)),
                    )
                elif self.pipelined_prefill:
                    from hyperflare_recipes.components.collectives import PreparedAllReduce

                    self.pipelined_reductions.append((None, None, None, None))
                    self._tail_reductions = (
                        PreparedAllReduce(tail_scratch.qsa.output, tail_scratch.hidden,
                            runtime=tail_runtime, session=session, coordinator=coordinator,
                            name=f"{prefix}.attention_reduce"),
                        PreparedAllReduce(moe.output, tail_scratch.hidden,
                            runtime=tail_runtime, session=session, coordinator=coordinator,
                            name=f"{prefix}.moe_reduce",
                            has_addend=not getattr(moe.experts, "reduces_into_shared", False)),
                    )
                elif runtime is not None:
                    from hyperflare_recipes.components.collectives import PreparedAllReduce

                    self.reductions.append((
                        PreparedAllReduce(tail_scratch.qsa.output, tail_scratch.hidden,
                            runtime=tail_runtime, session=session, coordinator=coordinator,
                            name=f"{prefix}.attention_reduce"),
                        PreparedAllReduce(moe.output, tail_scratch.hidden,
                            runtime=tail_runtime, session=session, coordinator=coordinator,
                            name=f"{prefix}.moe_reduce",
                            has_addend=not getattr(moe.experts, "reduces_into_shared", False)),
                    ))
            elif layer_sharded:
                from hyperflare_recipes.components.collectives import (
                    ConcurrentGatherShards,
                    ConcurrentReduceScatter,
                    PreparedGatherShards,
                    PreparedReduceScatter,
                )

                ffn_pack_mode = (
                    "a4_routes"
                    if (ffn_a4_buffers is not None and getattr(moe, "supports_row_shard_a4", False))
                    else "bf16_routes"
                )
                if ffn_pack_mode == "a4_routes" and not warmed_a4_route_pack and source.is_cuda:
                    from hyperflare_recipes.components.row_shard_pack import warmup_a4_route_pack

                    warmup_a4_route_pack(
                        self.shard_tokens,
                        half,
                        hidden=g.hidden_size,
                        top_k=g.num_experts_per_tok,
                        device=source.device,
                    )
                    warmed_a4_route_pack = True
                self.row_shard_ffn_pack.append(ffn_pack_mode)
                ag_ffn_in, ag_ffn_out = (
                    ffn_a4_buffers if ffn_pack_mode == "a4_routes" else (ffn_local_packed, ffn_full_packed)
                )
                attn_gather_0 = PreparedGatherShards(ag_att_in, ag_att_out, runtime=runtime, session=session,
                    coordinator=coordinator, name=f"{prefix}.attn_gather.0")
                attn_gather_1 = PreparedGatherShards(ag_att_in, ag_att_out, runtime=runtime, session=session,
                    coordinator=coordinator, name=f"{prefix}.attn_gather.1")
                att_rs_0 = PreparedReduceScatter(attention.scratch.output, shard_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_rs.0")
                att_rs_1 = PreparedReduceScatter(attention.scratch.output, shard_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_rs.1")
                ffn_gather_0 = PreparedGatherShards(ag_ffn_in, ag_ffn_out,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.ffn_gather.0")
                ffn_gather_1 = PreparedGatherShards(ag_ffn_in, ag_ffn_out,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.ffn_gather.1")
                mlp_rs_0 = PreparedReduceScatter(moe.output, shard_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_rs.0")
                mlp_rs_1 = PreparedReduceScatter(moe.output, shard_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_rs.1")
                attn_hc_plans = _hc_plans(attn_hc) + _non_none(ba_shard_plan)
                attn_plans = _attention_plans(attention, is_qsa=index % 4 == 3)
                shard_prep_plans = _hc_plans(mlp_hc) + _moe_shard_plans(moe)
                moe_compute_plans = _moe_compute_plans(moe)
                local_shared_plans = _local_shared_plans(moe)
                self.pipelined_reductions.append((
                    ConcurrentGatherShards(attn_gather_0, workspace=workspaces, session=session,
                        parallel_plans=attn_hc_plans),
                    ConcurrentGatherShards(attn_gather_1, workspace=workspaces, session=session,
                        parallel_plans=attn_plans),
                    ConcurrentReduceScatter(att_rs_0, workspace=workspaces, session=session,
                        parallel_plans=attn_plans),
                    ConcurrentReduceScatter(att_rs_1, workspace=workspaces, session=session,
                        parallel_plans=moe_compute_plans),
                    ConcurrentGatherShards(ffn_gather_0, workspace=workspaces, session=session,
                        parallel_plans=attn_plans + local_shared_plans),
                    ConcurrentGatherShards(ffn_gather_1, workspace=workspaces, session=session,
                        parallel_plans=_hc_plans(mlp_hc) + local_shared_plans),
                    ConcurrentReduceScatter(mlp_rs_0, workspace=workspaces, session=session,
                        parallel_plans=shard_prep_plans),
                    ConcurrentReduceScatter(mlp_rs_1, workspace=workspaces, session=session,
                        parallel_plans=_hc_plans(mlp_hc)),
                ))
            elif self.pipelined_prefill:
                self.row_shard_ffn_pack.append("bf16_routes")
                from hyperflare_recipes.components.collectives import ConcurrentAllReduce, PreparedAllReduce

                att_reduce_0 = PreparedAllReduce(attention.scratch.output, layer_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_reduce.0")
                att_reduce_1 = PreparedAllReduce(attention.scratch.output, layer_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_reduce.1")
                mlp_reduce_0 = PreparedAllReduce(moe.output, layer_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_reduce.0")
                mlp_reduce_1 = PreparedAllReduce(moe.output, layer_scratch.hidden,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_reduce.1")
                attn_plans = _hc_plans(attn_hc) + _attention_plans(attention, is_qsa=index % 4 == 3)
                moe_plans = _hc_plans(mlp_hc) + _moe_plans(moe)
                self.pipelined_reductions.append((
                    ConcurrentAllReduce(att_reduce_0, workspace=workspaces, session=session,
                        parallel_plans=attn_plans),
                    ConcurrentAllReduce(att_reduce_1, workspace=workspaces, session=session,
                        parallel_plans=moe_plans),
                    ConcurrentAllReduce(mlp_reduce_0, workspace=workspaces, session=session,
                        parallel_plans=moe_plans),
                    ConcurrentAllReduce(mlp_reduce_1, workspace=workspaces, session=session,
                        parallel_plans=_hc_plans(mlp_hc)),
                ))
            elif runtime is not None:
                self.row_shard_ffn_pack.append("bf16_routes")
                from hyperflare_recipes.components.collectives import PreparedAllReduce

                self.reductions.append((
                    PreparedAllReduce(attention.scratch.output, scratch.hidden,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.attention_reduce"),
                    PreparedAllReduce(moe.output, scratch.hidden,
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{prefix}.moe_reduce",
                        has_addend=not getattr(moe.experts, "reduces_into_shared", False)),
                ))
            else:
                self.row_shard_ffn_pack.append("bf16_routes")
            if progress is not None:
                progress(f"prepared {name} layer {index + 1}/{g.num_hidden_layers}")
        module = language.layers[1].ple
        self.ple = PreparedPLE(module,
            {key: getattr(module, key).weight for key in ("key_proj", "value_proj")},
            scratch.residual, scratch.ple, state.pool.ple_convolution, state.ple, ple_table,
            mode=state.mode, session=session, name=f"{name}.ple", workspace=workspaces,
            partitions=getattr(state, "ple_partitions", None),
            runtime=runtime if barrier_runtime is None else barrier_runtime, coordinator=coordinator,
            lookahead_inputs=lookahead_inputs if state.mode == "prefill" else None,
            allow_fused_triton=allow_triton_gate)
        if (
            not self.reductions
            and not self.row_shard_dma
            and not self.pipelined_prefill
            and len(self.layers) > 0
        ):
            layer0_hc = self.layers[0][0]
            fused_embed_init = layer0_hc.prepare_embed_init()
            if getattr(layer0_hc.gate, "outputs_mxfp8", False) and not fused_embed_init:
                raise RuntimeError(
                    f"{name}.layer0: gate.outputs_mxfp8 requires prepare_embed_init() to succeed"
                )
        if (
            not self.row_shard_dma
            and not self.pipelined_prefill
            and len(self.layers) > 1
        ):
            layer1_hc = self.layers[1][0]
            fused_ple_down = (
                not self.reductions
                and self.ple.prepare_residual_down_mix(layer1_hc)
            )
            if getattr(layer1_hc.gate, "outputs_mxfp8", False) and not fused_ple_down:
                raise RuntimeError(
                    f"{name}.layer1: gate.outputs_mxfp8 requires ple.prepare_residual_down_mix() to succeed"
                )
            if not fused_ple_down:
                self.ple.prepare_residual_norm(layer1_hc.norm_gain, eps=layer1_hc.eps)
        if self._single_row_final_mixer:
            final_hc_scratch = tail_scratch
            final_mixer_runtime = tail_runtime
        else:
            final_hc_scratch = shard_scratch if self.row_shard_dma else scratch
            final_mixer_runtime = runtime
        self.final_mixer = (
            PreparedHyperconnection(language.hyper_connection_mixer,
                replace(final_hc_scratch.hyperconnection, block_input=final_hc_scratch.hidden),
                priming_state=final_hc_scratch.residual,
                session=session, name=f"{name}.final_mixer", runtime=final_mixer_runtime, coordinator=coordinator,
                allow_triton_gate=allow_hc_triton_gate)
            if self.sample else None
        )
        if self.row_shard_dma:
            from hyperflare_recipes.components.collectives import PreparedChunkedGatherShards, PreparedGatherShards

            if self.sample and not self._single_row_final_mixer:
                self.final_hidden_gather_a = PreparedGatherShards(
                    shard_scratch.hidden, layer_scratch.hidden, runtime=runtime, session=session,
                    coordinator=coordinator, name=f"{name}.final_hidden_gather.a")
                self.final_hidden_gather_b = PreparedGatherShards(
                    shard_scratch.hidden, layer_scratch.hidden, runtime=runtime, session=session,
                    coordinator=coordinator, name=f"{name}.final_hidden_gather.b")
            if self._needs_full_residual:
                self.final_res_gather_a = PreparedChunkedGatherShards(
                    shard_scratch.residual, layer_scratch.residual, runtime=runtime, session=session,
                    coordinator=coordinator, name=f"{name}.final_res_gather.a")
                self.final_res_gather_b = PreparedChunkedGatherShards(
                    shard_scratch.residual, layer_scratch.residual, runtime=runtime, session=session,
                    coordinator=coordinator, name=f"{name}.final_res_gather.b")
        allow_triton_combine_norm = state.mode == "prefill" and not verification
        from hyperflare_recipes.components.hyperconnection_decode_pdl import (
            decode_combine_mix_pdl_max_tokens,
        )

        allow_decode_combine_mix = (
            state.mode == "decode"
            and not self.pipelined_prefill
            and not self.row_shard_dma
            and self.tokens <= decode_combine_mix_pdl_max_tokens(layer_scratch.residual.device)
        )
        allow_combine_mix = (
            (allow_triton_combine_norm or allow_decode_combine_mix)
            and not self.pipelined_prefill
            and not self.row_shard_dma
        )
        self._fused_steering_tensors = {}
        steering_sidecar = getattr(weights, "steering", None)
        for index, (attn_hc, _, mlp_hc, moe) in enumerate(self.layers):
            if mlp_hc is None:
                continue
            hc_scratch = shard_scratch if (self.row_shard_dma and index >= 1) else layer_scratch
            attn_priming = (
                tail_scratch.residual
                if self.last_layer_single_row_tail and index == last_index
                else hc_scratch.residual
            )
            layer_st = None if steering_sidecar is None else steering_sidecar.layers.get(index)
            st_rank, st_oblique = _fused_steering_spec(layer_st, g.hidden_size)
            attn_hc.prepare_combine_norm(mlp_hc, priming_state=attn_priming,
                session=session, name=f"{name}.layer{index}.attn_combine_norm",
                allow_triton_combine_norm=allow_triton_combine_norm,
                allow_combine_mix=allow_combine_mix,
                steer_rank=st_rank, steer_oblique=st_oblique)
            if layer_st is not None and getattr(attn_hc, "has_fused_steering", False):
                self._fused_steering_tensors[index] = _cached_fused_steering_tensors(
                    steering_sidecar, index, st_rank
                )
            mlp_uses_combine_only = self._mlp_uses_combine_only(index)
            fuse_mlp = (
                (allow_triton_combine_norm or allow_decode_combine_mix)
                and not self.pipelined_prefill
                and not self.row_shard_dma
                and not self.reductions
                and moe is not None
                and not getattr(getattr(moe, "experts", None), "reduces_into_shared", False)
            )
            if not mlp_uses_combine_only:
                following = self.layers[index + 1][0] if index + 1 < len(self.layers) else self.final_mixer
                mlp_hc.prepare_combine_norm(following, priming_state=hc_scratch.residual,
                    session=session, name=f"{name}.layer{index}.mlp_combine_norm",
                    fuse_mlp=fuse_mlp, allow_triton_combine_norm=allow_triton_combine_norm,
                    allow_combine_mix=allow_combine_mix)
            elif fuse_mlp and allow_triton_combine_norm and can_fuse_hc_mxfp8:
                mlp_hc.prepare_combine_only_mlp()
        if self.row_shard_dma or self.pipelined_prefill:
            from hyperflare_recipes.components.collectives import _collective_reserve_sms

            def _register_collective_parallel(op, *plans):
                required_sms = _collective_reserve_sms(getattr(op, "runtime", None))
                for plan in plans:
                    workspaces.register_parallel(op.plan, plan, reserve_sms=required_sms)

        if self.row_shard_dma:
            for index, (attn_hc, attention, mlp_hc, _) in enumerate(self.layers):
                if index == 0:
                    _, cr_att_1, cr_mlp_0, _ = self.pipelined_reductions[0]
                    if mlp_hc is not None and "combine_norm" in attn_hc.plans:
                        attn_cn = attn_hc.plans["combine_norm"]
                        _register_collective_parallel(cr_att_1.reduce, attn_cn)
                        _register_collective_parallel(cr_mlp_0.reduce, attn_cn)
                    continue
                (cr_ag_0, _, _, _, cr_ffn_0, cr_ffn_1, cr_mlp_0, cr_mlp_1) = self.pipelined_reductions[index]
                if mlp_hc is not None and cr_mlp_0 is not None:
                    if "combine_norm" in attn_hc.plans:
                        attn_cn = attn_hc.plans["combine_norm"]
                        _register_collective_parallel(cr_mlp_0.reduce, attn_cn)
                        _register_collective_parallel(cr_ffn_0.gather, attn_cn)
                    if "combine_norm" in mlp_hc.plans:
                        _register_collective_parallel(cr_ffn_1.gather, mlp_hc.plans["combine_norm"])
                        _register_collective_parallel(cr_mlp_1.reduce, mlp_hc.plans["combine_norm"])
                if index >= 2:
                    prev_cr_ffn_1 = self.pipelined_reductions[index - 1][5]
                    prev_cr_mlp_1 = self.pipelined_reductions[index - 1][7]
                    prev_moe = self.layers[index - 1][3]
                    ba_shard_plan = getattr(getattr(attention, "ba_shard_projection", None), "plan", None)
                    _register_collective_parallel(prev_cr_ffn_1.gather, *(_hc_plans(attn_hc) + _non_none(ba_shard_plan)))
                    _register_collective_parallel(cr_ag_0.gather, *_moe_compute_plans(prev_moe))
                    _register_collective_parallel(prev_cr_mlp_1.reduce, *_attention_plans(attention, is_qsa=index % 4 == 3))
        elif self.pipelined_prefill:
            for index, (attn_hc, attention, mlp_hc, _) in enumerate(self.layers):
                cr_att_0, cr_att_1, cr_mlp_0, cr_mlp_1 = self.pipelined_reductions[index]
                if mlp_hc is not None and cr_att_1 is not None:
                    attn_cn = attn_hc.plans.get("combine_norm")
                    if attn_cn is not None:
                        _register_collective_parallel(cr_att_1.reduce, attn_cn)
                        _register_collective_parallel(cr_mlp_0.reduce, attn_cn)
                    if index > 0 and "combine_norm" in mlp_hc.plans:
                        _register_collective_parallel(cr_mlp_1.reduce, mlp_hc.plans["combine_norm"])
                if index >= 2:
                    prev_cr_mlp_1 = self.pipelined_reductions[index - 1][3]
                    prev_mlp_cn = self.layers[index - 1][2].plans.get("combine_norm")
                    if cr_att_0 is not None and prev_mlp_cn is not None:
                        _register_collective_parallel(cr_att_0.reduce, prev_mlp_cn)
                    _register_collective_parallel(
                        prev_cr_mlp_1.reduce,
                        *(_hc_plans(attn_hc) + _attention_plans(attention, is_qsa=index % 4 == 3)),
                    )
        if self.sample:
            if self._single_row_final_mixer:
                state.prepare_hidden(scratch.hidden[:1], scratch.sample_hidden, single_row=True)
            else:
                state.prepare_hidden(scratch.hidden, scratch.sample_hidden)
        else:
            state.prepare_rope_delta()
        if self._single_row_residual:
            state.prepare_residual(scratch.residual[:1], single_row=True)
        else:
            state.prepare_residual(scratch.residual)
        if vocabulary_parallel and not verification:
            raise ValueError("vocabulary-parallel Qwen decoder requires verification mode")
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.local_logits = None
        lm_head_weight = getattr(weights, "target_lm_head", weights.tree.lm_head.weight)
        if not self.sample:
            self.lm_head = None
        elif vocabulary_runtime is None:
            local_out = scratch.local_logits if (self.vocabulary_parallel and scratch.local_logits is not None) else scratch.logits
            if lm_head_weight is None or isinstance(lm_head_weight, torch.Tensor):
                self.lm_head = UnquantizedProjection(scratch.sample_hidden, lm_head_weight,
                    local_out, session=session, name=f"{name}.lm_head")
            else:
                from hyperflare_recipes.components.linear import QuantizedProjection

                self.lm_head = QuantizedProjection(scratch.sample_hidden, lm_head_weight,
                    local_out, session=session, name=f"{name}.lm_head",
                    activation_mode=dense_activation_mode, workspace=workspaces)
            self.local_logits = local_out
        else:
            from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

            self.lm_head = PreparedVocabularyProjection(scratch.sample_hidden, lm_head_weight,
                scratch.local_logits, scratch.local_logits if self.vocabulary_parallel else scratch.logits,
                runtime=vocabulary_runtime, session=session,
                coordinator=coordinator, name=f"{name}.lm_head",
                gather=not self.vocabulary_parallel,
                activation_mode=dense_activation_mode, workspace=workspaces)
            self.local_logits = scratch.local_logits
        self.scoring = None if scoring is None else scoring.prepare(scratch.hidden, lm_head_weight,
            vocabulary=g.vocab_size, valid_vocabulary=getattr(g, "valid_vocab_size", g.vocab_size),
            session=session, coordinator=coordinator, name=name + ".prompt")
        self.sampler = None
        self.completion_recorder = None
        if not verification:
            state, inputs = self.state, self.state.inputs
            if self.sample:
                from ignition.components.sampling import PreparedSampling

                self.sampler = PreparedSampling(self.scratch.logits, state.requests,
                    inputs.row_slot_ids[:state.rows], inputs.row_generations[:state.rows],
                    inputs.live_rows, completion, frame_index, submission_sequence,
                    sample_enabled=inputs.sample_enabled[:state.rows], workspace=sampling_workspace,
                    grammar_delivery=self.grammar_delivery if self.grammar_delivery is not None else False)
                self.sampler.prepare()
                from hyperflare_recipes.components.collectives import prepare_sampling_broadcast

                prepare_sampling_broadcast(self.sampler, runtime=vocabulary_runtime if result_runtime is None else result_runtime,
                    session=session,
                    coordinator=coordinator, name=name + ".sampling")
            else:
                from ignition.components.sampling import PreparedCompletion

                self.completion_recorder = PreparedCompletion(state.requests,
                    inputs.row_slot_ids[:state.rows], inputs.row_generations[:state.rows],
                    inputs.live_rows, completion, frame_index, submission_sequence)
                self.completion_recorder.prepare()

    def capture_context(self, metadata, draft_config, *, compact_prefill=False, examples=None):
        from hyperflare_recipes.components.dflash2 import PreparedContextCapture
        from ignition.preparation.examples import declaration_tensor

        if getattr(self, "_functional_requested", False):
            raise RuntimeError("context capture must be configured before functional conversion")
        if self.last_layer_cache_only and (len(self.layers) - 1) in draft_config.target_layers:
            raise ValueError("cannot capture context from a cache-only final layer")
        if self.last_layer_single_row_tail and (len(self.layers) - 1) in draft_config.target_layers:
            raise ValueError("cannot capture context from a single-row final layer")
        self.capture_mixed_input = bool(self.geometry.dflash_capture_mixed_input)
        if self.capture_mixed_input and any(layer + 1 >= len(self.layers) for layer in draft_config.target_layers):
            raise ValueError("mixed-input context capture requires a following decoder layer for every target tap")
        if self.capture_mixed_input and getattr(self, "row_shard_dma", False):
            for layer in draft_config.target_layers:
                tap_index = layer + 1
                if self.row_shard_att_pack[tap_index].mode == "mxfp8":
                    self.layers[tap_index][0].enable_bf16_with_mxfp8()
        if self.capture_mixed_input:
            for layer in draft_config.target_layers:
                next_gate = getattr(self.layers[layer + 1][0], "gate", None)
                if hasattr(next_gate, "enable_bf16_output"):
                    next_gate.enable_bf16_output()
        self.context_layers = draft_config.target_layers
        self.context_capture = PreparedContextCapture(metadata,
            self.geometry.hidden_size * len(self.context_layers), draft_config.attention.window,
            compact_prefill=compact_prefill)
        self.auxiliary = declaration_tensor(examples, "dflash.decoder.auxiliary",
            self.context_capture.shape, torch.bfloat16, self.context_capture.device)

    def _capture_context_layer(
        self, capture, layer_index: int, res_a: torch.Tensor, res_b: torch.Tensor | None = None
    ):
        mixed = self.capture_mixed_input
        hidden_size = self.geometry.hidden_size
        column = self.context_layers.index(layer_index) * hidden_size
        _, indices, _ = capture
        if indices is None:
            if mixed:
                features = res_a if res_b is None else torch.cat((res_a, res_b), dim=0)
            elif res_b is None:
                features = res_a.view(-1, 4, hidden_size).mean(dim=1)
            else:
                features = torch.cat(
                    (res_a.view(-1, 4, hidden_size).mean(dim=1), res_b.view(-1, 4, hidden_size).mean(dim=1)),
                    dim=0,
                )
            self.context_capture(capture, features, column)
            return
        if res_b is None:
            selected = res_a[indices]
        else:
            half = res_a.shape[0]
            selected = torch.where(
                (indices < half)[:, None],
                res_a[indices.clamp(max=half - 1)],
                res_b[(indices - half).clamp(min=0)],
            )
        features = selected if mixed else selected.view(-1, 4, hidden_size).mean(dim=1)
        self.context_capture.write_selected(capture, features, column)

    def _capture_context_layer_sharded(
        self, capture, sharded_slots: dict[int, torch.Tensor],
        layer_index: int, res_a: torch.Tensor, res_b: torch.Tensor
    ) -> None:
        mixed = self.capture_mixed_input
        hidden_size = self.geometry.hidden_size
        _, indices, live = capture
        st = self.shard_tokens
        if indices is None:
            local = torch.zeros((2 * self.half_tokens, hidden_size), dtype=torch.bfloat16, device=res_a.device)
            feat_a = res_a if mixed else res_a.view(-1, 4, hidden_size).mean(dim=1)
            feat_b = res_b if mixed else res_b.view(-1, 4, hidden_size).mean(dim=1)
            local.index_copy_(0, self.shard_rows_a, feat_a)
            local.index_copy_(0, self.shard_rows_b, feat_b)
            sharded_slots[layer_index] = local
            return
        s0 = self.shard_offset_a
        s1 = self.shard_offset_b
        in_a = (indices >= s0) & (indices < s0 + st)
        in_b = (indices >= s1) & (indices < s1 + st)
        idx_a = (indices - s0).clamp(0, st - 1)
        idx_b = (indices - s1).clamp(0, st - 1)
        selected = torch.where(in_a[:, None], res_a[idx_a], res_b[idx_b])
        owned = (in_a | in_b) if live is None else ((in_a | in_b) & live)
        features = selected if mixed else selected.view(-1, 4, hidden_size).mean(dim=1)
        sharded_slots[layer_index] = torch.where(owned[:, None], features, 0)

    def _finish_sharded_context_capture(self, capture, sharded_slots: dict[int, torch.Tensor], *, dependencies=()):
        if self.context_capture_reduce is None or not self.sharded_context_layers:
            return None
        hidden_size = self.geometry.hidden_size
        ordered = [sharded_slots[layer_index] for layer_index in self.sharded_context_layers]
        reduced = self.context_capture_reduce(torch.cat(ordered, dim=0), dependencies=dependencies)
        rows = ordered[0].shape[0]
        output = capture[0]
        for slot, layer_index in enumerate(self.sharded_context_layers):
            column = self.context_layers.index(layer_index) * hidden_size
            output[:, column:column + hidden_size].copy_(reduced[slot * rows:(slot + 1) * rows])
        return reduced

    def functional(self, *, session):
        if getattr(self, "_functional_requested", False):
            return self
        if getattr(self, "residual_output", None) is not None:
            if getattr(self, "last_layer_cache_only", False):
                raise ValueError("cannot retain residual output from a cache-only final layer")
            if getattr(self, "last_layer_single_row_tail", False):
                raise ValueError("cannot retain residual output from a single-row final layer")
        self._functional_requested = True
        self.embedding.functional(session=session, dynamic_inputs=True)
        for index, (attn_hc, attention, mlp_hc, moe) in enumerate(self.layers):
            attn_hc.functional(session=session)
            if index % 4 != 3:
                attention.functional(session=session, dynamic_metadata=True)
            else:
                attention.functional(session=session)
            if mlp_hc is not None:
                mlp_hc.functional(session=session)
            if moe is not None:
                moe.functional(session=session)
        for pair in self.reductions:
            for reduction in pair:
                if reduction is not None:
                    reduction.functional(session=session)
        for group in self.pipelined_reductions:
            for reduction in group:
                if reduction is not None:
                    reduction.functional(session=session)
        for reduction in self._tail_reductions:
            reduction.functional(session=session)
        self.ple.functional(session=session)
        if self.final_mixer is not None:
            self.final_mixer.functional(session=session)
        if self.row_shard_dma:
            if self.residual_output is not None and self.final_res_gather_a is None:
                from hyperflare_recipes.components.collectives import PreparedChunkedGatherShards

                if not PreparedChunkedGatherShards.fits(
                    self._runtime,
                    self.scratch.residual[:self.shard_tokens],
                    self.scratch.residual[:self.half_tokens],
                ):
                    raise ValueError(
                        "row-sharded pipelined prefill cannot gather full residual output: "
                        "PreparedChunkedGatherShards does not fit the collective runtime"
                    )
                if self._single_row_residual:
                    self._single_row_residual = False
                    self.state.prepare_residual(self.scratch.residual, single_row=False)
                self.final_res_gather_a = PreparedChunkedGatherShards(
                    self.scratch.residual[:self.shard_tokens], self.scratch.residual[:self.half_tokens],
                    runtime=self._runtime, session=session, coordinator=self._coordinator,
                    name=f"{self._name}.final_res_gather.a")
                self.final_res_gather_b = PreparedChunkedGatherShards(
                    self.scratch.residual[:self.shard_tokens], self.scratch.residual[:self.half_tokens],
                    runtime=self._runtime, session=session, coordinator=self._coordinator,
                    name=f"{self._name}.final_res_gather.b")
                self.final_row_reduce = None
            elif (
                self.final_res_gather_a is None
                and not self.last_layer_single_row_tail
                and (self._single_row_final_mixer or self._single_row_residual)
            ):
                from hyperflare_recipes.components.collectives import PreparedAllReduce

                dev = self.scratch.residual.device
                g = getattr(self, "geometry", QWEN38_GEOMETRY)
                row_in = torch.zeros((1, g.residual_width), dtype=torch.bfloat16, device=dev)
                row_out = torch.empty_like(row_in)
                row_rt = self._barrier_runtime if self._barrier_runtime is not None else self._runtime
                if not _allreduce_accepts(row_rt, row_in):
                    raise ValueError("row-sharded final row reduction requires an eligible lossless reduction runtime")
                self.final_row_reduce = PreparedAllReduce(
                    row_in, row_out, runtime=row_rt, session=session,
                    coordinator=self._coordinator, name=f"{self._name}.final_row_reduce",
                )
            for gather in (self.final_hidden_gather_a, self.final_hidden_gather_b,
                           self.final_res_gather_a, self.final_res_gather_b, self.final_row_reduce):
                if gather is not None:
                    gather.functional(session=session)
            if self.context_capture is not None:
                self.sharded_context_layers = tuple(l for l in self.context_layers if self.capture_mixed_input or l >= 1)
                if self.sharded_context_layers:
                    from hyperflare_recipes.components.collectives import PreparedChunkedAllReduce

                    rows_total = len(self.sharded_context_layers) * self.context_capture.shape[0]
                    dev = self.context_capture.device
                    g = getattr(self, "geometry", QWEN38_GEOMETRY)
                    ctx_in = torch.zeros((rows_total, g.hidden_size), dtype=torch.bfloat16, device=dev)
                    ctx_out = torch.empty_like(ctx_in)
                    ctx_rt = None
                    for candidate in (self._runtime, self._barrier_runtime):
                        if _chunked_allreduce_accepts(candidate, ctx_in):
                            ctx_rt = candidate
                            break
                    if ctx_rt is None:
                        raise ValueError("sharded context capture requires an eligible lossless reduction runtime")
                    self.context_capture_reduce = PreparedChunkedAllReduce(
                        ctx_in, ctx_out, runtime=ctx_rt, session=session,
                        coordinator=self._coordinator, name=f"{self._name}.context_capture_reduce",
                    ).functional(session=session)
        if self.lm_head is not None:
            self.lm_head.functional(session=session)
        if self.sampler is not None:
            self.sampler.functional(session=session)
        if self.context_capture is not None:
            self.context_capture = self.context_capture.functional()
        if self.embedding_injection is not None:
            self.embedding_injection.functional()
        if self.tether_ple_inactive is not None:
            self.tether_ple_inactive.functional(session=session)
        return self

    def release_outputs(self):
        self.state.functional()
        self.scratch = self.residual_output = None
        self.auxiliary = None
        self.local_logits = None
        self._runtime = self._barrier_runtime = self._coordinator = None

    @staticmethod
    def _prepare_ffn_shard(
        moe,
        mixed_shard: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from hyperflare_recipes.components.moe import RouteRecord

        route_ids, route_weights, gate = (
            moe.route_shard_runtime(mixed_shard)
            if num_valid_tokens is None
            else moe.route_shard_runtime(mixed_shard, num_valid_tokens=num_valid_tokens)
        )
        packed_routes = RouteRecord.empty(route_ids.shape[0], route_ids.shape[1], route_ids.device)
        packed_routes.write(route_ids, route_weights)
        # Pad the [st, 1] BF16 shared gate so total packed row width is 32-aligned (64 bytes).
        base_cols = mixed_shard.shape[1] + packed_routes.packed.shape[1]
        pad_cols = ((base_cols + 1 + 31) // 32) * 32 - base_cols
        return torch.cat((mixed_shard, packed_routes.packed, gate.expand(-1, pad_cols)), dim=1)

    @staticmethod
    def _run_ffn_gathered(moe, packed_full: torch.Tensor) -> torch.Tensor:
        from hyperflare_recipes.components.moe import RouteRecord

        full_rows = packed_full.shape[0]
        hidden_size = getattr(moe, "hidden_size", 2560)
        top_k = getattr(moe, "top_k", 10)
        route_end = hidden_size + 4 * top_k
        mixed_full = packed_full[:, :hidden_size].contiguous()
        route_words = packed_full[:, hidden_size:route_end].contiguous().view(torch.int32)
        route_ids = torch.empty((full_rows, top_k), dtype=torch.int32, device=packed_full.device)
        route_weights = torch.empty((full_rows, top_k), dtype=torch.float32, device=packed_full.device)
        RouteRecord(route_words).read(route_ids, route_weights)
        gate_full = packed_full[:, route_end:route_end + 1]
        return moe.run_gathered_runtime(mixed_full, route_ids, route_weights, gate_full)

    def _prepare_layer_ffn_shard(
        self,
        layer_index: int,
        moe,
        mixed_shard: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor | None] | None]:
        if self.row_shard_ffn_pack[layer_index] == "a4_routes":
            from hyperflare_recipes.components.row_shard_pack import pack_a4_routes

            packed_gate = bool(getattr(moe, "_packed_router_gate", False))
            route_ids, route_weights, shared_gate = moe.route_shard_runtime(
                mixed_shard, include_shared_gate=packed_gate, num_valid_tokens=num_valid_tokens
            )
            x_q, x_sf = moe.a4_quant_shard_runtime(mixed_shard)
            return pack_a4_routes(x_q, x_sf, route_ids, route_weights), (mixed_shard, shared_gate)
        return self._prepare_ffn_shard(moe, mixed_shard, num_valid_tokens=num_valid_tokens), None

    @staticmethod
    def _run_local_shared(
        moe, shared_arg: tuple[torch.Tensor, torch.Tensor | None] | None
    ) -> torch.Tensor | None:
        if shared_arg is None:
            return None
        shared_src, shared_gate = shared_arg
        if shared_gate is not None:
            return moe.local_shared_runtime(shared_src, gate=shared_gate)
        return moe.local_shared_runtime(shared_src)

    def _run_layer_ffn_gathered(self, layer_index: int, moe, packed_full: torch.Tensor) -> torch.Tensor:
        if self.row_shard_ffn_pack[layer_index] == "a4_routes":
            from hyperflare_recipes.components.row_shard_pack import unpack_a4_routes

            x_q, x_sf, route_ids, route_weights = unpack_a4_routes(
                packed_full,
                hidden=self.geometry.hidden_size,
                top_k=self.geometry.num_experts_per_tok,
            )
            return moe.run_gathered_a4_runtime(x_q, x_sf, route_ids, route_weights)
        return self._run_ffn_gathered(moe, packed_full)

    def _mix_att_shard(
        self, layer_index: int, res_sh: torch.Tensor, norm_sh: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        from hyperflare_recipes.components.row_shard_pack import write_extra_into_packed_mxfp8

        attn_hc, attention, _, _ = self.layers[layer_index]
        pack = self.row_shard_att_pack[layer_index]
        if pack.mode == "bf16":
            mixed_bf16, inj = attn_hc.mix_runtime(res_sh, norm_sh)
            return mixed_bf16, inj, mixed_bf16
        mixed_bf16, inj, packed = attn_hc.mix_runtime_mxfp8_packed(
            res_sh, norm_sh, pack_bf16_cols=pack.pack_cols
        )
        if pack.mode == "mxfp8_ba":
            ba_sh = attention.project_ba_shard_runtime(mixed_bf16)
            packed = write_extra_into_packed_mxfp8(packed, ba_sh, hidden=self.geometry.hidden_size)
        return packed, inj, mixed_bf16

    def _capture_mixed_att_shard(
        self,
        capture,
        sharded_slots: dict[int, torch.Tensor],
        layer_index: int,
        mixed_a: torch.Tensor | None,
        mixed_b: torch.Tensor | None,
    ) -> None:
        if self.capture_mixed_input and layer_index in self.context_layers:
            if mixed_a is None or mixed_b is None:
                raise RuntimeError(
                    f"mixed-input context capture for layer {layer_index} requires BF16 mixed output "
                    f"from layer {layer_index + 1}"
                )
            self._capture_context_layer_sharded(capture, sharded_slots, layer_index, mixed_a, mixed_b)

    def _unpack_att_full(self, layer_index: int, gathered: torch.Tensor):
        from hyperflare_recipes.components.row_shard_pack import unpack_mxfp8_to_encoded_bases

        pack = self.row_shard_att_pack[layer_index]
        if pack.mode == "bf16":
            return None, None
        hidden_size = self.geometry.hidden_size
        if pack.mode == "mxfp8_ba":
            return unpack_mxfp8_to_encoded_bases(
                gathered,
                hidden=hidden_size,
                extra_bf16_cols=2 * self.geometry.linear_num_value_heads,
                extra_slice_cols=pack.ba_local_cols,
                extra_col_offset_i32=self.ba_col_offset_i32,
            )
        return unpack_mxfp8_to_encoded_bases(gathered, hidden=hidden_size), None

    def _run_row_shard_dma(self, runtime, residual, capture, *, token_scale=None):
        steering = getattr(self.weights, "steering", None)
        h = self.half_tokens
        gdn_a, gdn_b, qsa_a, qsa_b = _split_prefill_metadata(runtime.gdn, runtime.qsa, h)
        live = runtime.gdn.num_tokens
        valid_a = slice_valid_tokens(live, 0, h)
        valid_b = slice_valid_tokens(live, h, h)
        valid_a_sh = slice_valid_tokens(live, self.shard_offset_a, self.shard_tokens)
        valid_b_sh = slice_valid_tokens(live, self.shard_offset_b, self.shard_tokens)
        # Layer 0 stays un-sharded so PLE runs on the full [tokens, 10240] residual before row sharding.
        attn_hc0, attention0, mlp_hc0, moe0 = self.layers[0]
        cr_att_0, cr_att_1, cr_mlp_0, cr_mlp_1 = self.pipelined_reductions[0]
        res_a, res_b = residual[:h], residual[h:]
        mixed_a, attn_inj_a = attn_hc0.mix_runtime(res_a, None)
        out_a = attention0(mixed_a, metadata=gdn_a)
        p_att_a = cr_att_0.start(out_a, anchors=(res_b,))
        mixed_b, attn_inj_b = attn_hc0.mix_runtime(res_b, None)
        out_b = attention0(mixed_b, metadata=gdn_b)
        att_a = cr_att_0.finish(p_att_a, out_b)
        p_att_b = cr_att_1.start(out_b, dependencies=(att_a,), anchors=(att_a,))
        layer0_steering = None if steering is None else steering.layers.get(0)
        if layer0_steering is not None:
            att_a = steer_attention(att_a, layer0_steering, token_scale[:h])
        res_a, norm_a = attn_hc0.combine_norm_runtime(res_a, att_a, attn_inj_a)
        mixed_a, mlp_inj_a = mlp_hc0.mix_runtime(res_a, norm_a)
        moe_a = moe0(mixed_a, num_valid_tokens=valid_a)
        att_b = cr_att_1.finish(p_att_b, moe_a)
        p_mlp_a = cr_mlp_0.start(moe_a, dependencies=(att_b,), anchors=(att_b,))
        if layer0_steering is not None:
            att_b = steer_attention(att_b, layer0_steering, token_scale[h:])
        res_b, norm_b = attn_hc0.combine_norm_runtime(res_b, att_b, attn_inj_b)
        mixed_b, mlp_inj_b = mlp_hc0.mix_runtime(res_b, norm_b)
        moe_b = moe0(mixed_b, num_valid_tokens=valid_b)
        mlp_a = cr_mlp_0.finish(p_mlp_a, moe_b)
        p_mlp_b = cr_mlp_1.start(moe_b, dependencies=(mlp_a,), anchors=(mlp_a,))
        res_a = mlp_hc0.combine_runtime(res_a, mlp_a, mlp_inj_a)
        mlp_b = cr_mlp_1.finish(p_mlp_b, res_a)
        res_b = mlp_hc0.combine_runtime(res_b, mlp_b, mlp_inj_b)
        residual = torch.cat((res_a, res_b), dim=0)
        if not self.capture_mixed_input and 0 in self.context_layers:
            self._capture_context_layer(capture, 0, residual)

        if hasattr(self.ple, "add_to_residual"):
            residual, _ = self.ple.add_to_residual(residual, runtime.ple, getattr(runtime, "ple_partitions", None))
        else:
            residual.add_(self.ple(residual, runtime.ple, getattr(runtime, "ple_partitions", None)))
        res_a = torch.index_select(residual, 0, self.shard_rows_a)
        res_b = torch.index_select(residual, 0, self.shard_rows_b)
        scale_a = None if steering is None else torch.index_select(token_scale, 0, self.shard_rows_a)
        scale_b = None if steering is None else torch.index_select(token_scale, 0, self.shard_rows_b)
        sharded_ctx_slots: dict[int, torch.Tensor] = {}
        last_layer = len(self.layers) - 1

        # Prologue for Layer 1: gather half-A attention input while preparing half-B so the
        # wavefront loop enters every layer with attn_a_full ready.
        cr_ag_0_1 = self.pipelined_reductions[1][0]
        mixed_a_sh, attn_inj_a, ctx_a_sh = self._mix_att_shard(1, res_a, None)
        p_ag_a = cr_ag_0_1.start(mixed_a_sh, anchors=(res_b,))
        mixed_b_sh, attn_inj_b, ctx_b_sh = self._mix_att_shard(1, res_b, None)
        self._capture_mixed_att_shard(capture, sharded_ctx_slots, 0, ctx_a_sh, ctx_b_sh)
        ctx_a_sh = None
        attn_a_full = cr_ag_0_1.finish(p_ag_a, mixed_b_sh)
        pending_prev_b = None

        for index in range(1, len(self.layers)):
            attn_hc, attention, mlp_hc, moe = self.layers[index]
            (_, cr_ag_1, cr_att_0, cr_att_1,
             cr_ffn_0, cr_ffn_1, cr_mlp_0, cr_mlp_1) = self.pipelined_reductions[index]
            is_qsa = index % 4 == 3
            has_row_gather = is_qsa and attention.sharded is not None and attention.sharded.mode == "row"

            if mlp_hc is None:
                bases_a, _ = self._unpack_att_full(index, attn_a_full)
                attention(attn_a_full, qsa_a, input_encoded_bases=bases_a)
                if pending_prev_b is not None:
                    prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_b, prev_inj_b, prev_shared_b_sh = pending_prev_b
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, attention.state.compressed_k_cache)
                    prev_mlp_b = _add_local_shared_direct(prev_mlp_b, prev_shared_b_sh)
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                    if not self.capture_mixed_input and (index - 1) in self.context_layers:
                        self._capture_context_layer_sharded(capture, sharded_ctx_slots, index - 1, res_a, res_b)
                    mixed_b_sh, _, ctx_b_sh = self._mix_att_shard(index, res_b, norm_b)
                    self._capture_mixed_att_shard(capture, sharded_ctx_slots, index - 1, ctx_a_sh, ctx_b_sh)
                    ctx_a_sh = None
                    ag_b_deps = (prev_mlp_b, mixed_b_sh)
                else:
                    ag_b_deps = (attn_a_full, mixed_b_sh)
                p_ag_b = cr_ag_1.start(mixed_b_sh, dependencies=ag_b_deps)
                attn_b_full = cr_ag_1.finish(p_ag_b, mixed_b_sh)
                bases_b, _ = self._unpack_att_full(index, attn_b_full)
                attention(attn_b_full, qsa_b, input_encoded_bases=bases_b)
                self._finish_sharded_context_capture(
                    capture, sharded_ctx_slots, dependencies=(attn_b_full, attention.state.compressed_k_cache),
                )
                return residual, None

            if self.last_layer_single_row_tail and index == last_layer:
                if has_row_gather:
                    bases_a, _ = self._unpack_att_full(index, attn_a_full)
                    stage_a = attention.pre_gather_runtime(attn_a_full, qsa_a, input_encoded_bases=bases_a)
                    if pending_prev_b is not None:
                        prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_b, prev_inj_b, prev_shared_b_sh = pending_prev_b
                        prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, stage_a.send)
                        gathered_a = attention.gather_row_runtime(stage_a, gather_dependencies=(prev_mlp_b,))
                        prev_mlp_b = _add_local_shared_direct(prev_mlp_b, prev_shared_b_sh)
                        res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                        if not self.capture_mixed_input and (index - 1) in self.context_layers:
                            self._capture_context_layer_sharded(capture, sharded_ctx_slots, index - 1, res_a, res_b)
                        mixed_b_sh, attn_inj_b, ctx_b_sh = self._mix_att_shard(index, res_b, norm_b)
                        self._capture_mixed_att_shard(capture, sharded_ctx_slots, index - 1, ctx_a_sh, ctx_b_sh)
                        ctx_a_sh = None
                        ag_b_deps = (gathered_a, mixed_b_sh)
                        pending_prev_b = None
                    else:
                        gathered_a = attention.gather_row_runtime(stage_a, gather_dependencies=(attn_a_full,))
                        ag_b_deps = (gathered_a, mixed_b_sh)
                    p_ag_b = cr_ag_1.start(mixed_b_sh, dependencies=ag_b_deps, anchors=(gathered_a,))
                    out_a = attention.attend_project_runtime(stage_a, gathered_a)
                    attn_b_full = cr_ag_1.finish(p_ag_b, out_a)
                    bases_b, _ = self._unpack_att_full(index, attn_b_full)
                    stage_b = attention.pre_gather_runtime(attn_b_full, qsa_b, input_encoded_bases=bases_b)
                    gathered_b = attention.gather_row_runtime(stage_b, gather_dependencies=(attn_b_full, out_a))
                    out_b = attention.attend_project_runtime(stage_b, gathered_b)
                else:
                    bases_a, _ = self._unpack_att_full(index, attn_a_full)
                    out_a = attention(attn_a_full, qsa_a, input_encoded_bases=bases_a)
                    if pending_prev_b is not None:
                        prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_b, prev_inj_b, prev_shared_b_sh = pending_prev_b
                        prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, out_a)
                        prev_mlp_b = _add_local_shared_direct(prev_mlp_b, prev_shared_b_sh)
                        res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                        if not self.capture_mixed_input and (index - 1) in self.context_layers:
                            self._capture_context_layer_sharded(capture, sharded_ctx_slots, index - 1, res_a, res_b)
                        mixed_b_sh, attn_inj_b, ctx_b_sh = self._mix_att_shard(index, res_b, norm_b)
                        self._capture_mixed_att_shard(capture, sharded_ctx_slots, index - 1, ctx_a_sh, ctx_b_sh)
                        ctx_a_sh = None
                        ag_b_deps = (prev_mlp_b, mixed_b_sh)
                        pending_prev_b = None
                    else:
                        ag_b_deps = (attn_a_full, mixed_b_sh)
                    p_ag_b = cr_ag_1.start(mixed_b_sh, dependencies=ag_b_deps)
                    attn_b_full = cr_ag_1.finish(p_ag_b, mixed_b_sh)
                    bases_b, _ = self._unpack_att_full(index, attn_b_full)
                    out_b = attention(attn_b_full, qsa_b, input_encoded_bases=bases_b)
                ctx_reduced = self._finish_sharded_context_capture(
                    capture, sharded_ctx_slots, dependencies=(out_a, out_b),
                )
                tail_deps = (out_a, out_b) if ctx_reduced is None else (out_a, out_b, ctx_reduced)
                last_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(0, self.tokens - 1).to(torch.int64)
                in_half_a = (last_idx < h)[:, None]
                last_block_local = torch.where(
                    in_half_a,
                    torch.index_select(out_a, 0, last_idx.clamp(max=h - 1)),
                    torch.index_select(out_b, 0, (last_idx - h).clamp(min=0)),
                )
                s0, s1, st = self.shard_offset_a, self.shard_offset_b, self.shard_tokens
                in_a = (last_idx >= s0) & (last_idx < s0 + st)
                in_b = (last_idx >= s1) & (last_idx < s1 + st)
                idx_a = (last_idx - s0).clamp(0, st - 1)
                idx_b = (last_idx - s1).clamp(0, st - 1)
                row_res_a = torch.index_select(res_a, 0, idx_a)
                row_res_b = torch.index_select(res_b, 0, idx_b)
                local_res = torch.where(
                    in_a[:, None], row_res_a, torch.where(in_b[:, None], row_res_b, torch.zeros_like(row_res_a)),
                )
                row_inj_a = torch.index_select(attn_inj_a, 0, idx_a)
                row_inj_b = torch.index_select(attn_inj_b, 0, idx_b)
                local_inj = torch.where(
                    in_a[:, None], row_inj_a, torch.where(in_b[:, None], row_inj_b, torch.zeros_like(row_inj_a)),
                )
                hidden_size = self.geometry.hidden_size
                residual_width = self.geometry.residual_width
                hc_count = self.geometry.hc_count
                pad_cols = self._tail_pack_cols - (hidden_size + residual_width + hc_count)
                packed_tail = torch.cat(
                    (
                        last_block_local,
                        local_res,
                        local_inj,
                        torch.zeros((1, pad_cols), dtype=torch.bfloat16, device=out_a.device),
                    ),
                    dim=1,
                )
                reduced_tail = self._tail_reductions[0](packed_tail, dependencies=tail_deps)
                res_end = hidden_size + residual_width
                last_block = reduced_tail[:, :hidden_size].contiguous()
                last_res = reduced_tail[:, hidden_size:res_end].contiguous()
                last_inj = reduced_tail[:, res_end:res_end + hc_count].contiguous()
                layer_steering = None if steering is None else steering.layers.get(index)
                if layer_steering is not None:
                    last_block = steer_attention(last_block, layer_steering, torch.index_select(token_scale, 0, last_idx))
                last_res, last_norm = attn_hc.combine_norm_runtime(last_res, last_block, last_inj)
                last_mixed, last_mlp_inj = mlp_hc.mix_runtime(last_res, last_norm)
                if (getattr(self._tail_reductions[1], "fused_addend", False)
                        and not getattr(moe.experts, "reduces_into_shared", False)):
                    routed, shared = moe(last_mixed, num_valid_tokens=None, combine_output=False)
                    last_block = self._tail_reductions[1](routed, addend=shared)
                else:
                    last_block = self._tail_reductions[1](moe(last_mixed, num_valid_tokens=None))
                last_res = mlp_hc.combine_runtime(last_res, last_block, last_mlp_inj)
                hidden, _ = self.final_mixer.mix_runtime(last_res, None)
                return last_res, hidden

            layer_steering = None if steering is None else steering.layers.get(index)
            if not is_qsa:
                # Step 1: overlap half-A input projections with previous layer's half-B MoE RS.
                bases_a, ba_a = self._unpack_att_full(index, attn_a_full)
                proj_a = attention.project_input_runtime(
                    attn_a_full, input_encoded_bases=bases_a, precomputed_ba=ba_a
                )
                if pending_prev_b is not None:
                    prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_b, prev_inj_b, prev_shared_b_sh = pending_prev_b
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, proj_a[0])
                    prev_mlp_b = _add_local_shared_direct(prev_mlp_b, prev_shared_b_sh)
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                    if not self.capture_mixed_input and (index - 1) in self.context_layers:
                        self._capture_context_layer_sharded(capture, sharded_ctx_slots, index - 1, res_a, res_b)
                    mixed_b_sh, attn_inj_b, ctx_b_sh = self._mix_att_shard(index, res_b, norm_b)
                    self._capture_mixed_att_shard(capture, sharded_ctx_slots, index - 1, ctx_a_sh, ctx_b_sh)
                    ctx_a_sh = None
                    ag_b_deps = (prev_mlp_b, mixed_b_sh)
                    pending_prev_b = None
                else:
                    ag_b_deps = (attn_a_full, mixed_b_sh)
                # Step 2: overlap half-B attention gather with half-A GDN sequence & out_proj.
                p_ag_b = cr_ag_1.start(mixed_b_sh, dependencies=ag_b_deps, anchors=(proj_a[0],))
                out_a = attention.finish_sequence_runtime(
                    *proj_a[:4], qkvz=proj_a[4], ba=proj_a[5], metadata=gdn_a,
                )
                attn_b_full = cr_ag_1.finish(p_ag_b, out_a)
                # Step 3: overlap half-A attention RS with half-B input projections.
                p_att_a = cr_att_0.start(out_a, dependencies=(attn_b_full,), anchors=(attn_b_full,))
                bases_b, ba_b = self._unpack_att_full(index, attn_b_full)
                proj_b = attention.project_input_runtime(
                    attn_b_full, input_encoded_bases=bases_b, precomputed_ba=ba_b
                )
                att_a = cr_att_0.finish(p_att_a, proj_b[0])
                # Step 4: prepare half-A FFN shard, then overlap half-A FFN gather with row-local shared expert + half-B GDN sequence.
                if layer_steering is not None:
                    att_a = steer_attention(att_a, layer_steering, scale_a)
                res_a, norm_a = attn_hc.combine_norm_runtime(res_a, att_a, attn_inj_a)
                mixed_a_sh, mlp_inj_a = mlp_hc.mix_runtime(res_a, norm_a)
                ffn_a_send, shared_src_a = self._prepare_layer_ffn_shard(index, moe, mixed_a_sh, num_valid_tokens=valid_a_sh)
                p_ffn_a = cr_ffn_0.start(
                    ffn_a_send,
                    dependencies=(att_a, ffn_a_send),
                    anchors=(proj_b[0],) if shared_src_a is None else (shared_src_a[0], proj_b[0]),
                )
                shared_a_sh = self._run_local_shared(moe, shared_src_a)
                out_b = attention.finish_sequence_runtime(
                    *proj_b[:4], qkvz=proj_b[4], ba=proj_b[5], metadata=gdn_b,
                )
                ffn_a_full = cr_ffn_0.finish(
                    p_ffn_a, out_b, dependencies=() if shared_a_sh is None else (shared_a_sh,)
                )
            elif has_row_gather:
                # Step 1: overlap half-A QKV/selection with previous layer's half-B MoE RS, then gather
                # QSA group IDs with zero DMA in flight to avoid PCIe contention.
                bases_a, _ = self._unpack_att_full(index, attn_a_full)
                stage_a = attention.pre_gather_runtime(attn_a_full, qsa_a, input_encoded_bases=bases_a)
                if pending_prev_b is not None:
                    prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_b, prev_inj_b, prev_shared_b_sh = pending_prev_b
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, stage_a.send)
                    gathered_a = attention.gather_row_runtime(stage_a, gather_dependencies=(prev_mlp_b,))
                    prev_mlp_b = _add_local_shared_direct(prev_mlp_b, prev_shared_b_sh)
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                    if not self.capture_mixed_input and (index - 1) in self.context_layers:
                        self._capture_context_layer_sharded(capture, sharded_ctx_slots, index - 1, res_a, res_b)
                    mixed_b_sh, attn_inj_b, ctx_b_sh = self._mix_att_shard(index, res_b, norm_b)
                    self._capture_mixed_att_shard(capture, sharded_ctx_slots, index - 1, ctx_a_sh, ctx_b_sh)
                    ctx_a_sh = None
                    ag_b_deps = (gathered_a, mixed_b_sh)
                    pending_prev_b = None
                else:
                    gathered_a = attention.gather_row_runtime(stage_a, gather_dependencies=(attn_a_full,))
                    ag_b_deps = (gathered_a, mixed_b_sh)
                # Step 2: overlap half-B attention gather with half-A sparse attention & o_proj.
                p_ag_b = cr_ag_1.start(mixed_b_sh, dependencies=ag_b_deps, anchors=(gathered_a,))
                out_a = attention.attend_project_runtime(stage_a, gathered_a)
                attn_b_full = cr_ag_1.finish(p_ag_b, out_a)
                # Step 3: overlap half-A attention RS with half-B QKV/selection, then gather group IDs.
                p_att_a = cr_att_0.start(out_a, dependencies=(attn_b_full,), anchors=(attn_b_full,))
                bases_b, _ = self._unpack_att_full(index, attn_b_full)
                stage_b = attention.pre_gather_runtime(attn_b_full, qsa_b, input_encoded_bases=bases_b)
                att_a = cr_att_0.finish(p_att_a, stage_b.send)
                gathered_b = attention.gather_row_runtime(stage_b, gather_dependencies=(att_a,))
                # Step 4: prepare half-A FFN shard, then overlap half-A FFN gather with row-local shared expert + half-B sparse attention.
                if layer_steering is not None:
                    att_a = steer_attention(att_a, layer_steering, scale_a)
                res_a, norm_a = attn_hc.combine_norm_runtime(res_a, att_a, attn_inj_a)
                mixed_a_sh, mlp_inj_a = mlp_hc.mix_runtime(res_a, norm_a)
                ffn_a_send, shared_src_a = self._prepare_layer_ffn_shard(index, moe, mixed_a_sh, num_valid_tokens=valid_a_sh)
                p_ffn_a = cr_ffn_0.start(
                    ffn_a_send,
                    dependencies=(gathered_b, ffn_a_send),
                    anchors=(gathered_b,) if shared_src_a is None else (shared_src_a[0], gathered_b),
                )
                shared_a_sh = self._run_local_shared(moe, shared_src_a)
                out_b = attention.attend_project_runtime(stage_b, gathered_b)
                ffn_a_full = cr_ffn_0.finish(
                    p_ffn_a, out_b, dependencies=() if shared_a_sh is None else (shared_a_sh,)
                )
            else:
                bases_a, _ = self._unpack_att_full(index, attn_a_full)
                out_a = attention(attn_a_full, qsa_a, input_encoded_bases=bases_a)
                if pending_prev_b is not None:
                    prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_b, prev_inj_b, prev_shared_b_sh = pending_prev_b
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, out_a)
                    prev_mlp_b = _add_local_shared_direct(prev_mlp_b, prev_shared_b_sh)
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                    if not self.capture_mixed_input and (index - 1) in self.context_layers:
                        self._capture_context_layer_sharded(capture, sharded_ctx_slots, index - 1, res_a, res_b)
                    mixed_b_sh, attn_inj_b, ctx_b_sh = self._mix_att_shard(index, res_b, norm_b)
                    self._capture_mixed_att_shard(capture, sharded_ctx_slots, index - 1, ctx_a_sh, ctx_b_sh)
                    ctx_a_sh = None
                    ag_b_deps = (prev_mlp_b, mixed_b_sh)
                    pending_prev_b = None
                else:
                    ag_b_deps = (attn_a_full, mixed_b_sh)
                p_ag_b = cr_ag_1.start(mixed_b_sh, dependencies=ag_b_deps)
                attn_b_full = cr_ag_1.finish(p_ag_b, mixed_b_sh)
                p_att_a = cr_att_0.start(out_a, dependencies=(attn_b_full,), anchors=(attn_b_full,))
                bases_b, _ = self._unpack_att_full(index, attn_b_full)
                out_b = attention(attn_b_full, qsa_b, input_encoded_bases=bases_b)
                att_a = cr_att_0.finish(p_att_a, out_b)
                if layer_steering is not None:
                    att_a = steer_attention(att_a, layer_steering, scale_a)
                res_a, norm_a = attn_hc.combine_norm_runtime(res_a, att_a, attn_inj_a)
                mixed_a_sh, mlp_inj_a = mlp_hc.mix_runtime(res_a, norm_a)
                ffn_a_send, shared_src_a = self._prepare_layer_ffn_shard(index, moe, mixed_a_sh, num_valid_tokens=valid_a_sh)
                p_ffn_a = cr_ffn_0.start(
                    ffn_a_send,
                    dependencies=(att_a, ffn_a_send),
                    anchors=() if shared_src_a is None else (shared_src_a[0],),
                )
                shared_a_sh = self._run_local_shared(moe, shared_src_a)
                ffn_a_full = cr_ffn_0.finish(p_ffn_a, ffn_a_send if shared_a_sh is None else shared_a_sh)

            # Step 5: overlap half-B attention RS with half-A MoE.
            p_att_b = cr_att_1.start(out_b, dependencies=(ffn_a_full,), anchors=(ffn_a_full,))
            moe_a = self._run_layer_ffn_gathered(index, moe, ffn_a_full)
            att_b = cr_att_1.finish(p_att_b, moe_a)
            # Step 6: overlap half-A MoE RS with half-B FFN shard preparation.
            p_mlp_a = cr_mlp_0.start(moe_a, dependencies=(att_b,), clone=False, anchors=(att_b,))
            if layer_steering is not None:
                att_b = steer_attention(att_b, layer_steering, scale_b)
            res_b, norm_b = attn_hc.combine_norm_runtime(res_b, att_b, attn_inj_b)
            mixed_b_sh, mlp_inj_b = mlp_hc.mix_runtime(res_b, norm_b)
            ffn_b_send, shared_src_b = self._prepare_layer_ffn_shard(index, moe, mixed_b_sh, num_valid_tokens=valid_b_sh)
            mlp_a = cr_mlp_0.finish(p_mlp_a, ffn_b_send)

            if index < last_layer:
                next_cr_ag_0 = self.pipelined_reductions[index + 1][0]
                # Step 7: overlap half-B FFN gather with half-B row-local shared expert + next layer's half-A attention shard prep.
                ffn1_anchors = (mlp_a,) if shared_src_b is None else (mlp_a, shared_src_b[0])
                p_ffn_b = cr_ffn_1.start(ffn_b_send, dependencies=(mlp_a,), anchors=ffn1_anchors)
                mlp_a = _add_local_shared_direct(mlp_a, shared_a_sh)
                shared_b_sh = self._run_local_shared(moe, shared_src_b)
                res_a, norm_a = mlp_hc.combine_norm_runtime(res_a, mlp_a, mlp_inj_a)
                next_mixed_a_sh, next_attn_inj_a, next_ctx_a_sh = self._mix_att_shard(index + 1, res_a, norm_a)
                ffn_b_full = cr_ffn_1.finish(
                    p_ffn_b, next_mixed_a_sh, dependencies=() if shared_b_sh is None else (shared_b_sh,)
                )

                # Step 8: overlap next layer's half-A attention gather with current half-B MoE.
                p_next_ag_a = next_cr_ag_0.start(next_mixed_a_sh, dependencies=(ffn_b_full,), anchors=(ffn_b_full,))
                moe_b = self._run_layer_ffn_gathered(index, moe, ffn_b_full)
                attn_a_full = next_cr_ag_0.finish(p_next_ag_a, moe_b)

                p_mlp_b = cr_mlp_1.start(moe_b, dependencies=(attn_a_full,), clone=False, anchors=(attn_a_full,))
                ctx_a_sh = next_ctx_a_sh if (self.capture_mixed_input and index in self.context_layers) else None
                attn_inj_a = next_attn_inj_a
                pending_prev_b = (cr_mlp_1, mlp_hc, p_mlp_b, res_b, mlp_inj_b, shared_b_sh)
            else:
                ffn1_anchors = (mlp_a,) if shared_src_b is None else (mlp_a, shared_src_b[0])
                p_ffn_b = cr_ffn_1.start(ffn_b_send, dependencies=(mlp_a,), anchors=ffn1_anchors)
                mlp_a = _add_local_shared_direct(mlp_a, shared_a_sh)
                shared_b_sh = self._run_local_shared(moe, shared_src_b)
                if self.sample and not self._single_row_final_mixer:
                    res_a, norm_a = mlp_hc.combine_norm_runtime(res_a, mlp_a, mlp_inj_a)
                else:
                    res_a = mlp_hc.combine_runtime(res_a, mlp_a, mlp_inj_a)
                ffn_b_full = cr_ffn_1.finish(
                    p_ffn_b, res_a, dependencies=() if shared_b_sh is None else (shared_b_sh,)
                )
                moe_b = self._run_layer_ffn_gathered(index, moe, ffn_b_full)
                p_mlp_b = cr_mlp_1.start(moe_b, dependencies=(ffn_b_full,), clone=False)
                mlp_b = cr_mlp_1.finish(p_mlp_b, moe_b)
                mlp_b = _add_local_shared_direct(mlp_b, shared_b_sh)
                if self.sample and not self._single_row_final_mixer:
                    res_b, norm_b = mlp_hc.combine_norm_runtime(res_b, mlp_b, mlp_inj_b)
                else:
                    res_b = mlp_hc.combine_runtime(res_b, mlp_b, mlp_inj_b)
                if not self.capture_mixed_input and index in self.context_layers:
                    self._capture_context_layer_sharded(capture, sharded_ctx_slots, index, res_a, res_b)

        ctx_reduced = self._finish_sharded_context_capture(
            capture, sharded_ctx_slots, dependencies=(res_a, res_b),
        )
        last_dep = (res_b,) if ctx_reduced is None else (ctx_reduced,)
        last_res = None
        if self.final_res_gather_a is not None:
            full_res_a = self.final_res_gather_a(res_a, dependencies=last_dep)
            full_res_b = self.final_res_gather_b(res_b, dependencies=(full_res_a,))
            residual = torch.cat((full_res_a, full_res_b), dim=0)
            last_dep = (full_res_b,)
            if self._single_row_final_mixer:
                last_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(0, self.tokens - 1).to(torch.int64)
                last_res = torch.index_select(residual, 0, last_idx)
        elif self.final_row_reduce is not None:
            last_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(0, self.tokens - 1).to(torch.int64)
            s0, s1, st = self.shard_offset_a, self.shard_offset_b, self.shard_tokens
            in_a = (last_idx >= s0) & (last_idx < s0 + st)
            in_b = (last_idx >= s1) & (last_idx < s1 + st)
            row_a = torch.index_select(res_a, 0, (last_idx - s0).clamp(0, st - 1))
            row_b = torch.index_select(res_b, 0, (last_idx - s1).clamp(0, st - 1))
            local_row = torch.where(
                in_a[:, None], row_a, torch.where(in_b[:, None], row_b, torch.zeros_like(row_a)),
            )
            last_res = self.final_row_reduce(local_row, dependencies=last_dep)
            last_dep = (last_res,)
            if self._single_row_residual:
                residual = last_res
        if not self.sample:
            return residual, None
        if self._single_row_final_mixer:
            hidden, _ = self.final_mixer.mix_runtime(last_res, None)
            return residual, hidden
        hid_a_sh, _ = self.final_mixer.mix_runtime(res_a, norm_a)
        hid_b_sh, _ = self.final_mixer.mix_runtime(res_b, norm_b)
        hid_a = self.final_hidden_gather_a(hid_a_sh, dependencies=last_dep)
        hid_b = self.final_hidden_gather_b(hid_b_sh, dependencies=(hid_a,))
        return residual, torch.cat((hid_a, hid_b), dim=0)

    def _run_pipelined(self, runtime, residual, capture, *, token_scale=None):
        steering = getattr(self.weights, "steering", None)
        h = self.half_tokens
        gdn_a, gdn_b, qsa_a, qsa_b = _split_prefill_metadata(runtime.gdn, runtime.qsa, h)
        live = runtime.gdn.num_tokens
        valid_a = slice_valid_tokens(live, 0, h)
        valid_b = slice_valid_tokens(live, h, h)
        res_a, res_b = residual[:h], residual[h:]
        norm_a = norm_b = None
        normalized = None
        pending_prev = None
        last_layer = len(self.layers) - 1
        for index, (attn_hc, attention, mlp_hc, moe) in enumerate(self.layers):
            cr_att_0, cr_att_1, cr_mlp_0, cr_mlp_1 = self.pipelined_reductions[index]
            is_qsa = index % 4 == 3
            has_row_gather = is_qsa and attention.sharded is not None and attention.sharded.mode == "row"
            if index == 1:
                if hasattr(self.ple, "add_to_residual"):
                    residual, _ = self.ple.add_to_residual(residual, runtime.ple, getattr(runtime, "ple_partitions", None))
                else:
                    residual.add_(self.ple(residual, runtime.ple, getattr(runtime, "ple_partitions", None)))
                res_a, res_b = residual[:h], residual[h:]
                norm_a = norm_b = None
            if mlp_hc is None:
                if pending_prev is not None:
                    prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_a, prev_mlp_a, prev_inj_a, prev_res_b, prev_inj_b = pending_prev
                    res_a, norm_a = prev_mlp_hc.combine_norm_runtime(prev_res_a, prev_mlp_a, prev_inj_a)
                mixed_a, _ = attn_hc.mix_runtime(res_a, norm_a)
                attention(mixed_a, qsa_a)
                if pending_prev is not None:
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, attention.state.compressed_k_cache)
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                    if not self.capture_mixed_input and (index - 1) in self.context_layers:
                        self._capture_context_layer(capture, index - 1, res_a, res_b)
                    pending_prev = None
                mixed_b, _ = attn_hc.mix_runtime(res_b, norm_b)
                if self.capture_mixed_input and (index - 1) in self.context_layers:
                    self._capture_context_layer(capture, index - 1, mixed_a, mixed_b)
                attention(mixed_b, qsa_b)
                return residual, None
            if self.last_layer_single_row_tail and index == last_layer:
                if pending_prev is not None:
                    prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_a, prev_mlp_a, prev_inj_a, prev_res_b, prev_inj_b = pending_prev
                    res_a, norm_a = prev_mlp_hc.combine_norm_runtime(prev_res_a, prev_mlp_a, prev_inj_a)
                mixed_a, attn_inj_a = attn_hc.mix_runtime(res_a, norm_a)
                if has_row_gather:
                    stage_a = attention.pre_gather_runtime(mixed_a, qsa_a)
                    if pending_prev is not None:
                        prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, stage_a.send)
                        gather_deps_a = (prev_mlp_b,)
                    else:
                        gather_deps_a = ()
                    out_a = attention.post_gather_runtime(stage_a, gather_dependencies=gather_deps_a)
                else:
                    out_a = attention(mixed_a, qsa_a)
                    if pending_prev is not None:
                        prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, out_a)
                if pending_prev is not None:
                    res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                    if not self.capture_mixed_input and (index - 1) in self.context_layers:
                        self._capture_context_layer(capture, index - 1, res_a, res_b)
                    pending_prev = None
                mixed_b, attn_inj_b = attn_hc.mix_runtime(res_b, norm_b)
                if self.capture_mixed_input and (index - 1) in self.context_layers:
                    self._capture_context_layer(capture, index - 1, mixed_a, mixed_b)
                if has_row_gather:
                    stage_b = attention.pre_gather_runtime(mixed_b, qsa_b)
                    out_b = attention.post_gather_runtime(stage_b, gather_dependencies=(out_a,))
                else:
                    out_b = attention(mixed_b, qsa_b)
                last_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(0, self.tokens - 1).to(torch.int64)
                in_a = (last_idx < h)[:, None]
                idx_a = last_idx.clamp(max=h - 1)
                idx_b = (last_idx - h).clamp(min=0)
                last_res = torch.where(in_a, torch.index_select(res_a, 0, idx_a), torch.index_select(res_b, 0, idx_b))
                last_block = torch.where(in_a, torch.index_select(out_a, 0, idx_a), torch.index_select(out_b, 0, idx_b))
                last_inj = torch.where(in_a, torch.index_select(attn_inj_a, 0, idx_a), torch.index_select(attn_inj_b, 0, idx_b))
                last_block = self._tail_reductions[0](last_block)
                layer_steering = None if steering is None else steering.layers.get(index)
                if layer_steering is not None:
                    last_block = steer_attention(last_block, layer_steering, torch.index_select(token_scale, 0, last_idx))
                last_res, last_norm = attn_hc.combine_norm_runtime(last_res, last_block, last_inj)
                last_mixed, last_mlp_inj = mlp_hc.mix_runtime(last_res, last_norm)
                if (getattr(self._tail_reductions[1], "fused_addend", False)
                        and not getattr(moe.experts, "reduces_into_shared", False)):
                    routed, shared = moe(last_mixed, num_valid_tokens=None, combine_output=False)
                    last_block = self._tail_reductions[1](routed, addend=shared)
                else:
                    last_block = self._tail_reductions[1](moe(last_mixed, num_valid_tokens=None))
                last_res = mlp_hc.combine_runtime(last_res, last_block, last_mlp_inj)
                return last_res, None
            if pending_prev is not None:
                prev_cr_mlp_1, prev_mlp_hc, prev_p_mlp_b, prev_res_a, prev_mlp_a, prev_inj_a, prev_res_b, prev_inj_b = pending_prev
                res_a, norm_a = prev_mlp_hc.combine_norm_runtime(prev_res_a, prev_mlp_a, prev_inj_a)
                if self.layer_outputs is not None:
                    self.layer_outputs[index - 1][:h].copy_(res_a)
            mixed_a, attn_inj_a = attn_hc.mix_runtime(res_a, norm_a)
            if not is_qsa:
                out_a = attention(mixed_a, metadata=gdn_a)
                if pending_prev is not None:
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, out_a)
                    att0_deps = (prev_mlp_b,)
                else:
                    att0_deps = ()
            elif has_row_gather:
                stage_a = attention.pre_gather_runtime(mixed_a, qsa_a)
                if pending_prev is not None:
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, stage_a.send)
                    gather_deps_a = (prev_mlp_b,)
                else:
                    gather_deps_a = ()
                out_a = attention.post_gather_runtime(stage_a, gather_dependencies=gather_deps_a)
                att0_deps = (out_a,)
            else:
                out_a = attention(mixed_a, qsa_a)
                if pending_prev is not None:
                    prev_mlp_b = prev_cr_mlp_1.finish(prev_p_mlp_b, out_a)
                    att0_deps = (prev_mlp_b,)
                else:
                    att0_deps = ()

            att0_anchors = (prev_mlp_b,) if pending_prev is not None else (res_b,)
            p_att_a = cr_att_0.start(out_a, dependencies=att0_deps, anchors=att0_anchors)
            if pending_prev is not None:
                res_b, norm_b = prev_mlp_hc.combine_norm_runtime(prev_res_b, prev_mlp_b, prev_inj_b)
                if self.layer_outputs is not None:
                    self.layer_outputs[index - 1][h:].copy_(res_b)
                if not self.capture_mixed_input and (index - 1) in self.context_layers:
                    self._capture_context_layer(capture, index - 1, res_a, res_b)
                pending_prev = None
            mixed_b, attn_inj_b = attn_hc.mix_runtime(res_b, norm_b)
            if self.capture_mixed_input and (index - 1) in self.context_layers:
                self._capture_context_layer(capture, index - 1, mixed_a, mixed_b)
            if not is_qsa:
                out_b = attention(mixed_b, metadata=gdn_b)
                att_a = cr_att_0.finish(p_att_a, out_b)
            elif has_row_gather:
                stage_b = attention.pre_gather_runtime(mixed_b, qsa_b)
                att_a = cr_att_0.finish(p_att_a, stage_b.send)
                out_b = attention.post_gather_runtime(stage_b, gather_dependencies=(att_a,))
            else:
                out_b = attention(mixed_b, qsa_b)
                att_a = cr_att_0.finish(p_att_a, out_b)

            p_att_b = cr_att_1.start(out_b, dependencies=(att_a,), anchors=(att_a,))
            layer_steering = None if steering is None else steering.layers.get(index)
            if layer_steering is not None:
                att_a = steer_attention(att_a, layer_steering, token_scale[:h])
            res_a, norm_a = attn_hc.combine_norm_runtime(res_a, att_a, attn_inj_a)
            mixed_a, mlp_inj_a = mlp_hc.mix_runtime(res_a, norm_a)
            moe_a = moe(mixed_a, num_valid_tokens=valid_a)
            att_b = cr_att_1.finish(p_att_b, moe_a)

            p_mlp_a = cr_mlp_0.start(moe_a, dependencies=(att_b,), anchors=(att_b,))
            if layer_steering is not None:
                att_b = steer_attention(att_b, layer_steering, token_scale[h:])
            res_b, norm_b = attn_hc.combine_norm_runtime(res_b, att_b, attn_inj_b)
            mixed_b, mlp_inj_b = mlp_hc.mix_runtime(res_b, norm_b)
            moe_b = moe(mixed_b, num_valid_tokens=valid_b)
            mlp_a = cr_mlp_0.finish(p_mlp_a, moe_b)

            p_mlp_b = cr_mlp_1.start(moe_b, dependencies=(mlp_a,), anchors=(mlp_a,))
            if index == 0:
                res_a = mlp_hc.combine_runtime(res_a, mlp_a, mlp_inj_a)
                mlp_b = cr_mlp_1.finish(p_mlp_b, res_a)
                res_b = mlp_hc.combine_runtime(res_b, mlp_b, mlp_inj_b)
                residual = torch.cat((res_a, res_b), dim=0)
                if self.layer_outputs is not None:
                    self.layer_outputs[0].copy_(residual)
                if not self.capture_mixed_input and 0 in self.context_layers:
                    self._capture_context_layer(capture, 0, residual)
            elif index < last_layer:
                pending_prev = (cr_mlp_1, mlp_hc, p_mlp_b, res_a, mlp_a, mlp_inj_a, res_b, mlp_inj_b)
            else:
                if self.sample and not self._single_row_final_mixer:
                    res_a, norm_a = mlp_hc.combine_norm_runtime(res_a, mlp_a, mlp_inj_a)
                    mlp_b = cr_mlp_1.finish(p_mlp_b, res_a)
                    res_b, norm_b = mlp_hc.combine_norm_runtime(res_b, mlp_b, mlp_inj_b)
                    residual = torch.cat((res_a, res_b), dim=0)
                    normalized = torch.cat((norm_a, norm_b), dim=0)
                else:
                    res_a = mlp_hc.combine_runtime(res_a, mlp_a, mlp_inj_a)
                    mlp_b = cr_mlp_1.finish(p_mlp_b, res_a)
                    res_b = mlp_hc.combine_runtime(res_b, mlp_b, mlp_inj_b)
                    residual = torch.cat((res_a, res_b), dim=0)
                    normalized = None
                if self.layer_outputs is not None:
                    self.layer_outputs[index].copy_(residual)
                if not self.capture_mixed_input and index in self.context_layers:
                    self._capture_context_layer(capture, index, residual)
        return residual, normalized

    def _mlp_uses_combine_only(self, index: int) -> bool:
        return index == 0 or (
            (not self.sample or self._single_row_final_mixer) and index + 1 == len(self.layers)
        )

    def __call__(self, runtime):
        from hyperflare_recipes.components.gdn_recovery import GDNLayerRecords
        hidden_size = self.geometry.hidden_size
        residual_width = self.geometry.residual_width
        self.ple.publish_lookahead(runtime.ple)
        self.ple.embedding_lookup.publish(runtime.ple)
        if self.tether_ple_inactive is not None:
            self.tether_ple_inactive.publish(self.tokens)
        embedding = self.embedding(token_ids=runtime.ple.token_ids, num_rows=runtime.gdn.num_tokens)
        if self._tiered_moe is not None:
            self._tiered_moe.embed_prefetch(embedding, runtime.gdn.num_tokens)
        if self.embedding_injection is not None:
            self.embedding_injection.inject(embedding, runtime.injection_errors)
        use_embed_init = (
            not self.reductions
            and not self.row_shard_dma
            and not self.pipelined_prefill
            and len(self.layers) > 0
            and getattr(self.layers[0][0], "has_embed_init", False)
        )
        if use_embed_init:
            residual, mixed0, mixed_enc0, inj0 = self.layers[0][0].mix_embed_init_runtime(embedding)
            initial_prefetched_mix = (mixed0, mixed_enc0, inj0)
        else:
            residual = torch.empty((embedding.shape[0], residual_width), dtype=embedding.dtype, device=embedding.device)
            residual.view(-1, 4, hidden_size).copy_(embedding[:, None, :])
            initial_prefetched_mix = None
        records = None
        if self.record_layout is not None:
            layers, rows, key_heads, value_heads, width = self.record_layout
            records = GDNLayerRecords.allocate(layers, rows, embedding.device,
                key_heads=key_heads, value_heads=value_heads, width=width)
        capture = None if self.context_capture is None else self.context_capture.begin(runtime.capture_metadata)
        steering = getattr(self.weights, "steering", None)
        token_scale = None
        if steering is not None:
            if getattr(runtime, "inputs", None) is None or getattr(runtime.inputs, "steering_scales", None) is None:
                raise ValueError("steering-enabled Qwen decoder requires submission-row steering_scales")
            token_scale = gather_token_steering_scale(
                runtime.inputs.steering_scales,
                runtime.qsa.request_ids,
                runtime.qsa.query_positions >= 0,
            )
        hidden = None
        if self.row_shard_dma:
            residual, hidden = self._run_row_shard_dma(runtime, residual, capture, token_scale=token_scale)
            normalized = None
            prefetched_mix = None
        elif self.pipelined_prefill:
            residual, normalized = self._run_pipelined(runtime, residual, capture, token_scale=token_scale)
            prefetched_mix = None
        else:
            normalized = None
            prefetched_mix = initial_prefetched_mix
            pending_pred = [None]
            defer_pred = pending_pred if self._tiered_moe is not None else None
            for index, (attn_hc, attention, mlp_hc, moe) in enumerate(self.layers):
                if index == 1:
                    if self.tether_ple_inactive is not None:
                        self.tether_ple_inactive.wait_ready(residual)
                    if getattr(self.ple, "has_residual_down_mix", False):
                        residual, mixed1, mixed_enc1, inj1 = self.ple.add_to_residual_and_mix(
                            residual, runtime.ple, getattr(runtime, "ple_partitions", None), attn_hc,
                        )
                        normalized = None
                        prefetched_mix = (mixed1, mixed_enc1, inj1)
                    elif hasattr(self.ple, "add_to_residual"):
                        residual, normalized = self.ple.add_to_residual(
                            residual, runtime.ple, getattr(runtime, "ple_partitions", None),
                        )
                        prefetched_mix = None
                    else:
                        residual.add_(self.ple(residual, runtime.ple, getattr(runtime, "ple_partitions", None)))
                        normalized = None
                        prefetched_mix = None
                if prefetched_mix is not None:
                    mixed, mixed_encoded, injection = prefetched_mix
                    prefetched_mix = None
                else:
                    mixed, injection = attn_hc.mix_runtime(residual, normalized)
                    mixed_encoded = None
                if self.capture_mixed_input and (index - 1) in self.context_layers:
                    self._capture_context_layer(capture, index - 1, mixed)
                if mlp_hc is None:
                    if pending_pred[0] is not None:
                        self._tiered_moe.join_pending_predict(pending_pred[0], mixed)
                        pending_pred[0] = None
                    if mixed_encoded is not None:
                        attention(mixed, runtime.qsa, input_encoded_bases=mixed_encoded)
                    else:
                        attention(mixed, runtime.qsa)
                    normalized = None
                    break
                if index % 4 != 3:
                    layer_records = None if records is None or index not in records.layers else records[index]
                    gdn_kwargs = dict(
                        records=layer_records,
                        metadata=runtime.gdn,
                        partitions=getattr(runtime, "gdn_partitions", None),
                    )
                    if mixed_encoded is not None:
                        gdn_kwargs["input_encoded_bases"] = mixed_encoded
                    block = attention(mixed, **gdn_kwargs)
                else:
                    if mixed_encoded is not None:
                        block = attention(mixed, runtime.qsa, input_encoded_bases=mixed_encoded)
                    else:
                        block = attention(mixed, runtime.qsa)
                is_single_row_tail = self.last_layer_single_row_tail and index + 1 == len(self.layers)
                if is_single_row_tail:
                    last_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(0, self.tokens - 1).to(torch.int64)
                    residual = torch.index_select(residual, 0, last_idx)
                    block = torch.index_select(block, 0, last_idx)
                    injection = torch.index_select(injection, 0, last_idx)
                if self.reductions:
                    block = self.reductions[index][0](block)
                layer_steering = None if steering is None else steering.layers.get(index)
                fused_st_tensors = None
                if layer_steering is not None:
                    block_scale = torch.index_select(token_scale, 0, last_idx) if is_single_row_tail else token_scale
                    if (
                        not getattr(attn_hc, "produces_mxfp8_mix", False)
                        and attn_hc.has_combine_mix
                        and getattr(attn_hc, "has_fused_steering", False)
                        and index in getattr(self, "_fused_steering_tensors", ())
                    ):
                        sb, srb, svec = self._fused_steering_tensors[index]
                        fused_st_tensors = (sb, srb, svec, block_scale)
                    else:
                        block = steer_attention(block, layer_steering, block_scale)
                if getattr(attn_hc, "produces_mxfp8_mix", False):
                    residual, mixed, mixed_encoded, injection = attn_hc.combine_mix_mxfp8_runtime(
                        residual, block, injection
                    )
                    normalized = None
                elif attn_hc.has_combine_mix:
                    if fused_st_tensors is not None:
                        residual, mixed, injection = attn_hc.combine_mix_runtime(
                            residual, block, injection, steering_tensors=fused_st_tensors
                        )
                    else:
                        residual, mixed, injection = attn_hc.combine_mix_runtime(residual, block, injection)
                    mixed_encoded = None
                    normalized = None
                else:
                    residual, normalized = attn_hc.combine_norm_runtime(residual, block, injection)
                    mixed, injection = mlp_hc.mix_runtime(residual, normalized)
                    mixed_encoded = None
                if pending_pred[0] is not None:
                    self._tiered_moe.join_pending_predict(pending_pred[0], mixed)
                    pending_pred[0] = None
                moe_valid = None if is_single_row_tail else runtime.gdn.num_tokens
                mlp_uses_combine_only = self._mlp_uses_combine_only(index)
                moe_enc_kwargs = {"shared_encoded_bases": mixed_encoded} if mixed_encoded is not None else {}
                if (not self.reductions
                        and not mlp_uses_combine_only
                        and mlp_hc.has_combine_mix_mlp):
                    routed, shared_projected, shared_gate = moe.parts_runtime(
                        mixed, num_valid_tokens=moe_valid, pending_pred_out=defer_pred,
                        **moe_enc_kwargs,
                    )
                    if getattr(mlp_hc, "produces_mxfp8_mix_mlp", False):
                        residual, next_mixed, next_encoded, next_inj = mlp_hc.combine_mix_mlp_mxfp8_runtime(
                            residual, routed, shared_projected, shared_gate, injection
                        )
                    else:
                        residual, next_mixed, next_inj = mlp_hc.combine_mix_mlp_runtime(
                            residual, routed, shared_projected, shared_gate, injection
                        )
                        next_encoded = None
                    normalized = None
                    prefetched_mix = (next_mixed, next_encoded, next_inj)
                elif (not self.reductions
                        and mlp_uses_combine_only
                        and getattr(mlp_hc, "has_combine_only_mlp", False)):
                    routed, shared_projected, shared_gate = moe.parts_runtime(
                        mixed, num_valid_tokens=moe_valid, pending_pred_out=defer_pred,
                        **moe_enc_kwargs,
                    )
                    residual = mlp_hc.combine_only_mlp_runtime(
                        residual, routed, shared_projected, shared_gate, injection
                    )
                    normalized = None
                elif (not self.reductions
                        and not mlp_uses_combine_only
                        and getattr(mlp_hc, "_triton_combine_norm_mlp", None) is not None):
                    routed, shared_projected, shared_gate = moe.parts_runtime(
                        mixed, num_valid_tokens=moe_valid, pending_pred_out=defer_pred,
                        **moe_enc_kwargs,
                    )
                    residual, normalized = mlp_hc.combine_norm_mlp_runtime(
                        residual, routed, shared_projected, shared_gate, injection
                    )
                else:
                    if (self.reductions and getattr(self.reductions[index][1], "fused_addend", False)
                            and not getattr(moe.experts, "reduces_into_shared", False)):
                        routed, shared = moe(
                            mixed, num_valid_tokens=moe_valid, combine_output=False,
                            pending_pred_out=defer_pred, **moe_enc_kwargs,
                        )
                        block = self.reductions[index][1](routed, addend=shared)
                    else:
                        block = moe(mixed, num_valid_tokens=moe_valid, pending_pred_out=defer_pred,
                                    **moe_enc_kwargs)
                        if self.reductions:
                            block = self.reductions[index][1](block)
                    if mlp_uses_combine_only:
                        residual = mlp_hc.combine_runtime(residual, block, injection)
                        normalized = None
                    elif getattr(mlp_hc, "produces_mxfp8_mix", False):
                        residual, next_mixed, next_encoded, next_inj = mlp_hc.combine_mix_mxfp8_runtime(
                            residual, block, injection
                        )
                        normalized = None
                        prefetched_mix = (next_mixed, next_encoded, next_inj)
                    elif mlp_hc.has_combine_mix:
                        residual, next_mixed, next_inj = mlp_hc.combine_mix_runtime(residual, block, injection)
                        normalized = None
                        prefetched_mix = (next_mixed, None, next_inj)
                    else:
                        residual, normalized = mlp_hc.combine_norm_runtime(residual, block, injection)
                if self.layer_outputs is not None:
                    self.layer_outputs[index].copy_(residual)
                if not self.capture_mixed_input and index in self.context_layers:
                    self._capture_context_layer(capture, index, residual)
            if pending_pred[0] is not None:
                self._tiered_moe.join_pending_predict(pending_pred[0], residual)
                pending_pred[0] = None
        if not self.sample:
            self.state.finish_runtime(runtime, None, residual)
            if self.completion_recorder is not None:
                self.completion_recorder()
            return None, None, DecoderAuxiliary(residual, None if capture is None else capture[0]), records
        if hidden is None:
            if self._single_row_final_mixer:
                if self.last_layer_single_row_tail:
                    last_res = residual
                else:
                    last_idx = (runtime.gdn.query_start_loc[1:2] - 1).clamp(0, self.tokens - 1).to(torch.int64)
                    last_res = torch.index_select(residual, 0, last_idx)
                hidden, _ = self.final_mixer.mix_runtime(last_res, None)
            elif prefetched_mix is not None:
                hidden = prefetched_mix[0]
            else:
                hidden, _ = self.final_mixer.mix_runtime(residual, normalized)
        if self.scoring is not None:
            self.scoring(hidden)
        sample = self.state.finish_runtime(runtime, hidden, residual)
        logits = self.lm_head(sample)
        if self.sampler is not None:
            self.sampler.run(logits)
        return sample, logits, DecoderAuxiliary(residual, None if capture is None else capture[0]), records
