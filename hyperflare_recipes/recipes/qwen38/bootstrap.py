# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the complete Qwen graph catalog before starting native serving."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
    terminal_prefill_capacities as _terminal_prefill_capacities,
)

from ignition.parameters import (
    MixedPrefillParameters,
    PromptLogprobsParameters,
    VisionParameters,
)
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.preparation.tuning import with_autotune_effort

from hyperflare_recipes.components import sm103
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_prefill_dma_all_reduce_runtime,
    create_result_broadcast_runtime,
    one_shot_all_reduce_tokens,
    release_preparation_session_owners,
)
from ignition.components.capacity import speculative_token_capacity, batch_capacities, request_capacity, serving_modes
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from ignition.components.sampling import AdmissionBuffers
from hyperflare_recipes.recipes.qwen38.checkpoint import (
    frontend_asset_path,
    inspect_qwen38_checkpoint,
    serving_context,
)
from ignition.preparation.capture import capture_forwards
from hyperflare_recipes.components.capture_cleanup import reset_failed_preparation_graphs
from .contract import prepare as prepare_contract
from ignition.preparation.contract import history_region
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import device_memory_info
from ignition.preparation.deferred import deferred_mode
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from hyperflare_recipes.components.image_specs import QWEN38_IMAGE_SPEC, QWEN4_IMAGE_SPEC, QWEN_VIDEO_SPEC
from ignition.preparation.frontend import annotated_template_asset, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from .checkpoint_schema import (
    FRONTEND_SHA256,
    MAX_SCALED_CONTEXT,
    MODEL_ID,
    REVISION,
)
from .geometry import QWEN38_GEOMETRY, QWEN4_35B_GEOMETRY, QwenGeometry
from .qsa_sharded import (
    DECODE_GATHER_COLUMNS,
    DECODE_MAX_ROWS,
    PREFILL_GATHER_COLUMNS,
    sharded_decode_max_rows,
    sharded_prefill_max_rows,
)
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.progress import phase

from .draft_config import draft_spec
from .recipe import QWEN4_35B_RECIPE, Qwen38Parameters, RECIPE, tether_nvfp4_head
from .attention import QSAState, RotaryTables
from .decoder import (
    _PIPELINED_PREFILL_MIN_TOKENS,
    DecoderScratch,
    ModelWeights,
    PreparedDecoder,
)
from .decoder_state import DecoderInputs, PreparedDecoderState, PreparedResume
from .maintenance import PreparedMaintenance
from .ple import LookaheadInputs, PLETable
from .sampling import DeviceRequestState
from .state import (
    HybridStateLayout,
    HybridStatePool,
    StateTransferMetadata,
)
from .tuning import preparation_session
from .vision import PreparedVision, VisionScratch
from ignition.preparation.bootstrap import BasePreparationConfig


# Prefill chunks of at least this many tokens all-reduce through the copy-engine ring.
_DMA_PREFILL_TOKENS = DMA_PREFILL_TOKENS
_LOGPROB_GATHER_COLUMNS = 512


def _default_parameters() -> Qwen38Parameters:
    return Qwen38Parameters(
        max_concurrency=4,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=None,
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
        mixed_prefill=MixedPrefillParameters(),
    )


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Qwen38Parameters = field(default_factory=_default_parameters)
    device: int = 0
    devices: tuple[int, ...] | None = None
    # Each rank's host when ranks run on separate hosts; devices are then host-local ordinals.
    hosts: tuple[str, ...] | None = None
    pages: int | None = None
    draft_snapshot: Path | None = None
    geometry: QwenGeometry = QWEN38_GEOMETRY

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def force_moe_decode_a16(self) -> bool:
        return self.parameters.force_moe_decode_a16

    @property
    def moe_prefill_activation(self) -> str | None:
        return self.parameters.moe_prefill_activation

    @property
    def force_dense_a16(self) -> bool:
        return self.parameters.force_dense_a16

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    @property
    def online_mxfp8_scope(self) -> str:
        return self.parameters.online_mxfp8.effective_scope

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def mtp_expert_quantization(self) -> str | None:
        return self.parameters.mtp_expert_quantization

    @property
    def target_head_quantization(self) -> str | None:
        return self.parameters.target_head_quantization

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def shard_hyperconnections(self) -> bool:
        return self.parameters.shard_hyperconnections

    @property
    def tiered_moe_offload(self):
        return self.parameters.tiered_moe_offload

    @property
    def steering_sidecar(self) -> str | None:
        return self.parameters.steering_sidecar

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str:
        if self.parameters.speculation is None or self.parameters.speculation.method is None:
            return "mtp"
        return self.parameters.speculation.method

    def __post_init__(self):
        if not isinstance(self.parameters, Qwen38Parameters):
            raise TypeError("Qwen3.8 PreparationConfig requires Qwen38Parameters")
        if self.mtp_only and (not self.mtp
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError("draft head quantization must be nvfp4 or mxfp8")
        if self.mtp_expert_quantization not in (None, "nvfp4"):
            raise ValueError("MTP expert quantization must be nvfp4")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("expert scale compression must be None or 'csf'")
        if self.mtp_expert_quantization is not None and (not self.mtp or self.speculative_method != "mtp"):
            raise ValueError("--mtp-expert-quantization requires MTP speculation")
        if self.target_head_quantization not in (None, "mxfp8"):
            raise ValueError("target head quantization must be mxfp8")
        if (self.online_mxfp8 or self.draft_head_quantization is not None) and (
                not self.mtp or self.speculative_method not in ("dflash2", "tether")):
            raise ValueError("Flash Next online MXFP8 and draft head conversion require DFlash2 or Tether")
        if self.online_mxfp8_scope not in ("all", "draft"):
            raise ValueError(f"unsupported online_mxfp8_scope {self.online_mxfp8_scope!r}")
        if self.online_mxfp8_scope != "all" and not self.online_mxfp8:
            raise ValueError("online_mxfp8_scope requires online_mxfp8")
        if self.speculative_method not in ("mtp", "dflash2", "tether"):
            raise ValueError("speculative method must be mtp, dflash2 or tether")
        if self.mtp and self.speculative_method == "dflash2":
            if self.draft_snapshot is None:
                raise ValueError("DFlash2 preparation requires its pinned draft checkpoint")
            if self.mixed_prefill:
                raise ValueError("DFlash2 requires separate prefill and verification graphs")

        if self.mtp and self.speculative_method == "tether":
            if self.geometry != QWEN4_35B_GEOMETRY or self.draft_snapshot is None:
                raise ValueError("Tether requires Qwen4 and a local draft checkpoint")
            if self.mixed_prefill:
                raise ValueError("Tether requires separate prefill and verification graphs")
            from hyperflare_recipes.components.tether_geometry import TetherConfig

            TetherConfig.validate_world_size(None if self.devices is None else len(self.devices))

        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if self.devices is not None and (
                not isinstance(self.devices, tuple) or len(self.devices) not in (1, 2, 4)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or len(set(zip(self.hosts or ("",) * len(self.devices), self.devices))) != len(self.devices)
                or any(type(device) is not int or device < 0 for device in self.devices)):
            raise ValueError("tensor parallelism requires one, two or four distinct CUDA devices")
        if self.hosts is not None and self.devices is None:
            raise ValueError("ranks on separate hosts require their devices")
        if self.force_moe_decode_a16:
            if self.mixed_prefill:
                raise ValueError("force_moe_decode_a16 requires separate prefill and decode graphs")
            if (self.geometry.moe_intermediate_size // len(self.devices or (self.device,))) % 64:
                raise ValueError("force_moe_decode_a16 requires rank-local expert intermediate width divisible by 64")
        if self.moe_prefill_activation is not None and not self.force_moe_decode_a16:
            raise ValueError("--moe-prefill-activation requires --force-moe-decode-a16")
        if self.force_dense_a16 and self.native_dense_activations:
            raise ValueError("--force-dense-a16 cannot accompany --native-dense-activations")
        if self.shard_hyperconnections and len(self.devices or (self.device,)) < 2:
            raise ValueError("--shard-hyperconnections requires tensor parallelism")
        if self.steering_sidecar is not None and self.shard_hyperconnections:
            raise ValueError("--steering-sidecar cannot accompany --shard-hyperconnections")
        request_capacity(self.max_active)
        if type(self.language_model_only) is not bool:
            raise TypeError("language_model_only must be a boolean")
        if type(self.image_concurrency) is not int or self.image_concurrency < 0:
            raise ValueError("image concurrency must be a non-negative integer")
        if self.language_model_only and self.image_concurrency:
            raise ValueError("--language-model-only cannot accompany positive image concurrency")
        if self.image_concurrency:
            from ignition.components.capacity import image_capacity

            image_capacity(self.max_active, self.image_concurrency)
        for name in ("device", "context", "prefill_chunk_size", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        max_context = max(MAX_SCALED_CONTEXT, self.geometry.max_position_embeddings)
        if self.device < 0 or not 64 <= self.context <= max_context or self.context % 64:
            raise ValueError(f"device must be nonnegative and context must be 64-aligned in [64,{max_context}]")
        if self.mtp and self.speculative_method == "dflash2":
            draft_limit = draft_spec(self.geometry).expected.get("max_position_embeddings")
            if draft_limit is not None and self.context > draft_limit:
                raise ValueError(
                    f"context {self.context:,} exceeds DFlash2 draft "
                    f"max_position_embeddings {draft_limit:,}"
                )
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        if self.pages is not None and (type(self.pages) is not int or self.pages <= 0):
            raise ValueError("explicit page capacity must be a positive integer")
        if type(self.stream_overlap) is not bool:
            raise TypeError("stream_overlap must be a boolean")
        if type(self.mixed_prefill) is not bool:
            raise TypeError("mixed_prefill must be a boolean")
        world_size = 1 if self.devices is None else len(self.devices)
        active_recipe = QWEN4_35B_RECIPE if self.geometry is QWEN4_35B_GEOMETRY else RECIPE
        minimum_snapshot = (active_recipe.speculative_methods[self.speculative_method].ranks[world_size].state_row_bytes
            if self.mtp and self.speculative_method in ("dflash2", "tether") else
            HybridStateLayout.build(
                speculative_tokens=7 if self.mtp else 0,
                world_size=world_size,
                geometry=self.geometry,
            ).row_bytes)
        if self.snapshot_budget_bytes < minimum_snapshot or self.headroom_bytes < 0:
            raise ValueError("snapshot budget requires at least one state row; headroom must be nonnegative")
        widths = self.speculative_widths
        if (not isinstance(widths, tuple) or not widths or widths[0] != 1
                or any(type(width) is not int or not 1 <= width <= 8 for width in widths)
                or tuple(sorted(set(widths))) != widths):
            raise ValueError("speculative widths must be an increasing subset of 1 through 8 including one")
        if self.speculative_fixed_width is not None and (
                type(self.speculative_fixed_width) is not int or self.speculative_fixed_width not in widths):
            raise ValueError("fixed verification width must belong to the prepared catalog")

    @property
    def preparation_pages(self):
        # One prefill chunk plus partial and verification-boundary pages for each row.
        return self.pages if self.pages is not None else self.prefill_chunk_size // 64 + 2 * self.request_capacity

    @property
    def preparation_state_rows(self):
        # Null row, live request rows, and disjoint snapshot destinations for tuning and capture.
        return 1 + 2 * self.request_capacity

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def batch_capacities(self):
        return batch_capacities(self.max_active)

    @property
    def token_capacity(self):
        return max(self.parameters.separate_token_capacity,
                   max((p + (b - 1) * w for _, b, w, p in self.mixed_shapes), default=0))

    @property
    def mixed_shapes(self):
        from ignition.components.capacity import mixed_shapes

        if not self.mixed_prefill:
            return ()
        modes = serving_modes(self.mtp, self.mtp_only)
        return tuple((enabled, b, w, p) for enabled in modes
            for b, w, p in mixed_shapes(self.max_active, self.prefill_chunk_size,
                                        self.speculative_widths if enabled else (1,),
                                        self.speculative_token_capacity if enabled else None))

    @property
    def packed_verification(self) -> bool:
        return self.parameters.packed_verification

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        return self.parameters.speculative_round_shapes

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if self.packed_verification:
            return tuple(sorted({(b, w) for b, w, _ in self.speculative_round_shapes}))
        from ignition.components.capacity import speculative_shapes

        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        from ignition.components.capacity import prefill_capacities

        caps = prefill_capacities(self.prefill_chunk_size)
        if self.tiered_moe_offload.enabled and 128 < self.prefill_chunk_size and 128 not in caps:
            return (128, *caps)
        return caps

    @property
    def completion_token_capacity(self):
        return max((width for _, width, _ in self.speculative_round_shapes), default=1) if self.mtp else 1


def _tether_identity(config, draft_config):
    with (config.draft_snapshot / "model.safetensors").open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return dict(config=draft_config.text, sha256=digest,
                projection_quantization=config.parameters.draft_projection_quantization,
                tether_ple=config.parameters.tether_ple, valid_vocabulary=config.geometry.valid_vocab_size)


def _identity(manifest, world_size=1, *, config=None, draft_config=None, steering_sha256: str | None = None,
              tether_identity=None):
    """Namespace in-memory and persistent Helios/Selene prefix caches; bump `"contract"` if a recipe or
    component change alters KV or continuation-state semantics under unchanged checkpoint and config inputs."""
    geometry = getattr(manifest, "geometry", QWEN38_GEOMETRY)
    value = {"checkpoint": REVISION if geometry is QWEN38_GEOMETRY else geometry.name,
             "headers": manifest.headers_sha256,
             "config": manifest.metadata_sha256["config.json"],
             "contract": "qwen38.graph-inputs.v1",
             "kv_dtype": "float8_e4m3fn", "page_size": 64, "world_size": world_size}
    if steering_sha256 is not None:
        value["steering_sidecar_sha256"] = steering_sha256
    if config is not None:
        value["arithmetic"] = dict(native_dense_activations=config.native_dense_activations,
            force_moe_decode_a16=config.force_moe_decode_a16,
            **({"moe_prefill_activation": config.moe_prefill_activation}
               if config.moe_prefill_activation is not None else {}),
            **({"force_dense_a16": True} if config.force_dense_a16 else {}),
            expert_scale_compression=config.expert_scale_compression,
            shard_hyperconnections=config.shard_hyperconnections,
            **({"language_model_only": True} if config.image_concurrency == 0 else {}),
            **({} if config.target_head_quantization is None else {
                "target_head_quantization": config.target_head_quantization}))
        if config.tiered_moe_offload.enabled:
            from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

            value.update(
                TieredMoeAttachment.identity_fields_for(
                    config.tiered_moe_offload, world_size=world_size,
                )
            )
        value["draft"] = None
        if config.mtp:
            value["draft"] = dict(method=config.speculative_method,
                online_mxfp8=config.online_mxfp8, draft_head_quantization=config.draft_head_quantization,
                mtp_expert_quantization=config.mtp_expert_quantization)
            if config.online_mxfp8_scope != "all":
                value["draft"]["online_mxfp8_scope"] = config.online_mxfp8_scope
            if config.speculative_method == "tether":
                value["draft"].update(tether_identity or _tether_identity(config, draft_config))
            elif draft_config is not None:
                spec = draft_spec(geometry)
                value["draft"].update(repository=spec.repository, revision=spec.revision, config=draft_config.text)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    return prepare_model(snapshot, config, progress=progress, compile_decoder=config.compile_decoder,
                         rank=rank, group=group, core_storage=core_storage)


@torch.no_grad()
def prepare_model(snapshot: Path, config: PreparationConfig | None = None, *, progress=None,
                  compile_decoder: bool = True, rank: int = 0, group=None, core_storage=None) -> PreparedModel:
    config = PreparationConfig() if config is None else config
    return _prepare_model(snapshot, config, progress=progress, compile_decoder=compile_decoder,
                          rank=rank, group=group, core_storage=core_storage)


def _validate_rotary_context(text_config, context: int, device: torch.device,
                             geometry: QwenGeometry = QWEN38_GEOMETRY) -> None:
    ceiling = serving_context({"rope_parameters": dict(text_config.rope_parameters)}, geometry=geometry)
    if context > ceiling:
        raise ValueError(
            f"context {context:,} exceeds the {ceiling:,} tokens the checkpoint's rotary configuration serves"
        )
    native = geometry.max_position_embeddings
    if (context > native or ceiling > native) and sm103.is_sm103(device):
        raise ValueError("a rope-scaled context is not measured on SM103")


def _qwen4_template_asset(source: bytes) -> dict[str, str]:
    """Convert Qwen4's chat template for Helios MiniJinja by dropping generation tags and marking turn boundaries."""
    opening, closing = b"{%- generation -%}", b"{%- endgeneration -%}"
    if opening in source or closing in source:
        if source.count(opening) != 1 or source.count(closing) != 1:
            raise ValueError("Qwen4 chat template must contain balanced generation span tags")
        source = source.replace(opening, b"").replace(closing, b"")
    system_end = b"{{- '<|im_end|>\\n' -}}"
    if system_end not in source:
        raise ValueError("Qwen4 chat template missing system header end marker")
    first_pos = source.index(system_end) + len(system_end)
    source = source[:first_pos] + b"{%- mark -%}" + source[first_pos:]
    loop_anchor = b"{%- for message in messages -%}"
    if loop_anchor not in source:
        raise ValueError("Qwen4 chat template missing message render loop")
    loop_start = source.index(loop_anchor)
    add_gen = b"{%- if add_generation_prompt -%}"
    if add_gen not in source[loop_start:]:
        raise ValueError("Qwen4 chat template missing add_generation_prompt block")
    add_gen_pos = source.index(add_gen, loop_start)
    endfor = b"{%- endfor -%}"
    endfor_pos = source.rindex(endfor, loop_start, add_gen_pos)
    source = source[:endfor_pos] + b"{%- mark -%}" + source[endfor_pos:]
    return {"text": source.decode("utf-8"), "sha256": hashlib.sha256(source).hexdigest()}


class _CollectiveRuntimes(NamedTuple):
    collective: object = None
    prefill: object = None
    vocabulary: object = None
    hidden_gather: object = None
    result: object = None
    shortlist_gather: object = None
    target_topk_gather: object = None
    logprob_gather: object = None
    qsa_decode_gather: object = None
    qsa_prefill_gather: object = None


def _tail_all_reduce_rows(geometry: QwenGeometry, *, world_size: int, reduction_width: int) -> int:
    """Minimum one-shot rows needed to fit the packed single-row tail reduction payload."""
    align = 64 * world_size
    tail_cols = (geometry.hidden_size + geometry.residual_width + geometry.hc_count + align - 1) // align * align
    return (tail_cols + reduction_width - 1) // reduction_width


def _sized_one_shot_tokens(
    config: PreparationConfig,
    *,
    geometry: QwenGeometry,
    world_size: int,
    reduction_width: int,
    draft_rows: int = 0,
    uses_prefill_dma: bool = True,
) -> int:
    """Compute the single-host one-shot all-reduce token bound from actual Qwen3.8 callers."""
    decode_tokens = (
        max((packed for _, _, packed in config.speculative_round_shapes), default=config.request_capacity)
        if config.mtp
        else config.request_capacity
    )
    mixed_max_tokens = max((p + (b - 1) * w for _, b, w, p in config.mixed_shapes), default=0)
    tail_rows = _tail_all_reduce_rows(geometry, world_size=world_size, reduction_width=reduction_width)
    if uses_prefill_dma:
        return one_shot_all_reduce_tokens(
            decode_tokens=max(decode_tokens, config.request_capacity),
            prefill_capacities=config.prefill_capacities,
            dma_threshold=_DMA_PREFILL_TOKENS,
            draft_tokens=draft_rows,
            prompt_logprobs=config.prompt_logprobs,
            extra_tokens=max(mixed_max_tokens, tail_rows),
        )
    return max(config.token_capacity, draft_rows, tail_rows)


def _decoder_collectives(
    collectives: dict[str, object],
    *,
    mode: str,
    capacity: int,
    collective,
    prefill_collective,
) -> dict[str, object]:
    """Bind the all-reduce runtime and barrier runtime for one Qwen3.8 decoder graph."""
    if prefill_collective is not None and mode == "prefill" and capacity >= _DMA_PREFILL_TOKENS:
        return {**collectives, "runtime": prefill_collective, "barrier_runtime": collective}
    return dict(collectives)


def _collective_runtimes(
    config: PreparationConfig,
    group,
    device,
    *,
    coordinator,
    core_storage,
    geometry: QwenGeometry | None = None,
    sample_rows: int | None = None,
    draft_config=None,
    dflash_vocabulary_top_k: int | None = None,
) -> _CollectiveRuntimes:
    """Allocate rank collectives, sharing one RoCEnante channel across separate hosts."""
    world_size = 1 if config.devices is None else len(config.devices)
    if world_size == 1:
        return _CollectiveRuntimes()
    g = config.geometry if geometry is None else geometry
    if sample_rows is None:
        sample_rows = (
            max(batch * width for batch, width in config.speculative_shapes)
            if config.mtp
            else config.request_capacity
        )
        sample_rows += bool(config.mixed_shapes)
    has_dflash = config.mtp and config.speculative_method == "dflash2"
    draft_rows = config.request_capacity * draft_config.block_size if has_dflash else 0
    mixed_rows = max((batch * width + 1 for _, batch, width, _ in config.mixed_shapes), default=0)
    vocabulary_rows = (
        max(config.request_capacity, mixed_rows, 1)
        if has_dflash and dflash_vocabulary_top_k is not None
        else max(sample_rows, draft_rows)
    )
    hidden_rows = (
        max(sample_rows, draft_rows, min(config.token_capacity, draft_config.attention.window))
        if has_dflash
        else 0
    )
    reduction_width = g.residual_width if config.shard_hyperconnections else g.hidden_size
    slots_capacity = config.request_capacity
    result_layouts = (
        dict(
            sampled=((slots_capacity,), torch.int64),
            valid=((slots_capacity,), torch.bool),
            maximum=((slots_capacity,), torch.float32),
            mass=((slots_capacity, 1), torch.float32),
        ),
    )
    if config.mtp:
        from hyperflare_recipes.components.draft_sampling import (
            PreparedDraftBlockBroadcast,
            PreparedDraftDistribution,
        )
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        max_width = max(config.speculative_widths)
        result_layouts += (SpeculativeAcceptance.broadcast_layout(slots_capacity, max_width),)
        if max_width > 1:
            result_layouts += (
                PreparedDraftDistribution.broadcast_layout(slots_capacity),
                PreparedDraftBlockBroadcast.broadcast_layout(slots_capacity, max_width - 1),
            )
    qsa_decode_max_rows = sharded_decode_max_rows(
        context=config.context,
        max_rows=max(config.request_capacity, sample_rows),
        world_size=world_size,
    )
    qsa_prefill_max_rows = sharded_prefill_max_rows(
        prefill_chunk_size=config.prefill_chunk_size,
        world_size=world_size,
    )
    if coordinator is not None and coordinator.spans_hosts:
        from hyperflare_recipes.components.collectives import packed_broadcast_layout
        from hyperflare_recipes.components.vocabulary_topk import topk_packet_bf16_cols

        # Ranks on separate Sparks reduce and gather through one RoCEnante runtime: decode rows
        # one-shot, prefill chunks through the pipelined two-shot path.
        result_bytes = max((packed_broadcast_layout(layout.values())[1] for layout in result_layouts), default=0)
        dflash_sparse_gather_bytes = (
            sample_rows * max(topk_packet_bf16_cols(dflash_vocabulary_top_k), _LOGPROB_GATHER_COLUMNS) * 2
            if (has_dflash and dflash_vocabulary_top_k is not None)
            else 0
        )
        collective = create_roce_runtime(
            group,
            device,
            max_tokens=max(config.request_capacity, vocabulary_rows, hidden_rows),
            pipe_tokens=config.token_capacity,
            hidden_size=reduction_width,
            gather_bytes=max(
                vocabulary_rows * (g.vocab_size // world_size) * 2,
                hidden_rows * (g.hidden_size // world_size) * 2,
                dflash_sparse_gather_bytes,
                qsa_decode_max_rows * DECODE_GATHER_COLUMNS * 2,
                qsa_prefill_max_rows * PREFILL_GATHER_COLUMNS * 2,
                (result_bytes + 15) // 16 * 16,
            ),
            core_storage=core_storage,
            ring=config.roce_ring,
            ring_open=config.roce_chain,
        )
        has_sparse_dflash = has_dflash and dflash_vocabulary_top_k is not None
        return _CollectiveRuntimes(
            collective=collective,
            prefill=collective,
            vocabulary=collective,
            hidden_gather=collective if has_dflash else None,
            result=collective,
            shortlist_gather=collective if has_dflash else None,
            target_topk_gather=collective if has_sparse_dflash else None,
            logprob_gather=collective if has_sparse_dflash else None,
            qsa_decode_gather=collective if qsa_decode_max_rows > 0 else None,
            qsa_prefill_gather=collective if qsa_prefill_max_rows > 0 else None,
        )
    ipc = None if core_storage is None else core_storage.peer_storage
    prefill = (
        create_prefill_dma_all_reduce_runtime(
            group,
            device,
            max_tokens=config.prefill_chunk_size,
            hidden_size=reduction_width,
            ipc=ipc,
            async_transfer_enabled=config.tiered_moe_offload.enabled,
        )
        if config.prefill_chunk_size >= _DMA_PREFILL_TOKENS
        else None
    )
    one_shot_tokens = _sized_one_shot_tokens(
        config,
        geometry=g,
        world_size=world_size,
        reduction_width=reduction_width,
        draft_rows=draft_rows,
        uses_prefill_dma=prefill is not None,
    )
    collective = create_all_reduce_runtime(
        group, device, max_tokens=one_shot_tokens, hidden_size=reduction_width, ipc=ipc
    )
    vocabulary = create_all_gather_runtime(group, device, max_rows=vocabulary_rows, columns=g.vocab_size, ipc=ipc)
    result = create_result_broadcast_runtime(group, device, layouts=result_layouts, ipc=ipc)
    hidden_gather = shortlist_gather = target_topk_gather = logprob_gather = None
    if has_dflash:
        hidden_gather = create_all_gather_runtime(group, device, max_rows=hidden_rows, columns=g.hidden_size, ipc=ipc)
        shortlist_top_k = draft_config.text["dflash_config"]["selector_top_k"]
        shortlist_cols = ((shortlist_top_k * 4 + 63) // 64) * 64
        shortlist_gather = create_all_gather_runtime(
            group, device, max_rows=draft_rows, columns=shortlist_cols * world_size, ipc=ipc
        )
        if dflash_vocabulary_top_k is not None:
            from hyperflare_recipes.components.vocabulary_topk import topk_packet_bf16_cols

            topk_cols = topk_packet_bf16_cols(dflash_vocabulary_top_k)
            target_topk_gather = create_all_gather_runtime(
                group, device, max_rows=sample_rows, columns=topk_cols * world_size, ipc=ipc
            )
            logprob_gather = create_all_gather_runtime(
                group, device, max_rows=sample_rows, columns=_LOGPROB_GATHER_COLUMNS * world_size, ipc=ipc
            )
    qsa_decode_gather = (
        create_all_gather_runtime(
            group, device, max_rows=qsa_decode_max_rows, columns=DECODE_GATHER_COLUMNS * world_size, ipc=ipc
        )
        if qsa_decode_max_rows > 0
        else None
    )
    qsa_prefill_gather = (
        create_all_gather_runtime(
            group, device, max_rows=qsa_prefill_max_rows, columns=PREFILL_GATHER_COLUMNS * world_size, ipc=ipc
        )
        if qsa_prefill_max_rows > 0
        else None
    )
    return _CollectiveRuntimes(
        collective=collective,
        prefill=prefill,
        vocabulary=vocabulary,
        hidden_gather=hidden_gather,
        result=result,
        shortlist_gather=shortlist_gather,
        target_topk_gather=target_topk_gather,
        logprob_gather=logprob_gather,
        qsa_decode_gather=qsa_decode_gather,
        qsa_prefill_gather=qsa_prefill_gather,
    )


def _rebuild_weights(weights, mtp_weights, draft_weights, draft_head):
    # A draft head shared with the target must have only one set of declared views.
    return declare_weights({
        'weights': weights,
        'mtp': mtp_weights,
        'draft': draft_weights,
        'draft_head': None if draft_head is weights.lm_head else draft_head,
    }, components={
        'tree.model.language_model.embed_tokens': 'embedding',
        'tree.model.language_model.hyper_connection_mixer': 'hyper-connection',
        'tree.lm_head': 'head',
        'lm_head': 'head',
        'vision': 'vision',
        'steering': 'steering',
        'mtp': 'mtp',
        'draft': 'draft',
        'draft_head': 'head',
    }, layers=('layers', 'tree.model.language_model.layers'))


def _tune_shared_expert_schedules(session, tuning, *, compile_decoder, coordinator, config,
                                  progress, core_storage, report):
    from hyperflare_recipes.components.expert_overlap import (
        bind_default_shared_expert_schedules,
        has_shared_expert_schedule_targets,
        tune_shared_expert_schedules,
    )

    if not has_shared_expert_schedule_targets(session):
        return
    if not compile_decoder:
        bind_default_shared_expert_schedules(session)
        return
    with phase(progress, "Tune shared-expert overlap"), transient_storage_context(core_storage):
        tuning["shared_expert_schedules"] = tune_shared_expert_schedules(
            session, coordinator=coordinator, cache_root=config.kernel_cache,
        )
    torch.cuda.empty_cache()
    report(f"shared-expert overlap schedules: {tuning['shared_expert_schedules']}")


@with_autotune_effort
def _prepare_model(snapshot: Path, config: PreparationConfig | None = None, *,
                   progress=None, compile_decoder: bool = True, rank: int = 0,
                   group=None, core_storage=None) -> PreparedModel:
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

    from .vision_state import (
        PreparedEmbeddingInjection,
        PreparedVisionGeneration,
        PreparedVisionHandoff,
        VisionFeatureState,
        VisionInputs,
    )

    def report(message):
        if progress is not None:
            progress(message)

    config = PreparationConfig() if config is None else config
    shard = TensorParallelShard(rank, 1 if config.devices is None else len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("tensor parallel preparation requires an established control group")
    device = torch.device("cuda", config.device if config.devices is None else config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_qwen38_checkpoint(snapshot)
    tether_nvfp4 = tether_nvfp4_head(config.speculative_method, config.draft_head_quantization)
    if config.draft_head_quantization == "mxfp8" and "lm_head" in (manifest.quantized_layers or ()):
        raise ValueError("MXFP8 draft head conversion requires BF16 checkpoint vocabulary weights")
    if config.target_head_quantization is not None and "lm_head" in (manifest.quantized_layers or ()):
        raise ValueError("vocabulary head conversion requires BF16 checkpoint vocabulary weights")
    g = manifest.geometry
    if config.tiered_moe_offload.uses_shared_extents and manifest.quantized_layers is not None:
        from .weights import require_uniform_decoder_routed_experts

        require_uniform_decoder_routed_experts(manifest.quantized_layers, g)
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from ignition.preparation import core_snapshot

    lcm_shards = core_snapshot.current_lcm_shards()
    tiered = TieredMoeAttachment.configure(
        config.tiered_moe_offload,
        model_tag=g.name,
        num_layers=g.num_hidden_layers, num_experts=g.num_experts, hidden_size=g.hidden_size,
        intermediate_size=g.moe_intermediate_size // shard.world_size, top_k=g.num_experts_per_tok,
        kernel_cache=config.kernel_cache,
        manifest=manifest,
        group=group,
        s_active_decode=128, s_active_prefill=128, max_decode_tokens=12,
        is_sigmoid_router=False, k_dma=2, k_nvme=4,
        rank=shard.rank, world_size=shard.world_size,
        lcm_shards=lcm_shards,
    )
    spans_hosts = config.hosts is not None and len(set(config.hosts)) > 1
    include_replicated_row_shard = (
        not config.shard_hyperconnections
        and config.stream_overlap
        and config.prefill_chunk_size >= _PIPELINED_PREFILL_MIN_TOKENS
        and not spans_hosts
    )
    has_mtp = config.mtp and config.speculative_method == "mtp"
    has_tether = config.mtp and config.speculative_method == "tether"
    has_parallel_draft = has_tether or (config.mtp and config.speculative_method == "dflash2")
    target_online_mxfp8 = config.online_mxfp8 and config.online_mxfp8_scope == "all"
    mtp_weights = None
    draft_config = draft_weights = draft_head = draft_embedding = None
    with transient_storage_context(core_storage):
        weights = ModelWeights.load(manifest, device, progress=progress, shard=shard,
            shard_hyperconnections=config.shard_hyperconnections,
            force_moe_decode_a16=config.force_moe_decode_a16,
            moe_prefill_activation=config.moe_prefill_activation,
            force_dense_a16=config.force_dense_a16,
            expert_scale_compression=config.expert_scale_compression,
            tiered_packer=tiered.packer,
            include_replicated_row_shard=include_replicated_row_shard,
            steering_sidecar=config.steering_sidecar,
            online_mxfp8=target_online_mxfp8,
            target_head_quantization=config.target_head_quantization,
            language_model_only=config.image_concurrency == 0)
        if config.target_head_quantization is not None and (
            not isinstance(weights.target_lm_head, torch.Tensor)
            or weights.target_lm_head.dtype != torch.bfloat16
        ):
            raise ValueError("vocabulary head conversion requires BF16 checkpoint vocabulary weights")
        if has_mtp:
            from .mtp_weights import MTPWeights

            mtp_weights = MTPWeights.load(manifest, device,
                embedding_weight=weights.tree.model.language_model.embed_tokens.weight,
                lm_head_weight=weights.target_lm_head, progress=progress, shard=shard,
                shard_hyperconnections=config.shard_hyperconnections,
                expert_quantization=config.mtp_expert_quantization)
        if tether_nvfp4:
            from hyperflare_recipes.components.vocabulary import nvfp4_draft_projection

            draft_head = nvfp4_draft_projection(weights.target_lm_head)
            extra = draft_head.values.nbytes + draft_head.scale_mma.nbytes + draft_head.global_scale.nbytes
            weights = replace(weights, allocated_bytes=weights.allocated_bytes + extra)
        elif has_parallel_draft and config.draft_head_quantization is not None:
            from b12x.gemm.blockscaled import MXFP8LinearWeight
            from hyperflare_recipes.components.vocabulary import (
                mxfp8_draft_head,
                nvfp4_draft_projection,
            )

            head = weights.target_lm_head
            is_bf16 = isinstance(head, torch.Tensor) and head.dtype == torch.bfloat16
            if config.draft_head_quantization == "nvfp4":
                if not (is_bf16 or isinstance(head, MXFP8LinearWeight)):
                    raise ValueError(
                        "NVFP4 draft head conversion requires BF16 or MXFP8 checkpoint vocabulary weights"
                    )
                draft_head = nvfp4_draft_projection(head)
                extra = draft_head.values.nbytes + draft_head.scale_mma.nbytes + draft_head.global_scale.nbytes
                weights = replace(weights, allocated_bytes=weights.allocated_bytes + extra)
            else:
                if not is_bf16:
                    raise ValueError("MXFP8 draft head conversion requires BF16 checkpoint vocabulary weights")
                draft_head = mxfp8_draft_head(head)
            del head
        if (
            (config.target_head_quantization is not None or target_online_mxfp8)
            and weights.lm_head is None
            and weights.tree.lm_head.weight.dtype == torch.bfloat16
        ):
            from hyperflare_recipes.components.vocabulary import mxfp8_draft_head

            bf16_head = weights.tree.lm_head.weight
            bf16_head_bytes = bf16_head.nbytes
            reused_draft_head = config.draft_head_quantization == "mxfp8" and draft_head is not None
            target_head = draft_head if reused_draft_head else mxfp8_draft_head(bf16_head)
            if has_parallel_draft and draft_head is None and config.target_head_quantization is None:
                draft_head = target_head
            if mtp_weights is not None:
                # Release the transient BF16 head before deleting it; classic MTP drafts
                # through its NVFP4 draft_head, and clearing lm_head keeps each MXFP8
                # target-head leaf declared once under weights.lm_head.
                mtp_weights = replace(mtp_weights, lm_head=None)
            scale_mma = getattr(target_head.weight, "scale_mma", None)
            # draft_head (if pre-allocated above) is outside ModelWeights.load's accounting,
            # so add target_head's MXFP8 footprint unconditionally when replacing BF16 lm_head.
            target_head_bytes = (
                target_head.weight.values.nbytes
                + target_head.weight.scale_rows.nbytes
                + (0 if scale_mma is None else scale_mma.nbytes)
            )
            weights.tree.lm_head.weight = torch.nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device="meta"), requires_grad=False,
            )
            del bf16_head
            delta_bytes = target_head_bytes - bf16_head_bytes
            weights = replace(
                weights,
                lm_head=target_head,
                allocated_bytes=max(0, weights.allocated_bytes + delta_bytes),
            )
    tiered.bind_weights(weights, device=device, core_storage=core_storage)
    has_steering = getattr(weights, "steering", None) is not None
    steering_hex = weights.steering.sha256.hex() if has_steering else None
    if torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
    if has_tether:
        from hyperflare_recipes.components.tether_geometry import TetherConfig
        from hyperflare_recipes.components.tether_weights import TetherWeights

        draft_config = TetherConfig.load(config.draft_snapshot,
            target_hidden=g.hidden_size, target_vocabulary=g.vocab_size, target_hc_count=g.hc_count,
            target_qsa_layers=g.qsa_layers, target_gdn_layers=g.gdn_layers,
            target_kv_heads=g.num_key_value_heads, target_head_dim=g.head_dim,
            target_gdn_k_heads=g.linear_num_key_heads, target_gdn_v_heads=g.linear_num_value_heads)
        if config.parameters.tether_ple and not draft_config.use_ple_ngram:
            raise ValueError("--tether-ple requires a trained n-gram input projection")
        if max(config.speculative_widths) > draft_config.block_size:
            raise ValueError("verification width exceeds Tether block size")
        with transient_storage_context(core_storage):
            draft_weights = TetherWeights.load(config.draft_snapshot, draft_config, device, shard,
                progress=progress, online_mxfp8=config.online_mxfp8,
                draft_projection_quantization=config.parameters.draft_projection_quantization,
                enable_ple_ngram=config.parameters.tether_ple)
    elif has_parallel_draft:
        from .draft_config import load as load_draft_config
        from hyperflare_recipes.components.dflash2_geometry import resolve_draft_snapshot
        from hyperflare_recipes.components.dflash2_weights import DraftWeights

        spec = draft_spec(g)
        draft_snapshot = resolve_draft_snapshot(
            config.draft_snapshot,
            repository=spec.repository,
            revision=spec.revision,
            rank=rank,
            hosts=config.hosts,
        )
        draft_config = load_draft_config(draft_snapshot, geometry=g)
        draft_config.validate_context(config.context)
        with transient_storage_context(core_storage):
            draft_weights = DraftWeights.load(draft_snapshot, draft_config, device, shard,
                                              progress=progress, online_mxfp8=config.online_mxfp8)
    if has_parallel_draft:
        from .dflash import draft_embedding as rank_draft_embedding

        draft_embedding = rank_draft_embedding(weights.tree.model.language_model.embed_tokens.weight, shard)
    host_storage = {} if core_storage is None else {"host_allocator": core_storage.host_allocate}
    table = PLETable.load(manifest, device, tokens=config.token_capacity, progress=progress, **host_storage)
    export_table = table
    tether_channel = None
    active_recipe = RECIPE if g is QWEN38_GEOMETRY else QWEN4_35B_RECIPE
    from hyperflare_recipes.components.vocabulary_topk import bounded_vocabulary_top_k

    dflash_vocabulary_top_k = bounded_vocabulary_top_k(active_recipe.sampling_defaults) if has_parallel_draft else None
    if config.mtp:
        sample_rows = (
            max((b * w for b, w, _ in config.speculative_round_shapes), default=config.request_capacity)
            if has_parallel_draft
            else max((p for _, _, p in config.speculative_round_shapes), default=config.request_capacity)
        )
    else:
        sample_rows = config.request_capacity
    sample_rows += bool(config.mixed_shapes)
    coordinator = CollectivePreparation(group) if group is not None else None
    ipc = None if core_storage is None else core_storage.peer_storage
    (
        collective,
        prefill_collective,
        vocabulary_collective,
        hidden_gather_collective,
        result_collective,
        shortlist_gather_collective,
        target_topk_gather_collective,
        logprob_gather_collective,
        qsa_decode_gather_collective,
        qsa_prefill_gather_collective,
    ) = _collective_runtimes(
        config,
        group,
        device,
        coordinator=coordinator,
        core_storage=core_storage,
        geometry=g,
        sample_rows=sample_rows,
        draft_config=draft_config,
        dflash_vocabulary_top_k=dflash_vocabulary_top_k,
    )
    collectives = dict(runtime=collective, vocabulary_runtime=vocabulary_collective, coordinator=coordinator)
    # Both tuning and compiled forwards depend on the projection layout and checkpoint.
    tether_identity = _tether_identity(config, draft_config) if has_tether else None
    session = preparation_session(
        compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
        native_dense_activations=config.native_dense_activations, force_dense_a16=config.force_dense_a16,
        moe_prefill_activation=config.moe_prefill_activation,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device, checkpoint=REVISION if g is QWEN38_GEOMETRY else g.name, coordinator=coordinator,
        namespace={"config": manifest.metadata_sha256["config.json"], "headers": manifest.headers_sha256, "world_size": shard.world_size,
                   "shard_hyperconnections": config.shard_hyperconnections,
                   "force_moe_decode_a16": config.force_moe_decode_a16,
                   **({"moe_prefill_activation": config.moe_prefill_activation}
                      if config.moe_prefill_activation is not None else {}),
                   **({"force_dense_a16": True} if config.force_dense_a16 else {}),
                   "speculative_method": config.speculative_method,
                   **({"tether": tether_identity} if has_tether else {}),
                   "online_mxfp8": config.online_mxfp8, "draft_head_quantization": config.draft_head_quantization,
                   **({"language_model_only": True} if config.image_concurrency == 0 else {}),
                   **({"online_mxfp8_scope": config.online_mxfp8_scope}
                      if config.online_mxfp8_scope != "all" else {}),
                   **({"expert_scale_compression": config.expert_scale_compression}
                      if config.expert_scale_compression is not None else {}),
                   **({"steering_sidecar_sha256": steering_hex} if steering_hex is not None else {}),
                   **({} if config.target_head_quantization is None else {
                       "target_head_quantization": config.target_head_quantization})},
        forward_namespace=tiered.identity_fields(),
        headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
    session.__enter__()
    graphs = {}
    grammar_delivery = None
    try:
        with phase(progress, "Allocate model state"):
            speculative_tokens = 7 if config.mtp else 0
            layout = HybridStateLayout.build(
                speculative_tokens=speculative_tokens, world_size=shard.world_size,
                draft_config=draft_config, geometry=g,
            )
            snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
            slots = config.request_capacity
            # Verification commits into each request's live row, so a request holds one row.
            state_rows = snapshots + slots
            state_maximum = minimum_across_ranks(torch.cuda.mem_get_info(device)[1] // layout.row_bytes, group)
            state = HybridStatePool.allocate(state_rows + 1, device,
                speculative_tokens=speculative_tokens, world_size=shard.world_size, storage=core_storage,
                backed_slots=(min(state_rows + 1, config.preparation_state_rows) if core_storage is not None else None),
                maximum_rows=state_maximum,
                draft_config=draft_config, geometry=g)
            register_benchmark_state(
                session, next(iter(state.gdn.values())).recurrent,
                storage=state.backing, restore=state.reset_for_preparation,
            )
            requests = DeviceRequestState.allocate(device, capacity=slots)
            sampling_workspace = None
            has_vision = config.image_concurrency > 0
            inputs = DecoderInputs.allocate(
                device, context=config.context, tokens=config.token_capacity, capacity=slots,
                steering=has_steering, vision=has_vision,
            )
            workspaces = ScratchArena(device, overlap=config.stream_overlap)
            text_config = weights.tree.config.text_config
            _validate_rotary_context(text_config, config.context, device, geometry=g)
            rotary = RotaryTables.allocate(text_config, config.context, device)
            cache = {index: QSAState.allocate(pages=1, slots=slots + 1, device=device, draft_tokens=speculative_tokens, kv_heads=max(1, g.num_key_value_heads // shard.world_size))
                     for index in (*g.qsa_layers, *((g.mtp_layer_idx,) if has_mtp else ()))}
            page_bytes = sum(sum(getattr(value, name).nbytes for name in
                ("main_k_cache", "main_v_cache", "compressed_k_cache")) for value in cache.values())
            planned_pages = minimum_across_ranks(torch.cuda.mem_get_info(device)[1] // page_bytes, group)
            admission = AdmissionBuffers.allocate(device, vocab_size=g.vocab_size, capacity=slots)
            transfer = StateTransferMetadata.allocate(slots, device)
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            sequence = torch.zeros(1, dtype=torch.int64, device=device)
            table.sequence = sequence
            from ignition.components.readiness import ReadinessTimings
            if has_tether and config.parameters.tether_ple:
                from .tether import CombinedPLETable, TetherPLEChannel

                tether_channel = TetherPLEChannel.allocate(table, max_tokens=config.token_capacity,
                    max_batch=slots, **host_storage)
                export_table = CombinedPLETable(table, tether_channel)
            base_readiness_intervals = 2 if tether_channel is not None else 1
            table.timings = ReadinessTimings.allocate(frame, base_readiness_intervals + 1)
            completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
            grammar_delivery = attach_recipe_grammar_delivery(
                requests,
                config,
                completion,
                timings=table.timings,
                readiness_interval=base_readiness_intervals,
                min_packed_rows=sample_rows,
                shard=shard,
            )
            features = (
                VisionFeatureState.allocate(
                    device, capacity=slots, image_slots=config.image_concurrency,
                    feature_slot=inputs.vision_feature_slot, width=g.vision_out_hidden_size,
                )
                if has_vision
                else None
            )
            vision_inputs = VisionInputs.allocate(device) if has_vision else None
            # VisionScratch holds only BF16 declaration buffers and is consumed exclusively
            # by vision graphs, while DecoderScratch occupies a single cursor so non-BF16
            # priming metadata (QSAScratch.selected_positions, RouterScratch) and paired
            # hyperconnection operands remain mutually disjoint. Allocating VisionScratch
            # first seeds the largest contiguous BF16 chunks so DecoderScratch packs into
            # them. Both structures are functionalized and retired via scratch_pool().
            graph_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)
            decoder_buffers = graph_buffers.cursor()
            scratch_pool = contextlib.nullcontext() if core_storage is None else core_storage.scratch_pool()
            vision_storage = None
            with scratch_pool:
                if has_vision:
                    vision_storage = VisionScratch.allocate(
                        16384, device, out_hidden_size=g.vision_out_hidden_size,
                        buffers=graph_buffers.cursor(),
                    )
                scratch = DecoderScratch.allocate(
                    config.token_capacity, device, sample_rows=sample_rows,
                    world_size=shard.world_size,
                    hyperconnection_lowrank=g.hc_lowrank // shard.world_size if config.shard_hyperconnections else g.hc_lowrank,
                    geometry=g,
                    pack_gdn_ba=any("in_proj_qkvzba" in layer.attention for layer in weights.layers),
                    pack_router_and_gate=any(layer.moe.router_and_gate is not None for layer in weights.layers),
                    buffers=decoder_buffers,
                )
            lookahead_inputs = (
                LookaheadInputs.allocate(config.prefill_chunk_size, config.request_capacity, device)
                if table.prefetch_mailbox is not None else None
            )
            buffers = {**inputs.buffers(), **table.buffers(),
                **(lookahead_inputs.buffers() if lookahead_inputs is not None else {}),
                **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
                **{f"state_{name}": getattr(transfer, name) for name in transfer.__dataclass_fields__},
                **({name: getattr(vision_inputs, name) for name in vision_inputs.__dataclass_fields__}
                   if vision_inputs is not None else {}),
                "frame_index": frame, "submission_sequence": sequence, **completion.buffers(),
                "sampling_grammar_mask": requests.grammar_mask, "state_pool": state.backing, "memory_capacity": state.memory_capacity}
            tiered.register_buffers(buffers)
            functions, signatures, decoders, owners = {}, {}, [], []
            speculation = None
            if config.mtp:
                if has_parallel_draft:
                    if has_tether:
                        from .tether import TetherSpeculativePreparation as SpeculativePreparation
                    else:
                        from .dflash import SpeculativePreparation
                    draft_options = dict(draft_weights=draft_weights, draft_config=draft_config, draft_head=draft_head,
                                         draft_embedding=draft_embedding, gather_runtime=hidden_gather_collective,
                                         result_runtime=result_collective, shortlist_runtime=shortlist_gather_collective,
                                         qsa_gather_runtime=qsa_decode_gather_collective,
                                         block_proposal_broadcast=True, shortlist_only=True,
                                         vocabulary_top_k=dflash_vocabulary_top_k,
                                         target_topk_runtime=target_topk_gather_collective,
                                         logprob_runtime=logprob_gather_collective)
                    if has_tether:
                        draft_options.update(tether_ple_channel=tether_channel, valid_vocabulary=g.valid_vocab_size)
                else:
                    from .speculative_model import SpeculativePreparation
                    draft_options = dict(mtp_weights=mtp_weights, result_runtime=result_collective,
                                         qsa_gather_runtime=qsa_decode_gather_collective,
                                         max_packed_tokens=max((p for _, _, p in config.speculative_round_shapes),
                                                               default=config.request_capacity))

                speculation = SpeculativePreparation(weights=weights, **draft_options,
                    pool=state, requests=requests, inputs=inputs, scratch=scratch, workspaces=workspaces,
                    rotary=rotary, cache=cache, table=table, session=session, completion=completion,
                    frame=frame, sequence=sequence, context=config.context,
                    prefill_capacity=config.token_capacity, max_cache_pages=planned_pages,
                    sampling_workspace=sampling_workspace,
                    verification_width=max(config.speculative_widths), **collectives)
                buffers.update(speculation.buffers())
        scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group, ipc=ipc,
            runtime=collective, coordinator=coordinator)
        graph_modes = serving_modes(config.mtp, config.mtp_only)
        terminal_capacities = _terminal_prefill_capacities(
            config.prefill_capacities, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
        )
        graph_count = ((4 if has_vision else 0)
                       + len(graph_modes) * (prefill_graph_count(config.prefill_capacities, scoring)
                                              + len(terminal_capacities)
                                              + 4 * len(config.batch_capacities))
                       + (len(config.batch_capacities) if False in graph_modes else 0)
                       + (len(config.speculative_round_shapes) if config.mtp else 0)
                       + len(config.mixed_shapes))
        with phase(progress, "Construct graph catalog", total=graph_count) as stage:
            def add(name, function, kind, batch, tokens, fields, *, enabled=None, prefill_capacity=0,
                    packed_token_capacity=0):
                if kind == "scored_prefill":
                    function = PreparedScoredPrefill(function, requests, inputs)
                    fields = (*fields, "prompt_target_tokens")
                functions[name] = function
                signatures[name] = GraphSignature(kind, batch, tokens, tuple(fields), speculation_enabled=enabled,
                                                  prefill_capacity=prefill_capacity,
                                                  packed_token_capacity=packed_token_capacity)
                stage.update(advance=1)

            if has_vision:
                assert vision_storage is not None
                vision_fields = (*vision_inputs.__dataclass_fields__, "vision_feature_slot")
                for capacity in (16384, 4096, 1024, 256):
                    s = vision_storage.rows(capacity)
                    handoff = PreparedVisionHandoff(vision_inputs, features, requests, s.output, completion, frame, sequence,
                                                   pixels=s.patches)
                    handoff.prepare()
                    with torch.device("meta"):
                        module = Qwen4ExpVisionModel(weights.tree.config.vision_config)
                    module.eval().requires_grad_(False)
                    encoder = PreparedVision(module, s, handoff.metadata, weights.vision, session=session,
                        name=f"vision{capacity}", projection_workspace=workspaces,
                        attention_workspace=workspaces)
                    handoff.functional()
                    encoder.functional(session=session)
                    add(f"vision{capacity}", PreparedVisionGeneration(handoff, encoder), "vision", 1, capacity, vision_fields)
                    owners.extend((handoff, encoder))

            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                forward_fields = (*inputs.buffers(), "sampling_grammar_mask",
                                  *(("draft_page_tables",) if enabled and has_mtp else ()))
                modes = prefill_modes(config.prefill_capacities,
                    () if enabled else reversed(config.batch_capacities), scoring)
                for kind, mode, capacities in modes:
                    for capacity in capacities:
                        variants = (
                            (("prefill", False), ("terminal_prefill", True))
                            if kind == "prefill" and capacity in terminal_capacities
                            else ((kind, True),)
                        )
                        for graph_kind, sample in variants:
                            rows = 1 if mode == "prefill" else capacity
                            name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                            metadata = PreparedDecoderState(inputs, requests, state, tokens=capacity, rows=rows, mode=mode,
                                maintain_draft_state=enabled and (has_mtp or has_tether))
                            s = scratch.rows(capacity, rows)
                            injection = None
                            if mode == "prefill" and has_vision:
                                injection = PreparedEmbeddingInjection(features, requests, inputs.vision_token_indices[:capacity],
                                    inputs.row_slot_ids, inputs.row_generations, inputs.query_lengths, inputs.live_rows,
                                    s.embedding, rows=rows)
                                injection.prepare()
                            decoder_collectives = _decoder_collectives(
                                collectives,
                                mode=mode,
                                capacity=capacity,
                                collective=collective,
                                prefill_collective=prefill_collective,
                            )
                            if (mode == "prefill" and qsa_prefill_gather_collective is not None
                                    and sharded_prefill_max_rows(prefill_chunk_size=capacity, world_size=shard.world_size) > 0):
                                decoder_collectives.update(
                                    qsa_gather_runtime=qsa_prefill_gather_collective, qsa_shard_mode="row"
                                )
                            elif mode == "decode" and qsa_decode_gather_collective is not None and capacity <= DECODE_MAX_ROWS:
                                decoder_collectives.update(
                                    qsa_gather_runtime=qsa_decode_gather_collective, qsa_shard_mode="group"
                                )
                            decoder = PreparedDecoder(weights, s, metadata, cache, rotary, table, workspaces,
                                completion, frame, sequence, session=session, name=name,
                                embedding_injection=injection, max_cache_pages=planned_pages,
                                sampling_workspace=sampling_workspace, result_runtime=result_collective,
                                scoring=scoring if graph_kind == "scored_prefill" else None,
                                sample=sample,
                                lookahead_inputs=lookahead_inputs if graph_kind == "prefill" else None,
                                tether_ple_inactive=speculation.inactive_ple_hook(name) if tether_channel else None,
                                **decoder_collectives)
                            # Retain speculative prefill absorption on non-terminal chunks so
                            # classic MTP Layer-48 KV and DFlash2 draft KV rings remain complete
                            # at any dynamically selected prefix checkpoint cut.
                            if enabled:
                                forward = speculation.prefill(decoder, name)
                                if has_mtp:
                                    forward.functional(session=session)
                            else:
                                from .decoder import PreparedDecoderForward
                                decoder.functional(session=session)
                                decoder.release_outputs()
                                forward = PreparedDecoderForward(decoder)
                            fields = forward_fields
                            if graph_kind == "prefill" and lookahead_inputs is not None:
                                fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                            add(name, forward, graph_kind, rows,
                                capacity if mode == "prefill" else 1,
                                fields, enabled=enabled)
                            decoders.append(decoder)

            if speculation is not None:
                fields = (*inputs.buffers(), "sampling_grammar_mask",
                          *(("draft_page_tables",) if has_mtp else ()))
                for batch, width, packed in sorted(config.speculative_round_shapes,
                                                   key=lambda shape: (shape[2], shape[0]), reverse=True):
                    name = (f"speculative{batch}x{width}"
                            if not config.packed_verification or width == 1
                            else f"speculative{batch}x{width}p{packed}")
                    operation = speculation.round(batch, width, name, target_token_capacity=packed)
                    if not has_parallel_draft:
                        operation.prepare()
                        operation.functional(session=session)
                    add(name, operation, "speculative", batch, width, fields, enabled=True,
                        packed_token_capacity=packed)
                decoders.extend(speculation.decoders)
                owners.append(speculation)

            if config.mixed_shapes:
                from types import SimpleNamespace
                from .mixed_model import PreparedMixedRound
                from .mixed_state import MixedScratch

                mixed_scratch = MixedScratch.allocate(config.prefill_chunk_size,
                    max(b * w for _, b, w, _ in config.mixed_shapes), device, world_size=shard.world_size,
                    geometry=g)
                owners.append(mixed_scratch)
                mixed_owner = speculation if speculation is not None else SimpleNamespace(
                    weights=weights, pool=state, requests=requests, inputs=inputs, scratch=scratch,
                    workspaces=workspaces, rotary=rotary, cache=cache, table=table, session=session,
                    completion=completion, frame=frame, sequence=sequence, max_cache_pages=planned_pages,
                    collectives=collectives, result_runtime=result_collective, sampling_workspace=sampling_workspace)
                for enabled, batch, width, prefill in config.mixed_shapes:
                    name = f"mixed{batch}x{width}p{prefill}" + ("" if enabled else "-no-mtp")
                    operation = PreparedMixedRound(mixed_owner, batch, width, prefill, name,
                        scratch=mixed_scratch, features=features, enabled=enabled)
                    operation.functional(session=session)
                    fields = (*inputs.buffers(), "sampling_grammar_mask",
                              *(speculation.buffers() if enabled else ()))
                    add(name, operation, "mixed", batch, width, fields, enabled=enabled, prefill_capacity=prefill)
                    decoders.append(operation.decoder)
                    owners.append(operation)

            state_fields = tuple(f"state_{name}" for name in transfer.__dataclass_fields__ if name != "errors")
            admission_fields = tuple(admission.__dataclass_fields__)
            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                forward_fields = (*inputs.buffers(), "sampling_grammar_mask",
                                  *(("draft_page_tables",) if enabled and has_mtp else ()))
                for capacity in reversed(config.batch_capacities):
                    name = f"resume{capacity}" + suffix
                    resume = PreparedResume(inputs, requests, state, scratch.sample_hidden[:capacity],
                        scratch.logits[:capacity], weights.target_lm_head, completion, frame, sequence,
                        session=session, name=name, vocabulary_runtime=vocabulary_collective,
                        result_runtime=result_collective,
                        local_logits=None if scratch.local_logits is None else scratch.local_logits[:capacity],
                        coordinator=coordinator, sampling_workspace=sampling_workspace, workspace=workspaces,
                        dense_activation_mode=weights.dense_activation_mode)
                    resume.functional(session=session)
                    forward = speculation.resume(resume) if enabled else resume
                    add(name, forward, "resume", capacity, 1, forward_fields, enabled=enabled)
                    owners.append(resume)
                    for mode in ("init", "restore", "snapshot"):
                        maintenance = PreparedMaintenance(mode, requests, state, transfer, completion, frame, sequence,
                            admission_buffers=admission, forward_inputs=inputs,
                            qsa_states=tuple(value for index, value in cache.items() if index < g.mtp_layer_idx), capacity=capacity,
                            speculation=speculation if enabled else None)
                        maintenance.prepare()
                        snapshot_fields = tuple(f for f in forward_fields if f != "steering_scales")
                        fields = state_fields + (snapshot_fields if mode == "snapshot" else ("request_state_rows", *admission_fields))
                        if mode == "restore":
                            fields += ("page_tables", *(("draft_page_tables",) if enabled and has_mtp else ()))
                        add(f"{mode}{capacity}" + suffix, maintenance, mode, capacity, 1, fields, enabled=enabled)
                        owners.append(maintenance)
        if speculation is not None:
            speculation.release_examples()
        if config.mixed_shapes and speculation is None:
            mixed_owner.scratch = mixed_owner.sampling_workspace = None
        session.register_scratch(workspaces)
        transient_tune = transient_storage_context(core_storage)
        with phase(progress, "Prepare and tune kernels") as stage, transient_tune:
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        _tune_shared_expert_schedules(
            session, tuning, compile_decoder=compile_decoder, coordinator=coordinator, config=config,
            progress=progress, core_storage=core_storage, report=report,
        )
        workspaces.release_preparation()
        scratch = s = vision_storage = None
        decoder_buffers = graph_buffers = None
        if config.mixed_shapes:
            owners.remove(mixed_scratch)
            mixed_scratch = None
        release_preparation_session_owners(session)
        gc.collect()
        torch.cuda.empty_cache()
        if core_storage is not None:
            scratch_pool.retire()
        report(f"selected prepared kernels: {tuning['selection_counts']}")
        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
        compiled_functions = {}
        def capture_catalog(*, compile_decoder, materialize=None, label="Prepare serving graphs"):
            from hyperflare_recipes.components.pdl_compile import pdl_compile_options

            captured, compiled = capture_forwards(functions, signatures, session=session, device=device,
                stream=stream, pool=graph_pool, compile_decoder=compile_decoder, materialize=materialize,
                progress=progress, label=label, cache_root=config.kernel_cache,
                collective=collective, coordinator=coordinator, retain_graphs=config.retain_graphs,
                warmup_storage=core_storage, compile_options=pdl_compile_options(device))
            graphs.update(captured)
            compiled_functions.clear()
            compiled_functions.update(compiled)

        page_capacity = config.preparation_pages

        def rebind_cache(pages):
            for decoder in decoders:
                for index in g.qsa_layers:
                    decoder.layers[index][1].rebind_pages_for_preparation(pages[index])
                decoder.qsa_states = pages
            if speculation is not None:
                speculation.rebind_pages_for_preparation(pages)

        if compile_decoder:
            from b12x.preparation import compile_only_launches

            mode = deferred_mode()
            with compile_only_launches():
                rebind_cache({index: value.resize_pages_for_preparation(planned_pages if core_storage is not None else page_capacity, metadata_mode=mode)
                              for index, value in cache.items()})

        final_cache = None
        def materialize_cache():
            nonlocal final_cache
            with phase(progress, "Allocate preparation KV cache"):
                free = minimum_across_ranks(device_memory_info(device)[0], group)
                if page_capacity * page_bytes + config.headroom_bytes > free:
                    raise MemoryError("insufficient memory for preparation KV pages and configured headroom")
                if core_storage is not None:
                    final_cache = {index: value.resize_pages_for_preparation(planned_pages, storage=core_storage,
                        prefix=f"kv-{index}-", backed_pages=page_capacity) for index, value in cache.items()}
                else:
                    final_cache = {index: value.resize_pages_for_preparation(page_capacity)
                                   for index, value in cache.items()}
                report(f"{page_capacity * page_bytes / (1 << 20):.1f} MiB per GPU, {page_capacity:,} pages")
                rebind_cache(final_cache)
                for owner in owners:
                    if isinstance(owner, PreparedMaintenance):
                        owner.rebind_pages_for_preparation(final_cache)
                state.memory_capacity[1] = page_capacity

        capture_catalog(compile_decoder=compile_decoder, materialize=materialize_cache)
        tiered_export = tiered.export_kwargs(
            stream=stream, graph_pool=graph_pool, core_storage=core_storage,
            serving_graph_names=tuple(graphs.keys()),
        )
        session.freeze()
        free, total = device_memory_info(device)
        memory = {"weights_bytes": weights.allocated_bytes, "ngram_request_bytes": table.mailbox.host_view.nbytes
                  + (tether_channel.mailbox.host_view.nbytes if tether_channel else 0),
            "tether_ple_staging_bytes": tether_channel.staging_bytes if tether_channel else 0,
            "hybrid_state_bytes": state.backing.nbytes, "state_rows": state_rows,
            "preparation_state_bytes": state.backed_slots * layout.row_bytes,
            "preparation_state_rows": state.backed_slots,
            "pages": page_capacity, "page_bytes": page_bytes, "kv_bytes": page_capacity * page_bytes,
            "cached_token_capacity": page_capacity * 64, "headroom_bytes": config.headroom_bytes, "page_tokens": 64,
            "free_device_bytes": free, "total_device_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
            "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": workspaces.nbytes, "graphs": len(graphs), "tuning": tuning,
            "prefill_chunk_size": config.prefill_chunk_size, "prefill_capacities": config.prefill_capacities,
            "mixed_shapes": config.mixed_shapes,
            "mixed_prefill": config.mixed_prefill,
            "compiled_decoder": compile_decoder, "rank": rank, "world_size": shard.world_size,
            "shard_hyperconnections": config.shard_hyperconnections,
            "force_moe_decode_a16": config.force_moe_decode_a16,
            "moe_prefill_activation": config.moe_prefill_activation,
            "force_dense_a16": config.force_dense_a16,
            "expert_scale_compression": config.expert_scale_compression,
            "target_head_quantization": config.target_head_quantization}
        if scoring is not None:
            memory.update(scoring.memory_report())
        if speculation is not None:
            memory.update(mtp_weights_bytes=0 if mtp_weights is None else mtp_weights.allocated_bytes,
                speculative_widths=config.speculative_widths,
                speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
                speculative_shapes=config.speculative_shapes,
                speculative_round_shapes=config.speculative_round_shapes,
                speculative_graph_budget=config.speculative_graph_budget,
                speculative_method=config.speculative_method,
                speculative_state_columns=8, draft_raw_ring_capacity=layout.draft_ring_capacity if has_mtp else 0,
                speculative_fixed_width=config.speculative_fixed_width)
        tokenizer_path = frontend_asset_path(manifest.snapshot, "tokenizer.json")
        tokenizer_sha256 = manifest.metadata_sha256["tokenizer.json"]
        cache_regions = [history_region(buffers, f"cache.{layer}.{name}", getattr(value, name), contract_proto.PAGED_KEY_VALUE,
            tokens_per_record=4 if name == "compressed_k_cache" else 1)
            for layer, value in (final_cache or cache).items()
            for name in ("main_k_cache", "main_v_cache", "compressed_k_cache")]
        buffers["request_pending_token"] = requests.pending_token
        image_spec = (QWEN38_IMAGE_SPEC if g is QWEN38_GEOMETRY else QWEN4_IMAGE_SPEC) if has_vision else None
        video_spec = QWEN_VIDEO_SPEC if has_vision else None
        server_config = {"model_id": MODEL_ID if g is QWEN38_GEOMETRY else active_recipe.served_model_name,
            "identity": _identity(manifest, shard.world_size, config=config, draft_config=draft_config, steering_sha256=steering_hex,
                                  tether_identity=tether_identity),
            "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
            "pages": page_capacity, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": 64,
            "frontend": prepare_frontend(manifest.snapshot, eos_token_ids=[248046, 248044], image_spec=image_spec, video_spec=video_spec),
            "sampling_defaults": active_recipe.sampling_defaults.as_dict(),
            "model_contract": prepare_contract(signatures, buffers, state, image_slots=config.image_concurrency, page_tokens=64, draft_lag=1 if has_mtp else (0 if has_parallel_draft else None), embedding_tables=(0, 1) if tether_channel else (0,), regions=cache_regions, steering=has_steering),
            "assets": {"tokenizer": {"path": str(tokenizer_path.resolve()), "sha256": tokenizer_sha256}}}
        template_bytes = frontend_asset_path(manifest.snapshot, "chat_template.jinja").read_bytes()
        if (
            g.strict_frontend_hashes
            and manifest.metadata_sha256.get("chat_template.jinja") == FRONTEND_SHA256["chat_template.jinja"]
        ):
            server_config["assets"]["chat_template"] = annotated_template_asset(
                template_bytes, Path(__file__).with_name("assets") / "chat_template.patch.json"
            )
        else:
            server_config["assets"]["chat_template"] = _qwen4_template_asset(template_bytes)
        if speculation is not None:
            server_config.update(speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
                speculative_fixed_width=config.speculative_fixed_width)
        resources = (scoring, weights, table, session, state, requests, inputs, lookahead_inputs, workspaces, rotary,
            cache, final_cache, admission, transfer, features, vision_inputs,
            functions, compiled_functions, decoders, owners, stream, graph_pool, speculation, mtp_weights, draft_weights, draft_head, draft_config, collective, prefill_collective, vocabulary_collective, hidden_gather_collective, result_collective, shortlist_gather_collective, target_topk_gather_collective, logprob_gather_collective, qsa_decode_gather_collective, qsa_prefill_gather_collective, coordinator, *tiered.resources())
        report(f"prepared {len(graphs)} graphs with {page_capacity} preparation KV pages")
        from .export import disposable_ranges

        export_zero_ranges = disposable_ranges(cache=final_cache)
        return PreparedModel(rebuild_weights=_rebuild_weights(weights, mtp_weights, draft_weights, draft_head),
            device=device.index, max_active=config.max_active, graphs=graphs, buffers=buffers, signatures=signatures,
            **tiered_export,
            export_zero_ranges=(*export_zero_ranges, *(() if scoring is None else scoring.zero_ranges()), *completion.zero_ranges(),
                                *((t.data_ptr(), t.nbytes) for t in table.buffers().values()),
                                *(tether_channel.zero_ranges() if tether_channel else ()),
                                *tiered.zero_ranges()),
            export_events=export_table.events(),
            grammar_delivery=grammar_delivery,
            core_data=export_table if rank == 0 else None,
            resources=resources, server_config=server_config, memory_report=memory, session=session,
            close_resources=(export_table,
                             *((scoring,) if scoring is not None else ()),
                             *tiered.close_resources(),
                             *tuple(runtime for runtime in (prefill_collective, hidden_gather_collective, result_collective, shortlist_gather_collective, target_topk_gather_collective, logprob_gather_collective, qsa_decode_gather_collective, qsa_prefill_gather_collective)
                                    if runtime is not None and runtime is not collective),
                             *((vocabulary_collective, collective) if collective is not None else ())))
    except BaseException:
        _close_failed_preparation(graphs, device=device, tiered=tiered, session=session,
                                  grammar_delivery=grammar_delivery, export_table=export_table)
        raise


def _close_failed_preparation(graphs, *, device, tiered, session, grammar_delivery, export_table):
    # Work queued before capture still needs a drain when the graph catalog is empty.
    reset_failed_preparation_graphs(
        graphs, device=device, owners=(tiered, session, grammar_delivery, export_table),
    )
    tiered.close()
    session.close()
    if grammar_delivery is not None:
        grammar_delivery.close()
    export_table.close()
