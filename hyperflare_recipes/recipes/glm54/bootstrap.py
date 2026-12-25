# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a GLM-5.4 tensor-parallel rank before Helios native serving takes ownership."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_prefill_dma_all_reduce_runtime,
    create_result_broadcast_runtime,
    one_shot_all_reduce_tokens,
)
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.image_specs import GLM54_IMAGE_SPEC, GLM54_VIDEO_SPEC
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from hyperflare_recipes.components.weights import transient_storage_context
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import (
    batch_capacities,
    request_capacity,
    serving_modes,
    speculative_token_capacity,
)
from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards, reset_captured_graphs
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.deferred import deferred_mode
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .batch import BatchInputs, PreparedBatch
from .contract import PAGE_RECORDS, prepare as prepare_contract
from .dcp_ops import Glm54DcpContext
from .frontend import chat_template_asset
from .generation import PreparedGeneration
from .maintenance import PreparedMaintenance
from .mla import _projection_activation_mode
from .model import Glm54Config, Glm54VisionModel
from .moe import SUPPORTED_WORLD_SIZES
from .parallel import (
    glm54_prefill_capacities,
    glm54_scored_prefill_capacities,
    local_moe_intermediate,
)
from .prefill_multiwave import resolve_multiwave_geometry
from .pool import ContinuationPool, page_bytes
from .recipe import RECIPE, Glm54Parameters
from .speculative import PreparedPrefill, PreparedSpeculativeDecode, SpeculativePreparation
from .stack import DecoderScratch, PreparedGlm54Stack
from .state import DecoderMetadata, continuation_layout
from .vision import PreparedVision, VisionMetadata, VisionScratch
from .vision_state import (
    FEATURES,
    PATCH_CAPACITIES,
    VISION_OUTPUT_HIDDEN,
    PreparedVisionGeneration,
    VisionInputs,
)
from .weights import ModelWeights

_COMPILED_KINDS = (
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "resume",
    "speculative",
    "vision",
    "init",
    "restore",
    "snapshot",
)
# Allocator granularity and fragmentation slack beyond the headroom kept after final KV allocation.
_KV_ALLOCATION_MARGIN = 64 << 20

PreparedRank = PreparedModel


def _default_parameters() -> Glm54Parameters:
    return replace(
        RECIPE.parameters.without_speculation(),
        max_concurrency=4,
    )


def _capture_trial_graphs(
    forwards,
    signatures,
    *,
    session,
    device,
    stream,
    graph_pool,
    collective,
    coordinator,
    progress,
    core_storage,
):
    """Capture uncompiled trial graphs only when sizing KV pages from live device free memory.

    Native exports use fixed preparation_pages and size serving KV capacity at load time.
    Skipping trial capture during export keeps core_storage.graph_pool empty until the
    compiled capture_forwards() pass.
    """
    if core_storage is not None:
        return {}
    trials, _ = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=collective,
        coordinator=coordinator,
        compile_decoder=False,
        progress=progress,
        label="Measure graph memory",
        warmup_storage=None,
    )
    return trials


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Rank-level preparation configuration for GLM-5.4 (`GlmLoopForConditionalGeneration`)."""

    parameters: Glm54Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1, 2, 3)
    # Each rank's host when ranks run on separate hosts; devices are then host-local ordinals.
    hosts: tuple[str, ...] | None = None
    pages: int | None = None
    # Without fixed pages, KV pages fill free memory measured after graph capture, at least this many.
    minimum_pages: int | None = None
    # Chat template descriptor resolved once before ranks start; None resolves it from the snapshot.
    chat_template: dict | None = None
    # SM103 uses checkpoint-scaled A4; SM120/121 retain A16 with A4 prefill launches.
    expert_activation: str = "auto"
    # Expand routed experts' CSF block scales once at load instead of before every expert launch.
    expand_expert_scales: bool = False

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    @property
    def compress_expert_scales(self) -> bool:
        return self.parameters.compress_expert_scales

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def dflash_draft(self) -> str | None:
        return self.parameters.dflash_draft

    @property
    def has_dflash(self) -> bool:
        return bool(self.mtp and self.dflash_draft is not None)

    @property
    def has_mtp_layer(self) -> bool:
        return bool(self.mtp and self.dflash_draft is None)

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def host_embedding(self) -> bool:
        return self.parameters.host_embedding

    @property
    def paged_swa(self) -> bool:
        return self.parameters.paged_swa

    @property
    def tiered_moe_offload(self):
        return self.parameters.tiered_moe_offload

    @property
    def draft_expert_quantization(self) -> str | None:
        return self.parameters.draft_expert_quantization

    @property
    def draft_projection_quantization(self) -> str | None:
        return self.parameters.draft_projection_quantization

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Glm54Parameters):
            raise TypeError("GLM-5.4 PreparationConfig requires Glm54Parameters")
        if self.mtp_only and (
            not self.mtp
            or max(self.speculative_widths, default=1) <= 1
            or self.speculative_fixed_width == 1
        ):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.speculative_widths and max(self.speculative_widths) > 8:
            raise ValueError("GLM-5.4 verification storage supports at most seven draft tokens")
        if self.expert_activation not in ("auto", "a4", "a16"):
            raise ValueError("GLM-5.4 expert activation must be auto, a4, or a16")
        if type(self.expand_expert_scales) is not bool:
            raise TypeError("expand_expert_scales must be a boolean")
        if self.draft_expert_quantization not in (None, "nvfp4_w4a16", "bf16"):
            raise ValueError("GLM-5.4 draft_expert_quantization must be None, 'nvfp4_w4a16', or 'bf16'")
        if self.draft_projection_quantization not in (None, "nvfp4", "mxfp8", "bf16"):
            raise ValueError("GLM-5.4 draft_projection_quantization must be None, 'nvfp4', 'mxfp8', or 'bf16'")
        if self.draft_head_quantization not in (None, "nvfp4", "mxfp8", "bf16"):
            raise ValueError("GLM-5.4 draft_head_quantization must be None, 'nvfp4', 'mxfp8', or 'bf16'")
        if (
            self.draft_expert_quantization is not None
            or self.draft_projection_quantization is not None
            or self.draft_head_quantization is not None
        ) and not self.mtp:
            raise ValueError("draft precision overrides require enabled MTP speculation")

        from ignition.planning import host_shape_error

        error = host_shape_error(
            self.roce_ring,
            self.roce_chain,
            None if self.hosts is None else len(self.hosts),
        )
        if error:
            raise ValueError(error)

        self.speculative_shapes
        if self.speculative_fixed_width is not None and (
            type(self.speculative_fixed_width) is not int
            or self.speculative_fixed_width not in self.speculative_widths
        ):
            raise ValueError("fixed speculative width must belong to the configured widths")
        if type(self.compile_decoder) is not bool or type(self.stream_overlap) is not bool:
            raise TypeError("compile_decoder and stream_overlap must be booleans")

        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if (
            not isinstance(self.devices, tuple)
            or len(self.devices) not in SUPPORTED_WORLD_SIZES
            or len(set(placements)) != len(self.devices)
            or (
                self.hosts is not None
                and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
            )
            or any(type(d) is not int or d < 0 for d in self.devices)
        ):
            raise ValueError("GLM-5.4 requires one, two, four, eight, or nine distinct CUDA devices")
        if self.dcp_size > 1:
            if self.paged_swa:
                raise ValueError("GLM-5.4 Pure DCP=9 does not support --paged-swa; use fixed 128-token ring SWA")
            if self.has_mtp_layer:
                raise ValueError(
                    "GLM-5.4 Pure DCP=9 speculation requires --dflash-draft <path> (or --no-mtp); "
                    "MTP-78 drafting is not wired for DCP=9"
                )

        for name in ("context", "prefill_chunk_size", "max_active", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if not self.page_tokens <= self.context <= 1_048_576 or self.context % self.page_tokens:
            raise ValueError(f"GLM-5.4 context must be {self.page_tokens}-aligned in [{self.page_tokens},1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        request_capacity(self.max_active)
        if type(self.language_model_only) is not bool:
            raise TypeError("language_model_only must be a boolean")
        if self.language_model_only and self.image_concurrency:
            raise ValueError("--language-model-only cannot accompany positive image concurrency")
        if self.image_concurrency:
            from ignition.components.capacity import image_capacity

            image_capacity(self.max_active, self.image_concurrency)
        if self.pages is not None and (type(self.pages) is not int or not 0 < self.pages <= 2_147_483_647):
            raise ValueError("page capacity must be a positive signed 32-bit integer")
        if self.minimum_pages is not None and (
            type(self.minimum_pages) is not int
            or self.minimum_pages <= 0
            or (self.pages is not None and self.minimum_pages > self.pages)
        ):
            raise ValueError("minimum page capacity must be positive and at most the fixed page capacity")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        from ignition.components.capacity import speculative_shapes

        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def token_capacity(self) -> int:
        return max(
            self.prefill_chunk_size,
            self.request_capacity,
            max((b * w for b, w in self.speculative_shapes), default=0) if self.mtp else 0,
        )

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        caps = glm54_prefill_capacities(self.prefill_chunk_size, len(self.devices))
        if self.tiered_moe_offload.enabled and 128 < self.prefill_chunk_size and 128 not in caps:
            return (128, *caps)
        return caps

    @property
    def scored_prefill_capacities(self) -> tuple[int, ...]:
        return glm54_scored_prefill_capacities(self.prefill_chunk_size, len(self.devices))

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def dcp_size(self) -> int:
        """Pure Interleaved DCP degree (9 on TP=9, 1 otherwise)."""
        return 9 if len(self.devices) == 9 else 1

    @property
    def page_tokens(self) -> int:
        """Logical tokens per KV superpage (576 for Pure DCP=9, 64 for DCP=1)."""
        return PAGE_RECORDS * self.dcp_size

    @property
    def page_capacity(self) -> int:
        """Fixed KV pages, or the context of every active request when memory does not size them."""
        if self.pages is not None:
            return self.pages
        return self.minimum_pages or (self.context // self.page_tokens + int(self.has_mtp_layer)) * self.max_active

    @property
    def preparation_pages(self) -> int:
        """Pages held while tuning and measuring graphs; final pools grow or replace them before capture."""
        if self.pages is not None:
            return self.pages
        return min(
            self.page_capacity,
            self.prefill_chunk_size // self.page_tokens + 2 * self.request_capacity,
        )

    @property
    def completion_token_capacity(self) -> int:
        return max((width for _, width in self.speculative_shapes), default=1) if self.mtp else 1


def _tensor_bytes(*owners) -> int:
    """Bytes of distinct CUDA storages referenced by owners and their nested fields."""
    storages, visited, pending = {}, set(), list(owners)
    while pending:
        item = pending.pop()
        if id(item) in visited:
            continue
        visited.add(id(item))
        if isinstance(item, torch.Tensor):
            if item.device.type == "cuda":
                storage = item.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif hasattr(item, "__dataclass_fields__"):
            pending.extend(vars(item).values())
    return sum(storages.values())


def _memory_breakdown(
    device,
    *,
    weights: int,
    continuation: int,
    kv: int,
    operator_scratch: int,
    decoder_scratch: int,
    collective,
    headroom: int,
    compiled_reservation: int,
) -> dict[str, int]:
    """Summarize one rank's device and host memory usage once serving graphs are captured."""
    import resource

    from ignition.preparation.host_memory import device_memory_info

    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    region = getattr(collective, "_region", None)
    named = weights + continuation + kv + operator_scratch + decoder_scratch
    return {
        "weights": weights,
        "continuation": continuation,
        "kv": kv,
        "operator_scratch": operator_scratch,
        "decoder_scratch": decoder_scratch,
        "other_allocated": allocated - named,
        "cached_unallocated": reserved - allocated,
        "collective_pinned_host": 0 if region is None else region.numel() * region.element_size(),
        "compiled_forward_reservation": compiled_reservation,
        "headroom": headroom,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10,
        "available": device_memory_info(device)[0],
        "cuda_free": torch.cuda.mem_get_info(device)[0],
    }


def _dedupe_close_resources(*resources) -> tuple[object, ...]:
    """Return non-None closeable resources in order, deduplicated by object identity."""
    seen: set[int] = set()
    ordered: list[object] = []
    for resource in resources:
        if resource is None or id(resource) in seen:
            continue
        seen.add(id(resource))
        ordered.append(resource)
    return tuple(ordered)


@torch.no_grad()
@with_autotune_effort
def prepare_rank(
    snapshot: Path,
    config: PreparationConfig,
    *,
    rank: int,
    group,
    progress=None,
    core_storage=None,
) -> PreparedRank:
    """Load, tune, compile, and capture text serving graphs on one GLM-5.4 TP rank.

    The caller must terminate the complete rank group if any preparation fails.
    Successful cleanup requires every rank to close its IPC runtime together
    after native replay drains. Core storage backs device memory, collective
    mappings, and graphs at addresses reproduced by Helios native restore.
    """
    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    def memory(stage: str) -> None:
        free = torch.cuda.mem_get_info(device)[0]
        statm_path = Path("/proc/self/statm")
        if statm_path.is_file() and hasattr(os, "sysconf"):
            rss = int(statm_path.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        else:
            rss = 0
        report(
            f"{stage}: free={free >> 20} MiB, allocated={torch.cuda.memory_allocated(device) >> 20} MiB, "
            f"reserved={torch.cuda.memory_reserved(device) >> 20} MiB, rss={rss >> 20} MiB"
        )

    snapshot = Path(snapshot).resolve()
    # Only a rank that exports a server section needs the chat template: rank zero,
    # or every rank when all ranks share one host. Remote worker ranks export weights only.
    template = None
    if rank == 0 or config.hosts is None:
        template = config.chat_template or chat_template_asset(snapshot)

    shard = TensorParallelShard(rank, len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("a GLM-5.4 rank group exists exactly when more than one rank prepares")
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    from hyperflare_recipes.components.model import validate_max_position_embeddings

    validate_max_position_embeddings(manifest.metadata_path, config.context, recipe="GLM-5.4")

    from hyperflare_recipes.components.sm103 import is_sm103
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from ignition.preparation import core_snapshot

    expert_activation = config.expert_activation
    if expert_activation == "auto":
        expert_activation = "a4" if is_sm103(device) else "a16"

    snapshot_config = Glm54Config.load(snapshot)
    snapshot_text = snapshot_config.text_config
    num_moe_layers = snapshot_text.num_hidden_layers - snapshot_text.first_k_dense_replace
    lcm_shards = core_snapshot.current_lcm_shards()
    tiered = TieredMoeAttachment.configure(
        config.tiered_moe_offload,
        model_tag="glm54",
        num_layers=num_moe_layers,
        num_experts=snapshot_text.n_routed_experts,
        hidden_size=snapshot_text.hidden_size,
        intermediate_size=local_moe_intermediate(shard.world_size, snapshot_text.moe_intermediate_size),
        top_k=snapshot_text.num_experts_per_tok,
        kernel_cache=config.kernel_cache,
        manifest=manifest,
        group=group,
        s_active_decode=64,
        s_active_prefill=64,
        is_sigmoid_router=True,
        k_dma=1,
        k_nvme=4,
        rank=shard.rank,
        world_size=shard.world_size,
        lcm_shards=lcm_shards,
    )

    spans_hosts = config.hosts is not None and len(set(config.hosts)) > 1
    host_allocator = None if core_storage is None else core_storage.host_allocate
    peers = (
        (group, core_storage.peer_storage)
        if (group is not None and core_storage is not None and not spans_hosts)
        else None
    )
    draft_active = bool(config.mtp and config.parameters.speculation.draft_tokens > 0)
    with transient_storage_context(core_storage):
        weights = ModelWeights.load(
            manifest,
            device,
            shard=shard,
            progress=progress,
            mtp=config.has_mtp_layer,
            expert_activation=expert_activation,
            compress_expert_scales=config.compress_expert_scales,
            expand_expert_scales=config.expand_expert_scales,
            online_mxfp8=config.online_mxfp8,
            host_embedding=config.host_embedding,
            host_allocator=host_allocator,
            draft_expert_quantization=config.draft_expert_quantization if config.has_mtp_layer else None,
            draft_projection_quantization=config.draft_projection_quantization if config.has_mtp_layer else None,
            draft_head_quantization=config.draft_head_quantization if (draft_active and config.has_mtp_layer) else None,
            dflash_draft=config.dflash_draft if config.has_dflash else None,
            language_model_only=config.language_model_only,
            tiered_packer=tiered.packer,
            peers=peers,
        )
    tiered.bind_weights(weights, device=device, core_storage=core_storage)
    torch.cuda.empty_cache()
    if torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
    memory("after weights")

    text_config = weights.config.text_config
    hidden_size = text_config.hidden_size
    vocab_size = text_config.vocab_size
    vocab_first, vocab_last = shard.padded_partition(vocab_size, alignment=64)
    local_vocab = vocab_last - vocab_first

    # GLM-5.4 attention, indexer, batch metadata, and stack operate on replicated 64-record KV planes.
    page_tokens = config.page_tokens
    dcp_size = config.dcp_size
    dcp_ctx: Glm54DcpContext | None = None
    virtual_pages = None
    session = None
    collective = prefill_collective = vocabulary_collective = None
    shortlist_collective = result_collective = None
    sampling_collective = logprob_collective = embed_ag_collective = None
    scoring = None
    dflash_cfg = weights.config.draft if config.has_dflash else None
    dflash_shard = weights.draft_shard if config.has_dflash else None

    try:
        with phase(progress, "Allocate model state and collectives"):
            layout = continuation_layout(
                weights.config,
                page_tokens=page_tokens,
                mtp=config.has_mtp_layer,
                paged_swa=config.paged_swa,
                dflash_config=dflash_cfg,
                draft_shard=dflash_shard,
                dcp_size=dcp_size,
            )
            # Native loading sizes a core's continuation rows and KV pages from the serving host's
            # memory within their virtual extents. A core backs only preparation rows and pages.
            snapshots = (
                1 if core_storage is not None else layout.snapshot_capacity(config.snapshot_budget_bytes)
            )
            if snapshots < 1:
                raise ValueError("GLM-5.4 snapshot budget must hold at least one continuation row")
            pages = config.preparation_pages
            blocks = config.context // page_tokens
            slots = config.request_capacity
            state_rows = snapshots + slots
            per_page_bytes = page_bytes(
                weights.config,
                page_tokens=page_tokens,
                mtp=config.has_mtp_layer,
                paged_swa=config.paged_swa,
                dcp_size=dcp_size,
            )
            total_device_bytes = torch.cuda.mem_get_info(device)[1]
            max_cache_pages = minimum_across_ranks(total_device_bytes // per_page_bytes, group)
            max_state_rows = minimum_across_ranks(total_device_bytes // layout.row_bytes, group)
            if core_storage is None:
                from ignition.preparation.virtual_storage import VirtualStorage

                virtual_pages = VirtualStorage(device)
            pool = ContinuationPool.allocate(
                weights.config,
                state_rows + 1,
                pages,
                device,
                page_tokens=page_tokens,
                mtp=config.has_mtp_layer,
                paged_swa=config.paged_swa,
                dcp_size=dcp_size,
                dflash_config=dflash_cfg,
                draft_shard=dflash_shard,
                storage=core_storage,
                maximum_pages=max_cache_pages,
                maximum_rows=max_state_rows if core_storage is not None else None,
                virtual=virtual_pages,
            )
            requests = DeviceRequestState.allocate(device, vocab_size=vocab_size, capacity=slots)
            has_vision = weights.vision is not None
            inputs = BatchInputs.allocate(
                config.token_capacity,
                blocks,
                device,
                capacity=slots,
                prefill_positions=has_vision,
                steering=False,
            )
            admission = AdmissionBuffers.allocate(device, vocab_size=vocab_size, capacity=slots)
            commands = StateCommands.allocate(device, capacity=slots)
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            sequence = torch.zeros(1, dtype=torch.int64, device=device)
            completion = CompletionOutputs.allocate(
                (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
                device=device,
            )
            grammar_delivery = attach_recipe_grammar_delivery(
                requests,
                config,
                completion,
                frame=frame,
                shard=shard,
            )

            coordinator = CollectivePreparation(group) if group is not None else None
            ipc = None if core_storage is None else core_storage.peer_storage
            sample_rows = (
                max(b * w for b, w in config.speculative_shapes)
                if config.mtp
                else config.request_capacity
            )
            decode_rows = max(config.request_capacity, sample_rows)
            if coordinator is not None and coordinator.spans_hosts:
                gather_bytes = sample_rows * local_vocab * 2
                collective = prefill_collective = vocabulary_collective = create_roce_runtime(
                    group,
                    device,
                    max_tokens=decode_rows,
                    pipe_tokens=config.token_capacity,
                    hidden_size=hidden_size,
                    gather_bytes=gather_bytes,
                    ring=config.roce_ring,
                    ring_open=config.roce_chain,
                    core_storage=core_storage,
                )
                embed_ag_collective = collective
                if config.mtp:
                    sampling_collective = collective
                    logprob_collective = collective
            elif group is not None:
                dma_threshold = 576 if shard.world_size == 9 else DMA_PREFILL_TOKENS
                dma_caps = list(config.prefill_capacities)
                if config.prompt_logprobs:
                    dma_caps.extend(config.scored_prefill_capacities)
                dma_wave_tokens = []
                for cap in dma_caps:
                    if cap >= dma_threshold and (cap * hidden_size) % (shard.world_size * 8) == 0:
                        geom = (
                            resolve_multiwave_geometry(cap, world_size=shard.world_size)
                            if (config.stream_overlap and not config.paged_swa)
                            else None
                        )
                        dma_wave_tokens.append(geom[1] if geom is not None else cap)
                dma_max_tokens = max(dma_wave_tokens) if dma_wave_tokens else 0
                prefill_collective = (
                    create_prefill_dma_all_reduce_runtime(
                        group,
                        device,
                        max_tokens=dma_max_tokens,
                        hidden_size=hidden_size,
                        ipc=ipc,
                        async_transfer_enabled=config.tiered_moe_offload.enabled,
                    )
                    if dma_max_tokens >= dma_threshold
                    else None
                )
                ar_tokens = (
                    one_shot_all_reduce_tokens(
                        decode_tokens=decode_rows,
                        prefill_capacities=config.prefill_capacities,
                        dma_threshold=dma_threshold,
                        draft_tokens=(
                            slots * dflash_cfg.block_size
                            if (config.has_dflash and dflash_cfg is not None)
                            else 0
                        ),
                        prompt_logprobs=config.prompt_logprobs,
                        scored_capacities=config.scored_prefill_capacities,
                        hidden_size=hidden_size,
                        world_size=shard.world_size,
                    )
                    if prefill_collective is not None
                    else config.token_capacity
                )
                collective = create_all_reduce_runtime(
                    group,
                    device,
                    max_tokens=ar_tokens,
                    hidden_size=hidden_size,
                    ipc=ipc,
                )
                vocab_gather_rows = slots if config.mtp else sample_rows
                vocabulary_collective = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=vocab_gather_rows,
                    columns=local_vocab * shard.world_size,
                    ipc=ipc,
                )
                embed_first, embed_last = shard.padded_partition(hidden_size, alignment=64)
                embed_local_cols = embed_last - embed_first
                embed_ag_collective = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=max(512, decode_rows),
                    columns=embed_local_cols * shard.world_size,
                    ipc=ipc,
                )
                if config.mtp:
                    from hyperflare_recipes.components.vocabulary_sampling import (
                        verification_summary_words,
                    )

                    max_width = max(config.speculative_widths)
                    sampling_collective = create_all_gather_runtime(
                        group,
                        device,
                        max_rows=sample_rows,
                        columns=2 * verification_summary_words(max_width) * shard.world_size,
                        ipc=ipc,
                    )
                    logprob_collective = create_all_gather_runtime(
                        group,
                        device,
                        max_rows=sample_rows,
                        columns=512 * shard.world_size,
                        ipc=ipc,
                    )
                if config.has_dflash:
                    from hyperflare_recipes.components.draft_sampling import (
                        PreparedDraftBlockBroadcast,
                        PreparedDraftDistribution,
                    )
                    from hyperflare_recipes.components.speculation import SpeculativeAcceptance

                    max_width = max(config.speculative_widths)
                    result_layouts = (
                        SpeculativeAcceptance.broadcast_layout(slots, max_width),
                    )
                    if max_width > 1:
                        result_layouts += (
                            PreparedDraftDistribution.broadcast_layout(slots),
                            PreparedDraftBlockBroadcast.broadcast_layout(slots, max_width - 1),
                        )
                    result_collective = create_result_broadcast_runtime(
                        group,
                        device,
                        layouts=result_layouts,
                        ipc=ipc,
                    )
                    shortlist_top_k = dflash_cfg.text["dflash_config"]["selector_top_k"]
                    shortlist_cols = ((shortlist_top_k * 4 + 63) // 64) * 64
                    draft_rows = max(sample_rows, slots * dflash_cfg.block_size)
                    shortlist_collective = create_all_gather_runtime(
                        group,
                        device,
                        max_rows=draft_rows,
                        columns=shortlist_cols * shard.world_size,
                        ipc=ipc,
                    )
                if dcp_size > 1:
                    dcp_ctx = Glm54DcpContext.create(
                        group=group,
                        device=device,
                        max_decode_rows=decode_rows,
                        max_superpages=blocks,
                        coordinator=coordinator,
                        ipc=ipc,
                    )

            tuning_payload = {
                "config": json.loads((snapshot / "config.json").read_text()),
                "headers": [s.header_sha256 for s in manifest.shards],
                "world_size": shard.world_size,
                "dcp_size": dcp_size,
                "contract": "glm54.graph-inputs.v3-w34-dcp9",
                "vision": has_vision,
                "online_mxfp8": config.online_mxfp8,
                "compress_expert_scales": config.compress_expert_scales,
                "expand_expert_scales": config.expand_expert_scales,
                "expert_activation": expert_activation,
                "paged_swa": config.paged_swa,
                "host_embedding": config.host_embedding,
            }
            forward_namespace = dict(tiered.identity_fields())
            forward_namespace["contract"] = "glm54.graph-inputs.v4-dcp9"
            forward_namespace["multiwave"] = bool(config.stream_overlap and not config.paged_swa)
            forward_namespace["prefill_min_mw"] = 3840
            if config.has_dflash:
                forward_namespace["dflash_draft"] = str(Path(config.dflash_draft).resolve())
            elif config.mtp:
                if config.draft_expert_quantization is not None:
                    forward_namespace["draft_expert_quantization"] = config.draft_expert_quantization
                if config.draft_projection_quantization is not None:
                    forward_namespace["draft_projection_quantization"] = config.draft_projection_quantization
                if draft_active and config.draft_head_quantization is not None:
                    forward_namespace["draft_head_quantization"] = config.draft_head_quantization
            if config.host_embedding:
                forward_namespace["host_embedding"] = True
            if config.paged_swa:
                forward_namespace["paged_swa"] = True
            tuning_identity = hashlib.sha256(
                json.dumps(tuning_payload, sort_keys=True).encode()
            ).hexdigest()
            identity = hashlib.sha256(
                json.dumps({**tuning_payload, **forward_namespace}, sort_keys=True).encode()
            ).hexdigest()

            session = RecordedPreparationSession(
                compile_workers=config.compile_workers,
                autotune_effort=config.autotune_effort,
                tuning_replica=config.tuning_replica,
                native_dense_activations=config.native_dense_activations,
                lock_gpu_clocks=config.lock_gpu_clocks,
                device=device,
                checkpoint=tuning_identity,
                forward_namespace=forward_namespace,
                workload_schema="glm54-text-stack-tp-v1",
                numerical_policy="default",
                coordinator=coordinator,
                headroom_bytes=config.headroom_bytes,
                benchmark_storage=core_storage,
            )
            session.__enter__()
            register_benchmark_state(
                session,
                pool.backing,
                storage=pool.backing,
                restore=pool.clear_for_preparation,
            )
            arena = ScratchArena(device, overlap=config.stream_overlap)
            session.register_scratch(arena)

            forwards, signatures, decoders, scratch, metadata = {}, {}, {}, {}, {}
            buffers = dict(
                inputs.buffers(),
                **commands.buffers(),
                **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
                state_pool=pool.backing,
                memory_capacity=pool.memory_capacity,
                sampling_grammar_mask=requests.grammar_mask,
                frame_index=frame,
                submission_sequence=sequence,
                **completion.buffers(),
            )
            tiered.register_buffers(buffers)

            vision_state = vision_inputs = vision_prefill = vision_storage = None
            vision_owners: list[object] = []
            if has_vision:
                vision_inputs = VisionInputs.allocate(device)
                vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
                vision_state = VisionState(
                    inputs,
                    vision_prefill,
                    requests,
                    image_token=weights.config.image_token_id,
                    video_token=weights.config.video_token_id,
                    features=FEATURES,
                    hidden=VISION_OUTPUT_HIDDEN,
                    image_slots=config.image_concurrency,
                )
                vision_storage = VisionScratch.allocate(max(PATCH_CAPACITIES), device, shard=shard)
                buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

            forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
            prefill_storage = DecoderScratch.allocate(
                config.prefill_chunk_size,
                blocks,
                "prefill",
                device,
                shard=shard,
                sample_rows=1,
                page_tokens=page_tokens,
                vocab_size=vocab_size,
                dense_intermediate_size=text_config.intermediate_size,
                loop_swa_window=text_config.loop_swa_window,
                dcp_size=dcp_size,
            )
            decoder_storage = DecoderScratch.allocate(
                decode_rows,
                blocks,
                "decode",
                device,
                shard=shard,
                sample_rows=sample_rows,
                page_tokens=page_tokens,
                vocab_size=vocab_size,
                dense_intermediate_size=text_config.intermediate_size,
                loop_swa_window=text_config.loop_swa_window,
                dcp_size=dcp_size,
            )

            speculation = None
            if config.has_dflash:
                from .dflash import (
                    DFlashSpeculativePreparation,
                    PreparedDFlashPrefill,
                    PreparedDFlashSpeculativeDecode,
                )

                speculation = DFlashSpeculativePreparation(
                    weights,
                    pool,
                    requests,
                    inputs,
                    decoder_storage,
                    session=session,
                    workspace=arena,
                    completion=completion,
                    frame=frame,
                    sequence=sequence,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    shortlist_runtime=shortlist_collective,
                    result_runtime=result_collective,
                    sampling_runtime=sampling_collective,
                    logprob_runtime=logprob_collective,
                    embedding_runtime=embed_ag_collective,
                    sampling_defaults=RECIPE.sampling_defaults,
                    max_cache_pages=max_cache_pages,
                    dcp=dcp_ctx,
                )
            elif config.has_mtp_layer:
                speculation = SpeculativePreparation(
                    weights,
                    pool,
                    requests,
                    inputs,
                    decoder_storage,
                    prefill_storage,
                    session=session,
                    workspace=arena,
                    completion=completion,
                    frame=frame,
                    sequence=sequence,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    max_cache_pages=max_cache_pages,
                    prefill_tokens=config.prefill_chunk_size,
                    decode_tokens=decode_rows,
                    sampling_runtime=sampling_collective,
                    logprob_runtime=logprob_collective,
                    embedding_runtime=embed_ag_collective,
                    sampling_defaults=RECIPE.sampling_defaults,
                )
                buffers["draft_page_tables"] = speculation.draft_tables
                forward_inputs += ("draft_page_tables",)

        scoring = PromptScoring.allocate(
            config,
            device,
            buffers,
            frame=frame,
            group=group,
            ipc=ipc,
            runtime=collective,
            coordinator=coordinator,
        )
        graph_modes = serving_modes(config.mtp, config.mtp_only)
        terminal_capacities = set(
            terminal_prefill_capacities(
                config.prefill_capacities,
                has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
            )
        )
        graph_count = (
            len(graph_modes)
            * (
                prefill_graph_count(
                    config.prefill_capacities,
                    scoring,
                    terminal=terminal_capacities,
                    scored_capacities=config.scored_prefill_capacities,
                )
                + 4 * len(config.batch_capacities)
            )
            + (len(config.batch_capacities) if False in graph_modes else 0)
            + (len(config.speculative_shapes) if config.mtp else 0)
            + (len(PATCH_CAPACITIES) if vision_state is not None else 0)
        )
        swa_blocks = blocks if config.paged_swa else 1
        memory(f"after model state (continuation {pool.backing.nbytes >> 20} MiB, {state_rows} rows)")

        with phase(progress, "Construct graph catalog", total=graph_count) as stage:
            def add(name, function, kind, rows, tokens, fields, *, enabled=None):
                if kind == "scored_prefill":
                    function = PreparedScoredPrefill(function, requests, inputs)
                    fields = (*fields, "prompt_target_tokens")
                forwards[name] = function
                signatures[name] = GraphSignature(
                    kind, rows, tokens, tuple(fields), speculation_enabled=enabled
                )
                stage.update(advance=1)

            if vision_state is not None:
                for capacity in reversed(PATCH_CAPACITIES):
                    name = f"vision{capacity}"
                    storage = vision_storage.rows(capacity)
                    vision_metadata = VisionMetadata.allocate(capacity, 1, device)
                    with torch.device("meta"):
                        module = Glm54VisionModel(weights.config.vision_config)
                    module.eval().requires_grad_(False)
                    encoder = PreparedVision(
                        module,
                        storage,
                        vision_metadata,
                        weights.vision,
                        session=session,
                        name=name,
                        runtime=collective,
                        coordinator=coordinator,
                        projection_workspace=arena,
                        attention_workspace=arena,
                    )
                    encoder.functional(session=session)
                    forward = PreparedVisionGeneration(
                        encoder,
                        vision_inputs,
                        vision_state,
                        completion,
                        frame,
                        sequence,
                    )
                    add(
                        name,
                        forward,
                        "vision",
                        1,
                        capacity,
                        (*vision_inputs.buffers(), "vision_feature_slot"),
                    )
                    vision_owners.extend((vision_metadata, encoder, forward))

            prefill_feedback = (
                torch.empty((config.prefill_chunk_size, hidden_size), dtype=torch.bfloat16, device=device)
                if config.has_mtp_layer
                else None
            )
            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                mode_inputs = tuple(
                    field for field in forward_inputs if enabled or field != "draft_page_tables"
                )
                for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities,
                    () if enabled else config.batch_capacities,
                    scoring,
                    scored_capacities=config.scored_prefill_capacities,
                ):
                    for capacity in capacities:
                        rows = 1 if mode == "prefill" else capacity
                        for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                            name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                            metadata[name] = DecoderMetadata.allocate(
                                capacity,
                                rows,
                                blocks,
                                device,
                                swa_blocks=swa_blocks,
                                steering=False,
                            )
                            storage = prefill_storage if mode == "prefill" else decoder_storage
                            scratch[name] = storage.rows(capacity, mode, sample_rows=rows)
                            # MTP prefill absorption consumes full post-norm hidden feedback;
                            # DFlash2 prefill absorption captures trailing auxiliary taps.
                            feedback = (
                                prefill_feedback[:capacity]
                                if (enabled and mode == "prefill" and config.has_mtp_layer)
                                else None
                            )
                            context_capture = None
                            aux_taps = ()
                            if enabled and mode == "prefill" and config.has_dflash:
                                from hyperflare_recipes.components.dflash2 import PreparedContextCapture

                                prefill_ctx_meta = SimpleNamespace(
                                    positions=metadata[name].indexed.positions,
                                    starts=torch.zeros((1,), dtype=torch.int64, device=device),
                                    requests=metadata[name].indexed.requests,
                                    state_rows=metadata[name].indexed.state_slots,
                                    query_start_loc=metadata[name].indexed.query_start_loc,
                                )
                                aux_taps = tuple(dflash_cfg.target_layers)
                                context_capture = PreparedContextCapture(
                                    prefill_ctx_meta,
                                    len(aux_taps) * hidden_size,
                                    dflash_cfg.attention.window,
                                    compact_prefill=True,
                                )
                            layer_runtime = (
                                prefill_collective
                                if (
                                    prefill_collective is not None
                                    and mode == "prefill"
                                    and capacity >= dma_threshold
                                    and (capacity * hidden_size) % (shard.world_size * 8) == 0
                                )
                                else collective
                            )
                            is_multiwave = (
                                mode == "prefill"
                                and layer_runtime is prefill_collective
                                and prefill_collective is not None
                                and config.stream_overlap
                                and not config.paged_swa
                                and resolve_multiwave_geometry(capacity, world_size=shard.world_size) is not None
                            )
                            reserve_sms = 4 if is_multiwave else 0
                            decoders[name] = PreparedGlm54Stack(
                                weights,
                                scratch[name],
                                pool.decoder,
                                metadata[name],
                                mode=mode,
                                runtime=layer_runtime,
                                vocabulary_runtime=vocabulary_collective,
                                coordinator=coordinator,
                                session=session,
                                name=name,
                                workspace=arena,
                                page_tokens=page_tokens,
                                feedback=feedback,
                                max_cache_pages=max_cache_pages,
                                scoring=scoring if graph_kind == "scored_prefill" else None,
                                vision=vision_state if mode == "prefill" else None,
                                sample=sample,
                                memory_capacity=pool.memory_capacity,
                                reserve_sms=reserve_sms,
                                context_capture=context_capture,
                                aux_taps=aux_taps,
                                embedding_runtime=embed_ag_collective,
                                dcp=dcp_ctx,
                            )
                            batch = PreparedBatch(
                                inputs,
                                requests,
                                metadata[name],
                                mode=mode,
                                shard=shard,
                                pool=pool,
                                validate_prefill=(
                                    vision_state.validate_prefill
                                    if vision_state is not None and mode == "prefill"
                                    else None
                                ),
                            )
                            forward = PreparedGeneration(
                                decoders[name],
                                batch,
                                completion,
                                frame,
                                sequence,
                                pool=pool,
                                runtime=collective,
                                coordinator=coordinator,
                                session=session,
                                name=f"{name}.generation",
                                sample=sample,
                            )
                            if enabled and mode == "prefill":
                                assert speculation is not None
                                if config.has_dflash:
                                    forward = PreparedDFlashPrefill(
                                        speculation, forward, name, metadata=metadata[name]
                                    )
                                else:
                                    forward = PreparedPrefill(speculation, forward, name)
                            if mode == "prefill":
                                fields = (
                                    (*mode_inputs, "vision_token_indices", "vision_feature_slot")
                                    if vision_state is not None
                                    else mode_inputs
                                )
                            else:
                                fields = tuple(
                                    field
                                    for field in mode_inputs
                                    if field not in ("token_ids", "query_lengths", "prefill_positions")
                                )
                            add(
                                name,
                                forward,
                                graph_kind,
                                rows,
                                capacity if mode == "prefill" else 1,
                                fields,
                                enabled=enabled,
                            )

            if speculation is not None:
                spec_inputs = tuple(
                    field for field in forward_inputs if field not in ("token_ids", "prefill_positions")
                )
                for batch_size, width in sorted(
                    config.speculative_shapes,
                    key=lambda shape: shape[0] * shape[1],
                    reverse=True,
                ):
                    name = f"speculative{batch_size}x{width}"
                    operation = (
                        PreparedDFlashSpeculativeDecode(speculation, batch_size, width, name)
                        if config.has_dflash
                        else PreparedSpeculativeDecode(speculation, batch_size, width, name)
                    )
                    operation.prepare()
                    add(name, operation, "speculative", batch_size, width, spec_inputs, enabled=True)

            row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
            head_activation_mode = _projection_activation_mode(weights.head)
            for enabled in graph_modes:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                for capacity in config.batch_capacities:
                    name = f"resume{capacity}" + suffix
                    resume = PreparedResume(
                        weights,
                        requests,
                        pool,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        rows=capacity,
                        runtime=collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        activation_mode=head_activation_mode,
                        workspace=arena,
                    )
                    add(name, resume, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                    for mode in ("init", "restore", "snapshot"):
                        op_name = f"{mode}{capacity}" + suffix
                        maint_draft_tables = (
                            speculation.draft_tables if (enabled and speculation is not None) else None
                        )
                        operation = PreparedMaintenance(
                            mode,
                            requests,
                            pool,
                            commands,
                            inputs,
                            completion,
                            frame,
                            sequence,
                            runtime=collective,
                            coordinator=coordinator,
                            session=session,
                            name=op_name,
                            capacity=capacity,
                            admission_buffers=admission,
                            draft_tables=maint_draft_tables,
                            page_tokens=page_tokens,
                        )
                        fields = (
                            row_inputs
                            if mode == "snapshot"
                            else ("request_state_rows", *admission.__dataclass_fields__)
                        )
                        add(
                            op_name,
                            operation,
                            mode,
                            capacity,
                            1,
                            (
                                *fields,
                                "page_tables",
                                *(("draft_page_tables",) if maint_draft_tables is not None else ()),
                                *commands.buffers(),
                            ),
                            enabled=enabled,
                        )

        scratch.clear()
        metadata.clear()
        decoder_storage = prefill_storage = vision_storage = None
        storage = vision_metadata = feedback = prefill_feedback = None
        if speculation is not None:
            speculation.release_examples()
        if dcp_ctx is not None:
            dcp_ctx.examples.clear()
        torch.cuda.empty_cache()
        memory(f"after graph catalog (operator scratch {arena.nbytes >> 20} MiB)")

        transient_tune = transient_storage_context(core_storage)
        with phase(progress, "Prepare and tune kernels") as stage, transient_tune:
            tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
        torch.cuda.empty_cache()

        from hyperflare_recipes.components.expert_overlap import (
            has_shared_expert_schedule_targets,
            tune_shared_expert_schedules,
        )

        if config.compile_decoder and has_shared_expert_schedule_targets(session):
            with phase(progress, "Tune shared-expert overlap"), (
                transient_storage_context(core_storage)
            ):
                tuning["shared_expert_schedules"] = tune_shared_expert_schedules(
                    session,
                    coordinator=coordinator,
                    cache_root=config.kernel_cache,
                )
            torch.cuda.empty_cache()
            report(f"shared-expert overlap schedules: {tuning['shared_expert_schedules']}")

        report(f"selected kernels: {tuning['selection_counts']}")
        report(
            f"after tuning: free={torch.cuda.mem_get_info(device)[0] >> 20} MiB, "
            f"allocated={torch.cuda.memory_allocated(device) >> 20} MiB, "
            f"reserved={torch.cuda.memory_reserved(device) >> 20} MiB, "
            f"weights={weights.allocated_bytes >> 20} MiB, "
            f"continuation={pool.backing.nbytes >> 20} MiB, "
            f"operator scratch={arena.nbytes >> 20} MiB"
        )
        arena.release_preparation()

        from contextlib import ExitStack, contextmanager

        class _CompositeCapture:
            def __init__(self, primary, extras: tuple[object, ...]) -> None:
                self._primary = primary
                self._extras = tuple(x for x in extras if x is not None and x is not primary)

            def __getattr__(self, name: str):
                return getattr(self._primary, name)

            @contextmanager
            def capture(self, stream=None):
                with ExitStack() as stack:
                    if self._primary is not None and hasattr(self._primary, "capture"):
                        stack.enter_context(self._primary.capture(stream=stream))
                    for item in self._extras:
                        if hasattr(item, "capture"):
                            stack.enter_context(item.capture(stream=stream))
                    yield self._primary

        capture_extras = (
            *(dcp_ctx.capture_collectives() if dcp_ctx is not None else ()),
        )
        capture_collective = (
            _CompositeCapture(collective, capture_extras)
            if (collective is not None and capture_extras)
            else collective
        )

        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
        trials = _capture_trial_graphs(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            graph_pool=graph_pool,
            collective=capture_collective,
            coordinator=coordinator,
            progress=progress,
            core_storage=core_storage,
        )
        torch.cuda.empty_cache()

        from ignition.preparation.host_memory import COMPILED_FORWARD_BYTES, device_memory_info

        integrated = torch.cuda.get_device_properties(device).is_integrated
        binds_pages = core_storage is None and virtual_pages is None
        if core_storage is not None:
            pages = config.preparation_pages
            memory(f"after preparation release (the core backs {pages} preparation KV pages)")
        else:
            free = device_memory_info(device)[0]
            if integrated and config.compile_decoder:
                free -= (
                    sum(signature.kind in _COMPILED_KINDS for signature in signatures.values())
                    * COMPILED_FORWARD_BYTES
                )
            if virtual_pages is not None:
                # Preparation pages stay backed and become the leading pages of the grown pools;
                # growing rounds each dynamic region up to the CUDA allocation granularity.
                free += (
                    virtual_pages.nbytes
                    - len(virtual_pages.dynamic_regions) * virtual_pages.granularity
                )
            available = minimum_across_ranks(free - config.headroom_bytes - _KV_ALLOCATION_MARGIN, group)
            pages = available // per_page_bytes if config.pages is None else config.pages
            if integrated and binds_pages and config.pages is None and pages > 0:
                step = 1 << max(0, (pages // 8).bit_length() - 1)
                pages = pages // step * step
            memory(
                f"after graph measurement (KV may use {max(0, available) >> 20} MiB on every rank, "
                f"{max(0, pages)} pages)"
            )
            if pages < (config.minimum_pages or config.preparation_pages) or pages * per_page_bytes > available:
                raise MemoryError(
                    "prepared graph catalog leaves insufficient memory for requested KV pages and headroom"
                )

        def rebind_pages() -> None:
            for forward in forwards.values():
                target = forward.forward if isinstance(forward, PreparedScoredPrefill) else forward
                if hasattr(target, "rebind_pages"):
                    target.rebind_pages(pages)

        if config.compile_decoder and binds_pages:
            from b12x.preparation import compile_only_launches

            with compile_only_launches():
                pool.replace_pages(pages, metadata_mode=deferred_mode())
                for name, forward in forwards.items():
                    target = forward.forward if isinstance(forward, PreparedScoredPrefill) else forward
                    if signatures[name].kind in _COMPILED_KINDS and hasattr(target, "rebind_pages"):
                        target.rebind_pages(pages)

        def materialize_cache() -> None:
            with phase(progress, "Allocate KV cache") as stage:
                if core_storage is not None:
                    core_storage.grow("KV_PAGES", pages)
                elif virtual_pages is not None:
                    virtual_pages.grow("KV_PAGES", pages)
                else:
                    pool.replace_pages(pages)
                    rebind_pages()
                pool.memory_capacity[1] = pages
                stage.update(
                    f"{pages * per_page_bytes / (1 << 30):.2f} GiB per GPU · "
                    f"{pages * page_tokens:,} tokens"
                )
                if trials:
                    reset_captured_graphs(trials, drain_device=device)
                    trials.clear()
                torch.cuda.empty_cache()
            memory("after KV allocation")

        from hyperflare_recipes.components.pdl_compile import pdl_compile_options

        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=capture_collective,
            coordinator=coordinator,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=materialize_cache,
            warmup_storage=core_storage,
            compile_options=pdl_compile_options(device),
            compile_kinds=_COMPILED_KINDS,
            retain_forwards=True,
        )
        tiered_export = tiered.export_kwargs(
            stream=stream,
            graph_pool=graph_pool,
            core_storage=core_storage,
            serving_graph_names=tuple(graphs.keys()),
        )
        if core_storage is not None and config.stream_overlap and config.retain_graphs:
            # Preserve per-node stream priority attributes (CU_LAUNCH_ATTRIBUTE_PRIORITY) when
            # Helios instantiates exported graphs: AUTO_FREE_ON_LAUNCH (1) | USE_NODE_PRIORITY (8).
            for graph in graphs.values():
                if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
                    graph._flare_instantiation_flags = 9

        kv_bytes = pages * per_page_bytes
        if integrated:
            import resource

            memory(
                f"after capture (process peak RSS "
                f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10} MiB)"
            )
        breakdown = _memory_breakdown(
            device,
            weights=weights.allocated_bytes,
            continuation=pool.backing.nbytes,
            kv=kv_bytes,
            operator_scratch=arena.nbytes,
            decoder_scratch=_tensor_bytes(prefill_storage, decoder_storage),
            collective=collective,
            headroom=config.headroom_bytes,
            compiled_reservation=(
                sum(signature.kind in _COMPILED_KINDS for signature in signatures.values())
                * COMPILED_FORWARD_BYTES
                if integrated and config.compile_decoder and core_storage is None
                else 0
            ),
        )
        report("memory breakdown (MiB): " + ", ".join(f"{key}={value >> 20}" for key, value in breakdown.items()))

        session.freeze()
        pool.clear_for_preparation()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        free, total = torch.cuda.mem_get_info(device)
        memory_report = {
            "rank": rank,
            "world_size": shard.world_size,
            "device": config.devices[rank],
            "weights_bytes": weights.allocated_bytes,
            "continuation_bytes": pool.backing.nbytes,
            "state_rows": state_rows,
            "pages": pages,
            "page_bytes": per_page_bytes,
            "kv_bytes": kv_bytes,
            "completion_output_bytes": completion.nbytes,
            "operator_scratch_bytes": arena.nbytes,
            "graphs": len(graphs),
            "prefill_capacities": config.prefill_capacities,
            "free_device_bytes": free,
            "total_device_bytes": total,
            "headroom_bytes": config.headroom_bytes,
            "page_tokens": page_tokens,
            "dcp_size": dcp_size,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "tuning": tuning,
            "compiled_decoder": config.compile_decoder,
            "breakdown": breakdown,
            "state_row_bytes": pool.layout.row_bytes,
            "paged_swa": config.paged_swa,
            "host_embedding": config.host_embedding,
            "online_mxfp8": config.online_mxfp8,
            "compress_expert_scales": config.compress_expert_scales,
        }
        if scoring is not None:
            memory_report.update(scoring.memory_report())
        if config.mtp:
            memory_report.update(speculative_shapes=config.speculative_shapes)

        assets = {"tokenizer": verified_file_asset(snapshot / "tokenizer.json")}
        if template is not None:
            assets["chat_template"] = template

        generation_path = snapshot / "generation_config.json"
        if generation_path.is_file():
            generation = json.loads(generation_path.read_text())
            eos_token_ids = generation.get("eos_token_id", list(weights.config.eos_token_id))
        else:
            eos_token_ids = list(weights.config.eos_token_id)

        cache_regions = pool.history_regions(buffers, replicated=(dcp_size == 1))
        buffers["request_pending_token"] = requests.pending_token
        server_config = {
            "identity": identity,
            "model_id": snapshot.name,
            "max_sequence_tokens": config.context,
            "prefill_chunk_size": config.prefill_chunk_size,
            "pages": pages,
            "state_rows": state_rows,
            "snapshots": snapshots,
            "page_tokens": page_tokens,
            "frontend": prepare_frontend(
                snapshot,
                eos_token_ids=eos_token_ids,
                image_spec=GLM54_IMAGE_SPEC if vision_state is not None else None,
                video_spec=GLM54_VIDEO_SPEC if vision_state is not None else None,
                preprocessor=snapshot / "processor_config.json",
            ),
            "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
            "assets": assets,
            "model_contract": prepare_contract(
                signatures,
                buffers,
                pool,
                page_tokens=page_tokens,
                draft_lag=0 if config.has_dflash else (1 if config.has_mtp_layer else None),
                regions=cache_regions,
                image_slots=config.image_concurrency,
                steering=False,
            ),
        }
        if config.mtp:
            server_config.update(
                speculative_widths=config.speculative_widths,
                speculative_token_capacity=speculative_token_capacity(
                    config.max_active,
                    max(config.speculative_widths),
                    config.speculative_token_capacity,
                ),
                speculative_fixed_width=config.speculative_fixed_width,
            )

        resources = (
            scoring,
            weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            decoders,
            decoder_storage,
            prefill_storage,
            scratch,
            metadata,
            compiled,
            stream,
            graph_pool,
            session,
            collective,
            prefill_collective,
            vocabulary_collective,
            shortlist_collective,
            result_collective,
            sampling_collective,
            logprob_collective,
            embed_ag_collective,
            dcp_ctx,
            coordinator,
            speculation,
            vision_state,
            vision_inputs,
            vision_prefill,
            vision_storage,
            vision_owners,
            *tiered.resources(),
        )
        rebuild_components = {
            "embedding": "embedding",
            "norm": "norm",
            "head": "head",
            "loop_gates": "loop_gates",
            "mtp": "mtp",
            "draft": "draft",
            "vision": "vision",
        }
        host_embed_close = (
            weights.host_embedding_owner
            if (
                weights.host_embedding_owner is not None
                and hasattr(weights.host_embedding_owner, "close")
            )
            else None
        )
        return PreparedRank(
            rebuild_weights=declare_weights(weights, components=rebuild_components),
            device=config.devices[rank],
            graphs=graphs,
            buffers=buffers,
            signatures=signatures,
            max_active=config.max_active,
            grammar_delivery=grammar_delivery,
            resources=resources,
            session=session,
            **tiered_export,
            forwards={name: compiled.get(name, forward) for name, forward in forwards.items()},
            export_zero_ranges=(
                *(() if scoring is None else scoring.zero_ranges()),
                *completion.zero_ranges(),
                *tiered.zero_ranges(),
            ),
            close_resources=_dedupe_close_resources(
                scoring,
                *tiered.close_resources(),
                host_embed_close,
                virtual_pages,
                prefill_collective,
                vocabulary_collective,
                shortlist_collective,
                result_collective,
                sampling_collective,
                logprob_collective,
                embed_ag_collective,
                *(dcp_ctx.close_resources() if dcp_ctx is not None else ()),
                collective,
            ),
            server_config=server_config,
            memory_report=memory_report,
        )
    except BaseException:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        for resource in _dedupe_close_resources(
            scoring,
            *tiered.close_resources(),
            (
                weights.host_embedding_owner
                if (
                    weights.host_embedding_owner is not None
                    and hasattr(weights.host_embedding_owner, "close")
                )
                else None
            ),
            virtual_pages,
            prefill_collective,
            vocabulary_collective,
            shortlist_collective,
            result_collective,
            sampling_collective,
            logprob_collective,
            embed_ag_collective,
            *(dcp_ctx.close_resources() if dcp_ctx is not None else ()),
            collective,
        ):
            try:
                resource.close()
            except Exception:
                pass
        raise


__all__ = [
    "PreparationConfig",
    "PreparedRank",
    "prepare_rank",
]
