# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a GLM tensor-parallel rank before native serving takes ownership."""

import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.sampling_grammar import SAMPLING_GRAMMAR_INPUTS
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prefill_capacity import (
    aligned_prefill_capacities,
    row_shard_prefill_alignment,
)
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
    prefill_variants, terminal_prefill_capacities,
)

from ignition.components.capacity import (
    speculative_token_capacity, batch_capacities,
    request_capacity, serving_modes,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.capture import capture_forwards, reset_captured_graphs
from .contract import mla_history_regions, prepare as prepare_contract
from .frontend import chat_template_asset, processor_config_path
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.deferred import deferred_mode
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime, create_all_reduce_runtime, create_dma_all_reduce_runtime,
    create_result_broadcast_runtime, create_varlen_gather_runtime,
)
from hyperflare_recipes.components.head_exchange import create_head_exchange
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from hyperflare_recipes.components.image_specs import GLM53_IMAGE_SPEC
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from hyperflare_recipes.components.trellismx_release import require_trellismx_mtp_support
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.scratch import ScratchArena
from ignition.progress import phase
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort

from .recipe import Glm53Parameters, RECIPE
from hyperflare_recipes.parameters import ContextParallelParameters
from .batch import BatchInputs, PreparedBatch
from .generation import PreparedGeneration
from .maintenance import PreparedMaintenance
from .pool import ContinuationPool, continuation_layout
from hyperflare_recipes.components.paged_resume import PreparedResume
from .stack import (
    DMA_PREFILL_TOKENS,
    DecoderScratch,
    PIPELINED_PREFILL_TOKENS,
    PreparedDecoder,
    QUARTER_MLP_PREFILL_TOKENS,
    ROW_SHARD_ATTENTION_MIN_TOKENS_PCIE,
    RowShardExchangeScratch,
)
from .state import DecoderMetadata
from .weights import ModelWeights
from .vision import PreparedVision, VisionMetadata, VisionScratch
from .vision_state import FEATURES, PATCH_CAPACITIES, PreparedVisionGeneration, VisionInputs
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.bootstrap import BasePreparationConfig


_COMPILED_KINDS = (
    "prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision",
    "init", "restore", "snapshot",
)
# Allocator granularity and fragmentation slack beyond the headroom kept after the final KV allocation.
_KV_ALLOCATION_MARGIN = 64 << 20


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
    Skipping the trial capture during export keeps core_storage.graph_pool empty until the
    real capture_forwards() pass and avoids pinning several GiB across Compile model forwards.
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


def _release_trial_graphs(trials, *, device):
    if trials:
        reset_captured_graphs(trials, drain_device=device)
        trials.clear()
    torch.cuda.empty_cache()


def _pcie_reduce_tokens(config: "PreparationConfig", *, sample_rows: int, draft_rows: int) -> int:
    """Largest token count reduced through the PCIe all-reduce runtime.

    Prefill chunks at or above ``DMA_PREFILL_TOKENS`` use the copy-engine DMA
    ring instead, so sizing the PCIe runtime to the small-prefill and decode
    envelope avoids reserving unused multi-hundred-MiB IPC staging buffers.
    """
    small_prefill = max(
        (
            capacity
            for _, mode, sizes in prefill_modes(config.prefill_capacities, (), config.prompt_logprobs)
            if mode == "prefill"
            for capacity in sizes
            if capacity < DMA_PREFILL_TOKENS
        ),
        default=0,
    )
    return max(small_prefill, config.request_capacity, sample_rows, draft_rows)


def races_context_transport(config, world_size, device):
    """Whether single-host preparation races peer pull against the ring for prefill context.

    The race captures compiled forwards and requires an autotune effort above off.
    It is qualified on four ranks of SM120 GPUs; every other cell keeps peer pull.
    """
    return (config.compile_decoder and config.autotune_effort != "off"
            and world_size == 4 and torch.cuda.get_device_capability(device) == (12, 0))


def _pcie_prefill_dma_tokens(config, world_size: int) -> int:
    """Size single-host PCIe DmaAllReduce buffer for prefill capacities."""
    if config.row_shard_attention and config.stream_overlap and not config.prompt_logprobs:
        q_min = max(QUARTER_MLP_PREFILL_TOKENS, ROW_SHARD_ATTENTION_MIN_TOKENS_PCIE)
        q_align = 4 * 128 * world_size
        p_align = 2 * 128 * world_size
        max_dma = max(
            (c // 4 if (c >= q_min and c % q_align == 0)
             else (c // 2 if (c >= PIPELINED_PREFILL_TOKENS and c % p_align == 0) else c)
             for c in config.prefill_capacities),
            default=4096,
        )
        # Cap at 8192 tokens (64 MiB) when all large chunks use quarter-MLP mode:
        # frees ~288 MiB/GPU of PeerStorage on 32K chunks and splits 128 MiB BF16 MLA o_proj
        # into two 64 MiB halves for zero-stall overlap behind the next layer's qkv_a_proj.
        return max(max_dma, 8192)
    return max(config.prefill_chunk_size, 4096) if config.row_shard_attention else config.prefill_chunk_size


def _row_shard_exchange_single_segment(config, world_size: int, *, spans_hosts: bool) -> bool:
    """True when any eligible prefill capacity runs serial (non-pipelined) row-sharded attention."""
    if spans_hosts or not config.stream_overlap or config.prompt_logprobs:
        return True
    return any(
        c >= ROW_SHARD_ATTENTION_MIN_TOKENS_PCIE
        and c % (128 * world_size) == 0
        and c % (2 * 128 * world_size) != 0
        for c in config.prefill_capacities
    )


def _default_parameters() -> Glm53Parameters:
    return replace(
        RECIPE.parameters,
        max_concurrency=4,
        speculation=None,
        context_parallel=ContextParallelParameters(enabled=False),
    )


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Glm53Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1)
    # Each rank's host when ranks run on separate hosts; devices are then host-local ordinals.
    hosts: tuple[str, ...] | None = None
    pages: int | None = None
    # Without fixed pages, KV pages fill the memory measured free after graph capture, at least this many.
    minimum_pages: int | None = None
    # The annotated chat template, resolved once before the ranks start so that a failed download surfaces
    # from the process that reports preparation errors; None makes a rank resolve it from the snapshot.
    chat_template: dict | None = None
    draft_snapshot: Path | None = None
    # SM103 uses checkpoint-scaled A4; SM120/121 retain A16 with A4 prefill launches.
    expert_activation: str = "auto"
    # Expand routed experts' CSF block scales once at load instead of before every expert launch.
    expand_expert_scales: bool = False
    # Target carrier weights retain BF16 precision; online MXFP8 conversion stays disabled.
    online_mxfp8: bool = False

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str:
        if self.parameters.speculation is None or self.parameters.speculation.method is None:
            return "mtp"
        return self.parameters.speculation.method

    @property
    def context_parallel(self) -> bool:
        return self.parameters.context_parallel.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def row_shard_prefill(self) -> bool:
        return self.parameters.row_shard_prefill

    @property
    def row_shard_attention(self) -> bool:
        return self.parameters.row_shard_attention

    @property
    def tiered_moe_offload(self):
        return self.parameters.tiered_moe_offload

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def draft_projection_quantization(self) -> str | None:
        return self.parameters.draft_projection_quantization

    @property
    def vocabulary_parallel_sampling(self) -> bool:
        return self.parameters.vocabulary_parallel_sampling

    @property
    def steering_sidecar(self) -> str | None:
        return self.parameters.steering_sidecar

    def __post_init__(self):
        if not isinstance(self.parameters, Glm53Parameters):
            raise TypeError("GLM-5.3 PreparationConfig requires Glm53Parameters")
        if self.mtp_only and (not self.mtp
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.speculative_method not in ("mtp", "dflash2"):
            raise ValueError("speculative method must be mtp or dflash2")
        if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError("draft head quantization must be nvfp4 or mxfp8")
        if self.draft_head_quantization == "mxfp8" and (not self.mtp or self.speculative_method != "dflash2"):
            raise ValueError("MXFP8 draft head quantization requires DFlash2 speculation")
        if self.draft_projection_quantization not in (None, "nvfp4"):
            raise ValueError("GLM draft projection quantization must be None or 'nvfp4'")
        if self.draft_projection_quantization is not None and self.speculative_method != "mtp":
            raise ValueError("GLM draft projection quantization requires MTP speculation")
        if (self.draft_head_quantization is not None or self.draft_projection_quantization is not None) and (
                not self.mtp or self.parameters.speculation.draft_tokens < 1):
            raise ValueError("draft precision overrides require positive learned draft depth")
        if self.mtp and self.speculative_method == "dflash2" and self.draft_snapshot is None:
            raise ValueError("DFlash2 preparation requires its draft checkpoint")
        if self.speculative_widths and max(self.speculative_widths) > 8:
            raise ValueError("GLM verification storage supports at most seven draft tokens")
        if self.expert_activation not in ("auto", "a4", "a16"):
            raise ValueError("GLM expert activation must be auto, a4, or a16")
        if type(self.vocabulary_parallel_sampling) is not bool:
            raise TypeError("vocabulary_parallel_sampling must be a boolean")
        if self.vocabulary_parallel_sampling:
            if not self.mtp or self.parameters.speculation.draft_tokens < 1:
                raise ValueError("vocabulary-parallel sampling requires positive learned draft depth")
            if self.speculative_method != "mtp":
                raise ValueError("GLM vocabulary-parallel sampling requires MTP speculation")
            if len(self.devices) not in (2, 4):
                raise ValueError("GLM vocabulary-parallel sampling requires TP2 or TP4")
            if self.hosts is not None and len(set(self.hosts)) > 1:
                raise ValueError("GLM vocabulary-parallel sampling requires a single host")
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if type(self.mtp) is not bool:
            raise TypeError("mtp must be a boolean")
        if type(self.row_shard_prefill) is not bool or type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_prefill and row_shard_attention must be booleans")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise ValueError("row_shard_attention requires row_shard_prefill")
        if type(self.online_mxfp8) is not bool:
            raise TypeError("online_mxfp8 must be a boolean")
        self.speculative_shapes
        if self.speculative_fixed_width is not None and (
                type(self.speculative_fixed_width) is not int
                or self.speculative_fixed_width not in self.speculative_widths):
            raise ValueError("fixed speculative width must belong to the configured widths")
        if type(self.compile_decoder) is not bool or type(self.stream_overlap) is not bool:
            raise TypeError("compile_decoder and stream_overlap must be booleans")
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if (not isinstance(self.devices, tuple) or len(self.devices) not in (1, 2, 4)
                or len(set(placements)) != len(self.devices)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or any(type(d) is not int or d < 0 for d in self.devices)):
            raise ValueError("GLM requires one, two or four distinct CUDA devices")
        for name in ("context", "prefill_chunk_size", "max_active", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if not self.page_tokens <= self.context <= 1048576 or self.context % self.page_tokens:
            raise ValueError(f"GLM context must be {self.page_tokens}-aligned in [{self.page_tokens},1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        request_capacity(self.max_active)
        if type(self.language_model_only) is not bool:
            raise TypeError("language_model_only must be a boolean")
        if not self.language_model_only:
            from ignition.components.capacity import image_capacity

            image_capacity(self.max_active, self.image_concurrency)
        if self.pages is not None and (type(self.pages) is not int or not 0 < self.pages <= 2147483647):
            raise ValueError("page capacity must be a positive signed 32-bit integer")
        if self.minimum_pages is not None and (type(self.minimum_pages) is not int or self.minimum_pages <= 0
                                               or self.pages is not None and self.minimum_pages > self.pages):
            raise ValueError("minimum page capacity must be positive and at most the fixed page capacity")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")

    @property
    def speculative_shapes(self):
        from ignition.components.capacity import speculative_shapes

        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def token_capacity(self):
        return max(self.prefill_chunk_size, self.request_capacity,
                   max((b * w for b, w in self.speculative_shapes), default=0) if self.mtp else 0)

    @property
    def prefill_capacities(self):
        alignment = row_shard_prefill_alignment(
            row_shard_prefill=self.row_shard_prefill,
            world_size=len(self.devices),
            stream_overlap=self.stream_overlap and self.hosts is None,
            supported_world_sizes=self.parameters.row_shard_prefill_world_sizes,
        )
        return aligned_prefill_capacities(self.prefill_chunk_size, alignment=alignment)

    @property
    def batch_capacities(self):
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def page_capacity(self):
        """Fixed KV pages, or the context of every active request when memory does not size them."""
        if self.pages is not None:
            return self.pages
        has_mtp = self.mtp and self.speculative_method == "mtp"
        return self.minimum_pages or (self.context // self.page_tokens + int(has_mtp)) * self.max_active

    @property
    def page_tokens(self):
        """Global positions per KV page: 256 local records on each rank that shares the context."""
        return 256 * (len(self.devices) if self.context_parallel else 1)

    @property
    def preparation_pages(self):
        """Pages held while tuning and measuring graphs; the final pools replace them before capture."""
        return min(self.page_capacity, 2 * self.request_capacity)

    @property
    def completion_token_capacity(self):
        return max((width for _, width in self.speculative_shapes), default=1) if self.mtp else 1


def _tensor_bytes(*owners):
    """Bytes of the distinct CUDA storages that owners and their nested fields reference."""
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


def _memory_breakdown(device, *, weights, continuation, kv, operator_scratch, decoder_scratch, collective, headroom,
                      compiled_reservation):
    """Where one rank's memory goes once serving graphs are captured."""
    import resource

    from ignition.preparation.host_memory import device_memory_info

    allocated, reserved = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    region = getattr(collective, "_region", None)
    named = weights + continuation + kv + operator_scratch + decoder_scratch
    return {"weights": weights, "continuation": continuation, "kv": kv, "operator_scratch": operator_scratch,
            "decoder_scratch": decoder_scratch, "other_allocated": allocated - named,
            "cached_unallocated": reserved - allocated,
            "collective_pinned_host": 0 if region is None else region.numel() * region.element_size(),
            "compiled_forward_reservation": compiled_reservation, "headroom": headroom,
            "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10,
            "available": device_memory_info(device)[0], "cuda_free": torch.cuda.mem_get_info(device)[0]}


def _convert_dflash_draft_head(head, draft_head_quantization: str | None):
    """Quantize the target vocabulary shard into a DFlash2 proposal head when configured."""
    if draft_head_quantization is None:
        return None
    from hyperflare_recipes.components.vocabulary import (
        mxfp8_draft_head,
        nvfp4_draft_head,
        nvfp4_draft_projection,
    )

    if draft_head_quantization == "mxfp8":
        if not isinstance(head, torch.Tensor) or head.dtype != torch.bfloat16:
            raise ValueError("MXFP8 draft head conversion requires BF16 target vocabulary weights")
        return mxfp8_draft_head(head)
    if draft_head_quantization == "nvfp4":
        if isinstance(head, torch.Tensor) and head.dtype == torch.bfloat16:
            return nvfp4_draft_head(head)
        return nvfp4_draft_projection(head)
    raise ValueError(f"unsupported draft head quantization {draft_head_quantization!r}")


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot: Path, config: PreparationConfig, *, rank, group, progress=None, core_storage=None) -> PreparedModel:
    """Load, tune and capture vision and text variants on one supervised TP rank.

    The caller must terminate the complete rank group if any preparation fails.
    Successful cleanup requires every rank to close its IPC runtime together,
    after native replay drains. No eager execution path is exported. Core
    storage backs device memory, collective mappings and graphs with addresses
    that native restore reproduces.
    """
    def report(message):
        if progress is not None:
            progress(message)

    def memory(stage):
        free = torch.cuda.mem_get_info(device)[0]
        statm_path = Path("/proc/self/statm")
        if statm_path.is_file() and hasattr(os, "sysconf"):
            rss = int(statm_path.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        else:
            rss = 0
        report(f"{stage}: free={free >> 20} MiB, allocated={torch.cuda.memory_allocated(device) >> 20} MiB, "
               f"reserved={torch.cuda.memory_reserved(device) >> 20} MiB, rss={rss >> 20} MiB")

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("a GLM rank group exists exactly when more than one rank prepares")
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        # A TrellisMX release is a routed-expert overlay: the checkpoint argument is the
        # release root, whose carrier holds every tensor the sidecars do not replace.
        from .trellismx import is_trellismx_overlay

        release = is_trellismx_overlay(snapshot)
        assets_root = snapshot if release is None else release.carrier_root
        manifest = inspect_indexed_checkpoint(assets_root)
    # Only a rank that exports a server section needs the template: rank zero, or every rank when all
    # ranks share one host. Ranks on other hosts export weight-only bundles.
    template = None
    if rank == 0 or config.hosts is None:
        template = config.chat_template or chat_template_asset(assets_root)
    from hyperflare_recipes.components.model import validate_max_position_embeddings

    validate_max_position_embeddings(manifest.metadata_path, config.context, recipe="GLM")
    from .trellismx import agree_on_release

    # Every rank must have detected the same release bytes before any of them loads.
    agree_on_release(release, group)
    has_mtp = config.mtp and config.speculative_method == "mtp"
    has_dflash = config.mtp and config.speculative_method == "dflash2"
    p8_config = None
    if release is not None:
        if has_mtp:
            from .trellismx import MTP_LAYER

            require_trellismx_mtp_support(
                release.mtp_layer is not None,
                f"TrellisMX release {release.root}",
                mtp_layer=MTP_LAYER,
            )
        from .trellismx import p8_settings

        # Resolving b12x's in-tree P8 backend here fails before loading when this b12x lacks it.
        p8_config = p8_settings(per_expert=release.per_expert)
        provenance = (
            f"TrellisMX release {release.manifest_sha256[:12]}"
            f" · carrier {release.carrier_repository}@{release.carrier_revision[:12]}"
            f" · {len(release.routed_layers)} routed layers"
        )
        if release.per_expert:
            rates = ",".join(release.rate_set)
            bits = f"{release.achieved_bits:.3f} bpw" if release.achieved_bits is not None else "per-expert"
            provenance += f" · {bits} ({rates})"
        report(f"{provenance} · P8 settings {p8_config}")
    from hyperflare_recipes.components.sm103 import is_sm103

    expert_activation = config.expert_activation
    if expert_activation == "auto":
        expert_activation = "a4" if is_sm103(device) else "a16"
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

    tiered = TieredMoeAttachment.configure(
        config.tiered_moe_offload,
        model_tag="glm53",
        num_layers=42, num_experts=288, hidden_size=4096,
        intermediate_size=2048 // shard.world_size, top_k=8,
        kernel_cache=config.kernel_cache,
        manifest=manifest,
        group=group,
        s_active_decode=64, s_active_prefill=64,
        is_sigmoid_router=True, k_dma=1, k_nvme=4,
        rank=shard.rank, world_size=shard.world_size,
    )
    with transient_storage_context(core_storage):
        weights = ModelWeights.load(manifest, device, shard=shard, progress=progress, mtp=has_mtp,
                                    expert_activation=expert_activation,
                                    expand_expert_scales=config.expand_expert_scales,
                                    draft_head_quantization=config.draft_head_quantization if has_mtp else None,
                                    draft_projection_quantization=config.draft_projection_quantization if has_mtp else None,
                                    language_model_only=config.language_model_only,
                                    tiered_packer=tiered.packer,
                                    steering_sidecar=config.steering_sidecar,
                                    release=release,
                                    online_mxfp8=config.online_mxfp8)
    tiered.bind_weights(weights, device=device, core_storage=core_storage)
    draft_config = draft_weights = draft_head = draft_embedding = None
    if has_dflash:
        from hyperflare_recipes.components.dflash2_weights import DraftWeights
        from .dflash import draft_embedding as rank_draft_embedding
        from .draft_config import load as load_draft_config

        draft_config = load_draft_config(config.draft_snapshot)
        with transient_storage_context(core_storage):
            draft_weights = DraftWeights.load(config.draft_snapshot, draft_config, device, shard,
                                              progress=progress if shard.rank == 0 else None,
                                              online_mxfp8=config.online_mxfp8)
        draft_embedding = rank_draft_embedding(weights.tree.model.language_model.embed_tokens.weight, shard)
        if config.draft_head_quantization is not None:
            with transient_storage_context(core_storage):
                draft_head = _convert_dflash_draft_head(weights.head, config.draft_head_quantization)
    torch.cuda.empty_cache()
    if torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
    memory("after weights")
    with phase(progress, "Allocate model state and collectives") as stage:
        layer_types = weights.tree.config.text_config.layer_types
        layout = continuation_layout(layer_types, shard.world_size, mtp=has_mtp, draft_config=draft_config)
        # Native loading sizes a core's continuation rows and KV pages from the serving host's
        # memory, within their virtual extents. A core backs only what its tuning and capture use.
        snapshots = 1 if core_storage is not None else layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("GLM snapshot budget must hold at least one continuation row")
        pages, blocks = config.preparation_pages, config.context // config.page_tokens
        slots = config.request_capacity
        # Speculative verification records its tokens and commits into the live row: one row per request.
        state_rows = snapshots + slots
        page_bytes = (layer_types.count("indexed_attention") + int(has_mtp)) * (4 * 64 * 528 + 64 * 132)
        max_cache_pages = minimum_across_ranks(torch.cuda.mem_get_info(device)[1] // page_bytes, group)
        context_ranks = shard.world_size if config.context_parallel and group is not None else 1
        # Compiled forwards bind the page pools' shapes. Give in-process pools a core's
        # full virtual extent, backed by measured pages only after compilation. Context
        # ranks share their latent caches through CUDA IPC allocations instead.
        virtual_pages = None
        if core_storage is None and context_ranks == 1:
            from ignition.preparation.virtual_storage import VirtualStorage

            virtual_pages = VirtualStorage(device)
        pool = ContinuationPool.allocate(layer_types, shard.world_size,
            state_rows + 1, pages, device, mtp=has_mtp, draft_config=draft_config, storage=core_storage,
            maximum_pages=max_cache_pages, context_ranks=context_ranks, virtual=virtual_pages)
        requests = DeviceRequestState.allocate(device, vocab_size=154880, capacity=slots)
        has_steering = weights.steering is not None
        inputs = BatchInputs.allocate(
            config.prefill_chunk_size, blocks, device, capacity=slots, steering=has_steering
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=154880, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)
        # One rank holds whole sums and vocabularies: it prepares no collectives.
        coordinator = CollectivePreparation(group) if group is not None else None
        use_vp_sampling = config.vocabulary_parallel_sampling
        if use_vp_sampling:
            if (not config.mtp or shard.world_size not in (2, 4)
                    or coordinator is None or coordinator.spans_hosts
                    or torch.cuda.get_device_capability(device) != (12, 0)):
                raise ValueError(
                    "GLM vocabulary-parallel sampling requires single-host SM120 TP2/TP4 with positive learned draft depth"
                )
        sampling_collective = logprob_collective = None
        ipc = None if core_storage is None else core_storage.peer_storage
        collective = prefill_collective = vocabulary_collective = None
        hidden_gather_collective = result_collective = shortlist_gather_collective = None
        sample_rows = max(b * w for b, w in config.speculative_shapes) if config.mtp else config.request_capacity
        draft_rows = config.request_capacity * draft_config.block_size if has_dflash else 0
        shortlist_top_k = draft_config.text["dflash_config"]["selector_top_k"] if has_dflash else None
        decode_tokens = max(config.request_capacity, sample_rows, draft_rows)
        hidden_rows = (max(sample_rows, draft_rows, min(config.token_capacity, draft_config.attention.window))
                       if has_dflash else 0)
        result_layouts = ()
        if group is not None:
            result_layouts = (dict(sampled=((slots,), torch.int64), valid=((slots,), torch.bool),
                                   maximum=((slots,), torch.float32), mass=((slots, 1), torch.float32)),)
            if config.mtp:
                from hyperflare_recipes.components.draft_sampling import (
                    PreparedDraftBlockBroadcast, PreparedDraftDistribution,
                )
                from hyperflare_recipes.components.speculation import SpeculativeAcceptance

                max_width = max(config.speculative_widths)
                result_layouts += (SpeculativeAcceptance.broadcast_layout(slots, max_width),)
                if max_width > 1:
                    result_layouts += (
                        PreparedDraftDistribution.broadcast_layout(slots),
                        PreparedDraftBlockBroadcast.broadcast_layout(slots, max_width - 1),
                    )
        if coordinator is not None and coordinator.spans_hosts:
            from hyperflare_recipes.components.collectives import packed_broadcast_layout

            # Ranks on separate Sparks reduce and gather through one RoCEnante runtime, which also
            # carries decode context parallelism's exchanges.
            # Decode rows reduce one-shot; prefill chunks through the pipelined two-shot path.
            result_bytes = max((packed_broadcast_layout(layout.values())[1] for layout in result_layouts), default=0)
            gather_bytes = max(
                sample_rows * (154880 // shard.world_size) * 2,
                hidden_rows * (4096 // shard.world_size) * 2,
                (result_bytes + 15) // 16 * 16,
            )
            if config.context_parallel:
                from hyperflare_recipes.components.head_exchange import pack_width

                from .dcp import SLICE_ROWS

                # Per-rank contributions: query heads and the merge's head shards for one exchange
                # slice, and index candidates for one slice of rows.
                exchange = min(SLICE_ROWS, decode_tokens)
                gather_bytes = max(gather_bytes, exchange * (64 // shard.world_size) * 512 * 2,
                                   exchange * pack_width(shard.world_size, 64, 512) * 2,
                                   min(config.token_capacity, SLICE_ROWS) * 2048 * 2)
            varlen_bytes = 0
            if config.context_parallel:
                from .dcp import WINDOW_RECORDS

                # Prefill gathers each rank's latent records one window at a time.
                varlen_bytes = min(WINDOW_RECORDS, blocks * 256) * 528
            roce_pipe_tokens = max(config.token_capacity, 8192) if config.row_shard_attention else config.token_capacity
            collective = prefill_collective = vocabulary_collective = result_collective = create_roce_runtime(
                group, device, max_tokens=decode_tokens, pipe_tokens=roce_pipe_tokens, hidden_size=4096,
                gather_bytes=gather_bytes, ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage, varlen_bytes=varlen_bytes)
            if has_dflash:
                hidden_gather_collective = shortlist_gather_collective = collective
        elif group is not None:
            reduce_tokens = _pcie_reduce_tokens(config, sample_rows=sample_rows, draft_rows=draft_rows)
            collective = create_all_reduce_runtime(group, device, max_tokens=reduce_tokens,
                                                   hidden_size=4096, ipc=ipc)
            if config.prefill_chunk_size >= DMA_PREFILL_TOKENS or config.row_shard_attention:
                dma_tokens = _pcie_prefill_dma_tokens(config, shard.world_size)
                prefill_collective = create_dma_all_reduce_runtime(group, device, max_tokens=dma_tokens,
                                                                   hidden_size=4096, ipc=ipc)
            vocab_gather_rows = config.request_capacity if use_vp_sampling else sample_rows
            vocabulary_collective = create_all_gather_runtime(group, device,
                max_rows=vocab_gather_rows, columns=154880, ipc=ipc)
            result_collective = create_result_broadcast_runtime(group, device, layouts=result_layouts, ipc=ipc)
            if has_dflash:
                hidden_gather_collective = create_all_gather_runtime(group, device,
                    max_rows=hidden_rows, columns=4096, ipc=ipc)
                shortlist_cols = ((shortlist_top_k * 4 + 63) // 64) * 64
                shortlist_gather_collective = create_all_gather_runtime(group, device,
                    max_rows=draft_rows, columns=shortlist_cols * shard.world_size, ipc=ipc)
        tuning_payload = {"config": json.loads((assets_root / "config.json").read_text()),
            "headers": [s.header_sha256 for s in manifest.shards], "world_size": shard.world_size,
            "contract": "glm5next.graph-inputs.v3", "vision": not config.language_model_only}
        if release is not None:
            # The routed experts' bytes live in the release's sidecars, not in the carrier's shards.
            tuning_payload["trellismx_manifest_sha256"] = release.manifest_sha256
        if config.online_mxfp8:
            tuning_payload["online_mxfp8"] = True
        if has_dflash:
            tuning_payload["speculative_method"] = config.speculative_method
            if draft_config is not None:
                tuning_payload["draft_config"] = draft_config.text
        forward_namespace = dict(tiered.identity_fields())
        if config.draft_head_quantization is not None:
            forward_namespace["draft_head_quantization"] = config.draft_head_quantization
        if config.draft_projection_quantization is not None:
            forward_namespace["draft_projection_quantization"] = config.draft_projection_quantization
        if use_vp_sampling:
            forward_namespace["vocabulary_parallel_sampling"] = True
        if weights.steering is not None:
            forward_namespace["steering_sidecar_sha256"] = weights.steering.sha256.hex()
        tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
        identity = hashlib.sha256(json.dumps({**tuning_payload, **forward_namespace}, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=tuning_identity, forward_namespace=forward_namespace,
            workload_schema="glm-text-stack-tp-v1",
            numerical_policy="default", coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        register_benchmark_state(session, pool.decoder.layers[0].recurrent,
            storage=pool.backing, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        forwards, signatures, decoders, scratch, metadata = {}, {}, {}, {}, {}
        buffers = dict(inputs.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity, sampling_grammar_mask=requests.grammar_mask, sampling_grammar_enabled=requests.grammar_enabled, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        tiered.register_buffers(buffers)
        vision_state = vision_inputs = vision_prefill = vision_storage = None
        vision_owners = []
        if weights.vision is not None:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(inputs, vision_prefill, requests, image_token=154854,
                features=FEATURES, hidden=4096, image_slots=config.image_concurrency)
            vision_storage = VisionScratch.allocate(max(PATCH_CAPACITIES), device)
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        forward_inputs = (*inputs.buffers(), *SAMPLING_GRAMMAR_INPUTS)
        context = None
        tune_context = False
        if config.context_parallel and group is not None:
            from .dcp import CANDIDATE_SLICE_ROWS, SLICE_ROWS, ContextParallel, ContextShards

            owned = ContextShards.on(rank, shard.world_size, device)
            if coordinator.spans_hosts:
                # The ranks' one RoCEnante runtime carries every context-parallel exchange.
                context = ContextParallel(owned, heads=collective, candidates=collective, coordinator=coordinator,
                                          records=collective, remote=True)
            else:
                tune_context = races_context_transport(config, shard.world_size, device)
                # Only decode exchanges heads; prefill gathers context blocks instead.
                exchange_rows = min(SLICE_ROWS, max(config.request_capacity,
                    max((b * w for b, w in config.speculative_shapes), default=1) if config.mtp else 1))
                context = ContextParallel(owned,
                    heads=create_head_exchange(group, device, max_rows=exchange_rows, heads=64, head_dim=512,
                                               ipc=ipc),
                    candidates=create_all_gather_runtime(group, device,
                        max_rows=min(config.token_capacity, CANDIDATE_SLICE_ROWS),
                        columns=2048 * shard.world_size, ipc=ipc),
                    coordinator=coordinator,
                    records=create_varlen_gather_runtime(group, device, ipc=ipc) if (tune_context or config.row_shard_attention) else None)
                if tune_context:
                    from .selection_tuning import ContextGatherTuning

                    context = replace(context, selection_tuning=ContextGatherTuning(
                        context, cache_root=config.kernel_cache))
        shards = None if context is None else context.shards
        remote = context is not None and context.remote
        examples = {}
        prefill_storage = DecoderScratch.allocate(config.prefill_chunk_size, blocks, "prefill", device,
            shard=shard, sample_rows=1, context_ranks=context_ranks, remote=remote,
            gather_context=tune_context or config.row_shard_attention, examples=examples)
        decode_rows = max(config.request_capacity,
                          max((b * w for b, w in config.speculative_shapes), default=1) if config.mtp else 1)
        logit_rows = (0 if config.mtp_only else config.request_capacity) if use_vp_sampling else None
        decoder_storage = DecoderScratch.allocate(decode_rows, blocks, "decode", device,
            shard=shard, sample_rows=sample_rows, context_ranks=context_ranks, remote=remote,
            logit_rows=logit_rows, examples=examples)

        speculation = None
        if has_mtp:
            from .speculative import SpeculativePreparation

            if use_vp_sampling:
                sampling_collective = create_all_gather_runtime(group, device,
                    max_rows=sample_rows, columns=64 * shard.world_size, ipc=ipc)
                logprob_collective = create_all_gather_runtime(group, device,
                    max_rows=sample_rows, columns=512 * shard.world_size, ipc=ipc)
            speculation = SpeculativePreparation(weights, pool, requests, inputs, decoder_storage, prefill_storage,
                session=session, workspace=arena, completion=completion, frame=frame,
                sampling_runtime=sampling_collective, logprob_runtime=logprob_collective,
                sequence=sequence, runtime=collective, vocabulary_runtime=vocabulary_collective, coordinator=coordinator,
                max_cache_pages=max_cache_pages, prefill_tokens=config.prefill_chunk_size,
                decode_tokens=decode_rows, context=context, prefill_runtime=prefill_collective)
            buffers["draft_page_tables"] = speculation.draft_tables
            forward_inputs += ("draft_page_tables",)
        elif has_dflash:
            from .dflash import SpeculativePreparation

            speculation = SpeculativePreparation(
                weights=weights, draft_weights=draft_weights, draft_config=draft_config,
                draft_embedding=draft_embedding, pool=pool, requests=requests, inputs=inputs,
                scratch=decoder_storage, workspace=arena, session=session,
                completion=completion, frame=frame, sequence=sequence,
                page_tokens=config.page_tokens, max_cache_pages=max_cache_pages,
                draft_head=draft_head, runtime=collective, vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator, verification_width=max(config.speculative_widths),
                gather_runtime=hidden_gather_collective, result_runtime=result_collective,
                shortlist_runtime=shortlist_gather_collective, context=context,
                shortlist_top_k=shortlist_top_k, examples=examples,
            )

    scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group,
        ipc=ipc, runtime=collective, coordinator=coordinator)
    graph_modes = serving_modes(config.mtp, config.mtp_only)
    terminal_capacities = set(
        terminal_prefill_capacities(
            config.prefill_capacities, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL")
        )
    )
    graph_count = (len(graph_modes) * (prefill_graph_count(config.prefill_capacities, scoring, terminal=terminal_capacities)
                           + 4 * len(config.batch_capacities))
                   + (len(config.batch_capacities) if False in graph_modes else 0)
                       + (len(config.speculative_shapes) if config.mtp else 0))
    graph_count += len(PATCH_CAPACITIES) if vision_state is not None else 0
    memory(f"after model state (continuation {pool.backing.nbytes >> 20} MiB, {state_rows} rows)")
    with phase(progress, "Construct graph catalog", total=graph_count) as stage:
        def add(name, function, kind, rows, tokens, fields, *, enabled=None):
            if kind == "scored_prefill":
                function = PreparedScoredPrefill(function, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = function
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled)
            stage.update(advance=1)

        if vision_state is not None:
            from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel

            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                storage = vision_storage.rows(capacity)
                vision_metadata = VisionMetadata.allocate(capacity, 1, device)
                with torch.device("meta"):
                    module = Glm5NextVisionModel(weights.tree.config.vision_config)
                module.eval().requires_grad_(False)
                encoder = PreparedVision(module, storage, vision_metadata, weights.vision,
                    session=session, name=name, projection_workspace=arena, attention_workspace=arena)
                encoder.functional(session=session)
                forward = PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)
                add(name, forward, "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
                vision_owners.extend((vision_metadata, encoder, forward))
        prefill_feedback = (torch.empty((config.prefill_chunk_size, 4096), dtype=torch.bfloat16, device=device)
                            if has_mtp else None)
        row_shard_single_segment = _row_shard_exchange_single_segment(
            config, shard.world_size, spans_hosts=bool(coordinator is not None and coordinator.spans_hosts),
        )
        row_shard_exchange = (RowShardExchangeScratch.allocate(
                                  config.prefill_chunk_size, shard, device,
                                  blocks=blocks, context=context, shared_slab=prefill_storage.mla.slab,
                                  single_segment=row_shard_single_segment)
                              if config.row_shard_attention and shard.world_size > 1 else None)
        shared_kda_templates: dict[object, dict[str, object]] = {}
        shared_mla_templates: dict[object, dict[str, object]] = {}
        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            mode_inputs = tuple(field for field in forward_inputs if enabled or field != "draft_page_tables")
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, scoring):
                for capacity in capacities:
                    rows = 1 if mode == "prefill" else capacity
                    for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = DecoderMetadata.allocate(
                            capacity, rows, blocks, device, steering=has_steering
                        )
                        storage = prefill_storage if mode == "prefill" else decoder_storage
                        scratch[name] = storage.rows(capacity, mode, sample_rows=rows)
                        feedback = (prefill_feedback[:capacity]
                                    if enabled and has_mtp and graph_kind != "scored_prefill" else None)
                        decoders[name] = PreparedDecoder(weights, scratch[name], pool.decoder, metadata[name], mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            runtime=prefill_collective if mode == "prefill" and capacity >= DMA_PREFILL_TOKENS else collective,
                            row_shard_prefill=mode == "prefill" and config.row_shard_prefill,
                            row_shard_attention=mode == "prefill" and config.row_shard_attention,
                            row_shard_exchange=row_shard_exchange if mode == "prefill" else None,
                            kda_templates=shared_kda_templates if mode == "prefill" else None,
                            mla_templates=shared_mla_templates if mode == "prefill" else None,
                            vocabulary_runtime=vocabulary_collective, coordinator=coordinator,
                            session=session, name=name, workspace=arena, feedback=feedback,
                            max_cache_pages=max_cache_pages, context=context, vision=vision_state,
                            boundary_runtime=collective,
                            sharded_feedback=bool(enabled and has_mtp and mode == "prefill"),
                            sample=sample)
                        batch = PreparedBatch(inputs, requests, metadata[name], mode=mode, shard=shard,
                                              pages=pool.memory_capacity[1:], shards=shards,
                            validate_prefill=vision_state.validate_prefill if vision_state is not None and mode == "prefill" else None)
                        dflash_context = (
                            speculation.prepare_prefill_context(decoders[name], metadata[name], name)
                            if enabled and has_dflash and graph_kind != "scored_prefill" else None
                        )
                        forward = PreparedGeneration(decoders[name], batch, completion, frame, sequence,
                            pool=pool, runtime=collective, coordinator=coordinator, session=session,
                            name=f"{name}.generation", result_runtime=result_collective, sample=sample)
                        if dflash_context is not None:
                            forward = speculation.wrap_prefill(forward, dflash_context)
                        elif enabled and has_mtp and graph_kind != "scored_prefill":
                            from .speculative import PreparedPrefill

                            forward = PreparedPrefill(speculation, forward, name)
                        fields = (*mode_inputs, "vision_token_indices", "vision_feature_slot") if mode == "prefill" and vision_state is not None else mode_inputs
                        if mode == "decode":
                            fields = tuple(field for field in fields if field not in ("token_ids", "query_lengths"))
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)
        if speculation is not None:
            if has_mtp:
                from .speculative import PreparedRound
            for batch, width in sorted(config.speculative_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                name = f"speculative{batch}x{width}"
                if has_mtp:
                    operation = PreparedRound(speculation, batch, width, name)
                    operation.prepare()
                else:
                    operation = speculation.round(batch, width, name)
                add(name, operation, "speculative", batch, width, forward_inputs, enabled=True)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                resume = PreparedResume(weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, workspace=arena)
                resume_inputs = (
                    *row_inputs,
                    *(("steering_scales",) if has_steering else ()),
                    *SAMPLING_GRAMMAR_INPUTS,
                )
                add(name, resume, "resume", capacity, 1, resume_inputs, enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    operation = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name,
                        capacity=capacity, admission_buffers=admission,
                        draft_tables=speculation.draft_tables if enabled and has_mtp else None,
                        page_tokens=config.page_tokens,
                        include_draft_context=enabled and has_dflash)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, operation, mode, capacity, 1,
                        (*fields, "page_tables", *(("draft_page_tables",) if enabled and has_mtp else ()), *commands.buffers()),
                        enabled=enabled)
    scratch.clear()
    metadata.clear()
    examples.clear()
    shared_kda_templates.clear()
    shared_mla_templates.clear()
    decoder_storage = prefill_storage = vision_storage = row_shard_exchange = None
    storage = vision_metadata = feedback = prefill_feedback = None
    if speculation is not None:
        speculation.release_examples()
    torch.cuda.empty_cache()
    memory(f"after graph catalog (operator scratch {arena.nbytes >> 20} MiB)")
    transient_tune = transient_storage_context(core_storage)
    with phase(progress, "Prepare and tune kernels") as stage, transient_tune:
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    torch.cuda.empty_cache()
    if context is not None and context.selection_tuning is not None:
        with phase(progress, "Tune prefill context transport"), (
                transient_storage_context(core_storage)):
            tuning["context_compositions"] = context.selection_tuning.tune(session)
        # Trial tensors are freed; return their blocks before in-process KV sizing measures free memory.
        torch.cuda.empty_cache()
        report(f"prefill context transport: {tuning['context_compositions']}")
    from hyperflare_recipes.components.expert_overlap import (
        has_shared_expert_schedule_targets,
        tune_shared_expert_schedules,
    )

    if config.compile_decoder and has_shared_expert_schedule_targets(session):
        with phase(progress, "Tune shared-expert overlap"), (
                transient_storage_context(core_storage)):
            tuning["shared_expert_schedules"] = tune_shared_expert_schedules(
                session, coordinator=coordinator, cache_root=config.kernel_cache,
            )
        torch.cuda.empty_cache()
        report(f"shared-expert overlap schedules: {tuning['shared_expert_schedules']}")
    report(f"selected kernels: {tuning['selection_counts']}")
    report(f"after tuning: free={torch.cuda.mem_get_info(device)[0] >> 20} MiB, "
           f"allocated={torch.cuda.memory_allocated(device) >> 20} MiB, reserved={torch.cuda.memory_reserved(device) >> 20} MiB, "
           f"weights={weights.allocated_bytes >> 20} MiB, continuation={pool.backing.nbytes >> 20} MiB, "
           f"operator scratch={arena.nbytes >> 20} MiB")
    arena.release_preparation()
    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    trials = _capture_trial_graphs(
        forwards, signatures, session=session, device=device, stream=stream,
        graph_pool=graph_pool, collective=collective, coordinator=coordinator,
        progress=progress, core_storage=core_storage,
    )
    torch.cuda.empty_cache()
    from ignition.preparation.host_memory import COMPILED_FORWARD_BYTES, device_memory_info

    # An integrated GPU's allocatable memory includes the reclaimable RAM CUDA's free memory excludes.
    integrated = torch.cuda.get_device_properties(device).is_integrated
    binds_pages = core_storage is None and virtual_pages is None
    if core_storage is not None:
        # Native loading checks the minimum KV capacity against the serving host's memory.
        pages = config.preparation_pages
        memory(f"after preparation release (the core backs {pages} preparation KV pages)")
    else:
        free = device_memory_info(device)[0]
        if integrated and config.compile_decoder:
            # Restored compiled forwards stay in this process's memory, which KV pages share.
            free -= sum(signature.kind in _COMPILED_KINDS for signature in signatures.values()) * COMPILED_FORWARD_BYTES
        if virtual_pages is not None:
            # The preparation pages stay backed and become the first of the grown pools' pages;
            # growing rounds each pool up to the allocation granularity.
            free += virtual_pages.nbytes - len(virtual_pages.dynamic_regions) * virtual_pages.granularity
        available = minimum_across_ranks(free - config.headroom_bytes - _KV_ALLOCATION_MARGIN, group)
        pages = available // page_bytes if config.pages is None else config.pages
        if integrated and binds_pages and config.pages is None and pages > 0:
            # Shared system memory varies between launches; a coarser page count keeps compiled
            # forwards, which bind the page pool's shape, reusable across them.
            step = 1 << max(0, (pages // 8).bit_length() - 1)
            pages = pages // step * step
        memory(f"after graph measurement (KV may use {max(0, available) >> 20} MiB on every rank, {max(0, pages)} pages)")
        if pages < (config.minimum_pages or config.preparation_pages) or pages * page_bytes > available:
            raise MemoryError("prepared graph catalog leaves insufficient memory for requested KV pages and headroom")

    def rebind_pages():
        for forward in forwards.values():
            if isinstance(forward, PreparedScoredPrefill):
                forward = forward.forward
            if hasattr(forward, "rebind_pages"):
                forward.rebind_pages(pages)

    if config.compile_decoder and binds_pages:
        from b12x.preparation import compile_only_launches

        with compile_only_launches():
            pool.replace_pages(pages, metadata_mode=deferred_mode(), ranks=context_ranks)
            for name, forward in forwards.items():
                if isinstance(forward, PreparedScoredPrefill):
                    forward = forward.forward
                if signatures[name].kind in _COMPILED_KINDS and hasattr(forward, "rebind_pages"):
                    forward.rebind_pages(pages)
    shared_pages = []

    def materialize_cache():
        with phase(progress, "Allocate KV cache") as stage:
            if core_storage is not None:
                core_storage.grow("KV_PAGES", pages)
                # Ranks on one host read each other's latent caches through CUDA IPC.
                if context_ranks > 1 and not remote:
                    pool.share_pages(core_storage, group)
            elif virtual_pages is not None:
                virtual_pages.grow("KV_PAGES", pages)
            else:
                from hyperflare_recipes.components.shared_pages import SharedPages

                shared_pages.extend(pool.replace_pages(pages, ranks=context_ranks,
                    share=None if remote else lambda nbytes: SharedPages(group, device, nbytes)))
                rebind_pages()
            pool.memory_capacity[1] = pages
            stage.update(f"{pages * page_bytes / (1 << 30):.2f} GiB per GPU · {pages * config.page_tokens:,} tokens")
            _release_trial_graphs(trials, device=device)
        memory("after KV allocation")

    from hyperflare_recipes.components.pdl_compile import pdl_compile_options

    graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device,
        stream=stream, pool=graph_pool, collective=collective, coordinator=coordinator,
        compile_decoder=config.compile_decoder, progress=progress, cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs, materialize=materialize_cache, warmup_storage=core_storage,
        compile_options=pdl_compile_options(device),
        compile_kinds=_COMPILED_KINDS, retain_forwards=True)
    tiered_export = tiered.export_kwargs(
        stream=stream, graph_pool=graph_pool, core_storage=core_storage,
        serving_graph_names=tuple(graphs.keys()),
    )
    if core_storage is not None and config.stream_overlap and config.retain_graphs:
        # Preserve per-node stream priority attributes (CU_LAUNCH_ATTRIBUTE_PRIORITY)
        # when Helios instantiates exported graphs: CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH (1)
        # | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY (8).
        for graph in graphs.values():
            if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
                graph._flare_instantiation_flags = 9
    kv_bytes = pages * page_bytes
    if integrated:
        import resource

        memory(f"after capture (process peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10} MiB)")
    breakdown = _memory_breakdown(device, weights=weights.allocated_bytes, continuation=pool.backing.nbytes,
        kv=kv_bytes, operator_scratch=arena.nbytes, decoder_scratch=_tensor_bytes(prefill_storage, decoder_storage),
        collective=collective, headroom=config.headroom_bytes,
        compiled_reservation=(sum(signature.kind in _COMPILED_KINDS for signature in signatures.values())
                              * COMPILED_FORWARD_BYTES if integrated and config.compile_decoder and core_storage is None else 0))
    report("memory breakdown (MiB): " + ", ".join(f"{key}={value >> 20}" for key, value in breakdown.items()))
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    memory = {"rank": rank, "world_size": shard.world_size, "device": config.devices[rank],
        "weights_bytes": weights.allocated_bytes, "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows, "pages": pages, "page_bytes": kv_bytes // pages, "kv_bytes": kv_bytes,
        "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": arena.nbytes, "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes, "page_tokens": config.page_tokens,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder, "breakdown": breakdown,
        "state_row_bytes": pool.backing.nbytes // max(1, state_rows + 1)}
    if scoring is not None:
        memory.update(scoring.memory_report())
    if release is not None:
        from .trellismx import p8_attachments

        # The release prepared, the P8 settings its routed experts were compiled and captured with, and
        # the attachment identities and effective options of the runtimes b12x verified.
        memory["trellismx"] = {
            "manifest_sha256": release.manifest_sha256,
            "p8": p8_config,
            "attachments": p8_attachments(weights),
        }
    assets = {"tokenizer": verified_file_asset(assets_root / "tokenizer.json")}
    if template is not None:
        assets["chat_template"] = template
    generation = json.loads((assets_root / "generation_config.json").read_text())
    cache_regions = mla_history_regions(
        buffers,
        (*pool.decoder.layers, *((pool.draft,) if pool.draft is not None else ())),
        page_tokens=config.page_tokens,
        replicated=context is None,
    )
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot.name, "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size, "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": config.page_tokens,
        "frontend": prepare_frontend(assets_root, eos_token_ids=generation["eos_token_id"],
            image_spec=GLM53_IMAGE_SPEC if vision_state is not None else None,
            preprocessor=processor_config_path(assets_root, release=release)),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool, page_tokens=config.page_tokens,
            draft_lag=1 if has_mtp else (0 if has_dflash else None), regions=cache_regions,
            image_slots=config.image_concurrency, steering=has_steering)}
    if config.mtp:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_shapes=config.speculative_shapes, speculative_method=config.speculative_method)
    resources = (scoring, weights, draft_weights, draft_head, draft_config, draft_embedding, pool, requests,
        inputs, admission, commands, arena, forwards, decoders, decoder_storage, prefill_storage, scratch,
        metadata, compiled, stream, graph_pool, session, collective, prefill_collective, vocabulary_collective,
        hidden_gather_collective, result_collective, shortlist_gather_collective, coordinator, speculation,
        context, vision_state, vision_inputs, vision_prefill, vision_storage, vision_owners, *tiered.resources())
    rebuild_source = {'weights': weights, 'draft': draft_weights, 'draft_head': draft_head} if has_dflash else weights
    rebuild_components = {
        'tree.model.language_model.embed_tokens': 'embedding',
        'tree.model.language_model.norm': 'norm',
        'tree.lm_head': 'head',
        'head': 'head',
        'mtp': 'mtp',
        'vision': 'vision',
        **({'steering': 'steering'} if has_steering else {}),
        **({'draft': 'draft', 'draft_head': 'head'} if has_dflash else {}),
    }
    extra_runtimes = tuple(
        runtime for runtime in (
            hidden_gather_collective, result_collective, shortlist_gather_collective,
            prefill_collective, vocabulary_collective, collective,
        )
        if runtime is not None
    )
    # Deduplicate shared runtimes (e.g. RoCEnante shares one object across roles).
    close_runtimes = tuple(dict.fromkeys(extra_runtimes))
    return PreparedModel(rebuild_weights=declare_weights(rebuild_source, components=rebuild_components),
        device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, grammar_delivery=grammar_delivery, resources=resources, session=session, **tiered_export,
        forwards={name: compiled.get(name, forward) for name, forward in forwards.items()},
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()), *completion.zero_ranges(),
                            *tiered.zero_ranges()),
        close_resources=(*((scoring,) if scoring is not None else ()),
                         *tiered.close_resources(),
                         *(runtime for runtime in (sampling_collective, logprob_collective) if runtime is not None),
                         *(() if context is None else (context.heads, context.candidates)),
                         *(() if context is None or context.records is None else (context.records,)),
                         *shared_pages,
                         *(() if virtual_pages is None else (virtual_pages,)),
                         *close_runtimes),
        server_config=server_config, memory_report=memory)
