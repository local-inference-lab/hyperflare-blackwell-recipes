# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare Nemotron-H graphs with explicit Mamba continuations and FP8 or NVFP4 KV pages."""

from dataclasses import dataclass, field, fields as dataclass_fields, replace
from functools import partial
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
    prefill_variants, terminal_prefill_capacities,
)
from ignition.preparation import runtime_core_pb2 as contract_proto

from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.components.capacity import (
    batch_capacities, prefill_capacities, request_capacity,
    speculative_token_capacity, serving_modes,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.paged_state import validate_kv_cache_dtype
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.capture import capture_forwards
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    create_result_broadcast_runtime,
    one_shot_all_reduce_tokens,
)
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.components.image_specs import NEMOTRON_RADIO_IMAGE_SPEC
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import prepare_frontend
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.selection import BenchmarkSelection
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.progress import phase

from .config import PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .frontend import chat_template_asset
from .pool import ContinuationPool, continuation_layout, page_bytes
from .weights import ModelWeights, NRV2_MOCK_MODES, inspect_nemotron_checkpoint
from .vision import PATCH_CAPACITIES, FEATURES, HIDDEN, VisionInputs, VisionScratch, PreparedVision
from .vision_state import PreparedVisionGeneration
from .recipe import NemotronHParameters, RECIPE
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.bootstrap import BasePreparationConfig


def _default_parameters() -> NemotronHParameters:
    return replace(RECIPE.parameters, speculation=None)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: NemotronHParameters = field(default_factory=_default_parameters)
    device: int = 0
    devices: tuple[int, ...] | None = None
    # Each rank's host when ranks run on separate hosts; devices are then host-local ordinals.
    hosts: tuple[str, ...] | None = None
    draft_checkpoint: Path | str | None = None
    draft_is_embedded: bool = False
    benchmark_selection: BenchmarkSelection | None = None
    nrv2_mock_mode: str | None = None
    draft_source: tuple[str, str, str | None] | None = None
    from_prepared_core: bool = False

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def draft_body_quantization(self) -> str | None:
        return self.parameters.effective_draft_body_quantization()

    @property
    def prefill_capacities(self):
        if self.benchmark_selection is not None:
            return self.benchmark_selection.prefill_capacities(self.prefill_chunk_size)
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def kv_cache_dtype(self) -> str:
        return self.parameters.kv_cache_dtype.dtype

    @property
    def speculative_round_shapes(self):
        from ignition.components.capacity import parallel_speculative_shapes

        if self.benchmark_selection is not None:
            return self.benchmark_selection.speculative_round_shapes
        return parallel_speculative_shapes(self.max_active, self.speculative_widths,
            self.speculative_token_capacity, self.speculative_graph_budget or 64,
            fixed_width=self.speculative_fixed_width) if self.draft_checkpoint is not None else ()

    @property
    def decode_tokens(self):
        return max((packed for _, _, packed in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def decode_samples(self):
        return max((batch * width for batch, width, _ in self.speculative_round_shapes), default=request_capacity(self.max_active))

    def __post_init__(self):
        if not isinstance(self.parameters, NemotronHParameters):
            raise TypeError("Nemotron-H PreparationConfig requires NemotronHParameters")
        validate_kv_cache_dtype(self.kv_cache_dtype)
        if self.draft_checkpoint is not None and self.parameters.speculation is None:
            raise ValueError("draft_checkpoint requires enabled speculation")
        if self.mtp_only and (self.draft_checkpoint is None
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        from ignition.components.capacity import image_capacity
        from ignition.planning import host_shape_error

        image_capacity(self.max_active, self.image_concurrency)
        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if self.devices is not None:
            placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
            if (not isinstance(self.devices, tuple) or len(self.devices) not in (1, 2)
                    or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                    or len(set(placements)) != len(self.devices)
                    or any(type(d) is not int or d < 0 for d in self.devices)):
                raise ValueError("Nemotron-H tensor parallelism requires one or two distinct CUDA devices")
        if self.hosts is not None and self.devices is None:
            raise ValueError("ranks on separate hosts require their devices")
        request_capacity(self.max_active)
        if type(self.stream_overlap) is not bool:
            raise ValueError("stream_overlap must be a boolean")
        if not self.speculative_widths or max(self.speculative_widths) > 8:
            raise ValueError("LiLiCorr supports at most seven draft tokens")
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the captured widths")
        selection = self.benchmark_selection
        if selection is not None:
            if (self.draft_checkpoint is None and not selection.prefill_chunk) or self.prompt_logprobs or selection.speculation_study:
                raise ValueError("Nemotron benchmark preparation requires complete unscored text graphs")
            if selection.max_batch > self.max_active or (not selection.prefill_chunk
                    and not set(selection.selected_verification_widths) <= set(self.speculative_widths)):
                raise ValueError("benchmark shapes exceed the configured request or width capacities")
            if selection.required_context > self.context:
                raise ValueError("benchmark workload and output allowance must fit the context")
            if selection.prefill_chunk and selection.prefill_chunk != self.prefill_chunk_size:
                raise ValueError("benchmark chunk must match the prepared prefill chunk")
            if (not selection.prefill_chunk and self.speculative_token_capacity is not None
                    and selection.max_batch * selection.width > self.speculative_token_capacity):
                raise ValueError("benchmark shapes exceed the speculative token capacity")
        _ = self.speculative_round_shapes
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("Nemotron-H context must be 128-aligned in [128,1048576]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("Nemotron-H prefill chunk must be 128-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if self.nrv2_mock_mode is not None and self.nrv2_mock_mode not in NRV2_MOCK_MODES:
            raise ValueError(f"unsupported NRV2 mock mode: {self.nrv2_mock_mode!r}")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("Nemotron-H expert scale compression must be None or 'csf'")
        if self.expert_scale_compression is not None and self.nrv2_mock_mode is not None:
            raise ValueError("Nemotron-H expert scale compression does not support NRV2 mock mode")
        if (self.parameters.online_mxfp8.enabled
                and self.parameters.draft_quantization.draft_body_quantization not in (None, "mxfp8")):
            raise ValueError(
                "online_mxfp8 conflicts with draft_body_quantization="
                f"{self.parameters.draft_quantization.draft_body_quantization!r}"
            )
        if self.draft_body_quantization not in (None, "mxfp8", "nvfp4"):
            raise ValueError(f"unsupported draft_body_quantization: {self.draft_body_quantization!r}")
        if self.draft_body_quantization is not None and self.draft_checkpoint is None and not self.from_prepared_core:
            raise ValueError("draft body quantization requires an enabled draft checkpoint")

    @property
    def preparation_pages(self):
        pages = self.prefill_chunk_size // PAGE_TOKENS + 2 * request_capacity(self.max_active)
        if self.benchmark_selection is not None:
            pages = max(pages, self.benchmark_selection.physical_pages(PAGE_TOKENS))
        return pages

    @property
    def completion_token_capacity(self):
        return max((width for _, width, _ in self.speculative_round_shapes), default=1)


def _benchmark_state(buffers, pool, requests, speculation):
    state = {name: tensor for name, tensor in buffers.items() if name != "state_pool"}
    state["state_pool"] = pool.backing[:int(pool.memory_capacity[0].item())]
    pages = int(pool.memory_capacity[1].item())
    state.update((f"cache.{name}", tensor[:pages]) for name, tensor in pool.pages.items())
    state.update(
        (f"request.{field.name}", value)
        for field in dataclass_fields(requests)
        if isinstance(value := getattr(requests, field.name), torch.Tensor)
    )
    if speculation is not None:
        state.update((f"speculation.rng.{field.name}", getattr(speculation.rng, field.name))
                     for field in dataclass_fields(speculation.rng))
        state.update({"speculation.generation": speculation.generation, "speculation.offset": speculation.offset})
        if speculation.markov_state is not None:
            state.update(
                (f"speculation.markov.{name}", tensor)
                for name, tensor in speculation.markov_state.state_tensors().items()
            )
    return state


def prepare(snapshot, config, *, progress=None, core_storage):
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)


def _collective_runtimes(
    config,
    group,
    device,
    *,
    coordinator,
    core_storage,
    hidden,
    vocabulary,
    draft_block_size,
    drafting,
    prefill_sizes,
):
    """Allocate Nemotron H reduction, gather, and result channels from actual callers."""
    if group is None:
        return None, None, None, None
    slots = request_capacity(config.max_active)
    draft_rows = slots * draft_block_size if drafting else 0
    all_reduce_tokens = one_shot_all_reduce_tokens(
        decode_tokens=config.decode_tokens,
        prefill_capacities=prefill_sizes,
        draft_tokens=draft_rows,
        prompt_logprobs=config.prompt_logprobs,
        extra_tokens=slots,
    )
    pipe_tokens = max(config.prefill_chunk_size, config.decode_tokens, draft_rows)
    gather_rows = max(config.decode_samples, draft_rows)
    result_layouts = (dict(sampled=((slots,), torch.int64), valid=((slots,), torch.bool),
                           maximum=((slots,), torch.float32), mass=((slots, 1), torch.float32)),)
    if drafting:
        from hyperflare_recipes.components.draft_sampling import (
            PreparedDraftBlockBroadcast,
            PreparedDraftDistribution,
        )
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        max_width = max(config.speculative_widths)
        result_layouts += (SpeculativeAcceptance.broadcast_layout(slots, max_width),)
        if max_width > 1:
            result_layouts += (
                PreparedDraftDistribution.broadcast_layout(slots),
                PreparedDraftBlockBroadcast.broadcast_layout(slots, max_width - 1),
            )
    if coordinator.spans_hosts:
        from hyperflare_recipes.components.collectives import packed_broadcast_layout

        result_bytes = max((packed_broadcast_layout(item.values())[1] for item in result_layouts), default=0)
        world = len(config.devices)
        gather_bytes = max(gather_rows * (vocabulary // world) * 2,
                           (result_bytes + 15) // 16 * 16)
        runtime = create_roce_runtime(
            group, device, max_tokens=all_reduce_tokens,
            pipe_tokens=pipe_tokens, hidden_size=hidden, gather_bytes=gather_bytes,
            ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage,
        )
        return runtime, runtime, runtime, runtime
    ipc = core_storage.peer_storage
    collective = create_all_reduce_runtime(group, device, max_tokens=all_reduce_tokens, hidden_size=hidden, ipc=ipc)
    prefill_collective = (
        create_dma_all_reduce_runtime(group, device, max_tokens=config.prefill_chunk_size,
                                      hidden_size=hidden, ipc=ipc)
        if config.prefill_chunk_size >= DMA_PREFILL_TOKENS else collective
    )
    vocabulary_collective = create_all_gather_runtime(group, device, max_rows=gather_rows,
                                                      columns=vocabulary, ipc=ipc)
    result_collective = create_result_broadcast_runtime(group, device, layouts=result_layouts, ipc=ipc)
    return collective, prefill_collective, vocabulary_collective, result_collective


def _preparation_identity_payload(
    weights_config,
    manifest,
    *,
    world_size: int,
    drafting: bool,
    config: PreparationConfig,
) -> dict:
    payload = {
        "config": weights_config.text,
        "draft": weights_config.draft.text if drafting else None,
        "headers": [s.header_sha256 for s in manifest.shards],
        "world_size": world_size,
        "contract": "nemotron-h.graph-inputs.v1",
    }
    if config.nrv2_mock_mode is not None:
        payload["nrv2_mock_mode"] = config.nrv2_mock_mode
    if config.draft_body_quantization is not None:
        payload["draft_body_quantization"] = config.draft_body_quantization
    if config.kv_cache_dtype != "fp8":
        payload["kv_cache_dtype"] = config.kv_cache_dtype
    if config.expert_scale_compression is not None:
        payload["expert_scale_compression"] = config.expert_scale_compression
    return payload


def _preparation_identity(
    weights_config,
    manifest,
    *,
    world_size: int,
    drafting: bool,
    config: PreparationConfig,
) -> str:
    payload = _preparation_identity_payload(
        weights_config,
        manifest,
        world_size=world_size,
        drafting=drafting,
        config=config,
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage):
    from ignition.preparation.prepared_weights import PreparedWeightImporter
    from hyperflare_recipes.components.prepared_weights import (
        materialize_rebuild_frontend_and_assets,
        rebuild_identity,
    )
    from .recipe import RECIPE

    importer = snapshot if isinstance(snapshot, PreparedWeightImporter) else None
    shard = TensorParallelShard(rank, 1 if config.devices is None else len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("tensor parallel preparation requires an established control group")
    device_ordinal = config.device if config.devices is None else config.devices[rank]
    device = torch.device("cuda", device_ordinal)
    torch.cuda.set_device(device)
    if config.kv_cache_dtype == "nvfp4" and torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        raise ValueError("Nemotron-H --kv-cache-dtype nvfp4 requires SM120 or SM121 GPUs")
    if importer is not None:
        from .prepared_weights import load_prepared_model_weights

        with phase(progress, "Load prepared weights"):
            weights = load_prepared_model_weights(
                importer,
                device,
                shard=shard,
                drafting=config.parameters.speculation is not None,
                expert_scale_compression=config.expert_scale_compression,
                rank=rank,
            )
        manifest = None
        draft_checkpoint = None
    else:
        snapshot = Path(snapshot).resolve()
        with phase(progress, "Inspect checkpoint"):
            manifest = inspect_nemotron_checkpoint(snapshot)
        draft_checkpoint = None
        if config.draft_checkpoint is not None:
            from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot
            from .draft_config import DRAFT_DIRECTORY, draft_source

            if config.draft_is_embedded:
                repo, rev, subdir = "", "", None
            else:
                repo, rev, subdir = (
                    config.draft_source
                    if config.draft_source is not None
                    else draft_source("", snapshot=snapshot)
                )
            draft_checkpoint = resolve_draft_snapshot(
                config.draft_checkpoint,
                repository=repo,
                revision=rev,
                rank=rank,
                hosts=config.hosts,
                local_subdir=snapshot / DRAFT_DIRECTORY,
                expect_local_subdir=config.draft_is_embedded,
                repo_subdir=subdir,
            ).resolve()
        with core_storage.transient():
            weights = ModelWeights.load(manifest, device, shard=shard, progress=progress,
                                        draft_checkpoint=draft_checkpoint, nrv2_mock_mode=config.nrv2_mock_mode,
                                        draft_body_quantization=config.draft_body_quantization,
                                        expert_scale_compression=config.expert_scale_compression)
    if config.context > weights.config.text["max_position_embeddings"]:
        raise ValueError(
            f"Nemotron-H context {config.context} exceeds checkpoint limit {weights.config.text['max_position_embeddings']}"
        )
    if manifest is not None and torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
        if draft_checkpoint is not None:
            release_page_cache(inspect_indexed_checkpoint(draft_checkpoint).shard_paths)
    if config.kv_cache_dtype == "nvfp4" and weights.config.text["head_dim"] != 128:
        raise ValueError("Nemotron-H --kv-cache-dtype nvfp4 requires head_dim=128")
    drafting = weights.draft is not None
    if drafting and weights.config.draft.is_litetree and shard.world_size > 1:
        raise ValueError("LiteTree speculation supports single-GPU (world_size=1) preparation only")
    release_unused()
    layout = continuation_layout(weights.config, shard, kv_cache_dtype=config.kv_cache_dtype)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete Nemotron-H continuation")
    slots, blocks = request_capacity(config.max_active), config.context // PAGE_TOKENS
    state_rows = slots + snapshots
    pages = config.preparation_pages
    bytes_per_page = page_bytes(weights.config, shard, kv_cache_dtype=config.kv_cache_dtype)
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(weights.config, state_rows + 1, pages, device, shard=shard,
            kv_cache_dtype=config.kv_cache_dtype,
            storage=core_storage, maximum_pages=total_memory // bytes_per_page,
            maximum_rows=total_memory // layout.row_bytes, backed_slots=min(state_rows + 1, 1 + 2 * slots))
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(max(config.prefill_chunk_size, config.decode_tokens), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)
        coordinator = CollectivePreparation(group) if group is not None else None
        ipc = core_storage.peer_storage
        draft_block_size = weights.config.draft.block_size if drafting else 0
        prefill_sizes = config.prefill_capacities
        collective, prefill_collective, vocabulary_collective, result_collective = _collective_runtimes(
            config,
            group,
            device,
            coordinator=coordinator,
            core_storage=core_storage,
            hidden=weights.config.hidden,
            vocabulary=vocabulary,
            draft_block_size=draft_block_size,
            drafting=drafting,
            prefill_sizes=prefill_sizes,
        )
        if importer is not None:
            identity = rebuild_identity(
                importer,
                "nemotron_h",
                {
                    "world_size": shard.world_size,
                    "drafting": drafting,
                    "kv_cache_dtype": config.kv_cache_dtype,
                    "draft_body_quantization": config.draft_body_quantization,
                    "expert_scale_compression": config.expert_scale_compression,
                    "stream_overlap": config.stream_overlap,
                },
            )
        else:
            identity = _preparation_identity(
                weights.config,
                manifest,
                world_size=shard.world_size,
                drafting=drafting,
                config=config,
            )
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=identity,
            workload_schema="nemotron-h", numerical_policy="default", coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        register_benchmark_state(session, pool.reserved_backing, storage=pool.reserved_backing,
                                 restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples = {}
        vision_inputs = VisionInputs.allocate(device)
        vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
        vision_state = VisionState(inputs, vision_prefill, requests, image_slots=config.image_concurrency, image_token=weights.config.image_token,
                                   features=FEATURES, hidden=HIDDEN)
        buffers = dict(inputs.buffers(), **vision_inputs.buffers(), **vision_prefill.buffers(), **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
    scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group, ipc=ipc,
                                     runtime=collective, coordinator=coordinator)
    forwards, signatures, metadata = {}, {}, {}
    batch_sizes = (batch_capacities(config.max_active) if config.benchmark_selection is None
                   else config.benchmark_selection.batches)
    patches = PATCH_CAPACITIES if config.benchmark_selection is None else ()
    speculation = None
    if drafting:
        from .dflash import SpeculativePreparation
        speculation = SpeculativePreparation(weights, pool, requests, inputs, completion=completion, frame=frame,
            sequence=sequence, session=session, workspace=arena, coordinator=coordinator,
            runtime=collective, vocabulary_runtime=vocabulary_collective, result_runtime=result_collective,
            examples=examples)
    modes = (drafting,) if config.benchmark_selection is not None else serving_modes(drafting, config.mtp_only)
    terminal_capacities = set(
        terminal_prefill_capacities(prefill_sizes, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
    )
    count = (len(modes) * (prefill_graph_count(prefill_sizes, scoring, terminal=terminal_capacities) + 4 * len(batch_sizes))
             + (len(batch_sizes) if False in modes else 0) + len(config.speculative_round_shapes) + len(patches))
    if config.benchmark_selection is not None:
        count = prefill_graph_count(prefill_sizes, scoring, terminal=terminal_capacities) + len(batch_sizes) + len(config.speculative_round_shapes)
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                packed_token_capacity=packed_tokens)
            stage.update(advance=1)

        for capacity in reversed(patches):
            name = f"vision{capacity}"
            scratch = VisionScratch.allocate(capacity, device, examples=examples)
            encoder = PreparedVision(weights.vision, scratch, vision_inputs,
                                     session=session, workspace=arena, name=name)
            forward = PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence)
            add(name, forward, "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if drafting and not enabled else ""
            for kind, mode, sizes in prefill_modes(prefill_sizes,
                    () if enabled or config.benchmark_selection is not None else reversed(batch_sizes), scoring):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        m = metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                        scratch = Scratch.allocate(capacity, rows, weights.config, device, shard=shard, examples=examples)
                        decoder_runtime = (prefill_collective if mode == "prefill" and capacity >= DMA_PREFILL_TOKENS
                                           else collective)
                        decoder = PreparedDecoder(mode_weights, scratch, m, pool, mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            runtime=decoder_runtime, vocabulary_runtime=vocabulary_collective, coordinator=coordinator,
                            session=session, name=name, workspace=arena, vision_state=vision_state, examples=examples,
                            sample=sample)
                        batch = PreparedBatch(inputs, requests, m, mode=mode, shard=weights.shard, pool=pool,
                            validate_prefill=vision_state.validate_prefill if mode == "prefill" else None)
                        from .dflash import PreparedContext
                        markov_kwargs = (
                            dict(
                                markov_state=speculation.markov_state,
                                requests=requests,
                                row_slots=inputs.row_slot_ids[:rows],
                                sample_prefill=sample,
                            )
                            if (enabled and mode == "prefill"
                                and speculation is not None and speculation.markov_state is not None)
                            else {}
                        )
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=(
                                partial(PreparedContext, examples=examples, compact_prefill=(mode == "prefill"),
                                        **markov_kwargs)
                                if enabled
                                else None
                            ),
                            sample=sample, absorb_context=enabled)
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1,
                            (*inputs.buffers(), "sampling_grammar_mask", *(vision_prefill.buffers() if mode == "prefill" else ())), enabled=enabled)
        if speculation is not None:
            if weights.config.draft.is_litetree:
                from .litetree import PreparedLiteTreeRound as RoundClass
            else:
                from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound as RoundClass

            for batch, width, packed in sorted(config.speculative_round_shapes, key=lambda shape: (shape[2], shape[0]), reverse=True):
                name = f"speculative{batch}x{width}-tokens{packed}"
                speculation.begin(batch, width, packed)
                forward = RoundClass(speculation, batch, width, name,
                    target_token_capacity=packed)
                forward.prepare()
                add(name, forward, "speculative", batch, width, (*inputs.buffers(), "sampling_grammar_mask"),
                    enabled=True, packed_tokens=packed)
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if drafting and not enabled else ""
            for capacity in reversed(batch_sizes):
                if config.benchmark_selection is None:
                    name = f"resume{capacity}" + suffix
                    forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                        rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator, session=session, name=name, activation_mode="auto", workspace=arena)
                    add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in (("init",) if config.benchmark_selection is not None else ("init", "restore", "snapshot")):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name, capacity=capacity,
                        admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)
    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    if speculation is not None:
        speculation.release_examples()
    metadata.clear()
    examples.clear()
    scratch = m = None
    from hyperflare_recipes.components.expert_overlap import (
        has_shared_expert_schedule_targets,
        tune_shared_expert_schedules,
    )

    if config.compile_decoder and has_shared_expert_schedule_targets(session):
        with phase(progress, "Tune shared-expert overlap"), core_storage.transient():
            tuning["shared_expert_schedules"] = tune_shared_expert_schedules(
                session, coordinator=coordinator, cache_root=config.kernel_cache,
            )
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    arena.release_preparation()

    def materialize():
        vision_inputs.vision_slot.fill_(-1)
        pool.clear_for_preparation()
        if speculation is not None and speculation.markov_state is not None:
            speculation.markov_state.clear_all()

    from hyperflare_recipes.components.pdl_compile import pdl_compile_options

    graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device,
            stream=stream, pool=graph_pool, collective=collective, coordinator=coordinator,
            compile_decoder=config.compile_decoder, progress=progress, cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs, materialize=materialize, warmup_storage=core_storage,
            compile_options=pdl_compile_options(device),
            compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "vision", "speculative", "init", "restore", "snapshot"))
    observers = None
    if config.benchmark_selection is not None:
        from ignition.bench.observations import capture_observers

        selected = {name: forward for name, forward in forwards.items()
                    if signatures[name].kind in ("prefill", "terminal_prefill", "speculative")}
        observers = capture_observers(selected, signatures, session=session, device=device,
            stream=stream, pool=graph_pool, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage)
    session.freeze()
    pool.clear_for_preparation()
    if speculation is not None and speculation.markov_state is not None:
        speculation.markov_state.clear_all()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)
    asset_staging = None
    if importer is not None:
        assets, frontend, sampling_defaults, asset_staging = materialize_rebuild_frontend_and_assets(
            importer,
            vision_enabled=config.image_concurrency > 0,
            fallback_sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        )
        model_id = importer.model_identity
    else:
        assets = {"tokenizer": verified_file_asset(snapshot / "tokenizer.json")}
        assets["chat_template"] = chat_template_asset(snapshot)
        eos = weights.config.eos_token
        tokenizer = json.loads((snapshot / "tokenizer_config.json").read_text())
        eos_text = tokenizer["eos_token"]
        if isinstance(eos_text, dict):
            eos_text = eos_text["content"]
        from tokenizers import Tokenizer
        tokenizer_eos = Tokenizer.from_file(str(snapshot / "tokenizer.json")).token_to_id(eos_text)
        eos_ids = list(dict.fromkeys([*(eos if isinstance(eos, list) else [eos]), tokenizer_eos]))
        frontend = prepare_frontend(snapshot, eos_token_ids=eos_ids, image_spec=NEMOTRON_RADIO_IMAGE_SPEC)
        sampling_defaults = RECIPE.sampling_defaults.as_dict()
        model_id = snapshot.name
    server_config = dict(identity=identity, model_id=model_id, max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size, pages=pages, state_rows=state_rows, snapshots=snapshots,
        page_tokens=PAGE_TOKENS, frontend=frontend,
        sampling_defaults=sampling_defaults, assets=assets,
        model_contract=prepare_contract(signatures, buffers, pool, image_slots=config.image_concurrency, vocabulary=vocabulary, draft_lag=0 if drafting else None))
    if drafting:
        server_config.update(speculative_widths=tuple(sorted({width for _, width, _ in config.speculative_round_shapes})),
            speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(rank=rank, world_size=shard.world_size, device=device_ordinal, weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0, offloaded_bytes=0, continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages, page_bytes=bytes_per_page, page_tokens=PAGE_TOKENS,
        kv_bytes=pages * bytes_per_page,
        kv_dtype="nvfp4_4o6k" if config.kv_cache_dtype == "nvfp4" else "float8_e4m3fn",
        completion_output_bytes=completion.nbytes, operator_scratch_bytes=arena.nbytes,
        markov_state_bytes=0 if speculation is None or speculation.markov_state is None else speculation.markov_state.nbytes,
        graphs=len(graphs),
        prefill_capacities=prefill_sizes, free_device_bytes=free, total_device_bytes=total,
        headroom_bytes=config.headroom_bytes, tuning=tuning, compiled_decoder=config.compile_decoder)
    if scoring is not None:
        memory.update(scoring.memory_report())
    state = None if config.benchmark_selection is None else _benchmark_state(buffers, pool, requests, speculation)
    return PreparedModel(rebuild_weights=declare_weights(weights, components=('embedding', 'norm', 'head', 'vision', 'draft')), device=device_ordinal, graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, grammar_delivery=grammar_delivery, session=session, server_config=server_config, memory_report=memory,
        benchmark_state=state, benchmark_pool=pool if state is not None else None,
        benchmark_requests=requests if state is not None else None,
        benchmark_observers=None if observers is None else observers.observers,
        benchmark_rounds=None if state is None else {name: forward for name, forward in forwards.items()
            if signatures[name].kind == "speculative"},
        close_resources=tuple(c for c in dict.fromkeys(
            (scoring, prefill_collective, vocabulary_collective, result_collective, collective, asset_staging)) if c is not None),
        graph_resources=(() if observers is None else (observers,)),
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *(() if speculation is None or speculation.markov_state is None else speculation.markov_state.zero_ranges()),
                           *storage_ranges([arena.tensor, vision_state.arena]),
                           *storage_ranges(weights.scale_scratch), *completion.zero_ranges()),
        resources=(scoring, weights, pool, requests, inputs, admission, commands, arena, forwards,
                   compiled, stream, graph_pool, session, coordinator, collective, prefill_collective,
                   vocabulary_collective, result_collective, speculation, vision_state, vision_inputs,
                   vision_prefill, observers))
