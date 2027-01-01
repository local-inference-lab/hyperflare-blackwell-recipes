# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare TP4 MiniMax M3 target graphs with bounded history backing."""

import hashlib
import json
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from ignition.components.capacity import (batch_capacities, prefill_capacities, request_capacity,
    image_capacity, speculative_shapes, speculative_token_capacity, serving_modes)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.sampling_grammar import SAMPLING_GRAMMAR_INPUTS
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.paged_state import validate_kv_cache_dtype
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import prefill_variants, terminal_prefill_capacities
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from hyperflare_recipes.components.speculation import SpeculativeRngState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import create_all_gather_runtime, create_all_reduce_runtime, create_dma_all_reduce_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import ModelConfig, PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch
from .pool import ContinuationPool, continuation_layout, page_bytes
from .weights import ModelWeights
from .vision import FEATURES, PATCH_CAPACITIES, PreparedVision, PreparedVisionGeneration, VisionInputs, VisionScratch
from .recipe import FP8_KV_PAGE_BYTES, FP8_PAGE_BYTES, MiniMaxM3Parameters, RECIPE
from ignition.preparation.bootstrap import BasePreparationConfig


def _default_parameters() -> MiniMaxM3Parameters:
    return RECIPE.parameters


def _target_decoder(weights, tables, scratch, metadata, pool, **kwargs):
    return PreparedDecoder(weights, scratch, metadata, pool, **kwargs)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: MiniMaxM3Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1, 2, 3)
    hosts: tuple[str, ...] | None = None
    context: int = 1048576
    diagnostic_graphs: tuple[str, ...] | None = None
    diagnostic_support_graphs: tuple[str, ...] = ()
    diagnostic_cache_pages: int | None = None
    packed_verification: bool | None = None
    draft_prefix_selection: str | None = None

    @property
    def kv_cache_dtype(self) -> str:
        return self.parameters.kv_cache_dtype.dtype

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
    def dspark(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def vision(self) -> bool:
        return self.parameters.vision is not None and not self.parameters.vision.language_model_only

    def __post_init__(self):
        if not isinstance(self.parameters, MiniMaxM3Parameters):
            raise TypeError("MiniMax M3 PreparationConfig requires MiniMaxM3Parameters")
        validate_kv_cache_dtype(self.kv_cache_dtype)
        if self.mtp_only and (not self.dspark
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.vision:
            image_capacity(self.max_active, self.image_concurrency)
        if (not isinstance(self.devices, tuple) or len(self.devices) != 4
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != 4)
                or len(set(zip(self.hosts or ("",) * 4, self.devices))) != 4
                or any(type(device) is not int or device < 0 for device in self.devices)):
            raise ValueError("MiniMax M3 preparation requires four distinct host/device placements")
        from ignition.planning import host_shape_error
        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error is not None:
            raise ValueError(error)
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("MiniMax M3 context must be 128-aligned in [128,1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("MiniMax M3 prefill chunk must be 64-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("MiniMax M3 expert scale compression must be None or 'csf'")
        drafting = self.dspark and max(self.speculative_widths, default=1) > 1
        packed = drafting and (self.diagnostic_graphs is None or self.packed_verification is True)
        if self.packed_verification is None:
            object.__setattr__(self, "packed_verification", packed)
        if self.draft_prefix_selection is None:
            object.__setattr__(self, "draft_prefix_selection", "gpu" if packed else "cpu")
        if type(self.packed_verification) is not bool or self.draft_prefix_selection not in ("cpu", "gpu"):
            raise ValueError("DSpark requires a boolean packed mode and cpu/gpu prefix selection")
        if packed and (not self.packed_verification or self.draft_prefix_selection != "gpu"
                       or self.speculative_fixed_width is not None):
            raise ValueError("MiniMax M3 DSpark requires adaptive packed GPU rounds")
        if not drafting and (self.packed_verification or self.draft_prefix_selection != "cpu"):
            raise ValueError("packed GPU speculation requires positive DSpark draft depth")
        if self.dspark:
            if not self.speculative_widths or not set(self.speculative_widths) <= set(range(1, 9)):
                raise ValueError("MiniMax M3 DSpark verifies one through eight target positions")
            if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
                raise ValueError("fixed verification width must belong to the captured catalog")
            _ = self.speculative_shapes, self.packed_speculative_shapes

    @property
    def speculative_shapes(self):
        widths = (1,) if self.packed_verification else self.speculative_widths
        return speculative_shapes(self.max_active, widths, self.speculative_token_capacity) if self.dspark else ()

    @property
    def packed_speculative_shapes(self):
        from ignition.components.capacity import packed_speculative_shapes

        return packed_speculative_shapes(self.max_active, max(self.speculative_widths),
            self.speculative_token_capacity, self.speculative_graph_budget or 64) if self.packed_verification else ()

    @property
    def completion_token_capacity(self):
        return max(self.speculative_widths) if self.dspark else 1


def _packed_proposal_depth(batch: int, packed_tokens: int, max_drafts: int) -> int:
    if batch < 1 or packed_tokens <= batch or max_drafts < 1:
        raise ValueError("packed proposal depth requires batch >= 1, packed_tokens > batch, and max_drafts >= 1")
    return min(max_drafts, packed_tokens - 1)


def _verification_variants(shapes, selected):
    for batch, width in sorted(shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
        kinds = ("speculative",)
        for kind in kinds:
            name = f"{kind}{batch}x{width}"
            if selected is None or name in selected:
                yield name, kind, batch, width


def _prepare_speculation_catalog(config, owner_for, *, add, buffers, confidence, forward_inputs, selected=None):
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    shapes = config.speculative_shapes
    packed_shapes = config.packed_speculative_shapes
    draft_depth = max(config.speculative_widths) - 1 if config.dspark else 0
    for name, kind, batch, width in _verification_variants(shapes, selected):
        target = PreparedParallelDraftRound(
            owner_for(), batch, width, name, generate_proposals=kind == "speculative"
        )
        target.prepare()
        add(name, target, kind, batch, width, forward_inputs, True)
    if not packed_shapes:
        return
    from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound

    packed_inputs = tuple(field for field in forward_inputs if field != "query_lengths")
    packed_inputs += ("speculative_prefix_limits",)
    logical_width = max(config.speculative_widths)
    ordered_packed = []
    for batch, packed_tokens in sorted(packed_shapes, key=lambda shape: (shape[1], shape[0]), reverse=True):
        eff_drafts = _packed_proposal_depth(batch, packed_tokens, draft_depth)
        name = f"packed-speculative{batch}x{logical_width}-drafts{eff_drafts}-tokens{packed_tokens}"
        if selected is not None and name not in selected:
            continue
        ordered_packed.append((batch, packed_tokens, eff_drafts, name))
    proposals = {}
    packed_batches = sorted({batch for batch, _, _, _ in ordered_packed}, reverse=True)
    for batch in packed_batches:
        depths = sorted(
            {eff_drafts for b, _, eff_drafts, _ in ordered_packed if b == batch},
            reverse=True,
        )
        widest = depths[0]
        widest_name = f"proposal{batch}x{widest + 1}"
        source = PreparedParallelDraftRound(owner_for(), batch, widest + 1, widest_name, proposal_only=True)
        source.prepare()
        proposals[(batch, widest)] = source
        backbone = getattr(source, "draft", None)
        for eff_drafts in depths[1:]:
            proposal_name = f"proposal{batch}x{eff_drafts + 1}"
            narrower = PreparedParallelDraftRound(
                owner_for(), batch, eff_drafts + 1, proposal_name, proposal_only=True, draft_backbone=backbone
            )
            narrower.prepare()
            proposals[(batch, eff_drafts)] = narrower
    for batch, packed_tokens, eff_drafts, name in ordered_packed:
        eff_width = eff_drafts + 1
        target_name = f"verification{batch}x{eff_width}-tokens{packed_tokens}"
        target = PreparedParallelDraftRound(
            owner_for(),
            batch,
            eff_width,
            target_name,
            generate_proposals=False,
            target_token_capacity=packed_tokens,
            reported_verification_width=logical_width,
        )
        target.prepare()
        forward = PreparedPackedSpeculativeRound(
            proposals[(batch, eff_drafts)],
            target,
            buffers["speculative_prefix_limits"],
            confidence.device_view,
            name=name,
        )
        add(
            name,
            forward,
            "speculative",
            batch,
            logical_width,
            packed_inputs,
            True,
            packed_tokens=packed_tokens,
            draft_tokens=eff_drafts,
        )


def _server_config(*, identity, config, pages, state_rows, snapshots, frontend, assets, model_contract):
    server_config = dict(identity=identity, model_id=RECIPE.served_model_name, max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size, pages=pages, state_rows=state_rows, snapshots=snapshots,
        page_tokens=PAGE_TOKENS, frontend=frontend, assets=assets,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        model_contract=model_contract)
    if config.dspark:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_fixed_width=config.speculative_fixed_width,
            speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths),
                config.speculative_token_capacity))
    return server_config


def _speculation_memory(config, shapes, packed_shapes):
    report = dict(draft_prefix_selection=config.draft_prefix_selection, speculative_shapes=shapes)
    if config.dspark:
        report.update(packed_speculative_shapes=packed_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(packed_shapes))
    return report


def _tune_shared_expert_schedules(session, tuning, *, compile_decoder, coordinator, config, core_storage, progress):
    from hyperflare_recipes.components.expert_overlap import (
        has_shared_expert_schedule_targets,
        tune_shared_expert_schedules,
    )
    from hyperflare_recipes.components.weights import transient_storage_context

    if not compile_decoder or not has_shared_expert_schedule_targets(session):
        return
    with phase(progress, "Tune shared-expert overlap"), transient_storage_context(core_storage):
        tuning["shared_expert_schedules"] = tune_shared_expert_schedules(
            session, coordinator=coordinator, cache_root=config.kernel_cache,
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def validate_nvfp4_readers(model, shard, *, prefill_tokens, widths):
    """Check the sparse readers against rank-local heads, not the unsharded checkpoint."""
    from b12x.attention import paged_decode, paged_nvfp4

    model.validate_shard(shard)
    text = model.text
    geometry = dict(num_q_heads=text["num_attention_heads"] // shard.world_size,
                    num_kv_heads=text["num_key_value_heads"] // shard.world_size,
                    head_dim_qk=text["head_dim"], head_dim_vo=text["head_dim"],
                    page_size=PAGE_TOKENS, msa_block_sparse=True)
    for tokens in prefill_capacities(prefill_tokens):
        if not paged_nvfp4.supports(kv_format="nvfp4_4o6k", max_q_per_req=tokens, **geometry):
            raise ValueError(f"MiniMax M3 requires NVFP4 sparse prefill/extend for {tokens} tokens, {geometry}")
    for width in widths:
        if not paged_decode.supports(kv_dtype="nvfp4_4o6k", max_q_per_req=width, **geometry):
            raise ValueError(f"MiniMax M3 requires NVFP4 sparse decode/verify for width={width}, {geometry}")
    kv_bytes = model.layers * 2 * PAGE_TOKENS * geometry["num_kv_heads"] * text["head_dim"]
    if (kv_bytes != FP8_KV_PAGE_BYTES
            or page_bytes(model, shard, kv_cache_dtype="nvfp4") != FP8_PAGE_BYTES - kv_bytes * 7 // 16):
        raise ValueError("MiniMax M3 checkpoint does not match the TP4 NVFP4 KV and FP8 index page budget")


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage):
    from .frontend import FRONTEND, prepare as prepare_frontend, runtime_assets

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    if config.kv_cache_dtype == "nvfp4":
        # Plain decode uses width one. Packed rounds can narrow to any smaller positive width.
        validate_nvfp4_readers(ModelConfig.load(snapshot), shard, prefill_tokens=config.prefill_chunk_size,
                               widths=range(1, config.completion_token_capacity + 1))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        raise ValueError("MiniMax M3 target preparation requires SM120 or SM121 GPUs")
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        headers = [entry.header_sha256 for entry in manifest.shards]
    weights = ModelWeights.load(manifest, device, shard=shard, progress=progress,
        core_storage=core_storage, expert_scale_compression=config.expert_scale_compression,
        dspark=config.dspark, vision=config.vision)
    del manifest
    release_unused()
    if config.context > weights.config.text["max_position_embeddings"]:
        raise ValueError("prepared context exceeds the checkpoint's rotary position extent")
    layout = continuation_layout(weights.config, shard, kv_cache_dtype=config.kv_cache_dtype)
    bytes_per_page = page_bytes(weights.config, shard, kv_cache_dtype=config.kv_cache_dtype)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete MiniMax M3 continuation")
    slots, blocks = request_capacity(config.max_active), config.context // PAGE_TOKENS
    shapes = config.speculative_shapes
    packed_shapes = config.packed_speculative_shapes
    draft_depth = max(config.speculative_widths) - 1 if config.dspark else 0
    decode_tokens = max((slots, *(batch * width for batch, width in shapes),
                         *(tokens for _, tokens in packed_shapes)))
    decode_samples = max(decode_tokens, slots * max(config.speculative_widths) if config.dspark else slots)
    draft_tokens = slots * weights.config.draft.block_size if config.dspark else 0
    tokens = max(config.prefill_chunk_size, decode_tokens, draft_tokens)
    state_rows = slots + snapshots
    pages = -(-config.prefill_chunk_size // PAGE_TOKENS) + 2 * slots
    if config.diagnostic_cache_pages is not None:
        if config.diagnostic_graphs is None or config.diagnostic_cache_pages < pages:
            raise ValueError("diagnostic cache backing must cover preparation pages")
        pages = config.diagnostic_cache_pages
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(weights.config, shard, state_rows + 1, pages, device,
            kv_cache_dtype=config.kv_cache_dtype, storage=core_storage, maximum_pages=total_memory // bytes_per_page,
            maximum_rows=total_memory // layout.row_bytes, backed_slots=min(state_rows + 1, 1 + 2 * slots))
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)
        coordinator = CollectivePreparation(group)
        if coordinator.spans_hosts:
            sample_rows = max(decode_samples, draft_tokens)
            gather_bytes = max(sample_rows * weights.config.vocabulary_partition(shard)[2] * 2,
                               tokens * (weights.config.hidden // shard.world_size) * 2)
            collective = prefill_collective = vocabulary_collective = embedding_collective = create_roce_runtime(
                group, device, max_tokens=sample_rows,
                pipe_tokens=max(tokens, PATCH_CAPACITIES[-1] if config.vision else 0),
                hidden_size=weights.config.hidden, gather_bytes=gather_bytes,
                ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage)
            vision_collective = collective if config.vision else None
        else:
            collective = create_all_reduce_runtime(group, device, max_tokens=max(decode_tokens, draft_tokens), hidden_size=weights.config.hidden,
                element_bytes=4, ipc=core_storage.peer_storage)
            prefill_collective = create_dma_all_reduce_runtime(group, device, max_tokens=tokens,
                hidden_size=weights.config.hidden, ipc=core_storage.peer_storage)
            vision_collective = (create_dma_all_reduce_runtime(group, device, max_tokens=PATCH_CAPACITIES[-1],
                hidden_size=weights.config.hidden, ipc=core_storage.peer_storage) if config.vision else None)
            vocabulary_collective = create_all_gather_runtime(group, device, max_rows=max(decode_samples, draft_tokens),
                columns=weights.config.vocabulary_partition(shard)[2] * shard.world_size,
                ipc=core_storage.peer_storage)
            embedding_collective = create_all_gather_runtime(group, device, max_rows=tokens,
                columns=weights.config.hidden, ipc=core_storage.peer_storage)
        identity = hashlib.sha256(json.dumps({"text": weights.config.text,
            "quantization": weights.config.quantization, "target_layers": weights.config.target_layers,
            "headers": headers, "world_size": shard.world_size,
            **({} if config.kv_cache_dtype == "fp8" else {"kv_cache_dtype": config.kv_cache_dtype}),
            "draft": None if weights.config.draft is None else weights.config.draft.text,
            "vision": weights.config.vision if config.vision else None,
            "contract": "minimax-m3.paged-text.v1"}, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(compile_workers=config.compile_workers, native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            tuning_replica=config.tuning_replica, device=device, checkpoint=identity,
            workload_schema="minimax-m3", numerical_policy="default", coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage,
            autotune_effort=config.autotune_effort)
        session.__enter__()
        register_benchmark_state(session, pool.reserved_backing, storage=pool.reserved_backing,
                                 restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        vision_inputs = VisionInputs.allocate(device) if config.vision else None
        vision_storage = (VisionScratch.allocate(PATCH_CAPACITIES[-1], shard, device)
                          if config.vision else None)
        prefill_storage = Scratch.allocate(weights.config, shard, config.prefill_chunk_size, 1,
                                           device, kv_cache_dtype=pool.kv_cache_dtype)
        decode_storage = Scratch.allocate(weights.config, shard, decode_tokens, decode_samples,
                                          device, kv_cache_dtype=pool.kv_cache_dtype)
        draft_storage = None
        if config.dspark:
            from .draft import DraftScratch

            draft_storage = DraftScratch.allocate(weights.config, shard, draft_tokens, draft_tokens,
                device)
        vision_prefill = vision_state = None
        if config.vision:
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(inputs, vision_prefill, requests, image_slots=config.image_concurrency,
                image_token=200025, features=FEATURES, hidden=weights.config.hidden // shard.world_size)
        buffers = dict(inputs.buffers(), **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token, sampling_grammar_mask=requests.grammar_mask, sampling_grammar_enabled=requests.grammar_enabled,
            frame_index=frame, submission_sequence=sequence, **completion.buffers())
        if config.vision:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        collectives = dict(runtime=collective, embedding_runtime=embedding_collective,
            vocabulary_runtime=vocabulary_collective, coordinator=coordinator)
        speculation = confidence = None
        if config.dspark:

            speculation = SimpleNamespace(weights=weights, tables=None, pool=pool, requests=requests,
                inputs=inputs, scratch=decode_storage, draft_scratch=draft_storage, completion=completion,
                frame=frame, sequence=sequence, session=session, workspace=arena, collectives=collectives,
                page_tokens=PAGE_TOKENS, block_size=weights.config.draft.block_size, logit_offset=0,
                markov_runtime=vocabulary_collective, rng=SpeculativeRngState.allocate(device, capacity=slots),
                offset=torch.zeros(slots, dtype=torch.int64, device=device),
                generation=torch.zeros(slots, dtype=torch.int64, device=device))
            if draft_depth:
                confidence = core_storage.host_allocate("proposal_confidence", (2, slots, draft_depth), torch.float32)
                buffers["proposal_confidence"] = confidence.device_view
                if config.packed_verification:
                    buffers["speculative_prefix_limits"] = torch.zeros(slots, dtype=torch.int32, device=device)
    forwards, signatures = {}, {}
    declaration_owners = []
    prefills, batches = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    terminal_capacities = set(
        terminal_prefill_capacities(prefills, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
    )
    modes = serving_modes(config.dspark, config.mtp_only)
    patches = PATCH_CAPACITIES if config.vision else ()
    count = (len(modes) * (len(prefills) + len(terminal_capacities) + 4 * len(batches))
             + (len(batches) if False in modes else 0) + len(patches)
             + (len(shapes) + len(packed_shapes) if config.dspark else 0))
    selected = (None if config.diagnostic_graphs is None
                else set(config.diagnostic_graphs) | set(config.diagnostic_support_graphs))
    if selected is not None and not selected:
        raise ValueError("diagnostic graph selection must not be empty")
    with phase(progress, "Construct graph catalog", total=count if selected is None else len(selected)) as stage:
        def add(name, forward, kind, rows, tokens, fields, enabled=None, *, packed_tokens=0, draft_tokens=None):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0)
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), *SAMPLING_GRAMMAR_INPUTS)
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for mode, sizes in (("prefill", reversed(prefills)), ("decode", () if enabled else reversed(batches))):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    for graph_kind, sample in prefill_variants(mode, capacity, terminal_capacities):
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        if selected is not None and name not in selected:
                            continue
                        m = Metadata.allocate(capacity, rows, blocks, device)
                        scratch = (prefill_storage if mode == "prefill" else decode_storage).rows(capacity, rows)
                        decoder = PreparedDecoder(mode_weights, scratch, m, pool, mode=mode, vision=vision_state,
                            runtime=prefill_collective if mode == "prefill" else collective,
                            embedding_runtime=embedding_collective, vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator, session=session, name=name, workspace=arena,
                            overlap=config.stream_overlap, sample=sample, tune_overlap=config.compile_decoder)
                        batch = PreparedBatch(inputs, requests, m, mode=mode, shard=shard, pool=pool,
                            validate_prefill=vision_state.validate_prefill if mode == "prefill" and config.vision else None)
                        context = None
                        if enabled:
                            from .draft import PreparedContext

                            context = partial(PreparedContext, runtime=embedding_collective,
                                coordinator=coordinator)
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=context, sample=sample, absorb_context=enabled)
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1,
                            (*forward_inputs, *(vision_prefill.buffers() if mode == "prefill" and config.vision else ())), enabled)
        if speculation is not None:
            from copy import copy
            from .draft import PreparedContext, PreparedDraft, PreparedMarkov

            def owner_for():
                owner = copy(speculation)
                declaration_owners.append(owner)
                owner.forwards = SimpleNamespace(
                    decoder=partial(_target_decoder, overlap=config.stream_overlap, tune_overlap=config.compile_decoder),
                    context=partial(PreparedContext, runtime=embedding_collective,
                        coordinator=coordinator),
                    draft=partial(PreparedDraft, block=weights.config.draft.block_size),
                    markov=partial(PreparedMarkov))
                return owner

            _prepare_speculation_catalog(
                config,
                owner_for,
                add=add,
                buffers=buffers,
                confidence=confidence,
                forward_inputs=forward_inputs,
                selected=selected,
            )
        for capacity in reversed(patches):
            if selected is not None and f"vision{capacity}" not in selected:
                continue
            name = f"vision{capacity}"
            encoder = PreparedVision(weights.vision, vision_storage.rows(capacity), vision_inputs,
                runtime=vision_collective, coordinator=coordinator, session=session,
                workspace=arena, name=name)
            add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for capacity in reversed(batches):
                name = f"resume{capacity}" + suffix
                if selected is None or name in selected:
                    forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                        rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator, session=session, name=name, activation_mode="auto",
                        workspace=arena)
                    add(name, forward, "resume", capacity, 1, (*row_inputs, *SAMPLING_GRAMMAR_INPUTS), enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    if selected is not None and name not in selected:
                        continue
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name, capacity=capacity,
                        admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled)
    if selected is not None and selected != set(forwards):
        raise ValueError(f"unknown diagnostic graphs: {sorted(selected - set(forwards))}")
    prefill_storage = decode_storage = draft_storage = vision_storage = None
    m = scratch = decoder = encoder = context = None
    for owner in (*declaration_owners, *((speculation,) if speculation is not None else ())):
        owner.scratch = owner.draft_scratch = None
    declaration_owners.clear()
    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    _tune_shared_expert_schedules(session, tuning, compile_decoder=config.compile_decoder,
        coordinator=coordinator, config=config, core_storage=core_storage, progress=progress)
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    arena.release_preparation()

    def materialize():
        if vision_inputs is not None:
            vision_inputs.vision_slot.fill_(-1)
        pool.clear_for_preparation()

    vision_names = tuple(f"vision{capacity}" for capacity in reversed(patches) if f"vision{capacity}" in forwards)
    catalog = {name: forwards[name] for name in (*vision_names, *(name for name in forwards if name not in vision_names))}
    from hyperflare_recipes.components.pdl_compile import pdl_compile_options

    graphs, compiled = capture_forwards(catalog, signatures, session=session, device=device, stream=stream,
        pool=graph_pool, collective=collective, coordinator=coordinator, compile_decoder=config.compile_decoder,
        progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
        materialize=materialize, warmup_storage=core_storage, capture_names=config.diagnostic_graphs,
        compile_options=pdl_compile_options(device),
        compile_kinds=("prefill", "terminal_prefill", "decode", "resume", "speculative", "vision", "init", "restore", "snapshot"))
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()
    assets = runtime_assets(snapshot)
    frontend = prepare_frontend(snapshot)
    if not config.vision:
        frontend.pop("image", None)
    server_config = _server_config(identity=identity, config=config, pages=pages, state_rows=state_rows,
        snapshots=snapshots, frontend=frontend, assets=assets,
        model_contract=(prepare_contract(signatures, buffers, pool, vocabulary=vocabulary,
            frontend=FRONTEND, image_slots=config.image_concurrency, dspark=config.dspark)
            if selected is None else None))
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(rank=rank, world_size=shard.world_size, device=config.devices[rank],
        weights_bytes=weights.allocated_bytes, mapped_host_bytes=0, offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages, page_bytes=bytes_per_page, page_tokens=PAGE_TOKENS,
        kv_bytes=pages * bytes_per_page, kv_dtype="nvfp4_4o6k" if config.kv_cache_dtype == "nvfp4" else "float8_e4m3fn",
        operator_scratch_bytes=arena.nbytes, graph_buffer_bytes=0,
        private_buffer_bytes=0, graphs=len(graphs), prefill_capacities=prefills,
        free_device_bytes=free, total_device_bytes=total, allocated_tensor_bytes=torch.cuda.memory_allocated(device),
        reserved_tensor_bytes=torch.cuda.memory_reserved(device), headroom_bytes=config.headroom_bytes,
        tuning=tuning, compiled_decoder=config.compile_decoder,
        **_speculation_memory(config, shapes, packed_shapes))
    channels = tuple(dict.fromkeys(channel for channel in (collective, prefill_collective, vision_collective,
        vocabulary_collective, embedding_collective) if channel is not None))
    disposable = []
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        if hasattr(forward, "decoder"):
            disposable.append(forward.decoder.scratch_tensors())
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
        if getattr(forward, "context", None) is not None:
            disposable.append(forward.context.scratch_tensors())
        if hasattr(forward, "encoder"):
            disposable.append(forward.encoder.scratch_tensors())
    return PreparedModel(rebuild_weights=declare_weights(weights, components=("embedding", "norm", "head", "draft", "vision")),
        device=config.devices[rank], graphs=graphs, buffers=buffers, signatures={name: signatures[name] for name in graphs},
        max_active=config.max_active, grammar_delivery=grammar_delivery, session=session, server_config=server_config, memory_report=memory,
        forwards={name: compiled.get(name, forwards[name]) for name in graphs},
        export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges()),
        resources=(weights, pool, requests, inputs, admission, commands, completion, forwards, arena, session, compiled, stream, graph_pool, coordinator,
            vision_inputs, vision_prefill, vision_state, speculation, confidence, *channels), close_resources=channels)
