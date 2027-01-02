# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a single- or multi-rank Gemma 4 text and Assistant MTP graph catalog."""

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from ignition.components.capacity import (
    serving_modes,
    batch_capacities,
    prefill_capacities,
    request_capacity,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from hyperflare_recipes.components.mixed_batch import (
    PreparedMixedBatch,
    PreparedMixedGeneration,
    mixed_catalog_shapes,
    mixed_forward_inputs,
    mixed_graph_name,
    mixed_sample_rows,
    mixed_token_capacity,
    non_mixed_forward_inputs,
)
from hyperflare_recipes.components.packed_prefill import (
    packed_prefill_graph_name,
    packed_prefill_max_batch,
    packed_prefill_max_tokens,
    packed_prefill_shapes as _packed_prefill_shapes,
    require_packed_prefill_support,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from hyperflare_recipes.components.speculation import SpeculativeRngState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    one_shot_all_reduce_tokens,
)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.components.image_specs import gemma4_image_spec
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .audio import PreparedAudioEncoder
from .audio_state import (
    AudioInputs,
    AudioState,
    CombinedPrefillValidator,
    PrefillAudioInputs,
    PreparedAudioEncode,
)
from .frontend import chat_template_asset
from .config import AUDIO_MAX_TOKENS, PAGE_TOKENS
from .contract import VISION_FRONTEND, prepare as prepare_contract
from .decoder import PreparedDecoder, Scratch, SoftcappedResume
from .pool import ContinuationPool, continuation_layout, page_bytes, resolve_kv_dtype
from .speculative import PreparedContext, PreparedMixedRound, PreparedRound
from .vision import VISION_TOWER_REQUIREMENT, PreparedVision, VisionMetadata, VisionScratch
from .vision_state import FEATURES, PATCH_CAPACITIES, PreparedVisionGeneration, VisionInputs
from .weights import ModelWeights
from .recipe import Gemma4Parameters, RECIPE
from ignition.preparation.bootstrap import BasePreparationConfig


def _default_parameters() -> Gemma4Parameters:
    return replace(RECIPE.parameters, speculation=None)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Gemma4Parameters = field(default_factory=_default_parameters)
    device: int = 0
    devices: tuple[int, ...] | None = None
    hosts: tuple[str, ...] | None = None
    minimum_pages: int = 8
    hub_cache: Path | None = None
    draft_checkpoint: Path | str | None = None
    draft_is_embedded: bool = False
    draft_source: tuple[str, str] | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill.enabled

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=request_capacity(self.max_active),
            prefill_chunk_size=self.prefill_chunk_size,
        )

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def mixed_prefill(self) -> bool:
        return self.parameters.mixed_prefill is not None and self.parameters.mixed_prefill.enabled

    @property
    def mixed_shapes(self) -> tuple[tuple[bool, int, int, int], ...]:
        spec = self.parameters.speculation if self.draft_checkpoint is not None else None
        return mixed_catalog_shapes(
            self.parameters.mixed_prefill,
            max_concurrency=self.max_active,
            prefill_chunk=self.prefill_chunk_size,
            speculation=spec,
        )

    @property
    def mixed_max_tokens(self) -> int:
        return max((mixed_token_capacity(b, w, p) for _, b, w, p in self.mixed_shapes), default=0)

    @property
    def mixed_max_samples(self) -> int:
        return max((mixed_sample_rows(b, w) for _, b, w, _ in self.mixed_shapes), default=0)

    @property
    def kv_cache_dtype(self) -> str:
        return self.parameters.kv_cache_dtype.dtype

    @property
    def kv_dtype(self) -> torch.dtype:
        return resolve_kv_dtype(self.kv_cache_dtype)

    @property
    def audio_enabled(self) -> bool:
        return self.parameters.audio.enabled

    @property
    def speculative_shapes(self):
        return (
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if self.draft_checkpoint is not None
            else ()
        )

    @property
    def decode_tokens(self):
        return max((b * w for b, w in self.speculative_shapes), default=request_capacity(self.max_active))

    @property
    def token_capacity(self) -> int:
        return max(self.prefill_chunk_size, self.packed_prefill_max_tokens, self.decode_tokens, self.mixed_max_tokens)

    @property
    def all_reduce_tokens(self) -> int:
        packed_one_shot = max(
            (packed for _, _, packed in self.packed_prefill_shapes if not _uses_prefill_dma("packed_prefill", packed)),
            default=0,
        )
        mixed_one_shot = max(
            (
                mixed_token_capacity(b, w, p)
                for _, b, w, p in self.mixed_shapes
                if not _uses_prefill_dma("mixed", mixed_token_capacity(b, w, p), width=w)
            ),
            default=0,
        )
        return one_shot_all_reduce_tokens(
            decode_tokens=max(self.decode_tokens, request_capacity(self.max_active)),
            prefill_capacities=prefill_capacities(self.prefill_chunk_size),
            dma_threshold=DMA_PREFILL_TOKENS,
            prompt_logprobs=self.prompt_logprobs,
            extra_tokens=max(packed_one_shot, mixed_one_shot),
        )

    def __post_init__(self):
        if not isinstance(self.parameters, Gemma4Parameters):
            raise TypeError("Gemma 4 PreparationConfig requires Gemma4Parameters")
        resolve_kv_dtype(self.kv_cache_dtype)
        if self.draft_checkpoint is not None and self.parameters.speculation is None:
            raise ValueError("draft_checkpoint requires enabled speculation")
        if self.mtp_only and (self.draft_checkpoint is None
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        from ignition.planning import host_shape_error
        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error is not None:
            raise ValueError(error)
        if self.devices is not None:
            placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
            if (
                not isinstance(self.devices, tuple)
                or len(self.devices) not in (1, 2, 4)
                or len(set(placements)) != len(self.devices)
                or (
                    self.hosts is not None
                    and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                )
                or any(type(d) is not int or d < 0 for d in self.devices)
            ):
                raise ValueError("Gemma 4 requires one, two, or four distinct CUDA devices")
        elif self.hosts is not None:
            raise ValueError("ranks on separate hosts require their devices")
        request_capacity(self.max_active)
        if not self.speculative_widths or max(self.speculative_widths) > 8:
            raise ValueError("Gemma 4 Assistant supports at most seven draft tokens")
        if (
            self.speculative_fixed_width is not None
            and self.speculative_fixed_width not in self.speculative_widths
        ):
            raise ValueError("fixed verification width must belong to the captured widths")
        _ = self.speculative_shapes
        if not PAGE_TOKENS <= self.context <= 262144 or self.context % PAGE_TOKENS:
            raise ValueError("Gemma 4 context must be 128-aligned in [128,262144]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("Gemma 4 prefill chunk must be 128-aligned and fit the context")
        require_packed_prefill_support(self.packed_prefill)
        if type(self.minimum_pages) is not int or self.minimum_pages <= 0:
            raise ValueError("minimum page capacity must be a positive integer")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if type(self.image_concurrency) is not int or not 0 <= self.image_concurrency <= self.max_active:
            raise ValueError("Gemma 4 image concurrency must fit the active request capacity")

    @property
    def completion_token_capacity(self):
        return max((width for _, width in self.speculative_shapes), default=1)


def _uses_prefill_dma(kind: str, tokens: int, *, width: int = 1) -> bool:
    """Return True when a Gemma 4 graph routes its all-reduce through the single-host prefill DMA runtime."""
    return tokens >= DMA_PREFILL_TOKENS and (
        kind in ("prefill", "packed_prefill") or (kind == "mixed" and width == 1)
    )


def _graph_all_reduce_runtime(
    *,
    kind: str,
    tokens: int,
    collective,
    prefill_collective,
    width: int = 1,
):
    """Select the all-reduce runtime for a Gemma 4 graph from its kind, width, and token count."""
    return prefill_collective if _uses_prefill_dma(kind, tokens, width=width) else collective


def _collective_runtimes(
    config: PreparationConfig,
    group,
    device,
    *,
    coordinator,
    core_storage,
    hidden: int,
    local_vocab: int,
    world_size: int,
    sample_rows: int,
):
    """Allocate rank collectives, sizing single-host one-shot channels from actual callers."""
    if group is None:
        return None, None, None
    if coordinator is not None and coordinator.spans_hosts:
        gather_bytes = sample_rows * local_vocab * 2
        runtime = create_roce_runtime(
            group,
            device,
            max_tokens=config.decode_tokens,
            pipe_tokens=config.token_capacity,
            hidden_size=hidden,
            gather_bytes=gather_bytes,
            ring=config.roce_ring,
            ring_open=config.roce_chain,
            core_storage=core_storage,
        )
        return runtime, runtime, runtime
    ipc = None if core_storage is None else core_storage.peer_storage
    collective = create_all_reduce_runtime(
        group,
        device,
        max_tokens=config.all_reduce_tokens,
        hidden_size=hidden,
        ipc=ipc,
    )
    dma_candidates = (
        ("prefill", config.prefill_chunk_size, 1),
        ("packed_prefill", config.packed_prefill_max_tokens, 1),
        *(("mixed", mixed_token_capacity(b, w, p), w) for _, b, w, p in config.mixed_shapes),
    )
    dma_tokens = max(
        (graph_tokens for kind, graph_tokens, width in dma_candidates if _uses_prefill_dma(kind, graph_tokens, width=width)),
        default=0,
    )
    prefill_collective = (
        create_dma_all_reduce_runtime(
            group,
            device,
            max_tokens=dma_tokens,
            hidden_size=hidden,
            ipc=ipc,
        )
        if dma_tokens > 0
        else collective
    )
    vocabulary_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=sample_rows,
        columns=local_vocab * world_size,
        ipc=ipc,
    )
    return collective, prefill_collective, vocabulary_collective


def validate_nvfp4_readers(model, shard, *, prefill_tokens, widths):
    """Check the local GQA geometry of paged global layers against each b12x reader before allocating KV.

    Sliding-window layers read FP8 circular continuation rings, so only full-context layers read NVFP4 pages.
    """
    from b12x.attention import paged_decode, paged_nvfp4

    geometries = {
        (model.layer_head_dim(i), model.local_kv_heads(i, shard))
        for i in range(model.num_layers)
        if not model.is_sliding(i)
    }
    for dim, kv_heads in sorted(geometries):
        geometry = dict(num_q_heads=model.local_heads(shard), num_kv_heads=kv_heads,
                        head_dim_qk=dim, head_dim_vo=dim, page_size=PAGE_TOKENS,
                        window_left=-1, causal=True)
        if prefill_tokens and not paged_nvfp4.supports(
            kv_format="nvfp4_4o6k", max_q_per_req=prefill_tokens, **geometry
        ):
            raise ValueError(f"Gemma 4 requires b12x NVFP4 prefill/extend reads for D={dim}, {geometry}")
        for width in widths:
            if not paged_decode.supports(kv_dtype="nvfp4_4o6k", max_q_per_req=width, **geometry):
                raise ValueError(f"Gemma 4 requires b12x NVFP4 decode/verify reads for D={dim}, width={width}, {geometry}")


@with_autotune_effort
@torch.no_grad()
def prepare_rank(snapshot, config, *, rank=0, group=None, progress=None, core_storage=None):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, 1 if config.devices is None else len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("Gemma 4 tensor-parallel preparation requires an established control group")
    device_id = config.device if config.devices is None else config.devices[rank]
    device = torch.device("cuda", device_id)
    torch.cuda.set_device(device)
    kv_cache_dtype = config.kv_cache_dtype
    target_config = None
    if kv_cache_dtype == "nvfp4" or (config.draft_checkpoint is not None and config.draft_source is None):
        from .config import ModelConfig

        target_config = ModelConfig.load(snapshot)
    if kv_cache_dtype == "nvfp4":
        if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
            raise ValueError("Gemma 4 --kv-cache-dtype nvfp4 requires SM120 or SM121 GPUs")
        assert target_config is not None
        validate_nvfp4_readers(
            target_config, shard,
            prefill_tokens=config.prefill_chunk_size,
            widths=config.speculative_widths if config.draft_checkpoint is not None else (1,),
        )
    draft_checkpoint = None
    if config.draft_checkpoint is not None:
        from hyperflare_recipes.components.draft_snapshot import (
            SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            resolve_draft_snapshot,
        )
        from .config import ASSISTANT_REPOSITORIES, DRAFT_DIRECTORY, DraftConfig

        if config.draft_source is not None:
            repo, rev = config.draft_source
        else:
            assert target_config is not None
            repo, rev = ASSISTANT_REPOSITORIES[target_config.hidden]
        draft_checkpoint = resolve_draft_snapshot(
            config.draft_checkpoint,
            repository=repo,
            revision=rev,
            rank=rank,
            hosts=config.hosts,
            allow_patterns=SINGLE_FILE_DRAFT_ALLOW_PATTERNS,
            allow_sharded=True,
            local_subdir=snapshot / DRAFT_DIRECTORY,
            expect_local_subdir=config.draft_is_embedded,
        ).resolve()
        if kv_cache_dtype == "nvfp4":
            assert target_config is not None
            validate_nvfp4_readers(
                DraftConfig.load(draft_checkpoint, target_config),
                shard,
                prefill_tokens=0,
                widths=(1,),
            )
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    transient_weights = transient_storage_context(core_storage)
    with transient_weights:
        weights = ModelWeights.load(
            manifest,
            device,
            shard=shard,
            progress=progress,
            draft_checkpoint=draft_checkpoint,
            language_model_only=config.language_model_only or config.image_concurrency == 0,
            include_audio=config.audio_enabled,
        )
    if torch.cuda.get_device_properties(device).is_integrated:
        from ignition.preparation.host_memory import release_page_cache

        release_page_cache(manifest.shard_paths)
    if not (config.language_model_only or config.image_concurrency == 0) and weights.vision is None:
        raise ValueError(f"{VISION_TOWER_REQUIREMENT}; pass --language-model-only for text-only export")
    audio_weights = getattr(weights, "audio", None)
    if config.audio_enabled and audio_weights is None:
        raise ValueError(
            "Gemma 4 audio requires the 12-layer 1024-dim USM Conformer audio tower; "
            "pass --no-audio for text-only export"
        )
    if weights.vision is not None:
        needed = VISION_FRONTEND["image_tokens"]["span"]["max_tokens"]
        if config.prefill_chunk_size < needed:
            raise ValueError(f"Gemma 4 images need a prefill chunk of at least {needed} tokens")
    if audio_weights is not None and config.prefill_chunk_size < AUDIO_MAX_TOKENS:
        raise ValueError(f"Gemma 4 audio needs a prefill chunk of at least {AUDIO_MAX_TOKENS} tokens")
    drafting = weights.draft is not None
    if kv_cache_dtype != "fp8":
        weights = replace(weights, config=replace(weights.config, kv_cache_dtype=kv_cache_dtype))
    release_unused()
    effective_context = min(config.context, weights.config.text["max_position_embeddings"])
    effective_context = (effective_context // PAGE_TOKENS) * PAGE_TOKENS
    if config.prefill_chunk_size > effective_context:
        raise ValueError("Gemma 4 prefill chunk size exceeds the checkpoint's max_position_embeddings")
    kv_dtype = config.kv_dtype
    layout = continuation_layout(weights.config, shard, kv_dtype=kv_dtype)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if core_storage is None:
        snapshots = min(snapshots, 256)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete Gemma 4 continuation")
    slots, blocks = request_capacity(config.max_active), effective_context // PAGE_TOKENS
    tokens = config.token_capacity
    sample_rows = max(config.decode_tokens, config.packed_prefill_max_batch, config.mixed_max_samples)
    state_rows = slots + snapshots
    prep_pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    # Development serving keeps this bounded cache; exported cores size KV from the serving host's memory.
    pages = max(prep_pages, config.minimum_pages)
    initial_pages = prep_pages if core_storage is not None else pages
    bytes_per_page = page_bytes(weights.config, shard, kv_dtype=kv_dtype)
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(
            weights.config,
            state_rows + 1,
            initial_pages,
            device,
            shard=shard,
            kv_dtype=kv_dtype,
            storage=core_storage,
            maximum_pages=max(pages, total_memory // bytes_per_page),
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
        )
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots, mixed=config.mixed_prefill)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)
        mixed_completions = (completion.private(), completion.private()) if config.mixed_shapes else None
        coordinator = CollectivePreparation(group) if group is not None else None
        ipc = None if core_storage is None else core_storage.peer_storage
        local_vocab = weights.config.vocabulary_partition(shard)[2]
        collective, prefill_collective, vocabulary_collective = _collective_runtimes(
            config,
            group,
            device,
            coordinator=coordinator,
            core_storage=core_storage,
            hidden=weights.config.hidden,
            local_vocab=local_vocab,
            world_size=shard.world_size,
            sample_rows=sample_rows,
        )
        collectives = {
            "runtime": collective,
            "vocabulary_runtime": vocabulary_collective,
            "coordinator": coordinator,
        }
        identity_payload = {
            "architecture": weights.config.architecture,
            "config": weights.config.text,
            "draft": weights.config.draft.text if drafting else None,
            "vision": weights.vision is not None,
            "headers": [s.header_sha256 for s in manifest.shards],
            "world_size": shard.world_size,
            "sliding_storage": "circular",
            "contract": "gemma4.graph-inputs.v1",
        }
        if audio_weights is not None:
            identity_payload["audio"] = True
        if config.kv_cache_dtype != "fp8":
            identity_payload["kv_cache_dtype"] = config.kv_cache_dtype
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            tuning_replica=config.tuning_replica,
            device=device,
            checkpoint=identity,
            workload_schema="gemma4",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        register_benchmark_state(
            session,
            pool.reserved_backing,
            storage=pool.reserved_backing,
            restore=pool.clear_for_preparation,
        )
        examples = {}
        arena = ScratchArena(device)
        session.register_scratch(arena)
        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        vision_state = vision_inputs = vision_prefill = vision_scratch_pool = vision_scratch = None
        vision_owners = []
        if weights.vision is not None:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=VISION_FRONTEND["image_tokens"]["feature_token"],
                features=FEATURES,
                hidden=weights.config.hidden,
                image_slots=config.image_concurrency,
            )
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        audio_state = audio_inputs = audio_prefill = None
        audio_owners = []
        if audio_weights is not None:
            audio_inputs = AudioInputs.allocate(device)
            audio_prefill = PrefillAudioInputs.allocate(slots, device)
            audio_state = AudioState(
                inputs,
                audio_prefill,
                requests,
                audio_token_id=weights.config.audio_token_id,
                hidden=weights.config.hidden,
                feature_slots=slots,
            )
            buffers.update(audio_inputs.buffers(), **audio_prefill.buffers())
        speculation = None
        if drafting:
            speculation = SimpleNamespace(
                weights=weights,
                pool=pool,
                inputs=inputs,
                requests=requests,
                session=session,
                workspace=arena,
                collectives=collectives,
                examples=examples,
                completion=completion,
                frame=frame,
                sequence=sequence,
                rng=SpeculativeRngState.allocate(device, capacity=slots),
                offset=torch.zeros(slots, dtype=torch.int64, device=device),
                generation=torch.zeros(slots, dtype=torch.int64, device=device),
            )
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
    forwards, signatures = {}, {}
    prefill_sizes, batch_sizes = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    terminal_capacities = set(
        terminal_prefill_capacities(prefill_sizes, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
    )
    modes = serving_modes(drafting, config.mtp_only)
    count = (
        len(modes) * (
            prefill_graph_count(prefill_sizes, scoring, terminal=terminal_capacities)
            + len(config.packed_prefill_shapes)
            + 4 * len(batch_sizes)
        )
        + (len(batch_sizes) if False in modes else 0)
        + len(config.speculative_shapes)
        + len(config.mixed_shapes)
        + (len(PATCH_CAPACITIES) if weights.vision is not None else 0)
        + (1 if audio_weights is not None else 0)
    )
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens_count, fields, *, enabled=False, packed=0, prefill=0):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens_count,
                tuple(fields),
                speculation_enabled=enabled,
                prefill_capacity=prefill,
                packed_token_capacity=packed,
            )
            stage.update(advance=1)

        if weights.vision is not None:
            from transformers.models.gemma4.configuration_gemma4 import (
                Gemma4TextConfig,
                Gemma4VisionConfig,
            )
            from transformers.models.gemma4.modeling_gemma4 import (
                Gemma4MultimodalEmbedder,
                Gemma4VisionModel,
            )

            vision_scratch_pool = nullcontext() if core_storage is None else core_storage.scratch_pool()
            with vision_scratch_pool:
                vision_scratch = VisionScratch.allocate(
                    max(PATCH_CAPACITIES), device, text_hidden=weights.config.hidden,
                    vision_config=weights.config.vision_config,
                )
            vision_config = Gemma4VisionConfig.from_dict(weights.config.vision_config)
            text_config = Gemma4TextConfig.from_dict(weights.config.text)
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                template_scratch = vision_scratch.rows(capacity)
                with vision_scratch_pool:
                    template_metadata = VisionMetadata.allocate(capacity, device)
                with torch.device("meta"):
                    module = Gemma4VisionModel(vision_config)
                    embed = Gemma4MultimodalEmbedder(vision_config, text_config)
                module.eval().requires_grad_(False)
                embed.eval().requires_grad_(False)
                encoder = PreparedVision(
                    module,
                    embed,
                    template_scratch,
                    template_metadata,
                    weights.vision,
                    session=session,
                    name=name,
                    workspace=arena,
                ).functional(session=session)
                del template_scratch, template_metadata
                forward = PreparedVisionGeneration(
                    encoder, vision_inputs, vision_state, completion, frame, sequence
                )
                add(
                    name,
                    forward,
                    "vision",
                    1,
                    capacity,
                    (*vision_inputs.buffers(), "vision_feature_slot"),
                    enabled=None,
                )
                vision_owners.extend((encoder, forward))

        if audio_weights is not None:
            from transformers.models.gemma4.configuration_gemma4 import (
                Gemma4AudioConfig,
                Gemma4TextConfig,
            )
            from transformers.models.gemma4.modeling_gemma4 import (
                Gemma4AudioModel,
                Gemma4MultimodalEmbedder,
            )

            audio_cfg = Gemma4AudioConfig.from_dict(weights.config.audio_config)
            text_cfg = Gemma4TextConfig.from_dict(weights.config.text)
            with torch.device("meta"):
                audio_module = Gemma4AudioModel(audio_cfg)
                audio_embed = Gemma4MultimodalEmbedder(audio_cfg, text_cfg)
            audio_module.eval().requires_grad_(False)
            audio_embed.eval().requires_grad_(False)
            audio_encoder = PreparedAudioEncoder(audio_module, audio_embed, audio_weights, device=device)
            audio_forward = PreparedAudioEncode(
                audio_encoder, audio_inputs, audio_state, completion, frame, sequence
            )
            add(
                "audio_encode",
                audio_forward,
                "audio_encode",
                1,
                1,
                tuple(audio_inputs.buffers()),
                enabled=None,
            )
            audio_owners.extend((audio_encoder, audio_forward))

        forward_inputs = non_mixed_forward_inputs(inputs)
        mixed_inputs = mixed_forward_inputs(inputs)
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if drafting and not enabled else ""
            for kind, mode, sizes in prefill_modes(
                prefill_sizes, () if enabled else reversed(batch_sizes), scoring
            ):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        m = Metadata.allocate(capacity, rows, blocks, device)
                        scratch = Scratch.allocate(capacity, rows, weights.config, shard=shard, device=device, examples=examples)
                        decoder = PreparedDecoder(
                            mode_weights,
                            scratch,
                            m,
                            pool,
                            mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            runtime=_graph_all_reduce_runtime(kind=mode, tokens=capacity, collective=collective, prefill_collective=prefill_collective),
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator,
                            session=session,
                            name=name,
                            workspace=arena,
                            examples=examples,
                            sample=sample,
                            vision=vision_state,
                            audio=audio_state,
                        )
                        validate_prefill = None
                        if mode == "prefill":
                            if vision_state is not None and audio_state is not None:
                                validate_prefill = CombinedPrefillValidator(vision_state, audio_state)
                            elif vision_state is not None:
                                validate_prefill = vision_state.validate_prefill
                            elif audio_state is not None:
                                validate_prefill = audio_state.validate_prefill
                        batch = PreparedBatch(
                            inputs,
                            requests,
                            m,
                            mode=mode,
                            shard=weights.shard,
                            pool=pool,
                            validate_prefill=validate_prefill,
                        )
                        forward = PreparedGeneration(
                            decoder,
                            batch,
                            completion,
                            frame,
                            sequence,
                            runtime=collective,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".generation",
                            workspace=arena,
                            context_factory=PreparedContext if enabled else None,
                            sample=sample,
                            absorb_context=enabled,
                        )
                        fields = list(forward_inputs)
                        if mode == "prefill":
                            if vision_state is not None:
                                fields.extend(("vision_token_indices", "vision_feature_slot"))
                            if audio_state is not None:
                                fields.append("audio_feature_slots")
                        fields = tuple(fields)
                        add(
                            name,
                            forward,
                            graph_kind,
                            rows,
                            capacity if mode == "prefill" else 1,
                            fields,
                            enabled=enabled,
                        )
            for batch_rows, req_tokens, packed_tokens in config.packed_prefill_shapes:
                name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                m = Metadata.allocate(
                    packed_tokens,
                    batch_rows,
                    blocks,
                    device,
                    samples=batch_rows,
                    max_query_tokens=req_tokens,
                )
                scratch = Scratch.allocate(
                    packed_tokens,
                    batch_rows,
                    weights.config,
                    shard=shard,
                    device=device,
                    examples=examples,
                )
                decoder = PreparedDecoder(
                    mode_weights,
                    scratch,
                    m,
                    pool,
                    mode="prefill",
                    scoring=None,
                    runtime=_graph_all_reduce_runtime(kind="packed_prefill", tokens=packed_tokens, collective=collective, prefill_collective=prefill_collective),
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    workspace=arena,
                    examples=examples,
                    sample=True,
                )
                batch = PreparedBatch(inputs, requests, m, mode="prefill", shard=weights.shard, pool=pool)
                forward = PreparedGeneration(
                    decoder,
                    batch,
                    completion,
                    frame,
                    sequence,
                    runtime=collective,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".generation",
                    workspace=arena,
                    context_factory=PreparedContext if enabled else None,
                    sample=True,
                    absorb_context=enabled,
                )
                add(
                    name,
                    forward,
                    "terminal_prefill",
                    batch_rows,
                    req_tokens,
                    forward_inputs,
                    enabled=enabled,
                    packed=packed_tokens,
                )
        if speculation is not None:
            for batch, width in sorted(config.speculative_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                name = f"speculative{batch}x{width}"
                forward = PreparedRound(speculation, batch, width, name)
                forward.prepare()
                add(name, forward, "speculative", batch, width, forward_inputs, enabled=True)
        for enabled, batch_rows, width, prefill_tokens in sorted(
            config.mixed_shapes,
            key=lambda shape: (mixed_token_capacity(shape[1], shape[2], shape[3]), shape[1], shape[2]),
            reverse=True,
        ):
            suffix = "-no-mtp" if drafting and not enabled else ""
            name = mixed_graph_name(batch_rows, width, prefill_tokens, suffix=suffix)
            prompt_completion, decode_completion = mixed_completions
            if width == 1:
                mode_weights = weights if enabled else replace(weights, draft=None)
                mixed_tokens = mixed_token_capacity(batch_rows, width, prefill_tokens)
                sample_count = mixed_sample_rows(batch_rows, width)
                m = Metadata.allocate(
                    mixed_tokens,
                    batch_rows,
                    blocks,
                    device,
                    samples=sample_count,
                    max_query_tokens=max(prefill_tokens, width),
                    mixed_decode_width=width,
                )
                scratch = Scratch.allocate(
                    mixed_tokens,
                    sample_count,
                    weights.config,
                    shard=shard,
                    device=device,
                    examples=examples,
                )
                decoder = PreparedDecoder(
                    mode_weights,
                    scratch,
                    m,
                    pool,
                    mode="extend",
                    scoring=None,
                    runtime=_graph_all_reduce_runtime(kind="mixed", tokens=mixed_tokens, width=1, collective=collective, prefill_collective=prefill_collective),
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    workspace=arena,
                    examples=examples,
                    sample=True,
                )
                mixed_batch = PreparedMixedBatch(
                    inputs,
                    requests,
                    batch=batch_rows,
                    width=1,
                    prefill=prefill_tokens,
                    blocks=blocks,
                    shard=weights.shard,
                    pool=pool,
                    build_partitions=False,
                )
                forward = PreparedMixedGeneration(
                    decoder,
                    mixed_batch,
                    completion,
                    prompt_completion,
                    decode_completion,
                    frame,
                    sequence,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".generation",
                    save_last_hidden=True,
                    pass_partitions=False,
                )
            else:
                forward = PreparedMixedRound(
                    speculation,
                    batch_rows,
                    width,
                    prefill_tokens,
                    name,
                    prompt_completion=prompt_completion,
                    decode_completion=decode_completion,
                )
                forward.prepare()
            add(
                name,
                forward,
                "mixed",
                batch_rows,
                width,
                mixed_inputs,
                enabled=enabled,
                prefill=prefill_tokens,
            )
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if drafting and not enabled else ""
            for capacity in reversed(batch_sizes):
                name = f"resume{capacity}" + suffix
                forward = SoftcappedResume(
                    mode_weights,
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
                    activation_mode="auto",
                    softcap=weights.config.final_logit_softcapping,
                    workspace=arena,
                )
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(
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
                        name=name,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                        )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)
    del m, scratch
    transient_tune = transient_storage_context(core_storage)
    with phase(progress, "Prepare and tune kernels") as stage, transient_tune:
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
    examples.clear()
    if speculation is not None:
        del speculation.examples
    del examples
    vision_scratch = None
    if core_storage is not None and vision_scratch_pool is not None:
        vision_scratch_pool.retire()
    arena.release_preparation()
    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

    def materialize():
        if core_storage is not None:
            if pages > initial_pages:
                core_storage.grow("KV_PAGES", pages)
                pool.memory_capacity[1] = pages
        pool.clear_for_preparation()

    from hyperflare_recipes.components.pdl_compile import pdl_compile_options

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=collective,
        coordinator=coordinator,
        compile_decoder=config.compile_decoder,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
        compile_options=pdl_compile_options(device),
        compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "mixed", "init", "restore", "snapshot", "vision"),
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)
    assets = {
        "tokenizer": verified_file_asset(snapshot / "tokenizer.json"),
        "chat_template": chat_template_asset(weights.config.hidden, cache_dir=config.hub_cache),
    }
    raw_eos = []
    gen_path = snapshot / "generation_config.json"
    if gen_path.is_file():
        gen_eos = json.loads(gen_path.read_text()).get("eos_token_id")
        if gen_eos is not None:
            raw_eos.extend(gen_eos if isinstance(gen_eos, list) else [gen_eos])
    text_eos = weights.config.text.get("eos_token_id")
    if text_eos is not None:
        raw_eos.extend(text_eos if isinstance(text_eos, list) else [text_eos])
    tokenizer = json.loads((snapshot / "tokenizer_config.json").read_text())
    eos_text = tokenizer["eos_token"]
    if isinstance(eos_text, dict):
        eos_text = eos_text["content"]
    from tokenizers import Tokenizer

    tokenizer_eos = Tokenizer.from_file(str(snapshot / "tokenizer.json")).token_to_id(eos_text)
    if tokenizer_eos is not None:
        raw_eos.append(tokenizer_eos)
    eos_ids = list(dict.fromkeys(raw_eos))
    server_config = dict(
        identity=identity,
        model_id=snapshot.name,
        max_sequence_tokens=effective_context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=prepare_frontend(
            snapshot,
            eos_token_ids=eos_ids,
            image_spec=gemma4_image_spec(snapshot) if vision_state is not None else None,
        ),
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=vocabulary,
            world_size=shard.world_size,
            mtp=drafting,
            vision=vision_state is not None,
            image_slots=config.image_concurrency,
            audio=audio_state is not None,
            audio_slots=slots if audio_state is not None else 0,
            config=weights.config,
        ),
    )
    if drafting:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=rank,
        world_size=shard.world_size,
        device=device_id,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0,
        offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages,
        page_bytes=bytes_per_page,
        page_tokens=PAGE_TOKENS,
        kv_dtype={"nvfp4": "nvfp4_4o6k", "bf16": "bfloat16", "fp8": "float8_e4m3fn"}[kv_cache_dtype],
        kv_bytes=pages * bytes_per_page,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
    )
    if drafting:
        memory.update(
            speculative_shapes=config.speculative_shapes,
            speculative_token_capacity=server_config["speculative_token_capacity"],
        )
    if scoring is not None:
        memory.update(scoring.memory_report())
    seen_ids = set()
    close_resources = []
    for res in (scoring, prefill_collective, vocabulary_collective, collective):
        if res is not None and id(res) not in seen_ids:
            seen_ids.add(id(res))
            close_resources.append(res)
    return PreparedModel(
        rebuild_weights=declare_weights(
            weights,
            components=("embedding", "norm", "head", "ple", "draft", "vision", "audio"),
            aliases=(("weights.head", "weights.embedding"),) if weights.head is weights.embedding else (),
        ),
        device=device_id,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=tuple(close_resources),
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *storage_ranges([
                arena.tensor,
                *(() if vision_state is None else (
                    vision_state.arena, vision_state.generation, vision_state.count
                )),
                *(() if audio_state is None else audio_state.zero_tensors()),
            ]),
            *completion.zero_ranges(),
        ),
        resources=(
            scoring,
            weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            collective,
            prefill_collective,
            vocabulary_collective,
            speculation,
            vision_state,
            vision_inputs,
            vision_prefill,
            vision_owners,
            vision_scratch_pool,
            audio_state,
            audio_inputs,
            audio_prefill,
            audio_owners,
        ),
    )


def prepare(snapshot, config, *, progress=None, core_storage):
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
