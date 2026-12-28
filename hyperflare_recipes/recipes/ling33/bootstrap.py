# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a Ling-3.3-flash tensor-parallel (+ optional DCP) rank for Helios serving."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

from hyperflare_recipes.components.capture_cleanup import (
    reset_failed_preparation_graphs,
)
from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    PreparedAllReduce,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_prefill_dma_all_reduce_runtime,
    one_shot_all_reduce_tokens,
    prepare_sampling_broadcast,
)
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from hyperflare_recipes.components.grammar_delivery import (
    attach_recipe_grammar_delivery,
)
from hyperflare_recipes.components.head_exchange import create_head_exchange, pack_width
from hyperflare_recipes.components.paged_batch import (
    BatchInputs,
    Metadata as BatchMetadata,
    PreparedBatch,
)
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from hyperflare_recipes.components.weights import transient_storage_context
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
)
from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
from ignition.components.grammar_delivery import (
    publish_single_token_grammar_proposals,
)
from ignition.components.sampling import (
    AdmissionBuffers,
    DeviceRequestState,
    PreparedSampling,
)
from ignition.components.state import save_hidden
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards, reset_captured_graphs
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import (
    RecordedPreparationSession,
    with_autotune_effort,
)
from ignition.preparation.virtual_storage import VirtualStorage
from ignition.progress import phase

from .config import Ling33Config
from .contract import prepare as prepare_contract
from .dcp import PAGE_RECORDS, ContextParallel, ContextShards
from .decoder import PreparedLingDecoder
from .frontend import chat_template_asset
from .kda import KDAMetadata
from .pool import Ling33Pool, continuation_layout, page_bytes
from .recipe import RECIPE, SUPPORTED_CAPABILITIES, Ling33Parameters
from .state import StepMetadata, shared_decl
from .weights import Ling33WeightLoader

PreparedRank = PreparedModel
_KV_ALLOCATION_MARGIN = 64 << 20


def _default_parameters() -> Ling33Parameters:
    return RECIPE.parameters


def _flatten_collectives(*collectives) -> tuple:
    unique = []
    seen: set[int] = set()
    for item in collectives:
        if item is None:
            continue
        entries = item.items if isinstance(item, _CaptureCollectives) else (item,)
        for entry in entries:
            if id(entry) not in seen:
                seen.add(id(entry))
                unique.append(entry)
    return tuple(unique)


class _CaptureCollectives:
    """Combine multiple collective runtimes into one capture/warmup handle for ``capture_forwards``."""

    def __init__(self, *collectives) -> None:
        self.items = _flatten_collectives(*collectives)

    def warmup(self, stream=None) -> None:
        for item in self.items:
            fn = getattr(item, "warmup", None)
            if callable(fn):
                fn(stream) if stream is not None else fn()

    def begin_capture(self, stream=None) -> None:
        for item in self.items:
            fn = getattr(item, "begin_capture", None)
            if callable(fn):
                fn(stream) if stream is not None else fn()

    def end_capture(self, stream=None) -> None:
        for item in self.items:
            fn = getattr(item, "end_capture", None)
            if callable(fn):
                fn(stream) if stream is not None else fn()

    def __getattr__(self, name: str):
        for item in self.items:
            if hasattr(item, name):
                return getattr(item, name)
        raise AttributeError(name)


def _combine_capture_collectives(*collectives):
    unique = _flatten_collectives(*collectives)
    if not unique:
        return None
    if len(unique) == 1:
        return unique[0]
    return _CaptureCollectives(*unique)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation configuration for one Ling-3.3-flash rank group."""

    parameters: Ling33Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1, 2, 3)
    hosts: tuple[str, ...] | None = None
    context: int = 1_048_576
    pages: int | None = None
    minimum_pages: int | None = None
    chat_template: dict | None = None

    @property
    def dcp_size(self) -> int:
        return self.parameters.effective_dcp_size(len(self.devices))

    @property
    def page_tokens(self) -> int:
        return PAGE_RECORDS * self.dcp_size

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def token_capacity(self) -> int:
        return max(self.prefill_chunk_size, self.request_capacity)

    @property
    def preparation_pages(self) -> int:
        if self.pages is not None:
            return self.pages
        return max(
            self.prefill_chunk_size // self.page_tokens + 2 * self.request_capacity,
            4,
        )

    @property
    def completion_token_capacity(self) -> int:
        return 1

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return False

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int], ...]:
        return ()

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Ling33Parameters):
            raise TypeError(
                "Ling-3.3-flash PreparationConfig requires Ling33Parameters"
            )


def _dedupe_close_resources(*resources) -> tuple[object, ...]:
    seen: set[int] = set()
    ordered: list[object] = []
    for res in resources:
        if res is None or not callable(getattr(res, "close", None)) or id(res) in seen:
            continue
        seen.add(id(res))
        ordered.append(res)
    return tuple(ordered)


@dataclass
class _RankPreparation:
    trials: dict = field(default_factory=dict)
    serving: dict = field(default_factory=dict)
    session: RecordedPreparationSession | None = None
    grammar_delivery: object | None = None


@contextmanager
def _close_failed_preparation(*, device, rank_resources):
    rank = _RankPreparation()
    try:
        yield rank
    except BaseException:
        graphs = (*rank.trials.values(), *rank.serving.values())
        owners = _dedupe_close_resources(
            rank.session, *rank_resources(), rank.grammar_delivery
        )
        reset_failed_preparation_graphs(graphs, device=device, owners=owners)
        for owner in owners:
            close = getattr(owner, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        raise


def _needs_token_block_table(mode: str, rows: int) -> bool:
    """Only multi-row decode needs a left-packed per-token page table copy."""
    return mode == "decode" and rows > 1


def _bind_step_metadata(
    meta: BatchMetadata,
    kda_meta: KDAMetadata,
    step_meta: StepMetadata,
    *,
    mode: str,
) -> None:
    """Copy ``BatchMetadata`` produced by ``PreparedBatch.begin`` into Ling-3.3 KDA and CSA/MLA views."""
    seqs = int(kda_meta.query_start_loc.numel()) - 1
    tokens = int(step_meta.positions.numel())
    rows = meta.state_rows[:seqs]
    starts = meta.starts[:seqs]
    active = meta.lengths[:seqs] > 0

    kda_meta.query_start_loc.copy_(meta.query_start_loc[: seqs + 1])
    kda_meta.convolution_slots.copy_(torch.where(active, rows, -1))
    kda_meta.fresh.copy_(active & (starts == 0))
    if mode == "prefill":
        kda_meta.initial_state_indices.copy_(
            torch.where(active & (starts > 0), rows, 0)
        )
        kda_meta.final_state_indices.copy_(torch.where(active, rows, 0))
    else:
        kda_meta.state_indices[:, 0].copy_(torch.where(active, rows, 0))
    kda_meta.accepted_tokens.fill_(1)
    kda_meta.num_seqs.copy_(meta.live_counts[1:2])
    kda_meta.num_tokens.copy_(meta.live_counts[0:1])

    step_meta.positions.copy_(meta.positions[:tokens])
    step_meta.requests.copy_(meta.requests[:tokens].to(torch.int32))
    step_meta.state_slots.copy_(torch.where(active, rows, 0))
    step_meta.query_start_loc.copy_(meta.query_start_loc[: seqs + 1])
    step_meta.block_table.copy_(meta.page_table[:seqs])
    if step_meta.token_block_table is not None:
        step_meta.token_block_table.copy_(meta.token_page_table[:tokens])
    step_meta.live_tokens.copy_(meta.live_counts[0:1])
    step_meta.live_sequences.copy_(meta.live_counts[1:2])


class _PreparedTextStep:
    """One captured Ling-3.3-flash prefill, scored_prefill, or decode step wired to ``PreparedBatch`` & ``PreparedSampling``."""

    def __init__(
        self,
        mode: str,
        rows: int,
        tokens: int,
        decoder: PreparedLingDecoder,
        batch: PreparedBatch,
        kda_meta: KDAMetadata,
        step_meta: StepMetadata,
        pool: Ling33Pool,
        records: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        sample: bool,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        scoring: PromptScoring | None = None,
        workspace: ScratchArena | None = None,
    ) -> None:
        self.mode = mode
        self.rows = rows
        self.tokens = tokens
        self.decoder = decoder
        self.batch = batch
        self.kda_meta = kda_meta
        self.step_meta = step_meta
        self.pool = pool
        self.sample = bool(sample)
        self.sequence = sequence

        self.validation = PreparedAllReduce(
            batch.validation_input,
            batch.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        ).functional(session=session)

        vocab = decoder.config.vocab_size
        self.logits_decl = shared_decl(
            session,
            "step.logits",
            (rows, vocab),
            torch.bfloat16,
            pool.backing.device,
        )
        b = batch.inputs
        self.completion = PreparedSampling(
            self.logits_decl,
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            records,
            frame,
            sequence,
            sample_enabled=b.sample_enabled[:rows],
            grammar_delivery=None if self.sample else False,
        )
        self.completion.prepare()
        if self.sample and vocabulary_runtime is not None:
            prepare_sampling_broadcast(
                self.completion,
                runtime=vocabulary_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.sampling",
            )
        self.completion.functional(session=session)
        self.batch.functional()
        gd = getattr(batch.requests, "grammar_delivery", None) if self.sample else None
        self._grammar_delivery = gd
        self.compilation_variant = (
            ("sample.g" if gd is not None else "sample") if self.sample else "record"
        )

        self.prompt_scorer = None
        if scoring is not None:
            score_decl = shared_decl(
                session,
                "step.score_in",
                (tokens, decoder.config.hidden_size),
                torch.bfloat16,
                pool.backing.device,
            )
            self.prompt_scorer = scoring.prepare(
                score_decl,
                decoder.weights.head,
                vocabulary=vocab,
                valid_vocabulary=vocab,
                session=session,
                coordinator=coordinator,
                name=f"{name}.prompt_logprobs",
                workspace=workspace,
            )

    def __call__(self) -> None:
        validation, present = self.batch.validate()
        totals = self.validation(validation)
        meta = self.batch.begin(totals, present=present)
        if self.sample:
            b = self.batch.inputs
            publish_single_token_grammar_proposals(
                self.batch.requests,
                b.row_slot_ids[: self.rows],
                b.row_generations[: self.rows],
                b.live_rows,
                self.sequence,
                grammar_delivery=self._grammar_delivery,
            )
        _bind_step_metadata(meta, self.kda_meta, self.step_meta, mode=self.mode)
        token_ids = meta.token_ids[: self.tokens]
        inputs_embeds = torch.nn.functional.embedding(
            token_ids.long(), self.decoder.weights.embedding
        )
        normed = self.decoder.forward_hidden(
            inputs_embeds, self.kda_meta, self.step_meta
        )
        if self.prompt_scorer is not None:
            self.prompt_scorer(normed)
        sample_idx = meta.sample_indices[: self.rows].clamp(0, self.tokens - 1)
        sampled_hidden = normed.index_select(0, sample_idx)
        live_mask = meta.lengths[: self.rows] > 0
        state_rows = meta.state_rows[: self.rows]
        save_hidden(
            sampled_hidden,
            self.pool.last_hidden,
            state_rows,
            live_mask,
        )
        if self.sample:
            logits = self.decoder.project_logits(sampled_hidden)
            self.batch.finish(meta)
            self.completion.run(logits)
        else:
            self.batch.finish(meta)
            self.completion.record_completion()


@dataclass(frozen=True)
class _RankCollectives:
    """Initialized TP, vocabulary, and optional DCP collectives for one rank."""

    coordinator: object | None = None
    collective: object | None = None
    prefill_collective: object | None = None
    vocabulary_collective: object | None = None
    dcp_heads: object | None = None
    dcp_candidates: object | None = None
    dcp_roce: object | None = None
    dcp_groups: tuple = ()
    dcp_ctx: ContextParallel | None = None


def _init_collectives_and_dcp(
    cfg: Ling33Config,
    config: PreparationConfig,
    *,
    rank: int,
    world_size: int,
    dcp_size: int,
    local_vocab: int,
    group,
    device: torch.device,
    core_storage=None,
) -> _RankCollectives:
    """Initialize TP and optional DCP collectives (PCIe or RoCE, including hybrid TP/DCP subgroups)."""
    coordinator = None
    collective = None
    prefill_collective = None
    vocabulary_collective = None
    dcp_heads = None
    dcp_candidates = None
    dcp_roce = None
    dcp_groups: tuple = ()
    dcp_ctx: ContextParallel | None = None

    sample_rows = config.request_capacity
    peer_ipc = None if core_storage is None else core_storage.peer_storage

    h_local = cfg.num_attention_heads // world_size
    q_abs_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
    pool_topk = cfg.index_topk // cfg.index_compress_ratio
    # Packed FP32 (score, global_pool_id) -> float32[rows, 2 * pool_topk] = 4 * pool_topk BF16 columns per rank.
    cand_cols = pool_topk * 4
    dcp_gather_bytes = (
        config.token_capacity
        * max(
            h_local * q_abs_dim * 2,
            cand_cols * 2,
            pack_width(dcp_size, h_local * dcp_size, cfg.kv_lora_rank) * 2,
        )
        if dcp_size > 1
        else 0
    )

    dcp_subgroup_remote = False
    if world_size > 1:
        coordinator = CollectivePreparation(group)
        if dcp_size > 1:
            hosts = getattr(coordinator, "hosts", None)
            if hosts is not None and len(hosts) == world_size:
                # If any DCP subgroup spans hosts, every rank routes DCP gathers
                # synchronously over the single world RoCE transport (a rank
                # exports at most one RoCE transport).
                dcp_subgroup_remote = any(
                    len({hosts[r] for r in range(start, start + dcp_size)}) > 1
                    for start in range(0, world_size, dcp_size)
                )
            else:
                dcp_subgroup_remote = bool(coordinator.spans_hosts)
        if coordinator.spans_hosts:
            vocab_gather_bytes = sample_rows * local_vocab * 2
            gather_bytes = (
                max(vocab_gather_bytes, dcp_gather_bytes)
                if dcp_subgroup_remote
                else vocab_gather_bytes
            )
            collective = prefill_collective = vocabulary_collective = (
                create_roce_runtime(
                    group,
                    device,
                    max_tokens=sample_rows,
                    pipe_tokens=config.token_capacity,
                    hidden_size=cfg.hidden_size,
                    gather_bytes=gather_bytes,
                    ring=config.roce_ring,
                    ring_open=config.roce_chain,
                    core_storage=core_storage,
                )
            )
        else:
            if config.prefill_chunk_size >= DMA_PREFILL_TOKENS:
                prefill_collective = create_prefill_dma_all_reduce_runtime(
                    group,
                    device,
                    max_tokens=config.prefill_chunk_size,
                    hidden_size=cfg.hidden_size,
                    ipc=peer_ipc,
                )
            ar_tokens = (
                one_shot_all_reduce_tokens(
                    decode_tokens=sample_rows,
                    prefill_capacities=config.prefill_capacities,
                    dma_threshold=DMA_PREFILL_TOKENS,
                    prompt_logprobs=config.prompt_logprobs,
                )
                if prefill_collective is not None
                else config.token_capacity
            )
            collective = create_all_reduce_runtime(
                group,
                device,
                max_tokens=ar_tokens,
                hidden_size=cfg.hidden_size,
                ipc=peer_ipc,
            )
            vocabulary_collective = create_all_gather_runtime(
                group,
                device,
                max_rows=sample_rows,
                columns=local_vocab * world_size,
                ipc=peer_ipc,
            )

    if dcp_size > 1:
        dcp_group = group
        dcp_rank = rank % dcp_size if dcp_size < world_size else rank
        dcp_ipc = peer_ipc
        dcp_start = (rank // dcp_size) * dcp_size
        remote = dcp_subgroup_remote
        subgroup_ranks = None
        if remote:
            if collective is None:
                raise RuntimeError(
                    "multi-host DCP requires an active world RoCE transport"
                )
            # Route all multi-host DCP gathers (both full-world and subgroup)
            # over the single world RoCE transport.
            dcp_roce = collective
            dcp_heads = dcp_roce
            dcp_candidates = dcp_roce
            if dcp_size < world_size:
                subgroup_ranks = persistent_copy(
                    torch.arange(
                        dcp_start,
                        dcp_start + dcp_size,
                        dtype=torch.int64,
                        device=device,
                    )
                )
        else:
            if dcp_size < world_size:
                # Create contiguous intra-host DCP subgroups in identical order across every rank.
                backend = dist.get_backend(group)
                dcp_groups = tuple(
                    dist.new_group(
                        ranks=list(range(start, start + dcp_size)),
                        backend=backend,
                    )
                    for start in range(0, world_size, dcp_size)
                )
                for start, subgroup in zip(
                    range(0, world_size, dcp_size), dcp_groups, strict=True
                ):
                    assert coordinator is not None
                    coordinator.register_group(
                        tuple(range(start, start + dcp_size)), subgroup
                    )
                dcp_group = dcp_groups[rank // dcp_size]
                if dcp_ipc is not None:
                    dcp_ipc = dcp_ipc.for_group(dcp_group)
            dcp_heads = create_head_exchange(
                dcp_group,
                device,
                max_rows=config.token_capacity,
                heads=h_local * dcp_size,
                head_dim=cfg.kv_lora_rank,
                query_head_dim=q_abs_dim,
                ipc=dcp_ipc,
            )
            dcp_candidates = create_all_gather_runtime(
                dcp_group,
                device,
                max_rows=config.token_capacity,
                columns=cand_cols * dcp_size,
                ipc=dcp_ipc,
            )
        dcp_ctx = ContextParallel(
            shards=ContextShards.on(dcp_rank, dcp_size, device),
            heads=dcp_heads,
            candidates=dcp_candidates,
            coordinator=coordinator,
            remote=remote,
            subgroup_ranks=subgroup_ranks,
        )

    return _RankCollectives(
        coordinator=coordinator,
        collective=collective,
        prefill_collective=prefill_collective,
        vocabulary_collective=vocabulary_collective,
        dcp_heads=dcp_heads,
        dcp_candidates=dcp_candidates,
        dcp_roce=dcp_roce,
        dcp_groups=dcp_groups,
        dcp_ctx=dcp_ctx,
    )


def _virtual_extent_limits(
    total_device_bytes: int,
    *,
    per_page_bytes: int,
    row_bytes: int,
    initial_pages: int,
    state_rows: int,
    explicit_pages: int | None,
    group,
) -> tuple[int, int]:
    """Compute host-memory-sized virtual extent upper bounds for KV pages and continuation rows."""
    max_pages = minimum_across_ranks(
        total_device_bytes // max(per_page_bytes, 1), group
    )
    if explicit_pages is not None:
        max_pages = max(max_pages, explicit_pages)
    max_pages = max(max_pages, initial_pages)
    max_rows = minimum_across_ranks(total_device_bytes // max(row_bytes, 1), group)
    max_rows = max(max_rows, state_rows + 1)
    return max_pages, max_rows


@torch.no_grad()
@with_autotune_effort
def prepare_rank(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    rank: int,
    group,
    progress=None,
    core_storage=None,
) -> PreparedRank:
    """Load, tune, capture, and return a complete ``PreparedModel`` for one Ling-3.3-flash rank."""
    snapshot = Path(snapshot).expanduser().absolute()
    cfg = Ling33Config.load(snapshot)
    world_size = len(config.devices)
    shard = TensorParallelShard(rank, world_size)
    device = torch.device(f"cuda:{config.devices[rank]}")
    torch.cuda.set_device(device)
    capability = torch.cuda.get_device_capability(device)
    if capability not in SUPPORTED_CAPABILITIES:
        raise ValueError(
            "Ling-3.3-flash requires SM120/SM121 (Blackwell) GPUs for native "
            f"Block-FP8 MoE kernels; got sm_{capability[0]}{capability[1]}"
        )
    dcp_size = config.dcp_size
    page_tokens = config.page_tokens

    coordinator = None
    collective = None
    prefill_collective = None
    vocabulary_collective = None
    dcp_heads = None
    dcp_candidates = None
    dcp_roce = None
    scoring: PromptScoring | None = None
    virtual_pages: VirtualStorage | None = None
    dcp_groups: tuple = ()

    def rank_resources():
        return (
            coordinator,
            collective,
            prefill_collective,
            vocabulary_collective,
            dcp_heads,
            dcp_candidates,
            dcp_roce,
            scoring,
            virtual_pages,
        )

    with _close_failed_preparation(
        device=device, rank_resources=rank_resources
    ) as preparation:
        with phase(progress, "Load Ling-3.3-flash weights"):
            loader = Ling33WeightLoader(
                snapshot,
                cfg,
                shard,
                device,
            )
            weights = loader.load(progress=progress)

        # Native loading sizes a core's continuation rows and KV pages from the serving host's
        # memory within their virtual extents. A core backs only preparation rows and pages.
        row_bytes = continuation_layout(
            cfg.layer_types,
            world_size,
            num_heads=cfg.num_attention_heads,
            head_dim=cfg.head_dim,
            hidden_size=cfg.hidden_size,
        ).row_bytes
        snapshots = (
            1
            if core_storage is not None
            else max(
                1,
                int(getattr(config, "snapshot_budget_bytes", 0) or 0)
                // max(row_bytes, 1),
            )
        )
        state_rows = config.request_capacity + snapshots
        initial_pages = config.preparation_pages
        per_page_bytes = page_bytes(cfg.layer_types)
        total_device_bytes = torch.cuda.mem_get_info(device)[1]
        max_cache_pages, max_state_rows = _virtual_extent_limits(
            total_device_bytes,
            per_page_bytes=per_page_bytes,
            row_bytes=row_bytes,
            initial_pages=initial_pages,
            state_rows=state_rows,
            explicit_pages=config.pages,
            group=group,
        )
        if core_storage is None:
            virtual_pages = VirtualStorage(device)
        pool = Ling33Pool.allocate(
            cfg.layer_types,
            world_size,
            slots=state_rows + 1,
            pages=initial_pages,
            device=device,
            num_heads=cfg.num_attention_heads,
            head_dim=cfg.head_dim,
            hidden_size=cfg.hidden_size,
            storage=core_storage,
            maximum_pages=max_cache_pages,
            maximum_rows=max_state_rows if core_storage is not None else None,
            virtual=virtual_pages,
        )

        # Initialize TP and optional DCP collectives (including hybrid TP/DCP subgroups & RoCE).
        rank_coll = _init_collectives_and_dcp(
            cfg,
            config,
            rank=rank,
            world_size=world_size,
            dcp_size=dcp_size,
            local_vocab=int(weights.head.shape[0]),
            group=group,
            device=device,
            core_storage=core_storage,
        )
        coordinator = rank_coll.coordinator
        collective = rank_coll.collective
        prefill_collective = rank_coll.prefill_collective
        vocabulary_collective = rank_coll.vocabulary_collective
        dcp_heads = rank_coll.dcp_heads
        dcp_candidates = rank_coll.dcp_candidates
        dcp_roce = rank_coll.dcp_roce
        dcp_groups = rank_coll.dcp_groups
        dcp_ctx = rank_coll.dcp_ctx

        # Build preparation session with exact Ignition/glm54 kwargs (reusing loader.manifest).
        manifest = loader.manifest
        tuning_payload = {
            "recipe": "ling33",
            "world_size": world_size,
            "dcp_size": dcp_size,
            "prefill_chunk": config.prefill_chunk_size,
            "max_active": config.max_active,
            "shards": [s.header_sha256 for s in manifest.shards],
        }
        forward_namespace = {
            "recipe": "ling33",
            "world_size": world_size,
            "dcp_size": dcp_size,
        }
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
            workload_schema="ling33-hybrid-kda-csa-v1",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        preparation.session = session
        session.__enter__()
        register_benchmark_state(
            session,
            pool.reserved_backing,
            storage=pool.reserved_backing,
            restore=pool.clear_for_preparation,
        )

        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)

        # Allocate runtime request, batch, admission, command, completion, and optional scoring buffers.
        slots = config.request_capacity
        blocks = max(1, (config.context + page_tokens - 1) // page_tokens)
        requests = DeviceRequestState.allocate(
            device, vocab_size=cfg.vocab_size, capacity=slots
        )
        inputs = BatchInputs.allocate(
            config.token_capacity,
            blocks,
            device,
            capacity=slots,
            steering=False,
        )
        admission = AdmissionBuffers.allocate(
            device, vocab_size=cfg.vocab_size, capacity=slots
        )
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
            device=device,
        )
        preparation.grammar_delivery = attach_recipe_grammar_delivery(
            requests,
            config,
            completion,
            frame=frame,
            shard=shard,
        )

        buffers: dict[str, torch.Tensor] = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{
                name: getattr(admission, name)
                for name in admission.__dataclass_fields__
            },
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
            **pool.pages,
        )

        peer_ipc_scoring = None if core_storage is None else core_storage.peer_storage
        scoring = PromptScoring.allocate(
            config,
            device,
            buffers,
            frame=frame,
            group=group if world_size > 1 else None,
            ipc=peer_ipc_scoring,
            runtime=collective
            if coordinator is not None and coordinator.spans_hosts
            else None,
            coordinator=coordinator,
        )

        forwards: dict[str, object] = {}
        signatures: dict[str, GraphSignature] = {}
        decoders: dict[str, PreparedLingDecoder] = {}

        def add_graph(
            name: str,
            forward,
            kind: str,
            batch_cap: int,
            token_cap: int,
            input_fields: tuple[str, ...],
            *,
            enabled: bool | None = None,
        ) -> None:
            if kind == "scored_prefill" and "prompt_target_tokens" not in input_fields:
                input_fields = (*input_fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                batch_cap,
                token_cap,
                tuple(input_fields),
                speculation_enabled=enabled,
            )

        # 1. Text prefill, terminal_prefill, scored_prefill, and decode graphs.
        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        term_caps = terminal_prefill_capacities(
            config.prefill_capacities,
            has_terminal_op=True,
        )
        for kind, mode, capacities in prefill_modes(
            config.prefill_capacities,
            config.batch_capacities,
            scoring,
        ):
            for cap in capacities:
                rows = 1 if mode == "prefill" else cap
                for graph_kind, sample in prefill_variants(kind, cap, term_caps):
                    gname = f"{graph_kind}{cap}"
                    batch_meta = BatchMetadata.allocate(
                        cap,
                        rows,
                        blocks,
                        device,
                        steering=False,
                    )
                    batch = PreparedBatch(
                        inputs,
                        requests,
                        batch_meta,
                        mode=mode,
                        shard=shard,
                        pool=pool,
                        page_tokens=page_tokens,
                    )
                    kda_meta = KDAMetadata.allocate(rows, device)
                    step_meta = StepMetadata.allocate(
                        cap,
                        rows,
                        blocks,
                        device,
                        token_table=_needs_token_block_table(mode, rows),
                    )
                    layer_runtime = (
                        prefill_collective
                        if (
                            prefill_collective is not None
                            and mode == "prefill"
                            and cap >= DMA_PREFILL_TOKENS
                        )
                        else collective
                    )
                    dec_source = shared_decl(
                        session,
                        f"boot.dec.{mode}",
                        (cap, cfg.hidden_size),
                        torch.bfloat16,
                        device,
                    )
                    dec = PreparedLingDecoder(
                        weights,
                        dec_source,
                        pool.decoder,
                        kda_meta,
                        step_meta,
                        mode=mode,
                        shards=(
                            dcp_ctx.shards
                            if dcp_ctx is not None
                            else ContextShards(0, 1)
                        ),
                        dcp=dcp_ctx,
                        collective=layer_runtime,
                        vocabulary_collective=vocabulary_collective,
                        coordinator=coordinator,
                        session=session,
                        name=gname,
                        workspace=arena,
                        sample_rows=rows,
                        sample=sample,
                    )
                    decoders[gname] = dec
                    step = _PreparedTextStep(
                        mode,
                        rows,
                        cap,
                        dec,
                        batch,
                        kda_meta,
                        step_meta,
                        pool,
                        completion,
                        frame,
                        sequence,
                        sample=sample,
                        runtime=collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                        session=session,
                        name=gname,
                        scoring=scoring if graph_kind == "scored_prefill" else None,
                        workspace=arena,
                    )
                    if graph_kind == "scored_prefill":
                        step_op = PreparedScoredPrefill(step, requests, inputs)
                    else:
                        step_op = step
                    if mode == "prefill":
                        fields = forward_inputs
                    else:
                        fields = tuple(
                            field
                            for field in forward_inputs
                            if field not in ("token_ids", "query_lengths")
                        )
                    add_graph(
                        gname,
                        step_op,
                        graph_kind,
                        rows,
                        cap if mode == "prefill" else 1,
                        fields,
                    )

        # 2. Resume and maintenance (init / restore / snapshot) graphs for EVERY batch capacity.
        row_inputs = (
            "request_state_rows",
            "row_slot_ids",
            "row_generations",
            "live_rows",
        )
        for cap in config.batch_capacities:
            rname = f"resume{cap}"
            resume_op = PreparedResume(
                weights,
                requests,
                pool,
                inputs,
                completion,
                frame,
                sequence,
                rows=cap,
                runtime=collective,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                session=session,
                name=rname,
                workspace=arena,
            )
            add_graph(
                rname,
                resume_op,
                "resume",
                cap,
                1,
                (*row_inputs, "sampling_grammar_mask"),
            )
            for mmode in ("init", "restore", "snapshot"):
                mname = f"{mmode}{cap}"
                maint_op = PreparedMaintenance(
                    mmode,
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
                    name=mname,
                    capacity=cap,
                    admission_buffers=admission,
                    draft_state=False,
                    page_tokens=page_tokens,
                )
                mfields = (
                    row_inputs
                    if mmode == "snapshot"
                    else ("request_state_rows", *admission.__dataclass_fields__)
                )
                add_graph(
                    mname,
                    maint_op,
                    mmode,
                    cap,
                    1,
                    (*mfields, "page_tables", *commands.buffers()),
                )

        # Tune kernels inside transient storage context, then release preparation scratch.
        with (
            phase(progress, "Prepare and tune kernels") as stage,
            transient_storage_context(core_storage),
        ):
            tuning = session.tune(
                show_progress=progress is not None and rank == 0,
                console=stage.console,
            )
        torch.cuda.empty_cache()
        arena.release_preparation()

        stream = torch.cuda.Stream(device=device)
        graph_pool = (
            torch.cuda.graph_pool_handle()
            if core_storage is None
            else core_storage.graph_pool.id
        )
        capture_collective = _combine_capture_collectives(
            collective,
            prefill_collective,
            vocabulary_collective,
            dcp_heads,
            dcp_candidates,
            dcp_roce,
            None if scoring is None else scoring.runtime,
        )

        # In non-core_storage mode with auto KV sizing, capture uncompiled trial graphs
        # first so graph-pool memory is deducted before sizing KV pages (glm54 pattern).
        if core_storage is None and config.pages is None:
            preparation.trials, _ = capture_forwards(
                forwards,
                signatures,
                session=session,
                device=device,
                stream=stream,
                pool=graph_pool,
                collective=capture_collective,
                coordinator=coordinator,
                compile_decoder=False,
                progress=progress,
                label="Measure graph memory",
                warmup_storage=None,
            )
            torch.cuda.empty_cache()

        from ignition.preparation.host_memory import (
            COMPILED_FORWARD_BYTES,
            device_memory_info,
        )

        # Compute realized KV page capacity across all ranks before serving capture.
        per_page = page_bytes(cfg.layer_types)
        if core_storage is not None:
            pages = initial_pages
        else:
            free_now = device_memory_info(device)[0]
            if (
                torch.cuda.get_device_properties(device).is_integrated
                and config.compile_decoder
            ):
                compiled_kinds = frozenset(
                    {"prefill", "terminal_prefill", "scored_prefill", "decode"}
                )
                free_now -= (
                    sum(sig.kind in compiled_kinds for sig in signatures.values())
                    * COMPILED_FORWARD_BYTES
                )
            if virtual_pages is not None:
                free_now += (
                    virtual_pages.nbytes
                    - len(virtual_pages.dynamic_regions) * virtual_pages.granularity
                )
            available = minimum_across_ranks(
                free_now - config.headroom_bytes - _KV_ALLOCATION_MARGIN,
                group,
            )
            pages = (
                available // max(per_page, 1) if config.pages is None else config.pages
            )
            pages = min(max_cache_pages, pages)
            required_pages = (
                config.minimum_pages
                if config.minimum_pages is not None
                else initial_pages
            )
            if pages < required_pages or (
                config.pages is None and pages * per_page > available
            ):
                raise MemoryError(
                    "prepared graph catalog leaves insufficient memory for requested KV pages and headroom"
                )

        def materialize_cache() -> None:
            if core_storage is not None:
                core_storage.grow("KV_PAGES", pages)
            else:
                assert virtual_pages is not None
                virtual_pages.grow("KV_PAGES", pages)
            pool.page_capacity = pages
            pool.memory_capacity[1] = pages
            if preparation.trials:
                reset_captured_graphs(preparation.trials, drain_device=device)
                preparation.trials.clear()
            torch.cuda.empty_cache()

        preparation.serving, compiled = capture_forwards(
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
            retain_forwards=True,
        )
        graphs = preparation.serving

        session.freeze()
        pool.clear_for_preparation()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        kv_bytes = pages * per_page
        memory_report = {
            "rank": rank,
            "world_size": world_size,
            "device": config.devices[rank],
            "weights_bytes": weights.allocated_bytes,
            "continuation_bytes": pool.backing.nbytes,
            "state_rows": state_rows,
            "pages": pages,
            "page_bytes": per_page,
            "kv_bytes": kv_bytes,
            "completion_output_bytes": completion.nbytes,
            "operator_scratch_bytes": arena.nbytes,
            "graphs": len(graphs),
            "prefill_capacities": config.prefill_capacities,
            "free_device_bytes": free_bytes,
            "total_device_bytes": total_bytes,
            "headroom_bytes": config.headroom_bytes,
            "page_tokens": page_tokens,
            "dcp_size": dcp_size,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "tuning": tuning,
            "compiled_decoder": config.compile_decoder,
            "state_row_bytes": pool.layout.row_bytes,
        }
        if scoring is not None:
            memory_report.update(scoring.memory_report())

        assets = {"tokenizer": verified_file_asset(snapshot / "tokenizer.json")}
        template = config.chat_template
        if template is None and (snapshot / "chat_template.jinja").is_file():
            template = chat_template_asset(snapshot)
        if template is not None:
            assets["chat_template"] = template

        generation_path = snapshot / "generation_config.json"
        if generation_path.is_file():
            gen = json.loads(generation_path.read_text())
            eos = gen.get("eos_token_id", list(cfg.eos_token_ids))
            eos_token_ids = [eos] if isinstance(eos, int) else list(eos)
        else:
            eos_token_ids = list(cfg.eos_token_ids)

        cache_regions = pool.history_regions(
            buffers, page_tokens=page_tokens, replicated=(dcp_size == 1)
        )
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
            ),
            "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
            "assets": assets,
            "model_contract": prepare_contract(
                signatures,
                buffers,
                pool,
                page_tokens=page_tokens,
                replicated=(dcp_size == 1),
                regions=cache_regions,
            ),
        }

        rebuild_components = {
            "embedding": "embedding",
            "norm": "norm",
            "head": "head",
        }
        export_zero = (*completion.zero_ranges(),)
        if scoring is not None:
            export_zero = (*export_zero, *scoring.zero_ranges())
        resources = (
            weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            decoders,
            virtual_pages,
            stream,
            graph_pool,
            session,
            collective,
            prefill_collective,
            vocabulary_collective,
            dcp_heads,
            dcp_candidates,
            dcp_roce,
            scoring,
            coordinator,
            dcp_groups,
        )
        return PreparedRank(
            rebuild_weights=declare_weights(weights, components=rebuild_components),
            device=config.devices[rank],
            graphs=graphs,
            buffers=buffers,
            signatures=signatures,
            max_active=config.max_active,
            grammar_delivery=preparation.grammar_delivery,
            resources=resources,
            session=session,
            forwards={
                name: compiled.get(name, forward) for name, forward in forwards.items()
            },
            export_zero_ranges=export_zero,
            close_resources=_dedupe_close_resources(*rank_resources()),
            server_config=server_config,
            memory_report=memory_report,
        )


__all__ = [
    "PreparationConfig",
    "PreparedRank",
    "prepare_rank",
]
