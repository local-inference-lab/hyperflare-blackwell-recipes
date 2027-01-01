# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU preparation, tuning, CUDA graph capture, and CoreStorage export for LLaDA3.0-Live Thinker."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.linear import projection_activation_mode
from hyperflare_recipes.components.paged_batch import (
    BatchInputs,
    Metadata as BatchMetadata,
    PreparedBatch,
)
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.pdl_compile import pdl_compile_options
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
from ignition.components.capacity import batch_capacities, prefill_capacities, request_capacity
from ignition.components.completion import VECTOR_TOKENS_FIELD, CompletionOutputs
from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState, PreparedSampling
from ignition.components.state import save_hidden
from ignition.components.state_transfer import StateCommands
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.kv_codec import active_codec_sm_budget, bind_active_sm_budget
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .audio import PreparedLLaDA3LiveAudioEncoder
from .audio_state import (
    AudioInputs,
    AudioState,
    LLaDA3LivePrefillValidator,
    PrefillAudioInputs,
    PreparedAudioEncode,
)
from .config import (
    DEFAULT_CONTEXT,
    PAGE_TOKENS,
    audio_max_tokens,
    resolve_thinker_dir,
    validate_max_audio_chunks,
    validate_max_compute_sms,
)
from .contract import prepare as prepare_contract
from .decoder import PreparedLLaDA3LiveDecoder
from .frontend import (
    prepare_frontend_settings,
    resolve_rejected_visual_tokens,
    runtime_assets,
)
from .kda import KDAMetadata
from .pool import LLaDA3LivePool, continuation_layout, page_bytes
from .recipe import RECIPE, LLaDA3LiveParameters
from .state import StepMetadata, shared_decl
from .weights import LLaDA3LiveWeights


def _default_parameters() -> LLaDA3LiveParameters:
    return RECIPE.parameters


def _dedupe_close_resources(*resources):
    seen = set()
    ordered = []
    for res in resources:
        if res is None or id(res) in seen:
            continue
        seen.add(id(res))
        ordered.append(res)
    return tuple(ordered)


@contextmanager
def _close_on_failure(resources_fn):
    try:
        yield
    except BaseException:
        for res in _dedupe_close_resources(*resources_fn()):
            close = getattr(res, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            else:
                exit_fn = getattr(res, "__exit__", None)
                if callable(exit_fn):
                    try:
                        exit_fn(None, None, None)
                    except Exception:
                        pass
        raise


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation configuration for single-GPU LLaDA3.0-Live Thinker."""

    parameters: LLaDA3LiveParameters = field(default_factory=_default_parameters)
    device: int = 0
    context: int = DEFAULT_CONTEXT
    minimum_pages: int = 8

    @property
    def quantization(self) -> str:
        return self.parameters.quantization

    @property
    def max_audio_chunks(self) -> int:
        return self.parameters.max_audio_chunks

    @property
    def max_compute_sms(self) -> int | None:
        return self.parameters.max_compute_sms

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        return ()

    @property
    def decode_tokens(self) -> int:
        return request_capacity(self.max_active)

    @property
    def token_capacity(self) -> int:
        return max(self.prefill_chunk_size, self.decode_tokens)

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, LLaDA3LiveParameters):
            raise TypeError("LLaDA3.0-Live PreparationConfig requires LLaDA3LiveParameters")
        if self.parameters.speculation is not None:
            raise ValueError("LLaDA3.0-Live preparation does not support multi-token speculation flags")
        if self.quantization not in ("bf16", "mxfp8"):
            raise ValueError(f"Unsupported quantization {self.quantization!r}; expected 'bf16' or 'mxfp8'")
        validate_max_audio_chunks(self.max_audio_chunks)
        validate_max_compute_sms(self.max_compute_sms)
        request_capacity(self.max_active)
        if self.context < PAGE_TOKENS or self.context % PAGE_TOKENS != 0:
            raise ValueError(f"LLaDA3.0-Live context must be a positive multiple of {PAGE_TOKENS}")
        if not PAGE_TOKENS <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % PAGE_TOKENS != 0:
            raise ValueError(f"LLaDA3.0-Live prefill chunk must be a multiple of {PAGE_TOKENS} within context")
        if type(self.minimum_pages) is not int or self.minimum_pages <= 0:
            raise ValueError("minimum_pages must be a positive integer")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot_budget_bytes must be positive and headroom_bytes nonnegative")


def _bind_step_metadata(
    meta: BatchMetadata,
    kda_meta: KDAMetadata,
    step_meta: StepMetadata,
    *,
    mode: str,
) -> None:
    """Populate KDA and Dense MLA per-step metadata from ``PreparedBatch.begin``."""
    seqs = int(kda_meta.query_start_loc.numel()) - 1
    tokens = int(step_meta.positions.numel())
    rows = meta.state_rows[:seqs]
    starts = meta.starts[:seqs]
    lengths = meta.lengths[:seqs]
    active = lengths > 0

    kda_meta.query_start_loc.copy_(meta.query_start_loc[: seqs + 1])
    kda_meta.convolution_slots.copy_(torch.where(active, rows, -1))
    kda_meta.fresh.copy_(active & (starts == 0))
    if mode == "prefill":
        kda_meta.initial_state_indices.copy_(torch.where(active & (starts > 0), rows, 0))
        kda_meta.final_state_indices.copy_(torch.where(active, rows, 0))
    else:
        kda_meta.state_indices[:, 0].copy_(torch.where(active, rows, 0))
    kda_meta.accepted_tokens.fill_(1)
    kda_meta.num_seqs.copy_(meta.live_counts[1:2])
    kda_meta.num_tokens.copy_(meta.live_counts[0:1])

    step_meta.positions.copy_(meta.positions[:tokens])
    step_meta.lengths.copy_(torch.where(active, (starts + lengths).to(torch.int32), 0))
    step_meta.query_start_loc.copy_(meta.query_start_loc[: seqs + 1])
    step_meta.page_table.copy_(meta.page_table[:seqs])
    step_meta.token_page_table.copy_(meta.token_page_table[:tokens])
    step_meta.live_tokens.copy_(meta.live_counts[0:1])
    step_meta.live_sequences.copy_(meta.live_counts[1:2])


class _PreparedTextStep:
    """Captured LLaDA3.0-Live prefill, terminal_prefill, scored_prefill, or decode step."""

    def __init__(
        self,
        mode: str,
        rows: int,
        tokens: int,
        decoder: PreparedLLaDA3LiveDecoder,
        batch: PreparedBatch,
        kda_meta: KDAMetadata,
        step_meta: StepMetadata,
        pool: LLaDA3LivePool,
        records: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        sample: bool,
        audio_state: AudioState | None,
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
        self.audio_state = audio_state if mode == "prefill" else None
        self.sequence = sequence

        self.validation = PreparedAllReduce(
            batch.validation_input,
            batch.validation_sum,
            runtime=None,
            coordinator=None,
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
            # PromptScoring masks trailing padded IDs >= valid_vocab_size (157217);
            # generation sampling additionally masks interior mask_token_id (156895).
            self.prompt_scorer = scoring.prepare(
                score_decl,
                decoder.weights.head,
                vocabulary=vocab,
                valid_vocabulary=decoder.config.valid_vocab_size,
                session=session,
                coordinator=None,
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
        token_ids = meta.token_ids[: self.tokens].long().clamp(0, self.decoder.config.vocab_size - 1)
        inputs_embeds = F.embedding(token_ids, self.decoder.weights.embedding)
        if self.audio_state is not None:
            self.audio_state.inject(meta, inputs_embeds)
        normed = self.decoder.forward_hidden(inputs_embeds, self.kda_meta, self.step_meta)
        if self.prompt_scorer is not None:
            self.prompt_scorer(normed)
        sample_idx = meta.sample_indices[: self.rows].clamp(0, self.tokens - 1)
        sampled_hidden = normed.index_select(0, sample_idx)
        live_mask = meta.lengths[: self.rows] > 0
        state_rows = meta.state_rows[: self.rows]
        save_hidden(sampled_hidden, self.pool.last_hidden, state_rows, live_mask)
        if self.sample:
            logits = self.decoder.project_logits(sampled_hidden)
            self.batch.finish(meta)
            self.completion.run(logits)
        else:
            self.batch.finish(meta)
            self.completion.record_completion()


class _PreparedLLaDA3Resume(PreparedResume):
    """``PreparedResume`` applying LLaDA3.0-Live ``mask_token_id`` and ``valid_vocab_size`` logit masking."""

    def __init__(
        self,
        *args,
        mask_token_id: int | None = None,
        valid_vocab_size: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._mask_token_id = mask_token_id
        self._valid_vocab_size = valid_vocab_size

    def forward(self):
        validation, present = self.state.validate()
        totals = self.validation(validation)
        hidden = self.state.gather(totals, present=present)
        if self.grammar_delivery is not None:
            publish_single_token_grammar_proposals(
                self.requests,
                self.inputs.row_slot_ids[: self._rows],
                self.inputs.row_generations[: self._rows],
                self.inputs.live_rows,
                self.sequence,
                grammar_delivery=self.grammar_delivery,
            )
        logits = self.projection(hidden)
        if self._mask_token_id is not None and 0 <= self._mask_token_id < logits.shape[-1]:
            logits[:, self._mask_token_id] = float("-inf")
        if self._valid_vocab_size is not None and 0 < self._valid_vocab_size < logits.shape[-1]:
            logits[:, self._valid_vocab_size :] = float("-inf")
        self.completion.run(logits)
        return hidden, logits


@with_autotune_effort
@torch.no_grad()
def prepare(
    snapshot: Path | str,
    config: PreparationConfig = PreparationConfig(),
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Prepare captured AUDIO_ENCODE, PREFILL, DECODE, RESUME, and maintenance graphs for LLaDA3.0-Live."""
    snapshot_root = Path(snapshot).resolve()
    thinker_dir = resolve_thinker_dir(snapshot_root)
    device_id = int(config.device)
    device = torch.device("cuda", device_id)
    torch.cuda.set_device(device)

    with ExitStack() as sm_stack:
        if config.max_compute_sms is not None:
            sm_stack.enter_context(
                bind_active_sm_budget(
                    device,
                    (active_codec_sm_budget(device), config.max_compute_sms),
                )
            )
        with transient_storage_context(core_storage):
            weights = LLaDA3LiveWeights.load(
                thinker_dir,
                device,
                quantization=config.quantization,
                progress=progress,
            )
        release_unused()

        cfg = weights.config
        effective_context = (min(config.context, cfg.max_position_embeddings) // PAGE_TOKENS) * PAGE_TOKENS
        if effective_context < PAGE_TOKENS:
            raise ValueError(f"Effective context {effective_context} must be at least {PAGE_TOKENS}")
        if config.prefill_chunk_size > effective_context:
            raise ValueError(
                f"prefill_chunk_size={config.prefill_chunk_size} exceeds effective_context={effective_context}"
            )
        max_audio_toks = audio_max_tokens(config.max_audio_chunks)
        if config.prefill_chunk_size < max_audio_toks:
            raise ValueError(
                f"LLaDA3.0-Live audio needs prefill_chunk_size >= {max_audio_toks} "
                f"for max_audio_chunks={config.max_audio_chunks}, got {config.prefill_chunk_size}"
            )
        if max_audio_toks + PAGE_TOKENS > effective_context:
            raise ValueError(
                f"max_audio_chunks={config.max_audio_chunks} ({max_audio_toks} tokens) exceeds context={effective_context}"
            )

        layout = continuation_layout(
            cfg.layer_types,
            num_heads=cfg.num_attention_heads,
            head_dim=cfg.head_dim,
            conv_kernel=cfg.short_conv_kernel_size,
            hidden_size=cfg.hidden_size,
        )
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if core_storage is None:
            snapshots = min(snapshots, 64)
        if snapshots < 1:
            raise ValueError("snapshot_budget_bytes must hold at least one LLaDA3.0-Live continuation row")

        slots = request_capacity(config.max_active)
        blocks = effective_context // PAGE_TOKENS
        tokens = config.token_capacity
        state_rows = slots + snapshots
        prep_pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
        pages = max(prep_pages, config.minimum_pages)
        initial_pages = prep_pages if core_storage is not None else pages
        pbytes = page_bytes(cfg.layer_types)
        total_memory = torch.cuda.mem_get_info(device)[1]

        session = None
        grammar_delivery = None

        with _close_on_failure(lambda: (session, grammar_delivery)):
            with phase(progress, "Allocate LLaDA3.0-Live model state"):
                pool = LLaDA3LivePool.allocate(
                    cfg.layer_types,
                    state_rows + 1,
                    initial_pages,
                    device,
                    num_heads=cfg.num_attention_heads,
                    head_dim=cfg.head_dim,
                    hidden_size=cfg.hidden_size,
                    storage=core_storage,
                    maximum_pages=max(pages, total_memory // max(pbytes, 1)),
                    maximum_rows=max(state_rows + 1, total_memory // max(layout.row_bytes, 1)),
                    backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
                )
                vocabulary = cfg.vocab_size
                requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
                inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
                admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
                commands = StateCommands.allocate(device, capacity=slots)
                frame = torch.zeros(1, dtype=torch.int32, device=device)
                sequence = torch.zeros(1, dtype=torch.int64, device=device)
                completion = CompletionOutputs.allocate(
                    (2, slots, VECTOR_TOKENS_FIELD + 1),
                    device=device,
                )
                grammar_delivery = attach_recipe_grammar_delivery(
                    requests,
                    config,
                    completion,
                    frame=frame,
                    shard=weights.shard,
                )

                cfg_sha = hashlib.sha256((thinker_dir / "config.json").read_bytes()).hexdigest()
                identity_payload = {
                    "config_sha256": cfg_sha,
                    "quantization": config.quantization,
                    "max_audio_chunks": config.max_audio_chunks,
                    "context": effective_context,
                    "prefill_chunk_size": config.prefill_chunk_size,
                    "max_active": config.max_active,
                    "contract": "llada3_live.thinker.v1",
                }
                if config.max_compute_sms is not None:
                    identity_payload["max_compute_sms"] = config.max_compute_sms
                identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()

                session = RecordedPreparationSession(
                    compile_workers=config.compile_workers,
                    autotune_effort=config.autotune_effort,
                    tuning_replica=config.tuning_replica,
                    native_dense_activations=config.native_dense_activations,
                    lock_gpu_clocks=config.lock_gpu_clocks,
                    device=device,
                    checkpoint=identity,
                    workload_schema="llada3_live",
                    numerical_policy="default",
                    coordinator=None,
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
                arena = ScratchArena(device)
                session.register_scratch(arena)

                audio_inputs = AudioInputs.allocate(device, max_chunks=config.max_audio_chunks)
                audio_prefill = PrefillAudioInputs.allocate(slots, device)
                audio_state = AudioState(
                    inputs,
                    audio_prefill,
                    requests,
                    audio_token_id=cfg.audio_token_id,
                    hidden=cfg.hidden_size,
                    feature_slots=slots,
                    max_chunks=config.max_audio_chunks,
                )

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
                    **audio_inputs.buffers(),
                    **audio_prefill.buffers(),
                    **{f"cache.{name}": tensor for name, tensor in pool.pages.items()},
                )
                scoring = PromptScoring.allocate(
                    config,
                    device,
                    buffers,
                    frame=frame,
                    group=None,
                    ipc=None if core_storage is None else core_storage.peer_storage,
                    runtime=None,
                    coordinator=None,
                )

            forwards, signatures = {}, {}
            prefills = prefill_capacities(config.prefill_chunk_size)
            batches = batch_capacities(config.max_active)
            terminal_caps = set(
                terminal_prefill_capacities(
                    prefills,
                    has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"),
                )
            )
            total_prefill_graphs = prefill_graph_count(prefills, scoring, terminal=terminal_caps)
            total_graphs = total_prefill_graphs + 5 * len(batches) + 1

            forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
            row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
            prefill_validator = LLaDA3LivePrefillValidator(audio_state)

            with phase(progress, "Construct LLaDA3.0-Live graph catalog", total=total_graphs) as stage:

                def add(name, forward, kind, rows, tokens_count, fields, *, enabled=None):
                    forwards[name] = forward
                    signatures[name] = GraphSignature(
                        kind,
                        rows,
                        tokens_count,
                        tuple(fields),
                        speculation_enabled=enabled,
                    )
                    stage.update(advance=1)

                audio_encoder = PreparedLLaDA3LiveAudioEncoder(
                    weights.audio,
                    cfg,
                    max_chunks=config.max_audio_chunks,
                    device=device,
                    native_dense_activations=config.native_dense_activations,
                )
                if config.quantization == "mxfp8":
                    audio_encoder.warm_mxfp8()
                audio_forward = PreparedAudioEncode(
                    audio_encoder,
                    audio_inputs,
                    audio_state,
                    completion,
                    frame,
                    sequence,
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

                for kind, _mode, capacities in prefill_modes(prefills, (), scoring):
                    for capacity in capacities:
                        for graph_kind, sample in prefill_variants(kind, capacity, terminal_caps):
                            is_scored = graph_kind == "scored_prefill"
                            name = f"{graph_kind}{capacity}"
                            batch_m = BatchMetadata.allocate(capacity, 1, blocks, device)
                            kda_m = KDAMetadata.allocate(1, device)
                            step_m = StepMetadata.allocate(capacity, 1, blocks, device)
                            src_decl = shared_decl(
                                session,
                                f"{name}.src",
                                (capacity, cfg.hidden_size),
                                torch.bfloat16,
                                device,
                            )
                            decoder = PreparedLLaDA3LiveDecoder(
                                weights,
                                src_decl,
                                pool.decoder,
                                kda_m,
                                step_m,
                                mode="prefill",
                                session=session,
                                name=name,
                                workspace=arena,
                                sample_rows=1,
                                sample=sample,
                            )
                            batch = PreparedBatch(
                                inputs,
                                requests,
                                batch_m,
                                mode="prefill",
                                shard=weights.shard,
                                pool=pool,
                                page_tokens=PAGE_TOKENS,
                                validate_prefill=prefill_validator,
                            )
                            step_fwd = _PreparedTextStep(
                                "prefill",
                                1,
                                capacity,
                                decoder,
                                batch,
                                kda_m,
                                step_m,
                                pool,
                                completion,
                                frame,
                                sequence,
                                sample=sample,
                                audio_state=audio_state,
                                session=session,
                                name=f"{name}.step",
                                scoring=scoring if is_scored else None,
                                workspace=arena,
                            )
                            fwd_op = PreparedScoredPrefill(step_fwd, requests, inputs) if is_scored else step_fwd
                            fields = (
                                (*forward_inputs, "prompt_target_tokens", "audio_feature_slots")
                                if is_scored
                                else (*forward_inputs, "audio_feature_slots")
                            )
                            add(
                                name,
                                fwd_op,
                                graph_kind,
                                1,
                                capacity,
                                fields,
                                enabled=False,
                            )

                for capacity in reversed(batches):
                    name = f"decode{capacity}"
                    batch_m = BatchMetadata.allocate(capacity, capacity, blocks, device)
                    kda_m = KDAMetadata.allocate(capacity, device)
                    step_m = StepMetadata.allocate(capacity, capacity, blocks, device)
                    src_decl = shared_decl(
                        session,
                        f"{name}.src",
                        (capacity, cfg.hidden_size),
                        torch.bfloat16,
                        device,
                    )
                    decoder = PreparedLLaDA3LiveDecoder(
                        weights,
                        src_decl,
                        pool.decoder,
                        kda_m,
                        step_m,
                        mode="decode",
                        session=session,
                        name=name,
                        workspace=arena,
                        sample_rows=capacity,
                        sample=True,
                    )
                    batch = PreparedBatch(
                        inputs,
                        requests,
                        batch_m,
                        mode="decode",
                        shard=weights.shard,
                        pool=pool,
                        page_tokens=PAGE_TOKENS,
                    )
                    step_fwd = _PreparedTextStep(
                        "decode",
                        capacity,
                        capacity,
                        decoder,
                        batch,
                        kda_m,
                        step_m,
                        pool,
                        completion,
                        frame,
                        sequence,
                        sample=True,
                        audio_state=None,
                        session=session,
                        name=f"{name}.step",
                        workspace=arena,
                    )
                    decode_fields = tuple(
                        field for field in forward_inputs if field not in ("token_ids", "query_lengths")
                    )
                    add(name, step_fwd, "decode", capacity, 1, decode_fields, enabled=False)

                head_act_mode = projection_activation_mode(weights.head)
                for capacity in reversed(batches):
                    res_name = f"resume{capacity}"
                    add(
                        res_name,
                        _PreparedLLaDA3Resume(
                            weights,
                            requests,
                            pool,
                            inputs,
                            completion,
                            frame,
                            sequence,
                            rows=capacity,
                            runtime=None,
                            vocabulary_runtime=None,
                            coordinator=None,
                            session=session,
                            name=res_name,
                            activation_mode=head_act_mode,
                            workspace=arena,
                            mask_token_id=cfg.mask_token_id,
                            valid_vocab_size=cfg.valid_vocab_size,
                        ),
                        "resume",
                        capacity,
                        1,
                        (*row_inputs, "sampling_grammar_mask"),
                        enabled=False,
                    )
                    for mode in ("init", "restore", "snapshot"):
                        mname = f"{mode}{capacity}"
                        fwd = PreparedMaintenance(
                            mode,
                            requests,
                            pool,
                            commands,
                            inputs,
                            completion,
                            frame,
                            sequence,
                            runtime=None,
                            coordinator=None,
                            session=session,
                            name=mname,
                            capacity=capacity,
                            admission_buffers=admission,
                            draft_state=False,
                            page_tokens=PAGE_TOKENS,
                        )
                        fields = (
                            row_inputs
                            if mode == "snapshot"
                            else ("request_state_rows", *admission.__dataclass_fields__)
                        )
                        add(
                            mname,
                            fwd,
                            mode,
                            capacity,
                            1,
                            (*fields, "page_tables", *commands.buffers()),
                            enabled=False,
                        )

            with phase(progress, "Prepare and tune LLaDA3.0-Live kernels") as stage, transient_storage_context(core_storage):
                tuning = session.tune(show_progress=progress is not None, console=stage.console)
            arena.release_preparation()

            stream = torch.cuda.Stream(device=device)
            graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

            def materialize():
                if core_storage is not None and pages > initial_pages:
                    core_storage.grow("KV_PAGES", pages)
                    pool.memory_capacity[1] = pages
                pool.clear_for_preparation()

            graphs, compiled = capture_forwards(
                forwards,
                signatures,
                session=session,
                device=device,
                stream=stream,
                pool=graph_pool,
                collective=None,
                coordinator=None,
                compile_decoder=config.compile_decoder,
                compile_options=pdl_compile_options(device),
                progress=progress,
                cache_root=config.kernel_cache,
                retain_graphs=config.retain_graphs,
                materialize=materialize,
                warmup_storage=core_storage,
                compile_kinds=(
                    "prefill",
                    "terminal_prefill",
                    "scored_prefill",
                    "decode",
                    "resume",
                    "init",
                    "restore",
                    "snapshot",
                ),
            )
            session.freeze()
            pool.clear_for_preparation()
            torch.cuda.synchronize(device)
            release_unused()

            assets = runtime_assets(thinker_dir, cfg)
            frontend = prepare_frontend_settings(thinker_dir, cfg)
            rejected_tokens = resolve_rejected_visual_tokens(thinker_dir, vocabulary)
            served_names = [RECIPE.served_model_name, "llada3.0-live"]
            if config.quantization == "mxfp8":
                served_names.append("llada3.0-live-mxfp8")

            server_config = dict(
                identity=identity,
                model_id="inclusionAI/LLaDA3.0-Live",
                served_names=served_names,
                max_sequence_tokens=effective_context,
                prefill_chunk_size=config.prefill_chunk_size,
                pages=pages,
                state_rows=state_rows,
                snapshots=snapshots,
                page_tokens=PAGE_TOKENS,
                frontend=frontend,
                sampling_defaults=RECIPE.sampling_defaults.as_dict(),
                assets=assets,
                model_contract=prepare_contract(
                    signatures,
                    buffers,
                    pool,
                    vocabulary=vocabulary,
                    audio_slots=slots,
                    max_audio_chunks=config.max_audio_chunks,
                    rejected_tokens=rejected_tokens,
                ),
            )

            free, total = torch.cuda.mem_get_info(device)
            memory = dict(
                rank=0,
                world_size=1,
                device=device_id,
                quantization=config.quantization,
                max_compute_sms=config.max_compute_sms,
                weights_bytes=weights.allocated_bytes,
                mapped_host_bytes=0,
                offloaded_bytes=0,
                continuation_bytes=pool.backing.nbytes,
                state_rows=state_rows,
                preparation_state_rows=int(pool.memory_capacity[0].item()),
                preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
                pages=pages,
                page_bytes=pbytes,
                page_tokens=PAGE_TOKENS,
                kv_bytes=pages * pbytes,
                kv_dtype="bfloat16",
                completion_output_bytes=completion.nbytes,
                operator_scratch_bytes=arena.nbytes,
                audio_feature_bytes=audio_state.arena.nbytes,
                max_audio_chunks=config.max_audio_chunks,
                graphs=len(graphs),
                prefill_capacities=prefills,
                free_device_bytes=free,
                total_device_bytes=total,
                headroom_bytes=config.headroom_bytes,
                tuning=tuning,
                compiled_decoder=config.compile_decoder,
            )

            return PreparedModel(
                rebuild_weights=declare_weights(
                    weights,
                    components=("embedding", "norm", "head", "audio"),
                    aliases=(("weights.head", "weights.embedding"),) if weights.head is weights.embedding else (),
                ),
                device=device_id,
                graphs=graphs,
                buffers=buffers,
                signatures={name: signatures[name] for name in graphs},
                max_active=config.max_active,
                grammar_delivery=grammar_delivery,
                session=session,
                server_config=server_config,
                memory_report=memory,
                export_zero_ranges=(
                    *storage_ranges([arena.tensor, *audio_state.zero_tensors()]),
                    *completion.zero_ranges(),
                    *(scoring.zero_ranges() if scoring is not None else ()),
                ),
                resources=(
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
                    audio_inputs,
                    audio_prefill,
                    audio_state,
                    audio_encoder,
                    audio_forward,
                    completion,
                ),
            )
