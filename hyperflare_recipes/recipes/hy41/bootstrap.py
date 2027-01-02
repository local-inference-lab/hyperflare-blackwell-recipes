# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare Hy4.1-flash text weights, host-mapped Engram tables, and graph catalogs."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import (batch_capacities, prefill_capacities, request_capacity,
    serving_modes, speculative_token_capacity)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.mixed_batch import non_mixed_forward_inputs
from hyperflare_recipes.components.paged_batch import (
    BatchInputs, Metadata, PreparedBatch, RotaryBatchInputs, prepare_batch,
)
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from hyperflare_recipes.components.prompt_logprobs import (
    prefill_modes, prefill_variants, terminal_prefill_capacities,
)

from .capture_plan import graph_catalog_signatures
from .config import PAGE_TOKENS, TEXT_GEOMETRY
from .contract import prepare as prepare_contract
from .model import Hy41DecoderScratch, Hy41ModelWeights, PreparedHy41Decoder, static_layer_weights
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import RECIPE, Hy41Parameters
from .weights import Hy41StaticWeights, Hy41WeightLoader

__all__ = ["PreparationConfig", "graph_suffix", "prepare_catalog", "prepare_rank"]

VOCABULARY = 120_832


def _default_parameters() -> Hy41Parameters:
    return RECIPE.parameters


def graph_suffix(mtp: bool, enabled: bool | None) -> str:
    """Graph-name suffix: ``-no-mtp`` only when MTP is declared and this mode disables it."""
    return "-no-mtp" if mtp and enabled is False else ""


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Hy41Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    context: int = 1048576
    draft_checkpoint: str | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def dense_format(self) -> str:
        return self.parameters.dense_format

    @property
    def shared_expert_overlap(self) -> bool:
        return bool(self.parameters.shared_expert_overlap)

    @property
    def vision(self) -> bool:
        """Vision encoder prepared (Helios GraphOperation.VISION) unless --language-model-only."""
        group = getattr(self.parameters, "vision", None)
        return bool(group is not None and not group.language_model_only)

    @property
    def image_concurrency(self) -> int:
        group = getattr(self.parameters, "vision", None)
        if group is None:
            return 0
        return group.effective_image_concurrency(self.max_active)

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def completion_token_capacity(self) -> int:
        """Token width of the completion buffers: the widest speculative round, else 1."""
        spec = self.parameters.speculation
        if spec is None or max(self.speculative_widths) <= 1:
            return 1
        return max(width for _, width, _ in self.speculative_round_shapes)

    @property
    def speculative_round_shapes(self):
        from ignition.components.capacity import (
            speculative_shapes,
            speculative_token_capacity,
        )

        spec = self.parameters.speculation
        if spec is None or max(self.speculative_widths) <= 1:
            return ()
        capacity = speculative_token_capacity(self.max_active, max(self.speculative_widths),
                                              spec.token_capacity)
        return tuple((batch, width, batch * width)
                     for batch, width in speculative_shapes(self.max_active, self.speculative_widths, capacity))

    def __post_init__(self):
        if not isinstance(self.parameters, Hy41Parameters):
            raise TypeError("Hy4.1-flash PreparationConfig requires Hy41Parameters")
        spec = self.parameters.speculation
        if spec is not None:
            if spec.method not in (None, "dfly2"):
                raise ValueError("Hy4.1-flash preparation supports only the DFly2.1 draft method")
            if max(self.speculative_widths) > 8:
                raise ValueError("Hy4.1-flash DFly2.1 supports at most seven draft tokens")
            if spec.draft_tokens < 1:
                raise ValueError("Hy4.1-flash DFly2.1 requires positive draft depth")
            if spec.draft_tokens > 7:
                raise ValueError("Hy4.1-flash DFly2.1 supports at most seven draft tokens")
        if len(self.devices) != 1 or self.devices[0] < 0:
            raise ValueError("Hy4.1-flash preparation requires one local GPU")
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("Hy4.1-flash context must be 128-aligned in [128,1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("Hy4.1-flash prefill chunk must be 64-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


def prepare_catalog(snapshot, config, *, progress=None) -> dict:
    """CPU-only preparation: validate the checkpoint and build the capture plan."""
    from .capture_plan import capture_plan
    from .config import ModelConfig

    snapshot = Path(snapshot).resolve()
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        model_config = ModelConfig.load(snapshot)
        loader = Hy41WeightLoader(manifest, "cpu")
        loader.validate()
    plan = capture_plan(
        model_config,
        max_concurrency=config.max_active,
        prefill_chunk=config.prefill_chunk_size,
        prompt_logprobs=bool(config.parameters.prompt_logprobs and config.parameters.prompt_logprobs.enabled),
        speculation=config.parameters.speculation,
        vision=bool(config.vision),
    )
    return {
        "recipe": RECIPE.name,
        "alias": RECIPE.checkpoints[0].alias,
        "catalog_only": True,
        "shards": len(manifest.shards),
        "tensors": len(manifest.tensors),
        "missing_kernels": [kernel.to_dict() for kernel in plan.missing_kernels],
        "graphs": [dict(graph) for graph in plan.graphs],
        "layers": [layer.to_dict() for layer in plan.layers],
        "draft_layers": [node.to_dict() for node in plan.draft_layers],
        "ready_layers": list(plan.ready_layers),
    }


def _capture_forwards(forwards, signatures, *, session, device, stream, pool, config,
                      materialize, core_storage, progress=None):
    """Capture the serving graph catalog with Inductor's same-stream PDL option."""
    return capture_forwards(
        forwards, signatures, session=session, device=device, stream=stream, pool=pool,
        collective=None, coordinator=None, compile_decoder=config.compile_decoder,
        progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
        materialize=materialize, warmup_storage=core_storage,
        compile_options=pdl_compile_options(device, base={"max_autotune": False}),
        compile_kinds=("prefill", "terminal_prefill", "decode", "resume", "init", "restore",
                       "snapshot", "speculative", "vision"))


def _eos_token_id(snapshot: Path, tokenizer_config: dict) -> int:
    from tokenizers import Tokenizer

    eos = tokenizer_config.get("eos_token")
    if isinstance(eos, dict):
        eos = eos.get("content")
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    token_id = tokenizer.token_to_id(eos) if eos else None
    return 120025 if token_id is None else int(token_id)


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    """Load Hy4.1-flash weights on one GPU and capture its serving graph catalog."""
    from ignition.preparation.frontend import frontend_assets, prepare_frontend

    from .config import ModelConfig

    if config.parameters.catalog_only:
        if core_storage is not None:
            raise ValueError("--catalog-only prepares no core storage")
        return prepare_catalog(snapshot, config, progress=progress)
    if core_storage is None:
        raise ValueError("Hy4.1-flash preparation requires core storage")
    snapshot = Path(snapshot).resolve()
    if config.mtp:
        # The DFly2.1 draft needs the 91-tensor companion shard; fail closed
        # rather than export a core that claims speculative support with no
        # draft body.
        from .dfly_bootstrap import resolve_dfly_shard

        resolve_dfly_shard(config.draft_checkpoint)
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        model_config = ModelConfig.load(snapshot)
        headers = [shard.header_sha256 for shard in manifest.shards]
    # The lossy SWA kv_b_proj MXFP8 lever needs the SM120/121 MXFP8 BMM kernel;
    # check before loading ~83 GiB of weights (it is rejected in validate() too).
    if getattr(config.parameters, "swa_kv_quantization", "none") not in ("none", None):
        from .byte_levers import (
            MXFP8_SWA_KV_SM_CAPABILITIES, mxfp8_bmm_kernel_available,
        )

        capability = torch.cuda.get_device_capability(device)
        if capability not in MXFP8_SWA_KV_SM_CAPABILITIES or not mxfp8_bmm_kernel_available(device):
            raise ValueError(
                f"--swa-kv-quantization {config.parameters.swa_kv_quantization} requires the "
                f"SM{capability[0]}{capability[1]} MXFP8 BMM kernel "
                f"(supported: {MXFP8_SWA_KV_SM_CAPABILITIES}, present: {mxfp8_bmm_kernel_available(device)})"
            )
    vision_enabled = bool(config.vision) and model_config.vision is not None
    if vision_enabled:
        # Programmatic callers can reach here without going through
        # Hy41Parameters.resolve(); apply the same engine gate so an engine
        # lacking the row_newline profile prepares text-only instead of failing
        # inside image_processor_spec().
        from .vision import engine_supports_row_newline

        if not engine_supports_row_newline():
            vision_enabled = False
    vision_spec = None
    if vision_enabled:
        # Fail closed on an engine without the row_newline image profile before loading
        # ~83 GiB of weights, not after full capture.
        from .vision import image_processor_spec

        vision_spec = image_processor_spec()
    # Load the full checkpoint once: layer weights, host-mapped Engram tables, model weights.
    with Hy41WeightLoader(manifest, device, host_allocator=core_storage.host_allocate,
                          progress=progress, dense_format=config.dense_format,
                          host_embedding=bool(config.parameters.host_embedding),
                          swa_kv_quantization=(None if config.parameters.swa_kv_quantization == "none"
                                               else config.parameters.swa_kv_quantization)) as loader:
        loader.validate()
        layers_raw = tuple(loader.load_layer_weights(index) for index in range(model_config.layers))
        model_raw = loader.load_model_weights()
        if vision_enabled:
            from .vision import decode_vision_weights

            vision_raw = decode_vision_weights(loader.load_tensor)
    del manifest
    release_unused()
    weights = Hy41ModelWeights(
        model_config, model_raw["embed_tokens"], model_raw["norm"], model_raw["hc_head"],
        model_raw["lm_head"], layers_raw,
    )
    if vision_enabled:
        weights.vision = vision_raw
        del vision_raw
    weights.layers_static = tuple(
        static_layer_weights(index, layers_raw[index], weights, None)
        for index in range(model_config.layers))
    # Validate the serving bundles once here (the CPU reference validates a
    # Hy41LayerWeights, which the serving path never constructs).
    for layer_weights in weights.layers_static:
        layer_weights.validate()
    # The static bundles now own every tensor the graphs read; dropping the raw
    # loader dicts releases the one tensor they still held past the split
    # (the unfused BF16 kv_b_proj) instead of retaining a second copy.
    weights.layers_raw = ()
    del layers_raw

    # DFly2.1 adds the 5 draft_index regions to every row, so the layout used for
    # snapshot capacity, maximum_rows and the state-bytes report must match the
    # pool's (dfly=bool(config.mtp)).
    layout = continuation_layout(
        model_config, dfly=bool(config.mtp),
        **({"vision": True} if vision_enabled else {}))
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold one complete Hy4.1-flash continuation")
    slots = request_capacity(config.max_active)
    blocks = config.context // PAGE_TOKENS
    state_rows = slots + snapshots
    pages = -(-config.prefill_chunk_size // PAGE_TOKENS) + 2 * slots
    total_memory = torch.cuda.mem_get_info(device)[1]
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.allocate(
            model_config, state_rows + 1, pages, device, storage=core_storage,
            maximum_pages=total_memory // page_bytes(model_config),
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots),
            dfly=bool(config.mtp),
            **({"vision": True} if vision_enabled else {}),
        )
        requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        inputs = (RotaryBatchInputs if vision_enabled else BatchInputs).allocate(
            max(config.prefill_chunk_size, slots), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        # Speculative rounds need completion records wide enough for the full
        # verification width (PreparedExecution rejects wider graphs otherwise),
        # and the wide allocation also carries completion_speculative_survival.
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        grammar_delivery = attach_recipe_grammar_delivery(
            requests, config, completion, frame=frame, shard=weights.shard)
        vision_prefill = vision_inputs = vision_state = None
        if vision_enabled:
            from ignition.components.vision_state import PrefillVisionInputs

            from .vision_state import (
                FEATURES_PER_REQUEST, PATCH_CAPACITIES, Hy4VisionState, PreparedHy4VisionGeneration,
                VisionInputs,
            )
            from .vision_gpu import PreparedHy4Vision

            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_inputs = VisionInputs.allocate(device)
            vision_state = Hy4VisionState(
                inputs, vision_prefill, requests,
                image_newline=weights.vision["image_newline"],
                image_token=120120, newline_token=120121,
                features=FEATURES_PER_REQUEST, hidden=model_config.hidden,
                image_slots=config.image_concurrency)
        identity_document = {
            "config": model_config.text, "quantization": model_config.quantization,
            "headers": headers, "contract": "hy41.graph-inputs.v1",
        }
        if vision_enabled:
            identity_document["vision"] = True
        identity = hashlib.sha256(json.dumps(identity_document, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks, device=device, checkpoint=identity,
            workload_schema="hy41", numerical_policy="default", coordinator=None,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage,
        )
        session.__enter__()
        arena = ScratchArena(device)
        session.register_scratch(arena)
        scratch = Hy41DecoderScratch(
            {}, local_logits=(torch.zeros((1, VOCABULARY), dtype=torch.float32, device=device)
                              if config.mtp else None))
        buffers = dict(
            inputs.buffers(), **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers(),
        )
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

    speculation = None
    draft_weights = None
    if config.mtp:
        from .dfly_bootstrap import prepare_dfly_weights

        draft_weights = prepare_dfly_weights(
            config.draft_checkpoint, model_config, weights, pool, device, progress=progress)
        weights.draft = draft_weights

    if config.mtp:
        from .dfly_bootstrap import build_speculation

        speculation = build_speculation(
            draft_weights, weights, None, pool, requests, inputs, scratch, completion, frame,
            sequence, session=session, workspace=arena,
            draft_tokens=max(config.speculative_widths) - 1 if config.speculative_widths else 0,
            page_tokens=PAGE_TOKENS,
            shared_expert_overlap=bool(config.parameters.shared_expert_overlap))

    # Build the 26 signature graph catalog.
    prefills = prefill_capacities(config.prefill_chunk_size)
    batches = batch_capacities(config.max_active)
    terminal_caps = set(terminal_prefill_capacities(
        prefills, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL")))
    forwards, signatures = {}, {}
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
    prefill_fields = (forward_inputs if vision_prefill is None
                      else (*forward_inputs, *vision_prefill.buffers()))
    decode_fields = non_mixed_forward_inputs(inputs, exclude=("prefill_positions",))
    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, tokens, fields, enabled=None):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled)

        def build(name, kind, rows, tokens, mode, sample, capacity, *, enabled=None, suffix=""):
            m = Metadata.allocate(
                capacity, rows, blocks, device,
                max_query_tokens=capacity if mode == "prefill" else 1)
            decoder_options = (
                {"vision_state": vision_state if mode == "prefill" else None}
                if vision_state is not None else {})
            decoder = PreparedHy41Decoder(
                weights, scratch, m, pool, mode=mode, session=session, name=name,
                workspace=arena, sample=sample,
                shared_expert_overlap=bool(config.parameters.shared_expert_overlap),
                **decoder_options)
            validate_prefill = (vision_state.validate_prefill
                                if vision_state is not None and mode == "prefill" else None)
            # prepare_batch picks RotaryBatch when the pool declares a rotary
            # region (vision-enabled layouts): a plain PreparedBatch would skip
            # RotaryBatchInputs.prefill_positions and never commit the 3-axis
            # rotary offset, silently falling back to 1-D token positions.
            batch = prepare_batch(inputs, requests, m, mode=mode, shard=weights.shard,
                                  pool=pool, input_vocabulary=VOCABULARY,
                                  validate_prefill=validate_prefill)
            # With the DFly2.1 draft loaded, the target forward must save the
            # anchor-layer index selections into the continuation draft_index rows.
            context_factory = None
            if config.mtp and enabled is not False:
                from .dfly_gpu import PreparedDFlyContext

                context_factory = PreparedDFlyContext
            forward = PreparedGeneration(
                decoder, batch, completion, frame, sequence, runtime=None, coordinator=None,
                session=session, name=name + ".generation", workspace=arena, sample=sample,
                context_factory=context_factory,
                # sample=False prefill graphs must still save the anchor selections
                # (and the -no-mtp graphs must not); mirror the sibling recipes.
                absorb_context=enabled)
            fields = prefill_fields if mode == "prefill" else decode_fields
            add(name + suffix, forward, kind, rows, tokens, fields, enabled)

        # Speculation-enabled graphs are tagged speculation_enabled=True; the
        # target-only (no-mtp) graphs carry False.  ignition drops whichever set
        # does not match the catalog's mode, so both sets must be tagged.
        spec = config.parameters.speculation
        modes = serving_modes(spec is not None, bool(spec is not None and spec.mtp_only))
        for enabled in modes:
            suffix = graph_suffix(config.mtp, enabled)
            for capacity in reversed(prefills):
                if capacity in terminal_caps:
                    build(f"prefill{capacity}", "prefill", 1, capacity, "prefill", False, capacity,
                          enabled=enabled, suffix=suffix)
                    build(f"terminal_prefill{capacity}", "terminal_prefill", 1, capacity,
                          "prefill", True, capacity, enabled=enabled, suffix=suffix)
                else:
                    build(f"prefill{capacity}", "prefill", 1, capacity, "prefill", True, capacity,
                          enabled=enabled, suffix=suffix)
            # Ordinary decode graphs are only valid with speculation disabled
            # (GraphSignature rejects decode + speculation_enabled=True); the
            # speculative rounds cover speculation-enabled generation.
            if not enabled:
                for capacity in batches:
                    build(f"decode{capacity}", "decode", capacity, 1, "decode", True, capacity,
                          enabled=False, suffix=suffix)
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = graph_suffix(config.mtp, enabled)
            for capacity in reversed(batches):
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(
                    weights, requests, pool, inputs, completion, frame, sequence, rows=capacity,
                    runtime=None, vocabulary_runtime=None, coordinator=None, session=session,
                    name=name, workspace=arena)
                add(name, forward, "resume", capacity, 1,
                    (*row_inputs, "sampling_grammar_mask"), enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=None, coordinator=None, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=bool(config.mtp))
                    fields = (row_inputs if mode == "snapshot"
                              else ("request_state_rows", *admission.__dataclass_fields__))
                    add(name, forward, mode, capacity, 1,
                        (*fields, "page_tables", *commands.buffers()), enabled)
        if speculation is not None:
            from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

            for batch, width, packed in sorted(config.speculative_round_shapes,
                                               key=lambda shape: (shape[0] * shape[1], shape[0]), reverse=True):
                name = f"speculative{batch}x{width}"
                operation = PreparedParallelDraftRound(
                    speculation, batch, width, name, target_token_capacity=packed)
                operation.prepare()
                add(name, operation, "speculative", batch, width, forward_inputs, True)
        if vision_state is not None:
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                encoder = PreparedHy4Vision(
                    weights.vision, model_config.vision, capacity, session=session, name=name,
                    workspace=arena, examples=scratch.examples)
                encoder.functional(session=session)
                forward = PreparedHy4VisionGeneration(
                    encoder, vision_inputs, vision_state, completion, frame, sequence)
                add(name, forward, "vision", 1, capacity,
                    (*vision_inputs.buffers(), "vision_feature_slot"))
    # Scratch declarations use the shared examples dict; release it before tuning.
    scratch.examples.clear()
    with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None, console=stage.console)
    arena.release_preparation()
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    graphs, compiled = _capture_forwards(
        forwards, signatures, session=session, device=device, stream=stream, pool=graph_pool,
        config=config, materialize=pool.clear_for_preparation, core_storage=core_storage,
        progress=progress,
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()
    tokenizer_config = json.loads((snapshot / "tokenizer_config.json").read_text())
    eos_ids = [_eos_token_id(snapshot, tokenizer_config)]
    if vision_enabled:
        frontend = prepare_frontend(
            snapshot, eos_token_ids=eos_ids, image_spec=vision_spec,
            preprocessor=snapshot / "processor_config.json")
    else:
        frontend = prepare_frontend(snapshot, eos_token_ids=eos_ids)
    from .frontend import chat_template_asset
    assets = frontend_assets(snapshot, chat_template=chat_template_asset(snapshot))
    server_config = dict(
        identity=identity, model_id=snapshot.name, max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size, pages=pages, state_rows=state_rows,
        snapshots=snapshots, page_tokens=PAGE_TOKENS, frontend=frontend,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(), assets=assets,
        model_contract=prepare_contract(
            signatures, buffers, pool, vision=vision_enabled,
            image_slots=config.image_concurrency if vision_enabled else 0),
        **(dict(
            speculative_widths=tuple(config.speculative_widths),
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width,
        ) if config.mtp else {}),
    )
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=rank, world_size=1, device=config.devices[rank],
        weights_bytes=0, mapped_host_bytes=sum(
            getattr(region, "extent", 0) for region in core_storage.host_regions
            if not getattr(region, "closed", True)),
        offloaded_bytes=0, continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages, page_bytes=page_bytes(model_config), page_tokens=PAGE_TOKENS,
        kv_bytes=pages * page_bytes(model_config), completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes, graphs=len(graphs), prefill_capacities=prefills,
        free_device_bytes=free, total_device_bytes=total, headroom_bytes=config.headroom_bytes,
        tuning=tuning, compiled_decoder=config.compile_decoder,
    )
    roots = dict(
        embed_tokens=weights.embed_tokens, norm=weights.norm, hc_head=weights.hc_head,
        lm_head=weights.lm_head, layers=Hy41StaticWeights(layers=weights.layers_static),
    )
    optional_components = []
    if vision_state is not None:
        # Declare the decoded ViT tensors as weight views (Heliopause resolves
        # them per weight; otherwise they fall through to unclassified payload).
        roots["vision"] = weights.vision
        optional_components.append("vision")
    if draft_weights is not None:
        roots["draft"] = weights.draft
        optional_components.append("draft")
    rebuild = declare_weights(
        roots, components=("embed_tokens", "norm", "hc_head", "lm_head", *optional_components),
        layers=("layers",),
    )
    prepared = PreparedModel(
        rebuild_weights=rebuild, device=config.devices[rank], graphs=graphs, buffers=buffers,
        signatures=signatures, max_active=config.max_active,
        grammar_delivery=grammar_delivery, session=session, server_config=server_config,
        memory_report=memory,
        forwards={name: compiled.get(name, forwards[name]) for name in graphs},
        export_zero_ranges=(*completion.zero_ranges(),
                            *(storage_ranges([vision_state.arena])
                              if vision_state is not None else ())),
        resources=(weights, pool, requests, inputs, admission, commands, completion, forwards,
                   scratch, arena, session, compiled, stream, graph_pool,
                   vision_inputs, vision_prefill, vision_state, speculation),
    )
    return prepared
