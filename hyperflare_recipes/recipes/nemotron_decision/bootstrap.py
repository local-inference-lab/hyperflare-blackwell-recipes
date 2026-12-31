# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU SM120 preparation, b12x autotuning, CUDA graph capture, and export for Nemotron-3.5-Decision-8B."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path

import torch

from hyperflare_recipes.components.weights import transient_storage_context
from ignition.components.capacity import MAX_CONCURRENCY, request_capacity
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.encode import encode_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import allocated_tensor_bytes
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import (
    DEFAULT_CONTEXT,
    MAX_DECISION_INPUT_TOKENS,
    QUANTIZATION_CHOICES,
    NemotronDecisionConfig,
    encode_buckets_for,
    prepare_frontend_settings,
    prepare_model_contract,
    runtime_assets,
)
from .model import (
    COMPLETION_FRAMES,
    COMPLETION_RECORD_WORDS,
    EncodeIOBuffers,
    EncodeScratch,
    PreparedNemotronDecisionModel,
    declare_nemotron_decision_weights,
    load_weights,
)
from .recipe import NemotronDecisionParameters, RECIPE


def _default_parameters() -> NemotronDecisionParameters:
    return RECIPE.parameters


def _snapshot_identity(
    snapshot: Path,
    *,
    quantization: str = "checkpoint",
    native_dense_activations: bool = False,
) -> str:
    digest = hashlib.sha256()
    for rel in (
        "config.json",
        "decision.json",
        "decision_template.jinja",
        "tokenizer.json",
        "model.safetensors.index.json",
    ):
        path = snapshot / rel
        if path.is_file():
            digest.update(rel.encode("utf-8"))
            digest.update(path.read_bytes())
    digest.update(
        f"quantization={quantization};native_dense_activations={int(bool(native_dense_activations))}".encode("utf-8")
    )
    return digest.hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Validated preparation settings for stateless Nemotron-3.5-Decision-8B ENCODE cores."""

    parameters: NemotronDecisionParameters = field(default_factory=_default_parameters)
    context: int = DEFAULT_CONTEXT
    device: int = 0
    compile_decoder: bool = False
    buckets: tuple[tuple[int, int, int], ...] | None = None

    @property
    def quantization(self) -> str:
        return self.parameters.quantization

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def speculative_round_shapes(self) -> tuple:
        return ()

    def resolved_buckets(self) -> tuple[tuple[int, int, int], ...]:
        if self.buckets is not None:
            return self.buckets
        return encode_buckets_for(self.context, self.max_active)

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, NemotronDecisionParameters):
            raise TypeError(
                "Nemotron-3.5-Decision-8B PreparationConfig requires NemotronDecisionParameters"
            )
        if self.parameters.speculation is not None:
            raise ValueError("Nemotron-3.5-Decision-8B does not support multi-token speculation")
        if not 1 <= self.max_active <= MAX_CONCURRENCY:
            raise ValueError(f"max_active must lie in [1, {MAX_CONCURRENCY}]")
        request_capacity(self.max_active)
        if (
            type(self.context) is not int
            or not 64 <= self.context <= MAX_DECISION_INPUT_TOKENS
            or self.context % 64 != 0
        ):
            raise ValueError(
                f"Nemotron-3.5-Decision-8B context must be a 64-aligned integer in [64, {MAX_DECISION_INPUT_TOKENS}]"
            )
        if self.quantization not in QUANTIZATION_CHOICES:
            raise ValueError(
                f"Nemotron-3.5-Decision-8B quantization must be one of {QUANTIZATION_CHOICES}"
            )
        if self.headroom_bytes < 0:
            raise ValueError("headroom_bytes must be nonnegative")
        buckets = self.resolved_buckets()
        if not buckets:
            raise ValueError("Nemotron-3.5-Decision-8B requires at least one ENCODE graph bucket")
        for batch_cap, seq_cap, packed_cap in buckets:
            if (
                not 1 <= batch_cap <= MAX_CONCURRENCY
                or not 1 <= seq_cap <= self.context
                or not max(batch_cap, seq_cap) <= packed_cap <= batch_cap * seq_cap
            ):
                raise ValueError(
                    f"invalid ENCODE bucket (batch={batch_cap}, tokens={seq_cap}, packed={packed_cap})"
                )


@torch.no_grad()
@with_autotune_effort
def prepare(
    snapshot: Path,
    config: PreparationConfig = PreparationConfig(),
    *,
    progress=None,
    core_storage=None,
    served_model_name: str | None = None,
    served_aliases: tuple[str, ...] | None = None,
) -> PreparedModel:
    """Load weights, autotune b12x operators, and capture the stateless SCORE_F32 ENCODE CUDA graph catalog."""
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    cfg = NemotronDecisionConfig.load(snapshot)
    if config.context > cfg.max_input_tokens:
        raise ValueError(
            f"requested context ({config.context}) exceeds checkpoint max_input_tokens ({cfg.max_input_tokens})"
        )

    buckets = config.resolved_buckets()
    max_packed_tokens = max(packed_cap for _, _, packed_cap in buckets)
    max_batch = max(batch_cap for batch_cap, _, _ in buckets)
    max_active = max(max_batch, config.max_active)
    request_slots = request_capacity(max_active)

    quant = config.quantization
    if cfg.has_checkpoint_quantization:
        weight_label = "Load ModelOpt mixed NVFP4/FP8 Nemotron-3.5-Decision-8B weights"
    elif quant == "mxfp8":
        weight_label = "Load and quantize MXFP8 Nemotron-3.5-Decision-8B weights"
    else:
        weight_label = "Load lossless BF16 Nemotron-3.5-Decision-8B weights"

    before_weights = allocated_tensor_bytes(device)
    with phase(progress, weight_label), transient_storage_context(core_storage):
        weights = load_weights(snapshot, cfg, device, quantization=quant, progress=progress)
    weights_bytes = max(0, allocated_tensor_bytes(device) - before_weights)

    unique_batches = sorted({batch_cap for batch_cap, _, _ in buckets})
    bucket_outputs = {
        batch_cap: torch.zeros((batch_cap, cfg.score_dim), dtype=torch.float32, device=device)
        for batch_cap in unique_batches
    }
    io = EncodeIOBuffers(
        token_ids=torch.full((max_packed_tokens,), cfg.pad_token_id, dtype=torch.int32, device=device),
        positions=torch.zeros((max_packed_tokens,), dtype=torch.int32, device=device),
        query_lengths=torch.zeros((request_slots,), dtype=torch.int32, device=device),
        row_generations=torch.zeros((request_slots,), dtype=torch.int64, device=device),
        live_rows=torch.zeros((1,), dtype=torch.int32, device=device),
        frame_index=torch.zeros((1,), dtype=torch.int32, device=device),
        submission_sequence=torch.zeros((1,), dtype=torch.int64, device=device),
        completion_records=torch.zeros(
            (COMPLETION_FRAMES, request_slots, COMPLETION_RECORD_WORDS),
            dtype=torch.int64,
            device=device,
        ),
        cu_seqlens=torch.zeros((max_batch + 1,), dtype=torch.int32, device=device),
        bucket_outputs=bucket_outputs,
        request_slots=request_slots,
    )
    scratch = EncodeScratch.allocate(cfg, max_packed_tokens, device)

    identity = _snapshot_identity(
        snapshot,
        quantization=quant,
        native_dense_activations=config.native_dense_activations,
    )
    if cfg.has_checkpoint_quantization:
        numerical_policy = "nvfp4-fp8-bf16attn"
        activation_mode = "quantized" if config.native_dense_activations else "auto"
    elif quant == "mxfp8":
        numerical_policy = "mxfp8-qact-bf16attn" if config.native_dense_activations else "mxfp8-bf16attn"
        activation_mode = "quantized" if config.native_dense_activations else "auto"
    else:
        numerical_policy = "bf16"
        activation_mode = "auto"

    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        tuning_replica=config.tuning_replica,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema="nemotron-decision-encode",
        numerical_policy=numerical_policy,
        headroom_bytes=config.headroom_bytes,
        benchmark_storage=core_storage,
    )
    session.__enter__()
    session.set_skip_arena_aux_cublas_seed(True)

    arena = ScratchArena(device)
    session.register_scratch(arena)

    with phase(progress, "Declare Nemotron-3.5-Decision-8B projections and bidirectional varlen attention"):
        encoder = PreparedNemotronDecisionModel(
            cfg,
            weights,
            io,
            scratch,
            device,
            buckets=buckets,
            session=session,
            workspace=arena,
            activation_mode=activation_mode,
        )

    with phase(progress, "Autotune Nemotron-3.5-Decision-8B operators") as stage, transient_storage_context(core_storage):
        session.tune(show_progress=progress is not None, console=stage.console)
    arena.release_preparation()

    buffers = io.execution_buffers()
    forwards = {}
    signatures: dict[str, GraphSignature] = {}
    for batch_cap, seq_cap, packed_cap in buckets:
        graph_name = f"encode_b{batch_cap}_t{seq_cap}_p{packed_cap}"
        out_name = f"scores_b{batch_cap}"

        def _make_forward(bc=batch_cap, sc=seq_cap, pc=packed_cap):
            return lambda: encoder.forward_bucket(bc, sc, pc)

        forwards[graph_name] = _make_forward()
        signatures[graph_name] = GraphSignature(
            kind="encode",
            batch_capacity=batch_cap,
            token_capacity=seq_cap,
            packed_token_capacity=packed_cap,
            inputs=("live_rows", "row_generations", "query_lengths", "token_ids", "positions"),
            output_bindings=(OutputReadback(out_name, rank_zero_only=True),),
        )

    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id if core_storage is not None else torch.cuda.graph_pool_handle()

    def materialize() -> None:
        io.token_ids.fill_(cfg.pad_token_id)
        io.positions.zero_()
        io.query_lengths.zero_()
        io.query_lengths[0] = min(16, config.context)
        io.token_ids[min(16, config.context) - 1] = cfg.readout_token_id
        io.live_rows.fill_(1)
        io.row_generations.zero_()
        io.row_generations[0] = 1
        io.frame_index.zero_()
        io.submission_sequence.fill_(1)
        io.completion_records.zero_()
        io.cu_seqlens.zero_()
        for out_tensor in bucket_outputs.values():
            out_tensor.zero_()

    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        collective=None,
        coordinator=None,
        compile_decoder=False,
        compile_options=None,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
    )
    session.freeze()
    materialize()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot, cfg)
    frontend = prepare_frontend_settings(snapshot)
    model_contract = prepare_model_contract(signatures, cfg)
    resolved_model_id = served_model_name or (
        "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
        if cfg.has_checkpoint_quantization
        else RECIPE.served_model_name
    )
    resolved_aliases = served_aliases or tuple(cp.alias for cp in RECIPE.checkpoints)
    server_config = encode_server_config(
        model_id=resolved_model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=config.context,
        frontend=frontend,
        assets=assets,
        max_active=max_active,
        served_names=resolved_aliases,
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    scratch_tensors = [*scratch.all_tensors(), *io.all_tensors()]
    if arena.tensor is not None:
        scratch_tensors.append(arena.tensor)
    scratch_bytes = sum(t.numel() * t.element_size() for t in scratch_tensors)

    memory_report = dict(
        rank=0,
        world_size=1,
        device=config.device,
        weights_bytes=weights_bytes,
        mapped_host_bytes=0,
        offloaded_bytes=0,
        continuation_bytes=0,
        state_rows=0,
        pages=0,
        page_bytes=0,
        page_tokens=0,
        kv_bytes=0,
        operator_scratch_bytes=scratch_bytes,
        graph_buffer_bytes=0,
        private_buffer_bytes=0,
        graphs=len(graphs),
        free_device_bytes=free_bytes,
        total_device_bytes=total_bytes,
        allocated_tensor_bytes=torch.cuda.memory_allocated(device),
        reserved_tensor_bytes=torch.cuda.memory_reserved(device),
        headroom_bytes=config.headroom_bytes,
    )

    resources = (
        weights,
        io,
        scratch,
        encoder,
        arena,
        session,
        stream,
        graph_pool,
        forwards,
    )

    return PreparedModel(
        rebuild_weights=declare_nemotron_decision_weights(weights),
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures={name: signatures[name] for name in graphs},
        max_active=max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        forwards={name: compiled.get(name, forwards[name]) for name in graphs},
        export_zero_ranges=storage_ranges(scratch_tensors),
        resources=resources,
    )
