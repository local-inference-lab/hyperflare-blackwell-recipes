# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU SM120 preparation, b12x autotuning, CUDA graph capture, and export for XLM-R encoder/reranker."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path

import torch

from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.encode import encode_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import XlmrEncoderConfig, default_buckets_for
from .contract import prepare as prepare_contract
from .encoder import EncodeIOBuffers, EncodeScratch, PreparedXlmrEncoder
from .frontend import prepare as prepare_frontend_settings, runtime_assets
from .recipe import EMBED_RECIPE, XlmrEncoderParameters
from .weights import load_weights


def _default_parameters() -> XlmrEncoderParameters:
    return EMBED_RECIPE.parameters


def resolve_precision(params: XlmrEncoderParameters) -> tuple[bool, bool, str]:
    """Map --online-mxfp8 + --online-mxfp8-scope to (online_mxfp8, fp8_attn, numerical_policy)."""
    if not params.online_mxfp8.enabled:
        return False, False, "bf16"
    scope = params.online_mxfp8.effective_scope
    if scope == "mxfp8-fp8attn":
        return True, True, "mxfp8-fp8fmha"
    if scope == "mxfp8":
        return True, False, "mxfp8-bf16attn"
    raise ValueError(f"unsupported xlm_roberta_encoder online_mxfp8 scope: {scope!r}")


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: XlmrEncoderParameters = field(default_factory=_default_parameters)
    device: int = 0
    buckets: tuple[tuple[int, int, int], ...] | None = None
    tune_cache_dir: str | None = None

    def __post_init__(self):
        if not isinstance(self.parameters, XlmrEncoderParameters):
            raise TypeError("XLM-RoBERTa encoder PreparationConfig requires XlmrEncoderParameters")


def _snapshot_identity(snapshot: Path) -> str:
    h = hashlib.sha256()
    for name in ("config.json", "tokenizer.json", "fp8_attn_scales.json"):
        p = snapshot / name
        if p.is_file():
            h.update(name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


@torch.no_grad()
@with_autotune_effort
def prepare(
    snapshot: Path,
    config: PreparationConfig = PreparationConfig(),
    *,
    progress=None,
    core_storage,
) -> PreparedModel:
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    cfg = XlmrEncoderConfig.load(snapshot)
    online_mxfp8, fp8_attn, numerical_policy = resolve_precision(config.parameters)
    buckets = config.buckets if config.buckets is not None else default_buckets_for(cfg.max_seq_len)
    max_tokens = max(p for p, _, _ in buckets)
    max_batch = max(b for _, b, _ in buckets)
    out_dim = cfg.hidden_size if cfg.mode == "embed" else cfg.num_labels
    out_prefix = "embeddings" if cfg.mode == "embed" else "scores"

    weight_label = "Load and pack MXFP8 weights" if online_mxfp8 else "Load BF16 weights"
    with phase(progress, weight_label):
        weights = load_weights(snapshot, cfg, device, online_mxfp8=online_mxfp8, fp8_attn=fp8_attn)

    unique_batches = sorted({b for _, b, _ in buckets})
    bucket_outputs = {
        b: torch.zeros((b, out_dim), dtype=torch.float32, device=device)
        for b in unique_batches
    }
    max_active = max(max_batch, int(config.max_active))
    live_rows = torch.zeros((1,), dtype=torch.int32, device=device)
    row_generations = torch.zeros((max_batch,), dtype=torch.int64, device=device)
    frame_index = torch.zeros((1,), dtype=torch.int32, device=device)
    submission_sequence = torch.zeros((1,), dtype=torch.int64, device=device)
    completion_records = torch.zeros((2, max_active, 17), dtype=torch.int64, device=device)

    io = EncodeIOBuffers(
        token_ids=torch.full((max_tokens,), cfg.pad_token_id, dtype=torch.int32, device=device),
        position_ids=torch.full((max_tokens,), cfg.pad_token_id + 1, dtype=torch.int32, device=device),
        query_lengths=torch.zeros((max_batch,), dtype=torch.int32, device=device),
        row_generations=row_generations,
        live_rows=live_rows,
        frame_index=frame_index,
        submission_sequence=submission_sequence,
        completion_records=completion_records,
        cu_seqlens=torch.zeros((max_batch + 1,), dtype=torch.int32, device=device),
        output=bucket_outputs[max_batch],
        bucket_outputs=bucket_outputs,
        max_active=max_active,
    )
    scratch = EncodeScratch.allocate(
        device, max_tokens=max_tokens, online_mxfp8=online_mxfp8, fp8_attn=fp8_attn,
    )

    identity = _snapshot_identity(snapshot)
    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        tuning_replica=config.tuning_replica,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema=f"xlmr-encoder-{cfg.mode}",
        numerical_policy=numerical_policy,
        headroom_bytes=config.headroom_bytes,
        benchmark_storage=core_storage,
    )
    session.__enter__()

    arena = None
    if not fp8_attn:
        arena = ScratchArena(device)
        session.register_scratch(arena)

    with phase(progress, "Compile CuTe-DSL and declare encoder operators"):
        encoder = PreparedXlmrEncoder(
            cfg,
            weights,
            io,
            scratch,
            device,
            session=session,
            workspace=arena,
            buckets=buckets,
            online_mxfp8=online_mxfp8,
            fp8_attn=fp8_attn,
        )

    with phase(progress, "Autotune encoder operators") as stage, core_storage.transient():
        session.tune(show_progress=progress is not None, console=stage.console)
    if arena is not None:
        arena.release_preparation()

    buffers: dict[str, torch.Tensor] = {
        "frame_index": frame_index,
        "submission_sequence": submission_sequence,
        "completion_records": completion_records,
        "live_rows": live_rows,
        "row_generations": row_generations,
        "token_ids": io.token_ids,
        "prompt_positions": io.position_ids,
        "query_lengths": io.query_lengths,
    }
    for b, tensor in bucket_outputs.items():
        buffers[f"{out_prefix}_b{b}"] = tensor

    forwards = {}
    signatures = {}
    for token_cap, batch_cap, seq_cap in buckets:
        t_cap = min(seq_cap, token_cap, cfg.max_seq_len)
        gname = f"encode_p{token_cap}_b{batch_cap}_t{t_cap}"
        out_name = f"{out_prefix}_b{batch_cap}"

        def _make_fn(tc=token_cap, bc=batch_cap, sc=t_cap):
            return lambda: encoder.forward_bucket(tc, bc, sc)

        forwards[gname] = _make_fn()
        signatures[gname] = GraphSignature(
            kind="encode",
            batch_capacity=batch_cap,
            token_capacity=t_cap,
            packed_token_capacity=token_cap,
            inputs=("live_rows", "row_generations", "query_lengths", "token_ids", "prompt_positions"),
            output_bindings=(OutputReadback(out_name, rank_zero_only=True),),
        )

    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id

    def materialize():
        io.token_ids.fill_(cfg.pad_token_id)
        io.position_ids.fill_(cfg.pad_token_id + 1)
        io.query_lengths.zero_()
        io.query_lengths[0] = min(16, cfg.max_seq_len)
        io.live_rows.fill_(1)
        io.row_generations.zero_()
        io.row_generations[0] = 1
        io.frame_index.zero_()
        io.submission_sequence.fill_(1)
        io.completion_records.zero_()
        io.cu_seqlens.zero_()
        for t in bucket_outputs.values():
            t.zero_()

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
        compile_kinds=(),
    )
    session.freeze()
    materialize()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot)
    frontend = prepare_frontend_settings(snapshot)
    model_contract = prepare_contract(signatures, cfg)
    server_config = encode_server_config(
        model_id=snapshot.name,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=cfg.max_seq_len,
        frontend=frontend,
        assets=assets,
        max_active=max_active,
    )

    free, total = torch.cuda.mem_get_info(device)
    weights_bytes = sum(t.numel() * t.element_size() for t in weights.all_tensors())
    scratch_tensors = [
        *scratch.all_tensors(),
        frame_index, submission_sequence, completion_records, live_rows, row_generations,
        io.token_ids, io.position_ids, io.query_lengths, io.cu_seqlens,
        *bucket_outputs.values(),
    ]
    if arena is not None and arena.tensor is not None:
        scratch_tensors.append(arena.tensor)
    scratch_bytes = sum(t.numel() * t.element_size() for t in scratch_tensors)

    memory = dict(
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
        free_device_bytes=free,
        total_device_bytes=total,
        allocated_tensor_bytes=torch.cuda.memory_allocated(device),
        reserved_tensor_bytes=torch.cuda.memory_reserved(device),
        headroom_bytes=config.headroom_bytes,
    )

    resources = [
        weights, io, scratch, encoder, session, stream, graph_pool, forwards,
        frame_index, submission_sequence, completion_records, live_rows, row_generations,
    ]
    if arena is not None:
        resources.append(arena)

    return PreparedModel(
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures={name: signatures[name] for name in graphs},
        max_active=max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        forwards={name: compiled.get(name, forwards[name]) for name in graphs},
        export_zero_ranges=storage_ranges(scratch_tensors),
        resources=tuple(resources),
    )
