# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU SM120 preparation, CUDA graph capture, and export for Nemotron-3.5 Embed/Rerank."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import struct

import torch

from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.encode import encode_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import (
    DEFAULT_BUCKETS,
    NemotronRetrievalConfig,
    VISION_FEATURES_PER_REQUEST,
    VISION_PATCH_CAPACITIES,
)
from .contract import prepare as prepare_contract
from .encoder import EncodeIOBuffers, PreparedNemotronTextEncoder
from .frontend import prepare as prepare_frontend_settings, runtime_assets
from .recipe import EMBED_1B_RECIPE, NemotronRetrievalParameters
from .vision import (
    PreparedNemotronVisionEncoder,
    VisionFeatureArena,
    VisionIOBuffers,
    VisionScratch,
    _build_pixtral_2d_rope,
)
from .weights import load_weights


def _default_parameters() -> NemotronRetrievalParameters:
    return EMBED_1B_RECIPE.parameters


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: NemotronRetrievalParameters = field(default_factory=_default_parameters)
    device: int = 0
    buckets: tuple[tuple[int, int, int], ...] | None = None
    vision_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES

    def __post_init__(self):
        if not isinstance(self.parameters, NemotronRetrievalParameters):
            raise TypeError("Nemotron retrieval PreparationConfig requires NemotronRetrievalParameters")

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def mtp_only(self) -> bool:
        return False

    @property
    def speculative_widths(self) -> tuple[int, ...]:
        return (1,)

    @property
    def speculative_round_shapes(self) -> tuple[()]:
        return ()


class PreparedVisionForward:
    """Picklable top-level callable for one captured Pixtral vision capacity."""

    def __init__(self, encoder: PreparedNemotronVisionEncoder) -> None:
        self.encoder = encoder

    def __call__(self) -> None:
        self.encoder.forward()


class PreparedEncodeBucketForward:
    """Picklable top-level callable for one captured ENCODE bucket."""

    def __init__(
        self,
        encoder: PreparedNemotronTextEncoder,
        token_cap: int,
        batch_cap: int,
        seq_cap: int,
    ) -> None:
        self.encoder = encoder
        self.token_cap = token_cap
        self.batch_cap = batch_cap
        self.seq_cap = seq_cap

    def __call__(self) -> None:
        self.encoder.forward_bucket(self.token_cap, self.batch_cap, self.seq_cap)


def _snapshot_identity(snapshot: Path) -> str:
    h = hashlib.sha256()
    for name in (
        "config.json",
        "processor_config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
    ):
        p = snapshot / name
        if p.is_file():
            h.update(name.encode())
            h.update(p.read_bytes())
    for shard in sorted(snapshot.glob("*.safetensors")):
        h.update(shard.name.encode())
        with shard.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) == 8:
                header_len = struct.unpack("<Q", raw_len)[0]
                h.update(raw_len)
                h.update(f.read(min(header_len, 64 << 20)))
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

    cfg = NemotronRetrievalConfig.load(snapshot)
    raw_buckets = config.buckets if config.buckets is not None else DEFAULT_BUCKETS
    max_active = int(config.max_active)
    if max_active <= 0:
        raise ValueError(f"max_active must be positive, got {max_active}")
    buckets = tuple((p, min(b, max_active), s) for p, b, s in raw_buckets)
    vision_caps = tuple(config.vision_capacities)
    max_patches_needed = cfg.vision.max_patches_per_side ** 2
    if max_patches_needed > max(vision_caps):
        raise ValueError(
            f"vision_capacities max ({max(vision_caps)}) is smaller than checkpoint max patches ({max_patches_needed})"
        )
    max_tokens = max(p for p, _, _ in buckets)
    max_batch = max(b for _, b, _ in buckets)
    out_dim = cfg.out_dim
    out_prefix = "embeddings" if cfg.mode == "embed" else "scores"

    with phase(progress, "Load NVFP4 vision + text weights"), core_storage.transient():
        weights = load_weights(snapshot, cfg, device)

    unique_batches = sorted({b for _, b, _ in buckets})
    bucket_outputs = {
        b: torch.zeros((b, out_dim), dtype=torch.float32, device=device)
        for b in unique_batches
    }
    live_rows = torch.zeros((1,), dtype=torch.int32, device=device)
    row_generations = torch.zeros((max_batch,), dtype=torch.int64, device=device)
    vision_feature_slots = torch.full((max_batch,), -1, dtype=torch.int32, device=device)
    frame_index = torch.zeros((1,), dtype=torch.int32, device=device)
    submission_sequence = torch.zeros((1,), dtype=torch.int64, device=device)
    completion_records = torch.zeros((2, max_active, 17), dtype=torch.int64, device=device)

    io = EncodeIOBuffers(
        token_ids=torch.full((max_tokens,), cfg.pad_token_id, dtype=torch.int32, device=device),
        position_ids=torch.zeros((max_tokens,), dtype=torch.int32, device=device),
        query_lengths=torch.zeros((max_batch,), dtype=torch.int32, device=device),
        row_generations=row_generations,
        vision_feature_slots=vision_feature_slots,
        live_rows=live_rows,
        frame_index=frame_index,
        submission_sequence=submission_sequence,
        completion_records=completion_records,
        bucket_outputs=bucket_outputs,
        max_active=max_active,
    )
    vision_io = VisionIOBuffers.allocate(
        device,
        max_patches=max(vision_caps),
        patch_features=cfg.vision.patch_features,
    )
    vision_arena = VisionFeatureArena.allocate(
        device,
        feature_slots=max_batch,
        text_hidden_size=cfg.hidden_size,
        features_per_request=VISION_FEATURES_PER_REQUEST,
    )

    identity = _snapshot_identity(snapshot)
    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        tuning_replica=config.tuning_replica,
        native_dense_activations=config.native_dense_activations,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema=f"nemotron-retrieval-{cfg.mode}-h{cfg.hidden_size}",
        numerical_policy="nvfp4-bf16attn",
        headroom_bytes=config.headroom_bytes,
        benchmark_storage=core_storage,
    )
    session.__enter__()

    arena = ScratchArena(device)
    session.register_scratch(arena)

    with phase(progress, "Declare Pixtral vision + Ministral 3 text operators"):
        vis_rope_cos, vis_rope_sin = _build_pixtral_2d_rope(
            cfg.vision.max_patches_per_side,
            cfg.vision.head_dim,
            cfg.vision.rope_theta,
            device,
        )
        vision_scratch = VisionScratch.allocate(
            device,
            max_patches=max(vision_caps),
            hidden_size=cfg.vision.hidden_size,
            intermediate_size=cfg.vision.intermediate_size,
            num_heads=cfg.vision.num_attention_heads,
            head_dim=cfg.vision.head_dim,
            patches_per_feature=cfg.vision.patches_per_feature,
            text_hidden_size=cfg.hidden_size,
        )
        vision_encoders: dict[int, PreparedNemotronVisionEncoder] = {}
        for cap in vision_caps:
            vision_encoders[cap] = PreparedNemotronVisionEncoder(
                cfg,
                weights.vision,
                vision_io,
                vision_arena,
                vision_scratch,
                completion_records,
                frame_index,
                submission_sequence,
                capacity=cap,
                device=device,
                session=session,
                workspace=arena,
                rope_cos=vis_rope_cos,
                rope_sin=vis_rope_sin,
            )

        text_encoder = PreparedNemotronTextEncoder(
            cfg,
            weights,
            io,
            vision_arena,
            buckets=buckets,
            device=device,
            session=session,
            workspace=arena,
        )

    with phase(progress, "Autotune b12x operators") as stage, core_storage.transient():
        session.tune(show_progress=progress is not None, console=stage.console)
    arena.release_preparation()

    buffers: dict[str, torch.Tensor] = {
        "frame_index": frame_index,
        "submission_sequence": submission_sequence,
        "completion_records": completion_records,
        "live_rows": live_rows,
        "row_generations": row_generations,
        "vision_feature_slots": vision_feature_slots,
        "token_ids": io.token_ids,
        "prompt_positions": io.position_ids,
        "query_lengths": io.query_lengths,
        **vision_io.buffers(),
    }
    for b, tensor in bucket_outputs.items():
        buffers[f"{out_prefix}_b{b}"] = tensor

    forwards = {}
    signatures = {}

    for cap in vision_caps:
        gname = f"vision_p{cap}"
        forwards[gname] = PreparedVisionForward(vision_encoders[cap])
        signatures[gname] = GraphSignature(
            kind="vision",
            batch_capacity=1,
            token_capacity=cap,
            inputs=tuple(vision_io.buffers().keys()),
            output_bindings=(),
        )

    for token_cap, batch_cap, seq_cap in buckets:
        t_cap = min(seq_cap, token_cap, cfg.max_seq_len)
        gname = f"encode_p{token_cap}_b{batch_cap}_t{t_cap}"
        out_name = f"{out_prefix}_b{batch_cap}"
        forwards[gname] = PreparedEncodeBucketForward(text_encoder, token_cap, batch_cap, t_cap)
        signatures[gname] = GraphSignature(
            kind="encode",
            batch_capacity=batch_cap,
            token_capacity=t_cap,
            packed_token_capacity=token_cap,
            inputs=(
                "live_rows",
                "row_generations",
                "query_lengths",
                "token_ids",
                "prompt_positions",
                "vision_feature_slots",
            ),
            output_bindings=(OutputReadback(out_name, rank_zero_only=True),),
        )

    stream = torch.cuda.Stream(device=device)
    graph_pool = core_storage.graph_pool.id

    def materialize():
        io.token_ids.fill_(cfg.pad_token_id)
        io.position_ids.zero_()
        io.query_lengths.zero_()
        io.query_lengths[0] = min(16, cfg.max_seq_len)
        io.live_rows.fill_(1)
        io.row_generations.zero_()
        io.row_generations[0] = 1
        io.vision_feature_slots.fill_(-1)
        io.frame_index.zero_()
        io.submission_sequence.fill_(1)
        io.completion_records.zero_()
        vision_io.vision_pixel_values.zero_()
        vision_io.vision_position_ids.zero_()
        vision_io.vision_cu_seqlens.zero_()
        vision_io.vision_cu_seqlens[1] = 4
        vision_io.vision_num_patches.fill_(4)
        vision_io.vision_slot.zero_()
        vision_io.vision_generation.fill_(1)
        vision_io.vision_feature_offset.zero_()
        vision_io.vision_feature_slot.zero_()
        vision_arena.arena.zero_()
        for t in bucket_outputs.values():
            t.zero_()

    def reset_idle():
        io.token_ids.fill_(cfg.pad_token_id)
        io.position_ids.zero_()
        io.query_lengths.zero_()
        io.live_rows.zero_()
        io.row_generations.zero_()
        io.vision_feature_slots.fill_(-1)
        io.frame_index.zero_()
        io.submission_sequence.zero_()
        io.completion_records.zero_()
        vision_io.vision_pixel_values.zero_()
        vision_io.vision_position_ids.zero_()
        vision_io.vision_cu_seqlens.zero_()
        vision_io.vision_num_patches.zero_()
        vision_io.vision_slot.fill_(-1)
        vision_io.vision_generation.zero_()
        vision_io.vision_feature_offset.zero_()
        vision_io.vision_feature_slot.fill_(-1)
        vision_arena.arena.zero_()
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
        compile_decoder=config.compile_decoder,
        compile_options=None,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize,
        warmup_storage=core_storage,
        compile_kinds=("encode", "vision") if config.compile_decoder else (),
    )
    session.freeze()
    reset_idle()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot)
    frontend = prepare_frontend_settings(snapshot, cfg)
    model_contract = prepare_contract(signatures, cfg, feature_slots=max_batch, vision_caps=vision_caps)
    server_config = encode_server_config(
        model_id=cfg.served_model_name,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=cfg.max_seq_len,
        frontend=frontend,
        assets=assets,
        max_active=max_active,
        served_names=(cfg.served_model_name, snapshot.name),
    )

    free, total = torch.cuda.mem_get_info(device)
    # Only truly zero-initialized disposable scratch/arena/output buffers go into export_zero_ranges
    # (step-input sentinel buffers such as vision_slot=-1, vision_feature_slots=-1, and
    # token_ids=pad_token_id are preserved verbatim).
    scratch_tensors = [
        completion_records,
        vision_arena.arena,
        *bucket_outputs.values(),
        text_encoder._hidden_buf,
        text_encoder._norm_buf, text_encoder._q_buf, text_encoder._k_buf, text_encoder._v_buf,
        text_encoder._attn_out, text_encoder._o_buf, text_encoder._gate_buf, text_encoder._up_buf,
        text_encoder._down_buf, text_encoder._pooled_buf, text_encoder._cu_seqlens,
        *vision_scratch.all_tensors(),
    ]
    if arena.tensor is not None:
        scratch_tensors.append(arena.tensor)
    scratch_bytes = sum(t.numel() * t.element_size() for t in scratch_tensors)

    memory = dict(
        rank=0,
        world_size=1,
        device=config.device,
        weights_bytes=max(0, torch.cuda.memory_allocated(device) - scratch_bytes),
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
        weights, io, vision_io, vision_arena, vision_scratch, text_encoder, *vision_encoders.values(),
        session, stream, graph_pool, forwards, arena,
        frame_index, submission_sequence, completion_records, live_rows, row_generations,
    ]

    return PreparedModel(
        rebuild_weights=declare_weights(weights, components=("vision", "embed_tokens", "norm", "score")),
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
