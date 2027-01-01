# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TP1 SM103 Parallax preparation for Amazon Ergo and Ergo-dspark."""

from copy import copy
from dataclasses import dataclass, field, replace
import gc
import hashlib
import json
from pathlib import Path

import torch
from b12x.preparation import get_active_sm_count

from hyperflare_recipes.components.ergo_qk_norm_rope import precompute_ergo_inv_freq
from hyperflare_recipes.components.sampling_grammar import SAMPLING_GRAMMAR_INPUTS
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
)
from hyperflare_recipes.components.sm103_router import (
    SM103_ROUTER_MAX_ROWS,
    SM103RouterWorkspace,
    declare_sm103_router_plans,
    sm103_router_splits,
)
from ignition.components.capacity import (
    batch_capacities,
    packed_speculative_shapes,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.contract import history_region
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import GraphBufferPool, ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .config import ErgoSM103Config, ModelConfig, PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import PreparedErgoDecoder, Scratch
from .dspark import SpeculativePreparation
from .ffn import MOE_MAX_CHUNK_TOKENS
from .frontend import prepare_frontend, runtime_assets
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import ErgoParameters, RECIPE, _DEFAULT_PARAMETERS
from .weights import ModelWeights


def _default_parameters() -> ErgoParameters:
    return _DEFAULT_PARAMETERS


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for TP1 SM103 Ergo."""

    parameters: ErgoParameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    context: int = 1_048_576
    sm103: ErgoSM103Config | None = None
    draft_checkpoint: str | None = None
    max_layers: int | None = None
    packed_verification: bool | None = None
    draft_prefix_selection: str | None = None

    @property
    def dspark(self) -> bool:
        return self.parameters.speculation is not None and self.draft_checkpoint is not None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    def __post_init__(self):
        if not isinstance(self.parameters, ErgoParameters):
            raise TypeError("Ergo PreparationConfig requires ErgoParameters")
        if len(self.devices) != 1 or type(self.devices[0]) is not int or self.devices[0] < 0:
            raise ValueError("Ergo SM103 preparation requires exactly one GPU ordinal")
        if not PAGE_TOKENS <= self.context <= 1_048_576 or self.context % PAGE_TOKENS:
            raise ValueError("Ergo context must be 128-aligned in [128, 1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("Ergo prefill chunk size must be 64-aligned in [64, context]")
        request_capacity(self.max_active)
        if self.dspark and max(self.speculative_widths, default=1) > 8:
            raise ValueError("Ergo-dspark supports at most seven draft tokens (width 8)")
        spec = self.parameters.speculation
        drafting = self.dspark and max(self.speculative_widths, default=1) > 1
        default_packed = (
            spec.packed_verification
            if (drafting and spec is not None and spec.fixed_width is None)
            else False
        )
        if self.packed_verification is None:
            object.__setattr__(self, "packed_verification", default_packed)
        default_prefix = (
            spec.draft_prefix_selection
            if (drafting and spec is not None and self.packed_verification == spec.packed_verification)
            else ("gpu" if self.packed_verification else "cpu")
        )
        if self.draft_prefix_selection is None:
            object.__setattr__(self, "draft_prefix_selection", default_prefix)
        if type(self.packed_verification) is not bool or self.draft_prefix_selection not in ("cpu", "gpu"):
            raise ValueError("Ergo-dspark requires a boolean packed mode and cpu/gpu prefix selection")
        if not drafting and (self.packed_verification or self.draft_prefix_selection != "cpu"):
            raise ValueError("packed GPU speculation requires positive DSpark draft depth")
        if self.packed_verification and self.speculative_fixed_width is not None:
            raise ValueError("Ergo-dspark packed verification requires adaptive (unfixed) speculative widths")
        if self.packed_verification and self.draft_prefix_selection != "gpu":
            raise ValueError("Ergo-dspark packed verification requires draft_prefix_selection='gpu'")
        if not self.packed_verification and self.draft_prefix_selection != "cpu":
            raise ValueError("Ergo-dspark GPU draft prefix selection requires packed_verification=True")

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
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.dspark:
            return ()
        widths = (1,) if self.packed_verification else self.speculative_widths
        return speculative_shapes(self.max_active, widths, self.speculative_token_capacity)

    @property
    def packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.dspark or not self.packed_verification:
            return ()
        return packed_speculative_shapes(
            self.max_active,
            max(self.speculative_widths),
            self.speculative_token_capacity,
            self.speculative_graph_budget or 64,
        )

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        if not self.dspark:
            return ()
        if self.packed_verification:
            width = max(self.speculative_widths)
            return (
                *((batch, w, batch * w) for batch, w in self.speculative_shapes),
                *((batch, width, packed) for batch, packed in self.packed_speculative_shapes),
            )
        from ignition.components.capacity import parallel_speculative_shapes

        return parallel_speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
            self.speculative_graph_budget or 64,
            fixed_width=self.speculative_fixed_width,
        )

    @property
    def decode_tokens(self) -> int:
        return max(
            (
                self.request_capacity,
                *(batch * w for batch, w in self.speculative_shapes),
                *(packed for _, packed in self.packed_speculative_shapes),
                *(packed for _, _, packed in self.speculative_round_shapes),
            ),
            default=self.request_capacity,
        )

    @property
    def decode_samples(self) -> int:
        max_w = max(self.speculative_widths, default=1) if self.dspark else 1
        return max(
            (
                self.decode_tokens,
                self.request_capacity * max_w,
                *(batch * width for batch, width, _ in self.speculative_round_shapes),
            ),
            default=self.request_capacity,
        )

    @property
    def completion_token_capacity(self) -> int:
        return max(self.speculative_widths, default=1) if self.dspark else 1


def _prime_flashinfer_cute_dsl_alpha_one(device: torch.device) -> None:
    """Prime FlashInfer's per-device CuTe-DSL alpha=1.0 tensor in persistent core storage.

    FlashInfer's MXFP8/FP4 CuTe-DSL GEMM launcher caches an internal ``tensor([1.0])`` per
    device on first launch (``_prepare_alpha_for_launch`` in ``gemm_mm_fp4_cute_dsl``).
    Allocating that tensor inside ``core_storage.transient()`` pins the transient pool and
    leaves captured CUDA graphs pointing outside exported core storage. Guard the symbol
    lookup so upstream removal degrades cleanly and an incompatible cache type fails clearly.
    """
    from ignition.preparation.persistent import persistent_copy
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    try:
        from flashinfer.gemm import gemm_mm_fp4_cute_dsl as _fi_fp4_cute_dsl
    except ImportError:
        return
    cache = getattr(_fi_fp4_cute_dsl, "_CUTE_DSL_ALPHA_ONE_CACHE", None)
    if cache is None:
        return
    if not isinstance(cache, dict):
        raise RuntimeError(
            "FlashInfer gemm_mm_fp4_cute_dsl._CUTE_DSL_ALPHA_ONE_CACHE has unexpected type "
            f"{type(cache).__name__}; update _prime_flashinfer_cute_dsl_alpha_one"
        )
    if device not in cache:
        alpha_one = persistent_copy(torch.tensor([1.0], dtype=torch.float32, device=device))
        record_numeric_tensor(alpha_one)
        cache[device] = alpha_one


def _configure_deep_gemm_num_sms(sm103, device: torch.device) -> int:
    """Configure DeepGEMM's SM budget from Green Context or active SMs and return compute SMs."""
    import deep_gemm

    if sm103.dynamic_mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms

        _, compute_sm_count = query_green_context_compute_sms(
            device.index, sm103.dynamic_mover.worker_sm_count
        )
        deep_gemm.set_num_sms(compute_sm_count)
        return compute_sm_count
    deep_gemm.set_num_sms(int(get_active_sm_count(device)))
    return 0


@torch.no_grad()
@with_autotune_effort
def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage=None):
    """Prepare Amazon Ergo for single-GPU SM103 Parallax execution and Flare core export."""
    if core_storage is None:
        raise ValueError("Ergo preparation requires core storage")
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("Ergo SM103 Parallax preparation requires an SM103 GPU")
    shard = TensorParallelShard(0, 1)

    with phase(progress, "Inspect Ergo checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        model_cfg = ModelConfig.load(snapshot, draft_checkpoint=config.draft_checkpoint if config.dspark else None)
        p = config.parameters
        use_calibrated_split = (
            config.sm103 is None
            and config.max_layers is None
            and model_cfg.layers == 64
            and model_cfg.num_experts == 256
            and p.sm103_split_tier
            and p.sm103_hbm_experts == 190
            and p.sm103_hbm_down_experts == 8
            and p.sm103_host_lane_clusters == 6
            and not p.sm103_inline_csf
            and p.sm103_host_embed_tokens
            and p.sm103_online_mxfp8
            and p.sm103_stream_overlap
            and p.sm103_nvfp4_shared
            and not p.sm103_nvfp4_dspark_mlp
        )
        use_calibrated_legacy = (
            config.sm103 is None
            and config.max_layers is None
            and model_cfg.layers == 64
            and model_cfg.num_experts == 256
            and not p.sm103_split_tier
            and p.sm103_hbm_experts == 102
            and p.sm103_dynamic_cache_experts == 54
            and p.sm103_host_lane_clusters == 6
            and p.sm103_inline_csf
            and p.sm103_host_embed_tokens
            and p.sm103_online_mxfp8
            and p.sm103_stream_overlap
        )
        if config.sm103 is not None:
            sm103 = (
                replace(config.sm103, context=config.context)
                if config.sm103.context != config.context
                else config.sm103
            )
        elif use_calibrated_split:
            sm103 = ErgoSM103Config.calibrated(
                context=config.context,
                split_tier=True,
                split_scale_max_clamp_delta=p.sm103_split_scale_max_clamp_delta,
                split_scale_max_clamped_scales=p.sm103_split_scale_max_clamped_scales,
            )
        elif use_calibrated_legacy:
            sm103 = ErgoSM103Config.calibrated(context=config.context, split_tier=False)
        else:
            sm103 = ErgoSM103Config.uniform(
                model_cfg,
                hbm_experts_per_layer=p.sm103_hbm_experts,
                dynamic_cache_experts=p.sm103_dynamic_cache_experts,
                host_lane_clusters=p.sm103_host_lane_clusters,
                inline_csf=p.sm103_inline_csf,
                host_embed_tokens=p.sm103_host_embed_tokens,
                online_mxfp8=p.sm103_online_mxfp8,
                stream_overlap=p.sm103_stream_overlap,
                context=config.context,
                split_tier=p.sm103_split_tier,
                hbm_down_experts=p.sm103_hbm_down_experts,
                nvfp4_shared=p.sm103_nvfp4_shared,
                nvfp4_dspark_mlp=p.sm103_nvfp4_dspark_mlp,
                split_scale_max_clamp_delta=(
                    (1 if p.sm103_split_tier else 0)
                    if p.sm103_split_scale_max_clamp_delta is None
                    else p.sm103_split_scale_max_clamp_delta
                ),
                split_scale_max_clamped_scales=(
                    (8 if p.sm103_split_tier else 0)
                    if p.sm103_split_scale_max_clamped_scales is None
                    else p.sm103_split_scale_max_clamped_scales
                ),
            )

    compute_sm_count = _configure_deep_gemm_num_sms(sm103, device)

    max_capacity = max(config.prefill_chunk_size, config.decode_tokens)
    moe_capacity = (
        max(min(config.prefill_chunk_size, MOE_MAX_CHUNK_TOKENS), config.decode_tokens)
        if sm103.split_tier
        else max_capacity
    )

    weights = ModelWeights.load(
        snapshot,
        device,
        sm103=sm103,
        max_capacity=max_capacity,
        moe_capacity=moe_capacity,
        kernel_cache=config.kernel_cache,
        storage=core_storage,
        draft_checkpoint=config.draft_checkpoint,
        dspark=config.dspark,
        progress=progress,
        max_layers=config.max_layers,
        checkpoint_revision=RECIPE.checkpoints[0].revision,
    )
    gc.collect()
    release_unused()
    torch.cuda.empty_cache()

    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    with phase(progress, "Allocate Ergo continuation pool and session"):
        layout = continuation_layout(weights.config, shard, dspark=config.dspark)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete Ergo continuation row")
        slots = config.request_capacity
        blocks = config.context // PAGE_TOKENS
        state_rows = snapshots + slots
        initial_pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        bytes_per_page = page_bytes(weights.config, shard, dspark=config.dspark)
        total_memory = torch.cuda.mem_get_info(device)[1]
        max_row_bytes = min(total_memory, 64 << 30)
        max_page_bytes = min(total_memory, 160 << 30)

        pool = ContinuationPool.allocate(
            weights.config,
            shard,
            state_rows + 1,
            initial_pages,
            device,
            storage=core_storage,
            maximum_pages=max(initial_pages, max_page_bytes // bytes_per_page),
            maximum_rows=max(state_rows + 1, max_row_bytes // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + 2 * slots),
            dspark=config.dspark,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=weights.config.vocab_size, capacity=slots)
        inputs = BatchInputs.allocate(max_capacity, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=weights.config.vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device
        )

        identity = hashlib.sha256(
            json.dumps(
                {
                    "config": weights.config.text,
                    "draft": None if weights.config.draft is None else weights.config.draft.text,
                    "headers": [s.header_sha256 for s in manifest.shards],
                    "sm103": sm103.to_dict(),
                    "contract": "ergo.sm103-parallax.v1",
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="ergo-sm103-parallax",
            numerical_policy="default",
            coordinator=None,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=sm103.stream_overlap)
        session.register_scratch(arena)
        graph_buffers = GraphBufferPool(device, chunk_bytes=2 << 20)

        from ignition.preparation.persistent import persistent_copy
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        cos_sin_cache = persistent_copy(
            precompute_ergo_inv_freq(
                head_dim=weights.config.attention(0).head_dim,
                rope_theta=weights.config.attention(0).theta,
                device=device,
            )
        )
        record_numeric_tensor(cos_sin_cache)

        # Shared SM103 PDL BF16 sigmoid router workspace for all decode/verify row counts <= 64.
        small_rows = sorted(
            {
                r
                for r in (
                    *config.batch_capacities,
                    *config.prefill_capacities,
                    *(packed for _, _, packed in config.speculative_round_shapes),
                )
                if 1 <= r <= SM103_ROUTER_MAX_ROWS
            }
        )
        router_workspace = None
        aux_stream = torch.cuda.Stream(device=device, priority=-1)
        aux_stream_handle = int(aux_stream.cuda_stream)
        router_plans = ()
        router_handles = {}
        if small_rows:
            router_workspace = SM103RouterWorkspace(
                max_rows=SM103_ROUTER_MAX_ROWS,
                max_experts=weights.config.num_experts,
                splits=sm103_router_splits(weights.config.hidden_size),
                device=device,
            )
            router_plans, router_handles = declare_sm103_router_plans(
                small_rows,
                experts=weights.config.num_experts,
                hidden=weights.config.hidden_size,
                top_k=weights.config.top_k,
                workspace=router_workspace,
                kernel_cache=config.kernel_cache,
                device=device,
                session=session,
                name="ergo.sm103_router",
                scoring="sigmoid",
            )

        prefill_storage = Scratch.allocate(
            weights.config, shard, config.prefill_chunk_size, 1, device, buffers=graph_buffers.cursor()
        )
        decoder_storage = Scratch.allocate(
            weights.config, shard, config.decode_tokens, config.decode_samples, device, buffers=graph_buffers.cursor()
        )
        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, sampling_grammar_enabled=requests.grammar_enabled,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        forwards, signatures, metadata, scratch = {}, {}, {}, {}

        speculation = None
        confidence = None
        draft_depth = max(config.speculative_widths) - 1 if config.dspark else 0
        use_packed_confidence = bool(config.packed_verification and config.draft_prefix_selection == "gpu")
        if config.dspark:
            speculation = SpeculativePreparation(
                weights,
                pool,
                requests,
                inputs,
                decoder_storage,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                workspace=arena,
                cos_sin_cache=cos_sin_cache,
                router_workspace=router_workspace,
                router_handles=router_handles,
                aux_stream_handle=aux_stream_handle,
                compute_sm_count=compute_sm_count,
            )
            if draft_depth > 0 and weights.draft is not None and weights.draft.confidence_head is not None:
                confidence = core_storage.host_allocate("proposal_confidence", (2, slots, draft_depth), torch.float32)
                buffers["proposal_confidence"] = confidence.device_view
                if use_packed_confidence:
                    buffers["speculative_prefix_limits"] = torch.zeros(slots, dtype=torch.int32, device=device)
            elif use_packed_confidence:
                raise ValueError(
                    "Ergo-dspark GPU packed verification requires a draft checkpoint with confidence_head"
                )

    scoring = PromptScoring.allocate(
        config, device, buffers, frame=frame, group=None, ipc=None, runtime=None, coordinator=None
    )
    del manifest

    modes = serving_modes(config.dspark, config.mtp_only)
    count = (
        len(modes) * (prefill_graph_count(config.prefill_capacities, scoring) + 4 * len(config.batch_capacities))
        + len(config.speculative_round_shapes)
        + (len(config.batch_capacities) if False in modes else 0)
    )
    with phase(progress, "Construct Ergo graph catalog", total=count) as stage:

        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
                draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
            )
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), *SAMPLING_GRAMMAR_INPUTS)
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                config.prefill_capacities, () if enabled else config.batch_capacities, scoring
            ):
                for capacity in capacities:
                    rows = 1 if mode == "prefill" else capacity
                    name = f"{kind}{capacity}" + (suffix if mode == "prefill" else "")
                    metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                    storage_s = prefill_storage if mode == "prefill" else decoder_storage
                    scratch[name] = storage_s.rows(capacity, rows)
                    decoder = PreparedErgoDecoder(
                        mode_weights,
                        None,
                        scratch[name],
                        metadata[name],
                        pool,
                        mode=mode,
                        session=session,
                        name=name,
                        workspace=arena,
                        cos_sin_cache=cos_sin_cache,
                        router_workspace=router_workspace,
                        router_handles=router_handles,
                        aux_stream_handle=aux_stream_handle,
                        compute_sm_count=compute_sm_count,
                        scoring=scoring if kind == "scored_prefill" else None,
                    )
                    batch = PreparedBatch(inputs, requests, metadata[name], mode=mode, shard=shard, pool=pool)
                    forward = PreparedGeneration(
                        decoder,
                        batch,
                        completion,
                        frame,
                        sequence,
                        runtime=None,
                        coordinator=None,
                        session=session,
                        name=f"{name}.generation",
                        workspace=arena,
                        context_factory=None if (speculation is None or not enabled) else speculation.forwards.context,
                    )
                    add(
                        name,
                        forward,
                        kind,
                        rows,
                        capacity if mode == "prefill" else 1,
                        forward_inputs,
                        enabled=enabled,
                    )

        if speculation is not None:
            from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

            if use_packed_confidence:
                if confidence is None or not config.packed_speculative_shapes or draft_depth <= 0:
                    raise ValueError(
                        "Ergo-dspark GPU packed verification requires confidence_head, packed_speculative_shapes, "
                        "and positive draft depth"
                    )
                from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound

                proposals = {}
                for batch_sz in config.batch_capacities:
                    prop_name = f"proposal{batch_sz}x{draft_depth + 1}"
                    source = PreparedParallelDraftRound(
                        copy(speculation), batch_sz, draft_depth + 1, prop_name, proposal_only=True
                    )
                    source.prepare()
                    proposals[batch_sz] = source
                for batch_sz, width in sorted(
                    config.speculative_shapes, key=lambda shape: shape[0] * shape[1], reverse=True
                ):
                    name = f"speculative{batch_sz}x{width}"
                    forward = PreparedParallelDraftRound(
                        copy(speculation), batch_sz, width, name, generate_proposals=True
                    )
                    forward.prepare()
                    add(name, forward, "speculative", batch_sz, width, forward_inputs, enabled=True)
                packed_inputs = tuple(field for field in forward_inputs if field != "query_lengths") + (
                    "speculative_prefix_limits",
                )
                width = max(config.speculative_widths)
                for batch_sz, packed in sorted(
                    config.packed_speculative_shapes, key=lambda shape: (shape[1], shape[0]), reverse=True
                ):
                    name = f"packed-speculative{batch_sz}x{width}-drafts{draft_depth}-tokens{packed}"
                    target = PreparedParallelDraftRound(
                        copy(speculation),
                        batch_sz,
                        width,
                        name + ".target",
                        generate_proposals=False,
                        target_token_capacity=packed,
                    )
                    target.prepare()
                    forward = PreparedPackedSpeculativeRound(
                        proposals[batch_sz],
                        target,
                        buffers["speculative_prefix_limits"],
                        confidence.device_view,
                        name=name,
                    )
                    add(
                        name,
                        forward,
                        "speculative",
                        batch_sz,
                        width,
                        packed_inputs,
                        enabled=True,
                        packed_tokens=packed,
                        draft_tokens=draft_depth,
                    )
            else:
                for batch_sz, width, packed in sorted(
                    config.speculative_round_shapes, key=lambda shape: (shape[2], shape[0]), reverse=True
                ):
                    name = f"speculative{batch_sz}x{width}-tokens{packed}"
                    forward = PreparedParallelDraftRound(
                        speculation,
                        batch_sz,
                        width,
                        name,
                        target_token_capacity=packed,
                    )
                    forward.prepare()
                    add(name, forward, "speculative", batch_sz, width, forward_inputs, enabled=True, packed_tokens=packed)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(
                    mode_weights,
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
                    name=name,
                    workspace=arena,
                )
                add(name, forward, "resume", capacity, 1, (*row_inputs, *SAMPLING_GRAMMAR_INPUTS), enabled=enabled)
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
                        runtime=None,
                        coordinator=None,
                        session=session,
                        name=name,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                    )
                    fields = (
                        row_inputs
                        if mode == "snapshot"
                        else ("request_state_rows", *admission.__dataclass_fields__)
                    )
                    add(
                        name,
                        forward,
                        mode,
                        capacity,
                        1,
                        (*fields, "page_tables", *commands.buffers()),
                        enabled=enabled,
                    )

    _prime_flashinfer_cute_dsl_alpha_one(device)
    with phase(progress, "Prepare and tune Ergo kernels") as stage, core_storage.transient():
        tuning = session.tune(show_progress=progress is not None, console=stage.console)

    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    pages = initial_pages
    arena.release_preparation()
    torch.cuda.empty_cache()

    def materialize_cache():
        pool.clear_for_preparation()

    from hyperflare_recipes.components.pdl_compile import pdl_compile_options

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
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize_cache,
        warmup_storage=core_storage,
        compile_options=pdl_compile_options(device),
        compile_kinds=("prefill", "scored_prefill", "decode", "resume", "speculative"),
    )

    persistent_worker = None
    if weights.mover is not None:
        persistent_worker = weights.mover.capture_worker_graph(
            name="sm103_expert_mover", retain_graphs=config.retain_graphs, stream=stream
        )
        buffers[weights.mover.control_buffer_name] = weights.mover.control_region.device_view

    session.freeze()
    pool.clear_for_preparation()
    if weights.mover is not None:
        weights.mover.reset_runtime_state()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()

    free, total = torch.cuda.mem_get_info(device)
    eos_ids = json.loads((snapshot / "generation_config.json").read_text())["eos_token_id"]
    cache_regions = [
        history_region(buffers, "cache." + name, tensor, contract_proto.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    buffers["request_pending_token"] = requests.pending_token
    server_config = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(snapshot, eos_token_ids=eos_ids),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": runtime_assets(snapshot),
        "model_contract": prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=weights.config.vocab_size,
            draft_lag=0 if config.dspark else None,
            page_tokens=PAGE_TOKENS,
            regions=cache_regions,
        ),
    }
    memory = {
        "rank": 0,
        "world_size": 1,
        "device": config.devices[0],
        "weights_bytes": weights.allocated_bytes,
        "mapped_host_bytes": weights.mapped_host_bytes,
        "offloaded_bytes": weights.mapped_host_bytes,
        "continuation_bytes": pool.backing.nbytes,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "state_rows": state_rows,
        "pages": pages,
        "page_bytes": bytes_per_page,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs),
        "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning,
        "compiled_decoder": config.compile_decoder,
        "sm103": sm103.to_dict(),
    }
    if weights.split_scale_clamping is not None:
        memory["split_scale_clamping"] = weights.split_scale_clamping
    if scoring is not None:
        memory.update(scoring.memory_report())
    if config.dspark:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )
        memory.update(
            packed_verification=config.packed_verification,
            draft_prefix_selection=config.draft_prefix_selection,
            packed_speculative_shapes=config.packed_speculative_shapes,
            speculative_round_shapes=config.speculative_round_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
        )

    disposable = [prefill_storage, decoder_storage, arena.tensor, metadata, graph_buffers.chunks]
    if speculation is not None:
        disposable.append(speculation.draft_scratch)

    worker_kwargs = {"persistent_workers": (persistent_worker,)} if persistent_worker is not None else {}
    prepared = PreparedModel(
        rebuild_weights=declare_weights(weights, components=("embedding", "norm", "head", "draft"), layers=("layers",)),
        device=config.devices[0],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()), *storage_ranges(disposable), *completion.zero_ranges()),
        resources=(
            scoring,
            weights,
            weights.mover,
            cos_sin_cache,
            router_workspace,
            aux_stream,
            router_plans,
            graph_buffers,
            pool,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            prefill_storage,
            decoder_storage,
            scratch,
            metadata,
            compiled,
            stream,
            graph_pool,
            session,
            speculation,
            confidence,
        ),
        close_resources=tuple(c for c in (scoring,) if c is not None),
        **worker_kwargs,
    )
    if weights.mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import attach_worker_metrics_to_export_manifest

        attach_worker_metrics_to_export_manifest(
            prepared, core_storage, control_buffer_name=weights.mover.control_buffer_name
        )
    return prepared
