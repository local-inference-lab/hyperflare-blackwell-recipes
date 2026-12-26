# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU GB300 SM103 + Grace Parallax bootstrap and PreparedModel exporter for GLM-5.4-NVFP4.

Wires:
  - 4-bit inline ``csf_tma_v2`` MoE weights (28 looped layers pinned 100% HBM + 47 dynamic
    prelude/coda layers in balanced global HBM pools backed by mapped Grace HOST_NUMA and
    8-SM ``SM103ExpertMoverRuntime`` + pre-MLA shadow lookahead)
  - Native FP8 D576 MLA KV cache (576 B/tok MLA + 21L 132 B/tok IndexShare +
    28 Cycle-1 256-slot SWA rings in ``state_pool``; zero FP4 KV cache)
  - Inferact GLM-5.4-DFlash2 or Layer-78 MTP speculative drafter
  - 24L BF16 Vision tower with 3D interleaved MRoPE for both images and timestamped video
"""

from __future__ import annotations

from dataclasses import dataclass, field, is_dataclass, replace
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery
from hyperflare_recipes.components.paged_batch import RotaryBatchInputs
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    BLOCK_ROWS as PROMPT_SCORING_BLOCK_ROWS,
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
    scored_prefill_capacities,
)
from hyperflare_recipes.components.sm103_cutedsl_moe import CuteDslPrefillStager
from hyperflare_recipes.components.sm103_expert_mover import (
    SM103ExpertMoverRuntime,
    attach_worker_metrics_to_export_manifest,
    query_green_context_compute_sms,
)
from hyperflare_recipes.components.sm103_shadow_lookahead import (
    PreparedShadowLookahead,
    ShadowLookaheadConfig,
)
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.components.capacity import (
    batch_capacities,
    image_capacity,
    prefill_capacities,
    request_capacity,
    serving_modes,
    sparse_speculative_widths,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.contract import history_region
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_page_cache, release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights, weight_container
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .calibration import calibrate_glm54_residency_and_shadow
from .config import Glm54Config, IMAGE_TOKEN_ID, PAGE_TOKENS, VIDEO_TOKEN_ID, VOCAB_SIZE
from .contract import prepare as prepare_contract
from .decoder import Glm54DecoderScratch, PreparedGlm54Decoder
from .dflash import (
    Glm54DFlash2Scratch,
    Glm54DFlash2SpeculativePreparation,
    PreparedGlm54DFlash2Context,
    PreparedGlm54DFlash2Round,
)
from .frontend import prepare_glm54_frontend, runtime_assets
from .generation import (
    Glm54GenerationScratch,
    Glm54LmHeadScratch,
    PreparedGlm54Generation,
    PreparedGlm54Resume,
)
from .mla import PreparedGlm54MlaEngine
from .mtp import Glm54MtpScratch
from .pool import ContinuationPool, continuation_layout, page_bytes
from .recipe import Glm54Parameters, RECIPE
from .speculative import Glm54SpeculativePreparation, PreparedGlm54SpeculativeRound
from .vision import PreparedGlm54Vision, VisionScratch
from .vision_state import FEATURES, PATCH_CAPACITIES, PreparedVisionGeneration, VisionInputs
from .weights import Glm54ModelWeights, Glm54ParallaxConfig, load_glm54_weights


def _prime_flashinfer_cute_dsl_alpha_one(device: torch.device) -> None:
    """Prime FlashInfer's per-device CuTe-DSL alpha=1.0 tensor in persistent core storage."""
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


@dataclass(frozen=True)
class Glm54PreparationConfig(BasePreparationConfig):
    """Single-GPU GB300 SM103 preparation parameters for GLM-5.4."""

    parameters: Glm54Parameters = field(default_factory=lambda: RECIPE.parameters)
    devices: tuple[int, ...] = (0,)
    context: int = 1_048_576
    prefill_chunk_size: int = 8192
    max_active: int = 4
    drafting: bool = True
    speculative_method: str = "dflash2"
    draft_snapshot: Path | str | None = None
    vision_enabled: bool = True
    image_concurrency: int = 1
    speculative_widths: tuple[int, ...] = (1, 4, 8)
    speculative_token_capacity: int | None = 32
    layer_indices: tuple[int, ...] | None = None
    prefill_capacities_override: tuple[int, ...] | None = None
    batch_capacities_override: tuple[int, ...] | None = None
    vision_capacities_override: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        super_post = getattr(super(), "__post_init__", None)
        if callable(super_post):
            super_post()
        if len(self.devices) != 1 or type(self.devices[0]) is not int or self.devices[0] < 0:
            raise ValueError("GLM-5.4 SM103 preparation requires exactly one GPU ordinal")
        if self.context < PAGE_TOKENS or self.context % PAGE_TOKENS != 0:
            raise ValueError(f"GLM-5.4 context must be {PAGE_TOKENS}-aligned")
        if self.speculative_method not in ("dflash2", "mtp"):
            raise ValueError(f"unsupported GLM-5.4 speculative_method: {self.speculative_method!r}")
        if self.draft_snapshot is not None and not Path(self.draft_snapshot).expanduser().is_dir():
            raise ValueError(f"--draft-snapshot directory does not exist: {self.draft_snapshot}")
        if self.vision_enabled:
            image_capacity(self.max_active, min(self.image_concurrency, request_capacity(self.max_active)))

    @property
    def native_dense_activations(self) -> bool:
        nda = getattr(self.parameters, "native_dense_activations", None)
        return bool(getattr(nda, "enabled", False)) if nda is not None else False

    @property
    def parallax(self) -> Glm54ParallaxConfig:
        p = self.parameters
        return Glm54ParallaxConfig(
            total_hbm_expert_slots=int(p.total_hbm_expert_slots),
            global_pool=bool(p.global_pool),
            shadow_lookahead=bool(p.shadow_lookahead),
            mxfp8_dense=bool(p.mxfp8_dense),
            mxfp8_shared_dense=bool(p.mxfp8_shared_dense),
            mxfp8_lm_head=bool(p.mxfp8_lm_head),
            moe_quant_format=str(p.moe_quant_format),
            prefill_stager_rows=int(getattr(p, "prefill_stager_rows", 86)),
            host_embed_tokens=bool(p.host_embed_tokens),
            host_vision=bool(getattr(p, "host_vision", True)),
        )

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        if self.prefill_capacities_override is not None:
            return tuple(int(c) for c in self.prefill_capacities_override)
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        if self.batch_capacities_override is not None:
            return tuple(int(b) for b in self.batch_capacities_override)
        return batch_capacities(self.max_active)

    @property
    def vision_capacities(self) -> tuple[int, ...]:
        if self.vision_capacities_override is not None:
            return tuple(int(v) for v in self.vision_capacities_override)
        return PATCH_CAPACITIES

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.drafting:
            return ()
        widths = self.speculative_widths or sparse_speculative_widths(3)
        if self.speculative_fixed_width is not None:
            widths = (1, int(self.speculative_fixed_width)) if self.speculative_fixed_width > 1 else (1,)
        if self.batch_capacities_override is not None:
            cap = speculative_token_capacity(self.max_active, max(widths), self.speculative_token_capacity)
            return tuple(
                (b, w)
                for b in self.batch_capacities
                for w in reversed(widths)
                if w == 1 or b * w <= cap
            )
        return speculative_shapes(self.max_active, widths, self.speculative_token_capacity)

    @property
    def decode_tokens(self) -> int:
        return max(
            (self.request_capacity, *(b * w for b, w in self.speculative_shapes)),
            default=self.request_capacity,
        )

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w in self.speculative_shapes), default=1)


PreparationConfig = Glm54PreparationConfig


@weight_container(
    (
        "w13_alpha_all",
        "w13_norm_const_all",
        "w2_alpha_all",
        "gscale_inv",
        "host_tier",
        "tier_slot_map",
    )
)
@dataclass(frozen=True)
class _EphemeralGlobalMoeLayerView:
    """Weight declaration proxy omitting zero-initialized global HBM pool arenas."""

    w13_alpha_all: torch.Tensor | None = None
    w13_norm_const_all: torch.Tensor | None = None
    w2_alpha_all: torch.Tensor | None = None
    gscale_inv: torch.Tensor | None = None
    host_tier: object | None = None
    tier_slot_map: torch.Tensor | None = None

    @classmethod
    def from_experts(cls, experts) -> _EphemeralGlobalMoeLayerView:
        return cls(
            w13_alpha_all=getattr(experts, "w13_alpha_all", None),
            w13_norm_const_all=getattr(experts, "w13_norm_const_all", None),
            w2_alpha_all=getattr(experts, "w2_alpha_all", None),
            gscale_inv=getattr(experts, "gscale_inv", None),
            host_tier=getattr(experts, "host_tier", None),
            tier_slot_map=getattr(experts, "tier_slot_map", None),
        )


def declare_glm54_weights(weights: Glm54ModelWeights, *, zero_global_pools: bool = True):
    """Build semantic ``WeightDeclaration`` covering GLM-5.4 trunk, damp gates, MTP-78, DFlash2, and vision.

    When ``zero_global_pools=True`` (the default for persistent-mover exports), shared global elastic
    HBM pool weight arenas are omitted from stored weight payloads and zero-initialized on disk; the
    8-SM persistent mover streams calibrated hot experts from canonical Grace-host tiers at boot.
    """
    components = {
        "embedding": "embedding",
        "final_norm": "norm",
        "lm_head": "head",
        "loop_damp_weights": "norm",
        "loop_damp_biases": "norm",
    }
    aliases: list[tuple[str, str]] = []
    declared_root: object = weights
    roots: dict[str, object] = {}

    if zero_global_pools and getattr(weights, "global_moe_pools", ()):
        wrapped_layers = []
        for layer in weights.layers:
            exp = getattr(layer, "experts", None)
            if exp is not None and getattr(exp, "is_global_pool", False):
                proxy_exp = _EphemeralGlobalMoeLayerView.from_experts(exp)
                if is_dataclass(layer):
                    wrapped_layers.append(replace(layer, experts=proxy_exp))
                else:
                    attrs = dict(vars(layer))
                    attrs["experts"] = proxy_exp
                    wrapped_layers.append(SimpleNamespace(**attrs))
            else:
                wrapped_layers.append(layer)
        if is_dataclass(weights):
            declared_root = replace(weights, layers=tuple(wrapped_layers))
        else:
            attrs = dict(vars(weights))
            attrs["layers"] = tuple(wrapped_layers)
            declared_root = SimpleNamespace(**attrs)
        roots["weights"] = declared_root
    else:
        roots["weights"] = weights
        for pool_idx, gp in enumerate(weights.global_moe_pools):
            # Assign each global elastic pool its own layer-{79 + pool_idx} shard so every
            # exported .safetensors file stays well below the 64 GB Hugging Face limit.
            root_name = f"moe_pool_{pool_idx}"
            roots[root_name] = gp
            components[root_name] = f"layer-{79 + pool_idx:03d}"
            for idx, layer in enumerate(weights.layers):
                exp = layer.experts
                if exp is not None and exp.is_global_pool:
                    for attr in ("w13_hbm", "w2_hbm", "csf_hbm"):
                        if getattr(exp, attr).data_ptr() == getattr(gp, attr).data_ptr():
                            aliases.append((f"weights.layers[{idx}].experts.{attr}", f"{root_name}.{attr}"))
    if weights.mtp is not None:
        components["mtp"] = "layer-078"
    if getattr(weights, "dflash", None) is not None:
        components["dflash"] = "draft"
    if weights.vision is not None:
        components["vision"] = "vision"
    return declare_weights(roots, components=components, layers=("layers",), aliases=tuple(aliases))


def build_cache_regions(buffers: dict[str, torch.Tensor], pool: ContinuationPool) -> list[dict]:
    """Register every GLM-5.4 paged FP8 D576 MLA and pinned IndexShare plane in ``buffers``."""
    return [
        history_region(
            buffers,
            f"cache.{name}",
            tensor,
            contract_proto.PAGED_LATENT,
            tokens_per_record=1,
        )
        for name, tensor in pool.pages.items()
    ]


def build_expert_mover_runtime(
    weights: Glm54ModelWeights,
    *,
    storage,
    kernel_cache: Path,
    device: torch.device,
) -> tuple[SM103ExpertMoverRuntime | None, int | None]:
    """Build the 8-SM persistent TMA mover over dynamic prelude/coda MoE layers (global pool + shadow lookahead)."""
    dynamic_layers = [
        l for l in weights.layers if l.experts is not None and not l.experts.is_full_hbm and l.experts.host_tier is not None
    ]
    if not dynamic_layers:
        return None, None
    p = weights.parallax
    use_global = bool(p.global_pool and weights.global_moe_pools)
    _, compute_sms = query_green_context_compute_sms(int(device.index or 0), worker_sm_count=p.worker_sm_count)
    mover_layers = [(l.experts.host_tier, l.experts.hbm_mover_planes) for l in dynamic_layers]
    warm_orders = [l.warm_order for l in dynamic_layers] if use_global else None
    initial_scores = [l.initial_score for l in dynamic_layers]
    has_calibrated_priors = any(s is not None for s in initial_scores)
    first_pool = weights.global_moe_pools[0] if weights.global_moe_pools else None
    mover = SM103ExpertMoverRuntime(
        mover_layers,
        storage=storage,
        kernel_cache=kernel_cache,
        worker_sm_count=p.worker_sm_count,
        queue_capacity=p.queue_capacity,
        global_pool=use_global,
        elastic_reserved_spares=first_pool.reserved_spares if use_global and first_pool is not None else 0,
        warm_orders=warm_orders,
    )
    mover.attach_predictors(
        p.predictor_config(),
        min_resident_slots=p.min_resident_slots,
        initial_scores=initial_scores if has_calibrated_priors else None,
        protect_initial_residents=has_calibrated_priors,
    )
    return mover, compute_sms


@torch.no_grad()
@with_autotune_effort
def prepare_single_gpu(
    snapshot: Path | str,
    config: Glm54PreparationConfig,
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Prepare GLM-5.4-NVFP4 for single-GPU GB300 SM103 + Grace Parallax execution and Flare core export."""
    use_dflash = bool(config.drafting and config.speculative_method == "dflash2")
    use_mtp = bool(config.drafting and config.speculative_method == "mtp")
    if use_dflash:
        if config.draft_snapshot is None:
            raise ValueError("--speculative-method dflash2 requires --draft-snapshot PATH")
        if not Path(config.draft_snapshot).expanduser().is_dir():
            raise ValueError(f"--draft-snapshot directory does not exist: {config.draft_snapshot}")
    snapshot_path = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("GLM-5.4 SM103 Parallax recipe requires an SM103 GPU (GB300/B300)")

    shard = TensorParallelShard(0, 1)
    parallax = config.parallax
    kernel_cache = config.kernel_cache or (Path.home() / ".cache" / "flare" / "kernels")

    with phase(progress, "Inspect GLM-5.4 checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot_path)
        headers = [entry.header_sha256 for entry in manifest.shards]
        model_cfg = Glm54Config.load(snapshot_path)

    with phase(progress, "Load GB300 HBM + Grace HOST_NUMA weights (4-bit inline CSF)"):
        weights = load_glm54_weights(
            snapshot_path,
            device,
            parallax=parallax,
            storage=core_storage,
            load_mtp=use_mtp,
            load_dflash=use_dflash,
            dflash_snapshot=config.draft_snapshot,
            load_vision=config.vision_enabled,
            layer_indices=config.layer_indices,
            use_persistent=core_storage is not None,
            progress=progress,
        )
    if core_storage is not None:
        _prime_flashinfer_cute_dsl_alpha_one(device)
    release_page_cache(manifest.shard_paths)
    gc.collect()
    release_unused()
    torch.cuda.empty_cache()

    has_dflash = bool(use_dflash and weights.dflash is not None)
    has_mtp = bool(use_mtp and weights.mtp is not None)
    has_speculation = has_dflash or has_mtp
    has_vision = bool(config.vision_enabled and weights.vision is not None)
    dflash_cfg = weights.dflash.config if has_dflash else None

    shared_stream = torch.cuda.Stream(device=device, priority=-1)
    # Seed cuBLASLt's 32 MiB per-stream workspaces on default stream and shared_stream
    # in retained core storage BEFORE any CoreStorage.transient() calibration/warmup block.
    _seed_a = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
    _seed_b = torch.matmul(_seed_a, _seed_a)
    with torch.cuda.stream(shared_stream):
        _seed_c = torch.matmul(_seed_a, _seed_a)
    shared_stream.synchronize()
    torch.cuda.synchronize(device)
    del _seed_a, _seed_b, _seed_c

    calibration_summary = None
    if bool(getattr(config.parameters, "calibrate", True)):
        _, cal_compute_sms = query_green_context_compute_sms(int(device.index or 0), worker_sm_count=parallax.worker_sm_count)
        with phase(progress, "Calibrate global HBM expert residency & residual-ridge shadow lookahead"):
            weights, calibration_summary = calibrate_glm54_residency_and_shadow(
                weights,
                snapshot=snapshot_path,
                kernel_cache=kernel_cache,
                compute_sms=cal_compute_sms,
                shared_stream=shared_stream,
                core_storage=core_storage,
                progress=progress,
            )

    with phase(progress, "Attach SM103 8-SM persistent expert mover (global pool + shadow lookahead)"):
        mover_storage = core_storage if core_storage is not None else weights.standalone_storage
        mover, compute_sms = build_expert_mover_runtime(
            weights, storage=mover_storage, kernel_cache=kernel_cache, device=device
        )
        queue_header = None if mover is None else mover.queue_header

        shared_shadow_heads: dict[int, PreparedShadowLookahead] = {}
        shared_shadow_next_heads: dict[int, tuple[PreparedShadowLookahead, torch.Tensor]] = {}
        if queue_header is not None and parallax.shadow_lookahead:
            dyn_by_idx = {
                layer.layer_idx: layer
                for layer in weights.layers
                if layer.experts is not None and not layer.experts.is_full_hbm
            }
            for layer in weights.layers:
                if (
                    layer.experts is None
                    or layer.experts.is_full_hbm
                    or layer.router is None
                    or layer.correction is None
                ):
                    continue
                sw = layer.shadow_weight if layer.shadow_weight is not None else layer.router
                shared_shadow_heads[layer.layer_idx] = PreparedShadowLookahead(
                    sw,
                    config=ShadowLookaheadConfig(
                        target_layer_idx=layer.experts.effective_mover_layer_idx,
                        num_host_experts=layer.experts.num_host_experts,
                        top_k=parallax.shadow_top_k,
                        max_prefetch=parallax.shadow_max_prefetch,
                        router_kind="sigmoid_bias",
                        shadow_admit=parallax.shadow_admit,
                    ),
                    kernel_cache=kernel_cache,
                    logit_bias=layer.shadow_logit_bias,
                    correction_bias=layer.correction,
                    reuse_tensors=True,
                )
                if parallax.shadow_next_lookahead and layer.shadow_next_weight is not None:
                    nxt = dyn_by_idx.get(layer.layer_idx + 1)
                    if (
                        nxt is not None
                        and nxt.experts is not None
                        and nxt.experts.host_tier is not None
                        and nxt.correction is not None
                        and (layer.layer_idx < model_cfg.loop_start) == (nxt.layer_idx < model_cfg.loop_start)
                    ):
                        nxt_head = PreparedShadowLookahead(
                            layer.shadow_next_weight,
                            config=ShadowLookaheadConfig(
                                target_layer_idx=nxt.experts.effective_mover_layer_idx,
                                num_host_experts=nxt.experts.num_host_experts,
                                top_k=parallax.shadow_top_k,
                                max_prefetch=parallax.shadow_max_prefetch,
                                router_kind="sigmoid_bias",
                                shadow_admit=parallax.shadow_admit,
                            ),
                            kernel_cache=kernel_cache,
                            logit_bias=layer.shadow_next_logit_bias,
                            correction_bias=nxt.correction,
                            reuse_tensors=True,
                        )
                        shared_shadow_next_heads[layer.layer_idx] = (nxt_head, nxt.experts.host_tier.live_slot_map)

    with phase(progress, "Allocate FP8 D576 MLA KV pool, Cycle-1 SWA state, and shared scratch"):
        slots = config.request_capacity
        layout = continuation_layout(model_cfg, mtp=has_mtp, dflash_config=dflash_cfg)
        snapshots = 1 if core_storage is not None else max(1, layout.snapshot_capacity(config.snapshot_budget_bytes))
        state_rows = slots + snapshots
        blocks = config.context // PAGE_TOKENS
        prep_pages = min(
            blocks,
            max(64, (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots),
        )
        p_bytes = page_bytes(model_cfg, mtp=has_mtp)
        max_rows = max(state_rows + 1, (16 << 30) // layout.row_bytes)
        max_pages = max(prep_pages, blocks)

        pool = ContinuationPool.for_model(
            model_cfg,
            slots=state_rows + 1,
            pages=prep_pages,
            device=device,
            mtp=has_mtp,
            dflash_config=dflash_cfg,
            pin_index=False,
            storage=core_storage,
            maximum_pages=max_pages if core_storage is not None else None,
            maximum_rows=max_rows if core_storage is not None else None,
            backed_slots=(1 + slots) if core_storage is not None else None,
        )

        max_tokens = max(config.prefill_chunk_size, config.decode_tokens)
        requests = DeviceRequestState.allocate(device, vocab_size=VOCAB_SIZE, capacity=slots)
        inputs = RotaryBatchInputs.allocate(max_tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=VOCAB_SIZE, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device
        )
        grammar_delivery = attach_recipe_grammar_delivery(requests, config, completion, frame=frame, shard=shard)

        identity_payload = {
            "config": model_cfg.__dict__,
            "headers": headers,
            "world_size": 1,
            "layer_indices": None if config.layer_indices is None else list(config.layer_indices),
            "parallax": parallax.__dict__,
            "mtp": has_mtp,
            "dflash": has_dflash,
            "vision": has_vision,
            "contract": "glm54.sm103-parallax-fp8kv.v2",
        }
        if config.prompt_logprobs:
            identity_payload["prompt_logprobs"] = True
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True, default=str).encode()).hexdigest()

        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="glm54-sm103-parallax",
            numerical_policy="nvfp4-inline-csf",
            coordinator=None,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        register_benchmark_state(
            session, pool.reserved_backing, storage=pool.reserved_backing, restore=pool.clear_for_preparation
        )
        arena = ScratchArena(device)
        session.register_scratch(arena)

        dynamic_layers = [l.experts for l in weights.layers if l.experts is not None and not l.experts.is_full_hbm]
        prefill_stager = None
        if dynamic_layers and parallax.prefill_stager_rows > 0:
            max_csf_row = max(l.csf_row_bytes for l in dynamic_layers)
            staged_rows = min(int(parallax.prefill_stager_rows), model_cfg.n_routed_experts)
            prefill_stager = CuteDslPrefillStager(
                quant_format=parallax.moe_quant_format,
                num_host_experts=model_cfg.n_routed_experts,
                max_staged_rows=staged_rows,
                hidden_size=model_cfg.hidden_size,
                intermediate_size=model_cfg.moe_intermediate_size,
                max_csf_row_bytes=max_csf_row,
                kernel_cache=kernel_cache,
                device=device,
                num_buffers=2 if parallax.global_pool else 1,
            )

        # Allocate ONE shared FlashInfer sparse-MLA workspace and ONE shared max-capacity decoder/MoE
        # scratch pool reused across prefill, decode, speculative, and MTP graphs. Both prefill (512 MiB)
        # and decode (128 MiB) idx_logits alias disjoint slab_a (q_abs) whenever it covers the capacity.
        max_prefill_cap = max(config.prefill_capacities)
        max_decode_cap = config.decode_tokens
        scored_caps = scored_prefill_capacities(max_prefill_cap) if config.prompt_logprobs else ()
        logits_cols = ((min(int(config.context), 1_048_576) + 255) // 256) * 256
        all_mla_caps = tuple(
            sorted(
                {
                    *config.prefill_capacities,
                    *scored_caps,
                    *config.batch_capacities,
                    *(b * w for b, w in config.speculative_shapes),
                }
            )
        )
        shared_mla_workspace = PreparedGlm54MlaEngine.allocate_shared_workspace(model_cfg, all_mla_caps, device)

        prefill_dec_scratch = Glm54DecoderScratch.allocate(
            num_tokens=max_prefill_cap,
            max_seq_len=config.context,
            config=model_cfg,
            device=device,
            batch_size=1,
            is_prefill=True,
            idx_logits=None,
            allocate_cold=not parallax.global_pool,
            moe_quant_format=parallax.moe_quant_format,
        )
        decode_logits_rows = max(max_decode_cap, 8)
        decode_logits_floats = decode_logits_rows * logits_cols
        if prefill_dec_scratch.mla.q_abs.nbytes >= decode_logits_floats * 4:
            shared_idx_logits = (
                prefill_dec_scratch.mla.q_abs.view(torch.float32)
                .reshape(-1)[:decode_logits_floats]
                .view(decode_logits_rows, logits_cols)
            )
        else:
            shared_idx_logits = torch.empty((decode_logits_rows, logits_cols), dtype=torch.float32, device=device)
        decode_dec_scratch = Glm54DecoderScratch.allocate(
            num_tokens=max_decode_cap,
            max_seq_len=config.context,
            config=model_cfg,
            device=device,
            batch_size=slots,
            is_prefill=False,
            gemm_workspace=prefill_dec_scratch.mla.gemm_workspace,
            side_gemm_workspace=prefill_dec_scratch.side_gemm_ws,
            idx_gvr2_ws=prefill_dec_scratch.mla.idx_gvr2_ws,
            idx_logits=shared_idx_logits,
            mla_scratch=prefill_dec_scratch.mla,
            moe_shared_scratch=prefill_dec_scratch.moe_shared_scratch,
            moe_quant_format=parallax.moe_quant_format,
        )
        lm_head_rows = max(max_decode_cap, PROMPT_SCORING_BLOCK_ROWS) if config.prompt_logprobs else max_decode_cap
        lm_head_scratch = Glm54LmHeadScratch.allocate(
            max_rows=lm_head_rows,
            config=model_cfg,
            device=device,
            workspace=prefill_dec_scratch.mla.gemm_workspace,
        )
        prefill_gen_scratch = Glm54GenerationScratch.allocate(
            num_tokens=max_prefill_cap,
            rows=1,
            blocks=blocks,
            config=model_cfg,
            device=device,
            is_prefill=True,
            with_mtp_absorb=has_mtp,
        )
        decode_gen_scratch = Glm54GenerationScratch.allocate(
            num_tokens=max_decode_cap,
            rows=slots,
            blocks=blocks,
            config=model_cfg,
            device=device,
            is_prefill=False,
            with_mtp_absorb=False,
        )

        vision_inputs = vision_prefill = vision_state = vision_scratch = None
        img_slots = 0
        if has_vision:
            img_slots = image_capacity(slots, min(config.image_concurrency, slots))
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=IMAGE_TOKEN_ID,
                video_token=VIDEO_TOKEN_ID,
                features=FEATURES,
                hidden=model_cfg.hidden_size,
                image_slots=img_slots,
            )
            vision_scratch = VisionScratch.allocate(
                max(config.vision_capacities),
                device,
                workspace=prefill_dec_scratch.mla.gemm_workspace,
                backing_slabs=(prefill_dec_scratch.mla.q_abs, prefill_dec_scratch.mla.q_b_out),
            )

        speculation = None
        dflash_scratch = dflash_context = dflash_speculation = None
        mtp_decode_scratch = mtp_prefill_scratch = None
        if has_dflash:
            assert weights.dflash is not None and dflash_cfg is not None
            max_ctx_tokens = max(min(max_prefill_cap, int(dflash_cfg.attention.window)), max_decode_cap)
            dflash_scratch = Glm54DFlash2Scratch.allocate(
                dflash_cfg,
                max_batch=slots,
                max_ctx_tokens=max_ctx_tokens,
                device=device,
                workspace=prefill_dec_scratch.mla.gemm_workspace,
                shared_act_q=prefill_dec_scratch.mla.mxfp8_act_q,
                post_decoder_slab=prefill_dec_scratch.mla.q_abs,
                aux_backing=prefill_dec_scratch.mla.loop_topk_backing,
            )
            dflash_context = PreparedGlm54DFlash2Context(
                weights.dflash,
                pool,
                dflash_scratch,
                use_persistent=core_storage is not None,
            )
            dflash_speculation = Glm54DFlash2SpeculativePreparation(
                weights,
                weights.dflash,
                pool,
                requests,
                inputs,
                decode_scratch=decode_dec_scratch,
                dflash_scratch=dflash_scratch,
                dflash_context=dflash_context,
                lm_head_scratch=lm_head_scratch,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                shard=shard,
                kernel_cache=kernel_cache,
                queue_header=queue_header,
                shared_stream=shared_stream,
                compute_sms=compute_sms,
                shadow_heads=shared_shadow_heads,
                shadow_next_heads=shared_shadow_next_heads,
                mla_workspace=shared_mla_workspace,
                max_batch=slots,
                max_width=max(config.speculative_widths, default=1),
                use_persistent=core_storage is not None,
            )
        elif has_mtp:
            mtp_decode_scratch = Glm54MtpScratch.allocate(
                num_tokens=max_decode_cap,
                max_seq_len=config.context,
                config=model_cfg,
                device=device,
                batch_size=slots,
                is_prefill=False,
                cache_only=False,
                mla_scratch=decode_dec_scratch.mla,
                moe_shared_scratch=prefill_dec_scratch.moe_shared_scratch,
                moe_quant_format=parallax.moe_quant_format,
                gemm_workspace=prefill_dec_scratch.mla.gemm_workspace,
                idx_gvr2_ws=prefill_dec_scratch.mla.idx_gvr2_ws,
                idx_logits=shared_idx_logits,
            )
            mtp_prefill_scratch = Glm54MtpScratch.allocate(
                num_tokens=max_prefill_cap,
                max_seq_len=config.context,
                config=model_cfg,
                device=device,
                batch_size=1,
                is_prefill=True,
                cache_only=True,
                mla_scratch=prefill_dec_scratch.mla,
                moe_quant_format=parallax.moe_quant_format,
            )
            speculation = Glm54SpeculativePreparation(
                weights,
                pool,
                requests,
                inputs,
                decode_scratch=decode_dec_scratch,
                mtp_decode_scratch=mtp_decode_scratch,
                mtp_prefill_scratch=mtp_prefill_scratch,
                lm_head_scratch=lm_head_scratch,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                shard=shard,
                kernel_cache=kernel_cache,
                queue_header=queue_header,
                shared_stream=shared_stream,
                compute_sms=compute_sms,
                shadow_heads=shared_shadow_heads,
                shadow_next_heads=shared_shadow_next_heads,
                mla_workspace=shared_mla_workspace,
                max_batch=slots,
                max_width=max(config.speculative_widths, default=1),
            )

        buffers: dict[str, torch.Tensor] = dict(
            inputs.buffers(),
            **commands.buffers(),
            **({} if vision_inputs is None else vision_inputs.buffers()),
            **({} if vision_prefill is None else vision_prefill.buffers()),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        if speculation is not None:
            buffers["draft_page_tables"] = speculation.draft_tables
        if mover is not None:
            buffers[mover.control_buffer_name] = mover.control_region.device_view
        scoring = PromptScoring.allocate(
            config,
            device,
            buffers,
            frame=frame,
            group=None,
            ipc=None,
            runtime=None,
            coordinator=None,
        )
        cache_regions = build_cache_regions(buffers, pool)

    forwards: dict[str, Any] = {}
    signatures: dict[str, GraphSignature] = {}
    prefills = config.prefill_capacities
    batches = config.batch_capacities
    vision_caps = config.vision_capacities if has_vision else ()

    with phase(progress, "Construct GLM-5.4 SM103 graph catalog"):
        def add(name: str, forward, kind: str, rows: int, toks: int, fields, *, enabled=None):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, toks, tuple(fields), speculation_enabled=enabled)

        prefill_base_fields = (*inputs.buffers(), "sampling_grammar_mask")
        decode_base_fields = tuple(
            f for f in prefill_base_fields if f not in ("token_ids", "prefill_positions", "query_lengths")
        )
        spec_extra_fields = ("draft_page_tables",) if has_mtp else ()
        spec_base_fields = tuple(
            f
            for f in (*inputs.buffers(), "sampling_grammar_mask", *spec_extra_fields)
            if f not in ("token_ids", "prefill_positions")
        )
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")

        for enabled in serving_modes(has_speculation, config.mtp_only):
            suffix = "-no-mtp" if has_speculation and not enabled else ""
            for kind, _, caps in prefill_modes(prefills, (), scoring):
                for cap in caps:
                    name = f"{kind}{cap}{suffix}"
                    dec = PreparedGlm54Decoder(
                        weights,
                        prefill_dec_scratch.slice(cap, model_cfg, batch_size=1, is_prefill=True),
                        kernel_cache=kernel_cache,
                        is_prefill=True,
                        queue_header=queue_header,
                        shared_stream=shared_stream,
                        prefill_stager=prefill_stager,
                        compute_sms=compute_sms,
                        mla_workspace=shared_mla_workspace,
                        indexer_schedule_reuse=config.parameters.indexer_schedule_reuse,
                    )
                    fwd = PreparedGlm54Generation(
                        dec,
                        pool,
                        inputs,
                        requests,
                        completion,
                        frame,
                        sequence,
                        mode="prefill",
                        tokens=cap,
                        rows=1,
                        blocks=blocks,
                        shard=shard,
                        session=session,
                        name=name,
                        gen_scratch=prefill_gen_scratch.slice(cap, 1),
                        lm_head_scratch=lm_head_scratch,
                        vision_state=vision_state,
                        sample=True,
                        scoring=scoring if kind == "scored_prefill" else None,
                        core_storage=core_storage,
                        mtp_absorb=speculation.build_prefill_absorb(cap) if (enabled and speculation is not None) else None,
                        draft_tables=speculation.draft_tables if (enabled and speculation is not None) else None,
                        dflash_context=dflash_context if (enabled and dflash_context is not None) else None,
                    )
                    fields = (
                        *prefill_base_fields,
                        *(("draft_page_tables",) if (enabled and has_mtp) else ()),
                        *(vision_prefill.buffers() if vision_prefill is not None else ()),
                    )
                    add(name, fwd, kind, 1, cap, fields, enabled=enabled)

            if not enabled:
                for cap in reversed(batches):
                    name = f"decode{cap}"
                    dec = PreparedGlm54Decoder(
                        weights,
                        decode_dec_scratch.slice(cap, model_cfg, batch_size=cap, is_prefill=False),
                        kernel_cache=kernel_cache,
                        is_prefill=False,
                        queue_header=queue_header,
                        shared_stream=shared_stream,
                        compute_sms=compute_sms,
                        shadow_heads=shared_shadow_heads,
                        shadow_next_heads=shared_shadow_next_heads,
                        mla_workspace=shared_mla_workspace,
                        indexer_schedule_reuse=config.parameters.indexer_schedule_reuse,
                    )
                    fwd = PreparedGlm54Generation(
                        dec,
                        pool,
                        inputs,
                        requests,
                        completion,
                        frame,
                        sequence,
                        mode="decode",
                        tokens=cap,
                        rows=cap,
                        blocks=blocks,
                        shard=shard,
                        session=session,
                        name=name,
                        gen_scratch=decode_gen_scratch.slice(cap, cap),
                        lm_head_scratch=lm_head_scratch,
                        vision_state=None,
                        sample=True,
                    )
                    add(name, fwd, "decode", cap, 1, decode_base_fields, enabled=False)

            for cap in reversed(batches):
                resume_name = f"resume{cap}{suffix}"
                resume = PreparedGlm54Resume(
                    weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=cap,
                    session=session,
                    name=resume_name,
                    lm_head_scratch=lm_head_scratch,
                )
                add(resume_name, resume, "resume", cap, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    maint_name = f"{mode}{cap}{suffix}"
                    maint = PreparedMaintenance(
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
                        name=maint_name,
                        capacity=cap,
                        admission_buffers=admission,
                        draft_state=enabled,
                        page_tokens=PAGE_TOKENS,
                        trailing_pages=tuple(pool.draft_pages()) if (enabled and has_mtp) else (),
                        trailing_tables=speculation.draft_tables if (enabled and speculation is not None) else None,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(
                        maint_name,
                        maint,
                        mode,
                        cap,
                        1,
                        (*fields, "page_tables", *(("draft_page_tables",) if (enabled and has_mtp) else ()), *commands.buffers()),
                        enabled=enabled,
                    )

        if dflash_speculation is not None:
            for batch_sz, width in sorted(config.speculative_shapes, key=lambda s: s[0] * s[1], reverse=True):
                name = f"speculative{batch_sz}x{width}"
                op = PreparedGlm54DFlash2Round(dflash_speculation, batch_sz, width, name)
                add(name, op, "speculative", batch_sz, width, spec_base_fields, enabled=True)
        elif speculation is not None:
            for batch_sz, width in sorted(config.speculative_shapes, key=lambda s: s[0] * s[1], reverse=True):
                name = f"speculative{batch_sz}x{width}"
                op = PreparedGlm54SpeculativeRound(speculation, batch_sz, width, name)
                add(name, op, "speculative", batch_sz, width, spec_base_fields, enabled=True)

        for cap in reversed(vision_caps):
            assert vision_inputs is not None and vision_state is not None and weights.vision is not None and vision_scratch is not None
            name = f"vision{cap}"
            encoder = PreparedGlm54Vision(weights.vision, scratch=vision_scratch.rows(cap), capacity=cap)
            fwd = PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)
            add(name, fwd, "vision", 1, cap, (*vision_inputs.buffers(), "vision_feature_slot"))

    with phase(progress, "Prepare GLM-5.4 SM103 session") as stage:
        if session._recorded_requests:
            if core_storage is not None:
                with core_storage.transient():
                    tuning = session.tune(show_progress=progress is not None, console=stage.console)
            else:
                tuning = session.tune(show_progress=progress is not None, console=stage.console)
        else:
            from contextlib import nullcontext

            final_ctx = nullcontext() if core_storage is None else core_storage.retained_storage()
            with final_ctx:
                arena.trim(0, reallocate=core_storage is not None)
                arena.finalize(group=None)
                arena.freeze()
                for callback in tuple(session._finalizers):
                    callback()
            session.synchronize()
            tuning = {
                "workload_schema": session._workload_schema,
                "namespace": session.namespace.to_dict(),
                "autotune_effort": session.autotune_effort,
                "native_dense_activations": session.native_dense_activations,
                "requests": 0,
                "selection_counts": {},
                "selections": [],
            }
            session.tuning_report = tuning
            session._clear_tuning_owners()
            session._tune_status = "ready"

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    arena.release_preparation()
    torch.cuda.empty_cache()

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
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=pool.clear_for_preparation,
        warmup_storage=core_storage,
        compile_kinds=(),
    )

    persistent_workers = ()
    if mover is not None:
        persistent_workers = (
            mover.capture_worker_graph(
                name="sm103_expert_mover",
                retain_graphs=config.retain_graphs,
                stream=stream,
            ),
        )

    zero_global_pools = bool(core_storage is not None and mover is not None and weights.global_moe_pools)
    session.freeze()
    pool.clear_for_preparation()
    sequence.zero_()
    frame.zero_()
    if prefill_stager is not None:
        prefill_stager.reset_state()
    if zero_global_pools:
        # Export shared global elastic HBM arenas zero-initialized rather than duplicating
        # canonical Grace-host weights on disk; reset slot maps to empty (-1) before
        # mover.reset_runtime_state() so Priority-4 idle warm-fill populates calibrated
        # global top-K residency from Grace RAM at boot.
        for layer in weights.layers:
            if (
                layer.experts is not None
                and layer.experts.is_global_pool
                and layer.experts.host_tier is not None
            ):
                layer.experts.host_tier.live_slot_map.fill_(-1)
        for gp in weights.global_moe_pools:
            gp.slot_owner.fill_(-1)
    if mover is not None:
        mover.reset_runtime_state()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()

    server_config: dict[str, Any] = {
        "identity": identity,
        "model_id": snapshot_path.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": prep_pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": prepare_glm54_frontend(snapshot_path, vision=has_vision),
        "assets": runtime_assets(snapshot_path),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "model_contract": prepare_contract(
            signatures,
            buffers,
            pool,
            page_tokens=PAGE_TOKENS,
            draft_lag=0 if has_dflash else (1 if has_mtp else None),
            regions=cache_regions,
            image_slots=img_slots,
        ),
    }
    if has_speculation:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    mapped_host_bytes = (
        sum(r.extent for r in core_storage.host_regions if not r.closed)
        if core_storage is not None
        else weights.mapped_host_bytes
    )
    memory = {
        "rank": 0,
        "world_size": 1,
        "device": config.devices[0],
        "decoder_layers": len(weights.layers),
        "weights_bytes": weights.allocated_bytes,
        "mapped_host_bytes": mapped_host_bytes,
        "offloaded_bytes": mapped_host_bytes,
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "pages": prep_pages,
        "page_bytes": p_bytes,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": prep_pages * p_bytes,
        "kv_dtype": "float8_e4m3fn",
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs),
        "prefill_capacities": prefills,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "allocated_tensor_bytes": torch.cuda.memory_allocated(device),
        "reserved_tensor_bytes": torch.cuda.memory_reserved(device),
        "headroom_bytes": config.headroom_bytes,
        "compute_sm_count": compute_sms,
        "global_pool": parallax.global_pool,
        "shadow_lookahead": parallax.shadow_lookahead,
        "total_hbm_expert_slots": parallax.total_hbm_expert_slots,
        "tuning": tuning,
        "compiled_decoder": False,
    }
    if scoring is not None:
        memory.update(scoring.memory_report())
    if has_speculation:
        memory["speculative_shapes"] = config.speculative_shapes
        memory["speculative_method"] = "dflash2" if has_dflash else "mtp"
    if calibration_summary is not None:
        memory["calibration"] = calibration_summary.to_dict()

    # Zero disposable pure-scratch buffers in exported payload (excluding constant qo_indptr / idx_schedule!).
    disposable_tensors: list[Any] = [
        prefill_dec_scratch.hidden,
        prefill_dec_scratch.normed,
        prefill_dec_scratch.branch_out,
        prefill_dec_scratch.cycle_input,
        prefill_dec_scratch.dense_gu,
        prefill_dec_scratch.dense_act,
        prefill_dec_scratch.shared_gu,
        prefill_dec_scratch.shared_act,
        prefill_dec_scratch.shared_out,
        prefill_dec_scratch.side_act_q,
        prefill_dec_scratch.side_act_sf,
        prefill_dec_scratch.side_out_pad,
        prefill_dec_scratch.side_gemm_ws,
        prefill_dec_scratch.mla.qkv_a_out,
        prefill_dec_scratch.mla.q_normed,
        prefill_dec_scratch.mla.q_b_out,
        prefill_dec_scratch.mla.q_abs,
        prefill_dec_scratch.mla.q_fp8,
        prefill_dec_scratch.mla.attn_out,
        prefill_dec_scratch.mla.expanded,
        prefill_dec_scratch.mla.o_out,
        prefill_dec_scratch.mla.loop_topk_backing,
        prefill_dec_scratch.mla.idx_logits,
        prefill_dec_scratch.mla.mxfp8_act_q,
        prefill_dec_scratch.mla.mxfp8_act_sf,
        prefill_dec_scratch.mla.mxfp8_out_pad,
        prefill_dec_scratch.mla.gemm_workspace,
        shared_idx_logits,
        shared_mla_workspace,
        prefill_gen_scratch.embeds,
        prefill_gen_scratch.normed_hidden,
        lm_head_scratch.logits,
        lm_head_scratch.out_pad,
        arena.tensor,
    ]
    if vision_scratch is not None:
        disposable_tensors.extend(vision_scratch.disposable_tensors())
    if prefill_dec_scratch.mla.c1_prefill_slab is not None:
        disposable_tensors.append(prefill_dec_scratch.mla.c1_prefill_slab)
    for scratch_obj in (prefill_dec_scratch, decode_dec_scratch, mtp_decode_scratch):
        if scratch_obj is not None and scratch_obj.moe_shared_scratch is not None:
            for k, t in scratch_obj.moe_shared_scratch.items():
                if (
                    (k.startswith("cdsl_") and k.endswith(("_raw", "_buf", "_out", "_fp4", "_sf", "_mid")))
                    or k in ("moe_cold_out", "moe_shared_out", "moe_hbm_ids", "moe_hbm_weights", "moe_cold_ids", "moe_cold_weights", "moe_router_part_buf")
                ):
                    disposable_tensors.append(t)
    if prefill_stager is not None:
        for attr in (prefill_stager.w13, prefill_stager.w2, prefill_stager.csf):
            disposable_tensors.extend(attr if isinstance(attr, tuple) else (attr,))
    if zero_global_pools:
        for gp in weights.global_moe_pools:
            disposable_tensors.extend((gp.w13_hbm, gp.w2_hbm, gp.csf_hbm))
    if speculation is not None:
        disposable_tensors.extend(speculation.disposable_tensors())
    if dflash_scratch is not None:
        disposable_tensors.extend(dflash_scratch.disposable_tensors())
    if dflash_speculation is not None:
        disposable_tensors.extend(dflash_speculation.disposable_tensors())

    prepared = PreparedModel(
        rebuild_weights=declare_glm54_weights(weights, zero_global_pools=zero_global_pools),
        device=config.devices[0],
        graphs=graphs,
        buffers=buffers,
        signatures={name: signatures[name] for name in graphs},
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        forwards={name: compiled.get(name, forwards[name]) for name in graphs},
        export_zero_ranges=(
            *storage_ranges(disposable_tensors),
            *completion.zero_ranges(),
            *(scoring.zero_ranges() if scoring is not None else ()),
        ),
        persistent_workers=persistent_workers,
        resources=(
            scoring,
            weights,
            mover,
            shared_shadow_heads,
            shared_shadow_next_heads,
            prefill_stager,
            shared_stream,
            pool,
            requests,
            inputs,
            admission,
            commands,
            completion,
            forwards,
            arena,
            session,
            compiled,
            stream,
            graph_pool,
            speculation,
            dflash_scratch,
            dflash_context,
            dflash_speculation,
            vision_state,
            vision_inputs,
            vision_prefill,
            vision_scratch,
            shared_idx_logits,
            shared_mla_workspace,
            prefill_dec_scratch,
            decode_dec_scratch,
            prefill_gen_scratch,
            decode_gen_scratch,
            lm_head_scratch,
            mtp_decode_scratch,
            mtp_prefill_scratch,
        ),
        close_resources=(scoring,) if scoring is not None else (),
    )
    if core_storage is not None and mover is not None:
        attach_worker_metrics_to_export_manifest(
            prepared,
            core_storage,
            control_buffer_name=mover.control_buffer_name,
            metrics_offset=SM103ExpertMoverRuntime.METRICS_OFFSET,
            metrics_count=SM103ExpertMoverRuntime.METRICS_COUNT,
        )
    return prepared
